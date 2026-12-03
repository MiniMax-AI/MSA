#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime_api.h>
#include <pybind11/stl.h>
#include <torch/extension.h>

#include <array>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "src/mega_dense_mlp_kernel.hpp"

namespace py = pybind11;

namespace DENSE_NS::kernels {
namespace {

void check_cuda(cudaError_t status, char const *operation) {
  TORCH_CHECK(status == cudaSuccess, operation, ": ", cudaGetErrorString(status));
}

void check_not_capturing(int device) {
  cudaStreamCaptureStatus status;
  check_cuda(cudaStreamIsCapturing(at::cuda::getCurrentCUDAStream(device).stream(), &status),
             "query stream capture");
  TORCH_CHECK(status == cudaStreamCaptureStatusNone,
              "mega dense MLP resources must be prepared before CUDA Graph capture");
}

void check_current_device(int device) {
  int current = -1;
  check_cuda(cudaGetDevice(&current), "query current CUDA device");
  TORCH_CHECK(current == device, "select the workspace CUDA device first");
}

struct TensorContract {
  char const *name;
  at::ScalarType dtype;
  std::vector<int64_t> shape;
};

// Order of the Plan constructor's tensor arguments after the workspace.
std::vector<TensorContract> contracts(int rows) {
  return {
      {"hidden", at::kBFloat16, {rows, H}},          {"residual", at::kBFloat16, {rows, H}},
      {"output", at::kBFloat16, {rows, H}},          {"fc1_weight", at::kFloat8_e4m3fn, {2 * I, H}},
      {"fc1_weight_sf", at::kByte, {2 * I, H / 32}}, {"fc2_weight", at::kFloat8_e4m3fn, {H, I}},
      {"fc2_weight_sf", at::kByte, {H, I / 32}},
  };
}
constexpr size_t kOutput = 2;

void validate_tensor(at::Tensor const &tensor, TensorContract const &contract, int device) {
  TORCH_CHECK(tensor.defined() && tensor.is_cuda() && tensor.get_device() == device &&
                  tensor.scalar_type() == contract.dtype &&
                  tensor.sizes() == at::IntArrayRef(contract.shape) && tensor.is_contiguous() &&
                  !tensor.requires_grad() &&
                  reinterpret_cast<uintptr_t>(tensor.data_ptr()) % 16 == 0,
              contract.name, " must be a contiguous, 16-byte aligned ",
              c10::toString(contract.dtype), " tensor on the workspace device, without gradients");
}

bool overlaps(at::Tensor const &left, at::Tensor const &right) {
  uintptr_t const left_begin = reinterpret_cast<uintptr_t>(left.data_ptr());
  uintptr_t const right_begin = reinterpret_cast<uintptr_t>(right.data_ptr());
  return left_begin < right_begin + right.nbytes() && right_begin < left_begin + left.nbytes();
}

} // namespace

// One allocation keeps IPC ownership independent of the caching allocator. The
// arena is zeroed once; the kernel advances its generations on every call.
class Workspace : public std::enable_shared_from_this<Workspace> {
public:
  Workspace(int device, int rank) : device_(device), rank_(rank) {
    TORCH_CHECK(rank >= 0 && rank < WORLD, "mega dense MLP requires a TP8 rank");
    c10::cuda::CUDAGuard guard(device_);
    check_not_capturing(device_);
    cudaDeviceProp properties{};
    check_cuda(cudaGetDeviceProperties(&properties, device_), "query CUDA device");
    TORCH_CHECK(properties.major == 10 && (properties.minor == 0 || properties.minor == 3),
                "mega dense MLP requires SM100 or SM103");
    device_uuid_ = properties.uuid;
    int resident = 0;
    check_cuda(configure_kernel(device_, &resident), "configure mega dense MLP kernel");
    TORCH_CHECK(resident >= kGrid, "the device cannot co-schedule the ", kGrid,
                " cooperative mega dense MLP CTAs");
    check_cuda(cudaMalloc(reinterpret_cast<void **>(&allocation_), kArenaBytes),
               "allocate mega dense MLP workspace");
    try {
      auto stream = at::cuda::getCurrentCUDAStream(device_).stream();
      check_cuda(cudaMemsetAsync(allocation_, 0, kArenaBytes, stream),
                 "initialize mega dense MLP workspace");
      check_cuda(cudaStreamSynchronize(stream), "finish mega dense MLP initialization");
      check_cuda(cudaIpcGetMemHandle(&handle_, allocation_), "export mega dense MLP workspace");
      peers_[rank_] = allocation_;
    } catch (...) {
      cudaFree(allocation_);
      allocation_ = nullptr;
      throw;
    }
  }

  Workspace(Workspace const &) = delete;
  Workspace &operator=(Workspace const &) = delete;

  ~Workspace() {
    if (!allocation_)
      return;
    // Explicit collective close is required after graphs are destroyed.
    int previous = -1;
    cudaGetDevice(&previous);
    cudaSetDevice(device_);
    for (int rank = 0; rank < WORLD; ++rank)
      if (rank != rank_ && peers_[rank])
        cudaIpcCloseMemHandle(peers_[rank]);
    cudaFree(allocation_);
    if (previous >= 0)
      cudaSetDevice(previous);
  }

  int device() const { return device_; }
  int rank() const { return rank_; }
  bool ready() const { return allocation_ && connected_; }

  py::bytes device_uuid() const {
    return py::bytes(device_uuid_.bytes, sizeof(device_uuid_.bytes));
  }

  py::bytes ipc_handle() const {
    TORCH_CHECK(allocation_, "mega dense MLP workspace is closed");
    return py::bytes(reinterpret_cast<char const *>(&handle_), sizeof(handle_));
  }

  void connect(std::vector<std::string> const &handles) {
    c10::cuda::CUDAGuard guard(device_);
    check_not_capturing(device_);
    TORCH_CHECK(allocation_ && !connected_, "workspace is closed or already connected");
    TORCH_CHECK(handles.size() == WORLD, "eight peer IPC handles are required");
    for (int rank = 0; rank < WORLD; ++rank) {
      TORCH_CHECK(handles[rank].size() == sizeof(cudaIpcMemHandle_t), "invalid IPC handle");
      if (rank == rank_)
        TORCH_CHECK(std::memcmp(handles[rank].data(), &handle_, sizeof(handle_)) == 0,
                    "local IPC handle does not match the TP rank");
      for (int prior = 0; prior < rank; ++prior)
        TORCH_CHECK(handles[rank] != handles[prior], "TP ranks require distinct workspaces");
    }
    try {
      for (int rank = 0; rank < WORLD; ++rank) {
        if (rank == rank_)
          continue;
        cudaIpcMemHandle_t handle;
        std::memcpy(&handle, handles[rank].data(), sizeof(handle));
        // Lazy peer enablement applies only to the imported allocation.
        check_cuda(cudaIpcOpenMemHandle(reinterpret_cast<void **>(&peers_[rank]), handle,
                                        cudaIpcMemLazyEnablePeerAccess),
                   "import mega dense MLP workspace");
      }
      connected_ = true;
    } catch (...) {
      for (int rank = 0; rank < WORLD; ++rank) {
        if (rank != rank_ && peers_[rank]) {
          cudaIpcCloseMemHandle(peers_[rank]);
          peers_[rank] = nullptr;
        }
      }
      throw;
    }
  }

  void bind(Args &args) const {
    TORCH_CHECK(ready(), "mega dense MLP workspace is not connected");
    for (int rank = 0; rank < WORLD; ++rank)
      args.arena[rank] = peers_[rank];
    args.rank = rank_;
  }

  void close_imports() {
    if (!allocation_)
      return;
    c10::cuda::CUDAGuard guard(device_);
    check_not_capturing(device_);
    for (int rank = 0; rank < WORLD; ++rank) {
      if (rank == rank_ || !peers_[rank])
        continue;
      check_cuda(cudaIpcCloseMemHandle(peers_[rank]), "close mega dense MLP IPC mapping");
      peers_[rank] = nullptr;
    }
    connected_ = false;
  }

  void close() {
    if (!allocation_)
      return;
    c10::cuda::CUDAGuard guard(device_);
    check_not_capturing(device_);
    for (int rank = 0; rank < WORLD; ++rank)
      TORCH_CHECK(rank == rank_ || !peers_[rank], "close peer IPC mappings before freeing owners");
    check_cuda(cudaFree(allocation_), "free mega dense MLP workspace");
    allocation_ = nullptr;
    peers_[rank_] = nullptr;
    connected_ = false;
  }

private:
  int device_, rank_;
  uint8_t *allocation_ = nullptr;
  std::array<uint8_t *, WORLD> peers_{};
  cudaIpcMemHandle_t handle_{};
  cudaUUID_t device_uuid_{};
  bool connected_ = false;
};

// Binds one fixed set of tensors; tensor maps are encoded once here.
class Plan {
public:
  Plan(std::shared_ptr<Workspace> workspace, int requests0, int requests1,
       std::vector<at::Tensor> tensors)
      : workspace_(std::move(workspace)), tensors_(std::move(tensors)) {
    TORCH_CHECK(requests0 <= 32 && requests1 <= 32,
                "this mega dense MLP kernel serves at most 32 requests a group");
    TORCH_CHECK(requests0 >= 1 && requests1 >= 1 && Q * (requests0 + requests1) <= TCAP,
                "this mega dense MLP kernel serves calls of at most ", TCAP / Q,
                " requests with requests in both groups");
    TORCH_CHECK(workspace_ && workspace_->ready(), "an open TP8 workspace is required");
    int const device = workspace_->device();
    check_current_device(device);
    check_not_capturing(device);
    int const requests[GROUPS] = {requests0, requests1};
    std::vector<TensorContract> const kTensors =
        contracts(Q * requests[workspace_->rank() / GROUP_RANKS]);
    TORCH_CHECK(tensors_.size() == kTensors.size(), "mega dense MLP plan requires ",
                kTensors.size(), " tensors");
    for (size_t index = 0; index < tensors_.size(); ++index)
      validate_tensor(tensors_[index], kTensors[index], device);
    for (size_t index = 0; index < tensors_.size(); ++index)
      if (index != kOutput)
        TORCH_CHECK(!overlaps(tensors_[kOutput], tensors_[index]),
                    "output must be disjoint from every input");
    TORCH_CHECK(!overlaps(tensors_[0], tensors_[1]), "hidden and residual must be disjoint");
    Args &a = arguments_.a;
    a.post_attention_norm = pointer<uint16_t>(0);
    a.attention_residual = pointer<uint16_t>(1);
    a.out = pointer<uint16_t>(2);
    a.fc1 = pointer<uint8_t>(3);
    a.fc1_sf = pointer<uint8_t>(4);
    a.fc2 = pointer<uint8_t>(5);
    a.fc2_sf = pointer<uint8_t>(6);
    a.requests[0] = requests0;
    a.requests[1] = requests1;
    workspace_->bind(a);
    check_cuda(encode_maps(a, &arguments_.maps), "encode mega dense MLP tensor maps");
  }

  void run() {
    TORCH_CHECK(workspace_->ready(), "mega dense MLP workspace is closed");
    int const device = workspace_->device();
    check_current_device(device);
    check_cuda(launch(arguments_, at::cuda::getCurrentCUDAStream(device).stream()),
               "launch mega dense MLP");
  }

private:
  template <class Value> Value *pointer(size_t index) const {
    return reinterpret_cast<Value *>(tensors_[index].data_ptr());
  }

  std::shared_ptr<Workspace> workspace_;
  std::vector<at::Tensor> tensors_;
  KernelArgs arguments_{};
};

} // namespace DENSE_NS::kernels

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  using DENSE_NS::kernels::Plan;
  using DENSE_NS::kernels::Workspace;
  // Module-local registrations let independently built variants coexist in one process.
  py::class_<Workspace, std::shared_ptr<Workspace>>(module, "Workspace", py::module_local())
      .def(py::init<int, int>())
      .def_property_readonly("ready", &Workspace::ready)
      .def("device_uuid", &Workspace::device_uuid)
      .def("ipc_handle", &Workspace::ipc_handle)
      .def("connect", &Workspace::connect)
      .def("close_imports", &Workspace::close_imports)
      .def("close", &Workspace::close);
  py::class_<Plan>(module, "Plan", py::module_local())
      .def(py::init(
          [](std::shared_ptr<Workspace> workspace, int requests0, int requests1, py::args tensors) {
            std::vector<at::Tensor> values;
            for (auto const &tensor : tensors)
              values.push_back(tensor.cast<at::Tensor>());
            return std::make_unique<Plan>(std::move(workspace), requests0, requests1,
                                          std::move(values));
          }))
      .def("run", &Plan::run);
}
