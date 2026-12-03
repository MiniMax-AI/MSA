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

#include "src/draft_kernel.hpp"

namespace py = pybind11;

namespace DRAFT_NS::kernels {
namespace {

void check_cuda(cudaError_t status, char const *operation) {
  TORCH_CHECK(status == cudaSuccess, operation, ": ", cudaGetErrorString(status));
}

void check_not_capturing(int device) {
  cudaStreamCaptureStatus status;
  check_cuda(cudaStreamIsCapturing(at::cuda::getCurrentCUDAStream(device).stream(), &status),
             "query stream capture");
  TORCH_CHECK(status == cudaStreamCaptureStatusNone,
              "multi-request draft backbone resources must be prepared before CUDA Graph capture");
}

void check_current_device(int device) {
  int current = -1;
  check_cuda(cudaGetDevice(&current), "query current CUDA device");
  TORCH_CHECK(current == device, "select the workspace CUDA device first");
}

struct TensorContract {
  char const *name;
  at::ScalarType dtype;
  std::vector<int64_t> shape; // -1: any extent
};

constexpr int kLayerTensors = 14;
// Order of the Plan constructor's tensor arguments after the workspace: per layer the 14 layer
// tensors, then the embedding rows, the final norm, the step inputs and the output.
std::vector<TensorContract> contracts(int requests) {
  int64_t const rows = int64_t(ROWS) * requests;
  std::vector<TensorContract> c;
  for (int layer = 0; layer < LAYERS; ++layer) {
    c.push_back({"qkv", at::kFloat8_e4m3fn, {QKV, H}});
    c.push_back({"qkv_sf", at::kByte, {QKV, H / SB}});
    c.push_back({"o", at::kFloat8_e4m3fn, {H, OK}});
    c.push_back({"o_sf", at::kByte, {H, OK / SB}});
    c.push_back({"gate_up", at::kFloat8_e4m3fn, {2 * INTER, H}});
    c.push_back({"gate_up_sf", at::kByte, {2 * INTER, H / SB}});
    c.push_back({"down", at::kFloat8_e4m3fn, {H, INTER}});
    c.push_back({"down_sf", at::kByte, {H, INTER / SB}});
    c.push_back({"input_norm", at::kBFloat16, {H}});
    c.push_back({"post_norm", at::kBFloat16, {H}});
    c.push_back({"q_norm", at::kBFloat16, {HD}});
    c.push_back({"k_norm", at::kBFloat16, {HD}});
    c.push_back({"k_cache", at::kBFloat16, {-1, HD}});
    c.push_back({"v_cache", at::kBFloat16, {-1, HD}});
  }
  c.push_back({"embed", at::kBFloat16, {-1, H}});
  c.push_back({"final_norm", at::kBFloat16, {H}});
  c.push_back({"input_ids", at::kLong, {rows}});
  c.push_back({"positions", at::kLong, {rows}});
  c.push_back({"slot_mapping", at::kLong, {rows}});
  c.push_back({"page_table", at::kInt, {requests, -1}});
  c.push_back({"kv_len", at::kInt, {requests}});
  c.push_back({"cos_sin", at::kFloat, {-1, ROT}});
  c.push_back({"out", at::kBFloat16, {rows, H}});
  return c;
}
constexpr size_t kTail = size_t(LAYERS) * kLayerTensors;

void validate_tensor(at::Tensor const &tensor, TensorContract const &contract, int device) {
  bool shape = tensor.defined() && tensor.dim() == int64_t(contract.shape.size());
  for (size_t d = 0; shape && d < contract.shape.size(); ++d)
    shape = contract.shape[d] < 0 ? tensor.size(d) >= 1 : tensor.size(d) == contract.shape[d];
  TORCH_CHECK(shape && tensor.is_cuda() && tensor.get_device() == device &&
                  tensor.scalar_type() == contract.dtype && tensor.is_contiguous() &&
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
    TORCH_CHECK(rank >= 0 && rank < TP, "the multi-request draft backbone requires a TP4 rank");
    c10::cuda::CUDAGuard guard(device_);
    check_not_capturing(device_);
    cudaDeviceProp properties{};
    check_cuda(cudaGetDeviceProperties(&properties, device_), "query CUDA device");
    TORCH_CHECK(properties.major == 10 && (properties.minor == 0 || properties.minor == 3),
                "multi-request draft backbone requires SM100 or SM103");
    device_uuid_ = properties.uuid;
    int resident = 0;
    check_cuda(configure_kernel(device_, &resident),
               "configure multi-request draft backbone kernel");
    TORCH_CHECK(resident >= kGrid, "the device cannot co-schedule the ", kGrid,
                " cooperative multi-request draft backbone CTAs");
    check_cuda(cudaMalloc(reinterpret_cast<void **>(&allocation_), kArenaBytes),
               "allocate multi-request draft backbone workspace");
    try {
      auto stream = at::cuda::getCurrentCUDAStream(device_).stream();
      check_cuda(cudaMemsetAsync(allocation_, 0, kArenaBytes, stream),
                 "initialize multi-request draft backbone workspace");
      check_cuda(cudaStreamSynchronize(stream),
                 "finish multi-request draft backbone initialization");
      check_cuda(cudaIpcGetMemHandle(&handle_, allocation_),
                 "export multi-request draft backbone workspace");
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
    for (int rank = 0; rank < TP; ++rank)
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
    TORCH_CHECK(allocation_, "multi-request draft backbone workspace is closed");
    return py::bytes(reinterpret_cast<char const *>(&handle_), sizeof(handle_));
  }

  void connect(std::vector<std::string> const &handles) {
    c10::cuda::CUDAGuard guard(device_);
    check_not_capturing(device_);
    TORCH_CHECK(allocation_ && !connected_, "workspace is closed or already connected");
    TORCH_CHECK(handles.size() == TP, "four peer IPC handles are required");
    for (int rank = 0; rank < TP; ++rank) {
      TORCH_CHECK(handles[rank].size() == sizeof(cudaIpcMemHandle_t), "invalid IPC handle");
      if (rank == rank_)
        TORCH_CHECK(std::memcmp(handles[rank].data(), &handle_, sizeof(handle_)) == 0,
                    "local IPC handle does not match the TP rank");
      for (int prior = 0; prior < rank; ++prior)
        TORCH_CHECK(handles[rank] != handles[prior], "TP ranks require distinct workspaces");
    }
    try {
      for (int rank = 0; rank < TP; ++rank) {
        if (rank == rank_)
          continue;
        cudaIpcMemHandle_t handle;
        std::memcpy(&handle, handles[rank].data(), sizeof(handle));
        // Lazy peer enablement applies only to the imported allocation.
        check_cuda(cudaIpcOpenMemHandle(reinterpret_cast<void **>(&peers_[rank]), handle,
                                        cudaIpcMemLazyEnablePeerAccess),
                   "import multi-request draft backbone workspace");
      }
      connected_ = true;
    } catch (...) {
      for (int rank = 0; rank < TP; ++rank) {
        if (rank != rank_ && peers_[rank]) {
          cudaIpcCloseMemHandle(peers_[rank]);
          peers_[rank] = nullptr;
        }
      }
      throw;
    }
  }

  void bind(Args &args) const {
    TORCH_CHECK(ready(), "multi-request draft backbone workspace is not connected");
    for (int rank = 0; rank < TP; ++rank)
      args.arena[rank] = peers_[rank];
    args.rank = rank_;
  }

  void close_imports() {
    if (!allocation_)
      return;
    c10::cuda::CUDAGuard guard(device_);
    check_not_capturing(device_);
    for (int rank = 0; rank < TP; ++rank) {
      if (rank == rank_ || !peers_[rank])
        continue;
      check_cuda(cudaIpcCloseMemHandle(peers_[rank]),
                 "close multi-request draft backbone IPC mapping");
      peers_[rank] = nullptr;
    }
    connected_ = false;
  }

  void close() {
    if (!allocation_)
      return;
    c10::cuda::CUDAGuard guard(device_);
    check_not_capturing(device_);
    for (int rank = 0; rank < TP; ++rank)
      TORCH_CHECK(rank == rank_ || !peers_[rank], "close peer IPC mappings before freeing owners");
    check_cuda(cudaFree(allocation_), "free multi-request draft backbone workspace");
    allocation_ = nullptr;
    peers_[rank_] = nullptr;
    connected_ = false;
  }

private:
  int device_, rank_;
  uint8_t *allocation_ = nullptr;
  std::array<uint8_t *, TP> peers_{};
  cudaIpcMemHandle_t handle_{};
  cudaUUID_t device_uuid_{};
  bool connected_ = false;
};

// Binds one fixed set of tensors for B requests; tensor maps are encoded once here.
class Plan {
public:
  Plan(std::shared_ptr<Workspace> workspace, int requests, double eps,
       std::vector<at::Tensor> tensors)
      : workspace_(std::move(workspace)), tensors_(std::move(tensors)) {
    TORCH_CHECK(requests >= 1 && requests <= BCAP, "this multi-request draft backbone serves 1 to ",
                BCAP, " requests per call");
    TORCH_CHECK(workspace_ && workspace_->ready(), "an open TP4 workspace is required");
    int const device = workspace_->device();
    check_current_device(device);
    check_not_capturing(device);
    std::vector<TensorContract> const kTensors = contracts(requests);
    TORCH_CHECK(tensors_.size() == kTensors.size(), "the draft plan requires ", kTensors.size(),
                " tensors");
    for (size_t index = 0; index < tensors_.size(); ++index)
      validate_tensor(tensors_[index], kTensors[index], device);
    size_t const out = tensors_.size() - 1;
    for (size_t index = 0; index < out; ++index)
      TORCH_CHECK(!overlaps(tensors_[out], tensors_[index]),
                  "out must be disjoint from every input");
    Args &a = arguments_.a;
    for (int layer = 0; layer < LAYERS; ++layer) {
      size_t const b = size_t(layer) * kLayerTensors;
      LayerArgs &l = a.layer[layer];
      l.qkv = pointer<uint8_t>(b + 0);
      l.qkv_sf = pointer<uint8_t>(b + 1);
      l.o = pointer<uint8_t>(b + 2);
      l.o_sf = pointer<uint8_t>(b + 3);
      l.gate_up = pointer<uint8_t>(b + 4);
      l.gate_up_sf = pointer<uint8_t>(b + 5);
      l.down = pointer<uint8_t>(b + 6);
      l.down_sf = pointer<uint8_t>(b + 7);
      l.input_norm = pointer<uint16_t>(b + 8);
      l.post_norm = pointer<uint16_t>(b + 9);
      l.q_norm = pointer<uint16_t>(b + 10);
      l.k_norm = pointer<uint16_t>(b + 11);
      l.k_cache = pointer<uint16_t>(b + 12);
      l.v_cache = pointer<uint16_t>(b + 13);
    }
    a.embed = pointer<uint16_t>(kTail + 0);
    a.vocab_rows = tensors_[kTail + 0].size(0);
    a.final_norm = pointer<uint16_t>(kTail + 1);
    a.input_ids = pointer<int64_t>(kTail + 2);
    a.positions = pointer<int64_t>(kTail + 3);
    a.slot_mapping = pointer<int64_t>(kTail + 4);
    a.page_table = pointer<int32_t>(kTail + 5);
    a.page_stride = int32_t(tensors_[kTail + 5].size(1));
    a.kv_len = pointer<int32_t>(kTail + 6);
    a.cos_sin = pointer<float>(kTail + 7);
    a.out = pointer<uint16_t>(kTail + 8);
    a.eps = float(eps);
    a.requests = requests;
    workspace_->bind(a);
    check_cuda(encode_maps(a, &arguments_.maps), "encode draft backbone tensor maps");
  }

  void run() {
    TORCH_CHECK(workspace_->ready(), "the draft backbone workspace is closed");
    int const device = workspace_->device();
    check_current_device(device);
    check_cuda(launch(arguments_, at::cuda::getCurrentCUDAStream(device).stream()),
               "launch the draft backbone");
  }

private:
  template <class Value> Value *pointer(size_t index) const {
    return reinterpret_cast<Value *>(tensors_[index].data_ptr());
  }

  std::shared_ptr<Workspace> workspace_;
  std::vector<at::Tensor> tensors_;
  KernelArgs arguments_{};
};

} // namespace DRAFT_NS::kernels

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  using DRAFT_NS::kernels::Plan;
  using DRAFT_NS::kernels::Workspace;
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
          [](std::shared_ptr<Workspace> workspace, int requests, double eps, py::args tensors) {
            std::vector<at::Tensor> values;
            for (auto const &tensor : tensors)
              values.push_back(tensor.cast<at::Tensor>());
            return std::make_unique<Plan>(std::move(workspace), requests, eps, std::move(values));
          }))
      .def("run", &Plan::run);
}
