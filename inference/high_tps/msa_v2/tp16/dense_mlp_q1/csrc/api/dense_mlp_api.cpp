// Torch extension entry of the TP16 dense MLP decode layer at one token per call (the plain decode
// row; kQ = 1 in m3_abi.h drives every shape check below). plan packs the
// weight slices of this rank into kernel pages and maps the cross-rank arena through CUDA fabric
// handles; run launches one persistent 152-CTA kernel per rank per decode step; close unmaps.
#include "m3_abi.h"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include <torch/extension.h>

namespace py = pybind11;

extern "C" {
const char *m3_fabric_error();
int m3_fabric_handle_size();
int m3_fabric_create(int device, size_t bytes, void **out, void *handle_out, size_t *mapped_size);
int m3_fabric_import(int device, const void *handle, size_t size, void **out);
void *m3_fabric_address(void *mapping);
int m3_fabric_close(void *mapping);
int m3_dense_mlp_init(int device);
int m3_launch_dense_mlp(const m3::DenseMlpArgs *args, cudaStream_t stream);
size_t m3_dense_mlp_gu_pages_bytes();
size_t m3_dense_mlp_down_pages_bytes();
int m3_dense_mlp_pack_gu(const void *payload, const void *scales, void *gu_pages,
                         cudaStream_t stream);
int m3_dense_mlp_pack_down(const void *payload, const void *scales, void *down_pages,
                           cudaStream_t stream);
}

namespace {

constexpr const char *kStateCapsule = "high_tps_rank_state";

// Per-rank state: the local fabric arena, the imported peer arenas and the device.
struct RankState {
  int rank = 0, world = 0, device = 0;
  void *arena_map = nullptr;        // own fabric mapping
  void *peer_maps[m3::kWorld] = {}; // imported peers (nullptr for self)
  uint8_t *peers[m3::kWorld] = {};
  bool closed = false;
};

void fail(const std::string &s) { throw std::runtime_error(s); }
void check_cuda(cudaError_t e, const char *what) {
  if (e != cudaSuccess)
    fail(std::string(what) + ": " + cudaGetErrorString(e));
}
torch::Tensor u8(int64_t bytes, int device) {
  return torch::empty({bytes},
                      torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA, device));
}
torch::Tensor tensor_of(const py::dict &d, const char *name) {
  return d[name].cast<torch::Tensor>();
}
RankState *state_of(const py::dict &state) {
  return static_cast<RankState *>(state["handle"].cast<py::capsule>().get_pointer());
}
void check_tensor(const torch::Tensor &t, const char *name, torch::ScalarType dtype,
                  torch::IntArrayRef shape, int device) {
  TORCH_CHECK(t.is_cuda() && t.device().index() == device, name, " must live on cuda:", device);
  TORCH_CHECK(t.scalar_type() == dtype, name, " has dtype ", t.scalar_type(), "; expected ", dtype);
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
  TORCH_CHECK(t.sizes() == shape, name, " has shape ", t.sizes(), "; expected ", shape);
}

// Collective on the default torch.distributed group: every rank packs its gate / up and down
// slices into kernel pages, creates its arena, exports the fabric handle and imports the fifteen
// peer arenas.
py::dict plan(int64_t rank, int64_t world_size, int64_t device_index,
              const torch::Tensor &norm_weight, const torch::Tensor &gate_up,
              const torch::Tensor &gate_up_scales, const torch::Tensor &down,
              const torch::Tensor &down_scales) {
  TORCH_CHECK(world_size == m3::kWorld, "this layer requires the full 16-rank group");
  TORCH_CHECK(rank >= 0 && rank < world_size, "rank must be in [0, 16)");
  const int device = int(device_index);
  check_cuda(cudaSetDevice(device), "cudaSetDevice");
  check_tensor(norm_weight, "norm_weight", torch::kBFloat16, {m3::kH}, device);
  check_tensor(gate_up, "gate_up", torch::kUInt8, {m3::kDenseGuRows, m3::kH}, device);
  check_tensor(gate_up_scales, "gate_up_scales", torch::kUInt8, {m3::kDenseGuRows, m3::kG},
               device);
  check_tensor(down, "down", torch::kUInt8, {m3::kH, m3::kDenseFr}, device);
  check_tensor(down_scales, "down_scales", torch::kUInt8, {m3::kH, m3::kDenseFrGroups}, device);

  auto *rs = new RankState;
  rs->rank = int(rank);
  rs->world = int(world_size);
  rs->device = device;
  py::dict state, t;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(device).stream();

  // Lossless weight page preparation (static model tensors only; the MXFP8 bytes are permuted,
  // never changed).
  {
    auto gu_pages = u8(int64_t(m3_dense_mlp_gu_pages_bytes()), device);
    auto down_pages = u8(int64_t(m3_dense_mlp_down_pages_bytes()), device);
    int rc = m3_dense_mlp_pack_gu(gate_up.data_ptr(), gate_up_scales.data_ptr(),
                                  gu_pages.data_ptr(), stream);
    if (!rc)
      rc = m3_dense_mlp_pack_down(down.data_ptr(), down_scales.data_ptr(), down_pages.data_ptr(),
                                  stream);
    if (rc)
      fail("dense MLP page packing failed rc=" + std::to_string(rc));
    t["gu_pages"] = gu_pages;
    t["down_pages"] = down_pages;
    // Plan-owned copy of the norm weight, so the caller may release its tensors after plan().
    t["norm_weight"] = norm_weight.detach().clone();
  }
  check_cuda(cudaStreamSynchronize(stream), "weight preparation");

  // Kernel attributes / residency.
  if (m3_dense_mlp_init(device))
    fail("dense MLP kernel cannot be co-resident: this device must expose at least 152 SMs with "
         "the required shared memory");

  // Arena: create locally, exchange fabric handles, import peers.
  py::module dist = py::module::import("torch.distributed");
  const int hs = m3_fabric_handle_size();
  std::string handle(hs, '\0');
  size_t mapped = 0;
  std::string err;
  if (m3_fabric_create(device, m3::arena::kArenaBytes, &rs->arena_map, handle.data(), &mapped))
    err = m3_fabric_error();
  py::list gathered(world_size);
  for (int i = 0; i < world_size; ++i)
    gathered[i] = py::none();
  dist.attr("all_gather_object")(gathered,
                                 py::make_tuple(py::bytes(handle), py::int_(mapped), py::str(err)));
  for (int r = 0; r < world_size; ++r) {
    py::tuple m = gathered[r].cast<py::tuple>();
    const std::string e = m[2].cast<std::string>();
    if (!e.empty())
      fail("arena allocation failed on rank " + std::to_string(r) + ": " + e);
  }
  std::string import_error;
  for (int r = 0; r < world_size; ++r) {
    if (r == rank) {
      rs->peers[r] = static_cast<uint8_t *>(m3_fabric_address(rs->arena_map));
      continue;
    }
    py::tuple m = gathered[r].cast<py::tuple>();
    const std::string h = m[0].cast<std::string>();
    if (m3_fabric_import(device, h.data(), m[1].cast<size_t>(), &rs->peer_maps[r])) {
      import_error = std::string("peer ") + std::to_string(r) + ": " + m3_fabric_error();
      break;
    }
    rs->peers[r] = static_cast<uint8_t *>(m3_fabric_address(rs->peer_maps[r]));
  }
  py::list errs(world_size);
  for (int i = 0; i < world_size; ++i)
    errs[i] = py::none();
  dist.attr("all_gather_object")(errs, import_error.empty() ? py::object(py::none())
                                                            : py::object(py::str(import_error)));
  for (int r = 0; r < world_size; ++r)
    if (!errs[r].is_none())
      fail("fabric import failed: " + errs[r].cast<std::string>());
  dist.attr("barrier")();

  state["handle"] = py::capsule(rs, kStateCapsule);
  state["tensors"] = t;
  state["closed"] = false;
  int64_t retained = 0;
  for (auto item : t) {
    const auto tensor = item.second.cast<torch::Tensor>();
    retained += tensor.numel() * tensor.element_size();
  }
  state["retained_bytes"] = retained;
  state["arena_bytes"] = int64_t(mapped);
  return state;
}

// One decode step: exactly one kernel launch on the current stream, no host-device
// synchronization, no allocation. The kernel derives its exchange epoch from a per-state device
// counter.
void run(const py::dict &state, const torch::Tensor &attn_out, const torch::Tensor &residual,
         const torch::Tensor &hidden_states, const torch::Tensor &residual_out,
         const torch::Tensor &output) {
  TORCH_CHECK(!state["closed"].cast<bool>(), "dense MLP state already closed");
  auto *rs = state_of(state);
  TORCH_CHECK(rs != nullptr && !rs->closed, "dense MLP state already closed");
  const int device = rs->device;
  check_tensor(attn_out, "attn_out", torch::kBFloat16, {m3::kQ, m3::kH}, device);
  check_tensor(residual, "residual", torch::kBFloat16, {m3::kQ, m3::kH}, device);
  check_tensor(hidden_states, "hidden_states", torch::kBFloat16, {m3::kQ, m3::kH}, device);
  check_tensor(residual_out, "residual_out", torch::kBFloat16, {m3::kQ, m3::kH}, device);
  check_tensor(output, "output", torch::kBFloat16, {m3::kQ, m3::kH}, device);
  py::dict t = state["tensors"].cast<py::dict>();
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(device).stream();
  m3::DenseMlpArgs m{};
  m.rank = rs->rank;
  for (int r = 0; r < m3::kWorld; ++r)
    m.peers[r] = rs->peers[r];
  m.attn_out = static_cast<const __nv_bfloat16 *>(attn_out.data_ptr());
  m.residual_in = static_cast<const __nv_bfloat16 *>(residual.data_ptr());
  m.norm_weight = static_cast<const __nv_bfloat16 *>(tensor_of(t, "norm_weight").data_ptr());
  m.gu_pages = static_cast<const uint8_t *>(tensor_of(t, "gu_pages").data_ptr());
  m.down_pages = static_cast<const uint8_t *>(tensor_of(t, "down_pages").data_ptr());
  m.hidden_states = static_cast<__nv_bfloat16 *>(hidden_states.data_ptr());
  m.residual_out = static_cast<__nv_bfloat16 *>(residual_out.data_ptr());
  m.output = static_cast<__nv_bfloat16 *>(output.data_ptr());
  const int rc = m3_launch_dense_mlp(&m, stream);
  if (rc)
    fail(std::string("dense MLP launch failed: ") + cudaGetErrorString(cudaError_t(rc)));
}

// Collective: every rank stops touching peer memory (barrier), unmaps the imported peers, then
// (second barrier) releases its own arena. Idempotent.
void close_state(const py::dict &state) {
  if (state["closed"].cast<bool>())
    return;
  state["closed"] = true;
  auto *rs = state_of(state);
  if (rs && !rs->closed) {
    rs->closed = true;
    cudaSetDevice(rs->device);
    cudaDeviceSynchronize();
    try {
      py::module::import("torch.distributed").attr("barrier")();
    } catch (...) {
    }
    for (int r = 0; r < m3::kWorld; ++r)
      if (rs->peer_maps[r]) {
        m3_fabric_close(rs->peer_maps[r]);
        rs->peer_maps[r] = nullptr;
      }
    try {
      py::module::import("torch.distributed").attr("barrier")();
    } catch (...) {
    }
    if (rs->arena_map) {
      m3_fabric_close(rs->arena_map);
      rs->arena_map = nullptr;
    }
  }
  state["tensors"] = py::dict();
}

} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("plan", &plan);
  m.def("run", &run);
  m.def("close", &close_state);
}
