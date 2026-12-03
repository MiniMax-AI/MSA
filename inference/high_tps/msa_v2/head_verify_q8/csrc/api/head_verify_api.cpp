// Torch extension entry of the verify-step head (eight rows per call, kWorld ranks): final Gemma
// norm, vocab-sharded BF16 lm_head, rank-ordered top-1 and the greedy verify-accept chain. plan
// packs this rank's lm_head shard into kernel pages and maps the cross-rank arena through the
// linked transport (CUDA fabric handles or CUDA IPC); run issues one three-kernel programmatic
// chain per rank per step; close unmaps.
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
int m3_head_init(int device);
int m3_launch_head(const m3::HeadArgs *args, cudaStream_t stream);
size_t m3_head_pages_bytes();
int m3_head_pack_pages(const void *w, void *out, cudaStream_t stream);
}

namespace {

constexpr const char *kStateCapsule = "high_tps_rank_state";

// Per-rank state: the local fabric arena, the imported peer arenas and the device.
struct RankState {
  int rank = 0, world = 0, device = 0;
  void *arena_map = nullptr;        // own arena mapping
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

// Collective on the default torch.distributed group: every rank packs its lm_head shard into
// kernel pages, creates its arena, exports its handle and imports the kWorld - 1 peer arenas.
py::dict plan(int64_t rank, int64_t world_size, int64_t device_index,
              const torch::Tensor &norm_gamma, const torch::Tensor &lm_head_shard) {
  TORCH_CHECK(world_size == m3::kWorld, "this layer requires the full ", m3::kWorld, "-rank group");
  TORCH_CHECK(rank >= 0 && rank < world_size, "rank must be in [0, ", m3::kWorld, ")");
  const int device = int(device_index);
  check_cuda(cudaSetDevice(device), "cudaSetDevice");
  check_tensor(norm_gamma, "norm_gamma", torch::kBFloat16, {m3::kH}, device);
  check_tensor(lm_head_shard, "lm_head_shard", torch::kBFloat16, {m3::kV16, m3::kH}, device);

  auto *rs = new RankState;
  rs->rank = int(rank);
  rs->world = int(world_size);
  rs->device = device;
  py::dict state, t;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(device).stream();

  // Lossless weight page preparation (static model tensors only; the BF16 bytes are permuted,
  // never changed).
  {
    auto pages = u8(int64_t(m3_head_pages_bytes()), device);
    const int rc = m3_head_pack_pages(lm_head_shard.data_ptr(), pages.data_ptr(), stream);
    if (rc)
      fail("head page packing failed rc=" + std::to_string(rc));
    t["head_pages"] = pages;
    // Plan-owned copy of the norm weight, so the caller may release its tensors after plan().
    t["norm_gamma"] = norm_gamma.detach().clone();
  }
  check_cuda(cudaStreamSynchronize(stream), "weight preparation");

  // Kernel attributes / residency.
  if (m3_head_init(device))
    fail("head kernels cannot be co-resident: this device must expose at least " +
         std::to_string(m3::kGrid) + " SMs with the required shared memory");

  // Arena: create locally, exchange the transport handles, import peers.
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
      fail("arena import failed: " + errs[r].cast<std::string>());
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

// One verify step: three dependent kernel launches on the current stream (the second and the
// third carry the programmatic stream-serialization attribute), no host-device synchronization,
// no allocation. draft_tokens and accept_override are read on the device, so a captured graph
// replays with their current values.
void run(const py::dict &state, const torch::Tensor &hidden, const torch::Tensor &residual,
         const torch::Tensor &draft_tokens, const torch::Tensor &accept_override,
         const torch::Tensor &target_predict, const torch::Tensor &accept_len,
         const torch::Tensor &hidden_norm, const torch::Tensor &top_logit) {
  TORCH_CHECK(!state["closed"].cast<bool>(), "head state already closed");
  auto *rs = state_of(state);
  TORCH_CHECK(rs != nullptr && !rs->closed, "head state already closed");
  const int device = rs->device;
  check_tensor(hidden, "hidden", torch::kBFloat16, {m3::kQ, m3::kH}, device);
  check_tensor(residual, "residual", torch::kBFloat16, {m3::kQ, m3::kH}, device);
  check_tensor(draft_tokens, "draft_tokens", torch::kInt32, {m3::kVerifyTokens}, device);
  check_tensor(accept_override, "accept_override", torch::kInt32, {1}, device);
  check_tensor(target_predict, "target_predict", torch::kInt32, {m3::kQ}, device);
  check_tensor(accept_len, "accept_len", torch::kInt32, {1}, device);
  check_tensor(hidden_norm, "hidden_norm", torch::kBFloat16, {m3::kQ, m3::kH}, device);
  check_tensor(top_logit, "top_logit", torch::kFloat32, {m3::kQ}, device);
  py::dict t = state["tensors"].cast<py::dict>();
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(device).stream();
  m3::HeadArgs m{};
  m.rank = rs->rank;
  m.rows = m3::kQ;
  for (int r = 0; r < m3::kWorld; ++r)
    m.peers[r] = rs->peers[r];
  m.x = static_cast<const __nv_bfloat16 *>(hidden.data_ptr());
  m.residual = static_cast<const __nv_bfloat16 *>(residual.data_ptr());
  m.gamma = static_cast<const __nv_bfloat16 *>(tensor_of(t, "norm_gamma").data_ptr());
  m.pages = static_cast<const uint8_t *>(tensor_of(t, "head_pages").data_ptr());
  m.row_sel = nullptr;
  m.draft_tokens = static_cast<const int32_t *>(draft_tokens.data_ptr());
  m.accept_override = static_cast<const int32_t *>(accept_override.data_ptr());
  m.predict = static_cast<int32_t *>(target_predict.data_ptr());
  m.accept_len = static_cast<int32_t *>(accept_len.data_ptr());
  m.hidden_norm = static_cast<__nv_bfloat16 *>(hidden_norm.data_ptr());
  m.top_logit = static_cast<float *>(top_logit.data_ptr());
  const int rc = m3_launch_head(&m, stream);
  if (rc)
    fail(std::string("head launch failed: ") + cudaGetErrorString(cudaError_t(rc)));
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
