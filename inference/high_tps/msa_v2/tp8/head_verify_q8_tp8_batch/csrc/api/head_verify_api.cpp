// Torch extension entry of the verify-step head (eight rows per request, up to kBatchCap requests
// per call, kWorld ranks): final Gemma norm, vocab-sharded BF16 lm_head, rank-ordered top-1 and the
// greedy verify-accept chain per request. plan packs this rank's lm_head shard into the GEMM's
// weight blocks and maps the cross-rank arena through CUDA IPC (m3_ipc.cu); run issues one
// three-kernel programmatic chain per rank per step; close unmaps.
#include "head_entry.h"
#include "m3_abi.h"
#include "m3_ipc.h"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <torch/extension.h>

namespace py = pybind11;

namespace {

constexpr const char *kStateCapsule = "high_tps_rank_state";

// Per-rank state: the local arena, the imported peer arenas and the device.
struct RankState {
  int rank = 0, world = 0, device = 0;
  int max_requests = 0; // requests the caller serves per call (kMinRequests .. kBatchCap, set by
                        // plan): sizes the row buffers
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
// The state capsule owns the RankState (deleted when the capsule is collected); close() releases
// the arenas earlier.
void destroy_state(PyObject *capsule) {
  delete static_cast<RankState *>(PyCapsule_GetPointer(capsule, kStateCapsule));
}
void check_tensor(const torch::Tensor &t, const char *name, torch::ScalarType dtype,
                  torch::IntArrayRef shape, int device) {
  TORCH_CHECK(t.is_cuda() && t.device().index() == device, name, " must live on cuda:", device);
  TORCH_CHECK(t.scalar_type() == dtype, name, " has dtype ", t.scalar_type(), "; expected ", dtype);
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
  TORCH_CHECK(t.sizes() == shape, name, " has shape ", t.sizes(), "; expected ", shape);
}

// Collective on the default torch.distributed group: every rank packs its lm_head shard into the
// GEMM's weight blocks, creates its arena, exports its handle and imports the kWorld - 1 peer
// arenas.
py::dict plan(int64_t rank, int64_t world_size, int64_t device_index,
              const torch::Tensor &norm_gamma, const torch::Tensor &lm_head_shard,
              int64_t max_requests) {
  TORCH_CHECK(world_size == m3::kWorld, "this layer requires the full ", m3::kWorld, "-rank group");
  TORCH_CHECK(rank >= 0 && rank < world_size, "rank must be in [0, ", m3::kWorld, ")");
  TORCH_CHECK(max_requests >= m3::kMinRequests && max_requests <= m3::kBatchCap,
              "max_requests must lie in [", m3::kMinRequests, ", ", m3::kBatchCap, "]");
  const int device = int(device_index);
  std::unique_ptr<RankState> rs(new RankState);
  rs->rank = int(rank);
  rs->world = int(world_size);
  rs->device = device;
  rs->max_requests = int(max_requests);
  py::dict state, t;
  py::module dist = py::module::import("torch.distributed");
  // Release what this rank mapped before a collective failure is raised: the peers' arenas, then
  // its own (as close_state, with a barrier in between once the peers' mappings exist).
  const auto release_peers = [&]() {
    for (int r = 0; r < m3::kWorld; ++r)
      if (rs->peer_maps[r]) {
        m3_fabric_close(rs->peer_maps[r]);
        rs->peer_maps[r] = nullptr;
      }
  };
  const auto release_own = [&]() {
    if (rs->arena_map) {
      m3_fabric_close(rs->arena_map);
      rs->arena_map = nullptr;
    }
  };

  // Every failure of one rank alone (the operands, the weight packing, the kernel residency, the
  // arena allocation) is exchanged with the arena handles and raised on every rank.
  std::string err;
  try {
    check_cuda(cudaSetDevice(device), "cudaSetDevice");
    check_tensor(norm_gamma, "norm_gamma", torch::kBFloat16, {m3::kH}, device);
    check_tensor(lm_head_shard, "lm_head_shard", torch::kBFloat16, {m3::kV16, m3::kH}, device);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(device).stream();

    // Lossless weight block packing (static model tensors only; the BF16 bytes are permuted, never
    // changed).
    {
      auto pages = u8(int64_t(m3_head_pages_bytes()), device);
      const int rc = m3_head_pack_pages(lm_head_shard.data_ptr(), pages.data_ptr(), stream);
      if (rc)
        fail("head page packing failed rc=" + std::to_string(rc));
      t["head_pages"] = pages;
      // Plan-owned copy of the norm weight, so the caller may release its tensors after plan().
      t["norm_gamma"] = norm_gamma.detach().clone();
      // The split-K partial scratch of the shard GEMM (rank-local, never read across calls).
      t["carry"] = u8(int64_t(m3_head_carry_bytes()), device);
    }
    check_cuda(cudaStreamSynchronize(stream), "weight preparation");

    // Kernel attributes / residency (m3_head_init: 0 ready, -2 query failure, -4 not co-resident).
    const int init = m3_head_init(device);
    if (init == -4)
      fail("head kernels cannot be co-resident: this device must expose at least " +
           std::to_string(m3::kGrid) + " SMs with the required shared memory");
    if (init != 0)
      fail("head kernels cannot be initialized on cuda:" + std::to_string(device) + " (rc " +
           std::to_string(init) +
           "): the device, a kernel attribute or the occupancy query failed");
  } catch (const c10::Error &e) {
    err = e.what_without_backtrace();
  } catch (const std::exception &e) {
    err = e.what();
  }

  // Arena: create locally, exchange the handles, import peers.
  const int hs = m3_fabric_handle_size();
  std::string handle(hs, '\0');
  size_t mapped = 0;
  if (err.empty() &&
      m3_fabric_create(device, m3::arena::kArenaBytes, &rs->arena_map, handle.data(), &mapped))
    err = m3_fabric_error();
  py::list gathered(world_size);
  for (int i = 0; i < world_size; ++i)
    gathered[i] = py::none();
  dist.attr("all_gather_object")(gathered,
                                 py::make_tuple(py::bytes(handle), py::int_(mapped), py::str(err)));
  for (int r = 0; r < world_size; ++r) {
    py::tuple m = gathered[r].cast<py::tuple>();
    const std::string e = m[2].cast<std::string>();
    if (!e.empty()) {
      release_own(); // no peer is mapped yet
      fail("head plan failed on rank " + std::to_string(r) + ": " + e);
    }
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
    if (!errs[r].is_none()) {
      dist.attr("barrier")(); // every rank has passed its imports
      release_peers();
      dist.attr("barrier")(); // every rank has unmapped its peers' arenas before any is freed
      release_own();
      fail("arena import failed on rank " + std::to_string(r) + ": " + errs[r].cast<std::string>());
    }
  dist.attr("barrier")();

  state["handle"] = py::capsule(rs.release(), kStateCapsule, &destroy_state);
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
// no allocation. The request table (num_requests, slots), draft_tokens and accept_override are
// read on the device, so a captured graph replays with their current values. rows_cap (a multiple
// of eight, at most the capacity) sizes the launch grids of the call: the call's rows
// 8 * num_requests must not exceed it.
void run(const py::dict &state, const torch::Tensor &hidden, const torch::Tensor &residual,
         const torch::Tensor &draft_tokens, const torch::Tensor &accept_override,
         const torch::Tensor &num_requests, const torch::Tensor &slots, int64_t rows_cap,
         const torch::Tensor &target_predict, const torch::Tensor &accept_len,
         const torch::Tensor &hidden_norm, const torch::Tensor &top_logit) {
  TORCH_CHECK(!state["closed"].cast<bool>(), "head state already closed");
  auto *rs = state_of(state);
  TORCH_CHECK(rs != nullptr && !rs->closed, "head state already closed");
  const int device = rs->device;
  const int64_t R = rs->max_requests, rows = m3::kQ * R;
  check_tensor(hidden, "hidden", torch::kBFloat16, {rows, m3::kH}, device);
  check_tensor(residual, "residual", torch::kBFloat16, {rows, m3::kH}, device);
  check_tensor(draft_tokens, "draft_tokens", torch::kInt32, {R * m3::kVerifyTokens}, device);
  check_tensor(accept_override, "accept_override", torch::kInt32, {R}, device);
  check_tensor(target_predict, "target_predict", torch::kInt32, {rows}, device);
  check_tensor(accept_len, "accept_len", torch::kInt32, {R}, device);
  check_tensor(hidden_norm, "hidden_norm", torch::kBFloat16, {rows, m3::kH}, device);
  check_tensor(top_logit, "top_logit", torch::kFloat32, {rows}, device);
  TORCH_CHECK(rows_cap >= m3::kQ * m3::kMinRequests && rows_cap <= rows && rows_cap % m3::kQ == 0,
              "rows_cap must be a multiple of ", m3::kQ, " in [", m3::kQ * m3::kMinRequests, ", ",
              rows, "]");
  check_tensor(num_requests, "num_requests", torch::kInt32, {1}, device);
  check_tensor(slots, "slots", torch::kInt32, {R}, device);
  const auto *nreq = static_cast<const int32_t *>(num_requests.data_ptr());
  const auto *slot_ids = static_cast<const int32_t *>(slots.data_ptr());
  py::dict t = state["tensors"].cast<py::dict>();
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(device).stream();
  m3::HeadArgs m{};
  m.rank = rs->rank;
  m.rows = int(rows_cap);
  for (int r = 0; r < m3::kWorld; ++r)
    m.peers[r] = rs->peers[r];
  m.x = static_cast<const __nv_bfloat16 *>(hidden.data_ptr());
  m.residual = static_cast<const __nv_bfloat16 *>(residual.data_ptr());
  m.gamma = static_cast<const __nv_bfloat16 *>(tensor_of(t, "norm_gamma").data_ptr());
  m.pages = static_cast<const uint8_t *>(tensor_of(t, "head_pages").data_ptr());
  m.num_requests = nreq;
  m.slots = slot_ids;
  m.draft_tokens = static_cast<const int32_t *>(draft_tokens.data_ptr());
  m.accept_override = static_cast<const int32_t *>(accept_override.data_ptr());
  m.predict = static_cast<int32_t *>(target_predict.data_ptr());
  m.accept_len = static_cast<int32_t *>(accept_len.data_ptr());
  m.hidden_norm = static_cast<__nv_bfloat16 *>(hidden_norm.data_ptr());
  m.top_logit = static_cast<float *>(top_logit.data_ptr());
  m.carry = static_cast<float4 *>(tensor_of(t, "carry").data_ptr());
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
  m.attr("MAX_REQUESTS") = py::int_(m3::kBatchCap);
}
