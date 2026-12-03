// Torch extension entry of the single-token TP16 indexer + attention decode layer (the MTP / NextN
// draft step). plan_indexer (rank 0) and plan_attention (ranks 1..15) pack the weights into kernel
// pages and map the cross-rank arena through CUDA fabric handles; run issues the kernel launches of
// one draft step on the current stream (rank 0: the persistent indexer kernel and its dependent
// output-exchange kernel; ranks 1..15: one persistent attention kernel that performs its own
// operand transfers and the output-exchange receive, launched as a full stream dependency); close
// unmaps.
#include "m3_abi.h"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAStream.h>
#include <cstring>
#include <cuda_runtime.h>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <torch/csrc/autograd/python_variable.h>
#include <torch/extension.h>
#include <vector>

namespace py = pybind11;

extern "C" {
const char *m3_fabric_error();
int m3_fabric_handle_size();
int m3_fabric_create(int device, size_t bytes, void **out, void *handle_out, size_t *mapped_size);
int m3_fabric_import(int device, const void *handle, size_t size, void **out);
void *m3_fabric_address(void *mapping);
int m3_fabric_close(void *mapping);
int m3_pack_mxfp8_pages(const void *payload, const void *scales, int rows, int K, int rows_per_page,
                        int k_per_page, int mode, void *out, cudaStream_t stream);
size_t m3_mxfp8_pages_bytes(int rows, int K, int rows_per_page, int k_per_page);
int m3_attn_init(int device);
int m3_launch_attn(const m3::MegaArgs *args, cudaStream_t stream);
size_t m3_attn_qk_pages_bytes(int heads);
size_t m3_attn_wo_pages_bytes(int heads);
int m3_indexer_init(int device);
int m3_launch_indexer(const m3::MegaArgs *args, cudaStream_t stream);
size_t m3_indexer_pages_bytes();
}

namespace {

constexpr const char *kStateCapsule = "high_tps_rank_state";

struct RankState {
  int rank = 0, world = 0, device = 0, heads = 0;
  void *arena_map = nullptr;        // own fabric mapping
  void *peer_maps[m3::kWorld] = {}; // imported peers (nullptr for self)
  uint8_t *peers[m3::kWorld] = {};
  bool closed = false;
  int64_t cache_capacity = 0;
  size_t arena_bytes = m3::arena::kArenaBytes;
  uint64_t idx_scores_off = m3::arena::kIdxScores;
  int idx_score_stride = m3::kIdxInlineScoreBlocks;
  int idx_lookahead = 0;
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
const void *dptr(const torch::Tensor &t) { return t.data_ptr(); }

void check_tensor(const torch::Tensor &t, const char *name, torch::ScalarType dtype,
                  const std::vector<int64_t> &shape, int device) {
  TORCH_CHECK(t.is_cuda() && t.device().index() == device, name, " must live on cuda:", device);
  TORCH_CHECK(t.scalar_type() == dtype, name, " has dtype ", t.scalar_type(), "; expected ", dtype);
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
  TORCH_CHECK(t.sizes() == torch::IntArrayRef(shape), name, " has shape ", t.sizes(), "; expected ",
              torch::IntArrayRef(shape));
}
torch::Tensor keep(const torch::Tensor &t) { return t.detach().clone(); }

RankState *get_state(const py::dict &state) {
  TORCH_CHECK(!state["closed"].cast<bool>(), "state is closed");
  auto *rs = static_cast<RankState *>(state["handle"].cast<py::capsule>().get_pointer());
  TORCH_CHECK(rs != nullptr && !rs->closed, "state is closed");
  return rs;
}

RankState *begin_plan(int64_t rank, int64_t world_size, int64_t device_index,
                      int64_t cache_capacity) {
  TORCH_CHECK(world_size == m3::kWorld, "this layer requires the full 16-rank group");
  TORCH_CHECK(rank >= 0 && rank < m3::kWorld, "rank must be in [0, 16)");
  TORCH_CHECK(cache_capacity >= m3::kQ,
              "cache_capacity must hold at least one draft step (one row)");
  check_cuda(cudaSetDevice(int(device_index)), "cudaSetDevice");
  auto *rs = new RankState;
  rs->rank = int(rank);
  rs->world = int(world_size);
  rs->device = int(device_index);
  rs->heads = rank == 0 ? m3::kIdxHeads : m3::heads_of_rank(int(rank));
  rs->cache_capacity = cache_capacity;
  // Rank 0 sizes its private score image from the cache capacity; the image grows past the fixed
  // arena when the row of block scores exceeds the inline capacity.
  const int64_t score_blocks = (cache_capacity + m3::kBlockTokens - 1) / m3::kBlockTokens;
  const int64_t score_stride =
      (score_blocks + 7) & ~int64_t(7); // 16-byte-safe row tail (8 blocks = 32 B)
  if (score_stride > std::numeric_limits<int>::max())
    fail("score row stride exceeds the CUDA ABI");
  if (score_stride > m3::kIdxInlineScoreBlocks) {
    rs->idx_scores_off = m3::arena::kArenaBytes;
    rs->idx_score_stride = int(score_stride);
    const uint64_t score_bytes = uint64_t(m3::kQ) * uint64_t(score_stride) * sizeof(uint32_t);
    if (score_bytes > std::numeric_limits<size_t>::max() - m3::arena::kArenaBytes)
      fail("score arena size overflow");
    if (rank == 0)
      rs->arena_bytes = m3::arena::kArenaBytes + size_t(score_bytes);
  }
  return rs;
}

// Create the local arena, exchange fabric handles on the default torch.distributed group, import
// every peer, and return the opaque state dict. Collective: all 16 ranks must call it together.
py::dict finish_plan(RankState *rs, py::dict tensors, cudaStream_t stream) {
  check_cuda(cudaStreamSynchronize(stream), "weight preparation");
  const int init_rc = rs->rank == 0 ? m3_indexer_init(rs->device) : m3_attn_init(rs->device);
  if (init_rc)
    fail(std::string(rs->rank == 0 ? "indexer" : "attention") +
         " kernel cannot be co-resident: this device must expose at least 152 SMs with the "
         "required shared memory");

  py::module dist = py::module::import("torch.distributed");
  const int hs = m3_fabric_handle_size();
  std::string handle(hs, '\0');
  size_t mapped = 0;
  std::string err;
  if (m3_fabric_create(rs->device, rs->arena_bytes, &rs->arena_map, handle.data(), &mapped))
    err = m3_fabric_error();
  py::list gathered(rs->world);
  for (int i = 0; i < rs->world; ++i)
    gathered[i] = py::none();
  dist.attr("all_gather_object")(gathered,
                                 py::make_tuple(py::bytes(handle), py::int_(mapped), py::str(err)));
  for (int r = 0; r < rs->world; ++r) {
    py::tuple m = gathered[r].cast<py::tuple>();
    const std::string e = m[2].cast<std::string>();
    if (!e.empty())
      fail("arena allocation failed on rank " + std::to_string(r) + ": " + e);
  }
  std::string import_error;
  for (int r = 0; r < rs->world; ++r) {
    if (r == rs->rank) {
      rs->peers[r] = static_cast<uint8_t *>(m3_fabric_address(rs->arena_map));
      continue;
    }
    py::tuple m = gathered[r].cast<py::tuple>();
    const std::string h = m[0].cast<std::string>();
    if (m3_fabric_import(rs->device, h.data(), m[1].cast<size_t>(), &rs->peer_maps[r])) {
      import_error = std::string("peer ") + std::to_string(r) + ": " + m3_fabric_error();
      break;
    }
    rs->peers[r] = static_cast<uint8_t *>(m3_fabric_address(rs->peer_maps[r]));
  }
  py::list errs(rs->world);
  for (int i = 0; i < rs->world; ++i)
    errs[i] = py::none();
  dist.attr("all_gather_object")(errs, import_error.empty() ? py::object(py::none())
                                                            : py::object(py::str(import_error)));
  for (int r = 0; r < rs->world; ++r)
    if (!errs[r].is_none())
      fail("fabric import failed: " + errs[r].cast<std::string>());
  dist.attr("barrier")();

  py::dict state;
  state["handle"] = py::capsule(rs, kStateCapsule);
  state["tensors"] = tensors;
  state["closed"] = false;
  int64_t retained = 0;
  for (auto item : tensors) {
    const auto t = item.second.cast<torch::Tensor>();
    retained += t.numel() * t.element_size();
  }
  state["retained_bytes"] = retained;
  state["arena_bytes"] = int64_t(mapped);
  return state;
}

py::dict plan_indexer(int64_t rank, int64_t world_size, int64_t device_index,
                      int64_t cache_capacity, const torch::Tensor &input_gamma,
                      const torch::Tensor &idx_wq, const torch::Tensor &idx_wq_scales,
                      const torch::Tensor &idx_wk, const torch::Tensor &idx_wk_scales,
                      const torch::Tensor &idx_q_gamma, const torch::Tensor &idx_k_gamma,
                      const torch::Tensor &idx_compress_query, int64_t idx_lookahead) {
  TORCH_CHECK(rank == 0, "plan_indexer is the rank-0 role");
  RankState *rs = begin_plan(rank, world_size, device_index, cache_capacity);
  const int device = rs->device;
  check_tensor(input_gamma, "input_gamma", torch::kBFloat16, {m3::kH}, device);
  check_tensor(idx_wq, "idx_wq", torch::kUInt8, {m3::kIdxHeads * m3::kIdxDim, m3::kH}, device);
  check_tensor(idx_wq_scales, "idx_wq_scales", torch::kUInt8, {m3::kIdxHeads * m3::kIdxDim, m3::kG},
               device);
  check_tensor(idx_wk, "idx_wk", torch::kUInt8, {m3::kIdxDim, m3::kH}, device);
  check_tensor(idx_wk_scales, "idx_wk_scales", torch::kUInt8, {m3::kIdxDim, m3::kG}, device);
  check_tensor(idx_q_gamma, "idx_q_gamma", torch::kBFloat16, {m3::kIdxDim}, device);
  check_tensor(idx_k_gamma, "idx_k_gamma", torch::kBFloat16, {m3::kIdxDim}, device);
  check_tensor(idx_compress_query, "idx_compress_query", torch::kBFloat16, {m3::kIdxDim}, device);
  TORCH_CHECK(idx_lookahead == 0 || idx_lookahead == 1, "idx_lookahead must be 0 or 1");
  rs->idx_lookahead = int(idx_lookahead);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(device).stream();

  py::dict t;
  auto payload =
      torch::cat({idx_wq.reshape({-1, m3::kH}), idx_wk.reshape({-1, m3::kH})}).contiguous();
  auto scales =
      torch::cat({idx_wq_scales.reshape({-1, m3::kG}), idx_wk_scales.reshape({-1, m3::kG})})
          .contiguous();
  TORCH_CHECK(payload.size(0) == m3::kIdxRows, "indexer rows");
  auto pages = u8(int64_t(m3_indexer_pages_bytes()), device);
  const int rc =
      m3_pack_mxfp8_pages(dptr(payload), dptr(scales), m3::kIdxRows, m3::kH, m3::kIdxProjRowsPerCta,
                          m3::kProjPageK, 0, pages.data_ptr(), stream);
  if (rc)
    fail("indexer page packing failed rc=" + std::to_string(rc));
  t["qk_pages"] = pages;
  t["input_gamma"] = keep(input_gamma);
  t["q_gamma"] = keep(idx_q_gamma);
  t["k_gamma"] = keep(idx_k_gamma);
  t["idx_compress_query"] = keep(idx_compress_query);
  return finish_plan(rs, t, stream);
}

py::dict plan_attention(int64_t rank, int64_t world_size, int64_t device_index,
                        int64_t cache_capacity, const torch::Tensor &input_gamma,
                        const torch::Tensor &q_gamma, const torch::Tensor &k_gamma,
                        const torch::Tensor &wq, const torch::Tensor &wq_scales,
                        const torch::Tensor &wk, const torch::Tensor &wk_scales,
                        const torch::Tensor &wo, const torch::Tensor &wo_scales) {
  TORCH_CHECK(rank >= 1 && rank < m3::kWorld, "plan_attention is the role of ranks 1..15");
  RankState *rs = begin_plan(rank, world_size, device_index, cache_capacity);
  const int device = rs->device;
  const int H = rs->heads;
  check_tensor(input_gamma, "input_gamma", torch::kBFloat16, {m3::kH}, device);
  check_tensor(q_gamma, "q_gamma", torch::kBFloat16, {m3::kD}, device);
  check_tensor(k_gamma, "k_gamma", torch::kBFloat16, {m3::kD}, device);
  check_tensor(wq, "wq", torch::kUInt8, {int64_t(H) * m3::kD, m3::kH}, device);
  check_tensor(wq_scales, "wq_scales", torch::kUInt8, {int64_t(H) * m3::kD, m3::kG}, device);
  check_tensor(wk, "wk", torch::kUInt8, {m3::kD, m3::kH}, device);
  check_tensor(wk_scales, "wk_scales", torch::kUInt8, {m3::kD, m3::kG}, device);
  check_tensor(wo, "wo", torch::kUInt8, {m3::kH, int64_t(H) * m3::kV}, device);
  check_tensor(wo_scales, "wo_scales", torch::kUInt8, {m3::kH, int64_t(H) * m3::kV / 32}, device);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(device).stream();

  py::dict t;
  auto payload = torch::cat({wq.reshape({-1, m3::kH}), wk.reshape({-1, m3::kH})}).contiguous();
  auto scales =
      torch::cat({wq_scales.reshape({-1, m3::kG}), wk_scales.reshape({-1, m3::kG})}).contiguous();
  auto qk_pages = u8(int64_t(m3_attn_qk_pages_bytes(H)), device);
  int rc = m3_pack_mxfp8_pages(dptr(payload), dptr(scales), H * m3::kD + m3::kD, m3::kH,
                               m3::kQkRowsPerPage, m3::kProjPageK, 0, qk_pages.data_ptr(), stream);
  if (rc)
    fail("attention qk page packing failed rc=" + std::to_string(rc));
  auto wo_pages = u8(int64_t(m3_attn_wo_pages_bytes(H)), device);
  rc = m3_pack_mxfp8_pages(dptr(wo), dptr(wo_scales), m3::kH, H * m3::kV, 16, H * m3::kV, 0,
                           wo_pages.data_ptr(), stream);
  if (rc)
    fail("attention wo page packing failed rc=" + std::to_string(rc));
  t["qk_pages"] = qk_pages;
  t["wo_pages"] = wo_pages;
  t["input_gamma"] = keep(input_gamma);
  t["q_gamma"] = keep(q_gamma);
  t["k_gamma"] = keep(k_gamma);
  return finish_plan(rs, t, stream);
}

// One draft step on the current stream: no host-device synchronization, no device allocation, no
// helper stream. `past` is a Python int or an int32 [1] device tensor (see the resolution below).
// The launch helpers select the kernel images from the argument block.
void run(const py::dict &state, const py::object &past, const std::optional<int64_t> &past_max,
         const torch::Tensor &x, const torch::Tensor &residual, const torch::Tensor &positions,
         const torch::Tensor &rope, const std::optional<torch::Tensor> &cache,
         const std::optional<torch::Tensor> &idx_cache,
         const std::optional<torch::Tensor> &idx_cache_scales, int64_t idx_force_begin,
         int64_t idx_force_end, const torch::Tensor &attn_out, const torch::Tensor &residual_out,
         const std::optional<torch::Tensor> &xq, const std::optional<torch::Tensor> &xq_scales,
         const std::optional<torch::Tensor> &idx_tail, const std::optional<torch::Tensor> &x_idx,
         const std::optional<torch::Tensor> &xq_idx,
         const std::optional<torch::Tensor> &xq_idx_scales) {
  RankState *rs = get_state(state);
  const int device = rs->device;
  py::dict t = state["tensors"].cast<py::dict>();
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(device).stream();

  // `past`: a Python int (value form; a captured graph replays the same value) or an int32 [1] CUDA
  // tensor on this device (device form; the kernels read P at launch, so one captured graph serves
  // every value a preceding kernel writes). The tensor form requires `past_max`, the upper bound of
  // the device value: it is checked against the cache capacity and selects the indexer image (the
  // wave-band predicates are monotone in P, so the image chosen at past_max is valid for every
  // P <= past_max). The device form requires 0 <= *past <= past_max at every launch.
  int64_t past_bound = 0;
  const int32_t *past_dev = nullptr;
  if (THPVariable_Check(past.ptr())) { // at::Tensor has a custom caster:
                                       // py::isinstance<torch::Tensor> is always false
    TORCH_CHECK(past_max.has_value(), "past_max is required when past is a device tensor");
    const auto past_t = past.cast<torch::Tensor>();
    check_tensor(past_t, "past", torch::kInt32, {1}, device);
    past_dev = static_cast<const int32_t *>(past_t.data_ptr());
    past_bound = *past_max;
  } else {
    TORCH_CHECK(!past_max.has_value(), "past_max applies only to the device-tensor form of past");
    past_bound = past.cast<int64_t>();
  }
  TORCH_CHECK(past_bound >= 0 && past_bound + m3::kQ <= rs->cache_capacity,
              "past (past_max in the tensor form) must be nonnegative and leave one writable cache "
              "row (past + 1 <= cache_capacity)");
  TORCH_CHECK(idx_force_begin >= 0 && idx_force_end >= 1 &&
                  idx_force_begin + idx_force_end <= m3::kTopK,
              "idx_force_begin >= 0, idx_force_end >= 1 and their sum must be at most 128");
  check_tensor(x, "x", torch::kBFloat16, {m3::kQ, m3::kH}, device);
  check_tensor(residual, "residual", torch::kBFloat16, {m3::kQ, m3::kH}, device);
  check_tensor(positions, "positions", torch::kInt64, {m3::kQ}, device);
  TORCH_CHECK(rope.is_cuda() && rope.device().index() == device &&
                  rope.scalar_type() == torch::kFloat32 && rope.is_contiguous() &&
                  rope.dim() == 2 && rope.size(0) >= 1 && rope.size(1) == m3::kR,
              "rope must be a contiguous FP32 [rows, 64] table on cuda:", device);
  check_tensor(attn_out, "attn_out", torch::kBFloat16, {m3::kQ, m3::kH}, device);
  check_tensor(residual_out, "residual_out", torch::kBFloat16, {m3::kQ, m3::kH}, device);
  TORCH_CHECK(xq.has_value() == xq_scales.has_value(), "xq and xq_scales must be passed together");
  if (xq.has_value()) {
    check_tensor(*xq, "xq", torch::kUInt8, {m3::kQ, m3::kH}, device);
    check_tensor(*xq_scales, "xq_scales", torch::kUInt8, {m3::kQ, m3::kG}, device);
  }
  TORCH_CHECK(xq_idx.has_value() == xq_idx_scales.has_value(),
              "xq_idx and xq_idx_scales must be passed together");
  if (xq_idx.has_value()) {
    check_tensor(*xq_idx, "xq_idx", torch::kUInt8, {m3::kQ, m3::kH}, device);
    check_tensor(*xq_idx_scales, "xq_idx_scales", torch::kUInt8, {m3::kQ, m3::kG}, device);
  }
  if (x_idx.has_value())
    check_tensor(*x_idx, "x_idx", torch::kBFloat16, {m3::kQ, m3::kH}, device);
  if (rs->rank == 0) {
    TORCH_CHECK(!cache.has_value(), "rank 0 (indexer) does not take cache");
    TORCH_CHECK(idx_cache.has_value() && idx_cache_scales.has_value(),
                "rank 0 (indexer) requires idx_cache and idx_cache_scales");
    check_tensor(*idx_cache, "idx_cache", torch::kUInt8,
                 {m3::idx_compact_blocks(rs->cache_capacity), m3::kIdxCentroids, m3::kIdxDim / 2},
                 device);
    check_tensor(*idx_cache_scales, "idx_cache_scales", torch::kUInt8,
                 {m3::idx_compact_blocks(rs->cache_capacity), m3::kIdxCentroids, m3::kIdxDim / 16},
                 device);
  } else {
    TORCH_CHECK(cache.has_value(), "ranks 1..15 (attention) require cache");
    TORCH_CHECK(!idx_cache.has_value() && !idx_cache_scales.has_value(),
                "ranks 1..15 (attention) do not take idx_cache or idx_cache_scales");
    check_tensor(*cache, "cache", torch::kUInt8, {rs->cache_capacity, 1, m3::kD}, device);
  }

  if (rs->rank == 0) {
    TORCH_CHECK(idx_tail.has_value(), "rank 0 requires idx_tail");
    check_tensor(*idx_tail, "idx_tail", torch::kBFloat16, {m3::kIdxRingSlots32, m3::kIdxDim},
                 device);
    TORCH_CHECK(!rs->idx_lookahead || x_idx.has_value(), "lookahead requires x_idx");
  } else {
    TORCH_CHECK(!idx_tail.has_value(), "attention ranks do not take idx_tail");
  }
  m3::MegaArgs a{};
  a.rank = rs->rank;
  a.heads = rs->heads;
  a.past = int(past_bound);
  a.past_dev = past_dev;
  a.launch_flags = 0u;
  for (int r = 0; r < m3::kWorld; ++r)
    a.peers[r] = rs->peers[r];
  a.softmax_scale = 1.0f / 16.0f; // D^-0.5, D = 256
  std::memcpy(&a.idx_score_scale, &m3::kIdxScoreScaleBits, sizeof(a.idx_score_scale));
  a.idx_q_eps = m3::kRmsNormEps;
  a.idx_k_eps = m3::kRmsNormEps;
  a.idx_force_begin = int(idx_force_begin);
  a.idx_force_end = int(idx_force_end);
  a.idx_scores_off = rs->idx_scores_off;
  a.idx_score_stride = rs->idx_score_stride;
  a.x = static_cast<const __nv_bfloat16 *>(x.data_ptr());
  a.x_idx = x_idx.has_value() ? static_cast<const __nv_bfloat16 *>(x_idx->data_ptr()) : a.x;
  a.residual = static_cast<const __nv_bfloat16 *>(residual.data_ptr());
  a.input_gamma = static_cast<const __nv_bfloat16 *>(tensor_of(t, "input_gamma").data_ptr());
  a.q_gamma = static_cast<const __nv_bfloat16 *>(tensor_of(t, "q_gamma").data_ptr());
  a.k_gamma = static_cast<const __nv_bfloat16 *>(tensor_of(t, "k_gamma").data_ptr());
  a.positions = static_cast<const int64_t *>(positions.data_ptr());
  a.rope = static_cast<const float *>(rope.data_ptr());
  if (rs->rank == 0) {
    a.cache = nullptr;
    a.idx_cache = static_cast<uint8_t *>(idx_cache->data_ptr());
    a.idx_cache_scales = static_cast<uint8_t *>(idx_cache_scales->data_ptr());
    a.idx_tail = static_cast<__nv_bfloat16 *>(idx_tail->data_ptr());
    a.idx_compress_query =
        static_cast<const __nv_bfloat16 *>(tensor_of(t, "idx_compress_query").data_ptr());
    a.idx_lookahead = rs->idx_lookahead;
    a.wo_pages = nullptr;
  } else {
    a.cache = static_cast<uint8_t *>(cache->data_ptr());
    a.idx_cache = nullptr;
    a.idx_cache_scales = nullptr;
    a.wo_pages = static_cast<const uint8_t *>(tensor_of(t, "wo_pages").data_ptr());
  }
  a.qk_pages = static_cast<const uint8_t *>(tensor_of(t, "qk_pages").data_ptr());
  a.attn_out = static_cast<__nv_bfloat16 *>(attn_out.data_ptr());
  a.attn_residual_out = static_cast<__nv_bfloat16 *>(residual_out.data_ptr());
  a.xq_out = xq.has_value() ? static_cast<uint8_t *>(xq->data_ptr()) : nullptr;
  a.xq_scales_out = xq_scales.has_value() ? static_cast<uint8_t *>(xq_scales->data_ptr()) : nullptr;
  a.xq_idx_out = xq_idx.has_value() ? static_cast<uint8_t *>(xq_idx->data_ptr()) : nullptr;
  a.xq_idx_scales_out =
      xq_idx_scales.has_value() ? static_cast<uint8_t *>(xq_idx_scales->data_ptr()) : nullptr;

  if (rs->rank == 0) {
    // Rank 0: the persistent indexer kernel, then its output-exchange kernel as a programmatic
    // dependent launch on the same stream (both inside m3_launch_indexer).
    const int rc = m3_launch_indexer(&a, stream);
    if (rc)
      fail(std::string("indexer launch failed: ") + cudaGetErrorString(cudaError_t(rc)));
    return;
  }
  // Ranks 1..15: one persistent attention kernel. It performs every operand transfer itself and
  // includes the output-exchange receive, so it starts as a full stream dependency (no prefetch
  // roots, no helper stream, launch_flags = 0) and completes every public output of this rank.
  a.launch_flags = 0u;
  const int rc = m3_launch_attn(&a, stream);
  if (rc)
    fail(std::string("attention launch failed: ") + cudaGetErrorString(cudaError_t(rc)));
}

// Collective: every rank stops touching peer memory (barrier), unmaps the imported peers, then
// (second barrier) releases its own arena. Idempotent.
void close_state(const py::dict &state) {
  if (state["closed"].cast<bool>())
    return;
  state["closed"] = true;
  auto *rs = static_cast<RankState *>(state["handle"].cast<py::capsule>().get_pointer());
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
  m.def("plan_indexer", &plan_indexer);
  m.def("plan_attention", &plan_attention);
  m.def("run", &run);
  m.def("close", &close_state);
}
