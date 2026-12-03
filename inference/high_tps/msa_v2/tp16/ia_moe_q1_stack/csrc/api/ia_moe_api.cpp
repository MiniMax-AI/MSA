#include "ia_m3_abi.h"
#include "moe_m3_abi.h"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>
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
int m3_pack_mxfp8_pages(const void *payload, const void *scales, int rows, int K, int rows_per_page, int k_per_page,
                        int mode, void *out, cudaStream_t stream);
int m3_attn_init(int device);
int m3_launch_attn(const m3ia::MegaArgs *args, cudaStream_t stream);
size_t m3_attn_qk_pages_bytes(int heads);
size_t m3_attn_wo_pages_bytes(int heads);
int m3_indexer_init(int device);
int m3_launch_indexer(const m3ia::MegaArgs *args, cudaStream_t stream);
size_t m3_indexer_pages_bytes();
int m3_moe_mxfp8_init(int device);
int m3_launch_moe_mxfp8(const m3moe::MoeArgsMx *args, cudaStream_t stream);
size_t m3_moe_mxfp8_router_pages_bytes();
size_t m3_moe_mxfp8_gu_pages_bytes();
size_t m3_moe_mxfp8_down_pages_bytes();
int m3_moe_mxfp8_pack_router(const void *router_bf16, void *router_pages, cudaStream_t stream);
int m3_pack_nvfp4_gu_pages(const void *payload, const void *scales, int perm_p, void *out, cudaStream_t stream);
int m3_pack_nvfp4_down_pages(const void *payload, const void *scales, int perm_p, void *out, cudaStream_t stream);
int m3_moe_mxfp8_pack_gu_slot(const void *payload, const void *scales, int slot, void *gu_pages, cudaStream_t stream);
int m3_moe_mxfp8_pack_down_slot(const void *payload, const void *scales, int slot, void *down_pages,
                                cudaStream_t stream);
}

namespace moe {
const uint8_t *arena_of(const py::dict &state);
} // namespace moe

static_assert(m3ia::moe_ag::kEpochMoe == m3moe::arena::kEpochMoe && m3ia::moe_ag::kInbox2 == m3moe::arena::kMoeInbox2 &&
                  m3ia::moe_ag::kNormStamp == m3moe::arena::kStamps + 4 * size_t(m3moe::norm_token_stamp(0)) &&
                  m3ia::moe_ag::kTokCap == m3moe::kAgTokCap && m3ia::moe_ag::kRecPerTok == m3moe::kMoeAgRecPerTok &&
                  m3ia::moe_ag::kRecStride == m3moe::kAgRecStride && m3ia::moe_ag::kRecPerPart == m3moe::kAgRecPerPage &&
                  m3ia::moe_ag::kRecElems == m3moe::kRecElems && m3ia::moe_ag::kParts == m3moe::kDownPagesPerSlice &&
                  m3ia::moe_ag::rec_off(3u, 5, 17) == m3moe::arena::moe_inbox2_off(3u, 5, 0, 17),
              "the attention kernel's view of the MoE all-gather records matches moe_m3_abi.h");

namespace ia {

constexpr const char *kStateCapsule = "high_tps_ia_rank_state";

// rank is the logical rank (0 = the indexer, 1.. = attention); logical rank l is process-group rank
// (l + index_rank) % world, and peers[] / peer_maps[] are indexed by logical rank.
struct RankState {
  int rank = 0, world = 0, device = 0, heads = 0, index_rank = 0;
  void *arena_map = nullptr;
  void *peer_maps[m3ia::kWorld] = {};
  uint8_t *peers[m3ia::kWorld] = {};
  bool closed = false;
  int64_t cache_capacity = 0;
  size_t arena_bytes = m3ia::arena::kArenaBytes;
  uint64_t idx_scores_off = m3ia::arena::kIdxScores;
  int idx_score_stride = m3ia::kIdxInlineScoreBlocks;
  int idx_lookahead = 0;
};

void fail(const std::string &s) { throw std::runtime_error(s); }
void check_cuda(cudaError_t e, const char *what) {
  if (e != cudaSuccess)
    fail(std::string(what) + ": " + cudaGetErrorString(e));
}
torch::Tensor u8(int64_t bytes, int device) {
  return torch::empty({bytes}, torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA, device));
}
torch::Tensor tensor_of(const py::dict &d, const char *name) { return d[name].cast<torch::Tensor>(); }
const void *dptr(const torch::Tensor &t) { return t.data_ptr(); }

void check_tensor(const torch::Tensor &t, const char *name, torch::ScalarType dtype, const std::vector<int64_t> &shape,
                  int device) {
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
// The rank's own IA arena of a layer state (its control lines are L2-prefetched by the previous MoE).
const uint8_t *arena_of(const py::dict &state) {
  RankState *rs = get_state(state);
  TORCH_CHECK(rs != nullptr && !rs->closed && rs->peers[rs->rank] != nullptr, "IA state has no arena");
  return rs->peers[rs->rank];
}

RankState *begin_plan(int64_t rank, int64_t world_size, int64_t index_rank, int64_t device_index,
                      int64_t cache_capacity) {
  TORCH_CHECK(world_size == m3ia::kWorld, "this layer requires the full 16-rank group");
  TORCH_CHECK(rank >= 0 && rank < m3ia::kWorld, "rank must be in [0, 16)");
  TORCH_CHECK(index_rank >= 0 && index_rank < m3ia::kWorld, "index_rank must be in [0, 16)");
  TORCH_CHECK(cache_capacity >= m3ia::kQ, "cache_capacity must hold at least one draft step (one row)");
  check_cuda(cudaSetDevice(int(device_index)), "cudaSetDevice");
  auto *rs = new RankState;
  rs->rank = int(rank);
  rs->world = int(world_size);
  rs->index_rank = int(index_rank);
  rs->device = int(device_index);
  rs->heads = rank == 0 ? m3ia::kIdxHeads : m3ia::heads_of_rank(int(rank));
  rs->cache_capacity = cache_capacity;

  const int64_t score_blocks = (cache_capacity + m3ia::kBlockTokens - 1) / m3ia::kBlockTokens;
  const int64_t score_stride = (score_blocks + 7) & ~int64_t(7);
  if (score_stride > std::numeric_limits<int>::max())
    fail("score row stride exceeds the CUDA ABI");
  if (score_stride > m3ia::kIdxInlineScoreBlocks) {
    rs->idx_scores_off = m3ia::arena::kArenaBytes;
    rs->idx_score_stride = int(score_stride);
    const uint64_t score_bytes = uint64_t(m3ia::kQ) * uint64_t(score_stride) * sizeof(uint32_t);
    if (score_bytes > std::numeric_limits<size_t>::max() - m3ia::arena::kArenaBytes)
      fail("score arena size overflow");
    if (rank == 0)
      rs->arena_bytes = m3ia::arena::kArenaBytes + size_t(score_bytes);
  }
  return rs;
}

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
  dist.attr("all_gather_object")(gathered, py::make_tuple(py::bytes(handle), py::int_(mapped), py::str(err)));
  for (int r = 0; r < rs->world; ++r) {
    py::tuple m = gathered[r].cast<py::tuple>();
    const std::string e = m[2].cast<std::string>();
    if (!e.empty())
      fail("arena allocation failed on rank " + std::to_string(r) + ": " + e);
  }
  std::string import_error;
  for (int l = 0; l < rs->world; ++l) {
    if (l == rs->rank) {
      rs->peers[l] = static_cast<uint8_t *>(m3_fabric_address(rs->arena_map));
      continue;
    }
    const int g = (l + rs->index_rank) % rs->world;
    py::tuple m = gathered[g].cast<py::tuple>();
    const std::string h = m[0].cast<std::string>();
    if (m3_fabric_import(rs->device, h.data(), m[1].cast<size_t>(), &rs->peer_maps[l])) {
      import_error = std::string("peer ") + std::to_string(g) + ": " + m3_fabric_error();
      break;
    }
    rs->peers[l] = static_cast<uint8_t *>(m3_fabric_address(rs->peer_maps[l]));
  }
  py::list errs(rs->world);
  for (int i = 0; i < rs->world; ++i)
    errs[i] = py::none();
  dist.attr("all_gather_object")(errs,
                                 import_error.empty() ? py::object(py::none()) : py::object(py::str(import_error)));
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

py::dict plan_indexer(int64_t rank, int64_t world_size, int64_t index_rank, int64_t device_index,
                      int64_t cache_capacity,
                      const torch::Tensor &input_gamma, const torch::Tensor &idx_wq, const torch::Tensor &idx_wq_scales,
                      const torch::Tensor &idx_wk, const torch::Tensor &idx_wk_scales, const torch::Tensor &idx_q_gamma,
                      const torch::Tensor &idx_k_gamma, const torch::Tensor &idx_compress_query,
                      int64_t idx_lookahead) {
  TORCH_CHECK(rank == 0, "plan_indexer is the role of logical rank 0");
  RankState *rs = begin_plan(rank, world_size, index_rank, device_index, cache_capacity);
  const int device = rs->device;
  check_tensor(input_gamma, "input_gamma", torch::kBFloat16, {m3ia::kH}, device);
  check_tensor(idx_wq, "idx_wq", torch::kUInt8, {m3ia::kIdxHeads * m3ia::kIdxDim, m3ia::kH}, device);
  check_tensor(idx_wq_scales, "idx_wq_scales", torch::kUInt8, {m3ia::kIdxHeads * m3ia::kIdxDim, m3ia::kG}, device);
  check_tensor(idx_wk, "idx_wk", torch::kUInt8, {m3ia::kIdxDim, m3ia::kH}, device);
  check_tensor(idx_wk_scales, "idx_wk_scales", torch::kUInt8, {m3ia::kIdxDim, m3ia::kG}, device);
  check_tensor(idx_q_gamma, "idx_q_gamma", torch::kBFloat16, {m3ia::kIdxDim}, device);
  check_tensor(idx_k_gamma, "idx_k_gamma", torch::kBFloat16, {m3ia::kIdxDim}, device);
  check_tensor(idx_compress_query, "idx_compress_query", torch::kBFloat16, {m3ia::kIdxDim}, device);
  TORCH_CHECK(idx_lookahead == 0 || idx_lookahead == 1, "idx_lookahead must be 0 or 1");
  rs->idx_lookahead = int(idx_lookahead);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(device).stream();

  py::dict t;
  auto payload = torch::cat({idx_wq.reshape({-1, m3ia::kH}), idx_wk.reshape({-1, m3ia::kH})}).contiguous();
  auto scales = torch::cat({idx_wq_scales.reshape({-1, m3ia::kG}), idx_wk_scales.reshape({-1, m3ia::kG})}).contiguous();
  TORCH_CHECK(payload.size(0) == m3ia::kIdxRows, "indexer rows");
  auto pages = u8(int64_t(m3_indexer_pages_bytes()), device);
  const int rc = m3_pack_mxfp8_pages(dptr(payload), dptr(scales), m3ia::kIdxRows, m3ia::kH, m3ia::kIdxProjRowsPerCta,
                                     m3ia::kProjPageK, 0, pages.data_ptr(), stream);
  if (rc)
    fail("indexer page packing failed rc=" + std::to_string(rc));
  t["qk_pages"] = pages;
  t["input_gamma"] = keep(input_gamma);
  t["q_gamma"] = keep(idx_q_gamma);
  t["k_gamma"] = keep(idx_k_gamma);
  t["idx_compress_query"] = keep(idx_compress_query);
  return finish_plan(rs, t, stream);
}

py::dict plan_attention(int64_t rank, int64_t world_size, int64_t index_rank, int64_t device_index,
                        int64_t cache_capacity,
                        const torch::Tensor &input_gamma, const torch::Tensor &q_gamma, const torch::Tensor &k_gamma,
                        const torch::Tensor &wq, const torch::Tensor &wq_scales, const torch::Tensor &wk,
                        const torch::Tensor &wk_scales, const torch::Tensor &wo, const torch::Tensor &wo_scales) {
  TORCH_CHECK(rank >= 1 && rank < m3ia::kWorld, "plan_attention is the role of logical ranks 1..15");
  RankState *rs = begin_plan(rank, world_size, index_rank, device_index, cache_capacity);
  const int device = rs->device;
  const int H = rs->heads;
  check_tensor(input_gamma, "input_gamma", torch::kBFloat16, {m3ia::kH}, device);
  check_tensor(q_gamma, "q_gamma", torch::kBFloat16, {m3ia::kD}, device);
  check_tensor(k_gamma, "k_gamma", torch::kBFloat16, {m3ia::kD}, device);
  check_tensor(wq, "wq", torch::kUInt8, {int64_t(H) * m3ia::kD, m3ia::kH}, device);
  check_tensor(wq_scales, "wq_scales", torch::kUInt8, {int64_t(H) * m3ia::kD, m3ia::kG}, device);
  check_tensor(wk, "wk", torch::kUInt8, {m3ia::kD, m3ia::kH}, device);
  check_tensor(wk_scales, "wk_scales", torch::kUInt8, {m3ia::kD, m3ia::kG}, device);
  check_tensor(wo, "wo", torch::kUInt8, {m3ia::kH, int64_t(H) * m3ia::kV}, device);
  check_tensor(wo_scales, "wo_scales", torch::kUInt8, {m3ia::kH, int64_t(H) * m3ia::kV / 32}, device);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(device).stream();

  py::dict t;
  auto payload = torch::cat({wq.reshape({-1, m3ia::kH}), wk.reshape({-1, m3ia::kH})}).contiguous();
  auto scales = torch::cat({wq_scales.reshape({-1, m3ia::kG}), wk_scales.reshape({-1, m3ia::kG})}).contiguous();
  auto qk_pages = u8(int64_t(m3_attn_qk_pages_bytes(H)), device);
  int rc = m3_pack_mxfp8_pages(dptr(payload), dptr(scales), H * m3ia::kD + m3ia::kD, m3ia::kH, m3ia::kQkRowsPerPage,
                               m3ia::kProjPageK, 0, qk_pages.data_ptr(), stream);
  if (rc)
    fail("attention qk page packing failed rc=" + std::to_string(rc));
  auto wo_pages = u8(int64_t(m3_attn_wo_pages_bytes(H)), device);
  rc = m3_pack_mxfp8_pages(dptr(wo), dptr(wo_scales), m3ia::kH, H * m3ia::kV, 16, H * m3ia::kV, 0, wo_pages.data_ptr(),
                           stream);
  if (rc)
    fail("attention wo page packing failed rc=" + std::to_string(rc));
  t["qk_pages"] = qk_pages;
  t["wo_pages"] = wo_pages;
  t["input_gamma"] = keep(input_gamma);
  t["q_gamma"] = keep(q_gamma);
  t["k_gamma"] = keep(k_gamma);
  return finish_plan(rs, t, stream);
}

void run(const py::dict &state, const py::object &past, const std::optional<int64_t> &past_max, const torch::Tensor &x,
         const torch::Tensor &residual, const torch::Tensor &positions, const torch::Tensor &rope,
         const std::optional<torch::Tensor> &cache, const std::optional<torch::Tensor> &idx_cache,
         const std::optional<torch::Tensor> &idx_cache_scales, int64_t idx_force_begin, int64_t idx_force_end,
         const torch::Tensor &attn_out, const torch::Tensor &residual_out, const std::optional<torch::Tensor> &idx_tail,
         const std::optional<torch::Tensor> &x_idx, int64_t launch_flags, const py::object &rest_state,
         int64_t ia_flags, const py::object &pf_state, const py::object &x_rec_moe, const py::object &pf2_state) {
  RankState *rs = get_state(state);
  const int device = rs->device;
  py::dict t = state["tensors"].cast<py::dict>();
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(device).stream();

  int64_t past_bound = 0;
  const int32_t *past_dev = nullptr;
  if (THPVariable_Check(past.ptr())) {

    TORCH_CHECK(past_max.has_value(), "past_max is required when past is a device tensor");
    const auto past_t = past.cast<torch::Tensor>();
    check_tensor(past_t, "past", torch::kInt32, {1}, device);
    past_dev = static_cast<const int32_t *>(past_t.data_ptr());
    past_bound = *past_max;
  } else {
    TORCH_CHECK(!past_max.has_value(), "past_max applies only to the device-tensor form of past");
    past_bound = past.cast<int64_t>();
  }
  TORCH_CHECK(past_bound >= 0 && past_bound + m3ia::kQ <= rs->cache_capacity,
              "past (past_max in the tensor form) must be nonnegative and leave one writable cache "
              "row (past + 1 <= cache_capacity)");
  TORCH_CHECK(idx_force_begin >= 0 && idx_force_end >= 1 && idx_force_begin + idx_force_end <= m3ia::kTopK,
              "idx_force_begin >= 0, idx_force_end >= 1 and their sum must be at most 128");
  check_tensor(x, "x", torch::kBFloat16, {m3ia::kQ, m3ia::kH}, device);
  check_tensor(residual, "residual", torch::kBFloat16, {m3ia::kQ, m3ia::kH}, device);
  check_tensor(positions, "positions", torch::kInt64, {m3ia::kQ}, device);
  TORCH_CHECK(rope.is_cuda() && rope.device().index() == device && rope.scalar_type() == torch::kFloat32 &&
                  rope.is_contiguous() && rope.dim() == 2 && rope.size(0) >= 1 && rope.size(1) == m3ia::kR,
              "rope must be a contiguous FP32 [rows, 64] table on cuda:", device);
  check_tensor(attn_out, "attn_out", torch::kBFloat16, {m3ia::kQ, m3ia::kH}, device);
  check_tensor(residual_out, "residual_out", torch::kBFloat16, {m3ia::kQ, m3ia::kH}, device);
  if (x_idx.has_value())
    check_tensor(*x_idx, "x_idx", torch::kBFloat16, {m3ia::kQ, m3ia::kH}, device);
  if (rs->rank == 0) {
    TORCH_CHECK(!cache.has_value(), "rank 0 (indexer) does not take cache");
    TORCH_CHECK(idx_cache.has_value() && idx_cache_scales.has_value(),
                "rank 0 (indexer) requires idx_cache and idx_cache_scales");
    check_tensor(*idx_cache, "idx_cache", torch::kUInt8,
                 {m3ia::idx_compact_blocks(rs->cache_capacity), m3ia::kIdxCentroids, m3ia::kIdxDim / 2}, device);
    check_tensor(*idx_cache_scales, "idx_cache_scales", torch::kUInt8,
                 {m3ia::idx_compact_blocks(rs->cache_capacity), m3ia::kIdxCentroids, m3ia::kIdxDim / 16}, device);
  } else {
    TORCH_CHECK(cache.has_value(), "ranks 1..15 (attention) require cache");
    TORCH_CHECK(!idx_cache.has_value() && !idx_cache_scales.has_value(),
                "ranks 1..15 (attention) do not take idx_cache or idx_cache_scales");
    check_tensor(*cache, "cache", torch::kUInt8, {rs->cache_capacity, 1, m3ia::kD}, device);
  }

  if (rs->rank == 0) {
    TORCH_CHECK(idx_tail.has_value(), "rank 0 requires idx_tail");
    check_tensor(*idx_tail, "idx_tail", torch::kBFloat16, {m3ia::kIdxRingSlots32, m3ia::kIdxDim}, device);
    TORCH_CHECK(!rs->idx_lookahead || x_idx.has_value(), "lookahead requires x_idx");
  } else {
    TORCH_CHECK(!idx_tail.has_value(), "attention ranks do not take idx_tail");
  }
  m3ia::MegaArgs a{};
  a.rank = rs->rank;
  a.heads = rs->heads;
  a.past = int(past_bound);
  a.past_dev = past_dev;
  a.launch_flags = uint32_t(launch_flags);
  for (int r = 0; r < m3ia::kWorld; ++r)
    a.peers[r] = rs->peers[r];
  a.softmax_scale = 1.0f / 16.0f;
  std::memcpy(&a.idx_score_scale, &m3ia::kIdxScoreScaleBits, sizeof(a.idx_score_scale));
  a.idx_q_eps = m3ia::kRmsNormEps;
  a.idx_k_eps = m3ia::kRmsNormEps;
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
    a.idx_compress_query = static_cast<const __nv_bfloat16 *>(tensor_of(t, "idx_compress_query").data_ptr());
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
  // Rank 0: `state` = index layer, `rest_state` (when given) = rest-NORM layer, else both this layer.
  a.ia_flags = uint32_t(ia_flags);
  a.rest_x = a.x;
  a.rest_residual = a.residual;
  a.rest_gamma = a.input_gamma;
  a.rest_res_out = a.attn_residual_out;
  a.rest_arena = rs->peers[rs->rank];
  if (!rest_state.is_none()) {
    const py::dict rd = rest_state.cast<py::dict>();
    RankState *rr = get_state(rd);
    TORCH_CHECK(rs->rank == 0 && rr->rank == 0 && rr->device == rs->device, "rest_state is a rank-0 layer state");
    a.rest_gamma = static_cast<const __nv_bfloat16 *>(tensor_of(rd["tensors"].cast<py::dict>(), "input_gamma").data_ptr());
    a.rest_arena = rr->peers[rr->rank];
  }
  // pf_state: the MoE that follows (router image, shared slot, cold lines L2-prefetched at the end of this kernel).
  a.pf_next = nullptr;
  a.pf_next_bytes = 0u;
  a.pf_sh[0] = a.pf_sh[1] = nullptr;
  a.pf_sh_bytes[0] = a.pf_sh_bytes[1] = 0u;
  for (int k = 0; k < 3; ++k) {
    a.pf_vec[k] = nullptr;
    a.pf_vec_bytes[k] = 0u;
  }
  if (!pf_state.is_none()) {
    const py::dict mt = pf_state.cast<py::dict>()["tensors"].cast<py::dict>();
    const auto pages = tensor_of(mt, "router_pages");
    TORCH_CHECK(pages.is_cuda() && pages.device().index() == device && pages.scalar_type() == torch::kUInt8 &&
                    pages.is_contiguous() && pages.numel() % 16 == 0 && pages.numel() < (int64_t(1) << 32),
                "pf_state router pages");
    a.pf_next = static_cast<const uint8_t *>(pages.data_ptr());
    a.pf_next_bytes = uint32_t(pages.numel());
    // Shared expert pages, GU slot (k = 0) and Down slot (k = 1): plan constants that the exiting CTAs of this IA
    // kernel L2-warm in 64 KiB chunks together with the router image, so the HBM reads of both slots are issued
    // ahead of the MoE's ROUTE (value-free: nothing is produced, consumed or ordered); the MoE kernel warms neither.
    const char *names[2] = {"gu_pages", "down_pages"};
    const char *sh_names[2] = {"sh_gu_pages", "sh_down_pages"};
    const size_t slot_bytes[2] = {m3moe::kGuExpertBytes, m3moe::kDownExpertBytes};
    // NVFP4 layer (plan receipt tag): the shared expert's MXFP8 pages are one slot of their own.
    const bool sh_own = pf_state.cast<py::dict>()["nvfp4"].cast<bool>();
    for (int k = 0; k < 2 && sh_own; ++k) {
      const auto w = tensor_of(mt, sh_names[k]);
      TORCH_CHECK(w.is_cuda() && w.device().index() == device && w.scalar_type() == torch::kUInt8 && w.is_contiguous() &&
                      size_t(w.numel()) == slot_bytes[k],
                  "pf_state shared expert pages");
      a.pf_sh[k] = static_cast<const uint8_t *>(w.data_ptr());
      a.pf_sh_bytes[k] = uint32_t(slot_bytes[k]);
    }
    for (int k = 0; k < 2 && !sh_own; ++k) {
      const auto w = tensor_of(mt, names[k]);
      TORCH_CHECK(w.is_cuda() && w.device().index() == device && w.scalar_type() == torch::kUInt8 && w.is_contiguous() &&
                      size_t(w.numel()) >= size_t(m3moe::kExpertSlots) * slot_bytes[k] && slot_bytes[k] % 16 == 0,
                  "pf_state expert pages");
      a.pf_sh[k] = static_cast<const uint8_t *>(w.data_ptr()) + size_t(m3moe::kSharedSlot) * slot_bytes[k];
      a.pf_sh_bytes[k] = uint32_t(slot_bytes[k]);
    }
    // ... and the small cold lines it reads first: norm weight, bias, its arena's control region.
    const auto nw = tensor_of(mt, "norm_weight"), bs = tensor_of(mt, "bias");
    TORCH_CHECK(nw.is_cuda() && nw.is_contiguous() && nw.nbytes() == size_t(m3moe::kH) * 2 && bs.is_cuda() &&
                    bs.is_contiguous() && bs.nbytes() == size_t(m3moe::kExperts) * 4,
                "pf_state norm weight / bias");
    a.pf_vec[0] = static_cast<const uint8_t *>(nw.data_ptr());
    a.pf_vec_bytes[0] = uint32_t(nw.nbytes());
    a.pf_vec[1] = static_cast<const uint8_t *>(bs.data_ptr());
    a.pf_vec_bytes[1] = uint32_t(bs.nbytes());
    a.pf_vec[2] = moe::arena_of(pf_state.cast<py::dict>());
    a.pf_vec_bytes[2] = uint32_t(m3moe::arena::kRouterPart + size_t(m3moe::arena::kRouterRecCopies) *
                                                                  m3moe::arena::kRouterRecCopyBytes);
  }
  TORCH_CHECK(rs->rank == 0 ? (a.ia_flags & m3ia::kIaIdsEarly) == 0u : (a.ia_flags & ~uint32_t(m3ia::kIaIdsEarly)) == 0u,
              "ia_flags: index / rest / exchange roles are rank 0's, kIaIdsEarly the attention ranks'");
  TORCH_CHECK(!(a.ia_flags & m3ia::kIaIdxAfterY) ||
                  (rs->idx_lookahead && !(a.ia_flags & m3ia::kIaNoIdx) && !x_rec_moe.is_none() && x_idx.has_value() &&
                   (a.launch_flags & m3ia::kLaunchPdlWait)),
              "kIaIdxAfterY: a deferred lookahead index whose x_idx is the Y row of the previous MoE (x_rec_moe)");
  // pf2_state (rank 0): the IA state whose index PROJ pages the next indexer kernel streams (L2-prefetched here).
  a.pf_next2 = nullptr;
  a.pf_next2_bytes = 0u;
  if (!pf2_state.is_none()) {
    TORCH_CHECK(rs->rank == 0, "pf2_state is a rank-0 (indexer) argument");
    const auto pages = tensor_of(pf2_state.cast<py::dict>()["tensors"].cast<py::dict>(), "qk_pages");
    TORCH_CHECK(pages.is_cuda() && pages.device().index() == device && pages.scalar_type() == torch::kUInt8 &&
                    pages.is_contiguous() && pages.numel() % 16 == 0 && pages.numel() < (int64_t(1) << 32),
                "pf2_state qk pages");
    a.pf_next2 = static_cast<const uint8_t *>(pages.data_ptr());
    a.pf_next2_bytes = uint32_t(pages.numel());
  }
  // x of this layer = the own slice of `x` + the all-gather records of this rank's previous-layer MoE (no TAIL).
  a.x_rec = nullptr;
  // Rank 0: interface.py passes it only when x is read solely by the publish NORM of a lookahead rest layer.
  if (!x_rec_moe.is_none())
    a.x_rec = moe::arena_of(x_rec_moe.cast<py::dict>());

  if (rs->rank == 0) {

    const int rc = m3_launch_indexer(&a, stream);
    if (rc)
      fail(std::string("indexer launch failed: ") + cudaGetErrorString(cudaError_t(rc)));
    return;
  }

  const int rc = m3_launch_attn(&a, stream);
  if (rc)
    fail(std::string("attention launch failed: ") + cudaGetErrorString(cudaError_t(rc)));
}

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
    for (int r = 0; r < m3ia::kWorld; ++r)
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

} // namespace ia

namespace moe {

constexpr const char *kStateCapsule = "high_tps_moe_rank_state";

// As in the IA state: rank is logical, logical rank l is process-group rank
// (l + index_rank) % world, and peers[] / peer_maps[] are indexed by logical rank.
struct RankState {
  int rank = 0, world = 0, device = 0, index_rank = 0;
  void *arena_map = nullptr;
  void *peer_maps[m3moe::kWorld] = {};
  uint8_t *peers[m3moe::kWorld] = {};
  bool closed = false;
};

void fail(const std::string &s) { throw std::runtime_error(s); }
void check_cuda(cudaError_t e, const char *what) {
  if (e != cudaSuccess)
    fail(std::string(what) + ": " + cudaGetErrorString(e));
}
torch::Tensor u8(int64_t bytes, int device) {
  return torch::empty({bytes}, torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA, device));
}
torch::Tensor tensor_of(const py::dict &d, const char *name) { return d[name].cast<torch::Tensor>(); }
py::dict map_arena(RankState *rs, py::dict state, py::dict t);
RankState *state_of(const py::dict &state) {
  return static_cast<RankState *>(state["handle"].cast<py::capsule>().get_pointer());
}
const uint8_t *arena_of(const py::dict &state) {
  TORCH_CHECK(!state["closed"].cast<bool>(), "MoE state already closed");
  const RankState *rs = state_of(state);
  TORCH_CHECK(rs != nullptr && !rs->closed && rs->peers[rs->rank] != nullptr, "MoE state has no arena");
  return rs->peers[rs->rank];
}
void check_tensor(const torch::Tensor &t, const char *name, torch::ScalarType dtype, torch::IntArrayRef shape,
                  int device) {
  TORCH_CHECK(t.is_cuda() && t.device().index() == device, name, " must live on cuda:", device);
  TORCH_CHECK(t.scalar_type() == dtype, name, " has dtype ", t.scalar_type(), "; expected ", dtype);
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
  TORCH_CHECK(t.sizes() == shape, name, " has shape ", t.sizes(), "; expected ", shape);
}

py::dict plan(int64_t rank, int64_t world_size, int64_t index_rank, int64_t device_index,
              const torch::Tensor &norm_weight,
              const torch::Tensor &router, const torch::Tensor &bias, const torch::Tensor &gate_up,
              const torch::Tensor &gate_up_scales, const torch::Tensor &down, const torch::Tensor &down_scales,
              const torch::Tensor &sh_gate_up, const torch::Tensor &sh_gate_up_scales, const torch::Tensor &sh_down,
              const torch::Tensor &sh_down_scales) {
  TORCH_CHECK(world_size == m3moe::kWorld, "this layer requires the full 16-rank group");
  TORCH_CHECK(rank >= 0 && rank < world_size, "rank out of range");
  const int device = int(device_index);
  check_cuda(cudaSetDevice(device), "cudaSetDevice");
  check_tensor(norm_weight, "norm_weight", torch::kBFloat16, {m3moe::kH}, device);
  check_tensor(router, "router", torch::kBFloat16, {m3moe::kExperts, m3moe::kH}, device);
  check_tensor(bias, "bias", torch::kFloat32, {m3moe::kExperts}, device);
  check_tensor(gate_up, "gate_up", torch::kUInt8, {m3moe::kExperts, m3moe::kRoutedGateUpRows, m3moe::kH}, device);
  check_tensor(gate_up_scales, "gate_up_scales", torch::kUInt8, {m3moe::kExperts, m3moe::kRoutedGateUpRows, m3moe::kG},
               device);
  check_tensor(down, "down", torch::kUInt8, {m3moe::kExperts, m3moe::kH, m3moe::kRoutedF}, device);
  check_tensor(down_scales, "down_scales", torch::kUInt8, {m3moe::kExperts, m3moe::kH, m3moe::kRoutedFGroups}, device);
  check_tensor(sh_gate_up, "sh_gate_up", torch::kUInt8, {m3moe::kSharedGateUpRows, m3moe::kH}, device);
  check_tensor(sh_gate_up_scales, "sh_gate_up_scales", torch::kUInt8, {m3moe::kSharedGateUpRows, m3moe::kG}, device);
  check_tensor(sh_down, "sh_down", torch::kUInt8, {m3moe::kH, m3moe::kSharedF}, device);
  check_tensor(sh_down_scales, "sh_down_scales", torch::kUInt8, {m3moe::kH, m3moe::kSharedFGroups}, device);

  TORCH_CHECK(index_rank >= 0 && index_rank < world_size, "index_rank must be in [0, world_size)");
  auto *rs = new RankState;
  rs->rank = int(rank);
  rs->world = int(world_size);
  rs->index_rank = int(index_rank);
  rs->device = device;
  py::dict state, t;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(device).stream();

  {
    auto router_pages = u8(int64_t(m3_moe_mxfp8_router_pages_bytes()), device);
    auto gu_pages = u8(int64_t(m3_moe_mxfp8_gu_pages_bytes()), device);
    auto down_pages = u8(int64_t(m3_moe_mxfp8_down_pages_bytes()), device);
    int rc = m3_moe_mxfp8_pack_router(router.data_ptr(), router_pages.data_ptr(), stream);
    const auto *gu_p = static_cast<const uint8_t *>(gate_up.data_ptr());
    const auto *gus_p = static_cast<const uint8_t *>(gate_up_scales.data_ptr());
    const auto *dn_p = static_cast<const uint8_t *>(down.data_ptr());
    const auto *dns_p = static_cast<const uint8_t *>(down_scales.data_ptr());
    for (int e = 0; e < m3moe::kExperts && !rc; ++e) {
      rc = m3_moe_mxfp8_pack_gu_slot(gu_p + size_t(e) * m3moe::kRoutedGateUpRows * m3moe::kH,
                                     gus_p + size_t(e) * m3moe::kRoutedGateUpRows * m3moe::kG, e, gu_pages.data_ptr(),
                                     stream);
      if (!rc)
        rc = m3_moe_mxfp8_pack_down_slot(dn_p + size_t(e) * m3moe::kH * m3moe::kRoutedF,
                                         dns_p + size_t(e) * m3moe::kH * m3moe::kRoutedFGroups, e,
                                         down_pages.data_ptr(), stream);
    }
    if (!rc)
      rc = m3_moe_mxfp8_pack_gu_slot(sh_gate_up.data_ptr(), sh_gate_up_scales.data_ptr(), m3moe::kSharedSlot,
                                     gu_pages.data_ptr(), stream);
    if (!rc)
      rc = m3_moe_mxfp8_pack_down_slot(sh_down.data_ptr(), sh_down_scales.data_ptr(), m3moe::kSharedSlot,
                                       down_pages.data_ptr(), stream);
    if (rc)
      fail("moe page packing failed rc=" + std::to_string(rc));
    t["router_pages"] = router_pages;
    t["gu_pages"] = gu_pages;
    t["down_pages"] = down_pages;

    t["norm_weight"] = norm_weight.detach().clone();
    t["bias"] = bias.detach().clone();
  }
  check_cuda(cudaStreamSynchronize(stream), "weight preparation");
  state["nvfp4"] = false;
  return map_arena(rs, state, t);
}

// Cross-rank arena of one planned layer (collective); state gets the handle and the retained tensors.
py::dict map_arena(RankState *rs, py::dict state, py::dict t) {
  const int device = rs->device;
  const int64_t rank = rs->rank, world_size = rs->world;
  if (m3_moe_mxfp8_init(device))
    fail("moe kernel cannot be co-resident: this device must expose at least 152 SMs with the "
         "required shared memory");

  py::module dist = py::module::import("torch.distributed");
  const int hs = m3_fabric_handle_size();
  std::string handle(hs, '\0');
  size_t mapped = 0;
  std::string err;
  if (m3_fabric_create(device, m3moe::arena::kArenaBytes, &rs->arena_map, handle.data(), &mapped))
    err = m3_fabric_error();
  py::list gathered(world_size);
  for (int i = 0; i < world_size; ++i)
    gathered[i] = py::none();
  dist.attr("all_gather_object")(gathered, py::make_tuple(py::bytes(handle), py::int_(mapped), py::str(err)));
  for (int r = 0; r < world_size; ++r) {
    py::tuple m = gathered[r].cast<py::tuple>();
    const std::string e = m[2].cast<std::string>();
    if (!e.empty())
      fail("arena allocation failed on rank " + std::to_string(r) + ": " + e);
  }
  std::string import_error;
  for (int l = 0; l < world_size; ++l) {
    if (l == rank) {
      rs->peers[l] = static_cast<uint8_t *>(m3_fabric_address(rs->arena_map));
      continue;
    }
    const int64_t g = (l + rs->index_rank) % world_size;
    py::tuple m = gathered[g].cast<py::tuple>();
    const std::string h = m[0].cast<std::string>();
    if (m3_fabric_import(device, h.data(), m[1].cast<size_t>(), &rs->peer_maps[l])) {
      import_error = std::string("peer ") + std::to_string(g) + ": " + m3_fabric_error();
      break;
    }
    rs->peers[l] = static_cast<uint8_t *>(m3_fabric_address(rs->peer_maps[l]));
  }
  py::list errs(world_size);
  for (int i = 0; i < world_size; ++i)
    errs[i] = py::none();
  dist.attr("all_gather_object")(errs,
                                 import_error.empty() ? py::object(py::none()) : py::object(py::str(import_error)));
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

// Sparse layer with NVFP4 routed experts (checkpoint-native codes and E4M3 block scales of 16, the per-expert
// gate_up / down global scales) and the MXFP8 shared expert.
py::dict plan_nvfp4(int64_t rank, int64_t world_size, int64_t index_rank, int64_t device_index,
                    const torch::Tensor &norm_weight, const torch::Tensor &router,
                    const torch::Tensor &bias, const torch::Tensor &gate_up_fp4,
                    const torch::Tensor &gate_up_fp4_scales, const torch::Tensor &down_fp4,
                    const torch::Tensor &down_fp4_scales, const torch::Tensor &gate_up_global,
                    const torch::Tensor &down_global, const torch::Tensor &down_input_global,
                    const torch::Tensor &sh_gate_up, const torch::Tensor &sh_gate_up_scales,
                    const torch::Tensor &sh_down, const torch::Tensor &sh_down_scales) {
  TORCH_CHECK(world_size == m3moe::kWorld, "this layer requires the full 16-rank group");
  TORCH_CHECK(rank >= 0 && rank < world_size, "rank out of range");
  const int device = int(device_index);
  check_cuda(cudaSetDevice(device), "cudaSetDevice");
  check_tensor(norm_weight, "norm_weight", torch::kBFloat16, {m3moe::kH}, device);
  check_tensor(router, "router", torch::kBFloat16, {m3moe::kExperts, m3moe::kH}, device);
  check_tensor(bias, "bias", torch::kFloat32, {m3moe::kExperts}, device);
  check_tensor(gate_up_fp4, "gate_up_fp4", torch::kUInt8, {m3moe::kExperts, m3moe::kRoutedGateUpRows, m3moe::kH / 2},
               device);
  check_tensor(gate_up_fp4_scales, "gate_up_fp4_scales", torch::kUInt8,
               {m3moe::kExperts, m3moe::kRoutedGateUpRows, m3moe::kG16}, device);
  check_tensor(down_fp4, "down_fp4", torch::kUInt8, {m3moe::kExperts, m3moe::kH, m3moe::kRoutedF / 2}, device);
  check_tensor(down_fp4_scales, "down_fp4_scales", torch::kUInt8, {m3moe::kExperts, m3moe::kH, m3moe::kRoutedFBlocks},
               device);
  check_tensor(gate_up_global, "gate_up_global", torch::kFloat32, {m3moe::kExperts}, device);
  check_tensor(down_global, "down_global", torch::kFloat32, {m3moe::kExperts}, device);
  check_tensor(down_input_global, "down_input_global", torch::kFloat32, {m3moe::kExperts}, device);
  check_tensor(sh_gate_up, "sh_gate_up", torch::kUInt8, {m3moe::kSharedGateUpRows, m3moe::kH}, device);
  check_tensor(sh_gate_up_scales, "sh_gate_up_scales", torch::kUInt8, {m3moe::kSharedGateUpRows, m3moe::kG}, device);
  check_tensor(sh_down, "sh_down", torch::kUInt8, {m3moe::kH, m3moe::kSharedF}, device);
  check_tensor(sh_down_scales, "sh_down_scales", torch::kUInt8, {m3moe::kH, m3moe::kSharedFGroups}, device);
  const auto check_global = [](const torch::Tensor &g, const char *gname) {
    // Positive and finite, with a finite FP32 reciprocal (the kernel uses RN(1 / scale)).
    const auto bad_mask = (g <= 0) | ~torch::isfinite(g) | ~torch::isfinite(torch::reciprocal(g));
    const auto bad = bad_mask.nonzero().flatten();
    TORCH_CHECK(bad.numel() == 0, gname, "[", bad[0].item<int64_t>(), "] = ", g[bad[0].item<int64_t>()].item<float>(),
                ": NVFP4 global scales must be positive and finite with a finite FP32 reciprocal");
  };
  check_global(gate_up_global, "gate_up_global");
  check_global(down_global, "down_global");
  auto gs = down_input_global.detach().cpu();
  const auto bad = ((gs <= 0) | ~torch::isfinite(gs)).nonzero().flatten();
  TORCH_CHECK(bad.numel() == 0, "down_input_global[", bad[0].item<int64_t>(),
              "] must be positive and finite");
  gs.masked_fill_(gs.eq(1.0f), 16.0f); // Older converters stored 1 for the FC2 input scale.
  const auto alpha2 = gs.reciprocal() * down_global.detach().cpu().reciprocal();

  TORCH_CHECK(index_rank >= 0 && index_rank < world_size, "index_rank must be in [0, world_size)");
  auto *rs = new RankState;
  rs->rank = int(rank);
  rs->world = int(world_size);
  rs->index_rank = int(index_rank);
  rs->device = device;
  py::dict state, t;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(device).stream();
  {
    auto router_pages = u8(int64_t(m3_moe_mxfp8_router_pages_bytes()), device);
    auto gu_pages = u8(int64_t(size_t(m3moe::kExperts) * m3moe::kGuExpert4Bytes), device);
    auto down_pages = u8(int64_t(size_t(m3moe::kExperts) * m3moe::kDownExpert4Bytes), device);
    auto sh_gu_pages = u8(int64_t(m3moe::kGuExpertBytes), device);
    auto sh_down_pages = u8(int64_t(m3moe::kDownExpertBytes), device);
    int rc = m3_moe_mxfp8_pack_router(router.data_ptr(), router_pages.data_ptr(), stream);
    const auto *gu_p = static_cast<const uint8_t *>(gate_up_fp4.data_ptr());
    const auto *gus_p = static_cast<const uint8_t *>(gate_up_fp4_scales.data_ptr());
    const auto *dn_p = static_cast<const uint8_t *>(down_fp4.data_ptr());
    const auto *dns_p = static_cast<const uint8_t *>(down_fp4_scales.data_ptr());
    for (int e = 0; e < m3moe::kExperts && !rc; ++e) {
      rc = m3_pack_nvfp4_gu_pages(gu_p + size_t(e) * m3moe::kRoutedGateUpRows * (m3moe::kH / 2),
                                  gus_p + size_t(e) * m3moe::kRoutedGateUpRows * m3moe::kG16,
                                  m3moe::kRoutedGuPagesPerWorker,
                                  static_cast<uint8_t *>(gu_pages.data_ptr()) + size_t(e) * m3moe::kGuExpert4Bytes,
                                  stream);
      if (!rc)
        rc = m3_pack_nvfp4_down_pages(dn_p + size_t(e) * m3moe::kH * (m3moe::kRoutedF / 2),
                                      dns_p + size_t(e) * m3moe::kH * m3moe::kRoutedFBlocks,
                                      m3moe::kRoutedDownPagesPerWorker,
                                      static_cast<uint8_t *>(down_pages.data_ptr()) + size_t(e) * m3moe::kDownExpert4Bytes,
                                      stream);
    }
    if (!rc)
      rc = m3_pack_mxfp8_pages(sh_gate_up.data_ptr(), sh_gate_up_scales.data_ptr(), m3moe::kRoutedGateUpRows, m3moe::kH,
                               16, m3moe::kGuPageK, 1, sh_gu_pages.data_ptr(), stream);
    if (!rc)
      rc = m3_pack_mxfp8_pages(sh_down.data_ptr(), sh_down_scales.data_ptr(), m3moe::kH, m3moe::kRoutedF,
                               m3moe::kDownRowsPerPage, m3moe::kRoutedF, 0, sh_down_pages.data_ptr(), stream);
    if (rc)
      fail("moe page packing failed rc=" + std::to_string(rc));
    t["router_pages"] = router_pages;
    t["gu_pages"] = gu_pages;
    t["down_pages"] = down_pages;
    t["sh_gu_pages"] = sh_gu_pages;
    t["sh_down_pages"] = sh_down_pages;
    t["g1"] = torch::reciprocal(gate_up_global).contiguous();
    t["down_input_global"] = gs.to(down_input_global.device());
    t["alpha2"] = alpha2.to(down_global.device());
    t["norm_weight"] = norm_weight.detach().clone();
    t["bias"] = bias.detach().clone();
  }
  check_cuda(cudaStreamSynchronize(stream), "weight preparation");
  state["nvfp4"] = true;
  return map_arena(rs, state, t);
}

void run(const py::dict &state, const torch::Tensor &attn_out, const torch::Tensor &residual,
         const torch::Tensor &hidden_states, const torch::Tensor &residual_out, const torch::Tensor &output,
         const torch::Tensor &route_ids, int64_t launch_flags, const py::object &pf_state, const py::object &past,
         const py::object &ids_state, const py::object &in_state) {
  TORCH_CHECK(!state["closed"].cast<bool>(), "MoE state already closed");
  auto *rs = state_of(state);
  const int device = rs->device;
  check_tensor(attn_out, "attn_out", torch::kBFloat16, {m3moe::kQ, m3moe::kH}, device);
  check_tensor(residual, "residual", torch::kBFloat16, {m3moe::kQ, m3moe::kH}, device);
  check_tensor(hidden_states, "hidden_states", torch::kBFloat16, {m3moe::kQ, m3moe::kH}, device);
  check_tensor(residual_out, "residual_out", torch::kBFloat16, {m3moe::kQ, m3moe::kH}, device);
  check_tensor(output, "output", torch::kBFloat16, {m3moe::kQ, m3moe::kH}, device);
  check_tensor(route_ids, "route_ids", torch::kInt32, {m3moe::kQ, m3moe::kTopExperts}, device);
  py::dict t = state["tensors"].cast<py::dict>();
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(device).stream();
  m3moe::MoeArgsMx m{};
  m.rank = rs->rank;
  m.launch_flags = uint32_t(launch_flags);
  for (int r = 0; r < m3moe::kWorld; ++r)
    m.peers[r] = rs->peers[r];
  m.attn_out = static_cast<const __nv_bfloat16 *>(attn_out.data_ptr());
  m.residual_in = static_cast<const __nv_bfloat16 *>(residual.data_ptr());
  m.norm_weight = static_cast<const __nv_bfloat16 *>(tensor_of(t, "norm_weight").data_ptr());
  m.bias = static_cast<const float *>(tensor_of(t, "bias").data_ptr());
  m.router_pages = static_cast<const uint8_t *>(tensor_of(t, "router_pages").data_ptr());
  m.gu_pages = static_cast<const uint8_t *>(tensor_of(t, "gu_pages").data_ptr());
  m.down_pages = static_cast<const uint8_t *>(tensor_of(t, "down_pages").data_ptr());
  m.hidden_states = static_cast<__nv_bfloat16 *>(hidden_states.data_ptr());
  m.residual_out = static_cast<__nv_bfloat16 *>(residual_out.data_ptr());
  m.output = static_cast<__nv_bfloat16 *>(output.data_ptr());
  m.route_ids = static_cast<int *>(route_ids.data_ptr());
  TORCH_CHECK(state.contains("nvfp4"), "MoE plan receipt carries no expert-format tag; re-plan with this version");
  if (state["nvfp4"].cast<bool>()) {
    m.sh_gu_pages = static_cast<const uint8_t *>(tensor_of(t, "sh_gu_pages").data_ptr());
    m.sh_down_pages = static_cast<const uint8_t *>(tensor_of(t, "sh_down_pages").data_ptr());
    m.g1 = static_cast<const float *>(tensor_of(t, "g1").data_ptr());
    m.down_input_global = tensor_of(t, "down_input_global").data_ptr<float>();
    m.alpha2 = tensor_of(t, "alpha2").data_ptr<float>();
    m.nvfp4 = 1;
  } else {
    m.sh_gu_pages = m.gu_pages + size_t(m3moe::kSharedSlot) * m3moe::kGuExpertBytes;
    m.sh_down_pages = m.down_pages + size_t(m3moe::kSharedSlot) * m3moe::kDownExpertBytes;
    m.g1 = m.down_input_global = m.alpha2 = nullptr;
    m.nvfp4 = 0;
  }
  // pf_state: the IA state of the next kernel (its QK / index projection pages are L2-prefetched after the expert work).
  m.pf_next = nullptr;
  m.pf_next_bytes = 0u;
  for (int k = 0; k < 4; ++k) {
    m.pf_vec[k] = nullptr;
    m.pf_vec_bytes[k] = 0u;
  }
  if (!pf_state.is_none()) {
    const auto pages = tensor_of(pf_state.cast<py::dict>()["tensors"].cast<py::dict>(), "qk_pages");
    TORCH_CHECK(pages.is_cuda() && pages.device().index() == device && pages.scalar_type() == torch::kUInt8 &&
                    pages.is_contiguous() && pages.numel() % 16 == 0 && pages.numel() < (int64_t(1) << 32),
                "pf_state qk pages");
    m.pf_next = static_cast<const uint8_t *>(pages.data_ptr());
    m.pf_next_bytes = uint32_t(pages.numel());
    // ... and the small cold lines it reads first: its input / q / k gammas and its arena's control region.
    const py::dict it = pf_state.cast<py::dict>()["tensors"].cast<py::dict>();
    const char *vecs[3] = {"input_gamma", "q_gamma", "k_gamma"};
    for (int k = 0; k < 3; ++k) {
      const auto v = tensor_of(it, vecs[k]);
      TORCH_CHECK(v.is_cuda() && v.device().index() == device && v.is_contiguous() && v.nbytes() % 16 == 0 &&
                      v.nbytes() > 0 && v.nbytes() <= size_t(65536),
                  "pf_state gamma");
      m.pf_vec[k] = static_cast<const uint8_t *>(v.data_ptr());
      m.pf_vec_bytes[k] = uint32_t(v.nbytes());
    }
    m.pf_vec[3] = ia::arena_of(pf_state.cast<py::dict>());
    m.pf_vec_bytes[3] = uint32_t(m3ia::arena::kStamps + 0x400);
  }
  // kLaunchPdlTrigger: the history (read on the device in the tensor form) decides the early release.
  m.past_dev = nullptr;
  m.past = 0;
  if (THPVariable_Check(past.ptr())) {
    const auto past_t = past.cast<torch::Tensor>();
    check_tensor(past_t, "past", torch::kInt32, {1}, device);
    m.past_dev = static_cast<const int32_t *>(past_t.data_ptr());
  } else {
    m.past = int(past.cast<int64_t>());
  }
  // Rank 0: release a pre-wait index kernel after the expert work whenever its history has a SCORE phase (> kTopK
  // compact blocks; scheduling only, the kernel's pre-wait reads are final or stamp-gated).
  m.early_min_blocks = rs->rank == 0 ? m3ia::kTopK + 1 : 0;
  // ids_state (rank 0): the index layer of the previous kernel (launched with kIaIdsDeferred); this MoE pushes its ids.
  m.ids_arena = nullptr;
  for (int r = 0; r < m3moe::kWorld; ++r)
    m.ids_peers[r] = nullptr;
  if (!ids_state.is_none()) {
    ia::RankState *is = ia::get_state(ids_state.cast<py::dict>());
    TORCH_CHECK(rs->rank == 0 && is->rank == 0 && is->device == device, "ids_state is a rank-0 index layer state");
    m.ids_arena = is->peers[is->rank];
    for (int r = 0; r < m3moe::kWorld; ++r)
      m.ids_peers[r] = is->peers[r];
  }
  // in_state (kLaunchInReady): the IA state of this layer (rank 0: the layer whose attn_out / residual this MoE reads):
  // its exchange receive writes the attn_out records, its residual writer arrives on kCntMoeIn.
  m.in_arena = nullptr;
  TORCH_CHECK(in_state.is_none() == !(m.launch_flags & m3moe::kLaunchInReady) &&
                  (in_state.is_none() || (m.launch_flags & m3moe::kLaunchPdlWait)),
              "in_state is passed exactly with kLaunchInReady, on a programmatic dependent");
  if (!in_state.is_none()) {
    ia::RankState *is = ia::get_state(in_state.cast<py::dict>());
    TORCH_CHECK(is->rank == rs->rank && is->device == device, "in_state is an IA state of this rank");
    m.in_arena = is->peers[is->rank];
  }
  const int rc = m3_launch_moe_mxfp8(&m, stream);
  if (rc)
    fail(std::string("MoE launch failed: ") + cudaGetErrorString(cudaError_t(rc)));
}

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
    for (int r = 0; r < m3moe::kWorld; ++r)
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

} // namespace moe

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("plan_indexer", &ia::plan_indexer);
  m.def("plan_attention", &ia::plan_attention);
  m.def("run_ia", &ia::run);
  m.def("close_ia", &ia::close_state);
  m.def("plan_moe", &moe::plan);
  m.def("plan_moe_nvfp4", &moe::plan_nvfp4);
  m.def("run_moe", &moe::run);
  m.def("close_moe", &moe::close_state);
}
