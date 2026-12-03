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
const char *m3ia_fabric_error();
int m3ia_fabric_handle_size();
int m3ia_fabric_create(int device, size_t bytes, void **out, void *handle_out, size_t *mapped_size);
int m3ia_fabric_import(int device, const void *handle, size_t size, void **out);
void *m3ia_fabric_address(void *mapping);
int m3ia_fabric_close(void *mapping);
int m3ia_pack_mxfp8_pages(const void *payload, const void *scales, int rows, int K,
                          int rows_per_page, int k_per_page, int mode, void *out,
                          cudaStream_t stream);
const char *m3moe_fabric_error();
int m3moe_fabric_handle_size();
int m3moe_fabric_create(int device, size_t bytes, void **out, void *handle_out,
                        size_t *mapped_size);
int m3moe_fabric_import(int device, const void *handle, size_t size, void **out);
void *m3moe_fabric_address(void *mapping);
int m3moe_fabric_close(void *mapping);
int iamoe_q8_init(int device);
int iamoe_q8_launch_ia(const m3ia::MegaArgs *ix, const m3ia::MegaArgs *ir, int flags, int chain_in,
                       cudaStream_t stream, const uint8_t *moe_ag, const m3moe::MoeArgsMx *cur_moe);
int iamoe_q8_launch_moe(const m3moe::MoeArgsMx *moe, int chain_out, const m3ia::MegaArgs *ix,
                        int idx_topk, cudaStream_t stream);
size_t iamoe_q8_attn_qk_pages_bytes(int heads);
size_t iamoe_q8_attn_wo_pages_bytes(int heads);
size_t iamoe_q8_indexer_pages_bytes();
size_t iamoe_q8_moe_router_pages_bytes();
size_t iamoe_q8_moe_gu_pages_bytes();
size_t iamoe_q8_moe_down_pages_bytes();
int iamoe_q8_moe_pack_router(const void *router_bf16, void *router_pages, cudaStream_t stream);
size_t iamoe_q8_moe_gu_pages4_bytes();
size_t iamoe_q8_moe_down_pages4_bytes();
size_t iamoe_q8_moe_shared_gu_bytes();
size_t iamoe_q8_moe_shared_down_bytes();
int iamoe_q8_moe_pack_gu4(const void *payload, const void *scales, void *gu_pages,
                          cudaStream_t stream);
int iamoe_q8_moe_pack_down4(const void *payload, const void *scales, int rank, void *down_pages,
                            cudaStream_t stream);
int iamoe_q8_moe_pack_shared(const void *gu, const void *gu_scales, const void *down,
                             const void *down_scales, void *sh_gu, void *sh_down,
                             cudaStream_t stream);
int iamoe_q8_moe_pack_gu(const void *payload, const void *scales, int n, int slot0, void *gu_pages,
                         cudaStream_t stream);
int iamoe_q8_moe_pack_down(const void *payload, const void *scales, int n, int slot0,
                           void *down_pages, cudaStream_t stream);
}

namespace ia {

constexpr const char *kStateCapsule = "high_tps_ia_rank_state";

// rank is the logical rank (0 = the indexer, 1.. = attention); logical rank l is process-group
// rank (l + index_rank) % world, and peers[] / peer_maps[] are indexed by logical rank.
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

RankState *begin_plan(int64_t rank, int64_t world_size, int64_t index_rank,
                      int64_t device_index, int64_t cache_capacity) {
  TORCH_CHECK(world_size == m3ia::kWorld, "this layer requires the full 16-rank group");
  TORCH_CHECK(rank >= 0 && rank < m3ia::kWorld, "rank must be in [0, 16)");
  TORCH_CHECK(index_rank >= 0 && index_rank < m3ia::kWorld, "index_rank must be in [0, 16)");
  TORCH_CHECK(cache_capacity >= m3ia::kQ,
              "cache_capacity must hold at least one decode call (8 rows)");
  const int64_t score_blocks = 1 + (cache_capacity - 1) / m3ia::kBlockTokens;
  const int64_t score_stride = (score_blocks + 7) & ~int64_t(7);
  if (score_stride > std::numeric_limits<int>::max())
    fail("score row stride exceeds the CUDA ABI");
  check_cuda(cudaSetDevice(int(device_index)), "cudaSetDevice");
  auto *rs = new RankState;
  rs->rank = int(rank);
  rs->world = int(world_size);
  rs->index_rank = int(index_rank);
  rs->device = int(device_index);
  rs->heads = rank == 0 ? m3ia::kIdxHeads : m3ia::heads_of_rank(int(rank));
  rs->cache_capacity = cache_capacity;

  if (score_stride > m3ia::kIdxLongMinBlocks) {
    rs->idx_scores_off = m3ia::arena::kArenaBytes;
    rs->idx_score_stride = int(score_stride);
    const uint64_t score_bytes = uint64_t(m3ia::kQ) * uint64_t(score_stride) * sizeof(uint32_t);
    const uint64_t sum_bytes =
        uint64_t(m3ia::kQ) * uint64_t(m3ia::idx_sum_stride(score_stride)) * sizeof(uint32_t);
    if (score_bytes + sum_bytes > std::numeric_limits<size_t>::max() - m3ia::arena::kArenaBytes)
      fail("score arena size overflow");
    // rank is the logical role after applying index_rank. Only the indexer owns score rows.
    if (rank == 0)
      rs->arena_bytes = m3ia::arena::kArenaBytes + size_t(score_bytes + sum_bytes);
  }
  return rs;
}

py::dict finish_plan(RankState *rs, py::dict tensors, cudaStream_t stream) {
  check_cuda(cudaStreamSynchronize(stream), "weight preparation");
  const int init_rc = iamoe_q8_init(rs->device);
  if (init_rc)
    fail(std::string("fused IA + MoE") +
         " kernel cannot be co-resident: this device must expose at least 152 SMs with the "
         "required shared memory");

  py::module dist = py::module::import("torch.distributed");
  const int hs = m3ia_fabric_handle_size();
  std::string handle(hs, '\0');
  size_t mapped = 0;
  std::string err;
  if (m3ia_fabric_create(rs->device, rs->arena_bytes, &rs->arena_map, handle.data(), &mapped))
    err = m3ia_fabric_error();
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
  for (int l = 0; l < rs->world; ++l) {
    if (l == rs->rank) {
      rs->peers[l] = static_cast<uint8_t *>(m3ia_fabric_address(rs->arena_map));
      continue;
    }
    const int g = (l + rs->index_rank) % rs->world;
    py::tuple m = gathered[g].cast<py::tuple>();
    const std::string h = m[0].cast<std::string>();
    if (m3ia_fabric_import(rs->device, h.data(), m[1].cast<size_t>(), &rs->peer_maps[l])) {
      import_error = std::string("peer ") + std::to_string(g) + ": " + m3ia_fabric_error();
      break;
    }
    rs->peers[l] = static_cast<uint8_t *>(m3ia_fabric_address(rs->peer_maps[l]));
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

py::dict plan_indexer(int64_t rank, int64_t world_size, int64_t index_rank, int64_t device_index,
                      int64_t cache_capacity, const torch::Tensor &input_gamma,
                      const torch::Tensor &idx_wq, const torch::Tensor &idx_wq_scales,
                      const torch::Tensor &idx_wk, const torch::Tensor &idx_wk_scales,
                      const torch::Tensor &idx_q_gamma, const torch::Tensor &idx_k_gamma,
                      const torch::Tensor &idx_compress_query, int64_t idx_lookahead) {
  TORCH_CHECK(rank == 0, "plan_indexer is the role of logical rank 0");
  RankState *rs = begin_plan(rank, world_size, index_rank, device_index, cache_capacity);
  const int device = rs->device;
  check_tensor(input_gamma, "input_gamma", torch::kBFloat16, {m3ia::kH}, device);
  check_tensor(idx_wq, "idx_wq", torch::kUInt8, {m3ia::kIdxHeads * m3ia::kIdxDim, m3ia::kH},
               device);
  check_tensor(idx_wq_scales, "idx_wq_scales", torch::kUInt8,
               {m3ia::kIdxHeads * m3ia::kIdxDim, m3ia::kG}, device);
  check_tensor(idx_wk, "idx_wk", torch::kUInt8, {m3ia::kIdxDim, m3ia::kH}, device);
  check_tensor(idx_wk_scales, "idx_wk_scales", torch::kUInt8, {m3ia::kIdxDim, m3ia::kG}, device);
  check_tensor(idx_q_gamma, "idx_q_gamma", torch::kBFloat16, {m3ia::kIdxDim}, device);
  check_tensor(idx_k_gamma, "idx_k_gamma", torch::kBFloat16, {m3ia::kIdxDim}, device);
  check_tensor(idx_compress_query, "idx_compress_query", torch::kBFloat16, {m3ia::kIdxDim}, device);
  TORCH_CHECK(idx_lookahead == 0 || idx_lookahead == 1, "idx_lookahead must be 0 or 1");
  rs->idx_lookahead = int(idx_lookahead);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(device).stream();

  py::dict t;
  auto payload =
      torch::cat({idx_wq.reshape({-1, m3ia::kH}), idx_wk.reshape({-1, m3ia::kH})}).contiguous();
  auto scales =
      torch::cat({idx_wq_scales.reshape({-1, m3ia::kG}), idx_wk_scales.reshape({-1, m3ia::kG})})
          .contiguous();
  TORCH_CHECK(payload.size(0) == m3ia::kIdxRows, "indexer rows");
  auto pages = u8(int64_t(iamoe_q8_indexer_pages_bytes()), device);
  const int rc = m3ia_pack_mxfp8_pages(dptr(payload), dptr(scales), m3ia::kIdxRows, m3ia::kH,
                                       m3ia::kIdxProjRowsPerCta, m3ia::kProjPageK, 0,
                                       pages.data_ptr(), stream);
  if (rc)
    fail("indexer page packing failed rc=" + std::to_string(rc));
  t["qk_pages"] = pages;
  t["input_gamma"] = keep(input_gamma);
  t["q_gamma"] = keep(idx_q_gamma);
  t["k_gamma"] = keep(idx_k_gamma);
  t["idx_compress_query"] = keep(idx_compress_query);
  return finish_plan(rs, t, stream);
}

py::dict plan_attention(int64_t rank, int64_t world_size, int64_t index_rank,
                        int64_t device_index,
                        int64_t cache_capacity, const torch::Tensor &input_gamma,
                        const torch::Tensor &q_gamma, const torch::Tensor &k_gamma,
                        const torch::Tensor &wq, const torch::Tensor &wq_scales,
                        const torch::Tensor &wk, const torch::Tensor &wk_scales,
                        const torch::Tensor &wo, const torch::Tensor &wo_scales) {
  TORCH_CHECK(rank >= 1 && rank < m3ia::kWorld,
              "plan_attention is the role of logical ranks 1..15");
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
  check_tensor(wo_scales, "wo_scales", torch::kUInt8, {m3ia::kH, int64_t(H) * m3ia::kV / 32},
               device);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(device).stream();

  py::dict t;
  auto payload = torch::cat({wq.reshape({-1, m3ia::kH}), wk.reshape({-1, m3ia::kH})}).contiguous();
  auto scales = torch::cat({wq_scales.reshape({-1, m3ia::kG}), wk_scales.reshape({-1, m3ia::kG})})
                    .contiguous();
  auto qk_pages = u8(int64_t(iamoe_q8_attn_qk_pages_bytes(H)), device);
  int rc =
      m3ia_pack_mxfp8_pages(dptr(payload), dptr(scales), H * m3ia::kD + m3ia::kD, m3ia::kH,
                            m3ia::kQkRowsPerPage, m3ia::kProjPageK, 3, qk_pages.data_ptr(), stream);
  if (rc)
    fail("attention qk page packing failed rc=" + std::to_string(rc));
  auto wo_pages = u8(int64_t(iamoe_q8_attn_wo_pages_bytes(H)), device);
  rc = m3ia_pack_mxfp8_pages(dptr(wo), dptr(wo_scales), m3ia::kH, H * m3ia::kV, 16, H * m3ia::kV, 3,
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

m3ia::MegaArgs
build_args(const py::dict &state, const py::object &past, const std::optional<int64_t> &past_max,
           const torch::Tensor &x, const torch::Tensor &residual, const torch::Tensor &positions,
           const torch::Tensor &rope, const std::optional<torch::Tensor> &cache,
           const std::optional<torch::Tensor> &idx_cache,
           const std::optional<torch::Tensor> &idx_cache_scales, int64_t idx_force_begin,
           int64_t idx_force_end, const torch::Tensor &attn_out, const torch::Tensor &residual_out,
           const std::optional<torch::Tensor> &idx_tail,
           const std::optional<torch::Tensor> &x_idx) {
  RankState *rs = get_state(state);
  const int device = rs->device;
  py::dict t = state["tensors"].cast<py::dict>();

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
              "past (past_max in the tensor form) must be nonnegative and leave eight writable "
              "cache rows (past + 8 <= cache_capacity)");
  TORCH_CHECK(idx_force_begin >= 0 && idx_force_end >= 1 &&
                  idx_force_begin + idx_force_end <= m3ia::kTopK,
              "idx_force_begin >= 0, idx_force_end >= 1 and their sum must be at most 128");
  check_tensor(x, "x", torch::kBFloat16, {m3ia::kQ, m3ia::kH}, device);
  check_tensor(residual, "residual", torch::kBFloat16, {m3ia::kQ, m3ia::kH}, device);
  check_tensor(positions, "positions", torch::kInt64, {m3ia::kQ}, device);
  TORCH_CHECK(rope.is_cuda() && rope.device().index() == device &&
                  rope.scalar_type() == torch::kFloat32 && rope.is_contiguous() &&
                  rope.dim() == 2 && rope.size(0) >= 1 && rope.size(1) == m3ia::kR,
              "rope must be a contiguous FP32 [rows, 64] table on cuda:", device);
  check_tensor(attn_out, "attn_out", torch::kBFloat16, {m3ia::kQ, m3ia::kH}, device);
  check_tensor(residual_out, "residual_out", torch::kBFloat16, {m3ia::kQ, m3ia::kH}, device);
  if (x_idx.has_value())
    check_tensor(*x_idx, "x_idx", torch::kBFloat16, {m3ia::kQ, m3ia::kH}, device);
  if (rs->rank == 0) {
    TORCH_CHECK(!cache.has_value(), "rank 0 (indexer) does not take cache");
    TORCH_CHECK(idx_cache.has_value() && idx_cache_scales.has_value(),
                "rank 0 (indexer) requires idx_cache and idx_cache_scales");
    check_tensor(
        *idx_cache, "idx_cache", torch::kUInt8,
        {m3ia::idx_compact_blocks(rs->cache_capacity), m3ia::kIdxCentroids, m3ia::kIdxDim / 2},
        device);
    check_tensor(
        *idx_cache_scales, "idx_cache_scales", torch::kUInt8,
        {m3ia::idx_compact_blocks(rs->cache_capacity), m3ia::kIdxCentroids, m3ia::kIdxDim / 16},
        device);
  } else {
    TORCH_CHECK(cache.has_value(), "ranks 1..15 (attention) require cache");
    TORCH_CHECK(!idx_cache.has_value() && !idx_cache_scales.has_value(),
                "ranks 1..15 (attention) do not take idx_cache or idx_cache_scales");
    check_tensor(*cache, "cache", torch::kUInt8, {rs->cache_capacity, 1, m3ia::kD}, device);
  }

  if (rs->rank == 0) {
    TORCH_CHECK(idx_tail.has_value(), "rank 0 requires idx_tail");
    check_tensor(*idx_tail, "idx_tail", torch::kBFloat16, {m3ia::kIdxRingSlots32, m3ia::kIdxDim},
                 device);
    TORCH_CHECK(!rs->idx_lookahead || x_idx.has_value(), "lookahead requires x_idx");
  } else {
    TORCH_CHECK(!idx_tail.has_value(), "attention ranks do not take idx_tail");
  }
  m3ia::MegaArgs a{};
  a.rank = rs->rank;
  a.heads = rs->heads;
  a.past = int(past_bound);
  a.past_dev = past_dev;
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
  return a;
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
        m3ia_fabric_close(rs->peer_maps[r]);
        rs->peer_maps[r] = nullptr;
      }
    try {
      py::module::import("torch.distributed").attr("barrier")();
    } catch (...) {
    }
    if (rs->arena_map) {
      m3ia_fabric_close(rs->arena_map);
      rs->arena_map = nullptr;
    }
  }
  state["tensors"] = py::dict();
}

} // namespace ia

namespace moe {

constexpr const char *kStateCapsule = "high_tps_moe_rank_state";

constexpr size_t kRowAlignment = 16;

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
  return torch::empty({bytes},
                      torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA, device));
}
torch::Tensor tensor_of(const py::dict &d, const char *name) {
  return d[name].cast<torch::Tensor>();
}
py::dict map_arena(RankState *rs, py::dict state, py::dict t);
RankState *state_of(const py::dict &state) {
  return static_cast<RankState *>(state["handle"].cast<py::capsule>().get_pointer());
}
void check_tensor(const torch::Tensor &t, const char *name, torch::ScalarType dtype,
                  torch::IntArrayRef shape, int device, bool row_aligned = false) {
  TORCH_CHECK(t.is_cuda() && t.device().index() == device, name, " must live on cuda:", device);
  TORCH_CHECK(t.scalar_type() == dtype, name, " has dtype ", t.scalar_type(), "; expected ", dtype);
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
  TORCH_CHECK(t.sizes() == shape, name, " has shape ", t.sizes(), "; expected ", shape);
  if (row_aligned) {
    const auto misalignment = reinterpret_cast<uintptr_t>(t.data_ptr()) % kRowAlignment;
    TORCH_CHECK(
        misalignment == 0, name, " must be 16-byte aligned (its base address is ", misalignment,
        " bytes past a 16-byte boundary; the kernel reads and writes the rows with 16-byte "
        "vector accesses): pass a fresh allocation or a view that starts at a 16-byte boundary");
  }
}

py::dict plan(int64_t rank, int64_t world_size, int64_t index_rank, int64_t device_index,
              const torch::Tensor &norm_weight, const torch::Tensor &router,
              const torch::Tensor &bias, const torch::Tensor &gate_up,
              const torch::Tensor &gate_up_scales, const torch::Tensor &down,
              const torch::Tensor &down_scales, const torch::Tensor &sh_gate_up,
              const torch::Tensor &sh_gate_up_scales, const torch::Tensor &sh_down,
              const torch::Tensor &sh_down_scales) {
  TORCH_CHECK(world_size == m3moe::kWorld, "this layer requires the full 16-rank group");
  TORCH_CHECK(rank >= 0 && rank < world_size, "rank out of range");
  const int device = int(device_index);
  check_cuda(cudaSetDevice(device), "cudaSetDevice");
  check_tensor(norm_weight, "norm_weight", torch::kBFloat16, {m3moe::kH}, device);
  check_tensor(router, "router", torch::kBFloat16, {m3moe::kExperts, m3moe::kH}, device);
  check_tensor(bias, "bias", torch::kFloat32, {m3moe::kExperts}, device);
  check_tensor(gate_up, "gate_up", torch::kUInt8,
               {m3moe::kExperts, m3moe::kRoutedGateUpRows, m3moe::kH}, device);
  check_tensor(gate_up_scales, "gate_up_scales", torch::kUInt8,
               {m3moe::kExperts, m3moe::kRoutedGateUpRows, m3moe::kG}, device);
  check_tensor(down, "down", torch::kUInt8, {m3moe::kExperts, m3moe::kH, m3moe::kRoutedF}, device);
  check_tensor(down_scales, "down_scales", torch::kUInt8,
               {m3moe::kExperts, m3moe::kH, m3moe::kRoutedFGroups}, device);
  check_tensor(sh_gate_up, "sh_gate_up", torch::kUInt8, {m3moe::kSharedGateUpRows, m3moe::kH},
               device);
  check_tensor(sh_gate_up_scales, "sh_gate_up_scales", torch::kUInt8,
               {m3moe::kSharedGateUpRows, m3moe::kG}, device);
  check_tensor(sh_down, "sh_down", torch::kUInt8, {m3moe::kH, m3moe::kSharedF}, device);
  check_tensor(sh_down_scales, "sh_down_scales", torch::kUInt8, {m3moe::kH, m3moe::kSharedFGroups},
               device);

  TORCH_CHECK(index_rank >= 0 && index_rank < world_size, "index_rank must be in [0, world_size)");
  auto *rs = new RankState;
  rs->rank = int(rank);
  rs->world = int(world_size);
  rs->index_rank = int(index_rank);
  rs->device = device;
  py::dict state, t;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(device).stream();

  {
    auto router_pages = u8(int64_t(iamoe_q8_moe_router_pages_bytes()), device);
    auto gu_pages = u8(int64_t(iamoe_q8_moe_gu_pages_bytes()), device);
    auto down_pages = u8(int64_t(iamoe_q8_moe_down_pages_bytes()), device);
    int rc = iamoe_q8_moe_pack_router(router.data_ptr(), router_pages.data_ptr(), stream);
    if (!rc)
      rc = iamoe_q8_moe_pack_gu(gate_up.data_ptr(), gate_up_scales.data_ptr(), m3moe::kExperts, 0,
                                gu_pages.data_ptr(), stream);
    if (!rc)
      rc = iamoe_q8_moe_pack_gu(sh_gate_up.data_ptr(), sh_gate_up_scales.data_ptr(), 1,
                                m3moe::kSharedSlot, gu_pages.data_ptr(), stream);
    if (!rc)
      rc = iamoe_q8_moe_pack_down(down.data_ptr(), down_scales.data_ptr(), m3moe::kExperts, 0,
                                  down_pages.data_ptr(), stream);
    if (!rc)
      rc = iamoe_q8_moe_pack_down(sh_down.data_ptr(), sh_down_scales.data_ptr(), 1,
                                  m3moe::kSharedSlot, down_pages.data_ptr(), stream);
    if (rc)
      fail("moe page packing failed rc=" + std::to_string(rc));
    t["router_pages"] = router_pages;
    t["gu_pages"] = gu_pages;
    t["down_pages"] = down_pages;

    t["norm_weight"] = norm_weight.detach().clone();
    t["bias"] = bias.detach().clone();
  }
  check_cuda(cudaStreamSynchronize(stream), "weight preparation");
  state["page_format"] = int64_t(m3moe::kPageFormat);
  state["packer_format"] = std::string(m3moe::kPackerFormatReceipt);
  state["nvfp4"] = false;
  return map_arena(rs, state, t);
}

// Cross-rank arena of one planned layer (collective); state gets the handle and the retained
// tensors.
py::dict map_arena(RankState *rs, py::dict state, py::dict t) {
  const int device = rs->device;
  const int64_t rank = rs->rank, world_size = rs->world;
  if (iamoe_q8_init(device))
    fail("fused IA + MoE kernel cannot be co-resident: this device must expose at least 152 SMs "
         "with the "
         "required shared memory");

  py::module dist = py::module::import("torch.distributed");
  const int hs = m3moe_fabric_handle_size();
  std::string handle(hs, '\0');
  size_t mapped = 0;
  std::string err;
  if (m3moe_fabric_create(device, m3moe::arena::kArenaBytes, &rs->arena_map, handle.data(),
                          &mapped))
    err = m3moe_fabric_error();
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
  for (int l = 0; l < world_size; ++l) {
    if (l == rank) {
      rs->peers[l] = static_cast<uint8_t *>(m3moe_fabric_address(rs->arena_map));
      continue;
    }
    const int64_t g = (l + rs->index_rank) % world_size;
    py::tuple m = gathered[g].cast<py::tuple>();
    const std::string h = m[0].cast<std::string>();
    if (m3moe_fabric_import(device, h.data(), m[1].cast<size_t>(), &rs->peer_maps[l])) {
      import_error = std::string("peer ") + std::to_string(g) + ": " + m3moe_fabric_error();
      break;
    }
    rs->peers[l] = static_cast<uint8_t *>(m3moe_fabric_address(rs->peer_maps[l]));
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

// Sparse layer with NVFP4 routed experts (checkpoint-native codes and E4M3 block scales of 16, the
// per-expert gate_up / down global scales) and the MXFP8 shared expert.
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
  check_tensor(gate_up_fp4, "gate_up_fp4", torch::kUInt8,
               {m3moe::kExperts, m3moe::kRoutedGateUpRows, m3moe::kH / 2}, device);
  check_tensor(gate_up_fp4_scales, "gate_up_fp4_scales", torch::kUInt8,
               {m3moe::kExperts, m3moe::kRoutedGateUpRows, m3moe::kG16}, device);
  check_tensor(down_fp4, "down_fp4", torch::kUInt8,
               {m3moe::kExperts, m3moe::kH, m3moe::kRoutedF / 2}, device);
  check_tensor(down_fp4_scales, "down_fp4_scales", torch::kUInt8,
               {m3moe::kExperts, m3moe::kH, m3moe::kRoutedFBlocks}, device);
  check_tensor(gate_up_global, "gate_up_global", torch::kFloat32, {m3moe::kExperts}, device);
  check_tensor(down_global, "down_global", torch::kFloat32, {m3moe::kExperts}, device);
  check_tensor(down_input_global, "down_input_global", torch::kFloat32, {m3moe::kExperts}, device);
  check_tensor(sh_gate_up, "sh_gate_up", torch::kUInt8, {m3moe::kSharedGateUpRows, m3moe::kH},
               device);
  check_tensor(sh_gate_up_scales, "sh_gate_up_scales", torch::kUInt8,
               {m3moe::kSharedGateUpRows, m3moe::kG}, device);
  check_tensor(sh_down, "sh_down", torch::kUInt8, {m3moe::kH, m3moe::kSharedF}, device);
  check_tensor(sh_down_scales, "sh_down_scales", torch::kUInt8, {m3moe::kH, m3moe::kSharedFGroups},
               device);
  // The weight encode scales must have finite FP32 reciprocals.
  const auto check_global = [](const torch::Tensor &g, const char *gname) {
    const auto bad_mask = (g <= 0) | ~torch::isfinite(g) | ~torch::isfinite(torch::reciprocal(g));
    const auto bad = bad_mask.nonzero().flatten();
    if (bad.numel() != 0) {
      const int64_t e = bad[0].item<int64_t>();
      TORCH_CHECK(false, gname, "[", e, "] = ", g[e].item<float>(),
                  ": every NVFP4 global scale must be positive and finite with a finite FP32 "
                  "reciprocal");
    }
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
    auto router_pages = u8(int64_t(iamoe_q8_moe_router_pages_bytes()), device);
    auto gu_pages = u8(int64_t(iamoe_q8_moe_gu_pages4_bytes()), device);
    auto down_pages = u8(int64_t(iamoe_q8_moe_down_pages4_bytes()), device);
    auto sh_gu_pages = u8(int64_t(iamoe_q8_moe_shared_gu_bytes()), device);
    auto sh_down_pages = u8(int64_t(iamoe_q8_moe_shared_down_bytes()), device);
    int rc = iamoe_q8_moe_pack_router(router.data_ptr(), router_pages.data_ptr(), stream);
    if (!rc)
      rc = iamoe_q8_moe_pack_gu4(gate_up_fp4.data_ptr(), gate_up_fp4_scales.data_ptr(),
                                 gu_pages.data_ptr(), stream);
    // The NVFP4 Down packer writes each expert's pages in this rank's spread order (item i of
    // sibling slab g holds pages down_spread_page(g, rank, 2 i) and (g, rank, 2 i + 1): owners
    // rank + 1 .. rank - 1, the local block last), so down_pages belongs to this rank alone; the
    // launch carries the same rank as MoeArgsMx.rank (both are rs->rank).
    if (!rc)
      rc = iamoe_q8_moe_pack_down4(down_fp4.data_ptr(), down_fp4_scales.data_ptr(), int(rank),
                                   down_pages.data_ptr(), stream);
    if (!rc)
      rc = iamoe_q8_moe_pack_shared(sh_gate_up.data_ptr(), sh_gate_up_scales.data_ptr(),
                                    sh_down.data_ptr(), sh_down_scales.data_ptr(),
                                    sh_gu_pages.data_ptr(), sh_down_pages.data_ptr(), stream);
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
  state["page_format"] = int64_t(m3moe::kPageFormatNvfp4);
  state["packer_format"] = std::string(m3moe::kPackerFormatReceiptNvfp4);
  state["nvfp4"] = true;
  return map_arena(rs, state, t);
}

m3moe::MoeArgsMx build_args(const py::dict &state, const torch::Tensor &attn_out,
                            const torch::Tensor &residual, const torch::Tensor &hidden_states,
                            const torch::Tensor &residual_out, const torch::Tensor &output,
                            const torch::Tensor &route_ids) {
  TORCH_CHECK(!state["closed"].cast<bool>(), "MoE state already closed");
  const bool tagged = state.contains("page_format") && state.contains("nvfp4");
  const bool nvfp4 = tagged && state["nvfp4"].cast<bool>();
  const int64_t want = nvfp4 ? m3moe::kPageFormatNvfp4 : m3moe::kPageFormat;
  TORCH_CHECK(tagged && state["page_format"].cast<int64_t>() == want,
              "MoE plan receipt carries weight page format ",
              state.contains("page_format")
                  ? std::to_string(state["page_format"].cast<int64_t>())
                  : std::string("none"),
              " and expert-format tag ",
              state.contains("nvfp4") ? (state["nvfp4"].cast<bool>() ? "NVFP4" : "MXFP8") : "none",
              " but this kernel consumes format ", want,
              "; pages packed by another version of this module are not interchangeable: "
              "re-plan with this version");
  auto *rs = state_of(state);
  const int device = rs->device;
  check_tensor(attn_out, "attn_out", torch::kBFloat16, {m3moe::kQ, m3moe::kH}, device, true);
  check_tensor(residual, "residual", torch::kBFloat16, {m3moe::kQ, m3moe::kH}, device, true);
  check_tensor(hidden_states, "hidden_states", torch::kBFloat16, {m3moe::kQ, m3moe::kH}, device,
               true);
  check_tensor(residual_out, "residual_out", torch::kBFloat16, {m3moe::kQ, m3moe::kH}, device,
               true);
  check_tensor(output, "output", torch::kBFloat16, {m3moe::kQ, m3moe::kH}, device, true);
  check_tensor(route_ids, "route_ids", torch::kInt32, {m3moe::kQ, m3moe::kTopExperts}, device);
  py::dict t = state["tensors"].cast<py::dict>();
  m3moe::MoeArgsMx m{};
  m.rank = rs->rank;
  m.past = 0;
  for (int r = 0; r < m3moe::kWorld; ++r)
    m.peers[r] = rs->peers[r];
  m.attn_out = static_cast<__nv_bfloat16 *>(attn_out.data_ptr());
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
  m.ia_arena = nullptr;
  m.aux_out = nullptr;
  if (nvfp4) {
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
  return m;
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
        m3moe_fabric_close(rs->peer_maps[r]);
        rs->peer_maps[r] = nullptr;
      }
    try {
      py::module::import("torch.distributed").attr("barrier")();
    } catch (...) {
    }
    if (rs->arena_map) {
      m3moe_fabric_close(rs->arena_map);
      rs->arena_map = nullptr;
    }
  }
  state["tensors"] = py::dict();
}

} // namespace moe

namespace {

py::bytes
ia_args(const py::dict &ia_state, const py::object &past, const std::optional<int64_t> &past_max,
        const torch::Tensor &x, const torch::Tensor &residual, const torch::Tensor &positions,
        const torch::Tensor &rope, const std::optional<torch::Tensor> &cache,
        const std::optional<torch::Tensor> &idx_cache,
        const std::optional<torch::Tensor> &idx_cache_scales, int64_t idx_force_begin,
        int64_t idx_force_end, const torch::Tensor &attn_out, const torch::Tensor &attn_residual,
        const std::optional<torch::Tensor> &idx_tail, const std::optional<torch::Tensor> &x_idx,
        bool ids_early) {
  m3ia::MegaArgs a =
      ia::build_args(ia_state, past, past_max, x, residual, positions, rope, cache, idx_cache,
                     idx_cache_scales, idx_force_begin, idx_force_end, attn_out, attn_residual,
                     idx_tail, x_idx);
  a.ids_early = ids_early ? 1 : 0;
  return py::bytes(reinterpret_cast<const char *>(&a), sizeof(a));
}

py::bytes moe_args(const py::dict &moe_state, const torch::Tensor &attn_out,
                   const torch::Tensor &attn_residual, const torch::Tensor &hidden_states,
                   const torch::Tensor &residual_out, const torch::Tensor &output,
                   const torch::Tensor &route_ids) {
  const m3moe::MoeArgsMx m = moe::build_args(moe_state, attn_out, attn_residual, hidden_states,
                                             residual_out, output, route_ids);
  return py::bytes(reinterpret_cast<const char *>(&m), sizeof(m));
}

template <typename T> T args_of(const py::bytes &b, const char *what) {
  const std::string s = b;
  TORCH_CHECK(s.size() == sizeof(T), what, ": argument blob of ", s.size(), " bytes, expected ",
              sizeof(T));
  T v;
  std::memcpy(&v, s.data(), sizeof(T));
  return v;
}

void launch_ia(const py::bytes &ix_b, const py::bytes &ir_b, int64_t flags, bool chain_in,
               int64_t device, const py::object &prev_moe, const py::object &cur_moe) {
  const m3ia::MegaArgs ix = args_of<m3ia::MegaArgs>(ix_b, "launch_ia");
  const m3ia::MegaArgs ir = args_of<m3ia::MegaArgs>(ir_b, "launch_ia");
  TORCH_CHECK(ix.rank == ir.rank, "the index and rest arguments belong to different ranks");
  TORCH_CHECK(ir.rank != 0 || (flags & (m3ia::kIaHasIdx | m3ia::kIaHasRest)) != 0,
              "a rank-0 IA kernel computes an index or a rest");
  TORCH_CHECK(!(flags & m3ia::kIaSame) || (flags & (m3ia::kIaHasIdx | m3ia::kIaHasRest)) ==
                                              (m3ia::kIaHasIdx | m3ia::kIaHasRest),
              "kIaSame needs both halves");
  TORCH_CHECK(!((flags & m3ia::kIaRestNorm) && (flags & m3ia::kIaHasIdx) &&
                !(flags & m3ia::kIaSame) && ix.idx_lookahead == 0),
              "a pipelined index NORM row shares the NORM staging only in its lookahead form");
  const uint8_t *moe_ag = nullptr;
  if (!prev_moe.is_none()) {
    const m3moe::MoeArgsMx pm = args_of<m3moe::MoeArgsMx>(prev_moe.cast<py::bytes>(), "launch_ia");
    TORCH_CHECK(
        pm.rank == ir.rank && chain_in &&
            (ir.rank != 0 ||
             ((flags & m3ia::kIaHasIdx) && !(flags & m3ia::kIaSame) && ix.idx_lookahead)),
        "a chained attention-rank IA kernel decodes its predecessor MoE's all-gather packets; a "
        "rank-0 "
        "pipelined lookahead index waits for that MoE's NORM stamps (lookahead source ffn)");
    moe_ag = pm.peers[pm.rank];
  }
  std::optional<m3moe::MoeArgsMx> cm;
  if (!cur_moe.is_none()) {
    cm = args_of<m3moe::MoeArgsMx>(cur_moe.cast<py::bytes>(), "launch_ia");
    TORCH_CHECK(cm->rank == ir.rank, "the IA and MoE arguments belong to different ranks");
  }
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(int(device)).stream();
  const int rc = iamoe_q8_launch_ia(&ix, &ir, int(flags), chain_in ? 1 : 0, stream, moe_ag,
                                    cm ? &*cm : nullptr);
  TORCH_CHECK(rc == 0, "IA launch failed: ", cudaGetErrorString(cudaError_t(rc)));
}

void launch_moe(const py::bytes &m_b, const py::bytes &ia_b, bool chain_out, int64_t device,
                const py::bytes &ix_b, int64_t idx_topk, const std::optional<torch::Tensor> &aux) {
  m3moe::MoeArgsMx m = args_of<m3moe::MoeArgsMx>(m_b, "launch_moe");
  const m3ia::MegaArgs ia = args_of<m3ia::MegaArgs>(ia_b, "launch_moe");
  const m3ia::MegaArgs ix = args_of<m3ia::MegaArgs>(ix_b, "launch_moe");
  TORCH_CHECK(ia.rank == m.rank, "the IA and MoE arguments belong to different ranks");
  TORCH_CHECK(idx_topk == 0 || (m.rank == 0 && ix.rank == 0),
              "the MoE kernel runs an index TOPK on rank 0 only");
  m.ia_arena = ia.peers[ia.rank];
  if (aux) {
    TORCH_CHECK(!chain_out, "only the call's last MoE kernel writes a capture row");
    moe::check_tensor(*aux, "aux", torch::kBFloat16, {m3moe::kQ, m3moe::kH}, int(device), true);
    m.aux_out = static_cast<__nv_bfloat16 *>(aux->data_ptr());
  }
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(int(device)).stream();
  const int rc = iamoe_q8_launch_moe(&m, chain_out ? 1 : 0, &ix, idx_topk != 0 ? 1 : 0, stream);
  TORCH_CHECK(rc == 0, "MoE launch failed: ", cudaGetErrorString(cudaError_t(rc)));
}

} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("plan_indexer", &ia::plan_indexer);
  m.def("plan_attention", &ia::plan_attention);
  m.def("plan_moe", &moe::plan);
  m.def("plan_moe_nvfp4", &moe::plan_nvfp4);
  m.def("ia_args", &ia_args);
  m.def("moe_args", &moe_args);
  m.def("launch_ia", &launch_ia);
  m.def("launch_moe", &launch_moe);
  m.def("close_ia", &ia::close_state);
  m.def("close_moe", &moe::close_state);
}
