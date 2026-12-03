// Attention part of the multi-request TP7 stack's host API: the per-layer plan of the attention
// kernel on ranks 1..7 (the unit weight tables of the main and tail heads, the slot's arenas) and
// the owner arguments of rank0's index kernel, and the argument blobs of a call (request table,
// block tables, paged pools, row tensors); the kernel extensions launch them (api_kernels.cpp).
// Registered by tp7b_register_attn.
//
// A layer is planned once per rank: on ranks 1..7 with the rank's main heads (panel 0, 16 heads)
// and tail heads (panel 1, up to kTailMaxHeads); on rank0 without attention weights (its arguments
// carry the arena addresses and row tensors of the OWNER work of the index kernel).
#include "api_common.h"
#include "ia_m3_abi.h"
#include "ia_unit_layout.h"
#include "kernel_entry.h"
#include "moe_m3_abi.h"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>
#include <cstring>
#include <cuda.h> // CUtensorMap types only: the encoder comes from the runtime's driver entry point
#include <cuda_runtime.h>
#include <memory>
#include <optional>
#include <string>
#include <torch/extension.h>

namespace py = pybind11;

namespace tp7b_attn {
namespace {

namespace sl = m3batch::slot;
namespace ug = m3ia::unit_geom;
constexpr const char *kStateCapsule = "tp7_batch_attn_layer_state";
constexpr float kSoftmaxScale = 0.0625f; // 1 / sqrt(kD), kD = 256
// The tail heads of an attention rank: TP7 splits the 128 query heads 19 / 18 per rank, 16 main
// heads plus 3 or 2 tail heads. The arena and the O image hold kTailMaxHeads tail slots; the
// kernels' tail paths serve at most three.
constexpr int64_t kTailHeadsTp7 = 3;
static_assert(kTailHeadsTp7 <= m3ia::kTailMaxHeads, "the tail heads fit the tail slots");
static_assert(kSoftmaxScale * kSoftmaxScale * m3ia::kD == 1.0f, "softmax scale 1 / sqrt(256)");
static_assert(ug::kMainHeads == m3ia::kMaxHeads && ug::kTailMaxHeads == m3ia::kTailMaxHeads &&
                  ug::kHidden == m3ia::kH && ug::kHeadDim == m3ia::kD && ug::kVDim == m3ia::kV,
              "unit geometry of one attention rank");

// MegaArgs::k_tmap holds the bytes of a CUtensorMap (encoded into an aligned local map and copied:
// the driver requires a 64-byte aligned map, CUDA 13 declares the type 128-byte aligned).
static_assert(sizeof(CUtensorMap) == sizeof(m3ia::TensorMapBytes),
              "MegaArgs::k_tmap holds CUtensorMap");

// cuTensorMapEncodeTiled through the runtime (no libcuda link); nullptr when the driver lacks it.
using EncodeTiled = CUresult (*)(CUtensorMap *, CUtensorMapDataType, cuuint32_t, void *,
                                 const cuuint64_t *, const cuuint64_t *, const cuuint32_t *,
                                 const cuuint32_t *, CUtensorMapInterleave, CUtensorMapSwizzle,
                                 CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
EncodeTiled tensor_map_encoder() {
  static const EncodeTiled fn = [] {
    void *p = nullptr;
    cudaDriverEntryPointQueryResult q{};
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault,
                                         &q) != cudaSuccess ||
        q != cudaDriverEntryPointSuccess)
      return EncodeTiled(nullptr);
    return reinterpret_cast<EncodeTiled>(p);
  }();
  return fn;
}

// The K pool maps of ia_m3_abi.h (kKTmap*) for the pool at `base` of `rows` 256-byte rows: bit i of
// the result set when map i was encoded (a failed encode leaves its map zero and its bit clear).
uint32_t encode_k_maps(m3ia::TensorMapBytes (&maps)[m3ia::kKTmapCount], void *base, int64_t rows) {
  std::memset(maps, 0, sizeof(maps));
  const EncodeTiled fn = tensor_map_encoder();
  if (fn == nullptr)
    return 0;
  const cuuint64_t dims[2] = {cuuint64_t(m3ia::kKTmapRowBytes), cuuint64_t(rows)};
  const cuuint64_t strides[1] = {cuuint64_t(m3ia::kKTmapRowBytes)};
  const cuuint32_t elem[2] = {1, 1};
  const CUtensorMapSwizzle swizzle[3] = {CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_SWIZZLE_128B,
                                         CU_TENSOR_MAP_SWIZZLE_NONE};
  uint32_t valid = 0;
  for (int i = 0; i < 3; ++i) {
    if (!(m3ia::kKTmapEncoded >> i & 1u))
      continue;
    const cuuint32_t box[2] = {cuuint32_t(m3ia::kKTmapBoxBytes[i]),
                               cuuint32_t(m3ia::kKTmapBoxRows)};
    CUtensorMap map{};
    if (fn(&map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, base, dims, strides, box, elem,
           CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle[i], CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
           CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS) {
      std::memcpy(&maps[i], &map, sizeof(map));
      valid |= 1u << i;
    }
  }
  return valid;
}

// The per-panel arguments fixed at plan time (the call-dependent fields are filled by attn_args).
struct PanelPlan {
  uint8_t *peers[m3ia::kWorld] = {};
  uint8_t *result_peers[m3ia::kWorld] = {};
  uint8_t *moe_arena = nullptr;
  float *panel_partial = nullptr;
  uint32_t *panel_barrier = nullptr;
  const uint8_t *selection_records = nullptr;
  uint32_t *selection_ack = nullptr;
  int panel = 0, active_heads = 0;
};

struct RankState {
  int rank = 0, device = 0, idx_lookahead = 0;
  int64_t max_context = 0;
  bool has_tail = false;
  PanelPlan main, tail;
};

RankState *state_of(const py::dict &state) {
  return tp7b::state_of<RankState>(state, "attention layer state");
}
using tp7b::keep;
using tp7b::tensor_of;

// The IA plan tensors of one panel in the single-request module's shapes (16 heads per tensor;
// a tail panel's heads beyond the active ones are zero rows / columns with scale 127).
void check_panel_tensors(const py::dict &w, int device) {
  using tp7b::check_tensor;
  constexpr int64_t H = m3ia::kMaxHeads;
  check_tensor(tensor_of(w, "input_gamma"), "input_gamma", torch::kBFloat16, {m3ia::kH}, device);
  check_tensor(tensor_of(w, "q_gamma"), "q_gamma", torch::kBFloat16, {m3ia::kD}, device);
  check_tensor(tensor_of(w, "k_gamma"), "k_gamma", torch::kBFloat16, {m3ia::kD}, device);
  check_tensor(tensor_of(w, "wq"), "wq", torch::kUInt8, {H * m3ia::kD, m3ia::kH}, device);
  check_tensor(tensor_of(w, "wq_scales"), "wq_scales", torch::kUInt8, {H * m3ia::kD, m3ia::kG},
               device);
  check_tensor(tensor_of(w, "wk"), "wk", torch::kUInt8, {m3ia::kD, m3ia::kH}, device);
  check_tensor(tensor_of(w, "wk_scales"), "wk_scales", torch::kUInt8, {m3ia::kD, m3ia::kG}, device);
  check_tensor(tensor_of(w, "wo"), "wo", torch::kUInt8, {m3ia::kH, H * m3ia::kV}, device);
  check_tensor(tensor_of(w, "wo_scales"), "wo_scales", torch::kUInt8, {m3ia::kH, H * m3ia::kV / 32},
               device);
  check_tensor(tensor_of(w, "idx_q_gamma"), "idx_q_gamma", torch::kBFloat16, {m3ia::kIdxDim},
               device);
  check_tensor(tensor_of(w, "idx_k_gamma"), "idx_k_gamma", torch::kBFloat16, {m3ia::kIdxDim},
               device);
  check_tensor(tensor_of(w, "idx_compress_query"), "idx_compress_query", torch::kBFloat16,
               {m3ia::kIdxDim}, device);
}

// One [rows][K] E4M3 source (row pitch ld, scales [rows][>= K / 32] with pitch ld_sf) into tiles
// tile0 .. of a unit table at page page0.
void pack(const torch::Tensor &payload, const torch::Tensor &scales, int64_t rows, int64_t K,
          torch::Tensor &table, int tile0, int tile_pages, int page0, cudaStream_t stream,
          const char *what) {
  uint8_t *dst = table.data_ptr<uint8_t>() + ug::table_page_off(tile0, 0, tile_pages);
  const int rc = m3ia_tp7m_pack_unit_pages(payload.data_ptr(), size_t(payload.stride(0)),
                                           scales.data_ptr(), size_t(scales.stride(0)), int(rows),
                                           int(K), dst, tile_pages, page0, stream);
  TORCH_CHECK(rc == 0, what, " unit page packing failed rc=", rc);
}

// Collective-free: the layer's attention plan on this rank. slot: slab_slot of the layer;
// max_context: the largest past of a request (block-table pitch table_pitch_of(max_context), rope
// rows >= max_context + 8); tail_heads: the rank's tail heads (0 on rank0); main / tail: the IA
// plan tensors of the main and tail panels (tail None on rank0).
py::dict plan_attn(const py::dict &slot, int64_t rank, int64_t world_size, int64_t device_index,
                   int64_t max_context, int64_t idx_lookahead, int64_t tail_heads,
                   const py::dict &main, const std::optional<py::dict> &tail) {
  TORCH_CHECK(world_size == m3ia::kWorld, "the stack runs on the full 8-rank group");
  TORCH_CHECK(rank >= 0 && rank < world_size, "rank out of range");
  TORCH_CHECK(max_context >= 0, "max_context must be non-negative");
  TORCH_CHECK(idx_lookahead == 0 || idx_lookahead == 1, "idx_lookahead must be 0 or 1");
  TORCH_CHECK(rank == 0 ? (tail_heads == 0 && !tail.has_value())
                        : (tail_heads >= 1 && tail_heads <= kTailHeadsTp7 && tail.has_value()),
              "ranks 1..7 carry 1 .. ", kTailHeadsTp7, " tail heads, rank0 none");
  const tp7b::SlotAddresses a = tp7b::slot_addresses_of(slot);
  TORCH_CHECK(slot["rank"].cast<int64_t>() == rank, "the slot belongs to another rank");
  const int device = int(device_index);
  tp7b::check_cuda(cudaSetDevice(device), "cudaSetDevice");
  check_panel_tensors(main, device);
  if (tail)
    check_panel_tensors(*tail, device);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(device).stream();

  auto rs = std::make_unique<RankState>();
  rs->rank = int(rank);
  rs->device = device;
  rs->idx_lookahead = int(idx_lookahead);
  rs->max_context = max_context;
  rs->has_tail = tail.has_value();
  const auto wire = [&](PanelPlan &p, int panel, int heads) {
    for (int r = 0; r < m3ia::kWorld; ++r) {
      p.peers[r] = panel ? a.ia_tail[r] : a.ia_main[r];
      p.result_peers[r] = a.ia_main[r];
    }
    p.moe_arena = panel ? nullptr : a.moe[rank];
    p.panel_partial = a.panel;
    p.panel_barrier = reinterpret_cast<uint32_t *>(a.control[rank] + sl::kPanelBarrier);
    p.selection_records = a.ia_main[rank] + m3ia::arena::kSelRec;
    p.selection_ack =
        rank ? reinterpret_cast<uint32_t *>(a.control[0] + sl::ack_off(int(rank))) : nullptr;
    p.panel = panel;
    p.active_heads = heads;
  };
  wire(rs->main, 0, rank ? m3ia::kMaxHeads : 0);
  if (tail)
    wire(rs->tail, 1, int(tail_heads));

  py::dict t;
  if (rank != 0) {
    const auto &w = *tail;
    auto qk_main =
        tp7b::u8(int64_t(m3ia_tp7m_unit_table_bytes(ug::kQkMainTiles, ug::kQkPages)), device);
    auto qk_tail =
        tp7b::u8(int64_t(m3ia_tp7m_unit_table_bytes(ug::kQkTailTiles, ug::kQkPages)), device);
    auto wo = tp7b::u8(int64_t(m3ia_tp7m_unit_table_bytes(ug::kWoTiles, ug::kWoPages)), device);
    constexpr int64_t kMainRows = int64_t(ug::kMainHeads) * ug::kHeadDim;    // 4096
    constexpr int64_t kTailRows = int64_t(ug::kTailMaxHeads) * ug::kHeadDim; // 1024
    constexpr int64_t kTailK = int64_t(ug::kOImgK - ug::kOImgMainK);         // 768
    // QK main: Wq of the 16 main heads (tiles 0..31) and Wk (tiles 32, 33).
    pack(tensor_of(main, "wq"), tensor_of(main, "wq_scales"), kMainRows, m3ia::kH, qk_main, 0,
         ug::kQkPages, 0, stream, "QK main");
    pack(tensor_of(main, "wk"), tensor_of(main, "wk_scales"), m3ia::kD, m3ia::kH, qk_main,
         int(kMainRows / ug::kTileRows), ug::kQkPages, 0, stream, "QK main (K head)");
    // QK tail: Wq of the first kTailMaxHeads tail heads (zero rows beyond the active ones).
    pack(tensor_of(w, "wq"), tensor_of(w, "wq_scales"), kTailRows, m3ia::kH, qk_tail, 0,
         ug::kQkPages, 0, stream, "QK tail");
    // Wo over the O image's K order: the main heads' columns (pages 0..11), then the first
    // kTailMaxHeads tail heads' columns (pages 12..14). Column slices keep the full row pitch.
    pack(tensor_of(main, "wo"), tensor_of(main, "wo_scales"), m3ia::kH, ug::kOImgMainK, wo, 0,
         ug::kWoPages, 0, stream, "Wo main");
    pack(tensor_of(w, "wo"), tensor_of(w, "wo_scales"), m3ia::kH, kTailK, wo, 0, ug::kWoPages,
         ug::kWoMainPages, stream, "Wo tail");
    t["qk_main_pages"] = qk_main;
    t["qk_tail_pages"] = qk_tail;
    t["wo_pages"] = wo;
  }
  t["input_gamma"] = keep(tensor_of(main, "input_gamma"));
  t["q_gamma"] = keep(tensor_of(main, "q_gamma"));
  t["k_gamma"] = keep(tensor_of(main, "k_gamma"));
  t["idx_q_gamma"] = keep(tensor_of(main, "idx_q_gamma"));
  t["idx_k_gamma"] = keep(tensor_of(main, "idx_k_gamma"));
  t["idx_compress_query"] = keep(tensor_of(main, "idx_compress_query"));
  tp7b::check_cuda(cudaStreamSynchronize(stream), "attention weight preparation");
  py::dict state;
  state["handle"] = py::capsule(rs.release(), kStateCapsule);
  state["tensors"] = t;
  state["closed"] = false;
  state["slot"] = slot["slot"];
  state["rank"] = rank;
  state["has_tail"] = tail.has_value();
  return state;
}

const uint8_t *opt_ptr(const py::dict &t, const char *name) {
  return t.contains(name) ? t[name].cast<torch::Tensor>().data_ptr<uint8_t>() : nullptr;
}

// The call's arguments of the layer on this rank: (main blob, tail blob or None). requests: one
// parity of the request table [132]; block_tables [max_requests][table_pitch]; row tensors
// [rows, 7168] (rows a multiple of 8 up to 512; the kernels touch the first N); positions int64
// [rows]; rope FP32 [>= max_context + 8, 64]. Pools: ranks 1..7 cache uint8 [512 S, 1, 256];
// rank0 pool_ki uint8 [32 S, 4, 64], pool_ki_scales [32 S, 4, 8], idx_tail bf16
// [max_requests, 32, 128]; the other rank's pools are empty tensors.
py::tuple attn_args(const py::dict &state, const torch::Tensor &requests,
                    const torch::Tensor &block_tables, const torch::Tensor &x,
                    const torch::Tensor &residual, const torch::Tensor &positions,
                    const torch::Tensor &rope, const torch::Tensor &cache,
                    const torch::Tensor &pool_ki, const torch::Tensor &pool_ki_scales,
                    const torch::Tensor &idx_tail, int64_t idx_force_begin, int64_t idx_force_end,
                    const torch::Tensor &attn_out, const torch::Tensor &residual_out,
                    const torch::Tensor &x_idx) {
  RankState *rs = state_of(state);
  const int device = rs->device;
  py::dict t = state["tensors"].cast<py::dict>();
  tp7b::check_requests(requests, device);
  TORCH_CHECK(block_tables.dim() == 2, "block_tables must be [max_requests, table_pitch]");
  const int64_t pitch = m3batch::table_pitch_of(rs->max_context);
  const int64_t max_requests = block_tables.size(0);
  TORCH_CHECK(max_requests >= 1, "block_tables must hold at least one request row");
  tp7b::check_tensor(block_tables, "block_tables", torch::kInt32, {max_requests, pitch}, device);
  TORCH_CHECK(idx_force_begin >= 0 && idx_force_end >= 1 &&
                  idx_force_begin + idx_force_end <= m3ia::kTopK,
              "idx_force_begin >= 0, idx_force_end >= 1 and their sum must be at most 128");
  const int64_t rows = tp7b::check_rows(x, "x", m3ia::kH, torch::kBFloat16, device, true);
  for (const auto &[tensor, name] :
       {std::pair{&residual, "residual"}, std::pair{&attn_out, "attn_out"},
        std::pair{&residual_out, "residual_out"}, std::pair{&x_idx, "x_idx"}})
    tp7b::check_tensor(*tensor, name, torch::kBFloat16, {rows, m3ia::kH}, device, true);
  tp7b::check_tensor(positions, "positions", torch::kInt64, {rows}, device);
  TORCH_CHECK(rope.is_cuda() && rope.device().index() == device &&
                  rope.scalar_type() == torch::kFloat32 && rope.is_contiguous() &&
                  rope.dim() == 2 && rope.size(1) == m3ia::kR,
              "rope must be a contiguous FP32 [rows, 64] table on cuda:", device);
  TORCH_CHECK(rope.size(0) >= rs->max_context + m3batch::kTokensPerRequest,
              "rope must hold max_context + 8 = ", rs->max_context + m3batch::kTokensPerRequest,
              " rows, got ", rope.size(0));
  if (rs->rank != 0) {
    TORCH_CHECK(cache.dim() == 3 && cache.size(0) > 0 && cache.size(0) % m3batch::kPageTokens == 0,
                "cache must be the K pool [512 S, 1, 256]");
    tp7b::check_tensor(cache, "cache", torch::kUInt8, {cache.size(0), 1, m3ia::kD}, device);
    TORCH_CHECK(pool_ki.numel() == 0 && pool_ki_scales.numel() == 0 && idx_tail.numel() == 0,
                "attention ranks hold no index-key pools");
  } else {
    TORCH_CHECK(cache.numel() == 0, "rank0 holds no K pool");
    TORCH_CHECK(pool_ki.dim() == 3 && pool_ki.size(0) > 0 &&
                    pool_ki.size(0) % m3batch::kPageBlocks == 0,
                "pool_ki must be [32 S, 4, 64]");
    const int64_t slots = pool_ki.size(0);
    tp7b::check_tensor(pool_ki, "pool_ki", torch::kUInt8,
                       {slots, m3batch::kKiCentroids, m3batch::kKiCodeBytes}, device);
    tp7b::check_tensor(pool_ki_scales, "pool_ki_scales", torch::kUInt8,
                       {slots, m3batch::kKiCentroids, m3batch::kKiScaleBytes}, device);
    tp7b::check_tensor(idx_tail, "idx_tail", torch::kBFloat16,
                       {max_requests, m3batch::kTailRingSlots, m3batch::kIndexKeyDim}, device);
  }
  // The K pool's tensor maps (ranks 1..7; rank0 has no pool: none). Encoded per call from the
  // pool tensor, so a graph captures the maps of the pool it was captured with.
  m3ia::TensorMapBytes k_maps[m3ia::kKTmapCount];
  uint32_t k_valid = 0;
  int64_t k_rows = 0;
  std::memset(k_maps, 0, sizeof(k_maps));
  if (rs->rank != 0) {
    k_rows = cache.size(0);
    k_valid = encode_k_maps(k_maps, cache.data_ptr(), k_rows);
  }
  const auto build = [&](const PanelPlan &p, const char *qk_pages) {
    m3ia::MegaArgs a{};
    a.rank = rs->rank;
    a.table_pitch = int(pitch);
    a.requests = static_cast<const m3ia::RequestTableTp7 *>(requests.data_ptr());
    a.block_tables = static_cast<const int32_t *>(block_tables.data_ptr());
    for (int r = 0; r < m3ia::kWorld; ++r) {
      a.peers[r] = p.peers[r];
      a.result_peers[r] = p.result_peers[r];
    }
    a.moe_arena = p.moe_arena;
    a.softmax_scale = kSoftmaxScale;
    std::memcpy(&a.idx_score_scale, &m3ia::kIdxSmScaleBits, sizeof(a.idx_score_scale));
    a.idx_q_eps = a.idx_k_eps = m3ia::kRmsNormEps;
    a.idx_force_begin = int(idx_force_begin);
    a.idx_force_end = int(idx_force_end);
    a.x = static_cast<const __nv_bfloat16 *>(x.data_ptr());
    a.residual = static_cast<const __nv_bfloat16 *>(residual.data_ptr());
    a.input_gamma =
        static_cast<const __nv_bfloat16 *>(t["input_gamma"].cast<torch::Tensor>().data_ptr());
    a.q_gamma = static_cast<const __nv_bfloat16 *>(t["q_gamma"].cast<torch::Tensor>().data_ptr());
    a.k_gamma = static_cast<const __nv_bfloat16 *>(t["k_gamma"].cast<torch::Tensor>().data_ptr());
    a.positions = static_cast<const int64_t *>(positions.data_ptr());
    a.rope = static_cast<const float *>(rope.data_ptr());
    a.cache = cache.numel() ? static_cast<uint8_t *>(cache.data_ptr()) : nullptr;
    a.pool_ki = pool_ki.numel() ? static_cast<uint8_t *>(pool_ki.data_ptr()) : nullptr;
    a.pool_ki_scales =
        pool_ki_scales.numel() ? static_cast<uint8_t *>(pool_ki_scales.data_ptr()) : nullptr;
    a.idx_tail = idx_tail.numel() ? static_cast<__nv_bfloat16 *>(idx_tail.data_ptr()) : nullptr;
    a.idx_compress_query = static_cast<const __nv_bfloat16 *>(
        t["idx_compress_query"].cast<torch::Tensor>().data_ptr());
    a.x_idx = static_cast<const __nv_bfloat16 *>(x_idx.data_ptr());
    a.idx_lookahead = rs->idx_lookahead;
    a.qk_unit_pages = opt_ptr(t, qk_pages);
    a.wo_unit_pages = opt_ptr(t, "wo_pages");
    a.attn_out = static_cast<__nv_bfloat16 *>(attn_out.data_ptr());
    a.attn_residual_out = static_cast<__nv_bfloat16 *>(residual_out.data_ptr());
    a.idx_q_gamma =
        static_cast<const __nv_bfloat16 *>(t["idx_q_gamma"].cast<torch::Tensor>().data_ptr());
    a.idx_k_gamma =
        static_cast<const __nv_bfloat16 *>(t["idx_k_gamma"].cast<torch::Tensor>().data_ptr());
    a.moe_ag = nullptr; // the launch sets it from the predecessor MoE's arguments
    a.panel_partial = p.panel_partial;
    a.panel_barrier = p.panel_barrier;
    a.selection_records = p.selection_records;
    a.selection_ack = p.selection_ack;
    a.trace = nullptr;
    a.panel = p.panel;
    a.active_heads = p.active_heads;
    a.k_tmap_valid = k_valid;
    a.k_pool_rows = k_rows;
    std::memcpy(a.k_tmap, k_maps, sizeof(k_maps));
    return tp7b::bytes_of(a);
  };
  py::object tail = py::none();
  if (rs->has_tail)
    tail = build(rs->tail, "qk_tail_pages");
  return py::make_tuple(build(rs->main, "qk_main_pages"), tail);
}

void close_attn(const py::dict &state) {
  if (state["closed"].cast<bool>())
    return;
  state["closed"] = true;
  delete static_cast<RankState *>(state["handle"].cast<py::capsule>().get_pointer());
  state["tensors"] = py::dict();
}

} // namespace
} // namespace tp7b_attn

void tp7b_register_attn(py::module_ &m) {
  using namespace tp7b_attn;
  m.def("plan_attn", &plan_attn, py::arg("slot"), py::arg("rank"), py::arg("world_size"),
        py::arg("device_index"), py::arg("max_context"), py::arg("idx_lookahead"),
        py::arg("tail_heads"), py::arg("main"), py::arg("tail") = py::none());
  m.def("attn_args", &attn_args);
  m.def("close_attn", &close_attn);
  m.attr("FLAG_HAS_REST") = py::int_(m3ia::kIaHasRest);
  m.attr("FLAG_CHAINED") = py::int_(m3ia::kIaChained);
  m.attr("FLAG_ENTRY_WAIT") = py::int_(m3ia::kIaEntryWait);
}
