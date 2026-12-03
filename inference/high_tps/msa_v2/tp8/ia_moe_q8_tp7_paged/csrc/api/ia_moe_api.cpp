// Binding of the eight-rank single-request layer stack (one 8-GPU node) on the multi-request
// stack's paged pools: the per-rank arena slab (CUDA IPC: a pool of layer slots, each an IA arena
// and a MoE arena), the per-layer plans of the attention and MoE halves (own pages, or the MoE
// pages of another plan adopted), the argument blobs and the launch chain.
#include "ia_m3_abi.h"
#include "indexer_bridge.h"
#include "moe_m3_abi.h"
#include <ATen/cuda/CUDAContext.h>
#include <algorithm>
#include <c10/cuda/CUDAStream.h>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cuda_runtime.h>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <torch/extension.h>
#include <vector>

namespace py = pybind11;

extern "C" {
int m3ia_pack_mxfp8_pages(const void *payload, const void *scales, int rows, int K,
                          int rows_per_page, int k_per_page, int bf16_scales, void *out,
                          cudaStream_t stream);
const char *m3moe_ipc_error();
int m3moe_ipc_handle_size();
int m3moe_ipc_create(int device, size_t bytes, void **base, void *handle_out);
int m3moe_ipc_open(int device, const void *handle, void **base);
int m3moe_ipc_close(int device, void *base, int owned);
int iamoe_q8_init(int device);
int iamoe_q8_launch_ia(const m3ia::MegaArgs *ix, const m3ia::MegaArgs *ir, int flags, int chain_in,
                       cudaStream_t stream, const uint8_t *moe_ag);
int iamoe_q8_launch_moe(const m3moe::MoeArgsMx *moe, int chain_out, cudaStream_t stream);
size_t iamoe_q8_attn_qk_pages_bytes();
size_t iamoe_q8_attn_wo_pages_bytes();
size_t iamoe_q8_idx_pages_bytes();
size_t m3moe_router_pages_bytes();
size_t m3moe_gu_pages_bytes(int experts);
size_t m3moe_down_pages_bytes(int experts);
size_t m3moe_gu_pages4_bytes();
size_t m3moe_down_pages4_bytes();
size_t m3moe_shared_gu_bytes();
size_t m3moe_shared_down_bytes();
int m3moe_pack_router(const void *router_bf16, void *router_pages, cudaStream_t stream);
int m3moe_pack_gu4(const void *payload, const void *scales, void *gu_pages, cudaStream_t stream);
int m3moe_pack_down4(const void *payload, const void *scales, int rank, void *down_pages,
                     cudaStream_t stream);
int m3moe_pack_shared(const void *gu, const void *gu_scales, const void *down,
                      const void *down_scales, void *sh_gu, void *sh_down, cudaStream_t stream);
int m3moe_pack_gu(const void *payload, const void *scales, int n, int slot0, int shared,
                  void *gu_pages, cudaStream_t stream);
int m3moe_pack_down(const void *payload, const void *scales, int n, int slot0, int shared,
                    void *down_pages, cudaStream_t stream);
}

namespace {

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
torch::Tensor keep(const torch::Tensor &t) { return t.detach().clone(); }
void check_tensor(const torch::Tensor &t, const char *name, torch::ScalarType dtype,
                  torch::IntArrayRef shape, int device, bool row_aligned = false) {
  TORCH_CHECK(t.is_cuda() && t.device().index() == device, name, " must live on cuda:", device);
  TORCH_CHECK(t.scalar_type() == dtype, name, " has dtype ", t.scalar_type(), "; expected ", dtype);
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
  TORCH_CHECK(t.sizes() == shape, name, " has shape ", t.sizes(), "; expected ", shape);
  if (row_aligned) {
    const auto misalignment = reinterpret_cast<uintptr_t>(t.data_ptr()) % 16;
    TORCH_CHECK(misalignment == 0, name, " must be 16-byte aligned (its base address is ",
                misalignment,
                " bytes past a 16-byte boundary; the kernel reads and writes the rows with 16-byte "
                "vector accesses)");
  }
}

// -------------------------------------------------------------------------------------------------
// slab The arenas of one rank: a pool of layer slots (each an IA arena followed by a MoE arena),
// one allocation exported as one CUDA IPC handle and opened once by each peer. Layer i of a call
// uses slot i mod the pool size (the write-after-read argument: ia_moe_kernel.cu, "Arenas and
// epochs").
constexpr size_t kIaArenaBytes = m3ia::arena::kArenaBytes;
constexpr size_t kMoeArenaBytes = m3moe::arena::kArenaBytes;
constexpr size_t kPanelExtraBytes =
    ((size_t(m3ia::kQ) * m3ia::kH * sizeof(float) + 4095u) & ~size_t(4095u)) + 4096u;
constexpr size_t kSlotBytes = 2 * kIaArenaBytes + kMoeArenaBytes + kPanelExtraBytes;
static_assert(128u + m3ia::kQ * m3ia::arena::kSelRecPerTok * 16u <= 3200u);
static_assert(3200u + m3ia::kWorld * 4u <= 4096u);
constexpr int kMaxLayers = 256; // layers of one slab: a bound on the call's layer list
                                // (the served model has 68)
// The largest past of a call: positions and block counts stay in int32 (the multi-request stack's
// bound).
constexpr int64_t kMaxContext = int64_t(std::numeric_limits<int32_t>::max()) - 1024;
constexpr int kPoolDefault = 4;
constexpr int kPoolMin = 3; // below this a slot is reused while readers of its previous
                            // use may still run
static_assert(kSlotBytes % 4096 == 0, "arenas keep page alignment");
constexpr const char *kSlabCapsule = "high_tps_dcp8_slab";

struct Slab {
  int rank = 0, world = 0, device = 0, layers = 0, pool = 0;
  uint8_t *base = nullptr;
  uint8_t *peers[m3ia::kWorld] = {};
  bool closed = false;
  size_t bytes() const { return size_t(pool) * kSlotBytes; }
  int slot(int layer) const { return layer % pool; }
  uint8_t *ia_arena(int r, int layer, int panel = 0) const {
    return peers[r] + size_t(slot(layer)) * kSlotBytes + size_t(panel) * kIaArenaBytes;
  }
  float *panel_partial(int layer) const {
    return reinterpret_cast<float *>(ia_arena(rank, layer) + 2 * kIaArenaBytes + kMoeArenaBytes);
  }
  uint32_t *panel_barrier(int layer) const {
    return reinterpret_cast<uint32_t *>(ia_arena(rank, layer) + kSlotBytes - 4096u);
  }
  uint8_t *control_page(int r, int layer) const { return ia_arena(r, layer) + kSlotBytes - 4096u; }
  uint8_t *selection_records(int r, int layer) const { return control_page(r, layer) + 128u; }
  uint32_t *selection_ready(int r, int layer) const {
    return reinterpret_cast<uint32_t *>(control_page(r, layer) + 64u);
  }
  uint32_t *selection_acks(int layer) const {
    return reinterpret_cast<uint32_t *>(control_page(0, layer) + 3200u);
  }

  uint8_t *moe_arena(int r, int layer) const {
    return peers[r] + size_t(slot(layer)) * kSlotBytes + 2 * kIaArenaBytes;
  }
};

Slab *slab_of(const py::dict &state) {
  TORCH_CHECK(!state["closed"].cast<bool>(), "slab is closed");
  auto *s = static_cast<Slab *>(state["handle"].cast<py::capsule>().get_pointer());
  TORCH_CHECK(s != nullptr && !s->closed, "slab is closed");
  return s;
}

// Collective: allocate and zero this rank's slab, exchange the IPC handles, open the seven peers.
// pool: the number of layer slots (clamped to the layer count; at least kPoolMin for three or more
// layers). A failure on any rank (the co-residency check, the allocation, a peer import) is
// exchanged first and raised on every rank, after each rank has released what it mapped, so no rank
// is left waiting in a later collective.
py::dict slab_create(int64_t rank, int64_t world_size, int64_t device_index, int64_t layers,
                     int64_t pool) {
  TORCH_CHECK(world_size == m3ia::kWorld, "this stack requires the full 8-rank group");
  TORCH_CHECK(rank >= 0 && rank < world_size, "rank out of range");
  TORCH_CHECK(layers >= 1 && layers <= kMaxLayers, "1 .. ", kMaxLayers, " layers per slab");
  const int64_t pool_min = std::min<int64_t>(layers, kPoolMin);
  TORCH_CHECK(
      pool >= pool_min, "an arena pool of at least ", pool_min,
      " layer slots (a slot is reused only after every reader of its previous use has completed)");
  const int device = int(device_index);
  auto s = std::make_unique<Slab>();
  s->rank = int(rank);
  s->world = int(world_size);
  s->device = device;
  s->layers = int(layers);
  s->pool = int(std::min<int64_t>(pool, layers));
  py::module dist = py::module::import("torch.distributed");
  std::string handle(m3moe_ipc_handle_size(), '\0');
  std::string err;
  if (cudaSetDevice(device) != cudaSuccess)
    err = "cudaSetDevice failed";
  else if (const int init_rc = iamoe_q8_init(device))
    err = init_rc == -4
              ? std::string("the IA and MoE kernels cannot keep their 148 CTAs co-resident "
                            "(one per SM with its dynamic shared memory) on this device")
          : init_rc == -2
              ? std::string("the kernels' dynamic shared memory size cannot be set on this device")
              : "the kernel attributes cannot be set on this device (rc " +
                    std::to_string(init_rc) + ")";
  else {
    void *base = nullptr;
    if (m3moe_ipc_create(device, s->bytes(), &base, handle.data()))
      err = m3moe_ipc_error();
    s->base = static_cast<uint8_t *>(base);
  }
  // Release what this rank mapped before a collective failure is raised: the peers' slabs, then its
  // own (as slab_close, with a barrier in between when the peers' mappings exist).
  const auto release_peers = [&]() {
    for (int r = 0; r < m3ia::kWorld; ++r)
      if (r != s->rank && s->peers[r]) {
        m3moe_ipc_close(device, s->peers[r], 0);
        s->peers[r] = nullptr;
      }
  };
  const auto release_own = [&]() {
    if (s->base) {
      m3moe_ipc_close(device, s->base, 1);
      s->base = nullptr;
    }
  };
  py::list gathered(world_size);
  for (int i = 0; i < world_size; ++i)
    gathered[i] = py::none();
  dist.attr("all_gather_object")(gathered, py::make_tuple(py::bytes(handle), py::str(err)));
  for (int r = 0; r < world_size; ++r) {
    py::tuple m = gathered[r].cast<py::tuple>();
    const std::string e = m[1].cast<std::string>();
    if (!e.empty()) {
      release_own(); // no peer is mapped yet
      fail("arena slab allocation failed on rank " + std::to_string(r) + ": " + e);
    }
  }
  std::string import_error;
  for (int r = 0; r < world_size; ++r) {
    if (r == rank) {
      s->peers[r] = s->base;
      continue;
    }
    py::tuple m = gathered[r].cast<py::tuple>();
    const std::string h = m[0].cast<std::string>();
    void *p = nullptr;
    if (m3moe_ipc_open(device, h.data(), &p)) {
      import_error = std::string("peer ") + std::to_string(r) + ": " + m3moe_ipc_error();
      break;
    }
    s->peers[r] = static_cast<uint8_t *>(p);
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
      dist.attr("barrier")(); // every rank has unmapped its peers' slabs before any slab is freed
      release_own();
      fail("arena slab import failed on rank " + std::to_string(r) + ": " +
           errs[r].cast<std::string>());
    }
  dist.attr("barrier")();
  py::dict state;
  state["closed"] = false;
  state["layers"] = layers;
  state["pool"] = int64_t(s->pool);
  state["bytes"] = int64_t(s->bytes());
  state["handle"] = py::capsule(s.release(), kSlabCapsule);
  return state;
}

// Collective: unmap the peers' slabs and free this rank's (every rank passes its wait on the
// kernels first).
void slab_close(const py::dict &state) {
  if (state["closed"].cast<bool>())
    return;
  state["closed"] = true;
  auto *s = static_cast<Slab *>(state["handle"].cast<py::capsule>().get_pointer());
  if (s && !s->closed) {
    s->closed = true;
    cudaSetDevice(s->device);
    cudaDeviceSynchronize();
    try {
      py::module::import("torch.distributed").attr("barrier")();
    } catch (...) {
    }
    for (int r = 0; r < s->world; ++r)
      if (r != s->rank && s->peers[r]) {
        m3moe_ipc_close(s->device, s->peers[r], 0);
        s->peers[r] = nullptr;
      }
    try {
      py::module::import("torch.distributed").attr("barrier")();
    } catch (...) {
    }
    if (s->base) {
      m3moe_ipc_close(s->device, s->base, 1);
      s->base = nullptr;
    }
  }
}

} // namespace

// ------------------------------------------------------------------------------------------------
// attention half
namespace ia {

constexpr const char *kStateCapsule = "high_tps_ia_rank_state";
// Scale formats of the packed MXFP8 pages (m3ia_pack_mxfp8_pages): E8M0 bytes, or BF16 words for
// the pages whose MMA applies the scales in BF16 (the q / k projection and Wo pages).
constexpr int kScalesE8m0 = 0;
constexpr int kScalesBf16 = 1;
constexpr int kWoRowsPerPage = 16;       // a Wo half page: one 16-row tile of hidden rows over half
                                         // the rank's head columns
constexpr float kSoftmaxScale = 0.0625f; // 1 / sqrt(kD), kD = 256
static_assert(kSoftmaxScale * kSoftmaxScale * m3ia::kD == 1.0f, "softmax scale 1 / sqrt(256)");

struct RankState {
  int rank = 0, world = 0, device = 0;
  uint8_t *peers[m3ia::kWorld] = {};
  uint8_t *moe_arena = nullptr; // the layer's MoE arena on this rank
                                // (its epoch words advance with the IA arena's)
  bool closed = false;
  int64_t max_context = 0; // the largest past of a call (rope rows and block-table pitch follow)
  int idx_lookahead = 0;
  int panel = 0, active_heads = 16;
  uint8_t *result_peers[m3ia::kWorld] = {};
  float *partial = nullptr;
  uint32_t *barrier = nullptr;
  uint8_t *selection_records = nullptr;
  uint32_t *selection_ready = nullptr, *selection_ack = nullptr;
};

RankState *get_state(const py::dict &state) {
  TORCH_CHECK(!state["closed"].cast<bool>(), "state is closed");
  auto *rs = static_cast<RankState *>(state["handle"].cast<py::capsule>().get_pointer());
  TORCH_CHECK(rs != nullptr && !rs->closed, "state is closed");
  return rs;
}

// The attention and index halves of one layer on this rank: the packed projection pages (the rank's
// 16 query heads + the K head; the rank's two index heads + the index K head), the Wo half pages
// and the norms; `slot` is the layer's index in the call (its arena pool slot follows from it).
py::dict plan_layer(const py::dict &slab, int64_t slot, int64_t rank, int64_t world_size,
                    int64_t device_index, int64_t max_context, const torch::Tensor &input_gamma,
                    const torch::Tensor &q_gamma, const torch::Tensor &k_gamma,
                    const torch::Tensor &wq, const torch::Tensor &wq_scales,
                    const torch::Tensor &wk, const torch::Tensor &wk_scales,
                    const torch::Tensor &wo, const torch::Tensor &wo_scales,
                    const torch::Tensor &idx_wq, const torch::Tensor &idx_wq_scales,
                    const torch::Tensor &idx_wk, const torch::Tensor &idx_wk_scales,
                    const torch::Tensor &idx_q_gamma, const torch::Tensor &idx_k_gamma,
                    const torch::Tensor &idx_compress_query, int64_t idx_lookahead, int64_t panel,
                    int64_t active_heads) {
  Slab *s = slab_of(slab);
  TORCH_CHECK(world_size == m3ia::kWorld && rank == s->rank && device_index == s->device,
              "the layer's rank / world / device must be the slab's");
  TORCH_CHECK(slot >= 0 && slot < s->layers, "layer index outside the slab");
  TORCH_CHECK(max_context >= 0 && max_context <= kMaxContext, "max_context must lie in [0, ",
              kMaxContext, "]");
  TORCH_CHECK(idx_lookahead == 0 || idx_lookahead == 1, "idx_lookahead must be 0 or 1");
  const int device = s->device;
  check_cuda(cudaSetDevice(device), "cudaSetDevice");
  constexpr int H = m3ia::kMaxHeads;
  constexpr int IH = m3ia::kIdxHeadsPerRank;
  TORCH_CHECK(panel == 0 || panel == 1, "attention panel must be 0 or 1");
  TORCH_CHECK(active_heads >= 0 && active_heads <= H, "invalid active head count");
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
  check_tensor(idx_wq, "idx_wq", torch::kUInt8, {int64_t(IH) * m3ia::kIdxDim, m3ia::kH}, device);
  check_tensor(idx_wq_scales, "idx_wq_scales", torch::kUInt8,
               {int64_t(IH) * m3ia::kIdxDim, m3ia::kG}, device);
  check_tensor(idx_wk, "idx_wk", torch::kUInt8, {m3ia::kIdxDim, m3ia::kH}, device);
  check_tensor(idx_wk_scales, "idx_wk_scales", torch::kUInt8, {m3ia::kIdxDim, m3ia::kG}, device);
  check_tensor(idx_q_gamma, "idx_q_gamma", torch::kBFloat16, {m3ia::kIdxDim}, device);
  check_tensor(idx_k_gamma, "idx_k_gamma", torch::kBFloat16, {m3ia::kIdxDim}, device);
  check_tensor(idx_compress_query, "idx_compress_query", torch::kBFloat16, {m3ia::kIdxDim}, device);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(device).stream();

  auto *rs = new RankState;
  rs->rank = s->rank;
  rs->world = s->world;
  rs->device = device;
  rs->max_context = max_context;
  rs->idx_lookahead = int(idx_lookahead);
  rs->panel = int(panel);
  rs->active_heads = int(active_heads);
  rs->partial = s->panel_partial(int(slot));
  rs->barrier = s->panel_barrier(int(slot));
  rs->selection_records = s->selection_records(s->rank, int(slot));
  rs->selection_ready = s->selection_ready(s->rank, int(slot));
  rs->selection_ack = s->selection_acks(int(slot)) + s->rank;
  for (int r = 0; r < m3ia::kWorld; ++r) {
    rs->peers[r] = s->ia_arena(r, int(slot), int(panel));
    rs->result_peers[r] = s->ia_arena(r, int(slot));
  }
  rs->moe_arena = panel == 0 ? s->moe_arena(s->rank, int(slot)) : nullptr;

  py::dict t;
  {
    if (s->rank != 0) {
      auto payload = torch::cat({wq, wk}).contiguous();
      auto scales = torch::cat({wq_scales, wk_scales}).contiguous();
      auto qk_pages = u8(int64_t(iamoe_q8_attn_qk_pages_bytes()), device);
      int rc = m3ia_pack_mxfp8_pages(dptr(payload), dptr(scales), (H + 1) * m3ia::kD, m3ia::kH,
                                     m3ia::kQkRowsPerPage, m3ia::kProjPageK, kScalesBf16,
                                     qk_pages.data_ptr(), stream);
      if (rc)
        fail("attention qk page packing failed rc=" + std::to_string(rc));
      auto wo_pages = u8(int64_t(iamoe_q8_attn_wo_pages_bytes()), device);
      rc = m3ia_pack_mxfp8_pages(dptr(wo), dptr(wo_scales), m3ia::kH, H * m3ia::kV, kWoRowsPerPage,
                                 H * m3ia::kV / 2, kScalesBf16, wo_pages.data_ptr(), stream);
      if (rc)
        fail("attention wo half-page packing failed rc=" + std::to_string(rc));
      t["qk_pages"] = qk_pages;
      t["wo_pages"] = wo_pages;
    } else {
      t["qk_pages"] = u8(0, device);
      t["wo_pages"] = u8(0, device);
    }
    t["input_gamma"] = keep(input_gamma);
    t["q_gamma"] = keep(q_gamma);
    t["k_gamma"] = keep(k_gamma);
    t["idx_q_gamma"] = keep(idx_q_gamma);
    t["idx_k_gamma"] = keep(idx_k_gamma);
    t["idx_compress_query"] = keep(idx_compress_query);
  }
  check_cuda(cudaStreamSynchronize(stream), "weight preparation");
  py::dict state;
  state["handle"] = py::capsule(rs, kStateCapsule);
  state["tensors"] = t;
  state["closed"] = false;
  state["slot"] = slot;
  int64_t retained = 0;
  for (auto item : t) {
    const auto tt = item.second.cast<torch::Tensor>();
    retained += tt.numel() * tt.element_size();
  }
  state["retained_bytes"] = retained;
  return state;
}

// The step's request and the layer's pools on this rank. table: the request table of the step
// (int32 [132]: n_tokens = 8, n_requests = 1, past at word 4, the resident request id at word 68);
// block_tables: int32 [rows, pitch] (page i of resident request rid at block_tables[rid, i]), pitch
// x 512 >= max_context + 8. Pools of P pages: cache (ranks 1..7) uint8 [512 P, 1, 256], the E4M3 K
// rows; idx_cache / idx_cache_scales (rank 0) uint8 [32 P, 4, 64] / [32 P, 4, 8], the index keys;
// idx_tail (rank 0) bf16 [rows, 32, 128], the raw index-key ring of every resident request. rope
// holds max_context + 8 rows at least.
m3ia::MegaArgs build_args(const py::dict &state, const torch::Tensor &table,
                          const torch::Tensor &block_tables, const torch::Tensor &x,
                          const torch::Tensor &residual, const torch::Tensor &positions,
                          const torch::Tensor &rope, const torch::Tensor &cache,
                          const torch::Tensor &idx_cache, const torch::Tensor &idx_cache_scales,
                          const torch::Tensor &idx_tail, int64_t idx_force_begin,
                          int64_t idx_force_end, const torch::Tensor &attn_out,
                          const torch::Tensor &residual_out, const torch::Tensor &x_idx) {
  RankState *rs = get_state(state);
  const int device = rs->device;
  py::dict t = state["tensors"].cast<py::dict>();

  check_tensor(table, "table", torch::kInt32, {m3ia::kTableWords}, device);
  TORCH_CHECK(block_tables.is_cuda() && block_tables.device().index() == device &&
                  block_tables.scalar_type() == torch::kInt32 && block_tables.is_contiguous() &&
                  block_tables.dim() == 2 && block_tables.size(0) >= 1,
              "block_tables must be a contiguous int32 [rows, pitch] tensor on cuda:", device);
  const int64_t pitch = block_tables.size(1);
  TORCH_CHECK(pitch * m3ia::kPageTokens >= rs->max_context + m3ia::kQ &&
                  pitch <= std::numeric_limits<int>::max(),
              "block_tables must hold the pages of max_context + 8 = ", rs->max_context + m3ia::kQ,
              " rows per request (",
              (rs->max_context + m3ia::kQ + m3ia::kPageTokens - 1) / m3ia::kPageTokens,
              " entries), got ", pitch);
  TORCH_CHECK(idx_force_begin >= 0 && idx_force_end >= 1 &&
                  idx_force_begin + idx_force_end <= m3ia::kTopK,
              "idx_force_begin >= 0, idx_force_end >= 1 and their sum must be at most 128");
  check_tensor(x, "x", torch::kBFloat16, {m3ia::kQ, m3ia::kH}, device);
  check_tensor(residual, "residual", torch::kBFloat16, {m3ia::kQ, m3ia::kH}, device);
  check_tensor(positions, "positions", torch::kInt64, {m3ia::kQ}, device);
  TORCH_CHECK(rope.is_cuda() && rope.device().index() == device &&
                  rope.scalar_type() == torch::kFloat32 && rope.is_contiguous() &&
                  rope.dim() == 2 && rope.size(1) == m3ia::kR,
              "rope must be a contiguous FP32 [rows, 64] table on cuda:", device);
  TORCH_CHECK(rope.size(0) >= rs->max_context + m3ia::kQ,
              "rope must hold max_context + 8 = ", rs->max_context + m3ia::kQ, " rows, got ",
              rope.size(0));
  check_tensor(attn_out, "attn_out", torch::kBFloat16, {m3ia::kQ, m3ia::kH}, device);
  check_tensor(residual_out, "residual_out", torch::kBFloat16, {m3ia::kQ, m3ia::kH}, device);
  check_tensor(x_idx, "x_idx", torch::kBFloat16, {m3ia::kQ, m3ia::kH}, device);
  if (rs->rank != 0) {
    TORCH_CHECK(cache.dim() == 3 && cache.size(0) >= m3ia::kPageTokens &&
                    cache.size(0) % m3ia::kPageTokens == 0,
                "cache must be the K pool [512 x pages, 1, 256]");
    check_tensor(cache, "cache", torch::kUInt8, {cache.size(0), 1, m3ia::kD}, device, true);
    TORCH_CHECK(idx_cache.numel() == 0 && idx_cache_scales.numel() == 0 && idx_tail.numel() == 0,
                "attention ranks hold no index-key pools");
  } else {
    TORCH_CHECK(cache.numel() == 0, "the indexer rank holds no K pool");
    TORCH_CHECK(idx_cache.dim() == 3 && idx_cache.size(0) >= m3ia::kPageBlocks &&
                    idx_cache.size(0) % m3ia::kPageBlocks == 0,
                "idx_cache must be the index-key pool [32 x pages, 4, 64]");
    const int64_t slots = idx_cache.size(0);
    check_tensor(idx_cache, "idx_cache", torch::kUInt8, {slots, m3ia::kIdxCentroids, 64}, device);
    check_tensor(idx_cache_scales, "idx_cache_scales", torch::kUInt8,
                 {slots, m3ia::kIdxCentroids, 8}, device);
    check_tensor(idx_tail, "idx_tail", torch::kBFloat16,
                 {block_tables.size(0), m3ia::kIdxRingSlots32, m3ia::kIdxDim}, device);
  }
  m3ia::MegaArgs a{};
  a.rank = rs->rank;
  a.table = static_cast<const int32_t *>(table.data_ptr());
  a.past = a.table + m3ia::kWordPast;
  a.req_id = a.table + m3ia::kWordReqId;
  a.block_tables = static_cast<const int32_t *>(block_tables.data_ptr());
  a.table_pitch = int(pitch);
  a.moe_arena = rs->moe_arena;
  for (int r = 0; r < m3ia::kWorld; ++r)
    a.peers[r] = rs->peers[r];
  a.softmax_scale = kSoftmaxScale;
  std::memcpy(&a.idx_score_scale, &m3ia::kIdxSmScaleBits, sizeof(a.idx_score_scale));
  a.idx_q_eps = m3ia::kRmsNormEps;
  a.idx_k_eps = m3ia::kRmsNormEps;
  a.idx_force_begin = int(idx_force_begin);
  a.idx_force_end = int(idx_force_end);
  a.x = static_cast<const __nv_bfloat16 *>(x.data_ptr());
  a.x_idx = static_cast<const __nv_bfloat16 *>(x_idx.data_ptr());
  a.residual = static_cast<const __nv_bfloat16 *>(residual.data_ptr());
  a.input_gamma = static_cast<const __nv_bfloat16 *>(tensor_of(t, "input_gamma").data_ptr());
  a.q_gamma = static_cast<const __nv_bfloat16 *>(tensor_of(t, "q_gamma").data_ptr());
  a.k_gamma = static_cast<const __nv_bfloat16 *>(tensor_of(t, "k_gamma").data_ptr());
  a.positions = static_cast<const int64_t *>(positions.data_ptr());
  a.rope = static_cast<const float *>(rope.data_ptr());
  a.cache = static_cast<uint8_t *>(cache.data_ptr());
  a.idx_cache = static_cast<uint8_t *>(idx_cache.data_ptr());
  a.idx_cache_scales = static_cast<uint8_t *>(idx_cache_scales.data_ptr());
  a.idx_tail = static_cast<__nv_bfloat16 *>(idx_tail.data_ptr());
  a.idx_compress_query =
      static_cast<const __nv_bfloat16 *>(tensor_of(t, "idx_compress_query").data_ptr());
  a.idx_lookahead = rs->idx_lookahead;
  a.qk_pages = static_cast<const uint8_t *>(tensor_of(t, "qk_pages").data_ptr());
  a.wo_pages = static_cast<const uint8_t *>(tensor_of(t, "wo_pages").data_ptr());
  a.idx_pages = nullptr;
  a.idx_q_gamma = static_cast<const __nv_bfloat16 *>(tensor_of(t, "idx_q_gamma").data_ptr());
  a.idx_k_gamma = static_cast<const __nv_bfloat16 *>(tensor_of(t, "idx_k_gamma").data_ptr());
  a.attn_out = static_cast<__nv_bfloat16 *>(attn_out.data_ptr());
  a.attn_residual_out = static_cast<__nv_bfloat16 *>(residual_out.data_ptr());
  a.panel = rs->panel;
  a.active_heads = rs->active_heads;
  a.panel_partial = rs->partial;
  a.panel_barrier = rs->barrier;
  a.selection_records = rs->selection_records;
  a.selection_ready = rs->selection_ready;
  a.selection_ack = rs->selection_ack;
  for (int r = 0; r < m3ia::kWorld; ++r)
    a.result_peers[r] = rs->result_peers[r];
  return a;
}

void close_state(const py::dict &state) {
  if (state["closed"].cast<bool>())
    return;
  state["closed"] = true;
  auto *rs = static_cast<RankState *>(state["handle"].cast<py::capsule>().get_pointer());
  if (rs && !rs->closed)
    rs->closed = true;
  state["tensors"] = py::dict();
}

} // namespace ia

// -------------------------------------------------------------------------------------------------
// MoE half
namespace moe {

constexpr const char *kStateCapsule = "high_tps_moe_rank_state";

struct RankState {
  int rank = 0, world = 0, device = 0, experts = 0, layer = 0;
  uint8_t *peers[m3moe::kWorld] = {};
  bool closed = false;
};

RankState *state_of(const py::dict &state) {
  TORCH_CHECK(!state["closed"].cast<bool>(), "MoE state already closed");
  auto *rs = static_cast<RankState *>(state["handle"].cast<py::capsule>().get_pointer());
  TORCH_CHECK(rs != nullptr && !rs->closed, "MoE state already closed");
  return rs;
}

void check_shared(const torch::Tensor &sh_gate_up, const torch::Tensor &sh_gate_up_scales,
                  const torch::Tensor &sh_down, const torch::Tensor &sh_down_scales, int device) {
  check_tensor(sh_gate_up, "sh_gate_up", torch::kUInt8, {m3moe::kSharedGateUpRows, m3moe::kH},
               device);
  check_tensor(sh_gate_up_scales, "sh_gate_up_scales", torch::kUInt8,
               {m3moe::kSharedGateUpRows, m3moe::kG}, device);
  check_tensor(sh_down, "sh_down", torch::kUInt8, {m3moe::kH, m3moe::kSharedF}, device);
  check_tensor(sh_down_scales, "sh_down_scales", torch::kUInt8, {m3moe::kH, m3moe::kSharedFGroups},
               device);
}

RankState *begin(const py::dict &slab, int64_t layer, int64_t rank, int64_t world_size,
                 int64_t device_index) {
  Slab *s = slab_of(slab);
  TORCH_CHECK(world_size == m3moe::kWorld && rank == s->rank && device_index == s->device,
              "the layer's rank / world / device must be the slab's");
  TORCH_CHECK(layer >= 0 && layer < s->layers, "layer index outside the slab");
  check_cuda(cudaSetDevice(s->device), "cudaSetDevice");
  auto *rs = new RankState;
  rs->rank = s->rank;
  rs->world = s->world;
  rs->device = s->device;
  rs->layer = int(layer);
  for (int r = 0; r < m3moe::kWorld; ++r)
    rs->peers[r] = s->moe_arena(r, int(layer));
  return rs;
}

py::dict finish(RankState *rs, py::dict state, py::dict t) {
  state["handle"] = py::capsule(rs, kStateCapsule);
  state["tensors"] = t;
  state["closed"] = false;
  state["layer"] = int64_t(rs->layer);
  int64_t retained = 0;
  for (auto item : t) {
    const auto tensor = item.second.cast<torch::Tensor>();
    retained += tensor.numel() * tensor.element_size();
  }
  state["retained_bytes"] = retained;
  state["arena_bytes"] = int64_t(kMoeArenaBytes);
  return state;
}

// MXFP8 routed experts: gate_up [E, 1280, 7168] for E routed experts, 4 <= E <= 384; with E < 384
// the layer is the dense-FFN form (router zero, bias 1 on experts 0 .. E - 1 and 0 elsewhere),
// whose top-4 selection never leaves the E slots. The packer stores the checkpoint gate in BF16
// K pages. The shared expert's four tensors are all given or all None; None
// is a layer without a shared expert (the served model's dense-FFN layers): its shared slot holds
// zero pages, so the shared units add +0.
py::dict plan(const py::dict &slab, int64_t layer, int64_t rank, int64_t world_size,
              int64_t device_index, const torch::Tensor &norm_weight, const torch::Tensor &router,
              const torch::Tensor &bias, const torch::Tensor &gate_up,
              const torch::Tensor &gate_up_scales, const torch::Tensor &down,
              const torch::Tensor &down_scales, const std::optional<torch::Tensor> &sh_gate_up,
              const std::optional<torch::Tensor> &sh_gate_up_scales,
              const std::optional<torch::Tensor> &sh_down,
              const std::optional<torch::Tensor> &sh_down_scales) {
  const int given = int(sh_gate_up.has_value()) + int(sh_gate_up_scales.has_value()) +
                    int(sh_down.has_value()) + int(sh_down_scales.has_value());
  TORCH_CHECK(given == 0 || given == 4,
              "the shared expert's four tensors are all given or all None (no shared expert)");
  const bool shared = given == 4;
  TORCH_CHECK(gate_up.dim() == 3, "gate_up must be [experts, 1280, 7168]");
  const int64_t E = gate_up.size(0);
  TORCH_CHECK(E >= m3moe::kTopExperts && E <= m3moe::kExperts,
              "gate_up must hold 4 .. 384 experts");
  TORCH_CHECK(
      shared || E < m3moe::kExperts,
      "an MXFP8 layer without a shared expert is the dense-FFN form (fewer than 384 experts)");
  RankState *rs = begin(slab, layer, rank, world_size, device_index);
  const int device = rs->device;
  check_tensor(norm_weight, "norm_weight", torch::kBFloat16, {m3moe::kH}, device);
  TORCH_CHECK(router.scalar_type() == torch::kFloat32 || router.scalar_type() == torch::kBFloat16,
              "router must be FP32 or BF16");
  check_tensor(router, "router", router.scalar_type(), {m3moe::kExperts, m3moe::kH}, device);
  check_tensor(bias, "bias", torch::kFloat32, {m3moe::kExperts}, device);
  check_tensor(gate_up, "gate_up", torch::kUInt8, {E, m3moe::kRoutedGateUpRows, m3moe::kH}, device);
  check_tensor(gate_up_scales, "gate_up_scales", torch::kUInt8,
               {E, m3moe::kRoutedGateUpRows, m3moe::kG}, device);
  check_tensor(down, "down", torch::kUInt8, {E, m3moe::kH, m3moe::kRoutedF}, device);
  check_tensor(down_scales, "down_scales", torch::kUInt8, {E, m3moe::kH, m3moe::kRoutedFGroups},
               device);
  if (shared)
    check_shared(*sh_gate_up, *sh_gate_up_scales, *sh_down, *sh_down_scales, device);
  if (E < m3moe::kExperts) {
    const bool zero_router = !router.ne(0).any().item<bool>();
    const auto b = bias.to(torch::kCPU);
    const bool dense_bias = b.slice(0, 0, E).eq(1.0f).all().item<bool>() &&
                            b.slice(0, E, m3moe::kExperts).eq(0.0f).all().item<bool>();
    TORCH_CHECK(zero_router && dense_bias, "a layer with fewer than 384 routed experts is the "
                                           "dense-FFN form: router zero, bias 1 on experts 0 .. "
                                           "E - 1 and 0 elsewhere");
  }
  rs->experts = int(E);
  py::dict state, t;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(device).stream();
  {
    // Slot E of the routed page buffers holds the shared expert's pages (zero without one).
    auto router_pages = u8(int64_t(m3moe_router_pages_bytes()), device);
    auto gu_pages = u8(int64_t(m3moe_gu_pages_bytes(int(E))), device);
    auto down_pages = u8(int64_t(m3moe_down_pages_bytes(int(E))), device);
    auto router_bf16 = router.to(torch::kBFloat16);
    int rc = m3moe_pack_router(router_bf16.data_ptr(), router_pages.data_ptr(), stream);
    if (!rc)
      rc = m3moe_pack_gu(gate_up.data_ptr(), gate_up_scales.data_ptr(), int(E), 0, 0,
                         gu_pages.data_ptr(), stream);
    if (!rc)
      rc = m3moe_pack_down(down.data_ptr(), down_scales.data_ptr(), int(E), 0, 0,
                           down_pages.data_ptr(), stream);
    if (!rc && shared)
      rc = m3moe_pack_gu(sh_gate_up->data_ptr(), sh_gate_up_scales->data_ptr(), 1, int(E), 1,
                         gu_pages.data_ptr(), stream);
    if (!rc && shared)
      rc = m3moe_pack_down(sh_down->data_ptr(), sh_down_scales->data_ptr(), 1, int(E), 1,
                           down_pages.data_ptr(), stream);
    if (!rc && !shared) {
      gu_pages.narrow(0, E * int64_t(m3moe::kGuExpertBytes), int64_t(m3moe::kGuExpertBytes))
          .zero_();
      down_pages.narrow(0, E * int64_t(m3moe::kDownExpertBytes), int64_t(m3moe::kDownExpertBytes))
          .zero_();
    }
    if (rc)
      fail("moe page packing failed rc=" + std::to_string(rc));
    t["router_pages"] = router_pages;
    t["gu_pages"] = gu_pages;
    t["down_pages"] = down_pages;
    t["norm_weight"] = keep(norm_weight);
    t["bias"] = keep(bias);
  }
  check_cuda(cudaStreamSynchronize(stream), "weight preparation");
  state["page_format"] = int64_t(m3moe::kPageFormat);
  state["packer_format"] = std::string(m3moe::kPackerFormatReceipt);
  state["nvfp4"] = false;
  state["experts"] = E;
  return finish(rs, state, t);
}

// Sparse layer with NVFP4 routed experts (checkpoint-native codes and E4M3 block scales of 16, the
// per-expert gate_up / down global scales), the FP32 router gate and the MXFP8 shared expert.
py::dict plan_nvfp4(const py::dict &slab, int64_t layer, int64_t rank, int64_t world_size,
                    int64_t device_index, const torch::Tensor &norm_weight,
                    const torch::Tensor &router, const torch::Tensor &bias,
                    const torch::Tensor &gate_up_fp4, const torch::Tensor &gate_up_fp4_scales,
                    const torch::Tensor &down_fp4, const torch::Tensor &down_fp4_scales,
                    const torch::Tensor &gate_up_global, const torch::Tensor &down_global,
                    const torch::Tensor &down_input_global, const torch::Tensor &sh_gate_up,
                    const torch::Tensor &sh_gate_up_scales, const torch::Tensor &sh_down,
                    const torch::Tensor &sh_down_scales) {
  RankState *rs = begin(slab, layer, rank, world_size, device_index);
  const int device = rs->device;
  check_tensor(norm_weight, "norm_weight", torch::kBFloat16, {m3moe::kH}, device);
  TORCH_CHECK(router.scalar_type() == torch::kFloat32 || router.scalar_type() == torch::kBFloat16,
              "router must be FP32 or BF16");
  check_tensor(router, "router", router.scalar_type(), {m3moe::kExperts, m3moe::kH}, device);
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
  check_shared(sh_gate_up, sh_gate_up_scales, sh_down, sh_down_scales, device);
  // Each global scale must be positive and finite with a finite FP32 reciprocal (the kernel's
  // dequantization factor g1 / g2); the first offending entry is named.
  const auto check_global = [](const torch::Tensor &g, const char *gname) {
    const auto bad_mask = (g <= 0) | ~torch::isfinite(g) | ~torch::isfinite(torch::reciprocal(g));
    const auto bad = bad_mask.nonzero().flatten();
    if (bad.numel() != 0) {
      const int64_t e = bad[0].item<int64_t>();
      TORCH_CHECK(
          false, gname, "[", e, "] = ", g[e].item<float>(),
          ": every NVFP4 global scale must be positive and finite with a finite FP32 reciprocal");
    }
  };
  check_global(gate_up_global, "gate_up_global");
  check_global(down_global, "down_global");
  check_global(down_input_global, "down_input_global");
  rs->experts = m3moe::kExperts;
  py::dict state, t;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(device).stream();
  {
    auto router_pages = u8(int64_t(m3moe_router_pages_bytes()), device);
    auto gu_pages = u8(int64_t(m3moe_gu_pages4_bytes()), device);
    auto down_pages = u8(int64_t(m3moe_down_pages4_bytes()), device);
    auto sh_gu_pages = u8(int64_t(m3moe_shared_gu_bytes()), device);
    auto sh_down_pages = u8(int64_t(m3moe_shared_down_bytes()), device);
    auto router_bf16 = router.to(torch::kBFloat16);
    int rc = m3moe_pack_router(router_bf16.data_ptr(), router_pages.data_ptr(), stream);
    if (!rc)
      rc = m3moe_pack_gu4(gate_up_fp4.data_ptr(), gate_up_fp4_scales.data_ptr(),
                          gu_pages.data_ptr(), stream);
    // The NVFP4 Down packer writes each expert's items in this rank's spread order (item 2 i + h of
    // sibling slab g holds pages down_spread_page(g, rank, 2 i) and (g, rank, 2 i + 1) over K half
    // h), so down_pages belongs to this rank alone; the launch carries the same rank as
    // MoeArgsMx.rank.
    if (!rc)
      rc = m3moe_pack_down4(down_fp4.data_ptr(), down_fp4_scales.data_ptr(), rs->rank,
                            down_pages.data_ptr(), stream);
    if (!rc)
      rc = m3moe_pack_shared(sh_gate_up.data_ptr(), sh_gate_up_scales.data_ptr(),
                             sh_down.data_ptr(), sh_down_scales.data_ptr(), sh_gu_pages.data_ptr(),
                             sh_down_pages.data_ptr(), stream);
    if (rc)
      fail("moe page packing failed rc=" + std::to_string(rc));
    t["router_pages"] = router_pages;
    t["gu_pages"] = gu_pages;
    t["down_pages"] = down_pages;
    t["sh_gu_pages"] = sh_gu_pages;
    t["sh_down_pages"] = sh_down_pages;
    // FP32 dequantization factors: correctly rounded reciprocals of the encode scales.
    t["g1"] = torch::reciprocal(gate_up_global).contiguous();
    t["down_input_global"] = keep(down_input_global);
    auto alpha2 = down_input_global.cpu().reciprocal() * down_global.cpu().reciprocal();
    t["alpha2"] = alpha2.to(down_global.device()).contiguous();
    t["norm_weight"] = keep(norm_weight);
    t["bias"] = keep(bias);
  }
  check_cuda(cudaStreamSynchronize(stream), "weight preparation");
  state["page_format"] = int64_t(m3moe::kPageFormatNvfp4);
  state["packer_format"] = std::string(m3moe::kPackerFormatReceiptNvfp4);
  state["nvfp4"] = true;
  state["experts"] = int64_t(m3moe::kExperts);
  return finish(rs, state, t);
}

// A layer whose MoE pages another plan packed (the multi-request stack's plan of the same layer,
// whose packers write the same page formats): the tensors are referenced, not copied. pages: its
// router_pages (the BF16 gate's K pages), gu_pages, down_pages, norm_weight, bias and, with NVFP4
// experts, sh_gu_pages, sh_down_pages, g1, alpha2 and down_input_global. experts: E (384 under
// NVFP4); shared: an MXFP8 layer whose slot E holds the shared expert. An MXFP8 layer without one
// (the dense-FFN form) gets zero shared pages of its own, so the shared units add +0.
py::dict plan_adopt(const py::dict &slab, int64_t layer, int64_t rank, int64_t world_size,
                    int64_t device_index, const py::dict &pages, bool nvfp4, int64_t experts,
                    bool shared) {
  TORCH_CHECK(experts >= m3moe::kTopExperts && experts <= m3moe::kExperts,
              "4 .. 384 routed experts");
  TORCH_CHECK(!nvfp4 || (experts == m3moe::kExperts && !shared),
              "NVFP4 routed experts: 384 experts and separate shared pages");
  TORCH_CHECK(nvfp4 || shared || experts < m3moe::kExperts,
              "an MXFP8 layer without a shared expert is the dense-FFN form (fewer than 384 "
              "experts)");
  RankState *rs = begin(slab, layer, rank, world_size, device_index);
  const int device = rs->device;
  const auto adopt = [&](const char *name, int64_t bytes, torch::ScalarType dtype,
                         int64_t elems) -> torch::Tensor {
    TORCH_CHECK(pages.contains(name), "adopted MoE pages lack ", name);
    const auto v = pages[name].cast<torch::Tensor>();
    if (bytes >= 0)
      check_tensor(v, name, torch::kUInt8, {bytes}, device, true);
    else
      check_tensor(v, name, dtype, {elems}, device);
    return v;
  };
  py::dict state, t;
  const int64_t slots = experts + (shared ? 1 : 0);
  t["router_pages"] = adopt("router_pages", int64_t(m3moe_router_pages_bytes()), torch::kUInt8, 0);
  t["gu_pages"] = adopt(
      "gu_pages", nvfp4 ? int64_t(m3moe_gu_pages4_bytes()) : slots * int64_t(m3moe::kGuExpertBytes),
      torch::kUInt8, 0);
  t["down_pages"] =
      adopt("down_pages",
            nvfp4 ? int64_t(m3moe_down_pages4_bytes()) : slots * int64_t(m3moe::kDownExpertBytes),
            torch::kUInt8, 0);
  t["norm_weight"] = adopt("norm_weight", -1, torch::kBFloat16, m3moe::kH);
  t["bias"] = adopt("bias", -1, torch::kFloat32, m3moe::kExperts);
  if (nvfp4) {
    t["sh_gu_pages"] = adopt("sh_gu_pages", int64_t(m3moe_shared_gu_bytes()), torch::kUInt8, 0);
    t["sh_down_pages"] =
        adopt("sh_down_pages", int64_t(m3moe_shared_down_bytes()), torch::kUInt8, 0);
    t["g1"] = adopt("g1", -1, torch::kFloat32, m3moe::kExperts);
    t["alpha2"] = adopt("alpha2", -1, torch::kFloat32, m3moe::kExperts);
    t["down_input_global"] = adopt("down_input_global", -1, torch::kFloat32, m3moe::kExperts);
  } else if (!shared) {
    auto opts = torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA, device);
    t["sh_gu_pages"] = torch::zeros({int64_t(m3moe_shared_gu_bytes())}, opts);
    t["sh_down_pages"] = torch::zeros({int64_t(m3moe_shared_down_bytes())}, opts);
  }
  rs->experts = int(experts);
  check_cuda(cudaStreamSynchronize(at::cuda::getCurrentCUDAStream(device).stream()),
             "adopted MoE pages");
  state["page_format"] = int64_t(nvfp4 ? m3moe::kPageFormatNvfp4 : m3moe::kPageFormat);
  state["packer_format"] =
      std::string(nvfp4 ? m3moe::kPackerFormatReceiptNvfp4 : m3moe::kPackerFormatReceipt);
  state["nvfp4"] = nvfp4;
  state["experts"] = experts;
  return finish(rs, state, t);
}

m3moe::MoeArgsMx build_args(const py::dict &state, const torch::Tensor &attn_out,
                            const torch::Tensor &residual, const torch::Tensor &hidden_states,
                            const torch::Tensor &residual_out, const torch::Tensor &output,
                            const torch::Tensor &route_ids) {
  const bool tagged = state.contains("page_format") && state.contains("nvfp4");
  const bool nvfp4 = tagged && state["nvfp4"].cast<bool>();
  const int64_t want = nvfp4 ? m3moe::kPageFormatNvfp4 : m3moe::kPageFormat;
  TORCH_CHECK(tagged && state["page_format"].cast<int64_t>() == want,
              "MoE plan receipt carries weight page format ",
              state.contains("page_format") ? std::to_string(state["page_format"].cast<int64_t>())
                                            : std::string("none"),
              " and expert-format tag ",
              state.contains("nvfp4") ? (state["nvfp4"].cast<bool>() ? "NVFP4" : "MXFP8") : "none",
              " but this kernel consumes format ", want,
              "; pages packed by another version of this module are not interchangeable: re-plan "
              "with this version");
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
    m.alpha2 = static_cast<const float *>(tensor_of(t, "alpha2").data_ptr());
    m.down_input_global = static_cast<const float *>(tensor_of(t, "down_input_global").data_ptr());
    m.nvfp4 = 1;
  } else {
    // the shared expert: slot E of the routed page buffers, or zero pages of the layer's own
    // (an adopted layer without one)
    const bool own_shared = t.contains("sh_gu_pages");
    m.sh_gu_pages = own_shared
                        ? static_cast<const uint8_t *>(tensor_of(t, "sh_gu_pages").data_ptr())
                        : m.gu_pages + size_t(rs->experts) * m3moe::kGuExpertBytes;
    m.sh_down_pages = own_shared
                          ? static_cast<const uint8_t *>(tensor_of(t, "sh_down_pages").data_ptr())
                          : m.down_pages + size_t(rs->experts) * m3moe::kDownExpertBytes;
    m.g1 = m.alpha2 = m.down_input_global = nullptr;
    m.nvfp4 = 0;
  }
  return m;
}

void close_state(const py::dict &state) {
  if (state["closed"].cast<bool>())
    return;
  state["closed"] = true;
  auto *rs = static_cast<RankState *>(state["handle"].cast<py::capsule>().get_pointer());
  if (rs && !rs->closed)
    rs->closed = true;
  state["tensors"] = py::dict();
}

} // namespace moe

namespace {

py::bytes ia_args(const py::dict &ia_state, const torch::Tensor &table,
                  const torch::Tensor &block_tables, const torch::Tensor &x,
                  const torch::Tensor &residual, const torch::Tensor &positions,
                  const torch::Tensor &rope, const torch::Tensor &cache,
                  const torch::Tensor &idx_cache, const torch::Tensor &idx_cache_scales,
                  const torch::Tensor &idx_tail, int64_t idx_force_begin, int64_t idx_force_end,
                  const torch::Tensor &attn_out, const torch::Tensor &attn_residual,
                  const torch::Tensor &x_idx) {
  const m3ia::MegaArgs a = ia::build_args(
      ia_state, table, block_tables, x, residual, positions, rope, cache, idx_cache,
      idx_cache_scales, idx_tail, idx_force_begin, idx_force_end, attn_out, attn_residual, x_idx);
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

// One IA launch of the chain: ix_b / ir_b the argument blobs of the index-half layer and the
// attention-half layer (either may be unused under the flags, but both must belong to this rank),
// flags the kIa* bits, chain_in whether the kernel is the programmatic dependent of its
// predecessor, prev_moe the predecessor MoE's blob (kIaChained, and the index half's residual
// rows).
void launch_ia(const py::bytes &ix_b, const py::bytes &ir_b, int64_t flags, bool chain_in,
               int64_t device, const py::object &prev_moe) {
  const m3ia::MegaArgs ix = args_of<m3ia::MegaArgs>(ix_b, "launch_ia");
  const m3ia::MegaArgs ir = args_of<m3ia::MegaArgs>(ir_b, "launch_ia");
  TORCH_CHECK(ix.rank == ir.rank, "the index and rest arguments belong to different ranks");
  constexpr int64_t kFlags =
      m3ia::kIaHasIdx | m3ia::kIaHasRest | m3ia::kIaChained | m3ia::kIaEntryWait;
  TORCH_CHECK((flags & ~kFlags) == 0, "unknown IA flag bits ", flags & ~kFlags);
  TORCH_CHECK((flags & (m3ia::kIaHasIdx | m3ia::kIaHasRest)) != 0,
              "an IA kernel computes an index or a rest");
  TORCH_CHECK(!(flags & m3ia::kIaChained) || (flags & m3ia::kIaHasRest),
              "kIaChained qualifies the attention half");
  const uint8_t *moe_ag = nullptr;
  if (!prev_moe.is_none()) {
    const m3moe::MoeArgsMx pm = args_of<m3moe::MoeArgsMx>(prev_moe.cast<py::bytes>(), "launch_ia");
    TORCH_CHECK(pm.rank == ir.rank && chain_in,
                "a chained IA kernel decodes its predecessor MoE's all-gather packets");
    moe_ag = pm.peers[pm.rank];
  }
  TORCH_CHECK(!(flags & m3ia::kIaChained) || moe_ag != nullptr,
              "kIaChained needs the predecessor MoE's arguments");
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(int(device)).stream();
  const int rc = iamoe_q8_launch_ia(&ix, &ir, int(flags), chain_in ? 1 : 0, stream, moe_ag);
  TORCH_CHECK(rc == 0, "IA launch failed: ", cudaGetErrorString(cudaError_t(rc)));
}

void launch_moe(const py::bytes &m_b, const py::bytes &ia_b, bool chain_out, int64_t device,
                const std::optional<torch::Tensor> &aux) {
  m3moe::MoeArgsMx m = args_of<m3moe::MoeArgsMx>(m_b, "launch_moe");
  const m3ia::MegaArgs ia = args_of<m3ia::MegaArgs>(ia_b, "launch_moe");
  TORCH_CHECK(ia.rank == m.rank, "the IA and MoE arguments belong to different ranks");
  m.ia_arena = ia.peers[ia.rank];
  if (aux) {
    TORCH_CHECK(!chain_out, "only the call's last MoE kernel writes a capture row");
    check_tensor(*aux, "aux", torch::kBFloat16, {m3moe::kQ, m3moe::kH}, int(device), true);
    m.aux_out = static_cast<__nv_bfloat16 *>(aux->data_ptr());
  }
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(int(device)).stream();
  const int rc = iamoe_q8_launch_moe(&m, chain_out ? 1 : 0, stream);
  TORCH_CHECK(rc == 0, "MoE launch failed: ", cudaGetErrorString(cudaError_t(rc)));
}

py::dict plan_indexer(const py::dict &slab, int64_t slot, int64_t max_context,
                      const torch::Tensor &input_gamma, const torch::Tensor &wq,
                      const torch::Tensor &wq_scales, const torch::Tensor &wk,
                      const torch::Tensor &wk_scales, const torch::Tensor &q_gamma,
                      const torch::Tensor &k_gamma, const torch::Tensor &compress_query,
                      int64_t lookahead) {
  Slab *s = slab_of(slab);
  TORCH_CHECK(s->rank == 0 && slot >= 0 && slot < s->layers, "rank0 indexer plan slot");
  const int device = s->device;
  check_tensor(input_gamma, "input_gamma", torch::kBFloat16, {7168}, device);
  check_tensor(wq, "index_wq", torch::kUInt8, {2048, 7168}, device);
  check_tensor(wq_scales, "index_wq_scales", torch::kUInt8, {2048, 224}, device);
  check_tensor(wk, "index_wk", torch::kUInt8, {128, 7168}, device);
  check_tensor(wk_scales, "index_wk_scales", torch::kUInt8, {128, 224}, device);
  check_tensor(q_gamma, "index_q_gamma", torch::kBFloat16, {128}, device);
  check_tensor(k_gamma, "index_k_gamma", torch::kBFloat16, {128}, device);
  check_tensor(compress_query, "compress_query", torch::kBFloat16, {128}, device);
  TORCH_CHECK(max_context >= 0 && max_context <= kMaxContext && lookahead >= 0 && lookahead <= 1,
              "invalid indexer max_context/lookahead");
  // the score row of a token: the blocks of the longest context after a step (max_context + 8)
  const int64_t blocks = (max_context + m3ia::kQ + 15) / 16;
  const int64_t stride = (blocks + 7) & ~int64_t(7);
  TORCH_CHECK(stride <= std::numeric_limits<int>::max(), "indexer stride overflow");
  uint64_t score_offset = m3idx::arena::kIdxScores;
  int score_stride = m3idx::kIdxInlineScoreBlocks;
  size_t arena_bytes = m3idx::arena::kArenaBytes;
  if (stride > m3idx::kIdxLongMinBlocks) {
    score_offset = m3idx::arena::kArenaBytes;
    score_stride = int(stride);
    arena_bytes +=
        size_t(m3idx::kQ) * size_t(stride + m3idx::idx_sum_stride(int(stride))) * sizeof(uint32_t);
  }
  auto opts = torch::TensorOptions().device(torch::kCUDA, device);
  auto arena = torch::zeros({int64_t(arena_bytes)}, opts.dtype(torch::kUInt8));
  auto completion = torch::zeros({1}, opts.dtype(torch::kInt32));
  auto payload = torch::cat({wq, wk}).contiguous();
  auto scales = torch::cat({wq_scales, wk_scales}).contiguous();
  auto pages =
      u8(size_t(m3idx::kIdxProjCtas) * m3idx::kProjPages * m3idx::kIdxProjPageBytes, device);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(device).stream();
  const int rc = m3ia_pack_mxfp8_pages(payload.data_ptr(), scales.data_ptr(), m3idx::kIdxRows,
                                       m3idx::kH, 16, 1024, 0, pages.data_ptr(), stream);
  TORCH_CHECK(rc == 0, "indexer weight packing failed: ", rc);
  py::dict tensors;
  tensors["arena"] = arena;
  tensors["completion"] = completion;
  tensors["pages"] = pages;
  tensors["input_gamma"] = keep(input_gamma);
  tensors["q_gamma"] = keep(q_gamma);
  tensors["k_gamma"] = keep(k_gamma);
  tensors["compress_query"] = keep(compress_query);
  IndexerBridgeArgs bridge{};
  auto &a = bridge.index;
  a.rank = 0;
  a.heads = m3idx::kIdxHeads;
  for (int peer = 0; peer < m3idx::kWorld; ++peer)
    a.peers[peer] = static_cast<uint8_t *>(arena.data_ptr());
  a.idx_scores_off = score_offset;
  a.idx_score_stride = score_stride;
  a.input_gamma = static_cast<const __nv_bfloat16 *>(tensor_of(tensors, "input_gamma").data_ptr());
  a.q_gamma = static_cast<const __nv_bfloat16 *>(tensor_of(tensors, "q_gamma").data_ptr());
  a.k_gamma = static_cast<const __nv_bfloat16 *>(tensor_of(tensors, "k_gamma").data_ptr());
  a.idx_compress_query =
      static_cast<const __nv_bfloat16 *>(tensor_of(tensors, "compress_query").data_ptr());
  a.qk_pages = static_cast<const uint8_t *>(pages.data_ptr());
  a.idx_lookahead = int(lookahead);
  a.idx_q_eps = a.idx_k_eps = m3idx::kRmsNormEps;
  const uint32_t scale = m3idx::kIdxSmScaleBits;
  std::memcpy(&a.idx_score_scale, &scale, sizeof(scale));
  bridge.completion = static_cast<uint32_t *>(completion.data_ptr());
  for (int peer = 0; peer < m3ia::kWorld; ++peer) {
    bridge.selection_peers[peer] = s->selection_records(peer, int(slot));
    bridge.ready_peers[peer] = s->selection_ready(peer, int(slot));
  }
  bridge.acks = s->selection_acks(int(slot));
  bridge.publication_epoch = reinterpret_cast<uint32_t *>(s->control_page(0, int(slot)) + 32u);
  py::dict result;
  result["template"] = py::bytes(reinterpret_cast<const char *>(&bridge), sizeof(bridge));
  result["tensors"] = tensors;
  result["ids"] = arena.narrow(0, m3idx::arena::kIdxIds, m3idx::kQ * m3idx::kTopK * sizeof(int32_t))
                      .view(torch::kInt32)
                      .reshape({m3idx::kQ, m3idx::kTopK});
  result["qk"] = arena.narrow(0, m3idx::arena::kQkProj, m3idx::kQ * m3idx::kIdxRows * 2)
                     .view(torch::kBFloat16)
                     .reshape({m3idx::kQ, m3idx::kIdxRows});
  result["q_image"] = arena.narrow(0, m3idx::arena::kQ8, 128 * 72);
  result["score_keys"] = arena.narrow(0, score_offset, m3idx::kQ * score_stride * sizeof(uint32_t))
                             .view(torch::kInt32)
                             .reshape({m3idx::kQ, score_stride});
  result["device"] = device;
  check_cuda(cudaStreamSynchronize(stream), "indexer plan");
  return result;
}

py::bytes indexer_args(const py::dict &state, const py::bytes &index_blob,
                       const py::bytes &owner_blob, int64_t work, const py::object &prev_moe,
                       bool chain_in) {
  TORCH_CHECK(work > 0 && (work & ~(kIndexWork | kOwnerWork)) == 0, "invalid indexer work flags");
  IndexerBridgeArgs a =
      args_of<IndexerBridgeArgs>(state["template"].cast<py::bytes>(), "indexer template");
  a.owner = args_of<m3ia::MegaArgs>(owner_blob, "indexer owner arguments");
  const auto input = args_of<m3ia::MegaArgs>(index_blob, "indexer input arguments");
  TORCH_CHECK(a.owner.rank == 0 && a.owner.panel == 0 && input.rank == 0,
              "indexer belongs to rank0/main panel");
  const uint8_t *packets = nullptr;
  if (!prev_moe.is_none()) {
    const auto previous =
        args_of<m3moe::MoeArgsMx>(prev_moe.cast<py::bytes>(), "indexer predecessor MoE");
    TORCH_CHECK(previous.rank == 0, "rank0 indexer needs rank0 predecessor MoE");
    packets = previous.peers[0];
  }
  TORCH_CHECK(!chain_in || packets != nullptr, "a chained indexer needs predecessor MoE packets");
  a.owner.moe_ag = packets;
  a.work = int(work) | (chain_in ? kIndexChainIn : 0);
  auto &x = a.index;
  x.past_dev = input.past;
  x.req_id = input.req_id;
  x.block_tables = input.block_tables;
  x.table_pitch = input.table_pitch;
  x.x = input.x;
  x.residual = input.residual;
  x.x_idx = input.x_idx;
  x.positions = input.positions;
  x.rope = input.rope;
  x.idx_cache = input.idx_cache;
  x.idx_cache_scales = input.idx_cache_scales;
  x.idx_tail = input.idx_tail;
  x.idx_force_begin = input.idx_force_begin;
  x.idx_force_end = input.idx_force_end;
  x.attn_out = input.attn_out;
  x.attn_residual_out = input.attn_residual_out;
  x.moe_ag = packets;
  return py::bytes(reinterpret_cast<const char *>(&a), sizeof(a));
}

void launch_indexer(const py::dict &state, const py::bytes &index_blob, const py::bytes &owner_blob,
                    int64_t work, const py::object &prev_moe, bool chain_in) {
  const auto blob = indexer_args(state, index_blob, owner_blob, work, prev_moe, chain_in);
  const auto a = args_of<IndexerBridgeArgs>(blob, "indexer arguments");
  const int device = state["device"].cast<int>();
  const int rc = tp1_indexer_launch(&a, at::cuda::getCurrentCUDAStream(device).stream());
  TORCH_CHECK(rc == 0, "rank0 indexer launch failed: ", rc);
}

// Plan initialization when another implementation takes over the same owned
// allocation. Never used between decode calls or timing repetitions.
void reset_slab(const py::dict &slab) {
  Slab *s = slab_of(slab);
  check_cuda(
      cudaMemsetAsync(s->base, 0, s->bytes(), at::cuda::getCurrentCUDAStream(s->device).stream()),
      "reset slab");
}

torch::Tensor read_moe_norm(const py::dict &state) {
  auto *rs = moe::state_of(state);
  auto out = torch::empty(
      {m3moe::kQ, 2}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA, rs->device));
  auto stream = at::cuda::getCurrentCUDAStream(rs->device).stream();
  for (int token = 0; token < m3moe::kQ; ++token)
    check_cuda(cudaMemcpyAsync(out.data_ptr<int32_t>() + 2 * token,
                               rs->peers[rs->rank] + m3moe::arena::norm_rs_off(token, 0), 8,
                               cudaMemcpyDeviceToDevice, stream),
               "read normalization record");
  return out;
}

// The router partial records of the layer's last call (uint8 [8, 4 x 384 x 8]: per token, split and
// expert {FP32 partial logit, tag}) from this rank's MoE arena of the layer's slot.
torch::Tensor read_router_partials(const py::dict &state) {
  auto *rs = moe::state_of(state);
  const int64_t tok_bytes = int64_t(m3moe::arena::kRouterPartTok);
  auto out =
      torch::empty({m3moe::kQ, tok_bytes},
                   torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA, rs->device));
  static_assert(m3moe::arena::router_part_off(0, 1) - m3moe::arena::router_part_off(0, 0) ==
                    m3moe::arena::kRouterPartTok,
                "token-major router partial records");
  check_cuda(cudaMemcpyAsync(out.data_ptr(),
                             rs->peers[rs->rank] + m3moe::arena::router_part_off(0, 0),
                             size_t(m3moe::kQ) * size_t(tok_bytes), cudaMemcpyDeviceToDevice,
                             at::cuda::getCurrentCUDAStream(rs->device).stream()),
             "read router partial records");
  return out;
}

} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("slab_create", &slab_create);
  m.def("slab_close", &slab_close);
  m.def("plan_layer", &ia::plan_layer);
  m.def("plan_indexer", &plan_indexer);
  m.def("launch_indexer", &launch_indexer, py::arg("state"), py::arg("index_blob"),
        py::arg("owner_blob"), py::arg("work"), py::arg("prev_moe") = py::none(),
        py::arg("chain_in") = false);
  m.def("indexer_args", &indexer_args, py::arg("state"), py::arg("index_blob"),
        py::arg("owner_blob"), py::arg("work"), py::arg("prev_moe") = py::none(),
        py::arg("chain_in") = false);
  m.def("_reset_slab", &reset_slab);
  m.def("_read_moe_norm", &read_moe_norm);
  m.def("_read_router_partials", &read_router_partials);
  m.def("plan_moe", &moe::plan, py::arg("slab"), py::arg("layer"), py::arg("rank"),
        py::arg("world_size"), py::arg("device_index"), py::arg("norm_weight"), py::arg("router"),
        py::arg("bias"), py::arg("gate_up"), py::arg("gate_up_scales"), py::arg("down"),
        py::arg("down_scales"), py::arg("sh_gate_up") = py::none(),
        py::arg("sh_gate_up_scales") = py::none(), py::arg("sh_down") = py::none(),
        py::arg("sh_down_scales") = py::none());
  m.def("plan_moe_nvfp4", &moe::plan_nvfp4);
  m.def("plan_moe_adopt", &moe::plan_adopt, py::arg("slab"), py::arg("layer"), py::arg("rank"),
        py::arg("world_size"), py::arg("device_index"), py::arg("pages"), py::arg("nvfp4"),
        py::arg("experts"), py::arg("shared"));
  m.def("ia_args", &ia_args);
  m.def("moe_args", &moe_args);
  m.def("launch_ia", &launch_ia);
  m.def("launch_moe", &launch_moe);
  m.def("close_ia", &ia::close_state);
  m.def("close_moe", &moe::close_state);
  m.attr("FLAG_HAS_IDX") = py::int_(m3ia::kIaHasIdx);
  m.attr("FLAG_HAS_REST") = py::int_(m3ia::kIaHasRest);
  m.attr("FLAG_CHAINED") = py::int_(m3ia::kIaChained);
  m.attr("FLAG_ENTRY_WAIT") = py::int_(m3ia::kIaEntryWait);
  m.attr("IA_ARENA_BYTES") = py::int_(int64_t(kIaArenaBytes));
  m.attr("MOE_ARENA_BYTES") = py::int_(int64_t(kMoeArenaBytes));
  m.attr("WORLD_SIZE") = py::int_(m3ia::kWorld);
  m.attr("ATTENTION_REPLICATED_CACHE") = py::bool_(m3ia::kHeadParallelAttention);
  m.attr("TOKENS") = py::int_(m3ia::kQ);
  m.attr("ARENA_POOL") = py::int_(kPoolDefault);
  m.attr("PAGE_TOKENS") = py::int_(m3ia::kPageTokens);
  m.attr("PAGE_BLOCKS") = py::int_(m3ia::kPageBlocks);
  m.attr("REQUEST_TABLE_WORDS") = py::int_(m3ia::kTableWords);
  m.attr("WORD_PAST") = py::int_(m3ia::kWordPast);
  m.attr("WORD_REQ_ID") = py::int_(m3ia::kWordReqId);
  m.attr("MAX_CONTEXT") = py::int_(kMaxContext);
  m.attr("ROUTER_PAGES_BYTES") = py::int_(int64_t(m3moe_router_pages_bytes()));
}
