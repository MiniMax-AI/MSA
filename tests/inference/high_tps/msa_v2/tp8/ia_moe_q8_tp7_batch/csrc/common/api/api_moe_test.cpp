// Test entries of the MoE half: a MoE-only context (the MoE arenas of the eight ranks over CUDA
// IPC, this rank's stand-in IA arena, request table and trace table), the predecessor stand-in
// (moe_feed), a launch with the test hooks, arena reads, arena poisoning and the rank-0 hog kernel.
// Registered by tp7b_register_moe_test; these entries are not part of the stack's module. The
// extension holds one MoE kernel instance (moeb_entry.cu of a kernel root), which the context
// initializes and the hooked launch starts itself.
#include "api_moe.h"
#include "kernel_entry.h"
#include "slot_layout.h"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>
#include <cstring>
#include <cuda_runtime.h>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;

// The test-only kernels (moe_feed.cu, moe_hog.cu).
extern "C" {
int tp7b_moe_feed(void *requests, void *ia_arena, void *moe_arena, const void *attn_out, int tokens,
                  int mode, cudaStream_t stream);
int tp7b_moe_hog_launch(int k, int smem_bytes, uint64_t spin_ns, const void *src,
                        uint64_t vecs_per_cta, void *sink, int pdl, cudaStream_t stream);
}

namespace tp7b_moe_test {
namespace {

constexpr const char *kContextCapsule = "tp7_batch_moe_only_context";
constexpr int kTraceStamps = 32; // %globaltimer stamps per CTA of a traced call (moeb::stamp)

void check_cuda(cudaError_t e, const char *what) {
  if (e != cudaSuccess)
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
torch::TensorOptions on(int device, torch::ScalarType t) {
  return torch::TensorOptions().dtype(t).device(torch::kCUDA, device);
}

struct Context {
  int rank = 0, world = 0, device = 0;
  uint8_t *arena = nullptr; // this rank's MoE arena (IPC export)
  uint8_t *peers[m3moe::kWorld] = {};
  uint8_t *ia_arena = nullptr; // stand-in IA arena of this rank (local)
  bool closed = false;
};

Context *context_of(const py::dict &ctx) {
  TORCH_CHECK(!ctx["closed"].cast<bool>(), "MoE-only context already closed");
  auto *c = static_cast<Context *>(ctx["handle"].cast<py::capsule>().get_pointer());
  TORCH_CHECK(c != nullptr && !c->closed, "MoE-only context already closed");
  return c;
}

// Collective over the torch.distributed group: initialize the extension's MoE kernel instance on
// the device, allocate and zero this rank's MoE arena, exchange the IPC handles, open the seven
// peers; a stand-in IA arena, the request table words and the trace table of this rank. A failure
// on any rank is exchanged first and raised on every rank.
py::dict open_context(int64_t rank, int64_t world_size, int64_t device) {
  TORCH_CHECK(world_size == m3moe::kWorld, "the MoE layer runs on the full 8-rank group");
  TORCH_CHECK(rank >= 0 && rank < world_size, "rank out of range");
  check_cuda(cudaSetDevice(int(device)), "cudaSetDevice");
  const int init = tp7b_moe_init(int(device));
  TORCH_CHECK(init == 0, "the MoE kernel cannot be initialized on cuda:", device, " (rc=", init,
              ")");
  auto c = std::make_unique<Context>();
  c->rank = int(rank);
  c->world = int(world_size);
  c->device = int(device);
  py::module dist = py::module::import("torch.distributed");
  std::string handle(size_t(m3moe_ipc_handle_size()), '\0');
  void *base = nullptr;
  std::string err;
  if (m3moe_ipc_create(c->device, m3moe::arena::kArenaBytes, &base, handle.data()))
    err = m3moe_ipc_error();
  c->arena = static_cast<uint8_t *>(base);
  py::list gathered(c->world);
  for (int i = 0; i < c->world; ++i)
    gathered[size_t(i)] = py::none();
  dist.attr("all_gather_object")(gathered, py::make_tuple(py::bytes(handle), py::str(err)));
  std::string import_error;
  for (int r = 0; r < c->world; ++r) {
    const py::tuple m = gathered[size_t(r)].cast<py::tuple>();
    const std::string e = m[1].cast<std::string>();
    if (!e.empty() && import_error.empty())
      import_error = "arena allocation failed on rank " + std::to_string(r) + ": " + e;
  }
  for (int r = 0; r < c->world && import_error.empty(); ++r) {
    if (r == c->rank) {
      c->peers[r] = c->arena;
      continue;
    }
    const std::string h = gathered[size_t(r)].cast<py::tuple>()[0].cast<std::string>();
    void *p = nullptr;
    if (m3moe_ipc_open(c->device, h.data(), &p))
      import_error = "peer " + std::to_string(r) + ": " + m3moe_ipc_error();
    c->peers[r] = static_cast<uint8_t *>(p);
  }
  py::list errs(c->world);
  for (int i = 0; i < c->world; ++i)
    errs[size_t(i)] = py::none();
  dist.attr("all_gather_object")(errs, import_error.empty() ? py::object(py::none())
                                                            : py::object(py::str(import_error)));
  std::string first;
  for (int r = 0; r < c->world; ++r)
    if (!errs[size_t(r)].is_none() && first.empty())
      first = errs[size_t(r)].cast<std::string>();
  if (!first.empty()) {
    for (int r = 0; r < c->world; ++r)
      if (r != c->rank && c->peers[r] != nullptr)
        m3moe_ipc_close(c->device, c->peers[r], 0);
    if (c->arena != nullptr)
      m3moe_ipc_close(c->device, c->arena, 1);
    throw std::runtime_error("MoE-only context: " + first);
  }
  void *ia = nullptr;
  check_cuda(cudaMalloc(&ia, m3moe::ia::kArenaBytes), "cudaMalloc(IA arena)");
  check_cuda(cudaMemset(ia, 0, m3moe::ia::kArenaBytes), "cudaMemset(IA arena)");
  c->ia_arena = static_cast<uint8_t *>(ia);
  check_cuda(cudaDeviceSynchronize(), "context");
  dist.attr("barrier")();
  py::dict ctx;
  py::list arenas;
  for (int r = 0; r < m3moe::kWorld; ++r)
    arenas.append(py::int_(reinterpret_cast<intptr_t>(c->peers[r])));
  ctx["moe_arenas"] = arenas;
  ctx["ia_arena"] = py::int_(reinterpret_cast<intptr_t>(c->ia_arena));
  ctx["requests"] = torch::zeros({m3batch::kRequestTableWords}, on(c->device, torch::kInt32));
  ctx["trace"] = torch::zeros({m3moe::kGrid, kTraceStamps}, on(c->device, torch::kInt64));
  ctx["closed"] = false;
  ctx["handle"] = py::capsule(c.release(), kContextCapsule);
  return ctx;
}

// Collective: every rank's kernels are complete before a peer mapping is closed.
void close_context(const py::dict &ctx) {
  if (ctx["closed"].cast<bool>())
    return;
  ctx["closed"] = true;
  std::unique_ptr<Context> c(
      static_cast<Context *>(ctx["handle"].cast<py::capsule>().get_pointer()));
  if (!c)
    return;
  cudaSetDevice(c->device);
  cudaDeviceSynchronize();
  py::module dist = py::module::import("torch.distributed");
  dist.attr("barrier")();
  for (int r = 0; r < m3moe::kWorld; ++r)
    if (r != c->rank && c->peers[r] != nullptr)
      m3moe_ipc_close(c->device, c->peers[r], 0);
  dist.attr("barrier")();
  if (c->arena != nullptr)
    m3moe_ipc_close(c->device, c->arena, 1);
  if (c->ia_arena != nullptr)
    cudaFree(c->ia_arena);
}

// The predecessor stand-in of one call of `tokens` rows of attn_out (mode 0; mode 1 writes the
// epoch value into the use-count words: the negative control of the use-count rule).
void feed(const py::dict &ctx, const torch::Tensor &attn_out, int64_t tokens, int64_t mode) {
  Context *c = context_of(ctx);
  TORCH_CHECK(tokens >= m3batch::kTokensPerRequest && tokens <= m3moe::kNCap &&
                  tokens % m3batch::kTokensPerRequest == 0,
              "a call holds a multiple of 8 tokens up to ", m3moe::kNCap);
  TORCH_CHECK(
      attn_out.is_cuda() && attn_out.device().index() == c->device &&
          attn_out.scalar_type() == torch::kBFloat16 && attn_out.is_contiguous() &&
          attn_out.dim() == 2 && attn_out.size(1) == m3moe::kH && attn_out.size(0) >= tokens,
      "attn_out must be a contiguous bf16 [rows >= tokens, 7168] tensor on cuda:", c->device);
  const torch::Tensor req = ctx["requests"].cast<torch::Tensor>();
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(c->device).stream();
  const int rc = tp7b_moe_feed(req.data_ptr(), c->ia_arena, c->arena, attn_out.data_ptr(),
                               int(tokens), int(mode), stream);
  TORCH_CHECK(rc == 0, "MoE feed failed: ", cudaGetErrorString(cudaError_t(rc)));
}

// A launch with the test hooks: pdl selects programmatic stream serialization; trace (the
// context's [148, 32] int64 table) receives the per-CTA phase stamps; delay_ns holds the NORM rows
// and the OWNER publish back on this rank.
void launch_ex(const py::bytes &m_b, bool chain_out, bool pdl, int64_t device,
               const std::optional<torch::Tensor> &aux, const std::optional<torch::Tensor> &trace,
               int64_t delay_ns) {
  m3moe::MoeArgsMx m = tp7b_moe_args_of(m_b);
  if (aux) {
    TORCH_CHECK(!chain_out, "only the call's last MoE kernel writes capture rows");
    TORCH_CHECK(aux->is_cuda() && aux->scalar_type() == torch::kBFloat16 && aux->is_contiguous() &&
                    aux->dim() == 2 && aux->size(1) == m3moe::kH,
                "aux must be a contiguous bf16 [rows, 7168] tensor");
    m.aux_out = static_cast<__nv_bfloat16 *>(aux->data_ptr());
  }
  if (trace) {
    TORCH_CHECK(trace->is_cuda() && trace->scalar_type() == torch::kInt64 &&
                    trace->is_contiguous() &&
                    trace->numel() == int64_t(m3moe::kGrid) * kTraceStamps,
                "trace must be a contiguous int64 [148, 32] tensor");
    m.trace = static_cast<uint64_t *>(trace->data_ptr());
  }
  TORCH_CHECK(delay_ns >= 0 && delay_ns < (int64_t(1) << 31), "delay_ns out of range");
  m.delay_ns = int(delay_ns);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(int(device)).stream();
  const int rc = tp7b_moe_launch_ex(&m, chain_out ? 1 : 0, pdl ? 1 : 0, stream);
  TORCH_CHECK(rc == 0, "MoE launch failed: ", cudaGetErrorString(cudaError_t(rc)));
}

// The context's trace table (then cleared).
torch::Tensor trace_dump(const py::dict &ctx) {
  context_of(ctx);
  torch::Tensor t = ctx["trace"].cast<torch::Tensor>();
  torch::Tensor out = t.clone();
  t.zero_();
  return out;
}

torch::Tensor read_range(const uint8_t *base, size_t limit, int64_t offset, int64_t bytes,
                         int device) {
  TORCH_CHECK(offset >= 0 && bytes >= 0 && size_t(offset) + size_t(bytes) <= limit,
              "arena range out of bounds");
  torch::Tensor out = torch::empty({bytes}, on(device, torch::kUInt8));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(device).stream();
  check_cuda(cudaMemcpyAsync(out.data_ptr(), base + offset, size_t(bytes), cudaMemcpyDeviceToDevice,
                             stream),
             "arena copy");
  return out;
}
// A device copy of [offset, offset + bytes) of this rank's MoE arena / stand-in IA arena (ordered
// on the current stream).
torch::Tensor moe_arena_read(const py::dict &ctx, int64_t offset, int64_t bytes) {
  Context *c = context_of(ctx);
  return read_range(c->arena, m3moe::arena::kArenaBytes, offset, bytes, c->device);
}
torch::Tensor ia_arena_read(const py::dict &ctx, int64_t offset, int64_t bytes) {
  Context *c = context_of(ctx);
  return read_range(c->ia_arena, m3moe::ia::kArenaBytes, offset, bytes, c->device);
}
// Host copies made on a non-blocking stream: they complete while a stalled kernel still runs, so a
// test can read the counters and stamps of a hung call (MoE arena, stand-in IA arena).
torch::Tensor probe_range(const uint8_t *base, size_t limit, int64_t offset, int64_t bytes) {
  TORCH_CHECK(offset >= 0 && bytes >= 0 && size_t(offset) + size_t(bytes) <= limit,
              "arena range out of bounds");
  torch::Tensor out =
      torch::empty({bytes}, torch::TensorOptions().dtype(torch::kUInt8).pinned_memory(true));
  cudaStream_t side = nullptr;
  check_cuda(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking), "probe stream");
  const cudaError_t e =
      cudaMemcpyAsync(out.data_ptr(), base + offset, size_t(bytes), cudaMemcpyDeviceToHost, side);
  const cudaError_t s = e == cudaSuccess ? cudaStreamSynchronize(side) : e;
  cudaStreamDestroy(side);
  check_cuda(s, "probe copy");
  return out;
}
torch::Tensor moe_arena_probe(const py::dict &ctx, int64_t offset, int64_t bytes) {
  Context *c = context_of(ctx);
  return probe_range(c->arena, m3moe::arena::kArenaBytes, offset, bytes);
}
torch::Tensor ia_arena_probe(const py::dict &ctx, int64_t offset, int64_t bytes) {
  Context *c = context_of(ctx);
  return probe_range(c->ia_arena, m3moe::ia::kArenaBytes, offset, bytes);
}

// ---- poisoning ----
// The data regions of an arena are filled with a 32-bit pattern (the counters, epoch words, use
// counts, stamps and the zero panel of the headers stay), so that stale records carry an arbitrary
// tag; a pattern < 0 gives every arena its own current epoch word (the tag its last use wrote: the
// stale state a reader of the next use can meet), and the slot's panel region the pair records of
// attn_b5_8 with the main arena's current epoch e, {e, e, e, rec_tag(e)} in every 16 B. The MoE
// all-gather data records carry a one-bit generation instead of an epoch (bit 31 of their last
// word; the page header carries the epoch and the generation, which the writer flips at every use
// of the bank), so each inbox2 page keeps the generation of its last real use in its header and
// gets it in its data records.
torch::Tensor words(uint8_t *lo, uint8_t *hi, int device) {
  return torch::from_blob(lo, {int64_t((hi - lo) / 4)}, on(device, torch::kInt32));
}
void fill(uint8_t *lo, uint8_t *hi, uint32_t w, int device) {
  if (hi > lo)
    words(lo, hi, device).fill_(int32_t(w));
}
uint32_t word_at(const uint8_t *p) {
  uint32_t v = 0;
  check_cuda(cudaMemcpy(&v, p, 4, cudaMemcpyDeviceToHost), "epoch word copy");
  return v;
}
uint32_t pattern_for(int64_t pattern, const uint8_t *epoch_word) {
  return pattern < 0 ? word_at(epoch_word) : uint32_t(pattern);
}
void poison_ia(uint8_t *ia, int64_t pattern, int device) {
  const uint32_t w = pattern_for(pattern, ia + m3ia::arena::kEpochAttn);
  fill(ia + m3ia::arena::kHeaderBytes, ia + m3ia::arena::kArenaBytes, w, device);
}
// attn_b5_8's tag word of epoch e (ia_m3_sync.cuh rec_tag): word 3 of its pair records in the
// panel region, word 2 the epoch.
constexpr uint32_t pair_rec_tag(uint32_t e) { return 0xFFA00000u | (e & 0x001FFFFFu); }
static_assert(pair_rec_tag(0u) == 0xFFA00000u && pair_rec_tag(0xFFFFFFFFu) == 0xFFBFFFFFu,
              "rec_tag: sign set, exponent all ones, bit 22 clear, bit 21 set");
void poison_panel(uint8_t *panel, int64_t pattern, const uint8_t *epoch_word, int device) {
  namespace sl = m3batch::slot;
  const uint32_t w = pattern_for(pattern, epoch_word);
  fill(panel, panel + sl::kPanelBytes, w, device);
  if (pattern < 0)
    words(panel, panel + sl::kPanelBytes, device)
        .view({-1, 4})
        .select(1, 3)
        .fill_(int32_t(pair_rec_tag(w)));
}
void poison_moe(uint8_t *moe, int64_t pattern, int device) {
  namespace ma = m3moe::arena;
  const uint32_t w = pattern_for(pattern, moe + ma::kEpochMoe);
  fill(moe + ma::kHeaderBytes, moe + ma::kMoeInbox2, w, device);
  // inbox2: [token][bank][owner][page][9 records][4 words]
  auto inbox2 =
      words(moe + ma::kMoeInbox2, moe + ma::kMoeInbox2 + ma::kMoeInbox2Tok * m3moe::kNCap, device)
          .view({int64_t(m3moe::kNCap), 2, int64_t(m3moe::kWorld),
                 int64_t(m3moe::kDownPagesPerSlice), int64_t(m3moe::kMoeAgPacketRecPerPage), 4});
  auto gen = inbox2.select(4, m3moe::kMoeAgRecPerPage).select(4, 1).bitwise_and(1).clone();
  inbox2.fill_(int32_t(w));
  inbox2.select(4, m3moe::kMoeAgRecPerPage).select(4, 1).copy_(gen.bitwise_or(int32_t(w & ~1u)));
  auto data_last = inbox2.narrow(4, 0, m3moe::kMoeAgRecPerPage).select(5, 3);
  data_last.copy_(gen.unsqueeze(4).bitwise_left_shift(31).bitwise_or(int32_t(w & 0x7fffffffu)));
  fill(moe + ma::kMoeInbox2 + ma::kMoeInbox2Tok * m3moe::kNCap, moe + ma::kArenaBytes, w, device);
}

// Collective (every rank, between two calls): the peers' kernels write into this rank's arenas (RS
// records, all-gather packets), so no rank may start the next call before every rank's fill has
// completed -- the barrier after the fills. The previous call has completed on every rank before
// the first fill (the callers' collective completion check).
void barrier_after_fill(int device) {
  check_cuda(cudaStreamSynchronize(at::cuda::getCurrentCUDAStream(device).stream()), "poison sync");
  py::module::import("torch.distributed").attr("barrier")();
}

// The MoE-only context's arenas (this rank's stand-in IA arena and MoE arena). Collective.
void poison(const py::dict &ctx, int64_t pattern) {
  Context *c = context_of(ctx);
  check_cuda(cudaSetDevice(c->device), "cudaSetDevice");
  poison_ia(c->ia_arena, pattern, c->device);
  poison_moe(c->arena, pattern, c->device);
  barrier_after_fill(c->device);
}

// Every slot of a slab of the module (this rank's mapping at slab_base, `pool` slots): the main
// and tail IA arenas, the MoE arena and the panel region (the OPROJ pair buffer: a pair record of
// an earlier call must not stand in for one of the next call; poison_panel); the control page
// stays. Collective.
void slab_poison(int64_t slab_base, int64_t pool, int64_t pattern, int64_t device) {
  namespace sl = m3batch::slot;
  TORCH_CHECK(slab_base != 0 && slab_base % int64_t(sl::kAlign) == 0, "slab base must be aligned");
  TORCH_CHECK(pool >= 1 && pool <= sl::kMaxLayers, "pool out of range");
  check_cuda(cudaSetDevice(int(device)), "cudaSetDevice");
  for (int64_t s = 0; s < pool; ++s) {
    uint8_t *slot = reinterpret_cast<uint8_t *>(slab_base) + size_t(s) * sl::kSlotBytes;
    poison_ia(slot + sl::kIaMain, pattern, int(device));
    poison_ia(slot + sl::kIaTail, pattern, int(device));
    poison_moe(slot + sl::kMoe, pattern, int(device));
    poison_panel(slot + sl::kPanel, pattern, slot + sl::kIaMain + m3ia::arena::kEpochAttn,
                 int(device));
  }
  barrier_after_fill(int(device));
}

// ---- rank-0 hog ----
// k CTAs holding one SM each (smem_bytes of dynamic shared memory; 229376 leaves no room for a MoE
// CTA) after the launch trigger: spin_ns of %globaltimer (smem arm) and / or read_bytes streamed
// from src (HBM arm, split evenly over the CTAs). Launched on the current stream ahead of the MoE
// kernel.
void hog_launch(int64_t k, int64_t smem_bytes, int64_t spin_ns,
                const std::optional<torch::Tensor> &src, int64_t read_bytes, int64_t device,
                bool pdl) {
  TORCH_CHECK(k >= 0 && k <= m3moe::kGrid, "0 <= k <= 148 hog CTAs");
  TORCH_CHECK(smem_bytes >= 4096 && smem_bytes <= 232448, "4096 <= smem_bytes <= 232448");
  TORCH_CHECK(spin_ns >= 0, "spin_ns must be non-negative");
  uint64_t vecs = 0;
  const void *s = nullptr;
  if (src && read_bytes > 0 && k > 0) {
    TORCH_CHECK(src->is_cuda() && src->device().index() == device && src->is_contiguous(),
                "src must be a contiguous tensor on cuda:", device);
    TORCH_CHECK(read_bytes <= src->numel() * src->element_size(), "read_bytes exceeds src");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(src->data_ptr()) % 16 == 0, "src must be 16-B aligned");
    vecs = uint64_t(read_bytes) / 16u / uint64_t(k);
    s = src->data_ptr();
  }
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(int(device)).stream();
  const int rc = tp7b_moe_hog_launch(int(k), int(smem_bytes), uint64_t(spin_ns), s, vecs, nullptr,
                                     pdl ? 1 : 0, stream);
  TORCH_CHECK(rc == 0, "hog launch failed: ", cudaGetErrorString(cudaError_t(rc)));
}

py::dict arena_layout() {
  py::dict layout;
  namespace mr = m3moe::arena;
  layout["header_bytes"] = py::int_(int64_t(mr::kHeaderBytes));
  layout["counters"] = py::int_(int64_t(mr::kCounters));
  layout["epoch"] = py::int_(int64_t(mr::kEpochMoe));
  layout["epoch_b"] = py::int_(int64_t(mr::kEpochB));
  layout["stamps"] = py::int_(int64_t(mr::kStamps));
  layout["act_routed"] = py::int_(int64_t(mr::kActRouted));
  layout["act_routed_stride"] = py::int_(int64_t(mr::kActRoutedStride));
  layout["router_part"] = py::int_(int64_t(mr::kRouterPart));
  layout["norm_rs"] = py::int_(int64_t(mr::kNormRs));
  layout["norm_rs_tok"] = py::int_(int64_t(mr::kNormRsTok));
  layout["xq"] = py::int_(int64_t(mr::kXq));
  layout["xq_scales"] = py::int_(int64_t(mr::kXqScales));
  layout["act"] = py::int_(int64_t(mr::kAct));
  layout["inbox1"] = py::int_(int64_t(mr::kMoeInbox1));
  layout["inbox1_tok"] = py::int_(int64_t(mr::kMoeInbox1Tok));
  layout["inbox2"] = py::int_(int64_t(mr::kMoeInbox2));
  layout["inbox2_tok"] = py::int_(int64_t(mr::kMoeInbox2Tok));
  layout["xq4"] = py::int_(int64_t(mr::kXq4));
  layout["xq4_stride"] = py::int_(int64_t(mr::kXq4Stride));
  layout["route"] = py::int_(int64_t(mr::kRoute));
  layout["counter_set_bytes"] = py::int_(int64_t(mr::kCounterSetBytes));
  layout["counter_line"] = py::int_(int64_t(mr::kCounterLine));
  layout["bytes"] = py::int_(int64_t(mr::kArenaBytes));
  namespace mb = m3moe::moeb::arena;
  layout["b_inbox1"] = py::int_(int64_t(mb::kInbox1));
  layout["b_inbox1_tok"] = py::int_(int64_t(mb::kInbox1Tok));
  layout["b_partial"] = py::int_(int64_t(mb::kPartial));
  layout["b_sh_partial"] = py::int_(int64_t(mb::kShPartial));
  layout["b_n"] = py::int_(int64_t(mb::kN));
  layout["b_packed"] = py::int_(int64_t(mb::kPacked));
  layout["b_packed_bytes"] = py::int_(int64_t(mb::kPackedBytes));
  layout["b_nsplit"] = py::int_(int64_t(mb::kNSplit));
  layout["b_xq_pitched"] = py::int_(int64_t(mb::kXqPitched));
  layout["b_hbuf"] = py::int_(int64_t(mb::kHBuf));
  layout["b_dnimg"] = py::int_(int64_t(mb::kDnImg));
  layout["b_shqb"] = py::int_(int64_t(mb::kShQB));
  layout["b_end"] = py::int_(int64_t(mb::kEnd2));
  layout["b_cnt_exit"] = py::int_(int64_t(m3moe::moeb::kCntExit));
  layout["b_cnt_down_tok"] = py::int_(int64_t(m3moe::moeb::kCntDownTok));
  layout["ia_epoch"] = py::int_(int64_t(m3ia::arena::kEpochAttn));
  layout["ia_counters"] = py::int_(int64_t(m3ia::arena::kCounters));
  layout["ia_counter_set_bytes"] = py::int_(int64_t(m3ia::arena::kCounterSetBytes));
  layout["ia_counter_line"] = py::int_(int64_t(m3ia::arena::kCounterLine));
  layout["ia_xready_line"] = py::int_(int64_t(m3ia::kCntXqAttnReady));
  layout["ia_bytes"] = py::int_(int64_t(m3ia::arena::kArenaBytes));
  return layout;
}

} // namespace
} // namespace tp7b_moe_test

void tp7b_register_moe_test(py::module_ &m) {
  using namespace tp7b_moe_test;
  m.def("moe_only_open", &open_context, py::arg("rank"), py::arg("world_size"), py::arg("device"));
  m.def("moe_only_close", &close_context);
  m.def("moe_feed", &feed, py::arg("ctx"), py::arg("attn_out"), py::arg("tokens"),
        py::arg("mode") = 0);
  m.def("moe_launch_ex", &launch_ex, py::arg("m_b"), py::arg("chain_out"), py::arg("pdl"),
        py::arg("device"), py::arg("aux") = py::none(), py::arg("trace") = py::none(),
        py::arg("delay_ns") = 0);
  m.def("moe_trace_dump", &trace_dump);
  m.def("moe_arena_read", &moe_arena_read);
  m.def("ia_arena_read", &ia_arena_read);
  m.def("moe_arena_probe", &moe_arena_probe);
  m.def("ia_arena_probe", &ia_arena_probe);
  m.def("moe_poison", &poison);
  m.def("moe_slab_poison", &slab_poison);
  m.def("moe_hog_launch", &hog_launch, py::arg("k"), py::arg("smem_bytes"), py::arg("spin_ns"),
        py::arg("src"), py::arg("read_bytes"), py::arg("device"), py::arg("pdl") = true);
  m.attr("MOE_ARENA") = arena_layout();
  m.attr("TOKEN_CAPACITY") = py::int_(m3moe::kNCap);
  m.attr("GRID") = py::int_(m3moe::kGrid);
  m.attr("WORLD") = py::int_(m3moe::kWorld);
}
