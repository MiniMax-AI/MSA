// Host side of the batched DSpark draft (8 ranks, kBatchCap request slots): plan (arena exchange,
// operand binding, the stage-ordered weight scales, tensor maps, the local scratch), the commit
// launch, the draft-step launch (5 x (ATTN, FFN) + HEAD, one PDL chain for every request of the
// call), the device-resident step and close. Every operand is bound at plan time; a host-driven
// commit / draft names its request and passes its values as launch arguments, the device-resident
// step derives them from the request table and the verify step's control words.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <pybind11/stl.h>
#include <torch/extension.h>

#include <string>

#include <memory>
#include <vector>

#include "common/draft_args.h"
#include "common/layout.h"
#include "common/m3_ipc.h"

namespace py = pybind11;
using namespace dspark_draft;

namespace {
void check_cuda(cudaError_t s, char const *what) {
  TORCH_CHECK(s == cudaSuccess, what, ": ", cudaGetErrorString(s));
}

struct State {
  int device = -1, rank = -1, grid = 0;
  int max_requests = 0; // request slots the caller serves (kMinRequests .. kBatchCap, set by plan):
                        // the aux rows and the request table
  void *arena_map = nullptr;
  void *peer_maps[kTp] = {};
  uint8_t *peers[kTp] = {};
  void *scratch = nullptr;
  Args args{};
  CommitArgs commit{};
  HeadArgs head{};
  PrepArgs prep{};
  bool loop_bound = false;
  bool closed = false;
  alignas(64) uint8_t plan_state[kPlanStateBytes] = {};
  std::vector<at::Tensor> keep;
  at::Tensor hidden; // bf16 [kRowsCap, kHidden] over the arena's final rows
};
constexpr char const *kCapsule = "dspark_draft_state";

at::Tensor need(py::dict const &d, char const *name, at::ScalarType dtype,
                std::vector<int64_t> shape, int device) {
  TORCH_CHECK(d.contains(name), "missing operand ", name);
  at::Tensor t = d[name].cast<at::Tensor>();
  bool ok = t.is_cuda() && t.get_device() == device && t.scalar_type() == dtype &&
            t.is_contiguous() && t.dim() == int64_t(shape.size()) &&
            reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0;
  for (size_t i = 0; ok && i < shape.size(); ++i)
    ok = shape[i] < 0 ? t.size(i) > 0 : t.size(i) == shape[i];
  TORCH_CHECK(ok, name, ": expected a contiguous 16-byte aligned ", c10::toString(dtype),
              " tensor of the expected shape");
  return t;
}
template <class T> T *ptr(at::Tensor const &t) { return reinterpret_cast<T *>(t.data_ptr()); }

// The capsule owns the State (deleted when the capsule is collected); close() releases the GPU
// resources earlier.
void destroy_state(PyObject *capsule) {
  delete static_cast<State *>(PyCapsule_GetPointer(capsule, kCapsule));
}

State *state_of(py::capsule const &c) {
  State *s = static_cast<State *>(c.get_pointer());
  TORCH_CHECK(!s->closed, "the draft plan is closed");
  return s;
}

// The rank-local resources of a plan or a closed state: the scratch and the bound tensors (the
// arena mappings are released by the caller, collectively).
void release_local(State *s) {
  s->hidden = at::Tensor();
  if (s->scratch)
    cudaFree(s->scratch);
  s->scratch = nullptr;
  s->keep.clear();
}

// Everything of a plan that depends on this rank alone (no collective): the kernel configuration,
// the local scratch, the operands, the weight stage blocks and the plan tables. plan() runs it
// before the arena exchange and exchanges its failure with the handles.
void bind_plan(State *s, py::dict const &ops, int rank, int device, double eps,
               int64_t max_requests) {
  int needed = 0, resident = 0;
  check_cuda(configure_kernels(device, &needed, &resident), "configure draft kernels");
  TORCH_CHECK(resident >= needed, "the draft layer kernel needs one resident CTA per SM");
  check_cuda(configure_commit(), "configure commit kernel");
  // the local scratch (partial sums, raw rows, counters), zeroed once
  check_cuda(cudaMalloc(&s->scratch, scratch_bytes()), "draft scratch allocation");
  check_cuda(cudaMemset(s->scratch, 0, scratch_bytes()), "draft scratch clear");
  auto keep = [&](at::Tensor t) {
    s->keep.push_back(t);
    return t;
  };
  // the GEMM weights as stage blocks (draft_args.h): codes [n][k bytes] (+ MXFP8 scales [n][k /
  // 32]) -> [tile][stage][block]
  auto stream = at::cuda::getCurrentCUDAStream(device).stream();
  auto blocks = [&](at::Tensor const &codes, at::Tensor const *sf, int n, int k, bool gate_up) {
    at::Tensor out = at::empty({int64_t(stage_blocks_bytes(n, k, sf != nullptr))},
                               at::TensorOptions().dtype(at::kByte).device(codes.device()));
    check_cuda(relayout_weight(codes.data_ptr(), sf ? sf->data_ptr() : nullptr, out.data_ptr(), n,
                               k, sf != nullptr, gate_up, stream),
               "weight stage blocks");
    s->keep.push_back(out);
    return ptr<uint8_t>(out);
  };
  int64_t const cap = need(ops, "k_cache_0", at::kBFloat16, {-1, kHeadDim}, device).size(0);
  TORCH_CHECK(cap == int64_t(kBatchCap) * kCtxRing, "the context caches hold kBatchCap rings of ",
              kCtxRing, " rows");
  Args &a = s->args;
  for (int l = 0; l < kLayers; ++l) {
    std::string const p = "_" + std::to_string(l);
    LayerArgs &la = a.layer[l];
    la.input_norm = ptr<uint16_t>(
        keep(need(ops, ("input_norm" + p).c_str(), at::kBFloat16, {kHidden}, device)));
    la.post_norm =
        ptr<uint16_t>(keep(need(ops, ("post_norm" + p).c_str(), at::kBFloat16, {kHidden}, device)));
    la.q_norm =
        ptr<uint16_t>(keep(need(ops, ("q_norm" + p).c_str(), at::kBFloat16, {kHeadDim}, device)));
    la.k_norm =
        ptr<uint16_t>(keep(need(ops, ("k_norm" + p).c_str(), at::kBFloat16, {kHeadDim}, device)));
    {
      at::Tensor const w = need(ops, ("qkv" + p).c_str(), at::kByte, {kQkvRows, kHidden}, device);
      at::Tensor const sf =
          need(ops, ("qkv_sf" + p).c_str(), at::kByte, {kQkvRows, kHidden / kScaleBlock}, device);
      la.qkv = blocks(w, &sf, kQkvRows, kHidden, false);
    }
    {
      at::Tensor const w = need(ops, ("o" + p).c_str(), at::kByte, {kHidden, kQSize}, device);
      at::Tensor const sf =
          need(ops, ("o_sf" + p).c_str(), at::kByte, {kHidden, kQSize / kScaleBlock}, device);
      la.o = blocks(w, &sf, kHidden, kQSize, false);
    }
    {
      at::Tensor const w =
          need(ops, ("gate_up" + p).c_str(), at::kByte, {kGateUpRows, kHidden}, device);
      at::Tensor const sf = need(ops, ("gate_up_sf" + p).c_str(), at::kByte,
                                 {kGateUpRows, kHidden / kScaleBlock}, device);
      la.gate_up = blocks(w, &sf, kGateUpRows, kHidden, true);
    }
    {
      at::Tensor const w = need(ops, ("down" + p).c_str(), at::kByte, {kHidden, kInter}, device);
      at::Tensor const sf =
          need(ops, ("down_sf" + p).c_str(), at::kByte, {kHidden, kInter / kScaleBlock}, device);
      la.down = blocks(w, &sf, kHidden, kInter, false);
    }
    la.k_cache = ptr<uint16_t>(
        keep(need(ops, ("k_cache" + p).c_str(), at::kBFloat16, {cap, kHeadDim}, device)));
    la.v_cache = ptr<uint16_t>(
        keep(need(ops, ("v_cache" + p).c_str(), at::kBFloat16, {cap, kHeadDim}, device)));
  }
  a.embed = ptr<uint16_t>(keep(need(ops, "embed", at::kBFloat16, {-1, kHidden}, device)));
  a.final_norm = ptr<uint16_t>(keep(need(ops, "final_norm", at::kBFloat16, {kHidden}, device)));
  at::Tensor const cos_sin = keep(need(ops, "cos_sin", at::kFloat, {-1, kRotaryDim}, device));
  a.cos_sin = ptr<float>(cos_sin);
  a.rank = rank;
  a.eps = float(eps);
  a.scratch = static_cast<uint8_t *>(s->scratch);

  CommitArgs &cm = s->commit;
  cm.aux = ptr<uint16_t>(keep(
      need(ops, "aux", at::kBFloat16, {kFeatures, kCommitRows * max_requests, kHidden}, device)));
  cm.aux_rows = int(kCommitRows * max_requests);
  cm.fc = blocks(need(ops, "fc", at::kBFloat16, {kFcRows, kAuxK}, device), nullptr, kFcRows,
                 kAuxK * 2, false);
  cm.hidden_norm = ptr<uint16_t>(keep(need(ops, "hidden_norm", at::kBFloat16, {kHidden}, device)));
  cm.eps = float(eps);

  HeadArgs &h = s->head;
  h.lm_head = blocks(need(ops, "lm_head", at::kBFloat16, {kVocabShard, kHidden}, device), nullptr,
                     kVocabShard, kHidden * 2, false);
  h.w1 = ptr<uint16_t>(keep(need(ops, "markov_w1", at::kBFloat16, {-1, kMarkovRank}, device)));
  h.w2 = ptr<uint16_t>(
      keep(need(ops, "markov_w2", at::kBFloat16, {kVocabShard, kMarkovRank}, device)));
  h.ids = ptr<int32_t>(keep(need(ops, "ids", at::kInt, {kBatchCap * kRows}, device)));
  h.vocab = ops["vocab"].cast<int64_t>();
  check_cuda(cudaStreamSynchronize(stream), "weight stage blocks");
  check_cuda(prepare_plan(a, h, cm, s->plan_state), "prepare draft plan");
  s->grid = *reinterpret_cast<int const *>(s->plan_state);
}

py::capsule plan(int rank, int device, py::dict ops, double eps, int64_t max_requests) {
  TORCH_CHECK(rank >= 0 && rank < kTp, "rank must lie in [0, ", kTp, ")");
  TORCH_CHECK(max_requests >= kMinRequests && max_requests <= kBatchCap,
              "max_requests must lie in [", kMinRequests, ", ", kBatchCap, "]");
  c10::cuda::CUDAGuard guard(device);
  std::unique_ptr<State> s(new State);
  s->device = device;
  s->rank = rank;
  s->max_requests = int(max_requests);
  py::module dist = py::module::import("torch.distributed");
  // Release what this rank holds before a collective failure is raised: the peers' arenas, then its
  // own (as close, with a barrier in between once the peers' mappings exist) and the local state.
  auto const release_peers = [&]() {
    for (int r = 0; r < kTp; ++r)
      if (s->peer_maps[r]) {
        m3_fabric_close(s->peer_maps[r]);
        s->peer_maps[r] = nullptr;
      }
  };
  auto const release_own = [&]() {
    if (s->arena_map) {
      m3_fabric_close(s->arena_map);
      s->arena_map = nullptr;
    }
    release_local(s.get());
  };
  // Every failure of one rank alone (the kernel configuration, the scratch, the operands, the plan
  // tables, the arena allocation) is exchanged with the arena handles and raised on every rank.
  std::string err;
  try {
    bind_plan(s.get(), ops, rank, device, eps, max_requests);
  } catch (c10::Error const &e) {
    err = e.what_without_backtrace();
  } catch (std::exception const &e) {
    err = e.what();
  }
  // arena: create, exchange the handles over torch.distributed, import the kTp - 1 peers
  std::string handle(m3_fabric_handle_size(), '\0');
  size_t mapped = 0;
  if (err.empty() && m3_fabric_create(device, kArenaBytes, &s->arena_map, handle.data(), &mapped))
    err = m3_fabric_error();
  py::list gathered(kTp);
  for (int i = 0; i < kTp; ++i)
    gathered[i] = py::none();
  dist.attr("all_gather_object")(gathered, py::make_tuple(py::bytes(handle), py::int_(mapped),
                                                          py::str(err), py::int_(s->grid)));
  // the head's markov words are indexed by (sender rank, CTA): every rank runs the same grid
  std::string plan_error;
  for (int r = 0; r < kTp && plan_error.empty(); ++r) {
    py::tuple m = gathered[r].cast<py::tuple>();
    if (!m[2].cast<std::string>().empty())
      plan_error =
          "draft plan failed on rank " + std::to_string(r) + ": " + m[2].cast<std::string>();
    else if (m[3].cast<int>() != s->grid)
      plan_error = "draft grid differs across ranks: " + std::to_string(m[3].cast<int>()) + " vs " +
                   std::to_string(s->grid);
  }
  if (!plan_error.empty()) {
    release_own(); // no peer is mapped yet
    TORCH_CHECK(false, plan_error);
  }
  std::string import_error;
  for (int r = 0; r < kTp; ++r) {
    if (r == rank) {
      s->peers[r] = static_cast<uint8_t *>(m3_fabric_address(s->arena_map));
      continue;
    }
    py::tuple m = gathered[r].cast<py::tuple>();
    std::string const h = m[0].cast<std::string>();
    if (m3_fabric_import(device, h.data(), m[1].cast<size_t>(), &s->peer_maps[r])) {
      import_error = "peer " + std::to_string(r) + ": " + m3_fabric_error();
      break;
    }
    s->peers[r] = static_cast<uint8_t *>(m3_fabric_address(s->peer_maps[r]));
  }
  py::list errs(kTp);
  for (int i = 0; i < kTp; ++i)
    errs[i] = py::none();
  dist.attr("all_gather_object")(errs, import_error.empty() ? py::object(py::none())
                                                            : py::object(py::str(import_error)));
  for (int r = 0; r < kTp; ++r)
    if (!errs[r].is_none()) {
      dist.attr("barrier")(); // every rank has passed its imports
      release_peers();
      dist.attr("barrier")(); // every rank has unmapped its peers' arenas before any is freed
      release_own();
      TORCH_CHECK(false, "draft arena import failed on rank ", r, ": ",
                  errs[r].cast<std::string>());
    }
  dist.attr("barrier")();
  for (int r = 0; r < kTp; ++r)
    s->args.arena[r] = s->peers[r];
  s->hidden = at::from_blob(s->peers[rank] + kOut, {int64_t(kRowsCap), int64_t(kHidden)},
                            at::TensorOptions().dtype(at::kBFloat16).device(at::kCUDA, device));
  return py::capsule(s.release(), kCapsule, &destroy_state);
}

at::Tensor hidden(py::capsule cap) { return state_of(cap)->hidden; }

void check_words(at::Tensor const &t, char const *name, int64_t numel, int device) {
  TORCH_CHECK(t.is_cuda() && t.get_device() == device && t.scalar_type() == at::kInt &&
                  t.is_contiguous() && t.numel() == numel,
              name, ": contiguous int32 of ", numel, " elements on cuda:", device);
}

// The device-resident step: bind the request table and the verify step's control words, then
// run_step(parity, requests_cap) = one chain (commit + draft) for every request slot below
// *num_requests, slot b serving request slots[b], the ids also written to draft_tokens[1 -
// parity][rid][1 .. 7].
void bind_step(py::capsule cap, at::Tensor num_requests, at::Tensor slots, at::Tensor past_verify,
               at::Tensor accept_len, at::Tensor draft_tokens, int64_t mask_id) {
  State *s = state_of(cap);
  int const R = s->max_requests;
  check_words(num_requests, "num_requests", 1, s->device);
  check_words(slots, "slots", R, s->device);
  check_words(past_verify, "past_verify", 2 * R, s->device);
  check_words(accept_len, "accept_len", R, s->device);
  check_words(draft_tokens, "draft_tokens", 2 * R * 8, s->device);
  for (auto const &t : {num_requests, slots, past_verify, accept_len, draft_tokens})
    s->keep.push_back(t);
  PrepArgs &p = s->prep;
  p.num_requests = ptr<int32_t>(num_requests);
  p.slots = ptr<int32_t>(slots);
  p.past_verify = ptr<int32_t>(past_verify);
  p.accept_len = ptr<int32_t>(accept_len);
  p.draft_tokens = ptr<int32_t>(draft_tokens);
  p.mask_id = mask_id;
  p.requests = R;
  s->loop_bound = true;
}

void run_step(py::capsule cap, int parity, int64_t requests_cap) {
  State *s = state_of(cap);
  TORCH_CHECK(s->loop_bound, "bind_step first");
  TORCH_CHECK(parity == 0 || parity == 1, "parity must be 0 or 1");
  TORCH_CHECK(requests_cap >= kMinRequests && requests_cap <= s->max_requests, "requests_cap in [",
              kMinRequests, ", ", s->max_requests, "]");
  c10::cuda::CUDAGuard guard(s->device);
  auto stream = at::cuda::getCurrentCUDAStream(s->device).stream();
  // one chain for every request of the call: every kernel reads the request count and the table at
  // entry
  Args a = s->args;
  a.prep = s->prep;
  a.prep.parity = parity;
  a.loop = 1;
  a.slot = 0;
  HeadArgs h = s->head;
  h.ids2 = const_cast<int32_t *>(
      a.prep.draft_tokens); // the call writes draft_tokens[1 - parity][rid][1 .. 7] too
  check_cuda(launch_commit(a, s->commit, s->plan_state, stream), "launch commit");
  check_cuda(launch_backbone(a, s->plan_state, stream), "launch draft layers");
  check_cuda(launch_head_step(a, h, s->plan_state, stream), "launch draft head");
}

// The host-driven step of request `rid` at slot `slot`: commit rows [start, start + rows) from the
// slot's aux rows / the draft at P with `anchor`, the values passed as launch arguments (Args::loop
// 2).
void commit(py::capsule cap, int64_t rid, int64_t start, int64_t rows, int64_t slot) {
  State *s = state_of(cap);
  TORCH_CHECK(rid >= 0 && rid < s->max_requests && slot >= 0 && slot < s->max_requests,
              "request id and slot in [0, ", s->max_requests, ")");
  TORCH_CHECK(start >= 0 && rows >= 0 && rows <= kCommitRows, "commit rows");
  c10::cuda::CUDAGuard guard(s->device);
  Args a = s->args;
  a.prep = s->prep;
  a.loop = 2;
  a.slot = int(slot);
  a.rid = int(rid);
  a.d_start = start;
  a.d_rows = int32_t(rows);
  check_cuda(launch_commit(a, s->commit, s->plan_state,
                           at::cuda::getCurrentCUDAStream(s->device).stream()),
             "launch commit");
}

void draft(py::capsule cap, int64_t rid, int64_t anchor, int64_t P, int64_t mask_id, int64_t slot) {
  State *s = state_of(cap);
  TORCH_CHECK(rid >= 0 && rid < s->max_requests && slot >= 0 && slot < s->max_requests,
              "request id and slot in [0, ", s->max_requests, ")");
  TORCH_CHECK(P >= 0, "draft position");
  c10::cuda::CUDAGuard guard(s->device);
  auto stream = at::cuda::getCurrentCUDAStream(s->device).stream();
  Args a = s->args;
  a.prep = s->prep;
  a.loop = 2;
  a.slot = int(slot);
  a.rid = int(rid);
  a.d_anchor = anchor;
  a.d_pos0 = P;
  a.d_mask = mask_id;
  HeadArgs h = s->head;
  h.ids2 = nullptr;
  check_cuda(launch_backbone(a, s->plan_state, stream), "launch draft layers");
  check_cuda(launch_head_step(a, h, s->plan_state, stream), "launch draft head");
}

void close_state(py::capsule cap) {
  State *s = static_cast<State *>(cap.get_pointer());
  if (s->closed)
    return;
  c10::cuda::CUDAGuard guard(s->device);
  check_cuda(cudaDeviceSynchronize(), "draft close sync");
  py::module::import("torch.distributed").attr("barrier")();
  s->hidden = at::Tensor();
  for (int r = 0; r < kTp; ++r)
    if (s->peer_maps[r]) {
      m3_fabric_close(s->peer_maps[r]);
      s->peer_maps[r] = nullptr;
    }
  py::module::import("torch.distributed").attr("barrier")(); // every peer unmapped this arena
  m3_fabric_close(s->arena_map);
  s->arena_map = nullptr;
  release_local(s);
  s->closed = true;
}
} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("plan", &plan);
  m.def("hidden", &hidden);
  m.def("commit", &commit);
  m.def("draft", &draft);
  m.def("bind_step", &bind_step);
  m.def("run_step", &run_step);
  m.def("close", &close_state);
  m.attr("MAX_REQUESTS") = py::int_(kBatchCap);
  m.attr("CONTEXT_RING") = py::int_(kCtxRing);
}
