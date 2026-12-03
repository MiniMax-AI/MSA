// Host side of the DSpark draft (the 8 ranks of one node): plan (arena exchange over CUDA IPC,
// operand binding, tensor maps), the commit launch, the draft-step launch (5 x (ATTN, FFN) + HEAD,
// one PDL chain), the device-resident step and close. Every operand is bound at plan time; a
// host-driven commit / draft passes its values as launch arguments, the device-resident step
// derives them from the verify step's control words.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <pybind11/stl.h>
#include <torch/extension.h>

#include <memory>
#include <string>
#include <vector>

#include "common/draft_args.h"

extern "C" {
const char *m3_ipc_error();
int m3_ipc_handle_size();
int m3_ipc_create(int device, size_t bytes, void **out, void *handle_out, size_t *mapped_size);
int m3_ipc_import(int device, const void *handle, size_t size, void **out);
void *m3_ipc_address(void *mapping);
int m3_ipc_close(void *mapping);
}

namespace py = pybind11;
using namespace dspark_draft;

namespace {
void check_cuda(cudaError_t s, char const *what) {
  TORCH_CHECK(s == cudaSuccess, what, ": ", cudaGetErrorString(s));
}

struct State {
  int device = -1, rank = -1, grid = 0;
  void *arena_map = nullptr;
  void *peer_maps[kTp] = {};
  uint8_t *peers[kTp] = {};
  Args args{};
  CommitArgs commit{};
  HeadArgs head{};
  PrepArgs prep{};
  bool loop_bound = false;
  bool closed = false;
  alignas(64) uint8_t plan_state[kPlanStateBytes] = {};
  std::vector<at::Tensor> keep;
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
              " tensor of the contract shape");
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

// Binds the plan's operands (every check that can fail on one rank alone, before any collective);
// the arena pointers follow once the arenas are mapped.
void bind_operands(State &s, py::dict const &ops, int rank, int device, double eps) {
  auto keep = [&](at::Tensor t) {
    s.keep.push_back(t);
    return t;
  };
  int64_t const cap = need(ops, "k_cache_0", at::kBFloat16, {-1, kHeadDim}, device).size(0);
  Args &a = s.args;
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
    at::Tensor const qkv =
        keep(need(ops, ("qkv" + p).c_str(), at::kByte, {kQkvRows, kHidden}, device));
    at::Tensor const qkv_sf = keep(
        need(ops, ("qkv_sf" + p).c_str(), at::kByte, {kQkvRows, kHidden / kScaleBlock}, device));
    la.qkv = ptr<uint8_t>(qkv);
    la.qkv_sf = ptr<uint8_t>(qkv_sf);
    la.o = ptr<uint8_t>(keep(need(ops, ("o" + p).c_str(), at::kByte, {kHidden, kQSize}, device)));
    la.o_sf = ptr<uint8_t>(
        keep(need(ops, ("o_sf" + p).c_str(), at::kByte, {kHidden, kQSize / kScaleBlock}, device)));
    la.gate_up = ptr<uint8_t>(
        keep(need(ops, ("gate_up" + p).c_str(), at::kByte, {kGateUpRows, kHidden}, device)));
    la.gate_up_sf = ptr<uint8_t>(keep(need(ops, ("gate_up_sf" + p).c_str(), at::kByte,
                                           {kGateUpRows, kHidden / kScaleBlock}, device)));
    la.down =
        ptr<uint8_t>(keep(need(ops, ("down" + p).c_str(), at::kByte, {kHidden, kInter}, device)));
    la.down_sf = ptr<uint8_t>(keep(
        need(ops, ("down_sf" + p).c_str(), at::kByte, {kHidden, kInter / kScaleBlock}, device)));
    la.k_cache = ptr<uint16_t>(
        keep(need(ops, ("k_cache" + p).c_str(), at::kBFloat16, {cap, kHeadDim}, device)));
    la.v_cache = ptr<uint16_t>(
        keep(need(ops, ("v_cache" + p).c_str(), at::kBFloat16, {cap, kHeadDim}, device)));
    // the commit's k / v projections are the k / v rows of the layer's qkv weight
    s.commit.k[l] = la.qkv + size_t(kQSize) * kHidden;
    s.commit.v[l] = la.qkv + size_t(kQSize + kHeadDim) * kHidden;
    s.commit.k_sf[l] = la.qkv_sf + size_t(kQSize) * (kHidden / kScaleBlock);
    s.commit.v_sf[l] = la.qkv_sf + size_t(kQSize + kHeadDim) * (kHidden / kScaleBlock);
    s.commit.k_norm[l] = la.k_norm;
    s.commit.k_cache[l] = la.k_cache;
    s.commit.v_cache[l] = la.v_cache;
  }
  a.input_ids = ptr<int64_t>(keep(need(ops, "input_ids", at::kLong, {kRows}, device)));
  a.embed = ptr<uint16_t>(keep(need(ops, "embed", at::kBFloat16, {-1, kHidden}, device)));
  a.out = ptr<uint16_t>(keep(need(ops, "out", at::kBFloat16, {kRows, kHidden}, device)));
  a.final_norm = ptr<uint16_t>(keep(need(ops, "final_norm", at::kBFloat16, {kHidden}, device)));
  a.positions = ptr<int64_t>(keep(need(ops, "positions", at::kLong, {kRows}, device)));
  a.kv_len = ptr<int32_t>(keep(need(ops, "kv_len", at::kInt, {1}, device)));
  at::Tensor const cos_sin = keep(need(ops, "cos_sin", at::kFloat, {-1, kRotaryDim}, device));
  TORCH_CHECK(cos_sin.size(0) >= cap, "cos_sin must cover the cache capacity");
  a.cos_sin = ptr<float>(cos_sin);
  a.rank = rank;
  a.eps = float(eps);

  CommitArgs &cm = s.commit;
  cm.aux = ptr<uint16_t>(
      keep(need(ops, "aux", at::kBFloat16, {kFeatures, kCommitRows, kHidden}, device)));
  cm.fc = ptr<uint16_t>(keep(need(ops, "fc", at::kBFloat16, {kFcRows, kAuxK}, device)));
  cm.hidden_norm = ptr<uint16_t>(keep(need(ops, "hidden_norm", at::kBFloat16, {kHidden}, device)));
  cm.start = ptr<int64_t>(keep(need(ops, "commit_start", at::kLong, {1}, device)));
  cm.rows = ptr<int32_t>(keep(need(ops, "commit_rows", at::kInt, {1}, device)));
  cm.cos_sin = a.cos_sin;
  cm.rank = rank;
  cm.eps = float(eps);

  HeadArgs &h = s.head;
  h.hidden = a.out;
  h.lm_head =
      ptr<uint16_t>(keep(need(ops, "lm_head", at::kBFloat16, {kVocabShard, kHidden}, device)));
  h.w1 = ptr<uint16_t>(keep(need(ops, "markov_w1", at::kBFloat16, {-1, kMarkovRank}, device)));
  h.w2 = ptr<uint16_t>(
      keep(need(ops, "markov_w2", at::kBFloat16, {kVocabShard, kMarkovRank}, device)));
  h.anchor = ptr<int64_t>(keep(need(ops, "anchor", at::kLong, {1}, device)));
  h.ids = ptr<int32_t>(keep(need(ops, "ids", at::kInt, {kRows}, device)));
  h.vocab = ops["vocab"].cast<int64_t>();
  h.rank = rank;

  // the step tensors, as the kernels' mirror destinations of the launch-argument (loop 2) and
  // control-word (loop 1) modes
  PrepArgs &pp = s.prep;
  pp.commit_start = const_cast<int64_t *>(cm.start);
  pp.commit_rows = const_cast<int32_t *>(cm.rows);
  pp.input_ids = const_cast<int64_t *>(a.input_ids);
  pp.positions = const_cast<int64_t *>(a.positions);
  pp.kv_len = const_cast<int32_t *>(a.kv_len);
  pp.anchor = const_cast<int64_t *>(h.anchor);
}

py::capsule plan(int rank, int device, py::dict ops, double eps) {
  TORCH_CHECK(rank >= 0 && rank < kTp, "rank must lie in [0, ", kTp, ")");
  c10::cuda::CUDAGuard guard(device);
  std::unique_ptr<State> s(new State);
  s->device = device;
  s->rank = rank;
  py::module dist = py::module::import("torch.distributed");
  // Release what this rank mapped before a collective failure is raised: the peers' arenas, then
  // its own (as close, with a barrier in between when the peers' mappings exist).
  const auto release_peers = [&]() {
    for (int r = 0; r < kTp; ++r)
      if (s->peer_maps[r]) {
        m3_ipc_close(s->peer_maps[r]);
        s->peer_maps[r] = nullptr;
      }
  };
  const auto release_own = [&]() {
    if (s->arena_map) {
      m3_ipc_close(s->arena_map);
      s->arena_map = nullptr;
    }
  };
  // Every failure of one rank alone (the operands, the kernel configuration, the arena allocation)
  // is exchanged with the arena handles and raised on every rank.
  std::string err;
  try {
    bind_operands(*s, ops, rank, device, eps);
    int needed = 0, resident = 0;
    check_cuda(configure_kernels(device, &needed, &resident), "configure draft kernels");
    TORCH_CHECK(resident >= needed, "the draft layer kernel needs one resident CTA per SM");
    check_cuda(configure_commit(device), "configure commit kernel");
  } catch (const c10::Error &e) {
    err = e.what_without_backtrace();
  } catch (const std::exception &e) {
    err = e.what();
  }
  // arena: create, exchange the handles over torch.distributed, import the kTp - 1 peers
  std::string handle(m3_ipc_handle_size(), '\0');
  size_t mapped = 0;
  if (err.empty() && m3_ipc_create(device, kArenaBytes, &s->arena_map, handle.data(), &mapped))
    err = m3_ipc_error();
  py::list gathered(kTp);
  for (int i = 0; i < kTp; ++i)
    gathered[i] = py::none();
  dist.attr("all_gather_object")(gathered,
                                 py::make_tuple(py::bytes(handle), py::int_(mapped), py::str(err)));
  for (int r = 0; r < kTp; ++r) {
    py::tuple m = gathered[r].cast<py::tuple>();
    if (!m[2].cast<std::string>().empty()) {
      release_own(); // no peer is mapped yet
      TORCH_CHECK(false, "draft plan failed on rank ", r, ": ", m[2].cast<std::string>());
    }
  }
  std::string import_error;
  for (int r = 0; r < kTp; ++r) {
    if (r == rank) {
      s->peers[r] = static_cast<uint8_t *>(m3_ipc_address(s->arena_map));
      continue;
    }
    py::tuple m = gathered[r].cast<py::tuple>();
    std::string const h = m[0].cast<std::string>();
    if (m3_ipc_import(device, h.data(), m[1].cast<size_t>(), &s->peer_maps[r])) {
      import_error = "peer " + std::to_string(r) + ": " + m3_ipc_error();
      break;
    }
    s->peers[r] = static_cast<uint8_t *>(m3_ipc_address(s->peer_maps[r]));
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

  Args &a = s->args;
  CommitArgs &cm = s->commit;
  HeadArgs &h = s->head;
  for (int r = 0; r < kTp; ++r) {
    a.arena[r] = s->peers[r];
    cm.arena[r] = s->peers[r];
    h.arena[r] = s->peers[r];
  }
  // the head's markov slots are indexed by (sender rank, CTA): every rank runs the same grid
  const cudaError_t prep = prepare_plan(a, h, cm, s->plan_state);
  s->grid = prep == cudaSuccess ? *reinterpret_cast<int const *>(s->plan_state) : 0;
  py::list grids(kTp);
  for (int i = 0; i < kTp; ++i)
    grids[i] = py::none();
  dist.attr("all_gather_object")(
      grids, py::make_tuple(py::int_(s->grid),
                            py::str(prep == cudaSuccess ? "" : cudaGetErrorString(prep))));
  std::string grid_error;
  for (int r = 0; r < kTp && grid_error.empty(); ++r) {
    py::tuple g = grids[r].cast<py::tuple>();
    if (!g[1].cast<std::string>().empty())
      grid_error =
          "prepare draft plan on rank " + std::to_string(r) + ": " + g[1].cast<std::string>();
    else if (g[0].cast<int>() != s->grid)
      grid_error = "draft grid differs across ranks: " + std::to_string(g[0].cast<int>()) + " vs " +
                   std::to_string(s->grid);
  }
  if (!grid_error.empty()) {
    release_peers();
    dist.attr("barrier")(); // every rank has unmapped its peers' arenas before any is freed
    release_own();
    TORCH_CHECK(false, grid_error);
  }
  return py::capsule(s.release(), kCapsule, &destroy_state);
}

// The device-resident step: bind the verify step's control words, then run_step(parity) = commit +
// draft, the ids also written to draft_tokens[1 - parity][1 .. 7].
void bind_step(py::capsule cap, at::Tensor past_verify, at::Tensor accept_len,
               at::Tensor draft_tokens, int64_t mask_id) {
  State *s = state_of(cap);
  TORCH_CHECK(past_verify.is_cuda() && past_verify.scalar_type() == at::kInt &&
                  past_verify.numel() == 2,
              "past_verify int32 [2]");
  TORCH_CHECK(accept_len.is_cuda() && accept_len.scalar_type() == at::kInt &&
                  accept_len.numel() == 1,
              "accept_len int32 [1]");
  TORCH_CHECK(draft_tokens.is_cuda() && draft_tokens.scalar_type() == at::kInt &&
                  draft_tokens.is_contiguous() && draft_tokens.numel() == 16,
              "draft_tokens int32 [2][8]");
  s->keep.push_back(past_verify);
  s->keep.push_back(accept_len);
  s->keep.push_back(draft_tokens);
  PrepArgs &p = s->prep;
  p.past_verify = ptr<int32_t>(past_verify);
  p.accept_len = ptr<int32_t>(accept_len);
  p.draft_tokens = ptr<int32_t>(draft_tokens);
  p.commit_start = const_cast<int64_t *>(s->commit.start);
  p.commit_rows = const_cast<int32_t *>(s->commit.rows);
  p.input_ids = const_cast<int64_t *>(s->args.input_ids);
  p.positions = const_cast<int64_t *>(s->args.positions);
  p.kv_len = const_cast<int32_t *>(s->args.kv_len);
  p.anchor = const_cast<int64_t *>(s->head.anchor);
  p.mask_id = mask_id;
  s->loop_bound = true;
}

void run_step(py::capsule cap, int parity) {
  State *s = state_of(cap);
  TORCH_CHECK(s->loop_bound, "bind_step first");
  c10::cuda::CUDAGuard guard(s->device);
  auto stream = at::cuda::getCurrentCUDAStream(s->device).stream();
  // no prep kernel: every kernel of the step derives the step inputs from the control words
  // (Args::loop)
  Args a = s->args;
  a.prep = s->prep;
  a.prep.parity = parity;
  a.loop = 1;
  HeadArgs h = s->head;
  h.ids2 = const_cast<int32_t *>(a.prep.draft_tokens) + (1 - parity) * 8 + 1;
  check_cuda(launch_commit(a, s->commit, s->plan_state, stream), "launch commit");
  check_cuda(launch_backbone(a, s->plan_state, stream), "launch draft layers");
  check_cuda(launch_head_step(a, h, s->plan_state, stream), "launch draft head");
}

// The host-driven step: commit rows [start, start + rows) / the draft at P with `anchor`, the
// step's values passed as launch arguments (Args::loop 2; the kernels also write them to the step
// tensors), so the commit -> draft chain has no other launches.
void commit(py::capsule cap, int64_t start, int64_t rows) {
  State *s = state_of(cap);
  TORCH_CHECK(start >= 0 && rows >= 0 && rows <= kCommitRows, "commit rows");
  c10::cuda::CUDAGuard guard(s->device);
  Args a = s->args;
  a.prep = s->prep;
  a.loop = 2;
  a.d_start = start;
  a.d_rows = int32_t(rows);
  check_cuda(launch_commit(a, s->commit, s->plan_state,
                           at::cuda::getCurrentCUDAStream(s->device).stream()),
             "launch commit");
}

void draft(py::capsule cap, int64_t anchor, int64_t P, int64_t mask_id) {
  State *s = state_of(cap);
  TORCH_CHECK(P >= 0, "draft position");
  c10::cuda::CUDAGuard guard(s->device);
  auto stream = at::cuda::getCurrentCUDAStream(s->device).stream();
  Args a = s->args;
  a.prep = s->prep;
  a.loop = 2;
  a.d_anchor = anchor;
  a.d_pos0 = P;
  a.d_mask = mask_id;
  check_cuda(launch_backbone(a, s->plan_state, stream), "launch draft layers");
  check_cuda(launch_head_step(a, s->head, s->plan_state, stream), "launch draft head");
}

void close_state(py::capsule cap) {
  State *s = static_cast<State *>(cap.get_pointer());
  if (s->closed)
    return;
  c10::cuda::CUDAGuard guard(s->device);
  check_cuda(cudaDeviceSynchronize(), "draft close sync");
  py::module::import("torch.distributed").attr("barrier")();
  for (int r = 0; r < kTp; ++r)
    if (s->peer_maps[r])
      m3_ipc_close(s->peer_maps[r]);
  py::module::import("torch.distributed").attr("barrier")(); // every peer unmapped this arena
  m3_ipc_close(s->arena_map);
  s->keep.clear();
  s->closed = true;
}
} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("plan", &plan);
  m.def("commit", &commit);
  m.def("draft", &draft);
  m.def("bind_step", &bind_step);
  m.def("run_step", &run_step);
  m.def("close", &close_state);
}
