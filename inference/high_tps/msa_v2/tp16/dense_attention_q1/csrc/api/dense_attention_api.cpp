// Torch extension entry of the TP16 dense attention decode layer at one token per call (the plain,
// non-speculative decode row; kQ = 1 in m3_abi.h drives every shape check below). plan packs
// the weights of this rank into kernel pages and maps the cross-rank arena through CUDA fabric
// handles; run launches one persistent 152-CTA kernel per rank per decode step; close unmaps.
#include "m3_abi.h"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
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
int m3_dense_init(int device);
int m3_launch_dense(const m3::DenseArgs *args, cudaStream_t stream);
size_t m3_dense_qk_pages_bytes();
size_t m3_dense_wo_pages_bytes();
}

namespace {

constexpr const char *kStateCapsule = "high_tps_rank_state";

struct RankState {
  int rank = 0, world = 0, device = 0;
  void *arena_map = nullptr;        // own fabric mapping
  void *peer_maps[m3::kWorld] = {}; // imported peers (nullptr for self)
  uint8_t *peers[m3::kWorld] = {};
  bool closed = false;
  int64_t cache_capacity = 0;
  size_t arena_bytes = m3::arena::kArenaBytes;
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

// Pack the weights of this rank (every rank serves eight heads and the replicated K / V head),
// create the local arena, exchange fabric handles on the default torch.distributed group, import
// every peer, and return the opaque state dict. Collective: all 16 ranks must call it together.
py::dict plan(int64_t rank, int64_t world_size, int64_t device_index, int64_t cache_capacity,
              const torch::Tensor &input_gamma, const torch::Tensor &q_gamma,
              const torch::Tensor &k_gamma, const torch::Tensor &wq, const torch::Tensor &wq_scales,
              const torch::Tensor &wk, const torch::Tensor &wk_scales, const torch::Tensor &wv,
              const torch::Tensor &wv_scales, const torch::Tensor &wo,
              const torch::Tensor &wo_scales) {
  TORCH_CHECK(world_size == m3::kWorld, "this layer requires the full 16-rank group");
  TORCH_CHECK(rank >= 0 && rank < m3::kWorld, "rank must be in [0, 16)");
  TORCH_CHECK(cache_capacity >= m3::kQ,
              "cache_capacity must hold at least one decode call (one row)");
  check_cuda(cudaSetDevice(int(device_index)), "cudaSetDevice");
  auto *rs = new RankState;
  rs->rank = int(rank);
  rs->world = int(world_size);
  rs->device = int(device_index);
  rs->cache_capacity = cache_capacity;
  const int device = rs->device;
  constexpr int64_t kQRows = int64_t(m3::kHeadsPerRank) * m3::kD;
  check_tensor(input_gamma, "input_gamma", torch::kBFloat16, {m3::kH}, device);
  check_tensor(q_gamma, "q_gamma", torch::kBFloat16, {m3::kD}, device);
  check_tensor(k_gamma, "k_gamma", torch::kBFloat16, {m3::kD}, device);
  check_tensor(wq, "wq", torch::kUInt8, {kQRows, m3::kH}, device);
  check_tensor(wq_scales, "wq_scales", torch::kUInt8, {kQRows, m3::kG}, device);
  check_tensor(wk, "wk", torch::kUInt8, {m3::kD, m3::kH}, device);
  check_tensor(wk_scales, "wk_scales", torch::kUInt8, {m3::kD, m3::kG}, device);
  check_tensor(wv, "wv", torch::kUInt8, {m3::kV, m3::kH}, device);
  check_tensor(wv_scales, "wv_scales", torch::kUInt8, {m3::kV, m3::kG}, device);
  check_tensor(wo, "wo", torch::kUInt8, {m3::kH, m3::kOprojK}, device);
  check_tensor(wo_scales, "wo_scales", torch::kUInt8, {m3::kH, m3::kOprojGroups}, device);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(device).stream();

  py::dict t;
  // Projection pages: rows [wq (2048); wk (256); wv (256)] = 160 tiles of 16 rows x 7 K-pages.
  auto payload = torch::cat({wq, wk, wv}).contiguous();
  auto scales = torch::cat({wq_scales, wk_scales, wv_scales}).contiguous();
  TORCH_CHECK(payload.size(0) == m3::kProjRows && scales.size(0) == m3::kProjRows,
              "projection rows");
  TORCH_CHECK(m3_mxfp8_pages_bytes(m3::kProjRows, m3::kH, m3::kQkRowsPerPage, m3::kProjPageK) ==
                  m3_dense_qk_pages_bytes(),
              "projection page bytes");
  auto qk_pages = u8(int64_t(m3_dense_qk_pages_bytes()), device);
  int rc = m3_pack_mxfp8_pages(dptr(payload), dptr(scales), m3::kProjRows, m3::kH,
                               m3::kQkRowsPerPage, m3::kProjPageK, 0, qk_pages.data_ptr(), stream);
  if (rc)
    fail("dense projection page packing failed rc=" + std::to_string(rc));
  // Output projection pages: 448 tiles of 16 output rows x the full local K = 2048.
  TORCH_CHECK(m3_mxfp8_pages_bytes(m3::kH, m3::kOprojK, 16, m3::kOprojK) ==
                  m3_dense_wo_pages_bytes(),
              "output projection page bytes");
  auto wo_pages = u8(int64_t(m3_dense_wo_pages_bytes()), device);
  rc = m3_pack_mxfp8_pages(dptr(wo), dptr(wo_scales), m3::kH, m3::kOprojK, 16, m3::kOprojK, 0,
                           wo_pages.data_ptr(), stream);
  if (rc)
    fail("dense output projection page packing failed rc=" + std::to_string(rc));
  t["qk_pages"] = qk_pages;
  t["wo_pages"] = wo_pages;
  t["input_gamma"] = keep(input_gamma);
  t["q_gamma"] = keep(q_gamma);
  t["k_gamma"] = keep(k_gamma);
  check_cuda(cudaStreamSynchronize(stream), "weight preparation");
  if (m3_dense_init(device))
    fail("dense attention kernel cannot be co-resident: this device must expose at least 152 SMs "
         "with the required shared memory");

  py::module dist = py::module::import("torch.distributed");
  const int hs = m3_fabric_handle_size();
  std::string handle(hs, '\0');
  size_t mapped = 0;
  std::string err;
  if (m3_fabric_create(device, rs->arena_bytes, &rs->arena_map, handle.data(), &mapped))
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
    if (m3_fabric_import(device, h.data(), m[1].cast<size_t>(), &rs->peer_maps[r])) {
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

// One decode step: exactly one kernel launch on the current stream, no host-device synchronization,
// no allocation. `past` is a Python int or an int32 [1] device tensor (see the resolution below).
void run(const py::dict &state, const py::object &past, const std::optional<int64_t> &past_max,
         const torch::Tensor &x, const torch::Tensor &residual, const torch::Tensor &positions,
         const torch::Tensor &rope, const torch::Tensor &k_cache, const torch::Tensor &v_cache,
         const torch::Tensor &attn_out, const torch::Tensor &residual_out,
         const std::optional<torch::Tensor> &xq, const std::optional<torch::Tensor> &xq_scales) {
  RankState *rs = get_state(state);
  const int device = rs->device;
  py::dict t = state["tensors"].cast<py::dict>();
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(device).stream();

  // `past`: a Python int (value form; the launch helper selects the attention body from it and a
  // captured graph replays the same value) or an int32 [1] CUDA tensor on this device (device form;
  // the kernel reads P at entry and selects the body itself, so one captured graph serves every
  // value a preceding kernel writes). The tensor form requires `past_max`, the upper bound of the
  // device value, checked against the cache capacity. The device form requires
  // 0 <= *past <= past_max at every launch.
  int64_t past_bound = 0;
  const int32_t *past_dev = nullptr;
  if (THPVariable_Check(past.ptr())) { // at::Tensor has a custom caster: py::isinstance<torch::Tensor> is always false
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
              "past (past_max in the tensor form) must be nonnegative and leave one writable "
              "cache row (past + 1 <= cache_capacity)");
  check_tensor(x, "x", torch::kBFloat16, {m3::kQ, m3::kH}, device);
  check_tensor(residual, "residual", torch::kBFloat16, {m3::kQ, m3::kH}, device);
  check_tensor(positions, "positions", torch::kInt64, {m3::kQ}, device);
  TORCH_CHECK(rope.is_cuda() && rope.device().index() == device &&
                  rope.scalar_type() == torch::kFloat32 && rope.is_contiguous() &&
                  rope.dim() == 2 && rope.size(0) >= 1 && rope.size(1) == m3::kR,
              "rope must be a contiguous FP32 [rows, 64] table on cuda:", device);
  check_tensor(k_cache, "k_cache", torch::kUInt8, {rs->cache_capacity, 1, m3::kD}, device);
  check_tensor(v_cache, "v_cache", torch::kUInt8, {rs->cache_capacity, 1, m3::kV}, device);
  check_tensor(attn_out, "attn_out", torch::kBFloat16, {m3::kQ, m3::kH}, device);
  check_tensor(residual_out, "residual_out", torch::kBFloat16, {m3::kQ, m3::kH}, device);
  TORCH_CHECK(xq.has_value() == xq_scales.has_value(), "xq and xq_scales must be passed together");
  if (xq.has_value()) {
    check_tensor(*xq, "xq", torch::kUInt8, {m3::kQ, m3::kH}, device);
    check_tensor(*xq_scales, "xq_scales", torch::kUInt8, {m3::kQ, m3::kG}, device);
  }

  m3::DenseArgs a{};
  a.rank = rs->rank;
  a.past = int(past_bound);
  a.past_dev = past_dev;
  for (int r = 0; r < m3::kWorld; ++r)
    a.peers[r] = rs->peers[r];
  a.x = static_cast<const __nv_bfloat16 *>(x.data_ptr());
  a.residual = static_cast<const __nv_bfloat16 *>(residual.data_ptr());
  a.input_gamma = static_cast<const __nv_bfloat16 *>(tensor_of(t, "input_gamma").data_ptr());
  a.q_gamma = static_cast<const __nv_bfloat16 *>(tensor_of(t, "q_gamma").data_ptr());
  a.k_gamma = static_cast<const __nv_bfloat16 *>(tensor_of(t, "k_gamma").data_ptr());
  a.positions = static_cast<const int64_t *>(positions.data_ptr());
  a.rope = static_cast<const float *>(rope.data_ptr());
  a.k_cache = static_cast<uint8_t *>(k_cache.data_ptr());
  a.v_cache = static_cast<uint8_t *>(v_cache.data_ptr());
  a.qk_pages = static_cast<const uint8_t *>(tensor_of(t, "qk_pages").data_ptr());
  a.wo_pages = static_cast<const uint8_t *>(tensor_of(t, "wo_pages").data_ptr());
  a.attn_out = static_cast<__nv_bfloat16 *>(attn_out.data_ptr());
  a.residual_out = static_cast<__nv_bfloat16 *>(residual_out.data_ptr());
  a.xq_out = xq.has_value() ? static_cast<uint8_t *>(xq->data_ptr()) : nullptr;
  a.xq_scales_out = xq_scales.has_value() ? static_cast<uint8_t *>(xq_scales->data_ptr()) : nullptr;
  const int rc = m3_launch_dense(&a, stream);
  if (rc)
    fail(std::string("dense attention launch failed: ") + cudaGetErrorString(cudaError_t(rc)));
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
  m.def("plan", &plan);
  m.def("run", &run);
  m.def("close", &close_state);
}
