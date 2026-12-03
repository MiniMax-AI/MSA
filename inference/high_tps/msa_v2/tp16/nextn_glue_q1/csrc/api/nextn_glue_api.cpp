// Torch extension entry of the TP16 NextN glue (one row per call): embedding gather, the two Gemma norms, the
// concatenated projection against this rank's output-row slice of eh_proj and the all-gather of the BF16 slices. plan
// packs the eh_proj slice into kernel pages, clones the two norm weights, keeps a reference to the embedding table and
// maps the cross-rank arena through CUDA fabric handles; run issues one kernel launch per rank per call; close unmaps.
#include "m3_abi.h"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include <torch/extension.h>

namespace py = pybind11;

extern "C" {
const char *m3_fabric_error();
int m3_fabric_handle_size();
int m3_fabric_create(int device, size_t bytes, void **out, void *handle_out, size_t *mapped_size);
int m3_fabric_import(int device, const void *handle, size_t size, void **out);
void *m3_fabric_address(void *mapping);
int m3_fabric_close(void *mapping);
int m3_nextn_glue_init(int device);
int m3_launch_nextn_glue(const m3::NextnGlueArgs *args, cudaStream_t stream);
size_t m3_nextn_glue_eh_pages_bytes();
size_t m3_nextn_glue_dynamic_smem_bytes();
int m3_nextn_glue_pack_eh(const void *w, void *eh_pages, cudaStream_t stream);
}

namespace {

constexpr const char *kStateCapsule = "high_tps_rank_state";

// Per-rank state: the local fabric arena, the imported peer arenas and the device.
struct RankState {
  int rank = 0, world = 0, device = 0;
  void *arena_map = nullptr;        // own fabric mapping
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
void check_tensor(const torch::Tensor &t, const char *name, torch::ScalarType dtype,
                  torch::IntArrayRef shape, int device) {
  TORCH_CHECK(t.is_cuda() && t.device().index() == device, name, " must live on cuda:", device);
  TORCH_CHECK(t.scalar_type() == dtype, name, " has dtype ", t.scalar_type(), "; expected ", dtype);
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
  TORCH_CHECK(t.sizes() == shape, name, " has shape ", t.sizes(), "; expected ", shape);
}
// The replicated embedding table: BF16 [V, 7168] for any V >= 1 (the kernel reads rows by id only).
void check_table(const torch::Tensor &t, int device) {
  TORCH_CHECK(t.is_cuda() && t.device().index() == device, "embed_table must live on cuda:", device);
  TORCH_CHECK(t.scalar_type() == torch::kBFloat16, "embed_table must be BF16");
  TORCH_CHECK(t.is_contiguous(), "embed_table must be contiguous");
  TORCH_CHECK(t.dim() == 2 && t.size(1) == m3::kH && t.size(0) >= 1,
              "embed_table must be [V, 7168] with V >= 1; got ", t.sizes());
}

// Collective on the default torch.distributed group: every rank packs its eh_proj slice into kernel
// pages, creates its arena, exports the fabric handle and imports the fifteen peer arenas.
py::dict plan(int64_t rank, int64_t world_size, int64_t device_index,
              const torch::Tensor &embed_table, const torch::Tensor &enorm_gamma,
              const torch::Tensor &hnorm_gamma, const torch::Tensor &eh_proj_shard) {
  TORCH_CHECK(world_size == m3::kWorld, "this layer requires the full 16-rank group");
  TORCH_CHECK(rank >= 0 && rank < world_size, "rank must be in [0, 16)");
  const int device = int(device_index);
  check_cuda(cudaSetDevice(device), "cudaSetDevice");
  check_table(embed_table, device);
  check_tensor(enorm_gamma, "enorm_gamma", torch::kBFloat16, {m3::kH}, device);
  check_tensor(hnorm_gamma, "hnorm_gamma", torch::kBFloat16, {m3::kH}, device);
  check_tensor(eh_proj_shard, "eh_proj_shard", torch::kBFloat16, {m3::kOwnerRows, m3::kK2}, device);

  auto *rs = new RankState;
  rs->rank = int(rank);
  rs->world = int(world_size);
  rs->device = device;
  py::dict state, t;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(device).stream();

  // Lossless weight page preparation (static model tensors only; the BF16 bytes are permuted,
  // never changed). The norm weights are cloned so the caller may release them after plan(); the
  // embedding table is read in place and must stay allocated and unchanged until close().
  {
    auto pages = u8(int64_t(m3_nextn_glue_eh_pages_bytes()), device);
    const int rc = m3_nextn_glue_pack_eh(eh_proj_shard.data_ptr(), pages.data_ptr(), stream);
    if (rc)
      fail("eh_proj page packing failed rc=" + std::to_string(rc));
    t["eh_pages"] = pages;
    t["enorm_gamma"] = enorm_gamma.detach().clone();
    t["hnorm_gamma"] = hnorm_gamma.detach().clone();
  }
  check_cuda(cudaStreamSynchronize(stream), "weight preparation");

  // Kernel attributes / residency: the 128 CTAs run as 32 co-resident clusters of four.
  if (m3_nextn_glue_init(device))
    fail("glue kernel cannot be resident: this device must hold 32 four-CTA clusters of the kernel at once "
         "(128 SMs with " + std::to_string(m3_nextn_glue_dynamic_smem_bytes()) + " bytes of dynamic shared memory each)");

  // Arena: create locally, exchange fabric handles, import peers.
  py::module dist = py::module::import("torch.distributed");
  const int hs = m3_fabric_handle_size();
  std::string handle(hs, '\0');
  size_t mapped = 0;
  std::string err;
  if (m3_fabric_create(device, m3::arena::kArenaBytes, &rs->arena_map, handle.data(), &mapped))
    err = m3_fabric_error();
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
    if (!errs[r].is_none())
      fail("fabric import failed: " + errs[r].cast<std::string>());
  dist.attr("barrier")();

  state["handle"] = py::capsule(rs, kStateCapsule);
  state["tensors"] = t;
  state["embed_table"] = embed_table;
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

// One glue call: a single kernel launch on the current stream, no host-device synchronization, no
// allocation. tokens, prev_hidden and positions are read on the device, so a captured graph replays
// with their current values.
void run(const py::dict &state, const torch::Tensor &tokens, const torch::Tensor &prev_hidden,
         const torch::Tensor &positions, const torch::Tensor &h) {
  TORCH_CHECK(!state["closed"].cast<bool>(), "glue state already closed");
  auto *rs = state_of(state);
  TORCH_CHECK(rs != nullptr && !rs->closed, "glue state already closed");
  const int device = rs->device;
  check_tensor(tokens, "tokens", torch::kInt32, {m3::kQ}, device);
  check_tensor(prev_hidden, "prev_hidden", torch::kBFloat16, {m3::kQ, m3::kH}, device);
  check_tensor(positions, "positions", torch::kInt64, {m3::kQ}, device);
  check_tensor(h, "h", torch::kBFloat16, {m3::kQ, m3::kH}, device);
  py::dict t = state["tensors"].cast<py::dict>();
  const torch::Tensor table = state["embed_table"].cast<torch::Tensor>();
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(device).stream();
  m3::NextnGlueArgs m{};
  m.rank = rs->rank;
  for (int r = 0; r < m3::kWorld; ++r)
    m.peers[r] = rs->peers[r];
  m.tokens = static_cast<const int32_t *>(tokens.data_ptr());
  m.prev_hidden = static_cast<const __nv_bfloat16 *>(prev_hidden.data_ptr());
  m.positions = static_cast<const int64_t *>(positions.data_ptr());
  m.embed_table = static_cast<const __nv_bfloat16 *>(table.data_ptr());
  m.enorm_gamma = static_cast<const __nv_bfloat16 *>(tensor_of(t, "enorm_gamma").data_ptr());
  m.hnorm_gamma = static_cast<const __nv_bfloat16 *>(tensor_of(t, "hnorm_gamma").data_ptr());
  m.eh_pages = static_cast<const uint8_t *>(tensor_of(t, "eh_pages").data_ptr());
  m.h = static_cast<__nv_bfloat16 *>(h.data_ptr());
  const int rc = m3_launch_nextn_glue(&m, stream);
  if (rc)
    fail(std::string("glue launch failed: ") + cudaGetErrorString(cudaError_t(rc)));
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
  state["embed_table"] = py::none();
}

} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("plan", &plan);
  m.def("run", &run);
  m.def("close", &close_state);
}
