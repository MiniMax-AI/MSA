// Torch extension binding of the TP16 MXFP8 MoE decode kernel (eight tokens per step): plan (weight page
// packing, fabric arena exchange), run (one kernel launch per decode step) and close.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cstdint>
#include <stdexcept>
#include <string>

#include "m3_abi.h"

namespace py = pybind11;

extern "C" {
const char *m3_fabric_error();
int m3_fabric_handle_size();
int m3_fabric_create(int device, size_t bytes, void **out, void *handle_out, size_t *mapped_size);
int m3_fabric_import(int device, const void *handle, size_t size, void **out);
void *m3_fabric_address(void *mapping);
int m3_fabric_close(void *mapping);
int m3_moe_init(int device);
int m3_launch_moe(const m3::MoeArgsMx *args, cudaStream_t stream, int programmatic);
size_t m3_moe_router_pages_bytes();
size_t m3_moe_gu_pages_bytes();
size_t m3_moe_down_pages_bytes();
int m3_moe_pack_router(const void *router_bf16, void *router_pages, cudaStream_t stream);
int m3_moe_pack_gu(const void *payload, const void *scales, int n, int slot0, void *gu_pages,
                   cudaStream_t stream);
int m3_moe_pack_down(const void *payload, const void *scales, int n, int slot0, void *down_pages,
                     cudaStream_t stream);
}

namespace {

constexpr const char *kStateCapsule = "high_tps_rank_state";
// The kernel moves the eight activation rows with 16-byte vector loads / stores and bulk copies, so the
// base address of every [8, 7168] BF16 run() tensor must be a multiple of 16 bytes (every fresh torch
// allocation is; a view into a larger buffer must start at a 16-byte boundary).
constexpr size_t kRowAlignment = 16;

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
                  torch::IntArrayRef shape, int device, bool row_aligned = false) {
  TORCH_CHECK(t.is_cuda() && t.device().index() == device, name, " must live on cuda:", device);
  TORCH_CHECK(t.scalar_type() == dtype, name, " has the wrong dtype");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
  TORCH_CHECK(t.sizes() == shape, name, " has the wrong shape");
  if (row_aligned) {
    const auto misalignment = reinterpret_cast<uintptr_t>(t.data_ptr()) % kRowAlignment;
    TORCH_CHECK(misalignment == 0, name, " must be 16-byte aligned (its base address is ", misalignment,
                " bytes past a 16-byte boundary; the kernel reads and writes the rows with 16-byte "
                "vector accesses): pass a fresh allocation or a view that starts at a 16-byte boundary");
  }
}

// Collective on the default torch.distributed group: every rank creates its arena, exports the
// fabric handle, imports the fifteen peer arenas and packs its weight pages.
py::dict plan(int64_t rank, int64_t world_size, int64_t device_index,
              const torch::Tensor &norm_weight, const torch::Tensor &router,
              const torch::Tensor &bias, const torch::Tensor &gate_up,
              const torch::Tensor &gate_up_scales, const torch::Tensor &down,
              const torch::Tensor &down_scales, const torch::Tensor &sh_gate_up,
              const torch::Tensor &sh_gate_up_scales, const torch::Tensor &sh_down,
              const torch::Tensor &sh_down_scales) {
  TORCH_CHECK(world_size == m3::kWorld, "this layer requires the full 16-rank group");
  TORCH_CHECK(rank >= 0 && rank < world_size, "rank out of range");
  const int device = int(device_index);
  check_cuda(cudaSetDevice(device), "cudaSetDevice");
  check_tensor(norm_weight, "norm_weight", torch::kBFloat16, {m3::kH}, device);
  check_tensor(router, "router", torch::kBFloat16, {m3::kExperts, m3::kH}, device);
  check_tensor(bias, "bias", torch::kFloat32, {m3::kExperts}, device);
  check_tensor(gate_up, "gate_up", torch::kUInt8, {m3::kExperts, m3::kRoutedGateUpRows, m3::kH},
               device);
  check_tensor(gate_up_scales, "gate_up_scales", torch::kUInt8,
               {m3::kExperts, m3::kRoutedGateUpRows, m3::kG}, device);
  check_tensor(down, "down", torch::kUInt8, {m3::kExperts, m3::kH, m3::kRoutedF}, device);
  check_tensor(down_scales, "down_scales", torch::kUInt8,
               {m3::kExperts, m3::kH, m3::kRoutedFGroups}, device);
  check_tensor(sh_gate_up, "sh_gate_up", torch::kUInt8, {m3::kSharedGateUpRows, m3::kH}, device);
  check_tensor(sh_gate_up_scales, "sh_gate_up_scales", torch::kUInt8,
               {m3::kSharedGateUpRows, m3::kG}, device);
  check_tensor(sh_down, "sh_down", torch::kUInt8, {m3::kH, m3::kSharedF}, device);
  check_tensor(sh_down_scales, "sh_down_scales", torch::kUInt8, {m3::kH, m3::kSharedFGroups},
               device);

  auto *rs = new RankState;
  rs->rank = int(rank);
  rs->world = int(world_size);
  rs->device = device;
  py::dict state, t;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(device).stream();

  // Lossless weight page preparation (static model tensors only; the MXFP8 / BF16 bytes are
  // permuted, never changed). Page slot 384 of the expert page tensors holds the shared expert.
  {
    auto router_pages = u8(int64_t(m3_moe_router_pages_bytes()), device);
    auto gu_pages = u8(int64_t(m3_moe_gu_pages_bytes()), device);
    auto down_pages = u8(int64_t(m3_moe_down_pages_bytes()), device);
    int rc = m3_moe_pack_router(router.data_ptr(), router_pages.data_ptr(), stream);
    if (!rc)
      rc = m3_moe_pack_gu(gate_up.data_ptr(), gate_up_scales.data_ptr(), m3::kExperts, 0,
                          gu_pages.data_ptr(), stream);
    if (!rc)
      rc = m3_moe_pack_gu(sh_gate_up.data_ptr(), sh_gate_up_scales.data_ptr(), 1, m3::kSharedSlot,
                          gu_pages.data_ptr(), stream);
    if (!rc)
      rc = m3_moe_pack_down(down.data_ptr(), down_scales.data_ptr(), m3::kExperts, 0,
                            down_pages.data_ptr(), stream);
    if (!rc)
      rc = m3_moe_pack_down(sh_down.data_ptr(), sh_down_scales.data_ptr(), 1, m3::kSharedSlot,
                            down_pages.data_ptr(), stream);
    if (rc)
      fail("moe page packing failed rc=" + std::to_string(rc));
    t["router_pages"] = router_pages;
    t["gu_pages"] = gu_pages;
    t["down_pages"] = down_pages;
    // Plan-owned copies of the small vectors, so the caller may release its tensors after plan().
    t["norm_weight"] = norm_weight.detach().clone();
    t["bias"] = bias.detach().clone();
  }
  check_cuda(cudaStreamSynchronize(stream), "weight preparation");

  // Kernel attributes / residency (every in-kernel wait assumes the 152 CTAs are co-resident).
  if (m3_moe_init(device))
    fail("moe kernel cannot be co-resident: this device must expose at least 152 SMs with the "
         "required shared memory");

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
  state["closed"] = false;
  int64_t retained = 0;
  for (auto item : t) {
    const auto tensor = item.second.cast<torch::Tensor>();
    retained += tensor.numel() * tensor.element_size();
  }
  state["retained_bytes"] = retained;
  state["arena_bytes"] = int64_t(mapped);
  // Format tag of the packed weight pages: the kernel's page addressing and its in-page scale panels
  // assume exactly this layout; pages packed by another version of this module are not interchangeable
  // (an older paired layout streams the right payload with permuted scales and no fault), so every
  // launch checks the tag. packer_format names the layout in words for receipts and caches.
  state["page_format"] = int64_t(m3::kPageFormat);
  state["packer_format"] = std::string(m3::kPackerFormatReceipt);
  return state;
}

// One kernel launch on the current stream. No host-device synchronization, no allocation.
void run(const py::dict &state, const torch::Tensor &attn_out, const torch::Tensor &residual,
         const torch::Tensor &hidden_states, const torch::Tensor &residual_out,
         const torch::Tensor &output, const torch::Tensor &route_ids, bool programmatic) {
  TORCH_CHECK(!state["closed"].cast<bool>(), "MoE state already closed");
  const bool tagged = state.contains("page_format");
  TORCH_CHECK(tagged && state["page_format"].cast<int64_t>() == m3::kPageFormat,
              "MoE plan receipt carries weight page format ",
              tagged ? std::to_string(state["page_format"].cast<int64_t>()) : std::string("none"),
              " but this kernel consumes format ", m3::kPageFormat,
              "; pages packed by another version of this module are not interchangeable: "
              "re-plan with this version");
  auto *rs = state_of(state);
  const int device = rs->device;
  check_tensor(attn_out, "attn_out", torch::kBFloat16, {m3::kQ, m3::kH}, device, true);
  check_tensor(residual, "residual", torch::kBFloat16, {m3::kQ, m3::kH}, device, true);
  check_tensor(hidden_states, "hidden_states", torch::kBFloat16, {m3::kQ, m3::kH}, device, true);
  check_tensor(residual_out, "residual_out", torch::kBFloat16, {m3::kQ, m3::kH}, device, true);
  check_tensor(output, "output", torch::kBFloat16, {m3::kQ, m3::kH}, device, true);
  check_tensor(route_ids, "route_ids", torch::kInt32, {m3::kQ, m3::kTopExperts}, device);
  py::dict t = state["tensors"].cast<py::dict>();
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(device).stream();
  m3::MoeArgsMx m{};
  m.rank = rs->rank;
  for (int r = 0; r < m3::kWorld; ++r)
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
  const int rc = m3_launch_moe(&m, stream, programmatic ? 1 : 0);
  if (rc)
    fail(std::string("MoE launch failed: ") + cudaGetErrorString(cudaError_t(rc)));
}

// Collective: every rank stops touching peer memory (barrier) before anyone unmaps. Idempotent.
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
}

} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("plan", &plan);
  m.def("run", &run);
  m.def("close", &close_state);
}
