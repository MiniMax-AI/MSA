// MoE part of the multi-request TP7 stack's host API: the per-layer plan of the MoE kernel (weight
// pages, the layer's MoE arenas on the eight ranks and this rank's IA arena) and its argument blob
// (a kernel extension launches it, api_kernels.cpp). The functions are registered on the module by
// tp7b_register_moe (the module's binding unit calls it); the slab that holds the arenas belongs to
// the module's slab API, which hands the arena addresses of a layer's slot to the plan.
#include "api_moe.h"
#include "api_common.h"
#include "kernel_entry.h"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>
#include <cstring>
#include <cuda_runtime.h>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <torch/extension.h>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace tp7b_moe {
namespace {

constexpr const char *kStateCapsule = "tp7_batch_moe_layer_state";

using tp7b::check_cuda;
using tp7b::check_tensor;
using tp7b::keep;
using tp7b::tensor_of;
using tp7b::u8;

struct RankState {
  int rank = 0, device = 0, experts = 0;
  bool nvfp4 = false, shared = false; // the routed experts' page form; a shared expert is planned
  uint8_t *peers[m3moe::kWorld] = {};
  const uint8_t *ia_arena = nullptr;
};

RankState *state_of(const py::dict &state) {
  return tp7b::state_of<RankState>(state, "MoE layer state");
}

// moe_arenas: the layer's MoE arena on each of the eight ranks, as mapped in this process
// (moe_arenas[rank] is this rank's own); ia_arena: this rank's IA arena of the layer's slot, whose
// attention all-gather records and X-ready lines the MoE kernel reads.
std::unique_ptr<RankState> begin(const std::vector<int64_t> &moe_arenas, int64_t ia_arena,
                                 int64_t rank, int64_t world_size, int64_t device_index) {
  TORCH_CHECK(world_size == m3moe::kWorld, "the MoE layer runs on the full 8-rank group");
  TORCH_CHECK(rank >= 0 && rank < world_size, "rank out of range");
  TORCH_CHECK(int64_t(moe_arenas.size()) == world_size, "one MoE arena address per rank");
  for (const int64_t a : moe_arenas)
    TORCH_CHECK(a != 0 && a % 4096 == 0, "MoE arena addresses must be page-aligned and non-null");
  TORCH_CHECK(ia_arena != 0 && ia_arena % 4096 == 0, "the IA arena address must be page-aligned");
  check_cuda(cudaSetDevice(int(device_index)), "cudaSetDevice");
  auto rs = std::make_unique<RankState>();
  rs->rank = int(rank);
  rs->device = int(device_index);
  for (int r = 0; r < m3moe::kWorld; ++r)
    rs->peers[r] = reinterpret_cast<uint8_t *>(moe_arenas[size_t(r)]);
  rs->ia_arena = reinterpret_cast<const uint8_t *>(ia_arena);
  return rs;
}

py::dict finish(std::unique_ptr<RankState> rs, py::dict state, py::dict t) {
  state["handle"] = py::capsule(rs.release(), kStateCapsule);
  state["tensors"] = t;
  state["closed"] = false;
  return state;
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

// MXFP8 routed experts: gate_up [E, 1280, 7168] for E routed experts, 4 <= E <= 384; with E < 384
// the layer is the dense-FFN form (router zero, bias 1 on experts 0 .. E - 1 and 0 elsewhere),
// whose top-4 selection never leaves the E slots. The shared expert's four tensors are all given or
// all None; None is a layer without a shared expert (the served model's dense-FFN layers, whose
// shared expert is zero): the kernel then runs no shared units and adds +0 in their place. A layer
// without a shared expert must be the dense-FFN form: the segment instances run such a layer with
// their dense-FFN kernel, which serves exactly that form.
py::dict plan(const std::vector<int64_t> &moe_arenas, int64_t ia_arena, int64_t rank,
              int64_t world_size, int64_t device_index, const torch::Tensor &norm_weight,
              const torch::Tensor &router, const torch::Tensor &bias, const torch::Tensor &gate_up,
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
  auto rs = begin(moe_arenas, ia_arena, rank, world_size, device_index);
  const int device = rs->device;
  TORCH_CHECK(gate_up.dim() == 3, "gate_up must be [experts, 1280, 7168]");
  const int64_t E = gate_up.size(0);
  TORCH_CHECK(E >= m3moe::kTopExperts && E <= m3moe::kExperts,
              "gate_up must hold 4 .. 384 experts");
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
  TORCH_CHECK(
      shared || E < m3moe::kExperts,
      "an MXFP8 layer without a shared expert is the dense-FFN form (fewer than 384 experts)");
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
  rs->shared = shared;
  py::dict state, t;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(device).stream();
  {
    // Slot E of the routed page buffers holds the shared expert's pages (packer mode 1 / 0).
    const int64_t slots = E + (shared ? 1 : 0);
    auto router_pages = u8(int64_t(m3moe_router_pages_bytes()), device);
    auto gu_pages = u8(slots * int64_t(m3moe::kGuExpertBytes), device);
    auto down_pages = u8(slots * int64_t(m3moe::kDownExpertBytes), device);
    auto router_bf16 = router.to(torch::kBFloat16);
    int rc = m3moe_pack_router(router_bf16.data_ptr(), router_pages.data_ptr(), stream);
    if (!rc)
      rc = m3moe_pack_gu(gate_up.data_ptr(), gate_up_scales.data_ptr(), int(E), 0, 0,
                         gu_pages.data_ptr(), stream);
    if (!rc && shared)
      rc = m3moe_pack_gu(sh_gate_up->data_ptr(), sh_gate_up_scales->data_ptr(), 1, int(E), 1,
                         gu_pages.data_ptr(), stream);
    if (!rc)
      rc = m3moe_pack_down(down.data_ptr(), down_scales.data_ptr(), int(E), 0, 0,
                           down_pages.data_ptr(), stream);
    if (!rc && shared)
      rc = m3moe_pack_down(sh_down->data_ptr(), sh_down_scales->data_ptr(), 1, int(E), 1,
                           down_pages.data_ptr(), stream);
    if (rc)
      throw std::runtime_error("MoE page packing failed rc=" + std::to_string(rc));
    t["router_pages"] = router_pages;
    t["gu_pages"] = gu_pages;
    t["down_pages"] = down_pages;
    t["norm_weight"] = keep(norm_weight);
    t["bias"] = keep(bias);
  }
  check_cuda(cudaStreamSynchronize(stream), "weight preparation");
  return finish(std::move(rs), state, t);
}

// Sparse layer with NVFP4 routed experts (checkpoint-native codes and E4M3 block scales of 16, the
// per-expert gate_up / down global scales) and the MXFP8 shared expert.
py::dict plan_nvfp4(const std::vector<int64_t> &moe_arenas, int64_t ia_arena, int64_t rank,
                    int64_t world_size, int64_t device_index, const torch::Tensor &norm_weight,
                    const torch::Tensor &router, const torch::Tensor &bias,
                    const torch::Tensor &gate_up_fp4, const torch::Tensor &gate_up_fp4_scales,
                    const torch::Tensor &down_fp4, const torch::Tensor &down_fp4_scales,
                    const torch::Tensor &gate_up_global, const torch::Tensor &down_global,
                    const torch::Tensor &down_input_global, const torch::Tensor &sh_gate_up,
                    const torch::Tensor &sh_gate_up_scales, const torch::Tensor &sh_down,
                    const torch::Tensor &sh_down_scales) {
  auto rs = begin(moe_arenas, ia_arena, rank, world_size, device_index);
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
  rs->nvfp4 = rs->shared = true;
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
    // The NVFP4 Down packer writes each expert's items in this rank's spread order, so down_pages
    // belongs to this rank alone; the launch carries the same rank as MoeArgsMx.rank.
    if (!rc)
      rc = m3moe_pack_down4(down_fp4.data_ptr(), down_fp4_scales.data_ptr(), rs->rank,
                            down_pages.data_ptr(), stream);
    if (!rc)
      rc = m3moe_pack_shared(sh_gate_up.data_ptr(), sh_gate_up_scales.data_ptr(),
                             sh_down.data_ptr(), sh_down_scales.data_ptr(), sh_gu_pages.data_ptr(),
                             sh_down_pages.data_ptr(), stream);
    if (rc)
      throw std::runtime_error("MoE page packing failed rc=" + std::to_string(rc));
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
  return finish(std::move(rs), state, t);
}

m3moe::MoeArgsMx build_args(const py::dict &state, const torch::Tensor &requests,
                            const torch::Tensor &attn_out, const torch::Tensor &residual,
                            const torch::Tensor &hidden_states, const torch::Tensor &residual_out,
                            const torch::Tensor &output, const torch::Tensor &route_ids) {
  auto *rs = state_of(state);
  const int device = rs->device;
  tp7b::check_requests(requests, device);
  // Row tensors [rows, ...]: the kernel touches rows 0 .. N - 1 with N from the request table,
  // which the host keeps at or below rows.
  const int64_t rows =
      tp7b::check_rows(attn_out, "attn_out", m3moe::kH, torch::kBFloat16, device, true);
  for (const auto &[tensor, name] :
       {std::pair{&residual, "residual"}, std::pair{&hidden_states, "hidden_states"},
        std::pair{&residual_out, "residual_out"}, std::pair{&output, "output"}})
    check_tensor(*tensor, name, torch::kBFloat16, {rows, m3moe::kH}, device, true);
  check_tensor(route_ids, "route_ids", torch::kInt32, {rows, m3moe::kTopExperts}, device);
  py::dict t = state["tensors"].cast<py::dict>();
  m3moe::MoeArgsMx m{};
  m.rank = rs->rank;
  m.requests = static_cast<const m3batch::RequestTableTp7 *>(requests.data_ptr());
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
  m.ia_arena = rs->ia_arena;
  m.aux_out = nullptr;
  if (rs->nvfp4) {
    m.sh_gu_pages = static_cast<const uint8_t *>(tensor_of(t, "sh_gu_pages").data_ptr());
    m.sh_down_pages = static_cast<const uint8_t *>(tensor_of(t, "sh_down_pages").data_ptr());
    m.g1 = static_cast<const float *>(tensor_of(t, "g1").data_ptr());
    m.alpha2 = static_cast<const float *>(tensor_of(t, "alpha2").data_ptr());
    m.down_input_global = static_cast<const float *>(tensor_of(t, "down_input_global").data_ptr());
    m.nvfp4 = 1;
  } else {
    m.sh_gu_pages = rs->shared ? m.gu_pages + size_t(rs->experts) * m3moe::kGuExpertBytes : nullptr;
    m.sh_down_pages =
        rs->shared ? m.down_pages + size_t(rs->experts) * m3moe::kDownExpertBytes : nullptr;
    m.g1 = m.alpha2 = m.down_input_global = nullptr;
    m.nvfp4 = 0;
  }
  m.trace = nullptr;
  m.delay_ns = 0;
  m.reserved = 0;
  return m;
}

// The state's tensors are released; the handle is never dereferenced again (state_of checks the
// dict's closed flag first).
void close_state(const py::dict &state) {
  if (state["closed"].cast<bool>())
    return;
  state["closed"] = true;
  delete static_cast<RankState *>(state["handle"].cast<py::capsule>().get_pointer());
  state["tensors"] = py::dict();
}

py::bytes moe_args(const py::dict &state, const torch::Tensor &requests,
                   const torch::Tensor &attn_out, const torch::Tensor &attn_residual,
                   const torch::Tensor &hidden_states, const torch::Tensor &residual_out,
                   const torch::Tensor &output, const torch::Tensor &route_ids) {
  const m3moe::MoeArgsMx m = build_args(state, requests, attn_out, attn_residual, hidden_states,
                                        residual_out, output, route_ids);
  return py::bytes(reinterpret_cast<const char *>(&m), sizeof(m));
}

} // namespace
} // namespace tp7b_moe

m3moe::MoeArgsMx tp7b_moe_args_of(const py::bytes &b) {
  return tp7b::blob_of<m3moe::MoeArgsMx>(b, "MoE arguments");
}

void tp7b_register_moe(py::module_ &m) {
  using namespace tp7b_moe;
  m.def("plan_moe", &plan, py::arg("moe_arenas"), py::arg("ia_arena"), py::arg("rank"),
        py::arg("world_size"), py::arg("device_index"), py::arg("norm_weight"), py::arg("router"),
        py::arg("bias"), py::arg("gate_up"), py::arg("gate_up_scales"), py::arg("down"),
        py::arg("down_scales"), py::arg("sh_gate_up") = py::none(),
        py::arg("sh_gate_up_scales") = py::none(), py::arg("sh_down") = py::none(),
        py::arg("sh_down_scales") = py::none());
  m.def("plan_moe_nvfp4", &plan_nvfp4);
  m.def("moe_args", &moe_args);
  m.def("close_moe", &close_state);
}
