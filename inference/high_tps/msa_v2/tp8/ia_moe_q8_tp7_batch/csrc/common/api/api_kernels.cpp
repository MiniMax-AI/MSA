// Kernel instances of an extension: their request-count range (the segment.h its kernel roots
// resolve), their one-time initialization on a device (dynamic shared memory attributes,
// co-residency of the persistent grids) and their launches from the argument blobs that the plan
// extension's layer plans make. Every kernel extension of the module binds these entries alone:
// the whole-range one (the kernel roots csrc/moe, attn, idx) and one per request-count segment
// (its csrc/<kernel>_<segment>/ copies).
#include "api_common.h"
#include "kernel_entry.h"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <optional>
#include <string>
#include <torch/extension.h>

namespace py = pybind11;

namespace tp7b_kernels {
namespace {

py::tuple segment_range() {
  int segment = 0, b_min = 0, b_max = 0;
  tp7b_segment_range(&segment, &b_min, &b_max);
  return py::make_tuple(segment, b_min, b_max);
}

// The failure text of an init code (kernel_entry.h).
std::string init_failure(const char *kernel, int64_t device, int rc) {
  const char *reason =
      rc == -2   ? "the device, a kernel attribute or the occupancy query failed"
      : rc == -4 ? "the persistent grid (one CTA per SM) cannot be co-resident on the device"
                 : "unknown init code";
  return std::string("the ") + kernel +
         " kernel cannot be initialized on cuda:" + std::to_string(device) + " (rc " +
         std::to_string(rc) + "): " + reason;
}

// Every layer kernel instance of the extension on `device`; returns the failure ("" when ready).
// The one initialization path of the instances: a plan calls it once per extension and device
// before any launch. The caller's current device is unchanged.
std::string kernels_init(int64_t device) {
  const int moe = tp7b_moe_init(int(device));
  if (moe != 0)
    return init_failure("MoE", device, moe);
  const int attn = tp7b_attn_init(int(device));
  if (attn != 0)
    return init_failure("attention", device, attn);
  const int idx = tp7b_idx_init(int(device));
  if (idx != 0)
    return init_failure("index", device, idx);
  return "";
}

// One IA launch of the chain on ranks 1..7: ix_b / ir_b the main and tail blobs of the layer,
// flags the kIa* bits, chain_in whether the kernel is the programmatic dependent of its
// predecessor, prev_moe the predecessor MoE's blob (kIaChained: the NORM reads its all-gather
// packets).
void launch_ia(const py::bytes &ix_b, const py::bytes &ir_b, int64_t flags, bool chain_in,
               int64_t device, const py::object &prev_moe) {
  m3ia::MegaArgs ix = tp7b::blob_of<m3ia::MegaArgs>(ix_b, "launch_ia");
  m3ia::MegaArgs ir = tp7b::blob_of<m3ia::MegaArgs>(ir_b, "launch_ia");
  TORCH_CHECK(ix.rank == ir.rank && ix.rank != 0, "launch_ia runs on ranks 1..7 with one rank's "
                                                  "main and tail arguments");
  TORCH_CHECK(ix.panel == 0 && ir.panel == 1, "launch_ia takes the main, then the tail arguments");
  constexpr int64_t kFlags = m3ia::kIaHasRest | m3ia::kIaChained | m3ia::kIaEntryWait;
  TORCH_CHECK((flags & ~kFlags) == 0, "unknown IA flag bits ", flags & ~kFlags);
  TORCH_CHECK((flags & m3ia::kIaHasRest) != 0,
              "a multi-request IA launch runs its layer's attention (kIaHasRest)");
  const uint8_t *moe_ag = nullptr;
  if (!prev_moe.is_none()) {
    const auto pm = tp7b::blob_of<m3moe::MoeArgsMx>(prev_moe.cast<py::bytes>(), "launch_ia");
    TORCH_CHECK(pm.rank == ix.rank && chain_in,
                "a chained IA kernel decodes its predecessor MoE's all-gather packets");
    moe_ag = pm.peers[pm.rank];
  }
  TORCH_CHECK(!(flags & m3ia::kIaChained) || moe_ag != nullptr,
              "kIaChained needs the predecessor MoE's arguments");
  ix.moe_ag = ir.moe_ag = moe_ag;
  // The programmatic dependence on the predecessor MoE is the kIaChained form of the launch.
  TORCH_CHECK(chain_in == ((flags & m3ia::kIaChained) != 0),
              "launch_ia: chain_in and kIaChained must agree");
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(int(device)).stream();
  const int rc = tp7b_attn_launch(&ix, &ir, int(flags), stream);
  TORCH_CHECK(rc == 0, "attention launch failed: ", cudaGetErrorString(cudaError_t(rc)));
}

// One index launch from its argument blob (the plan extension's indexer_args).
void launch_indexer_args(const py::bytes &blob, int64_t device) {
  const auto l = tp7b::blob_of<m3idxb::IndexerBatchLaunch>(blob, "index arguments");
  TORCH_CHECK(l.proj_pages != nullptr && l.priv != nullptr,
              "launch_indexer_args: the argument blob has no PROJ pages or private arena");
  const int rc = tp7b_idx_launch(&l, at::cuda::getCurrentCUDAStream(int(device)).stream());
  TORCH_CHECK(rc == 0, "index launch failed: ", cudaGetErrorString(cudaError_t(rc)));
}

// One MoE launch from its argument blob (the plan extension's moe_args). aux: the capture rows of
// the call's last layer (chain_out = false), [rows, 7168] like output. The MoE instances of a
// request-count segment serve NVFP4 routed experts and the dense-FFN form (MXFP8 routed experts
// without a shared expert); a layer with MXFP8 routed experts and a shared expert is refused here
// before any launch, so a launch error is the launch's own.
void launch_moe(const py::bytes &m_b, bool chain_out, int64_t device,
                const std::optional<torch::Tensor> &aux) {
  m3moe::MoeArgsMx m = tp7b::blob_of<m3moe::MoeArgsMx>(m_b, "launch_moe");
  int segment = 0, b_min = 0, b_max = 0;
  tp7b_segment_range(&segment, &b_min, &b_max);
  const bool mxfp8_shared =
      m.nvfp4 == 0 && (m.sh_gu_pages != nullptr || m.sh_down_pages != nullptr);
  TORCH_CHECK(segment < 0 || !mxfp8_shared, "the MoE instances of request-count segment ", segment,
              " do not serve MXFP8 routed experts with a shared expert (the whole-range instances, "
              "plan(segmented=False), do)");
  if (aux) {
    TORCH_CHECK(!chain_out, "only the call's last MoE kernel writes capture rows");
    tp7b::check_rows(*aux, "aux", m3moe::kH, torch::kBFloat16, int(device), true);
    m.aux_out = static_cast<__nv_bfloat16 *>(aux->data_ptr());
  }
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(int(device)).stream();
  const int rc = tp7b_moe_launch(&m, chain_out ? 1 : 0, stream);
  TORCH_CHECK(rc == 0, "MoE launch failed: ", cudaGetErrorString(cudaError_t(rc)));
}

} // namespace
} // namespace tp7b_kernels

void tp7b_register_kernels(py::module_ &m) {
  using namespace tp7b_kernels;
  m.def("segment_range", &segment_range);
  m.def("kernels_init", &kernels_init, py::arg("device"));
  m.def("launch_ia", &launch_ia, py::arg("ix_b"), py::arg("ir_b"), py::arg("flags"),
        py::arg("chain_in"), py::arg("device"), py::arg("prev_moe") = py::none());
  m.def("launch_indexer_args", &launch_indexer_args, py::arg("blob"), py::arg("device"));
  m.def("launch_moe", &launch_moe, py::arg("m_b"), py::arg("chain_out"), py::arg("device"),
        py::arg("aux") = py::none());
}
