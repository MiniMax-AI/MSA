#include <torch/extension.h>

#include "gemm_api.hpp"

namespace py = pybind11;

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  using namespace minimax::training::ops::gemm;
  module.def(
      "bf16_gemm_init", &bf16_gemm_init,
      "Prepare the BF16 kernel variants on the current device; returns (SMs, clusters, L2 bytes)");
  module.def("bf16_gemm", &bf16_gemm, py::arg("kind"), py::arg("a"), py::arg("b"), py::arg("c"),
             py::arg("sm_table"), py::arg("meta"), py::arg("ws"), py::arg("scratch"),
             py::arg("sms_die1"), py::arg("clusters"),
             "Launch one BF16 dgrad or wgrad with a host-built plan");
  module.def("bf16_plan", &bf16_plan, py::arg("kind"), py::arg("M"), py::arg("N"), py::arg("K"),
             py::arg("anchors"), py::arg("c_anchor"), py::arg("n_sms"), py::arg("sms_die1"),
             py::arg("max_clusters"), py::arg("l2_bytes"), py::arg("wgrad_ownership"),
             py::arg("deterministic") = false,
             "The C++ BF16 planner (tests): (meta, entries used, kernel items, scratch ints, "
             "ownership)");
  module.def("bf16_gemm_planned", &bf16_gemm_planned, py::arg("kind"), py::arg("a"), py::arg("b"),
             py::arg("c"), py::arg("sm_table"), py::arg("ws"), py::arg("scratch"), py::arg("n_sms"),
             py::arg("sms_die1"), py::arg("max_clusters"), py::arg("l2_bytes"),
             py::arg("placement"), py::arg("wgrad_ownership"), py::arg("zero_c") = false,
             py::arg("deterministic") = false,
             "Plan one BF16 dgrad / wgrad in C++ and launch it with the plan as a launch "
             "parameter; returns (status, value, ownership)");
  module.def("bf16_wgrad_many", &bf16_wgrad_many, py::arg("inputs"), py::arg("grad_outputs"),
             py::arg("main_grads"), py::arg("placements"), py::arg("streams"),
             py::arg("workspaces"), py::arg("sm_table"), py::arg("n_sms"), py::arg("sms_die1"),
             py::arg("max_clusters"), py::arg("l2_bytes"), py::arg("wgrad_ownership"),
             py::arg("accumulate") = true,
             py::arg("scratches") = std::vector<std::optional<torch::Tensor>>{},
             py::arg("deterministic") = false,
             "Plan and launch several BF16 wgrads (one stream and workspace each); returns one "
             "status per call");
  module.def("mxfp8_gemm_init", &mxfp8_gemm_init,
             "Prepare the MXFP8 kernel on the current device; returns (SMs, clusters)");
  module.def("mxfp8_gemm", &mxfp8_gemm, py::arg("x"), py::arg("x_scale"), py::arg("x_swizzled"),
             py::arg("w"), py::arg("w_scale"), py::arg("w_swizzled"), py::arg("out"),
             py::arg("sm_table"), py::arg("meta"), py::arg("ws"), py::arg("sms_die1"),
             py::arg("clusters"),
             "Launch the scale swizzle and one MXFP8 forward GEMM with a host-built plan");
  module.def(
      "nvfp4_grouped_gemm_init", &nvfp4_grouped_gemm_init,
      "Prepare the NVFP4 grouped kernel variants on the current device; returns (SMs, clusters)");
  module.def(
      "nvfp4_grouped_gemm", &nvfp4_grouped_gemm, py::arg("x_data"), py::arg("x_scale"),
      py::arg("x_amax"), py::arg("w_data"), py::arg("w_scale"), py::arg("w_amax"),
      py::arg("row_offsets"), py::arg("m_base"), py::arg("out"), py::arg("scale_workspace"),
      py::arg("scale_offsets"), py::arg("flags"), py::arg("sm_table"), py::arg("meta"),
      py::arg("m_owner"), py::arg("ws"), py::arg("wide"), py::arg("sms_die1"), py::arg("clusters"),
      py::arg("programmatic"),
      "Launch one NVFP4 grouped forward GEMM (in-launch scale swizzle) with a host-built plan");
  module.def("nvfp4_expert_dgrad_init", &nvfp4_expert_dgrad_init,
             "Prepare the grouped BF16 kernel variants on the current device; returns (SMs, "
             "clusters, L2 bytes)");
  module.def("nvfp4_expert_dgrad", &nvfp4_expert_dgrad, py::arg("packed"), py::arg("scales"),
             py::arg("amax"), py::arg("e4m3_max"), py::arg("grad_output"),
             py::arg("output_offsets"), py::arg("grad_input"), py::arg("input_offsets"),
             py::arg("rows"), py::arg("workspace"), py::arg("sm_table"), py::arg("m_owner"),
             py::arg("ws"), py::arg("slot_die"), py::arg("max_clusters"), py::arg("n_sms"),
             py::arg("l2_bytes"), py::arg("meta"), py::arg("scratch"), py::arg("sms_die1"),
             py::arg("clusters"),
             "Launch the dequantization and the grouped dgrad of one group of NVFP4 experts");
}
