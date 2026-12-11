// pybind11 bindings of the live host runtime: the decode plan (PlanInfo) and the TP4 NVLS
// workspace. common/backend.py loads this module as _msa_v1_common_cpp.

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/extension.h>

#include "common/api/plan.hpp"
#include "common/runtime/tp4_nvls_workspace.hpp"

namespace py = pybind11;
using namespace mega_atten::m3_decode;

static PlanInfo py_m3_decode_plan(at::Tensor qo_segment_lens, at::Tensor kv_segment_lens,
                                  int64_t topk, std::optional<int> device) {
  return m3_decode_plan(qo_segment_lens, kv_segment_lens, topk, device);
}

PYBIND11_MODULE(_msa_v1_common_cpp, m) {
  m.doc() = "SM100/SM103 M3 decode host runtime: decode plan and TP4 NVLS workspace";

  py::class_<PlanInfo>(m, "PlanInfo", py::module_local())
      .def_property_readonly("kv_segment_lens",
                             [](PlanInfo const &plan) { return plan.kv_segment_lens; })
      .def_property_readonly("output_projection_barrier",
                             [](PlanInfo const &plan) { return plan.output_projection_barrier; })
      .def_property_readonly("kv_block_num", [](PlanInfo const &plan) { return plan.kv_block_num; })
      .def_property_readonly("kv_lens_cpu", [](PlanInfo const &plan) { return plan.kv_lens_cpu; })
      .def_property_readonly("is_valid", &PlanInfo::is_valid);

  py::class_<Tp4NvlsWorkspace, std::shared_ptr<Tp4NvlsWorkspace>>(m, "Tp4NvlsWorkspace",
                                                                  py::module_local())
      .def(py::init<int, size_t, int, bool>(), py::arg("device"), py::arg("requested_size"),
           py::arg("world_size"), py::arg("create_multicast"))
      .def("export_multicast_fd", &Tp4NvlsWorkspace::export_multicast_fd)
      .def("import_multicast_fd", &Tp4NvlsWorkspace::import_multicast_fd)
      .def("export_unicast_fd", &Tp4NvlsWorkspace::export_unicast_fd)
      .def("import_peer_unicast_fd", &Tp4NvlsWorkspace::import_peer_unicast_fd,
           py::arg("peer_rank"), py::arg("fd"))
      .def("peer_ptr", &Tp4NvlsWorkspace::peer_ptr, py::arg("rank"))
      .def("peer_bytes", &Tp4NvlsWorkspace::peer_bytes, py::arg("rank"))
      .def("unicast_bytes", &Tp4NvlsWorkspace::unicast_bytes)
      .def("add_device", &Tp4NvlsWorkspace::add_device)
      .def("map_and_bind", &Tp4NvlsWorkspace::map_and_bind)
      .def("zero", &Tp4NvlsWorkspace::zero)
      .def("close", &Tp4NvlsWorkspace::close)
      .def_property_readonly("device", &Tp4NvlsWorkspace::device)
      .def_property_readonly("world_size", &Tp4NvlsWorkspace::world_size)
      .def_property_readonly("size", &Tp4NvlsWorkspace::size)
      .def_property_readonly("unicast_ptr", &Tp4NvlsWorkspace::unicast_ptr)
      .def_property_readonly("multicast_ptr", &Tp4NvlsWorkspace::multicast_ptr)
      .def_property_readonly("next_hidden", &Tp4NvlsWorkspace::next_hidden)
      .def_property_readonly("ready", &Tp4NvlsWorkspace::ready);

  m.def("_m3_decode_plan", &py_m3_decode_plan, py::arg("qo_segment_lens"),
        py::arg("kv_segment_lens"), py::arg("topk") = 16, py::arg("device") = py::none());
}
