// PyBind module of the locality-domain extension of ops.common.
#include "locality_api.hpp"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("domain_count", &ops_common::domain_count);
  module.def("address_domain", &ops_common::address_domain);
  module.def("has_sm_resource_split", &ops_common::has_sm_resource_split);
  module.def("probe_sm_domains", &ops_common::probe_sm_domains,
             pybind11::call_guard<pybind11::gil_scoped_release>());
  module.def("create_striped_owner", &ops_common::create_striped_owner);
  module.def("begin_striped_routing", &ops_common::begin_striped_routing);
  module.def("end_striped_routing", &ops_common::end_striped_routing);
  module.def("empty_pool_cache", &ops_common::empty_pool_cache,
             pybind11::call_guard<pybind11::gil_scoped_release>());
  module.def("close_striped_owner", &ops_common::close_striped_owner);
  module.def("striped_owner_stats", &ops_common::striped_owner_stats);
  module.def("striped_segment", &ops_common::striped_segment);
}
