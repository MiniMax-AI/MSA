// Binding unit of the MoE-only test extension: the MoE half's entries and its test entries.
#include "api_moe.h"

void tp7b_register_moe_test(pybind11::module_ &m);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  tp7b_register_moe(m);
  tp7b_register_moe_test(m);
}
