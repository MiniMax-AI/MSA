// Binding unit of the stack's test extension: every entry of the stack's plan extension, the
// launch entries of its whole-range kernel extension and the test entries (slab views; the MoE
// half's MoE-only context, predecessor stand-in, hooked launch, arena reads, poisoning and hog
// kernel).
#include "api_common.h"
#include "api_moe.h"

// The test entries (api_slab_test.cpp, api_moe_test.cpp).
void tp7b_register_slab_test(pybind11::module_ &m);
void tp7b_register_moe_test(pybind11::module_ &m);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  tp7b::register_layout_constants(m);
  tp7b_register_slab(m);
  tp7b_register_attn(m);
  tp7b_register_indexer(m);
  tp7b_register_moe(m);
  tp7b_register_kernels(m);
  tp7b_register_slab_test(m);
  tp7b_register_moe_test(m);
}
