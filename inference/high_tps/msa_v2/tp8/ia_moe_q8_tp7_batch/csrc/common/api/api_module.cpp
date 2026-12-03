// Binding unit of the multi-request TP7 stack's plan extension: the slab, attention, index and MoE
// parts of the host API and the plan-time packers; no layer kernel (the kernel extensions launch
// the argument blobs it makes, api_kernel_module.cpp).
#include "api_common.h"
#include "api_moe.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  tp7b::register_layout_constants(m);
  tp7b_register_slab(m);
  tp7b_register_attn(m);
  tp7b_register_indexer(m);
  tp7b_register_moe(m);
}
