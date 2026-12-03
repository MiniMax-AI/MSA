// Binding unit of the multi-request TP7 stack's kernel extensions (the whole-range one and one per
// request-count segment): the layout constants, the kernel instances' range and initialization,
// and their launches.
#include "api_common.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  tp7b::register_layout_constants(m);
  tp7b_register_kernels(m);
}
