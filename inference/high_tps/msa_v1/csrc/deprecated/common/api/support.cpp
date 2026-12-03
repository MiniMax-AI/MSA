// m3_decode_api.cpp - C++ implementation of the M3 decode kernel API.
//
// Kernel calls go through tvm_ffi; tensor management uses ATen (libtorch).

#include "deprecated/common/api/support.hpp"

#include <ATen/DLConvertor.h>
#include <ATen/cuda/CUDAContext.h>
#include <Python.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/function.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <mutex>
#include <optional>
#include <utility>

#include "common/kernel/include/tp4_nvls_layout.hpp"
#include "deprecated/common/runtime/m3_decode_variant_manager.hpp"

namespace mega_atten::m3_decode {
static std::once_flag g_init_flag;

void initialize() {
  std::call_once(g_init_flag, []() {
    if (!Py_IsInitialized()) {
      Py_Initialize();
    }
    PyGILState_STATE gstate = PyGILState_Ensure();
    PyObject *modules = PySys_GetObject("modules");
    if (!modules ||
        !PyDict_GetItemString(modules, "inference.high_tps.msa_v1.deprecated.common.backend")) {
      PyRun_SimpleString("import inference.high_tps.msa_v1.deprecated.common.backend");
    }
    PyGILState_Release(gstate);
  });
}

void ensure_initialized() { initialize(); }

static void fix_size_one_strides(DLManagedTensor *dl) {
  if (!dl || !dl->dl_tensor.strides)
    return;
  for (int i = 0; i < dl->dl_tensor.ndim; ++i) {
    if (dl->dl_tensor.shape[i] == 1) {
      int64_t compact = 1;
      for (int j = i + 1; j < dl->dl_tensor.ndim; ++j)
        compact *= dl->dl_tensor.shape[j];
      dl->dl_tensor.strides[i] = compact;
    }
  }
}

tvm::ffi::Tensor torch_to_tvm(at::Tensor t) {
  bool native_fp8 = (t.scalar_type() == at::kFloat8_e4m3fn);
  if (native_fp8)
    t = t.view(at::kByte);
  auto *dl = at::toDLPack(t);
  fix_size_one_strides(dl);
  auto tvm_t = tvm::ffi::Tensor::FromDLPack(dl);
  if (native_fp8) {
    const_cast<DLTensor *>(tvm_t.GetDLTensorPtr())->dtype = {10, 8, 1};
  }
  return tvm_t;
}

tvm::ffi::Tensor tensor_or_null(const at::Tensor &t) {
  if (!t.defined())
    return tvm::ffi::Tensor(nullptr);
  return torch_to_tvm(t);
}

void validate_hidden_state(at::Tensor const &tensor, at::Device const &device, char const *name,
                           int64_t tokens) {
  TORCH_CHECK(tensor.defined() && tensor.device() == device &&
                  tensor.scalar_type() == at::kBFloat16 && tensor.dim() == 2 &&
                  tensor.size(0) == tokens && tensor.size(1) == 6144 && tensor.is_contiguous(),
              name, " must be contiguous BF16 [", tokens, ", 6144] on the target device");
}

// ============================================================================
// Full megakernel wrapper
// ============================================================================

} // namespace mega_atten::m3_decode
