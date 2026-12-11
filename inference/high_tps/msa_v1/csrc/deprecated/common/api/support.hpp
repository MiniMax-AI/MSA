#pragma once

#include <tvm/ffi/container/tensor.h>

#include "deprecated/common/api/types.hpp"

namespace mega_atten::m3_decode {
void initialize();
void ensure_initialized();
tvm::ffi::Tensor torch_to_tvm(at::Tensor tensor);
tvm::ffi::Tensor tensor_or_null(at::Tensor const &tensor);
void validate_hidden_state(at::Tensor const &tensor, at::Device const &device, char const *name,
                           int64_t tokens = 8);

} // namespace mega_atten::m3_decode
