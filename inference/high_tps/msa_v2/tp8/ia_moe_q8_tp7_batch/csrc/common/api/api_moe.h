#pragma once
// Host entry points of the MoE part of the host API, shared by the module's binding units.
#include "moe_m3_abi.h"
#include <torch/extension.h>

// Registers plan_moe, plan_moe_nvfp4, moe_args and close_moe on the module (launch_moe is a
// kernel extension's, api_kernels.cpp).
void tp7b_register_moe(pybind11::module_ &m);
// The MoeArgsMx of an argument blob made by moe_args (its size checked). Called by the launch of
// the MoE-only test extension:
// tests/inference/high_tps/msa_v2/tp8/ia_moe_q8_tp7_batch/csrc/common/api/api_moe_test.cpp.
m3moe::MoeArgsMx tp7b_moe_args_of(const pybind11::bytes &blob);
