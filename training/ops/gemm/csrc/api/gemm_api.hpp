#pragma once

#include <torch/extension.h>

#include <optional>
#include <tuple>
#include <vector>

namespace minimax::training::ops::gemm {

// Limits of the current device for the BF16 kernel: (SM count, resident clusters, L2 bytes).
std::tuple<int64_t, int64_t, int64_t> bf16_gemm_init();

// One BF16 dgrad (kind 0: c = a @ b) or wgrad (kind 1: c += a^T @ b) launch with a host-built plan.
void bf16_gemm(int64_t kind, torch::Tensor a, torch::Tensor b, torch::Tensor c,
               torch::Tensor sm_table, torch::Tensor meta, torch::Tensor ws,
               std::optional<torch::Tensor> scratch, int64_t sms_die1, int64_t clusters);

// The C++ BF16 planner (for tests): anchors are (placed, address, rows, row_bytes, base,
// stripe_bytes, start_domain); returns (meta int32[4096] CPU tensor, entries used, kernel items,
// K-split scratch ints, wgrad ownership used).
std::tuple<torch::Tensor, int64_t, int64_t, int64_t, int64_t>
bf16_plan(int64_t kind, int64_t M, int64_t N, int64_t K, std::vector<std::vector<int64_t>> anchors,
          std::vector<int64_t> c_anchor, int64_t n_sms, int64_t sms_die1, int64_t max_clusters,
          int64_t l2_bytes, int64_t wgrad_ownership, bool deterministic = false);

// Plans one BF16 dgrad / wgrad in C++ and launches it on the current stream with the plan as a
// launch parameter (no device plan, no copy). placement: 3 x (placed, base, stripe_bytes,
// start_domain) for a (dY), b (wgrad: x) or c (dgrad: out), and c (wgrad: main_grad). Returns
// (status, value, ownership): status 1 launched (value = kernel items); 0 the plan needs a K-split
// scratch buffer of `value` ints that was not given; 2 the plan does not fit the launch parameters
// (value = entries); nothing is launched for 0 and 2.
std::tuple<int64_t, int64_t, int64_t>
bf16_gemm_planned(int64_t kind, torch::Tensor a, torch::Tensor b, torch::Tensor c,
                  torch::Tensor sm_table, torch::Tensor ws, std::optional<torch::Tensor> scratch,
                  int64_t n_sms, int64_t sms_die1, int64_t max_clusters, int64_t l2_bytes,
                  std::vector<int64_t> placement, int64_t wgrad_ownership, bool zero_c = false,
                  bool deterministic = false);

// main_grads[e] (+)= grad_outputs[e]^T @ inputs[e] for every e, each planned in C++ and launched on
// streams[e] (a cudaStream_t) with workspace workspaces[e]; placements: 12 entries per call (see
// bf16_gemm_planned). Returns one status per call: 1 launched, 0 empty (no rows), 2 the plan does
// not fit the launch parameters (not launched), < 0 the batch needs a scratch buffer of -status[e]
// ints for call e (nothing launched in the batch).
std::vector<int64_t>
bf16_wgrad_many(std::vector<torch::Tensor> inputs, std::vector<torch::Tensor> grad_outputs,
                std::vector<torch::Tensor> main_grads, std::vector<int64_t> placements,
                std::vector<int64_t> streams, std::vector<torch::Tensor> workspaces,
                torch::Tensor sm_table, int64_t n_sms, int64_t sms_die1, int64_t max_clusters,
                int64_t l2_bytes, int64_t wgrad_ownership, bool accumulate = true,
                std::vector<std::optional<torch::Tensor>> scratches = {},
                bool deterministic = false);

// Limits of the current device for the MXFP8 kernel: (SM count, resident clusters).
std::tuple<int64_t, int64_t> mxfp8_gemm_init();

// out = x @ w^T for MXFP8 operands (E4M3 data, compact E8M0 scales), with a host-built plan. The
// scales are swizzled into x_swizzled / w_swizzled first.
void mxfp8_gemm(torch::Tensor x, torch::Tensor x_scale, torch::Tensor x_swizzled, torch::Tensor w,
                torch::Tensor w_scale, torch::Tensor w_swizzled, torch::Tensor out,
                torch::Tensor sm_table, torch::Tensor meta, torch::Tensor ws, int64_t sms_die1,
                int64_t clusters);

// Limits of the current device for the NVFP4 grouped kernel: (SM count, resident clusters).
std::tuple<int64_t, int64_t> nvfp4_grouped_gemm_init();

// Rows [row_offsets[e], + rows of x_data[e]) of out = alpha_e * x_e @ w_e^T for every expert e,
// NVFP4 operands with compact E4M3 scales converted inside the launch into scale_workspace at
// scale_offsets[2e] (weight) and scale_offsets[2e + 1] (activation).
void nvfp4_grouped_gemm(std::vector<torch::Tensor> x_data, std::vector<torch::Tensor> x_scale,
                        std::vector<torch::Tensor> x_amax, std::vector<torch::Tensor> w_data,
                        std::vector<torch::Tensor> w_scale, std::vector<torch::Tensor> w_amax,
                        std::vector<int64_t> row_offsets, std::vector<int64_t> m_base,
                        torch::Tensor out, torch::Tensor scale_workspace,
                        std::vector<int64_t> scale_offsets, torch::Tensor flags,
                        torch::Tensor sm_table, torch::Tensor meta, torch::Tensor m_owner,
                        torch::Tensor ws, bool wide, int64_t sms_die1, int64_t clusters,
                        bool programmatic);

// Limits of the current device for the grouped BF16 kernel variants: (SM count, resident clusters,
// L2 bytes).
std::tuple<int64_t, int64_t, int64_t> nvfp4_expert_dgrad_init();

// grad_input rows [input_offsets[e], + rows[e]) = grad_output[e] rows [output_offsets[e], +
// rows[e]) @ dequant(W_e) for the experts of one launch group (row-wise NVFP4 weights: packed,
// scales, amax, e4m3_max). The dequantized weights go to `workspace`. With slot_die (host int8, die
// of every weight slot of the workspace) the die-split launch runs and returns false when its plan
// exceeds the kernel's item limit (nothing launched); without it the M-split launch with the host
// plan (meta, scratch, clusters).
bool nvfp4_expert_dgrad(std::vector<torch::Tensor> packed, std::vector<torch::Tensor> scales,
                        std::vector<torch::Tensor> amax, std::vector<int64_t> e4m3_max,
                        std::vector<torch::Tensor> grad_output, std::vector<int64_t> output_offsets,
                        torch::Tensor grad_input, std::vector<int64_t> input_offsets,
                        std::vector<int64_t> rows, torch::Tensor workspace, torch::Tensor sm_table,
                        std::optional<torch::Tensor> m_owner, torch::Tensor ws,
                        std::optional<torch::Tensor> slot_die, int64_t max_clusters, int64_t n_sms,
                        int64_t l2_bytes, std::optional<torch::Tensor> meta,
                        std::optional<torch::Tensor> scratch, int64_t sms_die1, int64_t clusters);

} // namespace minimax::training::ops::gemm
