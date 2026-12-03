#include "gemm_api.hpp"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>

#include "bf16_planner.hpp"

#include "sm100/common/bf16_gemm_config.hpp"
#include "sm100/common/config.hpp"
#include "sm100/device/bf16_gemm.hpp"
#include "sm100/device/mxfp8_gemm.hpp"
#include "sm100/device/nvfp4_expert_dgrad.hpp"
#include "sm100/device/nvfp4_grouped_gemm.hpp"

namespace minimax::training::ops::gemm {
namespace {

using sm100::MatrixView;

// The checks of the launch layer. The public Python interface validates every argument with
// user-facing messages before it reaches the extension; these keep a direct call from handing the
// kernel an operand it cannot take.
void check_matrix(torch::Tensor const &t, at::ScalarType dtype, char const *name) {
  TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(t.scalar_type() == dtype, name, " has dtype ", t.scalar_type(), ", expected ", dtype);
  TORCH_CHECK(t.dim() == 2 && t.stride(1) == 1, name, " must be 2-D with contiguous rows");
  TORCH_CHECK(t.size(0) >= 1 && t.size(1) >= 1, name, " must not be empty");
  TORCH_CHECK(t.size(0) <= INT32_MAX - 1024 && t.size(1) <= INT32_MAX - 1024, name,
              " is too large");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0, name,
              " must be 16-byte aligned");
  TORCH_CHECK(t.stride(0) >= t.size(1) && (t.stride(0) * t.element_size()) % 16 == 0, name,
              " rows must be 16-byte aligned and must not overlap");
}

void check_int_buffer(torch::Tensor const &t, int64_t numel, char const *name) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::kInt && t.is_contiguous() && t.numel() >= numel,
              name, " must be a contiguous CUDA int32 tensor of at least ", numel, " elements");
}

void check_bytes(torch::Tensor const &t, char const *name) {
  TORCH_CHECK(t.is_cuda() && t.element_size() == 1 && t.dim() == 2 && t.stride(1) == 1, name,
              " must be a 2-D one-byte CUDA tensor with contiguous rows");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0 && t.stride(0) % 16 == 0, name,
              " rows must be 16-byte aligned");
}

int64_t swizzled_scale_bytes(int64_t rows, int64_t cols) {
  return ((rows + 127) / 128) * 128 * ((cols + 3) / 4) * 4;
}

MatrixView view_of(torch::Tensor const &t) {
  return MatrixView{t.data_ptr(), t.size(0), t.size(1), t.stride(0)};
}

} // namespace

std::tuple<int64_t, int64_t, int64_t> bf16_gemm_init() {
  sm100::Bf16GemmLimits const limits = sm100::bf16_gemm_init();
  return {limits.n_sms, limits.max_clusters, limits.l2_bytes};
}

void bf16_gemm(int64_t kind, torch::Tensor a, torch::Tensor b, torch::Tensor c,
               torch::Tensor sm_table, torch::Tensor meta, torch::Tensor ws,
               std::optional<torch::Tensor> scratch, int64_t sms_die1, int64_t clusters) {
  TORCH_CHECK(kind == sm100::kDgrad || kind == sm100::kWgrad,
              "kind must be 0 (dgrad) or 1 (wgrad)");
  bool const wgrad = kind == sm100::kWgrad;
  check_matrix(a, at::kBFloat16, "a");
  check_matrix(b, at::kBFloat16, "b");
  check_matrix(c, wgrad ? at::kFloat : at::kBFloat16, "c");
  int64_t const M = wgrad ? a.size(1) : a.size(0);
  int64_t const K = wgrad ? a.size(0) : a.size(1);
  int64_t const N = b.size(1);
  TORCH_CHECK(b.size(0) == K && c.size(0) == M && c.size(1) == N && N % 8 == 0,
              "operand extents do not match");
  check_int_buffer(sm_table, sm100::kSmTableInts, "sm_table");
  check_int_buffer(meta, sm100::kMetaInts, "meta");
  check_int_buffer(ws, sm100::kWorkspaceInts, "ws");
  if (scratch.has_value())
    check_int_buffer(*scratch, sm100::kScratchFlagInts, "scratch");
  TORCH_CHECK(clusters >= 1 && clusters <= sm100::kMaxClcClusters, "clusters out of range");
  for (torch::Tensor const *t : {&b, &c, &sm_table, &meta, &ws}) {
    TORCH_CHECK(t->device() == a.device(), "all tensors must be on ", a.device());
  }
  c10::cuda::CUDAGuard const device_guard(a.device());
  sm100::Bf16GemmArgs args{};
  args.kind = static_cast<int>(kind);
  args.a = view_of(a);
  args.b = view_of(b);
  args.c = view_of(c);
  args.sm_table = sm_table.data_ptr<int32_t>();
  args.meta = meta.data_ptr<int32_t>();
  args.inline_meta = nullptr;
  args.inline_count = 0;
  args.ws = ws.data_ptr<int32_t>();
  args.scratch = scratch.has_value() ? scratch->data_ptr<int32_t>() : nullptr;
  args.sms_die1 = static_cast<int>(sms_die1);
  args.clusters = static_cast<int>(clusters);
  sm100::launch_bf16_gemm(args, at::cuda::getCurrentCUDAStream().stream());
}

namespace {

AnchorPlacement anchor_of(torch::Tensor const &t, std::vector<int64_t> const &placement,
                          size_t slot) {
  AnchorPlacement p;
  p.address = reinterpret_cast<int64_t>(t.data_ptr());
  p.rows = t.size(0);
  p.row_bytes = t.stride(0) * t.element_size();
  if (placement.size() >= 4 * (slot + 1) && placement[4 * slot] != 0) {
    p.placed = true;
    p.base = placement[4 * slot + 1];
    p.stripe_bytes = placement[4 * slot + 2];
    p.start_domain = placement[4 * slot + 3];
  }
  return p;
}

PlannerLimits limits_of(int64_t n_sms, int64_t sms_die1, int64_t max_clusters, int64_t l2_bytes) {
  PlannerLimits l;
  l.n_sms = static_cast<int>(n_sms);
  l.sms_die1 = static_cast<int>(sms_die1);
  l.max_clusters = static_cast<int>(max_clusters);
  l.l2_bytes = l2_bytes;
  return l;
}

// Validates and plans one BF16 call; fills `args` except the stream-dependent fields.
Bf16Plan plan_call(int64_t kind, torch::Tensor const &a, torch::Tensor const &b,
                   torch::Tensor const &c, std::vector<int64_t> const &placement,
                   PlannerLimits const &limits, int64_t wgrad_ownership, bool deterministic) {
  bool const wgrad = kind == sm100::kWgrad;
  check_matrix(a, at::kBFloat16, "a");
  check_matrix(b, at::kBFloat16, "b");
  check_matrix(c, wgrad ? at::kFloat : at::kBFloat16, "c");
  int64_t const M = wgrad ? a.size(1) : a.size(0);
  int64_t const K = wgrad ? a.size(0) : a.size(1);
  int64_t const N = b.size(1);
  TORCH_CHECK(b.size(0) == K && c.size(0) == M && c.size(1) == N && N % 8 == 0,
              "operand extents do not match");
  // anchors: dgrad {dY, out}; wgrad {dY, x}; wgrad output anchor: main_grad
  std::vector<AnchorPlacement> anchors;
  anchors.push_back(anchor_of(a, placement, 0));
  anchors.push_back(wgrad ? anchor_of(b, placement, 1) : anchor_of(c, placement, 1));
  AnchorPlacement const c_anchor = wgrad ? anchor_of(c, placement, 2) : AnchorPlacement{};
  try {
    return plan_bf16(static_cast<int>(kind), M, N, K, std::move(anchors), c_anchor, limits,
                     static_cast<int>(wgrad_ownership), deterministic);
  } catch (std::invalid_argument const &e) {
    throw pybind11::value_error(e.what());
  }
}

} // namespace

std::tuple<torch::Tensor, int64_t, int64_t, int64_t, int64_t>
bf16_plan(int64_t kind, int64_t M, int64_t N, int64_t K, std::vector<std::vector<int64_t>> anchors,
          std::vector<int64_t> c_anchor, int64_t n_sms, int64_t sms_die1, int64_t max_clusters,
          int64_t l2_bytes, int64_t wgrad_ownership, bool deterministic) {
  auto to_anchor = [](std::vector<int64_t> const &v) {
    TORCH_CHECK(v.size() == 7, "anchor = (placed, address, rows, row_bytes, base, stripe, start)");
    AnchorPlacement p;
    p.placed = v[0] != 0;
    p.address = v[1];
    p.rows = v[2];
    p.row_bytes = v[3];
    p.base = v[4];
    p.stripe_bytes = v[5];
    p.start_domain = v[6];
    return p;
  };
  std::vector<AnchorPlacement> list;
  for (auto const &v : anchors)
    list.push_back(to_anchor(v));
  AnchorPlacement const c = c_anchor.empty() ? AnchorPlacement{} : to_anchor(c_anchor);
  Bf16Plan plan;
  try {
    plan = plan_bf16(static_cast<int>(kind), M, N, K, std::move(list), c,
                     limits_of(n_sms, sms_die1, max_clusters, l2_bytes),
                     static_cast<int>(wgrad_ownership), deterministic);
  } catch (std::invalid_argument const &e) {
    throw pybind11::value_error(e.what());
  }
  torch::Tensor meta = torch::from_blob(plan.meta.data(), {int64_t(plan.meta.size())},
                                        torch::TensorOptions().dtype(torch::kInt32))
                           .clone();
  return {meta, plan.meta_used, plan.kernel_items, plan.scratch_ints, plan.owner_mode};
}

std::tuple<int64_t, int64_t, int64_t>
bf16_gemm_planned(int64_t kind, torch::Tensor a, torch::Tensor b, torch::Tensor c,
                  torch::Tensor sm_table, torch::Tensor ws, std::optional<torch::Tensor> scratch,
                  int64_t n_sms, int64_t sms_die1, int64_t max_clusters, int64_t l2_bytes,
                  std::vector<int64_t> placement, int64_t wgrad_ownership, bool zero_c,
                  bool deterministic) {
  TORCH_CHECK(kind == sm100::kDgrad || kind == sm100::kWgrad,
              "kind must be 0 (dgrad) or 1 (wgrad)");
  PlannerLimits const limits = limits_of(n_sms, sms_die1, max_clusters, l2_bytes);
  Bf16Plan const plan = plan_call(kind, a, b, c, placement, limits, wgrad_ownership, deterministic);
  // status 0: the plan needs a K-split scratch buffer that was not given; 2: the plan does not fit
  // the launch parameters (the caller plans on the host and uploads it); nothing is launched.
  if (plan.scratch_ints > 0 && (!scratch.has_value() || scratch->numel() < plan.scratch_ints))
    return {0, plan.scratch_ints, plan.owner_mode};
  if (plan.meta_used > sm100::bf16_inline_meta_capacity())
    return {2, plan.meta_used, plan.owner_mode};
  check_int_buffer(sm_table, sm100::kSmTableInts, "sm_table");
  check_int_buffer(ws, sm100::kWorkspaceInts, "ws");
  if (plan.scratch_ints > 0) {
    check_int_buffer(*scratch, plan.scratch_ints, "scratch");
    TORCH_CHECK(scratch->device() == a.device(), "all tensors must be on ", a.device());
  }
  for (torch::Tensor const *t : {&b, &c, &sm_table, &ws})
    TORCH_CHECK(t->device() == a.device(), "all tensors must be on ", a.device());
  c10::cuda::CUDAGuard const device_guard(a.device());
  if (zero_c)
    c.zero_();
  sm100::Bf16GemmArgs args{};
  args.kind = static_cast<int>(kind);
  args.a = view_of(a);
  args.b = view_of(b);
  args.c = view_of(c);
  args.sm_table = sm_table.data_ptr<int32_t>();
  args.meta = nullptr;
  args.inline_meta = plan.meta.data();
  args.inline_count = plan.meta_used;
  args.ws = ws.data_ptr<int32_t>();
  args.scratch = plan.scratch_ints > 0 ? scratch->data_ptr<int32_t>() : nullptr;
  args.sms_die1 = static_cast<int>(sms_die1);
  args.clusters = static_cast<int>(
      std::min<int64_t>(sm100::kMaxClcClusters, int64_t(plan.kernel_items) + max_clusters));
  sm100::launch_bf16_gemm(args, at::cuda::getCurrentCUDAStream().stream());
  return {1, plan.kernel_items, plan.owner_mode};
}

std::vector<int64_t>
bf16_wgrad_many(std::vector<torch::Tensor> inputs, std::vector<torch::Tensor> grad_outputs,
                std::vector<torch::Tensor> main_grads, std::vector<int64_t> placements,
                std::vector<int64_t> streams, std::vector<torch::Tensor> workspaces,
                torch::Tensor sm_table, int64_t n_sms, int64_t sms_die1, int64_t max_clusters,
                int64_t l2_bytes, int64_t wgrad_ownership, bool accumulate,
                std::vector<std::optional<torch::Tensor>> scratches, bool deterministic) {
  size_t const n = inputs.size();
  TORCH_CHECK(grad_outputs.size() == n && main_grads.size() == n && streams.size() == n &&
                  workspaces.size() == n && placements.size() == 12 * n &&
                  (scratches.empty() || scratches.size() == n),
              "one grad_output, main_grad, stream, workspace and 12 placement entries per input");
  check_int_buffer(sm_table, sm100::kSmTableInts, "sm_table");
  PlannerLimits const limits = limits_of(n_sms, sms_die1, max_clusters, l2_bytes);
  std::vector<int64_t> status(n, 0);
  if (n == 0)
    return status;
  c10::cuda::CUDAGuard const device_guard(main_grads[0].device());
  // Plan and validate every call before the first launch, so that a rejected call launches nothing
  // and leaves every main_grad untouched.
  std::vector<Bf16Plan> plans(n);
  bool need_scratch = false;
  for (size_t e = 0; e < n; ++e) {
    torch::Tensor const &x = inputs[e], &dy = grad_outputs[e], &mg = main_grads[e];
    torch::Tensor const &ws_e = workspaces[e];
    check_matrix(mg, at::kFloat, "main_grad");
    check_int_buffer(ws_e, sm100::kWorkspaceInts, "ws");
    if (!scratches.empty() && scratches[e].has_value()) {
      check_int_buffer(*scratches[e], 32, "scratch");
      TORCH_CHECK(scratches[e]->device() == mg.device(), "all tensors must be on ", mg.device());
    }
    for (torch::Tensor const *t :
         std::initializer_list<torch::Tensor const *>{&x, &dy, &sm_table, &ws_e})
      TORCH_CHECK(t->device() == mg.device(), "all tensors must be on ", mg.device());
    if (x.dim() == 2 && x.size(0) == 0) {
      TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.stride(1) == 1 &&
                      dy.is_cuda() && dy.scalar_type() == at::kBFloat16 && dy.dim() == 2 &&
                      dy.stride(1) == 1 && dy.size(0) == 0 && mg.size(0) == dy.size(1) &&
                      mg.size(1) == x.size(1) && x.size(1) >= 8 && x.size(1) % 8 == 0 &&
                      dy.size(1) >= 1,
                  "empty wgrad operand extents or dtypes do not match");
      continue; // no tokens: nothing to add (status 0)
    }
    check_matrix(x, at::kBFloat16, "input");
    check_matrix(dy, at::kBFloat16, "grad_output");
    std::vector<int64_t> const placement(placements.begin() + 12 * e,
                                         placements.begin() + 12 * (e + 1));
    // wgrad: a = dY, b = x, c = main_grad
    plans[e] =
        plan_call(sm100::kWgrad, dy, x, mg, placement, limits, wgrad_ownership, deterministic);
    if (plans[e].meta_used <= sm100::bf16_inline_meta_capacity() && plans[e].scratch_ints > 0 &&
        (scratches.empty() || !scratches[e].has_value() ||
         scratches[e]->numel() < plans[e].scratch_ints)) {
      need_scratch = true;
    }
  }
  if (need_scratch) {
    for (size_t e = 0; e < n; ++e) {
      if (!plans[e].meta.empty() && plans[e].meta_used <= sm100::bf16_inline_meta_capacity() &&
          plans[e].scratch_ints > 0 &&
          (scratches.empty() || !scratches[e].has_value() ||
           scratches[e]->numel() < plans[e].scratch_ints)) {
        status[e] = -plans[e].scratch_ints;
      }
    }
    return status;
  }
  for (size_t e = 0; e < n; ++e) {
    torch::Tensor const &x = inputs[e], &dy = grad_outputs[e];
    torch::Tensor &mg = main_grads[e];
    Bf16Plan const &plan = plans[e];
    c10::cuda::CUDAStream const stream_e = at::cuda::getStreamFromExternal(
        reinterpret_cast<cudaStream_t>(streams[e]), mg.device().index());
    if (plan.meta.empty()) {
      if (!accumulate) {
        c10::cuda::CUDAStreamGuard const stream_guard(stream_e);
        mg.zero_();
      }
      continue; // skipped (no tokens)
    }
    if (plan.meta_used > sm100::bf16_inline_meta_capacity()) {
      status[e] = 2; // the caller launches this one with a device plan
      continue;
    }
    if (!accumulate) {
      c10::cuda::CUDAStreamGuard const stream_guard(stream_e);
      mg.zero_();
    }
    sm100::Bf16GemmArgs args{};
    args.kind = sm100::kWgrad;
    args.a = view_of(dy);
    args.b = view_of(x);
    args.c = view_of(mg);
    args.sm_table = sm_table.data_ptr<int32_t>();
    args.meta = nullptr;
    args.inline_meta = plan.meta.data();
    args.inline_count = plan.meta_used;
    args.ws = workspaces[e].data_ptr<int32_t>();
    args.scratch = plan.scratch_ints > 0 ? scratches[e]->data_ptr<int32_t>() : nullptr;
    args.sms_die1 = static_cast<int>(sms_die1);
    args.clusters = static_cast<int>(
        std::min<int64_t>(sm100::kMaxClcClusters, int64_t(plan.kernel_items) + max_clusters));
    sm100::launch_bf16_gemm(args, stream_e.stream());
    status[e] = 1;
  }
  return status;
}

std::tuple<int64_t, int64_t> mxfp8_gemm_init() {
  sm100::Mxfp8GemmLimits const limits = sm100::mxfp8_gemm_init();
  return {limits.n_sms, limits.max_clusters};
}

void mxfp8_gemm(torch::Tensor x, torch::Tensor x_scale, torch::Tensor x_swizzled, torch::Tensor w,
                torch::Tensor w_scale, torch::Tensor w_swizzled, torch::Tensor out,
                torch::Tensor sm_table, torch::Tensor meta, torch::Tensor ws, int64_t sms_die1,
                int64_t clusters) {
  check_bytes(x, "x");
  check_bytes(w, "w");
  check_matrix(out, at::kBFloat16, "out");
  int64_t const T = x.size(0), K = x.size(1), N = w.size(0);
  TORCH_CHECK(T >= 1 && K % 128 == 0 && K >= 128 && w.size(1) == K && N % 8 == 0,
              "MXFP8 extents do not match");
  TORCH_CHECK(out.size(0) == T && out.size(1) == N, "out must have shape [T, N]");
  int64_t const cols = K / 32;
  for (auto const &[scale, rows, name] :
       {std::tuple{&x_scale, T, "x_scale"}, std::tuple{&w_scale, N, "w_scale"}}) {
    TORCH_CHECK(scale->is_cuda() && scale->element_size() == 1 && scale->dim() == 2 &&
                    scale->stride(1) == 1 && scale->size(0) >= rows && scale->size(1) >= cols,
                name,
                " must be a one-byte CUDA tensor of at least [rows, K / 32] with contiguous rows");
  }
  for (auto const &[buffer, rows, name] :
       {std::tuple{&x_swizzled, T, "x_swizzled"}, std::tuple{&w_swizzled, N, "w_swizzled"}}) {
    TORCH_CHECK(buffer->is_cuda() && buffer->scalar_type() == at::kByte &&
                    buffer->is_contiguous() &&
                    buffer->numel() >= swizzled_scale_bytes(rows, cols) &&
                    reinterpret_cast<uintptr_t>(buffer->data_ptr()) % 16 == 0,
                name, " is too small or misaligned");
  }
  check_int_buffer(sm_table, sm100::kSmTableInts, "sm_table");
  check_int_buffer(meta, sm100::kMetaInts, "meta");
  check_int_buffer(ws, sm100::kWorkspaceInts, "ws");
  TORCH_CHECK(clusters >= 1 && clusters <= sm100::kMaxClcClusters, "clusters out of range");
  for (torch::Tensor const *t :
       {&x_scale, &x_swizzled, &w, &w_scale, &w_swizzled, &out, &sm_table, &meta, &ws}) {
    TORCH_CHECK(t->device() == x.device(), "all tensors must be on ", x.device());
  }
  c10::cuda::CUDAGuard const device_guard(x.device());
  sm100::Mxfp8GemmArgs args{};
  args.a = sm100::Mxfp8Operand{
      x.data_ptr(), T, x.stride(0), x_scale.data_ptr(), x_scale.stride(0), x_swizzled.data_ptr()};
  args.b = sm100::Mxfp8Operand{
      w.data_ptr(), N, w.stride(0), w_scale.data_ptr(), w_scale.stride(0), w_swizzled.data_ptr()};
  args.out = out.data_ptr();
  args.out_ld = out.stride(0);
  args.k = K;
  args.sm_table = sm_table.data_ptr<int32_t>();
  args.meta = meta.data_ptr<int32_t>();
  args.ws = ws.data_ptr<int32_t>();
  args.sms_die1 = static_cast<int>(sms_die1);
  args.clusters = static_cast<int>(clusters);
  sm100::launch_mxfp8_gemm(args, at::cuda::getCurrentCUDAStream().stream());
}

std::tuple<int64_t, int64_t> nvfp4_grouped_gemm_init() {
  sm100::Nvfp4GroupedLimits const limits = sm100::nvfp4_grouped_gemm_init();
  return {limits.n_sms, limits.max_clusters};
}

void nvfp4_grouped_gemm(std::vector<torch::Tensor> x_data, std::vector<torch::Tensor> x_scale,
                        std::vector<torch::Tensor> x_amax, std::vector<torch::Tensor> w_data,
                        std::vector<torch::Tensor> w_scale, std::vector<torch::Tensor> w_amax,
                        std::vector<int64_t> row_offsets, std::vector<int64_t> m_base,
                        torch::Tensor out, torch::Tensor scale_workspace,
                        std::vector<int64_t> scale_offsets, torch::Tensor flags,
                        torch::Tensor sm_table, torch::Tensor meta, torch::Tensor m_owner,
                        torch::Tensor ws, bool wide, int64_t sms_die1, int64_t clusters,
                        bool programmatic) {
  int64_t const count = static_cast<int64_t>(w_data.size());
  TORCH_CHECK(count >= 1 && count <= sm100::kGroupMax, "between 1 and ", sm100::kGroupMax,
              " experts per launch");
  for (auto const *list : {&x_data, &x_scale, &x_amax, &w_scale, &w_amax}) {
    TORCH_CHECK(static_cast<int64_t>(list->size()) == count,
                "one tensor per expert in every operand list");
  }
  TORCH_CHECK(static_cast<int64_t>(row_offsets.size()) == count &&
                  static_cast<int64_t>(m_base.size()) == count &&
                  static_cast<int64_t>(scale_offsets.size()) == 2 * count,
              "row_offsets / m_base need one entry per expert, scale_offsets two");
  check_matrix(out, at::kBFloat16, "out");
  int64_t const N = out.size(1);
  int64_t const K = w_data[0].size(1) * 2;
  TORCH_CHECK(K >= 256 && K % 256 == 0 && N % 8 == 0, "NVFP4 grouped GEMM extents do not match");
  TORCH_CHECK(scale_workspace.is_cuda() && scale_workspace.scalar_type() == at::kByte &&
                  scale_workspace.is_contiguous(),
              "scale_workspace must be a contiguous uint8 CUDA tensor");
  TORCH_CHECK(flags.is_cuda() && flags.scalar_type() == at::kLong && flags.is_contiguous(),
              "flags must be a contiguous int64 CUDA tensor");
  check_int_buffer(sm_table, sm100::kSmTableInts, "sm_table");
  check_int_buffer(meta, sm100::kMetaInts, "meta");
  check_int_buffer(m_owner, 1, "m_owner");
  check_int_buffer(ws, sm100::kWorkspaceInts, "ws");
  TORCH_CHECK(clusters >= 1 && clusters <= sm100::kMaxClcClusters, "clusters out of range");
  uint8_t *workspace = static_cast<uint8_t *>(scale_workspace.data_ptr());
  int64_t const workspace_bytes = scale_workspace.numel();
  int64_t const cols = K / 16;
  int64_t row_blocks = 0;
  sm100::Nvfp4GroupedArgs args{};
  args.count = static_cast<int>(count);
  for (int64_t e = 0; e < count; ++e) {
    torch::Tensor const &wd = w_data[e];
    check_bytes(wd, "w_data");
    TORCH_CHECK(wd.size(0) == N && wd.size(1) * 2 == K, "w_data[", e,
                "] must have shape [N, K / 2]");
    int64_t const rows = x_data[e].size(0);
    TORCH_CHECK(rows >= 0 && row_offsets[e] >= 0 && row_offsets[e] + rows <= out.size(0), "expert ",
                e, " rows exceed out");
    sm100::Nvfp4Expert &x = args.experts[e];
    x.m_base = static_cast<int32_t>(m_base[e]);
    x.out_ld = out.stride(0);
    x.out =
        static_cast<char *>(out.data_ptr()) + row_offsets[e] * out.stride(0) * out.element_size();
    for (int w = 0; w < 2; ++w) {
      int64_t const op_rows = w == 0 ? N : rows;
      bool const wide_weight = wide && w == 0;
      int64_t const need = sm100::nvfp4_swizzled_scale_bytes(op_rows, K, wide_weight);
      int64_t const offset = scale_offsets[2 * e + w];
      TORCH_CHECK(offset >= 0 && offset % 16 == 0 && offset + need <= workspace_bytes,
                  "scale_workspace segment out of range");
      if (rows > 0)
        row_blocks += sm100::nvfp4_scale_row_blocks(op_rows, wide_weight);
    }
    x.b = sm100::Nvfp4Operand{wd.data_ptr(),
                              N,
                              wd.stride(0),
                              w_scale[e].data_ptr(),
                              w_scale[e].stride(0),
                              w_amax[e].data_ptr<float>(),
                              workspace + scale_offsets[2 * e]};
    x.a = sm100::Nvfp4Operand{nullptr,
                              rows,
                              0,
                              nullptr,
                              0,
                              x_amax[e].data_ptr<float>(),
                              workspace + scale_offsets[2 * e + 1]};
    TORCH_CHECK(w_amax[e].is_cuda() && w_amax[e].scalar_type() == at::kFloat &&
                    x_amax[e].is_cuda() && x_amax[e].scalar_type() == at::kFloat,
                "amax tensors must be fp32 CUDA tensors");
    if (rows > 0) {
      torch::Tensor const &xd = x_data[e];
      check_bytes(xd, "x_data");
      TORCH_CHECK(xd.size(1) * 2 == K, "x_data[", e, "] must have K / 2 bytes per row");
      x.a.data = xd.data_ptr();
      x.a.ld = xd.stride(0);
      x.a.scale = x_scale[e].data_ptr();
      x.a.scale_ld = x_scale[e].stride(0);
      for (torch::Tensor const *scale : {&x_scale[e], &w_scale[e]}) {
        TORCH_CHECK(scale->is_cuda() && scale->element_size() == 1 && scale->dim() == 2 &&
                        scale->stride(1) == 1 && scale->size(1) >= cols &&
                        scale->stride(0) % 16 == 0 &&
                        reinterpret_cast<uintptr_t>(scale->data_ptr()) % 16 == 0,
                    "NVFP4 scales must be one-byte CUDA tensors of at least K / 16 columns with "
                    "16-byte aligned rows");
      }
      TORCH_CHECK(x_scale[e].size(0) >= rows && w_scale[e].size(0) >= N,
                  "NVFP4 scales have too few rows");
    }
  }
  TORCH_CHECK(flags.numel() >= std::max<int64_t>(row_blocks, 1),
              "flags must hold one entry per scale row block");
  c10::cuda::CUDAGuard const device_guard(out.device());
  args.n = N;
  args.k = K;
  args.wide = wide;
  args.sm_table = sm_table.data_ptr<int32_t>();
  args.meta = meta.data_ptr<int32_t>();
  args.m_owner = m_owner.data_ptr<int32_t>();
  args.ws = ws.data_ptr<int32_t>();
  args.flags = reinterpret_cast<uint64_t *>(flags.data_ptr<int64_t>());
  args.sms_die1 = static_cast<int>(sms_die1);
  args.clusters = static_cast<int>(clusters);
  args.programmatic = programmatic;
  sm100::launch_nvfp4_grouped_gemm(args, at::cuda::getCurrentCUDAStream().stream());
}

std::tuple<int64_t, int64_t, int64_t> nvfp4_expert_dgrad_init() {
  sm100::Nvfp4ExpertDgradLimits const limits = sm100::nvfp4_expert_dgrad_init();
  return {limits.n_sms, limits.max_clusters, limits.l2_bytes};
}

bool nvfp4_expert_dgrad(std::vector<torch::Tensor> packed, std::vector<torch::Tensor> scales,
                        std::vector<torch::Tensor> amax, std::vector<int64_t> e4m3_max,
                        std::vector<torch::Tensor> grad_output, std::vector<int64_t> output_offsets,
                        torch::Tensor grad_input, std::vector<int64_t> input_offsets,
                        std::vector<int64_t> rows, torch::Tensor workspace, torch::Tensor sm_table,
                        std::optional<torch::Tensor> m_owner, torch::Tensor ws,
                        std::optional<torch::Tensor> slot_die, int64_t max_clusters, int64_t n_sms,
                        int64_t l2_bytes, std::optional<torch::Tensor> meta,
                        std::optional<torch::Tensor> scratch, int64_t sms_die1, int64_t clusters) {
  int64_t const count = static_cast<int64_t>(packed.size());
  TORCH_CHECK(count >= 1 && count <= sm100::kGroupMax, "between 1 and ", sm100::kGroupMax,
              " experts per launch");
  for (size_t n : {scales.size(), amax.size(), e4m3_max.size(), grad_output.size(),
                   output_offsets.size(), input_offsets.size(), rows.size()}) {
    TORCH_CHECK(static_cast<int64_t>(n) == count, "one entry per expert in every list");
  }
  check_matrix(grad_input, at::kBFloat16, "grad_input");
  int64_t const n_out = packed[0].size(0), k_in = grad_input.size(1);
  TORCH_CHECK(n_out >= 8 && n_out % 8 == 0 && k_in >= 16 && k_in % 16 == 0 &&
                  n_out <= INT32_MAX - 1024 && k_in <= INT32_MAX - 1024 &&
                  n_out * (k_in / 8) <= int64_t(INT32_MAX) - 2048,
              "NVFP4 expert dgrad extents out of range");
  TORCH_CHECK(workspace.is_cuda() && workspace.scalar_type() == at::kBFloat16 &&
                  workspace.is_contiguous() && workspace.numel() >= count * n_out * k_in &&
                  reinterpret_cast<uintptr_t>(workspace.data_ptr()) % 16 == 0,
              "workspace must be a contiguous, 16-byte aligned BF16 CUDA tensor of experts x N_out "
              "x K_in elements");
  check_int_buffer(sm_table, sm100::kSmTableInts, "sm_table");
  check_int_buffer(ws, sm100::kWorkspaceInts, "ws");
  sm100::Nvfp4ExpertDgradArgs args{};
  args.count = static_cast<int>(count);
  int64_t m_tiles = 0;
  for (int64_t e = 0; e < count; ++e) {
    torch::Tensor const &p = packed[e];
    TORCH_CHECK(p.is_cuda() && p.element_size() == 1 && p.dim() == 2 && p.stride(1) == 1 &&
                    p.size(0) == n_out && p.size(1) * 2 == k_in,
                "packed[", e,
                "] must be a one-byte CUDA tensor [N_out, K_in / 2] with contiguous rows");
    torch::Tensor const &s = scales[e];
    TORCH_CHECK(s.is_cuda() && s.element_size() == 1 && s.dim() == 2 && s.stride(1) == 1 &&
                    s.size(0) >= n_out && s.size(1) >= k_in / 16,
                "scales[", e,
                "] must be a one-byte CUDA tensor [>= N_out, >= K_in / 16] with contiguous rows");
    torch::Tensor const &a = amax[e];
    TORCH_CHECK(a.is_cuda() && a.scalar_type() == at::kFloat && a.is_contiguous() &&
                    (a.numel() == 1 || a.numel() == n_out),
                "amax[", e, "] must be a contiguous fp32 CUDA tensor of 1 or N_out values");
    TORCH_CHECK(e4m3_max[e] == 448 || e4m3_max[e] == 256, "e4m3_max must be 448 or 256");
    args.weights[e] = sm100::Nvfp4WeightView{p.data_ptr(),
                                             p.stride(0),
                                             s.data_ptr(),
                                             s.stride(0),
                                             a.data_ptr<float>(),
                                             a.numel() == n_out,
                                             static_cast<int>(e4m3_max[e])};
    torch::Tensor const &dy = grad_output[e];
    check_matrix(dy, at::kBFloat16, "grad_output");
    TORCH_CHECK(dy.size(1) == n_out && rows[e] >= 1 && output_offsets[e] >= 0 &&
                    output_offsets[e] + rows[e] <= dy.size(0) && input_offsets[e] >= 0 &&
                    input_offsets[e] + rows[e] <= grad_input.size(0),
                "expert ", e, " rows exceed grad_output or grad_input");
    args.dy[e] = sm100::MatrixView{static_cast<char const *>(dy.data_ptr()) +
                                       output_offsets[e] * dy.stride(0) * 2,
                                   rows[e], n_out, dy.stride(0)};
    args.out[e] = sm100::MatrixView{static_cast<char *>(grad_input.data_ptr()) +
                                        input_offsets[e] * grad_input.stride(0) * 2,
                                    rows[e], k_in, grad_input.stride(0)};
    m_tiles += (rows[e] + 255) / 256;
  }
  TORCH_CHECK(m_tiles <= sm100::kMetaInts - sm100::kMetaLists,
              "too many M tiles in one launch group");
  if (m_owner.has_value())
    check_int_buffer(*m_owner, m_tiles, "m_owner");
  c10::cuda::CUDAGuard const device_guard(grad_input.device());
  args.n_out = n_out;
  args.k_in = k_in;
  args.wq = reinterpret_cast<__nv_bfloat16 *>(workspace.data_ptr());
  args.sm_table = sm_table.data_ptr<int32_t>();
  args.ws = ws.data_ptr<int32_t>();
  args.m_owner = m_owner.has_value() ? m_owner->data_ptr<int32_t>() : nullptr;
  args.sms_die1 = static_cast<int>(sms_die1);
  if (slot_die.has_value()) {
    TORCH_CHECK(!slot_die->is_cuda() && slot_die->scalar_type() == at::kChar &&
                    slot_die->is_contiguous() && slot_die->numel() == 2 * count * (n_out / 64) &&
                    n_out % 64 == 0 && k_in % 1024 == 0 &&
                    slot_die->numel() <= sm100::kSlotTableMax,
                "slot_die must be a contiguous host int8 tensor of one die per weight slot");
    args.slot_die = slot_die->data_ptr<int8_t>();
    args.max_clusters = static_cast<int>(max_clusters);
    args.n_sms = static_cast<int>(n_sms);
    args.l2_bytes = static_cast<int>(l2_bytes);
  } else {
    TORCH_CHECK(meta.has_value(), "the M-split launch needs its plan");
    check_int_buffer(*meta, sm100::kMetaInts, "meta");
    args.meta = meta->data_ptr<int32_t>();
    if (scratch.has_value())
      check_int_buffer(*scratch, sm100::kScratchFlagInts, "scratch");
    args.scratch = scratch.has_value() ? scratch->data_ptr<int32_t>() : nullptr;
    TORCH_CHECK(clusters >= 1 && clusters <= sm100::kMaxClcClusters, "clusters out of range");
    args.clusters = static_cast<int>(clusters);
  }
  return sm100::launch_nvfp4_expert_dgrad(args, at::cuda::getCurrentCUDAStream().stream());
}

} // namespace minimax::training::ops::gemm
