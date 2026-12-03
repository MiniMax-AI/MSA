// Step control and embedding gather kernel (see step_control.h). Overflowing or masked ring writes land in the trailing
// trash slot of the ring.
#include "step_control.h"

namespace step_control {
namespace {

__device__ __forceinline__ int clamp_int(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

// One CTA copies one embedding row with 16-B loads/stores; up to 4 chunks in flight per thread.
__device__ void gather_row(const GatherArgs& g, int row, int32_t* error_flag) {
  const int tok = g.tokens[row];
  const bool ok = tok >= 0 && tok < g.vocab;
  if (!ok && threadIdx.x == 0 && error_flag != nullptr) atomicOr(error_flag, kErrToken);
  const int4* src = ok ? reinterpret_cast<const int4*>(g.table + static_cast<size_t>(tok) * g.row_chunks * 16) : nullptr;
  int4* dst = reinterpret_cast<int4*>(g.x + static_cast<size_t>(row) * g.row_chunks * 16);
  const int4 zero = make_int4(0, 0, 0, 0);
  for (int base = threadIdx.x; base < g.row_chunks; base += 4 * blockDim.x) {
    int4 v[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int c = base + k * blockDim.x;
      v[k] = (ok && c < g.row_chunks) ? __ldg(src + c) : zero;
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int c = base + k * blockDim.x;
      if (c < g.row_chunks) dst[c] = v[k];
    }
  }
}

// One full warp (lanes 0..31) computes every control word; lanes 0..kQ-1 own one verify row each.
__device__ void control(const CtlArgs& c, int32_t* error_flag) {
  const int lane = threadIdx.x;
  const int a = *c.accept_len;
  const int past_out = *c.past_in + a;
  const int emit_mode = *c.emit_mode;
  const int teacher = *c.teacher_rows;
  const int count_tok = c.out_tokens[0];
  const int count_cnt = c.out_counts[0];
  const int stop_old = *c.stop_flag;
  const bool a_ok = a >= 1 && a <= kQ;

  // emission: n_emit tokens starting at row `start`; indices clamped into [0, kQ)
  const int n_emit = emit_mode == 2 ? a : (emit_mode == 1 ? 1 : 0);
  const int start = emit_mode == 1 ? a - 1 : 0;
  const int trash = c.ring_len - 1;
  int sel = 0;
  bool mask = false;
  if (lane < kQ) {
    c.pos_verify_out[lane] = static_cast<int64_t>(past_out + lane);
    c.glue_tokens[lane] = lane < teacher ? c.chunk_next_tokens[lane] : c.target_predict[lane];
    sel = c.target_predict[clamp_int(start + lane, 0, kQ - 1)];
    mask = lane < n_emit;
  }
  if (lane < c.chain) {
    c.past_draft[lane] = past_out + lane;
    c.pos_draft[lane] = static_cast<int64_t>(past_out + lane);
  }
  bool hit = false;
  if (mask) {
#pragma unroll
    for (int k = 0; k < kMaxEos; ++k) hit |= (sel == c.eos_ids[k]);
  }
  const bool any_hit = __any_sync(0xffffffffu, hit);
  __syncwarp();                                  // every lane holds its copy of the counts before any ring write
  if (lane < kQ) {
    const int dst = mask ? min(1 + count_tok + lane, trash) : trash;
    c.out_tokens[dst] = sel;
  }
  __syncwarp();
  if (lane == 0) {
    c.out_tokens[0] = count_tok + n_emit;
    c.out_counts[min(1 + count_cnt, c.counts_len - 1)] = n_emit;
    c.out_counts[0] = count_cnt + 1;
    *c.stop_flag = max(stop_old, any_hit ? 1 : 0);
    *c.past_out = past_out;
    *c.bonus = c.target_predict[clamp_int(a - 1, 0, kQ - 1)];
    if (!a_ok && error_flag != nullptr) atomicOr(error_flag, kErrAccept);
  }
}

__global__ void __launch_bounds__(kGatherThreads) step_ctl_kernel(const StepCtlArgs args) {
  if (static_cast<int>(blockIdx.x) < args.gather.rows) {
    gather_row(args.gather, static_cast<int>(blockIdx.x), args.error_flag);
    return;
  }
  if (args.ctl.enabled && threadIdx.x < kCtlThreads) control(args.ctl, args.error_flag);
}

}  // namespace

cudaError_t launch_step_ctl(const StepCtlArgs& args, cudaStream_t stream) {
  const int grid = args.gather.rows + (args.ctl.enabled ? 1 : 0);
  if (grid == 0) return cudaSuccess;
  const int block = args.gather.rows > 0 ? kGatherThreads : kCtlThreads;
  step_ctl_kernel<<<grid, block, 0, stream>>>(args);
  return cudaGetLastError();
}

}  // namespace step_control
