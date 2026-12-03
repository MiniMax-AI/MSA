// Step control and embedding gather of the TP16 decode step. Integer bookkeeping only.
//
// One kernel with two CTA roles selected by blockIdx:
//   CTAs [0, gather.rows)      gather role : x[row] = table[tokens[row]]  (16-B coalesced copies)
//   CTA  gather.rows (if ctl)  control role: one warp computes every control word of the step.
// The step launches it twice: the gather before the first layer (the step's input rows) and the control after the
// verify head (the next step's position, input token and the emitted tokens), each launch with one role enabled.
#pragma once
#include <cstdint>
#include <cuda_runtime.h>

namespace step_control {

constexpr int kQ = 8;              // verify rows; target_predict / glue / pos_verify width
constexpr int kMaxChain = 8;       // past_draft / pos_draft entries the control warp can write
constexpr int kMaxEos = 8;         // stop-token slots (-1 = unused slot; compared like every other slot)
constexpr int kGatherThreads = 256;
constexpr int kCtlThreads = 32;

// Sticky error bits OR-ed into the host-owned device flag (read by the host between bursts).
constexpr int kErrToken = 1;       // gather: tokens[row] outside [0, vocab) -> the row is zero-filled
constexpr int kErrAccept = 2;      // control: accept_len outside [1, kQ] -> gather indices clamped

struct GatherArgs {
  const int32_t* tokens;           // [rows]
  const uint8_t* table;            // [vocab][row_chunks * 16] (BF16 rows of the replicated embedding)
  uint8_t* x;                      // [rows][row_chunks * 16]
  int rows;                        // 0 = role disabled
  int row_chunks;                  // 16-B chunks per row (H * 2 / 16 = 896 at H = 7168)
  int vocab;                       // bound: valid ids are [0, vocab)
};

struct CtlArgs {
  const int32_t* target_predict;   // [kQ]
  const int32_t* accept_len;       // [1]  a in [1, kQ]
  const int32_t* past_in;          // [1]  past_verify[parity]
  const int32_t* chunk_next_tokens;// [kQ] prompt shifted by one (prefill rows)
  const int32_t* eos_ids;          // [kMaxEos]
  const int32_t* emit_mode;        // [1]  0 none / 1 target_predict[a-1] / 2 target_predict[0..a-1]
  const int32_t* teacher_rows;     // [1]  glue rows < teacher_rows take chunk_next_tokens
  int32_t* past_out;               // [1]  past_verify[1 - parity] = past_in + a
  int32_t* past_draft;             // [chain]  past_out + i
  int64_t* pos_verify_out;         // [kQ]     past_out + j
  int64_t* pos_draft;              // [chain]  past_out + i
  int32_t* bonus;                  // [1]  draft_tokens[1 - parity][0] = target_predict[a - 1]
  int32_t* glue_tokens;            // [kQ]
  int32_t* out_tokens;             // [ring_len]   [0] = count, [ring_len - 1] = trash slot
  int32_t* out_counts;             // [counts_len] [0] = steps, [counts_len - 1] = trash slot
  int32_t* stop_flag;              // [1]  max(stop_flag, any emitted id in eos_ids)
  int chain;                       // draft-position words (<= kMaxChain)
  int ring_len;
  int counts_len;
  int enabled;                     // 0 = role disabled
};

struct StepCtlArgs {
  GatherArgs gather;
  CtlArgs ctl;
  int32_t* error_flag;             // [1] sticky kErr* bits; nullptr = no reporting
};

// grid = gather.rows + (ctl.enabled ? 1 : 0); block = kGatherThreads if gather.rows > 0 else kCtlThreads.
// Returns the launch status; nothing is launched when both roles are disabled.
cudaError_t launch_step_ctl(const StepCtlArgs& args, cudaStream_t stream);

}  // namespace step_control
