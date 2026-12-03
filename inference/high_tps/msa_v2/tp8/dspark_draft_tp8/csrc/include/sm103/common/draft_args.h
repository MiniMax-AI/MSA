#pragma once
#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

// Shapes, operands and entry points of the DSpark draft (one request, greedy) on the kTp = 8
// tensor-parallel ranks of one 8-GPU node (arenas mapped through CUDA IPC), shared by the host plan
// and the kernels; the per-rank shapes derive from kTp. The layout inside the private arena and the
// plan state belongs to the kernels.
namespace dspark_draft {
constexpr int kLayers = 5;
constexpr int kTp = 8;
constexpr int kRows = 7; // the draft block: the anchor and six mask tokens at positions P .. P + 6
constexpr int kHidden = 7168;
constexpr int kHeadDim = 256;
constexpr int kRotaryDim = 64;
constexpr int kQueryHeads = 128;                // of the model; one KV head, replicated
constexpr int kQHeads = kQueryHeads / kTp;      // per rank: 16
constexpr int kQSize = kQHeads * kHeadDim;      // 4096
constexpr int kQkvRows = kQSize + 2 * kHeadDim; // 4608: q (this rank's heads) | k | v
constexpr int kIntermediate = 20480;            // of the model
constexpr int kInter = kIntermediate / kTp;     // per rank: 2560
constexpr int kGateUpRows = 2 * kInter;         // gate | up
constexpr int kWindow = 2048;                   // sliding_window 2048: the block rows attend keys
                                                // [kv_len - 2048, kv_len)
constexpr int kScaleBlock = 32;
constexpr int kFeatures = 5;               // DSpark target feature layers (aux rows of the commit)
constexpr int kAuxK = kFeatures * kHidden; // 35840: fc input
constexpr int kFcRows = kHidden / kTp;     // 896: this rank's fc output columns
constexpr int kCommitRows = 8; // aux rows of one commit (verify width); n <= 8 of them are valid
constexpr int kVocab = 200064;
constexpr int kVocabShard = kVocab / kTp; // 25008: lm_head / markov_w2 rows per rank
constexpr int kMarkovRank = 256;
constexpr float kSwigluAlpha = 1.702f;
constexpr float kSwigluLimit = 7.0f;
// Private arena per rank (CUDA IPC memory), zeroed once at plan time and mapped by every peer.
// Nothing is cleared per call.
constexpr size_t kArenaBytes = size_t(32) << 20;

struct LayerArgs {
  uint16_t const *input_norm;          // bf16 [kHidden]: raw Gemma w (applied as 1 + w in FP32)
  uint16_t const *post_norm;           // bf16 [kHidden]
  uint16_t const *q_norm;              // bf16 [kHeadDim]
  uint16_t const *k_norm;              // bf16 [kHeadDim]
  uint8_t const *qkv, *qkv_sf;         // e4m3 [kQkvRows][kHidden], ue8m0 [kQkvRows][kHidden / 32]
  uint8_t const *o, *o_sf;             // [kHidden][kQSize], [kHidden][kQSize / 32]
  uint8_t const *gate_up, *gate_up_sf; // [kGateUpRows][kHidden], [kGateUpRows][kHidden / 32]
  uint8_t const *down, *down_sf;       // [kHidden][kInter], [kHidden][kInter / 32]
  uint16_t *k_cache, *v_cache;         // bf16 [cap][kHeadDim]: row = absolute position
                                       // (the context K / V of the commits)
};

// Device-resident loop: the draft step's inputs from the verify step's control words (parity = the
// verify step's parity p: commit rows [past_verify[p], + accept_len), draft at P = past_verify[1 -
// p] with anchor draft_tokens[1 - p][0]).
struct PrepArgs {
  int32_t const *past_verify;  // [2]
  int32_t const *accept_len;   // [1]
  int32_t const *draft_tokens; // [2][8]
  int64_t *commit_start;       // [1]
  int32_t *commit_rows;        // [1]
  int64_t *input_ids;          // [kRows]
  int64_t *positions;          // [kRows]
  int32_t *kv_len;             // [1]
  int64_t *anchor;             // [1]
  int64_t mask_id;
  int parity;
};
// The backbone call: embedding .. final norm of the block rows.
struct Args {
  LayerArgs layer[kLayers];
  int64_t const *input_ids;   // [kRows]: anchor, mask x 6
  uint16_t const *embed;      // bf16 [vocab][kHidden]: the target's embedding (replicated)
  uint16_t *out;              // bf16 [kRows][kHidden]: final-normed hidden
  uint16_t const *final_norm; // bf16 [kHidden]
  int64_t const *positions;   // [kRows]: P .. P + 6
  int32_t const *kv_len;      // [1]: P + 7 (the committed context plus the block)
  float const *cos_sin;       // f32 [positions][kRotaryDim]: cos | sin (the target's yarn table)
  uint8_t *arena[kTp];        // every rank's arena, this rank's own at [rank]
  int rank;
  float eps;
  // Where the kernels of a step read its inputs: loop 0 = the step tensors; loop 1 = run_step (the
  // device-resident step): every kernel derives them from the verify step's control words itself;
  // loop 2 = the host-driven commit / draft: the values below are launch arguments, so no
  // tensor-filling launches separate the commit from the draft. In modes 1 and 2 the kernels mirror
  // the values into the step tensors (prep's pointers) off the critical path.
  PrepArgs prep;
  int loop;
  int32_t d_rows;   // loop 2: commit rows n
  int64_t d_start;  // loop 2: commit start
  int64_t d_anchor; // loop 2: draft anchor
  int64_t d_pos0;   // loop 2: draft P
  int64_t d_mask;   // loop 2: the mask token id
};

// The commit call: the context K / V of the aux rows of positions start .. start + n - 1.
struct CommitArgs {
  uint16_t const *aux; // bf16 [kCommitRows][kAuxK]
  uint16_t const *fc;  // bf16 [kFcRows][kAuxK]: rows [kFcRows rank, kFcRows (rank + 1)) of fc
  uint16_t const *hidden_norm; // bf16 [kHidden]
  uint8_t const *k[kLayers], *k_sf[kLayers], *v[kLayers],
      *v_sf[kLayers]; // e4m3 [256][kHidden], ue8m0 [256][224]
  uint16_t const *k_norm[kLayers];
  uint16_t *k_cache[kLayers], *v_cache[kLayers];
  int64_t const *start; // [1]
  int32_t const *rows;  // [1]: n (1 .. 8)
  float const *cos_sin;
  uint8_t *arena[kTp];
  int rank;
  float eps;
};

// The head call: lm_head + the vanilla markov head (greedy), 7 sequential steps.
struct HeadArgs {
  uint16_t const *hidden;  // bf16 [kRows][kHidden] (Args::out)
  uint16_t const *lm_head; // bf16 [kVocabShard][kHidden]: rows [kVocabShard rank, ...) of lm_head
  uint16_t const *w1;      // bf16 [vocab][kMarkovRank] (replicated)
  uint16_t const *w2;      // bf16 [kVocabShard][kMarkovRank]: this rank's rows of markov_w2
  int64_t const *anchor;   // [1]
  int32_t *ids;            // [kRows]: d1 .. d7 (identical on every rank)
  int32_t *ids2;           // [kRows] or null: a second copy
                           // (the device-resident loop: draft_tokens[next][1 .. 7])
  int64_t vocab;           // 200064 (rows >= vocab are never selected)
  uint8_t *arena[kTp];
  int rank;
};

constexpr size_t kPlanStateBytes = 16384;
cudaError_t configure_kernels(int device, int *needed_ctas, int *resident_ctas);
cudaError_t prepare_plan(Args const &args, HeadArgs const &head, CommitArgs const &commit,
                         void *state);
cudaError_t launch_backbone(Args const &args, void const *state, cudaStream_t stream);
cudaError_t configure_commit(int device);
cudaError_t launch_commit(Args const &args, CommitArgs const &commit, void const *state,
                          cudaStream_t stream);
cudaError_t launch_head_step(Args const &args, HeadArgs const &head, void const *state,
                             cudaStream_t stream);
} // namespace dspark_draft
