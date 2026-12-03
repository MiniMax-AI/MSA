#pragma once
#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

// Shapes, operands and entry points of the batched DSpark draft on 8 tensor-parallel ranks of one
// node (arenas mapped through CUDA IPC), shared by the host plan and the kernels. One call serves
// up to kBatchCap requests at once: the 7 draft rows of every request form one activation matrix of
// 7 B rows, every weight streams once per call, and the request count is a device word read at
// kernel entry. A request's context K / V rows are a ring of kCtxRing positions (row = position mod
// ring). The layout inside the arena, the local scratch and the plan state belongs to the kernels.
#ifndef DSPARK_TP
#define DSPARK_TP 8
#endif
#ifndef DSPARK_BCAP
#define DSPARK_BCAP 64
#endif
#ifndef DSPARK_CTX_RING
#define DSPARK_CTX_RING 2048
#endif
namespace dspark_draft {
constexpr int kLayers = 5;
constexpr int kTp = DSPARK_TP;
static_assert(kTp == 8, "the batched draft is built for 8 ranks");
constexpr int kBatchCap =
    DSPARK_BCAP; // request slots of one call (the call's count is a device word)
static_assert(kBatchCap >= 2 && kBatchCap <= 64, "request capacity");
constexpr int kMinRequests = 2; // a step of one request is served by the single-request draft
constexpr int kRows =
    7; // the draft block of one request: the anchor and six mask tokens at P .. P + 6
constexpr int kRowsCap =
    kRows * kBatchCap; // 448 activation rows of a call (row t = request t / 7, token t % 7)
constexpr int kHidden = 7168;
constexpr int kHeadDim = 256;
constexpr int kRotaryDim = 64;
constexpr int kQueryHeads = 128;                // of the model; one KV head, replicated
constexpr int kQHeads = kQueryHeads / kTp;      // 16 per rank
constexpr int kQSize = kQHeads * kHeadDim;      // 4096
constexpr int kQkvRows = kQSize + 2 * kHeadDim; // 4608: q (this rank's heads) | k | v
constexpr int kIntermediate = 20480;
constexpr int kInter = kIntermediate / kTp; // 2560 per rank
constexpr int kGateUpRows = 2 * kInter;     // gate | up
constexpr int kWindow =
    2048; // sliding_window 2048: the block rows attend keys [kv_len - 2048, kv_len)
constexpr int kCtxRing = DSPARK_CTX_RING; // context K / V rows per request
static_assert(kCtxRing >= kWindow && (kCtxRing & (kCtxRing - 1)) == 0,
              "the ring holds the window; a power of two");
constexpr int kScaleBlock = 32;
constexpr int kFeatures = 5;               // DSpark target feature layers (aux rows of the commit)
constexpr int kAuxK = kFeatures * kHidden; // 35840: fc input
constexpr int kFcRows = kHidden / kTp;     // 896: this rank's fc output columns
constexpr int kCommitRows =
    8; // aux rows of one request's commit (verify width); n <= 8 of them are valid
constexpr int kCommitRowsCap = kCommitRows * kBatchCap; // 512 commit rows of a call
constexpr int kVocab = 200064;
constexpr int kVocabShard = kVocab / kTp; // 25008: lm_head / markov_w2 rows per rank
constexpr int kMarkovRank = 256;
constexpr float kSwigluAlpha = 1.702f;
constexpr float kSwigluLimit = 7.0f;
// Private arena per rank (IPC memory), zeroed once at plan time and mapped by every peer; and a
// local scratch (partials).
constexpr size_t kArenaBytes = size_t(64) << 20;

// The context K / V row of position `pos` of request `rid` (the layer's cache holds kBatchCap
// rings).
__host__ __device__ constexpr size_t ctx_row(int rid, int64_t pos) {
  return size_t(rid) * kCtxRing + size_t(pos & (kCtxRing - 1));
}

// The plan rebinds every GEMM weight as stage blocks: [tile][K stage][block], a tile = 128 weight
// rows (gate_up: 64 gate rows then their 64 up rows; the last lm_head tile is zero-padded), a stage
// = 128 K bytes (four 32-value groups, or 64 bf16); the block is the shared-memory image of the
// stage: the 128 rows' 128 bytes in the tensor core's 128-byte-swizzled order (16384 bytes: 16-byte
// chunk c of row r at 128 r + 16 (c ^ (r % 8))), then, for MXFP8 weights, the rows' UE8M0 codes of
// the stage as one scale-factor atom (512 bytes: byte 16 (r % 32) + 4 (r / 32) + g holds group g of
// row r), the form tcgen05.cp copies into tensor memory.
constexpr int kStageK = 128;
constexpr int kStageBlockCodes = 128 * kStageK;
constexpr int kSfAtomBytes = 512;
constexpr int kStageBlockMx = kStageBlockCodes + kSfAtomBytes;
// The byte of (row or token t, K group g of its stage) inside a scale-factor atom of 128 rows.
__host__ __device__ constexpr int sf_atom_off(int t, int g) {
  return 16 * (t & 31) + 4 * ((t >> 5) & 3) + g;
}
// Byte offset of 16-byte chunk c16 (0..7) of row r inside a 128-byte-swizzled K-major region of
// 128-byte rows.
__host__ __device__ constexpr uint32_t swz128_off(int r, int c16) {
  return uint32_t(r) * 128u + uint32_t((c16 ^ (r & 7)) << 4);
}
struct LayerArgs {
  uint16_t const *input_norm; // bf16 [kHidden]: raw Gemma w (applied as 1 + w in FP32)
  uint16_t const *post_norm;  // bf16 [kHidden]
  uint16_t const *q_norm;     // bf16 [kHeadDim]
  uint16_t const *k_norm;     // bf16 [kHeadDim]
  uint8_t const *qkv; // stage blocks of the e4m3 [kQkvRows][kHidden] weight (36 tiles x 56 stages)
  uint8_t const *o;   // [kHidden][kQSize]: 56 x 32
  uint8_t const *gate_up;      // [kGateUpRows][kHidden]: 40 x 56
  uint8_t const *down;         // [kHidden][kInter]: 56 x 20
  uint16_t *k_cache, *v_cache; // bf16 [kBatchCap x kCtxRing][kHeadDim]: the context K / V (row =
                               // ctx_row(rid, position))
};

// Device-resident loop: the step's inputs from the verify step's control words (parity = the verify
// step's parity p; request slot b < *num_requests serves request rid = slots[b]: commit rows
// [past_verify[p][rid], + accept_len[rid]) from the aux rows of slot b, draft at P = past_verify[1
// - p][rid] with anchor draft_tokens[1 - p][rid][0]).
struct PrepArgs {
  int32_t const *num_requests; // [1]
  int32_t const *slots;        // [requests]  slot -> request id
  int32_t const *past_verify;  // [2][requests]
  int32_t const *accept_len;   // [requests]
  int32_t const *draft_tokens; // [2][requests][8]
  int64_t mask_id;
  int parity;
  int requests; // request slots the caller serves (the table's row count, <= kBatchCap)
};
// The backbone call: embedding .. final norm of the block rows of the call's requests.
struct Args {
  LayerArgs layer[kLayers];
  uint16_t const *embed;      // bf16 [vocab][kHidden]: the target's embedding (replicated)
  uint16_t const *final_norm; // bf16 [kHidden]
  float const *cos_sin;       // f32 [positions][kRotaryDim]: cos | sin (the target's yarn table)
  uint8_t *arena[kTp];        // every rank's arena, this rank's own at [rank]
  uint8_t *scratch;           // this rank's local scratch
  int rank;
  float eps;
  // Where the kernels read the call's requests: loop 1 = run_step (the device-resident step: the
  // request table and the verify step's control words of prep); loop 2 = the host-driven commit /
  // draft of one request `rid` at slot `slot`: the values below.
  PrepArgs prep;
  int loop;
  int slot;         // loop 2: the request's slot (its aux rows [8 slot, 8 slot + 8), out rows, ids)
  int rid;          // loop 2: the request (its context ring)
  int32_t d_rows;   // loop 2: commit rows n
  int64_t d_start;  // loop 2: commit start
  int64_t d_anchor; // loop 2: draft anchor
  int64_t d_pos0;   // loop 2: draft P
  int64_t d_mask;   // loop 2: the mask token id
};

// The commit call: the context K / V of the aux rows of every request of the call.
struct CommitArgs {
  uint16_t const
      *aux;     // bf16 [kFeatures][aux_rows][kHidden]: feature-major rows of every served slot
  int aux_rows; // 8 x the request slots served: the feature-plane stride of aux
  uint8_t const
      *fc; // stage blocks of this rank's bf16 fc rows [kFcRows][kAuxK] (7 tiles x 1120 stages)
  uint16_t const *hidden_norm; // bf16 [kHidden]
  float eps;
};

// The head call: lm_head + the vanilla markov head (greedy), 7 sequential steps per request.
struct HeadArgs {
  uint8_t const *lm_head; // stage blocks of this rank's bf16 lm_head rows [kVocabShard][kHidden]
                          // (196 tiles x 112 stages)
  uint16_t const *w1;     // bf16 [vocab][kMarkovRank] (replicated)
  uint16_t const *w2;     // bf16 [kVocabShard][kMarkovRank]: this rank's rows of markov_w2
  int32_t *ids;           // [kBatchCap][kRows]: d1 .. d7 of every slot (identical on every rank)
  int32_t *ids2; // the device-resident loop: the draft_tokens table [2][requests][8], the call
                 // writing every request's row of parity 1 - p, entries 1 .. 7; null otherwise
  int64_t vocab; // 200064 (rows >= vocab are never selected)
};

// The stage blocks of a weight: codes [n rows][k bytes] (bf16 rows as bytes) and, for MXFP8, scales
// [n][k / 32]; gate_up interleaves the gate and up halves per tile. Returns the output byte count
// for `n`, `k` (the caller allocates it).
size_t stage_blocks_bytes(int n, int k, bool mx);
cudaError_t relayout_weight(void const *codes, void const *sf, void *out, int n, int k, bool mx,
                            bool gate_up, cudaStream_t stream);
constexpr size_t kPlanStateBytes = 16384;
cudaError_t configure_kernels(int device, int *needed_ctas, int *resident_ctas);
cudaError_t prepare_plan(Args const &args, HeadArgs const &head, CommitArgs const &commit,
                         void *state);
cudaError_t launch_backbone(Args const &args, void const *state, cudaStream_t stream);
cudaError_t configure_commit();
cudaError_t launch_commit(Args const &args, CommitArgs const &commit, void const *state,
                          cudaStream_t stream);
cudaError_t launch_head_step(Args const &args, HeadArgs const &head, void const *state,
                             cudaStream_t stream);
size_t scratch_bytes();
} // namespace dspark_draft
