#pragma once
// Arguments of the rank0 stand-in of the single-layer attention checks (tp7_batch_attn_stub.cu):
// what rank0's index kernel does for the attention ranks in one layer call, without the index
// computation. Plain types: shared by the host binding and the kernel.
#include <cstdint>

namespace tp7b_attn_stub {

constexpr int kWorld = 8;
// Work bits of a launch: kPublish = the host-encoded selection records to ranks 1..7 (after their
// ACKs); kOwner = rank0's OWNER (the seven sources' RS records summed, attn_out rows, AG records);
// kResidual = rank0's residual half rows (x + residual) and its X-ready arrivals.
constexpr int kPublish = 1;
constexpr int kOwner = 2;
constexpr int kResidual = 4;
constexpr int kAllWork = kPublish | kOwner | kResidual;
// Status words (u32) the stand-in leaves for the host.
constexpr int kStatusPubMismatch = 0; // CTAs whose publication tag differed from their slot epoch
constexpr int kStatusEpoch = 1;       // CTA 0's slot epoch of the last call
constexpr int kStatusPub = 2;         // CTA 0's publication tag of the last call
constexpr int kStatusCalls = 3;       // calls (CTA 0 adds 1)
constexpr int kStatusWords = 4;

struct StubArgs {
  const void *requests;      // the call's request table (one parity of words[2][132])
  uint8_t *ia_main[kWorld];  // the layer slot's main IA arena of rank p (rank0's mapping)
  uint8_t *moe_arena;        // rank0's MoE arena of the slot
  uint8_t *control;          // rank0's control page of the slot
  const uint32_t *sel_words; // [kNCap][23][3] words 0..2 of every token's selection records
  const uint16_t *x;         // rank0's x rows (BF16 bits) [rows][7168]
  const uint16_t *residual;  // rank0's residual rows
  uint16_t *residual_out;    // BF16(x + residual)
  uint16_t *attn_out;        // rank0's owner rows 0 .. 895 of the attention result
  uint32_t *status;          // [kStatusWords]
  int32_t work;              // kPublish | kOwner | kResidual
  int32_t reserved;
};

} // namespace tp7b_attn_stub

extern "C" int tp7b_attn_stub_launch(const tp7b_attn_stub::StubArgs *args, void *stream);
