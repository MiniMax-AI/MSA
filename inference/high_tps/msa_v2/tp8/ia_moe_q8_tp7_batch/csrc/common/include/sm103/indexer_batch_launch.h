#pragma once
// Launch argument of the rank-0 multi-request index kernel (host and device): one blob per index
// launch (the host API's indexer_args), the IndexerBatchArgs words first so that its prefix is the
// plan's IndexerBatchArgs.
// Work flags: kIndexWork computes the index of the launch's index layer (`index`: the next layer
// with lookahead), kOwnerWork collects the current layer's attention result (`owner`),
// kIndexChainIn marks a launch that depends on the preceding MoE (programmatic dependent launch).
#include <cstddef>
#include <cstdint>

#include "ia_m3_abi.h"

namespace m3idxb {

constexpr int kIndexWork = 1, kOwnerWork = 2, kIndexChainIn = 4;

struct IndexerBatchLaunch {
  m3ia::IndexerBatchArgs batch; // the request table, pools and plan words of the index layer
  m3ia::MegaArgs index;         // the index layer's arguments (compute)
  m3ia::MegaArgs owner;         // the current layer's arguments (receive)
  uint8_t *priv;                // the call's private arena (the index layer's)
  const uint8_t *proj_pages;    // the index layer's PROJ unit pages [17][28][33792 B]
  uint32_t *pub_ticket;         // rank0's control-page publication ticket of the index slot
  const uint32_t *acks;         // rank0's control-page ACK words of the index slot (word p)
  uint8_t *sel[m3ia::kWorld];   // rank p's main IA arena + kSelRec of the index slot (p >= 1)
  int work;
};
static_assert(offsetof(IndexerBatchLaunch, batch) == 0, "the blob starts with IndexerBatchArgs");

} // namespace m3idxb
