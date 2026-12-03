#pragma once
#include "ia_m3_abi.h"
#include "indexer_ia_m3_abi.h"

struct IndexerBridgeArgs {
  m3idx::MegaArgs index;
  m3ia::MegaArgs owner;
  uint8_t *selection_peers[m3ia::kWorld];
  uint32_t *ready_peers[m3ia::kWorld];
  const uint32_t *acks;
  uint32_t *completion;
  uint32_t *publication_epoch;
  int work;
};

static_assert(m3idx::kPageBlocks == m3ia::kPageBlocks && m3idx::kBlockTokens == m3ia::kBlockTokens,
              "the index kernel and the attention kernel address the same pages");

constexpr int kIndexWork = 1;
constexpr int kOwnerWork = 2;
// The first indexer launch of a layer may depend programmatically on the
// preceding MoE. Packet input itself is identified by owner/index.moe_ag.
constexpr int kIndexChainIn = 4;

extern "C" int tp1_indexer_init();
extern "C" int tp1_indexer_launch(const IndexerBridgeArgs *, cudaStream_t);
