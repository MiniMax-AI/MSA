// Plan-time packing of the index projection weights into the PROJ unit pages of the index kernel:
// tile h < 16 = index Q head h (rows 128 h .. of wq), tile 16 = the K head (wk); page p of a tile
// holds K columns 256 p .. 256 p + 255 of its 128 rows in the unit engine's page layout (E4M3 codes
// at code_off, the UE8M0 scales of the eight K32 blocks at sf_off).
#include "indexer_batch_abi.h"
#include "indexer_tc_layout.h"
#include "kernel_entry.h"

namespace m3idxb_pack {

namespace ug = m3idxtc::unit_geom;
constexpr int kWeightCols = m3idxb::kH, kWeightGroups = m3idxb::kH / 32;
static_assert(ug::kTileRows == 128 && m3idxb::kTcPageK == 256, "unit pages of 128 rows x 256 K");

// One thread per (tile, page, row, K column group of 16): sixteen codes, and the K32 scales.
__global__ void pack_pages(const uint8_t *__restrict__ wq, const uint8_t *__restrict__ wq_scales,
                           const uint8_t *__restrict__ wk, const uint8_t *__restrict__ wk_scales,
                           uint8_t *__restrict__ pages) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  constexpr int kChunks = 256 / 16;
  const int total = m3idxb::kTcTiles * m3idxb::kTcPagesK * 128 * kChunks;
  if (i >= total)
    return;
  const int chunk = i % kChunks, r = (i / kChunks) % 128;
  const int p = (i / (kChunks * 128)) % m3idxb::kTcPagesK,
            tile = i / (kChunks * 128 * m3idxb::kTcPagesK);
  const bool k_head = tile == m3idxb::kIdxHeads;
  const int row = k_head ? r : tile * 128 + r;
  const uint8_t *codes = (k_head ? wk : wq) + size_t(row) * kWeightCols;
  const uint8_t *scales = (k_head ? wk_scales : wq_scales) + size_t(row) * kWeightGroups;
  uint8_t *pg = pages + (size_t(tile) * m3idxb::kTcPagesK + p) * ug::kPageBytes;
  for (int k = chunk * 16; k < chunk * 16 + 16; ++k)
    pg[ug::code_off(r, k)] = codes[p * 256 + k];
  if (chunk % 2 == 0)
    pg[ug::sf_off(r, chunk / 2)] = scales[p * 8 + chunk / 2];
}

} // namespace m3idxb_pack

extern "C" size_t tp7b_idx_pages_bytes() {
  return size_t(m3idxb::kTcTiles) * m3idxb::kTcPagesK * m3idxtc::unit_geom::kPageBytes;
}

// wq [2048][7168] E4M3, wq_scales [2048][224] UE8M0, wk [128][7168], wk_scales [128][224] (device)
// into pages (tp7b_idx_pages_bytes bytes, device); a cudaError_t value.
extern "C" int tp7b_idx_pack(const void *wq, const void *wq_scales, const void *wk,
                             const void *wk_scales, void *pages, cudaStream_t stream) {
  const int total = m3idxb::kTcTiles * m3idxb::kTcPagesK * 128 * 16;
  m3idxb_pack::pack_pages<<<(total + 255) / 256, 256, 0, stream>>>(
      static_cast<const uint8_t *>(wq), static_cast<const uint8_t *>(wq_scales),
      static_cast<const uint8_t *>(wk), static_cast<const uint8_t *>(wk_scales),
      static_cast<uint8_t *>(pages));
  return int(cudaGetLastError());
}
