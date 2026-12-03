// Weight page packer of the multi-request TP7 attention: the tensor core unit page format
// (ia_unit_layout.h) for the QK main table (Wq main heads + Wk), the QK tail table (Wq tail heads,
// padded) and the Wo table (main + tail columns). One launch packs one [rows][K] source into tiles
// 0 .. rows / 128 - 1, pages page0 .. page0 + K / 256 - 1 of a table with tile_pages pages per
// tile; the caller composes a table from several sources (pointer offsets select the destination
// tiles). Plan time only (host-launched, outside graph capture).
#include <cuda_runtime.h>

#include "ia_unit_layout.h"
#include "kernel_entry.h"

namespace m3ia {
namespace {

__global__ void pack_unit_pages_kernel(unit_geom::PackSrc src, uint8_t *__restrict__ table,
                                       int tile_pages, int page0) {
  const uint64_t total = unit_geom::pack_items(src.rows, src.K);
  for (uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += uint64_t(gridDim.x) * blockDim.x)
    unit_geom::pack_unit_item(src, idx, table, tile_pages, page0);
}

} // namespace
} // namespace m3ia

extern "C" {

// Returns 0 or a negative code for an invalid geometry, or the launch error.
int m3ia_tp7m_pack_unit_pages(const void *payload, size_t ld, const void *scales, size_t ld_sf,
                              int rows, int K, void *table, int tile_pages, int page0,
                              cudaStream_t stream) {
  namespace ug = m3ia::unit_geom;
  if (rows <= 0 || rows % ug::kTileRows || K <= 0 || K % ug::kPageK)
    return -2;
  if (ld < size_t(K) || ld_sf < size_t(K / ug::kSfK))
    return -3;
  if (page0 < 0 || page0 + K / ug::kPageK > tile_pages)
    return -4;
  const ug::PackSrc src{static_cast<const uint8_t *>(payload),
                        ld,
                        static_cast<const uint8_t *>(scales),
                        ld_sf,
                        rows,
                        K};
  m3ia::pack_unit_pages_kernel<<<1024, 256, 0, stream>>>(src, static_cast<uint8_t *>(table),
                                                         tile_pages, page0);
  return int(cudaGetLastError());
}

size_t m3ia_tp7m_unit_table_bytes(int tiles, int tile_pages) {
  return size_t(tiles) * size_t(tile_pages) * m3ia::unit_geom::kPageBytes;
}

} // extern "C"
