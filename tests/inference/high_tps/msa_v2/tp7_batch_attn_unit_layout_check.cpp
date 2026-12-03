// Host check of the unit geometry (ia_unit_layout.h): the page packer's item function against the
// page layout formula, the composition of the QK main / QK tail / Wo tables from their sources, and
// the unit -> page maps (every page of a table is covered by exactly one unit). Plain C++17, no
// GPU:
//   built and run by test_tp7_batch_attn_layout.py against csrc/attn and csrc/common.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "ia_unit_layout.h"

namespace ug = m3ia::unit_geom;

namespace {

int g_fail = 0;
void check(bool ok, const char *what) {
  if (!ok) {
    ++g_fail;
    printf("FAIL %s\n", what);
  }
}

uint32_t g_rng = 0x2545F491u;
uint8_t rnd8() {
  g_rng ^= g_rng << 13;
  g_rng ^= g_rng >> 17;
  g_rng ^= g_rng << 5;
  return uint8_t(g_rng >> 7);
}

struct Mat {
  int rows, K;
  size_t ld, ld_sf;
  std::vector<uint8_t> codes, sf;
  Mat(int r, int k, size_t ld_, size_t ldsf_)
      : rows(r), K(k), ld(ld_), ld_sf(ldsf_), codes(size_t(r) * ld_), sf(size_t(r) * ldsf_) {
    for (auto &c : codes)
      c = rnd8();
    for (auto &s : sf)
      s = rnd8();
  }
  ug::PackSrc src() const { return ug::PackSrc{codes.data(), ld, sf.data(), ld_sf, rows, K}; }
};

void pack(const Mat &m, std::vector<uint8_t> &table, int tile_pages, int tile0, int page0) {
  const ug::PackSrc s = m.src();
  uint8_t *base = table.data() + ug::table_page_off(tile0, 0, tile_pages);
  const uint64_t n = ug::pack_items(m.rows, m.K);
  for (uint64_t i = 0; i < n; ++i)
    ug::pack_unit_item(s, i, base, tile_pages, page0);
}

// Expected table byte of (table tile t, page p, row r, k) = source (row t' r, column k0 + k) via
// the layout formula.
bool verify_pages(const Mat &m, const std::vector<uint8_t> &table, int tile_pages, int tile0,
                  int page0) {
  for (int t = 0; t < m.rows / ug::kTileRows; ++t)
    for (int p = 0; p < m.K / ug::kPageK; ++p) {
      const uint8_t *pg = table.data() + ug::table_page_off(tile0 + t, page0 + p, tile_pages);
      for (int r = 0; r < ug::kTileRows; ++r) {
        const int row = t * ug::kTileRows + r;
        for (int k = 0; k < ug::kPageK; ++k)
          if (pg[ug::code_off(r, k)] != m.codes[size_t(row) * m.ld + size_t(p * ug::kPageK + k)])
            return false;
        for (int kb = 0; kb < ug::kSfPerRow; ++kb)
          if (pg[ug::sf_off(r, kb)] != m.sf[size_t(row) * m.ld_sf + size_t(p * ug::kSfPerRow + kb)])
            return false;
      }
    }
  return true;
}

void test_page_layout() {
  // code_off is a bijection of (row, k) onto the page's code bytes, sf_off onto its scale bytes
  std::vector<int> hit(ug::kPageBytes, 0);
  for (int r = 0; r < ug::kTileRows; ++r) {
    for (int k = 0; k < ug::kPageK; ++k)
      hit[ug::code_off(r, k)]++;
    for (int kb = 0; kb < ug::kSfPerRow; ++kb)
      hit[ug::sf_off(r, kb)]++;
  }
  bool ok = true;
  for (int v : hit)
    ok &= v == 1;
  check(ok, "code_off / sf_off cover the page exactly once");
  // swizzle: the 16-B chunk c of row r sits at chunk c ^ (r & 7) of the row's 128 B
  ok = true;
  for (int r = 0; r < ug::kTileRows; ++r)
    for (int k = 0; k < ug::kPageK; k += 16)
      ok &= ug::code_off(r, k) == uint32_t(k / 128) * ug::kKBlockBytes + uint32_t(r) * 128u +
                                      uint32_t((((k % 128) / 16) ^ (r & 7)) * 16);
  check(ok, "SWIZZLE_128B chunk placement");
}

void test_image_layout() {
  // a pass's stage rows keep the image swizzle phase when tok0 is a multiple of 8: the image row of
  // token t, K block q at (q * ncap + t) * 128; the stage row t - tok0 at (q * 128 + t - tok0) *
  // 128 in the stage, chunk ^ ((t - tok0) & 7)
  bool ok = true;
  const int ncap = 512;
  for (int tok0 = 0; tok0 < ncap; tok0 += 8)
    for (int t = tok0; t < tok0 + 8 && t < ncap; ++t)
      for (int kpos = 0; kpos < 512; kpos += 16) {
        const size_t img = ug::img_code_off(t, kpos, ncap);
        const size_t row_base = (size_t(kpos / 128) * ncap + size_t(t)) * 128;
        const size_t chunk = (img - row_base) / 16;
        ok &= chunk == size_t(((kpos % 128) / 16) ^ ((t - tok0) & 7));
      }
  check(ok, "token image rows keep the stage swizzle phase for tok0 % 8 == 0");
  ok = true;
  for (int t = 0; t < 8; ++t)
    for (int kpos = 0; kpos < ug::kOImgK; kpos += 32)
      ok &= ug::img_sf_off(t, kpos, ncap) ==
            (size_t(kpos / 256) * ncap + size_t(t)) * 8 + size_t((kpos % 256) / 32);
  check(ok, "token image scale bytes [page][ncap][8]");
}

void test_tables() {
  // QK main: Wq main heads [16 x 256][7168] (pitch 7168 + 64 to exercise ld) into tiles 0..31, Wk
  // [256][7168] into 32..33
  const int H = ug::kHidden;
  Mat wq(ug::kMainHeads * ug::kHeadDim, H, H + 64, H / 32 + 8), wk(ug::kHeadDim, H, H, H / 32);
  std::vector<uint8_t> qk(ug::kQkMainTableBytes, 0xA5);
  pack(wq, qk, ug::kQkPages, 0, 0);
  pack(wk, qk, ug::kQkPages, 32, 0);
  check(verify_pages(wq, qk, ug::kQkPages, 0, 0), "QK main table: Wq tiles 0..31");
  check(verify_pages(wk, qk, ug::kQkPages, 32, 0), "QK main table: Wk tiles 32..33");
  // QK tail: the padded tail Wq [16 x 256][7168] (staged _padded_slice), only the first
  // kTailMaxHeads heads are packed
  Mat wqt(16 * ug::kHeadDim, H, H, H / 32);
  wqt.rows = ug::kTailMaxHeads * ug::kHeadDim;
  std::vector<uint8_t> qt(ug::kQkTailTableBytes, 0xA5);
  pack(wqt, qt, ug::kQkPages, 0, 0);
  check(verify_pages(wqt, qt, ug::kQkPages, 0, 0), "QK tail table: tail heads 0..3");
  // Wo: main columns [7168][3072] into pages 0..11; tail columns = the first 4 heads (768 columns)
  // of the padded tail Wo [7168][16 x 192] (row pitch 3072) into pages 12..14
  Mat wom(H, ug::kOImgMainK, ug::kOImgMainK, ug::kOImgMainK / 32);
  Mat wot(H, ug::kTailMaxHeads * ug::kVDim, 16 * ug::kVDim, 16 * ug::kVDim / 32);
  std::vector<uint8_t> wo(ug::kWoTableBytes, 0xA5);
  pack(wom, wo, ug::kWoPages, 0, 0);
  pack(wot, wo, ug::kWoPages, 0, ug::kWoMainPages);
  check(verify_pages(wom, wo, ug::kWoPages, 0, 0), "Wo table: main columns pages 0..11");
  check(verify_pages(wot, wo, ug::kWoPages, 0, ug::kWoMainPages),
        "Wo table: tail columns pages 12..14");
  // the O image K position of (tail head t, dim d) is the Wo table column of the tail source's
  // column 192 t + d
  bool ok = true;
  for (int t = 0; t < ug::kTailMaxHeads; ++t)
    for (int d = 0; d < ug::kVDim; d += 37) {
      const int kpos = ug::oimg_kpos(ug::kMainHeads + t, d);
      const int p = kpos / ug::kPageK, k = kpos % ug::kPageK, row = 777, j = row / 128,
                r = row % 128;
      ok &= wo[ug::table_page_off(j, p, ug::kWoPages) + ug::code_off(r, k)] ==
            wot.codes[size_t(row) * wot.ld + size_t(192 * t + d)];
    }
  check(ok, "O image tail K positions match the Wo tail columns");
}

void test_no_escape() {
  // a source packed into pages 2..3 of tile 1 of a 3-tile x 6-page table leaves every other byte of
  // the table unchanged
  Mat m(ug::kTileRows, 2 * ug::kPageK, 2 * ug::kPageK + 16, 2 * ug::kSfPerRow + 3);
  std::vector<uint8_t> t(size_t(3) * 6 * ug::kPageBytes);
  for (auto &c : t)
    c = rnd8();
  const std::vector<uint8_t> before = t;
  pack(m, t, 6, 1, 2);
  check(verify_pages(m, t, 6, 1, 2), "packed pages of a partial destination");
  bool ok = true;
  for (int tile = 0; tile < 3; ++tile)
    for (int p = 0; p < 6; ++p) {
      if (tile == 1 && (p == 2 || p == 3))
        continue;
      const size_t o = ug::table_page_off(tile, p, 6);
      ok &= memcmp(t.data() + o, before.data() + o, ug::kPageBytes) == 0;
    }
  check(ok, "the packer writes only its destination pages");
}

void test_unit_maps() {
  std::vector<int> cov(size_t(ug::kQkMainTiles) * ug::kQkPages, 0);
  for (int u = 0; u < ug::kQkMainUnits; ++u) {
    const ug::UnitPages up = ug::qk_main_unit(u);
    for (int p = up.page0; p < up.page0 + up.npages; ++p)
      cov[size_t(up.tile) * ug::kQkPages + p]++;
  }
  bool ok = true;
  for (int v : cov)
    ok &= v == 1;
  check(ok, "PROJ main units cover the QK main table once");
  for (int ta = 2; ta <= 3; ++ta) {
    std::vector<int> ct(size_t(ug::kQkTailTiles) * ug::kQkPages, 0);
    for (int u = 0; u < ug::qk_tail_units(ta); ++u) {
      const ug::UnitPages up = ug::qk_tail_unit(u);
      for (int p = up.page0; p < up.page0 + up.npages; ++p)
        ct[size_t(up.tile) * ug::kQkPages + p]++;
    }
    ok = true;
    for (int t = 0; t < ug::kQkTailTiles; ++t)
      for (int p = 0; p < ug::kQkPages; ++p)
        ok &= ct[size_t(t) * ug::kQkPages + p] == (t < 2 * ta ? 1 : 0);
    check(ok, ta == 2 ? "PROJ tail units (ta 2) cover tiles 0..3 once"
                      : "PROJ tail units (ta 3) cover tiles 0..5 once");
  }
  std::vector<int> cw(size_t(ug::kWoTiles) * ug::kWoPages, 0);
  int pages0 = 0, pages1 = 0;
  for (int u = 0; u < ug::kWoUnitsPerGroup; ++u) {
    const ug::UnitPages up = ug::wo_unit(u);
    (u & 1 ? pages1 : pages0) = up.npages;
    for (int p = up.page0; p < up.page0 + up.npages; ++p)
      cw[size_t(up.tile) * ug::kWoPages + p]++;
  }
  ok = true;
  for (int v : cw)
    ok &= v == 1;
  check(ok && pages0 == 8 && pages1 == 7,
        "OPROJ units (kh 0: 8 pages, kh 1: 7 pages) cover the Wo table once");
}

void test_tmem_and_scratch() {
  check(ug::kTmemSfbC + 4 * ug::kTmemSfBank <= ug::kTmemCols,
        "unit tensor memory columns inside 512");
  check(ug::kScratchEnd <= 92u * 1024u && ug::kStagingOff >= ug::kCBarOff + 96u,
        "unit op scratch map inside 92 KiB");
}

} // namespace

int main() {
  test_page_layout();
  test_image_layout();
  test_tables();
  test_no_escape();
  test_unit_maps();
  test_tmem_and_scratch();
  printf("unit_layout_test: %s (%d failures)\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
  return g_fail == 0 ? 0 : 1;
}
