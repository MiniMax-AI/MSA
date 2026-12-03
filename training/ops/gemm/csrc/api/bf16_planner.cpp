#include "bf16_planner.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <numeric>
#include <stdexcept>

namespace minimax::training::ops::gemm {
namespace {

// Geometry of the BF16 kernel (gemm_sm100.py / bf16_gemm_config.hpp).
constexpr int64_t kTileM = 256;
constexpr int64_t kTileN = 256;
constexpr int64_t kUnitN = 512;
constexpr int64_t kTileK = 64;
constexpr int kMetaIntsP = 4096;
constexpr int kMetaListsP = 32;
constexpr int64_t kMaxItems = (1 << 16) - 2;
constexpr int kScratchFlagIntsP = 1 << 19;
constexpr int kMaxDgradFlagIntsP = 8192;
constexpr int kScratchCellFloatsP = 128 * 128;
constexpr int kMaxKPiecesP = 16;
constexpr int kCellsPerTailUnit = 8;

// Plan header indices (MetaIndex in tile_scheduler.cuh).
enum : int {
  kIdM = 0,
  kIdK = 1,
  kNumNUnits = 2,
  kMGroup = 3,
  kTail0 = 4,
  kTail1 = 5,
  kBEvictFirst = 6,
  kAEvictLast = 7,
  kNumSms = 8,
  kCEvictFirst = 9,
  kMCount0 = 10,
  kMCount1 = 11,
  kMOffset0 = 12,
  kMOffset1 = 13,
  kKCount0 = 14,
  kKCount1 = 15,
  kKOffset0 = 16,
  kKOffset1 = 17,
  kDeterministic = 18,
  kSplit = 19,
  kPace = 20,
  kKPartTail = 21,
  kNGroup = 22,
  kAEvictFirst = 23,
  kBEvictLast = 24,
  kKPieceTail = 25,
  kClc = 26,
  kHalfUnit = 29,
  kWgradEvictFirst = 31,
};

// Tuning constants of the planner (gemm_sm100.py).
constexpr int64_t kGroupM = 8;
constexpr int64_t kGroupMWide = 12;
constexpr double kL2Budget = 0.36;
constexpr double kPanelHeadroom = 1.06;
constexpr double kNgrpGain = 0.9;
constexpr int64_t kDknMinKtiles = 128;
constexpr int64_t kLongListWaves = 8;
constexpr double kQuarterMargin = 0.05;
constexpr int64_t kKpcMinKtiles = 16;
constexpr int64_t kMinSplitKtiles = 8;
constexpr int64_t kShortListUnitsPerCluster = 24;
constexpr int64_t kSmartTailMaxWaves = 28;
constexpr int64_t kSmartTailMaxKtiles = 64;
constexpr int64_t kMaxMailboxTailUnits = 255;

// Python's a // b for ints (floor division).
int64_t floor_div(int64_t a, int64_t b) {
  int64_t q = a / b;
  if ((a % b != 0) && ((a < 0) != (b < 0)))
    --q;
  return q;
}
// Python's -(-a // b).
int64_t py_ceil_div(int64_t a, int64_t b) { return -floor_div(-a, b); }

// CPython's float floor division (float_floor_div in Objects/floatobject.c).
double py_float_floordiv(double vx, double wx) {
  double mod = std::fmod(vx, wx);
  double div = (vx - mod) / wx;
  if (mod != 0.0) {
    if ((wx < 0) != (mod < 0)) {
      mod += wx;
      div -= 1.0;
    }
  }
  double floordiv;
  if (div != 0.0) {
    floordiv = std::floor(div);
    if (div - floordiv > 0.5)
      floordiv += 1.0;
  } else {
    floordiv = std::copysign(0.0, vx / wx);
  }
  return floordiv;
}

// Python's int(float) (truncation toward zero).
int64_t py_int(double v) { return static_cast<int64_t>(v); }

} // namespace

bool block_domains(AnchorPlacement const &anchor, int block_rows, int nblocks,
                   std::vector<int8_t> &dies) {
  // row_domains: no placement, no rows or a zero row stride -> one run without domain -> None.
  if (!anchor.placed || anchor.rows == 0 || anchor.row_bytes == 0 || anchor.stripe_bytes <= 0)
    return false;
  dies.resize(nblocks);
  for (int i = 0; i < nblocks; ++i) {
    int64_t const mid =
        std::min<int64_t>(anchor.rows - 1, int64_t(i) * block_rows + block_rows / 2);
    int64_t const offset = anchor.address + mid * anchor.row_bytes - anchor.base;
    int64_t const index = floor_div(offset, anchor.stripe_bytes);
    dies[i] = static_cast<int8_t>((index + anchor.start_domain) & 1);
  }
  return true;
}

namespace {

// Bytes on domain 1 in [base, base + offset). Taking a difference also handles
// active rows crossing several stripe boundaries.
int64_t domain1_prefix(int64_t offset, AnchorPlacement const &anchor) {
  int64_t const stripe = anchor.stripe_bytes;
  int64_t const whole = offset / stripe;
  int64_t bytes = ((whole + anchor.start_domain) / 2) * stripe;
  if ((whole + anchor.start_domain) % 2 != 0)
    bytes += offset % stripe;
  return bytes;
}

bool tile_domain1_bytes(AnchorPlacement const &anchor, int64_t active_row_bytes, int block_rows,
                        int nblocks, std::vector<int64_t> &d1_bytes,
                        std::vector<int64_t> &tot_bytes, int64_t &sum_d1, int64_t &sum_tot) {
  if (!anchor.placed || anchor.rows <= 0 || anchor.row_bytes <= 0 || anchor.stripe_bytes <= 0)
    return false;
  d1_bytes.resize(nblocks);
  tot_bytes.resize(nblocks);
  sum_d1 = sum_tot = 0;
  for (int i = 0; i < nblocks; ++i) {
    int64_t const first = int64_t(i) * block_rows;
    int64_t const rows = std::min<int64_t>(anchor.rows - first, block_rows);
    int64_t const offset = anchor.address - anchor.base + first * anchor.row_bytes;
    int64_t const total = rows * active_row_bytes;
    int64_t d1 = 0;
    if (active_row_bytes == anchor.row_bytes) {
      d1 = domain1_prefix(offset + total, anchor) - domain1_prefix(offset, anchor);
    } else {
      for (int64_t row = 0; row < rows; ++row) {
        int64_t const start = offset + row * anchor.row_bytes;
        d1 += domain1_prefix(start + active_row_bytes, anchor) - domain1_prefix(start, anchor);
      }
    }
    d1_bytes[i] = d1;
    tot_bytes[i] = total;
    sum_d1 += d1;
    sum_tot += total;
  }
  return sum_tot > 0;
}

} // namespace

Bf16Plan plan_bf16(int kind, int64_t M, int64_t N, int64_t K, std::vector<AnchorPlacement> anchors,
                   AnchorPlacement const &c_anchor, PlannerLimits const &limits,
                   int wgrad_ownership, bool deterministic) {
  bool const dgrad = kind == 0;
  bool const det_wgrad = !dgrad && deterministic;
  int64_t const mc = py_ceil_div(M, kTileM), nc = py_ceil_div(N, kUnitN),
                kt = py_ceil_div(K, kTileK);
  std::vector<int64_t> m_lists[2], k_lists[2];
  m_lists[0].resize(mc);
  std::iota(m_lists[0].begin(), m_lists[0].end(), 0);
  k_lists[0].resize(kt);
  std::iota(k_lists[0].begin(), k_lists[0].end(), 0);
  int id_m = 1, id_k = 1;
  int owner_mode = kWgradKSplit;

  // anchor_order: ascending bytes per row, stable
  std::stable_sort(
      anchors.begin(), anchors.end(),
      [](AnchorPlacement const &a, AnchorPlacement const &b) { return a.row_bytes < b.row_bytes; });

  // (1) Ownership.
  bool have_best = false;
  int64_t best_imb = 0;
  std::vector<int8_t> best, d;
  bool m_owner = false;
  // M ownership stores one explicit index per M tile across the two lists.
  bool const try_mowner = wgrad_ownership == kWgradMOwner ||
                          (wgrad_ownership == kWgradAuto && mc <= kMetaIntsP - kMetaListsP);
  if (det_wgrad) {
    bool const c_heavy = 4.0 * double(M) * double(N) > 2.0 * double(K) * double(M + N);
    if (try_mowner && c_anchor.rows > 0 && (wgrad_ownership == kWgradMOwner || c_heavy)) {
      m_owner = true;
      owner_mode = kWgradMOwner;
      id_m = 0;
      m_lists[0].clear();
      if (block_domains(c_anchor, int(kTileM), int(mc), d)) {
        int64_t const n1 = std::count(d.begin(), d.end(), int8_t(1));
        if (n1 > 0 && mc - n1 > 0) {
          for (int64_t i = 0; i < mc; ++i)
            m_lists[d[i]].push_back(i);
        }
      }
      if (m_lists[0].empty() && m_lists[1].empty()) {
        int64_t const half_m = (mc + 1) / 2;
        for (int64_t i = 0; i < mc; ++i)
          m_lists[i < half_m ? 0 : 1].push_back(i);
      }
    } else if (kt >= kMinSplitKtiles) {
      int64_t const half_k = kt / 2;
      k_lists[0].resize(half_k);
      std::iota(k_lists[0].begin(), k_lists[0].end(), 0);
      k_lists[1].resize(kt - half_k);
      std::iota(k_lists[1].begin(), k_lists[1].end(), half_k);
      id_k = 0;
    }
  } else {
    if (!dgrad && try_mowner) {
      // Single-pass output ownership saves one full fp32 main_grad read-modify-write (8 * M * N
      // bytes) compared with two-die K-split, while reading the remote BF16 inputs costs at most
      // 2 * K * (M + N) bytes. When total activation bytes exceed 8x L2, tighten the crossover to
      // 5 * M * N > 2 * K * (M + N) so ultra-long-sequence calls keep die-local K-split. When both
      // dies hold SMs, rank M tiles by their exact domain-1 byte share so the per-die M-tile counts
      // match the SM split while maximizing local reduce-adds.
      bool const huge_act = __int128(2) * K * (M + N) > __int128(8) * limits.l2_bytes;
      bool const c_heavy = huge_act ? (__int128(5) * M * N > __int128(2) * K * (M + N))
                                    : (__int128(4) * M * N > __int128(K) * (M + N));
      if (mc >= 2 && limits.sms_die1 > 0 && limits.sms_die1 < limits.n_sms) {
        std::vector<int64_t> d1_b, tot_b;
        int64_t sum_d1 = 0, sum_tot = 0;
        if (tile_domain1_bytes(c_anchor, N * int64_t(sizeof(float)), int(kTileM), int(mc), d1_b,
                               tot_b, sum_d1, sum_tot) &&
            sum_d1 > 0 && sum_d1 < sum_tot && (wgrad_ownership == kWgradMOwner || c_heavy)) {
          int64_t k1 = floor_div(2 * mc * int64_t(limits.sms_die1) + limits.n_sms,
                                 2 * int64_t(limits.n_sms));
          k1 = std::clamp<int64_t>(k1, 1, mc - 1);
          std::vector<int64_t> order(mc);
          std::iota(order.begin(), order.end(), 0);
          std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
            return __int128(d1_b[a]) * __int128(tot_b[b]) > __int128(d1_b[b]) * __int128(tot_b[a]);
          });
          best.assign(mc, int8_t(0));
          for (int64_t j = 0; j < k1; ++j)
            best[order[j]] = int8_t(1);
          m_owner = true;
        }
      } else if (block_domains(c_anchor, int(kTileM), int(mc), d)) {
        int64_t const n1 = std::count(d.begin(), d.end(), int8_t(1));
        int64_t const n0 = mc - n1;
        bool const both = n0 > 0 && n1 > 0;
        if (both && (wgrad_ownership == kWgradMOwner || c_heavy)) {
          m_owner = true;
          best = d;
        }
      }
    }
    if (m_owner) {
      m_lists[0].clear();
      for (int64_t i = 0; i < mc; ++i)
        m_lists[best[i]].push_back(i);
      id_m = 0;
      owner_mode = kWgradMOwner;
    } else {
      for (AnchorPlacement const &a : anchors) {
        if (!block_domains(a, int(dgrad ? kTileM : kTileK), int(dgrad ? mc : kt), d))
          continue;
        int64_t const n1 = std::count(d.begin(), d.end(), int8_t(1));
        int64_t const n0 = int64_t(d.size()) - n1;
        int64_t const imb = std::llabs(n0 - n1);
        if (!have_best || imb < best_imb) {
          have_best = true;
          best_imb = imb;
          best = d;
        }
      }
      if (have_best) {
        if (dgrad) {
          m_lists[0].clear();
          for (int64_t i = 0; i < mc; ++i)
            m_lists[best[i]].push_back(i);
          id_m = 0;
        } else {
          k_lists[0].clear();
          for (int64_t i = 0; i < kt; ++i)
            k_lists[best[i]].push_back(i);
          id_k = 0;
          if (!k_lists[0].empty() && !k_lists[1].empty() && kt < kMinSplitKtiles) {
            int const big = k_lists[0].size() >= k_lists[1].size() ? 0 : 1;
            k_lists[big].resize(kt);
            std::iota(k_lists[big].begin(), k_lists[big].end(), 0);
            k_lists[1 - big].clear();
          }
        }
      }
    }
  }
  int64_t mcount[2], kcount[2];
  if (id_k == 0) {
    mcount[0] = k_lists[0].empty() ? 0 : mc;
    mcount[1] = k_lists[1].empty() ? 0 : mc;
    kcount[0] = int64_t(k_lists[0].size());
    kcount[1] = int64_t(k_lists[1].size());
  } else {
    mcount[0] = int64_t(m_lists[0].size());
    mcount[1] = int64_t(m_lists[1].size());
    kcount[0] = kcount[1] = kt;
  }
  int64_t const pairs = limits.max_clusters;
  int64_t const k_elems = std::max(kcount[0], kcount[1]) * kTileK;
  int64_t const units_512 = (mcount[0] + mcount[1]) * nc;
  // Shape- and K-regime tile width: 256x256 double-buffered units hide epilogue latency at short /
  // medium K and double wave count on small matrices, while multi-wave long-K calls switch back to
  // 256x512 full units so merged 32-KB B loads and tensor-core A-collector reuse halve A reads.
  bool use_half = false;
  if (!dgrad && !det_wgrad) {
    if (id_k == 0)
      use_half = !(k_elems >= 4096 && nc > 1);
    else
      use_half = !(k_elems >= 16384 && units_512 >= 12 * pairs);
  }
  int64_t nc_eff = nc;
  int64_t grp = kGroupM, ngrp = 0, split = 2, ns0 = 0, ns1 = 0, items = 0;
  int a_res = 0, b_ef = 0, a_ef = 0, b_el = 0, dkn = 0, kpc = 0;

  auto compute_layout_and_tail = [&](bool half_flag) -> bool {
    bool const wgrad_nd = !dgrad && !det_wgrad;
    int64_t const unit_n = half_flag ? kTileN : kUnitN;
    nc_eff = py_ceil_div(N, unit_n);
    int64_t const units = (mcount[0] + mcount[1]) * nc_eff;

    // (2) Raster and L2 policies.
    double const budget = kL2Budget * double(limits.l2_bytes);
    grp = double(kGroupMWide * kTileM * k_elems * 2) <= budget ? kGroupMWide : kGroupM;
    a_res = grp == kGroupMWide ? 1 : 0;
    if (dgrad && !a_res && double(grp * kTileM * k_elems * 2) <= budget)
      a_res = 1;
    // At short K (<= 1536) or narrow N (<= 4 N-units) in wgrad, main_grad RMW dominates: keep
    // grp <= 12 so each wave covers multiple adjacent N tiles per row instead of scattering 1-KB
    // row fragments across up to 65+ disjoint M tiles.
    if (a_res && !(wgrad_nd && (k_elems <= 1536 || nc_eff <= 4))) {
      int64_t const gmax =
          py_int(py_float_floordiv(budget, double(kTileM * k_elems * 2) * kPanelHeadroom));
      int64_t const mt = std::max(mcount[0], mcount[1]);
      if (gmax > kGroupMWide && mt > 0) {
        int64_t const ngroups = py_ceil_div(mt, gmax);
        grp = std::max(kGroupMWide, py_ceil_div(mt, ngroups));
      }
    }
    b_ef = (wgrad_nd && k_elems <= 4096) ? 0 : a_res;
    ngrp = 0;
    a_ef = 0;
    b_el = 0;
    if (a_res || (wgrad_nd && M > N)) {
      int64_t const a_pan = kTileM * k_elems * 2, b_pan = unit_n * k_elems * 2;
      int64_t const mt = std::max(mcount[0], mcount[1]);
      int64_t h = py_int(py_float_floordiv(budget, double(b_pan) * kPanelHeadroom));
      if (mt > 0 && nc_eff > 1 && h >= 2) {
        int64_t const m_bytes = mt * a_pan + py_ceil_div(mt, grp) * nc_eff * b_pan;
        int64_t const ng = py_ceil_div(nc_eff, h);
        h = py_ceil_div(nc_eff, ng);
        int64_t const n_bytes = ng * mt * a_pan + nc_eff * b_pan;
        if (double(n_bytes) < kNgrpGain * double(m_bytes)) {
          ngrp = h;
          a_ef = (wgrad_nd && (mt * a_pan + nc_eff * b_pan) * 2 <= limits.l2_bytes) ? 0 : 1;
          b_el = 1;
          a_res = 0;
          b_ef = 0;
        }
      }
    }

    // (3) Tail.
    int64_t const r = units % pairs;
    split = 2;
    int64_t ns = 0;
    dkn = 0;
    if (dgrad && 0 < r && 4 * r <= pairs) {
      split = 4;
      ns = r / 2 + 1;
      dkn = (kt >= kDknMinKtiles && !deterministic) ? 1 : 0;
      if (dkn)
        split = 8;
    } else if (2 * r <= pairs) {
      ns = 2 * (r + 2) <= pairs ? r + 2 : r;
    }
    auto min_nonzero_units = [&]() -> int64_t {
      int64_t best_u = -1;
      for (int dd = 0; dd < 2; ++dd) {
        int64_t const u = mcount[dd] * nc_eff;
        if (u && (best_u < 0 || u < best_u))
          best_u = u;
      }
      return best_u < 0 ? 0 : best_u;
    };
    auto min_kcount_with_units = [&]() -> int64_t {
      int64_t best_k = -1;
      for (int dd = 0; dd < 2; ++dd) {
        if (mcount[dd] && (best_k < 0 || kcount[dd] < best_k))
          best_k = kcount[dd];
      }
      return best_k < 0 ? 0 : best_k;
    };
    if (!dgrad && min_nonzero_units() >= kLongListWaves * pairs)
      ns = std::max<int64_t>(ns, pairs / 2);
    if (!dgrad && !det_wgrad && id_k == 0 && r > 0 && min_kcount_with_units() >= 2 &&
        std::ceil(double(4 * units) / double(pairs)) / 4.0 + kQuarterMargin <
            std::ceil(double(2 * units) / double(pairs)) / 2.0) {
      split = 4;
      ns = r / 2 + 1;
      dkn = 1;
    }
    kpc = 0;
    if (!dgrad && !det_wgrad) {
      int64_t const kmin = id_k == 0 ? min_kcount_with_units() : kt;
      int64_t const ns_k = std::max<int64_t>(py_ceil_div(r, 2), pairs / 2);
      int64_t const s_k = kmin >= 3 * kKpcMinKtiles ? 3 : (kmin >= 2 * kKpcMinKtiles ? 2 : 0);
      if (s_k >= 2) {
        split = s_k;
        ns = ns_k;
        dkn = 0;
        kpc = 1;
      }
    }
    ns0 = mcount[0] ? ns : 0;
    ns1 = mcount[1] ? ns : 0;
    if (half_flag && !dgrad && !det_wgrad && id_k != 0) {
      int64_t const p0 = floor_div(int64_t(limits.n_sms) - limits.sms_die1, 2);
      int64_t const p1 = floor_div(int64_t(limits.sms_die1), 2);
      int64_t const P = (p0 > 0 && p1 > 0) ? (p0 + p1) : pairs;
      if (P > 0 && (units < kSmartTailMaxWaves * P || kt <= kSmartTailMaxKtiles)) {
        int64_t const wf = units / P;
        int64_t const rem = units % P;
        if (rem == 0) {
          ns0 = 0;
          ns1 = 0;
          split = 2;
          dkn = 0;
          kpc = 0;
        } else {
          int64_t best_num = 1, best_den = 1, best_s = 0;
          for (int64_t sc : {2, 3, 4}) {
            if (kt >= sc * kMinSplitKtiles) {
              int64_t const w_num = py_ceil_div(sc * rem, P);
              if (50 * w_num * best_den + 3 * sc * best_den < 50 * best_num * sc) {
                best_num = w_num;
                best_den = sc;
                best_s = sc;
              }
            }
          }
          if (best_s == 0) {
            ns0 = 0;
            ns1 = 0;
            split = 2;
            dkn = 0;
            kpc = 0;
          } else {
            split = best_s;
            dkn = 0;
            kpc = 1;
            if (p0 > 0 && p1 > 0 && mcount[0] > 0 && mcount[1] > 0) {
              int64_t const u0 = mcount[0] * nc_eff, u1 = mcount[1] * nc_eff;
              ns0 =
                  std::clamp<int64_t>(u0 - wf * p0, 0, std::min<int64_t>(u0, kMaxMailboxTailUnits));
              ns1 =
                  std::clamp<int64_t>(u1 - wf * p1, 0, std::min<int64_t>(u1, kMaxMailboxTailUnits));
            } else {
              ns0 = mcount[0] ? std::min<int64_t>(rem, kMaxMailboxTailUnits) : 0;
              ns1 = mcount[1] ? std::min<int64_t>(rem, kMaxMailboxTailUnits) : 0;
            }
          }
        }
      }
    }
    items = 0;
    for (int dd = 0; dd < 2; ++dd) {
      int64_t const u = mcount[dd] * nc_eff;
      items += u + (split - 1) * std::min(u, dd == 0 ? ns0 : ns1);
    }
    if (id_k == 0 && !det_wgrad)
      items = std::max<int64_t>(items, (mcount[0] + mcount[1]) * nc_eff + 3 * 2 * pairs);
    return items <= kMaxItems;
  };

  if (use_half && !compute_layout_and_tail(true))
    use_half = false;
  if (!use_half && !compute_layout_and_tail(false)) {
    throw std::invalid_argument("too many work items (" + std::to_string(items) + " > " +
                                std::to_string(kMaxItems) + "): M " + std::to_string(M) + " N " +
                                std::to_string(N) + " K " + std::to_string(K));
  }
  int const c_ef = dgrad ? 1 : 0;
  int const pace = dgrad ? 1 : 0;
  int const wgrad_ef = (!dgrad && !det_wgrad && id_k != 0 && (a_res != 0 || b_el != 0)) ? 1 : 0;

  Bf16Plan plan;
  plan.owner_mode = owner_mode;
  plan.meta.assign(kMetaIntsP, 0);
  int32_t *meta = plan.meta.data();
  meta[kIdM] = id_m;
  meta[kIdK] = id_k;
  meta[kNumNUnits] = int32_t(nc_eff);
  meta[kMGroup] = int32_t(grp);
  meta[kTail0] = int32_t(ns0);
  meta[kTail1] = int32_t(ns1);
  meta[kBEvictFirst] = b_ef;
  meta[kAEvictLast] = a_res;
  meta[kNumSms] = limits.n_sms;
  meta[kCEvictFirst] = c_ef;
  meta[kSplit] = int32_t(split);
  meta[kPace] = pace;
  meta[kKPartTail] = dkn;
  meta[kNGroup] = int32_t(ngrp);
  meta[kAEvictFirst] = a_ef;
  meta[kBEvictLast] = b_el;
  meta[kKPieceTail] = kpc;
  meta[kMCount0] = int32_t(mcount[0]);
  meta[kMCount1] = int32_t(mcount[1]);
  meta[kKCount0] = int32_t(kcount[0]);
  meta[kKCount1] = int32_t(kcount[1]);
  meta[kDeterministic] = deterministic ? 1 : 0;
  meta[kHalfUnit] = use_half ? 1 : 0;
  meta[kWgradEvictFirst] = wgrad_ef;
  int off = kMetaListsP;
  struct ListSpec {
    int key;
    std::vector<int64_t> const *list;
    bool stored;
  } const specs[4] = {{kMOffset0, &m_lists[0], id_m == 0},
                      {kMOffset1, &m_lists[1], id_m == 0},
                      {kKOffset0, &k_lists[0], id_k == 0},
                      {kKOffset1, &k_lists[1], id_k == 0}};
  for (ListSpec const &spec : specs) {
    meta[spec.key] = off;
    if (spec.stored) {
      int const n = int(spec.list->size());
      if (off + n > kMetaIntsP) {
        throw std::invalid_argument("tile lists do not fit the plan (" + std::to_string(off + n) +
                                    " > " + std::to_string(kMetaIntsP) + "): M " +
                                    std::to_string(M) + " N " + std::to_string(N) + " K " +
                                    std::to_string(K));
      }
      for (int i = 0; i < n; ++i)
        meta[off + i] = int32_t((*spec.list)[i]);
      off += n;
    }
  }
  plan.meta_used = off;

  // kernel_items (make_schedule's re-cut of short wgrad lists included)
  {
    bool const wgrad = !dgrad;
    bool const kpc_on = wgrad && meta[kKPieceTail] != 0;
    int const sp = meta[kSplit];
    int64_t sp_eff = kpc_on ? std::min<int64_t>(std::max<int64_t>(sp, 2), kMaxKPiecesP)
                            : ((sp == 4 || sp == 8) ? sp : 2);
    int64_t const p0 = floor_div(int64_t(meta[kNumSms]) - limits.sms_die1, 2),
                  p1 = floor_div(int64_t(limits.sms_die1), 2);
    int64_t const u[2] = {int64_t(meta[kMCount0]) * meta[kNumNUnits],
                          int64_t(meta[kMCount1]) * meta[kNumNUnits]};
    int64_t nsv[2] = {meta[kTail0], meta[kTail1]};
    if (wgrad && meta[kDeterministic] == 0 && meta[kIdK] == 0 && p0 > 0 && p1 > 0 &&
        std::min(meta[kKCount0], meta[kKCount1]) > 0 &&
        std::min(meta[kMCount0], meta[kMCount1]) > 0 &&
        (u[0] < kShortListUnitsPerCluster * p0 || u[1] < kShortListUnitsPerCluster * p1)) {
      nsv[0] = u[0] % p0;
      nsv[1] = u[1] % p1;
      sp_eff = 4;
    }
    int64_t kitems = 0;
    for (int dd = 0; dd < 2; ++dd)
      kitems += u[dd] + (sp_eff - 1) * std::min(u[dd], nsv[dd]);
    plan.kernel_items = int(kitems);
  }
  // scratch_ints (dgrad K-split cells, or deterministic two-die K-split wgrad cells)
  if (dgrad && meta[kKPartTail]) {
    int64_t const tail0 = std::min<int64_t>(meta[kTail0], int64_t(meta[kMCount0]) * nc);
    int64_t const tail1 = std::min<int64_t>(meta[kTail1], int64_t(meta[kMCount1]) * nc);
    int64_t const ncells = (tail0 + tail1) * kCellsPerTailUnit;
    if (2 * ncells > kMaxDgradFlagIntsP)
      throw std::invalid_argument("too many dgrad K-split cells (" + std::to_string(ncells) + ")");
    plan.scratch_ints = kScratchFlagIntsP + ncells * (meta[kSplit] / 2) * kScratchCellFloatsP;
  } else if (det_wgrad && id_k == 0 && kcount[0] > 0 && kcount[1] > 0) {
    int64_t const ncells = py_ceil_div(M, 128) * py_ceil_div(N, 128);
    plan.scratch_ints = kScratchFlagIntsP + ncells * kScratchCellFloatsP;
  }
  meta[kClc] = 1;
  return plan;
}

} // namespace minimax::training::ops::gemm
