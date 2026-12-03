// CPU invariants of the multi-request TP7 attention headers (no GPU): the policy table over every
// token count against the shared ABI's per-call arrival counts, the unit tables and unit -> page
// maps, and the deadlock freedom of the OPROJ K-split pair protocol for every token count and
// arbitrary unit placements. Built and run by test_tp7_batch_attn_layout.py.
#include <algorithm>
#include <cstdio>
#include <random>
#include <vector>

#include "ia_m3_abi.h"
#include "ia_tp7m_policy.h"
#include "ia_unit_layout.h"

namespace pol = m3ia::tp7m_policy;
namespace ug = m3ia::unit_geom;

namespace {
int g_fail = 0;
void check(bool ok, const char *what, int n = -1) {
  if (!ok) {
    ++g_fail;
    if (n >= 0)
      std::printf("FAIL %s (N %d)\n", what, n);
    else
      std::printf("FAIL %s\n", what);
  }
}

void policy_against_abi() {
  for (int n = pol::kMinTokens; n <= pol::kMaxTokens; n += pol::kTokPerReq) {
    const int g = pol::item_segments(n);
    check(pol::policy_allowed(pol::policy_dump(n)), "policy values inside the allowed sets", n);
    check(pol::item_ticket_increment(n) == m3ia::item_ticket_arrivals(n, g),
          "ticket increment = ABI item_ticket_arrivals", n);
    check(uint32_t(pol::item_segment_arrivals(n)) == m3ia::pv_in_arrivals(g),
          "segment arrivals = ABI pv_in_arrivals", n);
    check(g <= 8 && n * g <= m3ia::kNCap * 8, "segment records fit the PvIn slots", n);
    const int groups = pol::oproj_groups(n);
    check(groups <= m3ia::kCounterLineWords && pol::kOprojGroupTokens >= m3ia::kMinGroupTokens,
          "OPROJ token groups fit the group words of lines 58 / 59", n);
    check(groups * pol::kOprojGroupTokens >= n && (groups - 1) * pol::kOprojGroupTokens < n,
          "OPROJ groups cover the tokens", n);
  }
  check(m3ia::proj_unit_arrivals(ug::kQkMainKSplits) == uint32_t(2 * ug::kQkMainKSplits),
        "PROJ main unit arrivals per head word");
  check(m3ia::proj_unit_arrivals(pol::kProjTailKSplits) == uint32_t(2 * ug::kQkTailKSplits) &&
            pol::kProjTailKSplits == ug::kQkTailKSplits &&
            pol::kProjTailKSplits <= m3ia::kQkTailKSplitsMax,
        "PROJ tail unit arrivals per head word");
  check(m3ia::oproj_pair_arrivals() == uint32_t(ug::kWoTiles),
        "OPROJ pair arrivals = K-half-1 units per group");
  check(m3ia::kRingSlotBytes == ug::kPageBytes && m3ia::kRingSlots == int(ug::kRingSlotsUnit) &&
            ug::kScratchEnd <= m3ia::kOpScratchBytes,
        "unit pages are ring slots; the unit op scratch map fits the op scratch");
}

void unit_maps() {
  std::vector<int> cov(size_t(ug::kQkMainTiles) * ug::kQkPages, 0);
  for (int u = 0; u < ug::kQkMainUnits; ++u) {
    const ug::UnitPages up = ug::qk_main_unit(u);
    for (int p = up.page0; p < up.page0 + up.npages; ++p)
      ++cov[size_t(up.tile) * ug::kQkPages + p];
  }
  check(std::all_of(cov.begin(), cov.end(), [](int v) { return v == 1; }),
        "PROJ main units cover the QK main table once");
  for (int ta = 2; ta <= 3; ++ta) {
    std::vector<int> ct(size_t(ug::kQkTailTiles) * ug::kQkPages, 0);
    for (int u = 0; u < ug::qk_tail_units(ta); ++u) {
      const ug::UnitPages up = ug::qk_tail_unit(u);
      for (int p = up.page0; p < up.page0 + up.npages; ++p)
        ++ct[size_t(up.tile) * ug::kQkPages + p];
    }
    bool ok = true;
    for (int t = 0; t < ug::kQkTailTiles; ++t)
      for (int p = 0; p < ug::kQkPages; ++p)
        ok &= ct[size_t(t) * ug::kQkPages + p] == (t < 2 * ta ? 1 : 0);
    check(ok, "PROJ tail units cover the active tail tiles once", ta);
  }
  std::vector<int> cw(size_t(ug::kWoTiles) * ug::kWoPages, 0);
  for (int u = 0; u < ug::kWoUnitsPerGroup; ++u) {
    const ug::UnitPages up = ug::wo_unit(u);
    for (int p = up.page0; p < up.page0 + up.npages; ++p)
      ++cw[size_t(up.tile) * ug::kWoPages + p];
  }
  check(std::all_of(cw.begin(), cw.end(), [](int v) { return v == 1; }),
        "OPROJ units cover the Wo table once per group");
}

// OPROJ pair protocol: unit (grp, j, kh); a K-half-0 unit waits for the 56 K-half-1 units of its
// group, K-half-1 units never wait. Every CTA runs its units in its order; returns true when every
// unit completes (no wait cycle).
struct Unit {
  int grp, j, kh;
};
bool runs_to_end(const std::vector<std::vector<Unit>> &cta_units, int groups) {
  std::vector<size_t> next(cta_units.size(), 0);
  std::vector<int> kh1_done(size_t(groups), 0);
  size_t left = 0;
  for (const auto &v : cta_units)
    left += v.size();
  for (bool progress = true; progress && left > 0;) {
    progress = false;
    for (size_t c = 0; c < cta_units.size(); ++c)
      while (next[c] < cta_units[c].size()) {
        const Unit &u = cta_units[c][next[c]];
        if (u.kh == 0 && kh1_done[size_t(u.grp)] < ug::kWoTiles)
          break;
        if (u.kh == 1)
          ++kh1_done[size_t(u.grp)];
        ++next[c];
        --left;
        progress = true;
      }
  }
  return left == 0;
}
// Per-CTA unit order: group non-decreasing; inside a group K half 1 first (kh1_first) or K half 0.
void order_units(std::vector<Unit> &v, bool kh1_first) {
  std::stable_sort(v.begin(), v.end(), [&](const Unit &a, const Unit &b) {
    if (a.grp != b.grp)
      return a.grp < b.grp;
    return kh1_first ? a.kh > b.kh : a.kh < b.kh;
  });
}
void oproj_pair_deadlock_freedom() {
  std::mt19937 rng(7);
  bool default_ok = true, random_ok = true, negative_found = false;
  for (int n = pol::kMinTokens; n <= pol::kMaxTokens; n += pol::kTokPerReq) {
    const int groups = pol::oproj_groups(n), units = groups * ug::kWoUnitsPerGroup;
    // default placement: unit u = 112 grp + 2 j + kh on CTA u mod 148
    std::vector<std::vector<Unit>> cu(m3ia::kGrid);
    for (int u = 0; u < units; ++u) {
      const int grp = u / ug::kWoUnitsPerGroup, r = u % ug::kWoUnitsPerGroup;
      cu[size_t(u % m3ia::kGrid)].push_back(Unit{grp, r >> 1, r & 1});
    }
    for (auto &v : cu)
      order_units(v, true);
    default_ok &= runs_to_end(cu, groups);
    // any placement with the default per-CTA order (the placement may change)
    for (int trial = 0; trial < 20; ++trial) {
      std::vector<std::vector<Unit>> cr(m3ia::kGrid), cneg(m3ia::kGrid);
      for (int u = 0; u < units; ++u) {
        const int grp = u / ug::kWoUnitsPerGroup, r = u % ug::kWoUnitsPerGroup;
        const size_t c = size_t(rng() % m3ia::kGrid);
        cr[c].push_back(Unit{grp, r >> 1, r & 1});
        cneg[c].push_back(Unit{grp, r >> 1, r & 1});
      }
      for (auto &v : cr)
        order_units(v, true);
      random_ok &= runs_to_end(cr, groups);
      // negative control: K half 0 first inside a group can deadlock (the simulation must be able
      // to see it)
      for (auto &v : cneg)
        order_units(v, false);
      negative_found |= !runs_to_end(cneg, groups);
    }
  }
  check(default_ok, "OPROJ pair: the default placement completes for every N");
  check(random_ok,
        "OPROJ pair: random placements with the per-CTA order (group, K half 1 first) complete");
  check(negative_found,
        "OPROJ pair: the simulation detects the deadlock of the reversed order (negative control)");
}
} // namespace

int main() {
  policy_against_abi();
  unit_maps();
  oproj_pair_deadlock_freedom();
  std::printf("tp7_batch_attn_layout_check: %s (%d failures)\n", g_fail == 0 ? "PASS" : "FAIL",
              g_fail);
  return g_fail == 0 ? 0 : 1;
}
