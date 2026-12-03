// Host check of the attention policy table (ia_tp7m_policy.h) over every token count of the
// multi-request path (N = 16 .. 512, step 8): values inside the allowed sets, one item round where
// the rule promises it, ticket increments = max(N G, 148), G at chosen B. Plain C++17:
//   built and run by test_tp7_batch_attn_layout.py against csrc/attn and csrc/common.
#include <cstdio>

#include "ia_tp7m_policy.h"

namespace pol = m3ia::tp7m_policy;

int main() {
  int fail = 0;
  for (int n = pol::kMinTokens; n <= pol::kMaxTokens; n += pol::kTokPerReq) {
    const pol::PolicyDump d = pol::policy_dump(n);
    const int g = d.item_segments;
    bool ok = pol::policy_allowed(d);
    ok &= g == 1 || n * g <= pol::kGrid;    // G > 1 only while N G fits one round
    ok &= g == 8 || n * 2 * g > pol::kGrid; // the largest such G
    ok &= pol::item_ticket_increment(n) == unsigned(n * g > pol::kGrid ? n * g : pol::kGrid);
    ok &= pol::oproj_groups(n) == (n + 127) / 128;
    if (!ok) {
      printf("FAIL N %d (G %d)\n", n, g);
      ++fail;
    }
  }
  const int anchors[][2] = {{2, 8}, {8, 2}, {9, 2}, {16, 1}, {17, 1}, {32, 1}, {33, 1}, {64, 1}};
  for (const auto &a : anchors)
    if (pol::item_segments(8 * a[0]) != a[1]) {
      printf("FAIL B %d: G %d, the policy table's %d\n", a[0], pol::item_segments(8 * a[0]), a[1]);
      ++fail;
    }
  // PROJ placement: every unit of ta = 1..3 on one CTA, at most 7 + 2 pages per CTA, tail CTAs at
  // most 4 tail units (the device's cta_units walks the same assignment: CTA c < 136 main unit c
  // then tail unit 48 + c; CTA c >= 136 tail units 4 (c - 136) ..)
  for (int ta = 1; ta <= 3; ++ta) {
    int pages[pol::kGrid] = {}, tails[pol::kGrid] = {};
    for (int u = 0; u < pol::kProjMainUnits; ++u)
      pages[u] += 7;
    for (int tu = 0; tu < 28 * ta; ++tu) {
      const int c = pol::proj_tail_cta(tu);
      const bool ok = c >= 0 && c < pol::kGrid &&
                      (c >= pol::kProjTailCta0 ? tu / pol::kProjTailPerCta == c - pol::kProjTailCta0
                                               : tu == pol::kProjTailOnTailCtas + c);
      if (!ok) {
        printf("FAIL PROJ tail unit %d (ta %d) on CTA %d\n", tu, ta, c);
        ++fail;
        continue;
      }
      pages[c] += 2;
      ++tails[c];
    }
    for (int c = 0; c < pol::kGrid; ++c)
      if (pages[c] > 9 || tails[c] > (c >= pol::kProjTailCta0 ? pol::kProjTailPerCta : 1)) {
        printf("FAIL PROJ CTA %d (ta %d): %d pages, %d tail units\n", c, ta, pages[c], tails[c]);
        ++fail;
      }
  }
  printf("policy table (B: G): ");
  for (int b = 2; b <= 64; ++b)
    if (b <= 4 || b == 8 || b == 9 || b == 16 || b == 18 || b == 19 || b == 64)
      printf("%d: %d  ", b, pol::item_segments(8 * b));
  printf("\npolicy_test: %s (%d failures)\n", fail == 0 ? "PASS" : "FAIL", fail);
  return fail != 0;
}
