// CPU checks of the OPROJ / OWNER work tables and record formats of the multi-request TP7 attention
// (ia_tp7m_oproj_plan.h, the shared ABI), no GPU:
//   1. every token count N = 16 .. 512: the units of the call are covered exactly once by the CTAs'
//      canonical unit lists, for the default placement and 20 random placements; every CTA list is
//      in canonical order; the per-call arrivals of the O-image gate and the pair line;
//   2. wait-graph simulation of the pair protocol (CTAs run their unit lists in order; a kh = 0
//      unit completes once the 56 kh = 1 units of its group completed): every placement completes
//      in the canonical order; the negative control (kh = 0 before kh = 1 inside a group, both K
//      halves of a tile on one CTA) is reported as a deadlock;
//   3. the OWNER tasks 14 N are covered exactly once by the worker slots;
//   4. the RS record of the OPROJ writer (base + token x kInbox1Tok + q x 16 from a bf16 staging
//      row) decoded with rank0's OWNER read (indexer_batch_owner.cuh: inbox1_off(epoch, s, chunk,
//      token, rec), the words' low / high halves) gives back every row of the tile, the last
//      record's word 2 zero; the all-gather destinations of every owner are the eight ranks once
//      each, rank0's in the order of rank0's OWNER.
// Prints one RESULT line per section and "oproj_plan_test: PASS" / FAIL.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "ia_m3_abi.h"
#include "ia_tp7m_oproj_plan.h"

namespace op = m3ia::tp7m_oproj;
namespace ar = m3ia::arena;

namespace {
int g_fail = 0;
void check(bool ok, const char *what, int n = -1) {
  if (!ok) {
    if (g_fail < 40) {
      if (n >= 0)
        std::printf("FAIL %s (N %d)\n", what, n);
      else
        std::printf("FAIL %s\n", what);
    }
    ++g_fail;
  }
}

struct TablePlacement {
  const std::vector<int> *cta;
  int operator()(int, int grp, int tile, int kh) const {
    return (*cta)[size_t(op::unit_index(grp, tile, kh))];
  }
};

// The CTAs' unit lists of a placement (canonical order, via the header's iterator).
template <class Place> std::vector<std::vector<op::OprojUnit>> lists_of(int n, Place place) {
  std::vector<std::vector<op::OprojUnit>> l(op::kGrid);
  for (int c = 0; c < op::kGrid; ++c) {
    const auto units = op::cta_units(n, c, place);
    for (int p = units.first(); units.valid(p); p = units.next(p))
      l[size_t(c)].push_back(op::unit_at_position(p));
  }
  return l;
}

// Wait-graph simulation: true = every unit completes.
bool simulate(int n, const std::vector<std::vector<op::OprojUnit>> &l) {
  const int groups = op::oproj_groups(n);
  std::vector<int> kh1_done(size_t(groups), 0);
  std::vector<size_t> next(l.size(), 0);
  size_t remaining = 0;
  for (const auto &v : l)
    remaining += v.size();
  bool progress = true;
  while (remaining > 0 && progress) {
    progress = false;
    for (size_t c = 0; c < l.size(); ++c) {
      while (next[c] < l[c].size()) {
        const op::OprojUnit u = l[c][next[c]];
        if (u.kh == 0 && kh1_done[size_t(u.grp)] < int(op::pair_group_arrivals()))
          break; // waits for the pair line
        if (u.kh == 1)
          ++kh1_done[size_t(u.grp)];
        ++next[c];
        --remaining;
        progress = true;
      }
    }
  }
  return remaining == 0;
}

void tables() {
  std::mt19937 rng(7919u);
  int placements = 0;
  for (int n = 16; n <= 512; n += 8) {
    const int groups = op::oproj_groups(n), units = op::oproj_units(n);
    check(groups >= 1 && groups <= op::kMaxGroups && groups <= m3ia::kCounterLineWords,
          "groups fit the line words", n);
    uint32_t tok_sum = 0;
    for (int g = 0; g < groups; ++g) {
      const int nt = op::group_tokens(n, g);
      check(nt > 0 && nt % 8 == 0 && nt <= op::kGroupTokens && op::group_tok0(g) % 8 == 0,
            "group tokens: whole requests, at most one pass", n);
      tok_sum += op::o_image_group_arrivals(n, g);
    }
    check(tok_sum == uint32_t(n), "O-image arrivals per call = N (one per token)", n);
    for (int trial = 0; trial <= 20; ++trial) {
      std::vector<int> cta(static_cast<size_t>(units));
      for (int u = 0; u < units; ++u)
        cta[size_t(u)] = trial == 0 ? op::DefaultPlacement{}(n, u / 112, (u % 112) / 2, u % 2)
                                    : int(rng() % uint32_t(op::kGrid));
      if (trial == 0) // the table reproduces the default placement
        for (int u = 0; u < units; ++u)
          check(cta[size_t(u)] == int(u % op::kGrid), "default placement u mod 148", n);
      const auto l = lists_of(n, TablePlacement{&cta});
      std::vector<int> seen(size_t(units), 0);
      std::vector<int> kh1(size_t(groups), 0);
      for (int c = 0; c < op::kGrid; ++c) {
        int last = -1;
        for (const auto &u : l[size_t(c)]) {
          const int pos = op::unit_position(u.grp, u.tile, u.kh);
          check(pos > last, "a CTA's list is in canonical order", n);
          last = pos;
          check(cta[size_t(op::unit_index(u.grp, u.tile, u.kh))] == c, "a unit runs on its CTA", n);
          ++seen[size_t(op::unit_index(u.grp, u.tile, u.kh))];
          if (u.kh == 1)
            ++kh1[size_t(u.grp)];
        }
      }
      for (int u = 0; u < units; ++u)
        check(seen[size_t(u)] == 1, "every unit exactly once", n);
      for (int g = 0; g < groups; ++g)
        check(uint32_t(kh1[size_t(g)]) == op::pair_group_arrivals() &&
                  op::pair_group_arrivals() == m3ia::oproj_pair_arrivals(),
              "pair arrivals per group = 56 (ABI oproj_pair_arrivals)", n);
      check(simulate(n, l), "the pair protocol completes (canonical order)", n);
      ++placements;
    }
    // the default placement through the header's own functor
    check(simulate(n, lists_of(n, op::DefaultPlacement{})), "default placement completes", n);
  }
  std::printf("RESULT tables: %d placements x N = 16 .. 512 (default + 20 random each): %s\n",
              placements, g_fail == 0 ? "PASS" : "FAIL");
}

// Negative control: both K halves of tile j on CTA j % 148, kh = 0 first inside each group.
void negative_control() {
  const int fail0 = g_fail;
  int detected = 0, cases = 0;
  for (int n : {16, 128, 136, 512}) {
    const int units = op::oproj_units(n);
    std::vector<int> cta(static_cast<size_t>(units));
    for (int u = 0; u < units; ++u)
      cta[size_t(u)] = ((u % 112) / 2) % op::kGrid;
    auto l = lists_of(n, TablePlacement{&cta});
    check(simulate(n, l), "pair-colocated placement completes in canonical order", n);
    for (auto &v : l) // reverse the K halves inside each group: kh = 0 before kh = 1
      std::stable_sort(v.begin(), v.end(), [](const op::OprojUnit &a, const op::OprojUnit &b) {
        return a.grp != b.grp ? a.grp < b.grp : a.kh < b.kh;
      });
    ++cases;
    if (!simulate(n, l))
      ++detected;
  }
  check(detected == cases, "every reversed-order case is detected as a deadlock");
  std::printf("RESULT negative control: %d / %d reversed-order cases detected as deadlock: %s\n",
              detected, cases, g_fail == fail0 ? "PASS" : "FAIL");
}

void owner_slots() {
  const int fail0 = g_fail;
  for (int n = 16; n <= 512; n += 8) {
    const int tasks = op::owner_tasks(n);
    std::vector<int> seen(size_t(tasks), 0);
    for (int c = 0; c < op::kGrid; ++c) {
      for (int side = 0; side < 2; ++side) {
        const int s0 = side == 0 ? op::owner_prod_slot0(c) : op::owner_cons_slot0(c);
        const int G = side == 0 ? op::kOwnerProdTasks : op::kOwnerConsTasks;
        for (int k = s0; k < tasks; k += op::kOwnerRoundSlots)
          for (int i = 0; i < G && k + i < tasks; ++i)
            ++seen[size_t(k + i)];
      }
    }
    for (int k = 0; k < tasks; ++k)
      check(seen[size_t(k)] == 1, "every OWNER task exactly once", n);
  }
  std::printf("RESULT owner slots: 14 N tasks over the producer / consumer workers: %s\n",
              g_fail == fail0 ? "PASS" : "FAIL");
}

uint32_t ld32(const std::vector<uint8_t> &b, size_t off) {
  uint32_t v;
  std::memcpy(&v, b.data() + off, 4);
  return v;
}

void record_formats() {
  const int fail0 = g_fail;
  constexpr int kRecs = m3ia::kAttnRsRecPerTok, kElems = m3ia::kAttnRsRecElems;
  // the writer's view: tile j, staging row of token t = 128 bf16 rows (row r = 0x1000 j + r + 1)
  const int ntok = 9;
  std::vector<uint8_t> inbox(ar::kInbox1Tok * size_t(ntok + 2), 0);
  const size_t base_tok = 1; // the pass's first token at token 1 of the buffer
  for (uint32_t epoch : {1u, 2u}) {
    for (int rank = 1; rank < m3ia::kWorld; ++rank) {
      for (int tile = 0; tile < op::kTiles; ++tile) {
        std::fill(inbox.begin(), inbox.end(), uint8_t(0xEE));
        const int owner = op::tile_owner(tile), chunk0 = op::tile_chunk0(tile);
        check(owner * op::kTilesPerOwner + chunk0 / 2 == tile && owner < m3ia::kWorld,
              "tile -> (owner, first chunk)");
        // writer: base = inbox1_off(epoch, rank, chunk0, tok_base, 0) + t kInbox1Tok + q 16
        const size_t base = ar::inbox1_off(epoch, rank, chunk0, int(base_tok), 0) - ar::kInbox1;
        for (int t = 0; t < ntok; ++t)
          for (int q = 0; q < 2 * kRecs; ++q) {
            const int c = q / kRecs, rec = q % kRecs;
            uint16_t s[6];
            for (int e = 0; e < 6; ++e) {
              const int r = 64 * c + kElems * rec + e; // staging row (the next token's beyond 127)
              s[e] = uint16_t(r < 128 ? (0x1000 * (tile & 7) + 128 * t + r + 1) : 0xBEEF);
            }
            const uint32_t w0 = s[0] | uint32_t(s[1]) << 16, w1 = s[2] | uint32_t(s[3]) << 16;
            const uint32_t w2 = rec + 1 < kRecs ? (s[4] | uint32_t(s[5]) << 16) : 0u;
            const size_t off = base + size_t(t) * ar::kInbox1Tok + size_t(q) * 16;
            const uint32_t w[4] = {w0, w1, w2, epoch};
            std::memcpy(inbox.data() + off, w, 16);
          }
        // rank0's OWNER read (and every owner's): record rec of (source rank, chunk, token)
        for (int t = 0; t < ntok; ++t)
          for (int cp = chunk0; cp < chunk0 + 2; ++cp)
            for (int rec = 0; rec < kRecs; ++rec) {
              const size_t off =
                  ar::inbox1_off(epoch, rank, cp, int(base_tok) + t, rec) - ar::kInbox1;
              check(ld32(inbox, off + 12) == epoch, "record tag = slot epoch");
              for (int e = 0; e < kElems; ++e) {
                const int row = kElems * rec + e; // row of the 64-row chunk
                const uint32_t word = ld32(inbox, off + size_t(e >> 1) * 4);
                const uint16_t got = uint16_t((e & 1) ? word >> 16 : word & 0xffffu);
                if (row < 64) {
                  const int trow = 64 * (cp - chunk0) + row;
                  check(got == uint16_t(0x1000 * (tile & 7) + 128 * t + trow + 1),
                        "decoded row = the tile's staging row");
                } else {
                  check(got == 0, "rows 64, 65 of the last record are zero");
                }
              }
            }
      }
    }
  }
  // inbox banks and capacity
  check(ar::inbox1_off(1u, 1, 0, 0, 0) - ar::inbox1_off(0u, 1, 0, 0, 0) == ar::kInbox1Tok / 2,
        "the two inbox banks of a token");
  check(ar::inbox1_off(1u, 7, 13, m3ia::kNCap - 1, kRecs - 1) + 16 <= ar::kInbox2,
        "the last record lies inside inbox1");
  // all-gather destinations: remote 0..6 the other ranks, 7 the owner itself
  for (int rank = 0; rank < m3ia::kWorld; ++rank) {
    std::vector<int> hit(m3ia::kWorld, 0);
    for (int remote = 0; remote < m3ia::kWorld; ++remote) {
      const int peer = remote == m3ia::kWorld - 1 ? rank : remote + int(remote >= rank);
      ++hit[size_t(peer)];
      if (rank == 0) // rank0's OWNER: remote 0..6 -> ranks 1..7, 7 -> rank0
        check(peer == (remote == m3ia::kWorld - 1 ? 0 : remote + 1), "rank0 AG order");
    }
    for (int p = 0; p < m3ia::kWorld; ++p)
      check(hit[size_t(p)] == 1, "AG reaches every rank once");
  }
  check(ar::inbox2_off(1u, 7, m3ia::kNCap - 1, m3ia::kAgRecPerTok - 1) + 16 <= ar::kORec &&
            m3ia::kAgRecPerTok == 2 * op::kOwnerChunks * m3ia::kAgRecPerGroup,
        "AG records: 28 groups x 6 per owner and token, inside inbox2");
  std::printf(
      "RESULT record formats: RS writer vs rank0 OWNER read (7 sources x 56 tiles x 2 epochs), "
      "AG destinations: %s\n",
      g_fail == fail0 ? "PASS" : "FAIL");
}
} // namespace

int main() {
  tables();
  negative_control();
  owner_slots();
  record_formats();
  std::printf("oproj_plan_test: %s (%d failures)\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
  return g_fail == 0 ? 0 : 1;
}
