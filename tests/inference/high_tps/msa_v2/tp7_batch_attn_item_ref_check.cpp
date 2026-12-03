// Host self-test of tp7_batch_attn_item_ref.h at small sizes (plain C++17, no GPU; built and run by
// test_tp7_batch_attn_layout.py).
// Checks: selection lists (local block last, distinct, causal, n_sel), the union inflation of every
// shape, the T / Ut partitions cover every (token, entry) exactly once, the segment ranges
// partition the tiles in order, the reference's G > 1 path equals G = 1 when every tile falls in
// segment 0 (empty segments), and the reference against an unquantized FP64 softmax attention.
#include <cstdio>
#include <map>

#include "tp7_batch_attn_item_ref.h"

using namespace item_ref;

namespace {
int g_fail = 0;
void check(bool ok, const char *what) {
  if (!ok) {
    ++g_fail;
    printf("FAIL %s\n", what);
  }
}

struct Pool { // logical K rows of the requests: [b][pos][256]
  std::vector<std::vector<uint8_t>> rows;
  static const uint8_t *row(const void *ctx, int b, int pos) {
    return static_cast<const Pool *>(ctx)->rows[size_t(b)].data() + size_t(pos) * kKDim;
  }
};

void test_lists() {
  for (int ctx : {300, 4096, 131072}) {
    Rng r{uint64_t(ctx)};
    const std::vector<int> past = make_past(std::vector<int>(4, ctx), r);
    for (Shape s :
         {Shape::synthetic, Shape::clustered, Shape::overlap, Shape::disjoint, Shape::ownermajor}) {
      const Batch bt = make_batch(past, s, r);
      bool ok = true;
      for (int tok = 0; tok < bt.N; ++tok) {
        const int b = tok / kTok, j = tok % kTok, lb = (past[size_t(b)] + j) >> 4;
        const int n = bt.nsel[size_t(tok)];
        ok &= n == std::min(kSelMax, lb + 1);
        ok &= bt.sel[size_t(tok) * kSelMax + size_t(n - 1)] == lb;
        std::map<int, int> seen;
        for (int i = 0; i < n; ++i) {
          const int v = bt.sel[size_t(tok) * kSelMax + size_t(i)];
          ok &= v >= 0 && v <= lb && seen[v]++ == 0;
          ok &= i == n - 1 || v < lb;
        }
      }
      char tag[96];
      snprintf(tag, sizeof tag, "selection lists ctx %d shape %s", ctx, shape_name(s));
      check(ok, tag);
      const double u = union_inflation(bt);
      printf("  ctx %6d %-10s u = %.2f\n", ctx, shape_name(s), u);
      if (ctx == 4096 && s == Shape::synthetic)
        check(u > 1.6 && u < 2.3, "4K synthetic union inflation about 2");
      if (ctx == 131072 && s == Shape::synthetic)
        check(u > 6.0, "128K synthetic union inflation above 6");
      if (ctx == 131072 && s == Shape::disjoint)
        check(u > 7.5, "128K disjoint union inflation about 8");
      if (ctx == 131072 && s == Shape::clustered)
        check(u < 1.6, "128K clustered union inflation about 1.2");
    }
  }
}

void test_partitions() {
  Rng r(7);
  const Batch bt = make_batch(make_past(std::vector<int>(3, 20000), r), Shape::overlap, r);
  bool ok = true;
  for (int b = 0; b < bt.B; ++b) {
    const std::vector<TileEnt> u = union_of(bt, b);
    std::map<int, uint32_t> m;
    for (const TileEnt &e : u) {
      ok &= m.count(e.blk) == 0;
      m[e.blk] = e.mask;
    }
    for (int j = 0; j < kTok; ++j) {
      const int tok = b * kTok + j;
      int cnt = 0;
      for (int i = 0; i < bt.nsel[size_t(tok)]; ++i)
        ok &= ((m[bt.sel[size_t(tok) * kSelMax + size_t(i)]] >> j) & 1u) != 0;
      for (const TileEnt &e : u)
        cnt += int((e.mask >> j) & 1u);
      ok &= cnt == bt.nsel[size_t(tok)];
    }
  }
  check(ok, "union entries are distinct and carry exactly the tokens that selected them");
  ok = true;
  for (bool uarm : {false, true})
    for (int G : {1, 2, 4, 8})
      for (int nt : {0, 1, 3, 7, 16, 37, 128}) {
        if (!uarm && nt > kTokTilesMax)
          continue;
        int prev = 0;
        for (int g = 0; g < G; ++g) {
          int t0, t1;
          seg_range(uarm, nt, g, G, t0, t1);
          ok &= t0 == prev && t1 >= t0;
          prev = t1;
        }
        ok &= prev == nt;
      }
  check(ok, "segment ranges partition the tiles in order");
}

void make_inputs(const Batch &bt, Rng &r, Pool &pool, std::vector<uint8_t> &q8,
                 std::vector<uint8_t> &k8) {
  pool.rows.resize(size_t(bt.B));
  for (int b = 0; b < bt.B; ++b) {
    pool.rows[size_t(b)].resize(size_t(bt.past[size_t(b)] + 1) * kKDim);
    for (auto &c : pool.rows[size_t(b)])
      c = rand_code(r, 1, 7);
  }
  q8.resize(size_t(bt.N) * kHeadsMax * kKDim);
  for (auto &c : q8)
    c = rand_code(r, 4, 8);
  k8.resize(size_t(bt.N) * kKDim);
  for (auto &c : k8)
    c = rand_code(r, 1, 7);
}

void test_reference() {
  // short contexts: n_sel <= 32 -> with T and G = 4 every tile is in segment 0 (4 tiles per
  // segment)
  Rng r(11);
  const Batch bt = make_batch(make_past(std::vector<int>(2, 520), r), Shape::synthetic, r);
  Pool pool;
  std::vector<uint8_t> q8, k8;
  make_inputs(bt, r, pool, q8, k8);
  const Inputs in{&bt, 19, 0.25f, &q8, &k8, &Pool::row, &pool};
  const Output o1 = reference(in, false, 1), o4 = reference(in, false, 4);
  check(memcmp(o1.o.data(), o4.o.data(), o1.o.size() * 4) == 0 &&
            memcmp(o1.lse.data(), o4.lse.data(), o1.lse.size() * 4) == 0,
        "T reference: G = 4 with empty segments 1..3 equals G = 1 bitwise");
  // longer context: G changes the merge tree, the outputs stay close
  Rng r2(12);
  const Batch bt2 = make_batch(make_past(std::vector<int>(2, 4096), r2), Shape::synthetic, r2);
  Pool pool2;
  std::vector<uint8_t> q82, k82;
  make_inputs(bt2, r2, pool2, q82, k82);
  const Inputs in2{&bt2, 18, 0.25f, &q82, &k82, &Pool::row, &pool2};
  for (bool uarm : {false, true}) {
    const Output a = reference(in2, uarm, 1);
    for (int G : {2, 8}) {
      const Output b = reference(in2, uarm, G);
      double n = 0, d = 0;
      for (size_t i = 0; i < a.o.size(); ++i) {
        n += double(a.o[i] - b.o[i]) * double(a.o[i] - b.o[i]);
        d += double(a.o[i]) * double(a.o[i]);
      }
      char tag[96];
      snprintf(tag, sizeof tag, "%s reference G %d vs G 1 rel L2 %.2e <= 1e-2", uarm ? "Ut" : "T",
               G, std::sqrt(n / d));
      check(std::sqrt(n / d) <= 1e-2, tag);
      const Output fp = reference(in2, uarm, G, false);
      check(b.o != fp.o && b.lse == fp.lse, "segment rounding changes O and preserves LSE");
    }
  }
  // against an unquantized FP64 softmax over the token's whole selection (T arm, G = 1)
  const Output a = reference(in2, false, 1);
  double n = 0, d = 0;
  static const uint8_t zero[kKDim] = {};
  for (int tok = 0; tok < bt2.N; ++tok)
    for (int h = 0; h < 18; ++h) {
      const int b = tok / kTok, j = tok % kTok, past = bt2.past[size_t(b)];
      const uint8_t *q = q82.data() + (size_t(tok) * kHeadsMax + h) * kKDim;
      std::vector<double> s;
      std::vector<const uint8_t *> rows;
      for (int i = 0; i < bt2.nsel[size_t(tok)]; ++i)
        for (int rr = 0; rr < kBlockRows; ++rr) {
          const int pos = bt2.sel[size_t(tok) * kSelMax + size_t(i)] * kBlockRows + rr;
          if (pos > past + j)
            continue;
          const uint8_t *k = key_row(in2, b, pos, zero);
          double dot = 0;
          for (int dd = 0; dd < kKDim; ++dd)
            dot += double(e4m3_val(q[dd])) * double(e4m3_val(k[dd]));
          s.push_back(dot * 0.25);
          rows.push_back(k);
        }
      double m = -1e300, l = 0;
      for (double x : s)
        m = std::max(m, x);
      std::vector<double> o(kVDim, 0.0);
      for (size_t i = 0; i < s.size(); ++i) {
        const double p = std::exp2(s[i] - m);
        l += p;
        for (int dd = 0; dd < kVDim; ++dd)
          o[size_t(dd)] += p * double(e4m3_val(rows[i][kRope + dd]));
      }
      for (int dd = 0; dd < kVDim; ++dd) {
        const double want = o[size_t(dd)] / l,
                     got = a.o[(size_t(tok) * kHeadsMax + h) * kVDim + size_t(dd)];
        n += (got - want) * (got - want);
        d += want * want;
      }
    }
  printf("  reference vs unquantized FP64 softmax: rel L2 %.3e\n", std::sqrt(n / d));
  check(std::sqrt(n / d) < 5e-2,
        "reference within the E4M3-P / bf16 quantization of an exact softmax");
}
} // namespace

int main() {
  test_lists();
  test_partitions();
  test_reference();
  printf("item_ref_test: %s (%d failures)\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
  return g_fail == 0 ? 0 : 1;
}
