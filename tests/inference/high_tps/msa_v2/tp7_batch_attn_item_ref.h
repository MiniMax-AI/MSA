#pragma once
// The item-numerics reference of the multi-request attention: request / selection generation for
// the TopK shapes, the per-arm partition (T: token tiles in list order; Ut: union tiles in
// first-appearance order), the segment ranges, and a reference of the item numerics (S exact, exp2
// / log2 in double, the item's quantization points: E4M3 P, FP32 O_s and BF16 segment outputs, the
// FP32 merge state, the output rounded to bf16 once). Plain C++17 (no CUDA), used by tp7_batch_attn_item_ref_driver.cpp and its
// self-test tp7_batch_attn_item_ref_check.cpp.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace item_ref {

constexpr int kHeadsMax = 19, kTok = 8, kBlockRows = 16, kTileBlocks = 8, kSelMax = 128,
              kKDim = 256, kVDim = 192, kRope = 64;
constexpr int kTokTilesMax = kSelMax / kTileBlocks;
constexpr int kPageBlocks = 32;

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 0x632BE59BD9B4E019ull) {}
  uint64_t next() {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  uint32_t u32() { return uint32_t(next() >> 32); }
  int below(int n) { return int(next() % uint64_t(n)); }
  double unit() { return double(next() >> 11) * (1.0 / 9007199254740992.0); }
};

// ---- number formats ----
inline float e4m3_val(uint8_t b) {
  const int s = b >> 7, e = (b >> 3) & 15, m = b & 7;
  float v;
  if (e == 0)
    v = std::ldexp(float(m) / 8.f, -6);
  else if (e == 15 && m == 7)
    v = NAN;
  else
    v = std::ldexp(1.f + float(m) / 8.f, e - 7);
  return s ? -v : v;
}
// Round-to-nearest-even E4M3 value of a non-negative finite x, saturating at 448
// (cvt.rn.satfinite).
inline double e4m3_rn(double x) {
  if (!(x > 0.0))
    return 0.0;
  if (x >= 448.0)
    return 448.0;
  int e = int(std::floor(std::log2(x)));
  if (e < -6)
    e = -6;
  const double step = std::ldexp(1.0, e - 3);
  const double q = std::nearbyint(x / step); // default rounding mode: nearest-even
  return std::min(448.0, q * step);
}
inline uint16_t bf16_bits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7fffffffu) > 0x7f800000u)
    return uint16_t((u >> 16) | 0x40);
  u += 0x7fffu + ((u >> 16) & 1u);
  return uint16_t(u >> 16);
}
inline float bf16_val(uint16_t b) {
  const uint32_t u = uint32_t(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
inline float bf16_rn(float f) { return bf16_val(bf16_bits(f)); }
// A random finite E4M3 code with the exponent field in [emin, emax] (both signs).
inline uint8_t rand_code(Rng &r, int emin, int emax) {
  const int e = emin + r.below(emax - emin + 1), m = r.below(8), s = r.below(2);
  uint8_t c = uint8_t((s << 7) | (e << 3) | m);
  if ((c & 0x7f) == 0x7f)
    c ^= 1;
  return c;
}
// Small-integer codes (0, +-1, +-2, +-3, +-4, +-6, +-8): every sum of products of two of them is
// exact in FP32.
inline uint8_t small_code(Rng &r) {
  static const uint8_t t[] = {0x00, 0x38, 0xB8, 0x40, 0xC0, 0x44, 0xC4,
                              0x48, 0xC8, 0x4C, 0xCC, 0x50, 0xD0};
  return t[r.below(13)];
}

// ---- requests and selection shapes ----
enum class Shape { synthetic, clustered, overlap, disjoint, ownermajor };
inline const char *shape_name(Shape s) {
  switch (s) {
  case Shape::synthetic:
    return "synthetic";
  case Shape::clustered:
    return "clustered";
  case Shape::overlap:
    return "overlap";
  case Shape::disjoint:
    return "disjoint";
  default:
    return "ownermajor";
  }
}
inline bool parse_shape(const std::string &n, Shape &s) {
  for (Shape x :
       {Shape::synthetic, Shape::clustered, Shape::overlap, Shape::disjoint, Shape::ownermajor})
    if (n == shape_name(x)) {
      s = x;
      return true;
    }
  return false;
}

struct Batch {
  int B = 0, N = 0;
  std::vector<int> past; // [B]
  std::vector<int> nsel; // [N]
  std::vector<int> sel;  // [N][kSelMax]
  int blocks_of(int b) const { return (past[b] + kTok + kBlockRows - 1) / kBlockRows; }
};

// past_b = ctx_b - 8 - u_b, u_b uniform in [0, 511] (past mod 16 takes every residue).
inline std::vector<int> make_past(const std::vector<int> &ctx, Rng &r) {
  std::vector<int> p(ctx.size());
  for (size_t b = 0; b < ctx.size(); ++b)
    p[b] = std::max(0, ctx[b] - kTok - r.below(512));
  return p;
}

// Distinct uniform sample of k values from [0, n) (k <= n), in random order.
inline std::vector<int> sample_distinct(int n, int k, Rng &r) {
  std::vector<int> out;
  out.reserve(size_t(k));
  if (k * 4 >= n) {
    std::vector<int> all(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i)
      all[size_t(i)] = i;
    for (int i = 0; i < k; ++i) {
      const int j = i + r.below(n - i);
      std::swap(all[size_t(i)], all[size_t(j)]);
      out.push_back(all[size_t(i)]);
    }
  } else {
    while (int(out.size()) < k) {
      const int v = r.below(n);
      if (std::find(out.begin(), out.end(), v) == out.end())
        out.push_back(v);
    }
  }
  return out;
}
inline void shuffle(std::vector<int> &v, Rng &r) {
  for (size_t i = v.size(); i > 1; --i)
    std::swap(v[i - 1], v[size_t(r.below(int(i)))]);
}

// Selection lists of every token: n_sel = min(128, local block + 1) entries, the local block last;
// the history entries follow the shape. Lists are not sorted (ownermajor: the selection record's
// owner-major order).
inline Batch make_batch(const std::vector<int> &past, Shape shape, Rng &r) {
  Batch bt;
  bt.B = int(past.size());
  bt.N = bt.B * kTok;
  bt.past = past;
  bt.nsel.assign(size_t(bt.N), 0);
  bt.sel.assign(size_t(bt.N) * kSelMax, -1);
  for (int b = 0; b < bt.B; ++b) {
    std::vector<int> prev;
    const int lb0 = past[b] >> 4;
    std::vector<int> base = sample_distinct(std::max(lb0, 1), std::min(lb0, kSelMax - 1), r);
    std::vector<int> perm;
    if (shape == Shape::disjoint) {
      perm.resize(size_t(std::max(lb0, 1)));
      for (int i = 0; i < int(perm.size()); ++i)
        perm[size_t(i)] = i;
      shuffle(perm, r);
    }
    for (int j = 0; j < kTok; ++j) {
      const int tok = b * kTok + j, lb = (past[b] + j) >> 4; // local block of the token
      const int nh = std::min(lb, kSelMax - 1);              // history entries
      std::vector<int> h;
      if (nh == lb) { // every history block
        h.resize(size_t(lb));
        for (int i = 0; i < lb; ++i)
          h[size_t(i)] = i;
        shuffle(h, r);
      } else {
        switch (shape) {
        case Shape::synthetic:
        case Shape::ownermajor:
          h = sample_distinct(lb, nh, r);
          break;
        case Shape::clustered: { // about 97 % of the request's base set, the rest fresh (u
                                 // about 1.2)
          for (int v : base)
            if (v < lb && int(h.size()) < nh && r.below(32) != 0)
              h.push_back(v);
          while (int(h.size()) < nh) {
            const int v = r.below(lb);
            if (std::find(h.begin(), h.end(), v) == h.end())
              h.push_back(v);
          }
          shuffle(h, r);
          break;
        }
        case Shape::overlap: { // half of the previous token's history, the rest fresh
          if (j == 0) {
            h = sample_distinct(lb, nh, r);
          } else {
            std::vector<int> p = prev;
            shuffle(p, r);
            for (int v : p)
              if (v < lb && int(h.size()) < nh / 2)
                h.push_back(v);
            while (int(h.size()) < nh) {
              const int v = r.below(lb);
              if (std::find(h.begin(), h.end(), v) == h.end())
                h.push_back(v);
            }
            shuffle(h, r);
          }
          break;
        }
        case Shape::disjoint: { // token j takes perm[j nh ..] (wrapping when the history is shorter
                                // than 8 nh)
          const int n = int(perm.size());
          for (int i = 0; int(h.size()) < nh && i < n; ++i) {
            const int v = perm[size_t((j * nh + i) % n)];
            if (v < lb && std::find(h.begin(), h.end(), v) == h.end())
              h.push_back(v);
          }
          while (int(h.size()) < nh) {
            const int v = r.below(lb);
            if (std::find(h.begin(), h.end(), v) == h.end())
              h.push_back(v);
          }
          break;
        }
        }
      }
      if (shape == Shape::ownermajor)
        std::sort(h.begin(), h.end(), [](int x, int y) {
          return (x & 7) != (y & 7) ? (x & 7) < (y & 7) : (x >> 3) < (y >> 3);
        });
      prev = h;
      h.push_back(lb);
      bt.nsel[size_t(tok)] = int(h.size());
      for (size_t i = 0; i < h.size(); ++i)
        bt.sel[size_t(tok) * kSelMax + i] = h[i];
    }
  }
  return bt;
}

// ---- partitions ----
struct TileEnt {
  int blk;
  uint32_t mask;
};
// The union of request b's lists in first-appearance order (token 0..7, list order), with the token
// masks.
inline std::vector<TileEnt> union_of(const Batch &bt, int b) {
  std::vector<TileEnt> u;
  for (int j = 0; j < kTok; ++j) {
    const int tok = b * kTok + j;
    for (int i = 0; i < bt.nsel[size_t(tok)]; ++i) {
      const int blk = bt.sel[size_t(tok) * kSelMax + i];
      auto it = std::find_if(u.begin(), u.end(), [&](const TileEnt &e) { return e.blk == blk; });
      if (it == u.end())
        u.push_back(TileEnt{blk, 1u << j});
      else
        it->mask |= 1u << j;
    }
  }
  return u;
}
// Mean union inflation u = |union| / 128 over the requests (the history part; 1 = identical lists).
inline double union_inflation(const Batch &bt) {
  double s = 0.0;
  for (int b = 0; b < bt.B; ++b)
    s += double(union_of(bt, b).size()) / double(kSelMax);
  return s / bt.B;
}
// Tile range [t0, t1) of segment g of G over ntiles tiles: T (fixed 16 / G tiles per segment) or Ut
// (floor split).
inline void seg_range(bool uarm, int ntiles, int g, int G, int &t0, int &t1) {
  if (uarm) {
    t0 = int((long long)g * ntiles / G);
    t1 = int((long long)(g + 1) * ntiles / G);
  } else {
    const int tps = kTokTilesMax / G;
    t0 = std::min(g * tps, ntiles);
    t1 = std::min((g + 1) * tps, ntiles);
  }
}

// ---- reference of the item numerics ----
struct Inputs {
  const Batch *bt;
  int heads;
  float c;
  const std::vector<uint8_t> *q8; // [N][19][256]
  const std::vector<uint8_t> *k8; // [N][256]
  // logical K row (request b, position pos < past_b): 256 codes
  const uint8_t *(*krow)(const void *ctx, int b, int pos);
  const void *kctx;
};
struct MergeState {
  float M = -INFINITY, W = 0.f;
};
// One record (lse, O) into the state; returns the coefficients (a, b) of acc = fma(b, O, RN(acc
// a)).
inline void merge_step(MergeState &st, float lse, float &a, float &b) {
  if (lse == -INFINITY) {
    a = 1.f;
    b = 0.f;
    return;
  }
  if (st.M == -INFINITY) {
    st.M = lse;
    st.W = 1.f;
    a = 0.f;
    b = 1.f;
    return;
  }
  const float Mn = std::max(st.M, lse);
  a = st.M == Mn ? 1.f : float(std::exp2(double(st.M - Mn)));
  b = lse == Mn ? 1.f : float(std::exp2(double(lse - Mn)));
  st.W = st.W * a + b;
  st.M = Mn;
}
inline float merged_lse(const MergeState &st) {
  return st.W > 0.f ? float(double(st.M) + std::log2(double(st.W))) : -INFINITY;
}

struct Output {
  std::vector<float> o;   // [N][19][192] (bf16 values)
  std::vector<float> lse; // [N][19]
};

// K row of key position pos of request b as seen by the item: history from the pool, the step's 8
// rows from K8, zero beyond (masked anyway).
inline const uint8_t *key_row(const Inputs &in, int b, int pos, const uint8_t *zero) {
  const int past = in.bt->past[size_t(b)];
  if (pos < past)
    return in.krow(in.kctx, b, pos);
  if (pos < past + kTok)
    return in.k8->data() + size_t(b * kTok + (pos - past)) * kKDim;
  return zero;
}

// The reference output of one arm and G (exp2 in double; the item's quantization points).
inline Output reference(const Inputs &in, bool uarm, int G, bool round_segment = true) {
  const Batch &bt = *in.bt;
  Output out;
  out.o.assign(size_t(bt.N) * kHeadsMax * kVDim, 0.f);
  out.lse.assign(size_t(bt.N) * kHeadsMax, -INFINITY);
  static const uint8_t zero[kKDim] = {};
  const int units = uarm ? bt.B : bt.N;
  const int ncol = uarm ? kTok * kHeadsMax : kHeadsMax;
  for (int unit = 0; unit < units; ++unit) {
    const int b = uarm ? unit : unit / kTok;
    const int past = bt.past[size_t(b)];
    std::vector<TileEnt> ents;
    if (uarm) {
      ents = union_of(bt, b);
    } else {
      for (int i = 0; i < bt.nsel[size_t(unit)]; ++i)
        ents.push_back(TileEnt{bt.sel[size_t(unit) * kSelMax + i], 1u});
    }
    const int ntiles = (int(ents.size()) + kTileBlocks - 1) / kTileBlocks;
    std::vector<MergeState> segst(size_t(G) * ncol);
    std::vector<float> segacc(size_t(G) * ncol * kVDim, 0.f);
    std::vector<float> seglse(size_t(G) * ncol, -INFINITY), sego(size_t(G) * ncol * kVDim, 0.f);
    for (int g = 0; g < G; ++g) {
      int t0, t1;
      seg_range(uarm, ntiles, g, G, t0, t1);
      for (int col = 0; col < ncol; ++col) {
        const int j = uarm ? col / kHeadsMax : unit % kTok, h = uarm ? col % kHeadsMax : col;
        if (h >= in.heads)
          continue;
        const int tok = b * kTok + j;
        const uint8_t *q = in.q8->data() + (size_t(tok) * kHeadsMax + h) * kKDim;
        MergeState st;
        std::vector<float> acc(kVDim, 0.f);
        for (int t = t0; t < t1; ++t) {
          // valid keys of the tile for this column
          std::vector<double> s;
          std::vector<const uint8_t *> rows;
          for (int e = 0; e < kTileBlocks; ++e) {
            const int idx = t * kTileBlocks + e;
            if (idx >= int(ents.size()))
              break;
            const TileEnt te = ents[size_t(idx)];
            if (uarm && !((te.mask >> j) & 1u))
              continue;
            for (int r = 0; r < kBlockRows; ++r) {
              const int pos = te.blk * kBlockRows + r;
              if (pos > past + j)
                continue;
              const uint8_t *k = key_row(in, b, pos, zero);
              double dot = 0.0;
              for (int d = 0; d < kKDim; ++d)
                dot += double(e4m3_val(q[d])) * double(e4m3_val(k[d]));
              s.push_back(dot);
              rows.push_back(k);
            }
          }
          float lse = -INFINITY, inv = 0.f;
          std::vector<double> pv(kVDim, 0.0);
          if (!s.empty()) {
            float m = -INFINITY;
            for (double x : s)
              m = std::max(m, float(x));
            const float mc = m * in.c;
            double l = 0.0;
            for (size_t i = 0; i < s.size(); ++i) {
              const float xc = float(s[i]) * in.c;
              const double p = std::exp2(double(xc - mc));
              l += p;
              const double P = e4m3_rn(p);
              for (int d = 0; d < kVDim; ++d)
                pv[size_t(d)] += P * double(e4m3_val(rows[i][kRope + d]));
            }
            if (l >= 0.5) {
              inv = float(1.0 / l);
              lse = float(double(mc) + std::log2(l));
            }
          }
          float a, bb;
          merge_step(st, lse, a, bb);
          for (int d = 0; d < kVDim; ++d) {
            const float os = float(pv[size_t(d)]) * inv;
            acc[size_t(d)] = std::fma(bb, os, (t == t0 ? 0.f : acc[size_t(d)] * a));
          }
        }
        const size_t rc = size_t(g) * ncol + col;
        seglse[rc] = merged_lse(st);
        for (int d = 0; d < kVDim; ++d) {
          const float value = st.W > 0.f ? acc[size_t(d)] / st.W : 0.f;
          sego[rc * kVDim + d] = round_segment ? bf16_rn(value) : value;
        }
      }
    }
    // the segment outputs in order (G = 1: the single output, rounded, is the result)
    for (int col = 0; col < ncol; ++col) {
      const int j = uarm ? col / kHeadsMax : unit % kTok, h = uarm ? col % kHeadsMax : col;
      if (h >= in.heads)
        continue;
      const int tok = b * kTok + j;
      float *o = &out.o[(size_t(tok) * kHeadsMax + h) * kVDim];
      if (G == 1) {
        for (int d = 0; d < kVDim; ++d)
          o[d] = bf16_rn(sego[size_t(col) * kVDim + d]);
        out.lse[size_t(tok) * kHeadsMax + h] = seglse[size_t(col)];
        continue;
      }
      MergeState st;
      std::vector<float> acc(kVDim, 0.f);
      for (int g = 0; g < G; ++g) {
        const size_t rc = size_t(g) * ncol + col;
        float a, bb;
        merge_step(st, seglse[rc], a, bb);
        if (bb == 0.f)
          continue;
        for (int d = 0; d < kVDim; ++d)
          acc[size_t(d)] = std::fma(bb, sego[rc * kVDim + d], acc[size_t(d)] * a);
      }
      for (int d = 0; d < kVDim; ++d)
        o[d] = bf16_rn(st.W > 0.f ? acc[size_t(d)] / st.W : 0.f);
      out.lse[size_t(tok) * kHeadsMax + h] = merged_lse(st);
    }
  }
  return out;
}

// The exact-softmax golden of the end-to-end gate: per (token, head) softmax over the token's
// selected keys (causal: position <= past + j) of S scaled by c (base 2, i.e. natural base with the
// scale), FP64, no quantization of P or O. The same golden for both arms (it does not depend on the
// partition).
inline Output exact_softmax(const Inputs &in) {
  const Batch &bt = *in.bt;
  Output out;
  out.o.assign(size_t(bt.N) * kHeadsMax * kVDim, 0.f);
  out.lse.assign(size_t(bt.N) * kHeadsMax, -INFINITY);
  static const uint8_t zero[kKDim] = {};
  for (int tok = 0; tok < bt.N; ++tok) {
    const int b = tok / kTok, j = tok % kTok, past = bt.past[size_t(b)];
    std::vector<const uint8_t *> rows;
    for (int i = 0; i < bt.nsel[size_t(tok)]; ++i)
      for (int r = 0; r < kBlockRows; ++r) {
        const int pos = bt.sel[size_t(tok) * kSelMax + size_t(i)] * kBlockRows + r;
        if (pos <= past + j)
          rows.push_back(key_row(in, b, pos, zero));
      }
    for (int h = 0; h < in.heads; ++h) {
      const uint8_t *q = in.q8->data() + (size_t(tok) * kHeadsMax + h) * kKDim;
      std::vector<double> s(rows.size());
      double m = -1e300;
      for (size_t i = 0; i < rows.size(); ++i) {
        double dot = 0.0;
        for (int d = 0; d < kKDim; ++d)
          dot += double(e4m3_val(q[d])) * double(e4m3_val(rows[i][d]));
        s[i] = dot * double(in.c);
        m = std::max(m, s[i]);
      }
      double l = 0.0;
      std::vector<double> o(kVDim, 0.0);
      for (size_t i = 0; i < rows.size(); ++i) {
        const double p = std::exp2(s[i] - m);
        l += p;
        for (int d = 0; d < kVDim; ++d)
          o[size_t(d)] += p * double(e4m3_val(rows[i][kRope + d]));
      }
      for (int d = 0; d < kVDim; ++d)
        out.o[(size_t(tok) * kHeadsMax + h) * kVDim + size_t(d)] = float(o[size_t(d)] / l);
      out.lse[size_t(tok) * kHeadsMax + h] = float(m + std::log2(l));
    }
  }
  return out;
}

} // namespace item_ref
