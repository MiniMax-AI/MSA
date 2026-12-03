// Host driver of the attention item-numerics reference (tp7_batch_attn_item_ref.h) for the CPU
// test of tp7_batch_attn_reference.emulate_items: reads one batch, writes the T arm's outputs.
// Input (little endian): int32 B, heads, G; int32 past[B]; int32 nsel[N]; int32 sel[N][128] (list
// order, -1 padded); float c; uint8 q8[N][19][256]; uint8 k8[N][256]; then per request b the
// uint8 history rows [past_b][256]. Output: float o[N][19][192], float lse[N][19].
#include "tp7_batch_attn_item_ref.h"

#include <cstdio>
#include <vector>

namespace {

struct History {
  std::vector<std::vector<uint8_t>> rows; // per request: [past][256]
};

const uint8_t *history_row(const void *ctx, int b, int pos) {
  const auto *h = static_cast<const History *>(ctx);
  return h->rows[size_t(b)].data() + size_t(pos) * item_ref::kKDim;
}

template <class T> bool read(FILE *f, T *dst, size_t n) {
  return std::fread(dst, sizeof(T), n, f) == n;
}

} // namespace

int main(int argc, char **argv) {
  using namespace item_ref;
  if (argc != 4)
    return 2;
  FILE *in = std::fopen(argv[1], "rb");
  if (in == nullptr)
    return 3;
  int32_t hdr[3];
  if (!read(in, hdr, 3))
    return 4;
  Batch bt;
  bt.B = hdr[0];
  bt.N = bt.B * kTok;
  const int heads = hdr[1], G = hdr[2];
  bt.past.resize(size_t(bt.B));
  bt.nsel.resize(size_t(bt.N));
  bt.sel.resize(size_t(bt.N) * kSelMax);
  if (!read(in, bt.past.data(), bt.past.size()) || !read(in, bt.nsel.data(), bt.nsel.size()) ||
      !read(in, bt.sel.data(), bt.sel.size()))
    return 5;
  float c;
  std::vector<uint8_t> q8(size_t(bt.N) * kHeadsMax * kKDim), k8(size_t(bt.N) * kKDim);
  if (!read(in, &c, 1) || !read(in, q8.data(), q8.size()) || !read(in, k8.data(), k8.size()))
    return 6;
  History hist;
  for (int b = 0; b < bt.B; ++b) {
    hist.rows.emplace_back(size_t(bt.past[size_t(b)]) * kKDim);
    if (!read(in, hist.rows.back().data(), hist.rows.back().size()))
      return 7;
  }
  std::fclose(in);
  Inputs inp{&bt, heads, c, &q8, &k8, history_row, &hist};
  const std::string form(argv[3]);
  if (form != "segment_bf16" && form != "fp32")
    return 2;
  const Output o = reference(inp, false, G, form == "segment_bf16");
  FILE *out = std::fopen(argv[2], "wb");
  if (out == nullptr)
    return 8;
  std::fwrite(o.o.data(), sizeof(float), o.o.size(), out);
  std::fwrite(o.lse.data(), sizeof(float), o.lse.size(), out);
  std::fclose(out);
  return 0;
}
