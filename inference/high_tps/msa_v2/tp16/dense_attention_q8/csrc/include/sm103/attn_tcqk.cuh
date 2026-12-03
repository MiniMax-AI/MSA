// Native tcgen05 QK/PV composition: canonical producer-packed K (one retired 128-key stage) allows paired-item
// QK/PV. The upper V slab is retired through Split -> OReady before OWNER reuses it.
constexpr int kATcKStages = 1;
constexpr uint32_t kATcKBytes = 2 * kChunkKeys * kD;
constexpr uint32_t kATcKOff = kAQ8Off + kAQ8Bytes;
static_assert(kATcKOff + kATcKBytes <= kAP8XOff,
              "canonical K must be disjoint from P/V staging");

// ---- Blackwell tcgen05 helpers ---------------------------------------------------------------
// M64N128K32 E4M3 QK with canonical unswizzled Major-K core matrices.
__device__ __forceinline__ bool elect_one_sync() {
  uint32_t elected = 0;
  asm volatile("{\n\t.reg .pred p;\n\telect.sync _|p, %1;\n\t@p mov.u32 %0, 1;\n\t}"
               : "+r"(elected) : "r"(0xffffffffu));
  return elected != 0;
}

__device__ __forceinline__ uint64_t tc_smem_desc_kmajor(uint32_t smem_addr) {
  const uint64_t start = uint64_t((smem_addr & 0x3ffffu) >> 4);
  const uint64_t leading = uint64_t(1024u >> 4) << 16;
  const uint64_t stride = uint64_t(128u >> 4) << 32;
  return start | leading | stride | (1ull << 46);
}

__device__ __forceinline__ void tc_mma_f8_m64n128(uint32_t tmem_c, uint64_t desc_a,
                                                  uint64_t desc_b, bool accumulate) {
  constexpr uint32_t idesc = (1u << 4) | ((128u >> 3) << 17) | ((64u >> 4) << 24);
  const uint32_t acc = accumulate ? 1u : 0u;
  if (elect_one_sync()) {
    asm volatile(
        "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, {%5,%6,%7,%8}, p;\n\t}"
        :: "r"(tmem_c), "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(acc),
           "r"(0u), "r"(0u), "r"(0u), "r"(0u));
  }
}

__device__ __forceinline__ void tc_wait_ld() {
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}

// Each of eight score warps owns a 16-row x 64-key half tile.
__device__ __forceinline__ void tc_ld_16x256b_x8(uint32_t addr, uint32_t (&v)[32]) {
  asm volatile("tcgen05.ld.sync.aligned.16x256b.x8.b32 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];"
    : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]),
      "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7]),
      "=r"(v[8]), "=r"(v[9]), "=r"(v[10]), "=r"(v[11]),
      "=r"(v[12]), "=r"(v[13]), "=r"(v[14]), "=r"(v[15]),
      "=r"(v[16]), "=r"(v[17]), "=r"(v[18]), "=r"(v[19]),
      "=r"(v[20]), "=r"(v[21]), "=r"(v[22]), "=r"(v[23]),
      "=r"(v[24]), "=r"(v[25]), "=r"(v[26]), "=r"(v[27]),
      "=r"(v[28]), "=r"(v[29]), "=r"(v[30]), "=r"(v[31])
    : "r"(addr));
}

__device__ __forceinline__ void produce_attn_native(const DenseArgs& a, Producer& prod, uint8_t* smem, uint8_t* arena,
                                             uint32_t tc_k_ready, uint32_t tc_k_empty, uint32_t epoch, int cta) {
  const int past = past_of(a);
  const SplitRange r = split_range(past, cta);
  const int nchunks = split_chunks(r);
  const int ptid = prod.ptid;
  const int max_row = past + kQ - 1;   // rows beyond the appended window are not read
  const auto handoff = [&]() {
    if (ptid == 0) Counter::at(arena, kCntQkReady).spin(uint32_t(kProjHeads) * epoch);
    producer_sync();                                                       // acquire visible to all producers
    // Full rendezvous (barrier 4 sync, not arrive): the packers' canonical K stage [16384, 49152) and the consumers'
    // Q image [0, 16384) alias the PROJ activation stage [0, 57472) that op_proj's consumers read up to their own
    // barrier-4 arrival, so no producer write may start before every consumer has left op_proj / op_qkfin.
    asm volatile("barrier.cta.sync 4, %0;" :: "n"(kBlock) : "memory");
  };
  const auto issue = [&](int j, bool streaming_pair) {
    const int blk_last = min(r.blk_begin + kKvPanels * (j + 1), r.blk_end) - 1;   // last valid block of the chunk
    const uint32_t item = prod.item;
    const uint32_t slot = item & (kRingSlots - 1);
    const uint32_t full = prod.ring.full_s + slot * 8;
    const uint32_t dst0 = prod.ring.ring_s + slot * kRingSlotBytes;
    prod.wait_empty();
    if (ptid == 0) mbar_arrive_expect_tx(full, kKvItemTxBytes);
    else if (streaming_pair) {
      if (ptid == 32) mbar_arrive_count(full, 3);
    } else if ((ptid & 31) == 0) mbar_arrive(full);
    if (ptid < 2 * kKvPanels) {   // 16 panel issuers: 0..7 K panels, 8..15 V panels
      const int p = ptid & 7;
      const bool isv = ptid >= kKvPanels;
      int blk = r.blk_begin + kKvPanels * j + p;
      if (blk > blk_last) blk = blk_last;                 // beyond the range: finite duplicate bytes (masked)
      const uint8_t* cache = isv ? a.v_cache : a.k_cache;
      const uint32_t dst = dst0 + (isv ? kKvVOff : 0u) + uint32_t(p) * kKvPanelStride;
      const int row0 = blk * kKvBlock;
      if (row0 + kKvBlock - 1 <= max_row) {
        bulk_g2s_hint(dst, cache + size_t(row0) * kD, kKvPanelBytes, full, prod.policy);
      } else {
#pragma unroll 1
        for (int rr = 0; rr < kKvBlock; ++rr) {
          const int row = min(row0 + rr, max_row);
          bulk_g2s_hint(dst + uint32_t(rr) * kD, cache + size_t(row) * kD, kD, full, prod.policy);
        }
      }
    }
    ++prod.item;
  };
  const auto pack_k = [&](int j, uint32_t item) {
    const uint32_t src_slot = item & (kRingSlots - 1);
    mbar_wait(prod.ring.full_s + src_slot * 8u, (item >> 2) & 1u);
    const uint32_t kv_s = prod.ring.ring_s + src_slot * kRingSlotBytes;
    const bool has_second = 2 * j + 1 < nchunks;
    const uint32_t item1 = item + 1u, slot1 = item1 & (kRingSlots - 1);
    if (has_second) mbar_wait(prod.ring.full_s + slot1 * 8u, (item1 >> 2) & 1u);
    const uint32_t kv_s1 = has_second ? prod.ring.ring_s + slot1 * kRingSlotBytes : kv_s;
    const uint32_t stage = uint32_t(j & (kATcKStages - 1));
    // QK commit completion retires the only async readers of this K stage.
    // Every generic writer observes that release before reusing its bytes.
    mbar_wait(tc_k_empty + stage * 8u, uint32_t(j & 1) ^ 1u);
    const uint32_t dst_s = smem_u32(smem + kATcKOff + stage * kATcKBytes);
    for (int w = ptid - 64; w < 2 * kChunkKeys * (kD / 16); w += 64) {
      // Consecutive lanes own consecutive 16-byte canonical records.
      // Panel stride 2064 maps each eight-lane source cohort across all 32 banks.
      const int tc_key = w & 127, d = (w / 128) * 16;
      const int tc_kh = (tc_key & 63) >> 5, rem = tc_key & 31;
      const int tc_nt = rem >> 3, q = rem & 7, NT = 4 * tc_kh + tc_nt;
      const int panel = kv_panel_of(NT, q);
      const uint32_t dst = dst_s + uint32_t(w) * 16u;
      sts_128(dst, lds_128((tc_key < 64 ? kv_s : kv_s1) + uint32_t(panel) * kKvPanelStride + uint32_t(NT * kD + d)));
    }
    // Every generic K writer crosses into the tcgen05 async proxy before the producer-group publication.
    fence_proxy_async();
    asm volatile("barrier.cta.sync 10, 64;" ::: "memory");
    if (ptid == 64) mbar_arrive(tc_k_ready + uint32_t(j & (kATcKStages - 1)) * 8u);
  };

  // Fill history-only ring items before QKFIN, as usual, but do not generically write the canonical-K
  // scratch until the handoff proves that every PROJ/QKFIN reader of the aliased op scratch has finished.
  // Publishing stage 0 then lets subsequent producer packing overlap the consumers' tcgen/softmax/PV pipeline.
  const uint32_t first_item = prod.item;
  int prefetched = 0;
#pragma unroll 1
  for (; prefetched < nchunks && prefetched < kRingSlots; ++prefetched) {
    const int blk_last = min(r.blk_begin + kKvPanels * (prefetched + 1), r.blk_end) - 1;
    const bool needs_current = int64_t(blk_last + 1) * kKvBlock > int64_t(past);
    if (needs_current) break;
    issue(prefetched, false);
  }
#pragma unroll 1
  handoff();
  if (ptid < 64) {
    // Two loader warps keep the four panel slots full independently of K packing.
#pragma unroll 1
    for (int j = prefetched; j < nchunks; ++j) issue(j, true);
  } else {
    // Two packer warps consume full panel slots and publish canonical K stages.
#pragma unroll 1
    for (int j = 0; j < (nchunks + 1) / 2; ++j) pack_k(j, first_item + uint32_t(2 * j));
  }
  // Restore the common ring sequence before every subsequent producer role.
  producer_sync();
  prod.item = first_item + uint32_t(nchunks);
}
