#pragma once
#include "include/sm100/collective/expert_body.cuh"
#include "include/sm100/collective/op_combine_allreduce.cuh"
namespace moe_b1::kernels {
// FC2 inputs: the FC1 outputs of this token's four routes (routed_mid codes,
// routed_mid_sf scales), written by the FC1 kernel and complete once
// pdl_wait() returns, so they are read once. 60 readers place route s's bytes
// in its own B operand and its scale row. Each B operand is followed by 128
// zero bytes for the shifted N columns.
constexpr int kDownInput = kDownNativeScaleScratch + kDownPanels * 2048;
constexpr int kDownInputStride = 320;
static_assert(kDownInput % 16 == 0 && kDownInputStride >= I / 2 + 128 &&
              kDownInput + K * kDownInputStride <= kRingOffset);
static_assert(kDownInputScales + K * 4 * kMidScaleBytes <= kOvFull);
__device__ inline void prepare_routed_down_records(Context const &c, Args const &a, int role,
                                                   uint32_t sfb_base) {
  int const t = token(role), lane = c.tid & 31;
  uint8_t *const in = c.smem + kDownInput;
  uint8_t *const sfb = c.smem + kDownInputScales;
  // Route s = t * K + s's FC1 output (written by the FC1 kernel, complete once
  // pdl_wait() has returned): I/2 code bytes (twelve 16-byte pieces) into its
  // B operand, I/16 scale bytes (three 8-byte pieces) into its scale row.
  if (c.tid < K * 16) {
    int const s = c.tid / 16, j = c.tid % 16, r = t * K + s;
    if (j < 12) {
      uint4 const v =
          __ldcg(reinterpret_cast<uint4 const *>(a.routed_mid + size_t(r) * (I / 2)) + j);
      *reinterpret_cast<uint4 *>(in + s * kDownInputStride + 16 * j) = v;
    } else if (j < 15) {
      uint2 const v = __ldcg(
          reinterpret_cast<uint2 const *>(a.routed_mid_sf + size_t(r) * (I / 16)) + (j - 12));
      *reinterpret_cast<uint2 *>(sfb + s * 4 * kMidScaleBytes + 8 * (j - 12)) = v;
    }
  }
  static_assert(4 * kMidScaleBytes == I / 16 && I / 2 == 12 * 16 && I / 16 == 3 * 8);
  // Warp w zeroes the 128 pad bytes of route w's B operand.
  *reinterpret_cast<uint32_t *>(in + (c.tid / 32) * kDownInputStride + I / 2 + lane * 4) = 0u;
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile("bar.sync 3,128;" ::: "memory");
  // Six K64 activation scale words per route at the legal two-column spacing.
  static_assert(kDownChunks == 6);
  uint32_t const target = c.tmem + sfb_base + (uint32_t(c.tid / 32) << 21);
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
#pragma unroll
  for (int s = 0; s < K; ++s) {
    uint32_t sf[kDownChunks];
#pragma unroll
    for (int g = 0; g < kDownChunks; ++g)
      sf[g] = reinterpret_cast<uint32_t const *>(sfb + s * 4 * kMidScaleBytes)[g];
    asm volatile("tcgen05.st.sync.aligned.32x32b.x8.b32 [%0],"
                 "{%1,%5,%2,%5,%3,%5,%4,%5};" ::"r"(target + s * 12),
                 "r"(sf[0]), "r"(sf[1]), "r"(sf[2]), "r"(sf[3]), "r"(0)
                 : "memory");
    asm volatile("tcgen05.st.sync.aligned.32x32b.x4.b32 [%0],"
                 "{%1,%3,%2,%3};" ::"r"(target + s * 12 + 8),
                 "r"(sf[4]), "r"(sf[5]), "r"(0)
                 : "memory");
  }
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  asm volatile("bar.sync 3,128;" ::: "memory");
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}

// FC2 weight scales reach their TMEM bank without the tensor-core copy path:
// each of four consumer warps (one per TMEM lane quarter) reads the tile's raw
// 24-byte scale rows and stores its quarter's replica with tcgen05.st. Quarter
// lane L, bank column G * 4 + C holds row L + 32C's four UE4M3 codes of K64
// group G, the layout the replicating 32x128b.warpx4 copy of a native panel
// produces. The raw rows are only read, so no in-place rendezvous is needed.
__device__ inline void store_down_scale_bank(Context const &c, uint8_t const *buffer, int bank,
                                             uint32_t ready) {
  static_assert(kDownChunks == 6 && kDownScaleBank == 24);
  uint8_t const *const raw = buffer + kDownScales;
  int const lane = c.tid & 31;
  uint32_t const quarter = uint32_t((c.tid / 32) & 3) << 21;
  uint32_t v[24];
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    uint2 const *const row = reinterpret_cast<uint2 const *>(raw + (lane + r * 32) * (I / 16));
#pragma unroll
    for (int h = 0; h < 3; ++h) {
      uint2 const x = row[h];
      v[(2 * h) * 4 + r] = x.x;
      v[(2 * h + 1) * 4 + r] = x.y;
    }
  }
  uint32_t const address = c.tmem + quarter + 96 + uint32_t(bank) * kDownScaleBank;
  asm volatile("tcgen05.st.sync.aligned.32x32b.x16.b32 [%0], "
               "{%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16};" ::"r"(address),
               "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]), "r"(v[4]), "r"(v[5]), "r"(v[6]),
               "r"(v[7]), "r"(v[8]), "r"(v[9]), "r"(v[10]), "r"(v[11]), "r"(v[12]), "r"(v[13]),
               "r"(v[14]), "r"(v[15])
               : "memory");
  asm volatile(
      "tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};" ::"r"(address + 16),
      "r"(v[16]), "r"(v[17]), "r"(v[18]), "r"(v[19]), "r"(v[20]), "r"(v[21]), "r"(v[22]), "r"(v[23])
      : "memory");
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncwarp();
  if (lane == 0)
    arrive_bar(ready);
}

// Consumer warps 4-7 (one per tensor-memory lane quarter) move the K384 weight
// rows of FC2 tiles 0..2 from their swizzled buffers into tensor memory: lane
// r = row r, column 8G..8G+7 = K64 group G (SW128 K256 panel: row r's 16-byte
// unit u sits at u ^ (r % 8); SW64 K128 panel: at u ^ ((r / 2) % 4)). The
// codes are copied bit for bit. The columns are free in this CTA's TMEM
// allocation, so this runs while the FC1 kernel may still be running; the
// buffers are then released to tiles 8..10.
__device__ inline void move_down_tiles_to_tmem(Context const &c, uint8_t const *payload,
                                               uint32_t full) {
  int const q = (c.tid / 32) & 3, r = q * 32 + (c.tid & 31);
  uint32_t const lanes = uint32_t(q * 32) << 16;
  static_assert(kDownTmemACols == 48 && kDownPanel1 == 128 * 128);
  for (int tile = 0; tile < kDownTmemTiles; ++tile) {
    wait_bar(full + tile * 8, 0);
    uint8_t const *const buffer = payload + tile * kDownFullStride;
    uint32_t const column = c.tmem + lanes + uint32_t(kDownTmemA + tile * kDownTmemACols);
#pragma unroll
    for (int part = 0; part < 3; ++part) {
      uint32_t w[16];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        uint4 const v = part < 2 ? *reinterpret_cast<uint4 const *>(
                                       buffer + r * 128 + (((part * 4 + i) ^ (r & 7)) << 4))
                                 : *reinterpret_cast<uint4 const *>(buffer + kDownPanel1 + r * 64 +
                                                                    ((i ^ ((r >> 1) & 3)) << 4));
        w[4 * i] = v.x;
        w[4 * i + 1] = v.y;
        w[4 * i + 2] = v.z;
        w[4 * i + 3] = v.w;
      }
      asm volatile("tcgen05.st.sync.aligned.32x32b.x16.b32 [%0], "
                   "{%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16};" ::"r"(
                       column + uint32_t(part * 16)),
                   "r"(w[0]), "r"(w[1]), "r"(w[2]), "r"(w[3]), "r"(w[4]), "r"(w[5]), "r"(w[6]),
                   "r"(w[7]), "r"(w[8]), "r"(w[9]), "r"(w[10]), "r"(w[11]), "r"(w[12]), "r"(w[13]),
                   "r"(w[14]), "r"(w[15])
                   : "memory");
    }
  }
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncwarp();
  if ((c.tid & 31) == 0)
    arrive_bar(smem_address(c.smem + kDownACopied));
}

// Mapped FC2 against produce_down_overlap's buffers: twelve tiles, tile i
// covering rows 128*(i%3) of this CTA's output chunk for route i/3. The
// epilogue then forms this rank's partial of the chunk and pushes it to the
// owner group (combine_push); the combine kernel reduces it.
// routed_tc::issue_down_tile hardcodes the compact tile layout.
static_assert(kDownScaleBank == 24 && kDownPanel1 == 16384);
__device__ inline void op_routed_down_overlap(Context &c, Args const &a, int role) {
  uint32_t const sfb_base = 96u + uint32_t(kDownSlots) * uint32_t(kDownScaleBank);
  static_assert(96 + kDownSlots * kDownScaleBank + K * 12 <= 512);
  // The four routes' FC2 alphas depend on route selection only. Request them
  // before the FC1 outputs are read, overlapping the hand-off and the FC2
  // stream.
  float alpha[K];
  if (c.tid < 128) {
    // The routes come from the route table (two launches back, see
    // fc2_kernel) and the alphas are weights: both before the wait; the FC1
    // outputs wait for the FC1 kernel.
    wait_routes();
#pragma unroll
    for (int s = 0; s < K; ++s)
      alpha[s] = a.fc2_alpha[route_expert(s)];
    pdl_wait();
    // The FC1 kernel has completed: lift the weight stream's in-flight bound.
    if (c.tid == 0)
      arrive_bar(smem_address(c.smem + kFc1DoneBar));
    prepare_routed_down_records(c, a, role, sfb_base);
  }
  uint8_t *const payload = c.smem + kRingOffset;
  uint32_t const full = smem_address(c.smem + kOvFull), empty = smem_address(c.smem + kOvEmpty);
  uint32_t const done = smem_address(c.smem + kOvDone);
  uint32_t const loaded = smem_address(c.smem + kOvLoaded);
  // Two issuers alternate independent output tiles; each tile's scale bank
  // and buffer are released by the completion commit of its own issuer.
  if (c.tid < 64 && down_elect_one()) {
    for (int tile = c.tid / 32; tile < 12; tile += 2) {
      int const slot = tile % kDownSlots, use = tile / kDownSlots, s = tile / kChunkTiles;
      wait_bar(loaded + slot * 8, use & 1);
      uint8_t const *const b = c.smem + kDownInput + s * kDownInputStride;
      if (tile < kDownTmemTiles) {
        wait_bar(smem_address(c.smem + kDownACopied), 0);
        routed_tc::issue_down_tile_tmem(c.tmem + uint32_t(kDownTmemA + tile * kDownTmemACols), b,
                                        c.tmem, tile, slot, sfb_base + uint32_t(s) * 12u);
      } else {
        wait_bar(full + slot * 8, use & 1);
        routed_tc::issue_down_tile(payload + slot * kDownFullStride, b, c.tmem, tile, slot,
                                   sfb_base + uint32_t(s) * 12u);
      }
      shared_tc::commit(empty + slot * 8);
    }
  } else if (c.tid >= 64 && c.tid < 128) {
    stage_combine_inputs(c, a, role, c.tid - 64);
  } else if (c.tid >= 128) {
    move_down_tiles_to_tmem(c, payload, full);
    for (int tile = 0; tile < 12; ++tile) {
      int const slot = tile % kDownSlots, use = tile / kDownSlots;
      wait_bar(done + slot * 8, use & 1);
      // Tiles 8..10 refill buffers whose tensor-memory tiles may not have run
      // yet: their scale bank replaces that tile's bank only after its MMA.
      if (tile >= kDownSlots && tile < kDownSlots + kDownTmemTiles) {
        wait_bar(empty + slot * 8, 0);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
      }
      store_down_scale_bank(c, payload + slot * kDownFullStride, slot, loaded + slot * 8);
    }
  }
  consumer_sync();
  if (c.tid < 128) {
    // Numerics: each route's alpha-scaled FC2 output and its route
    // weight are rounded to BF16 before the weighted FP32 sum.
    float weight[K];
#pragma unroll
    for (int s = 0; s < K; ++s)
      weight[s] = bf16_round_rn(route_weight(s));
    // Down buffers 3 and 2 last retire tiles 11 and 10: one commit from each
    // issuer, covering all of that issuer's ordered MMAs (second phase each;
    // the first phases were observed before those tiles were loaded).
    static_assert(12 / kDownSlots == 1 && 11 % kDownSlots == 3 && 10 % kDownSlots == 2);
    wait_bar(empty + 3 * 8, 1);
    wait_bar(empty + 2 * 8, 1);
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    float values[12];
#pragma unroll
    for (int tile = 0; tile < 12; ++tile) {
      uint32_t address = c.tmem + tile * 8 + (uint32_t(c.tid / 32) << 21);
      asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0},[%1];"
                   : "=f"(values[tile])
                   : "r"(address)
                   : "memory");
    }
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
    // Every TMEM access of this CTA is complete: release consumer warp 4 to
    // deallocate (see the end of fc2_kernel) while the partial is formed and
    // pushed from registers.
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    asm volatile("bar.arrive 9, 160;" ::: "memory");
    combine_push(c, a, role, values, alpha, weight);
  }
}
} // namespace moe_b1::kernels
