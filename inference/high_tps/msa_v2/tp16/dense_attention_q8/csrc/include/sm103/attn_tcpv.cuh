// Native Blackwell PV primitives. Descriptor/TMEM-load mapping as for the tcgen05 QK tile, extended to an N=256
// PV tile.
__device__ __forceinline__ bool pv_elect() {
  uint32_t e = 0;
  asm volatile("{ .reg .pred p; elect.sync _|p, %1; @p mov.u32 %0, 1; }"
               : "+r"(e) : "r"(0xffffffffu));
  return e != 0;
}
__device__ __forceinline__ uint64_t pv_desc(uint32_t address, uint32_t rows) {
  return uint64_t((address & 0x3ffffu) >> 4)
    | (uint64_t(rows) << 16) | (8ull << 32) | (1ull << 46);
}
__device__ __forceinline__ void pv_mma(uint32_t dst, uint64_t p, uint64_t v, bool add) {
  constexpr uint32_t id = (1u << 4) | ((256u >> 3) << 17) | ((64u >> 4) << 24);
  if (pv_elect()) {
    asm volatile("{ .reg .pred a; setp.ne.u32 a, %4, 0; "
                 "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, {%5,%5,%5,%5}, a; }"
                 :: "r"(dst), "l"(p), "l"(v), "r"(id), "r"(uint32_t(add)), "r"(0u));
  }
}
// One instruction reads all 128 value dimensions owned by a consumer warp.
__device__ __forceinline__ void pv_load(uint32_t address, uint32_t (&v)[64]) {
  asm volatile("tcgen05.ld.sync.aligned.16x256b.x16.b32 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, [%64];"
    : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]),
      "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7]),
      "=r"(v[8]), "=r"(v[9]), "=r"(v[10]), "=r"(v[11]),
      "=r"(v[12]), "=r"(v[13]), "=r"(v[14]), "=r"(v[15]),
      "=r"(v[16]), "=r"(v[17]), "=r"(v[18]), "=r"(v[19]),
      "=r"(v[20]), "=r"(v[21]), "=r"(v[22]), "=r"(v[23]),
      "=r"(v[24]), "=r"(v[25]), "=r"(v[26]), "=r"(v[27]),
      "=r"(v[28]), "=r"(v[29]), "=r"(v[30]), "=r"(v[31]),
      "=r"(v[32]), "=r"(v[33]), "=r"(v[34]), "=r"(v[35]),
      "=r"(v[36]), "=r"(v[37]), "=r"(v[38]), "=r"(v[39]),
      "=r"(v[40]), "=r"(v[41]), "=r"(v[42]), "=r"(v[43]),
      "=r"(v[44]), "=r"(v[45]), "=r"(v[46]), "=r"(v[47]),
      "=r"(v[48]), "=r"(v[49]), "=r"(v[50]), "=r"(v[51]),
      "=r"(v[52]), "=r"(v[53]), "=r"(v[54]), "=r"(v[55]),
      "=r"(v[56]), "=r"(v[57]), "=r"(v[58]), "=r"(v[59]),
      "=r"(v[60]), "=r"(v[61]), "=r"(v[62]), "=r"(v[63])
    : "r"(address));
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}
