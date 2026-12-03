#pragma once
#include <cmath>
#include <cstdint>
namespace m3 {
__device__ __forceinline__ uint32_t bits(float x) { return __float_as_uint(x); }
__device__ __forceinline__ float from_bits(uint32_t u) { return __uint_as_float(u); }
__device__ __forceinline__ float bf16(uint16_t x) { return from_bits(uint32_t(x) << 16); }
__device__ __forceinline__ uint16_t to_bf16(float x) {
  uint32_t u = bits(x);
  if ((u & 0x7fffffff) > 0x7f800000)
    return uint16_t((u >> 16) | 0x40);
  return uint16_t((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}
// Round to the nearest BF16 value and return it as FP32.
__device__ __forceinline__ float bf16_round(float x) { return bf16(to_bf16(x)); }
__device__ __forceinline__ float e4m3(uint8_t x) {
  int e = (x >> 3) & 15, m = x & 7;
  float y = (e == 15 && m == 7) ? NAN
            : e == 0            ? ldexpf(float(m), -9)
                                : ldexpf(float(8 + m), e - 10);
  return x & 128 ? -y : y;
}
__device__ __forceinline__ uint8_t to_e4m3(float x) {
  uint16_t v;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1;" : "=h"(v) : "f"(x));
  return uint8_t(v);
}
// Round UE8M0 scales up while preserving subnormal and code-zero behavior.
__device__ __forceinline__ uint8_t ue8m0_up(float x) {
  uint32_t u = bits(x), e = (u >> 23) & 255, m = u & 0x7fffff;
  uint32_t bump = m != 0;
  if (e == 0 && m <= 0x400000)
    bump = 0;
  uint32_t c = e + bump;
  return x <= 0 ? 0 : uint8_t(c > 254 ? 254 : c);
}
__device__ __forceinline__ float input_inv_scale(uint8_t c) {
  return c == 0 ? 0.f : from_bits(uint32_t(254 - c) << 23);
}
} // namespace m3
