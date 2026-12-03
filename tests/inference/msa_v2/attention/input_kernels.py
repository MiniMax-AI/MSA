"""Fused random attention inputs; all work runs before benchmark timing."""

import hashlib
import logging
import time
from functools import lru_cache
from pathlib import Path

import cutlass
import cutlass.cute as cute  # noqa: PLR0402 -- repository CuTe DSL import convention
from cutlass import Float8E4M3FN, Float32, Int32, Int64, Uint8, Uint32, Uint64
from packaging.version import Version

LOGGER = logging.getLogger(__name__)
THREADS = 128
GROUP = 16


@cute.jit
def philox(counter: Uint64, seed: Uint64, stream: Uint32):
    """Philox4x32-10 counter permutation (Random123 algorithm).

    Algorithm reference: https://www.thesalmons.org/john/random123/papers/random123sc11.pdf
    Counters, stream IDs and seeds have separate words; launch geometry is irrelevant.
    """
    a, b, c, d = Uint32(counter), Uint32(counter >> 32), stream, Uint32(0)
    k0, k1 = Uint32(seed), Uint32(seed >> 32)
    for _ in cutlass.range_constexpr(10):
        p0 = Uint64(a) * Uint64(0xD2511F53)
        p1 = Uint64(c) * Uint64(0xCD9E8D57)
        a, b, c, d = (
            Uint32(p1 >> 32) ^ b ^ k0,
            Uint32(p1),
            Uint32(p0 >> 32) ^ d ^ k1,
            Uint32(p0),
        )
        k0 += Uint32(0x9E3779B9)
        k1 += Uint32(0xBB67AE85)
    return a, b, c, d


@cute.jit
def normal4(counter: Uint64, seed: Uint64, stream: Uint32):
    words = philox(counter, seed, stream)
    values = cute.make_rmem_tensor(4, Float32)
    for pair in cutlass.range_constexpr(2):
        # Open interval (0, 1), exactly representable in FP32 before scaling.
        u = (Float32(words[2 * pair] >> 9) + 0.5) * (2.0**-23)
        v = (Float32(words[2 * pair + 1] >> 9) + 0.5) * (2.0**-23)
        radius = cute.math.sqrt(Float32(-2.0 * cute.math.log(u))) * 0.25
        angle = v * 6.283185307179586
        values[2 * pair] = radius * cute.math.cos(angle)
        values[2 * pair + 1] = radius * cute.math.sin(angle)
    return values


@cute.jit
def bounded_random(row: Int32, draw: Int32, bound: Int32, seed: Uint64):
    counter = (Uint64(row) << 32) | Uint64(draw)
    attempt = Uint32(2)
    value = philox(counter, seed, attempt)[0]
    threshold = (Uint64(1) << 32) % Uint64(bound)
    # Rejection removes modulo bias. Every retry has a disjoint stream ID.
    while Uint64(value) < threshold:
        attempt += Uint32(1)
        value = philox(counter, seed, attempt)[0]
    return Int32(value % Uint32(bound))


@cute.jit
def warp_value(values: cute.Tensor, index: Int32):
    result = Int32(-1)
    for part in cutlass.range_constexpr(4):
        value = cute.arch.shuffle_sync(values[part], index % 32)
        if index // 32 == part:
            result = value
    return result


class AttentionInputs:
    def __init__(self, fp4):
        self.fp4 = fp4
        self.groups_per_token = 256 // GROUP
        self.groups_per_page = 128 * self.groups_per_token
        self.groups_per_query = 128 * self.groups_per_token

    @cute.jit
    def __call__(
        self,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mS: cute.Tensor,
        mFlatK: cute.Tensor,
        mFlatS: cute.Tensor,
        mPageInfo: cute.Tensor,
        mCuQ: cute.Tensor,
        mKvLens: cute.Tensor,
        mTopK: cute.Tensor,
        mTopKLen: cute.Tensor,
        seed: Uint64,
        stream,
    ):
        self.query(mQ, seed).launch(
            grid=(
                cute.ceil_div(Int64(mQ.shape[0]) * self.groups_per_query, THREADS),
                1,
                1,
            ),
            block=(THREADS, 1, 1),
            stream=stream,
        )
        self.kv(mK, mS, mFlatK, mFlatS, mPageInfo, seed).launch(
            grid=(
                cute.ceil_div(Int64(mK.shape[0]) * self.groups_per_page, THREADS),
                1,
                1,
            ),
            block=(THREADS, 1, 1),
            stream=stream,
        )
        self.topk(mCuQ, mKvLens, mTopK, mTopKLen, seed).launch(
            grid=(cute.ceil_div(mTopKLen.shape[0], THREADS // 32), 1, 1),
            block=(THREADS, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def query(self, mQ: cute.Tensor, seed: Uint64):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        group = Int64(bid) * THREADS + tid
        if group < Int64(mQ.shape[0]) * self.groups_per_query:
            tQ = cute.make_rmem_tensor(GROUP, Float8E4M3FN)
            for part in cutlass.range_constexpr(4):
                values = normal4(Uint64(group) * 4 + part, seed, Uint32(0))
                for item in cutlass.range_constexpr(4):
                    tQ[part * 4 + item] = values[item].to(Float8E4M3FN)
            cute.autovec_copy(
                tQ,
                mQ[group // self.groups_per_query, group % self.groups_per_query, None],
            )

    @cute.kernel
    def kv(
        self,
        mK: cute.Tensor,
        mS: cute.Tensor,
        mFlatK: cute.Tensor,
        mFlatS: cute.Tensor,
        mPageInfo: cute.Tensor,
        seed: Uint64,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        group = Int64(bid) * THREADS + tid
        if group < Int64(mK.shape[0]) * self.groups_per_page:
            tK = cute.make_rmem_tensor(GROUP, Float8E4M3FN)
            for part in cutlass.range_constexpr(4):
                values = normal4(Uint64(group) * 4 + part, seed, Uint32(1))
                for item in cutlass.range_constexpr(4):
                    tK[part * 4 + item] = values[item].to(Float8E4M3FN)
            page = group // self.groups_per_page
            token = group // self.groups_per_token % 128
            flat_token = mPageInfo[page, 0] + token
            page_group = group % self.groups_per_page
            token_group = group % self.groups_per_token
            active = token < mPageInfo[page, 1]
            if cutlass.const_expr(self.fp4):
                tValues = cute.make_rmem_tensor(GROUP, Float32)
                tValues.store(tK.load().to(Float32))
                amax = Float32(0)
                for item in cutlass.range_constexpr(GROUP):
                    amax = cute.arch.fmax(amax, cute.math.absf(tValues[item]))
                scale = (amax / 6.0).to(Float8E4M3FN).to(Float32)
                if amax == 0.0:
                    scale = Float32(1.0)
                elif scale == 0.0:
                    scale = Float32(0.015625)
                tCodes = cute.make_rmem_tensor(GROUP, Uint8)
                for item in cutlass.range_constexpr(GROUP):
                    value = tValues[item] / scale
                    magnitude = cute.math.absf(value)
                    code = Int32(0)
                    for boundary in cutlass.range_constexpr(7):
                        midpoint = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)[boundary]
                        above = magnitude > midpoint
                        if cutlass.const_expr(boundary % 2 == 1):
                            above = above | (magnitude == midpoint)
                        code += Int32(above)
                    code |= Int32(value < 0.0) << 3
                    tCodes[item] = code.to(Uint8)
                tPacked = cute.make_rmem_tensor(GROUP // 2, Uint8)
                for item in cutlass.range_constexpr(GROUP // 2):
                    tPacked[item] = Uint8(
                        tCodes[2 * item] | (tCodes[2 * item + 1] << 4)
                    )
                cute.autovec_copy(tPacked, mK[page, page_group, None])
                mS[page, page_group] = scale.to(Float8E4M3FN)
                if active:
                    cute.autovec_copy(tPacked, mFlatK[flat_token, token_group, None])
                    mFlatS[flat_token, token_group] = scale.to(Float8E4M3FN)
            else:
                cute.autovec_copy(tK, mK[page, page_group, None])
                if active:
                    cute.autovec_copy(tK, mFlatK[flat_token, token_group, None])

    @cute.kernel
    def topk(
        self,
        mCuQ: cute.Tensor,
        mKvLens: cute.Tensor,
        mTopK: cute.Tensor,
        mLengths: cute.Tensor,
        seed: Uint64,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        row = Int32(bid * (THREADS // 32) + tid // 32)
        lane = tid % 32
        if row < mLengths.shape[0]:
            batch = Int32(0)
            while row >= mCuQ[batch + 1]:
                batch += 1
            position = mKvLens[batch] - mCuQ[batch + 1] + row
            local = position // 16
            count = cutlass.min(local, Int32(127))
            tHistory = cute.make_rmem_tensor(4, Int32)
            tHistory.fill(-1)
            # Floyd sampling: uniform subset, O(128) warp-wide membership tests.
            for slot in range(count):
                bound = local - count + slot + 1
                chosen = bounded_random(row, slot, bound, seed)
                found = cutlass.Boolean(False)
                for part in cutlass.range_constexpr(4):
                    found = found | (tHistory[part] == chosen)
                if cute.arch.vote_any_sync(found):
                    chosen = bound - 1
                for part in cutlass.range_constexpr(4):
                    if lane + part * 32 == slot:
                        tHistory[part] = chosen
            # Fisher-Yates makes order random even when all history blocks fit.
            for slot in range(count - 1, 0, -1):
                other = bounded_random(row, 128 + slot, slot + 1, seed)
                left, right = warp_value(tHistory, slot), warp_value(tHistory, other)
                for part in cutlass.range_constexpr(4):
                    index = lane + part * 32
                    if index == slot:
                        tHistory[part] = right
                    elif index == other:
                        tHistory[part] = left
            for part in cutlass.range_constexpr(4):
                slot = lane + part * 32
                value = tHistory[part]
                if slot == count:
                    value = local
                mTopK[row, slot] = value
            if lane == 0:
                mLengths[row] = count + 1


@lru_cache(maxsize=8)
def compile_inputs(arch, precision):
    """Compile one variant per precision/architecture, independent of shapes."""
    if Version(cutlass.__version__) < Version("4.8.0"):
        raise RuntimeError("Input preparation requires CuTe DSL >=4.8.0")
    if arch not in ("sm_100a", "sm_103a") or precision not in ("q8kv4", "q8kv8"):
        raise ValueError("Expected SM100/SM103 and q8kv4/q8kv8")
    fp4 = precision == "q8kv4"

    def fake(dtype, shape):
        return cute.runtime.make_fake_compact_tensor(
            dtype,
            shape,
            stride_order=tuple(reversed(range(len(shape)))),
            assumed_align=16,
        )

    pages, tokens, batch, queries = (cute.sym_int64() for _ in range(4))
    groups_per_token = 256 // GROUP
    groups_per_query = 128 * groups_per_token
    groups_per_page = 128 * groups_per_token
    # CuTe 4.5.2 TVM FFI truncates a single dynamic extent at 2**32.
    # Keep each extent bounded by actual pages/tokens, and form global group
    # counts/addresses in Int64 without changing physical storage or RNG counters.
    dtype, width = (Uint8, 8) if fp4 else (Float8E4M3FN, 16)
    args = (
        fake(Float8E4M3FN, (queries, groups_per_query, 16)),
        fake(dtype, (pages, groups_per_page, width)),
        fake(Float8E4M3FN, (pages if fp4 else 1, groups_per_page if fp4 else 1)),
        fake(dtype, (tokens, groups_per_token, width)),
        fake(Float8E4M3FN, (tokens if fp4 else 1, groups_per_token if fp4 else 1)),
        fake(Int64, (pages, 2)),
        fake(Int32, (cute.sym_int64(),)),
        fake(Int32, (batch,)),
        fake(Int32, (queries, 128)),
        fake(Int32, (queries,)),
        Uint64(0),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
    )
    from inference.msa_v2.common.aot_cache import compile_or_load

    fingerprint = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    key = ("random_inputs", arch, precision, fingerprint)

    def build():
        start = time.perf_counter()
        compiled = cute.compile(
            AttentionInputs(fp4),
            *args,
            options=f"--enable-tvm-ffi --gpu-arch={arch}",
        )
        LOGGER.info(
            "Input preparation compile %s %s: %.3fs",
            arch,
            precision,
            time.perf_counter() - start,
        )
        return compiled

    return compile_or_load(key, build, log_prefix="attention_inputs")
