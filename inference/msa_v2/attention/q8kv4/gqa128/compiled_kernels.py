"""Compile the finite set of Q8KV4 attention backend configurations."""

import logging
import time

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Float8E4M3FN, Int32, Uint8
from packaging.version import Version
import torch

from inference.msa_v2.common.aot_cache import compile_or_load

_COMPILE_CACHE = {}
logger = logging.getLogger(__name__)
# Decode variant codes -> (KV split ranks, head groups). A one-group
# variant's code is its split count; split-4/8 variants whose rows run as
# several head-band clusters (each computes the whole row but merges and
# stores only 128 / head_groups heads) use the code 100 * splits +
# head_groups.
DECODE_SPLIT4_GROUPS2 = 402
DECODE_SPLIT8_GROUPS2 = 802
DECODE_SPLIT8_GROUPS4 = 804
DECODE_VARIANTS = {
    1: (1, 1),
    2: (2, 1),
    4: (4, 1),
    8: (8, 1),
    DECODE_SPLIT4_GROUPS2: (4, 2),
    DECODE_SPLIT8_GROUPS2: (8, 2),
    DECODE_SPLIT8_GROUPS4: (8, 4),
}
# Last element of every decode compile key. The tag names two techniques of
# the decode kernel (QMUL4 dequantization, Q kept in TMEM) and has the same
# value for every variant and page layout, so it separates no artifacts; the
# AOT cache directory is already keyed by a fingerprint of the MSA v2
# sources, so it invalidates nothing either. It stays so that the key layout
# does not change.
_DECODE_KEY_TAG = "qmul4_tmemq"


def check_device(device):
    if Version(cutlass.__version__) < Version("4.8.1"):
        raise RuntimeError("Q8KV4 attention requires nvidia-cutlass-dsl>=4.8.1")
    capability = torch.cuda.get_device_capability(device)
    if capability not in ((10, 0), (10, 3), (10, 7)):
        raise RuntimeError("Q8KV4 attention requires SM100 or SM103")
    return capability


# Decode tiers, finest first: (variant, most query rows it serves; None for
# no row cap). A split variant runs head_groups clusters of max_splits
# SM-filling CTAs per query row, and a tier serves a plan only while the
# plan's device keeps all of them resident at once
# (DeviceLimits.one_wave_rows): one cluster more waits for resident ones to
# exit, which costs about another pass of the kernel.
# Small plans replicate each row over head-band clusters: every source's
# DSMEM push (cluster-network egress bound) shrinks to 1/head_groups of its
# FP32 partial, on otherwise idle SMs. The row caps of these tiers and of
# split 8 are set in query rows, not by occupancy limits: eight split-8 rows
# keep one band, and the two-step split-8 train is preferred to four-step
# split-4 bands.
# One-band split 4 (four-step trains in four-CTA clusters) serves at most
# DECODE_SPLIT4_ROWS rows of the plans whose clusters the device holds, and
# split 2 (two CTAs per query row) every plan whose CTA pairs it holds.
#
# DECODE_SPLIT4_ROWS, 32 rows (128 CTAs), is the cap split 4 had before its
# tier followed the device. Past it, four CTAs per row pay off only with
# enough KV per row. On the rows past 32 that a device's four-CTA clusters
# still hold in one wave (33 on B300, 33 to 36 on GB300), timed in one CUDA
# Graph of the Q8KV4 indexer followed by this attention, split 4 took
# 1.02-1.08 times the latency of split 2 at 600 KV tokens and 0.89-0.95 times
# at 1500 to 128000 tokens. A plan cannot tell short-KV rows from long ones
# without reading device data: its page table bounds their KV only by its
# width, and a serving page table is usually as wide as the capacity the
# server plans for. So plans past 32 rows run split 2 at any KV length.
DECODE_SPLIT4_ROWS = 32
DECODE_TIER_ROWS = (
    (DECODE_SPLIT8_GROUPS4, 2),
    (DECODE_SPLIT8_GROUPS2, 4),
    (8, 8),
    (DECODE_SPLIT4_GROUPS2, 16),
    (4, DECODE_SPLIT4_ROWS),
    (2, None),
)


def select_decode_variant(total_q, limits):
    """Decode variant (a ``DECODE_VARIANTS`` key) of a plan of ``total_q``
    query rows on a device with the occupancy ``limits`` (``DeviceLimits``).

    ``limits`` is the ``device_limits`` record of the plan's device: the
    whole device, which the plan assumes its process has to itself.
    """
    for variant, max_rows in DECODE_TIER_ROWS:
        max_splits, head_groups = DECODE_VARIANTS[variant]
        if max_rows is not None and total_q > max_rows:
            continue
        if total_q <= limits.one_wave_rows(max_splits, head_groups):
            return variant
    # No split tier holds the plan in one wave: the persistent split-1 grid
    # avoids another wave and its pipeline startup.
    return 1


def _fake(dtype, shape, alignment=16):
    return cute.runtime.make_fake_compact_tensor(
        dtype,
        shape,
        stride_order=tuple(reversed(range(len(shape)))),
        assumed_align=alignment,
    )


def _fake_pages(dtype, pages, row_elements):
    """``[pages, 128, row_elements]`` cache view with a runtime page stride
    that is a multiple of 16 bytes."""
    return cute.runtime.make_fake_tensor(
        dtype,
        (pages, 128, row_elements),
        stride=(cute.sym_int64(divisibility=16), row_elements, 1),
        assumed_align=16,
    )


def compile_decode(device, variant, strided_pages=True):
    """Compile one decode variant (a ``DECODE_VARIANTS`` key).

    ``strided_pages`` reads the paged caches through runtime page strides
    (any 16-byte multiple, e.g. component views); without it the variant
    takes canonical contiguous ``[pages, 128, 128]`` / ``[pages, 128, 16]``
    caches only.
    """
    capability = check_device(device)
    key = (
        "inference_q8kv4_decode_single_p_sm100",
        capability,
        variant,
        128,
        1,
        256,
        192,
        128,
        16,
        "strided_pages" if strided_pages else "contiguous_pages",
        _DECODE_KEY_TAG,
    )
    runtime_key = (device.index, key)
    if runtime_key in _COMPILE_CACHE:
        return _COMPILE_CACHE[runtime_key]
    if variant not in DECODE_VARIANTS:
        raise ValueError(f"variant must be one of {sorted(DECODE_VARIANTS)}")
    max_splits, head_groups = DECODE_VARIANTS[variant]
    from .decode import SparseAttentionDecodeTp1Q8Kv4FusedSm100

    def build():
        total_q = cute.sym_int64()
        pages = cute.sym_int64()
        if strided_pages:
            # Packed KV and scale caches are in-place views with their own
            # 16-byte-multiple page strides (component views of wider pages).
            kv_page_stride = cute.sym_int64(divisibility=16)
            scale_page_stride = cute.sym_int64(divisibility=16)
        else:
            kv_page_stride, scale_page_stride = 128 * 128, 128 * 16
        batch = cute.sym_int64()
        max_pages = cute.sym_int64()
        kernel = SparseAttentionDecodeTp1Q8Kv4FusedSm100(
            head_dim=256,
            head_dim_v=192,
            qhead_per_kvhead=128,
            n_block_size=128,
            sparse_block_size=16,
            max_splits=max_splits,
            use_tmem_load_reduce=capability in ((10, 3), (10, 7)),
            strided_pages=strided_pages,
            head_groups=head_groups,
        )
        args = [
            _fake(Float8E4M3FN, (total_q, 128, 256), 128),
            cute.runtime.make_fake_tensor(
                Uint8, (pages, 128, 128), (kv_page_stride, 128, 1), assumed_align=16
            ),
            cute.runtime.make_fake_tensor(
                Float8E4M3FN,
                (pages, 128, 16),
                (scale_page_stride, 16, 1),
                assumed_align=16,
            ),
            _fake(Int32, (1, total_q, 128)),
            _fake(Int32, (1, total_q), 4),
            _fake(Int32, (batch, max_pages), 4),
            # Per-row request and live tokens of the local block.
            _fake(Int32, (total_q,), 4),
            _fake(Int32, (total_q,), 4),
            _fake(BFloat16, (total_q, 128, 192), 128),
            Float32(1.0),
            # Only the persistent split-1 grid depends on the active CTA count.
            Int32(148) if variant == 1 else None,
        ]
        args.append(cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True))
        started = time.perf_counter()
        compiled = cute.compile(
            kernel,
            *args,
            options=f"--enable-tvm-ffi --opt-level 3 --gpu-arch=sm_{capability[0]}{capability[1]}a",
        )
        logger.info("Compiled Q8KV4 %s in %.3fs", key, time.perf_counter() - started)
        return compiled

    compiled = compile_or_load(key, build, log_prefix="inference_q8kv4_decode")
    _COMPILE_CACHE[runtime_key] = compiled
    return compiled


def _compile_dequant(device, key_name, launch, args):
    capability = check_device(device)
    key = (key_name, capability)
    runtime_key = (device.index, key)
    if runtime_key in _COMPILE_CACHE:
        return _COMPILE_CACHE[runtime_key]

    def build():
        started = time.perf_counter()
        compiled = cute.compile(
            launch,
            *args(),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options=f"--enable-tvm-ffi --opt-level 3 --gpu-arch=sm_{capability[0]}{capability[1]}a",
        )
        logger.info("Compiled Q8KV4 %s in %.3fs", key, time.perf_counter() - started)
        return compiled

    compiled = compile_or_load(key, build, log_prefix=key_name)
    _COMPILE_CACHE[runtime_key] = compiled
    return compiled


def compile_flat_dequant(device):
    """Compile the conversion of a flat packed cache into the E4M3 workspace."""
    from .kv_dequant import launch_flat_dequant

    def args():
        total_k = cute.sym_int64()
        return [
            _fake(Uint8, (total_k, 1, 128)),
            _fake(Float8E4M3FN, (total_k, 1, 16)),
            _fake(Float8E4M3FN, (cute.sym_int64(), 1, 256)),
        ]

    return _compile_dequant(
        device, "inference_q8kv4_flat_kv_dequant", launch_flat_dequant, args
    )


def compile_paged_dequant(device):
    """Compile the conversion of a paged plan's live pages into its E4M3
    workspace pages and workspace page table."""
    from .kv_dequant import launch_paged_dequant

    def args():
        pages = cute.sym_int64()
        batch = cute.sym_int64()
        return [
            _fake_pages(Uint8, pages, 128),
            _fake_pages(Float8E4M3FN, pages, 16),
            _fake(Float8E4M3FN, (cute.sym_int64(), 128, 256)),
            _fake(Int32, (batch,), 4),
            _fake(Int32, (batch,), 4),
            _fake(Int32, (batch, cute.sym_int64()), 4),
            _fake(Int32, (batch, cute.sym_int64()), 4),
            _fake(Int32, (cute.sym_int64(),), 4),
            Int32(0),
        ]

    return _compile_dequant(
        device, "inference_q8kv4_paged_kv_dequant", launch_paged_dequant, args
    )
