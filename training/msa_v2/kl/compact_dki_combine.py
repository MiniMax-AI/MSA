"""Bounded deterministic mapped reduction of computed compact dKI gradients.

The caller zeros ``bits`` and the final dKI once before the first query chunk;
CompactDkiCombine clears every ``bits`` word BuildBitmap set, so each later
BuildBitmap again starts from zeros. For C metadata rows, each query owns a 512-slot key/value hash table;
each physical quartet owns ceil(C/32) query-membership bitmap words. Each partial record
contains one original TopK slot's four compact-center gradients. Caller inputs
remain in their original order.
"""

from msa_v2._common.aot_cache import compile_or_load

import cutlass
import cutlass.cute as cute
import cutlass.utils
from cutlass import Float32, Int32, Int64
import cuda.bindings.driver as cuda
from .sparse_kl_compact_fused_sm100 import _llvm_inline_ptx


def _load_global_v4(address):
    return _llvm_inline_ptx(
        "ld.global.v4.f32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
        write_only_types=[Float32] * 4,
        read_only_args=[address],
    )


def _load_global_cs_v4(address):
    # Each partial record is read exactly once: evict-first streaming load.
    return _llvm_inline_ptx(
        "ld.global.cs.v4.f32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
        write_only_types=[Float32] * 4,
        read_only_args=[address],
    )


def _load_partial_pred(address, member_bit, encoded, center, center_count):
    # Branch-free predicated streaming load: (member_bit != 0 && encoded != 0
    # && center < center_count) loads one partial float4, otherwise zeros.
    return _llvm_inline_ptx(
        "{ .reg .pred p; setp.ne.b32 p, {$r1}, 0;"
        " setp.ne.and.b32 p, {$r2}, 0, p;"
        " setp.lt.and.s32 p, {$r3}, {$r4}, p;"
        " mov.b32 {$w0}, 0; mov.b32 {$w1}, 0; mov.b32 {$w2}, 0; mov.b32 {$w3}, 0;"
        " @p ld.global.cs.v4.f32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}]; }",
        write_only_types=[Float32] * 4,
        read_only_args=[address, member_bit, encoded, center, center_count],
    )


def _store_global_v4(address, a, b, c, d):
    _llvm_inline_ptx(
        "st.global.v4.f32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
        read_only_args=[address, a, b, c, d],
    )


def _load_shared_v4(address):
    return _llvm_inline_ptx(
        "ld.shared.v4.f32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
        write_only_types=[Float32] * 4,
        read_only_args=[address],
    )


def _store_shared_v4(address, a, b, c, d):
    _llvm_inline_ptx(
        "st.shared.v4.f32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
        read_only_args=[address, a, b, c, d],
    )


@cute.jit
def _first_set_bit(mask: Int32):
    return Int32(31) - Int32(cute.arch.clz(mask & (-mask)))


# At most 128 selections, each touching at most two physical quartets.
# The table is private to one query; half the slots remain empty even when
# every selection crosses a quartet boundary. Probes never wait for peers.
HASH_SLOTS = 512
HASH_WORDS = 2 * HASH_SLOTS


@cute.jit
def insert_mapping(table, local_q, group, slot, bucket):
    position = (group * Int32(0x45d9f3b)) & (HASH_SLOTS - 1)
    key = group + 1
    probe = Int32(0)
    active = Int32(1)
    while probe < HASH_SLOTS and active != 0:
        ptr = table.iterator + local_q * HASH_WORDS + 2 * position
        old_key = cute.arch.atomic_cas(ptr, cmp=Int32(0), val=key, sem="relaxed", scope="cta")
        if old_key == 0 or old_key == key:
            encoded = (slot + 1) << (8 * bucket)
            old = cute.arch.atomic_or(ptr + 1, encoded, sem="relaxed", scope="cta")
            if ((old >> (8 * bucket)) & 255) != 0:
                cute.arch.atomic_or(ptr + 1, Int32(1) << (16 + bucket), sem="relaxed", scope="cta")
            active = Int32(0)
        else:
            position = (position + 1) & (HASH_SLOTS - 1)
        probe = probe + 1


@cute.jit
def lookup_mapping(table, local_q, group):
    position = (group * Int32(0x45d9f3b)) & (HASH_SLOTS - 1)
    key = group + 1
    value = Int32(0)
    probe = Int32(0)
    active = Int32(1)
    while probe < HASH_SLOTS and active != 0:
        old_key = table[local_q, 2 * position]
        if old_key == key:
            value = table[local_q, 2 * position + 1]
            active = Int32(0)
        if old_key == 0:
            active = Int32(0)
        position = (position + 1) & (HASH_SLOTS - 1)
        probe = probe + 1
    return value


class BuildBitmap:
    """Integer map plus query membership, allowing aliases and duplicate slots.

    Byte zero encodes slot+1 for a selection's first physical output quartet;
    byte one does the same for the second quartet of an unaligned selection.
    Flag bits 16 and 17 indicate multiple selections in the respective bucket.
    A collision's OR-merged byte is never decoded: fixed-order scanning handles
    all duplicate slots instead. Thus atomic arrival order cannot choose data.
    """

    def __init__(self, *, ignore_local_block=True):
        self.ignore_local_block = ignore_local_block

    @cute.jit
    def __call__(
        self,
        topk: cute.Tensor,
        metadata: cute.Tensor,
        bits: cute.Tensor,
        table: cute.Tensor,
        qbegin: Int32,
        qend: Int32,
        groupbegin: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(topk, metadata, bits, table, qbegin, qend, groupbegin).launch(
            grid=(cute.ceil_div((qend - qbegin) * 128, 256), 1, 1),
            block=(256, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        topk: cute.Tensor,
        metadata: cute.Tensor,
        bits: cute.Tensor,
        table: cute.Tensor,
        qbegin: Int32,
        qend: Int32,
        groupbegin: Int32,
    ):
        tidx = cute.arch.thread_idx()[0]
        tid = cute.arch.block_idx()[0] * 256 + tidx
        local_q = tid // 128
        slot = tid & 127
        # Two private hash tables per CTA; publish only after all insertions.
        shared_q = tidx // 128
        smem = cutlass.utils.SmemAllocator()
        shared_table = smem.allocate_tensor(
            element_type=Int32,
            layout=cute.make_layout((2, HASH_WORDS), stride=(HASH_WORDS, 1)),
            byte_alignment=16,
        )
        for word in cutlass.range_constexpr(HASH_WORDS // 128):
            shared_table[shared_q, slot + 128 * word] = Int32(0)
        cute.arch.barrier()
        if local_q < qend - qbegin:
            ln = metadata[local_q, 3]
            if slot < ln:
                raw = topk[qbegin + local_q, slot]
                lbx = (metadata[local_q, 1] - 1) // 16
                if cutlass.const_expr(self.ignore_local_block):
                    lbx = lbx - 1
                if raw >= 0 and raw <= lbx:
                    physical_base = metadata[local_q, 4] + raw * 4
                    first_group = physical_base // 4
                    last_group = (physical_base + 3) // 4
                    word = local_q // 32
                    bit = Int32(1) << (local_q & 31)
                    first_local = first_group - groupbegin
                    if first_local >= 0 and first_local < bits.shape[0]:
                        insert_mapping(shared_table, shared_q, first_group, slot, Int32(0))
                        cute.arch.atomic_or(
                            bits.iterator + first_local * bits.shape[1] + word,
                            bit, sem="relaxed", scope="gpu")
                    last_local = last_group - groupbegin
                    if last_group != first_group and last_local >= 0 and last_local < bits.shape[0]:
                        insert_mapping(shared_table, shared_q, last_group, slot, Int32(1))
                        cute.arch.atomic_or(
                            bits.iterator + last_local * bits.shape[1] + word,
                            bit, sem="relaxed", scope="gpu")

        cute.arch.barrier()
        if local_q < qend - qbegin:
            for word in cutlass.range_constexpr(HASH_WORDS // 128):
                table[local_q, slot + 128 * word] = shared_table[shared_q, slot + 128 * word]


def _popc(value):
    return _llvm_inline_ptx(
        "popc.b32 {$w0}, {$r0};",
        write_only_types=[Int32],
        read_only_args=[value],
    )


class CompactDkiCombine:
    """Fixed-order gradient summation with balanced memory-level parallelism.

    Owner CTA per physical quartet.  The CTA first compacts the chunk's
    membership bitmap into a shared list of member queries in ascending query
    order (one bitmap word per thread plus a block prefix of popcounts), then
    warp w sums the contiguous list slice [w*P, (w+1)*P), P = ceil(M/WARPS), in
    list order.  Per 32-member round every lane fetches its member's map word
    and center base in one round trip, and four members' partial rows are
    issued back to back before being accumulated in member order (duplicate
    slots take the original ordered slow path).  The warp sums are added to
    dKI in warp order, so the summation order depends only on the membership.
    """

    THREADS = 512
    WARPS = 16
    BATCH = 4
    MAX_QUERIES = 4096  # workspace slab bound; at most 128 bitmap words
    MAX_WORDS = MAX_QUERIES // 32

    def __init__(self, *, ignore_local_block=True, warps=16):
        self.ignore_local_block = ignore_local_block
        self.WARPS = warps
        self.THREADS = warps * 32

    @cute.jit
    def __call__(
        self,
        topk: cute.Tensor,
        metadata: cute.Tensor,
        partial: cute.Tensor,
        bits: cute.Tensor,
        table: cute.Tensor,
        dki: cute.Tensor,
        qbegin: Int32,
        qend: Int32,
        groupbegin: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            topk, metadata, partial, bits, table, dki, qbegin, qend, groupbegin
        ).launch(
            grid=(bits.shape[0], 1, 1),
            block=(self.THREADS, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        topk: cute.Tensor,
        metadata: cute.Tensor,
        partial: cute.Tensor,
        bits: cute.Tensor,
        table: cute.Tensor,
        dki: cute.Tensor,
        qbegin: Int32,
        qend: Int32,
        groupbegin: Int32,
    ):
        local_group = cute.arch.block_idx()[0]
        absolute_group = groupbegin + local_group
        tidx = cute.arch.thread_idx()[0]
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        quartet_base = absolute_group * 4
        smem = cutlass.utils.SmemAllocator()
        warp_sums = smem.allocate_tensor(
            element_type=Float32,
            layout=cute.make_layout((self.WARPS, 4, 128), stride=(512, 128, 1)),
            byte_alignment=16,
        )
        members = smem.allocate_tensor(
            element_type=Int32,
            layout=cute.make_layout(self.MAX_QUERIES),
            byte_alignment=16,
        )
        warp_counts = smem.allocate_tensor(
            element_type=Int32,
            layout=cute.make_layout(self.WARPS),
            byte_alignment=16,
        )
        partial_address = partial.iterator.toint()
        output_address = dki.iterator.toint()
        shared_address = Int32(warp_sums.iterator.toint())
        dimension = lane * 4
        center_count = dki.shape[0]
        chunk_count = metadata.shape[0]
        word_count = cute.ceil_div(chunk_count, 32)
        word = Int32(0)
        if quartet_base < center_count:
            if tidx < word_count:
                word = bits[local_group, tidx]

        # The member prefix also detects empty quartets, avoiding a separate
        # contended touched flag in BuildBitmap.
        count = _popc(word)
        inclusive = count
        for offset in cutlass.range_constexpr(5):
            neighbour = cute.arch.shuffle_sync_up(
                inclusive, 1 << offset, mask_and_clamp=0
            )
            if lane >= (1 << offset):
                inclusive = inclusive + neighbour
        if lane == 31:
            warp_counts[warp] = inclusive
        cute.arch.barrier()
        position = inclusive - count
        total = Int32(0)
        for other in cutlass.range_constexpr(self.WARPS):
            other_count = warp_counts[other]
            if other < warp:
                position = position + other_count
            total = total + other_count
        if total != 0:
            # Warps 0..3 own the final update of center quartet_base + warp:
            # fetch its current dKI now so the load overlaps the combine.
            final_center = cutlass.min(quartet_base + warp, center_count - 1)
            final_address = output_address + (Int64(final_center) * 128 + dimension) * 4
            previous = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            for dim_part in cutlass.range_constexpr(4):
                previous[dim_part] = Float32(0.0)
            if warp < 4:
                fetched = _load_global_v4(final_address)
                for dim_part in cutlass.range_constexpr(4):
                    previous[dim_part] = fetched[dim_part]

            remaining = word
            while remaining != 0:
                members[position] = tidx * 32 + _first_set_bit(remaining)
                remaining = remaining & (remaining - 1)
                position = position + 1
            # Clear the consumed bitmap words for the next BuildBitmap.
            if word != 0:
                bits[local_group, tidx] = Int32(0)
            cute.arch.barrier()

            accum = cute.make_rmem_tensor(cute.make_layout(16), Float32)
            for component in cutlass.range_constexpr(16):
                accum[component] = Float32(0.0)

            per_warp = (total + self.WARPS - 1) // self.WARPS
            member_begin = cutlass.min(warp * per_warp, total)
            member_end = cutlass.min(member_begin + per_warp, total)
            for round_begin in cutlass.range(
                member_begin, member_end, 32, unroll=1
            ):
                lane_index = round_begin + lane
                lane_member = lane_index < member_end
                lane_q = Int32(0)
                lane_packed = Int32(0)
                lane_base = Int32(0)
                if lane_member:
                    lane_q = members[lane_index]
                    lane_packed = lookup_mapping(table, lane_q, absolute_group)
                    lane_base = metadata[lane_q, 4]
                duplicate_mask = cute.arch.vote_ballot_sync(
                    lane_member and (lane_packed & Int32(0x30000)) != 0
                )
                member_mask = cute.arch.vote_ballot_sync(lane_member)
                if duplicate_mask == 0:
                    while member_mask != 0:
                        loaded = []
                        for member in cutlass.range_constexpr(self.BATCH):
                            low_bit = member_mask & (-member_mask)
                            member_mask = member_mask & (member_mask - 1)
                            member_lane = (
                                Int32(31) - Int32(cute.arch.clz(low_bit))
                            ) & 31
                            packed = cute.arch.shuffle_sync(lane_packed, member_lane)
                            center_base = cute.arch.shuffle_sync(lane_base, member_lane)
                            local_q = cute.arch.shuffle_sync(lane_q, member_lane)
                            residue = center_base & 3
                            for center_in_quartet in cutlass.range_constexpr(4):
                                # bucket 1 (the previous quartet's
                                # selection) owns centers below residue.
                                bucket = (
                                    (Int32(center_in_quartet) - residue) >> 31
                                ) & 1
                                encoded = (packed >> (bucket * 8)) & 255
                                row = (
                                    (local_q * 128 + encoded - 1) * 4
                                    + Int32(center_in_quartet)
                                    - residue
                                    + bucket * 4
                                )
                                loaded.append(
                                    _load_partial_pred(
                                        partial_address
                                        + (Int64(row) * 128 + dimension) * 4,
                                        low_bit,
                                        encoded,
                                        quartet_base + center_in_quartet,
                                        center_count,
                                    )
                                )
                        for member in cutlass.range_constexpr(self.BATCH):
                            for center_in_quartet in cutlass.range_constexpr(4):
                                values = loaded[member * 4 + center_in_quartet]
                                for dim_part in cutlass.range_constexpr(4):
                                    component = center_in_quartet * 4 + dim_part
                                    accum[component] = (
                                        accum[component] + values[dim_part]
                                    )
                else:
                    while member_mask != 0:
                        member_lane = _first_set_bit(member_mask)
                        member_mask = member_mask & (member_mask - 1)
                        local_q = cute.arch.shuffle_sync(lane_q, member_lane)
                        center_base = metadata[local_q, 4]
                        residue = center_base & 3
                        packed = lookup_mapping(table, local_q, absolute_group)
                        for bucket in cutlass.range_constexpr(2):
                            encoded_slot = (packed >> (bucket * 8)) & 255
                            duplicate = (packed & (Int32(1) << (16 + bucket))) != 0
                            if duplicate:
                                ln = metadata[local_q, 3]
                                lbx = (metadata[local_q, 1] - 1) // 16
                                if cutlass.const_expr(self.ignore_local_block):
                                    lbx = lbx - 1
                                for slot_group in cutlass.range_constexpr(4):
                                    slot = slot_group * 32 + lane
                                    raw = topk[qbegin + local_q, slot]
                                    physical_base = Int32(0)
                                    match = slot < ln and raw >= 0 and raw <= lbx
                                    if match:
                                        physical_base = center_base + raw * 4
                                        if cutlass.const_expr(bucket == 0):
                                            match = (
                                                physical_base // 4 == absolute_group
                                            )
                                        else:
                                            match = (
                                                residue != 0
                                                and physical_base // 4 + 1
                                                == absolute_group
                                            )
                                    slot_mask = cute.arch.vote_ballot_sync(match)
                                    while slot_mask != 0:
                                        selected_lane = _first_set_bit(slot_mask)
                                        selected_slot = slot_group * 32 + selected_lane
                                        selected_base = cute.arch.shuffle_sync(
                                            physical_base, selected_lane
                                        )
                                        for center_in_quartet in cutlass.range_constexpr(4):
                                            center = quartet_base + center_in_quartet
                                            if (
                                                center < center_count
                                                and center >= selected_base
                                                and center < selected_base + 4
                                            ):
                                                row_in_slot = center - selected_base
                                                partial_row = (
                                                    local_q * 128 + selected_slot
                                                ) * 4 + row_in_slot
                                                values = _load_global_cs_v4(
                                                    partial_address
                                                    + (
                                                        Int64(partial_row) * 128
                                                        + dimension
                                                    )
                                                    * 4
                                                )
                                                for dim_part in cutlass.range_constexpr(4):
                                                    component = (
                                                        center_in_quartet * 4 + dim_part
                                                    )
                                                    accum[component] = (
                                                        accum[component]
                                                        + values[dim_part]
                                                    )
                                        slot_mask = slot_mask & (slot_mask - 1)
                            elif encoded_slot != 0:
                                selected_slot = encoded_slot - 1
                                selected_base = quartet_base + residue - bucket * 4
                                for center_in_quartet in cutlass.range_constexpr(4):
                                    center = quartet_base + center_in_quartet
                                    if (
                                        center < center_count
                                        and center >= selected_base
                                        and center < selected_base + 4
                                    ):
                                        row_in_slot = center - selected_base
                                        partial_row = (
                                            local_q * 128 + selected_slot
                                        ) * 4 + row_in_slot
                                        values = _load_global_cs_v4(
                                            partial_address
                                            + (Int64(partial_row) * 128 + dimension)
                                            * 4
                                        )
                                        for dim_part in cutlass.range_constexpr(4):
                                            component = center_in_quartet * 4 + dim_part
                                            accum[component] = (
                                                accum[component] + values[dim_part]
                                            )

            for center_in_quartet in cutlass.range_constexpr(4):
                component = center_in_quartet * 4
                _store_shared_v4(
                    shared_address
                    + (warp * 512 + center_in_quartet * 128 + dimension) * 4,
                    accum[component],
                    accum[component + 1],
                    accum[component + 2],
                    accum[component + 3],
                )
            cute.arch.barrier()
            if warp < 4 and quartet_base + warp < center_count:
                for dim_part in cutlass.range_constexpr(4):
                    accum[dim_part] = previous[dim_part]
                for reduction_warp in cutlass.range_constexpr(self.WARPS):
                    values = _load_shared_v4(
                        shared_address
                        + (reduction_warp * 512 + warp * 128 + dimension) * 4
                    )
                    for dim_part in cutlass.range_constexpr(4):
                        accum[dim_part] = accum[dim_part] + values[dim_part]
                _store_global_v4(
                    final_address,
                    accum[0],
                    accum[1],
                    accum[2],
                    accum[3],
                )


_COMPILE_CACHE = {}


def compile_helpers(device, ignore_local_block=True, warps=16):
    """Compile symbolic helpers for the architecture and finite warp variants."""
    import torch

    capability = torch.cuda.get_device_capability(device)
    key = (
        "compact_dki_fixed_combine_quartet_member_list_density",
        capability,
        ignore_local_block,
        warps,
    )
    if key in _COMPILE_CACHE:
        return _COMPILE_CACHE[key]
    if capability not in ((10, 0), (10, 3)):
        raise RuntimeError("Compact deterministic KL requires SM100 or SM103")

    query_count, chunk_count, group_count, word_count, center_count, partial_rows = (
        cute.sym_int() for _ in range(6)
    )

    def fake(dtype, shape, alignment=16):
        return cute.runtime.make_fake_compact_tensor(
            dtype,
            shape,
            stride_order=tuple(reversed(range(len(shape)))),
            assumed_align=alignment,
        )

    topk = fake(Int32, (query_count, 128), 4)
    metadata = fake(Int32, (chunk_count, 8))
    bits = fake(Int32, (group_count, word_count), 4)
    table = fake(Int32, (chunk_count, HASH_WORDS), 4)
    partial = fake(Float32, (partial_rows, 128))
    dki = fake(Float32, (center_count, 128))
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    qbegin, qend, groupbegin = Int32(0), Int32(1), Int32(0)
    with torch.cuda.device(device):
        build = compile_or_load(
            ("compact_dki_combine_build", capability, ignore_local_block),
            lambda: cute.compile(
                BuildBitmap(ignore_local_block=ignore_local_block),
                topk,
                metadata,
                bits,
                table,
                qbegin,
                qend,
                groupbegin,
                stream,
                options="--enable-tvm-ffi",
            ),
            log_prefix="kl_deterministic",
        )
        combine = compile_or_load(
            ("compact_dki_combine_combine", *key[1:]),
            lambda: cute.compile(
                CompactDkiCombine(ignore_local_block=ignore_local_block, warps=warps),
                topk,
                metadata,
                partial,
                bits,
                table,
                dki,
                qbegin,
                qend,
                groupbegin,
                stream,
                options="--enable-tvm-ffi",
            ),
            log_prefix="kl_deterministic",
        )
    _COMPILE_CACHE[key] = (build, combine)
    return build, combine
