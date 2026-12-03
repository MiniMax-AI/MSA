"""Host layer of the dense die-aware GEMMs on SM100 / SM103: BF16 dgrad and wgrad and the MXFP8 forward GEMM.

A device with two locality domains (dies) runs every kernel as 2-CTA clusters that claim work items from one list
per die. This module builds those lists on the host (the *plan*: an int32[4096] header + lists, uploaded once per
shape and operand placement), keeps the device buffers of each plan and launches the kernels of the extension.

Die ownership. dgrad distributes the M tiles (256 rows of the output), wgrad the k-tiles (64 tokens). A tile belongs
to the die that holds the middle row of the tile in the anchor operand, according to ``ops.common.locality``. The
anchor is one of the operands with one row per token: dY or out for dgrad, dY or x for wgrad, tried in ascending
order of bytes per row; operands without placement information are skipped, and the first operand with the most even
split of the tiles between the dies is taken. Without placement information all work is on the list of die 0 and the
clusters of die 1 take their items from it. With an all-zero SM table (a device without two locality domains) every
cluster claims as die 0.

Numerics (BF16). Products are accumulated in fp32 in the tensor core. dgrad rounds each output element to BF16
once; wgrad adds fp32 partial sums to main_grad with the TMA reduce-add. Compared with one GEMM that accumulates every
element over K in one pass, only the order of the fp32 additions differs: (1) an item accumulates its k-tiles in
ascending or descending order, alternating between consecutive waves of a die's list; (2) wgrad with per-die k lists
adds one partial per die, in no fixed order; (3) wgrad tail units are cut along K into pieces that each add their own
partial; (4) dgrad tail cells of long K add the fp32 partials of 2 or 4 K parts in K-part order before the single
rounding. The order follows from the plan, hence from the shape, the placement, the cluster count and the L2 size.
"""

from __future__ import annotations

import functools
import heapq
import math
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch

from ops.common import locality

# Geometry of the BF16 kernel (csrc/include/sm100/common/bf16_gemm_config.hpp).
TILE_M = 256  # rows of an M tile: one cluster computes 256 rows, 128 per CTA
TILE_N = 256  # columns of one accumulator half (and of a double-buffered wgrad unit)
UNIT_N = 512  # columns of a full work unit: two accumulator halves of 256 columns
TILE_K = 64  # K positions of a k-tile

# Sizes of the device buffers (csrc/include/sm100/common/config.hpp).
META_INTS = 4096
META_LISTS = 32
WORKSPACE_INTS = 16
MAX_ITEMS_PER_LAUNCH = (1 << 16) - 2
MAX_CLC_CLUSTERS = 65535
SCRATCH_FLAG_INTS = 1 << 19
MAX_DGRAD_FLAG_INTS = 8192
SCRATCH_CELL_FLOATS = 128 * 128
MAX_K_PIECES = 16
CELLS_PER_TAIL_UNIT = 8

# Plan header indices (enum MetaIndex in csrc/include/sm100/device/tile_scheduler.cuh).
META_IDENTITY_M = 0
META_IDENTITY_K = 1
META_NUM_N_UNITS = 2
META_M_GROUP = 3
META_TAIL_UNITS0 = 4
META_TAIL_UNITS1 = 5
META_B_EVICT_FIRST = 6
META_A_EVICT_LAST = 7
META_NUM_SMS = 8
META_C_EVICT_FIRST = 9
META_M_COUNT0 = 10
META_M_COUNT1 = 11
META_M_OFFSET0 = 12
META_M_OFFSET1 = 13
META_K_COUNT0 = 14
META_K_COUNT1 = 15
META_K_OFFSET0 = 16
META_K_OFFSET1 = 17
META_DETERMINISTIC = 18
META_SPLIT = 19
META_PACE = 20
META_K_PART_TAIL = 21
META_N_GROUP = 22
META_A_EVICT_FIRST = 23
META_B_EVICT_LAST = 24
META_K_PIECE_TAIL = 25
META_CLUSTER_LAUNCH_CONTROL = 26
META_ITEM_LISTS = 28
META_HALF_UNIT = 29
META_FULL_UNITS = 30
META_WGRAD_EVICT_FIRST = 31

KIND_DGRAD = 0
KIND_WGRAD = 1

# Ownership rule of a wgrad plan (WgradOwnership in csrc/api/bf16_planner.hpp).
#   WGRAD_KSPLIT  split the token reduction across dies (default).
#   WGRAD_MOWNER  assign each 256-row output tile to one die, including all its K parts.
#   WGRAD_AUTO    choose by operand sizes, placement and plan capacity.
WGRAD_KSPLIT = 0
WGRAD_MOWNER = 1
WGRAD_AUTO = 2
WGRAD_OWNERSHIP = {"ksplit": WGRAD_KSPLIT, "mowner": WGRAD_MOWNER, "auto": WGRAD_AUTO}
# Plan entries the dense kernel takes as a launch parameter (kInlineMetaInts in bf16_gemm_kernel.cuh).
INLINE_META_INTS = 1024

# Tuning constants of the BF16 planner (_plan explains each where it is used).
GROUP_M = 8  # M tiles per raster group
GROUP_M_WIDE = 12  # M tiles per raster group when the A panels of 12 M tiles fit the L2 budget
L2_BUDGET = 0.36  # share of the reported L2 size that the resident panels of a group may take
PANEL_HEADROOM = 1.06  # headroom factor on the panel bytes when a group is sized to the budget
NGRP_GAIN = 0.9  # the N-grouped raster is taken when it reads less than this share of the bytes
DKN_MIN_KTILES = 128  # dgrad: fewest k-tiles for which tail units are also cut along K
LONG_LIST_WAVES = 8  # wgrad: a list of at least this many waves gets the longer tail
QUARTER_MARGIN = 0.05  # wgrad: unit-times that quarter pieces must gain over halves to be used
KPC_MIN_KTILES = 16  # wgrad: fewest k-tiles of a K piece (2 pieces from 32 k-tiles, 3 from 48)
MIN_SPLIT_KTILES = 8  # wgrad: fewest k-tiles of a call whose k-tiles are divided between the dies
SHORT_LIST_UNITS_PER_CLUSTER = 24  # wgrad: the kernel re-cuts the tail of shorter per-die lists itself
SMART_TAIL_MAX_WAVES = 28  # wgrad (id_k != 0): max waves for wave-remainder minimal-RMW tail sizing
SMART_TAIL_MAX_KTILES = 64  # wgrad (id_k != 0): max k-tiles for unconditional wave-remainder tail sizing
MAX_MAILBOX_TAIL_UNITS = 255  # mailbox word holds at most 255 tail units per die


def ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def _tile_domain1_bytes(
    t: torch.Tensor, block_rows: int, nblocks: int
) -> Optional[tuple[list[int], list[int], int, int]]:
    """Exact domain-1 bytes and total bytes per block of ``block_rows`` rows of ``t``; None without placement."""

    rows = t.shape[0]
    row_bytes = t.stride(0) * t.element_size()
    info = locality.stripe_info(t) if rows > 0 else None
    if info is None or rows <= 0 or row_bytes <= 0 or info.stripe_bytes <= 0:
        return None
    stripe = int(info.stripe_bytes)
    first_domain = int(info.start_domain)
    base_offset = t.data_ptr() - int(info.base)
    active = t.shape[1] * t.element_size()

    def domain1_prefix(offset: int) -> int:
        whole, remainder = divmod(offset, stripe)
        return ((whole + first_domain) // 2) * stripe + ((whole + first_domain) % 2) * remainder

    d1_bytes, tot_bytes = [], []
    for tile in range(nblocks):
        first = tile * block_rows
        count = min(block_rows, rows - first)
        offset = base_offset + first * row_bytes
        total = count * active
        if active == row_bytes:
            d1 = domain1_prefix(offset + total) - domain1_prefix(offset)
        else:
            d1 = sum(domain1_prefix(start + active) - domain1_prefix(start)
                     for start in range(offset, offset + count * row_bytes, row_bytes))
        d1_bytes.append(d1)
        tot_bytes.append(total)
    return d1_bytes, tot_bytes, sum(d1_bytes), sum(tot_bytes)


def block_domains(t: torch.Tensor, block_rows: int, nblocks: int) -> Optional[np.ndarray]:
    """Die (0 or 1) of each of the ``nblocks`` blocks of ``block_rows`` consecutive rows of ``t``: the die that holds
    the middle row of the block, ``min(rows - 1, first row + block_rows // 2)``. None when ``t`` has no placement
    information."""

    runs = locality.row_domains(t)
    if not runs or any(d is None for _, _, d in runs):
        return None
    rows = t.shape[0]
    bounds = np.fromiter((hi for _, hi, _ in runs), dtype=np.int64, count=len(runs))
    dies = np.fromiter((int(d) for _, _, d in runs), dtype=np.int64, count=len(runs))
    if bounds[-1] != rows or (np.diff(bounds) <= 0).any() or ((dies != 0) & (dies != 1)).any():
        raise RuntimeError(f"row domains must ascend to row {rows} with domain 0 or 1, got {runs[:4]} ...")
    mids = np.minimum(rows - 1, np.arange(nblocks, dtype=np.int64) * block_rows + block_rows // 2)
    # run of a row = the first run whose end lies above the row
    return dies[np.minimum(np.searchsorted(bounds, mids, side="right"), len(runs) - 1)]


def anchor_order(operands):
    """Anchor operands ``[(tag, tensor)]`` in ascending bytes per row (most rows per stripe first, so the fewest tiles
    straddle a stripe boundary); the sort is stable."""

    return sorted(operands, key=lambda c: c[1].stride(0) * c[1].element_size())


@dataclass
class DevicePlan:
    """A cached plan with its device buffers.

    meta: int32[META_INTS] plan (None until a grouped plan needs one); ws: int32[WORKSPACE_INTS] claim counters (zero
    between launches); kernel_items: work items as the kernel counts them (the grid of a cluster-launch-control launch
    has one cluster per item plus the resident clusters); scratch_ints: K-split scratch entries the plan needs (0:
    none); stream / uploaded: the stream of the upload and an event behind it; extra: further device tensors of the
    plan (grouped launches); host: host-side state of the plan (grouped launches)."""

    meta: Optional[torch.Tensor]
    ws: torch.Tensor
    kernel_items: int
    scratch_ints: int
    stream: int
    uploaded: torch.cuda.Event
    extra: tuple = ()
    host: dict = field(default_factory=dict)


class PlanCache:
    """LRU cache of DevicePlan objects with ``capacity`` entries. Plans used during CUDA Graph capture are pinned for
    the lifetime of the cache, because a captured graph keeps their device addresses."""

    def __init__(self, capacity: int):
        self.capacity = int(capacity)
        self._plans: OrderedDict = OrderedDict()
        self._pinned: dict = {}

    def get(self, key):
        plan = self._pinned.get(key)
        if plan is not None:
            return plan
        plan = self._plans.get(key)
        if plan is not None:
            self._plans.move_to_end(key)
        return plan

    def put(self, key, plan):
        self._plans[key] = plan
        if len(self._plans) > self.capacity:
            self._plans.popitem(last=False)

    def pin(self, key, plan):
        if key not in self._pinned:
            self._pinned[key] = plan
            self._plans.pop(key, None)


def upload_plan(arrays, device) -> tuple:
    """Copy numpy int32 arrays to new device tensors on the current stream (pinned staging, no host wait); returns
    the tensors and an event recorded behind the copies."""

    tensors = []
    for array in arrays:
        host = torch.from_numpy(np.ascontiguousarray(array, dtype=np.int32)).pin_memory()
        dev = torch.empty(host.numel(), dtype=torch.int32, device=device)
        dev.copy_(host, non_blocking=True)
        tensors.append(dev)
    uploaded = torch.cuda.Event()
    uploaded.record()
    return tuple(tensors), uploaded


def launch_stream() -> Optional[torch.cuda.Stream]:
    """The current stream of a launch, or None while the current stream is capturing a CUDA Graph."""

    return None if torch.cuda.is_current_stream_capturing() else torch.cuda.current_stream()


def prepare_plan_for_launch(cache: PlanCache, key, plan: DevicePlan, stream: Optional[torch.cuda.Stream]) -> bool:
    """Order a launch of ``plan`` on ``stream`` (launch_stream()) after the plan's upload, and keep the plan alive for a
    graph that captures the launch (stream None). Returns True when the stream was made to wait for the upload (an
    event wait now precedes the launch)."""

    if stream is None:
        # The plan was built and uploaded before the capture (torch.cuda.graph synchronises the device before it
        # starts capturing); a captured graph keeps the plan's device addresses, so the plan is never evicted.
        cache.pin(key, plan)
        return False
    waited = False
    if plan.stream != stream.cuda_stream:
        if not plan.uploaded.query():
            stream.wait_event(plan.uploaded)
            waited = True
        for t in (plan.meta, plan.ws, *plan.extra):
            if t is not None:
                t.record_stream(stream)
    return waited


class Bf16GemmPlanner:
    """Plans, device buffers and launches of the BF16 dgrad / wgrad kernel for one CUDA device."""

    def __init__(self, extension, device: torch.device, sm_table: torch.Tensor, sms_die1: int, plan_cache_size: int):
        self.ext = extension
        self.device = device
        with torch.cuda.device(device):
            n_sms, max_clusters, l2_bytes = extension.bf16_gemm_init()
        self.n_sms = int(n_sms)
        self.maxc = int(max_clusters)
        self.l2_bytes = int(l2_bytes)
        self.sm_table = sm_table
        self.n1 = int(sms_die1)
        self.plans = PlanCache(plan_cache_size)
        max_dgrad_cells = 2 * (self.maxc // 8 + 1) * CELLS_PER_TAIL_UNIT
        dgrad_bound = SCRATCH_FLAG_INTS + max_dgrad_cells * 4 * SCRATCH_CELL_FLOATS
        self._scratch_buf = ScratchBuffer(device, min_ints=dgrad_bound)
        self._extra_scratches: list[ScratchBuffer] = []
        self.wgrad_ownership = WGRAD_KSPLIT
        self.deterministic = False
        # Claim counters of the launches planned in C++ (launch_planned): the kernel leaves them zero,
        # and launches through one planner are stream-ordered, so one buffer serves all of them.
        self._ws = torch.zeros(WORKSPACE_INTS, dtype=torch.int32, device=device)
        self._ws_use = StreamUse()
        self._ws_use.allocated()
        self._seen_shapes: set = set()

    # ---- plan ----------------------------------------------------------------------------------------------
    def _plan(
        self,
        kind: int,
        M: int,
        N: int,
        K: int,
        anchors,
        tile_dies=None,
        c_anchor: Optional[torch.Tensor] = None,
        wgrad_ownership: int = WGRAD_KSPLIT,
        deterministic: bool = False,
    ) -> np.ndarray:
        """The plan of one product C[M, N] = A[M, K] x B[K, N] as an int32 numpy array of META_INTS entries. dgrad
        passes (M, N, K) = (T, K_in, N_out), wgrad (N_out, K_in, T). ``anchors``: [(tag, tensor)] in preference order,
        the operands whose placement can define the ownership of the M tiles (dgrad) or of the k-tiles (wgrad);
        ``tile_dies`` replaces them with the die of every M tile (grouped dgrad).

        Vocabulary: pair = one CTA pair (cluster); a launch has at most ``pairs`` = maxc of them and each computes
        one item at a time. wave = the items that the pairs compute at the same time. unit-time = the time a pair
        needs for one full work unit. A panel / B panel = the operand bytes of one M tile / one N unit over the k list
        of an item, 2 bytes per element.

        The planner decides, in this order: (1) the ownership, (2) the raster of the item lists and the L2 policies
        of the operand loads, (3) the tail, i.e. the cut of the last units of each list into smaller pieces, (4) the
        paced steal. No decision changes which products are summed for an output element. For output-owned
        non-deterministic wgrad on two dies, ``self.n1`` sizes the per-die M-tile split and the wave-remainder tail;
        all other plans do not depend on the SM split. Raises ValueError when the plan exceeds a limit of the kernel
        (item count, list capacity)."""

        dgrad = kind == KIND_DGRAD
        det_wgrad = not dgrad and bool(deterministic)
        mc, nc, kt = ceil_div(M, TILE_M), ceil_div(N, UNIT_N), ceil_div(K, TILE_K)
        m_lists, k_lists = [list(range(mc)), []], [list(range(kt)), []]
        id_m, id_k = 1, 1
        # (1) Ownership. Every anchor operand with placement information yields the die of each tile (M tiles for
        # dgrad, k-tiles for wgrad). A later operand replaces an earlier one only when it splits the tiles more evenly
        # between the dies; an operand that lies inside a single stripe would put every tile on one die. Without
        # placement information the defaults above stay: identity flags 1 and every tile on die 0's list.
        d_best = None
        m_owner = False
        # M ownership stores one explicit index per M tile across the two lists.
        try_mowner = wgrad_ownership == WGRAD_MOWNER or (
            wgrad_ownership == WGRAD_AUTO and mc <= META_INTS - META_LISTS
        )
        if det_wgrad:
            c_heavy = 4.0 * M * N > 2.0 * K * (M + N)
            if (
                try_mowner
                and c_anchor is not None
                and c_anchor.shape[0] > 0
                and (wgrad_ownership == WGRAD_MOWNER or c_heavy)
            ):
                m_owner = True
                id_m = 0
                d = block_domains(c_anchor, TILE_M, mc)
                if d is not None and 0 < int((d == 1).sum()) < mc:
                    m_lists = [np.flatnonzero(d == 0).tolist(), np.flatnonzero(d == 1).tolist()]
                else:
                    half_m = (mc + 1) // 2
                    m_lists = [list(range(half_m)), list(range(half_m, mc))]
            elif kt >= MIN_SPLIT_KTILES:
                half_k = kt // 2
                k_lists = [list(range(half_k)), list(range(half_k, kt))]
                id_k = 0
        else:
            if not dgrad and try_mowner and c_anchor is not None:
                huge_act = 2 * K * (M + N) > 8 * self.l2_bytes
                c_heavy = (5 * M * N > 2 * K * (M + N)) if huge_act else (4 * M * N > K * (M + N))
                if mc >= 2 and 0 < self.n1 < self.n_sms:
                    tb = _tile_domain1_bytes(c_anchor, TILE_M, mc)
                    if tb is not None:
                        d1_b, tot_b, sum_d1, sum_tot = tb
                        if 0 < sum_d1 < sum_tot and (wgrad_ownership == WGRAD_MOWNER or c_heavy):
                            k1 = max(1, min(mc - 1, (2 * mc * self.n1 + self.n_sms) // (2 * self.n_sms)))

                            def _cmp_frac1(a: int, b: int) -> int:
                                lhs = d1_b[a] * tot_b[b]
                                rhs = d1_b[b] * tot_b[a]
                                return -1 if lhs > rhs else (1 if lhs < rhs else 0)

                            order = sorted(range(mc), key=functools.cmp_to_key(_cmp_frac1))
                            die1_set = set(order[:k1])
                            m_lists = [
                                [i for i in range(mc) if i not in die1_set],
                                [i for i in range(mc) if i in die1_set],
                            ]
                            m_owner = True
                            id_m = 0
                else:
                    d = block_domains(c_anchor, TILE_M, mc)
                    if d is not None:
                        n1 = int((d == 1).sum())
                        if mc - n1 > 0 and n1 > 0 and (wgrad_ownership == WGRAD_MOWNER or c_heavy):
                            m_owner = True
                            m_lists = [np.flatnonzero(d == 0).tolist(), np.flatnonzero(d == 1).tolist()]
                            id_m = 0
            if m_owner:
                pass
            elif tile_dies is not None:
                d_best = (0, tile_dies)
            else:
                for _, t in anchors:
                    d = block_domains(t, TILE_M if dgrad else TILE_K, mc if dgrad else kt)
                    if d is None:
                        continue
                    imb = abs(int((d == 0).sum()) - int((d == 1).sum()))
                    if d_best is None or imb < d_best[0]:
                        d_best = (imb, d)
            if d_best is not None:
                d = d_best[1]
                if dgrad:
                    m_lists = [np.flatnonzero(d == 0).tolist(), np.flatnonzero(d == 1).tolist()]
                    id_m = 0
                else:
                    k_lists = [np.flatnonzero(d == 0).tolist(), np.flatnonzero(d == 1).tolist()]
                    id_k = 0
                    if k_lists[0] and k_lists[1] and kt < MIN_SPLIT_KTILES:
                        big = 0 if len(k_lists[0]) >= len(k_lists[1]) else 1
                        k_lists[big] = sorted(k_lists[0] + k_lists[1])
                        k_lists[1 - big] = []
        if id_k == 0:
            mcount = [mc if k_lists[d] else 0 for d in (0, 1)]
            kcount = [len(k_lists[0]), len(k_lists[1])]
        else:
            mcount = [len(m_lists[0]), len(m_lists[1])]
            kcount = [kt, kt]
        pairs = self.maxc
        k_elems = max(kcount) * TILE_K
        units_512 = (mcount[0] + mcount[1]) * nc
        use_half = False
        if not dgrad and not det_wgrad:
            if id_k == 0:
                use_half = not (k_elems >= 4096 and nc > 1)
            else:
                use_half = not (k_elems >= 16384 and units_512 >= 12 * pairs)

        def _layout_and_tail(half_flag: bool):
            wgrad_nd = not dgrad and not det_wgrad
            unit_n = TILE_N if half_flag else UNIT_N
            nc_eff = ceil_div(N, unit_n)
            units = (mcount[0] + mcount[1]) * nc_eff
            budget = L2_BUDGET * self.l2_bytes
            grp = GROUP_M_WIDE if GROUP_M_WIDE * TILE_M * k_elems * 2 <= budget else GROUP_M
            a_res = 1 if grp == GROUP_M_WIDE else 0
            if dgrad and not a_res and grp * TILE_M * k_elems * 2 <= budget:
                a_res = 1
            if a_res and not (wgrad_nd and (k_elems <= 1536 or nc_eff <= 4)):
                gmax = int(budget // (TILE_M * k_elems * 2 * PANEL_HEADROOM))
                mt = max(mcount)
                if gmax > GROUP_M_WIDE and mt > 0:
                    ngroups = ceil_div(mt, gmax)
                    grp = max(GROUP_M_WIDE, ceil_div(mt, ngroups))
            b_ef = 0 if (wgrad_nd and k_elems <= 4096) else a_res
            ngrp, a_ef, b_el = 0, 0, 0
            if a_res or (wgrad_nd and M > N):
                a_pan, b_pan = TILE_M * k_elems * 2, unit_n * k_elems * 2
                mt = max(mcount)
                h = int(budget // (b_pan * PANEL_HEADROOM))
                if mt > 0 and nc_eff > 1 and h >= 2:
                    m_bytes = mt * a_pan + ceil_div(mt, grp) * nc_eff * b_pan
                    ng = ceil_div(nc_eff, h)
                    h = ceil_div(nc_eff, ng)
                    n_bytes = ng * mt * a_pan + nc_eff * b_pan
                    if n_bytes < NGRP_GAIN * m_bytes:
                        ngrp = h
                        a_ef = 0 if (wgrad_nd and (mt * a_pan + nc_eff * b_pan) * 2 <= self.l2_bytes) else 1
                        b_el, a_res, b_ef = 1, 0, 0
            r = units % pairs
            split, ns, dkn = 2, 0, 0
            if dgrad and 0 < r and 4 * r <= pairs:
                split, ns, dkn = 4, r // 2 + 1, (1 if kt >= DKN_MIN_KTILES and not deterministic else 0)
                if dkn:
                    split = 8
            elif 2 * r <= pairs:
                ns = r + 2 if 2 * (r + 2) <= pairs else r
            if (
                not dgrad
                and min([u for u in (mcount[0] * nc_eff, mcount[1] * nc_eff) if u] or [0]) >= LONG_LIST_WAVES * pairs
            ):
                ns = max(ns, pairs // 2)
            if (
                not dgrad
                and not det_wgrad
                and id_k == 0
                and r > 0
                and min([kcount[d] for d in (0, 1) if mcount[d]] or [0]) >= 2
                and math.ceil(4 * units / pairs) / 4 + QUARTER_MARGIN < math.ceil(2 * units / pairs) / 2
            ):
                split, ns, dkn = 4, r // 2 + 1, 1
            kpc = 0
            if not dgrad and not det_wgrad:
                kmin = min([kcount[d] for d in (0, 1) if mcount[d]] or [0]) if id_k == 0 else kt
                ns_k = max(ceil_div(r, 2), pairs // 2)
                s_k = 3 if kmin >= 3 * KPC_MIN_KTILES else (2 if kmin >= 2 * KPC_MIN_KTILES else 0)
                if s_k >= 2:
                    split, ns, dkn, kpc = s_k, ns_k, 0, 1
            ns0 = ns if mcount[0] else 0
            ns1 = ns if mcount[1] else 0
            if half_flag and not dgrad and not det_wgrad and id_k != 0:
                p0, p1 = (self.n_sms - self.n1) // 2, self.n1 // 2
                p_tot = (p0 + p1) if (p0 > 0 and p1 > 0) else pairs
                if p_tot > 0 and (units < SMART_TAIL_MAX_WAVES * p_tot or kt <= SMART_TAIL_MAX_KTILES):
                    wf, rem = divmod(units, p_tot)
                    if rem == 0:
                        ns0, ns1, split, dkn, kpc = 0, 0, 2, 0, 0
                    else:
                        best_num, best_den, best_s = 1, 1, 0
                        for sc in (2, 3, 4):
                            if kt >= sc * MIN_SPLIT_KTILES:
                                w_num = ceil_div(sc * rem, p_tot)
                                if 50 * w_num * best_den + 3 * sc * best_den < 50 * best_num * sc:
                                    best_num, best_den, best_s = w_num, sc, sc
                        if best_s == 0:
                            ns0, ns1, split, dkn, kpc = 0, 0, 2, 0, 0
                        else:
                            split, dkn, kpc = best_s, 0, 1
                            if p0 > 0 and p1 > 0 and mcount[0] > 0 and mcount[1] > 0:
                                u0, u1 = mcount[0] * nc_eff, mcount[1] * nc_eff
                                ns0 = max(0, min(min(u0, MAX_MAILBOX_TAIL_UNITS), u0 - wf * p0))
                                ns1 = max(0, min(min(u1, MAX_MAILBOX_TAIL_UNITS), u1 - wf * p1))
                            else:
                                ns0 = min(rem, MAX_MAILBOX_TAIL_UNITS) if mcount[0] else 0
                                ns1 = min(rem, MAX_MAILBOX_TAIL_UNITS) if mcount[1] else 0
            items = sum(mcount[d] * nc_eff + (split - 1) * min(mcount[d] * nc_eff, (ns0, ns1)[d]) for d in (0, 1))
            if id_k == 0 and not det_wgrad:
                items = max(items, (mcount[0] + mcount[1]) * nc_eff + 3 * 2 * pairs)
            return nc_eff, grp, ngrp, a_res, b_ef, a_ef, b_el, split, ns0, ns1, dkn, kpc, items

        if use_half:
            nc_eff, grp, ngrp, a_res, b_ef, a_ef, b_el, split, ns0, ns1, dkn, kpc, items = _layout_and_tail(True)
            if items > MAX_ITEMS_PER_LAUNCH:
                use_half = False
        if not use_half:
            nc_eff, grp, ngrp, a_res, b_ef, a_ef, b_el, split, ns0, ns1, dkn, kpc, items = _layout_and_tail(False)
            if items > MAX_ITEMS_PER_LAUNCH:
                raise ValueError(f"too many work items ({items} > {MAX_ITEMS_PER_LAUNCH}): M {M} N {N} K {K}")
        c_ef = 1 if dgrad else 0
        pace = 1 if dgrad else 0
        wgrad_ef = 1 if (not dgrad and not det_wgrad and id_k != 0 and (a_res != 0 or b_el != 0)) else 0
        meta = np.zeros(META_INTS, dtype=np.int32)
        hdr = {
            META_IDENTITY_M: id_m,
            META_IDENTITY_K: id_k,
            META_NUM_N_UNITS: nc_eff,
            META_M_GROUP: grp,
            META_TAIL_UNITS0: ns0,
            META_TAIL_UNITS1: ns1,
            META_B_EVICT_FIRST: b_ef,
            META_A_EVICT_LAST: a_res,
            META_NUM_SMS: self.n_sms,
            META_C_EVICT_FIRST: c_ef,
            META_SPLIT: split,
            META_PACE: pace,
            META_K_PART_TAIL: dkn,
            META_N_GROUP: ngrp,
            META_A_EVICT_FIRST: a_ef,
            META_B_EVICT_LAST: b_el,
            META_K_PIECE_TAIL: kpc,
            META_M_COUNT0: mcount[0],
            META_M_COUNT1: mcount[1],
            META_K_COUNT0: kcount[0],
            META_K_COUNT1: kcount[1],
            META_DETERMINISTIC: 1 if deterministic else 0,
            META_HALF_UNIT: 1 if use_half else 0,
            META_WGRAD_EVICT_FIRST: wgrad_ef,
        }
        # the lists follow the header back to back; a list is stored only when its identity flag is 0, its offset is
        # written in any case
        off = META_LISTS
        for key, lst in (
            (META_M_OFFSET0, m_lists[0]),
            (META_M_OFFSET1, m_lists[1]),
            (META_K_OFFSET0, k_lists[0]),
            (META_K_OFFSET1, k_lists[1]),
        ):
            hdr[key] = off
            if (key in (META_M_OFFSET0, META_M_OFFSET1) and id_m == 0) or (
                key in (META_K_OFFSET0, META_K_OFFSET1) and id_k == 0
            ):
                n = len(lst)
                if off + n > META_INTS:
                    raise ValueError(f"tile lists do not fit the plan ({off + n} > {META_INTS}): M {M} N {N} K {K}")
                meta[off : off + n] = lst
                off += n
        for k, v in hdr.items():
            meta[k] = v
        return meta

    def kernel_items(self, meta: np.ndarray, kind: int) -> int:
        """Number of work items of the launch as the kernel counts them (make_schedule and die_items in
        tile_scheduler.cuh): the plan's tail, except that for wgrad with per-die k lists, both dies with clusters and
        short lists (fewer than 24 units per cluster on a die) the kernel re-cuts the tail itself into 2 N halves x 2
        K halves of the last u_d mod p_d units of each die."""

        def g(i):
            return int(meta[i])

        nc = g(META_NUM_N_UNITS)
        mc = [g(META_M_COUNT0), g(META_M_COUNT1)]
        kc = [g(META_K_COUNT0), g(META_K_COUNT1)]
        ns = [g(META_TAIL_UNITS0), g(META_TAIL_UNITS1)]
        wgrad = kind == KIND_WGRAD
        kpc = wgrad and g(META_K_PIECE_TAIL) != 0
        sp = g(META_SPLIT)
        split = min(max(sp, 2), MAX_K_PIECES) if kpc else (sp if sp in (4, 8) else 2)
        p0, p1 = (g(META_NUM_SMS) - self.n1) // 2, self.n1 // 2
        u = [mc[0] * nc, mc[1] * nc]
        if (
            wgrad
            and g(META_DETERMINISTIC) == 0
            and g(META_IDENTITY_K) == 0
            and p0 > 0
            and p1 > 0
            and min(kc) > 0
            and min(mc) > 0
            and (u[0] < SHORT_LIST_UNITS_PER_CLUSTER * p0 or u[1] < SHORT_LIST_UNITS_PER_CLUSTER * p1)
        ):
            ns, split = [u[0] % p0, u[1] % p1], 4
        return sum(u[d] + (split - 1) * min(u[d], ns[d]) for d in (0, 1))

    def scratch_ints(self, meta: np.ndarray, kind: int = KIND_DGRAD, M: int = 0, N: int = 0) -> int:
        """K-split scratch entries a plan needs: 8 cells per tail unit for dgrad K-part tails, or one 128 x 128 fp32
        slot plus two flag ints per output cell for deterministic two-die K-split wgrad; 0 otherwise."""

        if kind == KIND_WGRAD:
            if (
                int(meta[META_DETERMINISTIC])
                and int(meta[META_IDENTITY_K]) == 0
                and int(meta[META_K_COUNT0]) > 0
                and int(meta[META_K_COUNT1]) > 0
            ):
                ncells = ceil_div(M, 128) * ceil_div(N, 128)
                return SCRATCH_FLAG_INTS + ncells * SCRATCH_CELL_FLOATS
            return 0
        if not int(meta[META_K_PART_TAIL]):
            return 0
        nc, split = int(meta[META_NUM_N_UNITS]), int(meta[META_SPLIT])
        tail = [min(int(meta[META_TAIL_UNITS0 + d]), int(meta[META_M_COUNT0 + d]) * nc) for d in (0, 1)]
        ncells = (tail[0] + tail[1]) * CELLS_PER_TAIL_UNIT
        if 2 * ncells > MAX_DGRAD_FLAG_INTS:
            raise ValueError(f"too many dgrad K-split cells ({ncells})")
        return SCRATCH_FLAG_INTS + ncells * (split // 2) * SCRATCH_CELL_FLOATS

    def _scratch_slot(self, slot: int) -> ScratchBuffer:
        if slot == 0:
            return self._scratch_buf
        while len(self._extra_scratches) < slot:
            self._extra_scratches.append(ScratchBuffer(self.device, min_ints=SCRATCH_FLAG_INTS))
        return self._extra_scratches[slot - 1]

    def peek_scratch(self, slot: int, stream: Optional[torch.cuda.Stream]) -> Optional[torch.Tensor]:
        if slot == 0:
            return self._scratch_buf.peek(stream)
        if slot - 1 < len(self._extra_scratches):
            return self._extra_scratches[slot - 1].peek(stream)
        return None

    def scratch(self, ints: int, stream: Optional[torch.cuda.Stream], *, slot: int = 0) -> Optional[torch.Tensor]:
        """The K-split scratch buffer for stream slot ``slot`` (0 for single-stream launches, 0..S-1 for concurrent
        streams in ``wgrad_many``). Flags are zero between launches."""

        return self._scratch_slot(slot).get(ints, stream)

    def plan(self, kind: int, M: int, N: int, K: int, anchors, c_anchor: Optional[torch.Tensor] = None) -> tuple:
        """(key, DevicePlan) of one call from the cache; on a miss it is built, uploaded and cached. Cache key: the
        kind, (M, N, K) and (tag, data_ptr, stride(0)) of every anchor operand, i.e. the shape and the address ranges
        whose placement defines the ownership."""

        key = (kind, M, N, K) + tuple((tag, t.data_ptr(), t.stride(0)) for tag, t in anchors)
        if c_anchor is not None:
            key += (("C", c_anchor.data_ptr(), c_anchor.stride(0), self.wgrad_ownership),)
        if self.deterministic:
            key += (("det", True),)
        plan = self.plans.get(key)
        if plan is not None:
            return key, plan
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "a GEMM plan cannot be built during CUDA Graph capture; run the call once with the same shapes and "
                "tensors before capturing it"
            )
        meta = self._plan(
            kind,
            M,
            N,
            K,
            anchors,
            c_anchor=c_anchor,
            wgrad_ownership=self.wgrad_ownership,
            deterministic=self.deterministic,
        )
        scratch_ints = self.scratch_ints(meta, kind, M, N)
        kitems = self.kernel_items(meta, kind)
        meta[META_CLUSTER_LAUNCH_CONTROL] = 1
        (meta_dev,), uploaded = upload_plan([meta], self.device)
        ws = torch.zeros(WORKSPACE_INTS, dtype=torch.int32, device=self.device)
        plan = DevicePlan(meta_dev, ws, kitems, scratch_ints, torch.cuda.current_stream().cuda_stream, uploaded)
        self.plans.put(key, plan)
        return key, plan

    def launch(
        self, kind: int, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, key, plan: DevicePlan, *, slot: int = 0
    ) -> None:
        """One launch on the current stream: one cluster per item plus the resident clusters (cluster launch
        control: a cluster takes a further item only after cancelling a cluster of the grid that has not started)."""

        stream = launch_stream()
        prepare_plan_for_launch(self.plans, key, plan, stream)
        clusters = min(MAX_CLC_CLUSTERS, plan.kernel_items + self.maxc)
        self.ext.bf16_gemm(
            kind,
            a,
            b,
            c,
            self.sm_table,
            plan.meta,
            plan.ws,
            self.scratch(plan.scratch_ints, stream, slot=slot),
            self.n1,
            clusters,
        )

    # ---- plan and launch in C++ (no device plan, no host-to-device copy) ----------------------------------
    @staticmethod
    def placement(*tensors) -> list:
        """(placed, base, stripe_bytes, start_domain) of each tensor's die-striped segment, flattened."""

        out = []
        for t in tensors:
            info = locality.stripe_info(t) if t.numel() else None
            if info is None:
                out.extend((0, 0, 0, 0))
            else:
                out.extend((1, int(info.base), int(info.stripe_bytes), int(info.start_domain)))
        return out

    def ws_for(self, stream: Optional[torch.cuda.Stream]) -> torch.Tensor:
        """The planner's claim counters for a launch on ``stream`` (launch_stream())."""

        self._ws_use.use(self._ws, stream)
        return self._ws

    def launch_planned(self, kind: int, a, b, c, anchors, *, zero_c: bool = False) -> bool:
        """Plan one call in C++ and launch it on the current stream with the plan as a launch parameter.
        ``anchors``: the three operands whose placement the planner reads (dgrad: dY, out, out; wgrad: dY,
        x, main_grad). False (nothing launched) when the plan does not fit the launch parameters; the
        caller then plans on the host (plan / launch)."""

        stream = launch_stream()
        shape_key = (kind, a.shape, b.shape, self.deterministic)
        if stream is None and shape_key not in self._seen_shapes:
            raise RuntimeError(
                "a GEMM plan cannot be built during CUDA Graph capture; run the call once with the same shapes and "
                "tensors before capturing it"
            )
        placement = self.placement(*anchors)
        scratch = self.peek_scratch(0, stream)
        args = (self.sm_table, self.ws_for(stream))
        limits = (
            self.n_sms,
            self.n1,
            self.maxc,
            self.l2_bytes,
            placement,
            self.wgrad_ownership,
            zero_c,
            self.deterministic,
        )
        status, value, _ = self.ext.bf16_gemm_planned(kind, a, b, c, *args, scratch, *limits)
        if status == 0:  # the plan has K-split cells and the scratch buffer is not allocated or too small
            scratch = self.scratch(value, stream, slot=0)
            status, value, _ = self.ext.bf16_gemm_planned(kind, a, b, c, *args, scratch, *limits)
        if status == 1 and stream is not None:
            self._seen_shapes.add(shape_key)
        return status == 1

    def plan_dgrad(self, weight: torch.Tensor, grad_output: torch.Tensor, out: torch.Tensor) -> tuple:
        """Plan of ``out = grad_output @ weight``: (M, N, K) = (T, K_in, N_out); A = grad_output, B = weight."""

        T, n_out = grad_output.shape
        k_in = weight.shape[1]
        return self.plan(KIND_DGRAD, T, k_in, n_out, anchor_order([("A", grad_output), ("C", out)]))

    def plan_wgrad(
        self, input: torch.Tensor, grad_output: torch.Tensor, main_grad: Optional[torch.Tensor] = None
    ) -> tuple:
        """Plan of ``main_grad += grad_output^T @ input``: (M, N, K) = (N_out, K_in, T); A = grad_output^T,
        B = input."""

        T, n_out = grad_output.shape
        k_in = input.shape[1]
        anchors = anchor_order([("A", grad_output), ("B", input)])
        if self.wgrad_ownership == WGRAD_KSPLIT or main_grad is None:
            return self.plan(KIND_WGRAD, n_out, k_in, T, anchors)
        return self.plan(KIND_WGRAD, n_out, k_in, T, anchors, c_anchor=main_grad)

# Geometry and tuning constants of the MXFP8 planner.
MXFP8_UNIT_N = 384  # columns of a work unit: half X of 256 plus half Y of 128
MXFP8_NARROW_N = 256  # columns of a narrow unit (half X only)
MXFP8_SCALE_VECTOR = 32  # K elements per E8M0 scale
NARROW_WAVES = 64  # calls with fewer units per cluster end on narrow (256-column, half X) units
SIM_WAVES = 32  # calls with more units per cluster keep the narrow-split rule (their last wave is a small part)
NARROW_SEARCH = 9  # full-width unit counts tried below N // 384 by the narrow-split rule
SIM_SEARCH = 12  # full-width unit counts tried below N // 384 by the claim simulation
SIM_GAIN = 0.003  # a simulated split replaces the rule's when it ends at least 0.3 % earlier
SIM_UNIT_BOUNDARY_CYCLES = 1100.0  # cost of a unit boundary in the claim simulation, in tensor-core cycles
SIM_CACHE = 256  # cached claim simulations per planner


def swizzled_scale_bytes(rows: int, cols: int) -> int:
    """Bytes of the GEMM-swizzled scales of a [rows, cols] scale matrix: [round_up(rows, 128), round_up(cols, 4)]."""

    return ceil_div(max(rows, 1), 128) * 128 * ceil_div(cols, 4) * 4


class StreamUse:
    """Streams other than the allocation stream that have used a long-lived device buffer: the first use on each one
    is recorded with ``record_stream``, so that the caching allocator does not hand the memory out again (when the
    buffer is replaced or freed) before that stream's work on it has completed."""

    def __init__(self):
        self._alloc_stream: Optional[int] = None
        self._recorded: set = set()

    def allocated(self) -> None:
        self._alloc_stream = torch.cuda.current_stream().cuda_stream
        self._recorded = set()

    def use(self, buffer: torch.Tensor, stream: Optional[torch.cuda.Stream]) -> None:
        if stream is None:
            return  # capturing: a captured buffer is kept alive by its owner instead
        sid = stream.cuda_stream
        if sid != self._alloc_stream and sid not in self._recorded:
            buffer.record_stream(stream)
            self._recorded.add(sid)


class ScratchBuffer:
    """Zero-initialised int32 scratch buffer of a BF16 planner (K-split cell flags + fp32 slots).

    Kernels reset every flag word they touch before returning, so one buffer serves any number of stream-ordered
    launches. A buffer captured in a CUDA Graph is retained when a later non-captured call grows the allocation;
    growing during capture raises.
    """

    GRANULE = 1 << 18  # 256K int32 = 1 MiB

    def __init__(self, device: torch.device, min_ints: int = 0):
        self.device = device
        self.min_ints = int(min_ints)
        self._buffer: Optional[torch.Tensor] = None
        self._captured = False
        self._retained: list = []
        self._use = StreamUse()

    def peek(self, stream: Optional[torch.cuda.Stream]) -> Optional[torch.Tensor]:
        if self._buffer is None:
            return None
        if stream is None:
            self._captured = True
        self._use.use(self._buffer, stream)
        return self._buffer

    def get(self, ints: int, stream: Optional[torch.cuda.Stream]) -> Optional[torch.Tensor]:
        if ints == 0:
            return None
        capturing = stream is None
        if self._buffer is None or self._buffer.numel() < ints:
            if capturing:
                raise RuntimeError(
                    "a GEMM plan cannot be built during CUDA Graph capture; run the call once with the same shapes "
                    "and tensors before capturing it"
                )
            if self._captured:
                self._retained.append(self._buffer)
            need = self.min_ints if ints <= self.min_ints else ceil_div(ints, self.GRANULE) * self.GRANULE
            current = torch.cuda.current_stream(self.device)
            if stream is not None and stream.cuda_stream != current.cuda_stream:
                with torch.cuda.stream(stream):
                    self._buffer = torch.zeros(need, dtype=torch.int32, device=self.device)
                    self._use.allocated()
            else:
                self._buffer = torch.zeros(need, dtype=torch.int32, device=self.device)
                self._use.allocated()
            self._captured = False
        if capturing:
            self._captured = True
        self._use.use(self._buffer, stream)
        return self._buffer


class GrowableBuffer:
    """A device byte buffer of a planner that grows to the largest size requested: the converted scales of the GEMM
    launches. Launches through one planner are stream-ordered, so one buffer serves every launch; the streams that use
    it are recorded (StreamUse), so a buffer replaced by a larger one is not reused while their work is in flight. A
    buffer that a CUDA Graph captured is kept alive when the buffer grows later; growing is not possible during a
    capture."""

    GRANULE = 1 << 20

    def __init__(self, device: torch.device):
        self.device = device
        self._buffer: Optional[torch.Tensor] = None
        self._captured = False
        self._retained: list = []
        self._use = StreamUse()

    def get(self, nbytes: int, stream: Optional[torch.cuda.Stream]) -> torch.Tensor:
        """The buffer (at least ``nbytes``) for a launch on ``stream`` (launch_stream(): None while capturing)."""
        capturing = stream is None
        if self._buffer is None or self._buffer.numel() < nbytes:
            if capturing:
                raise RuntimeError(
                    "a GEMM workspace cannot grow during CUDA Graph capture; run the call once with the same shapes "
                    "before capturing it"
                )
            if self._captured:
                self._retained.append(self._buffer)
            self._buffer = torch.empty(ceil_div(max(nbytes, 1), self.GRANULE) * self.GRANULE, dtype=torch.uint8,
                                       device=self.device)
            self._use.allocated()
            self._captured = False
        if capturing:
            self._captured = True
        self._use.use(self._buffer, stream)
        return self._buffer


class Mxfp8GemmPlanner:
    """Plans, device buffers and launches of the MXFP8 forward kernel for one CUDA device.

    Die ownership: with die information, each die gets the M tiles (256 rows) whose activation rows it holds, those
    with the most rows on die 1 first, balanced to the die-1 share of the SMs so that both lists end together without
    stealing; without placement or die information one list. N is cut into 384-wide units, and calls with few units per
    cluster end on 256-wide narrow units (rule plus a claim simulation). Every output element is one fp32 chain over K
    in ascending order."""

    def __init__(self, extension, device: torch.device, sm_table: torch.Tensor, sms_die1: int, l2_bytes: int,
                 plan_cache_size: int):
        self.ext = extension
        self.device = device
        with torch.cuda.device(device):
            n_sms, max_clusters = extension.mxfp8_gemm_init()
        self.n_sms = int(n_sms)
        self.maxc = int(max_clusters)
        self.l2_bytes = int(l2_bytes)
        self.sm_table = sm_table
        self.n1 = int(sms_die1)
        self.plans = PlanCache(plan_cache_size)
        self.scales = GrowableBuffer(device)
        self._sim_cache: OrderedDict = OrderedDict()

    # ---- plan ----------------------------------------------------------------------------------------------
    def _plan(self, M: int, N: int, kbytes: int, m_dies: Optional[np.ndarray]) -> tuple:
        """(meta, items) of C[M, N]: M tiles of 256 rows, N units of 384 columns (narrow 256-column units at the end
        of each list when _narrow_split chooses them), every item over all k-tiles, no tail pieces, M- or N-grouped
        raster and L2 policies as the BF16 dgrad planner (bytes per row of a k list = kbytes). Die ownership: m_dies
        (die per M tile) -> per-die lists of M tiles over all N units; else one list (die 0)."""

        mc, nc = ceil_div(M, TILE_M), ceil_div(N, MXFP8_UNIT_N)
        nfull = 0
        nf, nt = self._narrow_split(mc, N, kbytes)
        if nt:
            nfull, nc = nf, nf + nt
        if m_dies is None:
            lists, id_m = [list(range(mc)), []], 1
            counts = [mc, 0]
            mt_max = mc
        else:
            lists, id_m = [np.flatnonzero(m_dies == 0).tolist(), np.flatnonzero(m_dies == 1).tolist()], 0
            counts = [len(lists[0]), len(lists[1])]
            mt_max = max(counts)
        budget = L2_BUDGET * self.l2_bytes
        a_pan, b_pan = TILE_M * kbytes, MXFP8_UNIT_N * kbytes
        grp = GROUP_M_WIDE if GROUP_M_WIDE * a_pan <= budget else GROUP_M
        a_res = 1 if grp * a_pan <= budget else 0
        if a_res:
            gmax = int(budget // (a_pan * PANEL_HEADROOM))
            if m_dies is not None and mt_max * a_pan <= budget and (counts[0] + counts[1]) * a_pan <= 2 * gmax * a_pan:
                # per-die lists split in proportion to uneven cluster counts (e.g. 23 / 25 M tiles on a GPU whose dies
                # have 70 / 78 SMs): the longer list stays one A-resident group as long as both lists together hold no
                # more A panels than two groups of the even split would
                gmax = max(gmax, mt_max)
            if gmax > GROUP_M_WIDE and mt_max > 0:
                ngroups = ceil_div(mt_max, gmax)
                grp = max(GROUP_M_WIDE, ceil_div(mt_max, ngroups))
        per_die = m_dies is not None
        b_ef = a_res
        ngrp, a_ef, b_el = 0, 0, 0
        if per_die and not a_res:
            # both dies stream their own M group at the same time: half groups keep the A panels in flight at one list's
            grp = max(2, GROUP_M // 2)
            # long K (A panels too large to stay resident): N-grouped raster -- a group of h N units is walked over all
            # M tiles of each die's list, its W panels (both dies use the same ones at the same time) stay in L2
            h = int(budget // (b_pan * PANEL_HEADROOM))
            if h >= 2 and (nfull or nc) > h:
                ngrp, a_ef, b_el = (min(h, nfull) if nfull else h), 1, 1
        if a_res and not per_die:
            h = int(budget // (b_pan * PANEL_HEADROOM))
            if mt_max > 0 and nc > 1 and h >= 2:
                m_bytes = mt_max * a_pan + ceil_div(mt_max, grp) * nc * b_pan
                ng = ceil_div(nc, h)
                h = ceil_div(nc, ng)
                n_bytes = ng * mt_max * a_pan + nc * b_pan
                if n_bytes < NGRP_GAIN * m_bytes:
                    ngrp, a_ef, b_el, a_res, b_ef = (min(h, nfull) if nfull else h), 1, 1, 0, 0
        items = (counts[0] + counts[1]) * nc
        if items > MAX_ITEMS_PER_LAUNCH:
            raise ValueError(f"too many work items ({items} > {MAX_ITEMS_PER_LAUNCH}): M {M} N {N}")
        meta = np.zeros(META_INTS, dtype=np.int32)
        hdr = {
            META_IDENTITY_M: id_m,
            META_IDENTITY_K: 1,
            META_NUM_N_UNITS: nc,
            META_M_GROUP: grp,
            META_TAIL_UNITS0: 0,
            META_TAIL_UNITS1: 0,
            META_B_EVICT_FIRST: b_ef,
            META_A_EVICT_LAST: a_res,
            META_NUM_SMS: self.n_sms,
            META_C_EVICT_FIRST: 1,
            META_SPLIT: 2,
            # per-die M lists sized to the dies' clusters: own list first, steal at the end
            META_PACE: 0 if per_die else 1,
            META_K_PART_TAIL: 0,
            META_N_GROUP: ngrp,
            META_A_EVICT_FIRST: a_ef,
            META_B_EVICT_LAST: b_el,
            META_K_PIECE_TAIL: 0,
            META_M_COUNT0: counts[0],
            META_M_COUNT1: counts[1],
            META_K_COUNT0: 0,
            META_K_COUNT1: 0,
            META_CLUSTER_LAUNCH_CONTROL: 1,
            META_FULL_UNITS: nfull,
        }
        off = META_LISTS
        for key, lst in ((META_M_OFFSET0, lists[0]), (META_M_OFFSET1, lists[1])):
            hdr[key] = off
            if id_m == 0:
                if off + len(lst) > META_INTS:
                    raise ValueError(f"die lists do not fit the plan: M {M} N {N}")
                meta[off : off + len(lst)] = lst
                off += len(lst)
        hdr[META_K_OFFSET0] = hdr[META_K_OFFSET1] = off
        for k, v in hdr.items():
            meta[k] = v
        return meta, items

    def _narrow_split(self, mc: int, N: int, kbytes: int) -> tuple:
        """(nfull, ntail): N as nfull units of 384 columns then ntail units of 256 (half X), handed out after all the
        384-wide units, so the last, partly filled wave of a call with few units per cluster ends on 2/3-size items.
        Only when a cluster gets fewer than NARROW_WAVES units, with at least one narrow unit per cluster and no column
        computed twice or left out; else (ceil(N / 384), 0). With fewer than SIM_WAVES units per cluster a claim
        simulation of the per-die lists (_sim_split) may pick another split of N."""

        clusters = max(1, self.n_sms // 2)
        if mc * N / (MXFP8_UNIT_N * clusters) >= NARROW_WAVES:
            return ceil_div(N, MXFP8_UNIT_N), 0
        need = ceil_div(clusters, max(1, mc))
        rule = None
        for nf in range(N // MXFP8_UNIT_N, max(-1, N // MXFP8_UNIT_N - NARROW_SEARCH), -1):
            rem = N - nf * MXFP8_UNIT_N
            if rem > 0 and rem % MXFP8_NARROW_N == 0 and rem // MXFP8_NARROW_N >= need:
                rule = (nf, rem // MXFP8_NARROW_N)
                break
        if rule is None:
            return ceil_div(N, MXFP8_UNIT_N), 0
        if mc * N / (MXFP8_UNIT_N * clusters) < SIM_WAVES:
            best = self._sim_split(mc, N, kbytes, rule)
            if best is not None:
                rule = best
        # the kernel reads nfull = 0 as "no narrow units": an all-narrow split is not expressible
        return rule if rule[0] > 0 else (ceil_div(N, MXFP8_UNIT_N), 0)

    def _sim_split(self, mc: int, N: int, kbytes: int, rule: tuple) -> Optional[tuple]:
        """The (nfull, ntail) split of N among the alternatives (384-wide units then 256-wide ones) whose simulated
        per-die claiming (own list first, then steal; per-item boundary cost; seeded jitter) ends at least SIM_GAIN
        earlier than the rule's split, else None. A function of the shape and the clusters per die only."""

        p1 = self.n1 // 2
        p = [max(0, self.n_sms // 2 - p1), p1]
        key = (mc, N, kbytes, p[0], p[1])
        if key in self._sim_cache:
            self._sim_cache.move_to_end(key)
            return self._sim_cache[key]
        if p[0] <= 0 or p[1] <= 0:
            p = [max(1, self.n_sms // 2), 0]
        t1 = int(round(mc * p[1] / max(1, sum(p))))
        tiles = [mc - t1, t1]
        oh = SIM_UNIT_BOUNDARY_CYCLES / ((kbytes // 128) * 512.0)  # unit boundary, in 256-wide unit MMA times

        def makespan(nf, nx):
            tot = 0.0
            for seed in range(4):
                rnd = np.random.default_rng(seed + 1)
                lists = [[1.5] * (nf * tiles[d]) + [1.0] * (nx * tiles[d]) for d in (0, 1)]
                ptr = [0, 0]
                ev = []
                for d in (0, 1):
                    for _ in range(p[d]):
                        ev.append((float(rnd.uniform(0, 0.05)), d))
                heapq.heapify(ev)
                end = 0.0
                while ev:
                    t, d = heapq.heappop(ev)
                    o = 1 - d
                    if ptr[d] < len(lists[d]):
                        it = lists[d][ptr[d]]
                        ptr[d] += 1
                    elif ptr[o] < len(lists[o]):
                        it = lists[o][ptr[o]]
                        ptr[o] += 1
                    else:
                        end = max(end, t)
                        continue
                    heapq.heappush(ev, (t + it * (1.0 + float(rnd.uniform(-0.02, 0.02))) + oh, d))
                tot += end
            return tot / 4

        base = makespan(rule[0], rule[1])
        best, best_t = None, base * (1 - SIM_GAIN)
        for nf in range(N // MXFP8_UNIT_N, max(0, N // MXFP8_UNIT_N - SIM_SEARCH), -1):
            rem = N - nf * MXFP8_UNIT_N
            if rem <= 0 or rem % MXFP8_NARROW_N or (nf, rem // MXFP8_NARROW_N) == rule:
                continue
            t = makespan(nf, rem // MXFP8_NARROW_N)
            if t < best_t:
                best, best_t = (nf, rem // MXFP8_NARROW_N), t
        self._sim_cache[key] = best
        if len(self._sim_cache) > SIM_CACHE:
            self._sim_cache.popitem(last=False)
        return best

    def _rows_on_die1(self, t: torch.Tensor, block_rows: int, nblocks: int) -> Optional[np.ndarray]:
        """Fraction of the rows of each block of t placed on die 1 (numpy float per block), None without placement."""

        runs = locality.row_domains(t)
        if not runs or any(d is None for _, _, d in runs):
            return None
        rows = t.shape[0]
        lo = np.fromiter((a for a, _, _ in runs), dtype=np.int64, count=len(runs))
        hi = np.fromiter((b for _, b, _ in runs), dtype=np.int64, count=len(runs))
        d1 = np.fromiter((1 if int(d) == 1 else 0 for _, _, d in runs), dtype=np.int64, count=len(runs))
        b0 = np.arange(nblocks, dtype=np.int64) * block_rows
        b1 = np.minimum(b0 + block_rows, rows)
        # overlap of every block with every die-1 run
        ov = np.clip(np.minimum(b1[:, None], hi[None, :]) - np.maximum(b0[:, None], lo[None, :]), 0, None)
        return (ov * d1[None, :]).sum(axis=1) / np.maximum(b1 - b0, 1)

    def _balanced_dies(self, frac1: np.ndarray) -> np.ndarray:
        """Die per M tile with die 1 getting its share of the SMs (sms_die1 / n_sms) of the tiles, those with the most
        rows on die 1 first."""

        mc = len(frac1)
        k1 = int(round(mc * self.n1 / max(1, self.n_sms)))
        d = np.zeros(mc, dtype=np.int64)
        d[np.argsort(-frac1, kind="stable")[:k1]] = 1
        return d

    def plan(self, x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> tuple:
        """(key, DevicePlan) of out[T, N] = x[T, K] @ w[N, K]^T from the cache; built and uploaded on a miss. Cache key:
        the shape and (data_ptr, stride(0)) of x and out (the placement of x decides the ownership)."""

        T, K = x.shape
        N = w.shape[0]
        anchors = anchor_order([("A", x), ("C", out)])
        key = ("mxfp8", T, N, K) + tuple((tag, t.data_ptr(), t.stride(0)) for tag, t in anchors)
        plan = self.plans.get(key)
        if plan is not None:
            return key, plan
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "a GEMM plan cannot be built during CUDA Graph capture; run the call once with the same shapes and "
                "tensors before capturing it"
            )
        m_dies = None
        if 0 < self.n1 < self.n_sms:
            # the activation rows decide (the A reads are the die-local stream of an M list); the tiles are balanced to
            # the dies' cluster counts so that both lists end together without pacing
            f1 = self._rows_on_die1(x, TILE_M, ceil_div(T, TILE_M))
            if f1 is not None:
                m_dies = self._balanced_dies(f1)
        meta, items = self._plan(T, N, K, m_dies)
        (meta_dev,), uploaded = upload_plan([meta], self.device)
        ws = torch.zeros(WORKSPACE_INTS, dtype=torch.int32, device=self.device)
        plan = DevicePlan(meta_dev, ws, items, 0, torch.cuda.current_stream().cuda_stream, uploaded)
        self.plans.put(key, plan)
        return key, plan

    def launch(self, x, x_scale, w, w_scale, out, key, plan: DevicePlan) -> None:
        """The scale swizzle of both operands and the GEMM on the current stream: one cluster per item plus the
        resident clusters (cluster launch control)."""

        T, K = x.shape
        N = w.shape[0]
        cols = K // MXFP8_SCALE_VECTOR
        x_bytes = ceil_div(swizzled_scale_bytes(T, cols), 256) * 256
        stream = launch_stream()
        buffer = self.scales.get(x_bytes + swizzled_scale_bytes(N, cols), stream)
        x_swizzled, w_swizzled = buffer[:x_bytes], buffer[x_bytes:]
        prepare_plan_for_launch(self.plans, key, plan, stream)
        clusters = min(MAX_CLC_CLUSTERS, plan.kernel_items + self.maxc)
        self.ext.mxfp8_gemm(
            x, x_scale, x_swizzled, w, w_scale, w_swizzled, out, self.sm_table, plan.meta, plan.ws, self.n1, clusters
        )


__all__ = [
    "INLINE_META_INTS",
    "WGRAD_AUTO",
    "WGRAD_KSPLIT",
    "WGRAD_MOWNER",
    "WGRAD_OWNERSHIP",
    "Bf16GemmPlanner",
    "DevicePlan",
    "GrowableBuffer",
    "Mxfp8GemmPlanner",
    "PlanCache",
    "StreamUse",
]
