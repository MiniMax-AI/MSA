"""Host layer of the grouped die-aware GEMMs on SM100 / SM103: the NVFP4 routed-expert forward GEMM and the NVFP4
expert dgrad.

NVFP4 expert dgrad. dX_e = dY_e @ dequant(W_e) for every expert with rows; the weights are dequantized exactly into a
BF16 workspace and the dgrads of up to 16 experts run as one launch of the BF16 kernel. With die information, k_in a
multiple of 1024, n_out a multiple of 64 and the workspace in die-striped memory, the call splits by N: N half h of
every expert is dequantized into workspace slots on die h by SMs of die h, and die h computes the N units of half h,
so every weight k-tile is read from local memory (die split). Otherwise the M tiles of each expert follow the
placement of its dY or dX rows (M split). Every output row is overwritten, never accumulated.

NVFP4 forward. Up to 16 experts share N and K; expert e owns m_e consecutive rows of one output. One launch computes
all experts: the plan lists the experts' 256-row M tiles back to back. With the experts' weights in die-striped memory
every work unit (M tile, N unit) is listed on the die that holds the unit's weight rows (each die computes its local N
units for all M tiles); without weight placement, or with all weights on one die, the M tiles are divided by the
placement of the activation or output rows (the more even split), else one list. The compact E4M3 scales are converted
into the GEMM layout inside the launch. SM103 runs K = 96 MMAs on 448-column units, SM100 K = 64 MMAs on 384-column
units; both accumulate in fp32 over K in ascending order and round alpha * acc to BF16 once.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Optional

import numpy as np
import torch

from ops.common import locality

from .gemm_sm100 import (
    KIND_DGRAD,
    GROUP_M,
    GROUP_M_WIDE,
    L2_BUDGET,
    MAX_CLC_CLUSTERS,
    MAX_ITEMS_PER_LAUNCH,
    META_A_EVICT_FIRST,
    META_A_EVICT_LAST,
    META_B_EVICT_FIRST,
    META_B_EVICT_LAST,
    META_C_EVICT_FIRST,
    META_CLUSTER_LAUNCH_CONTROL,
    META_IDENTITY_K,
    META_IDENTITY_M,
    META_INTS,
    META_ITEM_LISTS,
    META_K_COUNT0,
    META_K_COUNT1,
    META_K_OFFSET0,
    META_K_OFFSET1,
    META_K_PART_TAIL,
    META_K_PIECE_TAIL,
    META_LISTS,
    META_M_COUNT0,
    META_M_COUNT1,
    META_M_GROUP,
    META_M_OFFSET0,
    META_M_OFFSET1,
    META_N_GROUP,
    META_NUM_N_UNITS,
    META_NUM_SMS,
    META_PACE,
    META_SPLIT,
    META_TAIL_UNITS0,
    META_TAIL_UNITS1,
    NGRP_GAIN,
    PANEL_HEADROOM,
    TILE_M,
    WORKSPACE_INTS,
    Bf16GemmPlanner,
    DevicePlan,
    GrowableBuffer,
    PlanCache,
    StreamUse,
    anchor_order,
    block_domains,
    ceil_div,
    launch_stream,
    prepare_plan_for_launch,
    upload_plan,
)

GROUP_MAX = 16  # experts of one grouped launch
NVFP4_UNIT_N = 384  # columns of a work unit of the K = 64 format
NVFP4_WIDE_UNIT_N = 448  # columns of a work unit of the K = 96 format (half Y of 192 columns)
NVFP4_WIDE_UNIT_BLOCKS = 4  # 128-row blocks of the converted weight scales per wide unit
NVFP4_K_TILE = 256  # elements of K per k-tile
NVFP4_SCALE_VECTOR = 16  # elements of K per E4M3 scale
MAX_LIST_ITEMS = 1 << 16  # entries of one explicit item list (16-bit N unit / M tile fields)
MAX_LIST_M_TILES = 1 << 15
MAX_GROUP_M_TILES = META_INTS - META_LISTS  # M tiles of one launch group (expert of each tile in m_owner)
PLACEMENT_GRANULE = 2 << 20  # allocation granularity of locality-domain memory: a granule lies on one die
SLOT_ROWS = 64  # weight rows of a die-split workspace slot (one k-tile)
DIE_SPLIT_K_IN = 1024  # die split: k_in a multiple of this (N units of both halves)
SLOT_TABLE_MAX = 8192  # die split: slot table entries


def nvfp4_scale_row_blocks(rows: int, wide_weight: bool) -> int:
    """128-row blocks of the converted scales of one operand: the wide-unit layout of the weight (4 blocks per 448
    rows) or the plain one."""

    if wide_weight:
        return NVFP4_WIDE_UNIT_BLOCKS * ceil_div(rows, NVFP4_WIDE_UNIT_N)
    return ceil_div(rows, 128)


def nvfp4_swizzled_scale_bytes(rows: int, k: int, wide_weight: bool) -> int:
    cols = k // NVFP4_SCALE_VECTOR
    return max(nvfp4_scale_row_blocks(rows, wide_weight), 1) * 128 * ceil_div(cols, 4) * 4


class Nvfp4GroupedFpropPlanner:
    """Plans, device buffers and launches of the NVFP4 grouped forward kernel for one CUDA device."""

    def __init__(self, extension, device: torch.device, sm_table: torch.Tensor, sms_die1: int, l2_bytes: int,
                 wide: bool, plan_cache_size: int):
        self.ext = extension
        self.device = device
        with torch.cuda.device(device):
            n_sms, max_clusters = extension.nvfp4_grouped_gemm_init()
        self.n_sms = int(n_sms)
        self.maxc = int(max_clusters)
        self.l2_bytes = int(l2_bytes)
        self.sm_table = sm_table
        self.n1 = int(sms_die1)
        self.wide = bool(wide)
        self.unit_n = NVFP4_WIDE_UNIT_N if wide else NVFP4_UNIT_N
        self.plans = PlanCache(plan_cache_size)
        self.scales = GrowableBuffer(device)

    # ---- plan ----------------------------------------------------------------------------------------------
    def _plan(self, M: int, N: int, kbytes: int, m_dies: Optional[np.ndarray]) -> tuple:
        """(meta, items) of C[M, N]: M tiles of 256 rows split between the dies by m_dies (die per M tile, or None:
        all on die 0's list), N units of unit_n columns, every item over all k-tiles, no tail pieces, paced steal,
        M- or N-grouped raster and L2 policies as the BF16 dgrad planner (bytes per row of a k list = kbytes)."""

        unit_n = self.unit_n
        mc, nc = ceil_div(M, TILE_M), ceil_div(N, unit_n)
        if m_dies is None:
            m_lists, id_m = [list(range(mc)), []], 1
        else:
            m_lists, id_m = [np.flatnonzero(m_dies == 0).tolist(), np.flatnonzero(m_dies == 1).tolist()], 0
        mcount = [len(m_lists[0]), len(m_lists[1])]
        budget = L2_BUDGET * self.l2_bytes
        a_pan, b_pan = TILE_M * kbytes, unit_n * kbytes
        grp = GROUP_M_WIDE if GROUP_M_WIDE * a_pan <= budget else GROUP_M
        a_res = 1 if grp * a_pan <= budget else 0
        if a_res:
            gmax = int(budget // (a_pan * PANEL_HEADROOM))
            mt = max(mcount)
            if gmax > GROUP_M_WIDE and mt > 0:
                ngroups = ceil_div(mt, gmax)
                grp = max(GROUP_M_WIDE, ceil_div(mt, ngroups))
        b_ef = a_res
        ngrp, a_ef, b_el = 0, 0, 0
        if a_res:
            mt = max(mcount)
            h = int(budget // (b_pan * PANEL_HEADROOM))
            if mt > 0 and nc > 1 and h >= 2:
                m_bytes = mt * a_pan + ceil_div(mt, grp) * nc * b_pan
                ng = ceil_div(nc, h)
                h = ceil_div(nc, ng)
                n_bytes = ng * mt * a_pan + nc * b_pan
                if n_bytes < NGRP_GAIN * m_bytes:
                    # A keeps the normal L2 policy: the N units of an M tile run near-concurrently
                    ngrp, a_ef, b_el, a_res, b_ef = h, 0, 1, 0, 0
        items = (mcount[0] + mcount[1]) * nc
        if items > MAX_ITEMS_PER_LAUNCH:
            raise ValueError(f"too many work items ({items} > {MAX_ITEMS_PER_LAUNCH}): M {M} N {N}")
        meta = np.zeros(META_INTS, dtype=np.int32)
        hdr = {
            META_IDENTITY_M: id_m, META_IDENTITY_K: 1, META_NUM_N_UNITS: nc, META_M_GROUP: grp,
            META_TAIL_UNITS0: 0, META_TAIL_UNITS1: 0, META_B_EVICT_FIRST: b_ef, META_A_EVICT_LAST: a_res,
            META_NUM_SMS: self.n_sms, META_C_EVICT_FIRST: 1, META_SPLIT: 2, META_PACE: 1, META_K_PART_TAIL: 0,
            META_N_GROUP: ngrp, META_A_EVICT_FIRST: a_ef, META_B_EVICT_LAST: b_el, META_K_PIECE_TAIL: 0,
            META_M_COUNT0: mcount[0], META_M_COUNT1: mcount[1], META_K_COUNT0: 0, META_K_COUNT1: 0,
            META_CLUSTER_LAUNCH_CONTROL: 1,
        }
        off = META_LISTS
        for key, lst in ((META_M_OFFSET0, m_lists[0]), (META_M_OFFSET1, m_lists[1])):
            hdr[key] = off
            if id_m == 0:
                if off + len(lst) > META_INTS:
                    raise ValueError(f"M-tile lists do not fit the plan: M {M}")
                meta[off : off + len(lst)] = lst
                off += len(lst)
        hdr[META_K_OFFSET0] = hdr[META_K_OFFSET1] = off
        for k, v in hdr.items():
            meta[k] = v
        return meta, items

    def _items_by_weight(self, owner, nc: int, weights) -> Optional[list]:
        """Explicit per-die item lists that put every (M tile, N unit) on the die holding the unit's weight rows: each
        die computes its local N units of every M tile (M tile major, N unit fastest). The weight panel of an item
        (unit_n rows x K) is larger than its activation panel plus output tile, so this moves fewer bytes between the
        dies than placing items by their activation rows. None without weight placement or with all items on one die."""

        wd = {}
        for e in sorted(set(owner)):
            d = block_domains(weights[e], self.unit_n, nc)
            if d is None:
                return None
            wd[e] = d
        lists = [[], []]
        for t, e in enumerate(owner):
            de = wd[e]
            for n in range(nc):
                lists[int(de[n])].append((t << 16) | n)
        if not lists[0] or not lists[1]:
            return None
        return lists

    def _plan_lists(self, M: int, lists, items_off: int) -> tuple:
        """meta of a launch with explicit per-die item lists (see _items_by_weight): NC = 1, list d of length MCOUNTd at
        MOFFd relative to meta[META_ITEM_LISTS] = items_off in the m_owner upload; activation panels with the normal L2
        policy (an M tile's N units run near-concurrently), weights evict-last, output evict-first, paced steal."""

        items = len(lists[0]) + len(lists[1])
        if items > MAX_ITEMS_PER_LAUNCH or max(len(lists[0]), len(lists[1])) >= MAX_LIST_ITEMS or \
                ceil_div(M, TILE_M) >= MAX_LIST_M_TILES:
            raise ValueError(f"too many work items ({items}) for M {M}")
        meta = np.zeros(META_INTS, dtype=np.int32)
        hdr = {
            META_IDENTITY_M: 0, META_IDENTITY_K: 1, META_NUM_N_UNITS: 1, META_M_GROUP: 1, META_TAIL_UNITS0: 0,
            META_TAIL_UNITS1: 0, META_B_EVICT_FIRST: 0, META_A_EVICT_LAST: 0, META_NUM_SMS: self.n_sms,
            META_C_EVICT_FIRST: 1, META_SPLIT: 2, META_PACE: 1, META_K_PART_TAIL: 0, META_N_GROUP: 0,
            META_A_EVICT_FIRST: 0, META_B_EVICT_LAST: 1, META_K_PIECE_TAIL: 0, META_M_COUNT0: len(lists[0]),
            META_M_COUNT1: len(lists[1]), META_M_OFFSET0: 0, META_M_OFFSET1: len(lists[0]), META_K_COUNT0: 0,
            META_K_COUNT1: 0, META_K_OFFSET0: META_LISTS, META_K_OFFSET1: META_LISTS,
            META_CLUSTER_LAUNCH_CONTROL: 1, META_ITEM_LISTS: items_off,
        }
        for k, v in hdr.items():
            meta[k] = v
        return meta, items

    def plan(self, N: int, kbytes: int, rows, anchors_per_expert, weights) -> tuple:
        """(key, DevicePlan, bases) of a grouped launch: the experts' 256-row M tiles back to back (expert e owns tiles
        [bases[e], bases[e] + ceil(rows_e / 256))); with weight placement every item is listed on the die of its weight
        rows, otherwise each M tile is owned by the die of its rows in the expert's anchor (activation rows or output
        rows, the more even split). Device buffers of the plan: meta, ws, m_owner (expert of each M tile, then the item
        lists) and the swizzle flags (one per 128-row block of the converted scales)."""

        key = ("nvfp4", N, kbytes, tuple(rows)) + tuple(
            (tag, t.data_ptr(), t.stride(0)) for anc in anchors_per_expert for tag, t in anc
        ) + tuple((w.data_ptr(), w.stride(0)) for w in weights)
        plan = self.plans.get(key)
        if plan is not None:
            return key, plan, plan.host["bases"]
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "a GEMM plan cannot be built during CUDA Graph capture; run the call once with the same shapes and "
                "tensors before capturing it"
            )
        owner, dies, bases, placed = [], [], [], True
        for e, (m, anc) in enumerate(zip(rows, anchors_per_expert)):
            mc = ceil_div(m, TILE_M)
            bases.append(len(owner))
            owner += [e] * mc
            if mc == 0:
                continue
            best = None
            for _, t in anc:
                d = block_domains(t, TILE_M, mc)
                if d is None:
                    continue
                imb = abs(int((d == 0).sum()) - int((d == 1).sum()))
                if best is None or imb < best[0]:
                    best = (imb, d)
            if best is None:
                placed = False
                dies.append(np.zeros(mc, dtype=np.int64))
            else:
                dies.append(best[1])
        nc = ceil_div(N, self.unit_n)
        lists = self._items_by_weight(owner, nc, weights) if placed else None
        own_list = list(owner)
        if lists is not None:
            meta, items = self._plan_lists(len(owner) * TILE_M, lists, len(owner))
            own_list += lists[0] + lists[1]
        else:
            m_dies = np.concatenate(dies) if placed else None
            meta, items = self._plan(len(owner) * TILE_M, N, kbytes, m_dies)
        row_blocks = sum(
            nvfp4_scale_row_blocks(N, self.wide) + nvfp4_scale_row_blocks(m, False) for m in rows if m > 0
        )
        (meta_dev, owner_dev), uploaded = upload_plan(
            [meta, np.asarray(own_list, dtype=np.int32)], self.device
        )
        ws = torch.zeros(WORKSPACE_INTS, dtype=torch.int32, device=self.device)
        flags = torch.zeros(max(row_blocks, 1), dtype=torch.int64, device=self.device)
        plan = DevicePlan(meta_dev, ws, items, 0, torch.cuda.current_stream().cuda_stream, uploaded,
                          extra=(owner_dev, flags), host={"bases": bases, "fresh": True})
        self.plans.put(key, plan)
        return key, plan, bases

    def launch(self, weights, inputs, out: torch.Tensor, rows, key, plan: DevicePlan, bases) -> None:
        """One grouped launch on the current stream. It is a programmatic dependent of the preceding kernel unless the
        call put copies (a new plan) or a stream wait in front of it: the kernel reads the plan before it waits for the
        preceding kernel."""

        N, kbytes = weights[0][0].shape
        K = 2 * kbytes
        offsets, total = [], 0
        for m in rows:
            for nbytes in (nvfp4_swizzled_scale_bytes(N, K, self.wide), nvfp4_swizzled_scale_bytes(m, K, False)):
                offsets.append(total)
                total += ceil_div(nbytes, 256) * 256
        stream = launch_stream()
        scale_workspace = self.scales.get(total, stream)
        waited = prepare_plan_for_launch(self.plans, key, plan, stream)
        programmatic = not (plan.host["fresh"] or waited)
        plan.host["fresh"] = False
        row_offsets, o = [], 0
        for m in rows:
            row_offsets.append(o)
            o += m
        owner_dev, flags = plan.extra
        clusters = min(MAX_CLC_CLUSTERS, plan.kernel_items + self.maxc)
        self.ext.nvfp4_grouped_gemm(
            [x[0] for x in inputs], [x[1] for x in inputs], [x[2] for x in inputs],
            [w[0] for w in weights], [w[1] for w in weights], [w[2] for w in weights],
            row_offsets, bases, out, scale_workspace, offsets, flags, self.sm_table, plan.meta, owner_dev, plan.ws,
            self.wide, self.n1, clusters, programmatic,
        )

    def anchors(self, inputs, out: torch.Tensor, rows) -> list:
        anchors, o = [], 0
        for (x_data, _, _), m in zip(inputs, rows):
            anchors.append(anchor_order([("A", x_data), ("C", out[o : o + m])]) if m else [])
            o += m
        return anchors


class Nvfp4ExpertDgradPlanner:
    """Plans, device buffers and launches of the NVFP4 expert dgrad for one CUDA device."""

    def __init__(self, extension, device: torch.device, sm_table: torch.Tensor, sms_die1: int, plan_cache_size: int):
        self.ext = extension
        self.device = device
        with torch.cuda.device(device):
            n_sms, max_clusters, l2_bytes = extension.nvfp4_expert_dgrad_init()
        self.n_sms = int(n_sms)
        self.maxc = int(max_clusters)
        self.l2_bytes = int(l2_bytes)
        self.sm_table = sm_table
        self.n1 = int(sms_die1)
        # the dgrad planner of the BF16 kernel with the cluster limit of the grouped variants
        self.bf16 = Bf16GemmPlanner(extension, device, sm_table, sms_die1, plan_cache_size)
        self.bf16.maxc = self.maxc
        self.plans = PlanCache(plan_cache_size)
        # Die-split launches (launch_die_split): the kernels leave the claim counters zero again and
        # launches through one planner are stream-ordered, so one buffer serves all of them; the die
        # of every workspace slot depends only on the workspace address and is cached by it.
        self._ws = torch.zeros(WORKSPACE_INTS, dtype=torch.int32, device=device)
        self._ws_use = StreamUse()
        self._ws_use.allocated()
        self._slot_cache: OrderedDict = OrderedDict()

    def die_split_slots(self, n_out: int, k_in: int, count: int, workspace: torch.Tensor) -> Optional[torch.Tensor]:
        """Host int8 die of every slot of ``workspace`` for a die-split launch of ``count`` experts, or None
        when the die split does not apply (no die information, shape, slot table) or a slot granule is not
        on one die. Cached by (workspace address, slot bytes, slots)."""

        kt = n_out // SLOT_ROWS
        if not (
            0 < self.n1 < self.n_sms
            and k_in % DIE_SPLIT_K_IN == 0
            and n_out % SLOT_ROWS == 0
            and 2 * count * kt <= SLOT_TABLE_MAX
        ):
            return None
        key = (workspace.data_ptr(), SLOT_ROWS * k_in, 2 * count * kt)
        if key in self._slot_cache:
            self._slot_cache.move_to_end(key)
            return self._slot_cache[key]
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "a GEMM plan cannot be built during CUDA Graph capture; run the call once with the same shapes and "
                "tensors before capturing it"
            )
        dies = self._slot_dies(workspace, SLOT_ROWS * k_in, 2 * count * kt)
        self._slot_cache[key] = dies
        if len(self._slot_cache) > 64:
            self._slot_cache.popitem(last=False)
        return dies

    def clear_caches(self) -> None:
        """Drop the address-keyed plans and slot placements (after ``torch.cuda.empty_cache()``)."""

        self.plans._plans.clear()
        self._slot_cache.clear()

    def launch_die_split(
        self,
        packed,
        scales,
        amaxes,
        e4m3_max,
        rows,
        grad_outputs,
        output_offsets,
        grad_input: torch.Tensor,
        input_offsets,
        workspace: torch.Tensor,
        slots: torch.Tensor,
    ) -> bool:
        """The die-local dequantization and the die-split grouped dgrad of one launch group on the current
        stream, planned in C++ (no device plan, no expert-owner array, no per-call allocation). False when
        the die-split plan exceeds the kernel's item limit (nothing launched)."""

        stream = launch_stream()
        self._ws_use.use(self._ws, stream)
        return bool(
            self.ext.nvfp4_expert_dgrad(
                packed, scales, amaxes, e4m3_max, grad_outputs, output_offsets, grad_input, input_offsets, rows,
                workspace, self.sm_table, None, self._ws, slots, self.maxc, self.n_sms, self.l2_bytes, None, None,
                self.n1, 0,
            )
        )

    def _slot_dies(self, workspace: torch.Tensor, slot_bytes: int, nslots: int) -> Optional[torch.Tensor]:
        """Die of every slot of the workspace as a host int8 tensor, or None when a granule of the slots is not placed
        on one die. A slot belongs to the die that holds the majority of its bytes."""

        base = workspace.data_ptr()
        end = base + slot_bytes * nslots
        g0, g1 = base // PLACEMENT_GRANULE, (end - 1) // PLACEMENT_GRANULE
        gd = []
        for g in range(g0, g1 + 1):
            d = locality.pointer_domain(workspace, max(g * PLACEMENT_GRANULE - base, 0))
            if d not in (0, 1):
                return None
            gd.append(d)
        dies = np.empty(nslots, dtype=np.int8)
        for s in range(nslots):
            lo = base + s * slot_bytes
            hi = lo + slot_bytes
            on0 = 0
            g = lo // PLACEMENT_GRANULE
            while g * PLACEMENT_GRANULE < hi:
                if gd[g - g0] == 0:
                    on0 += min(hi, (g + 1) * PLACEMENT_GRANULE) - max(lo, g * PLACEMENT_GRANULE)
                g += 1
            dies[s] = 0 if 2 * on0 >= slot_bytes else 1
        return torch.from_numpy(dies)

    def _m_split_plan(self, plan: DevicePlan, tile_dies: Optional[np.ndarray], m_tiles: int, n_out: int,
                      k_in: int) -> None:
        """Adds the M-split plan (meta, kernel items, K-split scratch) of the group to ``plan``."""

        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "a GEMM plan cannot be built during CUDA Graph capture; run the call once with the same shapes and "
                "tensors before capturing it"
            )
        meta = self.bf16._plan(
            KIND_DGRAD, m_tiles * TILE_M, k_in, n_out, (), tile_dies=tile_dies, deterministic=self.bf16.deterministic
        )
        plan.scratch_ints = self.bf16.scratch_ints(meta)
        plan.kernel_items = self.bf16.kernel_items(meta, KIND_DGRAD)
        meta[META_CLUSTER_LAUNCH_CONTROL] = 1
        (plan.meta,), plan.uploaded = upload_plan([meta], self.device)
        plan.stream = torch.cuda.current_stream().cuda_stream

    def plan(self, n_out: int, k_in: int, rows, grad_outputs, output_offsets, grad_input: torch.Tensor,
             input_offsets, workspace: torch.Tensor) -> tuple:
        """(key, DevicePlan) of one launch group: expert i has ``rows[i]`` rows of dY at row ``output_offsets[i]`` of
        ``grad_outputs[i]`` and of dX at row ``input_offsets[i]`` of ``grad_input``. Cache key: the shape, the
        addresses and row strides of these rows and the workspace address (placement is read when a plan is built).
        The M tiles of an expert are owned by the die of its rows in dY or dX (the more even split; the dgrad anchor
        rule per expert); ``m_owner`` lists the expert of every M tile. The die split is prepared when the device has
        die information, the shape allows it and every granule of the workspace slots lies on one die."""

        gi_ptr, gi_ld = grad_input.data_ptr(), grad_input.stride(0)
        key = (n_out, k_in, gi_ptr, gi_ld, workspace.data_ptr()) + tuple(
            (dy.data_ptr() + o * dy.stride(0) * 2, dy.stride(0), i, m)
            for dy, o, i, m in zip(grad_outputs, output_offsets, input_offsets, rows)
        )
        plan = self.plans.get(key)
        if plan is not None:
            return key, plan
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "a GEMM plan cannot be built during CUDA Graph capture; run the call once with the same shapes and "
                "tensors before capturing it"
            )
        owners, any_known, m_owner = [], False, []
        for i, (dy, o, io, m) in enumerate(zip(grad_outputs, output_offsets, input_offsets, rows)):
            mc = ceil_div(m, TILE_M)
            m_owner.extend([i] * mc)
            best = None
            for _, t in anchor_order([("A", dy.narrow(0, o, m)), ("C", grad_input.narrow(0, io, m))]):
                d = block_domains(t, TILE_M, mc)
                if d is not None:
                    imbalance = abs(int((d == 0).sum()) - int((d == 1).sum()))
                    if best is None or imbalance < best[0]:
                        best = (imbalance, d)
            if best is None:
                owners.extend([0] * mc)
            else:
                any_known = True
                owners.extend(best[1].tolist())
        if len(m_owner) > MAX_GROUP_M_TILES:
            raise ValueError(f"{len(m_owner)} M tiles of one launch group exceed the plan capacity {MAX_GROUP_M_TILES}")
        tile_dies = np.asarray(owners, dtype=np.int64) if any_known else None
        (owner_dev,), uploaded = upload_plan([np.asarray(m_owner, dtype=np.int32)], self.device)
        ws = torch.zeros(WORKSPACE_INTS, dtype=torch.int32, device=self.device)
        plan = DevicePlan(None, ws, 0, 0, torch.cuda.current_stream().cuda_stream, uploaded, extra=(owner_dev,),
                          host={"slots": None})
        count = len(rows)
        kt = n_out // SLOT_ROWS
        if (
            0 < self.n1 < self.n_sms
            and k_in % DIE_SPLIT_K_IN == 0
            and n_out % SLOT_ROWS == 0
            and 2 * count * kt <= SLOT_TABLE_MAX
        ):
            # a slot: 64 weight rows of one N half, k_in / 2 BF16 elements per row
            plan.host["slots"] = self._slot_dies(workspace, SLOT_ROWS * k_in, 2 * count * kt)
        # The M-split plan is built in every case: it validates the group's capacity (work items) before any
        # launch, and it is the fallback when the die-split plan exceeds the kernel's item limit (the same items).
        self._m_split_plan(plan, tile_dies, len(m_owner), n_out, k_in)
        self.plans.put(key, plan)
        return key, plan

    def launch(self, packed, scales, amaxes, e4m3_max, rows, grad_outputs, output_offsets, grad_input: torch.Tensor,
               input_offsets, workspace: torch.Tensor, key, plan: DevicePlan) -> None:
        """The dequantization and the grouped GEMM of one launch group on the current stream: the die split when the
        plan has slot placement, else the M split."""

        stream = launch_stream()
        prepare_plan_for_launch(self.plans, key, plan, stream)
        slots = plan.host["slots"]
        args = (packed, scales, amaxes, e4m3_max, grad_outputs, output_offsets, grad_input, input_offsets, rows,
                workspace, self.sm_table, plan.extra[0], plan.ws)
        if slots is not None:
            if self.ext.nvfp4_expert_dgrad(*args, slots, self.maxc, self.n_sms, self.l2_bytes, None, None, self.n1, 0):
                return
            plan.host["slots"] = None  # the die-split plan exceeds the kernel's item limit
        clusters = min(MAX_CLC_CLUSTERS, plan.kernel_items + self.maxc)
        self.ext.nvfp4_expert_dgrad(
            *args, None, self.maxc, self.n_sms, self.l2_bytes, plan.meta, self.bf16.scratch(plan.scratch_ints, stream),
            self.n1, clusters,
        )


__all__ = ["GROUP_MAX", "MAX_GROUP_M_TILES", "NVFP4_K_TILE", "Nvfp4ExpertDgradPlanner", "Nvfp4GroupedFpropPlanner"]
