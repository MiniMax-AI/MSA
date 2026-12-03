"""CPU self-tests of the multi-request expert-major MoE golden (small sizes, no GPU).

They pin the golden's quantizers to known values and to the TP8 references, the certificates on both sides of a
rounding boundary (activations, the route's fourth / fifth key), the expert table against the kernel's two-pass
segmented fill, the record decoders against the kernel's store addressing, the BF16-ulp units of the output gate, the
header-generation packet model (and the poisoning that keeps the generation) and the two-level gate end to end on a
small layer.
"""

from __future__ import annotations

import math
import random
import struct

import pytest
import torch

from tests.inference.high_tps.msa_v2 import moe_nvfp4_reference as nvref
from tests.inference.high_tps.msa_v2 import tp7_batch_moe_reference as ref


def _f32_bits(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", v))[0]


def _bf16_scalar(v: float) -> float:
    return float(torch.tensor([v], dtype=torch.float32).to(torch.bfloat16).float())


# ============================================================================================ quantizers
def test_pow2_is_exact() -> None:
    k = torch.arange(-149, 128)
    got = ref.pow2(k)
    want = torch.tensor([2.0 ** int(i) for i in k], dtype=torch.float32)
    assert torch.equal(got, want)


def _kernel_bf16_exponent(amax: float) -> int:
    """mx_exponent_bf16_value of the kernel on the BF16 bits of amax."""

    b = _f32_bits(amax) >> 16
    be = (b >> 7) & 0xFF
    if be == 0:
        return -127
    e = (be - 127) - 8 + (1 if (b & 0x7F) > 0x60 else 0)
    return max(-127, min(127, e))


def test_mx_exponent_known_values_and_kernel_rule() -> None:
    cases = {448.0: 0, 449.0: 1, 1.75: -8, 1.7578125: -7, 1.0: -8, 0.0: -127, 2.0 ** -110: -118}
    for amax, e in cases.items():
        assert int(ref.mx_exponent(torch.tensor([amax]))[0]) == e, amax
    g = torch.Generator().manual_seed(5)
    vals = (torch.randn(4096, generator=g) * torch.exp2(torch.randint(-120, 120, (4096,), generator=g).float()))
    vals = vals.abs().to(torch.bfloat16).float()
    got = ref.mx_exponent(vals).tolist()
    assert got == [_kernel_bf16_exponent(float(v)) for v in vals]


def test_mx_encode_known_values() -> None:
    x = torch.zeros(4, 32)
    x[0, :] = torch.linspace(-448, 448, 32)
    x[1, 0], x[1, 1] = 449.0, -1.0  # e = 1: 449 / 2 = 224.5 -> 224
    x[2, 3] = 448.0 * 2.0 ** -127  # not above the zero threshold: zero group
    codes, sb = ref.mx_encode(x)
    assert sb.view(-1).tolist() == [127, 128, 0, 0]
    assert codes[0, -1].item() == 0x7E and codes[0, 0].item() == 0xFE  # +-448
    assert float(ref.mx_decode(codes, sb)[1, 0]) == 448.0 and float(ref.mx_decode(codes, sb)[1, 1]) == -1.0
    assert int(codes[2].sum()) == 0 and int(codes[3].sum()) == 0


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_mx_values_match_the_tp8_reference(seed: int) -> None:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(16, 256, generator=g) * torch.exp2(torch.randint(-20, 20, (16, 8, 1), generator=g).float()
                                                       ).repeat_interleave(32, 1).view(16, 256)
    x[3, :32] = 0.0
    for v in (x, x.to(torch.bfloat16).float()):
        assert torch.equal(ref.mx_values(v), nvref._qmx(v))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_nvfp4_encode_matches_the_reference(seed: int) -> None:
    g = torch.Generator().manual_seed(seed)
    x = (torch.randn(12, 640, generator=g) * torch.exp2(torch.randint(-6, 6, (12, 40, 1), generator=g).float())
         .repeat_interleave(16, 1).view(12, 640)).to(torch.bfloat16).float()
    x[2, 16:32] = 0.0
    x[5] = 0.0
    codes, sf, s = ref.nvfp4_encode_rows(x)
    want, s_ref = nvref.nvfp4_quantize_rows(x)
    assert torch.equal(ref.nvfp4_decode_rows(codes, sf), want)
    assert torch.equal(s, s_ref.view(-1))
    assert codes.shape == (12, 320) and sf.shape == (12, 40)


def test_static_fc2_rejects_dynamic_row_encoding() -> None:
    h = torch.tensor([0., -0., 1., 3., -2., 5., 7., -1.] * 4).view(1, 32).repeat(2, 1)
    gs = torch.tensor([7., 16.])
    codes, sf = nvref.static_nvfp4_encode(h, gs)
    old_codes, old_sf, _ = ref.nvfp4_encode_rows(h)
    assert not torch.equal(sf, old_sf)
    assert not torch.equal(sf[0], sf[1])
    assert not torch.equal(codes, old_codes)
    assert torch.equal(nvref.down_alpha(gs, torch.tensor([97., 97.])), gs.reciprocal() * (1 / torch.tensor(97.)))


def test_nvfp4_codes_nibble_order_and_signs() -> None:
    x = torch.zeros(1, 32)
    x[0, :16] = torch.tensor([6.0, -6.0, 3.0, -0.0, 1.0, 0.0] + [0.0] * 10)
    x[0, 16:32] = -1e-30  # a block of tiny negatives: codes -0
    codes, sf, s = ref.nvfp4_encode_rows(x)
    assert float(s[0]) == float(torch.tensor([6.0]) * torch.tensor([1.0 / 2688.0], dtype=torch.float32))
    nib = [(int(b) >> (4 * k)) & 0xF for b in codes[0] for k in (0, 1)]
    # block 0: amax 6 -> SF = E4M3(448) -> v = x * RN(1 / RN(448 s)) ~ x: codes 7, 15, 5, -0 (8), 2, 0
    assert nib[:6] == [7, 15, 5, 8, 2, 0]
    assert int(sf[0, 0]) == 0x7E
    assert nib[16:32] == [8] * 16 and int(sf[0, 1]) == 0


# ============================================================================================ certificates
def _swiglu64(g: float, u: float) -> float:
    return float(ref.swiglu64(torch.tensor([g]), torch.tensor([u]))[0])


def _gate_for(target: float, up: float = 0.0) -> float:
    lo, hi = 0.0, 7.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _swiglu64(mid, up) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _nvfp4_golden(gate: list[float], up: list[float]) -> dict:
    g64 = torch.tensor([gate], dtype=torch.float64).view(1, 1, -1)
    u64 = torch.tensor([up], dtype=torch.float64).view(1, 1, -1)
    h = ref.bf16_round(ref.swiglu_f32(g64.float(), u64.float()))
    return {"gate64": g64, "up64": u64, "h_exact": h}


def test_certify_h_nvfp4_on_and_off_the_boundary() -> None:
    mid = 1.0 + 2.0 ** -8  # the BF16 midpoint between 1 and 1 + 2^-7
    g_on = _gate_for(mid + 1e-6)  # exact h just above the midpoint, inside the FP32 accumulation bound
    g_off = _gate_for(1.0 + 2.0 ** -9)  # exact h in the middle of an interval
    gate, up = [g_on, g_off] + [g_on] * 30, [0.0] * 32
    golden = _nvfp4_golden(gate, up)
    assert float(golden["h_exact"][0, 0, 0]) == 1.0 + 2.0 ** -7
    h_k = golden["h_exact"].clone()
    h_k[0, 0, 0] = 1.0  # the other side of the boundary
    counts, _ = ref.certify_h(h_k, golden, "nvfp4")
    assert counts["flips"] == 1 and counts["certified"] == 1 and counts["uncertified"] == 0
    h_k[0, 0, 1] = float(golden["h_exact"][0, 0, 1]) + 2.0 ** -7  # a whole ulp away from a mid-interval value
    counts, sample = ref.certify_h(h_k, golden, "nvfp4")
    assert counts["flips"] == 2 and counts["uncertified"] == 1 and sample[0]["idx"] == (0, 0, 1)


def test_certify_a_s_gate_flip() -> None:
    # gate 2^-20 above the BF16 midpoint 1 + 2^-8 (reference BF16 gate 1 + 2^-7): an FP32 sum within eps may round it
    # to 1 instead, and the kernel's a_s = BF16(SwiGLU(1, up)) differs from the reference value
    up = 3.0

    def act(gate: float) -> float:
        return _bf16_scalar(float(ref.swiglu_f32(torch.tensor([gate]), torch.tensor([up]))[0]))

    hi, lo = act(1.0 + 2.0 ** -7), act(1.0)
    assert hi != lo
    f = 32
    g64 = torch.full((1, f), 1.0 + 2.0 ** -9, dtype=torch.float64)  # BF16 1.0, far from a boundary
    u64 = torch.full((1, f), up, dtype=torch.float64)
    g64[0, 0] = 1.0 + 2.0 ** -8 + 2.0 ** -20
    golden = {"sh_gate64": g64, "sh_up64": u64,
              "a_s_exact": ref.bf16_round(ref.swiglu_f32(ref.bf16_round(g64.float()), ref.bf16_round(u64.float())))}
    assert float(golden["a_s_exact"][0, 0]) == hi and float(golden["a_s_exact"][0, 1]) == lo
    a_k = golden["a_s_exact"].clone()
    a_k[0, 0] = lo
    counts, _ = ref.certify_a_s(a_k, golden)
    assert (counts["flips"], counts["certified"], counts["uncertified"]) == (1, 1, 0)
    a_k[0, 1] = hi  # gate of element 1 sits a quarter interval from 1.0: no flip within eps explains it
    counts, sample = ref.certify_a_s(a_k, golden)
    assert counts["uncertified"] == 1 and sample[0]["idx"] == (0, 1)


def test_certify_bf16_pair_scalar_matches_the_prepass() -> None:
    g = torch.Generator().manual_seed(11)
    gate = (torch.randn(200, generator=g) * 2).double()
    up = (torch.randn(200, generator=g) * 2).double()
    eps = torch.full_like(gate, 1e-3)
    target = ref.bf16_round(ref.swiglu_f32(ref.bf16_round(ref._bf16_step(ref.bf16_round(gate.float()), True)),
                                           ref.bf16_round(up.float())))
    pre = ref.certify_pairs_vectorized(gate, up, target, eps, h_fp32=False)
    for i in range(200):
        ok, _ = ref.certify_bf16_pair(float(gate[i]), float(up[i]), float(target[i]), float(eps[i]))
        assert ok or not bool(pre[i])  # the pre-pass accepts a subset of the full enumeration


def test_certify_h_mxfp8_tolerance_and_flip() -> None:
    f = 32
    g64 = torch.full((1, 1, f), 0.75, dtype=torch.float64)
    u64 = torch.full((1, 1, f), 0.25, dtype=torch.float64)
    g64[0, 0, 0] = 1.0 + 2.0 ** -8 + 2.0 ** -22  # gate just above a BF16 midpoint (reference BF16 1 + 2^-7)
    gu = ref.bf16_round(torch.cat((g64, u64), -1).float())
    golden = {"gate64": g64, "up64": u64, "h_exact": ref.swiglu_f32(gu[..., :f], gu[..., f:])}
    h_k = golden["h_exact"].clone()
    h_k[0, 0, 2] = float(h_k[0, 0, 2]) * (1 + 3 * 2.0 ** -24)  # an FP32 SwiGLU evaluation difference
    counts, _ = ref.certify_h(h_k, golden, "mxfp8")
    assert counts["flips"] == 0
    h_k[0, 0, 0] = float(ref.swiglu_f32(torch.tensor([1.0]), torch.tensor([0.25]))[0])  # the gate flip
    counts, _ = ref.certify_h(h_k, golden, "mxfp8")
    assert counts["flips"] == 1 and counts["certified"] == 1
    h_k[0, 0, 5] = float(h_k[0, 0, 5]) * 1.01
    counts, _ = ref.certify_h(h_k, golden, "mxfp8")
    assert counts["uncertified"] == 1


# ============================================================================================ route
def test_contract_route_ties_to_the_smaller_id_and_dense_weights() -> None:
    logit = torch.zeros(2, 8, dtype=torch.float64)
    bias = torch.zeros(8)
    bias[[1, 3, 5, 6]] = 1.0
    ids, p, _ = ref.contract_route(logit, bias)
    assert ids.tolist() == [[1, 3, 5, 6]] * 2
    assert ref.route_weights(p, ids).tolist() == [[0.5] * 4] * 2
    bias = torch.zeros(8)
    ids, _, _ = ref.contract_route(logit, bias)
    assert ids.tolist() == [[0, 1, 2, 3]] * 2


def test_route_fourth_fifth_key_certificate() -> None:
    e = 8
    logit = torch.tensor([[3.0, 2.5, 2.0, 1.5, 1.5 - 1e-9, -1.0, -2.0, -3.0]], dtype=torch.float64)
    abs_dot = torch.full_like(logit, 50.0)
    bias = torch.zeros(e)
    ids, _, key = ref.contract_route(logit, bias)
    key64, ek, _ = ref.route_key_bounds(logit, abs_dot, bias)
    kernel = torch.tensor([[0, 1, 2, 4]])  # the fifth taken for the fourth: keys within the bound
    differs, cert = ref.certify_route(kernel, ids, key, key64, ek)
    assert bool(differs[0]) and bool(cert[0])
    kernel = torch.tensor([[0, 1, 2, 5]])  # the sixth: the gap is far beyond the bound
    differs, cert = ref.certify_route(kernel, ids, key, key64, ek)
    assert bool(differs[0]) and not bool(cert[0])
    kernel = torch.tensor([[0, 2, 1, 3]])  # an order swap of well separated keys
    differs, cert = ref.certify_route(kernel, ids, key, key64, ek)
    assert not bool(cert[0])
    differs, cert = ref.certify_route(ids.clone(), ids, key, key64, ek)
    assert not bool(differs[0])


# ============================================================================================ router (FP32 gate)
def _fp32_router_logits(n: torch.Tensor, router: torch.Tensor, lo: bool = False) -> torch.Tensor:
    """The layer's evaluation order in FP32: per K split (4) and page (2) the FP32 dot products of the hi plane (and
    the lo plane, scaled by 2^-8 after its own accumulation), the page / plane partials added, the four split
    partials summed in split order. lo=False: the BF16-gate router (the hi plane alone)."""

    hi = router.bfloat16()
    lo_p = ((router.float() - hi.float()) * 256).bfloat16()
    k = n.shape[-1]
    split, page = k // 4, k // 8
    parts = []
    for s_ in range(4):
        acc = torch.zeros(n.shape[0], router.shape[0])
        for p_ in range(2):
            ks = slice(s_ * split + p_ * page, s_ * split + (p_ + 1) * page)
            h = n[:, ks].float() @ hi[:, ks].float().T
            l = (n[:, ks].float() @ lo_p[:, ks].float().T) * (1.0 / 256.0) if lo else torch.zeros_like(h)
            acc = acc + (h + l)
        parts.append(acc)
    return torch.stack(parts, 1)  # [N, 4, E] FP32 split partials


def test_bf16_router_accepts_checkpoint_and_rejects_residual_plane() -> None:
    g = torch.Generator().manual_seed(7)
    e, k, n = 64, 7168, 16
    router = torch.randn(e, k, generator=g) * 0.02
    nrow = torch.randn(n, k, generator=g).bfloat16().float()
    logit64, abs_dot = ref.router_logits64(nrow, router)
    assert torch.equal(logit64, nrow.double() @ router.bfloat16().double().T)
    assert torch.equal(ref.router_logits64(nrow, router.bfloat16())[0], logit64)
    split_logits, split_abs = ref.router_split_dots(nrow, router)
    golden = {"logit64": logit64, "logit_abs_dot": abs_dot, "split_logits": split_logits, "split_abs": split_abs}
    img = ref.KernelImages(epoch=1, rs=torch.ones(n, 1), rs_epochs=torch.ones(n, 4), rs_replicas_equal=True,
                           xq_codes=torch.zeros(n, 4, dtype=torch.uint8), xq_scales=torch.zeros(n, 1, dtype=torch.uint8),
                           route_ids=torch.zeros(n, 4, dtype=torch.long), route_w=torch.ones(n, 4),
                           route_epochs=torch.ones(n, 2), h=torch.zeros(n, 4, 16), h_tags=torch.ones(n, 4, 1))
    img.router_partials = (_fp32_router_logits(nrow, router), torch.ones(n, 4, e))
    rep = ref.router_logit_gate(golden, img)
    assert not rep.failures, rep.failures
    assert rep.stats["router_logit_dev_over_bound"] < 0.5
    img.router_partials = (_fp32_router_logits(nrow, router, lo=True), torch.ones(n, 4, e))
    rep = ref.router_logit_gate(golden, img)
    assert rep.failures and "BF16 router gate" in rep.failures[0]
    assert rep.stats["router_logits_over_bound"] > 0.9 * n * e  # nearly every logit is off by ~2^-9 |n| |W|
    img.router_partials = None
    assert ref.router_logit_gate(golden, img).failures


def test_design_route_and_route_dense_keep_fp32_gates() -> None:
    """design_route builds FP32 gate rows whose rounded BF16 logits select exactly the designed sets; route_dense is the
    zero gate with bias 1 on experts 0..3."""

    w = ref.make_mxfp8_weights("cpu", 9805, 0, experts=1)
    assert w["router"].dtype == torch.float32 and w["router"].shape == (ref.EXPERTS, ref.HIDDEN)
    x, r = ref.make_inputs("cpu", 9805 + 9301, 32)
    n_rows = ref.norm_rows(x, r, w["norm_weight"])[2]
    sets = ref.zipf_sets(32, 9805)
    expect = ref.design_route(w, n_rows, sets)
    assert w["router"].dtype == torch.float32
    logit64, _ = ref.router_logits64(n_rows, w["router"])
    ids, _, _ = ref.contract_route(logit64, w["bias"])
    assert torch.equal(torch.sort(ids, -1).values, torch.sort(expect, -1).values)
    ref.route_dense(w)
    assert w["router"].dtype == torch.float32 and float(w["router"].abs().sum()) == 0.0
    logit64, _ = ref.router_logits64(n_rows, w["router"])
    ids, p, _ = ref.contract_route(logit64, w["bias"])
    assert ids.tolist() == [[0, 1, 2, 3]] * 32 and ref.route_weights(p, ids).tolist() == [[0.5] * 4] * 32


# ============================================================================================ expert table
def _kernel_table(ent: list[int], experts: int) -> dict:
    """build_table of the kernel: counts, the scans, then the two-pass fill over 8 warp segments of the entries
    (chunks of 32 lanes; a lane's position = its segment cursor + the lower lanes of its chunk with the same
    expert; the chunk leader advances the cursor)."""

    entries = len(ent)
    count = [0] * experts
    for e in ent:
        count[e] += 1
    seg_len = (entries + 7) // 8
    seg = [[0] * experts for _ in range(8)]
    for w in range(8):
        i0, i1 = w * seg_len, min(entries, (w + 1) * seg_len)
        for c in range(i0, i1, 32):
            lanes = [ent[i] if i < i1 else None for i in range(c, c + 32)]
            for lane, e in enumerate(lanes):
                if e is None:
                    continue
                if lanes.index(e) == lane:
                    seg[w][e] += lanes.count(e)
    eoff, gbase, sb, cbase = [0], [0], [0], [0]
    for c in count:
        eoff.append(eoff[-1] + c)
        gbase.append(gbase[-1] + (c + 31) // 32)
        sb.append(sb[-1] + (c + 7) // 8)
        cbase.append(cbase[-1] + (c + 63) // 64)
    for e in range(experts):
        running = eoff[e]
        for w in range(8):
            cnt = seg[w][e]
            seg[w][e] = running
            running += cnt
    lst, pos = [None] * entries, [None] * entries
    for w in range(8):
        i0, i1 = w * seg_len, min(entries, (w + 1) * seg_len)
        for c in range(i0, i1, 32):
            lanes = [ent[i] if i < i1 else None for i in range(c, c + 32)]
            for lane, e in enumerate(lanes):
                if e is None:
                    continue
                below = sum(1 for k in range(lane) if lanes[k] == e)
                j = seg[w][e] + below
                lst[j] = c + lane
                pos[c + lane] = j - eoff[e]
            for lane, e in enumerate(lanes):
                if e is not None and lanes.index(e) == lane:
                    seg[w][e] += sum(1 for x in lanes if x == e)
    return {"count": count, "eoff": eoff, "lst": lst, "pos": pos, "gbase": gbase, "sb": sb, "cbase": cbase}


@pytest.mark.parametrize("n,routing", [(8, "random"), (16, "zipf"), (64, "random"), (72, "dense"),
                                       (136, "zipf"), (512, "random"), (512, "dense")])
def test_table_matches_the_kernel_fill(n: int, routing: str) -> None:
    rng = random.Random(n)
    if routing == "dense":
        ids = [[0, 1, 2, 3] for _ in range(n)]
    elif routing == "zipf":
        ids = ref.zipf_sets(n, seed=n + 5)
    else:
        ids = [rng.sample(range(ref.EXPERTS), 4) for _ in range(n)]
    t = ref.build_table(torch.tensor(ids))
    k = _kernel_table([e for row in ids for e in row], ref.EXPERTS)
    for key in ("count", "eoff", "lst", "pos", "gbase", "sb", "cbase"):
        assert getattr(t, key) == k[key], key
    assert ref.table_within_caps(t)
    assert len(t.groups) == t.gbase[-1] and len(t.chunks) == t.cbase[-1]
    for gid, e, q, cnt, npad, list0 in t.groups:
        assert gid == t.gbase[e] + q and npad % 8 == 0 and 0 < cnt <= 32 and list0 == t.eoff[e] + 32 * q
        assert all(ids[i // 4][i % 4] == e for i in t.lst[list0:list0 + cnt])
        assert t.lst[list0:list0 + cnt] == sorted(t.lst[list0:list0 + cnt])


# ============================================================================================ record decoders
def test_h_records_match_the_store_addressing() -> None:
    g = torch.Generator().manual_seed(3)
    h = torch.randn(2, 4, 640, generator=g)
    raw = torch.zeros(2, 4, ref.HREC_RECORDS, 4, dtype=torch.int32)
    for t in range(2):
        for s in range(4):
            for chunk in range(40):  # chunk 5 slab + c of the GU epilogue
                vals = h[t, s, 16 * chunk:16 * chunk + 16].tolist()
                for r in range(6):
                    x = vals[3 * r]
                    y = vals[3 * r + 1] if r < 5 else 0.0
                    z = vals[3 * r + 2] if r < 5 else 0.0
                    raw[t, s, 6 * chunk + r] = torch.tensor([x, y, z, 0.0]).view(torch.int32)
                    raw[t, s, 6 * chunk + r, 3] = 77
    got, tags = ref.decode_h_records(raw.view(torch.uint8).view(2, 4, -1))
    assert torch.equal(got, h) and bool((tags == 77).all())


def test_xq_pitched_matches_the_norm_scatter() -> None:
    g = torch.Generator().manual_seed(4)
    codes = torch.randint(0, 256, (3, ref.HIDDEN), generator=g, dtype=torch.int32).to(torch.uint8)
    raw = torch.zeros(3, ref.XQ_PITCH, dtype=torch.uint8)
    for t in range(3):
        row = raw[t, :ref.HIDDEN].view(torch.int32)
        src = codes[t]
        for tid in range(224):
            for i in range(4):
                elem0 = 8 * tid + 1792 * i
                words = [src[elem0:elem0 + 4].view(torch.int32).item(), src[elem0 + 4:elem0 + 8].view(torch.int32).item()]
                group, quarter = 56 * i + (tid >> 2), tid & 3
                word = 4 * (quarter & 1) + (quarter >> 1)
                row[group * 8 + word] = words[0]
                row[group * 8 + word + 2] = words[1]
    assert torch.equal(ref.decode_xq_pitched(raw), codes)


def test_group_image_matches_the_quantiser_stores() -> None:
    g = torch.Generator().manual_seed(6)
    n, npad = 5, 8
    h = ref.bf16_round(torch.randn(npad, 640, generator=g))
    h[n:] = 0.0
    codes, sf = nvref.static_nvfp4_encode(h, torch.tensor(16.0))
    img = torch.zeros(ref.DN_IMG_BYTES, dtype=torch.uint8)
    for j in range(npad):
        for hb in range(80):
            off = (hb // 4 * npad + j) * 16 + 4 * (hb % 4)
            img[off:off + 4] = codes[j, 4 * hb:4 * hb + 4]
            if hb % 2 == 0:
                img[ref.DN_IMG_SCALES_REL + j * 40 + hb // 2] = sf[j, hb // 2]
    got_codes, got_sf = ref.decode_group_image(img, npad)
    assert torch.equal(got_codes, codes) and torch.equal(got_sf, sf)
    assert int(got_codes[n:].sum()) == 0 and int(got_sf[n:].sum()) == 0



def test_qmx_image_matches_the_quantiser_stores() -> None:
    g = torch.Generator().manual_seed(7)
    rows = 64
    x = torch.randn(rows, 640, generator=g) * 3
    x[40:] = 0.0
    codes, sb = ref.mx_encode(x)
    bits = ref.mx_scale_bf16_bits(sb)
    img = torch.zeros(ref.QMX_BYTES, dtype=torch.uint8)
    scl = img[ref.QMX_SCL_REL:ref.QMX_SCL_REL + 20 * 64 * 2].view(torch.int16)
    for k in range(rows):
        for grp in range(20):
            for q in range(4):  # qmx32_group32_f32_quad: quarter q of group g at + 8 q
                off = k * ref.QMX_ROW_STRIDE + grp * 32 + q * 8
                img[off:off + 8] = codes[k, grp * 32 + q * 8:grp * 32 + q * 8 + 8]
            b = int(bits[k, grp])
            scl[grp * 64 + k] = b - 65536 if b >= 32768 else b
    got_codes, got_bits = ref.decode_qmx_image(img)
    assert torch.equal(got_codes, codes) and torch.equal(got_bits, bits.to(torch.int64))
    assert bool((got_bits[40:] == 0x0040).all())


def test_route_and_norm_records() -> None:
    raw = torch.zeros(2, 8, dtype=torch.int32)
    raw[0, :4] = torch.tensor([3 | (300 << 16), 7 | (383 << 16), _f32_bits(0.75) - 2 ** 32 * 0, 9])
    raw[0, 2] = torch.tensor([0.75]).view(torch.int32)[0]
    raw[0, 4:7] = torch.tensor([0.5, 0.25, 0.5]).view(torch.int32)
    raw[0, 7] = 9
    ids, w, ep = ref.decode_route(raw[:1].view(torch.uint8).view(1, 32))
    assert ids.tolist() == [[3, 300, 7, 383]] and w.tolist() == [[0.75, 0.5, 0.25, 0.5]] and ep.tolist() == [[9, 9]]
    rs = torch.zeros(2, 4, 32, dtype=torch.int32)
    rs[:, :, 0] = torch.tensor([0.125, 2.5]).view(torch.int32).view(2, 1)
    rs[:, :, 1] = 11
    v, eps, same = ref.decode_norm_rs(rs.view(torch.uint8).view(2, 512))
    assert v.view(-1).tolist() == [0.125, 2.5] and bool((eps == 11).all()) and same


# ============================================================================================ output units
def test_ulp_units_and_level2_thresholds() -> None:
    u = ref.ulp_units(torch.tensor([1.0 + 2 ** -7, 1.0]), torch.tensor([1.0, 1.0]), torch.tensor([1.0, 3.0]))
    assert u.tolist() == [1.0, 0.0]
    assert ref.ulp_units(torch.tensor([2.0]), torch.tensor([2.0 - 2 ** -6]), torch.tensor([3.0])).item() == 1.0
    n, h = 4, 2048
    hidden64 = torch.full((n, h), 1.0, dtype=torch.float64)
    golden = {"n": torch.zeros(n, h), "hidden64": hidden64, "addends": hidden64.abs(),
              "residual_out": torch.zeros(n, h, dtype=torch.bfloat16), "output": hidden64.to(torch.bfloat16),
              "route_ids": torch.zeros(n, 4, dtype=torch.int32)}
    outs = {"hidden_states": hidden64.to(torch.bfloat16), "output": hidden64.to(torch.bfloat16),
            "residual_out": golden["residual_out"].clone(), "route_ids": golden["route_ids"].clone()}
    assert not ref.level2(golden, outs).failures
    outs["hidden_states"][1, 3] = 1.0 + 2 * 2 ** -7  # 2 ulps: at the threshold
    assert not ref.level2(golden, outs).failures
    outs["hidden_states"][1, 3] = 1.0 + 3 * 2 ** -7
    rep = ref.level2(golden, outs, tag="L0")
    assert rep.failures and rep.cells[0] == {"tag": "L0", "key": "hidden_states", "token": 1, "column": 3,
                                             "got": 1.0234375, "want": 1.0, "ulp": 3.0}
    rep = ref.level2(golden, outs, columns=slice(1024, 2048))
    assert not rep.failures
    outs["hidden_states"][2, 5] = float("nan")
    assert any("non-finite" in f for f in ref.level2(golden, outs).failures)


# ============================================================================================ packets
def _page(seed: int) -> list[int]:
    rng = random.Random(seed)
    return [rng.randrange(65536) for _ in range(64)]


def test_packet_roundtrip_and_stale_rejection() -> None:
    v1, v2 = _page(1), _page(2)
    old = ref.encode_packet_page(v1, generation=1, epoch=5)
    assert ref.decode_packet_page(old, 5) == v1
    assert ref.decode_packet_page(old, 7) is None
    gen = ref.next_generation(old)
    new = ref.encode_packet_page(v2, generation=gen, epoch=7)
    mixed = [list(r) for r in old[:8]] + [new[8]]  # new header, old data
    assert ref.decode_packet_page(mixed, 7) is None
    assert ref.decode_packet_page(new, 7) == v2


@pytest.mark.parametrize("pattern", [0x7FFFFFFF, 0xFFC0FFC0, 0x00000000, 9])
def test_poison_keeps_the_generation(pattern: int) -> None:
    last = ref.encode_packet_page(_page(3), generation=0, epoch=8)
    poisoned = ref.poison_packet_page(last, pattern)
    assert poisoned[8][1] & 1 == 0 and all(r[3] >> 31 == 0 for r in poisoned[:8])
    new = ref.encode_packet_page(_page(4), generation=ref.next_generation(poisoned), epoch=9)
    assert ref.decode_packet_page([list(r) for r in poisoned[:8]] + [new[8]], 9) is None
    # a plain fill whose bit 31 is the complement of its bit 0 would pass the next writer's flipped generation
    plain = [[pattern & 0xFFFFFFFF] * 4 for _ in range(9)]
    new = ref.encode_packet_page(_page(4), generation=ref.next_generation(plain), epoch=9)
    stale = ref.decode_packet_page([list(r) for r in plain[:8]] + [new[8]], 9) is not None
    assert stale == (((pattern >> 31) & 1) == ((pattern & 1) ^ 1))


def test_packet_reader_exact_under_changing_token_counts() -> None:
    rng = random.Random(1801)
    sequences = [[64, 16, 16, 64, 512, 16] + [8 * rng.randrange(2, 65) for _ in range(8)] for _ in range(20)]
    for counts in sequences:
        for token in (0, 15, 16, 63, 300, 511):
            banks = {0: ref.encode_packet_page([0] * 64, 0, 0), 1: ref.encode_packet_page([0] * 64, 0, 0)}
            for epoch, n in enumerate(counts, start=1):
                if token >= n:
                    continue
                own = banks[epoch & 1]
                vals = _page(epoch * 1000 + token)
                new = ref.encode_packet_page(vals, ref.next_generation(own), epoch)
                assert ref.decode_packet_page([list(r) for r in own[:8]] + [new[8]], epoch) is None
                assert ref.decode_packet_page(own, epoch) is None
                assert ref.decode_packet_page(new, epoch) == vals
                banks[epoch & 1] = new


# ============================================================================================ end to end (small)
H_SMALL, F_SMALL, E_SMALL = 1024, 64, 8  # H large enough for the row relative L2 of BF16 rounding


def _small_weights(kind: str, shared: bool, seed: int) -> dict:
    g = torch.Generator().manual_seed(seed)
    w = {"norm_weight": (torch.randn(H_SMALL, generator=g) * 0.1).to(torch.bfloat16),
         "router": torch.randn(E_SMALL, H_SMALL, generator=g) * 0.2,  # the FP32 gate
         "bias": torch.randn(E_SMALL, generator=g) * 0.1}
    e4m3 = lambda *s: (torch.randn(*s, generator=g) * 0.5).to(torch.float8_e4m3fn).view(torch.uint8)
    ue8 = lambda *s: torch.randint(118, 127, s, generator=g, dtype=torch.int32).to(torch.uint8)
    if kind == "nvfp4":
        w["gate_up_fp4"] = torch.randint(0, 256, (E_SMALL, 2 * F_SMALL, H_SMALL // 2), generator=g,
                                         dtype=torch.int32).to(torch.uint8)
        w["gate_up_fp4_scales"] = torch.randint(0x28, 0x49, (E_SMALL, 2 * F_SMALL, H_SMALL // 16), generator=g,
                                                dtype=torch.int32).to(torch.uint8)
        w["down_fp4"] = torch.randint(0, 256, (E_SMALL, H_SMALL, F_SMALL // 2), generator=g,
                                      dtype=torch.int32).to(torch.uint8)
        w["down_fp4_scales"] = torch.randint(0x28, 0x49, (E_SMALL, H_SMALL, F_SMALL // 16), generator=g,
                                             dtype=torch.int32).to(torch.uint8)
        w["gate_up_global"] = 64 + 64 * torch.rand(E_SMALL, generator=g)
        w["down_input_global"] = torch.tensor([7., 24., 16., 7.] * 2)
        w["down_global"] = 64 + 64 * torch.rand(E_SMALL, generator=g)
    else:
        w["gate_up"] = e4m3(E_SMALL, 2 * F_SMALL, H_SMALL)
        w["gate_up_scales"] = ue8(E_SMALL, 2 * F_SMALL, H_SMALL // 32)
        w["down"] = e4m3(E_SMALL, H_SMALL, F_SMALL)
        w["down_scales"] = ue8(E_SMALL, H_SMALL, F_SMALL // 32)
    if shared:
        w["sh_gate_up"] = e4m3(2 * F_SMALL, H_SMALL)
        w["sh_gate_up_scales"] = ue8(2 * F_SMALL, H_SMALL // 32)
        w["sh_down"] = e4m3(H_SMALL, F_SMALL)
        w["sh_down_scales"] = ue8(H_SMALL, F_SMALL // 32)
    return w


def _perfect_images(golden: dict, kind: str, shared: bool, epoch: int) -> ref.KernelImages:
    n = golden["n"].shape[0]
    img = ref.KernelImages(
        epoch=epoch, rs=golden["rs_used"].clone(), rs_epochs=torch.full((n, 4), epoch), rs_replicas_equal=True,
        xq_codes=golden["xq_codes"].clone(), xq_scales=golden["xq_scales"].clone(),
        route_ids=golden["route_ids_c"].clone(), route_w=golden["route_w_c"].clone(),
        route_epochs=torch.full((n, 2), epoch), h=golden["h_exact"].clone(), h_tags=torch.full((n, 4, 240), epoch))
    if kind == "nvfp4":
        img.xq4_codes, img.xq4_sf, img.xq4_s = golden["xq4_codes"], golden["xq4_sf"], golden["xq4_s"]
    if shared:
        img.a_s = golden["a_s_exact"].clone()
        codes, sb = ref.mx_encode(img.a_s)
        img.a_s_image = (codes, ref.mx_scale_bf16_bits(sb))
    return img


@pytest.mark.parametrize("kind,shared", [("nvfp4", True), ("mxfp8", True), ("mxfp8", False)])
def test_two_level_gate_end_to_end(kind: str, shared: bool) -> None:
    w = _small_weights(kind, shared, seed=21)
    if kind == "mxfp8" and not shared:
        ref.route_dense(w)
    g = torch.Generator().manual_seed(22)
    n = 8
    attn = torch.randn(n, H_SMALL, generator=g).to(torch.bfloat16)
    res = torch.randn(n, H_SMALL, generator=g).to(torch.bfloat16)
    g0 = ref.moe_golden(attn, res, w, kind, reduce=lambda t: t)
    img = _perfect_images(g0, kind, shared, epoch=3)
    if kind == "nvfp4":
        img.h_image = ref.h_down_images(img.h, kind, w["down_input_global"], img.route_ids)
    # router partials: the exact logits split in four equal parts (each within the bound of its own sum)
    img.router_partials = (g0["split_logits"].float(), torch.full((n, 4, E_SMALL), 3))
    golden = ref.moe_golden(attn, res, w, kind, kernel=ref.kernel_substitutes(img, shared), reduce=lambda t: t)
    rep = ref.level1(golden, img, w, kind)
    assert not rep.failures, rep.failures
    assert rep.points["h"]["flips"] == 0 and rep.points["route_ids"]["flips"] == 0
    if not shared:
        assert golden["route_ids"].tolist() == [[0, 1, 2, 3]] * n and float(golden["sh_local"].abs().sum()) == 0.0
    outs = {"hidden_states": golden["hidden_states"].clone(), "output": golden["output"].clone(),
            "residual_out": golden["residual_out"].clone(), "route_ids": golden["route_ids"].clone()}
    rep2 = ref.level2(golden, outs, aux=golden["output"].clone())
    assert not rep2.failures, rep2.failures
    # one h element a whole ulp off in the middle of an interval: uncertified
    bad = img.h.clone()
    t, s, c = (golden["h_exact"].abs() > 0.05).nonzero()[0].tolist()
    bad[t, s, c] = float(bad[t, s, c]) * (1 + 2.0 ** -6)
    img.h = bad
    golden = ref.moe_golden(attn, res, w, kind, kernel=ref.kernel_substitutes(img, shared), reduce=lambda t: t)
    assert ref.level1(golden, img, w, kind).points["h"]["uncertified"] == 1
    assert not ref.router_logit_gate(golden, img).failures
    # router partials far from the exact logits
    img.router_partials = (img.router_partials[0] + 0.5, img.router_partials[1])
    assert any("router logits" in f for f in ref.level1(golden, img, w, kind).failures)
    assert ref.router_logit_gate(golden, img).failures
    # an xq code that is not MXFP8(n): fails bit for bit
    img.xq_codes = img.xq_codes.clone()
    img.xq_codes[0, 0] ^= 1
    assert any("xq differs" in f for f in ref.level1(golden, img, w, kind).failures)



@pytest.mark.parametrize("kind,shared", [("nvfp4", True), ("mxfp8", False)])
def test_end_to_end_gate(kind: str, shared: bool) -> None:
    w = _small_weights(kind, shared, seed=41)
    if kind == "mxfp8" and not shared:
        ref.route_dense(w)
    g = torch.Generator().manual_seed(42)
    n = 8
    attn = torch.randn(n, H_SMALL, generator=g).to(torch.bfloat16)
    res = torch.randn(n, H_SMALL, generator=g).to(torch.bfloat16)
    g0 = ref.moe_golden(attn, res, w, kind, reduce=lambda t: t)
    ids = g0["route_ids_c"].clone()
    golden = ref.moe_golden(attn, res, w, kind, kernel={"route_ids": ids}, reduce=lambda t: t)
    outs = {"hidden_states": golden["hidden_states"].clone(), "output": golden["output"].clone(),
            "residual_out": golden["residual_out"].clone(), "route_ids": ids.int()}
    rep = ref.end_to_end(golden, outs, ids, aux=golden["output"].clone())
    assert not rep.failures, rep.failures
    assert rep.stats["route_flips"]["tokens"] == 0 and rep.stats["residual_out_mismatches"] == 0
    assert rep.stats["hidden_states"]["rel_l2_max"] < ref.MOE_MAX_REL
    # a row one BF16 ulp off on a few elements passes; noise of 4e-3 relative fails (per row, not over the call)
    row = golden["hidden_states"][2].double()
    outs["hidden_states"] = golden["hidden_states"].clone()
    bumped = row.clone()
    bumped[:8] = bumped[:8] + ref.ulp_bf16(row[:8].float()).double()
    outs["hidden_states"][2] = bumped.to(torch.bfloat16)
    assert not ref.end_to_end(golden, outs, ids).failures
    noise = torch.randn(row.shape, generator=torch.Generator().manual_seed(43), dtype=torch.float64)
    outs["hidden_states"][2] = (row + noise * (4e-3 * row.norm() / noise.norm())).to(torch.bfloat16)
    rep = ref.end_to_end(golden, outs, ids)
    assert rep.failures and "hidden_states: 1 rows" in rep.failures[0] and rep.stats["hidden_states"]["rel_l2_row"] == 2
    # a different selection is reported, never failed by itself
    if kind == "nvfp4":
        flip = ids.clone()
        e = int(torch.sort(golden["route_key64"][0], descending=True).indices[4])
        flip[0, 3] = e
        gf = ref.moe_golden(attn, res, w, kind, kernel={"route_ids": flip}, reduce=lambda t: t)
        outs = {"hidden_states": gf["hidden_states"].clone(), "output": gf["output"].clone(),
                "residual_out": gf["residual_out"].clone(), "route_ids": flip.int()}
        rep = ref.end_to_end(gf, outs, flip)
        assert not rep.failures and rep.stats["route_flips"]["tokens"] == 1 and rep.stats["route_flips"]["first"] == [0]
    # residual_out mismatches are counted, not failed
    outs["residual_out"] = outs["residual_out"].clone()
    outs["residual_out"][0, 0] = -outs["residual_out"][0, 0] + 1
    rep = ref.end_to_end(golden if kind != "nvfp4" else gf, outs, ids if kind != "nvfp4" else flip)
    assert rep.stats["residual_out_mismatches"] == 1


def test_single_request_substitutes_follow_the_stack_check() -> None:
    img = ref.KernelImages(epoch=1, rs=torch.ones(8, 1), rs_epochs=torch.ones(8, 4), rs_replicas_equal=True,
                           xq_codes=torch.zeros(8, 4, dtype=torch.uint8), xq_scales=torch.zeros(8, 1, dtype=torch.uint8),
                           route_ids=torch.zeros(8, 4, dtype=torch.long), route_w=torch.ones(8, 4),
                           route_epochs=torch.ones(8, 2), h=torch.zeros(8, 4, 16), h_tags=torch.ones(8, 4, 1),
                           a_s=torch.zeros(8, 16))
    assert set(ref.single_request_substitutes(img, True)) == {"rs", "route_ids", "h", "a_s"}
    assert set(ref.single_request_substitutes(img, False)) == {"rs", "route_ids", "h"}


def test_bit_equal_compares_nan_sentinels_by_bits() -> None:
    sentinel = torch.tensor([0x7FA5], dtype=torch.int16).view(torch.bfloat16)  # a NaN payload
    a = torch.zeros(4, 8, dtype=torch.bfloat16)
    a[2:] = sentinel
    b = a.clone()
    assert not torch.equal(a, b)  # IEEE equality: NaN != NaN
    assert ref.bit_equal(a, b)
    b[0, 0] = -0.0
    assert not ref.bit_equal(a, b) and int(ref.bit_diff(a, b).sum()) == 1
    assert ref.bit_equal(torch.arange(4), torch.arange(4))
    with pytest.raises(ValueError):
        ref.bit_diff(a, a.float())

def test_dense_without_shared_adds_zero() -> None:
    w = _small_weights("mxfp8", True, seed=31)
    ref.route_dense(w)
    zero = dict(w)
    for k in ref.SHARED_KEYS:
        zero[k] = torch.zeros_like(w[k])
    none = dict(w)
    for k in ref.SHARED_KEYS:
        none[k] = None
    g = torch.Generator().manual_seed(32)
    attn = torch.randn(8, H_SMALL, generator=g).to(torch.bfloat16)
    res = torch.randn(8, H_SMALL, generator=g).to(torch.bfloat16)
    a = ref.moe_golden(attn, res, zero, "mxfp8", reduce=lambda t: t)
    b = ref.moe_golden(attn, res, none, "mxfp8", reduce=lambda t: t)
    assert torch.equal(a["hidden64"], b["hidden64"]) and torch.equal(a["output"], b["output"])
    assert math.isclose(float(a["sh_local"].abs().sum()), 0.0)
    with pytest.raises(ValueError):
        partial = dict(w)
        partial["sh_down"] = None
        ref.has_shared(partial)


def _copy_run(n: int = 8, seed: int = 5) -> dict:
    g = torch.Generator().manual_seed(seed)
    bf = lambda *s: torch.randn(*s, generator=g).bfloat16()  # noqa: E731
    return {"route_ids": torch.randint(0, ref.EXPERTS, (n, 4), generator=g), "rs": torch.rand(n, 1, generator=g),
            "h": bf(n, 4, ref.F_SLICE).float(), "a_s": bf(n, ref.F_SLICE).float(),
            "rows": {k: bf(n, ref.HIDDEN) for k in ("hidden_states", "output", "residual_out")}}


def test_copy_vs_root_report() -> None:
    """The copy-vs-root comparison: equal runs pass with nothing off; the fraction of elements off and the output
    distance are held to COPY_FACTOR x the case's fixed maxima (a maximum of 0: none may differ; no entry: reported
    only, also for an element many ulps off); another route id or residual_out fails; copy-vs-root is refused on the
    root before any GPU work; every bound entry covers the cases the gate runs."""
    import copy
    import sys

    from tests.inference.high_tps.msa_v2 import tp7_batch_moe_check as MC

    root = _copy_run()
    zero = {"rs": 0.0, "h": 0.0, "a_s": 0.0, "rel_l2": 0.0}
    rep = MC.copy_root_report(copy.deepcopy(root), root, zero)
    assert rep.failures == [] and rep.stats["h_off"] == rep.stats["a_s_off"] == rep.stats["rs_off"] == 0
    assert rep.stats["output_rel_l2"] == 0.0
    one = copy.deepcopy(root)
    v = root["h"][1, 2, 3]
    one["h"][1, 2, 3] = v + 40 * float(ref.ulp_bf16(v))
    assert MC.copy_root_report(one, root, None).failures == []
    rep = MC.copy_root_report(one, root, zero)
    assert rep.stats["h_off"] == 1 and rep.stats["h_max_ulps"] == 40.0 and any("h:" in f for f in rep.failures)
    n_h = root["h"].numel()
    loose = dict(zero, h=1.0 / (MC.COPY_FACTOR * n_h))
    assert MC.copy_root_report(one, root, loose).failures == []
    two = copy.deepcopy(one)
    two["h"][0, 0, 0] = root["h"][0, 0, 0] + float(ref.ulp_bf16(root["h"][0, 0, 0]))
    assert MC.copy_root_report(two, root, loose).failures
    for key in ("route_ids",):
        other = copy.deepcopy(root)
        other[key][0, 0] = other[key][0, 0] + 1
        assert MC.copy_root_report(other, root, None).failures, key
    other = copy.deepcopy(root)
    other["rows"]["residual_out"][0, 0] += 1
    assert MC.copy_root_report(other, root, None).failures
    other = copy.deepcopy(root)
    other["rows"]["output"] = (other["rows"]["output"].float() * 1.01).bfloat16()
    assert MC.copy_root_report(other, root, dict(zero, rel_l2=1e-3)).failures
    assert MC.copy_root_report(other, root, dict(zero, rel_l2=0.1)).failures == []
    copies = [f"moe_{s.name}" for s in __import__(
        "inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7_batch.segments", fromlist=["SEGMENTS"]).SEGMENTS]
    kinds = {f"{k}_{r}_x{x}" for k, r in (("nvfp4", "bias0"), ("mxfp8", "dense")) for x in MC.COPY_SCALES}
    assert set(MC.COPY_FIXED_MAX) == {(c, k) for c in copies for k in kinds}
    sys_argv = sys.argv
    try:
        sys.argv = ["tp7_batch_moe_check", "--gate", "copy-vs-root", "--out", "/nonexistent"]
        with pytest.raises(SystemExit) as exc:
            MC.main()
        assert exc.value.code == 2
    finally:
        sys.argv = sys_argv
