"""Single-decision certificates for the batched MoE reference test.

The kernels accumulate every GEMM in FP32 (tensor-core order); the reference accumulates in FP64. A quantization decision
whose exact value lies within FP32 accumulation error of its rounding boundary (the BF16 rounding of a shared FC1 output,
a routed NVFP4 code or block scale, the top-4 boundary, a BF16 route weight) is implementation-defined, and resolving it
the other way moves the token's whole row by up to one quantization step. A row that misses the reference passes only if
one such decision of that token on one rank, flipped, reproduces the kernel's row bit for bit.
"""

import torch

from tests.inference.high_tps.msa_v1.mega_moe import reference as ref
from tests.inference.high_tps.msa_v1.mega_moe.reference import I, K

MARGIN = 2.0**-20  # relative: a few FP32 ulps of the decision's value
EDGES = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)  # E2M1 rounding boundaries
GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _mm(a, b):
    return (a.double() @ b.double().T).float()


def token_row(weights, hidden, fc2_alpha, t, ov=None):
    """Token t's partial row [H] of local_partial64, with at most one decision overridden: ('sbf', j, v) the BF16
    shared FC1 output j; ('rmid', k, mid) route k's decoded NVFP4 intermediate; ('rw', k, v) route k's BF16 weight;
    ('topk', ids) the selected experts. Returns (row, the token's intermediates for flip_candidates)."""
    x = hidden.float()[t:t + 1]
    raw = torch.sigmoid(_mm(x, weights.router_weight))
    score = raw + weights.router_correction_bias
    ids = torch.argsort(score, dim=-1, descending=True, stable=True)[..., :K]
    if ov is not None and ov[0] == 'topk':
        ids = ov[1]
    sel = raw.gather(-1, ids); den = sel.sum(-1, keepdim=True)
    rwb = ref.bf16_round(sel / torch.where(den > 0, den, torch.ones_like(den)))
    if ov is not None and ov[0] == 'rw':
        rwb = rwb.clone(); rwb[0, ov[1]] = ov[2]
    sin = ref.mx_decode(*ref.mx_quant(x)); rin = ref.nv_decode(*ref.nv_quant(x))
    fc1 = ref.mx_decode(weights.shared_fc1_weight.view(torch.uint8), weights.shared_fc1_weight_sf)
    sd = _mm(sin, fc1)
    sdb = ref.bf16_round(sd)
    if ov is not None and ov[0] == 'sbf':
        sdb = sdb.clone(); sdb[0, ov[1]] = ov[2]
    sact = ref.shared_activation(sdb[:, :I], sdb[:, I:])
    fc2 = ref.mx_decode(weights.shared_fc2_weight.view(torch.uint8), weights.shared_fc2_weight_sf)
    shared = _mm(ref.mx_decode(*ref.mx_quant(sact)), fc2)
    routed = torch.zeros_like(shared); acts = []
    for k in range(K):
        e = int(ids[0, k])
        w1 = ref.nv_decode(weights.routed_fc1_weight[e], weights.routed_fc1_weight_sf[e])
        dot = _mm(rin, w1) * weights.routed_fc1_alpha[e]
        act = ref.activation(dot[:, :I], dot[:, I:]); acts.append(act[0])
        mid = ref.nv_decode(*ref.nv_quant(act))
        if ov is not None and ov[0] == 'rmid' and ov[1] == k:
            mid = ov[2].unsqueeze(0)
        w2 = ref.nv_decode(weights.routed_fc2_weight[e], weights.routed_fc2_weight_sf[e])
        routed = routed + ref.bf16_round(_mm(mid, w2) * fc2_alpha[e]) * rwb[:, k:k + 1]
    row = (ref.bf16_round(shared) + routed).bfloat16()[0]
    return row, dict(raw=raw[0], score=score[0], ids=ids, sd=sd[0], acts=acts)


def _bf16_neighbour(v):
    """(relative distance of v to its nearest BF16 rounding midpoint, the BF16 value on the other side of it)."""
    b = torch.tensor(v).bfloat16()
    if float(b) == 0.0:
        return 1.0, 0.0
    step = 1 if float(b) > 0 else -1
    lo = float(b.view(torch.int16).sub(step).view(torch.bfloat16))
    hi = float(b.view(torch.int16).add(step).view(torch.bfloat16))
    bf = float(b); m_lo, m_hi = (bf + lo) / 2, (bf + hi) / 2
    if abs(v - m_lo) < abs(v - m_hi):
        return abs(v - m_lo) / abs(v), lo
    return abs(v - m_hi) / abs(v), hi


def _quant_block(a16, scale):
    """reference.nv_quant's decode of one 16-value block with a given (E4M3-exact) block scale."""
    q = a16 * (1.0 / scale if scale > 0 else 0.0); m = q.abs()
    edges = torch.tensor(EDGES, device=a16.device)
    code = torch.bucketize(m.contiguous(), edges, right=False)
    for j in range(7):
        if j & 1:
            code = torch.where(m == edges[j], torch.full_like(code, j + 1), code)
    return torch.sign(q) * torch.tensor(GRID, device=a16.device)[code] * scale


def flip_candidates(info, margin=MARGIN):
    """The token's accumulation-dependent decisions within `margin` (relative) of their boundary, each as an override
    of token_row: BF16 rounding of the shared FC1 outputs, routed NVFP4 element codes and block scales, the top-4
    boundary, the BF16 route weights."""
    out = []
    sd = info['sd'].double().cpu(); b = sd.float().bfloat16().double()
    ulp = torch.exp2(torch.floor(torch.log2(b.abs().clamp_min(1e-30))) - 7)
    near = (((sd - b).abs() - ulp / 2).abs() / sd.abs().clamp_min(1e-30)) <= 4 * margin
    for j in near.nonzero(as_tuple=True)[0].tolist():
        m, alt = _bf16_neighbour(float(sd[j]))
        if m <= margin:
            out.append((m, ('sbf', j, alt)))
    dev = info['sd'].device
    table = torch.sort(torch.arange(0, 127, dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn).float()).values
    for k, act in enumerate(info['acts']):
        a = act.reshape(-1, 16)
        sc = (a.abs().amax(-1) / 6).clamp_max(448); sce = sc.to(torch.float8_e4m3fn).float()
        q = a / torch.where(sce > 0, sce, torch.ones_like(sce)).unsqueeze(-1)
        edges = torch.tensor(EDGES, device=dev)
        de = ((q.abs().unsqueeze(-1) - edges).abs().amin(-1) / q.abs().clamp_min(1e-30)).flatten()
        base = ref.nv_decode(*ref.nv_quant(act.unsqueeze(0)))[0].reshape(-1, 16)
        for j in (de <= margin).nonzero(as_tuple=True)[0].tolist():
            blk, jj = divmod(j, 16); val = float(q[blk, jj]); mag = abs(val)
            i = min(range(7), key=lambda u: abs(EDGES[u] - mag))
            cur = GRID[i] if mag < EDGES[i] else GRID[i + 1]
            alt = GRID[i + 1] if cur == GRID[i] else GRID[i]
            mid = base.clone(); mid[blk, jj] = (1 if val >= 0 else -1) * alt * sce[blk]
            out.append((float(de[j]), ('rmid', k, mid.flatten())))
        kk = torch.searchsorted(table, sc).clamp(1, table.numel() - 1)
        mids = (table[kk - 1] + table[kk]) / 2
        dsc = (sc - mids).abs() / sc.clamp_min(1e-30)
        for blk in (dsc <= margin).nonzero(as_tuple=True)[0].tolist():
            if sc[blk] > 0:
                other = table[kk[blk]] if float(sce[blk]) == float(table[kk[blk] - 1]) else table[kk[blk] - 1]
                mid = base.clone(); mid[blk] = _quant_block(a[blk], float(other))
                out.append((float(dsc[blk]), ('rmid', k, mid.flatten())))
    sc = info['score']; order = torch.argsort(sc, descending=True, stable=True)
    gap = float((sc[order[3]] - sc[order[4]]).abs() / sc[order[3]].abs().clamp_min(1e-30))
    if gap <= margin:
        ids = info['ids'].clone(); ids[0, 3] = order[4]
        out.append((gap, ('topk', ids)))
    sel = info['raw'][info['ids'][0]]
    for k in range(K):
        m, alt = _bf16_neighbour(float(sel[k] / sel.sum()))
        if m <= margin:
            out.append((m, ('rw', k, alt)))
    return sorted(out, key=lambda x: x[0])
