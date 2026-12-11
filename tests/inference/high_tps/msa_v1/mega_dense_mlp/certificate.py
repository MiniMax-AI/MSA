"""Decision certificates for the mega dense MLP reference test.

The kernel accumulates every GEMM in FP32 (tensor-core order, K splits summed in a fixed order) and evaluates the
shared expert's SwiGLU-OAI in fast-math semantics; the reference here accumulates in FP64, uses the exact sigmoid
and rounds FP64 values to BF16 directly (no FP32 double rounding). A rounding decision whose exact value lies within
the kernel's error bound of its boundary is implementation-defined:
- row decisions: the BF16 rounding of an FC1 output (gate or up; bound: K = 6144 units of 2^-24 times the sum of
  the absolute products, the worst case of any FP32 summation order) or of an activation (bound: 64 units of 2^-24
  times its magnitude, the fast-math evaluation); flipping one moves the token's MXFP8 intermediate and so its whole
  output row;
- element decisions: the BF16 rounding of one rank's FC2 partial of one output element (bound: K = 1536 units of
  2^-24 times the sum of its absolute products).
A token row that misses the reference passes only if at most two row decisions, flipped, followed by element
decisions (at most three per mismatching element), all within their bounds, reproduce the kernel's row bit for bit.
Row decisions are searched among the effective ones (those whose flip changes the MXFP8 intermediate: a code or a
group scale), closest to their boundary first.
Distances are reported in units of their bound's scale (2^-24 times the sum of absolute products or the magnitude).
"""

import torch

from tests.inference.high_tps.msa_v1.mega_moe.reference import bf16_round, mx_decode, mx_quant

H, FULL, I, WORLD = 6144, 12288, 1536, 8
U = 2.0**-24
GU_BOUND, ACT_BOUND, PARTIAL_BOUND = 6144.0, 64.0, 1536.0
ROW_CANDIDATES = 64  # effective row decisions tried per token, closest to their boundary (in bound units) first
PAIR_CANDIDATES = 16  # the closest effective row decisions tried in pairs
ELEMENT_CANDIDATES = 6  # the partials of a mismatching element tried, closest first


def _bf16_step(r, direction):
    """The BF16 values adjacent to the BF16 values r (FP64) toward +inf (direction 1) or -inf (-1), as FP64."""
    bits = r.float().bfloat16().view(torch.int16).to(torch.int32)
    delta = torch.where(r < 0, -direction, direction)
    step = torch.where(r == 0, torch.full_like(bits, 1 if direction > 0 else -32767), bits + delta)
    return step.to(torch.int16).view(torch.bfloat16).double()


def bf16_round64(x):
    """FP64 values rounded once to BF16 (nearest, ties to even), as FP64."""
    r = bf16_round(x.float()).double()
    candidates = torch.stack([_bf16_step(r, -1), r, _bf16_step(r, 1)])
    distance = (candidates - x).abs()
    odd = (candidates.float().bfloat16().view(torch.int16) & 1).bool()
    key = torch.where(distance == distance.amin(dim=0), odd.int(), 2)
    return candidates.gather(0, key.argmin(dim=0, keepdim=True))[0]


def _decision(x, scale):
    """For FP64 values x: their BF16 rounding, the adjacent BF16 value on x's side (the flipped decision) and the
    distance of x to the boundary between them in units of U * scale."""
    r = bf16_round64(x)
    other = torch.where(x > r, _bf16_step(r, 1), _bf16_step(r, -1))
    return r, other, (x - (r + other) / 2).abs() / (scale * U).clamp_min(1e-300)


def activation64(gate, up):
    gate = gate.clamp_max(7)
    up = up.clamp(-7, 7)
    return (up + 1) * gate * torch.sigmoid(1.702 * gate)


class DecodedWeights:
    """FP64-decoded full logical weights and their magnitudes, built once per test process."""

    def __init__(self, q1, s1, q2, s2):
        self.w1 = mx_decode(q1.view(torch.uint8), s1).double()  # [2 FULL, H]
        self.w2 = mx_decode(q2.view(torch.uint8), s2).double()  # [H, FULL]
        self.a1, self.a2 = self.w1.abs(), self.w2.abs()


class Token:
    """One token's FP64 FC1 outputs and activations with their decisions."""

    def __init__(self, w, hidden_row):
        xq, xs = mx_quant(hidden_row.float()[None])
        x = mx_decode(xq, xs).double()[0]
        self.gu = w.w1 @ x
        self.gu_r, self.gu_o, self.gu_d = _decision(self.gu, w.a1 @ x.abs())
        self.act = activation64(self.gu_r[:FULL], self.gu_r[FULL:])
        self.act_r, self.act_o, self.act_d = _decision(self.act, self.act.abs())

        # the base intermediate: the MXFP8 codes / scales of the BF16 activations, decoded
        self.hq, self.hs = mx_quant(self.act_r.float()[None])
        self.hd = mx_decode(self.hq, self.hs).double()[0]

    def candidates(self):
        """Effective row decisions within their bounds, closest first: (kind, index, distance, flipped value, share of
        the bound, group, decoded group after the flip [32])."""
        found = []
        gate, up = self.gu_r[:FULL], self.gu_r[FULL:]
        for kind, d, o, bound in (("gu", self.gu_d, self.gu_o, GU_BOUND), ("act", self.act_d, self.act_o, ACT_BOUND)):
            share = d / bound
            index = torch.nonzero(share <= 1).flatten()
            if index.numel() == 0:
                continue
            channel = index % FULL if kind == "gu" else index
            if kind == "gu":
                g2 = torch.where(index < FULL, o[index], gate[channel])
                u2 = torch.where(index >= FULL, o[index], up[channel])
                h2 = bf16_round64(activation64(g2, u2))
            else:
                h2 = o[index]
            changed = h2 != self.act_r[channel]
            index, channel, h2 = index[changed], channel[changed], h2[changed]
            if index.numel() == 0:
                continue
            group = channel // 32
            rows = self.act_r.view(-1, 32)[group].clone()  # [n, 32]
            rows[torch.arange(rows.shape[0]), channel % 32] = h2
            q2, s2 = mx_quant(rows.float())
            effective = (q2 != self.hq.view(-1, 32)[group]).any(1) | (s2[:, 0] != self.hs.view(-1)[group])
            index, group = index[effective], group[effective]
            decoded = mx_decode(q2[effective], s2[effective]).double()
            order = torch.argsort(share[index])[:ROW_CANDIDATES]
            for k in order.tolist():
                j = int(index[k])
                found.append((kind, j, float(d[j]), float(o[j]), float(share[j]), int(group[k]), decoded[k]))
        found.sort(key=lambda c: c[4])
        return found[:ROW_CANDIDATES]


def token_partials(w, token, overrides=()):
    """The eight ranks' FP64 FC2 partials [WORLD, H] (before their BF16 rounding) and their scales, with effective
    row decisions overridden (candidates of Token.candidates: each replaces one decoded 32-channel group)."""
    hd = token.hd.clone()
    for c in overrides:
        hd[32 * c[5] : 32 * c[5] + 32] = c[6]
    partials = torch.stack([w.w2[:, r * I : (r + 1) * I] @ hd[r * I : (r + 1) * I] for r in range(WORLD)])
    scales = torch.stack([w.a2[:, r * I : (r + 1) * I] @ hd[r * I : (r + 1) * I].abs() for r in range(WORLD)])
    return partials, scales


def _sum_row(rounded, residual):
    total = torch.zeros(rounded.shape[1:], dtype=torch.float32, device=rounded.device)
    for r in range(WORLD):
        total = total + rounded[r]
    return bf16_round(bf16_round(total) + residual)


def _trial_sets():
    """Rank subsets of up to three of the ELEMENT_CANDIDATES closest partials, as candidate-position masks."""
    import itertools

    sets = [c for n in (1, 2, 3) for c in itertools.combinations(range(ELEMENT_CANDIDATES), n)]
    mask = torch.zeros((len(sets), ELEMENT_CANDIDATES), dtype=torch.bool)
    for t, c in enumerate(sets):
        mask[t, list(c)] = True
    return mask


_TRIALS = _trial_sets()


def _element_flips(partials, scales, residual_row, kernel_row):
    """Certify each mismatching element by up to three flipped partial roundings within their bound (every
    element's trials evaluated at once, the first matching subset in order of size and closeness); returns
    (flips, the largest flip distance in bound units, uncertified elements with diagnostics)."""
    rounded, other, distance = _decision(partials, scales)
    rounded, other, distance = rounded.float(), other.float(), distance / PARTIAL_BOUND
    residual = residual_row.float()
    base = _sum_row(rounded, residual)
    bad = torch.nonzero(base != kernel_row).flatten()
    if bad.numel() == 0:
        return {}, 0.0, []
    d = distance[:, bad].T  # [E, WORLD]
    order = torch.argsort(d, dim=1)[:, :ELEMENT_CANDIDATES]  # [E, C] ranks, closest first
    trials = _TRIALS.to(partials.device)  # [T, C]
    allowed = torch.gather(d, 1, order) <= 1  # [E, C]
    valid = ~(trials[None] & ~allowed[:, None]).any(-1)  # [E, T]: every flipped candidate within its bound
    flip = torch.zeros((bad.numel(), trials.shape[0], WORLD), dtype=torch.bool, device=partials.device)
    flip.scatter_(2, order[:, None, :].expand(-1, trials.shape[0], -1), trials[None].expand(bad.numel(), -1, -1))
    column = torch.where(flip, other[:, bad].T[:, None, :], rounded[:, bad].T[:, None, :])  # [E, T, WORLD]
    total = torch.zeros(column.shape[:2], dtype=torch.float32, device=partials.device)
    for q in range(WORLD):
        total = total + column[..., q]
    match = (bf16_round(bf16_round(total) + residual[bad][:, None]) == kernel_row[bad][:, None]) & valid
    found = match.any(1)
    first = match.int().argmax(1)
    flips, worst, left = {}, 0.0, []
    for i, e in enumerate(bad.tolist()):
        if found[i]:
            ranks = order[i][trials[first[i]]].tolist()
            flips[e] = tuple(ranks)
            worst = max(worst, max(float(distance[r, e]) for r in ranks))
        elif len(left) < 8:
            left.append((e, float(kernel_row[e]), float(base[e]), [f"{float(v):.1e}" for v in torch.sort(d[i]).values[:4]]))
    uncertified = int((~found).sum())
    if uncertified > len(left):
        left += [None] * (uncertified - len(left))
    return flips, worst, left


def certify_row(w, hidden_row, residual_row, kernel_row):
    """Return (certified, description) for one token row of the kernel."""
    kernel_row = kernel_row.float()
    token = Token(w, hidden_row)
    partials, scales = token_partials(w, token)
    flips, worst, left = _element_flips(partials, scales, residual_row, kernel_row)
    if not left:
        return True, f"{len(flips)} element flips (largest {worst:.2e} of the bound)"
    candidates = token.candidates()
    for c in candidates:
        partials, scales = token_partials(w, token, [c])
        flips, worst, rest = _element_flips(partials, scales, residual_row, kernel_row)
        if not rest:
            return True, (f"{c[0]}[{c[1]}] flipped ({c[4]:.2e} of its bound), {len(flips)} element flips "
                          f"(largest {worst:.2e} of the bound)")
    closest = candidates[:PAIR_CANDIDATES]
    for n, first in enumerate(closest):
        for second in closest[n + 1 :]:
            if first[5] == second[5]:
                continue  # one group: the pair's joint requantization is not the two single decodes
            partials, scales = token_partials(w, token, [first, second])
            flips, worst, rest = _element_flips(partials, scales, residual_row, kernel_row)
            if not rest:
                return True, (f"{first[0]}[{first[1]}] and {second[0]}[{second[1]}] flipped ({first[4]:.2e}, "
                              f"{second[4]:.2e} of their bounds), {len(flips)} element flips (largest {worst:.2e})")
    head = [(c[0], c[1], f"{c[4]:.1e}") for c in candidates[:3]]
    shown = [x for x in left if x is not None][:4]
    return False, (f"{len(left)} elements uncertified without a row flip: {shown}; {len(candidates)} effective "
                   f"row decisions, closest {head}")
