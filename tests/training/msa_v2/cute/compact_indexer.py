"""Independent compact input construction and expanded-token reference data."""

import torch


def compact_keys(keys, cu_k, fragments=None):
    """Return compact centers, their offsets, and token-space reference keys.

    Shared fragments consume successive prefixes of the same physical document.
    Centers are generated once for that document; a partial prefix retains its
    own logical token length, including the final center's visible multiplicity.
    """
    bounds = cu_k.tolist()
    roots = list(range(len(bounds) - 1)) if fragments is None else fragments.tolist()
    starts = sorted(set(roots))
    physical = [0] * len(bounds)
    centers = []
    expanded = torch.empty_like(keys)
    base = 0
    for root, end in zip(starts, starts[1:] + [len(bounds) - 1]):
        lo, hi = bounds[root], bounds[end]
        center = keys[lo:hi:4].clone()
        centers.append(center)
        expanded[lo:hi] = center.repeat_interleave(4, dim=0)[: hi - lo]
        for b in range(root, end + 1):
            physical[b] = base + (bounds[b] - lo + 3) // 4
        base += center.shape[0]
    return (
        torch.cat(centers),
        torch.tensor(physical, dtype=torch.int32, device=keys.device),
        expanded,
    )
