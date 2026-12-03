"""Projection gate of the multi-request indexer: the segment copies against the whole-range kernel on the same cells.

    python -m tests.inference.high_tps.msa_v2.tp7_batch_index_relative_gate SEG.json ... --root ROOT.json ...

The arguments are result files of ``tp7_batch_validation`` (precision) of the same cells and arguments, run on the
segmented plans (the copies) and with ``--no-segmented`` (the whole-range kernel). The counts are the index
projection counts of each call (``tp7_batch_indexer_check``: certified / other elements against the exact
projection of the kernel's activation image, the NVFP4 Q codes off that projection's image, the selections off its
scores). Per copy, over its cell-windows on which the whole-range kernel has at least ``MIN_ROOT_CERTIFIED``
certified elements: the median of (certified + other)(copy) / (certified + other)(whole range) is at most
``RATIO_MAX``; per cell-window: the copy's other, changed Q codes and selections off exceed the whole-range kernel's
by at most ``OTHER_MAX``, ``QCODES_MAX`` and ``SELECTION_MAX``. Exit status 0 when every copy passes.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

# Separation on the copies with and without the per-page promotion of the projection (default group and the b17_32 /
# b33_64 cells, K x 1.0): the promoted copies' median ratio is at most 1.071 (margin 0.049), the unpromoted ones' at
# least 1.183 (margin 0.063).
RATIO_MAX = 1.12
OTHER_MAX = 5
QCODES_MAX = 8
SELECTION_MAX = 2
MIN_ROOT_CERTIFIED = 1
COPIES = ((4, "b2_4"), (8, "b5_8"), (16, "b9_16"), (32, "b17_32"), (64, "b33_64"))


def load(files: list[Path]) -> dict:
    """{(cell, window, B): projection counts} of the result files."""

    out = {}
    for f in files:
        r = json.loads(Path(f).read_text())
        for c in r["cells"]["cells"]:
            proj = ((c.get("precision") or {}).get("index") or {}).get("projection")
            if isinstance(proj, dict):
                out[(c["cell"], tuple(c["window"]), c["B"])] = proj
    return out


def judge(seg: dict, root: dict, *, ratio_max: float = RATIO_MAX, min_root_certified: int = MIN_ROOT_CERTIFIED) -> dict:
    """Per copy: the cell-windows compared, the median ratio, the largest per-cell excess and the status."""

    per: dict = {}
    for key, got in seg.items():
        if key not in root:
            continue
        want = root[key]
        copy = next(name for hi, name in COPIES if key[2] <= hi)
        e = per.setdefault(copy, {"cells": 0, "ratios": [], "excess": {"other": 0, "q": 0, "sel": 0}, "failures": []})
        e["cells"] += 1
        if want["certified"] >= min_root_certified:
            e["ratios"].append((got["certified"] + got["other"]) / (want["certified"] + want["other"]))
        d = {"other": got["other"] - want["other"], "q": got["q_codes_off_exact"] - want["q_codes_off_exact"],
             "sel": got["selections_off_exact"] - want["selections_off_exact"]}
        for k, v in d.items():
            e["excess"][k] = max(e["excess"][k], v)
        if d["other"] > OTHER_MAX or d["q"] > QCODES_MAX or d["sel"] > SELECTION_MAX:
            e["failures"].append(f"{key[0]} window {key[1]}: excess {d}")
    for e in per.values():
        e["median_ratio"] = statistics.median(e["ratios"]) if e["ratios"] else None
        e["status"] = "FAIL" if e["failures"] or (e["median_ratio"] or 0.0) > ratio_max else "PASS"
        del e["ratios"]
    return per


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("seg", nargs="+", type=Path, help="result files of the segmented plans")
    ap.add_argument("--root", nargs="+", type=Path, required=True, help="result files with --no-segmented")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    per = judge(load(a.seg), load(a.root))
    for copy, e in sorted(per.items()):
        print(f"RESULT {copy} {e['status']} cells {e['cells']} median ratio {e['median_ratio']} excess {e['excess']}"
              f"{' ' + e['failures'][0] if e['failures'] else ''}")
    if a.out:
        a.out.write_text(json.dumps(per, indent=1))
    ok = bool(per) and all(e["status"] == "PASS" for e in per.values())
    print(f"RESULT projection relative {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
