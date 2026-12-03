"""Cross-build bit identity of the multi-request TP7 stack: compare the ``--hashes`` fields of two runs of
``tp7_batch_validation`` (the same stages, cells and arguments; build A and build B).

    python -m tests.inference.high_tps.msa_v2.tp7_batch_hash_compare DIR_A DIR_B [--out compare.json]

Each directory holds stage subdirectories with result.json. Every (stage, cell, window, rank, kind, request) whose
hash differs is listed; the outputs (the call's output rows, the K pool rows it wrote) and the internal records (the O
and reduce-scatter records) are counted apart. Exit status 0 when every output hash is equal and no cell-window is
missing on one side.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

INTERNAL = ("o_records_", "rs_records")


def load(d: Path) -> dict:
    out = {}
    for f in sorted(d.glob("*/result.json")):
        r = json.loads(f.read_text())
        cells = r.get("cells", {}).get("cells", []) if isinstance(r.get("cells"), dict) else []
        for c in cells:
            if "hashes" in c:
                out[(f.parent.name, c["cell"], tuple(c["window"]))] = c["hashes"]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("a", type=Path)
    ap.add_argument("b", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    a, b = load(args.a), load(args.b)
    keys = sorted(set(a) | set(b))
    diffs, missing, compared = [], [k for k in keys if k not in a or k not in b], 0
    for k in keys:
        if k in missing:
            continue
        for rank in sorted(set(a[k]) | set(b[k])):
            ha, hb = a[k].get(rank, {}), b[k].get(rank, {})
            for kind in sorted(set(ha) | set(hb)):
                la, lb = ha.get(kind), hb.get(kind)
                if la is None or lb is None or len(la) != len(lb):
                    diffs.append({"stage": k[0], "cell": k[1], "window": k[2], "rank": rank, "kind": kind,
                                  "request": "all", "internal": kind.startswith(INTERNAL)})
                    continue
                for req, (x, y) in enumerate(zip(la, lb)):
                    compared += 1
                    if x != y:
                        diffs.append({"stage": k[0], "cell": k[1], "window": k[2], "rank": rank, "kind": kind,
                                      "request": req, "internal": kind.startswith(INTERNAL)})
    outputs = [d for d in diffs if not d["internal"]]
    internal = [d for d in diffs if d["internal"]]
    summary = {"cells_a": len(a), "cells_b": len(b), "cells_missing": [list(map(str, k)) for k in missing],
               "hashes_compared": compared, "output_diffs": len(outputs), "internal_diffs": len(internal),
               "status": "BIT-IDENTICAL" if not outputs and not missing and compared else "DIFFERENT"}
    cells_off = sorted({(d["stage"], d["cell"], str(d["window"])) for d in outputs})
    print(f"{summary['status']}: {compared} hashes, {len(outputs)} output diffs in {len(cells_off)} cell-windows, "
          f"{len(internal)} internal-record diffs, {len(missing)} cell-windows missing on one side")
    for s, c, w in cells_off[:40]:
        kinds = sorted({d["kind"] for d in outputs if (d["stage"], d["cell"], str(d["window"])) == (s, c, w)})
        print(f"  {s} {c} {w}: {', '.join(kinds)}")
    if args.out:
        args.out.write_text(json.dumps({"summary": summary, "diffs": diffs}, indent=1))
    return 0 if summary["status"] == "BIT-IDENTICAL" else 1


if __name__ == "__main__":
    sys.exit(main())
