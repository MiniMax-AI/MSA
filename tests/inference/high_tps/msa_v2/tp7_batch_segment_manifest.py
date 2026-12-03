"""Manifest of the segment copies of the multi-request TP7 stack: the code each segment's extension builds.

Every file under a segment root (``csrc/<kernel>_b<min>_<max>/``) is pinned by the SHA-256 of its code tokens: the
C/C++ token stream after line splicing with the comments and the whitespace dropped, the end of every preprocessor
directive kept, and the text of every string literal outside an ``#include`` replaced by an empty literal (adjacent ones
merged). Editing a comment, the layout or a message string keeps a file's digest; any change of the code it compiles
to (a token, an include, a file added or removed) changes the manifest. ``test_tp7_batch_layout`` compares the tree
with ``tp7_batch_segment_manifest.json``.

    python -m tests.inference.high_tps.msa_v2.tp7_batch_segment_manifest --write

rewrites the JSON from the tree, for a reviewed change of a segment copy.

Also here, the completeness gate of the copies (``check`` / ``gate`` on the tree, ``verify_manifest`` on a manifest of
a source tree): every segment holds its own copy of every source ``KERNEL_SOURCES`` lists (a copy may differ
from its kernel root, never go missing) and the ``segment.h`` of its range (``segment_header``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7_batch import segments

MANIFEST = Path(__file__).resolve().parent / "tp7_batch_segment_manifest.json"

# ------------------------------------------------------------------------------------- the module's op roots on disk
# csrc/ holds one op root per responsibility (csrc/README.md): common/ (the host API, the headers shared by the host and
# every kernel root, the plan-time units), the kernel roots moe/, attn/, idx/ (built into the whole-range kernel
# extension) and a segment's copies <kernel>_<segment>/ (built into the segment's kernel extension).
CSRC = Path(segments.__file__).resolve().parent / "csrc"
COMMON = "common"
INCLUDE = Path("include") / "sm103"
# Per layer kernel (its op root under csrc/): the translation unit (src) and the private headers (include/sm103) every
# segment holds its own copy of ("*": every file of the kernel root's include/sm103).
KERNEL_SOURCES: dict[str, dict] = {
    "moe": {"src": ("moeb_entry.cu",), "include": ("*",)},
    "idx": {"src": ("indexer_batch_entry.cu",), "include": ("*",)},
    "attn": {"src": ("ia_tp7m_kernel.cu",), "include": ("*",)},
}
# Headers that only some segment copies hold (no counterpart in the kernel root): the MoE copies' dense-FFN kernel,
# which the whole-range root does not have (its dense-FFN layers run the expert-major kernel), and parts the copies
# split out of their versions of root headers.
COPY_ONLY_HEADERS: dict[str, tuple[str, ...]] = {
    "attn_b2_4": ("ia_tp7m_item_wide.cuh", "ia_tp7m_norm_pre.cuh"),
    "attn_b17_32": ("ia_tp7m_planpre.h",),
    "idx_b17_32": ("indexer_batch_fused.cuh",),
    "idx_b33_64": ("indexer_batch_packet.cuh", "indexer_topk_cta.cuh"),
    **{f"moe_{name}": ("moe_dense_body.cuh", "moe_dense_prims.cuh")
       for name in ("b2_4", "b5_8", "b9_16", "b17_32", "b33_64")},
}


def root(s: segments.Segment, kernel: str) -> str:
    """The op root (under csrc/) of segment ``s``'s copy of ``kernel``."""

    return f"{kernel}_{s.name}"


def kernel_headers(kernel: str) -> tuple[str, ...]:
    """The private headers of ``kernel`` its segments copy (KERNEL_SOURCES, "*" expanded over the kernel root)."""

    listed = KERNEL_SOURCES[kernel]["include"]
    if listed == ("*",):
        return tuple(sorted(p.name for p in (CSRC / kernel / INCLUDE).iterdir()
                            if p.is_file() and p.name != "segment.h"))
    return listed


def segment_roots(s: segments.Segment) -> tuple[str, ...]:
    """The op roots of segment ``s``'s extension, in include order (its kernel copies, then common)."""

    return (*(root(s, k) for k in KERNEL_SOURCES), COMMON)


def segment_translation_units(s: segments.Segment) -> tuple[str, ...]:
    """The kernel translation units of segment ``s``'s extension (paths under csrc/)."""

    return tuple(f"{root(s, k)}/src/{f}" for k, v in KERNEL_SOURCES.items() for f in v["src"])

_PUNCT = sorted("""%:%: ... <<= >>= ->* <=> :: -> ++ -- << >> <= >= == != && || += -= *= /= %= &= |= ^= ## .* <: :> <%
%> %: { } [ ] ( ) ; : ? . + - * / % ^ & | ~ ! = < > , #""".split(), key=len, reverse=True)
_IDENT = re.compile(r"[A-Za-z_$][A-Za-z0-9_$]*")
_NUMBER = re.compile(r"\.?[0-9](?:[eEpP][+-]|'[0-9A-Za-z_]|[0-9A-Za-z_.])*")
_LITERAL = re.compile(r"(u8|u|U|L)?(R)?([\"'])")
_EOL = "<eol>"  # the end of a preprocessor directive
_EMPTY_STRING = '""'


def code_tokens(text: str) -> list[str]:
    """The code tokens of a C/C++/CUDA source (see the module docstring)."""

    s = re.sub(r"\\\r?\n", "", text)
    out: list[str] = []
    i, n = 0, len(s)
    line_start, directive = True, None  # directive: the directive's tokens while inside one
    while i < n:
        c = s[i]
        if c == "\n":
            if directive is not None:
                out.append(_EOL)
                directive = None
            line_start = True
            i += 1
            continue
        if c in " \t\r\f\v":
            i += 1
            continue
        if s.startswith("//", i):
            j = s.find("\n", i)
            i = n if j < 0 else j
            continue
        if s.startswith("/*", i):
            j = s.find("*/", i + 2)
            if j < 0:
                raise ValueError("unterminated comment")
            i = j + 2
            continue
        m = _LITERAL.match(s, i)  # at a token start: a literal, with its encoding prefix
        if m:
            quote, j = m.group(3), m.end()
            if m.group(2):  # raw string R"delim( .. )delim"
                open_paren = s.index("(", j)
                closing = ")" + s[j:open_paren] + '"'
                j = s.index(closing, open_paren) + len(closing)
            else:
                while s[j] != quote:
                    if s[j] == "\n":
                        raise ValueError("newline in a literal")
                    j += 2 if s[j] == "\\" else 1
                j += 1
            literal = s[i:j]
            if quote == '"' and not (directive and directive[0] == "include"):
                literal = _EMPTY_STRING
                if out and out[-1] == _EMPTY_STRING:  # adjacent string literals concatenate
                    literal = None
            if literal is not None:
                out.append(literal)
                if directive is not None:
                    directive.append(literal)
            i, line_start = j, False
            continue
        m = _NUMBER.match(s, i) or _IDENT.match(s, i)
        if m:
            tok, i = m.group(), m.end()
        else:
            tok = next((p for p in _PUNCT if s.startswith(p, i)), c)
            i += len(tok)
            if tok in ("#", "%:") and line_start:
                directive = []
                out.append(tok)
                line_start = False
                continue
        out.append(tok)
        if directive is not None:
            directive.append(tok)
        line_start = False
    if directive is not None:
        out.append(_EOL)
    return out


def code_digest(text: str) -> str:
    return hashlib.sha256("\n".join(code_tokens(text)).encode()).hexdigest()


def segment_files() -> list[Path]:
    """Every file under the segment roots, sorted."""

    roots = sorted({CSRC / root(s, k) for s in segments.SEGMENTS for k in KERNEL_SOURCES})
    return sorted(p for root in roots for p in root.rglob("*") if p.is_file())


def tree_manifest() -> dict[str, str]:
    """Path under csrc/ -> code digest of every segment copy in the tree."""

    return {p.relative_to(CSRC).as_posix(): code_digest(p.read_text()) for p in segment_files()}


# ------------------------------------------------------------------------------------------ completeness of the copies
def segment_header(s: segments.Segment) -> str:
    """The segment.h of segment ``s``'s roots."""

    return (
        "#pragma once\n"
        "// The request-count range of this op root's kernel instances (segments.h):\n"
        f"// segment {s.index}, B = {s.b_min} .. {s.b_max}.\n"
        '#include "segments.h"\n\n'
        "namespace m3batch {\nnamespace seg {\n"
        f"constexpr int kThisSegment = {s.index};\n"
        "using ThisRange = SegmentRange<kThisSegment>;\n"
        "} // namespace seg\n} // namespace m3batch\n"
    )


def segment_copies(s: segments.Segment) -> list[tuple[Path, Path]]:
    """(kernel root source, segment copy) of every listed source of segment ``s``."""

    out = []
    for kernel, files in KERNEL_SOURCES.items():
        copy, master = CSRC / root(s, kernel), CSRC / kernel
        out += [(master / "src" / f, copy / "src" / f) for f in files["src"]]
        out += [(master / INCLUDE / f, copy / INCLUDE / f) for f in kernel_headers(kernel)]
    return out


def check(segs=segments.SEGMENTS) -> dict[str, list[str]]:
    """Per segment: its copies that are missing or differ from the kernel roots, and a wrong segment.h (paths under
    csrc/, a missing copy suffixed " (missing)")."""

    out = {}
    for s in segs:
        heads = [CSRC / root(s, k) / INCLUDE / "segment.h" for k in KERNEL_SOURCES]
        diff = [h.relative_to(CSRC).as_posix() for h in heads
                if not h.exists() or h.read_text() != segment_header(s)]
        for src, dst in segment_copies(s):
            if not dst.exists():
                diff.append(f"{dst.relative_to(CSRC).as_posix()} (missing)")
            elif src.read_bytes() != dst.read_bytes():
                diff.append(dst.relative_to(CSRC).as_posix())
        out[s.name] = diff
    return out


def gate(differences: dict[str, list[str]]) -> list[str]:
    """The differences that fail: a missing copy or a wrong segment.h (a copy may differ from its kernel root)."""

    return [f for files in differences.values() for f in files if f.endswith((" (missing)", "segment.h"))]


def verify_manifest(manifest: dict[str, str], prefix: str) -> list[str]:
    """The gate on a source tree's manifest (path -> digest; ``prefix``: the module's csrc/ path in the tree)."""

    bad = []
    inc = INCLUDE.as_posix()
    for s in segments.SEGMENTS:
        for kernel, spec in KERNEL_SOURCES.items():
            copy = f"{prefix}/{root(s, kernel)}"
            if f"{copy}/{inc}/segment.h" not in manifest:
                bad.append(f"{copy}/{inc}/segment.h (missing)")
            master = sorted(k for k in manifest if k.startswith(f"{prefix}/{kernel}/"))
            listed = set(spec["src"]) | ({p.rsplit("/", 1)[1] for p in master if f"/{inc}/" in p}
                                         if spec["include"] == ("*",) else set(spec["include"]))
            for src in master:
                sub = src[len(f"{prefix}/{kernel}/"):]
                copied = sub.rsplit("/", 1)[1] in listed and not sub.endswith("segment.h")
                if copied and f"{copy}/{sub}" not in manifest:
                    bad.append(f"{copy}/{sub} (missing)")
    return bad


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--write", action="store_true", help="rewrite the manifest from the tree")
    a = ap.parse_args()
    tree = tree_manifest()
    if a.write:
        MANIFEST.write_text(json.dumps(tree, indent=1, sort_keys=True) + "\n")
        print(f"wrote {len(tree)} entries to {MANIFEST.name}")
        return 0
    pinned = json.loads(MANIFEST.read_text())
    differ = sorted(k for k in tree.keys() | pinned.keys() if tree.get(k) != pinned.get(k))
    for k in differ:
        print(f"{k}: {'missing' if k not in tree else 'not pinned' if k not in pinned else 'code differs'}")
    print(f"RESULT segment copies {'match' if not differ else 'differ from'} the manifest ({len(tree)} files)")
    return 1 if differ else 0


if __name__ == "__main__":
    raise SystemExit(main())
