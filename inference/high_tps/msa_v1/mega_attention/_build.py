"""JIT build and cache of the mega Attention extensions, one per range of requests per call.

Each extension compiles the source tree csrc/mega_attention/<tree> (one kernel instance per request
count of its range, RANGES) into its own torch extension with its own module and cache names
(attention._extensions, shared with the non-mega Attention kernels).

The long variant (LONG_FAMILY) builds the trees whose default build has the context-parallel indexer
mode in some instances or in none: b9_12 (the default build compiles it into the instance for 9
requests) once more with MEGA_ATTENTION_CP4=1, which compiles it into every instance; b17_32 (no mode
in the default build) from the separate source directory b17_32_long, whose every instance has the
mode (its threshold is the define MEGA_ATTENTION_CP4_MIN_PAGES, set here). Its other trees are the
default modules (their mode is a runtime decision of every instance already). A host that keeps a
graph per variant routes a call to the long modules by mega_attention.long_rule.
"""

from inference.high_tps.msa_v1.attention._extensions import ExtensionFamily

# The request-count ranges of the mega extensions (tree, requests per call), of the default and the long build.
RANGES = (
    ("b1_2", range(1, 3)),
    ("b3_8", range(3, 9)),
    ("b9_12", range(9, 13)),
    ("b13_16", range(13, 17)),
    ("b17_32", range(17, 33)),
)
FAMILY = ExtensionFamily("mega_attention", "mega Attention", "mega", ranges=RANGES)
LONG_FAMILY = ExtensionFamily(
    "mega_attention", "mega Attention (long)", "mega", ranges=RANGES, variant="long",
    defines=("-DMEGA_ATTENTION_CP4=1",),
    distinct_trees={
        "b9_12": None,
        # The 17-32 long build's context-parallel threshold (history pages per request; its config.cuh reads the define).
        "b17_32": ("b17_32_long", ("-DMEGA_ATTENTION_CP4_MIN_PAGES=2048",)),
    },
)
# The extension family of every mega backend variant (attention.interface.MEGA_VARIANTS).
FAMILIES = {None: FAMILY, "long": LONG_FAMILY}
EXTENSIONS = FAMILY.extensions
BY_TREE = FAMILY.by_tree
extension_for = FAMILY.extension_for
get_extension_module = FAMILY.get_extension_module
get_module = FAMILY.get_module


def family_for(variant):
    """The extension family of a mega backend variant: None (the default build) or "long"."""
    if variant not in FAMILIES:
        raise ValueError(f"unknown mega Attention variant: {variant!r} (one of {tuple(FAMILIES)})")
    return FAMILIES[variant]
