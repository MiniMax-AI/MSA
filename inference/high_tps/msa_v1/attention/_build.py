"""JIT build and cache of the Attention extensions, one per range of requests per call.

Each extension compiles the source tree csrc/attention/<tree> (the stage-kernel chain of every
request count of its range) into its own torch extension with its own module and cache names
(attention._extensions, shared with the mega Attention kernels).
"""

from inference.high_tps.msa_v1.attention._extensions import ExtensionFamily

FAMILY = ExtensionFamily("attention", "Attention", "non-mega")
EXTENSIONS = FAMILY.extensions
BY_TREE = FAMILY.by_tree
MAX_BATCH = FAMILY.max_batch
extension_for = FAMILY.extension_for
get_extension_module = FAMILY.get_extension_module
get_module = FAMILY.get_module
