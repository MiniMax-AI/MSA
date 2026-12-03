"""MSA v2 SM100 Pro kernels."""

from importlib.metadata import version as _package_version

from packaging.version import Version as _Version

if _Version(_package_version("nvidia-cutlass-dsl")) < _Version("4.8.1"):
    raise RuntimeError("MSA v2 requires nvidia-cutlass-dsl[cu13]>=4.8.1")

from msa_v2 import attention, indexer, indexer_tree, kl

__all__ = ["attention", "indexer", "indexer_tree", "kl"]
