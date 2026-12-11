"""JIT cache location and locking shared by the extension builders."""

import fcntl
import hashlib
import os
from contextlib import contextmanager
from pathlib import Path

from inference.msa_v1._build_utils import require_cuda_version


_CACHE_ABI = (
    "msa_v1_m3_decode_megakernel_q8kv4_sparse16_valid_pages_split8_direct_grid_compact_params_"
    "attention_projection_mxfp8_output_projection_tp4_rmsnorm_"
    "post_attention_norm_mxfp8_shared_fc12_mxfp8_routed_schedule_nvfp4_"
    "routed_fc1_nvfp4_dynamic_task_scheduler"
)


def _compute_cache_base() -> Path:
    explicit = os.environ.get("CACHE_DIR")
    if explicit:
        base = Path(explicit).expanduser().resolve()
    else:
        base = Path(os.path.expanduser("~/.cache/minimax_msa"))

    return base / _CACHE_ABI


CACHE_BASE = _compute_cache_base()


def load_cuda_extension(**kwargs):
    """Check the toolkit selected by PyTorch before building the extension."""
    from torch.utils import cpp_extension

    if not cpp_extension.CUDA_HOME:
        raise RuntimeError("M3.1 High-TPS requires a CUDA toolkit. Set CUDA_HOME.")
    require_cuda_version(component="M3.1 High-TPS", toolkit_root=Path(cpp_extension.CUDA_HOME))
    return cpp_extension.load(**kwargs)


@contextmanager
def _cache_file_lock(name: str):
    """Serialize cache updates across local processes."""
    CACHE_BASE.mkdir(parents=True, exist_ok=True)
    lock_key = hashlib.sha256(name.encode()).hexdigest()
    lock_path = CACHE_BASE / f".{lock_key}.lock"
    with open(lock_path, "a+b") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _shared_object_is_usable(path: Path) -> bool:
    """Reject missing or obviously truncated ELF shared objects."""
    try:
        if path.stat().st_size < 4096:
            return False
        with open(path, "rb") as source:
            return source.read(4) == b"\x7fELF"
    except OSError:
        return False


def _cached_variant_is_current(so_path: Path, fingerprint: str) -> bool:
    if not _shared_object_is_usable(so_path):
        return False
    try:
        return (
            so_path.parent / ".build_fingerprint"
        ).read_text().strip() == fingerprint
    except OSError:
        return False
