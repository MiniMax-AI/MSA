"""Additional training package import contract."""
from pathlib import Path
import msa_v2


def test_training_source_root_preserves_public_package_name():
    root = Path(__file__).resolve().parents[3]
    assert msa_v2.__name__ == "msa_v2"
    assert Path(msa_v2.__file__).parent == root / "training" / "msa_v2"
