"""Changes to either eight-rank attention backend leave the other's cache intact."""

import shutil

import pytest

from inference.high_tps.msa_v2 import _build


@pytest.mark.parametrize("changed,unchanged", [("tp8", "dcp8"), ("dcp8", "tp8")])
def test_attention_source_cache_isolation(tmp_path, monkeypatch, changed, unchanged):
    modules = [f"ia_moe_q8_{suffix}" for suffix in ("tp8", "dcp8")]
    for module in modules:
        source = _build._ROOT / _build._module_spec(module).csrc / "csrc"
        shutil.copytree(source, tmp_path / _build._module_spec(module).csrc / "csrc")
    monkeypatch.setattr(_build, "_ROOT", tmp_path)
    monkeypatch.setattr(_build, "_cuda_home", lambda: tmp_path / "cuda")
    monkeypatch.setattr(_build, "_cuda_version", lambda: (13, 4))
    before = {module: _build._source_digest(module) for module in modules}
    path = tmp_path / _build._module_spec(f"ia_moe_q8_{changed}").csrc / "csrc/include/sm103/ia_attn_ops.cuh"
    path.write_text(path.read_text() + "\n// Independent source revision.\n")
    assert _build._source_digest(f"ia_moe_q8_{changed}") != before[f"ia_moe_q8_{changed}"]
    assert _build._source_digest(f"ia_moe_q8_{unchanged}") == before[f"ia_moe_q8_{unchanged}"]


@pytest.mark.parametrize("module", ["ia_moe_q8_stack", "ia_moe_q8_dcp8", "ia_moe_q8_tp8"])
@pytest.mark.parametrize("version", [(13, 3), (13, 4)])
def test_toolkit_floor_before_distributed_build(monkeypatch, tmp_path, module, version):
    monkeypatch.setattr(_build, "cuda_version", lambda: version)
    monkeypatch.setattr(_build, "cuda_home", lambda: tmp_path)
    monkeypatch.setattr(_build, "target_arch", lambda device: "103a")
    monkeypatch.setattr(_build, "_loaded_extensions", {})
    monkeypatch.setattr(_build, "_build_and_load_rank_ordered", lambda name, arch: (name, arch))
    if version == (13, 3):
        with pytest.raises(RuntimeError, match=r"requires CUDA Toolkit 13\.4"):
            _build.load_extension(module, 0)
    else:
        assert _build.load_extension(module, 0) == (module, "103a")
