"""Public exports, decode-variant and codegen-cache gates for TP1 decode."""

from __future__ import annotations

import importlib
import inspect
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from inference.msa_v2.common.device_limits import DeviceLimits
from tests.inference.msa_v2.device_limits_fixtures import (
    FEWER_OCTS_LIMITS,
    FEWER_QUADS_LIMITS,
    MEASURED_LIMITS,
    PART_64_LIMITS,
    SYNTHETIC_LIMITS,
    UNQUERIED_B300_LIMITS,
    UNQUERIED_PART_LIMITS,
)
from tests.inference.msa_v2.attention.q8kv8.gqa128.decode_utils import (
    assert_topk_contract,
    expected_variant,
    make_tp1_inputs,
    make_tp1_layer,
    tp1_decode_reference,
)


def test_public_exports() -> None:
    from inference.msa_v2 import attention
    from inference.msa_v2.attention import interface

    assert attention.__all__ == [
        "BatchAttentionWithPagedKVCacheWrapper",
        "BatchPrefillWithRaggedKVCacheWrapper",
        "TOPK_MODES",
        "prepare_ragged_metadata",
        "sparse_attn_fp8_prefill_func",
    ]
    assert callable(attention.sparse_attn_fp8_prefill_func)
    assert interface.__all__ == attention.__all__
    assert not any(name.startswith("SparseAttention") for name in interface.__all__)


@pytest.mark.parametrize("batch_size", (1, 2, 3))
@pytest.mark.parametrize("q_len_per_req", (8, 16))
def test_fixture_uses_unique_unordered_history_and_local_last(
    batch_size: int,
    q_len_per_req: int,
) -> None:
    inputs = make_tp1_inputs(
        q_len_per_req,
        device=torch.device("cpu"),
        batch_size=batch_size,
    )
    assert_topk_contract(inputs)
    lengths = set(inputs.topk_length.flatten().tolist())
    assert {0, 1, 127, 128}.issubset(lengths)

    # Later layers of the same step keep the contract with different TopK.
    for layer in (1, 2, 3):
        derived = make_tp1_layer(inputs, layer, extra_pages=layer)
        assert_topk_contract(derived)
        assert not torch.equal(derived.topk_indices, inputs.topk_indices)
        assert sorted(derived.topk_length.flatten().tolist()) == sorted(
            inputs.topk_length.flatten().tolist()
        )
        assert derived.paged_kv.shape[0] == inputs.paged_kv.shape[0] + layer
        assert derived.page_table is inputs.page_table


def test_fixture_uses_real_page_permutation_and_shared_pages() -> None:
    inputs = make_tp1_inputs(8, device=torch.device("cpu"), batch_size=3)
    identity = torch.arange(inputs.page_table.shape[1], dtype=torch.int32)
    assert not torch.equal(inputs.page_table[0], identity)
    assert torch.equal(inputs.page_table[0, :4], inputs.page_table[1, :4])
    assert torch.equal(inputs.page_table[1, :4], inputs.page_table[2, :4])


def test_reference_disables_tf32_during_oracle_and_restores_backend_flags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inputs = make_tp1_inputs(
        8,
        device=torch.device("cpu"),
        batch_size=1,
        compact=True,
    )
    real_einsum = torch.einsum
    observed_tf32_flags = []

    def checking_einsum(*args, **kwargs):
        observed_tf32_flags.append(
            (
                torch.backends.cuda.matmul.allow_tf32,
                torch.backends.cudnn.allow_tf32,
            )
        )
        return real_einsum(*args, **kwargs)

    monkeypatch.setattr(torch, "einsum", checking_einsum)
    previous_cuda_tf32 = torch.backends.cuda.matmul.allow_tf32
    previous_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        expected = tp1_decode_reference(inputs)
        assert torch.isfinite(expected).all()
        assert observed_tf32_flags
        assert set(observed_tf32_flags) == {(False, False)}
        assert torch.backends.cuda.matmul.allow_tf32 is True
        assert torch.backends.cudnn.allow_tf32 is True
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous_cuda_tf32
        torch.backends.cudnn.allow_tf32 = previous_cudnn_tf32


def test_backend_has_only_the_clean_kernel_export() -> None:
    backend = importlib.import_module("inference.msa_v2.attention.q8kv8.gqa128.decode")
    assert backend.__all__ == ["SparseAttentionDecodeTp1Q8Kv8Sm100"]
    assert inspect.isclass(backend.SparseAttentionDecodeTp1Q8Kv8Sm100)
    for standalone_entry_point in ("compile", "run", "verify"):
        assert not hasattr(backend, standalone_entry_point)


def test_interface_uses_the_tp1_backend() -> None:
    from inference.msa_v2.attention.q8kv8.gqa128 import interface

    backend = importlib.import_module("inference.msa_v2.attention.q8kv8.gqa128.decode")
    assert interface._SparseAttentionDecodeTp1Q8Kv8Sm100 is (
        backend.SparseAttentionDecodeTp1Q8Kv8Sm100
    )


def test_importing_attention_never_calls_cute_compile() -> None:
    repo_root = Path(__file__).resolve().parents[6]
    script = """
import importlib
import cutlass.cute as cute

calls = []

def record_compile(*args, **kwargs):
    calls.append((args, kwargs))
    raise AssertionError("cute.compile was called while importing attention")

cute.compile = record_compile
importlib.import_module("inference.msa_v2.attention")
assert not calls
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        (str(repo_root), str(repo_root / "training"), env.get("PYTHONPATH", ""))
    )
    subprocess.run(
        [sys.executable, "-c", script],
        cwd=repo_root,
        env=env,
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )


@pytest.mark.parametrize(
    ("batch_size", "q_len_per_req", "part", "expected"),
    (
        (1, 8, "b300", 52),
        (1, 16, "b300", 20),
        (2, 8, "b300", 20),
        (2, 16, "b300", 18),
        (3, 8, "b300", 18),
        (3, 16, "b300", 2),
        (4, 8, "b300", 18),
        (5, 8, "b300", 2),
        (9, 8, "b300", 2),
        (10, 8, "b300", 1),
        (18, 8, "b300", 1),
        (19, 8, "b300", 1024 + 148),
        (19, 8, "gb300", 1),
        (20, 8, "gb300", 1024 + 152),
        (33, 16, "gb300", 1024 + 152),
        (64, 8, "b300", 1024 + 148),
        (64, 16, "gb300", 1024 + 152),
        (65, 16, "gb300", 2048 + 152),
        (128, 8, "b300", 1024 + 148),
        (128, 16, "b300", 2048 + 148),
    ),
)
def test_variant_is_shape_general_and_matches_the_frozen_schedule(
    batch_size: int,
    q_len_per_req: int,
    part: str,
    expected: int,
) -> None:
    from inference.msa_v2.attention.q8kv8.gqa128 import interface

    limits = MEASURED_LIMITS[part]
    assert expected_variant(batch_size, q_len_per_req, limits) == expected
    variant = interface._select_tp1_decode_variant(
        batch_size * q_len_per_req, limits
    )
    assert isinstance(variant, interface._Tp1DecodeVariant)
    assert variant.value == expected


# Variant keys of the split tiers: (8, 4), (4, 4), (4, 2) and (2, 2) head-group
# variants, split 2 and one unsplit CTA per row.
_SPLIT8_GROUPS4, _SPLIT4_GROUPS4, _SPLIT4_GROUPS2 = 56, 52, 20
_SPLIT2_GROUPS2, _SPLIT2, _UNSPLIT = 18, 2, 1
# (variant, first row, last row) of plans of 1..160 query rows.
_B300_TIERS = [
    (_SPLIT8_GROUPS4, 1, 3),
    (_SPLIT4_GROUPS4, 4, 8),
    (_SPLIT4_GROUPS2, 9, 16),
    (_SPLIT2_GROUPS2, 17, 32),
    (_SPLIT2, 33, 74),
    (_UNSPLIT, 75, 148),
    (1024 + 148, 149, 160),
]
_GB300_TIERS = [
    (_SPLIT8_GROUPS4, 1, 3),
    (_SPLIT4_GROUPS4, 4, 8),
    (_SPLIT4_GROUPS2, 9, 18),
    (_SPLIT2_GROUPS2, 19, 32),
    (_SPLIT2, 33, 74),
    (_UNSPLIT, 75, 152),
    (1024 + 152, 153, 160),
]


def _split_tiers(limits: DeviceLimits, rows=range(1, 161)) -> list:
    """[(variant, first row, last row)] of the policy over ``rows``."""

    from inference.msa_v2.attention.q8kv8.gqa128.decode_policy import (
        select_tp1_decode_variant,
    )

    spans: list = []
    for total_rows in rows:
        variant = select_tp1_decode_variant(total_rows, limits)
        if spans and spans[-1][0] == variant:
            spans[-1][2] = total_rows
        else:
            spans.append([variant, total_rows, total_rows])
    return [tuple(span) for span in spans]


@pytest.mark.parametrize(
    ("part", "expected"), (("b300", _B300_TIERS), ("gb300", _GB300_TIERS))
)
def test_split_tiers_of_the_measured_parts(part: str, expected: list) -> None:
    """The (4, 2) tier serves the rows whose two 4-CTA clusters the part holds
    (16 and 18) and one unsplit CTA per row the rows up to its SM count; the
    capped tiers end at 8, 32 and 74 rows on both."""

    assert _split_tiers(MEASURED_LIMITS[part]) == expected


@pytest.mark.parametrize(
    ("limits", "expected"),
    (
        # A measured part plans the same with table entries as with readings.
        (UNQUERIED_B300_LIMITS, _B300_TIERS),
        # Fewer clusters of one size end its tiers earlier; no plan waits for
        # a second wave.
        (
            FEWER_QUADS_LIMITS,
            [
                (_SPLIT8_GROUPS4, 1, 3),
                (_SPLIT4_GROUPS4, 4, 7),
                (_SPLIT4_GROUPS2, 8, 15),
                (_SPLIT2_GROUPS2, 16, 32),
            ]
            + _B300_TIERS[4:],
        ),
        (
            FEWER_OCTS_LIMITS,
            [(_SPLIT8_GROUPS4, 1, 1), (_SPLIT4_GROUPS4, 2, 8)] + _B300_TIERS[2:],
        ),
        (
            PART_64_LIMITS,
            [
                (_SPLIT8_GROUPS4, 1, 2),
                (_SPLIT4_GROUPS4, 3, 4),
                (_SPLIT4_GROUPS2, 5, 8),
                (_SPLIT2_GROUPS2, 9, 16),
                (_SPLIT2, 17, 32),
                (_UNSPLIT, 33, 64),
                (1024 + 64, 65, 160),
            ],
        ),
        # A part without any cluster count runs no split variant.
        (UNQUERIED_PART_LIMITS, [(_UNSPLIT, 1, 140), (1024 + 140, 141, 160)]),
    ),
    ids=("unqueried_b300", "fewer_quads", "fewer_octs", "part_64", "unqueried_part"),
)
def test_split_tiers_follow_the_cluster_counts(
    limits: DeviceLimits, expected: list
) -> None:
    assert _split_tiers(limits) == expected


@pytest.mark.parametrize("part", tuple(MEASURED_LIMITS) + tuple(SYNTHETIC_LIMITS))
def test_a_split_tier_ends_at_the_rows_its_clusters_hold(part: str) -> None:
    from inference.msa_v2.attention.q8kv8.gqa128.decode_policy import (
        TP1_DECODE_MAX_ROWS,
        select_tp1_decode_variant,
        tp1_decode_variant,
        tp1_decode_variant_shape,
    )

    limits = {**MEASURED_LIMITS, **SYNTHETIC_LIMITS}[part]
    for total_rows in range(1, TP1_DECODE_MAX_ROWS + 1):
        variant = select_tp1_decode_variant(total_rows, limits)
        kv_splits, head_groups = tp1_decode_variant_shape(variant)
        if kv_splits > 1:
            assert total_rows * head_groups <= limits.clusters[kv_splits], total_rows
        elif variant == _UNSPLIT:
            assert total_rows <= limits.sm_count, total_rows
    # (8, 4) and (4, 2) have no row cap: they end exactly at the rows held.
    for kv_splits, head_groups in ((8, 4), (4, 2)):
        held = limits.one_wave_rows(kv_splits, head_groups)
        variant = tp1_decode_variant(kv_splits, head_groups)
        if held:
            assert select_tp1_decode_variant(held, limits) == variant
        assert select_tp1_decode_variant(held + 1, limits) != variant


@pytest.mark.parametrize("capability", ((10, 0), (10, 3)))
@pytest.mark.parametrize("dsl_version", ("4.8.1", "4.8.1+local"))
def test_codegen_cache_owns_one_static_artifact_per_decode_variant(
    monkeypatch: pytest.MonkeyPatch,
    capability: tuple[int, int],
    dsl_version: str,
) -> None:
    """One artifact per attention decode variant and arch; TopK translation adds none."""

    from inference.msa_v2.attention.q8kv8.gqa128 import interface

    compiled_by_key: dict[tuple, object] = {}
    calls: list[tuple] = []

    def fake_compile_or_load(key, compile_fn, log_prefix):
        del compile_fn, log_prefix
        calls.append(key)
        return compiled_by_key.setdefault(key, object())

    monkeypatch.setattr(interface.cutlass, "__version__", dsl_version)
    monkeypatch.setattr(
        interface.torch.cuda,
        "get_device_capability",
        lambda _device: capability,
    )
    monkeypatch.setattr(interface, "compile_or_load", fake_compile_or_load)
    interface._TP1_DECODE_COMPILE_CACHE.clear()
    # One artifact per variant and page-pool layout (back-to-back pages or
    # any page stride).
    artifacts = tuple(
        (variant, contiguous)
        for contiguous in (True, False)
        for variant in interface._Tp1DecodeVariant
    )
    try:
        first = {
            artifact: interface._compile_tp1_decode(torch.device("cuda:0"), *artifact)
            for artifact in artifacts
        }
        second = {
            artifact: interface._compile_tp1_decode(torch.device("cuda:0"), *artifact)
            for artifact in reversed(artifacts)
        }
    finally:
        interface._TP1_DECODE_COMPILE_CACHE.clear()

    from inference.msa_v2.attention.q8kv8.gqa128.decode_policy import TP1_DECODE_VARIANTS

    variants = tuple(interface._Tp1DecodeVariant)
    assert {variant.value for variant in variants} == set(TP1_DECODE_VARIANTS)
    assert {
        1, 2, 18, 20, 52, 1024 + 148, 1024 + 152, 2048 + 148, 2048 + 152
    } <= set(TP1_DECODE_VARIANTS)
    # Names spell out (KV split ranks, head groups): code 56 is eight split
    # ranks in each of four head groups.
    assert interface._Tp1DecodeVariant(56).name == "SPLIT8_GROUPS4"
    assert len(calls) == len(artifacts)
    assert len(set(calls)) == len(artifacts)
    assert all(first[artifact] is second[artifact] for artifact in artifacts)
    # Keys hold only the architecture, variant, layout and static constants:
    # batch, query length, page-table width, KV capacity and the page stride
    # stay runtime.
    assert all(
        key[:3]
        == (
            f"inference_msa_v2_decode_q8kv8_tp1_sm100_{variant.name.lower()}"
            + ("" if contiguous else "_strided"),
            capability,
            variant.value,
        )
        and key[-1] is contiguous
        for key, (variant, contiguous) in zip(calls, artifacts)
    )
    assert tuple(inspect.signature(interface._compile_tp1_decode).parameters) == (
        "device",
        "variant",
        "contiguous_pages",
        "single_query",
        "emit_mxfp8",
        "mxfp8_scale_layout",
    )
    for param_name in ("single_query", "emit_mxfp8"):
        parameter = inspect.signature(interface._compile_tp1_decode).parameters[param_name]
        assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
        assert parameter.default is False
    layout_param = inspect.signature(interface._compile_tp1_decode).parameters["mxfp8_scale_layout"]
    assert layout_param.kind is inspect.Parameter.KEYWORD_ONLY
    assert layout_param.default == "col_major"


def test_emit_mxfp8_compile_artifact_is_separate_reused_and_gated(monkeypatch):
    from inference.msa_v2.attention.q8kv8.gqa128 import interface

    calls = []

    def compile_once(key, compile_fn, log_prefix):
        del compile_fn, log_prefix
        calls.append(key)
        return object()

    monkeypatch.setattr(interface, "_normalize_cuda_device", lambda device: device)
    monkeypatch.setattr(interface.cutlass, "__version__", "4.8.1")
    monkeypatch.setattr(interface.torch.cuda, "get_device_capability", lambda device: (10, 3))
    monkeypatch.setattr(interface, "compile_or_load", compile_once)
    interface._TP1_DECODE_COMPILE_CACHE.clear()
    try:
        device = torch.device("cuda:0")
        for variant in (1, 1024 + 148):
            bf16 = interface._compile_tp1_decode(device, variant)
            mxfp8 = interface._compile_tp1_decode(device, variant, emit_mxfp8=True)
            mxfp8_swiz = interface._compile_tp1_decode(
                device, variant, emit_mxfp8=True, mxfp8_scale_layout="swizzled_128x4"
            )
            assert mxfp8 is not bf16
            assert mxfp8_swiz is not mxfp8 and mxfp8_swiz is not bf16
            assert interface._compile_tp1_decode(device, variant, emit_mxfp8=True) is mxfp8
            assert (
                interface._compile_tp1_decode(
                    device, variant, emit_mxfp8=True, mxfp8_scale_layout="swizzled_128x4"
                )
                is mxfp8_swiz
            )
        for split_variant in (2, 18, 20, 52, 56):
            with pytest.raises(ValueError, match="unsplit"):
                interface._compile_tp1_decode(device, split_variant, emit_mxfp8=True)
        with pytest.raises(ValueError, match="unsplit"):
            interface._compile_tp1_decode(device, 56, single_query=True, emit_mxfp8=True)
        with pytest.raises(ValueError, match="mxfp8_scale_layout"):
            interface._compile_tp1_decode(
                device, 1, emit_mxfp8=True, mxfp8_scale_layout="invalid"
            )
        assert len(calls) == 6
        assert len(set(calls)) == 6
        assert calls[1][0] == calls[0][0] + "_mxfp8" and calls[1][-1] == "emit_mxfp8"
        assert (
            calls[2][0] == calls[0][0] + "_mxfp8_swizzled_128x4"
            and calls[2][-2:] == ("emit_mxfp8", "swizzled_128x4")
        )
        assert calls[4][0] == calls[3][0] + "_mxfp8" and calls[4][-1] == "emit_mxfp8"
        assert (
            calls[5][0] == calls[3][0] + "_mxfp8_swizzled_128x4"
            and calls[5][-2:] == ("emit_mxfp8", "swizzled_128x4")
        )
    finally:
        interface._TP1_DECODE_COMPILE_CACHE.clear()


def test_single_query_compile_artifact_is_separate_and_reused(monkeypatch):
    from inference.msa_v2.attention.q8kv8.gqa128 import interface

    calls = []

    def compile_once(key, compile_fn, log_prefix):
        del compile_fn, log_prefix
        calls.append(key)
        return object()

    monkeypatch.setattr(interface, "_normalize_cuda_device", lambda device: device)
    monkeypatch.setattr(interface.cutlass, "__version__", "4.8.1")
    monkeypatch.setattr(interface.torch.cuda, "get_device_capability", lambda device: (10, 3))
    monkeypatch.setattr(interface, "compile_or_load", compile_once)
    interface._TP1_DECODE_COMPILE_CACHE.clear()
    try:
        device = torch.device("cuda:0")
        legacy = interface._compile_tp1_decode(device, 56)
        specialized = interface._compile_tp1_decode(device, 56, single_query=True)
        assert specialized is not legacy
        assert interface._compile_tp1_decode(device, 56) is legacy
        assert interface._compile_tp1_decode(device, 56, single_query=True) is specialized
        assert len(calls) == 2
        assert calls[1] == calls[0] + ("single_query",)
    finally:
        interface._TP1_DECODE_COMPILE_CACHE.clear()


@pytest.mark.parametrize("paged_kv", (False, True))
def test_prefill_codegen_key_names_the_sm_count_baked_into_the_grid(
    monkeypatch: pytest.MonkeyPatch,
    paged_kv: bool,
) -> None:
    """Parts of one compute capability and different SM counts never share a
    prefill artifact: its persistent grid is sized while the launch is traced."""

    from inference.msa_v2.attention.q8kv8.gqa128 import interface

    calls: list[tuple] = []

    def fake_compile_or_load(key, compile_fn, log_prefix):
        del compile_fn, log_prefix
        calls.append(key)
        return object()

    monkeypatch.setattr(interface.cutlass, "__version__", "4.8.1")
    monkeypatch.setattr(
        interface.torch.cuda, "get_device_capability", lambda _device: (10, 3)
    )
    monkeypatch.setattr(interface, "compile_or_load", fake_compile_or_load)
    interface._PREFILL_COMPILE_CACHE.clear()
    compiled = []
    try:
        for sm_count in (148, 152, 148):
            monkeypatch.setattr(interface, "traced_sm_count", lambda count=sm_count: count)
            compiled.append(
                interface._compile_prefill(
                    torch.device("cuda:0"),
                    return_lse=False,
                    single_sequence_direct_map=False,
                    paged_kv=paged_kv,
                )
            )
    finally:
        interface._PREFILL_COMPILE_CACHE.clear()
    assert [key[-1] for key in calls] == [("sm_count", 148), ("sm_count", 152)]
    assert calls[0][:-1] == calls[1][:-1]
    assert compiled[0] is compiled[2] and compiled[0] is not compiled[1]
