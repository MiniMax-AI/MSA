"""Pinned real 192K/CP16 release manifest for MSA v2."""

from __future__ import annotations

from functools import cache

from datas.training.cases import MSA_V2_SPEC
from tests.training.cases import (
    FULL_CASE_COUNT,
    SMOKE_CASE_COUNT,
    MsaTestCase,
    build_manifest,
    manifest_digest,
    validate_manifest,
)

EXPECTED_MANIFEST_DIGEST = (
    "0979c294bcd5249ee25a97e7a34c28bba06ff53d5a7b23e05a4f8722cb4cc010"
)


@cache
def full_manifest() -> tuple[MsaTestCase, ...]:
    return build_manifest("full_gpu", MSA_V2_SPEC)


@cache
def smoke_manifest() -> tuple[MsaTestCase, ...]:
    return build_manifest("smoke", MSA_V2_SPEC)


__all__ = [
    "EXPECTED_MANIFEST_DIGEST",
    "FULL_CASE_COUNT",
    "SMOKE_CASE_COUNT",
    "MsaTestCase",
    "full_manifest",
    "manifest_digest",
    "smoke_manifest",
    "validate_manifest",
]
