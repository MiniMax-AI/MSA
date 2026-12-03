"""Host-side checks of the single-request TP7 stack on the paged pools (no GPU): the build entry, the layout constants
the interface mirrors, the one-request table helpers and the MoE page packer it shares with the multi-request stack."""

import re
from pathlib import Path

import pytest
import torch

from inference.high_tps.msa_v2 import _build
from inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7_batch import interface as batch
from inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7_paged import interface as paged

PACKAGE = Path(paged.__file__).resolve().parent
INCLUDE = PACKAGE / "csrc" / "include" / "sm103"


def _constant(header: str, name: str) -> int:
    text = (INCLUDE / header).read_text()
    match = re.search(rf"constexpr int {name} = ([^;]+);", text)
    assert match, f"{name} not in {header}"
    return int(eval(match.group(1).split("//")[0], {"kTableMaxRequests": 64, "kBlockTokens": 16,  # noqa: S307
                                                     "kPageBlocks": 32}))


def test_build_entry_and_sources():
    assert paged.IaMoeStackTp7PagedWrapper._extension_name == "ia_moe_q8_tp7_paged"
    spec = _build._module_spec("ia_moe_q8_tp7_paged")
    assert spec.csrc == "tp8/ia_moe_q8_tp7_paged"
    host, cuda, _ = _build._module_files("ia_moe_q8_tp7_paged")
    assert all(path.is_file() for path in (*host, *cuda))
    assert all(PACKAGE in path.parents for path in (*host, *cuda))


def test_layout_constants_match_the_headers():
    assert _constant("batch_layout.h", "kMaxB") == 1  # the arenas hold one call of one request
    assert _constant("ia_m3_abi.h", "kPageBlocks") == batch.PAGE_BLOCKS
    assert _constant("ia_m3_abi.h", "kPageTokens") == batch.PAGE_TOKENS
    assert _constant("ia_m3_abi.h", "kTableWords") == batch.REQUEST_TABLE_WORDS
    words = re.search(r"kWordNTokens = (\d+),\s*kWordNRequests = (\d+),\s*kWordPast = (\d+),\s*kWordReqId = ([^;]+);",
                      (INCLUDE / "ia_m3_abi.h").read_text())
    assert words
    assert (int(words[1]), int(words[2]), int(words[3])) == (batch.WORD_N_TOKENS, batch.WORD_N_REQUESTS,
                                                             batch.WORD_PAST)
    assert eval(words[4], {"kTableMaxRequests": 64}) == batch.WORD_REQ_ID  # noqa: S307
    # BF16 PV records: four values per 16-B record, 48 records per head of 192 value dims
    assert _constant("ia_m3_abi.h", "kAttnRecPerHead") == 48
    moe_abi = (INCLUDE / "moe_m3_abi.h").read_text()
    extent = re.search(r"static_assert\([^;]*\bkRouterPagesBytes\s*==\s*(\d+)u", moe_abi)
    assert extent and int(extent[1]) == 384 * 7168 * 2


def test_router_packer_is_the_multi_request_stacks():
    shared = batch.__file__.replace("interface.py", "csrc/common/src/moe_pack.cu")
    assert (PACKAGE / "csrc" / "src" / "moe_pack.cu").read_bytes() == Path(shared).read_bytes()


def _requests() -> batch.BatchRequests:
    return batch.BatchRequests(device="cpu", batch_capacity=2, max_requests=4, max_context=1000, pool_pages=8,
                               index_key_capacity=0)


def test_one_request_table():
    r = _requests()
    r.write_pages(3, [5, 2])
    paged.write_request(r, 1, 3, 1000)
    words = r.words[1].tolist()
    assert words[batch.WORD_N_TOKENS] == 8 and words[batch.WORD_N_REQUESTS] == 1
    assert words[batch.WORD_PAST] == 1000 and words[batch.WORD_REQ_ID] == 3
    assert r.positions[1][:8].tolist() == list(range(1000, 1008))
    paged.validate_request(r, 1)


def test_one_request_table_errors():
    r = _requests()
    r.write_pages(1, [4, 4])
    paged.write_request(r, 0, 1, 600)
    errors = paged.request_errors(r.words[0].tolist(), r.positions[0], r.block_tables, max_context=1000, pool_pages=8)
    assert errors == ["the block-table row repeats a page"]
    r.write_pages(1, [4])
    errors = paged.request_errors(r.words[0].tolist(), r.positions[0], r.block_tables, max_context=1000, pool_pages=8)
    assert errors == ["a page below position 608 is unallocated or outside the pool"]
    two = batch.BatchRequests.pack([(1, 600), (2, 10)])
    errors = paged.request_errors(two.tolist(), r.positions[0], r.block_tables, max_context=1000, pool_pages=8)
    assert len(errors) == 1 and "one request" in errors[0]
    words = r.words[0].clone()
    words[batch.WORD_PAST] = 700
    errors = paged.request_errors(words.tolist(), r.positions[0], r.block_tables, max_context=1000, pool_pages=8)
    assert "positions are not past .. past + 7" in errors
    try:
        paged.write_request(r, 0, 4, 0)
    except ValueError:
        pass
    else:
        raise AssertionError("a resident id outside the block tables was accepted")
    assert torch.equal(r.words[0][:2], torch.tensor([8, 1], dtype=torch.int32))


def test_requests_of_another_geometry_are_refused():
    plan = {"max_context": 1000, "pool_pages": 8, "max_requests": 4}
    cpu = torch.device("cpu")
    paged._check_requests(_requests(), plan, cpu)
    for key, value in (("max_context", 1048568), ("max_context", 500), ("pool_pages", 16), ("max_requests", 2)):
        kw = {**plan, key: value}
        other = batch.BatchRequests(device="cpu", batch_capacity=2, index_key_capacity=0, **kw)
        with pytest.raises(ValueError, match=key):
            paged._check_requests(other, plan, cpu)
    with pytest.raises(TypeError):
        paged._check_requests(object(), plan, cpu)
    with pytest.raises(RuntimeError):
        paged.IaMoeStackTp7PagedWrapper().validate_request(_requests(), 0)
