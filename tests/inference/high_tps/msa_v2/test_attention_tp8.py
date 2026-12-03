"""TP8 attention preserves the DCP8 result while replicating only the K cache."""
from types import SimpleNamespace

import pytest

from tests.inference.high_tps.msa_v2.conftest import require_world
from tests.inference.high_tps.msa_v2.tp8_attention_comparison import compare_attention_paths


@pytest.mark.high_tps_perf
@pytest.mark.parametrize('source,force,ps', [
    ('ffn', (1, 9), '0,2040,8192,131064,1048568,8192'),
    ('attn', (0, 1), '2041,4092,131068'),
    ('ffn', (64, 64), '131072'),
])
def test_attention_tp8_matches_dcp8(tp16, source, force, ps):
    require_world(tp16, 8)
    args = SimpleNamespace(ps=ps, layers=4, steps=4, iters=3, graph_repeats=2,
                           lookahead_source=source, force_begin=force[0], force_end=force[1])
    result = compare_attention_paths(args, tp16.device, tp16.rank)
    assert result["status"] == "PASS"
    assert all(case["bitwise"] for case in result["cases"])
