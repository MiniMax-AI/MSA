"""Argument validation of the die-aware GEMMs: every rejected call raises before it launches anything and leaves its
output untouched."""

from __future__ import annotations

import pytest
import torch

from ops.gemm import DieAwareGemm, DieAwareGroupedGemm, Nvfp4Tensor
from tests.training.ops.gemm.reference import BF16, FP32, nvfp4_tensor

pytestmark = [pytest.mark.gpu, pytest.mark.usefixtures("bounded_test")]


@pytest.fixture(scope="module")
def gemm(cuda_device):
    return DieAwareGemm(cuda_device)


@pytest.fixture(scope="module")
def grouped(cuda_device):
    return DieAwareGroupedGemm(cuda_device)


def _sentinel(shape, dtype, device):
    return torch.full(shape, 7.0, dtype=dtype, device=device)


def _rejects(call, error, match, *outputs) -> None:
    before = [o.clone() for o in outputs]
    with pytest.raises(error, match=match):
        call()
    torch.cuda.synchronize()
    assert all(torch.equal(o, b) for o, b in zip(outputs, before)), "a rejected call modified its output"


def _misaligned(rows, cols, dtype, device):
    return torch.empty(rows * cols + 8, dtype=dtype, device=device)[1 : 1 + rows * cols].view(rows, cols)


def test_constructor_rejections(cuda_device) -> None:
    with pytest.raises(ValueError, match="plan_cache_size"):
        DieAwareGemm(cuda_device, plan_cache_size=0)
    with pytest.raises(ValueError, match="plan_cache_size"):
        DieAwareGroupedGemm(cuda_device, plan_cache_size=-1)
    with pytest.raises(ValueError, match="CUDA device"):
        DieAwareGemm("cpu")
    with pytest.raises(ValueError, match="wgrad_ownership"):
        DieAwareGemm(cuda_device, wgrad_ownership="invalid")
    for bad in (1, "yes", None):
        with pytest.raises(TypeError, match="deterministic must be a bool"):
            DieAwareGemm(cuda_device, deterministic=bad)  # type: ignore[arg-type]
    for table, match in ((torch.zeros(256, dtype=torch.int64, device=cuda_device), "int32 tensor of shape"),
                         (torch.zeros(128, dtype=torch.int32, device=cuda_device), "int32 tensor of shape"),
                         (torch.zeros(256, dtype=torch.int32), "contiguous tensor on"),
                         (torch.full((256,), 2, dtype=torch.int32, device=cuda_device), "entries must be 0 or 1")):
        with pytest.raises(ValueError, match=match):
            DieAwareGemm(cuda_device, sm_table=table)
        with pytest.raises(ValueError, match=match):
            DieAwareGroupedGemm(cuda_device, sm_table=table)


def test_dgrad_rejections(gemm, cuda_device) -> None:
    d = cuda_device
    W, dY = torch.randn(256, 512, device=d).to(BF16), torch.randn(300, 256, device=d).to(BF16)
    out = _sentinel((300, 512), BF16, d)
    _rejects(lambda: gemm.dgrad(W.half(), dY, out), TypeError, "weight must have dtype", out)
    _rejects(lambda: gemm.dgrad(W, dY, out.float()), TypeError, "out must have dtype", out)
    _rejects(lambda: gemm.dgrad(W, dY.cpu(), out), ValueError, "grad_output must be on", out)
    _rejects(lambda: gemm.dgrad(W, dY, out[:299]), ValueError, "dgrad shapes do not match", out)
    _rejects(lambda: gemm.dgrad(W[:255], dY, out), ValueError, "dgrad shapes do not match", out)
    _rejects(lambda: gemm.dgrad(W.t().contiguous().t(), dY, out), ValueError, "contiguous rows", out)
    _rejects(lambda: gemm.dgrad(W, _misaligned(300, 256, BF16, d), out), ValueError, "16-byte aligned", out)
    _rejects(lambda: gemm.dgrad(W, dY, torch.empty(300, 512, device=d).to(BF16)[:, :500]), ValueError,
             "dgrad shapes do not match", out)
    w12 = torch.zeros(256, 16, dtype=BF16, device=d)[:, :12]
    out12 = _sentinel((300, 16), BF16, d)
    _rejects(lambda: gemm.dgrad(w12, dY, out12[:, :12]), ValueError, "unsupported extents", out12)
    # Extents are checked before the no-token early return as well.
    _rejects(lambda: gemm.dgrad(w12, dY[:0], out12[:0, :12]), ValueError, "unsupported extents")
    shared = torch.zeros(300, 512, dtype=BF16, device=d)
    _rejects(lambda: gemm.dgrad(W, shared[:, :256], shared), ValueError, "must not overlap", shared)
    _rejects(lambda: gemm.dgrad(W, dY, [out]), TypeError, "must be a torch.Tensor", out)


def test_wgrad_rejections(gemm, cuda_device) -> None:
    d = cuda_device
    x, dY = torch.randn(300, 512, device=d).to(BF16), torch.randn(300, 256, device=d).to(BF16)
    main = _sentinel((256, 512), FP32, d)
    _rejects(lambda: gemm.wgrad(x, dY, main, accumulate=1), TypeError, "accumulate must be a bool", main)
    _rejects(lambda: gemm.wgrad(x, dY, main.to(BF16)), TypeError, "main_grad must have dtype", main)
    _rejects(lambda: gemm.wgrad(x[:299], dY, main), ValueError, "wgrad shapes do not match", main)
    _rejects(lambda: gemm.wgrad(x, dY, main[:, :504]), ValueError, "wgrad shapes do not match", main)
    _rejects(lambda: gemm.wgrad(x.float(), dY, main), TypeError, "input must have dtype", main)
    _rejects(lambda: gemm.wgrad(x, dY.t(), main), ValueError, "contiguous rows", main)
    x12 = torch.zeros(300, 16, dtype=BF16, device=d)[:, :12]
    main12 = _sentinel((256, 16), FP32, d)
    # Extents are checked before the no-token early return, so accumulate=False does not zero main_grad either.
    _rejects(lambda: gemm.wgrad(x12[:0], dY[:0], main12[:, :12], accumulate=False), ValueError,
             "unsupported extents", main12)


def test_wgrad_many_rejections(gemm, cuda_device) -> None:
    d = cuda_device
    x, dY = torch.randn(300, 512, device=d).to(BF16), torch.randn(300, 256, device=d).to(BF16)
    m0, m1 = _sentinel((256, 512), FP32, d), _sentinel((256, 512), FP32, d)
    _rejects(lambda: gemm.wgrad_many([x], [dY], [m0], accumulate=1), TypeError, "accumulate must be a bool", m0)
    _rejects(lambda: gemm.wgrad_many([x, x], [dY], [m0, m1]), ValueError, "one grad_output and one main_grad", m0, m1)
    s0, s1 = torch.cuda.Stream(d), torch.cuda.Stream(d)
    _rejects(lambda: gemm.wgrad_many([x, x], [dY, dY], [m0, m1], streams=[s0, s1]), ValueError,
             "one workspace per call", m0, m1)
    ws = gemm._bf16.ws_for(s0)
    _rejects(lambda: gemm.wgrad_many([x, x], [dY, dY], [m0, m1], streams=[s0], workspaces=[ws, ws]), ValueError,
             "one stream and one workspace", m0, m1)
    # An invalid second entry rejects the entire batch before entry 0 is launched or zeroed.
    _rejects(lambda: gemm.wgrad_many([x, x[:299]], [dY, dY], [m0, m1], accumulate=False), ValueError,
             "wgrad shapes do not match", m0, m1)


def test_mxfp8_rejections(gemm, cuda_device) -> None:
    d = cuda_device
    x = torch.zeros(300, 512, dtype=torch.uint8, device=d)
    w = torch.zeros(256, 512, dtype=torch.uint8, device=d)
    xs = torch.full((300, 16), 127, dtype=torch.uint8, device=d)
    ws = torch.full((256, 16), 127, dtype=torch.uint8, device=d)
    out = _sentinel((300, 256), BF16, d)
    _rejects(lambda: gemm.mxfp8_fprop(w, ws, x.to(torch.int8), xs, out), TypeError, "E4M3 data", out)
    _rejects(lambda: gemm.mxfp8_fprop(w, ws, x, xs.float(), out), TypeError, "E8M0 scales", out)
    _rejects(lambda: gemm.mxfp8_fprop(w, ws[:255], x, xs, out), ValueError, "weight_scale must be", out)
    _rejects(lambda: gemm.mxfp8_fprop(w, ws, x, xs[:, :15], out), ValueError, "input_scale must be", out)
    _rejects(lambda: gemm.mxfp8_fprop(w[:, :448], ws, x[:, :448], xs, out), ValueError, "unsupported extents", out)
    _rejects(lambda: gemm.mxfp8_fprop(w[:252], ws, x, xs, out[:, :252]), ValueError, "unsupported extents", out)
    _rejects(lambda: gemm.mxfp8_fprop(w, ws, x, xs, out[:299]), ValueError, "shapes do not match", out)
    _rejects(lambda: gemm.mxfp8_fprop(w, ws, x.t(), xs, out), ValueError, "contiguous, 16-byte aligned rows", out)


def test_nvfp4_fprop_rejections(grouped, cuda_device) -> None:
    d = cuda_device
    gen = torch.Generator(device=d)
    gen.manual_seed(41)
    w = nvfp4_tensor(gen, 256, 512, d)
    x = nvfp4_tensor(gen, 100, 512, d)
    out = _sentinel((100, 256), BF16, d)
    call = grouped.nvfp4_expert_fprop
    _rejects(lambda: call([w] * 17, [x] * 17, out), ValueError, "1 to 16 experts", out)
    _rejects(lambda: call([w, w], [x], out), ValueError, "one input per weight", out)
    _rejects(lambda: call([tuple(w)], [x], out), TypeError, "must be an Nvfp4Tensor", out)
    _rejects(lambda: call([w._replace(amax=torch.ones(2, device=d))], [x], out), ValueError, "one value", out)
    _rejects(lambda: call([w._replace(amax=torch.ones(1, device=d, dtype=torch.float64))], [x], out), TypeError,
             "fp32", out)
    _rejects(lambda: call([w._replace(e4m3_max=256)], [x], out), ValueError, "448 only", out)
    _rejects(lambda: call([w], [x], out[:99]), ValueError, "out must have shape", out)
    _rejects(lambda: call([w._replace(data=w.data[:, :64])], [x._replace(data=x.data[:, :64])], out), ValueError,
             "unsupported extents", out)
    wide = torch.zeros(256, 48, dtype=torch.uint8, device=d)  # 48-byte rows: not 16-byte aligned past a 16-byte offset
    _rejects(lambda: call([w._replace(scale=wide[:, 8:40])], [x], out), ValueError, "16-byte aligned", out)
    _rejects(lambda: call([w], [x._replace(scale=x.scale[:99])], out), ValueError, r"inputs\[0\].scale must be", out)
    _rejects(lambda: call([w._replace(data=w.data.float())], [x], out), TypeError, "packed E2M1 codes", out)
    _rejects(lambda: call([w], [x], out.float()), TypeError, "out must have dtype", out)


def test_nvfp4_dgrad_rejections(grouped, cuda_device) -> None:
    d = cuda_device
    gen = torch.Generator(device=d)
    gen.manual_seed(42)
    w = nvfp4_tensor(gen, 256, 512, d)
    dy = torch.randn(300, 256, device=d).to(BF16)
    gi = _sentinel((300, 512), BF16, d)
    workspace = torch.empty(2 * 256 * 512, dtype=BF16, device=d)
    call = grouped.nvfp4_expert_dgrad
    _rejects(lambda: call([w, w], dy, gi, [100, 100], workspace), ValueError, "sum to the 300 rows", gi)
    _rejects(lambda: call([w, w], dy, gi, [400, -100], workspace), ValueError, "non-negative int split", gi)
    _rejects(lambda: call([w, w], dy, gi, [300], workspace), ValueError, "non-negative int split", gi)
    _rejects(lambda: call([w, w], dy, gi, [100, 200], workspace[:-1]), ValueError, "workspace must be", gi)
    _rejects(lambda: call([w, w], dy, gi, [100, 200], workspace.float()), ValueError, "workspace must be", gi)
    _rejects(lambda: call([w, w], [dy[:100], dy[:150]], gi, [100, 200], workspace), ValueError,
             r"grad_output\[1\] has shape", gi)
    _rejects(lambda: call([w, w], [dy[:100]], gi, [100, 200], workspace), ValueError, "one grad_output per weight", gi)
    _rejects(lambda: call([w, w._replace(amax=torch.ones(3, device=d))], dy, gi, [100, 200], workspace), ValueError,
             "1 or 256 values", gi)
    _rejects(lambda: call([w, w._replace(e4m3_max=300)], dy, gi, [100, 200], workspace), ValueError, "448 or 256", gi)
    _rejects(lambda: call([w, w._replace(data=w.data[:128])], dy, gi, [100, 200], workspace), ValueError,
             r"weights\[1\].data must have shape", gi)
    _rejects(lambda: call([w, w], dy[:, :248], gi, [100, 200], workspace), ValueError,
             r"weights\[0\].data must have shape", gi)
    _rejects(lambda: call([w, w], dy.float(), gi, [100, 200], workspace), TypeError, "grad_output must have dtype", gi)
    _rejects(lambda: call([w, Nvfp4Tensor(w.data, w.scale[:, :16], w.amax)], dy, gi, [100, 200], workspace),
             ValueError, r"weights\[1\].scale must be", gi)


def test_nvfp4_dgrad_overlap_rejections(grouped, cuda_device) -> None:
    d = cuda_device
    gen = torch.Generator(device=d)
    gen.manual_seed(43)
    w = nvfp4_tensor(gen, 256, 256, d)
    buf = torch.zeros(300 * 256 + 2 * 256 * 256, dtype=BF16, device=d)
    gi = buf[: 300 * 256].view(300, 256)
    dy = torch.randn(300, 256, device=d).to(BF16)
    workspace = torch.empty(2 * 256 * 256, dtype=BF16, device=d)
    call = grouped.nvfp4_expert_dgrad
    gi.fill_(7.0)
    _rejects(lambda: call([w, w], dy, gi, [100, 200], buf[256 * 100 :]), ValueError,
             "grad_input must not overlap workspace", gi)
    _rejects(lambda: call([w, w], gi, gi, [100, 200], workspace), ValueError, "grad_input must not overlap grad_output",
             gi)
    _rejects(lambda: call([w, w], workspace[: 300 * 256].view(300, 256), gi, [100, 200], workspace), ValueError,
             "workspace must not overlap grad_output", gi)
    packed = torch.zeros(2 * 256 * 256, dtype=BF16, device=d).view(torch.uint8)
    w_alias = w._replace(data=packed[: 256 * 128].view(256, 128))
    _rejects(lambda: call([w_alias, w], dy, gi, [100, 200], packed.view(BF16)), ValueError,
             "workspace must not overlap weights", gi)


def test_nvfp4_dgrad_capacity_checked_before_any_launch(grouped, cuda_device) -> None:
    """A later launch group over the plan capacity is rejected before the first group is launched."""
    d = cuda_device
    gen = torch.Generator(device=d)
    gen.manual_seed(44)
    splits = [64] * 16 + [4100 * 256]
    weights = [nvfp4_tensor(gen, 8, 16, d) for _ in splits]
    dy = torch.zeros(sum(splits), 8, dtype=BF16, device=d)
    gi = _sentinel((sum(splits), 16), BF16, d)
    workspace = torch.empty(16 * 8 * 16, dtype=BF16, device=d)
    _rejects(lambda: grouped.nvfp4_expert_dgrad(weights, dy, gi, splits, workspace), ValueError,
             "exceed the plan capacity", gi)
