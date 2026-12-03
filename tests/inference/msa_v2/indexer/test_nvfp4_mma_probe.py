"""Q4KV4 operand and scale layouts: one 128-center K tile from four pool pages (one warp's cp.async under the 64-byte swizzle),
split-order scales transposed into UTCCP tiles, one query's 16 heads, two block-scaled NVFP4 MMAs; the product
equals the exact NVFP4 values' FP32 product."""

import pytest
import torch

from tests.inference.msa_v2.unified.caches import decode_nvfp4, quantize_index_q_nvfp4


def _require_blackwell():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("SM100-class CUDA device required")


def _swizzle64(rows: torch.Tensor) -> torch.Tensor:
    """Rows of 64 bytes as the 64-byte swizzle stores them (16-byte chunk c of row r at c ^ ((r >> 1) & 3))."""
    out = torch.empty_like(rows)
    for r in range(rows.shape[0]):
        for c in range(4):
            d = c ^ ((r >> 1) & 3)
            out[r, d * 16 : d * 16 + 16] = rows[r, c * 16 : c * 16 + 16]
    return out


@pytest.mark.parametrize("mode", [2, 3, 1, 0])
@pytest.mark.parametrize("page_stride_extra", [0, 256])
def test_tile_product(page_stride_extra, mode):
    """mode 1: the staged shared memory (page copies, raw and transposed scales, Q); mode 0: the product."""
    _require_blackwell()
    import cutlass.cute as cute
    from cutlass import Int64

    from inference.msa_v2.indexer._runtime import as_dynamic_tensor
    from tests.inference.msa_v2.indexer.nvfp4_mma_probe import Nvfp4TileProbeSm100

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(5)
    P = 12
    row_bytes = 2048 + page_stride_extra
    pool = torch.randint(0, 256, (P, row_bytes), dtype=torch.uint8, device=dev, generator=gen)
    k_cache = pool[:, :2048].view(P, 32, 64)
    raw = torch.randint(0x28, 0x48, (P, 2, 32, 4), dtype=torch.uint8, device=dev, generator=gen)  # split order
    pages = torch.tensor([5, 2, 9, 0], dtype=torch.int32, device=dev)
    q = torch.randn((16, 128), generator=gen, device=dev).to(torch.bfloat16)
    q_packed, q_scale = quantize_index_q_nvfp4(q)
    q_sf = torch.zeros((2, 32, 16), dtype=torch.uint8, device=dev)
    for s in range(2):
        q_sf[s, :16, 0:4] = q_scale.view(torch.uint8)[:, 4 * s : 4 * s + 4]
    q_sw = _swizzle64(q_packed.contiguous())
    out = torch.zeros((128 * 16,), dtype=torch.float32, device=dev)
    dbg = torch.zeros((16400,), dtype=torch.uint8, device=dev)

    args = [as_dynamic_tensor(k_cache.reshape(P, -1) if page_stride_extra == 0 else pool),
            as_dynamic_tensor(raw.view(P, -1)), as_dynamic_tensor(pages), as_dynamic_tensor(q_sw.view(-1)),
            as_dynamic_tensor(q_sf.view(-1)), as_dynamic_tensor(out), as_dynamic_tensor(dbg), Int64(row_bytes), Int64(256)]
    fake_stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    compiled = cute.compile(Nvfp4TileProbeSm100(mode), *args, fake_stream, options="--enable-tvm-ffi")
    compiled(*args)
    torch.cuda.synchronize()

    if mode in (2, 3):
        print(f'MODE {mode} bulk={dbg[16386].item()} pages={dbg[16384].item()}')
        assert dbg[16386].item() == (1 if mode == 3 else 2) and dbg[16384].item() == 2
        return
    if mode == 1:
        assert dbg[16386].item() == 1, "bulk-copy mbarrier never completed"
        assert dbg[16384].item() == 1, "page-copy mbarrier never completed"
        want_k = torch.cat([_swizzle64(k_cache[int(pg)].contiguous()).view(-1) for pg in pages.tolist()])
        assert torch.equal(dbg[:8192], want_k), "page bytes"
        assert torch.equal(dbg[8192:9216], raw[pages.long()].reshape(-1)), "raw scales"
        ksf = raw[pages.long()].permute(1, 2, 0, 3).reshape(-1)  # [step, line, page word, byte]
        assert torch.equal(dbg[9216:10240], ksf), "transposed scales"
        assert torch.equal(dbg[10240:11264], q_sw.view(-1)), "Q bytes"
        return
    assert dbg[16384].item() == 1 and dbg[16385].item() == 1, f"waits {dbg[16384].item()} {dbg[16385].item()}"
    scale_nat = raw.permute(0, 2, 1, 3).reshape(P, 32, 8).view(torch.float8_e4m3fn)
    kvals = decode_nvfp4(k_cache, scale_nat)[pages.long()].reshape(128, 128)
    qvals = decode_nvfp4(q_packed, q_scale)
    want = (kvals.double() @ qvals.double().T).float()
    got = out.view(128, 16)
    err = (got - want).abs().max().item()
    assert torch.allclose(got, want, rtol=1e-5, atol=1e-3), f"max err {err}; got[0,:4] {got[0,:4]} want {want[0,:4]}"
