"""Caller dependency regression using the historical delayed byte producer."""

import ctypes
import logging
import shutil
import subprocess
import time

import pytest
import torch

from inference.msa_v2.attention import BatchAttentionWithPagedKVCacheWrapper

from .q8kv4.gqa128 import utils as q8kv4_utils
from .q8kv8.gqa128.decode_utils import (
    assert_tp1_decode_close,
    make_tp1_inputs,
    tp1_decode_reference,
)

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
]
logger = logging.getLogger(__name__)

PRODUCER = r"""
#include <cuda_runtime.h>
#include <stddef.h>
__global__ void delayed_input(unsigned char* dst, const unsigned char* src,
                             size_t n, unsigned long long delay) {
    cudaTriggerProgrammaticLaunchCompletion();
    unsigned long long begin = clock64();
    while (clock64() - begin < delay) { __nanosleep(100); }
    for (size_t i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
}
extern "C" int launch_input(void* dst, const void* src, size_t n, void* stream) {
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(1); cfg.blockDim = dim3(32);
    cfg.stream = reinterpret_cast<cudaStream_t>(stream);
    cfg.attrs = &attr; cfg.numAttrs = 1;
    return static_cast<int>(cudaLaunchKernelEx(&cfg, delayed_input,
        static_cast<unsigned char*>(dst), static_cast<const unsigned char*>(src),
        n, 50000000ULL));
}
"""


@pytest.fixture(scope="module")
def producer(tmp_path_factory):
    nvcc = shutil.which("nvcc")
    if nvcc is None:
        pytest.skip("nvcc is required for the PDL caller test")
    directory = tmp_path_factory.mktemp("attention-pdl")
    source, library = directory / "producer.cu", directory / "producer.so"
    source.write_text(PRODUCER)
    arch = torch.cuda.get_device_capability()
    started = time.perf_counter()
    subprocess.run(
        [
            nvcc,
            "-shared",
            "-Xcompiler",
            "-fPIC",
            "-std=c++17",
            f"-arch=sm_{arch[0]}{arch[1]}a",
            str(source),
            "-o",
            str(library),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    )
    logger.info("Compiled PDL caller in %.3fs", time.perf_counter() - started)
    library = ctypes.CDLL(str(library))
    library.launch_input.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
    ]
    library.launch_input.restype = ctypes.c_int
    return library


def _delayed_views(tensors):
    """Pack tensors at 128-byte offsets of one producer-written byte buffer."""

    offsets, total = [], 0
    for tensor in tensors:
        total = (total + 127) // 128 * 128
        offsets.append(total)
        total += tensor.numel() * tensor.element_size()
    fresh = torch.zeros(total, dtype=torch.uint8, device="cuda")
    for tensor, offset in zip(tensors, offsets):
        flat = tensor.reshape(-1).view(torch.uint8)
        fresh[offset : offset + flat.numel()].copy_(flat)
    storage = fresh.clone()
    views = [
        storage[offset : offset + tensor.numel() * tensor.element_size()]
        .view(tensor.dtype)
        .view(tensor.shape)
        for tensor, offset in zip(tensors, offsets)
    ]
    return storage, fresh, views


@pytest.mark.parametrize(
    "case",
    (
        ("q8kv8", 8, 1),
        ("q8kv8", 16, 3),
        ("q8kv8", 8, 33),
        ("q8kv4", (8,), (2051,)),
        ("q8kv4", (16,) * 3, (1100, 2477, 4099)),
    ),
    ids=("q8kv8_b1", "q8kv8_b3", "q8kv8_b33", "q8kv4_b1", "q8kv4_b3"),
)
def test_tp1_run_waits_for_delayed_topk_producer(case, producer):
    """A PDL producer that writes this layer's TopK and Q late must be awaited."""

    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("TP1 attention requires SM100 or SM103")
    kind = case[0]
    wrapper = BatchAttentionWithPagedKVCacheWrapper()
    if kind == "q8kv8":
        _, q_len, batch = case
        inputs = make_tp1_inputs(
            q_len, device=torch.device("cuda"), batch_size=batch, compact=batch > 2
        )
        expected = tp1_decode_reference(inputs)
        layer = (inputs.topk_indices, inputs.topk_length, inputs.q)
        kv, kv_scale = inputs.paged_kv.view(-1, *inputs.paged_kv.shape[2:]), None
        wrapper.plan(
            torch.arange(batch + 1, dtype=torch.int32) * q_len,
            inputs.seq_lens,
            inputs.page_table,
            sm_scale=inputs.sm_scale,
        )

        def check(out):
            assert_tp1_decode_close(out, expected)

    else:
        _, qs, ks = case
        inputs = q8kv4_utils.make_inputs(qs, ks, paged=True)
        expected = q8kv4_utils.reference(inputs)
        layer = (inputs.indices, inputs.lengths, inputs.q)
        kv, kv_scale = inputs.kv, inputs.scales
        q8kv4_utils.plan(inputs, wrapper)

        def check(out):
            q8kv4_utils.assert_close(out, expected)

    storage, fresh, (topk_indices, topk_length, q) = _delayed_views(layer)
    out = wrapper.run(q, kv, topk_indices, topk_length, kv_scale=kv_scale)
    torch.cuda.synchronize()
    check(out)

    def call():
        rc = producer.launch_input(
            storage.data_ptr(),
            fresh.data_ptr(),
            fresh.numel(),
            torch.cuda.current_stream().cuda_stream,
        )
        assert rc == 0
        wrapper.run(q, kv, topk_indices, topk_length, kv_scale=kv_scale, out=out)

    for mode in ("eager", "graph"):
        storage.zero_()
        out.fill_(float("nan"))
        torch.cuda.synchronize()
        started = time.perf_counter()
        if mode == "graph":
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                call()
            graph.replay()
        else:
            call()
        torch.cuda.synchronize()
        logger.info(
            "Ran PDL TopK producer + %s attention (%s) in %.3fms",
            kind,
            mode,
            (time.perf_counter() - started) * 1000,
        )
        assert torch.equal(storage, fresh)
        check(out)
