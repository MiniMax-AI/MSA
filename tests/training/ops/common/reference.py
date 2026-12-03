"""Independent references for the locality tests.

``driver_row_domains`` asks the driver for the domain of every row's first byte. ``IndependentSmProbe`` measures the
SM-to-domain assignment without the extension under test: green contexts of the driver's SM split by locality domain
(cuda-python) and per-SM pointer-chase latency to memory placed on each domain through the CUDA virtual memory API, with
hand-written PTX kernels JIT-compiled by the driver.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch

from ops.common import locality

MiB = 1 << 20


def driver_row_domains(t: torch.Tensor) -> list[tuple[int, int, Optional[int]]]:
    """Maximal runs of rows (dim 0) of ``t`` whose first bytes the driver reports on the same locality domain."""
    row_bytes = t.stride(0) * t.element_size()
    runs: list[list] = []
    for row in range(t.shape[0]):
        domain = locality.pointer_domain(t, row * row_bytes)
        assert domain in (0, 1), (row, domain)
        if runs and runs[-1][2] == domain:
            runs[-1][1] = row + 1
        else:
            runs.append([row, row + 1, domain])
    return [tuple(run) for run in runs]


def stripe_domain(info: locality.StripeInfo, address: int) -> int:
    return (((address - info.base) // info.stripe_bytes) + info.start_domain) & 1


_PROBE_PTX = r"""
.version 8.0
.target sm_90
.address_size 64

.visible .entry record_sm(.param .u64 record_sm_out, .param .u64 record_sm_spin)
{
    .reg .pred %p<3>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<10>;
    ld.param.u64 %rd1, [record_sm_out];
    ld.param.u64 %rd2, [record_sm_spin];
    mov.u64 %rd3, %clock64;
SPIN:
    mov.u64 %rd4, %clock64;
    sub.s64 %rd5, %rd4, %rd3;
    setp.lt.s64 %p1, %rd5, %rd2;
    @%p1 bra SPIN;
    mov.u32 %r1, %tid.x;
    setp.ne.u32 %p2, %r1, 0;
    @%p2 bra DONE;
    mov.u32 %r2, %smid;
    mov.u32 %r3, %ctaid.x;
    cvta.to.global.u64 %rd6, %rd1;
    mul.wide.u32 %rd7, %r3, 4;
    add.s64 %rd8, %rd6, %rd7;
    st.global.u32 [%rd8], %r2;
DONE:
    ret;
}

.visible .entry chase(.param .u64 chase_chain, .param .u64 chase_position, .param .u64 chase_sm,
                      .param .u64 chase_cycles, .param .u32 chase_steps)
{
    .reg .pred %p<3>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<20>;
    mov.u32 %r1, %tid.x;
    setp.ne.u32 %p1, %r1, 0;
    @%p1 bra END;
    ld.param.u64 %rd1, [chase_chain];
    cvta.to.global.u64 %rd1, %rd1;
    ld.param.u64 %rd2, [chase_position];
    cvta.to.global.u64 %rd2, %rd2;
    ld.param.u64 %rd3, [chase_sm];
    cvta.to.global.u64 %rd3, %rd3;
    ld.param.u64 %rd4, [chase_cycles];
    cvta.to.global.u64 %rd4, %rd4;
    ld.param.u32 %r2, [chase_steps];
    mov.u32 %r3, %ctaid.x;
    mul.wide.u32 %rd5, %r3, 4;
    add.s64 %rd6, %rd2, %rd5;
    ld.global.u32 %r4, [%rd6];
    mov.u64 %rd7, %clock64;
WALK:
    setp.eq.u32 %p2, %r2, 0;
    @%p2 bra STOP;
    mul.wide.u32 %rd8, %r4, 4;
    add.s64 %rd9, %rd1, %rd8;
    ld.global.cg.u32 %r4, [%rd9];
    sub.u32 %r2, %r2, 1;
    bra WALK;
STOP:
    st.global.u32 [%rd6], %r4;
    mov.u64 %rd10, %clock64;
    sub.s64 %rd11, %rd10, %rd7;
    mov.u32 %r5, %smid;
    add.s64 %rd12, %rd3, %rd5;
    st.global.u32 [%rd12], %r5;
    mul.wide.u32 %rd13, %r3, 8;
    add.s64 %rd14, %rd4, %rd13;
    st.global.u64 [%rd14], %rd11;
END:
    ret;
}
"""

_RECORD_CTAS = 4096
_RECORD_THREADS = 128
_RECORD_SPIN_CYCLES = 100_000
_CHAIN_BYTES = 256 * MiB
_LINE_WORDS = 32  # one link per 128-byte line
_CHASE_CTAS_PER_SM = 4
_CHASE_STEPS = 256
_CHASE_ROUNDS = 16


def _driver():
    from cuda.bindings import driver

    return driver


def _call(result):
    driver = _driver()
    status, *values = result
    assert status == driver.CUresult.CUDA_SUCCESS, status
    if not values:
        return None
    return values[0] if len(values) == 1 else tuple(values)


def _launch(kernel, grid: int, block: int, stream, *arguments) -> None:
    holders = [np.array([argument], dtype=argument.dtype) for argument in arguments]
    pointers = np.array([holder.ctypes.data for holder in holders], dtype=np.uint64)
    _call(_driver().cuLaunchKernel(kernel, grid, 1, 1, block, 1, 1, 0, stream, pointers.ctypes.data, 0))


class _DeviceBuffer:
    def __init__(self, nbytes: int) -> None:
        self.nbytes = nbytes
        self.pointer = _call(_driver().cuMemAlloc(nbytes))

    def read(self, dtype) -> np.ndarray:
        host = np.empty(self.nbytes // np.dtype(dtype).itemsize, dtype=dtype)
        _call(_driver().cuMemcpyDtoH(host.ctypes.data, self.pointer, self.nbytes))
        return host

    def write(self, host: np.ndarray) -> None:
        assert host.nbytes == self.nbytes
        _call(_driver().cuMemcpyHtoD(self.pointer, np.ascontiguousarray(host).ctypes.data, self.nbytes))

    def free(self) -> None:
        _call(_driver().cuMemFree(self.pointer))


class _DomainMemory:
    """One virtual address range backed by memory of a single locality domain (CUDA virtual memory API)."""

    def __init__(self, device_index: int, domain: int, nbytes: int) -> None:
        driver = _driver()
        prop = driver.CUmemAllocationProp()
        prop.type = driver.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
        prop.location.type = driver.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN
        prop.location.localized.deviceId = device_index
        prop.location.localized.localityDomainId = domain
        granularity = _call(
            driver.cuMemGetAllocationGranularity(
                prop, driver.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_RECOMMENDED
            )
        )
        self.nbytes = -(-nbytes // granularity) * granularity
        self.base = _call(driver.cuMemAddressReserve(self.nbytes, granularity, 0, 0))
        handle = _call(driver.cuMemCreate(self.nbytes, prop, 0))
        _call(driver.cuMemMap(self.base, self.nbytes, 0, handle, 0))
        _call(driver.cuMemRelease(handle))
        access = driver.CUmemAccessDesc()
        access.location.type = driver.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        access.location.id = device_index
        access.flags = driver.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        _call(driver.cuMemSetAccess(self.base, self.nbytes, [access], 1))

    def free(self) -> None:
        driver = _driver()
        _call(driver.cuMemUnmap(self.base, self.nbytes))
        _call(driver.cuMemAddressFree(self.base, self.nbytes))


class IndependentSmProbe:
    """Measures, without the extension under test, which SM ids each locality domain's SM split holds and which
    domain's memory each SM reaches with the lower latency."""

    def __init__(self, device: torch.device) -> None:
        driver = _driver()
        torch.cuda.synchronize(device)  # the primary context of the device exists and is current
        self.device_index = device.index
        self.handle = _call(driver.cuDeviceGet(self.device_index))
        self._ptx = np.frombuffer(_PROBE_PTX.encode() + b"\0", dtype=np.uint8)
        self.library = _call(driver.cuLibraryLoadData(self._ptx.ctypes.data, None, None, 0, None, None, 0))
        self.record_kernel = _call(driver.cuLibraryGetKernel(self.library, b"record_sm"))
        self.chase_kernel = _call(driver.cuLibraryGetKernel(self.library, b"chase"))

    def _record(self, stream) -> set[int]:
        """SM ids of one record_sm launch on ``stream`` of the current context."""
        function = _call(_driver().cuKernelGetFunction(self.record_kernel))
        output = _DeviceBuffer(_RECORD_CTAS * 4)
        try:
            _launch(
                function,
                _RECORD_CTAS,
                _RECORD_THREADS,
                stream,
                np.uint64(int(output.pointer)),
                np.int64(_RECORD_SPIN_CYCLES),
            )
            _call(_driver().cuStreamSynchronize(stream))
            return {int(sm) for sm in output.read(np.uint32)}
        finally:
            output.free()

    def device_sms(self) -> set[int]:
        """SM ids of the device, observed in its primary context."""
        driver = _driver()
        torch.cuda.synchronize(self.device_index)
        stream = _call(driver.cuStreamCreate(int(driver.CUstream_flags.CU_STREAM_NON_BLOCKING)))
        try:
            return self._record(stream)
        finally:
            _call(driver.cuStreamDestroy(stream))

    def split_sms(self) -> list[tuple[set[int], int]]:
        """Per domain: (SM ids observed in a green context of the domain's SM split, the split's SM count)."""
        driver = _driver()
        resource = _call(
            driver.cuDeviceGetDevResource(self.handle, driver.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM)
        )
        previous = _call(driver.cuCtxGetCurrent())
        splits = []
        for domain in range(2):
            torch.cuda.synchronize(self.device_index)
            parameters = driver.CU_DEV_SM_RESOURCE_GROUP_PARAMS()
            parameters.flags = int(driver.CUdevSmResourceGroup_flags.CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_ID)
            parameters.localityDomainId = domain
            results, _ = _call(driver.cuDevSmResourceSplit(1, resource, 0, [parameters]))
            part = results[0]
            description = _call(driver.cuDevResourceGenerateDesc([part], 1))
            green = _call(
                driver.cuGreenCtxCreate(
                    description, self.handle, int(driver.CUgreenCtxCreate_flags.CU_GREEN_CTX_DEFAULT_STREAM)
                )
            )
            try:
                _call(driver.cuCtxSetCurrent(_call(driver.cuCtxFromGreenCtx(green))))
                stream = _call(
                    driver.cuGreenCtxStreamCreate(green, int(driver.CUstream_flags.CU_STREAM_NON_BLOCKING), 0)
                )
                try:
                    observed = self._record(stream)
                finally:
                    _call(driver.cuStreamDestroy(stream))
            finally:
                _call(driver.cuCtxSetCurrent(previous))
                _call(driver.cuGreenCtxDestroy(green))
            splits.append((observed, int(part.sm.smCount)))
        return splits

    def latency_domains(self, sms: set[int]) -> dict[int, int]:
        """For every SM id of ``sms``: the domain whose memory its fastest dependent-load walk reaches sooner."""
        driver = _driver()
        sm_count = torch.cuda.get_device_properties(self.device_index).multi_processor_count
        lines = _CHAIN_BYTES // (4 * _LINE_WORDS)
        ctas = _CHASE_CTAS_PER_SM * sm_count
        generator = np.random.default_rng(12345)
        order = generator.permutation(lines)
        successor = np.empty(lines, dtype=np.uint32)
        successor[order] = np.roll(order, -1) * _LINE_WORDS
        chain = np.zeros(lines * _LINE_WORDS, dtype=np.uint32)
        chain[::_LINE_WORDS] = successor
        fastest = [dict(), dict()]
        function = _call(driver.cuKernelGetFunction(self.chase_kernel))
        stream = _call(driver.cuStreamCreate(int(driver.CUstream_flags.CU_STREAM_NON_BLOCKING)))
        position = _DeviceBuffer(ctas * 4)
        sm_ids = _DeviceBuffer(ctas * 4)
        cycles = _DeviceBuffer(ctas * 8)
        try:
            for domain in range(2):
                memory = _DomainMemory(self.device_index, domain, _CHAIN_BYTES)
                try:
                    _call(driver.cuMemcpyHtoD(memory.base, chain.ctypes.data, chain.nbytes))
                    position.write((generator.integers(0, lines, ctas) * _LINE_WORDS).astype(np.uint32))

                    def walk(steps: int) -> None:
                        _launch(
                            function,
                            ctas,
                            32,
                            stream,
                            np.uint64(int(memory.base)),
                            np.uint64(int(position.pointer)),
                            np.uint64(int(sm_ids.pointer)),
                            np.uint64(int(cycles.pointer)),
                            np.uint32(steps),
                        )
                        _call(driver.cuStreamSynchronize(stream))

                    walk(64)
                    for _ in range(_CHASE_ROUNDS):
                        walk(_CHASE_STEPS)
                        for sm, cycle in zip(sm_ids.read(np.uint32), cycles.read(np.int64)):
                            best = fastest[domain].get(int(sm))
                            fastest[domain][int(sm)] = int(cycle) if best is None else min(best, int(cycle))
                        if sms.issubset(fastest[domain]):
                            break
                finally:
                    memory.free()
        finally:
            for buffer in (position, sm_ids, cycles):
                buffer.free()
            _call(driver.cuStreamDestroy(stream))
        missing = [sm for sm in sms if sm not in fastest[0] or sm not in fastest[1]]
        assert not missing, f"SMs never sampled by the reference latency walk: {missing}"
        return {sm: 0 if fastest[0][sm] < fastest[1][sm] else 1 for sm in sms}
