# Shared components of the training operators

[简体中文](README.zh-CN.md)

## Purpose

`ops.common` holds the parts that several training operators share:

- `ops.common.locality`: the locality domains of two-die Blackwell GPUs. The CUDA driver reports each die as a
  locality domain, a set of SMs plus the device memory attached to them; an SM reaches the memory of its own die at
  lower cost. The module measures which domain every SM belongs to, provides a caller-owned memory pool whose
  segments alternate between the two domains in fixed-size stripes, and reports where a tensor of that pool lies, so
  that an operator can process each piece of data on the die that holds it.
- `ops.common.die_queue`: the per-domain work queues of the die-local memory-bound operators and their caller-owned
  workspace.
- `ops.common.jit`: the build and load of the operators' C++/CUDA extensions.

## Public API

### Locality domains

```python
import torch

from ops.common.locality import DieStripedPool, row_domains, sm_domain_table

device = torch.device("cuda", torch.cuda.current_device())
pool = DieStripedPool(device)              # die-striped memory, 8 MiB stripes
with pool:                                 # allocations of this block come from the pool
    x = torch.empty(8192, 7168, dtype=torch.bfloat16, device=device)
runs = row_domains(x)                      # [(first_row, end_row, domain), ...]
table = sm_domain_table(device)            # int32[256] CUDA tensor: SM id -> domain
del x
pool.close()
```

| Name | Result |
|---|---|
| `domain_count(device=None)` | Number of locality domains the device reports; 0 when the driver, the toolkit or the extension build does not provide the locality-domain API. |
| `locality_domains_supported(device=None)` | Whether the device reports two domains and its SM-to-domain table can be measured. |
| `sm_domain_list(device=None)` | The SM-to-domain table as a host tuple of 256 entries. |
| `sm_domain_table(device=None)` | The same table as a new int32 CUDA tensor of shape `(256,)` owned by the caller. |
| `DieStripedPool(device=None, stripe_bytes=8 << 20)` | A die-striped memory pool; context manager; `close()`, `stats() -> (segments, bytes)`, properties `device`, `stripe_bytes`, `closed`. |
| `stripe_info(t)` | `StripeInfo(base, stripe_bytes, start_domain)` of the die-striped segment that holds the first byte of `t`, else `None`. |
| `row_domains(t)` | Runs `(lo, hi, domain)` of consecutive rows of `t` whose first bytes lie on the same domain. |
| `pointer_domain(t, byte_offset=0)` | The domain the driver reports for one byte of `t`; -1 when the memory is not localized to one domain. |

Constants: `SM_TABLE_SIZE = 256`, `DEFAULT_STRIPE_BYTES = 8 << 20`, `MAX_STRIPE_BYTES = 1 << 40`.

### Per-die work queues

`ops.common.die_queue` is the work distribution of the die-local memory-bound operators (`ops.rmsnorm`,
`ops.elementwise`). They cut their work into tickets that lie inside one stripe of a die-striped tensor and keep one
ticket queue per domain; every CTA reads the domain of its SM from the SM-to-domain table, takes tickets of its own
domain first and then helps with the other domain's tickets. A tensor outside a die-striped segment forms a single
queue and runs the same kernels.

```python
import torch

from ops.common.die_queue import DieQueueWorkspace

workspace = DieQueueWorkspace(torch.device("cuda", 0))      # pass to ops.elementwise; ops.rmsnorm wraps one
no_domains = DieQueueWorkspace(0, sm_table=torch.zeros(256, dtype=torch.int32, device="cuda:0"))
```

| Name | Result |
|---|---|
| `DieQueueWorkspace(device=None, *, sm_table=None)` | Caller-owned claim counters and SM-to-domain table on one device; properties `device`, `sm_count`, `counters`, `sm_table`. `sm_table` defaults to a new `sm_domain_table(device)`; an all-zero table runs without domain preference. |

- The queues of a die-striped tensor follow its stripes: domain `d` holds the stripes `s` with
  `(s + start_domain) & 1 == d`. An elementwise output in a die-striped segment must start a multiple of 16 bytes
  after the segment base (`ValueError` otherwise); with a stripe that is not a multiple of 64 KiB it forms one queue.
- Kernels reset the workspace's counters before they return, so a workspace serves any number of launches on one
  stream and inside CUDA Graphs. Launches that may run concurrently on different streams need different workspaces.
  Construct workspaces outside CUDA Graph capture (the default table is copied to the device).

### C++/CUDA JIT

```python
from ops.common.jit import load_extension, target_arch

extension = load_extension(
    name="my_op",
    csrc=csrc_root,                        # the operator's csrc/ directory
    sources=["api/my_op_binding.cpp", "src/my_op.cu"],
    include_dirs=["api", "include"],
    device=x.device,
)
```

`target_arch(device=None)` returns `"100a"` or `"103a"`. `load_extension` builds the PyBind extension once per process
and architecture and returns the loaded module.

## Data contract

- Domains are numbered 0 and 1. In a die-striped segment the byte at address `a` lies on domain
  `(((a - base) // stripe_bytes) + start_domain) & 1`.
- `stripe_bytes` (1 to `2**40`) is rounded up to the allocation granularity of locality-domain memory; the pool's
  `stripe_bytes` property and `stripe_info` report the rounded value. Segment sizes are multiples of the granularity.
  The first segment of a pool starts on domain 0, and the start domain alternates from one segment of the pool to the
  next.
- Row `r` of `t` starts at `t.data_ptr() + r * t.stride(0) * t.element_size()`. `row_domains(t)` covers rows
  `[0, t.shape[0])` in order with alternating domains, and is `[(0, t.shape[0], None)]` when `t` has no placement: it
  does not lie in a live die-striped segment, it has no rows, or its row stride is zero. `t` needs at least one
  dimension.
- A tensor without placement is valid input for every operator; it is processed without locality. An all-zero SM
  table means "no domain information".
- SM table entry `i` is the domain of the SM with id `i`; ids without an SM read 0. SMs that the driver's split by
  locality domain leaves out are assigned to the domain from whose memory they load faster. Devices without two
  domains get an all-zero table.
- `pointer_domain` requires a CUDA tensor and `0 <= byte_offset <` the bytes the tensor spans.
- `device` is `None` (the current device), a `torch.device`, a device string or the index of a present CUDA device.
- Invalid arguments, including a device index outside `0 .. torch.cuda.device_count() - 1`, raise `TypeError` or
  `ValueError`. A device without two domains makes `DieStripedPool` raise `RuntimeError`.

## Runtime requirements

- SM100 (B200) and SM103 (B300) GPUs. Locality needs a device that reports two locality domains and a driver that
  implements the CUDA locality-domain API (CUDA 13.4 user-mode driver or newer); elsewhere `domain_count` is 0 and the
  operators run without locality.
- `ops.common.die_queue` needs `nvidia-cutlass-dsl[cu13]>=4.8.1` (the `msa-v2` extra); `locality` and `jit` do not.
- CUDA Toolkit 13.4 or newer (`nvcc`) and a host C++ compiler. Extensions are built on first use into
  `$TORCH_EXTENSIONS_DIR/minimax_msa/ops/<name>/` (default `~/.cache/torch_extensions`); the cache key covers the
  sources, the toolchain versions and the flags, so artifacts are never reused across toolchains. Processes that
  load the same extension at the same time, such as the ranks of one node, are serialized by the lock file
  `cpp_extension.load` keeps in the build directory: one builds, the others wait and load its result. Loading uses no
  `torch.distributed` communication, so any subset of ranks may make the first call at any time. A build that is
  killed while it holds the lock leaves `<build directory>/lock` behind; delete it before the next run. Read
  environment variables: `CUDA_HOME`, `CUDACXX`, `CXX`, `CC`, `TORCH_EXTENSIONS_DIR`, and `MM_SPARSE_TARGET_ARCH` for
  builds without a device. Pass the device of the input tensors to `load_extension` and `target_arch`.
- PyTorch with `torch.cuda.MemPool` and `torch.cuda.memory.CUDAPluggableAllocator`. Die-striped pools need the
  caching allocator's default locking: creating or entering a pool raises `RuntimeError` while the allocator setting
  `release_lock_on_cudamalloc:True` (`PYTORCH_CUDA_ALLOC_CONF`) is active.
- While a `DieStripedPool` is active, every allocation on its device comes from the pool: from the calling thread,
  from the autograd engine's threads that run the backward pass, and from any other thread, on every stream that is
  not capturing a CUDA graph. A capture keeps allocating from its graph's pool, so its tensors carry no placement.
  Only one pool can be active on a device; entering a pool while a pool is active on the same device raises
  `RuntimeError`. A pool can be entered again after its block ended.
- Freed blocks stay cached in the pool for later allocations inside it. `close()` (or garbage collection of the pool)
  returns the cached segments to the driver; segments that still hold live tensors stay valid and are returned once
  those tensors are freed and `torch.cuda.empty_cache()` runs. `close()` is not allowed inside the pool's `with`
  block. Returning a segment waits for the device's queued work.
- Pool memory is accessible from its own device only and cannot be shared with other processes through CUDA IPC.
- The SM table is measured once per device and process; the measurement synchronizes the device before each of its
  probe kernels and needs about 256 MiB of free device memory for a moment. A failed measurement, for example out of
  memory, raises `RuntimeError`, and the next call measures again; only a measured table or a device without domain
  information is remembered. `sm_domain_table` allocates and copies on every call; call it outside CUDA graph capture
  and keep the tensor in the object that uses it.

## Validation commands

```bash
python -m pytest tests/training/ops/common --ops-require-domains
```

On a GPU that does not report two locality domains, omit `--ops-require-domains`; the die-dependent checks are then
skipped.
