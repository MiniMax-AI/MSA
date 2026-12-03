# 训练算子共享组件

[English](README.md)

## 功能

`ops.common` 存放多个训练算子共用的部分：

- `ops.common.locality`：双 die Blackwell GPU 的 locality domain。CUDA 驱动把每个 die 报告为一个 locality
  domain，即一组 SM 加上挂在这些 SM 上的显存；SM 访问本 die 显存的代价更低。该模块测出每个 SM 所属的 domain，
  提供由调用方持有、各 segment 按固定条带宽度在两个 domain 之间交替的显存池，并报告该池中 tensor 的位置，
  使算子能在数据所在的 die 上处理数据。
- `ops.common.die_queue`：die 本地访存受限算子的按 domain 工作队列，以及调用方持有的 workspace。
- `ops.common.jit`：算子 C++/CUDA 扩展的构建与加载。

## 公开接口

### Locality domain

```python
import torch

from ops.common.locality import DieStripedPool, row_domains, sm_domain_table

device = torch.device("cuda", torch.cuda.current_device())
pool = DieStripedPool(device)              # 按 die 条带化的显存，条带 8 MiB
with pool:                                 # 该代码块内的分配来自显存池
    x = torch.empty(8192, 7168, dtype=torch.bfloat16, device=device)
runs = row_domains(x)                      # [(first_row, end_row, domain), ...]
table = sm_domain_table(device)            # int32[256] CUDA tensor：SM id -> domain
del x
pool.close()
```

| 名称 | 结果 |
|---|---|
| `domain_count(device=None)` | 设备报告的 locality domain 数；驱动、工具链或扩展构建不提供 locality-domain API 时为 0。 |
| `locality_domains_supported(device=None)` | 设备是否报告两个 domain 且其 SM-domain 表可以测出。 |
| `sm_domain_list(device=None)` | SM-domain 表，256 项的 host tuple。 |
| `sm_domain_table(device=None)` | 同一张表，形状 `(256,)` 的新 int32 CUDA tensor，归调用方所有。 |
| `DieStripedPool(device=None, stripe_bytes=8 << 20)` | 按 die 条带化的显存池；context manager；`close()`、`stats() -> (segments, bytes)`，属性 `device`、`stripe_bytes`、`closed`。 |
| `stripe_info(t)` | 包含 `t` 首字节的条带化 segment 的 `StripeInfo(base, stripe_bytes, start_domain)`，否则为 `None`。 |
| `row_domains(t)` | `t` 中首字节位于同一 domain 的连续行区间 `(lo, hi, domain)`。 |
| `pointer_domain(t, byte_offset=0)` | 驱动为 `t` 某一字节报告的 domain；显存不属于单个 domain 时为 -1。 |

常量：`SM_TABLE_SIZE = 256`、`DEFAULT_STRIPE_BYTES = 8 << 20`、`MAX_STRIPE_BYTES = 1 << 40`。

### 按 die 划分的工作队列

`ops.common.die_queue` 是 die 本地访存受限算子（`ops.rmsnorm`、`ops.elementwise`）的工作分配方式。算子把工作切成
位于 die 条带 tensor 某一条带内的 ticket，每个 domain 一条 ticket 队列；每个 CTA 通过 SM 到 domain 映射表得到所在
SM 的 domain，先取本 domain 的 ticket，再协助处理另一个 domain 的 ticket。不在 die 条带段内的 tensor 只有一条队列，
运行同一组 kernel。

```python
import torch

from ops.common.die_queue import DieQueueWorkspace

workspace = DieQueueWorkspace(torch.device("cuda", 0))      # 传给 ops.elementwise；ops.rmsnorm 内含一个
no_domains = DieQueueWorkspace(0, sm_table=torch.zeros(256, dtype=torch.int32, device="cuda:0"))
```

| 名称 | 结果 |
|---|---|
| `DieQueueWorkspace(device=None, *, sm_table=None)` | 调用方持有的领取计数器和 SM 到 domain 映射表，对应一个设备；属性 `device`、`sm_count`、`counters`、`sm_table`。`sm_table` 默认为新建的 `sm_domain_table(device)`；全零表表示不做 domain 优先。 |

- die 条带 tensor 的队列与其条带对应：domain `d` 持有满足 `(s + start_domain) & 1 == d` 的条带 `s`。位于 die
  条带段内的逐元素算子输出须从距段基址 16 字节整数倍处开始（否则抛出 `ValueError`）；条带大小不是 64 KiB 的倍数时
  只形成一条队列。
- kernel 返回前会把 workspace 的计数器复位，所以同一 workspace 可在一个 stream 上以及 CUDA Graph 中反复使用。
  可能在不同 stream 上并发的启动需要不同的 workspace。workspace 须在 CUDA Graph 捕获之外创建（默认映射表需要
  拷贝到设备）。

### C++/CUDA JIT

```python
from ops.common.jit import load_extension, target_arch

extension = load_extension(
    name="my_op",
    csrc=csrc_root,                        # 算子的 csrc/ 目录
    sources=["api/my_op_binding.cpp", "src/my_op.cu"],
    include_dirs=["api", "include"],
    device=x.device,
)
```

`target_arch(device=None)` 返回 `"100a"` 或 `"103a"`。`load_extension` 在每个进程内按架构只构建一次 PyBind
扩展并返回加载后的模块。

## 数据契约

- Domain 编号为 0 和 1。条带化 segment 中地址 `a` 处的字节位于 domain
  `(((a - base) // stripe_bytes) + start_domain) & 1`。
- `stripe_bytes`（1 到 `2**40`）向上取整到 locality-domain 显存的分配粒度；显存池的 `stripe_bytes` 属性与
  `stripe_info` 报告取整后的值。Segment 大小是分配粒度的整数倍。显存池的第一个 segment 从 domain 0 开始，
  之后每个 segment 的起始 domain 依次交替。
- `t` 的第 `r` 行起始于 `t.data_ptr() + r * t.stride(0) * t.element_size()`。`row_domains(t)` 按顺序覆盖行
  `[0, t.shape[0])`，相邻区间的 domain 交替；`t` 没有位置信息时（不在存活的条带化 segment 中、没有行或行
  stride 为 0）返回 `[(0, t.shape[0], None)]`。`t` 至少有一维。
- 没有位置信息的 tensor 对所有算子都是合法输入，按不感知 locality 的方式处理。全零的 SM 表表示“没有 domain
  信息”。
- SM 表第 `i` 项是 id 为 `i` 的 SM 所属的 domain；没有 SM 的 id 为 0。驱动按 locality domain 切分 SM 时未
  包含的 SM，归到从其显存读取更快的 domain。不具备两个 domain 的设备得到全零表。
- `pointer_domain` 要求 CUDA tensor，且 `0 <= byte_offset <` tensor 覆盖的字节数。
- `device` 为 `None`（当前设备）、`torch.device`、设备字符串或已存在 CUDA 设备的序号。
- 非法参数（包括超出 `0 .. torch.cuda.device_count() - 1` 的设备序号）抛出 `TypeError` 或 `ValueError`；设备不具备
  两个 domain 时 `DieStripedPool` 抛出 `RuntimeError`。

## 运行约束

- 支持 SM100（B200）与 SM103（B300）GPU。Locality 需要设备报告两个 locality domain，且驱动实现 CUDA
  locality-domain API（CUDA 13.4 用户态驱动或更新）；否则 `domain_count` 为 0，算子按不感知 locality 的方式运行。
- `ops.common.die_queue` 需要 `nvidia-cutlass-dsl[cu13]>=4.8.1`（`msa-v2` extra）；`locality` 与 `jit` 不需要。
- 需要 CUDA Toolkit 13.4 或更新（`nvcc`）以及 host C++ 编译器。扩展在首次使用时构建到
  `$TORCH_EXTENSIONS_DIR/minimax_msa/ops/<name>/`（默认 `~/.cache/torch_extensions`）；缓存 key 覆盖源码、
  工具链版本与编译选项，产物不跨工具链复用。同时加载同一扩展的多个进程（例如同一节点的各 rank）由
  `cpp_extension.load` 在构建目录中持有的锁文件串行化：一个进程构建，其余进程等待并加载其结果。加载不使用
  `torch.distributed` 通信，任意部分 rank 都可以在任意时刻进行首次调用。持有锁时被终止的构建会留下
  `<构建目录>/lock`，下次运行前须删除。读取的环境变量：`CUDA_HOME`、`CUDACXX`、`CXX`、`CC`、`TORCH_EXTENSIONS_DIR`，
  以及无设备构建时的 `MM_SPARSE_TARGET_ARCH`。调用 `load_extension` 与 `target_arch` 时传入输入 tensor 的设备。
- PyTorch 需提供 `torch.cuda.MemPool` 与 `torch.cuda.memory.CUDAPluggableAllocator`。按 die 条带化的显存池需要
  caching allocator 的默认加锁方式：分配器设置 `release_lock_on_cudamalloc:True`（`PYTORCH_CUDA_ALLOC_CONF`）生效时，
  创建或进入显存池会抛出 `RuntimeError`。
- `DieStripedPool` 处于激活状态时，其设备上的所有分配都来自该显存池：调用线程、执行反向的 autograd 引擎线程
  以及其他任何线程，在所有未进行 CUDA graph capture 的 stream 上。Capture 继续从其 graph 的显存池分配，
  因此 capture 中分配的 tensor 没有位置信息。同一设备上只能有一个激活的显存池；同一设备已有激活的显存池时
  再进入任何显存池都会抛出 `RuntimeError`。代码块结束后，显存池可以再次进入。
- 释放的 block 缓存在显存池中，供池内后续分配复用。`close()`（或显存池被垃圾回收）把缓存的 segment 交还驱动；
  仍持有存活 tensor 的 segment 保持有效，在这些 tensor 释放且 `torch.cuda.empty_cache()` 执行后交还。
  不允许在显存池的 `with` 代码块内调用 `close()`。交还 segment 前会等待设备上已排队的工作完成。
- 显存池的显存只能由所属设备访问，不能通过 CUDA IPC 与其他进程共享。
- SM 表在每个进程内对每个设备只测一次；测量在每个探测 kernel 之前同步设备，并短暂需要约 256 MiB 空闲显存。
  测量失败（例如显存不足）时抛出 `RuntimeError`，下次调用重新测量；只记住测得的表或“设备没有 domain 信息”。
  `sm_domain_table` 每次调用都会分配并拷贝；在 CUDA graph capture 之外调用，并把 tensor 保存在使用它的对象中。

## 验证命令

```bash
python -m pytest tests/training/ops/common --ops-require-domains
```

在不报告两个 locality domain 的 GPU 上去掉 `--ops-require-domains`，依赖 die 的检查会被跳过。
