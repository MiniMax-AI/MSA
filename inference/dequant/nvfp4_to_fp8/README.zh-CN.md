# NVFP4 to E4M3 dequantization

[English](README.md)

## 功能

该模块提供通用 dense NVFP4 转 E4M3，以及仅转换 paged sparse decode 所选
`(physical_page, kv_head)` 的融合 K/V 路径。

## 公开接口

```python
from inference.dequant import (
    SparsePagedNvfp4ToFp8Wrapper,
    dequantize_nvfp4_to_fp8,
)
```

Dense 接口处理任意 `[..., 64]` packed E2M1 输入。Sparse wrapper 使用
`plan()` 接收 TopK 与 page-table metadata，使用 `run()` 转换每层 K/V 数据。

## 数据契约

- Head dim 固定为 128，scale group 固定为 16。
- NVFP4 数据与 E4M3 scale 均为线性、非 swizzle GMEM 布局。
- Sparse TopK 为有效前缀、`-1` 后缀，最后一个有效项必须为 local page。
- Sparse 接口只转换 TopK 选中的 `(physical_page, kv_head)`，并返回可供下游
  paged attention 使用的 compact K/V cache、block table 和 sequence lengths。

## 运行约束

支持 SM100、SM103 和 SM107。要求 CUDA Toolkit 13.4 或更高版本；SM107 运行验证使用 13.5。
SM100/SM103 使用 QMUL4；SM107 使用 FP16 fallback，并饱和舍入到 E4M3。转换本身不使用 CuTe DSL。
SM107 要求支持在该设备上执行、且 C++ JIT 接受 `TORCH_CUDA_ARCH_LIST=10.7a` 的 CUDA 版
PyTorch（上游 PyTorch 2.14+，或具有相同支持的厂商构建），以及兼容的 R615 或更新版本 NVIDIA driver。
完整推理路径的依赖见 [SM107 要求](../../../README.zh-CN.md#sm107-rubin)。
转换支持 SM107 不代表所有下游 attention backend 都支持该设备。
`plan()` 必须在 CUDA Graph capture 外执行；capture 期间 `run()` 必须使用预分配输出。
