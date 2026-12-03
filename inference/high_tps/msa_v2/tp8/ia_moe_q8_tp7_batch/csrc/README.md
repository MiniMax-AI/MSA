# Sources of the Multi-Request TP7 Layer Stack

[简体中文](README.zh-CN.md)

The CUDA / C++ sources of [`ia_moe_q8_tp7_batch`](../README.md). Users need nothing from this directory; it describes
how the sources are laid out, how the extensions are built from them and where the protocol between the kernels and
the ranks is written down.

The router multiplies BF16 activations by BF16 gate weights and accumulates logits in FP32.
Each NVFP4 expert uses a static FC2 input scale, `down_input_global[e]`, from
`experts.{e}.w2.input_global_scale`. Map each checkpoint placeholder of 1.0 to 16 when preparing this vector.
MSA uses the supplied per-expert vector directly. Planning rejects non-positive or non-finite scales and scales
whose FP32 reciprocals are non-finite.
The indexer scales each block maximum by `1/sqrt(128) * log2(e)` in FP32, clamps it to the finite FP16 range
and rounds to FP16 for ranking. Equal scores favor the lower block ID.
Attention stores split output vectors in BF16 and merges them in FP32 using FP32 log-sum-exp (LSE) statistics.

## Source layout

`csrc/` holds one op root per responsibility, each with the repository's `api` / `src` / `include/sm103` split:

- `common/`: the host API (`api/`), the ABI headers every kernel and the host share (`include/sm103/`) and the
  shared units (`src/`): the weight packers and the CUDA IPC of the slab, which the plan extension builds, and the
  instances' range report `segment_info.cu`, which every kernel extension builds.
- `moe/`, `attn/`, `idx/`: the kernel roots, one per layer kernel (MoE, TP7 attention, rank-0 index). They hold the
  whole-range instances (every B = 2 .. 64), the tolerance reference of the segments.
- `<kernel>_<segment>/` (`moe_b2_4` .. `moe_b33_64`, `attn_*`, `idx_*` alike): one copy of a kernel root per
  request-count segment (B = 2..4, 5..8, 9..16, 17..32, 33..64), specialized for its range. Each holds its own
  `include/sm103/segment.h` naming its segment.

An instance learns its range from `segment.h` (`segments.h` defines the segments): a segment's extension lists its
three segment roots before `common/` on the include path, so its translation units find the segment's `segment.h`;
the whole-range extension finds `common/include/sm103/segment.h` (every B). A kernel instance traps on a call outside
its range. `../segments.py` is the host's copy of the segment table.

A segment copy starts from its kernel root and differs from it where its range allows: tests of N folded against the
segment's bounds, the work split and pipeline policy of its B, and, in the MoE copies, counter lines 96..127 of their
own (each copy lists them in its `moe_expert_major.cuh`). Where a copy computes differently from its root, the numerics
paragraph of [`../README.md`](../README.md) says how. The files that are byte-identical in all six roots of a kernel are
kept once, in `common/`; the index kernel's weight page packer, which only the plan extension builds, is kept once in
`idx/src/`. A fix to a block that the root and copies share is made in the root and the same change applied to every
copy holding that block; a block of one copy is fixed in that copy; the segment's precision cells cover each copy.

The extensions (`../../_build.py`): the plan extension `ia_moe_q8_tp7_batch` (`common/api` plan parts, the weight
packers and the IPC helpers; no layer kernel), the whole-range kernel extension `ia_moe_q8_tp7_batch_full` (the kernel
roots) and one kernel extension per segment `ia_moe_q8_tp7_batch_<segment>` (its copies). A kernel extension binds the
layout constants, `segment_range`, `kernels_init` and the three launches (`common/api/api_kernels.cpp`) over its
instances, and holds the range report `common/src/segment_info.cu`.

## C entry points

`common/include/sm103/kernel_entry.h` declares every C entry point between the host API and the units that define it
(the kernel instances, the packers, the IPC helpers) with the init return codes (0 ready, -2 device / attribute /
occupancy query failure, -4 the persistent grid cannot be co-resident). Every kernel extension defines the same
unmangled names; PyTorch loads each extension with `RTLD_LOCAL`, so the names of one extension never resolve to
another's. A process that loads two extensions of this module must keep that mode.

## Name prefixes

| Prefix | Meaning |
| --- | --- |
| `m3batch` | the batch layout: request table, paged-cache addressing, slab slots, segments (`batch_layout.h`, `request_table.h`, `slot_layout.h`, `segments.h`) |
| `m3ia` | the attention side: IA arena, `MegaArgs` (attention and index kernel arguments), unit page geometry `unit_geom` (`ia_m3_abi.h`, `ia_unit_layout.h`) |
| `m3moe`, `moeb` | the MoE side: MoE arena, `MoeArgsMx`, the expert-major kernel `moeb` (`moe_m3_abi.h`) |
| `m3idxb` | the rank-0 multi-request index kernel: private arena, launch blob (`indexer_batch_abi.h`, `indexer_batch_launch.h`) |
| `tp7m` | the multi-request TP7 attention kernel (`attn*/`) |
| `tp7b` | this module's host API and C entry points (`common/api`, `kernel_entry.h`) |
| `indexer_batch_`, `indexer_ia_`, `indexer_tc_` | the index kernel's multi-request stages, the index arithmetic shared with the single-request stack, and its tensor core units |

## Where the protocol is documented

The kernels of a layer (rank 0: index and MoE; ranks 1..7: attention and MoE) and the eight ranks synchronize through
words in the slab; the rules live next to the definitions:

| Topic | Place |
| --- | --- |
| request table, its two parities, the derived per-request quantities | `common/include/sm103/request_table.h` |
| tokens per request, paged pools and block slots | `common/include/sm103/batch_layout.h` |
| slab, layer slots, control-page words (panel barrier, publication ticket, ACKs) | `common/include/sm103/slot_layout.h` |
| IA arena counter lines and per-call arrival counts | `common/include/sm103/ia_m3_abi.h`, "counter lines" |
| epochs and use counts per request count; launch order of the PDL chain (attention or index -> MoE -> next layer) | `common/include/sm103/ia_m3_abi.h`, "the IA arena" ("Epochs and use counts", "Launch order") |
| selection records, ACK and publication (rank 0 -> ranks 1..7 -> rank 0) | `common/include/sm103/ia_m3_abi.h`, "Selection records, ACK and publication" |
| region formats and the attention owner geometry | `common/include/sm103/ia_m3_abi.h`, "region formats", "attention owner geometry" |
| launch flags of the attention kernel | `common/include/sm103/ia_m3_abi.h`, "IA launch flags" |
| MoE arena and its counter lines (0..31 per call, 64..95 word arrays, 96..127 per segment copy) | `common/include/sm103/moe_m3_abi.h`; each MoE copy's `include/sm103/moe_expert_major.cuh` lists its lines 96..127 |
| the next layer's input: MoE all-gather packets and NORM stamps | `common/include/sm103/moe_packet_input.cuh` |
| index kernel: private arena and claim words; launch blob and work flags | `common/include/sm103/indexer_batch_abi.h`, `common/include/sm103/indexer_batch_launch.h` |
| segments and the range of an instance | `common/include/sm103/segments.h`, `segment.h`, `../segments.py` |
| argument blobs that cross extensions as raw bytes (`MegaArgs`, `MoeArgsMx`, `IndexerBatchLaunch`) | their offset `static_assert`s in the ABI headers; `common/api/api_common.h` (`blob_of`) |
| tensor core unit pages and tables of the attention projections | `common/include/sm103/ia_unit_layout.h` |

## Development conventions

For contributors. The multi-request decode stack of `inference/high_tps/msa_v2/tp8` (`ia_moe_q8_tp7_batch`,
`dspark_draft_tp8_batch`, `head_verify_q8_tp8_batch`; K, D, H below) keeps these exceptions to the repository rules:

- **SM103 only.** The sources compile for `sm_103a` only and have no SM100 implementation; B200 is not validated.
- **Layout.** K's C++ tree is the one described above: op roots `common/`, kernel roots `moe/`, `attn/`, `idx/` and one
  copy per request-count segment (`<kernel>_<segment>/`), each with flat `api/`, `src/`, `include/sm103/`. A file
  identical in all six roots of a kernel is kept once in `common/`.
- **Formatting.** In the `csrc/` of K, D, H and in `tests/inference/high_tps/msa_v2/tp8/ia_moe_q8_tp7_batch/csrc`,
  only changed hunks go through `.clang-format`.
- **Names.** K's symbol prefixes (`m3batch`, `m3ia`, `m3moe`, `moeb`, `m3idxb`, `tp7m`, `tp7b`) and file names stay.
  The tests (`tp7_batch_*`, `test_tp7_batch_*`, `test_dspark_draft_tp8_batch.py`, `test_head_verify_q8_tp8_batch.py`
  under `tests/inference/high_tps/msa_v2`) and benchmarks (`benchmarks/inference/high_tps/msa_v2/benchmark_tp7_batch_*`)
  stay flat; `tests/inference/high_tps/msa_v2/tp7_batch_validation.py` is the integrated validation.
- **Code placement.** The speed of the segments `idx_b9_16`, `idx_b2_4` and `attn_b33_64` depends on how CUDA 13.4
  places their code (marked in the sources); measure them again after a rename or a compiler upgrade.
- **Test hooks.** `MegaArgs::trace`, `MoeArgsMx::trace` and `MoeArgsMx::delay_ns` let the tests record phase stamps
  and delay predecessors; the host API passes null / 0. The dense-FFN MoE kernel stores each call's FP32
  activations h in the MoE arena, where the staged MoE reference of the tests reads them.
- **Shared copies.** These files stay byte-identical with their source package (no file header, comments unchanged),
  and a fix goes to every copy:
  - `common/include/sm103/indexer_ia_m3_{sync,quant}.cuh` and `indexer_ia_layer_numerics*.cuh`: `tp8/ia_moe_q8_tp7`;
  - `common/src/moe_ipc.cu`: `tp8/ia_moe_q8_{tp7,dcp8,tp8}`;
  - the `attn*/include/sm103/ia_m3_{ring,quant}.cuh` and `moe*/include/sm103/moe_m3_{mma,quant,ring,sync}.cuh` that
    equal `tp16/ia_moe_q8_stack` and `tp8/ia_moe_q8_{dcp8,tp7,tp8}`;
  - D's and H's `csrc/src/m3_ipc.cu`, identical to each other.

  `common/src/moe_pack.cu` is byte-identical to the single-request TP7 packer. K's
  `interface.py` uses private helpers of `tp8/ia_moe_q8_tp7/interface.py`.
