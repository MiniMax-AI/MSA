# High-TPS decode tests (16 and 8 ranks)

[简体中文](README.zh-CN.md)

Tests for `inference.high_tps.msa_v2`: the seventeen decode modules of the M4 model (MXFP8 attention, dense
FFN and shared expert; NVFP4 routed experts in the sparse layers) and the decode runtime, in both topologies: TP16 on
16 GPUs and DCP8 + TP8 on one node of 8 GPUs. The served model, the decode steps and the module map are defined in
`inference/high_tps/msa_v2/E2E_DEFINITIONS.md`. The 16-rank kernels are developed and validated on GB300 (SM103,
16 GPUs as 4 nodes x 4 GPUs joined by an IMEX fabric), the 8-rank kernels on one node of 8 B300 GPUs (SM103);
B200 / SM100 is not validated. The distributed tests therefore run only when every rank sits on an SM103 device.

## What the tests do

The TP16 tests run inside a 16-rank `torch.distributed` job, one pytest process per GPU, and carry the
`high_tps_perf` marker. The 8-rank GPU tests (`*_tp8*.py` with the same marker) run inside an 8-rank job on one
node. The `*_pack.py` tests and the CPU tests of the 8-rank runtime run on the CPU in a single process.

### Module timing and consistency tests (`*_tp16_perf.py`)

- `test_indexer_attention_tp16_perf.py`: for every history length `P` in
  `{0, 2047, 2048, 4096, 8191, 16384, 20479, 196608}` (cache capacity `P + 15`), every
  rank plans eight independent synthetic weight sets, each paired with its own decode-step
  inputs and KV cache, runs each set once eagerly and checks the outputs, then measures
  two metrics (see "Output"): the headline is the steady-state per-call latency of one
  CUDA graph holding 128 consecutive `run()` calls that rotate over the eight weight /
  cache sets (call `i` uses set `i % 8`); the secondary metric is the per-launch time of
  round-robin replays of single-call graphs. Rank 0 prints absolute microseconds per `P`.
- `test_indexer_attention_q1_tp16_perf.py`: the same procedure for the single-token Indexer +
  Attention layer (`inference.high_tps.msa_v2.tp16.indexer_attention_q1`, [1, 7168] inputs, one cache
  row appended per call) over the same `P` values plus the indexer's kernel-image boundaries
  (4863 / 4864, 9727 / 9728, 19455 / 19456, 65519 / 65520). Eager-only checks add the captured
  launch graph of one `run()`, the force-window edges, a fixture of exactly tied index scores,
  and `test_indexer_attention_draft_step_multiwave_image_short_rows`: one plan at cache
  capacity 33039 (`past_max` 33024, the multi-wave indexer image) runs the device-tensor form
  of `past` at `P` in {2048, 4096, 8192, 12288, 16384, 18432, 19455, 19456, 20480} under a 180 s
  per-`P` deadline, and its outputs must equal the int-form call of the same `P` bitwise.
- `test_moe_mxfp8_q1_tp16_perf.py`: the same procedure for the single-token MoE layer
  (`inference.high_tps.msa_v2.tp16.moe_mxfp8_q1`, [1, 7168] inputs), once per fixture case: Gaussian inputs and
  weights, an all-zero token row, gate / up scales four times larger (activation clamps active), a token row
  scaled by 2^-40, every fourth MXFP8 weight group zero, four experts forced by the selection bias, an exact
  routing tie between two byte-identical experts (the smaller id must win), and a 2^41 spike in the input row
  next to saturated weight codes and the smallest scale byte; the designed routes of the last three cases are
  checked against `route_ids`.
- `test_moe_mxfp8_q8_tp16_perf.py`: the same procedure for the eight-token MoE layer (`inference.high_tps.msa_v2.tp16.moe_mxfp8_q8`,
  [8, 7168] inputs; eight weight sets rotate), once per fixture case: Gaussian inputs and weights, an all-zero token
  row (its `hidden_states` row must be zero), gate / up scales four times larger (activation clamps active), a token
  row scaled by 2^-40, every fourth MXFP8 weight group zero, four experts selected by every token, an exact routing
  tie that the smaller expert id must win, and saturated E4M3 codes with the smallest scale byte and a 2^41 input
  spike; the designed cases check `route_ids` against the design, and every case checks that `run()` rejects a plan
  receipt of another weight page format and a 16-byte misaligned output view before any launch. Its calls use the
  plain launch form (`programmatic=False`): one MoE call follows another directly on the stream here, while the
  module's default launch form is meant for the attention node of the same layer.
- `test_dense_attention_q8_tp16_perf.py`: the same procedure as the Indexer + Attention test for the
  dense attention layer (`inference.high_tps.msa_v2.tp16.dense_attention_q8`, [8, 7168] inputs, a K and a V
  cache replica per rank), over the same history lengths plus 37880 / 37881 (the boundary between the
  two attention bodies); `xq` / `xq_scales` are checked byte-identical across ranks as well, and the
  device-readable `past` form (int32 `[1]` tensor + `past_max`) must reproduce the int form's outputs
  and caches byte-identically at every history length.
- `test_dense_attention_q1_tp16_perf.py`: the same procedure for the single-token dense attention layer
  (`inference.high_tps.msa_v2.tp16.dense_attention_q1`, [1, 7168] inputs, one K and one V cache row appended per call) over the
  indexer-attention history lengths plus 37887 / 37888 (the boundary between the two attention bodies of the single-token
  kernel); `xq` / `xq_scales` are checked byte-identical across ranks, and the device-readable `past` form must reproduce
  the int form's outputs and caches byte-identically at every history length.
- `test_dense_mlp_q8_tp16_perf.py`: the same procedure as the eight-token MoE test for the dense MLP layer
  (`inference.high_tps.msa_v2.tp16.dense_mlp_q8`, [8, 7168] inputs), once per fixture case: Gaussian inputs and weights, an
  all-zero token row, gate / up scales four times larger (activation clamps active), a token row scaled by
  2^-40, and every fourth MXFP8 weight group zero.
- `test_dense_mlp_q1_tp16_perf.py`: the same procedure as the dense MLP test for the single-token dense MLP layer
  (`inference.high_tps.msa_v2.tp16.dense_mlp_q1`, [1, 7168] inputs), once per fixture case on the one row.
- `test_head_verify_q8_tp16_perf.py`: the same procedure for the verify-step head (`inference.high_tps.msa_v2.head_verify_q8`,
  [8, 7168] inputs plus the eight draft tokens and the accept override; eight lm_head shards rotate), once per
  fixture case. The cases plant lm_head rows so that the argmax of a row is known (every row planted with four
  accepted drafts; no accepted draft; every draft accepted; exact logit ties where the smaller id must win;
  natural logits; the accept override 8 and 3; an all-zero row next to a row scaled by 2^-40), and the test checks
  `target_predict` / `top_logit` against the plants, `accept_len` against the accept rule on the kernel's own ids,
  and `hidden_norm` against a BF16 RMSNorm reference within one BF16 rounding step.
- `test_head_draft_q1_tp16_perf.py`: the same procedure for the one-row head (`inference.high_tps.msa_v2.tp16.head_draft_q1`,
  [8, 7168] input rows, the zero residual row and the int32 device word `row_sel`; eight lm_head shards rotate), once
  per fixture case. The cases plant lm_head rows so that the argmax of every input row is known (every row planted
  with `row_sel = 1 + seed mod 8`, `row_sel = 8` and `row_sel = 1`; exact logit ties where the smaller id must win;
  natural logits; an all-zero selected row next to a row scaled by 2^-40), and the test checks `token` / `top_logit`
  against the plants of the selected row and `hidden_norm` against a BF16 RMSNorm reference within one BF16 rounding
  step; every case sweeps `row_sel` over the eight rows through the device word (eager call and captured graph replayed
  with the word changed). A second test replays one planned state 1024 times in a row (a graph of 1024 calls, a one-call
  graph replayed 1024 times) and requires the outputs byte-identical to the eager call.
- `test_nextn_glue_q8_tp16_perf.py`: the same procedure for the NextN glue (`inference.high_tps.msa_v2.tp16.nextn_glue_q8`,
  int32 [8] ids, [8, 7168] hidden rows and int64 [8] positions; eight eh_proj slices rotate, the embedding table and
  the two Gemma weights are shared), once per fixture case at two table sizes (200064 and 4096 rows): the Gaussian
  fixture; the first / last table rows and repeated ids; two rows at position 0; an all-zero hidden row next to a
  row scaled by 2^-40; `1 + gamma` exactly zero on every seventh / eleventh channel. `h` is checked against an FP32
  torch reference of the same computation: every element equal to the reference or one of its two BF16 neighbours,
  or within 2^-10 of its row's RMS; the number of non-identical elements is printed.
- `test_nextn_glue_q1_tp16_perf.py`: the same procedure for the single-row NextN glue
  (`inference.high_tps.msa_v2.tp16.nextn_glue_q1`, int32 [1] id, [1, 7168] hidden row and int64 [1] position; eight eh_proj
  slices rotate, the embedding table and the two Gemma weights are shared), once per fixture case at the two table
  sizes on the one row: the Gaussian fixture; the last table row as the id; the row at position 0; an all-zero hidden
  row; `1 + gamma` exactly zero on every seventh / eleventh channel. `h` is checked against the same FP32 torch
  reference and band.

### Weight-page layout tests (`*_pack.py`, CPU only)

- `test_dense_attention_q1_pack.py`: the lossless weight-page layout that `plan()` of
  the single-token dense attention applies to the Q / K / V projection rows and to the output projection
  (`common.mxfp8_page_payload_source` / `mxfp8_page_scale_source`): the payload map is a bijection of the weight bytes,
  packing and unpacking round-trip every payload and scale byte, every page byte holds the element the kernel's fragment
  formula addresses, and the page families have the module's sizes.
- `test_dense_mlp_q1_pack.py`: the weight-page layouts of the single-token dense MLP (gate / up tiles of eight gate
  and the same eight up channels, 32-row down pages, scale bytes stored as the exact BF16 bit patterns of their powers of
  two): bijection, byte round trip, the exactness and injectivity of the scale encoding, the fragment formula, and the
  page-family sizes.
- `test_head_draft_q1_pack.py`: the lossless weight-page layout that `plan()` of the
  one-row head applies to the lm_head shard (`common.head_draft_page_source_blocks`): the block map is a bijection of the
  12504 x 7168 shard's 16-byte blocks, packing and unpacking by the map round-trip every byte, and every `ldmatrix.x4`
  register the kernel loads (base tiles and four-row tail tasks) holds the tensor-core A fragment of the expected rows
  and K.
- `test_nextn_glue_q8_pack.py`: the lossless weight-page layout that
  `plan()` of the NextN glue applies to the eh_proj slice (`common.nextn_glue_page_source_index`): the index map is a
  bijection of the 448 x 14336 elements, packing and unpacking by the map round-trip every byte, and each 32-byte
  vector the kernel loads holds the tensor-core A fragment of the expected rows and K.
- `test_nextn_glue_q1_pack.py`: the weight-page layout of the single-row NextN glue
  (`common.nextn_glue_draft_page_source_index`; pages of 16 rows x 448 K): bijection, byte round trip, and each
  16-byte vector the kernel loads holds the tensor-core A fragment of the expected rows and K.

### Stack, draft and runtime tests

- `test_ia_moe_q8_stack_tp16.py`: the eight-token sparse-layer stack (`inference.high_tps.msa_v2.tp16.ia_moe_q8_stack`)
  with MXFP8 routed experts against its layer-by-layer composition. Every check runs the same layers twice from
  identical inputs and caches: once as `indexer_attention` followed by `moe_mxfp8_q8` for every layer (each MoE under
  its default programmatic launch, the index-lookahead residual ring carried between the layers as the decode step
  carries it) and once as one stack call. The last layer's outputs, every ring slot, every capture row `aux` and every
  layer's in-place caches must be byte-identical on every rank. Both lookahead sources are covered (`attn`: the ring
  carries each layer's attention residual; `ffn`: it carries each layer's MoE `residual_out`, and the capture rows
  receive the residual stream after the listed layers). The history lengths cover every rank-0 indexer image; further
  checks cover the lookahead-off form, per-layer lookahead patterns, CUDA-graph replay and the device-tensor form of
  `past`.
- `test_ia_moe_q1_stack_tp16.py`: the same comparison for the single-token stack
  (`inference.high_tps.msa_v2.tp16.ia_moe_q1_stack`) with MXFP8 routed experts against `indexer_attention_q1` followed by
  `moe_mxfp8_q1` for every layer: the last layer's outputs, every ring slot and every layer's in-place caches
  byte-identical on every rank, over history lengths covering every rank-0 indexer image, the lookahead-off form,
  per-layer lookahead flags, CUDA-graph replay and the device-tensor form of `past`.
- `test_ia_moe_q8_stack_nvfp4_tp16.py` with `moe_nvfp4_reference.py`: sparse layers with NVFP4 routed experts in the
  eight-token stack (`inference.high_tps.msa_v2.tp16.ia_moe_q8_stack`). Each case plans a stack whose last layer has NVFP4
  routed experts, runs its calls once eagerly and once as CUDA-graph replays from the same ring and caches, and checks
  the last layer's MoE half of every call against the torch reference evaluated on that layer's own inputs (the stack's
  `attn_out` and the layer's attention residual): `residual_out` and `route_ids` exact; `hidden_states` and `output`
  within 8 BF16 units in the last place of their addends per element, at most one element in a thousand more than one
  unit apart and a per-row relative L2 error of at most 2 x 10^-3; identical outputs on all ranks; the graph replay
  byte-identical to the eager call. The cases: one NVFP4 layer at history lengths 2048 and 65520; MXFP8 and NVFP4
  layers alternating in one four-layer call with lookahead distance 2 at 2048 and 19456; the served model's chain
  under the runtime's lookahead source `ffn` (a dense-FFN-form layer followed by three NVFP4 layers, lookahead distance
  2 over the ring of MoE `residual_out` rows) at 2048 and 19456; and two consecutive calls of one planned two-layer
  NVFP4 stack with different inputs at histories 2048 and 2053. The reference evaluates the documented NVFP4 operations
  (the per-token and per-expert quantization, FP32 gate / up, the BF16 rounding of `h`, the FP32 sum of the rank
  partials, the FP32 combine) with exact sums rounded to FP32, so the kernel differs from it only through its FP32
  accumulation order.
- `test_ia_moe_q1_stack_nvfp4_tp16.py`: the same cases and checks for the single-token stack
  (`inference.high_tps.msa_v2.tp16.ia_moe_q1_stack`); its two consecutive calls are the decode steps at histories 2048 and
  2049.
- `test_ia_moe_q8_dcp8_tp8.py` with `ia_moe_q8_dcp8_reference.py` and `ia_moe_q8_dcp8_inspection.py` (8 ranks): the
  DCP8 + TP8 sparse-layer stack (`inference.high_tps.msa_v2.tp8.ia_moe_q8_dcp8`) against an independent torch reference
  (FP32 / FP64 on the same quantized weights). Two planned stacks (lookahead source `attn`: an NVFP4 layer and a
  dense-FFN layer in its four-expert MXFP8 form; source `ffn`: a dense-FFN layer without lookahead and two NVFP4 layers,
  with capture rows) run one or two consecutive verify steps per case, and every layer of every call is checked on every
  rank on that layer's own inputs. The per-layer selection and intermediates are read from the rank's arenas by a
  host-only test extension (`_ia_moe_q8_dcp8_inspection.cpp`, built from the module's ABI headers; the arena of a layer
  is the one named by the argument blob the module launched the layer with). Index half: the index input image bitwise
  against the MXFP8 rule, the index projection rows against the exact projection (a one-unit BF16 difference only at a
  certified rounding midpoint), the Q records bitwise against the NVFP4 codec of the kernel's projection rows, and the
  selection records exactly equal to the selection computed from that Q image and the index cache (top-128 under (key
  descending, block id ascending) with the forced window, or every visible block in the dense branch), the union of the
  ranks' slot lists included; the step's raw index K rows and the owner's compressed block bitwise. Attention half: the
  attention row within a relative L2 error of 3% of the exact-softmax golden and 0.3% of the emulation of the kernel's
  item numerics (which rounds every rank's output projection partial to BF16, as the reduce-scatter records carry it),
  the step's K rows at most 8 elements per layer one E4M3 code off the golden; then stage by stage on the kernel's own
  intermediates, so that a defect confined to one token and one head group fails where it happens: the Q all-gather
  rows, every item's BF16 output and log2-sum-exp against the exact item on the kernel's Q and K rows, the COMBINE
  output image against the exact merge of the kernel's items, the output projection partial against the exact product of
  the kernel's O image with Wo (each element certified as the rounding of a value within an FP32 band of the exact one),
  and the owner's sum of the reduce-scatter records bitwise. MoE half, in two levels: the kernel's norm statistic within
  8 FP32 ulps and its expert activations within 3 BF16 units of the exact ones, then the hidden rows (all-gather packets
  of every layer, the tensors of the last one) against the reference on the kernel's own statistic and activations
  within the thresholds of the NVFP4 stack test above; `residual_out` and `route_ids` exact. Every other cache row is
  untouched. The histories cover the dense branch (0, 2040), its threshold (2041, 2048), the block / rank / local slot
  boundaries at 4092 and 131068, and 65528, 131070 (random scores: the selection by score at 128K), 131072 and 1048572
  (a rank's slots selected in two halves), with tied and all-zero index caches (each cutting a group of equal keys at
  the 128th block) and the forced windows (1, 9), (0, 1), (3, 5) and (64, 64). A last test fails `plan()` on one rank (a
  misshapen tensor on rank 3) and checks that every rank raises together, then plans, runs and closes on the same group.
- `test_dspark_draft_tp16.py` with `dspark_reference.py`: the DSpark draft (`inference.high_tps.msa_v2.tp16.dspark_draft`)
  against an independent PyTorch reference of the draft model (`dspark_reference.py`): the draft outputs and logits
  within a fixed tolerance, the draft ids exactly wherever the reference's top-2 margin is safe, agreement between the
  `commit` + `draft` calls and the device-resident `run_step`, identical results on all 16 ranks and across repeated
  runs.
- `test_runtime_step_control.py`: the runtime's device step control (embedding gather and control words) against a
  Python mirror of the same rules on at least 1000 random sets of control words.
- `test_runtime_weights.py`: the preshard reader (`PreshardedWeights`: the NVFP4 routed-expert shards of the sparse
  layers, the dense-FFN files and the rejection of a `moe.*` file lacking a key), the expansion of the dense FFN of
  layers 0..3 into MoE experts, the prefill chunk schedule, the draft configuration and checkpoint reader
  (`DraftConfig`, `DraftCheckpoint`), the defaults and validation of the runtime configurations (`ModelConfig`,
  `EngineConfig`, `GenerationConfig`) and the rotary tables.
- `test_runtime_tp16.py` with `runtime_reference.py`: the plain mode of `DecodeEngine` on a synthetic four-layer model
  (two dense-FFN layers, two sparse layers with NVFP4 routed experts) against a host-driven decode over a separately
  planned `ia_moe_q1_stack` and `head_draft_q1`, covering partial bursts, a stop token, a second request on the same
  engine, determinism and 16-rank identity.
- `test_runtime_mtp_tp16.py` with `runtime_reference.py`: the MTP mode on a synthetic six-layer model (two dense-FFN
  layers, four sparse layers with NVFP4 routed experts) against a host-driven speculative decode over separately
  planned `ia_moe_q8_stack`, `head_verify_q8` and `dspark_draft`, covering every prefill shape, forced accept lengths
  1..8, a stop token, a second request, determinism and 16-rank identity.

### 8-rank tests (`*_tp8*.py`)

- `test_ia_moe_q8_dcp8_tp8.py`: the 8-rank sparse-layer stack (`inference.high_tps.msa_v2.tp8.ia_moe_q8_dcp8`) against a
  torch reference, covering the long-context sparse path (the block selection merged across the ranks) and the MoE
  half: the selected index blocks of every token equal to the reference's set exactly, and the attention and MoE
  outputs within the tolerances the test documents.
- `test_head_verify_q8_tp8_perf.py`: the verify head's 8-rank class (`HeadVerifyDecodeTp8Wrapper`, 25008 lm_head rows
  per rank). Every fixture case of the 16-rank test runs here, plus a case that plants every row near the top of a
  shard and ties ids at the shard edges (the last id of one rank against the first of the next, the last two ids of
  the vocabulary). The checks of the 16-rank test apply, and every case is also compared with a torch reference of the
  argmax computed from the kernel's own normalized rows: the kernel's pick must be within two BF16 units of the
  reference maximum, and equal to the reference id wherever the reference's margin over the runner-up exceeds that.
  The timing metrics are those of the 16-rank test.
- `test_dspark_draft_tp8.py` with `dspark_reference.py`: the 8-rank draft (`inference.high_tps.msa_v2.tp8.dspark_draft_tp8`)
  against the PyTorch reference split eight ways, with the checks of `test_dspark_draft_tp16.py`: the committed
  context K / V, the final-normed rows and the markov picks against the reference, the device-resident step
  bit-identical to the host-driven `commit` + `draft`, byte-identical outputs on all 8 ranks and bitwise reproducible
  repeated drafts.
- `test_runtime_mtp_tp8.py` with `runtime_reference.py`: the MTP mode with `EngineConfig(world_size=8)` (the engine
  plans `ia_moe_q8_dcp8`, `HeadVerifyDecodeTp8Wrapper` and `dspark_draft_tp8` with the block-sharded caches) on the
  synthetic six-layer model of `test_runtime_mtp_tp16.py`, against a host-driven speculative decode over separately
  planned instances of the same modules: every prefill shape, forced accept lengths 1..8, a stop token, a second
  request, determinism and 8-rank identity.
- `test_runtime_tp8.py` (CPU): the 8-rank configuration (`world_size=8`, the local block slots, no plain mode), the
  per-layer cache allocation of both groups, the preshard reader on an 8-rank directory (index tensors on every rank,
  dense-FFN pieces of 640 columns), the layer-stack lookup of both groups, and the MTP step's plan and verify launches
  on stand-ins for the layer stack, the head and the draft.
- `test_runtime_preshard_tp8.py` (CPU): the 16-rank to 8-rank preshard conversion on small synthetic shards (the
  attention heads reassembled and cut 16 per rank, two index heads per rank, the expert, shared-expert and dense-FFN
  slices merged into 640 columns, the lm_head shards concatenated, replicated tensors required to agree) and a toy
  directory round trip through `convert` and the 8-rank preshard reader.
- `test_head_verify_q8_tp8_batch.py`: the batched verify head (`inference.high_tps.msa_v2.tp8.head_verify_q8_tp8_batch`,
  2 .. 64 requests of eight rows per call) on three weight sets (Gaussian rows, planted exact and near ties at GEMM tile,
  tile-split and shard edges, negatively shifted rows). The 64-request call is checked against an FP64 reference on the
  kernel's own normalized rows (pick within two BF16 units of the maximum and equal to it where the margin is clear,
  `top_logit` within one BF16 unit, the accept rule, the norm band, byte-identical on all ranks); every request count
  B = 2 .. 64 (random request ids and order, eager and CUDA graph) must reproduce each request's rows of that call bit
  for bit.
- `test_dspark_draft_tp8_batch.py` with `dspark_reference.py`: the batched draft
  (`inference.high_tps.msa_v2.tp8.dspark_draft_tp8_batch`, up to 64 requests per step, a 2048-row context ring per
  request): host-driven commits and drafts of one request against the PyTorch reference (the checks of
  `test_dspark_draft_tp8.py` on the ring window), then for every B = 2 .. 64 the device-resident step over a permuted
  request table equal, bit for bit, to every request's own host-driven commit + draft (ids, final rows, draft tokens,
  context rows). Plan argument checks run on the CPU.
- `test_tp7_batch_*.py` (CPU): the multi-request TP7 stack (`inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7_batch`): the
  request table and paged-layout models, the frozen headers' ABI, the request-count segments, the attention, index and
  MoE references and gates on small shapes, and the source-level rules of the MoE kernel. The 8-GPU checks of the stack
  are torchrun entry points: `tp7_batch_validation.py` (the stack), `tp7_batch_attn_check.py` (one attention layer with
  a rank-0 stand-in), `tp7_batch_moe_check.py` (the MoE layer on its own) and `tp7_batch_indexer_overlap.py` (rank 0's
  index -> MoE chain); their test-only host and CUDA units are under `tp8/ia_moe_q8_tp7_batch/csrc/` here
  (`tp7_batch_test_ext.py` and `tp7_batch_moe_ext.py` build them). The validation gates every precision cell's last
  layer on segmented plans: attention and MoE rows against their goldens and, on rank 0, the index kernel's block
  selection against the exact top-k of the FP64 scores (one FP16 rounding of each score free), its Q images and its
  index-key writes. The code of every segment copy (`csrc/<kernel>_b<min>_<max>/`) is pinned by
  `tp7_batch_segment_manifest.json` (SHA-256 of the comment-free token stream; a reviewed change of a copy rewrites it
  with `python -m tests.inference.high_tps.msa_v2.tp7_batch_segment_manifest --write`), and the attention layout
  checks run on the kernel root and on every segment copy.
- `test_tp7_paged_layout.py` (CPU): the single-request TP7 stack on the paged pools
  (`inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7_paged`): its build entry, the layout constants its interface mirrors,
  the one-request table helpers and the router packer it shares with the multi-request stack. The 8-GPU checks are the
  torchrun entry `tp7_paged_validation.py`: every layer of the dense-FFN layers 0..3 and of sparse layers against the
  multi-request stack's staged goldens (attention, MoE, FP32 router logits, rank 0's index), the same KV bytes at two
  page placements bitwise equal, and a dense-FFN layer against the multi-request stack on the same pools.

### Common checks

All TP16 test modules assert that every output is finite and byte-identical on all 16 ranks (SHA-256
of the output bytes gathered over the group), and that MoE `route_ids` are in-range and
distinct per token. The module timing tests compute numerical references only where noted (the head
tests' planted designs, the MoE tests' designed routes and the NextN glue tests' FP32 torch reference); the
Indexer + Attention tests evaluate none, so the index-Q quantization, the block scores and the selected block ids
have no numerical reference in this suite (the force-window edges and the tied-score fixture of the single-token
test constrain the selection only through determinism and 16-rank identity); the MXFP8 stack tests compare
against the per-layer modules, the NVFP4 stack tests against the torch
reference `moe_nvfp4_reference.py`, and the draft and runtime tests against their reference files. The 8-rank head,
draft and runtime tests check their outputs byte-identical on all 8 ranks in the same way. The public API and
data contract are documented in each module's `README.md`.

Inputs are synthetic (`common.py`): Gaussian BF16 activations, valid E4M3 / E2M1 codes,
scale bytes restricted to finite ranges, a RoPE table generated for positions
`[0, P + 8)` (`[0, P + 1)` for the single-token modules). Layer inputs are identical on all ranks; weight
shards and caches are rank-specific. The NVFP4 experts of the stack tests have uniformly random code bytes (all sixteen
E2M1 codes), E4M3 block scales in [2^-2, 4] and per-expert global scales in [64, 128); their norm, router, bias and
shared expert are those of the MXFP8 fixture.

## Prerequisites

- 16-rank tests: 16 GB300 GPUs (SM103) visible as 4 nodes x 4 GPUs, all in one NVLink fabric domain.
- 16-rank tests: the IMEX daemon (`nvidia-imex`) running and healthy on all four nodes with the same node
  list, and the IMEX channel device available to the test processes. `plan()` performs the
  fabric-handle exchange and the peer mapping; the tests only need the process group.
- 8-rank tests: one node of 8 B300 GPUs (SM103) connected by NVLink, each with at least 148 SMs; the modules map the
  peer memory with CUDA IPC, so no IMEX daemon is needed.
- CUDA Toolkit >= 13.4, PyTorch with NCCL, and the repository importable from its root
  (`pyproject.toml` sets `pythonpath`). The first `plan()` JIT-builds the extension; allow a
  few minutes on the first run.
- Enough device memory per rank for eight weight sets in the module timing tests (about 2.8 GB each for the
  single-token MoE, well under 1 GB for Indexer + Attention plus eight KV caches and RoPE tables of
  the largest `P`, about 1 GB; about 0.3 GB of weight pages plus 0.8 GB of K / V caches at the largest
  `P` for dense attention; about 0.16 GB of weight pages for the dense MLP; about 2.9 GB of lm_head shards
  and pages for each head test; about 22 GB of weight pages for the eight-token MoE; about 3 GB for the NextN
  glue, almost all of it the 200064-row embedding table). The stack tests plan one MoE weight set per stacked
  layer (about 2.74 GB per MXFP8 layer and about 1.5 GB per NVFP4 layer, per rank); generating an NVFP4 layer's
  fixture first draws the MXFP8 fixture it takes its norm, router, bias and shared expert from, so about 2.7 GB more
  is allocated transiently (about 4.2 GB at the peak of one layer's fixture).

## Running on 4 nodes x 4 GPUs

Choose node 0 as the rendezvous host and run the same command on every node with its own
`--node-rank`:

```bash
cd <repo-root>
torchrun \
  --nnodes=4 --nproc-per-node=4 --node-rank=<0..3> \
  --rdzv-backend=c10d --rdzv-endpoint=<node0-hostname>:29500 \
  --redirects=3 --tee=0:3 --log-dir=/tmp/high_tps_logs \
  -m pytest tests/inference/high_tps/msa_v2 --high-tps-perf -q -s -p no:cacheprovider
```

`--redirects=3 --tee=0:3` keeps the console output of local rank 0 on every node (rank 0
of node 0 prints the timing table) and writes the other ranks' output to `--log-dir`.

On a single host that exposes all 16 GPUs:

```bash
torchrun --standalone --nproc-per-node=16 \
  -m pytest tests/inference/high_tps/msa_v2 --high-tps-perf -q -s -p no:cacheprovider
```

Run one module at a time by naming it, for example
`tests/inference/high_tps/msa_v2/test_moe_mxfp8_q8_tp16_perf.py`,
`tests/inference/high_tps/msa_v2/test_ia_moe_q8_stack_tp16.py`,
`tests/inference/high_tps/msa_v2/test_ia_moe_q8_stack_nvfp4_tp16.py` or
`tests/inference/high_tps/msa_v2/test_runtime_tp16.py`.

The tests that need no distributed job (the `*_pack.py` tests, and any test without the `high_tps_perf` marker)
also run in a single process; the distributed tests are then skipped:

```bash
pytest tests/inference/high_tps/msa_v2 -q -p no:cacheprovider
```

## Running on one node of 8 GPUs

The 8-rank tests (`*_tp8*.py`: the verify head, the DSpark draft, the DCP8 + TP8 layer stack and the runtime pieces
of the 8-rank form) run on one node of 8 GPUs with `--high-tps-world 8` (or `MINIMAX_HIGH_TPS_WORLD=8`). Select
them with `-k tp8`: the head, draft and runtime tests written for 16 ranks skip in an 8-rank session, but the tests of
the modules that exist for 16 ranks only are not meant for it. The 8-rank GPU tests skip in a 16-rank session.

```bash
cd <repo-root>
torchrun --standalone --nproc-per-node=8 \
  -m pytest tests/inference/high_tps/msa_v2 -k tp8 --high-tps-perf --high-tps-world 8 -q -s -p no:cacheprovider
```

Run one module at a time by naming it, for example
`tests/inference/high_tps/msa_v2/test_ia_moe_q8_dcp8_tp8.py` or
`tests/inference/high_tps/msa_v2/test_runtime_mtp_tp8.py`, with the same options.

## Options

| Option | Default | Meaning |
| --- | --- | --- |
| `--high-tps-perf` | off | opt in; without it every test marked `high_tps_perf` is skipped (`MINIMAX_HIGH_TPS_PERF=1` is equivalent) |
| `--high-tps-samples N` | 64 | timed replays per case and per metric, each after 8 warm-up replays |
| `--high-tps-launches N` | 128 | consecutive `run()` calls in the steady-state graph (call `i` uses weight set `i % 8`) |
| `--high-tps-world N` | 16 | world size of the torchrun job the session requires, 16 or 8 (`MINIMAX_HIGH_TPS_WORLD` is equivalent) |
| `MINIMAX_HIGH_TPS_SHARED=1` | off | a time-shared GPU (the exclusivity probe) only warns instead of failing the session; the timings are then not meaningful |

Give the directory path explicitly (as in the commands above) so that pytest loads this
directory's `conftest.py` before parsing the options.

## Output

For every case of the module timing tests rank 0 prints two lines in this form (`<label>` names the module
and the case, the numbers are microseconds):

```text
<label>  steady graph (128 calls x 8 sets)  per-call median  <us>  (slowest rank <r>; rank 0 <us>)   |   single-launch median  <us>  (slowest rank)
<label>  per-rank per-call medians (us): <rank 0> <rank 1> ... <rank 15>   [<N> replays; slowest rank min <us> / max <us>]
```

The Indexer + Attention tests print the two lines per `P` with the labels `IndexerAttn P=...` and `IndexerAttn draft P=...`; the dense attention test per `P` with the label `DenseAttn P=...` (its single-token form `DenseAttn single P=...`); the dense MLP test
prints them per fixture case with the label `DenseMlp case=...` (its single-token form `DenseMlp single case=...`), the verify head test with the label `HeadVerify case=...`, the one-row head test with the label `HeadDraft case=...`, the eight-token MoE test with the label `MoeMxfp8 case=...`, the single-token MoE test with the label `MoeMxfp8Draft case=...`, the NextN glue test with the label `NextnGlue V=... case=...`, the single-row NextN glue test with the label `NextnGlueDraft V=... case=...`. The 8-rank verify head test uses the
label `HeadVerify TP8 case=...` and adds a third line with the number of rows checked against its torch reference.

The NVFP4 stack tests are not timing tests; rank 0 prints one line per case and call,
`nvfp4 stack P=... formats=... D=... source=...: rank0 stats (max ulp, frac > 1 ulp, max row rel L2) {...}`
(`call=...` appended for the two-call case; `nvfp4 q1 stack ...` for the single-token stack).

The two metrics are defined as follows:

| Metric | Measurement | Reported value |
| --- | --- | --- |
| Headline `per-call median` (steady graph) | Every rank captures one CUDA graph holding 128 consecutive `run()` calls (`--high-tps-launches`); call `i` uses weight set `i % 8` (for IA the eight KV caches of that `P` rotate as well). One CUDA event pair times the whole replay; per-call latency = elapsed / 128 | Each rank takes the median over 64 replays; the reported number is the largest of the 16 per-rank medians (8 in an 8-rank session; `slowest rank`) |
| Secondary `single-launch median` | One graph per weight set holding a single `run()` call, replayed round-robin, each replay timed by its own event pair | Likewise the largest of the per-rank medians |

In the headline metric consecutive calls read different weights (cold L2), while the
graph-launch cost and the start skew between ranks are paid once per replay and amortized
over the 128 calls, so it is the steady-state latency of one call. Every launch of
the secondary metric includes the graph-launch overhead and the start skew absorbed by the
in-kernel cross-rank waits; it only shows single-launch behaviour and must not be compared
with the headline.

The second line lists the headline medians of all ranks (rank 0..15, or 0..7 in an 8-rank session) and the min / max
on the slowest rank.

## Skips and failures

- Not inside a job of the session's world size (16, or 8 with `--high-tps-world 8`), no CUDA, or a non-SM103 device:
  the session fixture skips the distributed tests with the reason. The head, draft and runtime tests written for the
  other world size skip as well.
- At session start a GPU sharing probe runs (plain BF16 `torch.mm` 4096^3: the
  per-call latency of a graph of 32 back-to-back matmuls against a single-launch graph).
  If on any rank the former exceeds the latter by more than 1.5x, another CUDA context is
  time-sharing that GPU (for example worker ranks left behind by an earlier job) and all ranks
  fail together with the measured numbers. Timing on a shared GPU is meaningless: time sharing can
  double the steady-state latency and add millisecond stalls while every output check still passes.
  Rank 0 prints one `GPU sharing probe: ...` line.
- A rank that fails an assertion leaves the other ranks waiting inside the kernel. Every
  case is therefore wrapped in a deadline (1200 s including JIT and planning); a rank that
  exceeds it exits with status 70 and torchrun terminates the job.
