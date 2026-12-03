# E2E Definitions of the High-TPS Decode Steps, TP16 and DCP8 + TP8 (`inference.high_tps.msa_v2`)

[简体中文](E2E_DEFINITIONS.zh-CN.md)

This document specifies what the modules and the runtime of `inference.high_tps.msa_v2` implement end to end: the served model configuration (section 1), the TP16 sharding of every component (section 2), the two decode steps the runtime composes, the DSpark MTP step and the plain single-token step (section 3), the module map (section 4), the operators outside the kernels together with the device-readable step ABI (section 5), and the 8-rank form on one node of 8 B300 GPUs with DCP8 attention and TP8 MoE (section 6). Sections 2 to 5 describe the 16-rank form; section 6 states what the 8-rank form changes. Per-module tensor contracts, numerics and usage are in the module READMEs linked from [README.md](README.md).

Notation: `B` rounds to BF16, `RN` is FP32 rounding, `Norm(z, gamma) = z / sqrt(mean(z^2) + 1e-6) * (1 + gamma)` is the Gemma RMSNorm. For decoder layer `L`, `X_L` is the residual stream entering the layer (the attention half's `residual_out`), `Y_L = attn_out_L + X_L` is the stream entering the FFN norm (the MoE half's `residual_out`), and `X_(L+1) = hidden_states_L + Y_L` is the stream after the layer.

## 1. Served Model Configuration

### 1.1 Target model

| Field | Value | Realised by |
| --- | --- | --- |
| Decoder layers | 68; every layer has sparse attention (indexer + block-sparse attention); layers 0..3 have a dense FFN, layers 4..67 a MoE | `ia_moe_q8_stack`, `ia_moe_q1_stack` (all 68 layers in one call) |
| Hidden size H | 7168 (224 MXFP8 groups of 32, or 448 NVFP4 blocks of 16, per row) | every module |
| Attention heads | 128 query heads, 1 KV head, head dimension 256 | rank 0 serves the indexer; ranks 1..8 serve nine query heads, ranks 9..15 eight (8 x 9 + 7 x 8 = 128) |
| Value | V = 192 = K[64:256]: the value shares the key and drops its rotary part; only K is cached | attention half: E4M3 K cache, `wo` over `heads x 192` |
| RoPE | dimensions [0, 64) rotated with NeoX pairing (j, j + 32), [64, 256) not rotated; theta 500000; yarn with factor 48, original context 24576, beta_fast 32, beta_slow 1, mscale 1 | `runtime.rope`: the FP32 table [rows, 64] = [cos32 \| sin32] (section 5) |
| Normalisation | RMSNorm, eps 1e-6, Gemma form (gamma applied as `1 + gamma`) | every norm of every module |
| Q / K norm | per-head RMSNorm of Q and K (gamma [256]); per-head norm of the index Q / K (gamma [128]) | attention half |
| Attention output gate | none | - |
| Indexer | 16 index heads of dimension 128; 16-token blocks; every visible block is selected while at most 128 are visible, otherwise exactly 128; forced window: the first block and the last 9 visible blocks (the token's own block included); the rest by block score, ties to the smaller block id | attention half, rank 0: `idx_force_begin = 1`, `idx_force_end = 9` |
| Index-K compression | softmax pooling: every 16-token block is stored as 4 centroid rows, one per window of 4 consecutive tokens; the window weights are `softmax(<k_j, u> / sqrt(128))` with the layer's compression query `u` (BF16 [128]); a centroid is rounded once to BF16 and stored as NVFP4 (E2M1 codes, E4M3 group-16 scales); the raw rotated index-K rows of the latest 32 positions are kept in a BF16 ring | attention half, rank 0: `idx_cache`, `idx_cache_scales`, `idx_tail`, `idx_compress_query` |
| Block score | the FP16 value `F16(clamp(RN(m x c), -65504, 65504))` with `c = RN(RN(128^-0.5) x RN(log2 e))` (the score of the production FP16 indexer; the 8-rank stack keeps the FP32 score `RN(m x RN(1 / sqrt(128)))`, section 6), `m` = the maximum of `<q_h, c>` over the block's 4 centroid rows `c` and the 16 index heads `h`, `q_h` the decoded NVFP4 index-Q row of head `h` and `c` the decoded centroid row: every product `code x scale x code x scale` is exact, the 128 products are accumulated in FP32 (order unspecified); no LSE term | attention half, rank 0 |
| Index lookahead | distance D = 2, start S = 2, source `ffn`: the indexer of layer L >= 2 reads `Norm(Y_(L-2), input_gamma_L)` instead of its own normalised input; layers 0 and 1 read their own input; attention always reads its own input | the stacks' residual ring of D + 1 = 3 slots (`lookahead_distance = 2`, `lookahead_source = "ffn"`) |
| MoE | E = 384 routed experts (NVFP4 W4A4, section 1.4), top-4, one shared expert (MXFP8); intermediate width F = 5120 for the routed and the shared experts | MoE half of the stacks |
| Router | sigmoid scores `p`; selection key `p + bias` (FP32 bias [384], enters the key only); route weights `RN(p / sum of the four selected p) x 2.0` in FP32 | MoE half |
| Activation | SwiGLU-OAI: `a = g sigmoid(1.702 g) (u + 1)` with `g = min(gate, 7)`, `u = clamp(up, -7, 7)` | MoE half (also the dense FFN, section 1.2) |
| Dense FFN, layers 0..3 | intermediate width 20480, SwiGLU-OAI | the MoE half as experts 0..3 (section 1.2); `runtime.weights` builds the expansion |
| Vocabulary | V = 200064 (12504 rows per rank, a multiple of 64, no padding rows) | `head_verify_q8`, `head_draft_q1`, `dspark_draft` |
| Embedding and lm_head | untied: a BF16 embedding table [200064, 7168] and a separate BF16 lm_head | embedding gather (section 5), heads |
| Weight format | MXFP8 (E4M3 payload [N, K] + one UE8M0 scale per 32 K elements) for the Q / K / O and index Q / K projections, the shared expert and the dense FFN of layers 0..3; NVFP4 as stored in the checkpoint (E2M1 codes, two per byte, + one E4M3 scale per 16 K elements + per expert one FP32 global scale for gate and up and one for down) for the routed experts of layers 4..67; BF16 for lm_head, embedding, router and gammas; FP32 for the router bias | every `plan()` |
| Activation quantisation | every MXFP8 projection input is quantised per 32-group (UE8M0 scale, E4M3 payload); the roped index-Q row of every token and head is quantised to NVFP4 with global scale 1 (per 16 consecutive dims the scale `E4M3(RN(amax x RN(1 / 6)))`, E2M1 codes, codes 0 under a zero scale: the codec of the centroid rows); the inputs of the NVFP4 routed experts are quantised to NVFP4 (one FP32 row scale `RN(amax x RN(1 / 2688))`, one E4M3 scale per 16 values, E2M1 codes): the MoE input row once per token over its 7168 values with a per-token row scale, the activation `h` per (token, expert) over the rank's 320-wide slice with the checkpoint's static per-expert scale (section 1.4) | every module |
| Layer boundary | BF16 [Q, 7168], Q = 8 (verify) or Q = 1 (plain step) | every module |
| Requests | batch size 1, greedy decoding | runtime |

### 1.2 The dense FFN of layers 0..3 as MoE experts

Layers 0..3 run their 20480-wide dense FFN through the MoE half of the stacks. The intermediate dimension is cut into four chunks `c = 0..3` of 5120 channels, and chunk `c` becomes expert `c`: rank `r` holds the gate / up rows `[5120 c + 320 r, 5120 c + 320 r + 320)` and the same down columns (byte slices of the checkpoint tensors apart from the scale increment below). The router weight is zero, the selection bias is 1 on experts 0..3 and 0 elsewhere, every down scale byte of experts 0..3 is incremented by one (one more power of two), experts 4..383 and the shared expert are zero, and the MoE norm gamma is the layer's post-attention gamma.

Why the result is the dense FFN:

- **Decomposition.** The activation acts on every intermediate channel independently, so `FFN(x) = sum over c of down_c(act(gate_c x, up_c x))`. Every 32-group of the intermediate dimension lies inside one chunk and inside one rank slice (5120 and 320 are multiples of 32), so the activation quantisation sees exactly the groups of the 20480-wide row.
- **Routing.** A zero router gives logit 0 and `p = sigmoid(0) = 0.5` exactly for every expert. The key `p + bias` is 1.5 for experts 0..3 and 0.5 for all others, so the top-4 is {0, 1, 2, 3}. Each route weight is `RN(0.5 / 2.0) x 2.0 = 0.5` exactly.
- **Scale.** The incremented scale byte multiplies every dequantised down weight of experts 0..3 by 2, so every FP32 product and partial sum of the down projection doubles exactly. Scaling by 2 and by 0.5 is exact in FP32 and BF16 and commutes with rounding (away from the overflow and subnormal ranges), so the weighted output `0.5 x B(2 s_c)` of expert `c` equals the chunk output `B(s_c)` bit for bit. This needs every down scale byte below 255 before the increment; the served checkpoint satisfies it and the shard conversion checks it.
- **Rest.** The zero shared expert contributes exactly zero, and the zero experts are never selected.

The layer therefore computes the dense FFN with the MXFP8 rounding points of the MoE half (documented in [moe_mxfp8_q8/README.md](tp16/moe_mxfp8_q8/README.md)): each chunk output is rounded once to BF16, and the four are summed in FP32.

### 1.3 DSpark draft model

| Field | Value | Realised by |
| --- | --- | --- |
| Decoder layers | 5, each with attention and a dense FFN | `dspark_draft` |
| Attention | 128 query heads, 1 KV head, head dimension 256, value dimension 256; RoPE on dimensions [0, 64) from the target's table; per-head Gemma Q / K norm; non-causal within the block; sliding window 2048: the block rows attend the keys `[kv_len - 2048, kv_len)` with `kv_len = P + 7` | ATTN launches |
| FFN | intermediate width 20480, SwiGLU-OAI (alpha 1.702, limit 7) | FFN launches |
| Normalisation | Gemma RMSNorm, eps 1e-6 (input, post-attention, final, hidden norm) | every draft launch |
| Draft block | 7 query rows: the anchor token and 6 mask tokens at positions `P .. P + 6`; the mask token id is `dspark_noise_token_id` of the draft configuration (200058) | ATTN launch of layer 0 |
| Feature rows | the target residual stream after layers 4, 19, 35, 51 and 67 (the stack's capture rows `aux`), concatenated in that order to 35840 values per token | `ia_moe_q8_stack` writes them, COMMIT reads them |
| Context K / V | `h = Norm(fc(feature row), hidden_norm)` with the BF16 `fc` [7168, 35840]; per layer `K = RoPE(Norm(k_proj h, k_norm))`, `V = v_proj h`, stored in BF16 at the token's position | COMMIT launch |
| Head | base logits `base_i = B(lm_head h_i)` from the target's lm_head shard for rows `i = 0..6`; vanilla Markov correction of rank 256 with `markov_w1`, `markov_w2` [200064, 256]: `d_(i+1) = argmax B(base_i + B(markov_w2 markov_w1[prev_i]))`, `prev_0` = anchor, `prev_i = d_i`; the lowest id wins among equal maxima | HEAD launch |
| Shared with the target | the embedding table, the lm_head shard, the RoPE table | `dspark_draft.plan()` reads them in place |
| Weight format | MXFP8 for q / k / v / o and gate / up / down (inputs quantised per 32-group); BF16 for `fc`, the norms and the Markov head | `dspark_draft.plan()` |
| Tokens per step | 7 draft tokens; verify width 8 (anchor + 7) | section 3.1 |

### 1.4 The NVFP4 routed experts of layers 4..67

The routed experts of layers 4..67 are served in the checkpoint's NVFP4 format: E2M1 codes (two per byte), one E4M3 block scale per 16 elements of the reduction dimension, and per expert one FP32 global scale shared by gate and up (their global scales are equal in the served checkpoint) and one for down. The activations entering them are quantised to NVFP4 inside the kernels (W4A4). In addition to `B` and `RN`: `E4M3(v)` rounds to the nearest E4M3 value (ties to even) saturating at 448, `E2M1(v)` rounds to the nearest E2M1 value (ties to the even code) saturating at 6 in magnitude, and `inv(v) = min(RN(1 / v), FLT_MAX)`, 0 for `v = 0`. For a token with the BF16 MoE input row `n = B(Norm(Y_L, norm_weight))` and one of its selected experts `e`, with rank `r` holding the intermediate rows `[320 r, 320 r + 320)` of every expert:

| Step | Definition |
| --- | --- |
| Input quantisation | `n` is quantised once per token and shared by its four experts: the row scale `s = RN(amax x RN(1 / 2688))` with `amax` the largest `\|n\|` of the 7168 values; per block of 16 values the scale `SF_b = E4M3(RN(RN(bmax_b x RN(1 / 6)) x inv(s)))` with `bmax_b` the block's largest `\|n\|` (0 when `bmax_b = 0`); the codes `E2M1(RN(n x inv(RN(SF_b x s))))`; a block whose scale is 0 decodes to 0 |
| Weights | an element of gate or up is `code_w x SF_w x RN(1 / gate_up_global[e])` (`code_w` the E2M1 code, `SF_w` its E4M3 block scale), an element of down is `code_w x SF_w x RN(1 / down_global[e])`; the reciprocal factors are applied once after the dot products (below) |
| Gate / up | the exact products `(code x SF_b)(code_w x SF_w)` accumulated in FP32 over the 7168-wide hidden dimension, then `gate = RN(acc_gate x RN(s x RN(1 / gate_up_global[e])))`, `up` likewise; neither is rounded to BF16 |
| Activation | the SwiGLU-OAI of section 1.1 in FP32, then `h = B(a)` |
| Down | `h` is quantised per (token, expert) over the rank's 320 values with the expert's static encode scale `gs = down_input_global[e]` (the checkpoint's `w2.input_global_scale`, 1.0 served as 16), in the production recipe with `rcp` = `rcp.approx.ftz.f32`: per 16 values `SF = E4M3(RN(gs x RN(bmax x rcp(6))))`, codes `E2M1(RN(h x rcp(RN(SF x rcp(gs)))))`, 20 block scales; the rank's FP32 partial over its slice is scaled once by `RN(RN(1 / gs) x RN(1 / down_global[e]))`; the 16 rank partials are summed in FP32; `y_e = B(sum)` |
| Combine | `r = B(w_0 y_0 + w_1 y_1 + w_2 y_2 + w_3 y_3)`, accumulated in FP32 in selection order with the route weights of section 1.1; the MXFP8 shared expert, `hidden_states = B(RN(r + shared))` and `output = B(RN(hidden_states + residual_out))` are those of the MXFP8 form |

The complete rounding rules are given in [ia_moe_q8_stack/README.md](tp16/ia_moe_q8_stack/README.md) ("NVFP4 routed experts"); `tests/inference/high_tps/msa_v2/moe_nvfp4_reference.py` evaluates them in torch with exact sums, so the stacks differ from it only through their FP32 accumulation order and the rounding decisions it can move. The per-layer modules `moe_mxfp8_q8` / `moe_mxfp8_q1` compute the MXFP8 form only (section 3.3).

## 2. TP16 Sharding

World size 16, rank `r`. Every `plan()` receives the tensors already sliced for its rank; reduce-scatter and all-gather run inside the kernels, and every rank ends each call with the complete outputs, bit-identical on all ranks. The caches are plain tensors owned by the runtime.

| Component | Weights per rank | Caches per rank | Outputs |
| --- | --- | --- | --- |
| Sparse layer, attention half (inside `ia_moe_q8_stack` / `ia_moe_q1_stack`; per-layer form `indexer_attention` / `indexer_attention_q1`) | all ranks: `input_gamma` BF16 [7168]. Rank 0 (indexer): `idx_wq` [2048, 7168], `idx_wk` [128, 7168] (MXFP8 + scales), `idx_q_gamma`, `idx_k_gamma`, `idx_compress_query` BF16 [128]. Ranks 1..15 (`heads` = 9 on ranks 1..8, 8 on ranks 9..15): `wq` [heads x 256, 7168], `wk` [256, 7168] (the single K head, replicated), `wo` [7168, heads x 192] (MXFP8 + scales), `q_gamma`, `k_gamma` BF16 [256] | rank 0: `idx_cache` uint8 [ceil(CAP / 16), 4, 64], `idx_cache_scales` uint8 [ceil(CAP / 16), 4, 8], `idx_tail` BF16 [32, 128]; ranks 1..15: `cache` uint8 [CAP, 1, 256] (E4M3 K rows) | `attn_out`, `residual_out` (`X_L`) BF16 [Q, 7168] |
| Sparse layer, MoE half (inside the stacks; per-layer form `moe_mxfp8_q8` / `moe_mxfp8_q1` for a layer with MXFP8 routed experts) | all 384 experts, slice `[320 r, 320 r + 320)` of the 5120-wide intermediate dimension. Layers 4..67 (NVFP4 routed experts, section 1.4): `gate_up_fp4` uint8 [384, 640, 3584] (E2M1 codes, two per byte) + `gate_up_fp4_scales` uint8 [384, 640, 448] (E4M3, one per 16), `down_fp4` uint8 [384, 7168, 160] + `down_fp4_scales` uint8 [384, 7168, 20], `gate_up_global`, `down_global` FP32 [384]. Layers 0..3 (MXFP8 experts, section 1.2): `gate_up` uint8 [384, 640, 7168] + scales [384, 640, 224], `down` [384, 7168, 320] + [384, 7168, 10]. Every layer: the shared expert's MXFP8 slice `sh_gate_up` [640, 7168] + [640, 224], `sh_down` [7168, 320] + [7168, 10]; replicated `router` BF16 [384, 7168], `bias` FP32 [384], `norm_weight` BF16 [7168] (about 1.50 GB per rank and NVFP4 layer, 2.74 GB per MXFP8 layer) | none | `hidden_states`, `residual_out` (`Y_L`), `output` BF16 [Q, 7168], `route_ids` int32 [Q, 4] |
| `ia_moe_q8_stack`, `ia_moe_q1_stack` | `plan(layers=...)` takes one dictionary per layer with the attention-half tensors and the MoE-half tensors above (the NVFP4 form for layers 4..67, the MXFP8 form for layers 0..3) plus `idx_lookahead` (1 for layers 2..67, 0 for layers 0 and 1), `first_layer = 0`, `lookahead_distance = 2`, `lookahead_source = "ffn"`; the dense layers 0..3 pass their MoE-form tensors (section 1.2) | one cache set per layer as above; the residual ring: 3 BF16 [Q, 7168] slots, `Y_L` in slot `L mod 3` | the last layer's `hidden_states`, `residual_out`, `output`, `route_ids`, `attn_out`; `ia_moe_q8_stack` also writes the five capture rows `aux[k]` BF16 [8, 7168] (the stream after layers 4, 19, 35, 51, 67) |
| `head_verify_q8`, `head_draft_q1` | `lm_head_shard` BF16 [12504, 7168] = vocabulary rows `[12504 r, 12504 r + 12504)`; `norm_gamma` BF16 [7168] (the final norm), replicated | none | verify: `target_predict` int32 [8], `accept_len` int32 [1], `hidden_norm` BF16 [8, 7168], `top_logit` FP32 [8]; draft head: `token` int32 [1], `hidden_norm` BF16 [1, 7168], `top_logit` FP32 [1] |
| `dspark_draft` | per layer: `qkv` [2560, 7168] = this rank's 8 query heads (rows `[2048 r, 2048 r + 2048)` of q_proj) followed by the replicated k_proj and v_proj rows, `o` [7168, 2048] (the columns of this rank's heads), `gate_up` [2560, 7168] (rows `[1280 r, 1280 r + 1280)` of gate and of up), `down` [7168, 1280] (MXFP8 + scales), the input, post-attention, Q and K norm gammas; `fc` BF16 [448, 35840] = output rows `[448 r, 448 r + 448)`; `hidden_norm`, `final_norm` BF16 [7168]; `markov_w1` BF16 [200064, 256] replicated; `markov_w2` BF16 [12504, 256] = rows `[12504 r, 12504 r + 12504)`; the embedding table, the target's `lm_head_shard` and the RoPE table shared with the target | per layer `k_cache`, `v_cache` BF16 [CAP, 256], identical on every rank (the KV head is replicated) | `ids` int32 [7] = d1..d7, identical on every rank |
| Step control and embedding gather | the replicated embedding table [200064, 7168] read in place | none | the control words of section 5, identical on every rank |

Inside the draft, q_proj, gate / up and fc are column-parallel, o_proj and down are row-parallel with an FP32 cross-rank sum of the partials, `fc` is all-gathered before `hidden_norm`, and lm_head and `markov_w2` are vocabulary-parallel with a 16-rank (maximum, lowest id) exchange per draft token.

Cache footprint at capacity CAP: per sparse layer 256 bytes per position on each attention rank, and on rank 0 18 bytes per position (rounded up to whole 16-token blocks) plus the 8 KiB ring; 68 layers of each. The draft adds 5 x 1024 bytes per position on every rank (MTP mode only). The runtime allocates `CAP = max_context + 15`, so that every call's rows `[past, past + 8)` fit for every `past <= CAP - 15`.

## 3. Decode Steps

Both steps run batch size 1 on 16 ranks with the BF16 layer boundary. Each step exists as one CUDA graph per parity `p` (0 or 1): the outputs of step `t` (the next `past`, the positions, the next input tokens) are the inputs of step `t + 1` through the device words of parity `1 - p`, so consecutive steps replay `p = 0, 1, 0, ...` without host work. The runtime replays the graphs in bursts of `burst_steps` steps and reads the emitted ids back once per burst.

### 3.1 The DSpark MTP step

One step verifies the 8 tokens `[anchor, d1..d7]` at positions `past .. past + 7` through all 68 target layers, accepts a prefix, and drafts the next 7 tokens.

| Order | Graph | Node | Module | Q | Launches | Semantics |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | `step[p]` | embedding gather | `runtime.step_control` | 8 | 1 | `x = embed_table[draft_tokens[p]]`, BF16 [8, 7168] |
| 2 | `step[p]` | layers 0..67 | `ia_moe_q8_stack` | 8 | one call | every layer appends rows `[past, past + 8)` to its caches; the capture rows `aux` receive the stream after layers 4, 19, 35, 51, 67 |
| 3 | `step[p]` | verify head | `head_verify_q8` | 8 | one call | final norm, lm_head, global argmax `target_predict`; `accept_len = a` is `accept_override` when it is positive, else 1 + the number of leading `j` in 1..7 with `draft_tokens[p][j] == target_predict[j - 1]` |
| 4 | `step[p]` | step control | `runtime.step_control` | - | 1 | `past' = past + a`, positions `past' + j`, the bonus `target_predict[a - 1]` into `draft_tokens[1 - p][0]`, emits `target_predict[0 .. a - 1]`, stop flag on EOS |
| 5 | `loop[p]` | COMMIT | `dspark_draft` | 8 | 1 | context K / V of the feature rows `0 .. a - 1` at positions `past .. past + a - 1` (the tokens `[anchor, d1 .. d_(a-1)]`, whose target rows are now final) |
| 6 | `loop[p]` | 5 x (ATTN, FFN) | `dspark_draft` | 7 | 10 | the draft block `[bonus, mask x 6]` at positions `past' .. past' + 6`; attention over the keys `[past' + 7 - 2048, past' + 7)`: the latest context rows and the block's own 7 rows |
| 7 | `loop[p]` | HEAD | `dspark_draft` | 7 | 1 | lm_head + Markov head, `d1..d7` into `draft_tokens[1 - p][1 .. 7]` |

The draft loop is 12 launches (COMMIT, 5 x (ATTN, FFN), HEAD); it reads `past_verify`, `accept_len` and `draft_tokens` of the verify step from the device words bound by `bind_step()`, so `loop[p]` needs no host input. The steady state replays `step[p]` and `loop[p]`, then `step[1 - p]` and `loop[1 - p]`.

Graphs per rank:

| Graph | Content |
| --- | --- |
| `step[0]`, `step[1]` | rows 1..4 of the table above |
| `loop[0]`, `loop[1]` | rows 5..7 (`dspark_draft.run_step(p)`) |
| `chunk[0]`, `chunk[1]` | rows 1..4 on 8 prompt tokens with `accept_override = 8` and no emission |

Prefill of a prompt of `n` tokens: `full = (n - 1) // 8` chunks and a last chunk of `k = n - 8 full` tokens (1 <= k <= 8).

- Chunk `c < full`: `chunk[p]` on the tokens `t[8c .. 8c + 8)`, `accept_override = 8`, nothing emitted, `past += 8`; then `commit(8c, 8)` writes the draft context of these 8 positions.
- Last chunk: `step[p]` on `t[8 full .. n)` padded with token 0, `accept_override = k`, emission of `target_predict[k - 1]` only; it is the first generated token and the next anchor, and `past = n`. Then `commit(8 full, k)`.
- One `draft(anchor, n)` fills `draft_tokens[1 .. 7]` of the next step's parity; decoding continues with the device-resident loop.

Rows a call writes beyond the accepted prefix (padded prompt rows, rejected draft rows) are written again by the next call before any query reads them: every verify call writes rows `[past, past + 8)` and recompresses the index block it completes.

Throughput: `TPS = accept length x 1000 / step_ms`, where the accept length is the mean number of tokens emitted per step and `step_ms` is the median step time in milliseconds (the wall time of a burst divided by its steps).

### 3.2 The plain step

One plain step feeds one token through the 68 layers and emits one id.

| Order | Node | Module | Q | Semantics |
| --- | --- | --- | --- | --- |
| 1 | embedding gather | `runtime.step_control` | 1 | `x = embed_table[draft_tokens[p][0]]`, BF16 [1, 7168] |
| 2 | layers 0..67 | `ia_moe_q1_stack` | 1 | positions `past`; every layer appends row `past` to its caches |
| 3 | head | `head_draft_q1` | 1 | `row_sel = 1` (the constant device word selects row 0), planned with the final norm gamma; `token` = the global argmax |
| 4 | step control | `runtime.step_control` | - | `accept_len = 1`: `past' = past + 1`, the predicted id into `draft_tokens[1 - p][0]` as the next input, one id emitted, stop flag on EOS |

Graphs per rank: `step[0]`, `step[1]`. Prefill feeds the prompt one token per step: the runtime writes prompt token `i` into `draft_tokens[p][0]` before each replay, emission is off for every prompt token but the last, and the prediction of the last prompt token is the first generated token. Throughput: `TPS = 1000 / step_ms`.

### 3.3 Modules outside the runtime's steps

- `indexer_attention` + `moe_mxfp8_q8` and `indexer_attention_q1` + `moe_mxfp8_q1` are the per-layer form of a sparse layer with MXFP8 routed experts. For such layers (layers 0..3 of the served model, section 1.2) the stacks compute exactly what these pairs compute layer by layer (the stack tests compare them byte for byte). The NVFP4 routed experts of layers 4..67 have no per-layer module; their MoE half is specified by section 1.4 and the numerics of [ia_moe_q8_stack/README.md](tp16/ia_moe_q8_stack/README.md), and `test_ia_moe_q8_stack_nvfp4_tp16.py` / `test_ia_moe_q1_stack_nvfp4_tp16.py` compare it with the torch reference `tests/inference/high_tps/msa_v2/moe_nvfp4_reference.py`. The runtime calls the stacks.
- `dense_attention_q8`, `dense_attention_q1`, `dense_mlp_q8`, `dense_mlp_q1`, `nextn_glue_q8` and `nextn_glue_q1` are part of the package but are not used by the runtime's steps. The served model has no dense-attention layer and no NextN layer, and the dense MLP modules are built for a 14336-wide intermediate dimension (at most 1024 channels per rank), so the 20480-wide FFN of layers 0..3 runs through the MoE half (section 1.2).

## 4. Module Map

| Module | Q | Computes | Runtime use | Wrapper | Documentation |
| --- | --- | --- | --- | --- | --- |
| `ia_moe_q8_stack` | 8 | consecutive sparse layers (attention half + MoE half each; NVFP4 routed experts in layers 4..67, MXFP8 experts in layers 0..3), the lookahead ring and the capture rows | MTP verify (all 68 layers) | `IaMoeStackDecodeTp16Wrapper` | [ia_moe_q8_stack/README.md](tp16/ia_moe_q8_stack/README.md) |
| `ia_moe_q8_dcp8` | 8 | the same layers on 8 ranks: DCP8 attention, TP8 MoE (section 6) | MTP verify on 8 ranks (all 68 layers) | `IaMoeStackDecodeTp8Wrapper` | [ia_moe_q8_dcp8/README.md](tp8/ia_moe_q8_dcp8/README.md) |
| `ia_moe_q1_stack` | 1 | the same for one token | plain step (all 68 layers) | `IaMoeStackDecodeQ1Tp16Wrapper` | [ia_moe_q1_stack/README.md](tp16/ia_moe_q1_stack/README.md) |
| `dspark_draft` | 7 (commit: up to 8 rows) | the DSpark draft: COMMIT, 5 x (ATTN, FFN), HEAD | MTP draft loop | `DSparkDraftDecodeTp16Wrapper` | [dspark_draft/README.md](tp16/dspark_draft/README.md) |
| `dspark_draft_tp8` | 7 (commit: up to 8 rows) | the same draft on 8 ranks | MTP draft loop on 8 ranks | `DSparkDraftDecodeTp8Wrapper` | [dspark_draft_tp8/README.md](tp8/dspark_draft_tp8/README.md) |
| `head_verify_q8` | 8 | final norm, lm_head, global argmax, greedy accept chain | MTP verify | `HeadVerifyDecodeTp16Wrapper`, `HeadVerifyDecodeTp8Wrapper` (8 ranks) | [head_verify_q8/README.md](head_verify_q8/README.md) |
| `head_draft_q1` | 1 (one selected row) | final norm, lm_head, global argmax of the row `row_sel - 1` | plain step | `HeadDraftDecodeTp16Wrapper` | [head_draft_q1/README.md](tp16/head_draft_q1/README.md) |
| `indexer_attention` | 8 | attention half of one sparse layer | not used by the runtime steps (per-layer form) | `IndexerAttentionDecodeTp16Wrapper` | [indexer_attention/README.md](tp16/indexer_attention/README.md) |
| `indexer_attention_q1` | 1 | the same for one token | not used by the runtime steps (per-layer form) | `IndexerAttentionDraftDecodeTp16Wrapper` | [indexer_attention_q1/README.md](tp16/indexer_attention_q1/README.md) |
| `moe_mxfp8_q8` | 8 | MoE half of one sparse layer with MXFP8 routed experts (layers 0..3) | not used by the runtime steps (per-layer form of layers 0..3) | `MoeMxfp8DecodeTp16Wrapper` | [moe_mxfp8_q8/README.md](tp16/moe_mxfp8_q8/README.md) |
| `moe_mxfp8_q1` | 1 | the same for one token | not used by the runtime steps (per-layer form of layers 0..3) | `MoeMxfp8DraftDecodeTp16Wrapper` | [moe_mxfp8_q1/README.md](tp16/moe_mxfp8_q1/README.md) |
| `dense_attention_q8` | 8 | attention half of a dense-attention layer | not used | `DenseAttentionDecodeTp16Wrapper` | [dense_attention_q8/README.md](tp16/dense_attention_q8/README.md) |
| `dense_attention_q1` | 1 | the same for one token | not used | `DenseAttentionDecodeQ1Tp16Wrapper` | [dense_attention_q1/README.md](tp16/dense_attention_q1/README.md) |
| `dense_mlp_q8` | 8 | dense MLP half (F = 14336) | not used | `DenseMlpDecodeTp16Wrapper` | [dense_mlp_q8/README.md](tp16/dense_mlp_q8/README.md) |
| `dense_mlp_q1` | 1 | the same for one token | not used | `DenseMlpDecodeQ1Tp16Wrapper` | [dense_mlp_q1/README.md](tp16/dense_mlp_q1/README.md) |
| `nextn_glue_q8` | 8 | NextN glue: embedding, two norms, `eh_proj` | not used | `NextnGlueDecodeTp16Wrapper` | [nextn_glue_q8/README.md](tp16/nextn_glue_q8/README.md) |
| `nextn_glue_q1` | 1 | the same for one row | not used | `NextnGlueDraftDecodeTp16Wrapper` | [nextn_glue_q1/README.md](tp16/nextn_glue_q1/README.md) |
| `runtime` | - | weights, RoPE table, state and caches, step control, prefill, the MTP and plain steps, graphs | the engine | `DecodeEngine` (`EngineConfig`, `GenerationConfig`, `AcceptancePolicy`, `PreshardedWeights`) | [runtime/README.md](runtime/README.md) |

## 5. Operators Outside the Kernels and the Device-Readable Step ABI

Operators outside the kernel modules, all in `runtime`:

- **Embedding gather**: `x[i] = embed_table[tokens[i]]` for the 8 verify ids or the 1 plain id, BF16 rows copied from the replicated table; an id outside `[0, 200064)` gives a zero row and sets a sticky error bit.
- **Step control**: one integer kernel. From `accept_len = a` (in `[1, 8]`; the constant 1 in the plain step) and `target_predict` it writes `past_verify[1 - p] = past_verify[p] + a`, the positions `past' + j`, the next input `draft_tokens[1 - p][0] = target_predict[a - 1]`, appends the emitted ids to the output ring (emission mode: none, the last id only, or all `a` ids), and raises the stop flag when an emitted id is in the EOS list (up to 8 ids). Device words only; no host readback inside a step.
- **Prefill**: the chunk schedule of section 3.1 (MTP) or one step per prompt token (plain).
- **RoPE table**: FP32 [rows, 64] = `[cos(m f_j) | sin(m f_j)]`, `j = 0..31`, for positions `m = 0 .. rows - 1`, with the yarn frequencies `f_j = f_inter,j r_j + f_extra,j (1 - r_j)`: `f_extra,j = 500000^(-2j / 64)`, `f_inter,j = f_extra,j / 48`, `r_j = clamp((j - low) / (high - low), 0, 1)`, `low = max(floor(c(32)), 0) = 11`, `high = min(ceil(c(1)), 63) = 21`, `c(b) = 64 ln(24576 / (2 pi b)) / (2 ln 500000)`; mscale 1 leaves cos and sin unscaled. The frequencies, the products `m f_j` and cos / sin are evaluated in FP32 once on the host; the kernels never evaluate rotary angles. The draft reads the same table.
- **Weight loading**: `PreshardedWeights` reads the preshard files of each (layer, rank), the per-rank head shards (the lm_head rows and the final norm gamma), and one common file with the embedding table (file layout: [runtime/README.md](runtime/README.md)). For layers 4..67 the rank's attention-half tensors, `norm_weight`, `router`, `bias` and the MXFP8 shared expert come from one file and the NVFP4 routed experts from a second; for layers 0..3 it expands the four dense-FFN chunks of a second file into the 384-expert MoE tensors of section 1.2. The routed experts of layers 4..67 are served in the checkpoint's own NVFP4 format (E2M1 codes, E4M3 scales per 16, per expert one FP32 global scale shared by gate and up and one for down; the gate and up global scales of the served checkpoint are equal): the preshard holds byte slices of the checkpoint tensors (the rank's 320 gate rows and 320 up rows with their scales, the rank's 160 code bytes and 20 scale bytes of every down row, and the global scales), and the loader serves them unchanged. The draft tensors are sliced per rank by `draft_plan_tensors` from the draft checkpoint.
- **Caches**: the K, index and ring caches of the 68 layers and the draft's K / V caches (section 2), zero-initialised at `CAP = max_context + 15`; a sequence reset rewinds `past` to 0. A capacity change requires `close()` and `plan()`.
- **Sampling**: greedy only; every argmax resolves ties to the smallest id. Temperature, top-p and request batching are not implemented.

Device-readable step ABI:

- `past` is an int32 [1] device word for the stacks (with `past_max = CAP - 15`). One captured graph replays for every `past <= past_max`; `past_max` bounds the cache rows and selects the kernel image at plan and capture time.
- `positions` (int64 [Q]), `draft_tokens` (int32 [8]) and `accept_override` (int32 [1]) of `head_verify_q8`, and `row_sel` (int32 [1]) of `head_draft_q1` are device tensors read at run time; `accept_len` and `target_predict` are device outputs that the step control and the draft loop consume directly. `dspark_draft.bind_step(past_verify, accept_len, draft_tokens)` binds the verify step's words once, so `run_step(p)` reads the commit rows, the anchor and `P` on the device.
- `accept_override` is 0 for greedy verification. A positive value `k` makes the verify step accept exactly `k` tokens: the runtime uses 8 for prefill chunks and `k` for the last chunk, and an `AcceptancePolicy` in `GenerationConfig` may set it per step for benchmarks; the emitted stream is then not the greedy stream.
- `run()` neither allocates nor synchronises when every output is preallocated, so the step graphs contain no memcpy or host nodes; `plan()` (collective and synchronising), `bind_step()` and `close()` stay outside capture.

## 6. The 8-Rank Form (DCP8 + TP8)

On one node of 8 SM103 (B300) GPUs (`EngineConfig(world_size=8)`) the runtime runs the DSpark MTP step of section 3.1 with three 8-rank modules: `ia_moe_q8_dcp8` for layers 0..67, `HeadVerifyDecodeTp8Wrapper` of `head_verify_q8` for the verify head and `dspark_draft_tp8` for the draft loop. The served model (section 1), the step and its graphs (section 3.1) and the operators outside the kernels with the step ABI (section 5) are those of the 16-rank form; the sharding, the cross-rank exchanges and the cache layout differ. The plain step (section 3.2) and the per-layer modules (section 3.3) have no 8-rank form. The cross-rank memory is mapped with CUDA IPC between the GPUs of the node.

### 6.1 Sharding

World size 8, rank `r`. Every `plan()` receives the tensors already sliced for its rank (the runtime reads them from the 8-rank preshard, which `runtime.preshard` converts from the 16-rank one); the exchanges run inside the kernels, and every rank ends each call with the complete outputs, bit-identical on all ranks.

| Component | Weights per rank | Caches per rank | Cross-rank work |
| --- | --- | --- | --- |
| Sparse layer, attention half (DCP8, inside `ia_moe_q8_dcp8`) | `input_gamma` BF16 [7168]; the query heads `[16 r, 16 r + 16)`: `wq` [4096, 7168], `wo` [7168, 3072] (the columns of these heads); the K head, replicated: `wk` [256, 7168]; the index heads `2 r`, `2 r + 1`: `idx_wq` [256, 7168]; the index K head, replicated: `idx_wk` [128, 7168] (MXFP8 + scales); replicated `q_gamma`, `k_gamma` BF16 [256] and `idx_q_gamma`, `idx_k_gamma`, `idx_compress_query` BF16 [128] | block `b` (16 positions) of the K and index caches at local block slot `j = b // 8` of rank `b % 8`, `L = ceil(ceil(CAP / 16) / 8)` slots: `cache` uint8 [16 L, 1, 256] (K rows `[16 j, 16 j + 16)` for slot `j`), `idx_cache` uint8 [L, 4, 64], `idx_cache_scales` uint8 [L, 4, 8]; `idx_tail` BF16 [32, 128], the same on every rank | each rank appends the new rows of the blocks it owns; the index-Q rows of the 16 index heads are all-gathered and the block selection is merged across the ranks (section 6.2); the Q rows of the 128 heads are all-gathered, every rank attends all 128 heads over its own selected blocks and sends the partial outputs and LSEs of each 16-head group to the rank that owns the group, which merges them; the `o_proj` partials of the 8 ranks are reduce-scattered and all-gathered |
| Sparse layer, MoE half (TP8, inside `ia_moe_q8_dcp8`) | all 384 experts, slice `[640 r, 640 r + 640)` of the 5120-wide intermediate dimension. Layers 4..67 (NVFP4 routed experts): `gate_up_fp4` uint8 [384, 1280, 3584] + `gate_up_fp4_scales` uint8 [384, 1280, 448], `down_fp4` uint8 [384, 7168, 320] + `down_fp4_scales` uint8 [384, 7168, 40], `gate_up_global`, `down_global` FP32 [384]. Layers 0..3 (section 1.2 with 640-wide slices, the four chunks passed as 4 experts): `gate_up` uint8 [4, 1280, 7168] + scales [4, 1280, 224], `down` [4, 7168, 640] + [4, 7168, 20]. Every layer: `sh_gate_up` [1280, 7168] + [1280, 224], `sh_down` [7168, 640] + [7168, 20]; replicated `router`, `bias`, `norm_weight` (about 2.99 GB per rank and NVFP4 layer) | none | the expert and shared-expert partials of the 8 ranks are reduce-scattered (summed in FP32) and all-gathered |
| `head_verify_q8` (`HeadVerifyDecodeTp8Wrapper`) | `lm_head_shard` BF16 [25008, 7168] = vocabulary rows `[25008 r, 25008 r + 25008)`; `norm_gamma` BF16 [7168], replicated | none | the 8 rank winners of every row are merged into the global argmax |
| `dspark_draft_tp8` | per layer: `qkv` [4608, 7168] = this rank's 16 query heads (rows `[4096 r, 4096 r + 4096)` of q_proj) followed by the replicated k_proj and v_proj rows, `o` [7168, 4096] (the columns of this rank's heads), `gate_up` [5120, 7168] (rows `[2560 r, 2560 r + 2560)` of gate and of up), `down` [7168, 2560] (MXFP8 + scales); `fc` BF16 [896, 35840] = output rows `[896 r, 896 r + 896)`; `markov_w2` BF16 [25008, 256] = rows `[25008 r, 25008 r + 25008)`; the norms, `markov_w1` and the shared target tensors as on 16 ranks | per layer `k_cache`, `v_cache` BF16 [CAP, 256], identical on every rank | an FP32 cross-rank sum of the `o_proj` and `down` partials, the all-gather of `fc` before `hidden_norm`, an 8-rank (maximum, lowest id) exchange per draft token |

The numerics of sections 1.1 to 1.4 apply with these slices: in a layer with NVFP4 routed experts `h` is quantized per (token, expert) over the rank's 640 values with a dynamic row scale `s2 = RN(amax x RN(1 / 2688))` of the slice (40 block scales; the 8-rank stack does not read `down_input_global`), its FP32 partial is scaled by `RN(s2 x RN(1 / down_global[e]))` and the 8 rank partials are summed in FP32; the block score of the 8-rank indexer is the FP32 value `RN(m x RN(1 / sqrt(128)))`; every MXFP8 group of 32 of the intermediate dimension lies inside one 640-wide rank slice, so the dense-FFN form of section 1.2 holds unchanged.

Cache footprint at capacity CAP: per sparse layer and rank `16 L x 256 + L x 288` bytes (about 34 bytes per position) plus the 8 KiB ring, 68 layers; the draft adds 5 x 1024 bytes per position on every rank. The cross-rank memory of `ia_moe_q8_dcp8` is about 2.4 GB per rank ([ia_moe_q8_dcp8/README.md](tp8/ia_moe_q8_dcp8/README.md), "Arenas").

### 6.2 Block selection

The selected blocks of a token are those of the rule of section 1.1 (the forced window, then the block score, ties to the smaller block id), computed over the blocks of all ranks. Rank `r` scores the blocks it owns with all 16 index heads, selects its best non-forced blocks and publishes them as candidates to every rank; every rank merges the eight candidate lists by (score descending, block id ascending), so all ranks hold the same selected set. Each rank's attention reads the selected blocks it owns.

### 6.3 Steps and modules

| Order | Graph | Node | Module on 8 ranks |
| --- | --- | --- | --- |
| 1 | `step[p]` | embedding gather | `runtime.step_control` |
| 2 | `step[p]` | layers 0..67 | `ia_moe_q8_dcp8` (one call) |
| 3 | `step[p]` | verify head | `head_verify_q8` (`HeadVerifyDecodeTp8Wrapper`) |
| 4 | `step[p]` | step control | `runtime.step_control` |
| 5 | `loop[p]` | COMMIT | `dspark_draft_tp8` |
| 6 | `loop[p]` | 5 x (ATTN, FFN) | `dspark_draft_tp8` |
| 7 | `loop[p]` | HEAD | `dspark_draft_tp8` |

The token counts, launches and semantics of every row are those of section 3.1. The verify call of the layer stack is the same on both group sizes (`past` = the step's `past_verify[p]` word, `past_max = CAP - 15`), so the graphs `step[p]`, `loop[p]` and `chunk[p]`, the prefill schedule and the throughput definition are those of section 3.1.
