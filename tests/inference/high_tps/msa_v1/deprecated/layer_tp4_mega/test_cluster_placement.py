"""The megakernel must not depend on where the hardware places its clusters.

The 144-CTA grid asks for 2-CTA clusters with a preferred size of 8. When other
kernels hold SMs at launch, the hardware may form the 8-CTA clusters on any
eight-block region (e.g. blocks [136, 144)) and 2-CTA clusters inside [0, 120).
A kernel that derives roles from ``blockIdx.x`` then runs wrong roles: it
deadlocks or writes wrong results.

This test replays a CUDA graph (two launches per replay on one TP4 workspace)
while a spin kernel on another stream holds N SMs at each replay's launch and
releases them shortly after, so the whole grid still becomes co-resident. Every
replay's cache, selection and FP8 storage must be bit-identical to a replay
with no SMs held. Floating TP-reduction outputs use the existing tolerance,
and no replay may hang (the fixture aborts with KERNEL_DEADLOCK_TIMEOUT).

The whole-layer schedule requires the canonical 15 eight-CTA + 12 two-CTA
clusters. MegaAttention also supports surplus eight-CTA clusters and the
14 eight-CTA + 16 two-CTA shape. Other shapes trap explicitly.

``--kernel mega_atten`` runs the same check on the attention-only MegaKernel,
which shares the placement code; it compares Q/QI, TopK, attention output and
scales, the attention residual, the post-attention norm and the cache bytes.
``--kernel mega_atten_moe`` runs SGLang's Q8 verify sequence instead: the
attention-only MegaKernel, then the token-parallel MoE on its outputs, and
also compares the MoE output.

    torchrun --standalone --nproc-per-node=4 \\
        -m tests.inference.high_tps.msa_v1.deprecated.layer_tp4_mega.test_cluster_placement [--kernel mega_atten]
"""

import argparse
import json
import os
import uuid

import torch
import torch.distributed as dist
from torch.utils.cpp_extension import load_inline

from inference.high_tps.msa_v1.common.communication import (
    create_tp_allreduce_workspace,
    destroy_tp_allreduce_workspace,
)
from inference.high_tps.msa_v1.deprecated.common.jit import (
    get_m3_decode_mega_atten_variant,
    get_m3_decode_variant,
)
from inference.high_tps.msa_v1.deprecated.moe_tp4 import (
    create_moe_runner,
    create_moe_tp_context,
)
from tests.inference.high_tps.msa_v1.common.m3_decode_fixture import (
    configure_router,
    indexer_variant_configuration,
    launch,
    launch_mega_atten,
    make_model_weights,
    make_slot,
    synchronize_checked,
)
from tests.inference.high_tps.msa_v1.deprecated.layer_tp4_mega.test_capacity_plan import (
    CACHE_FIELDS,
    EXACT_FIELDS,
    OUTPUT_FIELDS,
)
from tests.inference.high_tps.msa_v1.deprecated.moe_tp4.test_reference import make_operands

# One hog CTA per SM: its shared memory leaves no room for a megakernel CTA.
HOG_SMEM_BYTES = 200 * 1024
# Byte offset of the scheduler's reshaped-cluster counter in the TP4 workspace: shared control at
# 196608 + 256 (768 bytes), then the scheduler's InvocationState (field at 88).
RESHAPED_OFFSET = 196608 + 256 + 768 + 88
# Hold times cycle per replay; the short ones release the SMs while the launch is still
# forming clusters, which is when the hardware forms non-canonical cluster mixes.
HOLD_US = (5, 15, 30, 100, 300)

_HOG_SOURCE = r"""
#include <chrono>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

__global__ void hold_sms(int *started, unsigned long long hold_ns) {
  extern __shared__ char smem[];
  if (threadIdx.x != 0) {
    return;
  }
  unsigned long long start, now;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
  smem[0] = 1;
  atomicAdd_system(started, 1);
  do {
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
  } while (now - start < hold_ns);
}

static int *started_host = nullptr;

// Clusters the attention-only kernel has run in another shape's slots on this workspace
// (SchedulerStorage::invocation.reshaped_clusters, never reset).
int64_t reshaped_clusters(int64_t unicast_ptr) {
  unsigned value = 0;
  TORCH_CHECK(cudaMemcpy(&value, reinterpret_cast<char *>(unicast_ptr) + RESHAPED_OFFSET,
                         sizeof(value), cudaMemcpyDeviceToHost) == cudaSuccess);
  return value;
}

// Launches `ctas` hog CTAs on the current stream and returns once all of them
// are resident (false if they did not all start within two seconds).
// With cluster > 1 the hog runs in clusters of that size: an 8-CTA hog holds whole eight-SM
// cluster slots, which makes the next launch form fewer 8-CTA clusters.
bool hold(int64_t ctas, int64_t hold_ns, int64_t smem_bytes, int64_t cluster) {
  if (started_host == nullptr) {
    TORCH_CHECK(cudaHostAlloc(&started_host, sizeof(int), cudaHostAllocMapped) == cudaSuccess);
    TORCH_CHECK(cudaFuncSetAttribute(hold_sms, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     static_cast<int>(smem_bytes)) == cudaSuccess);
    TORCH_CHECK(cudaFuncSetAttribute(hold_sms, cudaFuncAttributeNonPortableClusterSizeAllowed,
                                     1) == cudaSuccess);
  }
  *reinterpret_cast<int volatile *>(started_host) = 0;
  int *started_device = nullptr;
  TORCH_CHECK(cudaHostGetDevicePointer(&started_device, started_host, 0) == cudaSuccess);
  cudaLaunchAttribute attribute{};
  attribute.id = cudaLaunchAttributeClusterDimension;
  attribute.val.clusterDim.x = static_cast<unsigned>(cluster);
  attribute.val.clusterDim.y = 1;
  attribute.val.clusterDim.z = 1;
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(static_cast<unsigned>(ctas), 1, 1);
  config.blockDim = dim3(32, 1, 1);
  config.dynamicSmemBytes = static_cast<size_t>(smem_bytes);
  config.stream = c10::cuda::getCurrentCUDAStream();
  config.attrs = &attribute;
  config.numAttrs = 1;
  TORCH_CHECK(cudaLaunchKernelEx(&config, hold_sms, started_device,
                                 static_cast<unsigned long long>(hold_ns)) == cudaSuccess);
  auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
  while (*reinterpret_cast<int volatile *>(started_host) < ctas) {
    if (std::chrono::steady_clock::now() > deadline) {
      return false;
    }
  }
  return true;
}
""".replace("RESHAPED_OFFSET", str(RESHAPED_OFFSET))


# The attention-only kernel stops at the post-attention norm: no Router outputs.
MEGA_ATTEN_FIELDS = ("q", "indexer_q", "kv_block_indexes", "output", "output_sf",
                     "split_attention_residual", "post_attention_norm", *CACHE_FIELDS)


def _bytes(tensor):
    return tensor.view(torch.uint8)


def _fields(kernel):
    if kernel.startswith("mega_atten"):
        return MEGA_ATTEN_FIELDS
    return tuple(name for name in (*OUTPUT_FIELDS, *CACHE_FIELDS) if name in EXACT_FIELDS)


def _snapshot(slot, kernel, moe_plan=None):
    snapshot = {name: getattr(slot, name).clone() for name in _fields(kernel)}
    if moe_plan is not None:
        snapshot["moe_output"] = moe_plan.output.clone()
    return snapshot


def _differences(actual, expected):
    differences = []
    for name, value in expected.items():
        if value.dtype in (torch.bfloat16, torch.float16, torch.float32):
            equal = torch.allclose(actual[name].float(), value.float(), rtol=0.05, atol=0.05)
        else:
            equal = torch.equal(_bytes(actual[name]), _bytes(value))
        if not equal:
            differences.append(name)
    return differences


def _make_slot(device, rank, kv_len, q, weights, seed, kernel):
    slot = make_slot(device, rank, kv_len, seed, weights)
    slot.post_attention_rms_weight.fill_(0.125)
    slot.slot_mapping[:8 - q] = -1
    configure_router(slot, slot.layer_input, min(20, 4 * q), q_len=q)
    for name in _fields(kernel):
        if name not in CACHE_FIELDS:
            _bytes(getattr(slot, name)).zero_()
    return slot


def _launch(slot, workspace, q, kernel, moe_plan=None, *, enable_placement=True, wait_timeout_s=0.0):
    if kernel.startswith("mega_atten"):
        launch_mega_atten(slot, workspace, materialize_topk=True,
                         enable_placement=enable_placement, wait_timeout_s=wait_timeout_s)
        if moe_plan is not None:
            moe_plan.run()
    else:
        launch(slot, workspace, materialize_topk=True, logical_q_len=q)


def _capture(slot, workspace, device, q, stream, kernel, moe_plan=None, *,
             enable_placement=True, wait_timeout_s=0.0):
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        _launch(slot, workspace, q, kernel, moe_plan, enable_placement=enable_placement,
                wait_timeout_s=wait_timeout_s)
    synchronize_checked(device, f"q{q} precapture")
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
        # Two "layers" per replay: consecutive launches on one workspace must
        # exercise consecutive invocation generations (legacy whole-layer uses grid ids).
        for _ in range(2):
            _launch(slot, workspace, q, kernel, moe_plan, enable_placement=enable_placement,
                    wait_timeout_s=wait_timeout_s)
    synchronize_checked(device, f"q{q} capture")
    dist.barrier()
    return graph


def _time_eager(slot, workspace, device, q, iterations, kernel, moe_plan=None):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(3):
        _launch(slot, workspace, q, kernel, moe_plan)
    synchronize_checked(device, f"q{q} timing warmup")
    dist.barrier()
    start.record()
    for _ in range(iterations):
        _launch(slot, workspace, q, kernel, moe_plan)
    end.record()
    synchronize_checked(device, f"q{q} timing")
    dist.barrier()
    return start.elapsed_time(end) * 1000.0 / iterations


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kv-len", type=int, default=8192)
    parser.add_argument("--q", type=int, nargs="+", default=[1, 8])
    parser.add_argument("--held-sms", type=int, nargs="+", default=[0, 11, 23])
    parser.add_argument("--replays", type=int, default=150)
    parser.add_argument("--timing-iterations", type=int, default=200)
    parser.add_argument("--hold-us", type=int, nargs="+", default=list(HOLD_US),
                        help="hog hold times cycled per replay")
    parser.add_argument("--hog-cluster", type=int, default=1,
                        help="hog cluster size (8 makes the launch form fewer 8-CTA clusters)")
    parser.add_argument("--kernel", choices=("mega", "mega_atten", "mega_atten_moe"),
                        default="mega")
    parser.add_argument("--expect-canonical-rejection", action="store_true",
                        help="disable placement and require a non-canonical launch to fail")
    args = parser.parse_args()
    if args.expect_canonical_rejection and (args.kernel != "mega_atten" or len(args.q) != 1):
        parser.error("canonical rejection requires --kernel mega_atten and one --q value")
    rank = int(os.environ["RANK"])
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("gloo")
    if dist.get_world_size() != 4:
        raise RuntimeError("cluster placement test requires single-node TP4")

    hog = load_inline("m3_decode_sm_hog",
                      cpp_sources="bool hold(int64_t, int64_t, int64_t, int64_t);\n"
                                  "int64_t reshaped_clusters(int64_t);",
                      cuda_sources=_HOG_SOURCE, functions=["hold", "reshaped_clusters"],
                      verbose=False)
    items, wave_balanced = indexer_variant_configuration(args.kv_len)
    for q in args.q:
        if args.kernel.startswith("mega_atten"):
            get_m3_decode_mega_atten_variant(
                enable_placement=not args.expect_canonical_rejection,
                wait_deadline=args.expect_canonical_rejection,
            )
        else:
            get_m3_decode_variant(indexer_topk_items_per_thread=items,
                                  wave_balanced_indexer_pages=wave_balanced,
                                  mask_padded_moe_routes=q < 8)
    dist.barrier()
    moe_context = None
    if args.kernel == "mega_atten_moe":
        if args.q != [8]:
            raise ValueError("mega_atten_moe models SGLang's Q8 verify step: use --q 8")
        identifiers = ["cluster-placement-" + uuid.uuid4().hex if rank == 0 else None]
        dist.broadcast_object_list(identifiers, src=0)
        # The MoE context's NVLS workspace also serves the attention kernel, as in SGLang.
        moe_context = create_moe_tp_context(group_id=identifiers[0], backend="mega")
        workspace = moe_context.mega_workspace
    else:
        workspace = create_tp_allreduce_workspace(
            rank, 4, f"cluster-placement-{os.environ['MASTER_PORT']}", 0, device.index
        )
    failures = 0
    try:
        if args.expect_canonical_rejection:
            q = args.q[0]
            weights = make_model_weights(device, 20261020 + rank * 100003, zero_math=False)
            slot = _make_slot(device, rank, args.kv_len, q, weights, 20261020, args.kernel)
            stream = torch.cuda.Stream(device=device)
            hog_stream = torch.cuda.Stream(device=device)
            graph = _capture(slot, workspace, device, q, stream, args.kernel,
                             enable_placement=False, wait_timeout_s=0.5)
            # The deadline lets peers terminate even if only one rank rejects placement.
            # Every rank reports after each attempt. A trapped rank must never
            # leave its peers blocked at the next distributed barrier.
            for held in args.held_sms:
                for replay in range(args.replays):
                    dist.barrier()
                    rejected = False
                    try:
                        with torch.cuda.stream(hog_stream):
                            assert hog.hold(held, args.hold_us[replay % len(args.hold_us)] * 1000,
                                            HOG_SMEM_BYTES, args.hog_cluster)
                        with torch.cuda.stream(stream):
                            graph.replay()
                        synchronize_checked(device, "canonical placement rejection")
                    except RuntimeError as error:
                        if "launch failure" not in str(error):
                            raise
                        rejected = True
                    outcomes = [None] * dist.get_world_size()
                    dist.all_gather_object(outcomes, rejected)
                    if any(outcomes):
                        if rank == 0:
                            print(f"PASS canonical placement rejection ranks={outcomes}", flush=True)
                        dist.destroy_process_group()
                        # CUDA trap invalidates the context; no NVLS teardown is legal.
                        os._exit(0)
            raise AssertionError("non-canonical placement was not triggered")
        for q in args.q:
            seed = 20261020 + q
            weights = make_model_weights(device, seed + rank * 100003, zero_math=False)
            slot = _make_slot(device, rank, args.kv_len, q, weights, seed, args.kernel)
            moe_plan = None
            if moe_context is not None:
                moe_weights, _, _ = make_operands(device, rank, 20, seed, random_routes=False)
                runner = create_moe_runner(weights=moe_weights, tp_context=moe_context,
                                           backend="mega")
                moe_plan = runner.prepare(q_len=q, hidden=slot.post_attention_norm,
                                          residual=slot.split_attention_residual)
            if args.timing_iterations > 0:
                print(json.dumps({"rank": rank, "kernel": args.kernel, "q": q,
                                  "kv_len": args.kv_len,
                                  "eager_run_us": round(_time_eager(
                                      slot, workspace, device, q,
                                      args.timing_iterations, args.kernel, moe_plan), 2)}),
                      flush=True)
            stream = torch.cuda.Stream(device=device)
            hog_stream = torch.cuda.Stream(device=device)
            graph = _capture(slot, workspace, device, q, stream, args.kernel, moe_plan)
            graph.replay()
            synchronize_checked(device, f"q{q} reference")
            reference = _snapshot(slot, args.kernel, moe_plan)
            for held in args.held_sms:
                mismatched = 0
                first = None
                not_resident = 0
                reshaped_before = hog.reshaped_clusters(workspace.unicast_ptr)
                for replay in range(args.replays):
                    dist.barrier()
                    if held:
                        with torch.cuda.stream(hog_stream):
                            hold_ns = args.hold_us[replay % len(args.hold_us)] * 1000
                            not_resident += not hog.hold(held, hold_ns, HOG_SMEM_BYTES, args.hog_cluster)
                    with torch.cuda.stream(stream):
                        graph.replay()
                    synchronize_checked(device, f"q{q} held{held} replay{replay}")
                    diff = _differences(_snapshot(slot, args.kernel, moe_plan), reference)
                    if diff:
                        mismatched += 1
                        first = first or {"replay": replay, "fields": diff}
                failures += mismatched
                print(json.dumps({"rank": rank, "kernel": args.kernel, "q": q, "held_sms": held,
                                  "hog_cluster": args.hog_cluster,
                                  "replays": args.replays, "launches": 2 * args.replays,
                                  "mismatched_replays": mismatched, "first_mismatch": first,
                                  "hog_not_resident": not_resident,
                                  "reshaped_clusters": hog.reshaped_clusters(
                                      workspace.unicast_ptr) - reshaped_before}), flush=True)
            del graph, moe_plan
        totals = [None] * dist.get_world_size()
        dist.all_gather_object(totals, failures)
        if rank == 0:
            print("PASS cluster placement" if sum(totals) == 0
                  else f"FAIL {sum(totals)} mismatched replays", flush=True)
        if sum(totals):
            raise SystemExit(1)
    finally:
        if moe_context is not None:
            moe_context.close()
        else:
            destroy_tp_allreduce_workspace(workspace)
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
