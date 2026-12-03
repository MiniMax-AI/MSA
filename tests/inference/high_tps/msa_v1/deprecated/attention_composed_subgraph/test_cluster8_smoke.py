"""Exercise the high-TPS Cluster8 sparse Attention JIT without TP4."""

import torch

from inference.high_tps.msa_v1.deprecated.attention_composed_subgraph.cluster8 import (
    BatchDecodeWithPagedKVCacheWrapper,
)


def main():
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    topk = torch.arange(16, dtype=torch.int32, device=device).view(1, 1, 16)
    topk = topk.expand(8, -1, -1).contiguous()
    page_table = torch.arange(16, dtype=torch.int32, device=device).view(1, 16)
    seq_lens = torch.tensor([2048], dtype=torch.int32, device=device)
    q = torch.zeros((8, 16, 128), dtype=torch.float8_e4m3fn, device=device)
    cache = torch.zeros((16, 1, 128, 64), dtype=torch.uint8, device=device)
    scale = torch.ones((16, 1, 128, 8), dtype=torch.float8_e4m3fn, device=device)
    output = torch.empty((8, 2048), dtype=torch.float8_e4m3fn, device=device)
    output_scale = torch.empty((8192,), dtype=torch.uint8, device=device)

    attention = BatchDecodeWithPagedKVCacheWrapper()
    attention.plan(
        topk,
        page_table,
        seq_lens,
        q_len_per_req=8,
        num_q_heads=16,
        num_kv_heads=1,
        output_mode="mxfp8",
    )

    def run():
        attention._run_cluster(
            q,
            (cache, cache),
            kv_cache_sf=(scale, scale),
            cluster_size=8,
            out=output,
            out_scale=output_scale,
        )

    run()
    torch.cuda.synchronize()
    assert torch.count_nonzero(output).item() == 0

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for _ in range(5):
        graph.replay()
    torch.cuda.synchronize()
    assert torch.count_nonzero(output).item() == 0
    print("PASS high-TPS Cluster8 JIT and Graph replay", flush=True)


if __name__ == "__main__":
    main()
