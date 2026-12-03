"""TP4 workspace peer mappings on four GPUs (one TP4 group).

Every rank writes a rank pattern into its own unicast allocation, reads every peer's allocation
through its peer mapping, and stores into a peer's allocation that the peer then reads locally;
plus the plain (no peer mappings) path:

    torchrun --standalone --nproc-per-node=4 -m tests.inference.high_tps.msa_v1.common.test_peer_mappings
"""
import os

import torch
import torch.distributed as dist

from inference.high_tps.msa_v1.common.communication import (
    create_tp_allreduce_workspace,
    destroy_tp_allreduce_workspace,
)

N = 1 << 20  # bytes per check region (at the workspace's end: away from the mailbox layout's start)


def main():
    rank = int(os.environ["RANK"])
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("gloo")
    port = os.environ["MASTER_PORT"]
    plain = create_tp_allreduce_workspace(rank, 4, f"peer-test-plain-{port}", 0, device.index)
    assert not plain.peer_mapped and plain.peer_ptrs == [0, 0, 0, 0]
    destroy_tp_allreduce_workspace(plain)
    ws = create_tp_allreduce_workspace(rank, 4, f"peer-test-{port}", 0, device.index, requested_size=64 << 20,
                                       peer_mappings=True)
    ptrs = ws.peer_ptrs
    assert ws.peer_mapped and ptrs[rank] == ws.unicast_ptr and all(p != 0 for p in ptrs), ptrs
    assert len(set(ptrs)) == 4, ptrs
    own = ws.peer_bytes(rank)
    size = own.numel()
    region_a, region_b = size - 2 * N, size - N
    own[region_a:region_a + N].fill_(rank + 1)
    own[region_b:region_b + N].zero_()
    torch.cuda.synchronize(); dist.barrier()
    errors = 0
    for r in range(4):
        if r == rank:
            continue
        view = ws.peer_bytes(r)[region_a:region_a + N]
        errors += int((view != r + 1).sum().item())
    # every rank stores its id into region b of the next rank, at offset 4 * rank (4 bytes per writer)
    nxt = (rank + 1) % 4
    ws.peer_bytes(nxt)[region_b + 4 * rank:region_b + 4 * rank + 4].fill_(0x40 + rank)
    torch.cuda.synchronize(); dist.barrier()
    prev = (rank + 3) % 4
    got = own[region_b + 4 * prev:region_b + 4 * prev + 4]
    errors += int((got != 0x40 + prev).sum().item())
    errors += int((own[region_b:region_b + 4 * prev] != 0).sum().item())
    total = torch.tensor([errors]); dist.all_reduce(total)
    torch.cuda.synchronize(); dist.barrier()
    destroy_tp_allreduce_workspace(ws)
    if rank == 0:
        print(f"PEER_MAPPINGS {'PASS' if int(total) == 0 else 'FAIL'} errors={int(total)} size={size}", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
