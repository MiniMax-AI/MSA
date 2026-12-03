"""Cluster shared-memory addressing across supported CuTe DSL versions."""

import inspect

import cutlass.cute as cute  # noqa: PLR0402 - repository CuTe import convention
from cutlass import Int32
from cutlass._mlir.dialects import nvvm
from cutlass.cutlass_dsl import dsl_user_op


@cute.jit
def map_cluster_smem_ptr(smem_ptr: cute.Pointer, peer_rank: Int32) -> cute.Pointer:
    """Map an unswizzled peer address for an explicit CLUSTER load/store atom."""
    peer_ptr = cute.arch.map_dsmem_ptr(smem_ptr, peer_rank)
    # DSL 4.8 types mapa results as DSMEM, but CopyS2ROp/CopyR2SOp verify
    # SMEM operands even with SharedSpace.CLUSTER. Keep the mapped address
    # bits and the 4.5.2 pointer representation; the copy atom must select
    # ld/st.shared::cluster. Never use this pointer with a CTA-local copy.
    return cute.make_ptr(
        smem_ptr.dtype,
        peer_ptr.toint(),
        mem_space=cute.AddressSpace.smem,
        assumed_align=smem_ptr.alignment,
    )


_MBARRIER_HAS_SCOPE = "scope" in inspect.signature(cute.arch.mbarrier_arrive).parameters


@dsl_user_op
def arrive_cluster_barrier(mbar_ptr, peer_rank=None, *, loc=None, ip=None):
    """Publish cross-CTA data or lifetime completion with cluster scope."""
    if _MBARRIER_HAS_SCOPE:
        # Newer DSL versions default remote arrivals to CTA scope. Cross-CTA
        # handoffs must release memory effects to the whole cluster.
        cute.arch.mbarrier_arrive(
            mbar_ptr, peer_rank, scope=nvvm.MemScopeKind.CLUSTER, loc=loc, ip=ip
        )
    else:
        # DSL 4.5.2 has no scope argument and retains its remote-cluster lowering.
        cute.arch.mbarrier_arrive(mbar_ptr, peer_rank, loc=loc, ip=ip)
