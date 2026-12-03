"""Named barriers for divergent warp-role control flow."""

import cutlass.pipeline as pipeline
from cutlass import Int32
from cutlass.cutlass_dsl import dsl_user_op
from cutlass._mlir.dialects import llvm


class WarpRoleBarrier(pipeline.NamedBarrier):
    """Named barrier shared by warp roles at different instruction sites.

    The legacy bar.sync/bar.arrive forms imply .aligned and require CTA-wide
    converged control flow. Explicit non-aligned PTX supports role branches
    on both CuTe DSL 4.5.2 and newer releases.
    """

    @dsl_user_op
    def arrive(self, *, loc=None, ip=None) -> None:
        llvm.inline_asm(
            None,
            [
                Int32(self.barrier_id).ir_value(loc=loc, ip=ip),
                Int32(self.num_threads).ir_value(loc=loc, ip=ip),
            ],
            "barrier.cta.arrive $0, $1;",
            "r,r,~{memory}",
            has_side_effects=True,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def arrive_and_wait(self, *, loc=None, ip=None) -> None:
        llvm.inline_asm(
            None,
            [
                Int32(self.barrier_id).ir_value(loc=loc, ip=ip),
                Int32(self.num_threads).ir_value(loc=loc, ip=ip),
            ],
            "barrier.cta.sync $0, $1;",
            "r,r,~{memory}",
            has_side_effects=True,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
