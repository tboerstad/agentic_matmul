"""The five cases: one kernel per solver schedule.

Each function below is one line of schedule. The tile, unroll, blocking and
split values are copied from the `python -m solver solve` output recorded in
docs/SCRATCH_KERNELS.md (machine spec scratch/machine/vm_live.json). The
drivers they call implement the schedule's loop order and packing.
"""

from matmul.matrix import Matrix
from scratch.amx import amx_gemm
from scratch.ksplit import ksplit_gemm
from scratch.packed import packed_gemm
from scratch.workspace import Workspace


def prefill_f64(
    mut c: Matrix[DType.float64],
    a: Matrix[DType.float64],
    b: Matrix[DType.float64],
    mut ws: Workspace,
):
    """96x11008x2048 f64. tile=5x(5Z+0Y) ku=2 kc=512 mc=96 nc=80
    order=kc_mc_nc par=(1,1,4) packA=none packB=none."""
    ksplit_gemm[DType.float64, 5, 5, 2](c, a, b, 512, 80, 4, ws)


def decode_f64(
    mut c: Matrix[DType.float64],
    a: Matrix[DType.float64],
    b: Matrix[DType.float64],
    mut ws: Workspace,
):
    """1x11008x2048 f64. tile=1x(15Z+0Y) ku=1 kc=512 mc=1 nc=240
    order=kc_mc_nc par=(1,1,4) packA=none packB=none."""
    ksplit_gemm[DType.float64, 1, 15, 1](c, a, b, 512, 240, 4, ws)


def sq2048_f64(
    mut c: Matrix[DType.float64],
    a: Matrix[DType.float64],
    b: Matrix[DType.float64],
    mut ws: Workspace,
):
    """2048x2048x2048 f64. tile=6x(4Z+0Y) ku=4 kc=1024 mc=2048 nc=128
    order=nc_kc_mc par=(1,4,1) packA=shared packB=per_worker_panel."""
    packed_gemm[DType.float64, 6, 4, 4, True](c, a, b, 1024, 128, 4, ws)


def sq512_f32(
    mut c: Matrix[DType.float32],
    a: Matrix[DType.float32],
    b: Matrix[DType.float32],
    mut ws: Workspace,
):
    """512x512x512 f32. tile=6x(4Z+0Y) ku=4 kc=128 mc=512 nc=64
    order=nc_kc_mc par=(1,4,1) packA=none packB=per_worker_panel."""
    packed_gemm[DType.float32, 6, 4, 4, False](c, a, b, 128, 64, 4, ws)


def sq2048_bf16(
    mut c: Matrix[DType.bfloat16],
    a: Matrix[DType.bfloat16],
    b: Matrix[DType.bfloat16],
    mut ws: Workspace,
) raises:
    """2048x2048x2048 bf16. engine=amx tile=32x(2 tiles) kc=2048 mc=32
    nc=192 order=grid2d_rowblock par=(1,4,1,2d) packA=none
    packB=per_worker_group."""
    amx_gemm(c, a, b, 2048, 192, 4, ws)
