"""Matrix times a few vectors (N = 1..4): dot products along A's rows."""

from matmul.fork_join import fork_join, pool_is_warm
from matmul.matrix import Matrix
from matmul.tile import Tile
from matmul.workspace import Scratch
from std.collections import Array
from std.math import ceildiv
from std.sys import CompilationTarget, num_physical_cores, simd_width_of, size_of
from std.sys.intrinsics import masked_load


comptime ROWDOT_MAX_N = 4


@always_inline
def _acc_dtype[dtype: DType]() -> DType:
    """f64 accumulates in f64, everything else in f32 (bf16 and f16 widen
    on load, and an f32 sum keeps a long dot product accurate)."""
    return DType.float64 if dtype == DType.float64 else DType.float32


@always_inline
def _lanes[W: Int]() -> SIMD[DType.int32, W]:
    var v = SIMD[DType.int32, W](0)
    comptime for i in range(W):
        v[i] = Int32(i)
    return v


@always_inline
def _rowdot_rows[
    dtype: DType,
    R: Int,
    NC: Int,
    U: Int,
    c_org: MutOrigin,
    a_org: ImmOrigin,
    b_org: Origin,
](
    c: Tile[dtype, c_org],
    a: Tile[dtype, a_org],
    bt: Pointer[Scalar[dtype], b_org],
    bs: Int,
    i0: Int,
):
    """C[i0 .. i0+R, 0 .. NC] = A[i0 .. i0+R, :] times the NC columns of B,
    column j contiguous at bt + j * bs. Each step loads U vectors of every
    column once and feeds them to all R rows."""
    comptime ACC = _acc_dtype[dtype]()
    comptime W = simd_width_of[ACC]()
    comptime STEP = W * U
    var k = a.cols
    var acc = Array[SIMD[ACC, W], R * NC * U](fill=SIMD[ACC, W](0))
    var p = 0
    while p + STEP <= k:
        comptime for u in range(U):
            var bv = Array[SIMD[ACC, W], NC](fill=SIMD[ACC, W](0))
            comptime for j in range(NC):
                bv[j] = (bt + j * bs + p + u * W).unsafe_load[width=W]().cast[ACC]()
            comptime for r in range(R):
                var x = (a.addr(i0 + r, 0) + p + u * W).unsafe_load[width=W]().cast[
                    ACC
                ]()
                comptime for j in range(NC):
                    comptime q = (r * NC + j) * U + u
                    acc[q] = x.fma(bv[j], acc[q])
        p += STEP
    # The rest of K, one vector at a time and the last one masked. A scalar
    # loop over up to 31 steps took longer than the vectors before it
    # (614x2x52 7x, 1192x2x26 14x behind the 12x1 tile).
    comptime if CompilationTarget.has_avx512f():
        var u = 0
        while p < k:
            var mask = _lanes[W]().lt(SIMD[DType.int32, W](Int32(k - p)))
            var bv = Array[SIMD[ACC, W], NC](fill=SIMD[ACC, W](0))
            comptime for j in range(NC):
                bv[j] = masked_load[W](bt + j * bs + p, mask, SIMD[dtype, W](0)).cast[ACC]()
            comptime for r in range(R):
                var x = masked_load[W](a.addr(i0 + r, 0) + p, mask, SIMD[dtype, W](0)).cast[ACC]()
                comptime for j in range(NC):
                    comptime q = (r * NC + j) * U
                    acc[q + u] = x.fma(bv[j], acc[q + u])
            u = (u + 1) % U
            p += W
    comptime for r in range(R):
        var ar = a.addr(i0 + r, 0)
        var cr = c.addr(i0 + r, 0)
        comptime for j in range(NC):
            var v = acc[(r * NC + j) * U]
            comptime for u in range(1, U):
                v += acc[(r * NC + j) * U + u]
            var s = v.reduce_add()
            var bj = bt + j * bs
            for q in range(p, k):
                s += ar[q].cast[ACC]() * bj[q].cast[ACC]()
            cr[j] = s.cast[dtype]()


def _rowdot_run[
    dtype: DType, NC: Int, R: Int, U: Int, b_org: Origin
](
    mut c: Matrix[dtype],
    a: Matrix[dtype],
    bt: Pointer[Scalar[dtype], b_org],
    bs: Int,
):
    """Split A's rows across the cores in R-row groups and run them."""
    var c_view = c.noalias_view()
    var a_view = a.noalias_view()
    var m = a_view.rows
    var k = a_view.cols
    var groups = ceildiv(m, R)
    # Multiply-adds per worker before another core joins: 64K up to N = 2,
    # 128K at N = 3 and 4, where each A load feeds more FMAs and the work
    # runs faster per multiply-add (32x4x1024 2.5x faster on one core than
    # on two; 128x2x700 1.5x faster on two than on one).
    # f16 and bf16 widen every load, so half of that is enough for them, but
    # only while the pool is up.
    comptime HALF = size_of[Scalar[dtype]]() == 2
    comptime PER = (32768 if HALF else 65536) if NC <= 2 else (49152 if HALF else 131072)
    var nw = max(1, min(num_physical_cores(), (m * k * NC) // PER, groups))
    comptime if HALF:
        if nw > 1 and m * k * NC < (1 << 18) and not pool_is_warm():
            nw = 1

    def worker(wid: Int) {imm c_view, imm a_view, imm bt, imm bs, imm m, imm groups, imm nw}:
        var g0 = (wid * groups) // nw
        var g1 = ((wid + 1) * groups) // nw
        for g in range(g0, g1):
            var i0 = g * R
            if i0 + R <= m:
                _rowdot_rows[R=R, NC=NC, U=U](c_view, a_view, bt, bs, i0)
            else:
                comptime for r in range(1, R):
                    if m - i0 == r:
                        _rowdot_rows[R=r, NC=NC, U=U](c_view, a_view, bt, bs, i0)

    if nw == 1:
        worker(0)
    else:
        fork_join(worker, nw)


def rowdot_gemm[
    dtype: DType
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype]):
    """C = A * B for B with 1 to ROWDOT_MAX_N columns: each C element is the
    dot product of a contiguous A row with a contiguous column of B. The
    general kernels tile N in vector-wide panels, so with a few columns they
    leave most lanes idle (1 in 16 at N = 1 for f32) or pad B to a 16-column
    AMX panel. N = 1 reads b in place; wider B is first copied into
    contiguous columns (K x N elements, a few KB). Rows split evenly across
    the cores once A is large enough to pay for the launch.

    Register blocking per N (rows x vectors per row per step, chosen so the
    accumulators and B vectors fit the 32 zmm): 8 x 2 at N = 1 (best of
    4x2, 8x1, 2x4, 8x2), 4 x 2 at N = 2, 4 x 1 at N = 3 and 4."""
    var n = c.cols
    var k = a.cols
    if n == 1:
        _rowdot_run[NC=1, R=8, U=2](c, a, b.noalias_view().addr(0, 0), k)
        return
    var scratch = Scratch(n * k * size_of[Scalar[dtype]]())
    var bt = scratch.ptr.unsafe_bitcast[Scalar[dtype]]()
    var b_view = b.noalias_view()
    for p in range(k):
        var row = b_view.addr(p, 0)
        for j in range(n):
            bt[j * k + p] = row[j]
    if n == 2:
        _rowdot_run[NC=2, R=4, U=2](c, a, bt, k)
    elif n == 3:
        _rowdot_run[NC=3, R=4, U=1](c, a, bt, k)
    else:
        _rowdot_run[NC=4, R=4, U=1](c, a, bt, k)
    scratch.release()
