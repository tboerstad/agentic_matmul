"""Matrix times vector (N = 1): one dot product per row of A."""

from matmul.fork_join import fork_join
from matmul.matrix import Matrix
from matmul.tile import Tile
from std.math import ceildiv
from std.sys import num_physical_cores, simd_width_of


comptime _ROWS = 8  # A rows per pass: each B vector load feeds eight FMAs
comptime _UNROLL = 2  # vectors per row per step


@always_inline
def _acc_dtype[dtype: DType]() -> DType:
    """f64 accumulates in f64, everything else in f32 (bf16 and f16 widen
    on load, and an f32 sum keeps a long dot product accurate)."""
    return DType.float64 if dtype == DType.float64 else DType.float32


@always_inline
def _rowdot_rows[
    dtype: DType, R: Int, c_org: MutOrigin, a_org: ImmutOrigin, b_org: ImmutOrigin
](
    c: Tile[dtype, c_org],
    a: Tile[dtype, a_org],
    bv: UnsafePointer[Scalar[dtype], b_org],
    i0: Int,
):
    """C[i0 .. i0+R, 0] = A[i0 .. i0+R, :] . b."""
    comptime ACC = _acc_dtype[dtype]()
    comptime W = simd_width_of[ACC]()
    comptime STEP = W * _UNROLL
    var k = a.cols
    var acc = InlineArray[SIMD[ACC, W], R * _UNROLL](fill=SIMD[ACC, W](0))
    var p = 0
    while p + STEP <= k:
        comptime for u in range(_UNROLL):
            var b = (bv + p + u * W).load[width=W]().cast[ACC]()
            comptime for r in range(R):
                var x = (a.addr(i0 + r, 0) + p + u * W).load[width=W]()
                acc[r * _UNROLL + u] = x.cast[ACC]().fma(
                    b, acc[r * _UNROLL + u]
                )
        p += STEP
    comptime for r in range(R):
        var v = acc[r * _UNROLL]
        comptime for u in range(1, _UNROLL):
            v += acc[r * _UNROLL + u]
        var s = v.reduce_add()
        var ar = a.addr(i0 + r, 0)
        for q in range(p, k):
            s += ar[q].cast[ACC]() * bv[q].cast[ACC]()
        c.addr(i0 + r, 0)[0] = s.cast[dtype]()


def rowdot_gemm[
    dtype: DType
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype]):
    """C = A * b for a single-column B: each C element is the dot product of
    a contiguous A row with the contiguous b. The general kernels tile N in
    vector-wide panels, so with N = 1 they use 1 lane in 16 (f32) or pad b
    to a 16-column AMX panel. Rows split evenly across the cores once A is
    large enough to pay for the launch."""
    var c_view = c.noalias_view()
    var a_view = a.noalias_view()
    var bv = b.noalias_view().addr(0, 0)
    var m = a_view.rows
    var k = a_view.cols
    var groups = ceildiv(m, _ROWS)
    # About 64K multiply-adds per worker before another core joins.
    var nw = max(1, min(num_physical_cores(), (m * k) // 65536, groups))

    def worker(wid: Int) {read c_view, read a_view, read bv, read m, read groups, read nw}:
        var g0 = (wid * groups) // nw
        var g1 = ((wid + 1) * groups) // nw
        for g in range(g0, g1):
            var i0 = g * _ROWS
            if i0 + _ROWS <= m:
                _rowdot_rows[R=_ROWS](c_view, a_view, bv, i0)
            else:
                for i in range(i0, m):
                    _rowdot_rows[R=1](c_view, a_view, bv, i)

    if nw == 1:
        worker(0)
    else:
        fork_join(worker, nw)
