"""K-split GEMM for small M x N with a deep K."""

from matmul.fork_join import fork_join
from matmul.matrix import Matrix
from matmul.microkernel import compute_dtype
from matmul.nopack import _nopack_rows
from matmul.tile import Tile
from matmul.workspace import Scratch
from std.math import ceildiv
from std.sys import num_physical_cores, simd_width_of, size_of


@always_inline
def _ksplit_slice[
    dtype: DType, cdtype: DType, MR: Int, NR_VECS: Int, NELTS: Int,
    c_org: MutOrigin, a_org: ImmutOrigin, b_org: ImmutOrigin,
](c: Tile[dtype, c_org], a: Tile[dtype, a_org], b: Tile[dtype, b_org]):
    """One worker's K slice: all of C over the slice's columns of A."""
    for i in range(0, a.rows, MR):
        _nopack_rows[dtype, cdtype, MR, NR_VECS, NELTS](
            c, a, b, i, min(MR, a.rows - i)
        )


def ksplit_gemm[
    dtype: DType, MR: Int, NR_VECS: Int
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype]):
    """C = A * B with K split across the cores. Each worker runs the no-pack
    register tile over its K slice into a private partial C (worker 0
    straight into C), then the partials are summed into C.

    The M-parallel no-pack kernel gives each core a few rows, and every
    MR-row block of those rows streams all of B again: on f64 64x64x4096
    (B is 2 MB) each core read B three times from L3 and ran at half of
    MKL. Split by K, each core streams only its quarter of B, which stays in
    its L2 across the row blocks, and the partial sums cost M x N adds per
    extra core. For storage dtypes that compute natively (f32, f64): the
    partials are kept in the storage dtype."""
    comptime CDT = compute_dtype[dtype]()
    comptime assert CDT == dtype, "ksplit_gemm keeps partials in the storage dtype"
    comptime NELTS = simd_width_of[CDT]()
    var c_view = c.noalias_view()
    var a_view = a.noalias_view()
    var b_view = b.noalias_view()
    var m = a_view.rows
    var n = c_view.cols
    var k = a_view.cols
    var nw = num_physical_cores()
    var mn = m * n
    var scratch = Scratch(max(1, (nw - 1) * mn) * size_of[Scalar[dtype]]())
    var parts = scratch.ptr.bitcast[Scalar[dtype]]()

    def worker(wid: Int) {read c_view, read a_view, read b_view, read parts, read m, read n, read k, read nw, read mn}:
        # K slices on 64-element boundaries so each A row slice starts on a
        # cache line when A's rows do.
        var steps = ceildiv(k, 64)
        var k0 = min(k, ((wid * steps) // nw) * 64)
        var k1 = min(k, (((wid + 1) * steps) // nw) * 64)
        if k1 <= k0:
            # An empty slice still owns a partial: zero it.
            if wid > 0:
                for e in range(mn):
                    parts[(wid - 1) * mn + e] = Scalar[dtype](0)
            return
        var aw = Tile(a_view.ptr + k0, m, k1 - k0, a_view.stride)
        var bw = Tile(b_view.addr(k0, 0), k1 - k0, n, b_view.stride)
        if wid == 0:
            _ksplit_slice[dtype, CDT, MR, NR_VECS, NELTS](c_view, aw, bw)
        else:
            _ksplit_slice[dtype, CDT, MR, NR_VECS, NELTS](
                Tile(parts + (wid - 1) * mn, m, n, n), aw, bw
            )

    fork_join(worker, nw)

    # Sum the partials into C row by row (C is m x n with stride n).
    for w in range(1, nw):
        var src = parts + (w - 1) * mn
        var e = 0
        while e + NELTS <= mn:
            var v = (c_view.ptr + e).load[width=NELTS]()
            (c_view.ptr + e).store(v + (src + e).load[width=NELTS]())
            e += NELTS
        while e < mn:
            c_view.ptr[e] = c_view.ptr[e] + src[e]
            e += 1
    scratch.release()
