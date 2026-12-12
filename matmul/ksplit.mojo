"""K-split GEMM for small M x N with a deep K."""

from matmul.cpu_cache import l2_cache_size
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
    """One worker's K slice: all of C over the slice's columns of A.

    Every MR-row block streams the slice of B. With more than one row block
    and a slice past the L2, the blocks would each fetch it again from L3
    (f32 10x943x4156: a 3.9 MB slice per core, read twice), so the slice is
    walked in column chunks of at most half the L2, all row blocks per chunk:
    10x943x4156 1.29x, 16x943x4156 1.5x, 24x300x8000 1.56x. Chunking slices
    between half and all of the L2 lost on N = 256 (32x256x8000 0.94x)."""
    var cw = b.cols
    if a.rows > MR:
        comptime elem = size_of[Scalar[dtype]]()
        comptime VW = NR_VECS * NELTS
        var l2 = l2_cache_size()
        if l2 > 0 and b.rows * b.cols * elem > l2:
            cw = max(VW, (l2 // (2 * b.rows * elem)) // VW * VW)
    for j0 in range(0, b.cols, cw):
        var w = min(cw, b.cols - j0)
        var cc = Tile[dtype, c_org](c.ptr + j0, c.rows, w, c.stride)
        var bc = Tile[dtype, b_org](b.ptr + j0, b.rows, w, b.stride)
        for i in range(0, a.rows, MR):
            _nopack_rows[dtype, cdtype, MR, NR_VECS, NELTS](
                cc, a, bc, i, min(MR, a.rows - i)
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
    # At most one worker per 64-deep slice, so every worker (worker 0 above
    # all, which writes C itself) owns a nonempty slice.
    var nw = max(1, min(num_physical_cores(), ceildiv(k, 64)))
    var mn = m * n
    var scratch = Scratch(max(1, (nw - 1) * mn) * size_of[Scalar[dtype]]())
    var parts = scratch.ptr.bitcast[Scalar[dtype]]()

    def worker(wid: Int) {read c_view, read a_view, read b_view, read parts, read m, read n, read k, read nw, read mn}:
        # K slices on 64-element boundaries so each A row slice starts on a
        # cache line when A's rows do.
        var steps = ceildiv(k, 64)
        var k0 = min(k, ((wid * steps) // nw) * 64)
        var k1 = min(k, (((wid + 1) * steps) // nw) * 64)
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
