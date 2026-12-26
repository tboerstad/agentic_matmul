"""bf16 few-row kernels that read B in place and widen it inside the tile.

`widen_ksplit_gemm` copies each worker's K slice of B to f32 before its tile
runs. With 2-31 rows each element of B feeds only that many FMAs, and the
copy (four bytes written per element, through L2) cost a quarter of the
call: bf16 18x85x7562 ran at 0.7x of f32. Here each B vector is widened as
the tile loads it (vpmovzxwd + shift, two uops per vector and K step), so a
tall tile shares that cost over its rows: the rows are cut into even blocks
of at most MRMAX, each on a tile of as many vectors as fit 32 registers
with the B vectors and the A broadcast (10-14 rows x 2, 7-9 x 3, up to
6 x 4). One-vector tiles of 15+ rows lost to two blocks of 9 x 3 (18x85x7562
0.75x), so the blocks stop at 14 rows.

A is widened to f32 one row block at a time into a buffer with a constant
row stride, so every A broadcast is one register plus a displacement (with
a run-time stride the taller tiles ran out of address registers) and the
rows do not share an L1 set.

Two drivers: a K split with f32 partials for a deep K over a narrow N
(`bf16_ksplit_gemm`), and a column split that narrows straight into C for a
shallow K over a wide N (`bf16_ncols_gemm`). AVX-512 only (16-lane f32);
written over the storage dtype, measured and dispatched for bf16 only.
A vdpbf16ps tile on the same drivers (B pair-interleaved on load, A pairs
broadcast from source) ran at 0.6-0.7x of these FMA tiles.
"""

from matmul.cpu_cache import physical_cores
from matmul.fork_join import fork_join
from matmul.matrix import Matrix
from matmul.tile import Tile
from matmul.workspace import Scratch
from std.math import ceildiv
from std.sys import num_physical_cores
from std.sys.intrinsics import masked_load, masked_store

comptime F32 = DType.float32


@no_inline
def _bf_tile[
    R: Int, V: Int, MASKED: Bool, ACC: Bool, ODT: DType, AS: Int, SDT: DType,
    c_org: MutOrigin, b_org: ImmOrigin,
](
    c: Tile[ODT, c_org],
    aw: Pointer[Float32, MutUntrackedOrigin],
    b: Tile[SDT, b_org],
    i: Int,
):
    """Rows [i, i+R) of C over c.cols <= 16 V columns and the b.rows K steps
    of the views: `c` and `b` start at the tile's first column, `aw` holds
    the R rows of A in f32, AS elements apart. ACC adds to C. MASKED reads
    and writes the last vector through a lane mask."""
    var k = b.rows
    var lane = SIMD[DType.int32, 16]()
    comptime for e in range(16):
        lane[e] = Int32(e)
    var mask = lane.lt(SIMD[DType.int32, 16](Int32(c.cols - (V - 1) * 16)))
    var acc = Array[SIMD[F32, 16], R * V](fill=SIMD[F32, 16](0))
    comptime if ACC:
        comptime for r in range(R):
            comptime for v in range(V):
                comptime if MASKED and v == V - 1:
                    acc[r * V + v] = masked_load[16](
                        c.addr(i + r, v * 16), mask, SIMD[ODT, 16](0)
                    ).cast[F32]()
                else:
                    acc[r * V + v] = c.addr(i + r, v * 16).unsafe_load[width=16]().cast[F32]()
    var p = 0
    while p < k:
        var bp = b.addr(p, 0)
        var bv = Array[SIMD[F32, 16], V](uninitialized=True)
        comptime for v in range(V):
            comptime if MASKED and v == V - 1:
                bv[v] = masked_load[16](bp + v * 16, mask, SIMD[SDT, 16](0)).cast[F32]()
            else:
                bv[v] = (bp + v * 16).unsafe_load[width=16]().cast[F32]()
        comptime for r in range(R):
            var av = SIMD[F32, 16](aw[r * AS + p])
            comptime for v in range(V):
                acc[r * V + v] = av.fma(bv[v], acc[r * V + v])
        p += 1
    comptime for r in range(R):
        comptime for v in range(V):
            comptime if MASKED and v == V - 1:
                masked_store[16](acc[r * V + v].cast[ODT](), c.addr(i + r, v * 16), mask)
            else:
                c.addr(i + r, v * 16).unsafe_store(acc[r * V + v].cast[ODT]())


@always_inline
def _bf_cols[
    R: Int, NV: Int, ACC: Bool, ODT: DType, AS: Int, SDT: DType,
    c_org: MutOrigin, b_org: ImmOrigin,
](
    c: Tile[ODT, c_org],
    aw: Pointer[Float32, MutUntrackedOrigin],
    b: Tile[SDT, b_org],
    i: Int,
    j: Int,
):
    """One R-row tile at column j of the views, as wide as the columns left
    (up to NV vectors)."""
    var w = min(NV * 16, c.cols - j)
    var ct = Tile(c.ptr + j, c.rows, w, c.stride)
    var bt = Tile(b.ptr + j, b.rows, w, b.stride)
    if w == NV * 16:
        _bf_tile[R, NV, False, ACC, ODT, AS, SDT](ct, aw, bt, i)
        return
    var nv = (w + 15) // 16
    comptime for v in range(1, NV + 1):
        if nv == v:
            if w == v * 16:
                _bf_tile[R, v, False, ACC, ODT, AS, SDT](ct, aw, bt, i)
            else:
                _bf_tile[R, v, True, ACC, ODT, AS, SDT](ct, aw, bt, i)


@always_inline
def _bf_block[
    T: Int, ACC: Bool, ODT: DType, AS: Int, SDT: DType,
    c_org: MutOrigin, b_org: ImmOrigin,
](
    c: Tile[ODT, c_org],
    aw: Pointer[Float32, MutUntrackedOrigin],
    b: Tile[SDT, b_org],
    i: Int,
    r: Int,
    j: Int,
):
    """Rows [i, i+r) at column j, r = T or T - 1 (the even row split makes
    no other block)."""
    comptime NV = min(4, 31 // (T + 1))
    if r == T:
        _bf_cols[T, NV, ACC, ODT, AS, SDT](c, aw, b, i, j)
    else:
        comptime if T > 1:
            _bf_cols[T - 1, NV, ACC, ODT, AS, SDT](c, aw, b, i, j)


@always_inline
def _widen_rows_as[
    SDT: DType, a_org: ImmOrigin
](
    a: Tile[SDT, a_org],
    i: Int,
    r: Int,
    dst: Pointer[Float32, MutUntrackedOrigin],
    stride: Int,
):
    """Rows [i, i+r) of `a` in f32 at dst, `stride` elements apart."""
    var k = a.cols
    var lane = SIMD[DType.int32, 16]()
    comptime for e in range(16):
        lane[e] = Int32(e)
    var mask = lane.lt(SIMD[DType.int32, 16](Int32(k % 16)))
    for q in range(r):
        var s = a.row(i + q)
        var d = dst + q * stride
        var j = 0
        while j + 16 <= k:
            (d + j).unsafe_store((s + j).unsafe_load[width=16]().cast[F32]())
            j += 16
        # The row's tail through one masked load and store (a scalar tail
        # cost more than the vectors at short K).
        if j < k:
            masked_store[16](
                masked_load[16](s + j, mask, SIMD[SDT, 16](0)).cast[F32](), d + j, mask
            )


comptime _KS_KP = 256
comptime _KS_AS = _KS_KP + 16


def bf16_ksplit_gemm[
    dtype: DType, MRMAX: Int = 14
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype], threads: Int = 0):
    """C = A * B in bf16 with K split across the cores and B read in place,
    for 2-31 rows over a deep K and a narrow N. Each worker walks its K
    slice in pieces of 256 steps: per row block it widens the piece of A
    (L1 sized) and runs the tiles over the piece of B, added into a private
    f32 partial C. The partials are summed in f32 and narrowed into C once.
    `threads` caps the workers; 0 takes every core."""
    var c_view = c.noalias_view()
    var a_view = a.noalias_view()
    var b_view = b.noalias_view()
    var m = a_view.rows
    var n = c_view.cols
    var k = a_view.cols
    var nw = max(1, min(threads if threads > 0 else physical_cores(), ceildiv(k, 64)))
    var steps = ceildiv(k, 64)
    # Row blocks as even as possible: floor or ceil of m / nb rows each.
    var nb = ceildiv(m, MRMAX)
    var rows_per = ceildiv(m, nb)
    var mn = m * n
    # Per worker: an f32 partial C (m x n) and one f32 A block, each rounded
    # to a whole cache line.
    var c_len = (mn + 15) // 16 * 16
    var per = c_len + rows_per * _KS_AS
    var scratch = Scratch(nw * per * 4)
    var base = scratch.ptr.unsafe_bitcast[Float32]()

    def worker(wid: Int) {imm a_view, imm b_view, imm base, imm m, imm n, imm k, imm nw, imm steps, imm per, imm c_len, imm nb, imm rows_per}:
        var k0 = min(k, ((wid * steps) // nw) * 64)
        var k1 = min(k, (((wid + 1) * steps) // nw) * 64)
        var cp = base + wid * per
        var ap = cp + c_len
        var ct = Tile(cp, m, n, n)
        var p0 = k0
        while p0 < k1:
            var kw = min(_KS_KP, k1 - p0)
            var at = Tile(a_view.ptr + p0, m, kw, a_view.stride)
            var bt = Tile(b_view.addr(p0, 0), kw, n, b_view.stride)
            comptime for t in range(1, MRMAX + 1):
                if rows_per == t:
                    comptime NV = min(4, 31 // (t + 1))
                    for bi in range(nb):
                        var i = (bi * m) // nb
                        var r = ((bi + 1) * m) // nb - i
                        _widen_rows_as(at, i, r, ap, _KS_AS)
                        for j in range(0, n, NV * 16):
                            if p0 == k0:
                                _bf_block[t, False, F32, _KS_AS, dtype](ct, ap, bt, i, r, j)
                            else:
                                _bf_block[t, True, F32, _KS_AS, dtype](ct, ap, bt, i, r, j)
            p0 += kw

    fork_join(worker, nw)

    # C = the sum of the partials, narrowed once.
    var e = 0
    comptime W = 16
    while e + W <= mn:
        var v = (base + e).unsafe_load[width=W]()
        for w in range(1, nw):
            v += (base + w * per + e).unsafe_load[width=W]()
        (c_view.ptr + e).unsafe_store(v.cast[dtype]())
        e += W
    while e < mn:
        var s = base[e]
        for w in range(1, nw):
            s += base[w * per + e]
        c_view.ptr[e] = s.cast[dtype]()
        e += 1
    scratch.release()


comptime BF16_NCOLS_KMAX = 128
comptime _NC_AS = BF16_NCOLS_KMAX + 16


def bf16_ncols_gemm[
    dtype: DType, MRMAX: Int = 9
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype]):
    """C = A * B in bf16 with C's columns split across the cores in whole
    vectors and B read in place, for 8-31 rows over a K of at most
    BF16_NCOLS_KMAX and a wide N. Each worker widens all of A once (a few
    rows of a short K), then walks its band one tile width at a time, all
    row blocks per width (that piece of B stays in L1), and each tile runs
    the whole K and narrows straight into C."""
    var c_view = c.noalias_view()
    var a_view = a.noalias_view()
    var b_view = b.noalias_view()
    var m = a_view.rows
    var n = c_view.cols
    var k = a_view.cols
    debug_assert(k <= BF16_NCOLS_KMAX, "bf16_ncols_gemm: K past the A row stride")
    var vecs = ceildiv(n, 16)
    var nw = max(1, min(num_physical_cores(), vecs))
    var nb = ceildiv(m, MRMAX)
    var rows_per = ceildiv(m, nb)
    var per = m * _NC_AS
    var scratch = Scratch(nw * per * 4)
    var base = scratch.ptr.unsafe_bitcast[Float32]()

    def worker(wid: Int) {imm c_view, imm a_view, imm b_view, imm base, imm m, imm n, imm vecs, imm nw, imm per, imm nb, imm rows_per}:
        var j0 = min(n, ((wid * vecs) // nw) * 16)
        var j1 = min(n, (((wid + 1) * vecs) // nw) * 16)
        if j1 <= j0:
            return
        var ap = base + wid * per
        _widen_rows_as(a_view, 0, m, ap, _NC_AS)
        var cw = Tile(c_view.ptr + j0, m, j1 - j0, c_view.stride)
        var bw = Tile(b_view.ptr + j0, b_view.rows, j1 - j0, b_view.stride)
        comptime for t in range(1, MRMAX + 1):
            if rows_per == t:
                for j in range(0, j1 - j0, min(4, 31 // (t + 1)) * 16):
                    for bi in range(nb):
                        var i = (bi * m) // nb
                        _bf_block[t, False, dtype, _NC_AS, dtype](
                            cw, ap + i * _NC_AS, bw, i, ((bi + 1) * m) // nb - i, j
                        )

    fork_join(worker, nw)
    scratch.release()
