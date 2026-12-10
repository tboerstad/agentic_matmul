"""No-pack kernels: serial (tiny) and M-parallel thin-N / small box.

Both read A and B straight from source. For a tiny or cache-resident shape
the data already fits L1/L2, so explicit packing buys nothing and the packed
kernel's packing + thread-launch overhead would dominate. Both are the same
per-block routine, `_nopack_rows`; only the driver differs (a plain loop vs
`fork_join`), so they are bit-identical to each other and to the packed
paths.
"""

from matmul.fork_join import fork_join
from matmul.matrix import Matrix
from matmul.microkernel import (
    RegisterTile,
    compute_dtype,
    load_a_col,
    load_b_row,
)
from matmul.tile import Tile
from std.algorithm.functional import vectorize
from std.math import ceildiv
from std.sys import num_physical_cores, simd_width_of


@always_inline
def _nopack_tail_row[
    dtype: DType, cdtype: DType, NELTS: Int,
    c_org: MutOrigin, a_org: ImmutOrigin, b_org: ImmutOrigin,
](
    c_row: UnsafePointer[Scalar[dtype], c_org],
    a_row: UnsafePointer[Scalar[dtype], a_org],
    b: Tile[dtype, b_org],
    jr: Int,
):
    """N-remainder columns (n % NR) of one C row: NELTS-wide chunks with an
    automatic scalar tail, accumulating in the compute dtype. A top-level def
    so the inner closure can capture its operands as function-scope bindings
    (see `_decode_fma_chunk` in gemv.mojo)."""
    def tail[width: Int](jj: Int) {read c_row, read a_row, read b, read jr}:
        var acc = SIMD[cdtype, width](0)
        for p in range(b.rows):
            acc = SIMD[cdtype, width](a_row[p].cast[cdtype]()).fma(
                b.addr(p, jr).load[width=width](offset=jj).cast[cdtype](), acc
            )
        c_row.store(offset=jr + jj, val=acc.cast[dtype]())
    vectorize[NELTS](b.cols - jr, tail)


@no_inline
def _nopack_block[
    dtype: DType, cdtype: DType, R: Int, NR_VECS: Int, NELTS: Int,
    c_org: MutOrigin, a_org: ImmutOrigin, b_org: ImmutOrigin,
](
    c: Tile[dtype, c_org],
    a: Tile[dtype, a_org],
    b: Tile[dtype, b_org],
    i: Int,
):
    """Rows [i, i+R) of C over its full NR-wide columns on an R-row register
    tile: each B-load is reused across the R rows.

    Kept out of line on purpose. Inlining one instance per row count into
    `_nopack_rows` slowed the N-remainder rows that follow it by about 5% on
    small serial shapes with a ragged N (50x50x50, 48x50x50 in f64)."""
    comptime NR = NR_VECS * NELTS
    var n = c.cols
    var k = a.cols
    var j = 0
    while j + NR <= n:
        var tile = RegisterTile[cdtype, R, NR_VECS, NELTS]()
        for p in range(k):
            tile.rank1_update(
                load_a_col[R, cdtype](a.addr(i, p), a.stride),
                load_b_row[NR_VECS, NELTS, cdtype](b.addr(p, j)),
            )
        tile.store(c.sub(i, j))
        j += NR


@always_inline
def _nopack_rows[
    dtype: DType, cdtype: DType, MR: Int, NR_VECS: Int, NELTS: Int,
    c_org: MutOrigin, a_org: ImmutOrigin, b_org: ImmutOrigin,
](
    c: Tile[dtype, c_org],
    a: Tile[dtype, a_org],
    b: Tile[dtype, b_org],
    i: Int,
    r: Int,
):
    """Rows [i, i+r) of C across the full N, reading A and B straight from
    source (widened on load to the compute dtype). A full MR-row block
    (r == MR) uses the comptime-unrolled MR tile; a tail block (r < MR) runs
    on an r-row tile of its own, so its rows still share each B-load and keep
    r independent accumulator chains per column vector."""
    comptime NR = NR_VECS * NELTS
    var n = c.cols

    if r == MR:
        _nopack_block[dtype, cdtype, MR, NR_VECS, NELTS](c, a, b, i)
    else:
        comptime for t in range(1, MR):
            if r == t:
                _nopack_block[dtype, cdtype, t, NR_VECS, NELTS](c, a, b, i)

    var jr = (n // NR) * NR
    if jr < n:
        for ii in range(i, i + r):
            _nopack_tail_row[dtype, cdtype, NELTS](c.row(ii), a.row(ii), b, jr)


def serial_gemm[
    dtype: DType, MR: Int, NR_VECS: Int
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype]):
    """Serial register-tiled GEMM for tiny shapes (no threads, no packing).

    Below the dispatch's tiny cutoff the parallel kernels' fixed cost (thread
    launch + per-worker buffers + packing) dwarfs the compute, running
    10-100x slower than this plain serial loop. MR=6, NR_VECS=2 measured
    best."""
    comptime CDT = compute_dtype[dtype]()
    comptime NELTS = simd_width_of[CDT]()
    var c_view = c.noalias_view()
    var a_view = a.noalias_view()
    var b_view = b.noalias_view()
    var m = a_view.rows
    for i in range(0, m, MR):
        _nopack_rows[dtype, CDT, MR, NR_VECS, NELTS](
            c_view, a_view, b_view, i, min(MR, m - i)
        )


def nopack_gemm[
    dtype: DType, MR: Int, NR_VECS: Int
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype]):
    """M-parallel register-tiled GEMM with NO packing.

    Built for two regimes the N-parallel packed kernel handles badly:

      * thin-N (small N, large M*K): the packed kernel parallelizes only over
        N, so a thin N starves the cores. Here the work is along M.
      * small M-dominant box whose B fits L2: the packed kernel's packing +
        per-worker buffers + launch overhead dwarfs the compute when the whole
        problem is cache-resident.

    Every core owns a band of ceildiv(M, workers) rows of C and sweeps the
    full N, reading A/B straight from source. The band runs in MR-row blocks
    and ends in one shorter block on its own register tile when MR does not
    divide it (sq256 on 4 cores: 64 rows as ten 6-row blocks and one 4-row
    block), so the cores carry equal rows. The workers start through `fork_join`, whose
    launch is about 5 us cheaper than `parallelize` (see fork_join.mojo):
    sq128 went from 21 to 15 us in f64."""
    comptime CDT = compute_dtype[dtype]()
    comptime NELTS = simd_width_of[CDT]()
    var c_view = c.noalias_view()
    var a_view = a.noalias_view()
    var b_view = b.noalias_view()
    var m = a_view.rows
    var num_workers = num_physical_cores()
    var rows_per = ceildiv(m, num_workers)

    def worker(worker_id: Int) {read c_view, read a_view, read b_view, read m, read rows_per}:
        var i0 = worker_id * rows_per
        var i1 = min(m, i0 + rows_per)
        for i in range(i0, i1, MR):
            _nopack_rows[dtype, CDT, MR, NR_VECS, NELTS](
                c_view, a_view, b_view, i, min(MR, i1 - i)
            )

    fork_join(worker, num_workers)
