"""Small f32 and f64 products read straight from A and B (AVX-512).

The no-pack kernels of nopack.mojo run one tile shape per call and leave a
short last row block and a narrow last column tile. On a product of a few
microseconds those leftovers are a large part of the work. Here M is cut into
even row blocks and N into even column tiles, and the tile shape (6 rows x 4
vectors, 9 x 3 or 14 x 2) is picked per call by counting cycles. The tiles
are the pointer-walking ones of walktile.mojo, which hold 24 to 28
accumulators without spills.

`small_gemm` runs on the calling thread. `small_rows_gemm` and
`small_cols_gemm` split M or N into one static band per core.
"""

from matmul.fork_join import fork_join
from matmul.matrix import Matrix
from matmul.walktile import WalkPtr, walk_block
from std.math import ceildiv
from std.sys import num_physical_cores, simd_width_of, size_of


# The caller's head start over the pool's helpers, in f32 flops (see
# `_HEAD_FLOPS` in nopack.mojo): its band is longer by this much work.
comptime _HEAD_FLOPS = 80000


@no_inline
def _even_sweep[
    dtype: DType, RMAX: Int, VMAX: Int
](
    c: WalkPtr[dtype], ldc: Int,
    a: WalkPtr[dtype], lda: Int,
    b: WalkPtr[dtype], ldb: Int,
    m: Int, n: Int, k: Int,
):
    """C = A * B in even column tiles of at most VMAX vectors, each walked down
    even row blocks of at most RMAX rows."""
    comptime W = simd_width_of[dtype]()
    var blocks = ceildiv(m, RMAX)
    var rows = m // blocks
    var more_rows = m - rows * blocks
    var vecs = ceildiv(n, W)
    var tiles = ceildiv(vecs, VMAX)
    var width = vecs // tiles
    var more_vecs = vecs - width * tiles
    var j = 0
    for y in range(tiles):
        var tv = width + (1 if y < more_vecs else 0)
        var cols = min(tv * W, n - j)
        var tail = cols - (tv - 1) * W
        comptime for v in range(1, VMAX + 1):
            if tv == v:
                var i = 0
                for x in range(blocks):
                    var r = rows + (1 if x < more_rows else 0)
                    walk_block[dtype, RMAX, v](
                        c + (i * ldc + j), ldc, a + i * lda, lda, b + j, ldb,
                        k, r, tail,
                    )
                    i += r
        j += cols


@always_inline
def _sweep_cost(m: Int, vecs: Int, k: Int, rmax: Int, vmax: Int) -> Int:
    """Half cycles of `_even_sweep` over `vecs` vectors on tiles of at most
    rmax x vmax. A K step takes r * v half cycles of FMAs, at least the 4-cycle
    latency of its dependency chain and at least its r + v loads. B past 32 KB
    per tile comes from the L2, one extra half cycle a line. Each tile adds
    its C stores and entry."""
    var blocks = ceildiv(m, rmax)
    var rows = m // blocks
    var more_rows = m - rows * blocks
    var tiles = ceildiv(vecs, vmax)
    var width = vecs // tiles
    var more_vecs = vecs - width * tiles

    @always_inline
    def tile(r: Int, v: Int) {imm k} -> Int:
        var step = max(r * v, max(8, r + v))
        if k * v > 512:
            step += v
        return k * step + 40 + 2 * r

    return (
        (blocks - more_rows) * (tiles - more_vecs) * tile(rows, width)
        + more_rows * (tiles - more_vecs) * tile(rows + 1, width)
        + (blocks - more_rows) * more_vecs * tile(rows, width + 1)
        + more_rows * more_vecs * tile(rows + 1, width + 1)
    )


@no_inline
def _best_sweep[
    dtype: DType
](
    c: WalkPtr[dtype], ldc: Int,
    a: WalkPtr[dtype], lda: Int,
    b: WalkPtr[dtype], ldb: Int,
    m: Int, n: Int, k: Int,
):
    """`_even_sweep` on the tile shape with the lowest `_sweep_cost`. Up to 9
    rows are one row block, whose best tile follows from the row count alone:
    counting costs a few divisions, 30-40 ns, on calls that can take 90."""
    var vecs = ceildiv(n, simd_width_of[dtype]())
    if m <= 6 or (k < 24 and vecs > 2):
        # A short K is mostly C stores, which the wide tile writes in longer
        # runs (87x295x14 1.09x, 9x3 1.03x).
        _even_sweep[dtype, 6, 4](c, ldc, a, lda, b, ldb, m, n, k)
        return
    if m <= 9:
        _even_sweep[dtype, 9, 3](c, ldc, a, lda, b, ldb, m, n, k)
        return
    if vecs <= 2:
        _even_sweep[dtype, 14, 2](c, ldc, a, lda, b, ldb, m, n, k)
        return
    var tall = _sweep_cost(m, vecs, k, 14, 2)
    var mid = _sweep_cost(m, vecs, k, 9, 3)
    var wide = _sweep_cost(m, vecs, k, 6, 4)
    if wide <= mid and wide <= tall:
        _even_sweep[dtype, 6, 4](c, ldc, a, lda, b, ldb, m, n, k)
    elif mid <= tall:
        _even_sweep[dtype, 9, 3](c, ldc, a, lda, b, ldb, m, n, k)
    else:
        _even_sweep[dtype, 14, 2](c, ldc, a, lda, b, ldb, m, n, k)


@always_inline
def small_sweep_ok[dtype: DType](m: Int, n: Int, k: Int) -> Bool:
    """Whether the even sweep beats the serial 6 x 2-vector kernel on one core
    (Emerald Rapids, 240 random shapes of 2^8 to 2^21 multiply-adds per
    dtype). A short K is mostly C stores, and the longer walk down each
    column tile pays for it once C is past the L1 (f64 134x290x6 0.92x,
    606x186x8 0.92x, 500x500x12 0.94x). Up to 6 rows are one row block either
    way: at K = 8 the wide tile lost (3x959x8 0.7-0.9x), and once B leaves
    the L1 the narrower one reads it from the L2 as fast or faster (4x1370x96
    0.85x, 5x800x132 0.93x)."""
    comptime ELEM = size_of[Scalar[dtype]]()
    if m < 2 or k > 512:
        return False
    if k < 16:
        var c_bytes = m * n * ELEM
        if k < 6 or c_bytes > (512 << 10) or (k < 12 and c_bytes > (32 << 10)):
            return False
    if m >= 9:
        return True
    if m > 6:
        return k >= 8
    return k >= 12 and k * n * ELEM <= (128 << 10)


@always_inline
def _ptr[dtype: DType](m: Matrix[dtype]) -> WalkPtr[dtype]:
    return WalkPtr[dtype](unsafe_from_address=Int(m.data.unsafe_ptr()))


@always_inline
def small_gemm[
    dtype: DType
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype]):
    """C = A * B on the calling thread."""
    _best_sweep[dtype](
        _ptr(c), c.cols, _ptr(a), a.cols, _ptr(b), b.cols, a.rows, c.cols, a.cols
    )


@always_inline
def _band_start(w: Int, total: Int, nw: Int, extra: Int) -> Int:
    """Where worker w's band of `total` units starts when worker 0 takes
    `extra` units on top of an even share of the rest."""
    if w <= 0:
        return 0
    if w >= nw:
        return total
    return extra + w * (total - extra) // nw


@always_inline
def _band_workers[dtype: DType](blocks: Int, m: Int, n: Int, k: Int) -> Int:
    """Workers for a split into `blocks` pieces: at most one per piece, and at
    least 2^15 multiply-adds each (2^14 in f64, N counted in whole vectors),
    the share the dispatch gate gives a core where it was tuned, on 4 cores."""
    comptime W = simd_width_of[dtype]()
    comptime SHARE = 1 << (15 if size_of[Scalar[dtype]]() == 4 else 14)
    var work = m * ceildiv(n, W) * W * k
    return max(1, min(num_physical_cores(), min(blocks, work // SHARE)))


def small_rows_gemm[
    dtype: DType
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype]):
    """C = A * B with one static band of rows per worker."""
    comptime HEAD = _HEAD_FLOPS * 4 // size_of[Scalar[dtype]]()
    var cp = _ptr(c)
    var ap = _ptr(a)
    var bp = _ptr(b)
    var m = a.rows
    var n = c.cols
    var k = a.cols
    var nw = _band_workers[dtype](m // 4, m, n, k)
    var extra = min(HEAD * (nw - 1) // (2 * n * k * nw), m // 4)

    def worker(w: Int) {imm cp, imm ap, imm bp, imm m, imm n, imm k, imm nw, imm extra}:
        var i0 = _band_start(w, m, nw, extra)
        var i1 = _band_start(w + 1, m, nw, extra)
        if i1 > i0:
            _best_sweep[dtype](
                cp + i0 * n, n, ap + i0 * k, k, bp, n, i1 - i0, n, k
            )

    fork_join(worker, nw)


def small_cols_gemm[
    dtype: DType
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype]):
    """C = A * B with one static band of whole vectors of columns per
    worker."""
    comptime HEAD = _HEAD_FLOPS * 4 // size_of[Scalar[dtype]]()
    comptime W = simd_width_of[dtype]()
    var cp = _ptr(c)
    var ap = _ptr(a)
    var bp = _ptr(b)
    var m = a.rows
    var n = c.cols
    var k = a.cols
    var vecs = ceildiv(n, W)
    var nw = _band_workers[dtype](ceildiv(vecs, 2), m, n, k)
    var extra = min(HEAD * (nw - 1) // (2 * m * W * k * nw), vecs // 4)

    def worker(w: Int) {imm cp, imm ap, imm bp, imm m, imm n, imm k, imm nw, imm vecs, imm extra}:
        var j0 = _band_start(w, vecs, nw, extra) * W
        var j1 = min(n, _band_start(w + 1, vecs, nw, extra) * W)
        if j1 > j0:
            _best_sweep[dtype](cp + j0, n, ap, k, bp + j0, n, m, j1 - j0, k)

    fork_join(worker, nw)
