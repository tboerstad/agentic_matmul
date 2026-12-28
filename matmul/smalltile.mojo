"""Small f32 and f64 products read straight from A and B (AVX-512).

The no-pack kernels of nopack.mojo run one tile shape per call and leave a
short last row block and a narrow last column tile. On a product of a few
microseconds those leftovers are a large part of the work. Here M is cut into
even row blocks and N into even column tiles, and the tile shape (6 rows x 4
vectors, 9 x 3 or 14 x 2) follows from the row and column counts. The tiles
are the pointer-walking ones of walktile.mojo, which hold 24 to 28
accumulators without spills.

`small_gemm` runs on the calling thread. `small_rows_gemm` and
`small_cols_gemm` split M or N into one static band per
worker, and `row_bands_gemm` splits M for larger products and lets a core that
is done help the others.
"""

from matmul.cpu_cache import physical_cores
from matmul.fork_join import fork_join
from matmul.matrix import Matrix
from matmul.shortk import short_k_ok, short_k_sweep
from matmul.walktile import WalkPtr, walk_block
from std.atomic import Atomic
from std.math import ceildiv
from std.memory import stack_allocation
from std.sys import num_physical_cores, simd_width_of, size_of


# The caller's head start over the pool's helpers, in f32 flops (see
# `_HEAD_FLOPS` in nopack.mojo): its band is longer by this much work.
comptime _HEAD_FLOPS = 100000
comptime _MAX_BANDS = 64
# K steps of `chunk_sweep_gemm`: 2 vectors of B by 200 take 25 KB.
comptime CHUNK = 200


@no_inline
def _even_sweep[
    dtype: DType, RMAX: Int, VMAX: Int, PF: Bool = False, ACC: Bool = False
](
    c: WalkPtr[dtype], ldc: Int,
    a: WalkPtr[dtype], lda: Int,
    b: WalkPtr[dtype], ldb: Int,
    m: Int, n: Int, k: Int,
):
    """C = A * B (C += A * B under ACC) in even column tiles of at most VMAX
    vectors, each walked down even row blocks of at most RMAX rows. Under PF the last row block of a tile
    prefetches the next tile's columns of B, a strided read that the hardware
    doesn't follow once B is past the L1. It does so while two tiles' worth of B
    fits in 48 KB. On a deeper K the prefetched lines push out the ones in use
    (f32 11x221x200 0.95x)."""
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
                    if PF and x == blocks - 1 and k * tv <= 384:
                        walk_block[dtype, RMAX, v, ACC, PREFETCH=PF](
                            c + (i * ldc + j), ldc, a + i * lda, lda, b + j,
                            ldb, k, r, tail, tv * W,
                        )
                    else:
                        walk_block[dtype, RMAX, v, ACC](
                            c + (i * ldc + j), ldc, a + i * lda, lda, b + j,
                            ldb, k, r, tail,
                        )
                    i += r
        j += cols


@no_inline
def _best_sweep[
    dtype: DType, ACC: Bool = False
](
    c: WalkPtr[dtype], ldc: Int,
    a: WalkPtr[dtype], lda: Int,
    b: WalkPtr[dtype], ldb: Int,
    m: Int, n: Int, k: Int,
):
    """`_even_sweep` on the tile shape that suits the call: 14x2 for up to two
    vectors of columns, 6x4 for exactly four (9x3 would run them as 2 + 2), for
    a short K and for up to 6 or 10-12 rows (9x3 would cut 10-12 rows into two
    blocks as well, but of 15-18 accumulators where 6x4 has 20-24: f32
    11x221x401 1.11x), and 9x3 for the rest.

    Measured in one process on 22 shapes of 13-100 rows per dtype: the
    prefetch and 9x3 together ran up to 1.11x over 6x4 where B is past the L1
    (f64 31x218x153 1.11x, 13x269x42 1.08x) and level elsewhere. 14x2 lost up
    to 18% on a wider N, and a cost model that chose among the three took
    60-90 ns of each call.

    A K up to 14 keeps B in registers (`short_k_ok`)."""
    comptime if not ACC:
        if short_k_ok[dtype](m, n, k):
            short_k_sweep(c, ldc, a, lda, b, ldb, m, n, k)
            return
    var vecs = ceildiv(n, simd_width_of[dtype]())
    if m > 9 and vecs <= 2:
        _even_sweep[dtype, 14, 2, ACC=ACC](c, ldc, a, lda, b, ldb, m, n, k)
    elif (
        m <= 6 or (k < 24 and vecs > 2) or (m > 9 and (m <= 12 or vecs == 4))
    ):
        _even_sweep[dtype, 6, 4, PF=True, ACC=ACC](c, ldc, a, lda, b, ldb, m, n, k)
    else:
        _even_sweep[dtype, 9, 3, PF=True, ACC=ACC](c, ldc, a, lda, b, ldb, m, n, k)


def deep_sweep_ok[dtype: DType](m: Int, n: Int, k: Int) -> Bool:
    """The shapes with a K past 512 where the even sweep still wins on one core:
    7 to 15 rows, or to 23 in f64 with one or two vectors of columns. The serial
    kernel cuts them into blocks of 6 rows by 2 vectors, half the sums a core needs
    or less. Granite Rapids VM, 1200 random shapes per dtype: 1.2-1.5x (f32 8x16x800
    82 -> 130 GFLOPS, MKL 127). How deep a K still gains falls with the columns,
    since each row block reads all of B, by then from the L2."""
    comptime W = simd_width_of[dtype]()
    var vecs = ceildiv(n, W)
    if k <= 512 or m < 7 or vecs > 8 or 2 * n <= W:
        return False
    if m >= (24 if dtype == DType.float64 and vecs <= 2 else 16):
        return False
    # The serial kernel's blocks fit 12 rows of 2 whole vectors (f32 12x32x990
    # 0.94x), and in f32 the exception of `small_sweep_ok` goes on.
    if m == 12 and n == 2 * W:
        return False
    if dtype == DType.float32 and 10 <= m <= 12 and n > 64:
        return False
    if vecs == 1:
        return k < 8000
    if vecs == 2:
        return k < (4000 if 2 * n > 3 * W else 2000)
    return k < 1000


@always_inline
def small_sweep_ok[
    dtype: DType, SPLIT: Bool = False
](m: Int, n: Int, k: Int) -> Bool:
    """Whether the even sweep beats the serial 6 x 2-vector kernel on one core
    (Emerald Rapids, 240 random shapes of 2^8 to 2^21 multiply-adds per
    dtype). A short K is mostly C stores, and the longer walk down each
    column tile pays for it once C is past the L1 (f64 134x290x6 0.92x,
    606x186x8 0.92x, 500x500x12 0.94x). Up to 6 rows are one row block either
    way: at K = 8 the wide tile lost (3x959x8 0.7-0.9x), and once B leaves
    the L1 the narrower one reads it from the L2 as fast or faster (4x1370x96
    0.85x, 5x800x132 0.93x). With B in registers (shortk.mojo) those limits on a
    short K fall away on one core. SPLIT keeps them, for callers that choose
    between this and other threaded kernels."""
    comptime ELEM = size_of[Scalar[dtype]]()
    if k > 512:
        return not SPLIT and deep_sweep_ok[dtype](m, n, k)
    if m < 2:
        return False
    if k < 16:
        var c_bytes = m * n * ELEM
        if not SPLIT and short_k_ok[dtype](m, n, k):
            return c_bytes <= (1 << 20) and (k > 2 or c_bytes <= (100 << 10))
        if k < 6 or c_bytes > (512 << 10) or (k < 12 and c_bytes > (32 << 10)):
            return False
    if m >= 9:
        # 10-12 rows of f32 on a deep K read each tile's B from the L2, where
        # the 2-vector tile stays closer to the L1 (10x221x401 and
        # 12x221x256 0.89x).
        return not (
            dtype == DType.float32 and 10 <= m <= 12 and k >= 256 and n > 64
        )
    if m > 6:
        return k >= 8
    # One block of up to 6 rows on a single vector is one tile on either kernel,
    # and this one is entered 10-15 ns later (f64 4x5x73 0.94x).
    return (
        k >= 12
        and k * n * ELEM <= (128 << 10)
        and n > simd_width_of[dtype]()
    )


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


def chunk_sweep_gemm[
    dtype: DType
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype]):
    """C = A * B on the calling thread, with K in even pieces of at most
    `CHUNK` steps. A tile of B then stays in the L1 next to the rows of A it
    meets, however many row blocks read it."""
    var n = c.cols
    var k = a.cols
    var pieces = max(1, ceildiv(k, CHUNK))
    for q in range(pieces):
        var p = q * k // pieces
        var steps = (q + 1) * k // pieces - p
        if q == 0:
            _best_sweep[dtype](_ptr(c), n, _ptr(a), k, _ptr(b), n, a.rows, n, steps)
        else:
            _best_sweep[dtype, True](
                _ptr(c), n, _ptr(a) + p, k, _ptr(b) + p * n, n, a.rows, n, steps
            )


def _ahead_sweep[
    dtype: DType, RMAX: Int, VMAX: Int, ACC: Bool
](
    c: WalkPtr[dtype], a: WalkPtr[dtype], b: WalkPtr[dtype],
    m: Int, n: Int, lda: Int, k: Int,
):
    """C = A * B (C += A * B under ACC) in the tiles of `_even_sweep`, each
    prefetching its own columns of B some rows further down: 8 for the first
    row block, which brings them in, and 4 for the later ones."""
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
                    walk_block[dtype, RMAX, v, ACC, PREFETCH=True](
                        c + (i * n + j), n, a + i * lda, lda, b + j, n,
                        k, r, tail, (8 if x == 0 else 4) * n,
                    )
                    i += r
        j += cols


def few_rows_gemm[
    dtype: DType
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype]):
    """C = A * B with few rows on the calling thread, for a B that comes from
    the L2. The fewer the rows, the more vectors a tile spans, which keeps the
    sums that take turns at 16 or more. The hardware prefetchers don't follow a
    tile down B's rows, so the tiles ask for them ahead of time. K goes in
    pieces of at most 512."""
    comptime KC = 512
    var cp = _ptr(c)
    var ap = _ptr(a)
    var bp = _ptr(b)
    var m = a.rows
    var n = c.cols
    var k = a.cols

    def piece[RMAX: Int, VMAX: Int]() {imm cp, imm ap, imm bp, imm m, imm n, imm k}:
        # One piece even for K = 0, which writes the zeros.
        for p in range(0, max(1, k), KC):
            var steps = min(KC, k - p)
            if p == 0:
                _ahead_sweep[dtype, RMAX, VMAX, False](cp, ap, bp, m, n, k, steps)
            else:
                _ahead_sweep[dtype, RMAX, VMAX, True](
                    cp, ap + p, bp + p * n, m, n, k, steps
                )

    if m <= 2:
        piece[2, 8]()
    elif m == 3:
        piece[3, 7]()
    elif m <= 5:
        piece[5, 5]()
    elif m == 6 or 10 <= m <= 12:
        piece[6, 4]()
    else:
        piece[9, 3]()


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
    the share the dispatch gate gives a core where it was tuned, on 4 cores.
    K counts 12 more than it is, for the loads and stores of C. A short K got 2
    or 3 workers on 4 cores before that: any idle core then takes the second
    band, its rows of C move between cores from call to call, and one shape in
    ten ran up to 3x slower than on one core (Granite Rapids, K 2-7)."""
    comptime W = simd_width_of[dtype]()
    comptime SHARE = 1 << (15 if size_of[Scalar[dtype]]() == 4 else 14)
    var work = m * ceildiv(n, W) * W * (k + 12)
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
    # Four bands from 12 rows on.
    var nw = _band_workers[dtype](m // 4 if m >= 16 else m // 3, m, n, k)
    var row = ceildiv(n, simd_width_of[dtype]()) * simd_width_of[dtype]() * (k + 12)
    var extra = min(HEAD * (nw - 1) // (2 * row * nw), m // 4)

    def worker(w: Int) {imm cp, imm ap, imm bp, imm m, imm n, imm k, imm nw, imm extra}:
        var i0 = _band_start(w, m, nw, extra)
        var i1 = _band_start(w + 1, m, nw, extra)
        if i1 > i0:
            _best_sweep[dtype](
                cp + i0 * n, n, ap + i0 * k, k, bp, n, i1 - i0, n, k
            )

    fork_join(worker, nw)


def row_bands_gemm[
    dtype: DType
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype]):
    """C = A * B with one band of rows per core for medium products. A core
    walks its band one column tile at a time, a tall tile in several chunks of
    rows, and takes each chunk from a cursor. Once done it helps a band that has
    more than `LAG` chunks left. Helping sooner moved C and A between the cores
    in every call and cost up to a third of the speed.
    Every chunk covers all of K, so the result doesn't depend on who runs it."""
    comptime W = simd_width_of[dtype]()
    comptime LAG = 2
    var cp = _ptr(c)
    var ap = _ptr(a)
    var bp = _ptr(b)
    var m = a.rows
    var n = c.cols
    var k = a.cols
    var nw = min(physical_cores(), max(1, m // 4), _MAX_BANDS)
    var vecs = ceildiv(n, W)
    var tiles = ceildiv(vecs, 4 if vecs == 4 or k < 24 else 3)
    var width = vecs // tiles
    var more = vecs - width * tiles
    # Chunks of rows per tile, of 18 rows or more.
    var parts = max(1, min(m // nw // 18, ceildiv(6, tiles)))
    # One cursor per band, each on its own cache line.
    var cells = stack_allocation[_MAX_BANDS * 8, Int64, alignment=64]()
    for t in range(nw):
        cells[t * 8] = 0
    var cursors = cells.unsafe_bitcast[Atomic[Int64]]()

    def work(me: Int) {imm cp, imm ap, imm bp, imm m, imm n, imm k, imm nw, imm tiles, imm width, imm more, imm parts, imm cursors}:
        for s in range(nw):
            var t = (me + s) % nw
            var i0 = m * t // nw
            var rows = m * (t + 1) // nw - i0
            # Whole 9-row blocks per chunk, the rest in the last one.
            var step = ceildiv(rows, parts * 9) * 9
            var cursor = cursors + t * 8
            var stop = tiles * parts - (0 if s == 0 else LAG)
            while Int(cursor[].load()) < stop:
                var q = Int(cursor[].fetch_add(1))
                if q >= tiles * parts:
                    break
                var y = q // parts
                var i = i0 + (q % parts) * step
                var r = min(step, i0 + rows - i)
                if r <= 0:
                    continue
                var j = (y * width + min(y, more)) * W
                var cols = min((width + (1 if y < more else 0)) * W, n - j)
                _best_sweep[dtype](
                    cp + (i * n + j), n, ap + i * k, k, bp + j, n, r, cols, k
                )

    fork_join(work, nw)


def small_cols_gemm[
    dtype: DType
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype], workers: Int = 0):
    """C = A * B with one static band of whole vectors of columns per
    worker, `workers` of them or as many as `_band_workers` says."""
    comptime HEAD = _HEAD_FLOPS * 4 // size_of[Scalar[dtype]]()
    comptime W = simd_width_of[dtype]()
    var cp = _ptr(c)
    var ap = _ptr(a)
    var bp = _ptr(b)
    var m = a.rows
    var n = c.cols
    var k = a.cols
    var vecs = ceildiv(n, W)
    var nw = min(workers, vecs) if workers > 0 else _band_workers[dtype](
        ceildiv(vecs, 2), m, n, k
    )
    var extra = min(HEAD * (nw - 1) // (2 * m * W * (k + 12) * nw), vecs // max(4, nw))

    def worker(w: Int) {imm cp, imm ap, imm bp, imm m, imm n, imm k, imm nw, imm vecs, imm extra}:
        var j0 = _band_start(w, vecs, nw, extra) * W
        var j1 = min(n, _band_start(w + 1, vecs, nw, extra) * W)
        if j1 > j0:
            _best_sweep[dtype](cp + j0, n, ap, k, bp + j0, n, m, j1 - j0, k)

    fork_join(worker, nw)
