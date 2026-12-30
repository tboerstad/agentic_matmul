"""Medium f32 and f64 products, B copied as the tiles run (AVX-512).

Reading a B past the L1 in place takes one short strided run per K step, which
costs a tile a fifth of its speed, and a packing pass ahead of the tiles
costs about as much on a few dozen rows. Here the first row block of each
column tile reads B in place and stores what it loads, so the copy is written
under the arithmetic. The row blocks below run on that copy, which stays in the
L1: K is cut into chunks of at most `_KC` steps, 38 KB of a 3-vector tile.

`pack_tile_gemm` runs on the calling core and `pack_tile_split_gemm` on all.
"""

from matmul.cpu_cache import l2_cache_size, physical_cores
from matmul.fork_join import fork_join
from matmul.matrix import Matrix
from matmul.rowstream import row_stream_ok
from matmul.walktile import WalkPtr, _lane_mask, walk_block
from matmul.workspace import Scratch
from std.atomic import Atomic
from std.math import ceildiv
from std.memory import stack_allocation
from std.sys import simd_width_of, size_of
from std.sys.intrinsics import (
    PrefetchOptions,
    masked_load,
    masked_store,
    prefetch,
)


comptime _KC = 200
comptime _MR = 9
comptime _NV = 3
# How many K steps ahead the first row block asks for B.
comptime _AHEAD = 8
# Bytes per core for the copy of a tile: 200 x 3 vectors, on whole pages.
comptime _SLOT = 40960
comptime _MAX_PIECES = 64


@no_inline
def _pack_tile[
    dtype: DType, R: Int, V: Int, MASK: Bool, ACC: Bool, COPY: Bool
](
    c: WalkPtr[dtype], ldc: Int,
    a: WalkPtr[dtype], lda: Int,
    b: WalkPtr[dtype], ldb: Int,
    k: Int, tail: Int, copy: WalkPtr[dtype],
):
    """`_walk_tile` (walktile.mojo) with a second job. Under COPY it reads B in
    place, rows `ldb` apart, and writes the tile's K x V vectors to `copy`, the
    last vector zero padded under MASK. Otherwise it reads the copy and fetches
    the K x V vectors at `b`, the next tile's, into the L2."""
    comptime W = simd_width_of[dtype]()
    comptime GROUPS = (R + 2) // 3
    comptime Vec = SIMD[dtype, W]
    comptime NEAR = PrefetchOptions().for_read().high_locality().to_data_cache()
    comptime FAR = PrefetchOptions().for_read().medium_locality().to_data_cache()
    var mask = _lane_mask[W](tail)
    var acc = Array[Vec, R * V](fill=Vec(0))
    comptime if ACC:
        comptime for r in range(R):
            comptime for v in range(V):
                var at = c + (r * ldc + v * W)
                comptime if MASK and v == V - 1:
                    acc[r * V + v] = masked_load[W](at, mask, Vec(0))
                else:
                    acc[r * V + v] = at.unsafe_load[width=W]()
    var ap = Array[WalkPtr[dtype], GROUPS](uninitialized=True)
    comptime for g in range(GROUPS):
        ap[g] = a + 3 * g * lda
    var bp = b
    var to = copy
    for _ in range(k):
        var bv = Array[Vec, V](uninitialized=True)
        comptime for v in range(V):
            comptime if not COPY:
                bv[v] = (to + v * W).unsafe_load[width=W]()
                prefetch[FAR](bp + v * W)
            else:
                comptime if MASK and v == V - 1:
                    bv[v] = masked_load[W](bp + v * W, mask, Vec(0))
                else:
                    bv[v] = (bp + v * W).unsafe_load[width=W]()
                (to + v * W).unsafe_store(bv[v])
                prefetch[NEAR](bp + (_AHEAD * ldb + v * W))
        comptime if COPY:
            prefetch[NEAR](bp + (_AHEAD * ldb + V * W - 1))
        comptime for r in range(R):
            var x = Vec((ap[r // 3] + (r % 3) * lda)[unsafe_offset=0])
            comptime for v in range(V):
                acc[r * V + v] = x.fma(bv[v], acc[r * V + v])
        bp = bp + ldb
        to = to + V * W
        comptime for g in range(GROUPS):
            ap[g] = ap[g] + 1
    comptime for r in range(R):
        comptime for v in range(V):
            var at = c + (r * ldc + v * W)
            comptime if MASK and v == V - 1:
                masked_store[W](acc[r * V + v], at, mask)
            else:
                at.unsafe_store(acc[r * V + v])


@always_inline
def _column_tile[
    dtype: DType, V: Int, ACC: Bool
](
    c: WalkPtr[dtype], ldc: Int,
    a: WalkPtr[dtype], lda: Int,
    b: WalkPtr[dtype], ldb: Int,
    m: Int, k: Int, tail: Int, copy: WalkPtr[dtype], ahead: Int,
):
    """One column tile of V vectors over all M rows and K steps. The last
    row block fetches the B of the tile that comes next, `ahead` elements on
    from this one's, unless that is 0."""
    comptime W = simd_width_of[dtype]()
    var blocks = ceildiv(m, _MR)
    var base = m // blocks
    var extra = m - base * blocks
    var i = 0
    for x in range(blocks):
        var rows = base + (1 if x < extra else 0)
        var ct = c + i * ldc
        var at = a + i * lda
        if x > 0 and not (ahead != 0 and x == blocks - 1):
            walk_block[dtype, _MR, V, ACC](
                ct, ldc, at, lda, copy, V * W, k, rows, tail
            )
        else:
            comptime for r in range(1, _MR + 1):
                if rows == r:
                    @always_inline
                    def run[COPY: Bool](from_b: WalkPtr[dtype]) {imm}:
                        if tail == W:
                            _pack_tile[dtype, r, V, False, ACC, COPY](
                                ct, ldc, at, lda, from_b, ldb, k, tail, copy
                            )
                        else:
                            _pack_tile[dtype, r, V, True, ACC, COPY](
                                ct, ldc, at, lda, from_b, ldb, k, tail, copy
                            )
                    if x == 0:
                        run[True](b)
                    else:
                        run[False](b + ahead)
        i += rows


@always_inline
def whole_tiles_lead[dtype: DType](m: Int, n: Int, k: Int) -> Bool:
    """The f32 products on one core whose columns fill whole 4-vector tiles, where
    `nopack_gemm` leads this kernel and the even sweeps of smalltile.mojo: 1.03x
    over 50 shapes on Emerald Rapids and as much on Granite Rapids (64x128x512
    1.07x). Out, level or behind: up to 32 rows (32x64x256 0.95x), past
    256 columns, a B past 256 KB (128x256x512 0.87x), one tile of columns up to K 64
    (512x64x64 0.95x), K 129 to 200 (0.92x at worst), and f64 (0.98x)."""
    comptime if dtype != DType.float32:
        return False
    if n % (4 * simd_width_of[dtype]()) != 0 or n > 256 or m <= 32 or n * k > (1 << 16):
        return False
    return k > 200 or (k <= 128 and (n > 64 or k > 64))


def pack_tile_ok[dtype: DType](m: Int, n: Int, k: Int) -> Bool:
    """Whether `pack_tile_gemm` beats the other f32 and f64 kernels on one core.
    Granite Rapids VM (2 MB of L2), separate processes in turns: a grid of 9 row
    counts by 7 N by 6 K per dtype, then 90 random shapes each, mean 1.05x,
    up to 1.2-1.3x (f64 34x207x260, 103x135x412, 32x1500x100 1.16x; f32
    49x95x301, 90x90x292).

    A B past the L2, with the next tile's columns fetched ahead, gains at 28 to
    63 rows: mean 1.07x in f64 and f32 on a grid of 250 to 3000 columns and K of
    500 to 2000 (f64 33x722x1907 1.14x, 33x1500x1000 1.22x, f32 45x250x2000
    1.29x), and about as much out to 16000 columns or a K of 12000. From 70 rows
    `colband_gemm` is level. Past 12 L2s of B it lost at times (f32 28x8000x1500
    0.75x), and so did f64 under 33 rows with a wide N (28x3000x1000 0.87x),
    under 40 rows where the rows of B are a multiple of 4 KB apart
    (33x1024x1000 0.91x) and at 60 rows past 3000 columns (60x6001x500 0.91x).

    What lost and stays out: under 20 rows, where the copy serves too few row
    blocks (15x1000x400 0.84x in f64); a B of half the L2 or more
    over 100 rows of f64 (130x732x204 0.93x); a K under 200 on most N under 400
    to 500 columns, where B is near the L1 (f64 36x60x90 0.96x); and f32 on whole
    vectors of columns with a short K (27x400x140 0.95x)."""
    comptime W = simd_width_of[dtype]()
    if m < 20 or m > 200 or n < 60 or k < 90 or whole_tiles_lead[dtype](m, n, k):
        return False
    var b_bytes = n * k * size_of[Scalar[dtype]]()
    if 10 * b_bytes > 7 * l2_cache_size():
        if m < 28 or m > 63 or n < 250 or k < 500:
            return False
        if b_bytes > 12 * l2_cache_size():
            return False
        comptime if dtype == DType.float64:
            if m < 40 and (n % 512 == 0 or (m < 33 and n > 1000)):
                return False
            return m < 54 or n <= 3000
        else:
            return True
    comptime if dtype == DType.float64:
        if m > 100 and 2 * b_bytes > l2_cache_size():
            return False
        if m > 130 and n >= 300:
            return False
        if n < 100:
            return m >= 45 and k >= 280
        if n >= 400 or (n % W != 0 and n >= 150 and n < 200):
            return True
        return k >= (200 if m < 100 else 140) and m >= 27
    else:
        if m < 27:
            return False
        if n % W == 0 or n < 200:
            return m >= 45 and k >= 280
        return k >= (200 if n < 500 else 90)


# This one and `pack_tile_split_gemm` are inlined by order: `_cascade` had them inside while
# it was their only caller, and with calls instead small f64 products that never get here
# took 1.05-1.1x as long (Emerald Rapids, 4 cores, 128x32x32).
@always_inline
def pack_tile_bands[dtype: DType](m: Int, n: Int, k: Int) -> Int:
    """How many bands to cut the rows into for `pack_tile_split_gemm` on 4
    cores, or 0 to leave the shape to the other kernels.

    Granite Rapids VM, separate processes in turns. Bands of rows win where N is
    narrow, and one band where M is: over fewer than about 12 rows per core the
    copy serves too few row blocks. In a loop f64 / f32 200x200x200 1.09x /
    1.12x, 103x135x412 1.2x / 1.14x, 392x183x331 1.10x / 1.20x, and in f64
    39x1324x192 1.24x and 22x542x738 1.5x. Over 55-70 random shapes each: 1.13x
    (f64) and 1.09x (f32) in a loop, 1.12x and 1.2x right after an f32 300^3
    call, 1.08x and 1.10x after a 2 ms pause.

    One band of 18-62 rows also gains on a K of 700 to 1300 (f64) or 2500 (f32),
    with B fetched one K chunk ahead: 1.06x and 1.05x over 50 random shapes each
    (33x722x1907 1.18x in f32), about 1.07x after a pause. Past that each core's
    band of A leaves its L2 (f64 36x300x5000 0.68x), and in f64 the row stream
    keeps under 30 rows with a B past 8 MB (28x1416x1180 0.94x).

    What was level or lost and stays out: more than about 800 columns from 64
    rows (f64 400x1000x700 0.83x); f64 on 44-63 rows with 700-1800 columns (level
    in a loop, 53x864x271 0.88x after a pause) or with a narrow N under 2^21
    multiply-adds (55x120x200 0.88x); f32 under 90 rows with up to 300 columns
    (51x199x134, 83x163x144 0.93x) or 80 with more; and a K past 700
    to 1000 (f32 1000x1000x1500 0.95x). Other core counts are unmeasured."""
    if (
        physical_cores() != 4
        or k < 100 or k > 2500
        or n < 72
        or m < 18 or m > 1600
    ):
        return 0
    # A deeper K under one band of rows, B fetched one K chunk ahead. Rows of B
    # a multiple of 4 KB apart share their cache sets.
    if n * size_of[Scalar[dtype]]() % 4096 == 0 and k >= 700:
        return 0
    comptime if dtype == DType.float64:
        if m < 63 and 300 <= n <= (1600 if m < 44 else 700) and 700 <= k <= 1300:
            # Few rows leave a B past the cores' L2s to the row stream.
            if m >= 30 or n * k * 8 <= 4 * l2_cache_size():
                return 1
    else:
        if 28 <= m < 63 and 300 <= n <= 1600 and k >= 700:
            return 1
    if k > 1000 or row_stream_ok[dtype](m, n, k):
        return 0
    comptime if dtype == DType.float64:
        if m < 64:
            if m >= 44 and 700 <= n < 1800:
                return 0
            if n >= 300:
                if m < 24:
                    return 1 if k >= (250 if n < 1000 else 140) else 0
                return 1 if k >= 140 or (m >= 38 and n >= 420) else 0
            return 2 if m >= 45 and n >= 110 and m * n * k >= (1 << 21) else 0
        if n <= 330:
            if n < 100 and m < 150:
                return 0
            if m >= 80:
                return 4 if k <= (700 if m <= 600 else 400) else 0
            return 2 if k <= 700 else 0
        return 2 if m <= 130 and n <= 800 and k <= 540 else 0
    else:
        if n <= 300:
            if m < 90:
                return 0
            # N of whole 4-vector tiles: `nopack_gemm` reads B in place in those,
            # its best case, and leads (Emerald Rapids, 256x128x512 0.86x,
            # 400x192x700 0.86x, 256x256x256 0.92x with the tiles here). At
            # N = 256 only from 256 rows on: from 120 to 255 rows these tiles
            # read 1.05-1.1x, on Granite Rapids too. f64 keeps them for every
            # N: there they lead at 256 (512x256x256 1.2x).
            if n % (4 * simd_width_of[dtype]()) == 0 and (n <= 192 or (n <= 256 and m >= 256)):
                return 0
            return 4 if k <= (1000 if m <= 600 else 500) else 0
        if m >= 80 and n <= (750 if m < 700 else 420):
            return 4 if k <= 700 else 0
        return 4 if 150 <= m < 300 and n <= 1100 and k <= 700 else 0


def _sweep[
    dtype: DType
](
    c: WalkPtr[dtype], ldc: Int,
    a: WalkPtr[dtype], lda: Int,
    b: WalkPtr[dtype], ldb: Int,
    m: Int, n: Int, k: Int, copy: WalkPtr[dtype], kc_max: Int = _KC,
    fetch: Bool = False,
):
    """C = A * B on one core in chunks of up to `kc_max` K steps (at most `_KC`),
    with room for `_KC` x `_NV` vectors at `copy`."""
    comptime W = simd_width_of[dtype]()
    var kc = ceildiv(k, ceildiv(k, kc_max))
    var vecs = ceildiv(n, W)
    var tiles = ceildiv(vecs, _NV)
    var width = vecs // tiles
    var more = vecs - width * tiles
    for p0 in range(0, k, kc):
        var kw = min(kc, k - p0)
        var j = 0
        for y in range(tiles):
            var tv = width + (1 if y < more else 0)
            var cols = min(tv * W, n - j)
            var tail = cols - (tv - 1) * W
            # A lone tile goes on with its next K chunk.
            var ahead = 0
            if fetch:
                ahead = cols if tiles > 1 else (kw * ldb if p0 + kw < k else 0)
            comptime for v in range(1, _NV + 1):
                if tv == v:
                    if p0 == 0:
                        _column_tile[dtype, v, False](
                            c + j, ldc, a, lda, b + j, ldb, m, kw, tail, copy, ahead
                        )
                    else:
                        _column_tile[dtype, v, True](
                            c + j, ldc, a + p0, lda, b + (p0 * ldb + j), ldb, m,
                            kw, tail, copy, ahead,
                        )
            j += cols


@always_inline
def _ptr[dtype: DType](m: Matrix[dtype]) -> WalkPtr[dtype]:
    return WalkPtr[dtype](unsafe_from_address=Int(m.data.unsafe_ptr()))


def pack_tile_gemm[
    dtype: DType
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype]):
    """C = A * B on the calling core. A B past the L2 is fetched one tile ahead,
    and few rows take a shorter K chunk, which leaves the copy more of the L1."""
    var scratch = Scratch(_SLOT)
    var copy = WalkPtr[dtype](unsafe_from_address=Int(scratch.ptr))
    var far = 10 * c.cols * a.cols * size_of[Scalar[dtype]]() > 7 * l2_cache_size()
    _sweep[dtype](
        _ptr(c), c.cols, _ptr(a), a.cols, _ptr(b), b.cols, a.rows, c.cols,
        a.cols, copy, 120 if a.rows <= 32 and far else _KC, far,
    )
    scratch.release()


@always_inline
def pack_tile_split_gemm[
    dtype: DType
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype], row_bands: Int):
    """C = A * B over the cores. Each core owns a piece of C: one of `row_bands`
    bands of rows, cut into bands of whole vectors of columns. It takes the
    piece's column tiles one by one from a shared cursor, each over all of K,
    and copies the tile's B into its own L1. A core that runs out takes tiles
    from the other pieces, so a slow core holds the call up by one tile at most.
    The result doesn't depend on who runs a tile."""
    comptime W = simd_width_of[dtype]()
    var cp = _ptr(c)
    var ap = _ptr(a)
    var bp = _ptr(b)
    var m = a.rows
    var n = c.cols
    var k = a.cols
    var vecs = ceildiv(n, W)
    var rb = min(row_bands, m, _MAX_PIECES)
    var cb = max(1, min(physical_cores() // rb, vecs))
    # Whether the columns of B that one core reads crowd its L2.
    var fetch = 3 * n * k * size_of[Scalar[dtype]]() > cb * l2_cache_size()
    var pieces = rb * cb
    var scratch = Scratch(pieces * _SLOT)
    var copies = Int(scratch.ptr)
    # One cursor per piece, each on its own cache line.
    var cells = stack_allocation[_MAX_PIECES * 8, Int64, alignment=64]()
    for t in range(pieces):
        cells[t * 8] = 0
    var cursors = cells.unsafe_bitcast[Atomic[Int64]]()

    def work(me: Int) {imm cp, imm ap, imm bp, imm m, imm n, imm k, imm vecs, imm rb, imm cb, imm pieces, imm copies, imm cursors, imm fetch}:
        var copy = WalkPtr[dtype](unsafe_from_address=copies + me * _SLOT)
        for s in range(pieces):
            var t = (me + s) % pieces
            var i0 = m * (t // cb) // rb
            var rows = m * (t // cb + 1) // rb - i0
            var v0 = vecs * (t % cb) // cb
            var v1 = vecs * (t % cb + 1) // cb
            var tiles = ceildiv(v1 - v0, _NV)
            var width = (v1 - v0) // tiles
            var more = v1 - v0 - width * tiles
            var cursor = cursors + t * 8
            while Int(cursor[].load()) < tiles:
                var y = Int(cursor[].fetch_add(1))
                if y >= tiles:
                    break
                var tv = width + (1 if y < more else 0)
                var j = (v0 + y * width + min(y, more)) * W
                _sweep[dtype](
                    cp + (i0 * n + j), n, ap + i0 * k, k, bp + j, n, rows,
                    min(tv * W, n - j), k, copy, _KC, fetch,
                )

    fork_join(work, pieces)
    scratch.release()
