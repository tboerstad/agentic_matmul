"""Few rows of A over a B past the L1, mostly in L3 or DRAM (f32 and f64,
AVX-512).

With few rows, each B element feeds only M multiply-adds, so the
call runs at the speed B arrives. The packed and K-split kernels sweep B in
column panels a few vectors wide and hundreds of rows deep: every K step
jumps a whole row of B ahead, which the hardware prefetchers follow poorly
(10-15 GB/s on one core of an Emerald Rapids VM).

This kernel reads B the way it is stored. It takes 24 rows of B at a time
and moves along them, a tile of 9 rows x 3 vectors at a step, so the core sees
24 sequential streams, within what the L2 streamer tracks (32), with
a software prefetch a few lines ahead on each. C is loaded and stored once per
24 steps, from a block of columns that stays in L2. From 33 rows of A on the
passes over C cost more than the wait for B, and it takes 72 rows of B.

On several cores K is split: each core streams its own rows of B into a private
partial C, and the cores then add the partials up, a band of columns each.

A B that fits in the L2 takes the same walk 48 rows at a time, on one core
where the packed and panel kernels leave a gap (`row_stream_l2_ok`), or with K
split over the cores when N is narrow and K deep (`row_stream_small_ok`).
"""

from matmul.cpu_cache import l2_cache_size, physical_cores
from matmul.fork_join import fork_join
from matmul.matrix import Matrix
from matmul.walktile import WalkPtr, walk_block
from matmul.workspace import Scratch
from std.math import ceildiv
from std.sys import num_physical_cores, simd_width_of, size_of
from std.sys.intrinsics import masked_store


# Rows of B read side by side. More rows of A spread the wait for B over more
# work, and each pass over C then costs more than the extra streams.
comptime _KC_FEW = 24
comptime _KC_MORE = 72
# With B in the L2 there is less to wait for, and fewer passes over C pay off:
# 48 rows beat 24 by 3-8% on most shapes.
comptime _KC_L2 = 48
comptime _FEW_ROWS = 32
# Elements in all the partial Cs below which one core adds them up.
comptime _MIN_ADD = 8192
# How far ahead of the tile each B row is prefetched.
comptime _AHEAD_BYTES = 384
# The C block (M rows x a run of columns) kept in L2 across the K steps.
comptime _C_BLOCK_BYTES = 512 << 10
# The register tile: rows x vectors.
comptime _MR = 9
comptime _NV = 3


def _more_rows_ok[dtype: DType](m: Int, n: Int, k: Int) -> Bool:
    """`row_stream_ok` for 33 to 128 rows. Emerald Rapids VM, separate
    processes against the other routes in random order, 18 random shapes per
    mean and grids along the edges.

    One core, f64: every shape with B from 0.6 L2 (1.2 MB), mean 1.12x and
    1.6x at 33x4500x40, level past 96 rows on a deep K (128x826x2299 0.95x).
    f32 (mean 1.14x) needs B past the L2 and a narrow N over a deep K
    (33x250x2200 1.50x), or 69-100 rows and a wide N (85x3000x190 1.13x). Its
    other shapes sit near 85% of the peak on their own kernels and lose here
    (50x350x1500 0.87x).

    One core and a big B, on a Granite Rapids VM (2 MB of L2): the 72 streams
    lose to the packed kernel in f64 from a B of about 12 MB (50x4000x780
    0.65x), or 6 MB past 64 rows (96x11008x2048 0.74x). Up to 40 rows a narrow
    N still gains (33x300x6000 1.12x). f32 with a wide N loses from 4 MB
    (96x11008x2048 0.81x, 96x1500x6990 0.77x).

    Several cores: K at least 7 N on 4 cores, up to 50 rows, or 63 with N up to
    200: mean 1.32x in f64 and 1.29x in f32 over B from 0.75 of the cores' L2s
    (6 MB). From half of them (4 MB) the other routes drop to a quarter of their
    speed at a narrow N, and f64 (0.95-13x) and f32 up to three vectors (1.6-14x)
    start there, N of 3 and 4 included (1.6-2.9x). A wider f32 lost there
    (57x65x16500 0.88x, 63x130x8200 0.79x) and wins from 6 MB (63x130x12200
    1.38x). More
    rows were level or behind (90x400x3000 0.93x).

    A narrow N gains most, since under 64 rows the other routes run it at 20-60
    GFLOPS: 4-15x on 4 cores and up to 4x on one for N of 5-33. From 64 rows
    the M-parallel narrow-N kernel takes over and wins there (f32 64x5x120000
    0.60x, 96x3x200000 0.38x). Whole vectors hold too: N of 4 vectors on one
    core (0.88-0.97x) and of 3 in f32 on several (0.79-1.04x)."""
    comptime W = simd_width_of[dtype]()
    comptime F64 = dtype == DType.float64
    var b_bytes = k * n * size_of[Scalar[dtype]]()
    if n < 3 or b_bytes < (1 << 20):
        return False
    var l2 = l2_cache_size()
    if l2 <= 0 or 5 * b_bytes < 3 * l2:
        return False
    var cores = physical_cores()
    if cores > 1:
        return (
            (6 if F64 or n <= 3 * W else 4) * b_bytes >= 3 * cores * l2
            and 4 * k >= 7 * n * cores
            and (m <= 50 or (m < 64 and n <= 200))
            and (F64 or n != 3 * W)
        )
    if n == 4 * W or (n <= 3 * W and m >= (72 if F64 else 64)):
        return False
    comptime if F64:
        return (m <= 96 or k <= 1000) and (
            b_bytes <= (6 if m <= 64 else 3) * l2 or (m <= 40 and n <= 500)
        )
    else:
        return b_bytes >= l2 and (
            (n <= 500 and k >= 8 * n)
            or (n >= 1300 and 69 <= m <= 100 and b_bytes <= 2 * l2)
        )


def row_stream_ok[dtype: DType](m: Int, n: Int, k: Int) -> Bool:
    """Whether `row_stream_gemm` beats the other few-row routes. Measured on
    an Emerald Rapids VM (4 cores, 2 MB of L2 each) against them in one
    process, 270 random shapes in f32 and f64 with 2-48 rows and a B of 2-200
    MB, and written here in units of the L2 and the core count.

    One core, f64: B from 0.6 L2 (1.2 MB) at 8 or more rows, or 6-7 with K from
    100: 22 random shapes 0.99-2.05x, mean 1.32x. 25-32 rows read 1.0-1.34x
    (27x5759x510 level) and K of 2-30 under a wide N 1.06-1.59x; K = 1 was level.
    With N from 4500 a K of 8-32, one group of B rows, gains under a smaller B
    too, in both dtypes: 1.1-1.2x on average over 100 random shapes in a loop,
    after a 300^3 call and after a pause. Two groups were level or behind (f32
    13x16743x45 0.90x, f64 20x4700x40 0.94x), and so were products under
    600 K multiply-adds (f32 11x6500x8 0.77x, f64 9x5700x8 0.80x).
    f32 and 2-5 rows: B from two L2 up to 24 rows, and past 12 L2 for 25-32 rows
    over a deep K. f32 from 0.75 L2 gains with a narrow N over a deep K
    (31x150x3000 1.15x) and at 4-6 rows (5x1081x403 0.96-1.46x), mean 1.20x;
    its 2 x 6 kernel holds the rest (28x2285x266 0.84x, 20x300x2200 0.98x).

    Several cores: up to 20 rows once B is past the cores' L2s together (8 MB).
    Below that each core keeps its slice in its own L2 from call to call and
    the K split over column panels holds, though up to 8 rows with N from 256
    this route wins from 6 MB (6x310x5787 1.85x; 4x97x16751 at 6 MB 0.75x,
    6x1046x1066 at 4 MB 0.79x).
    N stays at or below 8 K on 4 cores (4 K past 12 rows): a wide N over a
    short K spends its time adding up the partial Cs (20x3430x619 0.92x,
    18x8346x497 0.84x, 12x14876x230 0.85x). That cost grows with the cores and
    shrinks with each one's share of K, so the bound scales with the core
    count.
    With K at least twice N on 4 cores, 9 or more rows gain from half the
    cores' L2s in f64 (4 MB; 20 random shapes 0.87-3.15x, mean 1.23x) and from
    three quarters in f32 (mean 1.17x). Past 20 rows K has to be four times N
    (28x1000x2100 0.93x, 28x616x4196 1.03x in f64 and 1.15x in f32) or 4000
    over a B of 16 MB (27x8796x5296 1.23x). N within four vectors stays
    out: those shapes swing by 20% between runs on either route."""
    if m < 2 or m > 128:
        return False
    if m > _FEW_ROWS:
        return _more_rows_ok[dtype](m, n, k)
    # A wide N over one group of B rows, on one core, whatever the size of B.
    if n >= 4500 and m >= 9 and 8 <= k <= 32 and m * n * k >= (5 << 17):
        if physical_cores() == 1:
            return True
    # A small B leaves before the L2 lookup, whose cache line a tiny call on
    # cold caches would wait for.
    var b_bytes = k * n * size_of[Scalar[dtype]]()
    if b_bytes < (1 << 19):
        return False
    var l2 = l2_cache_size()
    if l2 <= 0:
        return False
    comptime F64 = dtype == DType.float64
    # The smallest B of any gate below.
    if 5 * b_bytes < 3 * l2 or k < 2:
        return False
    var cores = physical_cores()
    if cores == 1:
        if b_bytes >= 2 * l2 and k >= 200 and (
            m <= 24 or (b_bytes >= 12 * l2 and k >= 1024)
        ):
            return True
        comptime if F64:
            return m >= 8 or (m >= 6 and k >= 100)
        else:
            # 10-12 rows by under 12 columns: 0.77-0.93x of the 2 x 6 kernel.
            return 4 * b_bytes >= 3 * l2 and (
                (n <= 250 and k >= 2000 and (n >= 12 or not 10 <= m <= 12)) or (4 <= m <= 6 and k >= 400)
            )
    var all_l2 = cores * l2
    if 2 * b_bytes < all_l2 or n < 4 or k < 64 * cores:
        return False
    # K at least twice N (four times past 20 rows): the partial Cs are cheap to
    # add up.
    if (
        m >= 9
        and n > 4 * simd_width_of[dtype]()
        and (2 if m <= 20 else 1) * k >= n * cores
        and (F64 or 4 * b_bytes >= 3 * all_l2)
    ):
        return True
    if n * cores > (32 if m <= 12 else 16) * k:
        return False
    if m <= 20:
        return b_bytes >= all_l2 or (
            m <= 8 and n >= 256 and 4 * b_bytes >= 3 * all_l2
        )
    return k >= 1000 * cores and b_bytes >= 2 * all_l2


def _l2_ragged_ok[dtype: DType](m: Int, n: Int, b_bytes: Int) -> Bool:
    """`row_stream_l2_ok` for an N that ends in part of a vector, where the
    panel kernels lose most of their speed on the last columns."""
    var shallow = b_bytes < (130 << 10)
    var deep = b_bytes >= (200 << 10)
    comptime if dtype == DType.float64:
        if n < 9:
            return (n >= 5 and 7 <= m <= 40) or (
                n >= 3 and (7 <= m <= 9 or 13 <= m <= 28)
            )
        if n < 16:
            return 7 <= m <= 9 or 13 <= m <= 14
        if n < 24:
            if m <= 24:
                return m <= 8 or n > 20 or b_bytes < (300 << 10)
            return m <= 40 and shallow
        return n < 56 and m <= 14 and deep
    else:
        if 32 < n < 48:
            return m <= 8 or m == 10 or (m <= 21 and (n > 42 or shallow))
        if 64 < n < 80:
            return m <= 28 and (deep or not 8 <= m <= 9)
        return 96 < n < 128 and deep and (m == 9 or 13 <= m <= 15)


def _l2_wide_ok[
    dtype: DType
](m: Int, n: Int, k: Int, b_bytes: Int) -> Bool:
    """`row_stream_l2_ok` for a wide N over 33 or more rows in f64, and for
    9 to 18 rows with a B that fills much of the L2."""
    comptime W = simd_width_of[dtype]()
    var l2 = l2_cache_size()
    comptime if dtype == DType.float64:
        # Rows of B a multiple of 4 KB apart share their L1 sets.
        if m > 80 and n % 512 == 0:
            return False
        if n >= 700 and m >= 33 and (m <= 60 or k >= 40):
            return True
        if n >= 420 and 33 <= m <= 40 and 10 * b_bytes >= 3 * l2:
            return True
    if 10 * b_bytes < 3 * l2 or n < 100 or n % (4 * W) == 0:
        return False
    comptime if dtype == DType.float64:
        return 17 <= m <= 18 or (
            9 <= m <= 14 and n >= 200 and 9 * b_bytes >= 4 * l2
        )
    else:
        return 128 <= n < 7000 and (
            9 <= m <= 12 or (17 <= m <= 18 and 5 * b_bytes <= 2 * l2)
        )


def row_stream_l2_ok[dtype: DType](m: Int, n: Int, k: Int) -> Bool:
    """Whether to stream B in row order on one core although it fits in the L2.

    Emerald Rapids VM (2 MB of L2), loops in separate processes against the
    other routes, grids along the edges and random shapes with B of 90 KB to
    1.2 MB. One core, mean over 90 random shapes each: a partial last vector
    1.25x in f64 (7x21x3000 about 2x) and 1.16x in f32, few rows with a deep B
    1.19x and 1.25x. A wide N in f64 gains 1.21x over 100 shapes, and 1.13x
    at N of 512, 1024, 2048 and 4096 up to 80 rows (0.98-1.27x).

    What lost and stays out: 100 or more rows over a K under about 25
    (112x3500x12 0.56x), 10-12 rows with N of 9-15 (12x9x15644 0.78x), 23-39
    rows with N of 9-15 (38x12x6234 0.87x), and most N of whole vectors.

    Several cores: f64 loses there, since the other routes thread it
    (38x7x1862 0.42x). f32 gains 1.33x on 4 cores up to 2^18 multiply-adds,
    where the other routes mostly use one core too, and loses past that
    (19x44x611 0.69x).
    """
    comptime W = simd_width_of[dtype]()
    if m < 4 or m > 128 or n < 3 or k < 8:
        return False
    var b_bytes = k * n * size_of[Scalar[dtype]]()
    if b_bytes < (90 << 10) or 5 * b_bytes >= 3 * l2_cache_size():
        return False
    if physical_cores() > 1 and (
        dtype == DType.float64 or m * n * k >= (1 << 18)
    ):
        return False
    if n % W != 0 and _l2_ragged_ok[dtype](m, n, b_bytes):
        return True
    return _l2_wide_ok[dtype](m, n, k, b_bytes)


def _medium_k_ok[dtype: DType](m: Int, n: Int, k: Int) -> Bool:
    """`row_stream_small_ok` past two vectors of N, with K down to 2 N. The
    other routes ran these on one core until a product size or a K (512) that
    depends on the rows, and the bounds below stop where they start to thread:
    f64 4x50x655 reads 2.1x and 4x50x901 level.

    Emerald Rapids VM, 4 cores, separate processes, 80-260 random shapes per
    mean. K under 16 N: f64 1.8x and f32 1.5x in a loop, about 1.7x right after
    an f32 300^3 call. K from 16 N, which `row_stream_small_ok` left out: 1.4x
    and 1.3x. On a cold pool one core does all the parts: 1.17x and 1.2x under
    16 N, with single shapes behind (f32 4x78x794 0.83x), and 1.35x and 2.9x
    from 16 N.

    Left out: f64 with 4-6 rows past 88 columns (5x98x227 0.78x) and with 5-6
    rows under 2^17 multiply-adds (6x59x362 0.88x); f32 with 8 rows past 64
    columns (8x89x404 0.70x after the f32 call); f32 with up
    to 8 rows on 5 or more whole vectors (7x88x437 0.96x), with 9 rows on whole
    vectors from 2^19 multiply-adds (9x64x1366 0.83x) and past 15 rows
    (24x44x264 0.91x). The lower size limits sit where cold calls stop losing
    (f32 at 10-15 rows under 24 * 2^14 multiply-adds 0.97x)."""
    comptime W = simd_width_of[dtype]()
    if m < 2 or m > 28 or k < 2 * n or n <= 2 * W or n > 200:
        return False
    var mnk = m * n * k
    if mnk < (5 << 14) or mnk >= (1 << 20) or physical_cores() < 4:
        return False
    var g = mnk >> 14
    comptime if dtype == DType.float64:
        if m <= 6:
            return (
                (n <= 13 * W and g < 8) if m <= 3
                else (n <= 11 * W and (6 if m == 4 else 8) <= g < 12)
            )
        if m <= 8:
            return n < 7 * W and 10 <= g < 12
        if m <= 15:
            return g < 32 and (
                g >= (12 if m == 9 else 15) if n < 7 * W else k > 512
            )
        return n < 3 * W and 20 <= g < 30
    else:
        if m > 15 or (n % W == 0 and n >= 5 * W and m <= 8):
            return False
        if m <= 6:
            return 8 <= g < 16 if m <= 3 else 15 <= g < 24
        if n > (7 if 9 <= m <= 11 else (4 if m == 8 else 6)) * W:
            return False
        if m <= 8:
            return 16 <= g < (24 if n > 4 * W else 32)
        return g >= (18 if m == 9 else 24) and (
            g < 32 or (m == 9 and n % W != 0)
        )


def row_stream_small_ok[dtype: DType](m: Int, n: Int, k: Int) -> Bool:
    """Whether to split K over the cores for a B that fits in one core's L2,
    under few rows and a narrow N (K at least 16 N here;
    `_medium_k_ok` takes a shorter K over a wider N). The other routes start to
    split K at a B of about 0.6 L2 and ran most of these on one core.

    Emerald Rapids VM, 4 cores, separate processes against the other routes,
    grids along the edges and 140 random shapes per mean: f64 2.1x and f32 1.9x
    in a loop (4x5x6400 to 9x33x900, up to 5x), 1.8x and 2.0x right after an
    f32 300^3 call. On a cold pool one core does all the parts: 1.0-1.7x under
    2^19 multiply-adds (f32 at N = 3 0.83-1.1x) and up to 3.7x past it, where
    the other routes waited for the helpers to wake. A job under about 3 us on
    one core gains little, hence the floors.

    What lost and stays out: N up to two vectors with K under 16 N, where
    adding up the partial Cs weighs in, most N of 5 or more whole vectors (f64
    4x64x1440 0.93x, f32 5x96x1800 0.83x), 16 or more rows past one vector of N (f32 23x18x975 0.79x) or past
    3 * 2^17 multiply-adds (20x3x8187 0.72x after the f32 call), and from 2^19
    more than 10 rows, where the other routes thread (14x45x1024 0.97x). They
    do so too for f64 with 5-8 rows and N from 40 (6x50x1000 0.94x). Fewer
    than 4 cores are unmeasured and keep the other routes."""
    comptime W = simd_width_of[dtype]()
    comptime F64 = dtype == DType.float64
    if _medium_k_ok[dtype](m, n, k):
        return True
    if m < 2 or m > 64 or n < 3 or n > 9 * W or k < 16 * n:
        return False
    var mnk = m * n * k
    var floor = 3 if F64 or (n < 12 and m <= 24) else 5
    if mnk < (floor << 15):
        return False
    if physical_cores() < 4:
        return False
    # From here on the other routes split K themselves.
    if 5 * k * n * size_of[Scalar[dtype]]() >= 3 * l2_cache_size():
        return False
    var ragged = n % W != 0
    if not ragged and n >= 5 * W:
        return False
    if F64 and 5 <= m <= 8 and n >= 5 * W and mnk >= (3 << 16):
        return False
    if mnk >= (1 << 19):
        comptime if F64:
            return ragged and m <= 10 and n < 7 * W
        else:
            return m <= 8 or (m <= 10 and n <= 2 * W)
    if m >= 16:
        if mnk >= (3 << 17):
            return False
        if m <= 24:
            return n <= W
        if m <= 32:
            return n < (W if F64 else 12) and (n <= 4 or mnk >= (5 << 15))
        return F64 and n <= 4 and mnk >= (5 << 15)
    return True


@always_inline
def _group_rows(m: Int) -> Int:
    """Rows of B read side by side under M rows of A."""
    return _KC_FEW if m <= _FEW_ROWS else _KC_MORE


@no_inline
def _stream_slice[
    dtype: DType
](
    c: WalkPtr[dtype], ldc: Int,
    a: WalkPtr[dtype], lda: Int,
    b: WalkPtr[dtype], ldb: Int,
    m: Int, n: Int, k: Int, group: Int,
):
    """C = A * B for one core, M cut into even row blocks and B taken `group`
    rows at a time."""
    comptime W = simd_width_of[dtype]()
    comptime NR = _NV * W
    comptime ELEM = size_of[Scalar[dtype]]()
    comptime AHEAD = _AHEAD_BYTES // ELEM
    var blocks = ceildiv(m, _MR)
    var base = m // blocks
    var extra = m - base * blocks
    var c_cols = max(NR, _C_BLOCK_BYTES // (m * ELEM) // NR * NR)
    for j0 in range(0, n, c_cols):
        var j1 = min(n, j0 + c_cols)
        var p0 = 0
        while p0 < k:
            # A short rest joins the last group: a pass over C for a few K
            # steps costs more than the extra streams.
            var kc = group if k - p0 >= group + group // 2 else k - p0
            var j = j0
            while j < j1:
                var cols = min(NR, j1 - j)
                var vecs = ceildiv(cols, W)
                var tail = cols - (vecs - 1) * W
                var bt = b + (p0 * ldb + j)
                # Near the end of a row the lines ahead are the next K rows'
                # first columns.
                var ahead = AHEAD
                if j + AHEAD >= j1:
                    ahead += kc * ldb - (j1 - j0)
                comptime for v in range(1, _NV + 1):
                    if vecs == v:
                        var i = 0
                        for x in range(blocks):
                            var rows = base + (1 if x < extra else 0)
                            var ct = c + (i * ldc + j)
                            var at = a + (i * lda + p0)
                            # The first block brings B in, so it alone
                            # prefetches; the first K rows start C.
                            if x == 0:
                                if p0 == 0:
                                    walk_block[dtype, _MR, v, False, True](
                                        ct, ldc, at, lda, bt, ldb, kc, rows, tail, ahead
                                    )
                                else:
                                    walk_block[dtype, _MR, v, True, True](
                                        ct, ldc, at, lda, bt, ldb, kc, rows, tail, ahead
                                    )
                            elif p0 == 0:
                                walk_block[dtype, _MR, v](
                                    ct, ldc, at, lda, bt, ldb, kc, rows, tail
                                )
                            else:
                                walk_block[dtype, _MR, v, True](
                                    ct, ldc, at, lda, bt, ldb, kc, rows, tail
                                )
                            i += rows
                j += cols
            p0 += kc


def row_stream_l2_gemm[
    dtype: DType
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype]):
    """C = A * B on the calling core, for a B that fits in its L2."""
    var cp = WalkPtr[dtype](unsafe_from_address=Int(c.data.unsafe_ptr()))
    var ap = WalkPtr[dtype](unsafe_from_address=Int(a.data.unsafe_ptr()))
    var bp = WalkPtr[dtype](unsafe_from_address=Int(b.data.unsafe_ptr()))
    var n = c.cols
    var k = a.cols
    _stream_slice[dtype](cp, n, ap, k, bp, n, a.rows, n, k, _KC_L2)


def _stream_split[
    dtype: DType
](
    mut c: Matrix[dtype],
    a: Matrix[dtype],
    b: Matrix[dtype],
    group: Int,
    cores: Int,
    unit: Int,
    threads: Bool = True,
):
    """C = A * B with K split over up to `cores` cores, `group` rows of B at a
    time (see the module docstring). Without `threads` the calling core does
    the same parts one after the other, so C comes out bit for bit the same."""
    comptime W = simd_width_of[dtype]()
    comptime ELEM = size_of[Scalar[dtype]]()
    var cp = WalkPtr[dtype](unsafe_from_address=Int(c.data.unsafe_ptr()))
    var ap = WalkPtr[dtype](unsafe_from_address=Int(a.data.unsafe_ptr()))
    var bp = WalkPtr[dtype](unsafe_from_address=Int(b.data.unsafe_ptr()))
    var m = a.rows
    var n = c.cols
    var k = a.cols
    # K goes out in whole groups of rows, and every worker gets one: a
    # worker with no rows would leave its partial C unwritten.
    var units = ceildiv(k, unit)
    var nw = min(cores, units)
    if nw <= 1:
        _stream_slice[dtype](cp, n, ap, k, bp, n, m, n, k, group)
        return

    # The partials: line-aligned rows, and a gap between workers that keeps
    # their buffers off the same 4 KB offsets.
    var ldp = ceildiv(n, W) * W
    var per = ceildiv(m * ldp * ELEM + 4096 + 256, 128) * 128 // ELEM
    var scratch = Scratch(nw * per * ELEM)
    var parts = scratch.ptr.unsafe_bitcast[Scalar[dtype]]()

    def stream(wid: Int) {imm ap, imm bp, imm parts, imm m, imm n, imm k, imm nw, imm units, imm unit, imm group, imm per, imm ldp}:
        var k0 = (wid * units // nw) * unit
        var k1 = min(k, ((wid + 1) * units // nw) * unit)
        _stream_slice[dtype](
            parts + wid * per, ldp, ap + k0, k, bp + k0 * n, n, m, n, k1 - k0, group
        )

    if threads:
        fork_join(stream, nw)
    else:
        for wid in range(nw):
            stream(wid)

    # One core adds up a small C faster than a second fork can start.
    var adders = nw if threads and nw * m * ldp >= _MIN_ADD else 1

    def reduce(wid: Int) {imm cp, imm parts, imm m, imm n, imm nw, imm adders, imm per, imm ldp}:
        var vecs = ldp // W
        var j0 = (wid * vecs // adders) * W
        var j1 = ((wid + 1) * vecs // adders) * W
        var lane = SIMD[DType.int32, W]()
        comptime for e in range(W):
            lane[e] = Int32(e)
        var last = lane.lt(SIMD[DType.int32, W](Int32(n - (ldp - W))))
        for r in range(m):
            for j in range(j0, j1, W):
                var at = parts + (r * ldp + j)
                var s = at.unsafe_load[width=W]()
                for q in range(1, nw):
                    s += (at + q * per).unsafe_load[width=W]()
                if j + W <= n:
                    (cp + (r * n + j)).unsafe_store(s)
                else:
                    masked_store[W](s, cp + (r * n + j), last)

    if adders == 1:
        reduce(0)
    else:
        fork_join(reduce, adders)
    scratch.release()


def row_stream_small_gemm[
    dtype: DType
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype], threads: Bool):
    """C = A * B with a small C and a deep K, split over the cores: at most
    one per 23,000 multiply-adds, and 8 (more than 4 are unmeasured). C is
    the same with and without `threads`."""
    var mnk = a.rows * a.cols * c.cols
    _stream_split[dtype](
        c, a, b, _KC_L2, min(physical_cores(), min(8, mnk // 23000)), 8, threads
    )


def row_stream_gemm[
    dtype: DType
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype]):
    """C = A * B, B streamed in row order (see the module docstring)."""
    var group = _group_rows(a.rows)
    _stream_split[dtype](c, a, b, group, num_physical_cores(), group)
