"""f32 products with 1 to 13 columns and f64 with 1 to 8: dot products along
A's rows, in whole vectors.

The other kernels hold a row of C in vectors, so with 3 columns of f32 an FMA
does 3 useful multiply-adds out of 16. Here each element of C is the dot product
of a row of A with a column of B, and every FMA is full but the last of a row,
which is masked. B is first turned so that a vector holds W consecutive elements
of one column. matmul/rowdot.mojo does the same with a scalar loop for the end
of each row, for bf16, f16 and targets without AVX-512.

A tile takes R rows and NC columns. The R * NC sums end as one vector each, and
`_sums` adds up W of them at a time, in 1.5 shuffles and adds per sum where one
by one they take about 8.
"""

from matmul.cpu_cache import physical_cores
from matmul.fork_join import fork_join
from matmul.matrix import Matrix
from matmul.smalltile import _ptr
from matmul.walktile import WalkPtr, _lane_mask
from std.math import ceildiv
from std.memory import stack_allocation
from std.sys import simd_width_of, size_of
from std.sys.intrinsics import masked_load


# The most columns, and at most one vector of them (`dot_max_n`): `_many_columns_ok`
# has where they stop paying.
comptime DOT_MAX_N = 13
# B's K block, for the columns of one call: half the L1. When A is past
# `_BIG_A` it comes from the L3 or from memory, and fewer breaks in reading its
# rows matter more (f64 744x2x1490 right after a large call 0.55x -> 1.07x of
# the kernel before). On a smaller A the longer block loses 5%.
comptime _B_BYTES = 24 << 10
comptime _B_BYTES_BIG = 64 << 10
comptime _BIG_A = 5 << 19


def dot_max_n[dtype: DType]() -> Int:
    return min(simd_width_of[dtype](), DOT_MAX_N)


@always_inline
def dot_rows_ok[dtype: DType](m: Int, n: Int, k: Int) -> Bool:
    """`_fits`, after one comparison with a K below which it never passes.
    Every small product asks this, and a call of `_fits` took 6 ns of 36."""
    if n < 1 or n > dot_max_n[dtype]():
        return False
    if k < 7 * n + 4 and (m < 32 or k < 16):
        return False
    return _fits[dtype](m, n, k)


def _tall_ok[dtype: DType](m: Int, n: Int, k: Int) -> Bool:
    """`_fits` for a K under 100 and enough rows to pay for turning B, where K
    can be shorter. A K of whole vectors gains earliest: with a masked end, a
    row of A costs as much as with the whole vector. Granite Rapids VM, K 14 to
    100 by 16 to 1000 rows, against the kernels that hold C's rows in vectors:
    1.2-1.9x just below the older limits (f32 1000x3x31 1.92x, f64 200x1x23
    2.4x). From 7 columns the rows needed grow with the cores past 4, as in
    `_many_columns_ok`."""
    if k < 16 or k >= 100:
        return False
    var cores = max(physical_cores(), 4)
    comptime W = simd_width_of[dtype]()
    var whole = k % W == 0
    comptime if dtype == DType.float32:
        if n == 1:
            # rowdot.mojo's loop for the end of a row, 2 to 7 elements here. A
            # larger A is level (5000x1x70 1.00x).
            return m >= 100 and k > 32 and 2 <= k % 32 < 8 and m * k < (1 << 17)
        if m < 64:
            if m < 32 or n > 6:
                return False
            return k >= (18 if n == 2 else 23 if n == 3 else 25 if n == 4 else 32 if n == 5 else 44)
        if n <= 4:
            return whole or k >= (18 if m >= 200 or n != 3 else 19)
        if n == 5:
            return k >= (25 if m >= 200 else 30)
        if n == 6:
            return k >= (28 if m >= 200 else 44) or k == 32
        if m < 16 * cores and n > 6:
            return False
        if n == 7:
            return k >= 48
        if n == 8:
            return whole and k >= 48 or k >= 54
        return n == 9 and (k >= 64 or (k == 48 and m >= 200))
    else:
        if n == 1:
            return m >= 16 and k < 24
        # Under 64 rows the gain is 1.1x in loops, and single calls lose more.
        if m < 64:
            return False
        if n == 2:
            return True
        if n == 3:
            return whole or k >= 19
        if n == 4:
            return k >= 26 or k == 24 or (k == 16 and m >= 200)
        if n == 5:
            return k >= 36 or (whole and m >= 200 and k >= 24)
        if n == 6:
            return m >= 200 and (k >= 44 or k == 40)
        return n == 7 and whole and k >= 64 and m >= 50 * cores


@no_inline
def _fits[dtype: DType](m: Int, n: Int, k: Int) -> Bool:
    """Whether dot products beat the kernels that hold C's rows in vectors.
    Granite Rapids VM, random shapes and grids over M and K, on 4 cores and on
    one: from a K that grows with the columns, 1.5-2x on average and up to 13x.
    Below it, calls of 30-120 ns took up to twice as long (f32 2x3x16).

    With few rows and a deep K the older routes split K over the cores and win
    (f64 3x3x100000 0.3x, f32 3x4x100000 0.6x, f64 9x6x21297 0.4x)."""
    comptime F32 = dtype == DType.float32
    if _tall_ok[dtype](m, n, k):
        return True
    if m < 5:
        # Against the several sums per element of fewsums.mojo.
        return _few_rows_ok[dtype](m, n, k)
    if n == 1:
        return _one_column_ok[dtype](m, k)
    if n == 2:
        comptime DEEP = 1 << 17 if F32 else 1 << 15
        return k >= (24 if m >= 16 else 32) and (k <= DEEP or m >= 24)
    if n == 3:
        if m < 16:
            return k >= (48 if m >= 8 else 80) and k <= (8192 if F32 else 4096)
        return k >= 32 and k <= 1 << 16
    if n >= (9 if F32 else 5):
        return _many_columns_ok[dtype](m, n, k)
    comptime if F32:
        if n == 4:
            if m < 8:
                return k >= 64 and k <= 8192
            return k >= 32 and k <= (1 << 14 if m < 14 else 1 << 16)
        if m < 8:
            return n <= 6 and k >= (96 if n == 5 else 128) and k < 4096
        var least = (48 if n == 5 else 56 if n == 6 else 64) if m >= 16 else 80
        return k >= max(least, 80 if n == 8 else 0) and (m >= 16 or k < 3072)
    else:
        if n == 4:
            if m < 16:
                return m >= 4 and k >= (48 if m >= 8 else 80) and k < 4096
            return k >= 32 and k <= 1 << 14
        return False


def _many_columns_ok[dtype: DType](m: Int, n: Int, k: Int) -> Bool:
    """`_fits` for f32 with 9 to 13 columns and f64 with 5 to 8, where the FMAs
    of the other kernels are half full or better. Turning B and adding up the
    sums cost more here, so K has to be deeper, and more so with few rows. In
    loops over 60 random shapes this read 1.3x (f32) and 1.2x (f64), on 4 cores
    and on one. An A past the L2 gains too in f64 with 5 and 6 columns (8547x6x208
    1.17x). On 4 cores, few rows leave the older routes a split of K. The rows
    needed there grow with the cores, since each one turns B for itself."""
    var cores = physical_cores()
    var one = cores == 1
    # 40 and 100 rows on 4 cores.
    var some = 10 * max(cores, 4)
    var many = 25 * max(cores, 4)
    var least: Int
    comptime if dtype == DType.float32:
        if n > 13 or m < (18 if one else some):
            return False
        if n == 9:
            least = 80 if m >= some else 120
        elif n == 10:
            least = 80 if m >= many else 120 if m >= some else 400
        elif n == 11:
            least = 120 if m >= many else 200 if one and m >= some else 400
        elif n == 12:
            least = 200 if m >= many else 256 if one and m >= some else 400
        else:
            least = 400
            if m < some:
                return False
        # A past the L2.
        if n >= 10 and k >= 1500 and m * k > 1 << 19:
            return False
        return k >= least and (one or m >= many or k < 1500)
    else:
        if n <= 6:
            if m < 16:
                return one and m >= 12 and k >= 80
            least = 48 if n == 5 else 80
            if one or m >= some:
                return k >= least
            # 32x6x30000 0.74x.
            var deepest = 1 << 14 if m >= 8 * cores else 512 if n == 5 else 256
            return k >= least and k <= deepest
        if m < (18 if one else some):
            return False
        if n == 7:
            least = 100 if m >= (some if one else many) else 200 if one and m >= 24 else 400
        else:
            if m < some:
                return False
            least = 800 if m < 60 else 200 if one else 500
        if k >= (1500 if n == 7 else 1200) and m * k > 1 << 18:
            return False
        return k >= least and (one or m >= many or k < 1500)


@always_inline
def _few_rows_ok[dtype: DType](m: Int, n: Int, k: Int) -> Bool:
    """`_fits` for 1 to 4 rows. fewsums.mojo is full on these rows with n lanes
    in each FMA, so dot products win where W lanes make up for turning B: from a
    K that falls with the rows and grows with the columns."""
    comptime F32 = dtype == DType.float32
    if n == 1:
        return m > 1 and _one_column_ok[dtype](m, k)
    if m == 1:
        # Past this size the K split runs on all cores.
        return n == 2 and k >= 64 and k <= 12288
    if n == 2:
        return k >= 40 and k <= (1 << 17 if F32 else 1 << 15)
    if n == 3:
        return k >= (96 if F32 else 128) and k <= (8192 if F32 else 4096)
    comptime if F32:
        if n == 4:
            return k >= 64 and k <= 8192
        if n == 5:
            return k >= (320 if m == 2 else 200 if m == 3 else 160) and k < 4096
        return n == 6 and k >= (512 if m == 2 else 400 if m == 3 else 200) and k < 4096
    else:
        return n == 4 and m == 4 and k >= 80 and k < 4096


def _one_column_split_ok[dtype: DType](m: Int, k: Int) -> Bool:
    """Whether one column gains from its rows split over all cores where
    rowdot.mojo runs on one, or on fewer: up to 2^18 multiply-adds. On 4 cores
    loops over random shapes read 1.31x in f64 and f32 on Granite Rapids, 1.36x
    and 1.17x on Emerald Rapids. With few rows the longer blocks of rowdot.mojo
    are level or ahead from about 80000 (f32 8x1x15000 0.8x)."""
    var size = m * k
    if size >= (1 << 18) or physical_cores() == 1 or not dot_split_pays[dtype](m, 1, k):
        return False
    return m >= 16 or (dtype == DType.float64 and m >= 8 and size < (1 << 17))


def dot_split_pays[dtype: DType](m: Int, n: Int, k: Int) -> Bool:
    """Whether `dot_rows_gemm` gains from all cores while the pool is up: from
    5800 FMAs (about 1 us) on 4 cores. One column reads all of A for one FMA per
    vector, mostly from the L2, so there the size of A counts too: from 50000
    multiply-adds in f64 and 60000 in f32. Loops gain from 40000 on, but calls
    right after a large product lose there (f32 555x1x80 0.75x)."""
    comptime ONE_COLUMN = 50000 if dtype == DType.float64 else 60000
    var cores = max(4, physical_cores())
    return dot_rows_work[dtype](m, n, k) * 4 >= 5800 * cores or (
        n == 1 and m * k * 4 >= ONE_COLUMN * cores
    )


def _one_column_ok[dtype: DType](m: Int, k: Int) -> Bool:
    """`_fits` for N = 1, against rowdot.mojo. On small products the
    masked end of a row is what gains, so K must leave one there. Past 3 MB of
    A, 8 rows with 2 vectors each read it faster than 12 rows with one (f64
    3000x1x480 90 us against 420), unless most of a row is its end. Several cores
    also get what `_one_column_split_ok` says."""
    if _one_column_split_ok[dtype](m, k):
        return True
    comptime STEP = 2 * simd_width_of[dtype]()
    var end = k % STEP
    if m * k < (1 << 17):
        return end >= 8 and m >= 8 and m * k >= 192 and (k >= 12 or (k == 11 and m >= 100))
    # rowdot.mojo's blocks read long rows faster: f32 24x1x10000 3 us against 6.6
    # when both run on one core.
    if dtype == DType.float32 and m >= 16 and k >= 2048:
        return False
    return m * k * size_of[Scalar[dtype]]() <= 3 << 20 or (
        dtype == DType.float32 and k < 2 * STEP and end >= 8
    )


@always_inline
def dot_ksplit_ok[dtype: DType](m: Int, n: Int, k: Int) -> Bool:
    """`_ksplit_fits`, after the comparison that most products fail."""
    return k >= 800 and n <= dot_max_n[dtype]() and _ksplit_fits[dtype](m, n, k)


@no_inline
def _ksplit_fits[dtype: DType](m: Int, n: Int, k: Int) -> Bool:
    """Whether `dot_ksplit_gemm` over all cores beats the other routes: few rows
    for their K, so that a split of the rows would have each core turn all of B
    for little work. Grids over 1 to 100 rows and K of 100 to 80000 on a 4-core
    Granite Rapids VM: 1.3-3x."""
    var cores = physical_cores()
    if m < 1 or n < 1 or m * n > KSPLIT_MAX_C or k < 60 * m or cores == 1:
        return False
    # More cores than pieces, and rows enough to keep them all busy.
    if cores > KSPLIT_MAX_PIECES and m >= 2 * cores:
        return False
    comptime F32 = dtype == DType.float32
    # One column isn't turned, so there a split of the rows does as well.
    if n == 1 and (m > 16 or k < (8192 if F32 else 16384)):
        return False
    # With C's rows most of a vector the older split of K, whose tiles take up
    # to 8 rows, is ahead past these K (f32 5x13x24000 0.75x, f64 5x8x12000
    # 0.70x), and with more rows once A and B are far past the L2.
    var few = 2 <= m < 12
    comptime if F32:
        if n >= 10 and k >= (2800 if few else 30000):
            return False
        if n == 9 and few and k >= 10000:
            return False
    else:
        if n == 8 and k >= (2400 if few else 13000):
            return False
        if n == 7 and k >= (6000 if few else 30000):
            return False
    # The work that pays for a fork on 4 cores, and as much per piece on more.
    var least = 3200 if F32 else 5800
    return dot_rows_work[dtype](m, n, k) * 4 >= least * max(4, min(cores, KSPLIT_MAX_PIECES))


@always_inline
def dot_rows_work[dtype: DType](m: Int, n: Int, k: Int) -> Int:
    """The size of a product in FMAs, with 4 more per element of C for its
    sum."""
    return m * n * (ceildiv(k, simd_width_of[dtype]()) + 4)


def _pick[W: Int](bit: Int, low: Bool) -> Array[SIMDLength, W]:
    """Shuffle masks over two vectors p and q for `_sums`. With `low`, lane i is
    p[i] where `bit` of i is clear and q[i] where it is set. Without, the lanes
    that this leaves out, moved to the other value of `bit`."""
    var o = Array[SIMDLength, W](fill=0)
    for i in range(W):
        var from_q = W if (i >> bit) & 1 else 0
        o[i] = from_q + (i if low else i ^ (1 << bit))
    return o^


def _every_other[W: Int](first: Int) -> Array[SIMDLength, W]:
    """Every second lane of two vectors, from lane `first`."""
    var o = Array[SIMDLength, W](fill=0)
    for i in range(W):
        o[i] = 2 * i + first
    return o^


def _log2_up(n: Int) -> Int:
    var bits = 0
    while (1 << bits) < n:
        bits += 1
    return bits


@always_inline
def _sums[
    dtype: DType, W: Int, COUNT: Int, N: Int
](acc: Array[SIMD[dtype, W], N], first: Int) -> SIMD[dtype, W]:
    """A vector whose lane i is the sum over acc[first + i], for i < COUNT <= W.
    Each round adds neighbours pairwise: afterwards bit l of a lane's number
    says which of the two it came from."""
    comptime Vec = SIMD[dtype, W]
    comptime ROUNDS = _log2_up(COUNT)
    var x = Array[Vec, W](fill=Vec(0))
    comptime for i in range(COUNT):
        x[i] = acc[first + i]
    comptime for l in range(ROUNDS):
        comptime for i in range(1 << (ROUNDS - l - 1)):
            var p = x[2 * i]
            var q = x[2 * i + 1]
            x[i] = (
                p._shuffle_list[W, _pick[W](l, True)](q)
                + p._shuffle_list[W, _pick[W](l, False)](q)
            )
    var v = x[0]
    comptime for l in range(ROUNDS, _log2_up(W)):
        v = v + v._shuffle_list[W, _pick[W](l, False)](v)
    return v


@no_inline
def _dot_tile[
    dtype: DType, R: Int, NC: Int, ACC: Bool
](
    c: WalkPtr[dtype], ldc: Int,
    a: WalkPtr[dtype], lda: Int,
    b: WalkPtr[dtype], k: Int,
):
    """C = A * B (C += A * B under ACC) on R rows and NC columns, with B as
    `_turn` leaves it."""
    comptime W = simd_width_of[dtype]()
    comptime Vec = SIMD[dtype, W]
    comptime U = _unroll(NC)
    comptime GROUPS = (R + 2) // 3
    comptime SUMS = R * NC
    var acc = Array[Vec, SUMS * U](fill=Vec(0))
    # One moving pointer per three rows of A, as in matmul/walktile.mojo.
    var ap = Array[WalkPtr[dtype], GROUPS](uninitialized=True)
    comptime for g in range(GROUPS):
        ap[g] = a + 3 * g * lda
    var bp = b
    for _ in range(k // (W * U)):
        comptime for u in range(U):
            var x = Array[Vec, R](uninitialized=True)
            comptime for r in range(R):
                x[r] = (ap[r // 3] + ((r % 3) * lda + u * W)).unsafe_load[width=W]()
            comptime for j in range(NC):
                var y = (bp + (u * NC + j) * W).unsafe_load[width=W]()
                comptime for r in range(R):
                    comptime q = (r * NC + j) * U + u
                    acc[q] = x[r].fma(y, acc[q])
        bp = bp + NC * W * U
        comptime for g in range(GROUPS):
            ap[g] = ap[g] + W * U
    var rest = k % (W * U)
    while rest > 0:
        var mask = _lane_mask[W](min(rest, W))
        var x = Array[Vec, R](uninitialized=True)
        comptime for r in range(R):
            x[r] = masked_load[W](ap[r // 3] + (r % 3) * lda, mask, Vec(0))
        comptime for j in range(NC):
            var y = masked_load[W](bp + j * W, mask, Vec(0))
            comptime for r in range(R):
                comptime q = (r * NC + j) * U
                acc[q] = x[r].fma(y, acc[q])
        bp = bp + NC * W
        comptime for g in range(GROUPS):
            ap[g] = ap[g] + W
        rest -= W
    comptime if U > 1:
        comptime for i in range(SUMS):
            var v = acc[i * U]
            comptime for u in range(1, U):
                v = v + acc[i * U + u]
            acc[i] = v
    comptime OUT = ceildiv(SUMS, W)
    var out = Array[Scalar[dtype], OUT * W](uninitialized=True)
    var op = out.unsafe_ptr()
    comptime for t in range(OUT):
        (op + t * W).unsafe_store(
            _sums[dtype, W, min(W, SUMS - t * W)](acc, t * W)
        )
    comptime for r in range(R):
        comptime for j in range(NC):
            comptime if ACC:
                c[unsafe_offset=r * ldc + j] += op[unsafe_offset=r * NC + j]
            else:
                c[unsafe_offset=r * ldc + j] = op[unsafe_offset=r * NC + j]


def _tile_rows(columns: Int) -> Int:
    """Rows per tile: with its sums, one vector per row and one of B it stays
    within 32 registers."""
    return [0, 12, 6, 6, 6, 5, 4, 3, 3, 3, 2, 2, 2, 2][columns]


def _unroll(columns: Int) -> Int:
    """Vectors of K per step, so that enough FMAs run at once."""
    return 2 if columns <= 2 else 1


@always_inline
def _dot_band[
    dtype: DType, NC: Int
](
    c: WalkPtr[dtype], ldc: Int,
    a: WalkPtr[dtype], lda: Int,
    b: WalkPtr[dtype], k: Int, m: Int, add: Bool,
):
    """`m` rows in tiles of even height."""
    comptime MOST = _tile_rows(NC)
    var tiles = ceildiv(m, MOST)
    for t in range(tiles):
        var i = m * t // tiles
        var rows = m * (t + 1) // tiles - i
        comptime for r in range(1, MOST + 1):
            if rows == r:
                if add:
                    _dot_tile[dtype, r, NC, True](
                        c + i * ldc, ldc, a + i * lda, lda, b, k
                    )
                else:
                    _dot_tile[dtype, r, NC, False](
                        c + i * ldc, ldc, a + i * lda, lda, b, k
                    )


@always_inline
def _turn[
    dtype: DType, P: Int
](b: WalkPtr[dtype], n: Int, k: Int, dst: WalkPtr[dtype]):
    """K x N of B, stored with N <= P columns, as W rows of column 0, W of
    column 1 and so on, then the next W rows. Reads P lanes from the start of
    each row, and goes element by element where that would pass the end of B."""
    comptime W = simd_width_of[dtype]()
    comptime Vec = SIMD[dtype, W]
    comptime ROWS = W // P
    var s = 0
    while s + W <= k and (s + W - 1) * n + P <= k * n:
        var v = Array[Vec, P](uninitialized=True)
        comptime for i in range(P):
            var x = Vec(0)
            comptime for q in range(ROWS):
                x = x.insert[offset=q * P](
                    (b + (s + i * ROWS + q) * n).unsafe_load[width=P]()
                )
            v[i] = x
        comptime for _ in range(_log2_up(P)):
            var w = Array[Vec, P](uninitialized=True)
            comptime for i in range(P // 2):
                var p = v[2 * i]
                var q = v[2 * i + 1]
                w[i] = p._shuffle_list[W, _every_other[W](0)](q)
                w[i + P // 2] = p._shuffle_list[W, _every_other[W](1)](q)
            v = w^
        comptime for j in range(P):
            if j < n:
                (dst + s * n + j * W).unsafe_store(v[j])
        s += W
    while s < k:
        for p in range(s, min(s + W, k)):
            for j in range(n):
                dst[unsafe_offset=s * n + j * W + p - s] = b[unsafe_offset=p * n + j]
        s += W


@always_inline
def _dot_part[
    dtype: DType
](
    c: WalkPtr[dtype], a: WalkPtr[dtype], b: WalkPtr[dtype],
    m: Int, n: Int, k: Int, depth: Int, kc: Int,
):
    """C = A * B on `m` rows and `depth` steps of K, in K blocks of `kc`. A's
    rows lie `k` apart. B is turned block by block, on this thread's stack: a
    block is at most 65 KB, and memory that another core wrote last took
    longer."""
    comptime W = simd_width_of[dtype]()
    comptime MAX_N = dot_max_n[dtype]()
    # A K block can be a step longer than `_B_BYTES_BIG` allows.
    comptime ROOM = _B_BYTES_BIG // size_of[Scalar[dtype]]() + DOT_MAX_N * 2 * W
    var dst = WalkPtr[dtype](
        unsafe_from_address=Int(
            stack_allocation[ROOM, Scalar[dtype], alignment=64]()
        )
    )
    for p in range(0, depth, kc):
        var now = min(kc, depth - p)
        var src = b + p * n
        # One column is in place already.
        if n == 1:
            dst = src
        elif n == 2:
            _turn[dtype, 2](src, n, now, dst)
        elif n <= 4:
            _turn[dtype, 4](src, n, now, dst)
        elif n <= 8:
            _turn[dtype, 8](src, n, now, dst)
        else:
            comptime if W >= 16:
                _turn[dtype, 16](src, n, now, dst)
        comptime for nc in range(1, MAX_N + 1):
            if n == nc:
                _dot_band[dtype, nc](c, n, a + p, k, dst, now, m, p > 0)


def _block_steps[dtype: DType](m: Int, n: Int, k: Int, depth: Int) -> Int:
    """The K block for `depth` steps of an M x N x K product: even blocks, in
    whole double steps."""
    comptime STEP = 2 * simd_width_of[dtype]()
    comptime ELEM = size_of[Scalar[dtype]]()
    var most = _B_BYTES_BIG if m * k * ELEM > _BIG_A else _B_BYTES
    var blocks = ceildiv(depth, most // (ELEM * n * STEP) * STEP)
    return ceildiv(ceildiv(depth, blocks), STEP) * STEP


def dot_rows_gemm[
    dtype: DType
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype], workers: Int):
    """C = A * B for N up to `dot_max_n`, the rows split evenly over `workers`.
    Each turns B for itself. The result doesn't depend on `workers`."""
    var m = a.rows
    var n = c.cols
    var k = a.cols
    var cp = _ptr(c)
    var ap = _ptr(a)
    var bp = _ptr(b)
    var kc = _block_steps[dtype](m, n, k, k)
    var nw = max(1, min(workers, m))

    def work(w: Int) {imm cp, imm ap, imm bp, imm m, imm n, imm k, imm kc, imm nw}:
        var i = m * w // nw
        var rows = m * (w + 1) // nw - i
        _dot_part[dtype](cp + i * n, ap + i * k, bp, rows, n, k, k, kc)

    if nw == 1:
        work(0)
    else:
        fork_join(work, nw)


# The most elements of C for `dot_ksplit_gemm`, and the most pieces of K.
comptime KSPLIT_MAX_C = 1024
comptime KSPLIT_MAX_PIECES = 16


def dot_ksplit_gemm[
    dtype: DType
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype], pieces: Int, threads: Bool):
    """C = A * B for N up to `dot_max_n` and a C of up to `KSPLIT_MAX_C`
    elements and K >= 1, split into `pieces`: each has its own sum of C, and the caller
    adds these up in order. So each core turns only its piece of B. The result
    depends on `pieces` and is the same with and without `threads`."""
    comptime STEP = 2 * simd_width_of[dtype]()
    var m = a.rows
    var n = c.cols
    var k = a.cols
    var cp = _ptr(c)
    var ap = _ptr(a)
    var bp = _ptr(b)
    var steps = ceildiv(k, STEP)
    var parts = max(1, min(pieces, min(steps, KSPLIT_MAX_PIECES)))
    var kc = _block_steps[dtype](m, n, k, ceildiv(steps, parts) * STEP)
    # A cache line between two sums at least.
    var room = (m * n + 31) // 16 * 16
    var sums = WalkPtr[dtype](
        unsafe_from_address=Int(
            stack_allocation[
                (KSPLIT_MAX_PIECES - 1) * (KSPLIT_MAX_C + 32), Scalar[dtype], alignment=64
            ]()
        )
    )

    def work(w: Int) {
        imm cp, imm ap, imm bp, imm m, imm n, imm k, imm kc, imm steps, imm parts,
        imm sums, imm room,
    }:
        var p = steps * w // parts * STEP
        var depth = min(k, steps * (w + 1) // parts * STEP) - p
        _dot_part[dtype](
            cp if w == 0 else sums + (w - 1) * room, ap + p, bp + p * n, m, n, k, depth, kc
        )

    if threads and parts > 1:
        fork_join(work, parts)
    else:
        for w in range(parts):
            work(w)
    comptime W = simd_width_of[dtype]()
    var size = m * n
    for w in range(parts - 1):
        var from_ = sums + w * room
        var i = 0
        while i + W <= size:
            (cp + i).unsafe_store(
                (cp + i).unsafe_load[width=W]() + (from_ + i).unsafe_load[width=W]()
            )
            i += W
        while i < size:
            cp[unsafe_offset=i] += from_[unsafe_offset=i]
            i += 1
