"""f16 and bf16 products with few columns: dot products along A's rows.

The kernels that hold a row of C in vectors, or in AMX tiles, use a fraction of
them with a few columns, and the f16 tile kernel first splits all of A. Here
every step takes a whole vector of K: 16 elements of f16, widened as they are
loaded, or 32 of bf16 for vdpbf16ps. matmul/dotrows.mojo does this for f32 and
f64; its `_sums` adds up the vectors of a tile.

B is turned a K block at a time into strips of up to 6 columns. A strip holds
one vector of each column per step, f16 already widened to f32. C is summed in
f32 and rounded once.
"""

from matmul.cpu_cache import physical_cores
from matmul.dotrows import _every_other, _sums
from matmul.fork_join import (
    fork_join, loop_under_way, pool_active_within, pool_free, pool_is_warm,
    pool_ready, pool_warm_peek, sole_begin, sole_end,
)
from matmul.matrix import Matrix
from matmul.smalltile import _ptr
from matmul.walktile import WalkPtr, _lane_mask
from matmul.workspace import Scratch
from std.math import ceildiv
from std.memory import bitcast, stack_allocation
from std.sys import llvm_intrinsic
from std.sys.intrinsics import masked_load, masked_store, prefetch, PrefetchOptions

comptime _F32 = DType.float32
comptime _Vec = SIMD[_F32, 16]
comptime WIDE_DOT_MAX_N = 32
comptime _STRIP = 6
# B's K block, as in matmul/dotrows.mojo.
comptime _B_BYTES = 24 << 10
comptime _B_BYTES_BIG = 64 << 10
# Products with more columns than this never come here.
comptime WIDE_DOT_TRY_N = 24


@always_inline
def _step[dtype: DType]() -> Int:
    """Elements of K per vector."""
    return 32 if dtype == DType.bfloat16 else 16


@always_inline
def _load[dtype: DType, MASK: Bool](p: WalkPtr[dtype], count: Int) -> _Vec:
    """One step of a row of A, or its first `count` elements under MASK: the
    f32 values of f16, the bits of bf16."""
    comptime S = _step[dtype]()
    var x: SIMD[dtype, S]
    comptime if MASK:
        x = masked_load[S](p, _lane_mask[S](count), SIMD[dtype, S](0))
    else:
        x = p.unsafe_load[width=S]()
    comptime if dtype == DType.bfloat16:
        return bitcast[_F32, 16](x)
    else:
        return rebind[_Vec](x.cast[_F32]())


@always_inline
def _add[dtype: DType](acc: _Vec, x: _Vec, y: _Vec) -> _Vec:
    comptime if dtype == DType.bfloat16:
        comptime V32 = SIMD[DType.bfloat16, 32]
        return llvm_intrinsic["llvm.x86.avx512bf16.dpbf16ps.512", _Vec](
            acc, bitcast[DType.bfloat16, 32](x), bitcast[DType.bfloat16, 32](y)
        )
    else:
        return x.fma(y, acc)


@no_inline
def _tile[
    dtype: DType, R: Int, NC: Int, ACC: Bool
](c: WalkPtr[_F32], ldc: Int, a: WalkPtr[dtype], lda: Int, b: WalkPtr[_F32], k: Int):
    """C = A * B (C += A * B under ACC) on R rows and one strip of NC columns."""
    comptime S = _step[dtype]()
    comptime GROUPS = (R + 2) // 3
    comptime SUMS = R * NC
    var acc = Array[_Vec, SUMS](fill=_Vec(0))
    var ap = Array[WalkPtr[dtype], GROUPS](uninitialized=True)
    comptime for g in range(GROUPS):
        ap[g] = a + 3 * g * lda
    var bp = b
    for _ in range(k // S):
        var x = Array[_Vec, R](uninitialized=True)
        comptime for r in range(R):
            x[r] = _load[dtype, False](ap[r // 3] + (r % 3) * lda, S)
            # The next tile's row: up to 1.2x on one core when A is past the L2.
            prefetch[PrefetchOptions().for_read().high_locality().to_data_cache()](
                ap[r // 3] + (r % 3 + R) * lda
            )
        comptime for j in range(NC):
            var y = (bp + j * 16).unsafe_load[width=16]()
            comptime for r in range(R):
                acc[r * NC + j] = _add[dtype](acc[r * NC + j], x[r], y)
        bp = bp + NC * 16
        comptime for g in range(GROUPS):
            ap[g] = ap[g] + S
    var rest = k % S
    if rest > 0:
        # `_turn` leaves zeros in B past the last row.
        comptime for r in range(R):
            var x = _load[dtype, True](ap[r // 3] + (r % 3) * lda, rest)
            comptime for j in range(NC):
                var y = (bp + j * 16).unsafe_load[width=16]()
                acc[r * NC + j] = _add[dtype](acc[r * NC + j], x, y)
    comptime OUT = ceildiv(SUMS, 16)
    var out = Array[Float32, OUT * 16](uninitialized=True)
    var op = out.unsafe_ptr()
    comptime for t in range(OUT):
        (op + t * 16).unsafe_store(_sums[_F32, 16, min(16, SUMS - t * 16)](acc, t * 16))
    comptime for r in range(R):
        comptime for j in range(NC):
            comptime if ACC:
                c[unsafe_offset=r * ldc + j] += op[unsafe_offset=r * NC + j]
            else:
                c[unsafe_offset=r * ldc + j] = op[unsafe_offset=r * NC + j]


@always_inline
def _tile_rows(columns: Int) -> Int:
    """Rows per tile over strips of up to `columns`: the sums, a vector per row
    and one of B stay within 32 registers."""
    return [0, 12, 9, 7, 6, 5, 4][columns]


@always_inline
def _strip[
    dtype: DType, R: Int, ACC: Bool
](c: WalkPtr[_F32], ldc: Int, a: WalkPtr[dtype], lda: Int, b: WalkPtr[_F32], k: Int, nc: Int):
    comptime for q in range(1, _STRIP + 1):
        comptime if R <= _tile_rows(q):
            if nc == q:
                _tile[dtype, R, q, ACC](c, ldc, a, lda, b, k)


@always_inline
def _turn[
    dtype: DType
](b: WalkPtr[dtype], n: Int, nc: Int, k: Int, dst: WalkPtr[_F32], room: Int):
    """`nc` <= 6 columns of K rows of B, `n` elements apart, as the vectors
    `_tile` reads. `room` counts the elements from `b` to the end of B: the rows
    that have 8 before it are read whole."""
    comptime S = _step[dtype]()
    comptime ROWS = S // 8
    comptime V = SIMD[dtype, S]
    var s = 0
    while s + S <= k and (s + S - 1) * n + 8 <= room:
        var v = Array[V, 8](uninitialized=True)
        comptime for i in range(8):
            var x = V(0)
            comptime for q in range(ROWS):
                x = x.insert[offset=q * 8]((b + (s + i * ROWS + q) * n).unsafe_load[width=8]())
            v[i] = x
        comptime if dtype == DType.bfloat16:
            _halve[dtype, S](v)
            comptime for j in range(_STRIP):
                if j < nc:
                    (dst + (s // S * nc + j) * 16).unsafe_store(bitcast[_F32, 16](v[j]))
        else:
            var w = Array[_Vec, 8](uninitialized=True)
            comptime for i in range(8):
                w[i] = rebind[_Vec](v[i].cast[_F32]())
            _halve[_F32, 16](w)
            comptime for j in range(_STRIP):
                if j < nc:
                    (dst + (s // S * nc + j) * 16).unsafe_store(w[j])
        s += S
    while s < k:
        for j in range(nc):
            var x = V(0)
            for p in range(s, min(s + S, k)):
                x[p - s] = b[unsafe_offset=p * n + j]
            (dst + (s // S * nc + j) * 16).unsafe_store(_bits[dtype](x))
        s += S


@always_inline
def _bits[dtype: DType](x: SIMD[dtype, _step[dtype]()]) -> _Vec:
    comptime if dtype == DType.bfloat16:
        return bitcast[_F32, 16](x)
    else:
        return rebind[_Vec](x.cast[_F32]())


@always_inline
def _halve[dtype: DType, W: Int](mut v: Array[SIMD[dtype, W], 8]):
    """Turns 8 vectors of rows of 8 into 8 columns."""
    comptime for _ in range(3):
        var w = Array[SIMD[dtype, W], 8](uninitialized=True)
        comptime for i in range(4):
            var p = v[2 * i]
            var q = v[2 * i + 1]
            w[i] = p._shuffle_list[W, _every_other[W](0)](q)
            w[i + 4] = p._shuffle_list[W, _every_other[W](1)](q)
        v = w^


@always_inline
def _round[dtype: DType](src: WalkPtr[_F32], dst: WalkPtr[dtype], count: Int):
    var i = 0
    while i + 16 <= count:
        (dst + i).unsafe_store((src + i).unsafe_load[width=16]().cast[dtype]())
        i += 16
    if i < count:
        var mask = _lane_mask[16](count - i)
        masked_store((masked_load[16](src + i, mask, _Vec(0))).cast[dtype](), dst + i, mask)


def wide_dots_gemm[
    dtype: DType
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype], workers: Int, split_k: Bool = False):
    """C = A * B for N up to `WIDE_DOT_MAX_N` over `workers` threads. They split
    the rows evenly and each turns B for itself, a K block at a time; the result
    doesn't depend on `workers`. Under `split_k` they split K, each takes only
    its part of B, and the caller adds up their sums."""
    comptime S = _step[dtype]()
    var m = a.rows
    var n = c.cols
    var k = a.cols
    var cp = _ptr(c)
    var ap = _ptr(a)
    var bp = _ptr(b)
    var steps_all = ceildiv(k, S)
    var nw = max(1, min(workers, steps_all if split_k else m))
    var by_k = split_k and nw > 1
    # Even K blocks, in whole steps.
    var most = (_B_BYTES_BIG if m * k > (5 << 18) else _B_BYTES) // (64 * n)
    var blocks = ceildiv(steps_all, most)
    var kc = most if by_k else ceildiv(steps_all, blocks)
    var strips = ceildiv(n, _STRIP)
    var tile = _tile_rows(ceildiv(n, strips))
    # The sums, when there are several K blocks or parts.
    var kept = by_k or blocks > 1
    var part = (m * n + 15) & ~15
    var sums = Scratch(part * 4 * (nw if by_k else 1) if kept else 0)
    var sp = sums.ptr.unsafe_bitcast[Float32]()

    def work(w: Int) {imm}:
        var i0 = 0 if by_k else m * w // nw
        var rows = m if by_k else m * (w + 1) // nw - i0
        # In steps of K.
        var first = steps_all * w // nw if by_k else 0
        var last = steps_all * (w + 1) // nw if by_k else steps_all
        var mine = sp + part * w if by_k else sp
        comptime ROOM = _B_BYTES_BIG // 4
        var turned = WalkPtr[_F32](
            unsafe_from_address=Int(stack_allocation[ROOM, Float32, alignment=64]())
        )
        var few = WalkPtr[_F32](
            unsafe_from_address=Int(
                stack_allocation[12 * WIDE_DOT_MAX_N, Float32, alignment=64]()
            )
        )
        var tiles = ceildiv(rows, tile)
        for s in range(first, last, kc):
            var steps = min(kc, last - s)
            var p = s * S
            var depth = min(steps * S, k - p)
            for t in range(strips):
                var j = n * t // strips
                _turn[dtype](
                    bp + p * n + j, n, n * (t + 1) // strips - j, depth,
                    turned + j * steps * 16, (k - p) * n - j,
                )
            for q in range(tiles):
                var i = i0 + rows * q // tiles
                var r = i0 + rows * (q + 1) // tiles - i
                var out = mine + i * n if kept else few
                for t in range(strips):
                    var j = n * t // strips
                    var nc = n * (t + 1) // strips - j
                    var strip = turned + j * steps * 16
                    comptime for h in range(1, 13):
                        if r == h:
                            if s > first:
                                _strip[dtype, h, True](out + j, n, ap + i * k + p, k, strip, depth, nc)
                            else:
                                _strip[dtype, h, False](out + j, n, ap + i * k + p, k, strip, depth, nc)
                if not by_k and s + steps == steps_all:
                    _round[dtype](out, cp + i * n, r * n)

    if nw == 1:
        work(0)
    else:
        fork_join(work, nw)
    if by_k:
        # In whole vectors, up to the padded end of a part.
        for i in range(0, m * n, 16):
            var v = (sp + i).unsafe_load[width=16]()
            for w in range(1, nw):
                v += (sp + part * w + i).unsafe_load[width=16]()
            (sp + i).unsafe_store(v)
        _round[dtype](sp, cp, m * n)
    sums.release()


@always_inline
def _one_ok_f16(m: Int, n: Int, k: Int) -> Bool:
    """Where f16 dot products on one thread beat the kernels that hold C's rows
    in vectors. Emerald Rapids, 880 random shapes against the dispatch in turns:
    1.85x on average over the 546 that pass, and none slower. The rows have to
    pay for turning B, and a K of a few vectors for the sums."""
    if n <= 4:
        if m == 1:
            return k >= 1000
        if m < 9:
            return k >= 128
        return k >= 32 or m > 200 or (n == 4 and m >= 49)
    if m < 9:
        return m > 1 and n <= 6 and k >= (160 if n == 5 or m > 4 else 600)
    if n == 5:
        return k >= (80 if m < 17 else 48 if m < 49 else 36)
    if n == 6:
        return k >= (100 if m < 17 else 64)
    if n <= 8:
        return k >= (192 if m < 49 else 128)
    if n <= 10:
        return k >= (300 if m < 17 else 200)
    return n <= 13 and m >= 17 and k >= 500


@always_inline
def _splits_k(m: Int, k: Int) -> Bool:
    """Whether threads split K rather than the rows: with few rows, so that no
    two of them turn the same part of B."""
    return k >= 64 and 4 * k >= m * m


@always_inline
def _four_ok_f16(m: Int, n: Int, k: Int) -> Bool:
    """The same on four threads, 560 shapes: 1.8x on average over the 228 that
    pass, the slowest 0.94x. With 14 columns and more only K split over the
    threads gains, 1.0-1.6x; the routes before ran some of those on one."""
    if m == 1:
        return k >= 1000
    if n <= 4:
        return k >= (128 if m < 9 else 16)
    if n > 13:
        return (
            n <= 20 and m >= 17 and m <= 150 and _splits_k(m, k)
            and k >= (200 if m <= 48 else 1000)
        )
    if m < 9:
        return k >= 1000 and n <= (6 if m == 2 else 8)
    if n <= 6:
        return k >= (64 if m < 200 else 16 if n == 5 else 32)
    if n <= 8:
        return k >= (128 if m < 100 else 64)
    if n <= 10:
        return k >= (250 if m < 17 else 128)
    return k >= (1000 if m < 17 else 256)


@always_inline
def _one_ok_bf16(m: Int, n: Int, k: Int) -> Bool:
    """`_one_ok_f16` for bf16, where the AMX tiles are the rival: 1.6x on average
    over 38 of 240 shapes, none slower. A tile does 16 rows by up to 16 columns
    at once, so only 2 and 3 columns are left, or a few rows."""
    if m > 200:
        return False
    if m == 1:
        return n <= 6 and k >= 1000
    if n == 2:
        return k >= (128 if m < 9 else 32)
    if n == 3:
        return k >= 300 if m < 9 else m > 48 and k >= 48
    return m <= 4 and n <= 5 and k >= 400


@always_inline
def _four_ok_bf16(m: Int, n: Int, k: Int) -> Bool:
    """The same on four threads, 420 shapes and then 30 in processes of their
    own. The tile routes thread few of these products. From 17 to 31 rows they
    split K themselves and win, and past 200 rows only 2 columns gain (989x4x216
    0.80x, 1715x3x121 0.92x), from a K of 24 (2864x2x21
    0.80x) up to an A of 2 MB (1286x2x3458 level)."""
    if n == 2:
        return m <= 200 or (k >= 24 and m * k <= (1 << 20))
    if m <= 16:
        return k >= 1000 and n <= (12 if m == 1 else 6 if m <= 8 else 3)
    if n <= 4 and m <= 200 and (n == 3 or m > 48):
        return k >= 1000
    # Up to 40 rows a tile route still threads some (40x9x3500 0.52x).
    return m >= 32 and m <= 64 and n <= (6 if m <= 40 else 9) and k >= 2500


@no_inline
def wide_dots_try[
    dtype: DType
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype]) -> Bool:
    """C = A * B by dot products, where they are the fastest for the shape; False
    otherwise. Core counts other than 1 and 4 are unmeasured."""
    comptime BF = dtype == DType.bfloat16
    var m = a.rows
    var n = c.cols
    var k = a.cols
    if n < 2 or n > WIDE_DOT_TRY_N or k < 16:
        return False
    var cores = physical_cores()
    if cores != 1 and cores != 4:
        return False
    # Vectors of K times columns, with what the sums and a row of A cost: about
    # 0.27 ns each on one core for f16 and 0.45 for bf16.
    var steps = m * (2 * n + 3) * (ceildiv(k, _step[dtype]()) + 3) // 2
    var split_k = _splits_k(m, k)
    var one_ok = _one_ok_bf16(m, n, k) if BF else _one_ok_f16(m, n, k)
    if cores == 1 or steps < (
        (2500 if BF else 3500) if split_k else (5000 if BF else 9000)
    ):
        if one_ok:
            wide_dots_gemm(c, a, b, 1)
        return one_ok
    if not (_four_ok_bf16(m, n, k) if BF else _four_ok_f16(m, n, k)):
        return False
    # A sleeping pool is woken from about 25 us on one core. Waking it for bf16
    # that one core leaves to the tiles lost (3438x2x29 4 ms apart 0.85x).
    comptime WAKE = 50_000 if BF else 80_000
    if steps >= WAKE and (one_ok or not BF):
        wide_dots_gemm(c, a, b, 4, split_k)
        return True
    # Below that a burst or a loop wakes it, as in matmul/f16rows.mojo. Shapes
    # that one core does not run here go on to the routes that ask
    # `pool_is_warm` themselves.
    var up: Bool
    if not one_ok:
        # The tiles take bf16 calls 4 ms apart (52x8x7425 0.83x).
        up = pool_active_within(500_000) if BF else pool_warm_peek()
    elif steps >= WAKE // 2:
        up = pool_is_warm()
    else:
        up = pool_ready(cores) or loop_under_way()
    # Several threads calling at once each keep to their own core.
    var alone = sole_begin()
    var threads = up and alone and pool_free()
    if threads:
        wide_dots_gemm(c, a, b, 4, split_k)
    elif one_ok:
        wide_dots_gemm(c, a, b, 1)
    sole_end()
    return threads or one_ok
