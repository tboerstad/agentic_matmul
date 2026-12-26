"""One row of f32 or f64 on one core: C is a sum of rows of B, taken 12 at a
time (AVX-512).

The tiles hold a few vectors of C in registers and walk down B, a row further at
each step. With one row in A such a tile keeps the FMA units busy only when it
is 8 vectors wide, and every step lands on another page of a wide B. Here a pass
goes along 12 rows of B and holds one vector of C for 12 FMAs, so the loads run
along memory. C is read and written once per pass, which costs little next to 12
loads of B.
"""

from matmul.fewsums import _few_tile
from matmul.matrix import Matrix
from matmul.smalltile import _ptr
from matmul.walktile import WalkPtr, _lane_mask
from std.math import ceildiv
from std.memory import unsafe_memset_zero
from std.sys import CompilationTarget, simd_width_of
from std.sys.intrinsics import masked_load, masked_store


# Rows of B per pass: 12 and 16 read level, 8 up to 1.06x slower (Granite Rapids).
comptime ROW_STEP = 12
# Up to 28 vectors each of 4 cores has 7 at most.
comptime NARROW_VECS = 28


@no_inline
def _pass[
    dtype: DType, KU: Int, FIRST: Bool
](c: WalkPtr[dtype], a: WalkPtr[dtype], b: WalkPtr[dtype], ldb: Int, n: Int):
    """C += the next `KU` rows of B times their elements of A, over n columns.
    FIRST writes C without reading it."""
    comptime W = simd_width_of[dtype]()
    comptime Vec = SIMD[dtype, W]
    var x = Array[Vec, KU](uninitialized=True)
    comptime for q in range(KU):
        x[q] = Vec(a[q])
    var j = 0
    while j + 2 * W <= n:
        comptime for u in range(2):
            var at = j + u * W
            var s = Vec(0)
            comptime if not FIRST:
                s = (c + at).unsafe_load[width=W]()
            comptime for q in range(KU):
                s = x[q].fma((b + (q * ldb + at)).unsafe_load[width=W](), s)
            (c + at).unsafe_store(s)
        j += 2 * W
    while j < n:
        var mask = _lane_mask[W](min(W, n - j))
        var s = Vec(0)
        comptime if not FIRST:
            s = masked_load[W](c + j, mask, Vec(0))
        comptime for q in range(KU):
            s = x[q].fma(masked_load[W](b + (q * ldb + j), mask, Vec(0)), s)
        masked_store(s, c + j, mask)
        j += W


def one_row[
    dtype: DType, NARROW: Bool = False
](c: WalkPtr[dtype], a: WalkPtr[dtype], b: WalkPtr[dtype], ldb: Int, n: Int, k: Int):
    """n columns of C = A * B for one row of A, with the rows of B `ldb` apart.
    The odd rows of B go first, where C is not read. NARROW takes columns of up to
    7 vectors with 4 sums per element, for bands too narrow for the passes: each
    pass waits for the C of the one before it."""
    if k < 1:
        unsafe_memset_zero(c, n)
        return
    comptime if NARROW:
        comptime W = simd_width_of[dtype]()
        var vecs = ceildiv(n, W)
        var tiles = ceildiv(vecs, 7)
        var j = 0
        for t in range(tiles):
            var wide = vecs * (t + 1) // tiles - vecs * t // tiles
            var tail = min(W, n - j - (wide - 1) * W)
            comptime for v in range(1, 8):
                if wide == v:
                    _few_tile[dtype, 1, v, False, U=4](
                        c + j, n, a, k, b + j, ldb, k, tail
                    )
            j += wide * W
        return
    var p = (k - 1) % ROW_STEP + 1
    comptime for q in range(1, ROW_STEP + 1):
        if p == q:
            _pass[dtype, q, True](c, a, b, ldb, n)
    while p < k:
        _pass[dtype, ROW_STEP, False](c, a + p, b + p * ldb, ldb, n)
        p += ROW_STEP


@always_inline
def one_row_narrow[dtype: DType](n: Int) -> Bool:
    """Whether a row that several cores may split goes with NARROW. The width of
    the whole row decides, on one core too: the two add in another order, and C
    must not depend on how many cores were awake."""
    comptime if CompilationTarget.has_avx512f():
        return n <= NARROW_VECS * simd_width_of[dtype]()
    return False


def one_row_gemm[
    dtype: DType, SPLIT: Bool = False
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype]):
    """C = A * B for one row, on the calling thread. SPLIT is for shapes that go
    to several cores at other times."""
    var n = c.cols
    comptime if SPLIT:
        if one_row_narrow[dtype](n):
            one_row[dtype, True](_ptr(c), _ptr(a), _ptr(b), n, n, a.cols)
            return
    one_row[dtype](_ptr(c), _ptr(a), _ptr(b), n, n, a.cols)
