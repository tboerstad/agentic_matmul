"""f32 and f64 products of 1 to 4 rows by a few columns: K dealt out over
several sums per element of C (AVX-512).

An FMA takes 4 cycles and a core starts two per cycle, so it is full only with 8
independent sums under way. The other kernels hold one sum per vector of C. One
row of 3 columns is one vector, and each FMA then waits for the one before it:
an eighth of the peak. Here every vector of C has `U` sums that take turns along
K, and are added up at the end.
"""

from matmul.matrix import Matrix
from matmul.smalltile import _ptr
from matmul.walktile import WalkPtr, _lane_mask
from std.math import ceildiv
from std.sys import simd_width_of
from std.sys.intrinsics import masked_load, masked_store


comptime FEW_MAX_M = 4
# Vectors of C at most: with 8 sums or more the other kernels are full too.
comptime FEW_MAX_SUMS = 7


@always_inline
def few_sums_ok[dtype: DType](m: Int, n: Int, k: Int) -> Bool:
    """Whether `few_sums_gemm` can take the shape. It beats the serial kernels
    by 1.2-3x on Granite Rapids, but for a K of 1. `dot_rows_ok` has the shapes
    where dot products are faster still, so ask it first. Every small product
    asks this one too, hence the table: 7 // m vectors, a hex digit for each m."""
    if m > FEW_MAX_M or k < 2:
        return False
    return n <= ((0x12370 >> (4 * m)) & 15) * simd_width_of[dtype]()


@no_inline
def _few_tile[
    dtype: DType, R: Int, V: Int, FULL: Bool
](
    c: WalkPtr[dtype], ldc: Int,
    a: WalkPtr[dtype], lda: Int,
    b: WalkPtr[dtype], ldb: Int,
    k: Int, tail: Int,
):
    """C = A * B on R rows and V vectors of columns, `tail` lanes in the last,
    all of them under FULL. Masked loads cost up to 20% on a K under 16."""
    comptime W = simd_width_of[dtype]()
    comptime Vec = SIMD[dtype, W]
    comptime SUMS = R * V
    comptime U = ceildiv(8, SUMS)
    var mask = _lane_mask[W](tail)
    var acc = Array[Vec, SUMS * U](fill=Vec(0))
    var ap = a
    var bp = b
    for _ in range(k // U):
        comptime for u in range(U):
            comptime for v in range(V):
                var y: Vec
                comptime if v == V - 1 and not FULL:
                    y = masked_load[W](bp + (u * ldb + v * W), mask, Vec(0))
                else:
                    y = (bp + (u * ldb + v * W)).unsafe_load[width=W]()
                comptime for r in range(R):
                    comptime q = (r * V + v) * U + u
                    acc[q] = Vec(ap[r * lda + u]).fma(y, acc[q])
        ap = ap + U
        bp = bp + U * ldb
    var rest = k % U
    comptime for u in range(U - 1):
        if u < rest:
            comptime for v in range(V):
                var y: Vec
                comptime if v == V - 1 and not FULL:
                    y = masked_load[W](bp + (u * ldb + v * W), mask, Vec(0))
                else:
                    y = (bp + (u * ldb + v * W)).unsafe_load[width=W]()
                comptime for r in range(R):
                    comptime q = (r * V + v) * U + u
                    acc[q] = Vec(ap[r * lda + u]).fma(y, acc[q])
    comptime for r in range(R):
        comptime for v in range(V):
            comptime Q = (r * V + v) * U
            # In pairs: one after the other took 28 cycles for 8 sums, not 12.
            comptime for step in range(3):
                comptime S = 1 << step
                comptime for u in range(0, U - S, 2 * S):
                    acc[Q + u] = acc[Q + u] + acc[Q + u + S]
            var s = acc[Q]
            comptime if v == V - 1 and not FULL:
                masked_store(s, c + (r * ldc + v * W), mask)
            else:
                (c + (r * ldc + v * W)).unsafe_store(s)


@always_inline
def _dot[dtype: DType](a: WalkPtr[dtype], b: WalkPtr[dtype], k: Int) -> Scalar[dtype]:
    """The dot product of two vectors, eight sums of W lanes at a time."""
    comptime W = simd_width_of[dtype]()
    comptime Vec = SIMD[dtype, W]
    var acc = Array[Vec, 8](fill=Vec(0))
    var p = 0
    while p + 8 * W <= k:
        comptime for u in range(8):
            acc[u] = (a + (p + u * W)).unsafe_load[width=W]().fma(
                (b + (p + u * W)).unsafe_load[width=W](), acc[u]
            )
        p += 8 * W
    var u = 0
    while p < k:
        var mask = _lane_mask[W](min(k - p, W))
        acc[u] = masked_load[W](a + p, mask, Vec(0)).fma(
            masked_load[W](b + p, mask, Vec(0)), acc[u]
        )
        u += 1
        p += W
    comptime for i in range(4):
        acc[i] = acc[i] + acc[i + 4]
    return ((acc[0] + acc[1]) + (acc[2] + acc[3])).reduce_add()


@always_inline
def few_sums_gemm[
    dtype: DType
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype]):
    """C = A * B on the calling thread, for up to `FEW_MAX_M` rows and
    `FEW_MAX_SUMS` vectors of C. Inlined, since a second call around the tile's
    cost 2 ns, a quarter of the shortest products."""
    comptime W = simd_width_of[dtype]()
    if a.rows == 1 and c.cols == 1:
        c.data[0] = _dot[dtype](_ptr(a), _ptr(b), a.cols)
        return
    var m = a.rows
    var n = c.cols
    var vecs = ceildiv(n, W)
    comptime for r in range(1, FEW_MAX_M + 1):
        if m == r:
            comptime for v in range(1, FEW_MAX_SUMS // r + 1):
                if vecs == v:
                    if n == v * W:
                        _few_tile[dtype, r, v, True](
                            _ptr(c), n, _ptr(a), a.cols, _ptr(b), n, a.cols, W
                        )
                    else:
                        _few_tile[dtype, r, v, False](
                            _ptr(c), n, _ptr(a), a.cols, _ptr(b), n, a.cols,
                            n - (v - 1) * W,
                        )
