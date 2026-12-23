"""Register tiles that walk pointers through A and B.

`RegisterTile`'s kernels address A as base + row * stride + p, which on a tile
of nine or more rows leaves the compiler recomputing row addresses (and
spilling them) every K step. The tile here keeps one moving pointer per three
rows of A and reaches the other two rows through the scaled index of the
load, so a 9 x 3 vector tile runs its 27 accumulators, 3 B vectors and one
broadcast in the 32 AVX-512 registers with no spills.

The rows and vectors of a tile are compile-time parameters. `walk_block` picks
the instance for a runtime row count, so callers can cut M into even blocks (12
rows as 6 + 6, where a 9-row tile would leave 9 + 3).
"""

from std.sys import simd_width_of
from std.sys.intrinsics import (
    PrefetchOptions,
    masked_load,
    masked_store,
    prefetch,
)


comptime WalkPtr[dtype: DType] = Pointer[Scalar[dtype], MutUntrackedOrigin]


@always_inline
def _lane_mask[W: Int](count: Int) -> SIMD[DType.bool, W]:
    """The first `count` of W lanes."""
    var lane = SIMD[DType.int32, W]()
    comptime for e in range(W):
        lane[e] = Int32(e)
    return lane.lt(SIMD[DType.int32, W](Int32(count)))


@no_inline
def _walk_tile[
    dtype: DType, R: Int, V: Int, MASK: Bool, ACC: Bool, PREFETCH: Bool
](
    c: WalkPtr[dtype], ldc: Int,
    a: WalkPtr[dtype], lda: Int,
    b: WalkPtr[dtype], ldb: Int,
    k: Int, tail: Int, ahead: Int,
):
    """C = A * B (C += A * B under ACC) on R rows and V vectors. Under MASK the
    last vector holds `tail` columns. PREFETCH fetches B `ahead` elements further
    along its rows."""
    comptime W = simd_width_of[dtype]()
    comptime GROUPS = (R + 2) // 3
    comptime Vec = SIMD[dtype, W]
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
    var left = k
    while left > 0:
        var bv = Array[Vec, V](uninitialized=True)
        comptime for v in range(V):
            comptime if MASK and v == V - 1:
                bv[v] = masked_load[W](bp + v * W, mask, Vec(0))
            else:
                bv[v] = (bp + v * W).unsafe_load[width=W]()
            comptime if PREFETCH:
                prefetch[
                    PrefetchOptions().for_read().high_locality().to_data_cache()
                ](bp + v * W + ahead)
        comptime for r in range(R):
            var x = Vec((ap[r // 3] + (r % 3) * lda)[unsafe_offset=0])
            comptime for v in range(V):
                acc[r * V + v] = x.fma(bv[v], acc[r * V + v])
        bp = bp + ldb
        comptime for g in range(GROUPS):
            ap[g] = ap[g] + 1
        left -= 1
    comptime for r in range(R):
        comptime for v in range(V):
            var at = c + (r * ldc + v * W)
            comptime if MASK and v == V - 1:
                masked_store[W](acc[r * V + v], at, mask)
            else:
                at.unsafe_store(acc[r * V + v])


@always_inline
def walk_block[
    dtype: DType, RMAX: Int, V: Int, ACC: Bool = False, PREFETCH: Bool = False
](
    c: WalkPtr[dtype], ldc: Int,
    a: WalkPtr[dtype], lda: Int,
    b: WalkPtr[dtype], ldb: Int,
    k: Int, rows: Int, tail: Int, ahead: Int = 0,
):
    """`rows` (1 to RMAX) rows on one tile of V vectors, `tail` columns of
    which (1 to the vector width) are live in the last."""
    comptime W = simd_width_of[dtype]()
    comptime for r in range(1, RMAX + 1):
        if rows == r:
            if tail == W:
                _walk_tile[dtype, r, V, False, ACC, PREFETCH](
                    c, ldc, a, lda, b, ldb, k, tail, ahead
                )
            else:
                _walk_tile[dtype, r, V, True, ACC, PREFETCH](
                    c, ldc, a, lda, b, ldb, k, tail, ahead
                )
