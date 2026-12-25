"""Medium f32 and f64 products with a B inside the L2 (AVX-512).

Reading such a B in place takes one short strided run per K step from the L2,
which costs a tile a fifth of its speed, and a packing pass ahead of the tiles
costs about as much on a few dozen rows. Here the first row block of each
column tile reads B in place and stores what it loads, so the copy is written
under the arithmetic. The row blocks below run on that copy, which stays in the
L1: K is cut into chunks of at most `_KC` steps, 38 KB of a 3-vector tile.
"""

from matmul.cpu_cache import l2_cache_size
from matmul.matrix import Matrix
from matmul.walktile import WalkPtr, _lane_mask, walk_block
from matmul.workspace import Scratch
from std.math import ceildiv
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


@no_inline
def _copy_tile[
    dtype: DType, R: Int, V: Int, MASK: Bool, ACC: Bool
](
    c: WalkPtr[dtype], ldc: Int,
    a: WalkPtr[dtype], lda: Int,
    b: WalkPtr[dtype], ldb: Int,
    k: Int, tail: Int, copy: WalkPtr[dtype],
):
    """`_walk_tile` (walktile.mojo) that also writes the tile's K x V vectors
    of B to `copy`, the last vector zero padded under MASK."""
    comptime W = simd_width_of[dtype]()
    comptime GROUPS = (R + 2) // 3
    comptime Vec = SIMD[dtype, W]
    comptime HINT = PrefetchOptions().for_read().high_locality().to_data_cache()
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
            comptime if MASK and v == V - 1:
                bv[v] = masked_load[W](bp + v * W, mask, Vec(0))
            else:
                bv[v] = (bp + v * W).unsafe_load[width=W]()
            (to + v * W).unsafe_store(bv[v])
            prefetch[HINT](bp + (_AHEAD * ldb + v * W))
        prefetch[HINT](bp + (_AHEAD * ldb + V * W - 1))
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
    m: Int, k: Int, tail: Int, copy: WalkPtr[dtype],
):
    """One column tile of V vectors over all M rows and K steps."""
    comptime W = simd_width_of[dtype]()
    var blocks = ceildiv(m, _MR)
    var base = m // blocks
    var extra = m - base * blocks
    var i = 0
    for x in range(blocks):
        var rows = base + (1 if x < extra else 0)
        var ct = c + i * ldc
        var at = a + i * lda
        if x == 0:
            comptime for r in range(1, _MR + 1):
                if rows == r:
                    if tail == W:
                        _copy_tile[dtype, r, V, False, ACC](
                            ct, ldc, at, lda, b, ldb, k, tail, copy
                        )
                    else:
                        _copy_tile[dtype, r, V, True, ACC](
                            ct, ldc, at, lda, b, ldb, k, tail, copy
                        )
        else:
            walk_block[dtype, _MR, V, ACC](
                ct, ldc, at, lda, copy, V * W, k, rows, tail
            )
        i += rows


def pack_tile_ok[dtype: DType](m: Int, n: Int, k: Int) -> Bool:
    """Whether `pack_tile_gemm` beats the other f32 and f64 kernels on one core.
    Granite Rapids VM (2 MB of L2), separate processes in turns: a grid of 9 row
    counts by 7 N by 6 K per dtype, then 90 random shapes each, mean 1.05x,
    up to 1.2-1.3x (f64 34x207x260, 103x135x412, 32x1500x100 1.16x; f32
    49x95x301, 90x90x292).

    What lost and stays out: under 20 rows, where the copy serves too few row
    blocks (15x1000x400 0.84x in f64); a B past 0.7 of the L2, or half of it
    over 100 rows of f64 (130x732x204 0.93x); a K under 200 on most N under 400
    to 500 columns, where B is near the L1 (f64 36x60x90 0.96x); and f32 on whole
    vectors of columns with a short K (27x400x140 0.95x)."""
    comptime W = simd_width_of[dtype]()
    if m < 20 or m > 200 or n < 60 or k < 90:
        return False
    var b_bytes = n * k * size_of[Scalar[dtype]]()
    if 10 * b_bytes > 7 * l2_cache_size():
        return False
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


def pack_tile_gemm[
    dtype: DType
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype]):
    """C = A * B on the calling core."""
    comptime W = simd_width_of[dtype]()
    var cp = WalkPtr[dtype](unsafe_from_address=Int(c.data.unsafe_ptr()))
    var ap = WalkPtr[dtype](unsafe_from_address=Int(a.data.unsafe_ptr()))
    var bp = WalkPtr[dtype](unsafe_from_address=Int(b.data.unsafe_ptr()))
    var m = a.rows
    var n = c.cols
    var k = a.cols
    var kc = ceildiv(k, ceildiv(k, _KC))
    var scratch = Scratch(kc * _NV * 64)
    var copy = WalkPtr[dtype](unsafe_from_address=Int(scratch.ptr))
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
            comptime for v in range(1, _NV + 1):
                if tv == v:
                    if p0 == 0:
                        _column_tile[dtype, v, False](
                            cp + j, n, ap, k, bp + j, n, m, kw, tail, copy
                        )
                    else:
                        _column_tile[dtype, v, True](
                            cp + j, n, ap + p0, k, bp + (p0 * n + j), n, m, kw,
                            tail, copy,
                        )
            j += cols
    scratch.release()
