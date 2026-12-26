"""f32 and f64 products with K up to 14: B held in registers (AVX-512).

With so short a K the other kernels spend their time around the FMAs: they clear
or load the sums of a tile, walk K once or twice and store. Here a tile takes as
many columns as let its K rows of B stay in registers, and goes down all rows of
A. A row of C is then K FMAs per vector with A's elements broadcast from memory,
and a store.
"""

from matmul.fork_join import fork_join
from matmul.walktile import WalkPtr, _lane_mask
from std.math import ceildiv
from std.sys import simd_width_of, size_of
from std.sys.intrinsics import masked_load, masked_store


comptime SHORT_MAX_K = 14


@always_inline
def _tile_vecs(k: Int) -> Int:
    """Vectors of columns per tile: K of each and one sum stay under 32
    registers."""
    return min(8, 28 // k)


@no_inline
def _short_tile[
    dtype: DType, K: Int, V: Int, FULL: Bool
](
    c: WalkPtr[dtype], ldc: Int,
    a: WalkPtr[dtype], lda: Int,
    b: WalkPtr[dtype], ldb: Int,
    m: Int, tail: Int,
):
    """C = A * B on V vectors of columns, `tail` lanes in the last (all under
    FULL)."""
    comptime W = simd_width_of[dtype]()
    comptime Vec = SIMD[dtype, W]
    var mask = _lane_mask[W](tail)
    var y = Array[Vec, K * V](uninitialized=True)
    comptime for p in range(K):
        comptime for v in range(V):
            comptime if v == V - 1 and not FULL:
                y[p * V + v] = masked_load[W](b + (p * ldb + v * W), mask, Vec(0))
            else:
                y[p * V + v] = (b + (p * ldb + v * W)).unsafe_load[width=W]()
    var cp = c
    var ap = a
    for _ in range(m):
        comptime for v in range(V):
            var s = Vec(ap[0]) * y[v]
            comptime for p in range(1, K):
                s = Vec(ap[p]).fma(y[p * V + v], s)
            comptime if v == V - 1 and not FULL:
                masked_store(s, cp + v * W, mask)
            else:
                (cp + v * W).unsafe_store(s)
        cp = cp + ldc
        ap = ap + lda


@no_inline
def _short_sweep[
    dtype: DType, K: Int
](
    c: WalkPtr[dtype], ldc: Int,
    a: WalkPtr[dtype], lda: Int,
    b: WalkPtr[dtype], ldb: Int,
    m: Int, n: Int,
):
    comptime W = simd_width_of[dtype]()
    comptime VMAX = _tile_vecs(K)
    var vecs = ceildiv(n, W)
    var tiles = ceildiv(vecs, VMAX)
    var width = vecs // tiles
    var more = vecs - width * tiles
    var j = 0
    for t in range(tiles):
        var tv = width + (1 if t < more else 0)
        var cols = min(tv * W, n - j)
        comptime for v in range(1, VMAX + 1):
            if tv == v:
                if cols == v * W:
                    _short_tile[dtype, K, v, True](
                        c + j, ldc, a, lda, b + j, ldb, m, W
                    )
                else:
                    _short_tile[dtype, K, v, False](
                        c + j, ldc, a, lda, b + j, ldb, m, cols - (v - 1) * W
                    )
        j += cols


@always_inline
def short_k_sweep[
    dtype: DType
](
    c: WalkPtr[dtype], ldc: Int,
    a: WalkPtr[dtype], lda: Int,
    b: WalkPtr[dtype], ldb: Int,
    m: Int, n: Int, k: Int,
):
    """C = A * B for K up to `SHORT_MAX_K`. Adds along K in the order of
    walktile.mojo, so the bits are the same."""
    comptime for q in range(1, SHORT_MAX_K + 1):
        if k == q:
            _short_sweep[dtype, q](c, ldc, a, lda, b, ldb, m, n)


def short_k_bands[
    dtype: DType
](
    c: WalkPtr[dtype], ldc: Int,
    a: WalkPtr[dtype], lda: Int,
    b: WalkPtr[dtype], ldb: Int,
    m: Int, n: Int, k: Int, cores: Int,
):
    """`short_k_sweep` with one static band of rows per core. The caller starts
    before the helpers do, so its band is longer by the work it does in that
    time (about 0.6 us). Work is counted in vectors of C times K + 6. With the
    shorter head start of the other small splits (smalltile.mojo) the caller
    was done early and took a helper's band, whose rows of C then moved between
    cores in every call: f64 124x74x4 took 3.1 us that way, 1.2 us this way and
    1.8 us on one core (Granite Rapids, 4 cores)."""
    var row = ceildiv(n, simd_width_of[dtype]()) * (k + 6)
    # Each unit takes longer once C is past the L1.
    var head = 6000 if m * n * size_of[Scalar[dtype]]() <= (48 << 10) else 4000
    var nw = max(1, min(cores, m // 4))
    var extra = min(head // row, m // 2) if nw > 1 else 0

    def band(w: Int) {imm c, imm ldc, imm a, imm lda, imm b, imm ldb, imm m, imm n, imm k, imm nw, imm extra}:
        var i0 = 0 if w == 0 else extra + w * (m - extra) // nw
        var i1 = extra + (w + 1) * (m - extra) // nw
        short_k_sweep[dtype](c + i0 * ldc, ldc, a + i0 * lda, lda, b, ldb, i1 - i0, n, k)

    fork_join(band, nw)
