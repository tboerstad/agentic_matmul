"""f32 and f64 products with K up to 14: B held in registers (AVX-512).

With so short a K the other kernels spend their time around the FMAs: they clear
or load the sums of a tile, walk K once or twice and store. Here a tile takes as
many columns as let its K rows of B stay in registers, and goes down all rows of
A. A row of C is then K FMAs per vector with A's elements broadcast from memory,
and a store.
"""

from matmul.cpu_cache import physical_cores
from matmul.fork_join import fork_join
from matmul.walktile import WalkPtr, _lane_mask
from std.math import ceildiv
from std.sys import CompilationTarget, simd_width_of, size_of
from std.sys.intrinsics import masked_load, masked_store


comptime SHORT_MAX_K = 14


@always_inline
def short_k_ok[dtype: DType](m: Int, n: Int, k: Int) -> Bool:
    """Where this beats the other small kernels on one core in a loop. Loading B
    pays from 7 rows, and with more than two vectors of columns from 5 in f32
    and 6 in f64 (f64 5x43x2 0.86x). In f32 it does from 3 with K up to 7
    (1.1-1.2x; f64 was level).

    On several cores up to K 11 without AMX-FP16, past 16 rows and one vector of columns. At K 12 to 14 the tiles have two vectors of sums,
    which fill a core only as long as it looks many rows ahead. The pool's helper
    on the same core probably takes half of that room: f32 0.76-0.97x on 4 cores of an
    Emerald Rapids VM (10 shapes, 54x53x14 0.76x), 1.05x ahead on one core. On a Granite Rapids VM it leads on
    4 cores too (f64 1.05x, f32 1.03x, 37x35x14 1.17x in both), so builds for it
    keep it."""
    comptime F32 = dtype == DType.float32
    if k < 1 or k > SHORT_MAX_K:
        return False
    comptime if not CompilationTarget._has_feature["amx-fp16"]():
        if k > 11 and m > 16 and n > simd_width_of[dtype]() and physical_cores() > 1:
            return False
    return m >= 7 or (
        n > 2 * simd_width_of[dtype]()
        and (m >= (5 if F32 else 6) or (F32 and m >= 3 and k <= 7))
    )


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
    # Several tiles go down a few rows at a time: a row of a wide C is a page of
    # its own, and a longer walk down C runs out of the TLB. Past the L1 the
    # prefetchers also follow shorter steps better (f64 20x300x6 1.13x).
    var chunk = 32 if m * n * size_of[Scalar[dtype]]() <= (40 << 10) else 12
    var i = 0
    while i < m:
        var r = m - i if tiles == 1 else (chunk if m - i >= chunk + 6 else m - i)
        var j = 0
        for t in range(tiles):
            var tv = width + (1 if t < more else 0)
            var cols = min(tv * W, n - j)
            comptime for v in range(1, VMAX + 1):
                if tv == v:
                    if cols == v * W:
                        _short_tile[dtype, K, v, True](
                            c + (i * ldc + j), ldc, a + i * lda, lda, b + j, ldb, r, W
                        )
                    else:
                        _short_tile[dtype, K, v, False](
                            c + (i * ldc + j), ldc, a + i * lda, lda, b + j, ldb, r,
                            cols - (v - 1) * W
                        )
            j += cols
        i += r


@always_inline
def short_k_sweep[
    dtype: DType
](
    c: WalkPtr[dtype], ldc: Int,
    a: WalkPtr[dtype], lda: Int,
    b: WalkPtr[dtype], ldb: Int,
    m: Int, n: Int, k: Int,
):
    """C = A * B for K from 1 to `SHORT_MAX_K`. Adds along K in the order of
    walktile.mojo, so the bits are the same."""
    comptime for q in range(1, SHORT_MAX_K + 1):
        if k == q:
            _short_sweep[dtype, q](c, ldc, a, lda, b, ldb, m, n)


@always_inline
def caller_units[dtype: DType](m: Int, n: Int) -> Int:
    """Work (vectors of C times K + 6) that the caller does before the helpers
    start. A unit takes longer once a core's part of C leaves the L1, so fewer
    of them fit in that time: 4000 with a C of 75 KB and 1800 with 160 KB. A head
    start that is too short costs far more than one that is too long."""
    var kb = m * n * size_of[Scalar[dtype]]() >> 10
    return 5000 if kb <= 48 else max(1800, min(4000, 4000 - (kb - 96) * 34))


def short_k_bands[
    dtype: DType
](
    c: WalkPtr[dtype], ldc: Int,
    a: WalkPtr[dtype], lda: Int,
    b: WalkPtr[dtype], ldb: Int,
    m: Int, n: Int, k: Int, workers: Int,
):
    """`short_k_sweep` with one static band of rows per worker. The caller starts
    before the helpers do, so its band is longer by the work it does in that
    time (about 0.6 us). Work is counted in vectors of C times K + 6. With the
    shorter head start of the other small splits (smalltile.mojo) the caller
    was done early and took a helper's band, whose rows of C then moved between
    cores in every call: f64 124x74x4 took 3.1 us that way, 1.2 us this way and
    1.8 us on one core (Granite Rapids, 4 cores)."""
    var row = ceildiv(n, simd_width_of[dtype]()) * (k + 6)
    var head = caller_units[dtype](m, n)
    var nw = max(1, min(workers, m // 4))
    var extra = min(head // row, m // 2) if nw > 1 else 0

    def band(w: Int) {imm c, imm ldc, imm a, imm lda, imm b, imm ldb, imm m, imm n, imm k, imm nw, imm extra}:
        var i0 = 0 if w == 0 else extra + w * (m - extra) // nw
        var i1 = extra + (w + 1) * (m - extra) // nw
        short_k_sweep[dtype](c + i0 * ldc, ldc, a + i0 * lda, lda, b, ldb, i1 - i0, n, k)

    fork_join(band, nw)
