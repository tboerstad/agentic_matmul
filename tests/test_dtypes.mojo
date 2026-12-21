# Correctness check for the f32, bf16 and f16 dispatch routes.
#
# test_dispatch.mojo runs float64 only, and the small-box gates are
# byte-based, so the f32 routes differ from the f64 ones on the same shapes
# (half the bytes per element, double the NR granularity; see docs/DESIGN.md
# "Small-box f32 routing"). This file exercises the f32/bf16 band those gates
# actually produce: the no-pack keepers, the tail-heavy square-ish evictions,
# and the 2D-grid picks. It also carries the bf16 route coverage, since bf16
# rides the f32-shaped dispatch (it computes in f32; see compute_dtype in
# matmul/microkernel.mojo), and the f16 coverage, which rides it too (f16
# accumulates in f32 under the default Precision.ACCURATE). The f16 routes
# run again under Precision.FAST, where avx512fp16 targets accumulate in
# f16, and so do f32 shapes, which FAST sends through the bf16 AMX tiles on
# AMX parts. The reference is a float64 naive matmul over the same
# dtype-rounded inputs, with a relative tolerance scaled for the
# lower-precision storage (and, under FAST, the lower-precision compute).
#
# Run from the repo root: mojo -I . tests/test_dtypes.mojo
from matmul import Matrix, Precision, matmul_dispatch
from matmul.amx import amx_bf16_usable, amx_f16_shape_ok, amx_usable
from std.math import abs
from std.utils.numerics import isnan


def fill[dtype: DType](mut m: Matrix[dtype], seed: Int):
    for i in range(m.rows):
        for j in range(m.cols):
            m[i, j] = Scalar[dtype]((i * m.cols + j * 7 + 3) % seed) * 0.1 - 0.5


# f16 under Precision.ACCURATE accumulates in f32 on every route, so the
# only error left is the single f16 rounding of C (2^-11 relative) plus the
# f32 sum: max_rel lands near 0.0005 at any K.
comptime F16_ACCURATE_TOL = 0.001


def f16_amx_tol(k: Int) -> Float64:
    """FAST f16 tolerance for shapes that may or may not take the AMX tiles.
    The tile kernel accumulates in f32 (max_rel near 0.0005), but off AMX-FP16
    (no AMX-FP16 part, or a route the AMX gate leaves, such as thin N) the
    native AVX-512 FP16 kernels under FAST keep an f16 running sum that loses
    precision with K (0.013 at K=3071, 0.046 at 121x13x5003, 0.079 at K=8192),
    so the bound grows with K whatever the target."""
    return 0.02 + 1e-5 * Float64(k)


def f16_tol[precision: Precision](fast_tol: Float64) -> Float64:
    """`fast_tol` under FAST (f16 accumulation where native), the f32
    accumulation bound under ACCURATE."""
    comptime if precision == Precision.FAST:
        return fast_tol
    return F16_ACCURATE_TOL


def ragged_n[
    dtype: DType, precision: Precision = Precision.ACCURATE
](tol: Float64) raises:
    """Shapes whose N leaves a ragged remainder on the no-pack routes
    (serial, thin-N, small box), and N = 1..4 (the row-dot route, with
    row and K tails). A negative `tol` means the f16 K-scaled
    tolerance."""
    var ms = [3000, 100, 200, 64, 70, 67, 263, 300, 13, 1000, 1000, 37, 500]
    var ns = [30, 100, 200, 1, 17, 33, 135, 1, 1, 1, 2, 4, 3]
    var ks = [3000, 100, 200, 700, 700, 600, 200, 7, 4100, 33, 333, 5000, 129]
    for i in range(len(ms)):
        var t = tol if tol >= 0 else f16_tol[precision](f16_amx_tol(ks[i]))
        check[dtype, precision](ms[i], ns[i], ks[i], t)


def check[
    dtype: DType, precision: Precision = Precision.ACCURATE
](m: Int, n: Int, k: Int, tol: Float64) raises:
    var a = Matrix[dtype](m, k)
    var b = Matrix[dtype](k, n)
    var c = Matrix[dtype](m, n)
    fill(a, 17)
    fill(b, 13)
    matmul_dispatch[dtype, precision](c, a, b)

    # Naive f64 reference over the same (dtype-rounded) inputs.
    var max_rel = Float64(0)
    for i in range(m):
        for j in range(n):
            var dot = Float64(0)
            for p in range(k):
                dot += Float64(a[i, p]) * Float64(b[p, j])
            var e = abs(Float64(c[i, j]) - dot) / max(abs(dot), 1.0)
            # `e > max_rel` alone skips a NaN error, so a NaN output would
            # pass. Once max_rel is NaN no compare replaces it, so it sticks.
            if isnan(e) or e > max_rel:
                max_rel = e
    var ok = max_rel < tol
    print("  dtype", dtype, precision, "M=", m, "N=", n, "K=", k,
          "| max_rel=", max_rel, "|", "OK" if ok else "FAIL")
    if not ok:
        raise Error("mismatch")


def main() raises:
    print("=== correctness: f32/bf16 small-box routes vs f64 naive ===")
    # The rerouted band: tail-heavy no-pack evictions and 2D-grid picks,
    # plus the shapes that must keep their old route.
    var ms = [256, 288, 300, 320, 352, 512, 256, 300, 306]
    var ns = [256, 288, 300, 320, 352, 128, 128, 300, 300]
    var ks = [256, 288, 300, 320, 352, 512, 512, 999, 306]
    for s in range(len(ms)):
        check[DType.float32](ms[s], ns[s], ks[s], 1e-4)
    check[DType.float32](40, 1498, 16, 1e-4)   # 2^19-2^22 short-K band: even-block tile
    check[DType.float32](46, 543, 49, 1e-4)    # same, ragged
    check[DType.float32](81, 371, 139, 1e-4)   # same, odd rows
    check[DType.float32](18, 3013, 26, 1e-4)   # few rows wide N: column-tile order, 9+9 blocks
    check[DType.float32](13, 777, 33, 1e-4)    # same, 7+6 rows, ragged N
    check[DType.float32](24, 400, 40, 1e-4)    # 2^17-3*2^17 few rows: column split
    check[DType.float32](4, 257, 255, 1e-4)    # same, ragged
    check[DType.float32](133, 71, 30, 1e-4)    # under 2^21: static bands, caller's longer
    check[DType.float32](1000, 8, 33, 1e-4)    # same, thin N
    check[DType.float64](101, 41, 39, 1e-9)    # same, f64
    check[DType.float64](300, 30, 100, 1e-9)   # same, f64 head rows
    # Routes the square band above never reaches, picked for the
    # 16-register (AVX2) cascade: the small wide box on the 2D grid, and
    # the small-M wide-N and tall-K picks on their narrow TILE_N rungs
    # (wide-N's needs 3+ cores in f32).
    check[DType.float32](64, 1024, 512, 1e-4)     # wide-N small box, 2D grid
    check[DType.float32](7, 2048, 512, 1e-4)      # same, M tail on the 4x3 tile
    check[DType.float32](96, 1500, 1500, 1e-4)    # wide-N small M, narrow TILE_N
    check[DType.float32](96, 300, 2048, 1e-4)     # tall-K small M, narrow TILE_N
    # M = 6 on the 16-register cascade (the 6-row tile, no masked tail).
    check[DType.float32](6, 2048, 512, 1e-4)      # wide-N small box
    check[DType.float32](6, 4099, 1100, 1e-4)     # wide-N, N and K-panel tails
    check[DType.float32](6, 301, 2050, 1e-4)      # tall-K, N and K-panel tails
    # Ragged N on the no-pack register tile (masked B loads), including a
    # partial last vector and tails of 1, 2, 3 and 4 vectors.
    ragged_n[DType.float32](1e-4)
    check[DType.bfloat16](6, 2048, 512, 0.02)     # wide-N small box, widened
    # K-split (small M x N, B past half the L2): M/N tails, K not a
    # multiple of the 64-element slice step.
    check[DType.float32](37, 70, 5000, 1e-4)
    check[DType.float32](32, 64, 8192, 1e-4)
    check[DType.float32](257, 129, 1030, 1e-4)  # mid N, 2D grid, tails
    check[DType.bfloat16](6, 301, 2050, 0.02)     # tall-K, widened packed A
    # bf16 stores in bf16 and computes in f32 (docs/SOL.md idea 2): the packed
    # panels widen at pack time, the no-pack/GEMV paths widen on load, and C
    # rounds to bf16 once per tile store. The remaining error vs the f64
    # reference is that single 8-mantissa-bit C rounding (~2^-9 relative),
    # so the tolerance is 0.02 rather than f32's 1e-4. Cover every dispatch
    # route: tiny serial, decode GEMV, small batch, thin-N, small box,
    # narrow-N, square-ish (incl. the 2D grid), wide-N, and tall-K, with
    # M/N/K remainders and multi-k-panel accumulation.
    check[DType.bfloat16](33, 47, 51, 0.02)     # tiny serial (odd dims)
    check[DType.bfloat16](2425, 1170, 408, 0.02)  # AMX rows own C (M split, whole B per worker), C prefetch, ragged N and K
    check[DType.bfloat16](1281, 1153, 97, 0.02)   # same, 1-row M tail, 1-column N tail
    check[DType.bfloat16](257, 2049, 2087, 0.03)  # AMX, A rows off the cache lines, deep K (read in place), ragged M, N and K
    check[DType.bfloat16](1100, 1986, 282, 0.02)  # AMX per-block A copy (big group, A rows off the cache lines)
    check[DType.bfloat16](333, 1999, 281, 0.02)   # same, ragged M, N and K
    check[DType.bfloat16](12, 5233, 19, 0.02)     # few rows, shallow K under 2^22: column split ahead of serial AMX
    check[DType.bfloat16](23, 1001, 127, 0.02)    # same, ragged N and K
    check[DType.bfloat16](29, 1037, 61, 0.02)     # same, uneven row blocks (8, 7, 7, 7)
    # Deep K over a narrow N: the K split that reads B in place
    # (bf16_ksplit_gemm), K in pieces of 256 with a short last piece.
    check[DType.bfloat16](18, 85, 7562, 0.02)     # two 9x3 blocks, masked N tail
    check[DType.bfloat16](31, 61, 2101, 0.02)     # uneven row blocks (11, 10, 10), odd K
    check[DType.bfloat16](5, 317, 1031, 0.02)     # 5x4 tile, masked last vector
    check[DType.bfloat16](7, 16, 4700, 0.02)      # one whole vector
    check[DType.bfloat16](13, 128, 1500, 0.02)    # 13x2 tile, whole vectors
    check[DType.bfloat16](2, 64, 8000, 0.02)      # two rows
    check[DType.bfloat16](65, 4096, 2048, 0.03)   # thin M, A rows 4 KB apart
    check[DType.bfloat16](1, 2048, 512, 0.02)   # decode GEMV, n % nw chunks
    check[DType.bfloat16](1, 999, 777, 0.02)    # decode GEMV, odd n and k
    check[DType.bfloat16](300, 257, 3, 0.02)    # shallow K off AMX: no-pack
    check[DType.bfloat16](700, 777, 9, 0.02)    # K 8-15, M*N >= 2^19: AMX
    check[DType.bfloat16](8, 255, 640, 0.02)    # 8 rows narrow N: column split
    check[DType.bfloat16](300, 31, 1000, 0.02)  # AMX M tail <= 16 rows, split M
    check[DType.bfloat16](61, 700, 333, 0.02)   # AMX M tail > 16 rows, K tail
    check[DType.float32](1, 777, 1029, 1e-4)    # GEMV, line-aligned chunks, N tail
    check[DType.float64](1, 1100, 1100, 1e-9)   # GEMV, line-aligned chunks, f64
    check[DType.bfloat16](1, 300, 2000, 0.02)   # GEMV, 4 chunks of 80 cols, last short
    check[DType.float32](1, 50, 12000, 1e-4)    # GEMV, N under one line per worker
    check[DType.bfloat16](4, 2048, 512, 0.02)   # small batch (MR = M = 4)
    check[DType.bfloat16](128, 16, 512, 0.02)   # thin-N M-parallel no-pack
    check[DType.bfloat16](128, 50, 512, 0.02)   # thin-N with a masked N tail
    ragged_n[DType.bfloat16](0.02)
    # 3-8 rows, column-parallel no-pack (N not a whole number of vectors).
    check[DType.float32](5, 193, 777, 1e-4)
    check[DType.float32](7, 127, 640, 1e-4)
    check[DType.float32](3, 1000, 999, 1e-4)
    check[DType.float32](33, 16, 1500, 1e-4)   # 9-63 rows, M-parallel no-pack
    check[DType.float32](12, 50, 2001, 1e-4)   # 9-63 rows, ragged N, K tail
    check[DType.float32](640, 255, 8, 1e-4)    # shallow K, M-parallel no-pack
    check[DType.float32](301, 299, 17, 1e-4)   # shallow K, M/N tails
    check[DType.float32](24, 255, 512, 1e-4)   # small box with N > M
    check[DType.float32](13, 150, 513, 1e-4)   # small box N > M, tails
    check[DType.float32](33, 640, 2048, 1e-3)  # tall K, uneven N tiles: 2D grid
    check[DType.float32](191, 777, 3001, 1e-3) # tall K 2D grid, partial column
    check[DType.float64](64, 384, 1024, 1e-9)  # tall K 2D grid, f64
    check[DType.float32](255, 256, 1500, 1e-3) # tall K 2D grid from 192 rows
    check[DType.float64](281, 301, 1201, 1e-9) # tall K 2D grid, row and column tails
    check[DType.float32](2, 1024, 2048, 1e-3)  # 2 rows, big B: K split
    check[DType.float32](3, 1100, 1029, 1e-3)  # 3 rows K split, K tail
    check[DType.float64](4, 1024, 1100, 1e-9)  # 4 rows K split, f64
    check[DType.float32](3, 65536, 64, 1e-4)   # 3 rows, shallow K: no K split
    check[DType.float32](2, 3000, 192, 1e-4)   # 2 rows column split
    check[DType.float32](131, 17, 99, 1e-4)    # 16+8 lane thin N, row tail
    check[DType.float32](77, 24, 300, 1e-4)    # 16+8 lane thin N, full 24
    check[DType.float32](13, 23, 500, 1e-4)    # 16+8 lane, few rows, masked
    check[DType.float32](13, 255, 127, 1e-4)   # tiny 9-15 rows, column split
    check[DType.float64](11, 500, 80, 1e-9)    # tiny 9-15 rows, f64
    check[DType.float32](2, 1000, 256, 1e-4)   # tiny, threaded column split
    check[DType.float32](3, 700, 199, 1e-4)    # tiny column split, N tail
    check[DType.float32](20, 150, 170, 1e-4)   # tiny, threaded M split
    check[DType.float64](64, 16, 500, 1e-9)    # tiny M split, f64
    check[DType.float64](8, 500, 128, 1e-9)    # tiny column split, f64
    check[DType.float64](64, 192, 192, 1e-9)   # f64 small wide box: column split
    check[DType.float64](9, 383, 401, 1e-9)    # f64 small wide box, tails
    check[DType.float64](2, 3000, 192, 1e-9)   # f64 2 rows, big B, shallow K
    check[DType.float64](131, 12, 300, 1e-9)   # f64 8+4 lane thin N, row tail
    check[DType.float64](77, 9, 500, 1e-9)     # f64 8+4 lane, masked
    check[DType.float64](13, 11, 2000, 1e-9)   # f64 8+4 lane, few rows
    check[DType.float64](7, 1000, 513, 1e-9)    # f64 5-8 rows, B 4 MB: column split
    check[DType.float64](31, 300, 31, 1e-9)     # f64 tiny band, lower cutoff
    check[DType.float64](301, 64, 4097, 1e-9)   # thin N, big B: 2D grid
    check[DType.float32](769, 100, 3001, 1e-3)  # thin N, big B, column tail
    check[DType.float32](48, 300, 641, 1e-3)    # f32 small-M wide box: column split
    check[DType.float32](16, 1000, 503, 1e-3)   # f32 16 rows, N to 1024: column split
    check[DType.float32](9, 601, 1501, 1e-3)    # 5-32 rows, B 2-6 MB: column split
    check[DType.float32](17, 300, 4001, 1e-3)   # 5-32 rows, B 2-6 MB: K split
    check[DType.float64](5, 200, 3001, 1e-9)    # f64 few rows, B 4.8 MB: K split
    check[DType.float64](13, 601, 601, 1e-9)    # f64 9-16 rows, B 2.8 MB: column split
    check[DType.float64](23, 801, 199, 1e-9)    # f64 9-32 rows, wide N, B < 2 MB: column split
    check[DType.float32](3, 1024, 1001, 1e-3)   # 4 KB B stride, few rows: K split
    check[DType.float64](7, 512, 513, 1e-9)     # f64 4 KB B stride: K split
    check[DType.float32](12, 768, 1023, 1e-3)   # f32 N in 256 steps, B 3 MB: column split
    check[DType.float32](13, 1024, 1001, 1e-3)  # f32 B rows 4 KB apart, 9-16 rows: K split
    check[DType.float32](501, 199, 601, 1e-3)   # f32 m >= n, B < 512 KB: no-pack M split
    check[DType.float32](23, 2001, 41, 1e-3)    # f32 few rows, wide N, shallow K: column split
    check[DType.float32](301, 37, 641, 1e-3)    # f32 N 33-40: 2.5-vector tile, masked half
    check[DType.float32](70, 40, 300, 1e-3)     # f32 N = 40, short row band
    check[DType.float64](101, 19, 333, 1e-9)    # f64 N 17-20: 2.5-vector tile
    check[DType.float32](103, 45, 513, 1e-3)    # f32 N 41-48: 9x3 tile, masked tail
    check[DType.float32](403, 2001, 127, 1e-3)  # wide 2D grid, row blocked, all tails
    check[DType.float32](1501, 1400, 127, 1e-3) # square-ish, row-blocked grid route
    check[DType.float64](403, 2001, 127, 1e-9)  # f64 grid, row blocked
    check[DType.float32](1003, 1001, 97, 1e-3)  # f32 many rows, wide N, shallow K: all-B pack, M split
    check[DType.float32](73, 909, 3793, 1e-3)   # packed K split, 1-row M tail, ragged N
    check[DType.float32](9, 5454, 400, 1e-3)    # few rows, wide N: prefetching column split
    check[DType.float32](20, 2254, 1071, 1e-3)  # same, 7-row tiles (3 vectors)
    check[DType.float32](7, 2001, 400, 1e-3)    # same, one 7-row tile, N tail
    check[DType.float32](21, 3891, 1049, 2e-3)  # same, 3 row blocks, 3 K panels, ragged band
    check[DType.float32](63, 1001, 777, 2e-3)   # same at 64 rows
    check[DType.float32](2, 1231, 2459, 2e-3)   # same, 2 rows
    check[DType.float64](13, 3713, 1495, 1e-9)  # f64 prefetching column split
    check[DType.float64](14, 1001, 700, 1e-9)   # same, 7-row tiles, N tail
    check[DType.float64](5, 869, 1059, 1e-9)    # same, 5 rows, ragged band
    check[DType.float32](21, 3878, 163, 1e-3)   # few rows, shallow K, B past 2 MB: column split
    check[DType.float32](7, 8725, 113, 1e-3)    # same, up to 8 rows to 6 MB
    check[DType.float64](6, 322, 3760, 1e-9)    # f64 few rows past 6 MB: no-pack K split
    check[DType.float64](13, 201, 5109, 1e-9)   # same from 7 rows: packed K split, M tail
    check[DType.float64](11, 65, 15001, 1e-9)   # same at N 64-127
    check[DType.float32](35, 170, 6862, 2e-3)   # narrow N deep K, B past 4 MB: no-pack K split
    check[DType.float32](141, 133, 15845, 3e-3) # same past 6 MB: packed K split, ragged N
    check[DType.float32](61, 57, 40001, 4e-3)   # same, N 48-63: no-pack K split
    check[DType.float64](121, 66, 11071, 1e-9)  # f64 narrow N deep K: packed K split
    check[DType.float64](23, 150, 10001, 1e-9)  # f64 17-32 rows past 6 MB
    check[DType.float32](41, 1609, 1037, 1e-3)  # wide N, 40-192 rows: 2D grid, ragged N
    check[DType.float32](175, 1061, 1048, 1e-3) # same, 1-row M tail
    check[DType.float32](84, 416, 455, 1e-3)    # tall K, ragged last j-tile: 2D grid
    check[DType.float32](181, 401, 527, 1e-3)   # same, 1-row M tail
    check[DType.float64](1001, 69, 7333, 1e-9)  # f64 thin N deep K, B under 6 MB: no-pack K split
    check[DType.float32](1001, 69, 7333, 3e-3)  # thin N, deep K, B just under the L2: K split
    check[DType.float64](61, 333, 4099, 1e-9)   # f64 packed K split, uneven K slices
    check[DType.float32](9, 130, 1100, 1e-3)    # packed K split, one partial panel per tile
    check[DType.float32](223, 321, 4001, 1e-3)  # packed K split, 192-300 rows
    check[DType.float64](255, 333, 3001, 1e-9)  # f64 packed K split, 192-256 rows
    check[DType.float32](373, 83, 5131, 1e-3)   # K split, 257-512 rows, odd tails
    check[DType.float64](301, 101, 4999, 1e-9)  # f64 K split, 257-512 rows
    check[DType.float32](7, 385, 5017, 1e-3)    # K split, few rows, B past 6 MB
    check[DType.float64](2145, 40, 4656, 1e-9)  # f64 thin N, B past 1 MB: K-panelled no-pack
    check[DType.float64](603, 33, 9001, 1e-9)   # f64 thin N, K-panelled, ragged last panel
    check[DType.float64](177, 99, 976, 1e-9)    # f64 N 65-192, 100-255 rows: grid band
    check[DType.float64](1745, 70, 4184, 1e-9)  # f64 N 65-192, K just past 4096: grid
    check[DType.float32](131, 77, 501, 1e-3)    # thin N 65-127: 6x4 no-pack tile
    check[DType.float32](1031, 103, 333, 1e-3)  # thin N past 96, 1024+ rows: pack-B-only grid
    check[DType.float64](7, 519, 4099, 1e-9)    # f64 6-16 rows, deep K: packed K split
    check[DType.float32](433, 79, 7239, 1e-3)   # thin N, B past the L2: K split
    check[DType.float64](131, 101, 5003, 1e-9)  # f64 thin N, deep K: packed K split
    check[DType.float64](703, 701, 699, 1e-9)   # f64 square-ish, uneven columns: 2D grid
    check[DType.float32](431, 401, 397, 1e-3)   # f32 near-square, no-pack M split, all tails
    check[DType.float32](448, 448, 448, 1e-3)   # f32 near-square at the top of the B cut
    check[DType.float32](64, 65, 8000, 1e-3)    # f32 K split, one column past a vector: tail as dot products
    check[DType.float64](500, 33, 8000, 1e-9)   # f64 K split, one tail column
    check[DType.float32](40, 130, 6000, 1e-3)   # f32 K split, two tail columns
    check[DType.float32](256, 65, 6000, 1e-3)   # f32 K split, 192+ rows, misaligned B rows: aligned B copy
    check[DType.float32](256, 64, 20000, 2e-3)  # f32 K split, N one tile, slice past half the L2: K pieces
    check[DType.float32](800, 90, 200, 1e-4)    # f32 nopack, 160+ rows per worker, misaligned B rows: aligned B copy per worker
    check[DType.float32](40, 900, 1500, 1e-3)   # f32 prefetch_ncols, 3+ row blocks: first block keeps an aligned B copy
    check[DType.float32](18, 85, 7562, 1e-3)    # f32 K split, few rows: even 9-row blocks on a 3-vector tile (warm)
    check[DType.float32](16, 3012, 26, 1e-4)    # f32 ncols, 16 rows misaligned N: column sweep with C write prefetch
    check[DType.float32](515, 332, 2991, 1e-3)  # f32 300+ rows, N 193-520, K 2000-4000: 2D grid over packed B
    check[DType.float32](210, 128, 130, 1e-4)   # f32 tiny band warm, N in 64 steps: 6x4 no-pack tile
    check[DType.float32](125, 256, 126, 1e-4)   # same
    check[DType.float16](6, 701, 700, f16_amx_tol(700))
    check[DType.bfloat16](80, 31, 3001, 0.02)   # AMX: 3 row blocks split M, ragged panel masked pack
    check[DType.bfloat16](70, 47, 1000, 0.02)   # AMX: ragged second panel, odd K
    check[DType.bfloat16](256, 128, 512, 0.02)  # small box, no-pack keeper
    check[DType.bfloat16](300, 300, 300, 0.02)  # 2D-grid pick, M/N tails
    check[DType.bfloat16](320, 320, 320, 0.02)  # 2D grid, clean columns
    check[DType.bfloat16](64, 100, 300, 0.02)   # narrow-N NR=32 (n % NR)
    check[DType.bfloat16](512, 480, 512, 0.02)  # square-ish pack-B-only
    check[DType.bfloat16](513, 479, 600, 0.02)  # square-ish, M+N tails
    check[DType.bfloat16](96, 2048, 768, 0.02)  # wide-N packed prefill
    check[DType.bfloat16](257, 2048, 1100, 0.02)  # wide-N SHARED_A, k-panels
    check[DType.bfloat16](257, 512, 2048, 0.02)   # tall-K SHARED_A, M tail
    check[DType.bfloat16](512, 512, 2048, 0.02)   # square-ish (N <= M), deep K
    # AMX tile-kernel shapes (m >= 8, above the tiny cutoff): on an AMX
    # part these run tdpbf16ps; elsewhere they fall through to the AVX-512
    # routes above, so the same checks cover both machines.
    check[DType.bfloat16](64, 2064, 64, 0.02)   # AMX, 16-column N tail
    check[DType.bfloat16](32, 16, 1024, 0.02)   # AMX, single 16-column panel
    # Shallow K split by M (K <= 64, M >= N), with M/N/K tails.
    check[DType.bfloat16](1030, 1000, 40, 0.02)
    check[DType.bfloat16](2048, 512, 64, 0.02)
    # Small serial AMX below the 2^19 cutoff (M >= 32, K >= 16).
    check[DType.bfloat16](32, 32, 32, 0.02)    # AMX small, one block
    check[DType.bfloat16](33, 33, 33, 0.02)    # AMX small, M/N/K tails
    check[DType.bfloat16](100, 20, 30, 0.02)   # AMX small, K tail < 32
    check[DType.bfloat16](64, 64, 16, 0.02)    # AMX small, K = 16
    # Thin-M geometry (256-deep K blocks): M and K tails, N not a whole
    # number of j-tiles, several K blocks, an M = 33..128 page-aligned row.
    check[DType.bfloat16](13, 2050, 1100, 0.02)   # AMX thin M, M+N+K tails
    check[DType.bfloat16](40, 2048, 1030, 0.02)   # AMX thin M, 2 A blocks
    check[DType.bfloat16](100, 4096, 1024, 0.02)  # AMX thin M, aligned rows
    check[DType.bfloat16](96, 2048, 2048, 0.02)  # AMX, prefill-like
    check[DType.bfloat16](64, 2063, 64, 0.02)   # AMX, 15-column partial tail
    check[DType.bfloat16](32, 31, 1024, 0.02)   # AMX, 16 + 15 partial panels
    check[DType.bfloat16](64, 9, 4096, 0.02)    # AMX, single partial panel
    check[DType.bfloat16](512, 11007, 128, 0.02)  # AMX, oddN-like wide
    # Group boundaries of the j-tile grouping (matmul/amx.mojo
    # _amx_geometry, sizes for a 2 MB L2): K=2048 packs 6 tiles per 768 KB
    # group, so each worker's 86 tiles end in a short group with the
    # partial 15-column tail. K=3072 is the deepest single K block (4 tiles
    # per group); 520 columns give each worker 5 tiles, one full group and
    # a 1-tile group holding the 8-column tail.
    check[DType.bfloat16](64, 11007, 2048, 0.02)  # AMX, short last group + tail
    check[DType.bfloat16](64, 520, 3072, 0.02)    # AMX, deepest single K block
    check[DType.bfloat16](64, 520, 3071, 0.02)    # AMX, same with a K tail
    # One or two j-tiles past K 3072 from 1024 rows: one whole-K block.
    check[DType.bfloat16](1024, 33, 4097, 0.02)
    check[DType.bfloat16](1100, 64, 3201, 0.02)
    check[DType.bfloat16](1030, 100, 3501, 0.02)  # 4 j-tiles, ragged N and K
    # AMX column split with a 1-2 row last A block run in the B pack
    # (vdpbf16ps), with ragged N and K tails; B past 8 MB takes it cold too.
    check[DType.bfloat16](33, 2050, 2047, 0.02)
    check[DType.bfloat16](66, 1030, 4097, 0.02)
    check[DType.bfloat16](129, 701, 1501, 0.02)
    check[DType.bfloat16](65, 722, 1907, 0.02)
    check[DType.bfloat16](33, 1025, 1023, 0.02)   # 2 blocks, 1-row tail over the tall ring
    # Tall K (matmul/amx.mojo _amx_geometry): once fewer than 4 j-tiles fit
    # at the full K (K > 3072 on a 2 MB L2) the kernel splits K into
    # 2048-deep blocks and carries the f32 accumulators in a scratch.
    check[DType.bfloat16](32, 200, 4096, 0.02)    # AMX, 2 K blocks, 8-col tail
    check[DType.bfloat16](64, 200, 8192, 0.02)    # AMX, 4 K blocks, 8-col tail
    check[DType.bfloat16](96, 70, 4128, 0.02)     # AMX, short last K block
    check[DType.bfloat16](2080, 40, 4128, 0.02)   # AMX, two M blocks (65 A blocks); one whole-K block since 1-2 j-tiles from 1024 rows take it
    check[DType.bfloat16](900, 40, 4128, 0.02)    # AMX, the same under 1024 rows: K blocks
    # Padded edges: M and K that are not multiples of 32 load their partial
    # A block and partial K step from zero-padded copies.
    check[DType.bfloat16](17, 100, 333, 0.02)     # AMX, one partial A block, odd K
    check[DType.bfloat16](100, 100, 100, 0.02)    # AMX, serial, all three tails
    check[DType.bfloat16](31, 2048, 65, 0.02)     # AMX, upper tile only + K tail of 1
    check[DType.bfloat16](48, 70, 4127, 0.02)     # AMX, K blocks with odd K tail
    check[DType.bfloat16](2081, 40, 4129, 0.02)   # AMX, M blocks + 1-row tail block
    # M-split (matmul/amx.mojo _amx_split_m): C rows that are not whole cache
    # lines and a small B, so the workers take row blocks instead of columns.
    check[DType.bfloat16](320, 300, 320, 0.02)    # AMX, M split, N tail
    check[DType.bfloat16](260, 250, 600, 0.02)    # AMX, M split, all tails
    check[DType.bfloat16](1000, 1000, 100, 0.02)  # AMX, M split, 32 blocks
    check[DType.bfloat16](160, 1000, 100, 0.02)   # AMX, M split, 5 blocks on 2 workers
    # K below 32: the whole K is one padded step, and the K tail copy
    # (_amx_pad_k_tail) must stay inside A on its last ceil(32 / K) rows.
    # M both a multiple of 32 and with a partial last A block.
    check[DType.bfloat16](64, 8192, 1, 0.02)      # AMX, K=1, whole A blocks
    check[DType.bfloat16](65, 8192, 1, 0.02)      # AMX, K=1, 1-row tail block
    check[DType.bfloat16](64, 2048, 5, 0.02)      # AMX, K=5, whole A blocks
    check[DType.bfloat16](65, 2048, 5, 0.02)      # AMX, K=5, 1-row tail block
    check[DType.bfloat16](64, 4096, 8, 0.02)      # AMX, K=8, whole A blocks
    check[DType.bfloat16](100, 4096, 8, 0.02)     # AMX, K=8, 4-row tail block
    check[DType.bfloat16](64, 1024, 16, 0.02)     # AMX, K=16, whole A blocks
    check[DType.bfloat16](95, 1024, 16, 0.02)     # AMX, K=16, 31-row tail block

    f16_routes[Precision.ACCURATE]()
    f16_routes[Precision.FAST]()
    fast_f32()
    # Small threaded shapes (2 workers from 2^23 to below 2^25) with every tail.
    check[DType.float16](256, 256, 496, f16_amx_tol(496))   # AMX, 2 workers, top of the range
    check[DType.float16](256, 256, 512, f16_amx_tol(512))   # AMX, 2^25 exactly: first 4-worker product
    check[DType.float16](300, 300, 300, f16_amx_tol(300))   # AMX, 2 workers, all tails
    check[DType.float16](129, 130, 517, f16_amx_tol(517))   # AMX, 2 workers, odd tails
    check[DType.float16](701, 401, 1511, f16_amx_tol(1511)) # off AMX-FP16: f32 cascade on widened copies, ragged tails
    check[DType.float16](120, 900, 4001, f16_amx_tol(4001)) # same, N > M with K >= 4N
    check[DType.float16](437, 65, 4133, f16_amx_tol(4133)) # off AMX-FP16: K split widening A per row block, ragged N and K
    check[DType.float16](37, 320, 1030, f16_amx_tol(1030)) # same, 1-row tail block, widest N
    check[DType.float16](13, 301, 777, f16_amx_tol(777))   # off AMX-FP16: few-row column split widening A, ragged N, 5-row tail
    check[DType.float16](61, 250, 100, f16_amx_tol(100))   # same, 61 rows
    check[DType.float16](131, 97, 203, f16_amx_tol(203))   # off AMX-FP16: M split widening A and B per worker, 3-row tail
    check[DType.float16](200, 300, 50, f16_amx_tol(50))    # same, shallow K
    check[DType.float16](133, 71, 30, f16_amx_tol(30))     # tiny band, serial tile on widened A and B, ragged tails
    check[DType.float16](33, 39, 801, f16_amx_tol(801))    # thin N from 32 rows on a warm pool: zy tile
    check[DType.float16](229, 24, 167, f16_amx_tol(167))   # thin N: zy tile, A widened 32 K-steps at a time
    check[DType.float16](301, 37, 1001, f16_amx_tol(1001)) # same, 9-row two-and-a-half tile, ragged K pieces
    check[DType.float16](13, 777, 33, f16_amx_tol(33))     # tiny few rows: column split on widened A
    check[DType.float16](18, 3012, 26, f16_amx_tol(26))    # few rows wide N, warm: column tiles, B widened once per tile
    check[DType.float16](16, 2000, 64, f16_amx_tol(64))    # same, rows MR divides (blocks of MR - 1)
    check[DType.float16](25, 401, 41, f16_amx_tol(41))     # same, ragged
    check[DType.float16](37, 13, 100, f16_amx_tol(100))    # tiny, N <= 16: serial 12x1 on widened A, ragged rows
    check[DType.float16](3, 16, 4001, f16_amx_tol(4001))   # same, few rows deep K
    check[DType.float16](500, 16, 100, f16_amx_tol(100))   # N <= 16: widened 12x1 tile
    check[DType.float16](3001, 13, 30, f16_amx_tol(30))    # same, ragged N and rows
    check[DType.float16](377, 87, 72, f16_amx_tol(72))     # 6x4 WIDEN, N <= 2 column tiles: A widened 32 K-steps per tile
    check[DType.float16](1000, 12, 1000, f16_amx_tol(1000)) # 12x1 WIDEN, K pieces across 1000
    check[DType.float16](2000, 8, 200, f16_amx_tol(200))   # N <= 16 widened 12x1, half vector
    check[DType.float16](101, 41, 39, f16_amx_tol(39))     # static bands, per-block A widen
    check[DType.float16](200, 65, 6000, f16_amx_tol(6000)) # widen K split, N 64-66: fused block (A widened per 32 K steps, tail dots fused)
    check[DType.float16](18, 85, 7562, f16_amx_tol(7562))  # AMX-FP16: few-row tile K split, one slice per core (else the FMA K split)
    check[DType.float16](40, 300, 5000, f16_amx_tol(5000))  # same, 33-63 rows, ragged N
    check[DType.float16](31, 500, 1000, f16_amx_tol(1000))  # AMX-FP16: one-block workers on the L1 B ring, ragged N tile
    check[DType.float16](33, 722, 1907, f16_amx_tol(1907))  # AMX-FP16: 32-row block plus a 1-row block on the tall ring
    check[DType.float16](512, 256, 256, f16_amx_tol(256))  # AMX-FP16: exact two by two split (8 j-tiles, 16 row blocks)
    check[DType.float16](320, 320, 64, f16_amx_tol(64))    # AMX-FP16: two by two under the floor when the pool is warm
    check[DType.float16](202, 750, 2167, f16_amx_tol(2167))  # AMX-FP16: one pack group for all of a worker's j-tiles
    check[DType.float16](333, 300, 500, f16_amx_tol(500))  # AMX-FP16: deferred block end, ragged rows and N tile
    check[DType.float16](1000, 100, 300, f16_amx_tol(300)) # WIDEN B copy rows padded to whole vectors
    check[DType.float16](200, 50, 60, f16_amx_tol(60))     # same, head rows
    check[DType.float16](13, 37, 61, f16_amx_tol(61))      # same, under 32 rows: widened A, f16 B
    check[DType.float16](229, 24, 167, f16_amx_tol(167))   # thin N 17-24: zy tile on widened A and B, ragged row band
    check[DType.float16](301, 37, 300, f16_amx_tol(300))   # thin N 33-40: zy tile NZ=2, masked half vector
    check[DType.float16](5, 1001, 900, f16_amx_tol(900))   # off AMX-FP16: prefetching column split, f16 B in place, ragged N
    check[DType.float16](64, 65, 3000, f16_amx_tol(3000))  # widened K split, one tail column as dot products
    check[DType.float16](40, 130, 2048, f16_amx_tol(2048)) # widened K split, two tail columns
    check[DType.float16](9, 2001, 900, f16_amx_tol(900))   # same, B past the widening split's 3 MB, two K panels
    check[DType.float16](47, 1300, 900, f16_amx_tol(900))  # same, 8-row blocks with a 7-row tail
    check[DType.float16](301, 77, 401, f16_amx_tol(401))   # off AMX-FP16: thin-N M split widening A and B
    check[DType.float16](21, 99, 3001, f16_amx_tol(3001))  # off AMX-FP16: M split widening A only, f16 B, ragged N
    check[DType.float16](67, 333, 700, f16_amx_tol(700))   # same, 67 rows
    print("all passed")


def f16_routes[P: Precision]() raises:
    """Every f16 dispatch route under precision P."""

    @always_inline
    def T(fast_tol: Float64) -> Float64:
        return f16_tol[P](fast_tol)

    # float16 storage. Cover every dispatch route: tiny serial, decode GEMV,
    # small batch, thin-N, small box, narrow-N, square-ish (incl. 2D grid),
    # wide-N, and tall-K, with M/N/K remainders and multi-k-panel
    # accumulation. Under ACCURATE every route accumulates in f32 and lands
    # near max_rel 0.0005 (F16_ACCURATE_TOL). Under FAST, avx512fp16 targets
    # accumulate in f16, which rounds the running sum at every K-step and
    # reads up to 0.006 on these shapes, so the FAST tolerance (the T()
    # argument) is 0.01, K-scaled on the deep shapes.
    check[DType.float16, P](33, 47, 51, T(0.01))      # tiny serial (odd dims)
    check[DType.float16, P](1, 2048, 512, T(0.01))    # decode GEMV, n % nw chunks
    check[DType.float16, P](1, 999, 777, T(0.01))     # decode GEMV, odd n and k
    check[DType.float16, P](4, 2048, 512, T(0.01))    # small batch (MR = M = 4)
    check[DType.float16, P](128, 16, 512, T(0.01))    # thin-N M-parallel no-pack
    check[DType.float16, P](128, 50, 512, T(0.01))    # thin-N with a masked N tail
    ragged_n[DType.float16, P](-1.0)
    check[DType.float16, P](128, 128, 128, T(0.01))   # small box
    check[DType.float16, P](256, 128, 512, T(0.01))   # narrow-N / tall box
    check[DType.float16, P](300, 300, 300, T(f16_amx_tol(300)))   # square-ish, M/N tails
    check[DType.float16, P](320, 320, 320, T(0.01))   # square-ish, clean columns
    check[DType.float16, P](64, 100, 300, T(0.01))    # narrow-N (n % NR)
    check[DType.float16, P](512, 480, 512, T(0.01))   # square-ish
    check[DType.float16, P](513, 479, 600, T(0.01))   # square-ish, M+N tails
    check[DType.float16, P](96, 2048, 768, T(0.01))   # wide-N packed prefill
    check[DType.float16, P](257, 2048, 1100, T(0.01)) # wide-N heavy, k-panels + M tail
    check[DType.float16, P](257, 512, 2048, T(0.01))  # tall-K heavy, M tail + k-panels
    check[DType.float16, P](512, 512, 2048, T(0.01))  # square-ish (N <= M), deep K
    check[DType.float16, P](96, 512, 2048, T(0.01))   # tall-K small M (A packed per worker)
    check[DType.float16, P](97, 301, 2050, T(0.01))   # tall-K small M, narrow TILE_N + tails
    check[DType.float16, P](64, 1024, 512, T(0.01))   # wide-N small box, per-worker A
    check[DType.float16, P](200, 1024, 512, T(0.01))  # wide-N small box, shared A
    check[DType.float16, P](334, 385, 6691, T(f16_amx_tol(6691)))  # widened-copies band past K 4096: K groups over widened B pieces
    check[DType.float16, P](601, 599, 5003, T(f16_amx_tol(5003)))  # same, M/N/K tails
    check[DType.float16, P](69, 368, 1133, T(f16_amx_tol(1133)))  # 60-96 rows: column split, B panels widened once (warm)
    check[DType.float16, P](95, 353, 2047, T(f16_amx_tol(2047)))  # same, ragged band
    check[DType.float16, P](229, 24, 167, T(0.01))   # thin N: A widened per row block
    check[DType.float16, P](257, 37, 255, T(0.01))   # same, 33-40 columns, ragged band
    check[DType.float16, P](18, 85, 7563, T(f16_amx_tol(7563)))  # few rows, deep K: in-place K split (warm pool)
    check[DType.float16, P](2, 64, 8001, T(f16_amx_tol(8001)))   # two rows, same split
    check[DType.float16, P](13, 41, 6001, T(f16_amx_tol(6001)))  # same, ragged N
    check[DType.float16, P](133, 71, 30, T(0.01))    # tiny: widened A/B as one run, masked tail
    check[DType.float16, P](101, 41, 39, T(0.01))    # same, odd run lengths
    check[DType.float16, P](13, 37, 29, T(0.01))     # tiny few rows: widened A only
    check[DType.float16, P](3001, 300, 801, T(0.01))  # widened-copies band, B to 1 MB at 384 columns: no-pack tiles
    check[DType.float16, P](150, 601, 3001, T(f16_amx_tol(3001)))  # tall-K 110-191 rows: 2D grid on widened A
    check[DType.float16, P](56, 701, 1501, T(f16_amx_tol(1501)))  # tall-K under 192 rows: shared widened A, one K panel
    check[DType.float16, P](181, 899, 1201, T(f16_amx_tol(1201))) # same, M/N tails
    check[DType.float16, P](33, 722, 1907, T(f16_amx_tol(1907)))  # 25-40 rows: prefetching column split
    check[DType.float16, P](28, 701, 1001, T(f16_amx_tol(1001)))   # same, 7-row tiles, N tail
    check[DType.float16, P](2049, 701, 203, T(0.01))  # widened-copies band on the 2D grid, M/N/K tails
    check[DType.float16, P](334, 385, 3001, T(f16_amx_tol(3001)))  # same band past K 2048, small A
    check[DType.float16, P](16385, 257, 63, T(0.01))  # same band, small B: no-pack tiles on widened A and B
    check[DType.float16, P](333, 8181, 58, T(0.01))   # wide-N 2D grid on a widened A, M/N tails
    check[DType.float16, P](335, 2600, 401, T(0.01))  # same, row blocked, odd K
    check[DType.float16, P](93, 333, 4563, T(f16_amx_tol(4563)))  # 80-149 rows, K 4097-5000: K groups over packed B
    check[DType.float16, P](401, 2003, 6001, T(f16_amx_tol(6001)))  # 257-1024 rows tall K: shared widened A, K panels of 2048
    check[DType.float16, P](705, 1861, 993, T(0.01))  # wide N from 550 rows, K 901-999: 2D grid
    check[DType.float16, P](1171, 634, 671, T(0.01))  # same, A widened per row group, partial last group and panel
    check[DType.float16, P](401, 403, 1201, T(f16_amx_tol(1201)))  # under the copies' size floor, K 1000-2560: 2D grid
    check[DType.float16, P](203, 751, 2169, T(f16_amx_tol(2169)))  # same, past K 2048
    check[DType.float16, P](277, 2269, 2749, T(f16_amx_tol(2749)))  # same, K 2561-3300 from 600 columns
    check[DType.float16, P](859, 73, 1849, T(f16_amx_tol(1849)))  # narrow N, deep K: no-pack tiles on widened A and B
    check[DType.float16, P](1001, 13, 3001, T(f16_amx_tol(3001)))  # same, up to 16 columns: 12x1 tile
    check[DType.float16, P](263, 175, 1377, T(f16_amx_tol(1377)))  # same, 136-176 columns to K 1600
    check[DType.float16, P](1281, 107, 2971, T(f16_amx_tol(2971)))  # same, B 1-1.25 MB
    check[DType.float16, P](81, 3077, 1159, T(f16_amx_tol(1159)))  # 40-149 rows, wide N: one K panel on a shared widened A
    check[DType.float16, P](1327, 29, 661, T(0.01))  # 25-31 columns: widened 10x2 tile, M tail
    check[DType.float16, P](81, 61, 901, T(0.01))  # 33-128 columns on the thin-N fallback: widened 6x4
    check[DType.float16, P](1001, 201, 1003, T(f16_amx_tol(1003)))  # N 80-239 past K 300 from 600 rows: hi/lo on bf16 AMX
    check[DType.float16, P](573, 197, 701, T(f16_amx_tol(701)))  # same from 500 rows at N 160-239, K 680+
    check[DType.float16, P](146, 544, 1536, T(f16_amx_tol(1536)))  # 128+ rows, N 450+, K 1200-1600: hi/lo on bf16 AMX (warm)
    check[DType.float16, P](221, 371, 985, T(f16_amx_tol(985)))  # 150+ rows, N 300-599, K 600-1400: hi/lo on bf16 AMX (warm)
    check[DType.float16, P](55, 19, 7211, T(f16_amx_tol(7211)))  # 17-24 columns, deep K: widened zy tile
    check[DType.float16, P](2007, 19, 1106, T(f16_amx_tol(1106)))  # same past 600 rows
    check[DType.float16, P](101, 37, 3001, T(f16_amx_tol(3001)))  # 33-40 columns, deep K: widened zy 9x(2+half)
    check[DType.float16, P](135, 31, 1244, T(f16_amx_tol(1244)))  # 64-149 rows, 25-31 columns, deep K: widened 10x2
    check[DType.float16, P](121, 13, 5003, T(f16_amx_tol(5003)))  # 64-149 rows, N <= 16, deep K: widened 12x1
    check[DType.float16, P](727, 2127, 693, T(0.01))  # wide N from 550 rows, K 300-900: 2D grid
    check[DType.float16, P](6, 2048, 512, T(0.01))    # M = 6 wide-N small box
    check[DType.float16, P](6, 301, 2050, T(0.01))    # M = 6 tall-K, N and K tails
    # AMX-FP16 tile-kernel shapes (tdpfp16ps, same kernel and edge
    # handling as bf16 above, behind the stricter f16 gate in
    # matmul/amx.mojo amx_f16_shape_ok: M >= 64, K >= 128, N >= 128,
    # M*N*K >= 2^23). On a part without AMX-FP16 they run the
    # AVX-512 routes and still must pass. The gate checks keep the labels
    # honest; the print says which route this machine actually tested.
    print("f16 AMX tile path active on this machine:", amx_usable[DType.float16]())
    for s in [(64, 2064, 128), (64, 2063, 128), (64, 271, 1024), (96, 2048, 2048),
              (64, 11007, 2048), (64, 520, 3071), (64, 520, 8192), (2081, 300, 4129),
              (65, 1000, 333), (95, 2048, 129), (300, 300, 1100), (64, 2048, 2048),
              (256, 256, 512), (256, 256, 496), (300, 300, 300), (129, 130, 517)]:
        comptime if P == Precision.ACCURATE:
            break  # ACCURATE gives f16 bf16's (wider) AMX gate
        if not amx_f16_shape_ok(s[0], s[1], s[2]):
            raise Error("f16 AMX test shape is outside the gate")
    for s in [(63, 2048, 2048), (1024, 2048, 96), (64, 64, 4096), (64, 256, 256)]:
        comptime if P == Precision.ACCURATE:
            break
        if amx_f16_shape_ok(s[0], s[1], s[2]):
            raise Error("f16 outside-gate test shape is inside the gate")
    check[DType.float16, P](64, 2064, 128, T(f16_amx_tol(128)))   # AMX, 16-column N tail
    check[DType.float16, P](64, 2063, 128, T(f16_amx_tol(128)))   # AMX, 15-column partial tail
    check[DType.float16, P](64, 271, 1024, T(f16_amx_tol(1024)))   # AMX, 16 + 15 partial panels
    check[DType.float16, P](96, 2048, 2048, T(f16_amx_tol(2048)))  # AMX, prefill-like
    check[DType.float16, P](64, 11007, 2048, T(f16_amx_tol(2048))) # AMX, short last group + tail
    check[DType.float16, P](64, 520, 3071, T(f16_amx_tol(3071)))   # AMX, deepest single K block, K tail
    check[DType.float16, P](64, 520, 8192, T(f16_amx_tol(8192)))   # AMX, 4 K blocks, 8-col tail
    check[DType.float16, P](2081, 300, 4129, T(f16_amx_tol(4129))) # AMX, M blocks + 1-row tail block
    check[DType.float16, P](65, 1000, 333, T(f16_amx_tol(333)))   # AMX, 1-row A tail, odd K
    check[DType.float16, P](95, 2048, 129, T(f16_amx_tol(129)))   # AMX, 31-row A tail, K tail of 1
    check[DType.float16, P](300, 300, 1100, T(f16_amx_tol(1100)))  # AMX, N=300 deep-K branch, all tails
    check[DType.float16, P](64, 2048, 2048, T(f16_amx_tol(2048)))  # AMX, smallest M the gate takes
    # Just outside the f16 gate: these keep the AVX-512 FP16 routes.
    check[DType.float16, P](63, 2048, 2048, T(0.01))  # M below 64
    check[DType.float16, P](1024, 2048, 96, T(0.01))  # K below 128
    check[DType.float16, P](64, 64, 4096, T(0.07))    # N below 128 (native f16 sum, deep K)
    check[DType.float16, P](64, 256, 256, T(0.01))    # product below 2^23
    # Deep K off the tile unit: where f16 accumulation drifts most (FAST
    # 0.079 at K=8192), ACCURATE must hold the f32-accumulation bound.
    check[DType.float16, P](6, 701, 8192, T(0.02 + 1e-5 * 8192))
    check[DType.float16, P](33, 40, 8192, T(0.02 + 1e-5 * 8192))
    check[DType.float16, P](4, 2048, 4096, T(0.02 + 1e-5 * 4096))  # small batch, 16 K-panels
    comptime if P == Precision.ACCURATE:
        # bf16 too accumulates in f32 across the packed K-panels (staged C):
        # only C's single bf16 rounding (2^-9) is left.
        check[DType.bfloat16](6, 701, 8192, 0.005)
        check[DType.bfloat16](4, 2048, 4096, 0.005)
        check[DType.bfloat16](5, 300, 3001, 0.005)
        check[DType.bfloat16](18, 85, 7562, 0.005)  # few rows, deep K: widened K split, 5-column tail
        check[DType.bfloat16](2, 64, 8000, 0.005)   # two rows: widened K split
        check[DType.float16, P](40, 65, 50000, T(0.005))  # widened K split in K pieces, tail column
        check[DType.bfloat16](18, 85, 40000, 0.005)  # same for bf16


def fast_f32() raises:
    """F32 under Precision.FAST. On an AMX part the tile kernel's gate takes
    these shapes, rounds A and B to bf16 and accumulates in f32 (torch's
    "medium"): about 2^-9 relative per product, max_rel ~0.003 on this
    data, so the bound is bf16's 0.02. A copies into a padded block, so the
    M and K tails need no special edges; B's N tail packs masked. Off AMX
    FAST f32 is ACCURATE f32 and these pass at f32 accuracy."""
    print("f32 FAST on the bf16 tile path:", amx_bf16_usable())
    for s in [(64, 64, 64), (33, 33, 33), (100, 77, 45), (513, 515, 517),
              (1024, 1024, 1024), (300, 31, 1000), (64, 2063, 64),
              (2081, 40, 4129), (64, 11007, 2048), (13, 2050, 1100),
              (1000, 1000, 100), (700, 777, 9), (96, 2048, 2048)]:
        check[DType.float32, Precision.FAST](s[0], s[1], s[2], 0.02)
    # Shapes FAST leaves on the f32 routes (no AMX gate): f32 accuracy.
    check[DType.float32, Precision.FAST](4, 2048, 512, 1e-4)
    check[DType.float32, Precision.FAST](1, 999, 777, 1e-4)
    check[DType.float32, Precision.FAST](20, 20, 20, 1e-4)
