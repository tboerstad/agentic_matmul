# Correctness of the row-order B stream (matmul/rowstream.mojo) in f32 and f64.
#
# Calls `row_stream_gemm` directly on small shapes that cover every row-block
# height, ragged last vectors, a K shorter than one group of B rows and fewer
# groups than cores, then one shape per dtype that dispatch sends there.
# Run from the repo root: mojo -I . tests/test_rowstream.mojo
from matmul import Matrix, matmul_dispatch
from matmul.dotrows import dot_ksplit_ok, dot_rows_ok
from matmul.rowstream import (
    row_stream_gemm,
    row_stream_l2_gemm,
    row_stream_l2_ok,
    row_stream_ok,
    row_stream_small_gemm,
    row_stream_small_ok,
)
from std.math import abs
from std.sys import CompilationTarget


def fill[dtype: DType](mut m: Matrix[dtype], seed: Int):
    var s = UInt64(seed * 2654435761 + 12345)
    for i in range(m.rows * m.cols):
        s = s * 6364136223846793005 + 1442695040888963407
        m.data[i] = Scalar[dtype](Float64(Int((s >> 33) % 2001) - 1000) * 0.001)


def check[
    dtype: DType, DISPATCH: Bool = False
](m: Int, n: Int, k: Int, step: Int = 1) raises:
    """Every `step`-th column against a naive f64 sum, C full of junk first."""
    var a = Matrix[dtype](m, k)
    var b = Matrix[dtype](k, n)
    var c = Matrix[dtype](m, n, fill=Scalar[dtype](1e30))
    fill(a, 1)
    fill(b, 2)
    comptime if DISPATCH:
        if not row_stream_ok[dtype](m, n, k):
            print("  (not routed to the row stream on this host)")
        matmul_dispatch(c, a, b)
    else:
        row_stream_gemm(c, a, b)
    var tol = (1e-6 if dtype == DType.float32 else 1e-14) * Float64(k + 16)
    for i in range(m):
        for j in range(0, n, step):
            var dot = Float64(0)
            for p in range(k):
                dot += Float64(a[i, p]) * Float64(b[p, j])
            # Written so that a NaN fails too.
            if not (abs(Float64(c[i, j]) - dot) <= tol):
                print("  M=", m, "N=", n, "K=", k, "at", i, j, c[i, j], dot)
                raise Error("mismatch")
    print("  ", dtype, "M=", m, "N=", n, "K=", k, "OK")


def check_l2[dtype: DType](m: Int, n: Int, k: Int) raises:
    """The one-core walk for a B in the L2, called directly and through the
    dispatch, against a naive f64 sum."""
    var a = Matrix[dtype](m, k)
    var b = Matrix[dtype](k, n)
    fill(a, 1)
    fill(b, 2)
    var tol = (1e-6 if dtype == DType.float32 else 1e-14) * Float64(k + 16)
    for direct in range(2):
        var c = Matrix[dtype](m, n, fill=Scalar[dtype](1e30))
        if direct == 1:
            row_stream_l2_gemm(c, a, b)
        else:
            if not row_stream_l2_ok[dtype](m, n, k):
                print("  (not routed to the L2 row stream on this host)")
            matmul_dispatch(c, a, b)
        for i in range(m):
            for j in range(n):
                var dot = Float64(0)
                for p in range(k):
                    dot += Float64(a[i, p]) * Float64(b[p, j])
                # Written so that a NaN fails too.
                if not (abs(Float64(c[i, j]) - dot) <= tol):
                    print("  M=", m, "N=", n, "K=", k, "at", i, j, c[i, j], dot)
                    raise Error("mismatch")
    print("  ", dtype, "L2 M=", m, "N=", n, "K=", k, "OK")


def check_small[dtype: DType](m: Int, n: Int, k: Int) raises:
    """The K split for a B in the L2, called directly with and without
    threads and through the dispatch 20 times in a row (the first on a pool
    that may sleep). Every call must give the same bits."""
    var a = Matrix[dtype](m, k)
    var b = Matrix[dtype](k, n)
    fill(a, 1)
    fill(b, 2)
    if not row_stream_small_ok[dtype](m, n, k):
        print("  (not routed to the small K split on this host)")
    var want = List[Float64]()
    for i in range(m):
        for j in range(n):
            var dot = Float64(0)
            for p in range(k):
                dot += Float64(a[i, p]) * Float64(b[p, j])
            want.append(dot)
    var tol = (1e-6 if dtype == DType.float32 else 1e-14) * Float64(k + 16)
    var first = Matrix[dtype](m, n)
    row_stream_small_gemm(first, a, b, threads=False)
    var routed = row_stream_small_ok[dtype](m, n, k)
    # On AVX-512 the dispatch asks for the dot products of dotrows.mojo first.
    comptime if CompilationTarget.has_avx512f():
        if dot_rows_ok[dtype](m, n, k) or dot_ksplit_ok[dtype](m, n, k):
            routed = False
    for rep in range(21):
        var c = Matrix[dtype](m, n, fill=Scalar[dtype](1e30))
        if rep == 0:
            row_stream_small_gemm(c, a, b, threads=True)
        else:
            matmul_dispatch(c, a, b)
        for i in range(m * n):
            if (rep == 0 or routed) and c.data[i] != first.data[i]:
                print("  M=", m, "N=", n, "K=", k, "rep", rep, "at", i)
                raise Error("the bits depend on the threads")
            # Written so that a NaN fails too.
            if not (abs(Float64(c.data[i]) - want[i]) <= tol):
                print("  M=", m, "N=", n, "K=", k, "rep", rep, "at", i, c.data[i], want[i])
                raise Error("mismatch")
    print("  ", dtype, "small M=", m, "N=", n, "K=", k, "OK")


def run[dtype: DType]() raises:
    # A narrow N over a deep K, split over the cores: K off the 8-row units,
    # fewer multiply-adds than cores to feed, and a C past one core's sum.
    check_small[dtype](2, 5, 16001)
    check_small[dtype](3, 7, 4999)
    check_small[dtype](7, 21, 3003)
    check_small[dtype](4, 45, 1003)
    check_small[dtype](9, 33, 902)
    check_small[dtype](15, 3, 2187)
    check_small[dtype](18, 5, 3001)
    check_small[dtype](40, 3, 2500)
    check_small[dtype](64, 70, 1125)
    check_small[dtype](8, 13, 6665)
    check_small[dtype](5, 9, 7)
    # K of 2 to 16 N past two vectors of N.
    check_small[dtype](3, 85, 401)
    check_small[dtype](4, 50, 655)
    check_small[dtype](5, 81, 701)
    check_small[dtype](9, 45, 2001)
    check_small[dtype](13, 60, 625)
    check_small[dtype](15, 41, 602)
    check_small[dtype](20, 19, 1001)
    # B in the L2: narrow N, wide N, few rows over a deep K, and K around the
    # 48-row groups.
    check_l2[dtype](7, 21, 3000)
    check_l2[dtype](4, 39, 701)
    check_l2[dtype](4, 70, 371)
    check_l2[dtype](14, 5, 5001)
    check_l2[dtype](40, 1001, 41)
    check_l2[dtype](11, 250, 555)
    check_l2[dtype](18, 130, 1301)
    var kl: List[Int] = [1, 23, 24, 47, 48, 49, 71, 72, 73, 97]
    for k in kl:
        check_l2[dtype](13, 61, k)
    for m in range(1, 33):
        check[dtype](m, 53, 131)
    var ns: List[Int] = [1, 7, 8, 9, 16, 17, 24, 47, 48, 49, 96, 1000]
    for n in ns:
        check[dtype](11, n, 200)
    var ks: List[Int] = [1, 5, 23, 24, 25, 48, 49, 72, 95, 96, 97, 385]
    for k in ks:
        check[dtype](10, 61, k)
    # From 33 rows B goes 72 rows at a time.
    var kd: List[Int] = [1, 71, 72, 73, 107, 108, 109, 300, 611]
    for k in kd:
        check[dtype](33, 61, k)
    var md: List[Int] = [36, 47, 64, 100, 128]
    for m in md:
        check[dtype](m, 53, 131)
    check[dtype, True](40, 21, 50001)
    check[dtype, True](75, 1500, 401, step=13)
    # Past one C block of columns (512 KB / M rows).
    check[dtype](30, 9001, 50, step=7)
    check[dtype, True](10, 1201, 2003, step=13)
    # Rows shorter than the prefetch distance, where it wraps to the next group.
    check[dtype](18, 5, 1003)
    check[dtype, True](18, 85, 15001)
    # A wide N over a short K: routed here on one core.
    check[dtype, True](12, 5233, 19, step=7)


def main() raises:
    run[DType.float32]()
    run[DType.float64]()
    print("All row-stream checks passed.")
