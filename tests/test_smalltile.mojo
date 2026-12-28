# Correctness of the even small-product sweep (matmul/smalltile.mojo) in f32
# and f64: the serial, row-split and column-split entry points called directly
# on every row-block height and ragged column tile, then random small shapes
# through the dispatch. Run from the repo root:
# mojo -I . tests/test_smalltile.mojo
from matmul.cpu_cache import physical_cores
from matmul import Matrix, matmul_dispatch
from matmul.gemv import gemv_cols_gemm
from matmul.smalltile import chunk_sweep_gemm, few_rows_gemm, row_bands_gemm, small_cols_gemm, small_gemm, small_rows_gemm
from std.math import abs
from std.time import sleep


def fill[dtype: DType](mut m: Matrix[dtype], seed: Int):
    var s = UInt64(seed * 2654435761 + 12345)
    for i in range(m.rows * m.cols):
        s = s * 6364136223846793005 + 1442695040888963407
        m.data[i] = Scalar[dtype](Float64(Int((s >> 33) % 2001) - 1000) * 0.001)


def check[dtype: DType](m: Int, n: Int, k: Int, dispatch_only: Bool = False) raises:
    """Every entry point against a naive f64 sum, C full of junk first."""
    var a = Matrix[dtype](m, k)
    var b = Matrix[dtype](k, n)
    fill(a, 1)
    fill(b, 2)
    var want = Matrix[DType.float64](m, n)
    for i in range(m):
        for p in range(k):
            var x = Float64(a[i, p])
            for j in range(n):
                want.data[i * n + j] += x * Float64(b[p, j])
    var tol = (1e-6 if dtype == DType.float32 else 1e-14) * Float64(k + 16)
    for way in range(3 if dispatch_only else 0, 7):
        var c = Matrix[dtype](m, n, fill=Scalar[dtype](1e30))
        if way == 0:
            small_gemm(c, a, b)
        elif way == 1:
            small_rows_gemm(c, a, b)
        elif way == 2:
            small_cols_gemm(c, a, b)
        elif way == 4:
            row_bands_gemm(c, a, b)
        elif way == 5:
            chunk_sweep_gemm(c, a, b)
        elif way == 6:
            few_rows_gemm(c, a, b)
        else:
            matmul_dispatch(c, a, b)
        for i in range(m * n):
            # Written so that a NaN fails too.
            if not (abs(Float64(c.data[i]) - want.data[i]) <= tol):
                print("  way", way, "M=", m, "N=", n, "K=", k, "at", i)
                raise Error("mismatch")


def run[dtype: DType]() raises:
    for m in range(1, 32):
        for n in range(1, 70, 3):
            check[dtype](m, n, 7)
            check[dtype](m, n, 26)
    var ks: List[Int] = [0, 1, 2, 5, 6, 8, 12, 16, 23, 24, 200, 520]
    for k in ks:
        check[dtype](19, 41, k)
        check[dtype](5, 100, k)
    # The range of `_chunk_sweep_ok`.
    for k in [201, 399, 700]:
        for n in [9, 14, 16, 31, 47, 64]:
            check[dtype](16, n, k)
            check[dtype](71, n, k)
    # The range of `deep_sweep_ok`, and just past it.
    for k in [512, 513, 999, 1003, 2011, 4001, 8003]:
        for n in [4, 5, 8, 9, 13, 16, 24, 30, 64, 130]:
            check[dtype](7 + (n + k) % 18, n, k, dispatch_only=True)
    var s = UInt64(7)
    for _ in range(300):
        s = s * 6364136223846793005 + 1442695040888963407
        var m = 1 + Int((s >> 33) % 90)
        var n = 1 + Int((s >> 40) % 150)
        var k = 1 + Int((s >> 47) % 120)
        check[dtype](m, n, k, dispatch_only=True)
    print("  ", dtype, "OK")


def warm_bands[dtype: DType](m: Int, n: Int, k: Int) raises:
    """A medium product called in a loop, so that the later calls find the
    helpers up and split the rows (`_row_bands_ok`) or, for one row, the columns
    (`gemv_cols_ok`): the same bits as the first call and as the split kernel.
    So do small products that stay on one core otherwise (`_tiny_split`).
    Only a built binary has a pool. On one core one row keeps to a kernel that
    adds in another order (matmul/fewsums.mojo); `check` covers its values."""
    if m == 1 and physical_cores() == 1:
        return
    var a = Matrix[dtype](m, k)
    var b = Matrix[dtype](k, n)
    fill(a, 3)
    fill(b, 4)
    var want = Matrix[dtype](m, n)
    if m == 1:
        gemv_cols_gemm(want, a, b)
    else:
        small_rows_gemm(want, a, b)
    sleep(0.003)
    for call in range(200 if m <= 7 else 8):
        var c = Matrix[dtype](m, n, fill=Scalar[dtype](1e30))
        matmul_dispatch(c, a, b)
        for i in range(m * n):
            if c.data[i] != want.data[i]:
                print("  call", call, "M=", m, "N=", n, "K=", k, "at", i)
                raise Error("warm call differs")


def main() raises:
    for k in [16, 23, 61, 160]:
        warm_bands[DType.float32](133, 71, k + 60 if k < 60 else k)
        warm_bands[DType.float32](57, 603, k)
        warm_bands[DType.float32](1027, 60, k)
        warm_bands[DType.float64](133, 71, k + 60 if k < 60 else k)
        warm_bands[DType.float64](35, 304, k + 40 if k < 40 else k)
        warm_bands[DType.float64](1027, 60, k)
    # One row, columns split. 34 and 1003 leave part of a vector, and a K that is
    # no multiple of 8 leaves single steps.
    var rows1: List[Tuple[Int, Int]] = [
        (34, 1021), (130, 500), (501, 203), (1003, 250), (4001, 60), (8000, 23)
    ]
    for nk in rows1:
        warm_bands[DType.float32](1, nk[0], nk[1])
        warm_bands[DType.float64](1, nk[0], nk[1])
        check[DType.float32](1, nk[0], nk[1], dispatch_only=True)
        check[DType.float64](1, nk[0], nk[1], dispatch_only=True)
    # Small products: a short K, N in one vector, half a tile of columns, a wide
    # C, 12-15 rows, and 2-7 rows whose columns are split (`_few_rows_split_try`).
    var small: List[Tuple[Int, Int, Int]] = [
        (71, 133, 4), (217, 105, 2), (25, 822, 3), (1500, 5, 5), (900, 8, 7),
        (2000, 3, 2), (400, 16, 5), (3, 1999, 30), (5, 2500, 11), (4, 2047, 3),
        (13, 150, 60), (15, 641, 6), (64, 40, 30), (90, 11, 7),
        (2, 401, 178), (3, 209, 256), (5, 170, 140), (7, 130, 113)
    ]
    for s in small:
        warm_bands[DType.float32](s[0], s[1], s[2])
        warm_bands[DType.float64](s[0], s[1], s[2])
        check[DType.float32](s[0], s[1], s[2], dispatch_only=True)
        check[DType.float64](s[0], s[1], s[2], dispatch_only=True)
    run[DType.float32]()
    run[DType.float64]()
    print("All small-tile checks passed.")
