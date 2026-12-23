# Correctness of the even small-product sweep (matmul/smalltile.mojo) in f32
# and f64: the serial, row-split and column-split entry points called directly
# on every row-block height and ragged column tile, then random small shapes
# through the dispatch. Run from the repo root:
# mojo -I . tests/test_smalltile.mojo
from matmul import Matrix, matmul_dispatch
from matmul.smalltile import small_cols_gemm, small_gemm, small_rows_gemm
from std.math import abs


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
    for way in range(3 if dispatch_only else 0, 4):
        var c = Matrix[dtype](m, n, fill=Scalar[dtype](1e30))
        if way == 0:
            small_gemm(c, a, b)
        elif way == 1:
            small_rows_gemm(c, a, b)
        elif way == 2:
            small_cols_gemm(c, a, b)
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
    var s = UInt64(7)
    for _ in range(300):
        s = s * 6364136223846793005 + 1442695040888963407
        var m = 1 + Int((s >> 33) % 90)
        var n = 1 + Int((s >> 40) % 150)
        var k = 1 + Int((s >> 47) % 120)
        check[dtype](m, n, k, dispatch_only=True)
    print("  ", dtype, "OK")


def main() raises:
    run[DType.float32]()
    run[DType.float64]()
    print("All small-tile checks passed.")
