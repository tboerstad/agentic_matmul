# Correctness of the row-order sweep over C (matmul/colblock.mojo) in f32, f64.
#
# Calls `row_order_gemm` directly on shapes that cover every row-block height,
# ragged last vectors and tiles, a K deep enough for the narrowest block, and
# one or several row bands per column block, then shapes dispatch sends there.
# Run from the repo root: mojo -I . tests/test_colblock.mojo
from matmul import Matrix, matmul_dispatch
from matmul.colblock import row_order_gemm, row_order_ok
from std.math import abs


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
        if not row_order_ok[dtype](m, n, k):
            print("  (not routed to the row-order sweep on this host)")
        matmul_dispatch(c, a, b)
    else:
        row_order_gemm(c, a, b)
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


def run[dtype: DType]() raises:
    for m in range(1, 30):
        check[dtype](m, 53, 31)
    var ns: List[Int] = [1, 7, 8, 9, 16, 17, 24, 25, 47, 48, 49, 96, 479, 480, 481, 961, 1500]
    for n in ns:
        check[dtype](11, n, 40)
    var ks: List[Int] = [1, 2, 20, 97, 256, 1500]
    for k in ks:
        check[dtype](10, 1001, k)
    # Several bands of rows per column block, uneven ones too.
    var ms: List[Int] = [95, 96, 97, 200, 389]
    for m in ms:
        check[dtype](m, 501, 33, step=5)
        check[dtype](m, 2003, 33, step=11)
    # Several column blocks, the last one short.
    check[dtype](97, 3301, 97, step=13)
    # Through dispatch: a wide N and a tall C, routed here in f64 on up to 4
    # cores and in f32 on one.
    check[dtype, True](121, 9603, 75, step=97)
    check[dtype, True](2503, 2101, 41, step=97)
    # A tall C past the L2 and, in f64, a wide one: routed here on one core.
    check[dtype, True](903, 701, 30, step=7)
    check[dtype, True](461, 215, 201, step=3)
    check[dtype, True](83, 2909, 25, step=11)
    # A C past 90 MB, routed here on up to 4 cores.
    check[dtype, True](5003, 5003, 17, step=997)


def main() raises:
    run[DType.float32]()
    run[DType.float64]()
    print("All row-order checks passed.")
