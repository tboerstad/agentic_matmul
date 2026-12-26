# Correctness of the one-row kernel (matmul/onerow.mojo) in f32 and f64.
#
# Bands of columns inside a wider B, with ragged last vectors, every K around the
# 12 rows of a pass, K = 0, elements beside the band that must stay as they were,
# and the same shapes through the dispatch.
# Run from the repo root: mojo -I . tests/test_onerow.mojo
from matmul import Matrix, matmul_dispatch
from matmul.gemv import gemv_cols_gemm
from matmul.onerow import one_row, one_row_gemm
from matmul.smalltile import _ptr
from std.math import isinf, isnan


comptime MARK = 1e30


def fill[dtype: DType](mut m: Matrix[dtype], seed: Int):
    var s = UInt64(seed * 2654435761 + 12345)
    for i in range(m.rows * m.cols):
        s = s * 6364136223846793005 + 1442695040888963407
        m.data[i] = Scalar[dtype](Float64(Int((s >> 33) % 2001) - 1000) * 0.001)


def check[dtype: DType](n: Int, k: Int, narrow: Bool) raises:
    comptime LEFT = 3
    comptime RIGHT = 5
    var ldb = n + LEFT + RIGHT
    # One row more than K, so K = 0 has matrices too.
    var a = Matrix[dtype](1, k + 1)
    var b = Matrix[dtype](k + 1, ldb)
    fill(a, n + 7 * k)
    fill(b, n + 3 * k)
    var c = Matrix[dtype](1, ldb, fill=Scalar[dtype](MARK))
    if narrow:
        one_row[dtype, True](_ptr(c) + LEFT, _ptr(a), _ptr(b) + LEFT, ldb, n, k)
    else:
        one_row[dtype](_ptr(c) + LEFT, _ptr(a), _ptr(b) + LEFT, ldb, n, k)
    var d = Matrix[dtype](1, ldb, fill=Scalar[dtype](MARK))
    matmul_dispatch(d, a, b)
    var tol = (2e-7 if dtype == DType.float32 else 1e-15) * Float64(k + 16)
    for j in range(ldb):
        var want = Float64(0)
        for p in range(k):
            want += Float64(a[0, p]) * Float64(b[p, j])
        var full = want + Float64(a[0, k]) * Float64(b[k, j])
        var inside = LEFT <= j < n + LEFT
        # Written so that a NaN fails too.
        if inside and not (abs(Float64(c[0, j]) - want) <= tol):
            print("  N=", n, "K=", k, "at", j, c[0, j], want)
            raise Error("mismatch")
        if not inside and c[0, j] != Scalar[dtype](MARK):
            print("  N=", n, "K=", k, "at", j, c[0, j])
            raise Error("wrote beside the band")
        if not (abs(Float64(d[0, j]) - full) <= tol):
            print("  dispatch N=", ldb, "K=", k + 1, "at", j, d[0, j], full)
            raise Error("mismatch")


def check_special[dtype: DType](n: Int, k: Int) raises:
    """An Inf and a NaN in B stay in their columns."""
    var a = Matrix[dtype](1, k, fill=Scalar[dtype](1))
    var b = Matrix[dtype](k, n, fill=Scalar[dtype](1))
    b[k - 1, n - 1] = Scalar[dtype](1) / Scalar[dtype](0)
    b[0, 1] = Scalar[dtype](0) / Scalar[dtype](0)
    var c = Matrix[dtype](1, n)
    matmul_dispatch(c, a, b)
    for j in range(n):
        var ok = c[0, j] == Scalar[dtype](k)
        if j == 1:
            ok = isnan(c[0, j])
        elif j == n - 1:
            ok = isinf(c[0, j])
        if not ok:
            print("  N=", n, "K=", k, "at", j, c[0, j])
            raise Error("Inf or NaN in the wrong place")


def check_split[dtype: DType](n: Int, k: Int) raises:
    """Split over the cores or not, C has the same bits."""
    var a = Matrix[dtype](1, k)
    var b = Matrix[dtype](k, n)
    fill(a, n + 7 * k)
    fill(b, n + 3 * k)
    var c = Matrix[dtype](1, n)
    var d = Matrix[dtype](1, n)
    gemv_cols_gemm(c, a, b)
    one_row_gemm[SPLIT=True](d, a, b)
    for j in range(n):
        if c[0, j] != d[0, j]:
            print("  N=", n, "K=", k, "at", j, c[0, j], d[0, j])
            raise Error("the split row has other bits")


def run[dtype: DType]() raises:
    var count = 0
    for k in range(0, 40):
        for n in range(1, 150):
            if k < 26 or (n + k) % 5 == 0:
                check[dtype](n, k, False)
                check[dtype](n, k, True)
                count += 1
    # Past the sizes that split over the cores, in short loops so that the
    # helpers are awake.
    var ns: List[Int] = [31, 57, 113, 200, 511, 1024, 3001, 9000]
    var ks: List[Int] = [8, 47, 129, 700, 2500]
    for n in ns:
        for k in ks:
            if n * k <= 2000000:
                for _ in range(3):
                    check[dtype](n, k, n < 400)
                check_special[dtype](n, k)
                check_split[dtype](n, k)
                count += 1
    print("  ", dtype, count, "shapes OK")


def main() raises:
    run[DType.float32]()
    run[DType.float64]()
    print("All one-row checks passed.")
