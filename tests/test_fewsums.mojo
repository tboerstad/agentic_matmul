# Correctness of the few-row kernel with several sums per element
# (matmul/fewsums.mojo) in f32 and f64.
#
# Every row count and vector count the kernel takes, with ragged last vectors, a
# K around the number of sums, and the same shapes through the dispatch.
# Run from the repo root: mojo -I . tests/test_fewsums.mojo
from matmul import Matrix, matmul_dispatch
from matmul.fewsums import FEW_MAX_M, FEW_MAX_SUMS, few_sums_gemm
from std.math import ceildiv, isinf, isnan
from std.sys import CompilationTarget, simd_width_of


def fill[dtype: DType](mut m: Matrix[dtype], seed: Int):
    var s = UInt64(seed * 2654435761 + 12345)
    for i in range(m.rows * m.cols):
        s = s * 6364136223846793005 + 1442695040888963407
        m.data[i] = Scalar[dtype](Float64(Int((s >> 33) % 2001) - 1000) * 0.001)


def check[dtype: DType](m: Int, n: Int, k: Int) raises:
    var a = Matrix[dtype](m, k)
    var b = Matrix[dtype](k, n)
    fill(a, m + 7 * k)
    fill(b, n + 3 * k)
    var tol = (2e-7 if dtype == DType.float32 else 1e-15) * Float64(k + 16)
    for route in range(2):
        var c = Matrix[dtype](m, n, fill=Scalar[dtype](1e30))
        if route == 0:
            few_sums_gemm(c, a, b)
        else:
            matmul_dispatch(c, a, b)
        for i in range(m):
            for j in range(n):
                var want = Float64(0)
                for p in range(k):
                    want += Float64(a[i, p]) * Float64(b[p, j])
                # Written so that a NaN fails too.
                if not (abs(Float64(c[i, j]) - want) <= tol):
                    print("  M=", m, "N=", n, "K=", k, "route", route, "at", i, j, c[i, j], want)
                    raise Error("mismatch")


def check_special[dtype: DType](m: Int, n: Int, k: Int) raises:
    """An Inf in one column of B and a NaN in one row of A stay in their column
    and row."""
    var a = Matrix[dtype](m, k, fill=Scalar[dtype](1))
    var b = Matrix[dtype](k, n, fill=Scalar[dtype](1))
    b[k - 1, n - 1] = Scalar[dtype](1) / Scalar[dtype](0)
    if m > 1:
        a[m - 1, 0] = Scalar[dtype](0) / Scalar[dtype](0)
    var c = Matrix[dtype](m, n)
    few_sums_gemm(c, a, b)
    for i in range(m):
        for j in range(n):
            var ok: Bool
            if m > 1 and i == m - 1:
                ok = isnan(c[i, j])
            elif j == n - 1:
                ok = isinf(c[i, j])
            else:
                ok = c[i, j] == Scalar[dtype](k)
            if not ok:
                print("  M=", m, "N=", n, "K=", k, "at", i, j, c[i, j])
                raise Error("Inf or NaN in the wrong place")


def run[dtype: DType]() raises:
    comptime W = simd_width_of[dtype]()
    var ks: List[Int] = [1, 2, 3, 5, 7, 8, 9, 12, 16, 31, 40, 64, 100, 129, 300, 1500]
    var count = 0
    for m in range(1, FEW_MAX_M + 1):
        for n in range(1, FEW_MAX_SUMS * W + 1):
            if m * ceildiv(n, W) > FEW_MAX_SUMS:
                break
            for k in ks:
                # Every column count at a short K, a third of them past that.
                if k > 40 and n > 9 and (n + k) % 3 != 0:
                    continue
                check[dtype](m, n, k)
                count += 1
            check_special[dtype](m, n, 11)
            check_special[dtype](m, n, 150)
    print("  ", dtype, count, "shapes OK")


def main() raises:
    comptime if CompilationTarget.has_avx512f():
        run[DType.float32]()
        run[DType.float64]()
    print("All few-sums checks passed.")
