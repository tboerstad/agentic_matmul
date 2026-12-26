# Correctness of the short-K kernel with B in registers (matmul/shortk.mojo) in
# f32 and f64.
#
# Every K the kernel takes and every width of a column tile, with ragged last
# vectors, on one core, in bands of rows and through the dispatch. The bands
# must give the same bits as one core.
# Run from the repo root: mojo -I . tests/test_shortk.mojo
from matmul import Matrix, matmul_dispatch
from matmul.shortk import SHORT_MAX_K, short_k_bands, short_k_sweep
from matmul.smalltile import _ptr
from std.math import isinf, isnan
from std.sys import CompilationTarget


def fill[dtype: DType](mut m: Matrix[dtype], seed: Int):
    var s = UInt64(seed * 2654435761 + 12345)
    for i in range(m.rows * m.cols):
        s = s * 6364136223846793005 + 1442695040888963407
        m.data[i] = Scalar[dtype](Float64(Int((s >> 33) % 2001) - 1000) * 0.001)


# The kernel takes raw pointers, which don't keep a matrix alive; these do.
def sweep[dtype: DType](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype]):
    short_k_sweep[dtype](
        _ptr(c), c.cols, _ptr(a), a.cols, _ptr(b), b.cols, a.rows, b.cols, a.cols
    )


def split[dtype: DType](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype], cores: Int):
    short_k_bands[dtype](
        _ptr(c), c.cols, _ptr(a), a.cols, _ptr(b), b.cols, a.rows, b.cols, a.cols, cores
    )


def check[dtype: DType](m: Int, n: Int, k: Int) raises:
    var a = Matrix[dtype](m, k)
    var b = Matrix[dtype](k, n)
    fill(a, m + 7 * k)
    fill(b, n + 3 * k)
    var tol = (2e-7 if dtype == DType.float32 else 1e-15) * Float64(k + 16)
    var one = Matrix[dtype](m, n, fill=Scalar[dtype](1e30))
    sweep(one, a, b)
    for i in range(m):
        for j in range(n):
            var want = Float64(0)
            for p in range(k):
                want += Float64(a[i, p]) * Float64(b[p, j])
            # Written so that a NaN fails too.
            if not (abs(Float64(one[i, j]) - want) <= tol):
                print("  M=", m, "N=", n, "K=", k, "at", i, j, one[i, j], want)
                raise Error("mismatch")
    var bands = Matrix[dtype](m, n, fill=Scalar[dtype](1e30))
    # More cores than the machine may have: the bands only depend on the count.
    for cores in range(2, 8, 2):
        split(bands, a, b, cores)
        for i in range(m * n):
            if bands.data[i] != one.data[i]:
                print("  M=", m, "N=", n, "K=", k, "cores", cores, "at", i // n, i % n)
                raise Error("bands of rows differ from one core")
            bands.data[i] = Scalar[dtype](1e30)
    # Twice: a second call in a row may thread.
    for _ in range(2):
        var c = Matrix[dtype](m, n, fill=Scalar[dtype](1e30))
        matmul_dispatch(c, a, b)
        for i in range(m * n):
            if not (abs(Float64(c.data[i]) - Float64(one.data[i])) <= 2 * tol):
                print("  M=", m, "N=", n, "K=", k, "dispatch at", i // n, i % n)
                raise Error("dispatch differs")


def check_special[dtype: DType](m: Int, n: Int, k: Int) raises:
    """An Inf in one column of B and a NaN in one row of A stay in their column
    and row."""
    var a = Matrix[dtype](m, k, fill=Scalar[dtype](1))
    var b = Matrix[dtype](k, n, fill=Scalar[dtype](1))
    b[k - 1, n - 1] = Scalar[dtype](1) / Scalar[dtype](0)
    a[m - 1, 0] = Scalar[dtype](0) / Scalar[dtype](0)
    var c = Matrix[dtype](m, n)
    sweep(c, a, b)
    for i in range(m):
        for j in range(n):
            var ok: Bool
            if i == m - 1:
                ok = isnan(c[i, j])
            elif j == n - 1:
                ok = isinf(c[i, j])
            else:
                ok = c[i, j] == Scalar[dtype](k)
            if not ok:
                print("  M=", m, "N=", n, "K=", k, "at", i, j, c[i, j])
                raise Error("Inf or NaN in the wrong place")


def check_empty[dtype: DType](m: Int, n: Int) raises:
    """K = 0 clears C."""
    var a = Matrix[dtype](m, 0)
    var b = Matrix[dtype](0, n)
    var c = Matrix[dtype](m, n, fill=Scalar[dtype](7))
    matmul_dispatch(c, a, b)
    for i in range(m * n):
        if c.data[i] != 0:
            print("  M=", m, "N=", n, "K= 0 at", i // n, i % n, c.data[i])
            raise Error("K = 0 left C as it was")


def run[dtype: DType]() raises:
    var ms: List[Int] = [1, 2, 4, 5, 7, 16, 19, 33, 64]
    var count = 0
    for k in range(1, SHORT_MAX_K + 1):
        for n in range(1, 180):
            # Every column count up to 40, a third of them past that.
            if n > 40 and (n + k) % 3 != 0:
                continue
            check[dtype](ms[(n + k) % len(ms)], n, k)
            check[dtype](ms[(n * 5 + k + 4) % len(ms)], n, k)
            count += 2
        for n in range(1, 40, 7):
            check_special[dtype](6, n, k)
        # Around the limits for more cores, and C past the L1 and the L2.
        for r in range(4):
            check[dtype](300 + 97 * r + k, 3 + 5 * r, k)
            check[dtype](16 + 41 * r + k, 700 - 90 * r - k, k)
            count += 2
    for m in ms:
        for n in [1, 3, 40, 100, 200, 3000]:
            check_empty[dtype](m, n)
    check[dtype](1500, 211, 3)
    check[dtype](1201, 299, 13)
    # Bands of large products, and the limits of `_short_k_large_ok`.
    for k in [2, 5, 7, 8, 10, 14]:
        for n in [9, 16, 20, 35, 64, 129, 401]:
            check[dtype](7001, n, k)
            count += 1
        check[dtype](45, 12001, k)
        check[dtype](1187, 1100, k)
        count += 2
    print("  ", dtype, count + 2, "shapes OK")


def main() raises:
    comptime if CompilationTarget.has_avx512f():
        run[DType.float32]()
        run[DType.float64]()
    print("All short-K checks passed.")
