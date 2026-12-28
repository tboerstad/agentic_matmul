"""matmul/dotrows.mojo: every column count it takes against a naive
product, the same bits from any number of workers. Run from the repo root:
mojo -I . tests/test_dotrows.mojo"""

from matmul import Matrix, matmul_dispatch
from matmul.dotrows import KSPLIT_MAX_C, dot_ksplit_gemm, dot_ksplit_ok, dot_max_n, dot_rows_gemm, dot_rows_ok
from std.sys import simd_width_of
from std.time import sleep


def fill[dtype: DType](mut m: Matrix[dtype], seed: Int):
    var s = UInt64(seed)
    for i in range(m.rows * m.cols):
        s = s * 6364136223846793005 + 1442695040888963407
        m.data[i] = Scalar[dtype](Float64(Int((s >> 40) % 2001)) / 1000.0 - 1.0)


def check[dtype: DType](m: Int, n: Int, k: Int) raises -> Int:
    """Returns 1 when the dispatch sends this shape to the kernel."""
    var a = Matrix[dtype](m, k)
    var b = Matrix[dtype](k, n)
    fill(a, m + 1)
    fill(b, n + k)
    var one = Matrix[dtype](m, n, fill=Scalar[dtype](1e30))
    var four = Matrix[dtype](m, n, fill=Scalar[dtype](-1e30))
    var routed = Matrix[dtype](m, n, fill=Scalar[dtype](1e30))
    dot_rows_gemm(one, a, b, 1)
    dot_rows_gemm(four, a, b, 4)
    matmul_dispatch(routed, a, b)
    var ours = dot_rows_ok[dtype](m, n, k)
    var tol = Float64(k + 4) * (1e-15 if dtype == DType.float64 else 5e-7)
    for i in range(m):
        for j in range(n):
            var want = Float64(0)
            for p in range(k):
                want += Float64(a.data[i * k + p]) * Float64(b.data[p * n + j])
            var at = i * n + j
            if abs(Float64(one.data[at]) - want) > tol or abs(
                Float64(routed.data[at]) - want
            ) > tol:
                print("  M=", m, "N=", n, "K=", k, "at", i, j, one.data[at], want)
                raise Error("wrong value")
            if one.data[at] != four.data[at]:
                print("  M=", m, "N=", n, "K=", k, "at", i, j)
                raise Error("workers change the result")
    return 1 if ours else 0


def check_ksplit[dtype: DType](m: Int, n: Int, k: Int, pieces: Int) raises -> Int:
    """K in pieces, with and without helpers, against the kernel without."""
    var a = Matrix[dtype](m, k)
    var b = Matrix[dtype](k, n)
    fill(a, m + 1)
    fill(b, n + k)
    var want = Matrix[dtype](m, n)
    var alone = Matrix[dtype](m, n, fill=Scalar[dtype](1e30))
    var helped = Matrix[dtype](m, n, fill=Scalar[dtype](-1e30))
    var routed = Matrix[dtype](m, n, fill=Scalar[dtype](1e30))
    dot_rows_gemm(want, a, b, 1)
    dot_ksplit_gemm(alone, a, b, pieces, False)
    dot_ksplit_gemm(helped, a, b, pieces, True)
    matmul_dispatch(routed, a, b)
    var tol = Float64(k + 4) * (1e-15 if dtype == DType.float64 else 5e-7)
    for i in range(m * n):
        var x = Float64(want.data[i])
        if abs(Float64(alone.data[i]) - x) > tol or abs(Float64(routed.data[i]) - x) > tol:
            print("  M=", m, "N=", n, "K=", k, "pieces", pieces, "at", i, alone.data[i], x)
            raise Error("wrong value")
        if alone.data[i] != helped.data[i]:
            print("  M=", m, "N=", n, "K=", k, "pieces", pieces, "at", i)
            raise Error("helpers change the result")
    return 1 if dot_ksplit_ok[dtype](m, n, k) else 0


def special[dtype: DType]() raises:
    """Inf and NaN stay in their own row and column, also in the masked end."""
    var inf = Scalar[dtype](1) / Scalar[dtype](0)
    for n in range(1, dot_max_n[dtype]() + 1):
        var a = Matrix[dtype](9, 85, fill=Scalar[dtype](1))
        var b = Matrix[dtype](85, n, fill=Scalar[dtype](1))
        a.data[4 * 85 + 84] = inf
        b.data[83 * n + n - 1] = inf - inf
        var c = Matrix[dtype](9, n)
        dot_rows_gemm(c, a, b, 2)
        for i in range(9):
            for j in range(n):
                var v = c.data[i * n + j]
                var good = v == 85
                if j == n - 1:
                    good = v != v
                elif i == 4:
                    good = v == inf
                if not good:
                    print("  N=", n, "at", i, j, v)
                    raise Error("Inf or NaN went astray")


def same_bits[dtype: DType](m: Int, n: Int, k: Int) raises:
    var a = Matrix[dtype](m, k)
    var b = Matrix[dtype](k, n)
    fill(a, m + 1)
    fill(b, n + k)
    var first = Matrix[dtype](m, n)
    var c = Matrix[dtype](m, n)
    sleep(0.002)
    matmul_dispatch(first, a, b)
    for _ in range(400):
        matmul_dispatch(c, a, b)
    for i in range(m * n):
        if c.data[i] != first.data[i]:
            print("  M=", m, "N=", n, "K=", k, "at", i)
            raise Error("a loop of calls changes the result")


def run[dtype: DType]() raises:
    var taken = 0
    # Every K up to three double steps, and every tile height with a rest.
    for n in range(1, dot_max_n[dtype]() + 1):
        for k in range(1, 100):
            taken += check[dtype](13 + k % 7, n, k)
            # A shorter K gains with more rows (`_tall_ok`).
            if k >= 14 and k % 3 == n % 3:
                taken += check[dtype](29 + 5 * (k % 11), n, k)
                taken += check[dtype](200 + k, n, k)
        for m in range(1, 27):
            taken += check[dtype](m, n, 85)
        # Several K blocks (one block is 6144 steps of f32 at N = 1).
        for k in [767, 768, 769, 3100, 6145, 13001]:
            taken += check[dtype](17, n, k)
        taken += check[dtype](1003, n, 90)
        taken += check[dtype](300, n, 1100)
        # A past 2.5 MB: longer K blocks.
        taken += check[dtype](71, n, 13001)
    # One column in the sizes whose rows several cores share, with K a whole
    # number of steps too, and the same bits with the helpers up and asleep.
    for k in [40, 120, 128, 1001, 1600, 3200]:
        for work in [51000, 70000, 125000, 250000]:
            taken += check[dtype](work // k, 1, k)
    same_bits[dtype](61, 1, 1024)
    same_bits[dtype](400, 1, 300)
    same_bits[dtype](3000, 3, 24)
    special[dtype]()
    var split = 0
    for n in range(1, dot_max_n[dtype]() + 1):
        for pieces in range(1, 18):
            split += check_ksplit[dtype](7, n, 40 + 37 * pieces, pieces)
        # Fewer steps than pieces.
        for k in [1, 17, 33]:
            split += check_ksplit[dtype](3, n, k, 4)
        split += check_ksplit[dtype](KSPLIT_MAX_C // n, n, 600, 16)
        for m in [1, 2, 5, 13, 24]:
            split += check_ksplit[dtype](m, n, 2001, 4)
            split += check_ksplit[dtype](m, n, 20011, 4)
        # The dispatch gives the same bits with the helpers up and asleep.
        same_bits[dtype](5, n, 2311)
        same_bits[dtype](13, n, 9001)
    print("  ", dtype, "OK,", split, "shapes with K split on the dispatch route")
    if taken == 0:
        raise Error("the dispatch never took the kernel")
    print("  ", dtype, "OK,", taken, "shapes on the dispatch route")


def main() raises:
    # f64 on AVX2 has 4 lanes, too few for this kernel.
    comptime if simd_width_of[DType.float32]() >= 8:
        run[DType.float32]()
    comptime if simd_width_of[DType.float64]() >= 8:
        run[DType.float64]()
    print("All row-dot checks passed.")
