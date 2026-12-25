"""Products with 1 to 16 columns in every dtype: the row dots of
matmul/rowdot.mojo with every remainder of K and M, and the dispatch around the
sizes where f16 and bf16 change kernel.

Small integers keep the f32 sums exact, so C has to match the naive product
bit for bit.
"""
from matmul import Matrix, matmul_dispatch
from matmul.rowdot import ROWDOT_MAX_N, rowdot_gemm


def fill[D: DType](mut x: Matrix[D], seed: Int):
    var s = seed
    for i in range(x.rows * x.cols):
        s = (s * 1103515245 + 12345) & 0x7FFFFFFF
        x.data[i] = Scalar[D]((s >> 16) % 5 - 2)


def check[D: DType](m: Int, n: Int, k: Int, calls: Int, direct: Bool) raises:
    """`calls` products in a row, so that the later ones find the pool up."""
    var a = Matrix[D](m, k)
    var b = Matrix[D](k, n)
    fill(a, 1 + m + k)
    fill(b, 7 + n + k)
    var want = Matrix[D](m, n)
    for i in range(m):
        for j in range(n):
            var dot = Float64(0)
            for p in range(k):
                dot += Float64(a[i, p]) * Float64(b[p, j])
            want[i, j] = Scalar[D](dot)
    var c = Matrix[D](m, n)
    for x in range(calls):
        for i in range(m * n):
            c.data[i] = Scalar[D](99)
        if direct:
            rowdot_gemm(c, a, b)
        else:
            matmul_dispatch(c, a, b)
        for i in range(m * n):
            if not (c.data[i] == want.data[i]):
                raise Error("wrong at ", i, " in call ", x, " of ", m, "x", n, "x", k, " ", D)


def run[D: DType]() raises:
    for n in range(1, ROWDOT_MAX_N + 1):
        for k in range(1, 68):
            check[D](1 + (k * 5 + n) % 19, n, k, 1, True)
        for m in range(1, 20):
            check[D](m, n, 45, 1, True)
        check[D](301, n, 333, 3, True)
    var ms: List[Int] = [2, 5, 9, 16, 25, 47, 131, 420]
    var ks: List[Int] = [3, 21, 33, 70, 150, 333]
    for m in ms:
        for k in ks:
            for n in range(1, 18, 3):
                check[D](m, n, k, 2, False)
    # In a loop, across the sizes that go to several cores.
    for n in range(2, 17, 2):
        check[D](150, n, 110, 40, False)
        check[D](30, n, 540, 40, False)
        check[D](900, n, 93, 40, False)
    # Wider and tiny: the converted copy of A, with and without B's.
    var ns: List[Int] = [17, 33, 64, 100]
    for n in ns:
        for m in ms:
            check[D](m, n, 7, 2, False)
            check[D](m, n, 1 + 20000 // (m * n), 2, False)
    print("  ", D, "| OK")


def main() raises:
    print("=== 1 to 16 columns, and tiny products ===")
    run[DType.float16]()
    run[DType.bfloat16]()
    run[DType.float32]()
    run[DType.float64]()
    print("ALL OK")
