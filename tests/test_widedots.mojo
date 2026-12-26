"""f16 and bf16 products with few columns by dot products (matmul/widedots.mojo).

The kernel is called on 1 to 4 threads with the rows split and with K split, for
column counts around its strips and K around its vectors and K blocks. Then the
dispatch takes the same shapes, first after a pause and then right after a
threaded product. Small integers keep the sums exact, so C has to match the
naive product bit for bit. An inf in A has to show in C.
"""
from std.time import sleep

from matmul import Matrix, matmul_dispatch
from matmul.amx import _HAS_AVX512_BF16
from matmul.widedots import wide_dots_gemm
from std.sys.info import CompilationTarget


def fill[D: DType](mut x: Matrix[D], seed: Int):
    var s = seed
    for i in range(x.rows * x.cols):
        s = (s * 1103515245 + 12345) & 0x7FFFFFFF
        x.data[i] = Scalar[D]((s >> 16) % 5 - 2)


def same[D: DType](c: Matrix[D], want: Matrix[D], what: String, m: Int, n: Int, k: Int) raises:
    for i in range(m * n):
        if not (c.data[i] == want.data[i]):
            raise Error(what, " wrong at ", i, " of ", m, "x", n, "x", k)


def check[D: DType](m: Int, n: Int, k: Int, inf: Bool, big: Matrix[D], mut out: Matrix[D]) raises:
    var a = Matrix[D](m, k)
    var b = Matrix[D](k, n)
    fill(a, 1 + m + k)
    fill(b, 7 + n + k)
    if inf:
        for j in range(n):
            b[k - 1, j] = 1
        a[m // 2, k - 1] = Scalar[D].MAX * 2
    var want = Matrix[D](m, n)
    for i in range(m):
        for j in range(n):
            var sum = Float32(0)
            for p in range(k):
                sum += Float32(a[i, p]) * Float32(b[p, j])
            want[i, j] = sum.cast[D]()
    var c = Matrix[D](m, n)
    for w in range(1, 5):
        for split_k in range(2):
            for i in range(m * n):
                c.data[i] = 99
            wide_dots_gemm[D](c, a, b, w, split_k == 1)
            same(c, want, "kernel", m, n, k)
    sleep(0.002)
    for call in range(4):
        for i in range(m * n):
            c.data[i] = 99
        if call >= 2:
            matmul_dispatch(out, big, big)
        matmul_dispatch(c, a, b)
        same(c, want, "dispatch", m, n, k)


def run[D: DType]() raises:
    var big = Matrix[D](256, 256, fill=Scalar[D](0.5))
    var out = Matrix[D](256, 256)
    var ms: List[Int] = [1, 2, 5, 9, 13, 40, 77, 211]
    var ks: List[Int] = [1, 15, 16, 17, 33, 100, 257, 1024, 4099]
    var ran = 0
    for m in ms:
        for n in range(1, 25):
            for k in ks:
                if m * n * k > (3 << 20) or (n > 13 and (m + n + k) % 3 != 0):
                    continue
                check[D](m, n, k, (m + n + k) % 4 == 0, big, out)
                ran += 1
    # More columns than the dispatch sends here, and past the size where a
    # sleeping pool is woken.
    check[D](7, 32, 130, False, big, out)
    check[D](1003, 5, 700, False, big, out)
    check[D](4001, 3, 29, True, big, out)
    check[D](6, 4, 50021, False, big, out)
    print("  ", D, "products:", ran + 4)


def main() raises:
    print("=== f16 and bf16 dot products for few columns ===")
    comptime if CompilationTarget.has_avx512f():
        run[DType.float16]()
        comptime if _HAS_AVX512_BF16:
            run[DType.bfloat16]()
    print("ALL OK")
