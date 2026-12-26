"""f16 products with 2 to 11 rows on the kernels of matmul/f16rows.mojo, through
the dispatch: each one several times in a row, the first calls after a pause
and the later ones right after a threaded product, when the pool is up.

Small integers keep the sums exact, so C has to match the naive product bit for
bit. An inf in A has to show in C.
"""
from std.time import sleep

from matmul import Matrix, matmul_dispatch

comptime F = DType.float16


def fill(mut x: Matrix[F], seed: Int):
    var s = seed
    for i in range(x.rows * x.cols):
        s = (s * 1103515245 + 12345) & 0x7FFFFFFF
        x.data[i] = Float16((s >> 16) % 5 - 2)


def check(m: Int, n: Int, k: Int, inf: Bool, big: Matrix[F], mut out: Matrix[F]) raises:
    var a = Matrix[F](m, k)
    var b = Matrix[F](k, n)
    fill(a, 1 + m + k)
    fill(b, 7 + n + k)
    if inf:
        for j in range(n):
            b[k // 2, j] = 1
        a[m // 2, k // 2] = Float16.MAX * 2
    var want = Matrix[F](m, n, fill=Float16(0))
    for i in range(m):
        var row = List[Float32](length=n, fill=0)
        for p in range(k):
            var x = Float32(a[i, p])
            for j in range(n):
                row[j] += x * Float32(b[p, j])
        for j in range(n):
            want[i, j] = Float16(row[j])
    var c = Matrix[F](m, n)
    sleep(0.002)
    for call in range(8):
        for i in range(m * n):
            c.data[i] = 99
        if call >= 4:
            matmul_dispatch(out, big, big)
        matmul_dispatch(c, a, b)
        for i in range(m * n):
            if not (c.data[i] == want.data[i]):
                raise Error("wrong at ", i, " in call ", call, " of ", m, "x", n, "x", k)


def main() raises:
    print("=== f16 with few rows, B read in place ===")
    var big = Matrix[F](256, 256, fill=Float16(0.5))
    var out = Matrix[F](256, 256)
    var ns: List[Int] = [2, 3, 15, 16, 33, 61, 96, 130, 255, 256, 319, 480, 733]
    var ks: List[Int] = [40, 101, 333, 1027, 4001, 12289]
    var ran = 0
    for m in range(2, 12):
        for n in ns:
            for k in ks:
                var work = m * n * k
                if work < (1 << 14) or work > (3 << 21) or (m + n + k) % 3 == 1:
                    continue
                check(m, n, k, (m + k) % 4 == 0, big, out)
                ran += 1
    # Past the size where a sleeping pool is woken.
    check(7, 128, 6508, False, big, out)
    check(2, 1100, 2001, False, big, out)
    check(5, 109, 20011, True, big, out)
    # 9 to 12 rows with a B past the L2, on tiles (matmul/hilofew.mojo).
    check(11, 128, 8301, False, big, out)
    check(12, 215, 5003, True, big, out)
    check(10, 1088, 1001, False, big, out)
    print("   products:", ran + 6)
    print("ALL OK")
