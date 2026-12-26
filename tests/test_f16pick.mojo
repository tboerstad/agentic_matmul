"""f16 products from 2^13 to 2^22 multiply-adds, where matmul/f16pick.mojo picks
the kernel: each one several times in a row through the dispatch, then through
the pick itself, since the dispatch only asks it while the pool is up, which it
never is under the JIT.

Small integers keep the sums exact, so C has to match the naive product bit for
bit. An inf in A sends the tile kernels back to AVX-512, which has to show in C.
"""
from matmul import Matrix, matmul_dispatch
from matmul.amx import amx_bf16_usable, amx_note_awake
from matmul.f16pick import f16_pick, f16_pick_range, f16_pick_try

comptime F = DType.float16


def fill(mut x: Matrix[F], seed: Int):
    var s = seed
    for i in range(x.rows * x.cols):
        s = (s * 1103515245 + 12345) & 0x7FFFFFFF
        x.data[i] = Float16((s >> 16) % 5 - 2)


def check(m: Int, n: Int, k: Int, inf: Bool, direct: Bool, mut ran: Int) raises:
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
    for call in range(8):
        for i in range(m * n):
            c.data[i] = 99
        if call < 5 or not direct:
            matmul_dispatch(c, a, b)
        else:
            amx_note_awake()
            # Nothing to compare after a no, which a thread moved to another
            # core can get too.
            if not f16_pick_try(c, a, b):
                continue
            if inf:
                raise Error("the tiles took an inf: ", m, "x", n, "x", k)
            ran += 1
        for i in range(m * n):
            if not (c.data[i] == want.data[i]):
                raise Error("wrong at ", i, " in call ", call, " of ", m, "x", n, "x", k)


def main() raises:
    print("=== f16 kernel picked by estimated time ===")
    var ms: List[Int] = [2, 7, 16, 17, 31, 33, 48, 49, 95, 200, 611]
    var ns: List[Int] = [2, 9, 16, 31, 64, 113, 200, 500]
    var ks: List[Int] = [4, 17, 33, 96, 250, 900]
    var tiles = amx_bf16_usable()
    if not tiles:
        print("SKIP the tile kernels: no AMX-BF16 here")
    var ran = 0
    var seen: List[Int] = [0, 0, 0, 0, 0]
    for m in ms:
        for n in ns:
            for k in ks:
                var work = m * n * k
                if work < (1 << 13) or work > (1 << 22):
                    continue
                var direct = False
                if tiles and f16_pick_range(m, n, k):
                    var p = f16_pick(m, n, k)
                    seen[0 if not p.tiles else (1 if p.few else 3) + (1 if p.workers > 1 else 0)] += 1
                    direct = p.tiles
                check(m, n, k, False, direct, ran)
                if (m + n + k) % 3 == 0:
                    check(m, n, k, True, direct, ran)
    print("   AVX-512, few rows on 1 and 4, hi/lo split on 1 and 4:", seen[0], seen[1], seen[2], seen[3], seen[4])
    if ran < 2 * (seen[1] + seen[2] + seen[3] + seen[4]):
        raise Error("only ", ran, " products ran on the tiles")
    print("ALL OK")
