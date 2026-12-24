# Correctness of small bf16 products (under 2^19 multiply-adds, mostly 9-31
# rows) on the AMX tiles. The dispatch takes that route only for calls in a
# quick loop (`amx_awake` in matmul/amx.mojo), so every shape is multiplied
# several times in a row before its last result is checked. On a CPU without
# AMX the same shapes check the AVX-512 routes. Run from the repo root:
# mojo -I . tests/test_amx_small.mojo
from matmul import Matrix, matmul_dispatch
from matmul.amx import amx_awake, amx_bf16_usable, amx_small_bf16_ok
from std.math import abs


def fill(mut m: Matrix[DType.bfloat16], seed: Int):
    var s = UInt64(seed * 2654435761 + 12345)
    for i in range(m.rows * m.cols):
        s = s * 6364136223846793005 + 1442695040888963407
        m.data[i] = BFloat16(Float32(Int((s >> 33) % 2001) - 1000) * 0.001)


def check(m: Int, n: Int, k: Int) raises -> Bool:
    """Four calls back to back, the last against a naive f64 sum, C full of
    junk first. Returns whether the last one was sent to the tiles."""
    var a = Matrix[DType.bfloat16](m, k)
    var b = Matrix[DType.bfloat16](k, n)
    fill(a, m + 3 * k)
    fill(b, n + 5 * k)
    var c = Matrix[DType.bfloat16](m, n, fill=BFloat16(1e30))
    for _ in range(3):
        matmul_dispatch(c, a, b)
    for i in range(m * n):
        c.data[i] = BFloat16(1e30)
    matmul_dispatch(c, a, b)
    var tiles = amx_small_bf16_ok(m, n, k) and amx_bf16_usable() and amx_awake(m, n, k)
    var row = List[Float64](length=n, fill=0.0)
    for i in range(m):
        for j in range(n):
            row[j] = 0
        var size = Float64(0)
        for p in range(k):
            var x = Float64(a[i, p])
            size += abs(x)
            for j in range(n):
                row[j] += x * Float64(b[p, j])
        for j in range(n):
            # bf16 rounds the result to 8 bits; the f32 sums add little.
            var tol = abs(row[j]) * 0.0040 + size * 1e-5 + 1e-6
            # Written so that a NaN fails too.
            if not (abs(Float64(c[i, j]) - row[j]) <= tol):
                print("M=", m, "N=", n, "K=", k, "at", i, j, Float64(c[i, j]), row[j])
                raise Error("mismatch")
    return tiles


def main() raises:
    var on_tiles = 0
    var shapes = 0
    var ns: List[Int] = [8, 15, 16, 17, 33, 48, 63, 100]
    var ks: List[Int] = [8, 9, 31, 32, 33, 64, 95, 130]
    for m in range(9, 41):
        for n in ns:
            for k in ks:
                if m * n * k < (1 << 19):
                    on_tiles += 1 if check(m, n, k) else 0
                    shapes += 1
    var s = UInt64(11)
    for _ in range(300):
        s = s * 6364136223846793005 + 1442695040888963407
        var m = 9 + Int((s >> 33) % 25)
        var n = 8 + Int((s >> 40) % 200)
        var k = 8 + Int((s >> 47) % 120)
        on_tiles += 1 if check(m, n, k) else 0
        shapes += 1
    print("  ", shapes, "shapes OK,", on_tiles, "of them on the tiles")
    if amx_bf16_usable() and on_tiles < shapes // 4:
        raise Error("the tile route was hardly taken")
    print("All small bf16 checks passed.")
