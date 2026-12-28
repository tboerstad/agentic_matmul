# The f16 kernel on bf16 AMX tiles (matmul/hilo.mojo), called directly so it
# runs whatever the pool state and the dispatch gate say. Needs AMX-BF16;
# elsewhere it prints SKIP.
#
# Values span the whole f16 range (subnormals, zeros, magnitudes to 2^10):
# the split of every one must be exact. The bound per element is relative to
# sum |a||b|: 2^-16 for the dropped lo*lo term, some f32 rounding, and one
# f16 rounding of the result.
#
# Run from the repo root: mojo -I . tests/test_hilo.mojo
from matmul import Matrix, matmul_dispatch
from matmul.amx import amx_bf16_usable
from matmul.cpu_cache import physical_cores
from matmul.hilo import f16_hilo_gemm, f16_hilo_gemm_ok, hilo_gemm_grid
from std.math import abs, isfinite
from std.memory import bitcast
from std.utils.numerics import inf, nan


def fill(mut m: Matrix[DType.float16], seed: Int):
    """Random signs, mantissas and exponents 0 (zero and subnormal) to 25."""
    var s = UInt64(seed * 2654435761 + 12345)
    for i in range(m.rows * m.cols):
        s = s * 6364136223846793005 + 1442695040888963407
        var r = Int(s >> 33)
        var bits = UInt16(((r % 26) << 10) | ((r >> 8) & 0x3FF) | ((r >> 20) & 1) << 15)
        m.data[i] = bitcast[DType.float16, 1](SIMD[DType.uint16, 1](bits))[0]


def check(m: Int, n: Int, k: Int, gm: Int, gn: Int, sb: Int, sa: Int, group: Int) raises:
    var a = Matrix[DType.float16](m, k)
    var b = Matrix[DType.float16](k, n)
    var c = Matrix[DType.float16](m, n, fill=nan[DType.float16]())
    fill(a, 1 + m)
    fill(b, 7 + n)
    var ok: Bool
    if gm == 0:
        ok = f16_hilo_gemm(c, a, b)
    else:
        ok = hilo_gemm_grid(c, a, b, gm, gn, sb, sa, group)
    if not ok:
        raise Error("finite operands were declined")
    var bad = 0
    # Every element of the edge rows and a stride of the others.
    for i in range(m):
        if i % 7 != 0 and i < m - 2:
            continue
        for j in range(n):
            if j % 5 != 0 and j < n - 2 and (j + 1) % 32 > 1:
                continue
            var dot = Float64(0)
            var mag = Float64(0)
            for p in range(k):
                var t = Float64(a[i, p]) * Float64(b[p, j])
                dot += t
                mag += abs(t)
            var got = Float64(c[i, j])
            if abs(dot) > 65000:
                # Out of f16 range (or at its edge): inf of the right sign.
                if not (abs(got) > 64900 and (got > 0) == (dot > 0)):
                    bad += 1
            elif not (abs(got - dot) <= mag * (2.0 ** -16 + 2.0 ** -18) + abs(dot) * 2.0 ** -11 + 2.0 ** -25):
                bad += 1
    print("  M=", m, "N=", n, "K=", k, "grid", gm, "x", gn, "|", "OK" if bad == 0 else String("FAIL ", bad))
    if bad > 0:
        raise Error("hilo mismatch")


def check_special(v: Float16, in_a: Bool, r: Int, q: Int) raises:
    """One inf or NaN: declined, and the dispatch still propagates it."""
    var a = Matrix[DType.float16](130, 97, fill=Float16(1))
    var b = Matrix[DType.float16](97, 131, fill=Float16(0.5))
    var c = Matrix[DType.float16](130, 131)
    if in_a:
        a[r, q] = v
    else:
        b[r, q] = v
    if f16_hilo_gemm(c, a, b):
        raise Error("an inf or a NaN was not declined")
    matmul_dispatch(c, a, b)
    var x = c[r, 0] if in_a else c[0, q]
    if isfinite(x):
        raise Error("the dispatch lost an inf or a NaN")


def main() raises:
    if not amx_bf16_usable():
        print("SKIP: no AMX-BF16")
        return
    print("=== f16 on bf16 tiles ===")
    var ms = [1, 16, 17, 32, 33, 64, 100, 131, 49, 260]
    var ns = [1, 15, 32, 16, 65, 64, 37, 129, 600, 48]
    var ks = [1, 31, 32, 64, 33, 97, 700, 257, 140, 513]
    var gms = [1, 2, 1, 2, 4, 1, 3]
    var gns = [1, 1, 2, 2, 1, 4, 1]
    for i in range(len(ms)):
        check(ms[i], ns[i], ks[i], 0, 0, 0, 0, 0)
        for g in range(len(gms)):
            # B chunks of 1, 4 and 16 steps, A blocks no deeper, small and
            # large column groups.
            var sb = [1, 4, 16][(i + g) % 3]
            check(ms[i], ns[i], ks[i], gms[g], gns[g], sb, [16, 2, 5][g % 3], [1, 16, 3][(i + g) % 3])
    # The two-row-block band of the dispatch gate.
    check(48, 300, 260, 0, 0, 0, 0, 0)
    check(57, 443, 700, 0, 0, 0, 0, 0)
    # Its tall, narrow or short-K band.
    check(1000, 19, 450, 0, 0, 0, 0, 0)
    check(3106, 65, 300, 0, 0, 0, 0, 0)
    check(2400, 131, 28, 0, 0, 0, 0, 0)
    # Partly empty last tiles, from 2^22 multiply-adds on four cores.
    for s in [(51, 342, 308), (24, 1300, 140), (168, 1100, 65), (140, 1500, 36), (1700, 177, 20), (128, 1024, 36)]:
        if physical_cores() == 4 and not f16_hilo_gemm_ok(s[0], s[1], s[2]):
            raise Error("not a shape for this kernel", s[0], s[1], s[2])
        check(s[0], s[1], s[2], 0, 0, 0, 0, 0)
    for s in [(434, 1404, 12), (126, 1291, 27), (30, 75, 2009), (131, 1081, 34), (400, 1024, 19)]:
        if physical_cores() == 4 and f16_hilo_gemm_ok(s[0], s[1], s[2]):
            raise Error("this kernel is not for", s[0], s[1], s[2])
    # B packed for the whole of K, A in blocks of it: with one accumulator
    # panel, and with a part tile, an odd K and rows left over.
    check(530, 31, 2070, 0, 0, 0, 0, 0)
    check(521, 97, 1231, 0, 0, 0, 0, 0)
    check(200, 40, 801, 3, 1, 26, 9, 16)
    # K in two long chunks of B, A in blocks of each (one core).
    check(420, 63, 4001, 1, 1, 63, 9, 16)
    check(200, 95, 2700, 1, 1, 43, 9, 16)
    # One worker with few rows, and a small C with a deep K.
    check(19, 155, 1015, 1, 1, 16, 16, 16)
    check(23, 70, 700, 1, 1, 22, 8, 16)
    check(39, 42, 1201, 1, 1, 38, 10, 16)
    check(76, 18, 900, 1, 1, 29, 10, 16)
    # Smaller products, with an odd K, partial tiles and one row past a block.
    check(128, 128, 128, 0, 0, 0, 0, 0)
    check(209, 43, 91, 0, 0, 0, 0, 0)
    check(33, 49, 353, 1, 1, 4, 4, 16)
    check(97, 31, 175, 2, 1, 6, 3, 1)
    check(47, 117, 51, 1, 1, 2, 2, 16)
    check(28, 73, 65, 1, 1, 3, 3, 16)
    # A second K step with one or two rows.
    check(620, 91, 33, 0, 0, 0, 0, 0)
    check(200, 53, 34, 0, 0, 0, 0, 0)
    # A small C over a deep K, and few rows with a short K.
    check(51, 122, 1082, 0, 0, 0, 0, 0)
    check(47, 927, 111, 0, 0, 0, 0, 0)
    # Few rows on one core, in wide and shallow chunks of B, and 8-step chunks.
    check(17, 1100, 1950, 1, 1, 4, 4, 32)
    check(48, 417, 2001, 1, 1, 4, 4, 32)
    check(300, 517, 1701, 0, 0, 0, 0, 0)
    check(65, 610, 449, 0, 0, 0, 0, 0)
    for in_a in [True, False]:
        for v in [inf[DType.float16](), -inf[DType.float16](), nan[DType.float16]()]:
            check_special(v, in_a, 0, 0)
            check_special(v, in_a, 96 if not in_a else 129, 130 if not in_a else 96)
            check_special(v, in_a, 40, 50)
    print("  inf and NaN | OK")
    print("ALL OK")
