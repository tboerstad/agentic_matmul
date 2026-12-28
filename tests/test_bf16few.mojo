# The bf16 AMX kernel for up to 48 rows (matmul/bf16few.mojo), called directly
# so it runs whatever the pool state and the dispatch gate say. Needs
# AMX-BF16; elsewhere it prints SKIP.
#
# The operands are small integers whose dot products an f32 holds exactly, so
# C must be the exact sum rounded once to bf16, bit for bit.
#
# Run from the repo root: mojo -I . tests/test_bf16few.mojo
from matmul import Matrix, matmul_dispatch, matmul_prepacked, pack_b
from matmul.amx import amx_bf16_usable
from matmul.bf16few import bf16_bands_gemm, bf16_few_gemm, bf16_row_bands_gemm, bf16_row_bands_ok
from matmul.cpu_cache import physical_cores
from std.math import isfinite, isnan
from std.utils.numerics import inf, nan

comptime BF = DType.bfloat16


def fill(mut m: Matrix[BF], seed: Int):
    var s = UInt64(seed * 2654435761 + 12345)
    for i in range(m.rows * m.cols):
        s = s * 6364136223846793005 + 1442695040888963407
        m.data[i] = BFloat16(Float32(Int((s >> 33) % 201) - 100))


def exact(a: Matrix[BF], b: Matrix[BF]) -> Matrix[BF]:
    var c = Matrix[BF](a.rows, b.cols)
    for i in range(a.rows):
        for j in range(b.cols):
            var dot = Float32(0)
            for p in range(a.cols):
                dot += Float32(a[i, p]) * Float32(b[p, j])
            c[i, j] = BFloat16(dot)
    return c^


def same(c: Matrix[BF], want: Matrix[BF], what: String) raises:
    for i in range(c.rows * c.cols):
        if not (c.data[i] == want.data[i]):
            raise Error("wrong ", what, " at row ", i // c.cols, " column ", i % c.cols, " of ", c.rows, "x", c.cols)


def check(m: Int, n: Int, k: Int) raises:
    """Every split on 1 to 4 threads, K whole and in pieces, B packed in the call and before it, and
    the dispatch."""
    var a = Matrix[BF](m, k)
    var b = Matrix[BF](k, n)
    fill(a, 1 + m)
    fill(b, 7 + n)
    var want = exact(a, b)
    var pb = pack_b(b)
    for w in [1, 2, 3, 4]:
        for split_k in [False, True]:
            var c = Matrix[BF](m, n, fill=nan[BF]())
            # K in pieces of 1 and 2 steps too.
            bf16_few_gemm(c, a, b, w, split_k, piece=w % 3)
            same(c, want, String("K=", k, " threads=", w, " split_k=", split_k))
            var c2 = Matrix[BF](m, n, fill=nan[BF]())
            bf16_few_gemm(c2, a, pb.stub, w, split_k, Int(pb.buf), pb.tile_elems, (w + 1) % 3)
            same(c2, want, String("prepacked K=", k, " threads=", w, " split_k=", split_k))
    # Often enough for the dispatch to find the tile unit awake.
    var c3 = Matrix[BF](m, n, fill=nan[BF]())
    var c4 = Matrix[BF](m, n, fill=nan[BF]())
    for _ in range(20):
        matmul_dispatch(c3, a, b)
    for _ in range(20):
        matmul_prepacked(c4, a, pb)
    same(c3, want, String("dispatch K=", k))
    same(c4, want, String("matmul_prepacked K=", k))
    print("  M=", m, "N=", n, "K=", k, "| OK")


def check_bands(m: Int, n: Int, k: Int) raises:
    """More rows, in bands, on 1 to 4 threads and through the dispatch."""
    var a = Matrix[BF](m, k)
    var b = Matrix[BF](k, n)
    fill(a, 1 + m)
    fill(b, 7 + n)
    var want = exact(a, b)
    for w in range(1, 5):
        var c = Matrix[BF](m, n, fill=nan[BF]())
        bf16_bands_gemm(c, a, b, w)
        same(c, want, String("bands K=", k, " threads=", w))
        var c2 = Matrix[BF](m, n, fill=nan[BF]())
        bf16_row_bands_gemm(c2, a, b, w)
        same(c2, want, String("row bands K=", k, " threads=", w))
    var c3 = Matrix[BF](m, n, fill=nan[BF]())
    for _ in range(20):
        matmul_dispatch(c3, a, b)
    same(c3, want, String("dispatch K=", k))
    print("  bands M=", m, "N=", n, "K=", k, "| OK")


def check_special(v: BFloat16) raises:
    """One inf or NaN in A or B reaches its row or column of C, and nothing
    else, also from the last, partial K step."""
    for in_a in [True, False]:
        for split_k in [True, False]:
            var a = Matrix[BF](7, 97, fill=BFloat16(1))
            var b = Matrix[BF](97, 131, fill=BFloat16(0.5))
            var c = Matrix[BF](7, 131)
            if in_a:
                a[6, 96] = v
            else:
                b[96, 130] = v
            bf16_few_gemm(c, a, b, 3, split_k)
            for i in range(7):
                for j in range(131):
                    var hit = i == 6 if in_a else j == 130
                    var x = c[i, j]
                    if not hit and x != BFloat16(48.5):
                        raise Error("a special value leaked to", i, j)
                    if hit and (isfinite(x) or (isnan(v) and not isnan(x))):
                        raise Error("a special value was lost at", i, j)


def main() raises:
    if not amx_bf16_usable():
        print("SKIP: no AMX-BF16")
        return
    print("=== bf16 with up to 48 rows on AMX tiles ===")
    var ns = [1, 15, 16, 17, 32, 33, 48, 64, 65, 96, 100, 128, 131, 200, 257, 321]
    var ks = [1, 31, 32, 33, 64, 65, 97, 128, 161, 300, 513, 640, 50, 16, 1000, 2]
    for m in range(1, 49):
        check(m, ns[m % 16], ks[(5 * m) % 16])
        check(m, ns[(3 * m) % 16], ks[(7 * m) % 16])
        check(m, ns[(11 * m + 1) % 16], ks[(3 * m + 2) % 16])
    # B of 2^19 elements and more is fetched early.
    check(5, 1100, 500)
    check(16, 333, 1601)
    # Deep and narrow, where the dispatch splits K.
    check(9, 20, 5001)
    check(13, 100, 3100)
    # K in pieces of 32 steps.
    check(18, 201, 3601)
    var tall = [1, 33, 47, 49, 50, 64, 65, 97, 113, 145, 230]
    for x in range(len(tall)):
        check_bands(tall[x], ns[(5 * x + 3) % 16], ks[(3 * x) % 16])
        check_bands(tall[x], ns[x], ks[(7 * x + 5) % 16])
    # Through the dispatch on four cores or one: sizes at which it wakes the
    # helpers and at which it asks for them.
    check_bands(35, 16, 5793)
    check_bands(47, 21, 1401)
    check_bands(49, 5, 1300)
    check_bands(77, 47, 1777)
    check_bands(101, 7, 9681)
    check_bands(211, 9, 4333)
    # The rows split over four cores, one of them with K taken in pieces.
    for s in [(68, 58, 2135), (49, 250, 200), (88, 91, 399), (192, 1100, 17), (294, 4, 846), (97, 201, 1301)]:
        if physical_cores() == 4 and not bf16_row_bands_ok(s[0], s[1], s[2]):
            raise Error("not a shape for the row split", s[0], s[1], s[2])
        check_bands(s[0], s[1], s[2])
    check_bands(50, 201, 3601)
    for s in [(192, 256, 512), (64, 192, 256), (96, 64, 128), (68, 1190, 109), (52, 12, 15000), (234, 256, 289), (48, 100, 400), (60, 60, 100)]:
        if bf16_row_bands_ok(s[0], s[1], s[2]):
            raise Error("the row split is not for", s[0], s[1], s[2])
    for v in [inf[BF](), -inf[BF](), nan[BF]()]:
        check_special(v)
    print("  inf and NaN | OK")
    print("ALL OK")
