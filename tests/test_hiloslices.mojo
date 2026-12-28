# The f16 kernel on bf16 AMX tiles with K split over the threads
# (matmul/hiloslices.mojo),
# called directly so it runs whatever the pool state and the dispatch gate say.
# Needs AMX-BF16; elsewhere it prints SKIP.
#
# Values span the whole f16 range (subnormals, zeros, magnitudes to 2^10). As in
# test_hilo.mojo the bound per element is relative to sum |a||b|: 2^-16 for the
# dropped lo*lo term, some f32 rounding, and one f16 rounding of the result.
#
# Run from the repo root: mojo -I . tests/test_hiloslices.mojo
from matmul import Matrix, matmul_dispatch, matmul_prepacked, pack_b
from matmul.amx import amx_bf16_usable
from matmul.hiloslices import _slices_ok, f16_slices_gemm
from std.math import abs, isfinite
from std.memory import bitcast
from std.utils.numerics import inf, nan

comptime F16 = DType.float16


def fill(mut m: Matrix[F16], seed: Int):
    """Random signs, mantissas and exponents 0 (zero and subnormal) to 25."""
    var s = UInt64(seed * 2654435761 + 12345)
    for i in range(m.rows * m.cols):
        s = s * 6364136223846793005 + 1442695040888963407
        var r = Int(s >> 33)
        var bits = UInt16(((r % 26) << 10) | ((r >> 8) & 0x3FF) | ((r >> 20) & 1) << 15)
        m.data[i] = bitcast[F16, 1](SIMD[DType.uint16, 1](bits))[0]


def reference(a: Matrix[F16], b: Matrix[F16], mut dot: List[Float64], mut mag: List[Float64]):
    """The products and the sums of |a||b|, row by row."""
    for i in range(a.rows):
        for j in range(b.cols):
            var d = Float64(0)
            var g = Float64(0)
            for p in range(a.cols):
                var t = Float64(a[i, p]) * Float64(b[p, j])
                d += t
                g += abs(t)
            dot.append(d)
            mag.append(g)


def close(c: Matrix[F16], dot: List[Float64], mag: List[Float64], what: String) raises:
    for i in range(c.rows):
        for j in range(c.cols):
            var d = dot[i * c.cols + j]
            var got = Float64(c[i, j])
            var ok: Bool
            if abs(d) > 65000:
                # Out of f16 range (or at its edge): inf of the right sign.
                ok = abs(got) > 64900 and (got > 0) == (d > 0)
            else:
                ok = abs(got - d) <= mag[i * c.cols + j] * (2.0 ** -16 + 2.0 ** -18) + abs(d) * 2.0 ** -11 + 2.0 ** -25
            if not ok:
                raise Error(what, ": wrong at", i, j, "got", got, "want", d)


def check(m: Int, n: Int, k: Int) raises:
    var a = Matrix[F16](m, k)
    var b = Matrix[F16](k, n)
    fill(a, 1 + m)
    fill(b, 7 + n)
    var dot = List[Float64]()
    var mag = List[Float64]()
    reference(a, b, dot, mag)
    for workers in range(1, 5):
        for chunk in [1, 2, 10]:
            var c = Matrix[F16](m, n, fill=nan[F16]())
            if not f16_slices_gemm(c, a, b, workers, chunk):
                raise Error("declined finite operands: M=", m, "N=", n, "K=", k)
            close(c, dot, mag, String("workers=", workers, " chunk=", chunk))
    # Over a B packed beforehand, in the kernel and through `matmul_prepacked`.
    var pb = pack_b(b)
    if pb.hilo and pb.finite:
        for workers in [1, 3, 4]:
            var c = Matrix[F16](m, n, fill=nan[F16]())
            if not f16_slices_gemm(c, a, pb.stub, workers, pre=Int(pb.buf)):
                raise Error("declined finite operands: M=", m, "N=", n, "K=", k)
            close(c, dot, mag, String("packed, workers=", workers))
    # Twice in a row and more, so that the dispatch finds a warm pool.
    var c = Matrix[F16](m, n, fill=nan[F16]())
    for _ in range(5):
        matmul_dispatch(c, a, b)
    close(c, dot, mag, String("dispatch K=", k))
    for _ in range(3):
        matmul_prepacked(c, a, pb)
    close(c, dot, mag, String("prepacked K=", k))
    print("  M=", m, "N=", n, "K=", k, "| OK")


def check_special(v: Float16) raises:
    """An inf or a NaN anywhere makes the kernel decline, also in the last,
    partial K step and in the part of any worker."""
    for in_a in [True, False]:
        for last in [True, False]:
            var a = Matrix[F16](50, 97, fill=Float16(1))
            var b = Matrix[F16](97, 131, fill=Float16(0.5))
            var c = Matrix[F16](50, 131)
            if in_a:
                a[49 if last else 0, 96 if last else 0] = v
            else:
                b[96 if last else 0, 130 if last else 0] = v
            if f16_slices_gemm(c, a, b, 3):
                raise Error("took an operand with an inf or a NaN")
    # A shape the dispatch gives to this kernel: the special value arrives.
    # With 70x30 it is asked early in the dispatch.
    for s in [(60, 40), (70, 30)]:
        var m = s[0]
        var a = Matrix[F16](m, 2302, fill=Float16(1))
        var b = Matrix[F16](2302, s[1], fill=Float16(0.5))
        var c = Matrix[F16](m, s[1])
        a[m - 1, 2301] = v
        for _ in range(5):
            matmul_dispatch(c, a, b)
        if isfinite(c[m - 1, 0]) or c[0, 0] != Float16(1151):
            raise Error("the dispatch lost or spread an inf or a NaN")


def main() raises:
    if not amx_bf16_usable():
        print("SKIP: no AMX-BF16")
        return
    print("=== f16 on bf16 AMX tiles, K split over the threads ===")
    # Part tiles of rows, columns and K, one row block and several, sums added by
    # one thread and by all.
    var ns = [1, 15, 16, 17, 32, 33, 48, 64, 65, 130, 300]
    var ks = [1, 31, 32, 33, 65, 97, 128, 161, 330, 700]
    var ms = [1, 16, 17, 32, 33, 48, 49, 64, 80, 81, 97, 128, 200]
    for i in range(len(ms)):
        for d in range(3):
            check(ms[i], ns[(i + 4 * d) % len(ns)], ks[(3 * i + d) % len(ks)])
    # Shapes the dispatch gives to this kernel, at the ends of its limits.
    for s in [(49, 17, 2500), (130, 33, 1201), (66, 23, 2000), (66, 25, 900), (128, 32, 1024),
              (260, 49, 800), (65, 533, 803), (512, 40, 1540), (70, 60, 2030), (95, 608, 1000)]:
        if not _slices_ok(s[0], s[1], s[2]):
            raise Error("not a shape for this kernel", s[0], s[1], s[2])
        check(s[0], s[1], s[2])
    for v in [inf[F16](), -inf[F16](), nan[F16]()]:
        check_special(v)
    print("  inf and NaN decline | OK")
    print("ALL OK")
