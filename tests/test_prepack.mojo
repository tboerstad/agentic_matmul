# `pack_b` / `matmul_prepacked`: a bf16 B packed once for the AMX kernel.
# Checks, over ragged and aligned shapes (M, N and K off and on multiples of
# 32, one and several K blocks, few rows and many):
#   * C matches an f64 reference within bf16 rounding;
#   * C is bit-identical to the same AMX route with B packed in the call
#     (`amx_bf16_gemm`, or the few-row K split), K splits included;
#   * one PackedB serves many calls and A of different heights;
#   * a shape mismatch raises.
# Run from the repo root: mojo run -I . tests/test_prepack.mojo
from matmul import Matrix, matmul_dispatch, matmul_prepacked, pack_b
from matmul.hilo import f16_hilo_gemm, f16_hilo_gemm_ok
from matmul.amx import amx_f16_hilo_gemm, amx_bf16_gemm, amx_bf16_ksplit_few, amx_few_rows_ks, amx_usable
from matmul.fork_join import pool_warm_peek
from std.math import abs

comptime D = DType.bfloat16


def fill(mut m: Matrix[D], seed: UInt64):
    var h = seed
    for i in range(m.rows):
        for j in range(m.cols):
            h = h * 6364136223846793005 + 1442695040888963407
            m[i, j] = Scalar[D](Float32(Int((h >> 33) % 2001) - 1000) * 0.001)


def check(m: Int, n: Int, k: Int) raises:
    var a = Matrix[D](m, k)
    var b = Matrix[D](k, n)
    fill(a, UInt64(m * 31 + k))
    fill(b, UInt64(n * 17 + k))
    var pb = pack_b(b)
    var c = Matrix[D](m, n)
    for i in range(m):
        for j in range(n):
            c[i, j] = Scalar[D](77.0)
    # Under 2^23 the few-row K split runs only while the pool is warm, so
    # warm it first and take the call and its plain-route reference back to
    # back: both then see the same pool state and take the same route.
    var cw = Matrix[D](m, n)
    matmul_prepacked(cw, a, pb)
    matmul_prepacked(c, a, pb)
    var c2_ref = Matrix[D](m, n)
    if pb.amx:
        var ks_few = amx_few_rows_ks(m, n, k)
        if ks_few > 0 and (
            (m * n * k >= (1 << 23) and (m < 64 or k >= 6000)) or pool_warm_peek()
        ):
            amx_bf16_ksplit_few(c2_ref, a, b, ks_few)
        else:
            amx_bf16_gemm(c2_ref, a, b)
    # Against an f64 reference: the products of bf16 inputs are exact in
    # f32, the sum is f32, and C rounds once to bf16.
    var worst = Float64(0)
    for i in range(m):
        for j in range(n):
            var r = Float64(0)
            var mag = Float64(0)
            for p in range(k):
                var t = Float64(a[i, p]) * Float64(b[p, j])
                r += t
                mag += abs(t)
            var err = abs(Float64(c[i, j]) - r) / (mag + 1e-30)
            worst = max(worst, err)
    if worst > 1e-2:
        raise Error(String("prepacked ") + String(m) + "x" + String(n) + "x" + String(k) + " rel error " + String(worst))
    # Against the same route with B packed in the call (one row runs the
    # GEMV over the packed tiles instead, checked against the reference
    # above only).
    if pb.amx and m > 1:
        var c2 = c2_ref^
        var diff = 0
        for i in range(m):
            for j in range(n):
                if c[i, j] != c2[i, j]:
                    diff += 1
        if diff > 0:
            raise Error(String("prepacked ") + String(m) + "x" + String(n) + "x" + String(k) + " differs from the plain sweep in " + String(diff) + " elements")


def reuse() raises:
    # One PackedB, A of several heights, twice each.
    var k = 1000
    var n = 300
    var b = Matrix[D](k, n)
    fill(b, 5)
    var pb = pack_b(b)
    for rep in range(2):
        for m in [1, 7, 33, 96, 257]:
            var a = Matrix[D](m, k)
            fill(a, UInt64(m + rep))
            var c = Matrix[D](m, n)
            var c_ref = Matrix[D](m, n)
            matmul_prepacked(c, a, pb)
            matmul_dispatch(c_ref, a, b)
            for i in range(m):
                for j in range(n):
                    var d = abs(Float64(c[i, j]) - Float64(c_ref[i, j]))
                    if d > 0.02 * (abs(Float64(c_ref[i, j])) + 1.0):
                        raise Error(String("reuse m=") + String(m) + " mismatch at " + String(i) + "," + String(j))


def mismatch() raises:
    var b = Matrix[D](64, 32)
    var pb = pack_b(b)
    var a = Matrix[D](8, 63)
    var c = Matrix[D](8, 32)
    var raised = False
    try:
        matmul_prepacked(c, a, pb)
    except:
        raised = True
    if not raised:
        raise Error("matmul_prepacked accepted a K mismatch")


def fill16(mut m: Matrix[DType.float16], seed: UInt64):
    var h = seed
    for i in range(m.rows):
        for j in range(m.cols):
            h = h * 6364136223846793005 + 1442695040888963407
            m[i, j] = Scalar[DType.float16](Float32(Int((h >> 33) % 2001) - 1000) * 0.001)


def check16(m: Int, n: Int, k: Int) raises:
    # f16: against an f64 reference, and on the hi/lo route bit-identical
    # to `amx_f16_hilo_gemm` with B split and packed in the call.
    comptime H = DType.float16
    var a = Matrix[H](m, k)
    var b = Matrix[H](k, n)
    fill16(a, UInt64(m * 13 + k))
    fill16(b, UInt64(n * 7 + k))
    var pb = pack_b(b)
    var c = Matrix[H](m, n)
    matmul_prepacked(c, a, pb)
    var worst = Float64(0)
    for i in range(m):
        for j in range(n):
            var r = Float64(0)
            var mag = Float64(0)
            for p in range(k):
                var t = Float64(a[i, p]) * Float64(b[p, j])
                r += t
                mag += abs(t)
            worst = max(worst, abs(Float64(c[i, j]) - r) / (mag + 1e-30))
    if worst > 2e-3:
        raise Error(String("f16 prepacked ") + String(m) + "x" + String(n) + "x" + String(k) + " rel error " + String(worst))
    # The shapes `_f16_hilo_pre_ok` sends to the hi/lo sweep; the rest run
    # `matmul_dispatch` on the plain copy.
    var on_route = (
        (m >= 16 and m * n * k >= (1 << 22))
        or (m >= 12 and n >= 1024 and m * n * k >= (1 << 24))
    ) and not (
        n <= 200 and k <= 200 and m * n * k < (1 << 23)
    )
    var c2 = Matrix[H](m, n)
    if pb.hilo and on_route:
        amx_f16_hilo_gemm(c2, a, b)
    else:
        matmul_dispatch(c2, a, b)
    # A warm pool sends the shapes of `f16_hilo_gemm_ok` to that kernel
    # instead (through `matmul_dispatch`), so there either route's bits are
    # right, but not a mix of them.
    var c3 = Matrix[H](m, n)
    var own = pb.hilo and f16_hilo_gemm_ok(m, n, k) and f16_hilo_gemm(c3, a, b)
    if True:
        var diff = 0
        var diff3 = 0
        for i in range(m):
            for j in range(n):
                if c[i, j] != c2[i, j]:
                    diff += 1
                if c[i, j] != c3[i, j]:
                    diff3 += 1
        if diff > 0 and not (own and diff3 == 0):
            raise Error(String("f16 prepacked ") + String(m) + "x" + String(n) + "x" + String(k) + " differs from its plain route in " + String(diff) + " elements")


def main() raises:
    print("AMX bf16:", amx_usable[D]())
    var shapes = [
        (1, 64, 64), (1, 33, 70), (1, 1000, 999), (1, 47, 3), (1, 2847, 2721),
        (5, 33, 70), (16, 16, 16), (32, 32, 32), (33, 47, 51),
        (69, 368, 1133), (96, 300, 2048), (100, 100, 3100), (128, 129, 4100),
        (300, 300, 300), (257, 500, 777), (512, 64, 6000), (64, 1000, 96),
        (24, 200, 4000), (20, 128, 3001), (300, 300, 5000), (334, 384, 6690),
        (10, 2847, 700), (256, 2048, 4096),
    ]
    for s in shapes:
        check(s[0], s[1], s[2])
    reuse()
    mismatch()
    var shapes16 = [
        (1, 64, 64), (5, 33, 70), (16, 512, 512), (33, 47, 51), (69, 368, 1133),
        (100, 100, 3100), (128, 129, 4100), (300, 300, 300), (257, 500, 777),
        (512, 64, 6000), (64, 1000, 96), (24, 200, 4000), (128, 128, 128),
        (13, 1100, 1300), (12, 1000, 1500),
    ]
    for s in shapes16:
        check16(s[0], s[1], s[2])
    print("all passed")
