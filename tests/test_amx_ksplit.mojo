# The AMX K split (bf16 and f16 with a deep K) keeps f32 partials of C in its
# workspace, 2 MB past the rest. When the workspace size left out that gap,
# the partials ran up to 2 MB past its end. In a fresh process the memory
# there was the caller's A or B, so the call wrote over its own inputs and C
# came back wrong (Emerald Rapids, bf16 300x300x5000: max_rel 1.0). This
# test runs those calls first, before anything else has grown the
# workspace, and checks that A and B come back unchanged and C is right.
# Run from the repo root: mojo run -I . tests/test_amx_ksplit.mojo
from matmul import Matrix, matmul_dispatch
from std.math import abs
from std.utils.numerics import isnan


def fill[dtype: DType](mut m: Matrix[dtype], seed: Int):
    for i in range(m.rows):
        for j in range(m.cols):
            m[i, j] = Scalar[dtype]((i * m.cols + j * 7 + 3) % seed) * 0.1 - 0.5


def intact[dtype: DType](m: Int, n: Int, k: Int, tol: Float64) raises:
    var a = Matrix[dtype](m, k)
    var b = Matrix[dtype](k, n)
    var c = Matrix[dtype](m, n)
    fill(a, 17)
    fill(b, 13)
    for i in range(m):
        for j in range(n):
            c[i, j] = Scalar[dtype](77.0)
    matmul_dispatch[dtype](c, a, b)
    var a_ref = Matrix[dtype](m, k)
    var b_ref = Matrix[dtype](k, n)
    fill(a_ref, 17)
    fill(b_ref, 13)
    var changed = 0
    for i in range(m):
        for p in range(k):
            if a[i, p] != a_ref[i, p]:
                changed += 1
    for p in range(k):
        for j in range(n):
            if b[p, j] != b_ref[p, j]:
                changed += 1
    # Reference on every 7th row, against the original inputs.
    var max_rel = Float64(0)
    for i in range(0, m, 7):
        for j in range(n):
            var dot = Float64(0)
            for p in range(k):
                dot += Float64(a_ref[i, p]) * Float64(b_ref[p, j])
            var e = abs(Float64(c[i, j]) - dot) / max(abs(dot), 1.0)
            if isnan(e) or e > max_rel:
                max_rel = e
    var ok = changed == 0 and max_rel < tol
    print("  ", dtype, "M=", m, "N=", n, "K=", k, "| inputs changed:", changed,
          "| max_rel=", max_rel, "|", "OK" if ok else "FAIL")
    if not ok:
        raise Error("K split changed its inputs or got C wrong")


def main() raises:
    print("=== AMX K split: inputs intact, C right ===")
    intact[DType.bfloat16](300, 300, 5000, 0.02)
    intact[DType.bfloat16](300, 224, 5000, 0.02)
    intact[DType.float16](300, 300, 5000, 0.001)
    intact[DType.bfloat16](320, 256, 7000, 0.02)
    intact[DType.float16](256, 320, 4999, 0.001)
    # f16 takes the K split past 320 rows and columns and on whole K steps.
    intact[DType.float16](334, 384, 6690, 0.001)
    intact[DType.float16](1589, 1174, 5840, 0.001)
    intact[DType.float16](512, 512, 4096, 0.001)
    # f16 deep-K route.
    intact[DType.float16](512, 2048, 11008, 0.001)
    # f16 few rows over a deep K, B read in place (built binary, warm pool;
    # under `mojo run` the pool is off and these take the AMX kernel).
    intact[DType.float16](18, 85, 7562, 0.001)
    intact[DType.float16](2, 64, 8000, 0.001)
    intact[DType.float16](9, 40, 4000, 0.001)
    # bf16 with 64 to 511 rows and a narrow N over a deep K.
    intact[DType.bfloat16](130, 17, 4001, 0.02)
    intact[DType.bfloat16](287, 31, 4100, 0.02)
    intact[DType.bfloat16](511, 32, 4000, 0.02)
    intact[DType.bfloat16](200, 66, 3400, 0.02)
    intact[DType.bfloat16](161, 223, 3500, 0.02)
    # 32, 64 and 96 columns, whose rows are split over the cores.
    for k in [201, 640, 1301]:
        intact[DType.bfloat16](129, 32, k, 0.02)
        intact[DType.bfloat16](480, 32, k, 0.02)
        intact[DType.bfloat16](167, 64, k, 0.02)
        intact[DType.bfloat16](400, 64, k, 0.02)
        intact[DType.bfloat16](280, 96, k, 0.02)
        intact[DType.bfloat16](225, 96, k, 0.02)
    print("all passed")
