# The kernel for a few rows of f16 or bf16 over a large B (matmul/widestream.mojo),
# called directly on 1 to 4 threads, and through the dispatch. Needs AVX-512; elsewhere it prints SKIP.
#
# The bound per element is relative to sum |a||b|: f32 rounding over K terms, and
# one rounding of the result to the dtype.
#
# Run from the repo root: mojo -I . tests/test_widestream.mojo
from matmul import Matrix, matmul_dispatch
from matmul.widestream import wide_stream_gemm, wide_stream_ok
from std.math import abs, isnan
from std.sys import simd_width_of
from std.utils.numerics import inf, nan


def fill[dtype: DType](mut m: Matrix[dtype], seed: Int):
    var s = UInt64(seed * 2654435761 + 12345)
    for i in range(m.rows * m.cols):
        s = s * 6364136223846793005 + 1442695040888963407
        m.data[i] = Scalar[dtype](Float32(Int(s >> 40) % 2001 - 1000) / 700)


def close[dtype: DType](c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype], what: String) raises:
    """Every element, or for a large B about 40 columns spread over C and its last
    ones."""
    comptime EPS = 2.0 ** -11 if dtype == DType.float16 else 2.0 ** -8
    var skip = 1 if c.cols * a.cols < 500_000 else c.cols // 40
    for i in range(c.rows):
        var j = 0
        while j < c.cols:
            var d = Float64(0)
            var g = Float64(0)
            for p in range(a.cols):
                var t = Float64(a[i, p]) * Float64(b[p, j])
                d += t
                g += abs(t)
            if not (abs(Float64(c[i, j]) - d) <= g * 2.0 ** -20 + abs(d) * EPS + 1e-7):
                raise Error(what, "wrong at", i, j, "got", c[i, j], "want", d)
            j += skip if j + skip < c.cols - 20 else 1


def check[dtype: DType](m: Int, n: Int, k: Int) raises:
    var a = Matrix[dtype](m, k)
    var b = Matrix[dtype](k, n)
    fill(a, 1 + m)
    fill(b, 7 + n)
    for workers in range(1, 5):
        var c = Matrix[dtype](m, n, fill=nan[dtype]())
        wide_stream_gemm(c, a, b, workers)
        close(c, a, b, String(dtype, " ", m, "x", n, "x", k, " workers=", workers, " "))
    var c = Matrix[dtype](m, n, fill=nan[dtype]())
    matmul_dispatch(c, a, b)
    close(c, a, b, String(dtype, " ", m, "x", n, "x", k, " dispatch "))


def check_special[dtype: DType]() raises:
    """An inf and a NaN reach their own elements of C and no others."""
    for workers in [1, 4]:
        var a = Matrix[dtype](3, 200, fill=Scalar[dtype](1))
        var b = Matrix[dtype](200, 333, fill=Scalar[dtype](0.5))
        var c = Matrix[dtype](3, 333)
        a[1, 199] = nan[dtype]()
        b[0, 332] = inf[dtype]()
        wide_stream_gemm(c, a, b, workers)
        for i in range(3):
            for j in range(333):
                if i == 1:
                    if not isnan(c[i, j]):
                        raise Error("lost a NaN at", i, j)
                elif c[i, j] != (inf[dtype]() if j == 332 else Scalar[dtype](100)):
                    raise Error("wrong next to an inf or a NaN at", i, j, "got", c[i, j])


def limits[dtype: DType](shapes: List[Tuple[Int, Int, Int, Int]]) raises:
    """Shapes the dispatch gives to this kernel on so many cores: cores, rows,
    columns, K."""
    for s in shapes:
        if not wide_stream_ok[dtype](s[1], s[2], s[3], s[0]):
            raise Error("not a shape for this kernel", s[1], s[2], s[3])
        check[dtype](s[1], s[2], s[3])


def suite[dtype: DType]() raises:
    # Part vectors and tiles of every height, short last groups of K, fewer steps of
    # K than threads.
    var ns = [1, 15, 16, 17, 100, 128, 129, 255, 400]
    var ks = [1, 7, 8, 23, 24, 25, 35, 36, 60, 100, 201]
    for m in range(1, 21):
        for d in range(3):
            check[dtype](m, ns[(m + 4 * d) % len(ns)], ks[(3 * m + d) % len(ks)])
    # C in several blocks of columns.
    check[dtype](5, 13500, 30)
    check[dtype](20, 7001, 26)
    check_special[dtype]()
    print("  ", dtype, "| OK")


def main() raises:
    if simd_width_of[DType.float32]() != 16:
        print("SKIP: no AVX-512")
        return
    print("=== f16 and bf16, a few rows over a large B ===")
    suite[DType.float16]()
    suite[DType.bfloat16]()
    limits[DType.float16]([
        (1, 2, 1500, 192), (1, 4, 128, 4400), (1, 9, 240, 3060), (1, 12, 701, 1050),
        (4, 5, 640, 4001), (4, 9, 1401, 2560), (4, 12, 2560, 2001), (4, 20, 2401, 8540),
    ])
    limits[DType.bfloat16]([
        (1, 2, 1000, 740), (1, 3, 129, 11910), (1, 4, 701, 2120), (1, 5, 1501, 1000), (1, 6, 1501, 1920),
        (4, 2, 128, 23601), (4, 3, 501, 6650), (4, 4, 801, 3850), (4, 6, 2049, 10001),
    ])
    # Shapes that lost against other kernels stay out.
    for s in [(1, 12, 192, 11706), (1, 3, 145, 504), (4, 5, 100000, 32), (4, 9, 15000, 250), (4, 1, 4000, 4000), (3, 4, 4000, 4000)]:
        if wide_stream_ok[DType.float16](s[1], s[2], s[3], s[0]):
            raise Error("this kernel is not for", s[1], s[2], s[3])
    for s in [(1, 9, 5551, 252), (4, 5, 3904, 4320), (4, 3, 8000, 420)]:
        if wide_stream_ok[DType.bfloat16](s[1], s[2], s[3], s[0]):
            raise Error("this kernel is not for", s[1], s[2], s[3])
    print("  the ends of the limits | OK")
    print("ALL OK")
