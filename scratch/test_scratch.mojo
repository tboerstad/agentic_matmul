# Correctness check for the scratch kernels.
#
# Every kernel runs on its own shape and on a few odd-sized shapes that hit
# its row, column and K tails, its multi-K-block path and its short-K slices.
# Each result is compared with a naive float64 reference over the same
# (dtype-rounded) inputs and with matmul_dispatch, using the repo's tolerance
# for that dtype:
#
#   f64   max absolute error below 1e-7            (tests/test_dispatch.mojo)
#   f32   max relative error below 1e-4            (tests/test_dtypes.mojo)
#   bf16  max relative error below 0.02            (tests/test_dtypes.mojo)
#
# Relative error is |x - ref| / max(|ref|, 1), as in tests/test_dtypes.mojo.
# C starts full of junk so a kernel that skips part of C fails.
#
# Run from the repo root: mojo -I . scratch/test_scratch.mojo
from matmul import Matrix, matmul_dispatch
from scratch.amx import amx_tiles_granted
from scratch.cases import decode_f64, prefill_f64, sq2048_bf16, sq2048_f64, sq512_f32
from scratch.workspace import Workspace
from std.collections import List
from std.math import abs
from std.utils.numerics import isnan


def fill[dtype: DType](mut m: Matrix[dtype], seed: Int):
    for i in range(m.rows):
        for j in range(m.cols):
            m[i, j] = Scalar[dtype]((i * m.cols + j * 7 + 3) % seed) * 0.1 - 0.5


def reference[dtype: DType](a: Matrix[dtype], b: Matrix[dtype]) -> List[Float64]:
    """Naive float64 C = A * B over the stored (already rounded) inputs. Each
    C element is the plain sum over k in increasing order. The loops run row
    of A, then k, then column so B is walked along its rows."""
    var m = a.rows
    var k = a.cols
    var n = b.cols
    var a64 = List[Float64](capacity=m * k)
    for i in range(m * k):
        a64.append(Float64(a.data[i]))
    var b64 = List[Float64](capacity=k * n)
    for i in range(k * n):
        b64.append(Float64(b.data[i]))
    var out = List[Float64](capacity=m * n)
    for _ in range(m * n):
        out.append(0.0)
    var ap = a64.unsafe_ptr()
    var bp = b64.unsafe_ptr()
    var op = out.unsafe_ptr()
    for i in range(m):
        var row = op + i * n
        for p in range(k):
            var aip = ap[i * k + p]
            var brow = bp + p * n
            for j in range(n):
                row[j] = row[j] + aip * brow[j]
    return out^


def worst[dtype: DType](c: Matrix[dtype], want: List[Float64], relative: Bool) -> Float64:
    var worst_err = Float64(0)
    for i in range(c.rows * c.cols):
        var e = abs(Float64(c.data[i]) - want[i])
        if relative:
            e = e / max(abs(want[i]), 1.0)
        # A plain `e > worst_err` would let a NaN through.
        if isnan(e) or e > worst_err:
            worst_err = e
    return worst_err


def as_f64[dtype: DType](c: Matrix[dtype]) -> List[Float64]:
    var out = List[Float64](capacity=c.rows * c.cols)
    for i in range(c.rows * c.cols):
        out.append(Float64(c.data[i]))
    return out^


def junk[dtype: DType](mut c: Matrix[dtype]):
    for i in range(c.rows * c.cols):
        c.data[i] = Scalar[dtype](1e30)


def verdict(
    name: String, m: Int, n: Int, k: Int, e_ref: Float64, e_disp: Float64, tol: Float64
) raises:
    var ok = e_ref < tol and e_disp < tol
    print(
        "  ", name, "M=", m, "N=", n, "K=", k,
        "| vs naive", e_ref, "| vs dispatch", e_disp,
        "| tol", tol, "|", "OK" if ok else "FAIL",
    )
    if not ok:
        raise Error("mismatch")


# which: 0 prefill kernel, 1 decode kernel, 2 sq2048 kernel.
def check_f64(which: Int, m: Int, n: Int, k: Int, mut ws: Workspace) raises:
    var a = Matrix(m, k)
    var b = Matrix(k, n)
    var c = Matrix(m, n)
    var d = Matrix(m, n)
    fill(a, 17)
    fill(b, 13)
    junk(c)
    var name = String("prefill-f64 ")
    if which == 0:
        prefill_f64(c, a, b, ws)
    elif which == 1:
        name = "decode-f64  "
        decode_f64(c, a, b, ws)
    else:
        name = "sq2048-f64  "
        sq2048_f64(c, a, b, ws)
    matmul_dispatch(d, a, b)
    verdict(
        name, m, n, k,
        worst(c, reference(a, b), False), worst(c, as_f64(d), False), 1e-7,
    )


def check_f32(m: Int, n: Int, k: Int, mut ws: Workspace) raises:
    var a = Matrix[DType.float32](m, k)
    var b = Matrix[DType.float32](k, n)
    var c = Matrix[DType.float32](m, n)
    var d = Matrix[DType.float32](m, n)
    fill(a, 17)
    fill(b, 13)
    junk(c)
    sq512_f32(c, a, b, ws)
    matmul_dispatch(d, a, b)
    verdict(
        "sq512-f32   ", m, n, k,
        worst(c, reference(a, b), True), worst(c, as_f64(d), True), 1e-4,
    )


def check_bf16(m: Int, n: Int, k: Int, mut ws: Workspace) raises:
    var a = Matrix[DType.bfloat16](m, k)
    var b = Matrix[DType.bfloat16](k, n)
    var c = Matrix[DType.bfloat16](m, n)
    var d = Matrix[DType.bfloat16](m, n)
    fill(a, 17)
    fill(b, 13)
    junk(c)
    sq2048_bf16(c, a, b, ws)
    matmul_dispatch(d, a, b)
    verdict(
        "sq2048-bf16 ", m, n, k,
        worst(c, reference(a, b), True), worst(c, as_f64(d), True), 0.02,
    )


def main() raises:
    var ws = Workspace()
    print("=== scratch kernels vs naive f64 reference and matmul_dispatch ===")

    print("prefill kernel: K split, tile 5x(5Z), ku=2, kc=512, nc=80")
    check_f64(0, 96, 11008, 2048, ws)   # its own shape
    check_f64(0, 97, 1003, 515, ws)     # 2-row tail, 3 scalar columns, ragged K slices
    check_f64(0, 13, 130, 4100, ws)     # three K blocks per worker
    check_f64(0, 11, 333, 1100, ws)     # slices shorter than kc, 1-row tail
    check_f64(0, 5, 40, 1, ws)          # K = 1: a single worker
    check_f64(0, 3, 7, 9, ws)           # smaller than one tile

    print("decode kernel: K split, tile 1x(15Z), ku=1, kc=512, nc=240")
    check_f64(1, 1, 11008, 2048, ws)    # its own shape
    check_f64(1, 1, 11007, 2047, ws)    # ragged N and K
    check_f64(1, 1, 1000, 4500, ws)     # three K blocks per worker
    check_f64(1, 3, 250, 300, ws)       # more than one row
    check_f64(1, 1, 119, 5, ws)         # narrower than one tile, K < workers
    check_f64(1, 1, 1, 1, ws)

    print("sq2048 kernel: N split, tile 6x(4Z), ku=4, kc=1024, nc=128, shared packed A, packed B")
    check_f64(2, 2048, 2048, 2048, ws)  # its own shape
    check_f64(2, 301, 259, 1500, ws)    # 1-row tail, 3-column panel, two K blocks
    check_f64(2, 65, 129, 1025, ws)     # 5-row tail, 1-column chunk, 1-deep K block
    check_f64(2, 100, 1000, 100, ws)    # ragged chunk split across workers
    check_f64(2, 6, 32, 2048, ws)       # exactly one tile
    check_f64(2, 7, 33, 5, ws)
    check_f64(2, 1, 1, 1, ws)

    print("sq512-f32 kernel: N split, tile 6x(4Z), ku=4, kc=128, nc=64, A in place, packed B")
    check_f32(512, 512, 512, ws)        # its own shape
    check_f32(513, 511, 257, ws)        # 3-row tail, 63-column panel, 1-deep K block
    check_f32(37, 200, 1000, ws)        # eight K blocks
    check_f32(100, 65, 130, ws)         # 1-column chunk
    check_f32(3, 3, 3, ws)

    if amx_tiles_granted():
        print("sq2048-bf16 kernel: AMX 32x32 tile grid, kc=2048, nc=192, A in place, packed B groups")
        check_bf16(2048, 2048, 2048, ws)    # its own shape
        check_bf16(65, 1000, 333, ws)       # 1-row block, 8-column panel, 13-deep K step
        check_bf16(300, 300, 2100, ws)      # two K blocks through the f32 stage
        check_bf16(50, 70, 4133, ws)        # three K blocks, ragged everything
        check_bf16(33, 47, 51, ws)
        check_bf16(16, 16, 32, ws)          # exactly one 16x16 tile
        check_bf16(1, 1, 1, ws)
    else:
        print("sq2048-bf16 kernel: skipped, no AMX tile state on this machine")

    print("all passed")
