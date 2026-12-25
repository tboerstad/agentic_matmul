# Correctness of the copy-as-you-go tiles (matmul/packtile.mojo) in f32 and
# f64: both entry points called directly on every row-block height and ragged column
# tile, over one and several K chunks. Run from the repo root:
# mojo -I . tests/test_packtile.mojo
from matmul import Matrix
from matmul.packtile import pack_tile_gemm, pack_tile_split_gemm
from std.math import abs


def fill[dtype: DType](mut m: Matrix[dtype], seed: Int):
    var s = UInt64(seed * 2654435761 + 12345)
    for i in range(m.rows * m.cols):
        s = s * 6364136223846793005 + 1442695040888963407
        m.data[i] = Scalar[dtype](Float64(Int((s >> 33) % 2001) - 1000) * 0.001)


def check[dtype: DType](m: Int, n: Int, k: Int) raises:
    """The kernel against a naive f64 sum, C full of junk first."""
    var a = Matrix[dtype](m, k)
    var b = Matrix[dtype](k, n)
    fill(a, 1)
    fill(b, 2)
    var want = Matrix[DType.float64](m, n)
    for i in range(m):
        for p in range(k):
            var x = Float64(a[i, p])
            for j in range(n):
                want.data[i * n + j] += x * Float64(b[p, j])
    var tol = (1e-6 if dtype == DType.float32 else 1e-14) * Float64(k + 16)
    # On the calling core, then split with 1, 2 and 4 bands of rows.
    for way in range(4):
        var c = Matrix[dtype](m, n, fill=Scalar[dtype](1e30))
        if way == 0:
            pack_tile_gemm(c, a, b)
        else:
            pack_tile_split_gemm(c, a, b, 1 << (way - 1))
        for i in range(m * n):
            # Written so that a NaN fails too.
            if not (abs(Float64(c.data[i]) - want.data[i]) <= tol):
                print("  way", way, "M=", m, "N=", n, "K=", k, "at", i)
                raise Error("mismatch")


def run[dtype: DType]() raises:
    for m in range(1, 40):
        for n in range(1, 70, 3):
            check[dtype](m, n, 9)
        check[dtype](m, 53, 201)
    var ks: List[Int] = [1, 2, 8, 199, 200, 201, 400, 401, 730]
    for k in ks:
        check[dtype](29, 47, k)
        check[dtype](101, 96, k)
    # B past the L2: the next tile is fetched ahead (or the next
    # K chunk, where the cores split C), in both chunk sizes of K.
    check[dtype](31, 1003, 601)
    check[dtype](43, 1001, 603)
    print("  ", dtype, "OK")


def main() raises:
    run[DType.float32]()
    run[DType.float64]()
    print("All pack-tile checks passed.")
