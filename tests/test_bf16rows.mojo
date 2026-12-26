# The row-split bf16 AMX kernel (matmul/bf16rows.mojo), called directly so it
# runs whatever the pool state and the dispatch gate say. Needs AMX-BF16;
# elsewhere it prints SKIP.
#
# The operands are small integers whose dot products an f32 holds exactly, so
# C must be the exact sum rounded once to bf16, bit for bit.
#
# Run from the repo root: mojo -I . tests/test_bf16rows.mojo
from matmul import Matrix, matmul_dispatch, matmul_prepacked, pack_b
from matmul.amx import amx_bf16_usable
from matmul.bf16rows import bf16_rows_gemm
from std.math import isfinite, isnan
from std.utils.numerics import inf, nan


def fill(mut m: Matrix[DType.bfloat16], seed: Int):
    var s = UInt64(seed * 2654435761 + 12345)
    for i in range(m.rows * m.cols):
        s = s * 6364136223846793005 + 1442695040888963407
        m.data[i] = BFloat16(Float32(Int((s >> 33) % 201) - 100))


def check(m: Int, n: Int, k: Int, workers: Int) raises:
    var a = Matrix[DType.bfloat16](m, k)
    var b = Matrix[DType.bfloat16](k, n)
    var c = Matrix[DType.bfloat16](m, n, fill=nan[DType.bfloat16]())
    fill(a, 1 + m)
    fill(b, 7 + n)
    bf16_rows_gemm(c, a, b, workers)
    for i in range(m):
        for j in range(n):
            var dot = Float32(0)
            for p in range(k):
                dot += Float32(a[i, p]) * Float32(b[p, j])
            if not (c[i, j] == BFloat16(dot)):
                raise Error("wrong at", i, j, "of", m, n, k, "workers", workers)
    # The same from a prepacked B.
    var pb = pack_b(b)
    var c2 = Matrix[DType.bfloat16](m, n, fill=nan[DType.bfloat16]())
    bf16_rows_gemm(c2, a, pb.stub, workers, Int(pb.buf), pb.tile_elems * 2)
    for i in range(m):
        for j in range(n):
            if c2[i, j] != c[i, j]:
                raise Error("prepacked differs at", i, j, "of", m, n, k)
    print("  M=", m, "N=", n, "K=", k, "workers", workers, "| OK")


def check_special(v: BFloat16) raises:
    """One inf or NaN in A or B reaches its row or column of C, and nothing
    else."""
    for in_a in [True, False]:
        var a = Matrix[DType.bfloat16](130, 97, fill=BFloat16(1))
        var b = Matrix[DType.bfloat16](97, 131, fill=BFloat16(0.5))
        var c = Matrix[DType.bfloat16](130, 131)
        if in_a:
            a[129, 96] = v
        else:
            b[96, 130] = v
        bf16_rows_gemm(c, a, b, 4)
        for i in range(130):
            for j in range(131):
                var hit = i == 129 if in_a else j == 130
                var x = c[i, j]
                if not hit and x != BFloat16(48.5):
                    raise Error("a special value leaked to", i, j)
                if hit and (isfinite(x) or (isnan(v) and not isnan(x))):
                    raise Error("a special value was lost at", i, j)


def check_loop(m: Int, n: Int, k: Int) raises:
    """A small product in a loop: the first calls run on one core, the later
    ones wake the pool (`bf16_loop_gemm`). Every call gives the exact result."""
    var a = Matrix[DType.bfloat16](m, k)
    var b = Matrix[DType.bfloat16](k, n)
    fill(a, 1 + m)
    fill(b, 7 + n)
    var want = Matrix[DType.bfloat16](m, n)
    for i in range(m):
        for j in range(n):
            var dot = Float32(0)
            for p in range(k):
                dot += Float32(a[i, p]) * Float32(b[p, j])
            want[i, j] = BFloat16(dot)
    var cs = List[Matrix[DType.bfloat16]]()
    for _ in range(300):
        cs.append(Matrix[DType.bfloat16](m, n, fill=nan[DType.bfloat16]()))
    # Checked after the loop, whose calls have to follow each other closely.
    for x in range(300):
        matmul_dispatch(cs[x], a, b)
    for x in range(300):
        for i in range(m * n):
            if not (cs[x].data[i] == want.data[i]):
                raise Error("wrong in call", x, "of a loop of", m, n, k)
    var pb = pack_b(b)
    for x in range(300):
        matmul_prepacked(cs[x], a, pb)
    for i in range(m * n):
        if not (cs[299].data[i] == want.data[i]):
            raise Error("wrong prepacked, in a loop of", m, n, k)
    print("  loop M=", m, "N=", n, "K=", k, "| OK")


def main() raises:
    if not amx_bf16_usable():
        print("SKIP: no AMX-BF16")
        return
    print("=== bf16 row split on AMX tiles ===")
    var ms = [1, 16, 17, 32, 33, 64, 100, 131, 49, 260]
    var ns = [1, 15, 32, 16, 65, 64, 37, 129, 200, 48]
    var ks = [1, 31, 32, 64, 65, 97, 161, 257, 300, 513]
    for i in range(len(ms)):
        for w in [1, 2, 3, 4]:
            check(ms[i], ns[i], ks[i], w)
            check(ms[i], ns[(i + 3) % 10], ks[(i + 7) % 10], w)
    # Short K and narrow N, on as many blocks as workers and more.
    check(391, 33, 50, 4)
    check(544, 128, 16, 4)
    check(97, 575, 17, 4)
    # 16-row blocks: a last block of one row, and one block for each worker.
    check(49, 90, 70, 4)
    check(64, 45, 101, 4)
    check(33, 150, 40, 3)
    # The row split, the column split of the sweep, and one that stays serial.
    check_loop(200, 100, 30)
    check_loop(128, 128, 128)
    check_loop(48, 128, 176)
    check_loop(56, 126, 176)
    check_loop(28, 986, 54)
    check_loop(12, 416, 200)
    check_loop(400, 17, 130)
    check_loop(53, 181, 180)
    check_loop(82, 211, 171)
    # K under 16, from the tiles of one core to a loop on all, and few columns.
    check_loop(60, 50, 13)
    check_loop(139, 197, 8)
    check_loop(150, 97, 15)
    check_loop(700, 333, 11)
    check_loop(28, 90, 12)
    check_loop(645, 13, 40)
    check_loop(1100, 7, 90)
    check_loop(40, 30, 21)
    # The kernels `bf16_pick` chooses between, at short and ragged sizes.
    check_loop(2, 77, 41)
    check_loop(14, 46, 51)
    check_loop(30, 95, 5)
    check_loop(47, 18, 181)
    check_loop(43, 4, 85)
    check_loop(33, 260, 8)
    check_loop(81, 5, 43)
    check_loop(50, 24, 55)
    check_loop(143, 19, 4)
    check_loop(230, 147, 4)
    check_loop(201, 127, 19)
    check_loop(56, 9, 484)
    check_loop(49, 40, 333)
    check_loop(776, 97, 9)
    check_loop(180, 50, 40)
    # K under 16 over a larger C, on the main sweep (`bf16_short_sweep_ok`).
    check_loop(90, 800, 13)
    check_loop(400, 460, 12)
    check_loop(40, 600, 9)
    # 2^20 to 2^22 on four threads (`bf16_four_try`): the row split and the
    # sweep, ragged, on whole tiles of N, and with N under 17.
    check_loop(449, 523, 10)
    check_loop(747, 288, 12)
    check_loop(66, 480, 108)
    check_loop(71, 1286, 36)
    check_loop(612, 6, 597)
    check_loop(682, 32, 133)
    check_loop(235, 168, 100)
    # The sweep split by rows at a short K (`_amx_split_m_short`).
    check_loop(232, 864, 16)
    check_loop(390, 1088, 30)
    check_loop(134, 1376, 17)
    # K 5 to 7 on tiles (`_bf16_shallow_ok`).
    check_loop(904, 1031, 7)
    check_loop(1900, 416, 6)
    check_loop(1100, 800, 5)
    # 17 to 42 rows on the few-row kernel (`_idle_threads`).
    check_loop(21, 1264, 101)
    check_loop(30, 118, 740)
    check_loop(33, 253, 249)
    for v in [inf[DType.bfloat16](), -inf[DType.bfloat16](), nan[DType.bfloat16]()]:
        check_special(v)
    print("  inf and NaN | OK")
    # The library declares `__errno_location` (`amx_loop`), as `open` does:
    # another signature for it would not build here.
    with open("/dev/null", "r") as f:
        _ = f.read()
    print("ALL OK")
