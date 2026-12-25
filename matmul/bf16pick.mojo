"""Small bf16 products on an AMX part: which kernel to run on one core.

Four kernels compete below about 2^20 multiply-adds, and each leads somewhere:
the AVX-512 routes, the main tile sweep (matmul/amx.mojo), the row split on one
thread (matmul/bf16rows.mojo) and the kernel for few rows (matmul/bf16few.mojo).
Limits on M, N and K one by one miss the places where partly filled tiles tip
the balance, so this estimates the time of a kernel from the work it does.
"""
from std.math import ceildiv

from matmul.amx import amx_bf16_gemm
from matmul.bf16few import bf16_few_gemm
from matmul.bf16rows import bf16_rows_cost, bf16_rows_gemm
from matmul.cpu_cache import physical_cores
from matmul.matrix import Matrix

comptime _BF = DType.bfloat16

comptime PICK_AVX = 0
comptime PICK_SWEEP = 1
comptime PICK_ROWS = 2
comptime PICK_FEW = 3


@always_inline
def bf16_pick_range(m: Int, n: Int, k: Int) -> Bool:
    """The products `bf16_pick` decides about: one core is the right number for
    them, and they are large enough for a tile kernel to win. On several cores
    AVX-512 threads from 2^19, and up to 48 rows the few-row kernel threads
    once B is large (`_few_threads`)."""
    var work = m * n * k
    if work < 6000 or work > (1 << 20) or m < 2 or n < 4 or k < 4:
        return False
    if physical_cores() == 1:
        return True
    if work >= (1 << 19):
        return False
    return m > 48 or n * k * (1 + ceildiv(m, 16)) < (3 << 15)


def bf16_pick(m: Int, n: Int, k: Int) -> Tuple[Int, Int]:
    """The kernel with the shortest estimated time for one bf16 product on one
    core with the tile unit awake, one of the PICK values, and how much less
    than on AVX-512 that is, in 1/100 ns.

    Each estimate is a sum over what the kernel does: tile products, tiles of B
    packed, tiles of C, rows of C converted, tiles of A copied, and a fixed
    part. The weights, in 1/100 ns, are least squares fits to random shapes in
    loops on one Emerald Rapids core (1140 with M 2-800, N 4-2500, K 4-1200 for
    AVX-512 and up to 48 rows). There the kernel for few rows leads the two
    other tile kernels or is level with them (386 shapes, 1.10x behind at
    worst)."""
    var at = ceildiv(m, 16)
    var nt = ceildiv(n, 16)
    var steps = ceildiv(k, 32)
    var products = at * nt * steps
    var packed = nt * steps
    var c_rows = m * ceildiv(n, 32)
    # 0.92 of the fit: where the two are level AVX-512 is the better choice,
    # since it does not depend on the state of the tile unit.
    var avx = (
        5780 + (182 * m * n * k + 221 * m * nt * k) // 100
        + 72 * m * nt + 27 * m * k + 36 * k * nt + 125 * m
    )
    if m <= 48:
        # Writing a large C dominates at a K this short: 42x1180x6 0.87x and
        # 15x1562x6 0.86x on tiles.
        if k < 7 and m * n >= 20000:
            return (PICK_AVX, 0)
        var few: Int
        if at == 1:
            few = 4500 + 1000 * (products + packed) + 1590 * ceildiv(nt, 4) + 1310 * steps + 219 * c_rows
        elif at == 2:
            few = 3300 + 1480 * products + 740 * packed + 3840 * ceildiv(nt, 3) + 910 * steps + 125 * c_rows
        else:
            few = 3600 + 1580 * products + 530 * packed + 750 * steps + 205 * c_rows
        return (PICK_FEW if few < avx else PICK_AVX, avx - few)
    # At a K of 4 or 5 the estimates are too rough: 143x19x4 to 115x118x4
    # 1.05-1.56x on tiles, 587x13x4 and 61x450x4 0.7-0.8x.
    if k < 6 and (n <= 16 or n >= 200):
        return (PICK_AVX, 0)
    # The row split leads the main sweep by 1.3x (1196 random shapes from 49
    # rows and 17 columns) except on a large C at one K step, up to 1.7x behind
    # (59x2189x8), and on a narrow N once 32 rows of A at the whole K crowd the
    # L1, up to 2.1x behind (409x6x424). With this rule the worst was 1.19x.
    if (k <= 32 and n > 96 and m * n >= 24000) or (k > 300 and n <= 48):
        var sweep: Int
        if nt == 1:
            sweep = 59000 + 2046 * at * steps + 242 * m + 250 * k
        else:
            sweep = (
                57000 + 667 * products + 385 * packed + 2183 * at * nt + 2258 * at * steps
                + 333 * k * ceildiv(n, 32)
            )
        return (PICK_SWEEP if sweep < avx else PICK_AVX, avx - sweep)
    var rows = bf16_rows_cost(m, n, k)
    return (PICK_ROWS if rows < avx else PICK_AVX, avx - rows)


def bf16_pick_gemm(mut c: Matrix[_BF], a: Matrix[_BF], b: Matrix[_BF], pick: Int):
    """C = A * B on the tile kernel `pick` names (not PICK_AVX). The caller
    guarantees AMX-BF16 (`amx_bf16_usable`)."""
    if pick == PICK_FEW:
        bf16_few_gemm(c, a, b, 1)
    elif pick == PICK_ROWS:
        bf16_rows_gemm(c, a, b, 1)
    else:
        amx_bf16_gemm(c, a, b)
