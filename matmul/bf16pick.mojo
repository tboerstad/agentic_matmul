"""Small bf16 products on an AMX part: which kernel to run on one core.

Four kernels compete below about 2^20 multiply-adds, and each leads somewhere:
the AVX-512 routes, the main tile sweep (matmul/amx.mojo), the row split on one
thread (matmul/bf16rows.mojo) and the kernel for few rows (matmul/bf16few.mojo).
Limits on M, N and K one by one miss the places where partly filled tiles tip
the balance, so this estimates the time of a kernel from the work it does.

`bf16_four_try` does the same for four threads from 2^20 to 2^22.
"""
from std.math import ceildiv

from matmul.amx import _amx_geometry_bf16, amx_bf16_gemm, amx_bf16_gemm_geo, amx_few_rows_ks, amx_note_awake
from matmul.bf16few import bf16_few_gemm
from matmul.bf16rows import bf16_rows_cost, bf16_rows_gemm
from matmul.cpu_cache import physical_cores
from matmul.fork_join import pool_ready, sole_begin, sole_end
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
    up to 48 rows, 366 for AVX-512). Picking by them took 1.006x of the faster
    of the two on average (678 shapes, 12 of them 1.12-1.6x). There the kernel
    for few rows leads the two other tile kernels or is level with them (386
    shapes, 1.10x behind at worst)."""
    var at = ceildiv(m, 16)
    var nt = ceildiv(n, 16)
    var steps = ceildiv(k, 32)
    var products = at * nt * steps
    var packed = nt * steps
    var c_rows = m * ceildiv(n, 32)
    # Fitted where AVX-512 takes less than twice as long as the tiles.
    var avx = 6705 + 19 * m * nt * k + 90 * m * nt + 7 * m * k + 34 * k * nt + 34 * m + 42 * k
    if m <= 48:
        var few: Int
        if at == 1:
            few = 4500 + 1000 * (products + packed) + 1590 * ceildiv(nt, 4) + 1310 * steps + 219 * c_rows
        elif at == 2:
            few = 3300 + 1480 * products + 740 * packed + 3840 * ceildiv(nt, 3) + 910 * steps + 125 * c_rows
        else:
            few = 3600 + 1580 * products + 530 * packed + 750 * steps + 205 * c_rows
        return (PICK_FEW if few < avx else PICK_AVX, avx - few)
    # The row split leads the main sweep by 1.3x (1196 random shapes from 49
    # rows and 17 columns) except on a large C at one K step, up to 1.7x behind
    # (59x2189x8), and on a narrow N once 32 rows of A at the whole K crowd the
    # L1, up to 2.1x behind (409x6x424). With this rule the worst was 1.19x.
    # From K 192 the sweep leads on few whole tiles too: it reads A where it
    # lies, and the row split copies it. One core, separate processes: N = 32
    # 1.1-1.45x (128x32x256 1.45x), 17 to 31 columns 1.0-1.35x, 33 to 64
    # columns at K 256 1.1-1.16x. Ragged rows under 96 lose (60x28x280 0.82x).
    var deep = k >= 192 and n <= 64 and (
        (n == 32 and (m >= 96 or m % 16 == 0))
        or (n < 32 and k >= 224 and m >= 96)
        or (k >= 256 and m % 16 == 0)
    )
    if (k <= 32 and n > 96 and m * n >= 24000) or (k > 300 and n <= 48) or deep:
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
    # On whole tiles of M, N and K the sweep reads both A and B with fewer copies.
    # 32 and 64 columns, one core, two machines: 0.93x of the time from 128 rows
    # (20 shapes, 128x32x128 1.07 and 0.79) and 0.87x at K 160 (12 shapes). Fewer
    # rows at a short K lose (64x32x96 1.4x), wider N was level.
    if n <= 64 and (n | k) % 32 == 0 and m % 16 == 0 and ((m >= 128 and k >= 64) or (m >= 64 and k >= 160)):
        return (PICK_SWEEP if rows < avx else PICK_AVX, avx - rows)
    return (PICK_ROWS if rows < avx else PICK_AVX, avx - rows)


@always_inline
def bf16_four_range(m: Int, n: Int, k: Int) -> Bool:
    """The products `bf16_four_try` decides about, K within the range of its
    fits. A deep K over few rows has a kernel of its own (`amx_few_rows_ks`), and
    under K 12 AVX-512 leads on a wide N (90x1500x8 0.72x in loops)."""
    var work = m * n * k
    return (
        work >= (1 << 20) and work < (1 << 22) and m > 48 and n >= 4
        and k >= 6 and k <= 2500 and k % 32 != 0 and (k >= 12 or n <= 7 * m)
        and physical_cores() == 4 and amx_few_rows_ks(m, n, k) == 0
    )


def _sweep_four(m: Int, n: Int, k: Int) -> Int:
    """The main sweep on four threads, for a K that is not a multiple of 32."""
    var at = ceildiv(m, 16)
    var nt = ceildiv(n, 16)
    var steps = ceildiv(k, 32)
    if n <= 16:
        return 196125 + 562 * at * steps + 110 * m + 356 * k
    # From 97 rows N = 32 splits its rows (`_amx_few_columns_split_m`): a fit to
    # 107 more shapes, lowered by 0.9 since the host ran that much slower than
    # for the others. Up to K 416 the older weights picked level or better (12
    # shapes); past it this reads 1.2-1.5x of them right after an f32 300^3
    # call (6 shapes).
    if n == 32 and m > 96 and m < 512 and k > 416:
        return 255000 + 1060 * at * steps
    if n == 32:
        if m < 512:
            return 174759 + 2882 * at * steps + 284 * m
        return 273695 + 777 * at * steps + 64 * m + 124 * k
    var products = at * nt * steps
    var b_rows = k * ceildiv(n, 32)
    if n % 32 != 0:
        return (
            198541 + 355 * products + 2949 * nt * steps + 169 * at * steps + 441 * at * nt
            + 86 * b_rows + 126 * m + 139 * k
        )
    if k < 32:
        return (
            76419 + 446 * products + 946 * nt * steps + 1247 * at * steps + 446 * at * nt
            + 201 * b_rows + 4556 * k
        )
    return 260069 + 486 * products + 637 * at * steps + 44 * at * nt + 165 * k


def _rows_one(m: Int, n: Int, k: Int) -> Int:
    """The row split on one thread, for at least 49 rows."""
    var at = ceildiv(m, 16)
    var nt = ceildiv(n, 16)
    var steps = ceildiv(k, 32)
    var products = at * nt * steps
    var c_rows = m * ceildiv(n, 32)
    var b_rows = k * ceildiv(n, 32)
    if n % 32 == 0:
        return (
            554 * products + 2620 * nt * steps + 1675 * at * steps + 374 * at * nt + 128 * c_rows
            + 50 * b_rows + 16 * m + 177 * k
        )
    return (
        717 * products + 2153 * nt * steps + 838 * at * steps + 424 * at * nt + 148 * c_rows
        + 44 * b_rows + 43 * m + 357 * k
    )


def _rows_four(m: Int, n: Int, k: Int) -> Int:
    """The row split on four threads. M counts as the rows of the busiest
    thread: they are handed out 32 at a time, or 16 where that leaves a thread
    without any."""
    var height = 32 if ceildiv(m, 32) >= 4 else 16
    var most = min(m, ceildiv(ceildiv(m, height), 4) * height)
    var at = ceildiv(most, 16)
    var nt = ceildiv(n, 16)
    var steps = ceildiv(k, 32)
    var products = at * nt * steps
    var c_rows = m * ceildiv(n, 32)
    var b_rows = k * ceildiv(n, 32)
    if n <= 16:
        return 119272 + 3252 * at * steps + 4683 * steps + 7006 * at + 8 * m + 214 * k
    if n % 32 == 0:
        return 170795 + 339 * products + 2445 * nt * steps + 3486 * at * steps + 81 * c_rows + 114 * b_rows + 27 * k
    return 179161 + 240 * products + 2143 * nt * steps + 2612 * at * steps + 109 * c_rows + 147 * b_rows + 91 * k


@no_inline
def bf16_four_try(mut c: Matrix[_BF], a: Matrix[_BF], b: Matrix[_BF]) -> Bool:
    """C = A * B on four threads, for a product in `bf16_four_range` while the
    pool is up, on the main sweep or the row split by the shorter estimate.
    False, with nothing done, when the row split on one thread is estimated to
    take less than 1.3x as long, when the helpers are not up, or when another
    thread multiplies at the same time (`sole_begin`). The caller guarantees
    AMX-BF16 (`amx_usable`).

    The weights, in 1/100 ns, are least squares fits to 890 shapes in loops on
    Emerald Rapids (M 49-1500, N 5-3000, K 6-2500), taken over up to 2^23
    multiply-adds. Before this, only a loop of such products or a call right
    after another AMX call ran on more than one thread. Against that, 4 cores,
    60 shapes outside the fits, separate processes: 1.3x right after an f32
    300^3 call, level in loops and 4 ms apart. Below 2^20 one thread is level, from 2^22 the sweep threads by
    itself, and at a K of whole tiles this read level or lost (0.85x under 2^21
    after the f32 call)."""
    var m = a.rows
    var n = b.cols
    var k = a.cols
    var sweep = _sweep_four(m, n, k)
    var rows = _rows_four(m, n, k)
    # On two row blocks and whole tiles of N the sweep beat the row split at any
    # K (1.0-1.8x, 15 of 16 shapes), more than the fits say.
    if m <= 64 and n % 32 == 0:
        rows = Int.MAX
    if 10 * _rows_one(m, n, k) < 13 * min(sweep, rows):
        return False
    if not pool_ready(4):
        return False
    if not sole_begin():
        sole_end()
        return False
    if rows < sweep:
        bf16_rows_gemm(c, a, b, 4)
    else:
        # `amx_bf16_gemm` would mostly stay on one thread here.
        var g = _amx_geometry_bf16(m, k, n, True, True)
        amx_bf16_gemm_geo(c, a, b, g[0], g[1], g[2], 4, g[3], g[4])
    sole_end()
    amx_note_awake()
    return True


def bf16_pick_gemm(mut c: Matrix[_BF], a: Matrix[_BF], b: Matrix[_BF], pick: Int):
    """C = A * B on the tile kernel `pick` names (not PICK_AVX). The caller
    guarantees AMX-BF16 (`amx_bf16_usable`)."""
    if pick == PICK_FEW:
        bf16_few_gemm(c, a, b, 1)
    elif pick == PICK_ROWS:
        bf16_rows_gemm(c, a, b, 1)
    else:
        amx_bf16_gemm(c, a, b)
