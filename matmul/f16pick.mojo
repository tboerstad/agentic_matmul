"""Small and mid f16 products on a part with AMX-BF16 only: which kernel to run.

Up to three kernels compete: the AVX-512 routes, which widen f16 to f32, the
split of f16 into two bf16 parts on tiles (matmul/hilo.mojo) and the same for
few rows (matmul/hilofew.mojo). As in matmul/bf16pick.mojo, this estimates the
time of each from the work it does and takes the shortest.

The weights, in 1/100 ns, are least squares fits to random shapes in loops on
Emerald Rapids: 934 of 2^12 to 2^21 multiply-adds on one core and 1230 of 2^14
to 2^22 on four. Taking the shortest estimate came within 0.6% of the best
kernel on one core and within 2.1% on four (geometric means), where the limits
on M, N and K before it were 4.7% and 4.5% behind (510 and 500 shapes). Where N
is a multiple of 32 it is 0.8% and 3.0% (229 shapes).
"""
from std.math import ceildiv

from matmul.amx import amx_awake, amx_note_awake
from matmul.cpu_cache import physical_cores
from matmul.hilo import f16_hilo_gemm
from matmul.hiloring import f16_ring_ok, f16_ring_run
from matmul.hilofew import f16_few_gemm
from matmul.matrix import Matrix

comptime _F16 = DType.float16


@fieldwise_init
struct F16Pick(ImplicitlyCopyable, Movable):
    """What `f16_pick` found."""

    var tiles: Bool
    """Whether a tile kernel has the shortest estimate."""
    var few: Bool
    """The tile kernel for few rows leads the other one."""
    var workers: Int
    """How many threads it runs on."""
    var gain: Int
    """How much sooner than AVX-512 it finishes, in 1/100 ns."""


@always_inline
def f16_pick_range(m: Int, n: Int, k: Int) -> Bool:
    """The products `f16_pick` has estimates for. There are none for other
    core counts than one and four."""
    var work = m * n * k
    if work < (1 << 13) or work > (1 << 22) or m < 2 or n < 2 or k < 4:
        return False
    var cores = physical_cores()
    if cores == 1:
        return work <= (1 << 21)
    return cores == 4 and work >= (1 << 14)


# With N a multiple of 32 the tiles store whole vectors of C and threads can
# split the columns without sharing a line of it. The fits hold hardly any such
# shape, so the estimates are cut to these percentages for them: medians of 229
# more shapes on one core and on four.
comptime _WHOLE_FEW_ONE = 76
comptime _WHOLE_FEW_FOUR = 80
comptime _WHOLE_HILO_ONE = 84
comptime _WHOLE_AVX_ONE = 91

# On four cores, from 2^18 multiply-adds, a tile kernel on one thread has to hold
# up a second time against AVX-512 on four threads. The fits come from kernels
# taking turns within one process, which flatters the tiles. These are the
# kernels' times in percent of their estimates, next to AVX-512, by force in a
# process of their own, in loops (76 random and round shapes, Emerald Rapids).
# Without them 32x64x512, 128x64x128 and 64x64x128 ran at 0.4-0.7x of AVX-512.
# A tile kernel on four threads keeps its place: raising those estimates as well
# was right on one machine and wrong on another of the same model, since the tile
# unit's speed differs between them (129x129x129 1.24x and 0.91x).
comptime _ALONE_HILO_ONE = 140
comptime _ALONE_FEW_ONE = 180
comptime _ALONE_FOUR = 130

# How much more than `amx_awake` asks for f16 has to gain on four cores to wake
# the tile unit, in 1/100 ns. Right after an f32 300^3 call shapes with an
# estimated gain up to 1.2 us read 0.66-0.82x (17x64x391, 6x128x488,
# 1983x20x29), those from 1.9 us 1.2-1.9x (13 shapes, 2 of them level).
comptime _FOUR_WAKE = 60_000


def _avx_one(m: Int, n: Int, k: Int) -> Int:
    """AVX-512 on one core."""
    var nt = ceildiv(n, 16)
    if n <= 4 and k >= 32 and m >= (8 if n == 2 else 16):
        # Row dots.
        return 6754 + (125 * m * n * k) // 100 + 78 * m * n + 353 * m + 44 * n * k + 2 * m * k
    var t = 8009 + 19 * m * nt * k + 44 * m * nt + 4 * m * k + 38 * k * nt + 44 * m + 3 * k
    return _WHOLE_AVX_ONE * t // 100 if n % 32 == 0 else t


def _avx_four(m: Int, n: Int, k: Int) -> Int:
    """AVX-512 while four cores are up. The small ones run on one."""
    var work = m * n * k
    var nt = ceildiv(n, 16)
    if n <= 4 and k >= 32 and m >= (8 if n == 2 else 16):
        if work < (1 << 17):
            return _avx_one(m, n, k)
        return 125129 + (41 * work) // 100 + 15 * m * n + 149 * m + 157 * n * k + m * k
    if n <= 16:
        if m * k < 9000 or m < 24:
            return _avx_one(m, n, k)
        return 85765 + 7 * m * k + 102 * m + 204 * k
    var columns = n >= 192 and k >= 24
    if work < (1 << 17) or (m < 32 and work < (1 << 19) and not columns):
        return _avx_one(m, n, k)
    if m >= 32:
        return 109418 + (531 * m * nt * k) // 100 + 8 * m * nt + 88 * k * nt + 94 * m + 62 * k
    # Under 32 rows: C's columns split, up to 2^19 multiply-adds and above.
    if work < (1 << 19):
        return 130634 + (368 * m * nt * k) // 100 + 23 * m * nt + 27 * m * k + 14 * k * nt + 2628 * m + 11 * k
    if columns:
        return 97293 + (503 * m * nt * k) // 100 + 41 * m * nt + 31 * m * k + 17 * k * nt + 362 * m + 26 * k
    return 141691 + (639 * m * nt * k) // 100 + 1692 * m + 218 * k


def _few_one(m: Int, n: Int, k: Int) -> Int:
    """The kernel for up to 48 rows on one thread."""
    var at = ceildiv(m, 16)
    var nt = ceildiv(n, 16)
    var steps = ceildiv(k, 32)
    if at == 1:
        return 17902 + 6936 * nt * steps + 110 * steps + 333 * m * steps + 164 * m * nt
    if at == 2:
        return 16491 + 7808 * nt * steps + 1307 * steps + 442 * m * steps + 234 * m * nt
    return 17618 + 8443 * nt * steps + 8926 * steps + 297 * m * steps + 250 * m * nt


def _few_four(m: Int, n: Int, k: Int, split_k: Bool) -> Int:
    """The same on four threads."""
    var at = ceildiv(m, 16)
    var nt = ceildiv(n, 16)
    var steps = ceildiv(k, 32)
    if split_k:
        if at == 1:
            return 167688 + 1664 * nt * steps + 488 * steps + 157 * m * steps + 3093 * m * nt
        if at == 2:
            return 164512 + 2328 * nt * steps + 169 * m * steps + 3006 * m * nt
        return 202641 + 2770 * nt * steps + 118 * m * steps + 2911 * m * nt
    if at == 1:
        return 169785 + 1830 * nt * steps + 678 * steps + 1304 * m * steps + 115 * m * nt
    if at == 2:
        return 212210 + 2880 * nt * steps + 967 * m * steps + 117 * m * nt
    return 72988 + 5963 * nt * steps + 21436 * steps + 57 * m * steps + 97 * m * nt


def _hilo_one(m: Int, n: Int, k: Int) -> Int:
    """The split into bf16 parts on one thread."""
    var mb = ceildiv(m, 32)
    var nb = ceildiv(n, 32)
    var nt = ceildiv(n, 16)
    var steps = ceildiv(k, 32)
    if m <= 16:
        return 15940 + 12872 * nb * steps + 9198 * steps + 3464 * nb + 107 * n * k // 32 + 113 * m * nt
    if m <= 32:
        return 5230 + 9932 * nb * steps + 20132 * steps + 6996 * nb + 143 * n * k // 32 + 227 * m * nt
    return (
        14018 + 13101 * nb * steps + 9660 * mb * steps + 966 * mb * nb + 106 * m * steps
        + 127 * n * k // 32 + 268 * m * nt + 128 * k
    )


def _hilo_four(m: Int, n: Int, k: Int) -> Int:
    """The same on four threads."""
    var nb = ceildiv(n, 32)
    var nt = ceildiv(n, 16)
    var steps = ceildiv(k, 32)
    var whole = n % 32 == 0
    if m <= 16:
        var t = 110418 + 3356 * nb * steps + 19399 * steps + 385 * nb + 38 * n * k // 32 + 141 * m * nt
        return 90 * t // 100 if whole else t
    if m <= 32:
        var t = 78734 + 4352 * nb * steps + 24672 * steps + 63 * n * k // 32 + 184 * m * nt
        return 87 * t // 100 if whole else t
    if m <= 48:
        var t = 65790 + 16410 * steps + 10592 * nb + 361 * m * steps + 434 * n * k // 32 + 40 * m * nt
        return 74 * t // 100 if whole else t
    if whole:
        # 90 of those shapes: 64x512x64, 56x1024x60 and 128x512x32 read
        # 0.54-0.64x on AVX-512, where the general fit put them.
        return 183756 + 1086 * ceildiv(m, 32) * nb * steps + 136 * m * steps + 207 * n * k // 32 + 75 * m * nt + 503 * k
    return (
        126748 + 13605 * nb * steps + 2701 * ceildiv(m, 32) * nb + 129 * m * steps
        + 263 * n * k // 32 + 54 * m * nt + 556 * k
    )


def f16_pick(m: Int, n: Int, k: Int) -> F16Pick:
    """The kernel with the shortest estimated time while the tile unit is awake
    and, on four cores, the pool is up."""
    var four = physical_cores() == 4
    # On four cores the estimates are rougher, and AVX-512 is the safe side.
    var avx = 95 * _avx_four(m, n, k) // 100 if four else _avx_one(m, n, k)
    var whole = n % 32 == 0
    var best = _hilo_one(m, n, k)
    if whole:
        best = _WHOLE_HILO_ONE * best // 100
    var pick = F16Pick(False, False, 1, 0)
    # Under 2^15 multiply-adds a fork costs more than the whole product.
    var fork = four and m * n * k >= (1 << 15)
    if fork:
        var t = _hilo_four(m, n, k)
        if t < best:
            best = t
            pick.workers = 4
    if m <= 48:
        var t = _few_one(m, n, k)
        if whole:
            t = _WHOLE_FEW_ONE * t // 100
        if t < best:
            best = t
            pick = F16Pick(False, True, 1, 0)
        if fork:
            t = _few_four(m, n, k, k >= 8 * n)
            if whole:
                t = _WHOLE_FEW_FOUR * t // 100
            if t < best:
                best = t
                pick = F16Pick(False, True, 4, 0)
    if four and pick.workers == 1 and m * n * k > (1 << 18):
        var alone = (_ALONE_FEW_ONE if pick.few else _ALONE_HILO_ONE) * best // 100
        if alone > avx:
            # The next best is AVX-512 or the split of C's rows, if that pays.
            var t = _ALONE_FOUR * _hilo_four(m, n, k) // 100
            if t >= avx:
                pick.tiles = False
                return pick
            pick = F16Pick(True, False, 4, 0)
            best = t
    pick.tiles = best < avx
    pick.gain = avx - best
    return pick


@no_inline
def f16_pick_try(mut c: Matrix[_F16], a: Matrix[_F16], b: Matrix[_F16]) -> Bool:
    """C = A * B on the tile kernel with the shortest estimate. False, with C
    undefined, when that is AVX-512, when the tile unit sleeps and the gain
    does not cover its wake-up (`amx_awake`), or when A or B holds an inf or a
    NaN. The caller guarantees AMX-BF16 (`amx_bf16_usable`)."""
    var m = a.rows
    var n = b.cols
    var k = a.cols
    var pick = f16_pick(m, n, k)
    var gain = pick.gain if physical_cores() == 1 else max(1, pick.gain - _FOUR_WAKE)
    if not pick.tiles or not amx_awake(m, n, k, gain):
        return False
    var done: Bool
    if pick.few:
        done = f16_few_gemm(c, a, b, pick.workers, k >= 8 * n)
    elif f16_ring_ok(m, n, k, pick.workers):
        done = f16_ring_run(c, a, b, pick.workers)
    else:
        done = f16_hilo_gemm(c, a, b, pick.workers)
    if done and m * n * k >= (1 << 19):
        amx_note_awake()
    return done
