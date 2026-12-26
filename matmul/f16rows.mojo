"""f16 products with 2 to 11 rows on AVX-512, read from B in place.

The kernels are the bf16 ones of matmul/bfrows.mojo and matmul/kblock.mojo,
written over the storage dtype: `bf16_ksplit_gemm` splits K over the cores,
`prefetch_ncols_gemm` the columns. Both widen a piece of A into the L1 and load
B as f16, where the routes they take over copy B to f32 first or stay on one
thread (2x160x5565 took 91 us on one of four cores and takes 11 us here).
"""
from std.math import ceildiv
from std.sys import simd_width_of
from std.sys.info import CompilationTarget

from matmul.amx import amx_bf16_usable
from matmul.bfrows import bf16_ksplit_gemm
from matmul.cpu_cache import physical_cores
from matmul.fork_join import loop_under_way, pool_free, pool_is_warm, pool_ready, pool_warm_peek, sole_begin, sole_end
from matmul.kblock import prefetch_ncols_gemm
from matmul.matrix import Matrix

comptime _F16 = DType.float16


def _tiles() -> Bool:
    comptime if CompilationTarget.has_intel_amx():
        return amx_bf16_usable()
    else:
        return False


def _ksplit_one_ok(m: Int, n: Int, k: Int) -> Bool:
    """Where `bf16_ksplit_gemm` leads on one core. Emerald Rapids, 200 random
    shapes against the dispatch in turns: under 256 columns 1.0-1.6x (6x26x308
    1.04x, 8x100x1075 1.45x, 4x32x12065 1.52x), more where the old route left
    the L2 (7x122x17745 2.0x). From 256 columns 1.4x with a small B (5x492x679,
    6x1058x163) and 0.5-0.8x with a large one (6x490x2170 0.70x, 7x288x10082
    0.70x). 10 rows and more read 0.7-1.2x. Under 2^19 multiply-adds up to 6
    rows are level from 64 columns, and 7 to 9 rows with a K under N; with calls
    4 ms apart those lost (5x378x120 0.84x, 7x521x129 0.88x)."""
    if m > 9 or (n == 2 and m >= 8):
        return False
    if m * n * k < (1 << 19) and (n >= 64 if m <= 6 else k < n):
        return False
    if n < 256:
        # The tiles take 9 rows of a B past the L2 (matmul/hilofew.mojo).
        return m < 9 or n < 100 or k * n <= (1 << 20) or not _tiles()
    return n <= 1100 and k * n <= ((3 << 19) if m == 2 else 560_000)


def _ksplit_four_ok(m: Int, n: Int, k: Int) -> Bool:
    """Where it leads on four cores, from a product that takes one of them about
    2.6 us. The partial sums of C cost what 4 steps of K do. The same shapes:
    1.1-2.5x (2x74x3412 2.2x, 4x32x1438 1.6x, 8x76x3565 1.24x), 4-10x where
    the old route ran on one core (2x174x4237, 7x118x13526). It lost with a
    short K (8x240x174 0.60x), many columns (6x490x2170 0.88x) and from 12 rows
    (13x192x3812 0.81x)."""
    if m > 9:
        return m <= 11 and n <= 100 and k >= 4 * n
    if n <= 320:
        return k >= 4 * n
    return n <= 500 and k >= 8 * n and k * n <= 6_000_000


def _columns_four_ok(m: Int, n: Int, k: Int) -> Bool:
    """Where `prefetch_ncols_gemm` leads on four cores: 1.0-1.7x from 96
    columns on, with a B of up to 2 MB (6x128x381 1.54x, 7x168x322 1.71x,
    6x1879x279 1.31x), and 2.8-4.2x with two rows (2x840x316, 2x573x1025). With
    a larger B the dispatch runs it already."""
    return m <= 8 and n >= 96 and k >= 80 and k * n <= (1 << 20)


def _run_four(mut c: Matrix[_F16], a: Matrix[_F16], b: Matrix[_F16], split_k: Bool):
    if split_k:
        bf16_ksplit_gemm(c, a, b)
    else:
        prefetch_ncols_gemm[_F16](c, a, b)


@no_inline
def f16_rows_try(mut c: Matrix[_F16], a: Matrix[_F16], b: Matrix[_F16]) -> Bool:
    """C = A * B on one of these kernels, if one is the fastest for the shape;
    False otherwise. On four cores the products that would not pay for waking
    the helpers, or for a fork, run on the caller. Other core counts are
    unmeasured."""
    comptime if CompilationTarget.has_avx512f() and simd_width_of[DType.float32]() == 16:
        var m = a.rows
        var n = b.cols
        var k = a.cols
        if m < 2 or m > 11 or n < 2 or k < 40:
            return False
        var cores = physical_cores()
        # Rows times K times the vectors in a row of B: one core runs about 4
        # of them per ns.
        var steps = m * k * ceildiv(n, 16)
        var one_ok = _ksplit_one_ok(m, n, k)
        if cores == 1 or (cores == 4 and steps < 10_500):
            if one_ok:
                bf16_ksplit_gemm(c, a, b, 1)
            return one_ok
        if cores != 4:
            return False
        var split_k = _ksplit_four_ok(m, n, k)
        if not split_k and not _columns_four_ok(m, n, k):
            return False
        if steps >= 200_000:
            _run_four(c, a, b, split_k)
            return True
        # On a cold pool the routes further down take the ones that one core
        # does not run here, and they ask `pool_is_warm` themselves. From about
        # 20 us on one core they wake the helpers, which pays (8x537x721 and
        # 5x768x470 4 ms apart read 0.6-0.9x on one core).
        one_ok = one_ok and steps < 80_000
        var up: Bool
        if not one_ok:
            up = pool_warm_peek()
        elif steps >= 40_000:
            up = pool_is_warm()
        else:
            up = pool_ready(cores) or loop_under_way()
        # Several threads calling at once each keep to their own core.
        var alone = sole_begin()
        var threads = up and alone and pool_free()
        if threads:
            _run_four(c, a, b, split_k)
        elif one_ok:
            bf16_ksplit_gemm(c, a, b, 1)
        sole_end()
        return threads or one_ok
    else:
        return False
