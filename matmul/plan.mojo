"""Picks how to run C = A * B for a shape, and runs it.

`plan` is a pure function from a dtype and a shape to a `Plan`: a
discriminated union with one case per kernel, each case carrying every number
that kernel needs. The kernels hold no shape heuristics of their own, so this
file is the whole routing policy. docs/DESIGN.md has the measurements behind
each constant.
"""

from matmul.amx import Amx, amx_gemm, amx_usable
from matmul.grid import Grid, grid_gemm
from matmul.matrix import Matrix, compute_dtype
from std.sys import num_physical_cores, size_of
from std.utils import Variant

comptime Plan = Variant[Grid, Amx]

# Panel depths in K-steps. A full grid column is four SIMD vectors, 256 bytes
# per K-step in f32 and f64, so a depth is the same number of bytes in both.
comptime GEMV_KC = 16  # one row of C: B read in place, 16 rows at a time
comptime STREAM_KC = 32  # a few rows of C: B read in place, 32 rows at a time
comptime SMALL_M_KC = 512  # with 2-column slabs: 256 KB of packed B
comptime DEEP_KC = 2048  # with 1-column slabs: 512 KB of packed B
comptime IN_PLACE_SLAB = 16  # columns per kernel call when nothing is copied

comptime STREAM_M = 16  # up to this many rows, stream B past C once
comptime SMALL_M = 256  # up to this many rows, A's K-panel stays in L2 too
comptime IN_PLACE_BYTES = 1 << 19  # a B this small stays in L2 where it is
# Waking the thread pool costs 7 to 300 microseconds by host. Work below about
# 45 microseconds of one core stays on the calling thread.
comptime SERIAL_BYTES = 1 << 24  # (m + B_READ_ROWS)*n*k*elem below this is serial
comptime B_READ_ROWS = 6  # reading B once costs one core about 6 rows of FMAs
comptime AMX_SERIAL_WORK = 1 << 25  # m*n*k below this runs AMX on one core
comptime AMX_MIN_WORK = 1 << 14  # m*n*k below this is too small for tiles
comptime AMX_GROUP_BYTES = 768 * 1024  # packed B swept per group of j-tiles


def plan[dtype: DType](m: Int, n: Int, k: Int) -> Plan:
    """How to compute an m x n product over k."""
    comptime CDT = compute_dtype[dtype]()
    var work = m * n * k
    comptime if dtype == DType.bfloat16:
        if work >= AMX_MIN_WORK and m % 32 == 0 and k % 32 == 0 and amx_usable():
            var cores = num_physical_cores() if work >= AMX_SERIAL_WORK else 1
            return Plan(Amx(cores, max(1, AMX_GROUP_BYTES // (k * 64))))
    var bytes = (m + B_READ_ROWS) * n * k * size_of[Scalar[CDT]]()
    var workers = num_physical_cores() if bytes >= SERIAL_BYTES else 1
    # A small bf16 B takes the copying regimes below, which widen it once
    # outside the kernel.
    if dtype == CDT and k * n * size_of[Scalar[dtype]]() <= IN_PLACE_BYTES:
        return Plan(Grid(workers, max(k, 1), IN_PLACE_SLAB, False, False))
    if m == 1:
        # Read-ahead pays for one row only where the kernel also widens B.
        return Plan(Grid(workers, GEMV_KC, IN_PLACE_SLAB, False, dtype != CDT))
    if m <= STREAM_M:
        return Plan(Grid(workers, STREAM_KC, IN_PLACE_SLAB, False, True))
    if m <= SMALL_M:
        return Plan(Grid(workers, min(k, SMALL_M_KC), 2, True, False))
    return Plan(Grid(workers, min(k, DEEP_KC), 1, True, False))


def matmul[
    dtype: DType = DType.float64
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype]):
    """C = A * B."""
    debug_assert(
        a.cols == b.rows and c.rows == a.rows and c.cols == b.cols,
        "matmul: shapes do not agree",
    )
    if a.cols == 0 or len(c.data) == 0:
        # An empty sum. C is all zeros, or has no elements at all.
        for i in range(len(c.data)):
            c.data[i] = 0
        return
    var p = plan[dtype](a.rows, b.cols, a.cols)
    comptime if dtype == DType.bfloat16:
        if p.isa[Amx]():
            amx_gemm(c.view(), a.view(), b.view(), p[Amx])
            return
    grid_gemm(c.view(), a.view(), b.view(), p[Grid])
