"""Helpers shared by the generated point benches (scratch/harness.py gen).

A point is one (shape, dtype, schedule) pair. The generated file holds one
function per point. Each function times its kernel, and matmul_dispatch on
the same operands when asked, as epochs of a peak over interleaved reps, and
prints one POINT line that scratch/harness.py score reads back.
"""

from matmul import Matrix
from std.algorithm.functional import parallelize
from std.collections import List
from std.math import sqrt
from std.sys import num_physical_cores
from std.time import perf_counter_ns


def fill[dtype: DType](mut m: Matrix[dtype], seed: Int):
    for i in range(m.rows):
        for j in range(m.cols):
            m[i, j] = Scalar[dtype]((i * m.cols + j) % seed) * 0.1


def mean_of(xs: List[Float64]) -> Float64:
    var s = 0.0
    for i in range(len(xs)):
        s += xs[i]
    return s / Float64(max(1, len(xs)))


def stdev_of(xs: List[Float64]) -> Float64:
    """Sample standard deviation. Zero for fewer than two values."""
    if len(xs) < 2:
        return 0.0
    var mu = mean_of(xs)
    var ss = 0.0
    for i in range(len(xs)):
        ss += (xs[i] - mu) * (xs[i] - mu)
    return sqrt(ss / Float64(len(xs) - 1))


def max_of(xs: List[Float64]) -> Float64:
    var best = 0.0
    for i in range(len(xs)):
        best = max(best, xs[i])
    return best


def report(
    name: String,
    s_ep: List[Float64],
    d_ep: List[Float64],
    fma_peak: Float64,
    amx_peak: Float64,
):
    """Print one machine-readable result line.

    Fields: scratch GFLOPS mean, stdev and best epoch, dispatch GFLOPS mean
    (0 when dispatch was skipped), the scratch/dispatch ratio mean and stdev
    across epochs, then the all-core FMA peak and AMX tile peak measured just
    before this point ran.
    """
    var ratios = List[Float64]()
    for i in range(len(d_ep)):
        ratios.append(s_ep[i] / d_ep[i])
    var d_mean = 0.0
    var r_mean = 0.0
    var r_sd = 0.0
    if len(d_ep) > 0:
        d_mean = mean_of(d_ep)
        r_mean = mean_of(ratios)
        r_sd = stdev_of(ratios)
    print(
        "POINT", name, mean_of(s_ep), stdev_of(s_ep), max_of(s_ep), d_mean,
        r_mean, r_sd, fma_peak, amx_peak,
    )


def launch_cost_ns(calls: Int = 2000) -> Float64:
    """Mean wall time of one empty `parallelize` over all cores, in ns. This
    is what every parallel phase of a scratch kernel pays to start."""
    var workers = num_physical_cores()
    var sink = 0

    def noop(i: Int) {mut sink}:
        sink = i

    for _ in range(50):
        parallelize(noop, workers, workers)
    var t0 = perf_counter_ns()
    for _ in range(calls):
        parallelize(noop, workers, workers)
    return Float64(perf_counter_ns() - t0) / Float64(calls)


def report_ab(
    name: String,
    alone: List[Float64],
    s_ep: List[Float64],
    d_ep: List[Float64],
    fma_peak: Float64,
    amx_peak: Float64,
):
    """Result line of an A/B point.

    Fields: scratch GFLOPS mean and stdev when run alone, scratch and
    dispatch GFLOPS means when interleaved, the interleaved scratch/dispatch
    ratio mean, stdev and minimum across epochs, the FMA and AMX peaks, and a
    closing zero that keeps the field count distinct from POINT lines.
    """
    var ratios = List[Float64]()
    var r_min = 1e30
    for i in range(len(d_ep)):
        ratios.append(s_ep[i] / d_ep[i])
        r_min = min(r_min, s_ep[i] / d_ep[i])
    print(
        "ABPOINT", name, mean_of(alone), stdev_of(alone), mean_of(s_ep),
        mean_of(d_ep), mean_of(ratios), stdev_of(ratios), r_min, fma_peak,
        amx_peak,
    )
