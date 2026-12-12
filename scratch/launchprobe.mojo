"""Launch cost of a parallel region that carries real work.

Each worker runs the same fixed FMA chain. A region of chain length L takes
launch + work(L), and one of length 2L takes launch + 2 work(L), so
launch = 2 T(L) - T(2L). The empty-region probe reads lower when the calling
thread drains the items before a worker wakes.
"""

from std.algorithm.functional import parallelize
from std.collections import List
from std.sys import num_physical_cores
from std.time import perf_counter_ns


def region_ns(iters: Int, workers: Int, reps: Int) -> List[Float64]:
    var sinks = List[Float64]()
    for _ in range(workers):
        sinks.append(0.0)

    def work(w: Int) {read iters, mut sinks}:
        var acc = SIMD[DType.float64, 8](0.0)
        var acc2 = SIMD[DType.float64, 8](0.0)
        var acc3 = SIMD[DType.float64, 8](0.0)
        var acc4 = SIMD[DType.float64, 8](0.0)
        var x = SIMD[DType.float64, 8](1.000001)
        var y = SIMD[DType.float64, 8](0.999999)
        for _ in range(iters):
            acc = x.fma(y, acc)
            acc2 = x.fma(y, acc2)
            acc3 = x.fma(y, acc3)
            acc4 = x.fma(y, acc4)
        sinks[w] = (acc + acc2 + acc3 + acc4)[0]

    var out = List[Float64]()
    for _ in range(reps):
        var t0 = perf_counter_ns()
        parallelize(work, workers, workers)
        out.append(Float64(perf_counter_ns() - t0))
    return out^


def med(xs: List[Float64]) -> Float64:
    var v = xs.copy()
    sort(v)
    return v[len(v) // 2]


def mn(xs: List[Float64]) -> Float64:
    var b = 1e30
    for i in range(len(xs)):
        b = min(b, xs[i])
    return b


def main():
    var workers = num_physical_cores()
    for iters in [25_000, 100_000, 400_000]:
        _ = region_ns(iters, workers, 200)
        var t1 = region_ns(iters, workers, 400)
        var t2 = region_ns(2 * iters, workers, 400)
        var s1 = region_ns(iters, 1, 400)
        var s2 = region_ns(2 * iters, 1, 400)
        print(
            "iters", iters, "| 4w T(L) med/min us", med(t1) / 1e3, mn(t1) / 1e3,
            "T(2L)", med(t2) / 1e3, mn(t2) / 1e3,
            "| launch med", (2 * med(t1) - med(t2)) / 1e3, "min", (2 * mn(t1) - mn(t2)) / 1e3,
            "| 1w T(L)", med(s1) / 1e3, mn(s1) / 1e3, "T(2L)", med(s2) / 1e3,
            "launch1 med", (2 * med(s1) - med(s2)) / 1e3,
        )
