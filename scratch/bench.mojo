# A/B bench: each scratch kernel against matmul_dispatch on its own shape.
#
# Modelled on bench/focus.mojo. Both kernels run in this one process on the
# same operands, in interleaved reps, so they share the turbo and thermal
# state. The whole case set runs for EPOCHS epochs (epoch loop outer, cases
# inner). One epoch gives one sample per case: the peak (min-time) GFLOPS of
# each kernel over RUNS reps, and their ratio scratch / dispatch. The summary
# reports the ratio's mean and stdev across epochs with a 2-sigma verdict:
#
#   WIN   mean - 2*stdev > 1.0   the scratch kernel is faster
#   LOSE  mean + 2*stdev < 1.0   the scratch kernel is slower
#   tie   the band straddles 1.0
#
# The rep order alternates (scratch first on even reps, dispatch first on
# odd reps) so neither kernel always inherits the other's cache state.
#
# %SOL uses matmul/sol.mojo: the machine's FMA peak (and AMX tile peak), L3
# and DRAM read bandwidth are measured at startup, and each kernel's GFLOPS is
# divided by the shape's roofline, min(compute peak, bandwidth x arithmetic
# intensity).
#
# The "predicted" column is the solver's GFLOPS for the schedule each scratch
# kernel implements, from scratch/model_report.py against
# scratch/machine/vm_live.json. "model err" is measured scratch GFLOPS over
# predicted, minus one.
#
# Never compare absolute GFLOPS between two launches of this file. Compare the
# ratio and the %SOL columns, which are both formed inside one process.
#
#   mojo -I . scratch/bench.mojo               10 epochs x peak of 12 reps
#   mojo -I . scratch/bench.mojo --epochs N --runs M
#   mojo -I . scratch/bench.mojo --quick       one epoch, sanity check only
from matmul import Matrix, matmul_dispatch
from matmul.amx import amx_shape_ok_for, amx_usable
from matmul.cpu_cache import l3_cache_size
from matmul.sol import (
    MachineSol,
    amx_bf16_peak_gflops,
    dram_read_bw_gbs,
    fma_peak_gflops,
    l3_read_bw_gbs,
)
from scratch.amx import amx_tiles_granted
from scratch.cases import (
    decode_f64,
    predicted_gflops,
    prefill_f64,
    sq2048_bf16,
    sq2048_f64,
    sq512_f32,
)
from scratch.workspace import Workspace
from std.collections import List
from std.math import sqrt
from std.sys import argv, num_physical_cores
from std.time import perf_counter_ns


def gflops(m: Int, n: Int, k: Int, ns: Float64) -> Float64:
    return (2.0 * Float64(m) * Float64(n) * Float64(k)) / ns


def fill[dtype: DType](mut m: Matrix[dtype], seed: Int):
    for i in range(m.rows):
        for j in range(m.cols):
            m[i, j] = Scalar[dtype]((i * m.cols + j) % seed) * 0.1


def round3(x: Float64) -> Float64:
    return Float64(Int(x * 1000.0 + 0.5)) / 1000.0


def round1(x: Float64) -> Float64:
    if x < 0:
        return -Float64(Int(-x * 10.0 + 0.5)) / 10.0
    return Float64(Int(x * 10.0 + 0.5)) / 10.0


# One epoch of one f64 case. which: 0 prefill, 1 decode, 2 sq2048.
# Returns (scratch GFLOPS, dispatch GFLOPS), each the peak over n_runs reps.
def measure_f64(
    which: Int, m: Int, n: Int, k: Int, n_runs: Int, mut ws: Workspace
) raises -> Tuple[Float64, Float64]:
    var a = Matrix(m, k)
    var b = Matrix(k, n)
    var c = Matrix(m, n)
    var d = Matrix(m, n)
    fill(a, 17)
    fill(b, 13)

    def run_scratch() raises {mut c, read a, read b, mut ws, read which} -> Float64:
        var t0 = perf_counter_ns()
        if which == 0:
            prefill_f64(c, a, b, ws)
        elif which == 1:
            decode_f64(c, a, b, ws)
        else:
            sq2048_f64(c, a, b, ws)
        return Float64(perf_counter_ns() - t0)

    def run_dispatch() raises {mut d, read a, read b} -> Float64:
        var t0 = perf_counter_ns()
        matmul_dispatch(d, a, b)
        return Float64(perf_counter_ns() - t0)

    # Warm both before timing.
    _ = run_scratch()
    _ = run_dispatch()
    var s_min = Float64(1e30)
    var d_min = Float64(1e30)
    for r in range(n_runs):
        if r % 2 == 0:
            s_min = min(s_min, run_scratch())
            d_min = min(d_min, run_dispatch())
        else:
            d_min = min(d_min, run_dispatch())
            s_min = min(s_min, run_scratch())
    return (gflops(m, n, k, s_min), gflops(m, n, k, d_min))


def measure_f32(
    m: Int, n: Int, k: Int, n_runs: Int, mut ws: Workspace
) raises -> Tuple[Float64, Float64]:
    var a = Matrix[DType.float32](m, k)
    var b = Matrix[DType.float32](k, n)
    var c = Matrix[DType.float32](m, n)
    var d = Matrix[DType.float32](m, n)
    fill(a, 17)
    fill(b, 13)

    def run_scratch() raises {mut c, read a, read b, mut ws} -> Float64:
        var t0 = perf_counter_ns()
        sq512_f32(c, a, b, ws)
        return Float64(perf_counter_ns() - t0)

    def run_dispatch() raises {mut d, read a, read b} -> Float64:
        var t0 = perf_counter_ns()
        matmul_dispatch(d, a, b)
        return Float64(perf_counter_ns() - t0)

    _ = run_scratch()
    _ = run_dispatch()
    var s_min = Float64(1e30)
    var d_min = Float64(1e30)
    for r in range(n_runs):
        if r % 2 == 0:
            s_min = min(s_min, run_scratch())
            d_min = min(d_min, run_dispatch())
        else:
            d_min = min(d_min, run_dispatch())
            s_min = min(s_min, run_scratch())
    return (gflops(m, n, k, s_min), gflops(m, n, k, d_min))


def measure_bf16(
    m: Int, n: Int, k: Int, n_runs: Int, mut ws: Workspace
) raises -> Tuple[Float64, Float64]:
    var a = Matrix[DType.bfloat16](m, k)
    var b = Matrix[DType.bfloat16](k, n)
    var c = Matrix[DType.bfloat16](m, n)
    var d = Matrix[DType.bfloat16](m, n)
    fill(a, 17)
    fill(b, 13)

    def run_scratch() raises {mut c, read a, read b, mut ws} -> Float64:
        var t0 = perf_counter_ns()
        sq2048_bf16(c, a, b, ws)
        return Float64(perf_counter_ns() - t0)

    def run_dispatch() raises {mut d, read a, read b} -> Float64:
        var t0 = perf_counter_ns()
        matmul_dispatch(d, a, b)
        return Float64(perf_counter_ns() - t0)

    _ = run_scratch()
    _ = run_dispatch()
    var s_min = Float64(1e30)
    var d_min = Float64(1e30)
    for r in range(n_runs):
        if r % 2 == 0:
            s_min = min(s_min, run_scratch())
            d_min = min(d_min, run_dispatch())
        else:
            d_min = min(d_min, run_dispatch())
            s_min = min(s_min, run_scratch())
    return (gflops(m, n, k, s_min), gflops(m, n, k, d_min))


def main() raises:
    var args = argv()
    var epochs = 10
    var runs = 12
    var i = 1
    while i < len(args):
        var arg = String(args[i])
        if arg == "--quick":
            epochs = 1
        elif arg == "--epochs" and i + 1 < len(args):
            epochs = Int(String(args[i + 1]))
            i += 1
        elif arg == "--runs" and i + 1 < len(args):
            runs = Int(String(args[i + 1]))
            i += 1
        i += 1

    var have_amx = amx_tiles_granted()

    # The cases, in the order of scratch/cases.mojo. `predicted` is the
    # solver's GFLOPS for the schedule (scratch/model_report.py against
    # scratch/machine/vm_live.json).
    var labels = [
        String("prefill      96x11008x2048 f64 "),
        "decode        1x11008x2048 f64 ",
        "sq2048     2048x2048x2048 f64 ",
        "sq512-f32   512x512x512   f32 ",
        "sq2048-bf16 2048x2048x2048 bf16",
    ]
    var ms = [96, 1, 2048, 512, 2048]
    var ns = [11008, 11008, 2048, 512, 2048]
    var ks = [2048, 2048, 2048, 512, 2048]
    var elem = [8, 8, 8, 4, 2]
    var predicted = predicted_gflops()
    var num = len(ms)
    if not have_amx:
        num = 4

    # Machine ceilings, measured once in this process.
    var fma64 = fma_peak_gflops[DType.float64]()
    var fma32 = fma_peak_gflops[DType.float32]()
    var amx_peak = Float64(0)
    if have_amx:
        amx_peak = amx_bf16_peak_gflops()
    var l3_bw = l3_read_bw_gbs()
    var dram_bw = dram_read_bw_gbs()
    var l3_bytes = l3_cache_size()
    var cores = num_physical_cores()
    var sol64 = MachineSol(fma64, l3_bw, dram_bw, l3_bytes, cores)
    var sol32 = MachineSol(fma32, l3_bw, dram_bw, l3_bytes, cores, amx_peak)
    var bf16_on_amx = (
        have_amx
        and amx_peak > 0.0
        and amx_usable[DType.bfloat16]()
        and amx_shape_ok_for[DType.bfloat16](ms[4], ns[4], ks[4])
    )

    print(
        "=== scratch kernels vs matmul_dispatch:", epochs, "epochs x peak of",
        runs, "interleaved reps ===",
    )
    print(
        "SOL (measured this process): FMA peak f64", Int(fma64), "GFLOPS | f32",
        Int(fma32), "GFLOPS | AMX bf16 tile peak", Int(amx_peak), "GFLOPS |",
        "L3 read", Int(l3_bw), "GB/s | DRAM read", Int(dram_bw), "GB/s | L3",
        l3_bytes // (1 << 20), "MB |", cores, "cores",
    )
    print(
        "  matmul_dispatch runs the bf16 case on its AMX kernel:", bf16_on_amx,
        "(the bf16 roofline uses the AMX tile peak when True)",
    )

    var ws = Workspace()
    var ratios = List[List[Float64]]()
    var s_sum = List[Float64]()
    var d_sum = List[Float64]()
    for _ in range(num):
        ratios.append(List[Float64]())
        s_sum.append(0.0)
        d_sum.append(0.0)

    for e in range(epochs):
        for s in range(num):
            var r: Tuple[Float64, Float64]
            if s <= 2:
                r = measure_f64(s, ms[s], ns[s], ks[s], runs, ws)
            elif s == 3:
                r = measure_f32(ms[s], ns[s], ks[s], runs, ws)
            else:
                r = measure_bf16(ms[s], ns[s], ks[s], runs, ws)
            ratios[s].append(r[0] / r[1])
            s_sum[s] += r[0]
            d_sum[s] += r[1]
        print("  epoch", e + 1, "of", epochs, "done")

    print("\n--- summary (GFLOPS are means over", epochs, "epochs; ratio = scratch / dispatch) ---")
    for s in range(num):
        var samples = ratios[s].copy()
        var mean = Float64(0.0)
        for v in samples:
            mean += v
        mean /= Float64(epochs)
        var sd = Float64(0.0)
        if epochs >= 2:
            var ss = Float64(0.0)
            for v in samples:
                ss += (v - mean) * (v - mean)
            sd = sqrt(ss / Float64(epochs - 1))  # sample stdev
        var tag = String("tie ")
        if epochs < 2:
            tag = "n/a "
        elif mean - 2.0 * sd > 1.0:
            tag = "WIN "
        elif mean + 2.0 * sd < 1.0:
            tag = "LOSE"
        var rmin = samples[0]
        var rmax = samples[0]
        for v in samples:
            if v < rmin:
                rmin = v
            if v > rmax:
                rmax = v

        var s_mean = s_sum[s] / Float64(epochs)
        var d_mean = d_sum[s] / Float64(epochs)
        var roof: Float64
        var bound: String
        if s <= 2:
            roof = sol64.roofline(ms[s], ns[s], ks[s], elem[s])
            bound = sol64.bound(ms[s], ns[s], ks[s], elem[s])
        else:
            var on_amx = s == 4 and bf16_on_amx
            roof = sol32.roofline(ms[s], ns[s], ks[s], elem[s], on_amx)
            bound = sol32.bound(ms[s], ns[s], ks[s], elem[s], on_amx)
        print(
            "  ", labels[s],
            "| scratch", Int(s_mean), "| dispatch", Int(d_mean),
            "| ratio", round3(mean), "+/-", round3(sd),
            "[", round3(rmin), "..", round3(rmax), "]", tag,
            "| %SOL scratch", round1(100.0 * s_mean / roof),
            "dispatch", round1(100.0 * d_mean / roof), bound,
            "| roofline", Int(roof),
            "| predicted", predicted[s],
            "| model err %", round1(100.0 * (s_mean / predicted[s] - 1.0)),
        )
