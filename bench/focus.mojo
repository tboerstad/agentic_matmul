"""Benchmarks `matmul` against the stdlib `linalg.matmul` and the speed of light.

One ratio from one launch is noise: on a shared VM the same code swings 5 to
10% with the turbo and thermal state it starts in. So the default runs every
shape for 10 epochs (the epoch loop is the outer one, so each shape samples
the whole thermal envelope), takes the peak of 12 interleaved reps in each,
and reports the ratio's mean and stdev with a 2-sigma verdict:

    WIN   mean - 2 sd > 1    LOSE  mean + 2 sd < 1    tie  the band holds 1

%SOL is the `matmul` rate as a share of the shape's roofline, measured on
this machine in this process (bench/sol.mojo). Use %SOL to see how much of
the machine is left and the verdict to gate a regression. Never compare
GFLOPS between two launches.

Run from the repo root:

    mojo -I . bench/focus.mojo            the basis for judging a change
    mojo -I . bench/focus.mojo --quick    one epoch, for the edit loop only

Flags: --dtype f64|f32|bf16, --set focus|sweep, --epochs N, --runs N, and
--sol to print the machine ceilings and stop.
"""

from layout import Coord, TileTensor, row_major
from linalg.matmul import matmul as linalg_matmul
from matmul import Amx, Matrix, compute_dtype, matmul, plan
from sol import MachineSol, measure_sol
from std.math import sqrt
from std.sys import argv, size_of
from std.time import perf_counter_ns


@fieldwise_init
struct Shape(Copyable, Movable):
    """One product to benchmark: C[m x n] = A[m x k] * B[k x n]."""

    var label: String
    var m: Int
    var n: Int
    var k: Int


@fieldwise_init
struct Rates(ImplicitlyCopyable, Movable):
    """Peak GFLOPS of one epoch."""

    var ours: Float64
    var linalg: Float64


def focus_set() -> List[Shape]:
    """The headline shapes: LLM decode and prefill, the heavy GEMMs, and a few
    small boxes."""
    return [
        Shape("decode", 1, 11008, 2048), Shape("prefill", 96, 11008, 2048),
        Shape("sq512", 512, 512, 512), Shape("sq1024", 1024, 1024, 1024),
        Shape("sq2048", 2048, 2048, 2048), Shape("M512-g", 512, 4096, 4096),
        Shape("up-m256", 256, 11008, 2048), Shape("up-m512", 512, 11008, 2048),
        Shape("dn-m512", 512, 2048, 11008), Shape("sq128", 128, 128, 128),
        Shape("sq256", 256, 256, 256), Shape("sq384", 384, 384, 384),
        Shape("box512", 512, 128, 512), Shape("oddN", 512, 11007, 2048),
        Shape("sq300", 300, 300, 300), Shape("sq320", 320, 320, 320),
    ]


def sweep_set() -> List[Shape]:
    """Corners and edges: few rows, thin and ragged N, tiny products, and the
    row counts where `plan` changes regime."""
    return [
        Shape("m2-wide", 2, 11008, 2048), Shape("m4", 4, 2048, 512),
        Shape("m8-wide", 8, 4096, 2048), Shape("m9-wide", 9, 4096, 2048),
        Shape("m32-wide", 32, 4096, 2048), Shape("m64-tall", 64, 512, 4096),
        Shape("m128-tall", 128, 512, 4096), Shape("m256-wide", 256, 4096, 2048),
        Shape("m257-wide", 257, 4096, 2048), Shape("m384-tall", 384, 512, 4096),
        Shape("thin-n16", 512, 16, 512), Shape("thin-n48", 512, 48, 512),
        Shape("deep-k", 128, 32, 2048), Shape("ragged", 257, 575, 1100),
        Shape("sq192", 192, 192, 192), Shape("sq96", 96, 96, 96),
        Shape("sq64", 64, 64, 64), Shape("tiny-odd", 33, 47, 51),
    ]


def measure[dtype: DType](shape: Shape, runs: Int) raises -> Rates:
    """One epoch: the fastest of `runs` interleaved calls to each kernel."""
    var a = Matrix[dtype](shape.m, shape.k)
    var b = Matrix[dtype](shape.k, shape.n)
    var c = Matrix[dtype](shape.m, shape.n)
    var c_linalg = Matrix[dtype](shape.m, shape.n)
    for i in range(len(a.data)):
        a.data[i] = Scalar[dtype](i % 17) * 0.1
    for i in range(len(b.data)):
        b.data[i] = Scalar[dtype](i % 13) * 0.1
    var at = TileTensor(a.data.unsafe_ptr(), row_major(Coord(shape.m, shape.k)))
    var bt = TileTensor(b.data.unsafe_ptr(), row_major(Coord(shape.k, shape.n)))
    var ct = TileTensor(c_linalg.data.unsafe_ptr(), row_major(Coord(shape.m, shape.n)))
    var ours_ns = UInt.MAX
    var linalg_ns = UInt.MAX
    # The first pass warms both kernels and is thrown away.
    for run in range(runs + 1):
        var t0 = perf_counter_ns()
        matmul(c, a, b)
        var t1 = perf_counter_ns()
        linalg_matmul[target="cpu"](ct, at, bt, None)
        var t2 = perf_counter_ns()
        if run > 0:
            ours_ns = min(ours_ns, t1 - t0)
            linalg_ns = min(linalg_ns, t2 - t1)
    var flops = 2.0 * Float64(shape.m * shape.n * shape.k)
    return Rates(flops / Float64(ours_ns), flops / Float64(linalg_ns))


def report[dtype: DType](shape: Shape, samples: List[Rates], sol: MachineSol):
    """Print one shape's mean rates, ratio statistics, verdict and %SOL."""
    var epochs = Float64(len(samples))
    var ours = Float64(0)
    var linalg = Float64(0)
    var mean = Float64(0)
    for s in samples:
        ours += s.ours / epochs
        linalg += s.linalg / epochs
        mean += s.ours / s.linalg / epochs
    var sum_sq = Float64(0)
    for s in samples:
        sum_sq += (s.ours / s.linalg - mean) ** 2
    var sd = sqrt(sum_sq / max(epochs - 1, 1))
    var verdict = String("tie ")
    if len(samples) < 2:
        verdict = "n/a "
    elif mean - 2 * sd > 1:
        verdict = "WIN "
    elif mean + 2 * sd < 1:
        verdict = "LOSE"
    var amx = plan[dtype](shape.m, shape.n, shape.k).isa[Amx]()
    var roof = sol.roofline(shape.m, shape.n, shape.k, size_of[Scalar[dtype]](), amx)
    print(
        "  ", shape.label + " " * (10 - shape.label.byte_length()), "| matmul", Int(ours), "| linalg", Int(linalg),
        "| ratio", round(mean, 3), "+/-", round(sd, 3), verdict,
        "| %SOL", Int(100 * ours / roof.gflops), "bw" if roof.bandwidth_bound else "compute",
        "amx" if amx else "",
    )


def run[dtype: DType](set: String, epochs: Int, runs: Int, sol_only: Bool) raises:
    var sol = measure_sol[compute_dtype[dtype]()]()
    print(
        "SOL for", dtype, "| FMA peak", Int(sol.fma_peak), "GFLOPS | AMX peak",
        Int(sol.amx_peak), "GFLOPS | L3 read", Int(sol.l3_bw), "GB/s | DRAM read",
        Int(sol.dram_bw), "GB/s | L3", sol.l3_size >> 20, "MB",
    )
    if sol_only:
        return
    var shapes = sweep_set() if set == "sweep" else focus_set()
    var samples = List[List[Rates]]()
    for _ in shapes:
        samples.append(List[Rates]())
    for epoch in range(epochs):
        for i in range(len(shapes)):
            samples[i].append(measure[dtype](shapes[i], runs))
        print("  epoch", epoch + 1, "of", epochs, "done")
    print("--- mean over", epochs, "epochs, peak of", runs, "runs each ---")
    for i in range(len(shapes)):
        report[dtype](shapes[i], samples[i], sol)
    print("(a bw shape above 100% was served from a warm cache; docs/SOL.md)")


def main() raises:
    var args = argv()
    var dtype = String("f64")
    var set = String("focus")
    var epochs = 10
    var runs = 12
    var sol_only = False
    var i = 1
    while i < len(args):
        var flag = String(args[i])
        var value = String(args[i + 1]) if i + 1 < len(args) else String("")
        if flag == "--quick":
            epochs = 1
        elif flag == "--sol":
            sol_only = True
        elif flag == "--dtype":
            dtype = value
        elif flag == "--set":
            set = value
        elif flag == "--epochs":
            epochs = Int(value)
        elif flag == "--runs":
            runs = Int(value)
        else:
            raise Error("unknown argument " + flag)
        i += 1 if flag == "--quick" or flag == "--sol" else 2
    if dtype == "f64":
        run[DType.float64](set, epochs, runs, sol_only)
    elif dtype == "f32":
        run[DType.float32](set, epochs, runs, sol_only)
    elif dtype == "bf16":
        run[DType.bfloat16](set, epochs, runs, sol_only)
    else:
        raise Error("unknown --dtype " + dtype + " (use f64, f32 or bf16)")
