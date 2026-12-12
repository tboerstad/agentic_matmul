"""Validate the performance model (matmul/model.mojo, docs/MODEL.md).

Each epoch calibrates a `Machine` in this process, then for every shape
runs the real `matmul_dispatch`, reads back the route it took, and compares
the measured efficiency with the model's prediction for that route.

Efficiency (eta) is the GEMM's flop rate as a fraction of the all-core FMA
peak. Each timed call is bracketed by all-core FMA bursts and converted to
core cycles with the clock they read, the same normalization the
calibration uses, so turbo and steal-time drift cancel on both sides.

    mojo build -I . bench/model.mojo -o /tmp/model && /tmp/model
    /tmp/model --dtype f32      # float32 instead of float64
    /tmp/model --epochs 3       # fewer epochs (default 5)
    /tmp/model --machine        # only calibrate and print the parameters
    /tmp/model --preset         # no measurement: predict docs/SOL.md's quiet
                                # Machine B table from the preset machine

Build it: under the JIT `fork_join` uses a slower launcher than the built
library does.
"""

from matmul import Matrix, matmul_dispatch
from matmul.calibrate import clock_ghz, measure_machine, median
from matmul.model import Machine, machine_b_quiet, predict
from matmul.trace import Route, clear_route, last_route
from std.collections import List
from std.sys import argv, num_physical_cores, simd_width_of
from std.time import perf_counter_ns


def shapes() -> Tuple[List[String], List[Int], List[Int], List[Int]]:
    # bench/focus.mojo's set, then extra shapes that land on other regimes.
    var labels = [
        String("decode  "), "prefill ",
        "sq512   ", "sq1024  ", "sq2048  ",
        "M512-g  ", "up-m256 ", "up-m512 ", "dn-m512 ",
        "sq128   ", "sq256   ", "sq384   ", "box512  ", "oddN    ",
        "sq300   ", "sq320   ",
        "dec-4k  ", "pre-192 ", "pre-48  ", "sq768   ", "sq1536  ", "wide-1k ",
        "dec-big ", "dec-sm  ", "sq288   ", "sq352   ", "sq448   ", "sq192   ", "sq96    ",
    ]
    var ms = [
        1, 96, 512, 1024, 2048, 512, 256, 512, 512,
        128, 256, 384, 512, 512, 300, 320,
        1, 192, 48, 768, 1536, 1024,
        1, 1, 288, 352, 448, 192, 96,
    ]
    var ns = [
        11008, 11008, 512, 1024, 2048, 4096, 11008, 11008, 2048,
        128, 256, 384, 128, 11007, 300, 320,
        4096, 11008, 11008, 768, 1536, 8192,
        30000, 2048, 288, 352, 448, 192, 96,
    ]
    var ks = [
        2048, 2048, 512, 1024, 2048, 4096, 2048, 2048, 11008,
        128, 256, 384, 512, 2048, 300, 320,
        4096, 2048, 2048, 768, 1536, 1024,
        2048, 2048, 288, 352, 448, 192, 96,
    ]
    return (labels^, ms^, ns^, ks^)


def fill(mut m: Matrix, seed: Int):
    for i in range(m.rows):
        for j in range(m.cols):
            m[i, j] = Scalar[m.dtype]((i * m.cols + j) % seed) * 0.1


def measure_shape[dtype: DType](m: Int, n: Int, k: Int, mut route: Route) -> Float64:
    """Measured eta of `matmul_dispatch` on this shape: the median over reps
    of flops per core cycle against the FMA limit. Writes the route taken."""
    var nw = num_physical_cores()
    var a = Matrix[dtype](m, k)
    var b = Matrix[dtype](k, n)
    var c = Matrix[dtype](m, n)
    fill(a, 17)
    fill(b, 13)
    clear_route()
    matmul_dispatch(c, a, b)
    route = last_route()
    var t0 = perf_counter_ns()
    matmul_dispatch(c, a, b)
    var once = Float64(perf_counter_ns() - t0)
    var reps = min(41, max(7, Int(1.5e8 / once)))
    var lanes = route.lanes if route.lanes > 0 else simd_width_of[dtype]()
    var peak_cy = Float64(nw * lanes) * 4.0
    var flops = 2.0 * Float64(m) * Float64(n) * Float64(k)
    var etas = List[Float64]()
    var prev = clock_ghz(nw)
    for _ in range(reps):
        t0 = perf_counter_ns()
        matmul_dispatch(c, a, b)
        var t1 = perf_counter_ns()
        var cur = clock_ghz(nw)
        etas.append(flops / (Float64(t1 - t0) * 0.5 * (prev + cur) * peak_cy))
        prev = cur
    return median(etas)


def fx(x: Float64, d: Int) -> String:
    """Fixed-point text with d decimals."""
    var scale = 1.0
    for _ in range(d):
        scale *= 10.0
    var neg = x < 0.0
    var v = Int((-x if neg else x) * scale + 0.5)
    var whole = v // Int(scale)
    var s = String(whole)
    if d > 0:
        var frac = String(v - whole * Int(scale))
        while frac.byte_length() < d:
            frac = "0" + frac
        s = s + "." + frac
    return ("-" + s) if neg else s


def pad(s: String, w: Int) -> String:
    var out = s
    while out.byte_length() < w:
        out = " " + out
    return out


def show_machine(mc: Machine, lanes: Int):
    print(
        "  machine: cores", mc.cores, "| GHz", fx(mc.ghz, 2), "| FMA peak",
        fx(mc.peak_gflops(lanes), 0), "GFLOPS | L2", fx(mc.l2 / 1048576.0, 1),
        "MB | L3", fx(mc.l3 / 1048576.0, 0), "MB, DRAM share at 1/2, 1 L3:", fx(mc.mem_half, 2), fx(mc.mem_1, 2), "| fork", fx(mc.fork_ns / 1000.0, 1),
        "us | lag", fx(mc.lag0, 2), fx(mc.lag1, 2), fx(mc.lag2, 2), fx(mc.lag3, 2),
    )
    print(
        "    tile_eff", fx(mc.tile_eff, 3), "| call", fx(mc.call_cy, 0),
        "| seq L2/L3/mem", fx(mc.seq_l2, 2), fx(mc.seq_l3, 2), fx(mc.seq_mem, 2),
        "| col L3/mem", fx(mc.col_l3, 2), fx(mc.col_mem, 2),
        "| row L3/mem", fx(mc.row_l3, 2), fx(mc.row_mem, 2),
        "| C L3", fx(mc.c_l3, 1),
    )
    print(
        "    pack L2", fx(mc.pack_l2, 2), "| pack L3 line/hop", fx(mc.pack_l3, 2),
        fx(mc.hop_l3, 1), "| pack mem line/hop", fx(mc.pack_mem, 2), fx(mc.hop_mem, 1),
    )


def run[dtype: DType](epochs: Int, machine_only: Bool) raises:
    var sh = shapes()
    var count = len(sh[1])
    var meas = List[Float64]()
    var routes = List[Route]()
    var avg = Machine()
    for e in range(epochs):
        var mc = measure_machine[dtype]()
        print("epoch", e + 1, "of", epochs)
        show_machine(mc, simd_width_of[dtype]())
        if e == 0:
            avg = mc.copy()
        else:
            avg.blend(mc, 1.0 / Float64(e + 1))
        if machine_only:
            continue
        for i in range(count):
            var r = Route()
            meas.append(measure_shape[dtype](sh[1][i], sh[2][i], sh[3][i], r))
            if e == 0:
                routes.append(r.copy())
    print("")
    print("mean of the", epochs, "calibrations (the machine the predictions use):")
    show_machine(avg, simd_width_of[dtype]())
    if machine_only:
        return
    print("")
    print(
        "shape        M     N     K  route         tile   kc   tn |  ms   | eta meas    sd | eta model |   err% |"
        + " model time split %: tile loss call   A   B   C pack |  lag fork | share"
    )
    var errs_all = List[Float64]()
    var errs_long = List[Float64]()
    for i in range(count):
        var mm = 0.0
        for e in range(epochs):
            mm += meas[e * count + i]
        mm /= Float64(epochs)
        var var_ = 0.0
        for e in range(epochs):
            var d = meas[e * count + i] - mm
            var_ += d * d
        var sd = (var_ / Float64(max(1, epochs - 1))) ** 0.5
        var r = routes[i].copy()
        var p = predict(avg, r, sh[1][i], sh[2][i], sh[3][i])
        var head = (
            sh[0][i] + pad(String(sh[1][i]), 6) + pad(String(sh[2][i]), 6)
            + pad(String(sh[3][i]), 6) + "  " + pad(r.name(), 13)
            + pad(String(r.mr) + "x" + String(r.nv), 5) + pad(String(r.kc), 5)
            + pad(String(r.tile_n), 5)
        )
        if not p.modeled:
            print(head, "|       |", pad(fx(mm, 3), 8), pad(fx(sd, 3), 5), "|   (route not modeled)")
            continue
        var err = 100.0 * (p.eta - mm) / mm
        var abs_err = err if err >= 0.0 else -err
        errs_all.append(abs_err)
        if p.ns >= 2e5:
            errs_long.append(abs_err)
        # Shares of wall time: the work split scaled to what straggle and
        # launch leave.
        var tot = p.cycles() / ((1.0 - p.fork) / p.lagx)
        print(
            head, "|", pad(fx(p.ns / 1e6, 2), 5), "|", pad(fx(mm, 3), 8), pad(fx(sd, 3), 5),
            "|", pad(fx(p.eta, 3), 9), "|", pad(fx(err, 1), 6), "|",
            pad("", 18), pad(fx(100.0 * p.tile / tot, 0), 4),
            pad(fx(100.0 * p.loss / tot, 0), 4), pad(fx(100.0 * p.call / tot, 0), 4),
            pad(fx(100.0 * p.a / tot, 0), 3), pad(fx(100.0 * p.b / tot, 0), 3),
            pad(fx(100.0 * p.c / tot, 0), 3), pad(fx(100.0 * (p.pack_b + p.pack_a) / tot, 0), 4),
            "|", pad(fx(100.0 * (1.0 - p.fork) * (1.0 - 1.0 / p.lagx), 0), 4),
            pad(fx(100.0 * p.fork, 0), 4), "|", pad(fx(p.share, 2), 5),
        )
    print("")
    summary("all modeled shapes        ", errs_all)
    summary("shapes of 0.2 ms and longer", errs_long)


def preset[dtype: DType]() raises:
    """Predict the focus set on the documented quiet Machine B boot. The
    routes are the ones dispatch takes on this box (same register width and
    cache gates when it is the same CPU class); nothing is timed."""
    var sh = shapes()
    var mc = machine_b_quiet()
    # docs/SOL.md "Where the kernels stand vs SOL (f64, this boot)", with
    # the two rows the kernels have since moved: decode at 25 GFLOPS (SOL.md
    # idea 5) and sq128 at 15 us (DESIGN.md, the fork_join launcher).
    var doc = [25, 237, 285, 299, 302, 268, 255, 277, 282, 279, 270, 284, 268, 275, 258, 278]
    print("Machine B, quiet boot (docs/SOL.md), predicted from the preset:")
    show_machine(mc, simd_width_of[dtype]())
    print("")
    print("shape        M     N     K  route         tile   kc   tn | model GFLOPS | doc GFLOPS |  err%")
    var errs = List[Float64]()
    for i in range(len(doc)):
        var m = sh[1][i]
        var n = sh[2][i]
        var k = sh[3][i]
        var a = Matrix[dtype](m, k)
        var b = Matrix[dtype](k, n)
        var c = Matrix[dtype](m, n)
        fill(a, 17)
        fill(b, 13)
        clear_route()
        matmul_dispatch(c, a, b)
        var r = last_route()
        var p = predict(mc, r, m, n, k)
        var err = 100.0 * (p.gflops - Float64(doc[i])) / Float64(doc[i])
        errs.append(err if err >= 0.0 else -err)
        print(
            sh[0][i] + pad(String(m), 6) + pad(String(n), 6) + pad(String(k), 6) + "  "
            + pad(r.name(), 13) + pad(String(r.mr) + "x" + String(r.nv), 5)
            + pad(String(r.kc), 5) + pad(String(r.tile_n), 5),
            "|", pad(fx(p.gflops, 0), 12), "|", pad(String(doc[i]), 10), "|", pad(fx(err, 1), 5),
        )
    print("")
    summary("documented shapes", errs)


def summary(tag: String, mut errs: List[Float64]):
    if len(errs) == 0:
        return
    var mean = 0.0
    for i in range(len(errs)):
        mean += errs[i]
    mean /= Float64(len(errs))
    var med = median(errs)
    print(
        tag, "| count", len(errs), "| mean |err|", fx(mean, 1), "% | median |err|",
        fx(med, 1), "% | worst", fx(errs[len(errs) - 1], 1), "%",
    )


def main() raises:
    var args = argv()
    var dt = String("f64")
    var epochs = 5
    var machine_only = False
    var i = 1
    while i < len(args):
        var s = String(args[i])
        if s == "--dtype" and i + 1 < len(args):
            dt = String(args[i + 1])
            i += 1
        elif s == "--epochs" and i + 1 < len(args):
            epochs = Int(String(args[i + 1]))
            i += 1
        elif s == "--machine":
            machine_only = True
        elif s == "--preset":
            preset[DType.float64]()
            return
        i += 1
    if dt == "f32":
        run[DType.float32](epochs, machine_only)
    else:
        run[DType.float64](epochs, machine_only)
