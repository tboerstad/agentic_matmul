# Probe: which schedule choice or model term explains a gap.
#
# scratch/bench.mojo says how far each scratch kernel lands from the solver's
# prediction. This file changes one thing at a time and measures the change
# against the unmodified schedule in the same process, with interleaved reps,
# so the gap can be pinned on a specific term of solver/cost_model.py. It is a
# diagnostic. The numbers that count are in scratch/bench.mojo.
#
# Three parts:
#
#   1. Thread launch: the wall time of an empty parallelize over 4 workers,
#      against the SyncSpec.fork_warm_ns the calibrated machine carries.
#   2. The register tile alone on one core, operands resident in L2: B rows
#      contiguous (what a packed panel gives) against B rows 11008 elements
#      apart (what the prefill schedule reads in place). Then the AMX K step
#      alone: tile compute with no loads, and with tile loads from L1 and L2.
#   3. Variants: each line runs a kernel with one blocking value or one
#      operand dimension changed, against the schedule's own values. The
#      ratio is variant GFLOPS / schedule GFLOPS, mean and stdev over EPOCHS
#      epochs of a peak over RUNS interleaved reps.
#
#   mojo -I . scratch/probe.mojo            5 epochs x peak of 6 reps
#   mojo -I . scratch/probe.mojo --epochs N --runs M
from matmul.matrix import Matrix
from scratch.amx import _tconfig, _tdp, _tload, _trelease, _tstore, _tzero, amx_gemm, amx_tiles_granted
from scratch.ksplit import ksplit_gemm
from scratch.packed import packed_gemm
from scratch.tile import tile_mul
from scratch.workspace import Workspace
from std.algorithm.functional import parallelize
from std.math import sqrt
from std.memory.unsafe_pointer import alloc
from std.sys import argv, simd_width_of
from std.time import perf_counter_ns


def gflops(m: Int, n: Int, k: Int, ns: Float64) -> Float64:
    return (2.0 * Float64(m) * Float64(n) * Float64(k)) / ns


def fill[dtype: DType](mut m: Matrix[dtype], seed: Int):
    for i in range(m.rows):
        for j in range(m.cols):
            m[i, j] = Scalar[dtype]((i * m.cols + j) % seed) * 0.1


def round3(x: Float64) -> Float64:
    return Float64(Int(x * 1000.0 + 0.5)) / 1000.0


# --- 1. thread launch --------------------------------------------------------


def launch_cost():
    var sink = alloc[Int](4)
    for i in range(4):
        sink[i] = 0

    def nop(wid: Int) {mut sink}:
        sink[wid] += 1

    for _ in range(50):
        parallelize(nop, 4, 4)
    var best = Float64(1e30)
    var total = Float64(0)
    var reps = 2000
    for _ in range(reps):
        var t0 = perf_counter_ns()
        parallelize(nop, 4, 4)
        var dt = Float64(perf_counter_ns() - t0)
        total += dt
        if dt < best:
            best = dt
    print(
        "  empty parallelize over 4 workers: min", round3(best / 1000.0),
        "us | mean", round3(total / Float64(reps) / 1000.0), "us | calls", sink[0] - 50,
    )
    sink.free()


# --- 2. the register tile alone ---------------------------------------------


def tile_alone[
    dtype: DType, MR: Int, NV: Int, KU: Int
](label: String, kc: Int, a_rs: Int, a_ks: Int, b_ks: Int):
    """One core, repeated calls of one tile over the same operands. A value of
    A and of B changes every call and C accumulates, so no call can be
    hoisted or dropped."""
    comptime W = simd_width_of[dtype]()
    var a_len = MR * a_rs + kc * a_ks * MR + 64
    var b_len = kc * b_ks + NV * W + 64
    var a = alloc[Scalar[dtype]](a_len, alignment=64)
    var b = alloc[Scalar[dtype]](b_len, alignment=64)
    var c = alloc[Scalar[dtype]](MR * NV * W + 64, alignment=64)
    for i in range(a_len):
        a[i] = 0.001
    for i in range(b_len):
        b[i] = 0.002
    for i in range(MR * NV * W + 64):
        c[i] = 0
    var reps = 60000000 // (kc * MR * NV)
    var best = Float64(1e30)
    for _ in range(5):
        var t0 = perf_counter_ns()
        for rep in range(reps):
            a[rep & 31] = Scalar[dtype](rep & 7) * 0.001
            b[rep & 31] = Scalar[dtype](rep & 3) * 0.001
            tile_mul[dtype, MR, NV, KU](c, NV * W, a, a_rs, a_ks, b, b_ks, kc, NV * W, True)
        var dt = Float64(perf_counter_ns() - t0)
        if dt < best:
            best = dt
    var sink = Scalar[dtype](0)
    for i in range(MR * NV * W):
        sink += c[i]
    var fl = 2.0 * Float64(reps) * Float64(kc) * Float64(MR * NV * W)
    print("  ", label, "|", round3(fl / best), "GFLOPS on one core | checksum", sink)
    a.free()
    b.free()
    c.free()


def amx_steps_alone(label: String, steps: Int, a_stride: Int, with_loads: Bool):
    """One core, the AMX K step alone: two A tile loads, two B tile loads and
    four tdpbf16ps per step, over `steps` steps, repeated. `a_stride` is the
    byte distance between the 16 rows of an A tile: 64 for rows that sit
    together, K * 2 for A read in place. With `with_loads` False the loop
    runs the four tdpbf16ps only, which is the tile compute peak."""
    var a_bytes = 32 * a_stride + steps * 64 + 4096
    var b_bytes = steps * 2048 + 4096
    var a = alloc[UInt8](a_bytes, alignment=64)
    var b = alloc[UInt8](b_bytes, alignment=64)
    var out = alloc[Float32](256, alignment=64)
    # bf16 0.001 is 0x3A83. Fill both operands with it.
    var a16 = a.bitcast[UInt16]()
    var b16 = b.bitcast[UInt16]()
    for i in range(a_bytes // 2):
        a16[i] = 0x3A83
    for i in range(b_bytes // 2):
        b16[i] = 0x3A83
    var reps = 3000000 // steps
    if not with_loads:
        reps = 300000 // steps
    var best = Float64(1e30)
    for _ in range(5):
        _tconfig()
        _tzero[0]()
        _tzero[1]()
        _tzero[2]()
        _tzero[3]()
        _tload[4](a, 64)
        _tload[5](a, 64)
        _tload[6](b, 64)
        _tload[7](b, 64)
        var t0 = perf_counter_ns()
        if with_loads:
            for _ in range(reps):
                for st in range(steps):
                    _tload[4](a + st * 64, a_stride)
                    _tload[5](a + (16 * a_stride + st * 64), a_stride)
                    _tload[6](b + st * 2048, 64)
                    _tload[7](b + (st * 2048 + 1024), 64)
                    _tdp[0, 4, 6]()
                    _tdp[1, 4, 7]()
                    _tdp[2, 5, 6]()
                    _tdp[3, 5, 7]()
        else:
            for _ in range(reps * steps):
                _tdp[0, 4, 6]()
                _tdp[1, 4, 7]()
                _tdp[2, 5, 6]()
                _tdp[3, 5, 7]()
        var dt = Float64(perf_counter_ns() - t0)
        _tstore[0](out, 64)
        _trelease()
        if dt < best:
            best = dt
    var fl = Float64(reps) * Float64(steps) * 4.0 * 16.0 * 16.0 * 32.0 * 2.0
    print(
        "  ", label, "|", Int(fl / best), "GFLOPS on one core |",
        round3(best / Float64(reps * steps)), "ns per K step | checksum", out[0],
    )
    a.free()
    b.free()
    out.free()


# --- 3. variants against the schedule ---------------------------------------


# FAM picks the driver: 0 ksplit, 1 packed with shared A, 2 packed with A in
# place, 3 AMX. `p` is the worker count (pk for ksplit, pn for the others).
def run[
    FAM: Int, dtype: DType, MR: Int, NV: Int, KU: Int
](
    mut c: Matrix[dtype],
    a: Matrix[dtype],
    b: Matrix[dtype],
    kc: Int,
    nc: Int,
    p: Int,
    mut ws: Workspace,
) raises:
    comptime if FAM == 0:
        ksplit_gemm[dtype, MR, NV, KU, 0](c, a, b, kc, nc, p, ws)
    elif FAM == 1:
        packed_gemm[dtype, MR, NV, KU, True, 0](c, a, b, kc, nc, p, ws)
    elif FAM == 2:
        packed_gemm[dtype, MR, NV, KU, False, 0](c, a, b, kc, nc, p, ws)
    else:
        # FAM 3 is only instantiated with dtype = bfloat16.
        amx_gemm(
            rebind[Matrix[DType.bfloat16]](c),
            rebind[Matrix[DType.bfloat16]](a),
            rebind[Matrix[DType.bfloat16]](b),
            kc, nc, p, False, ws,
        )


def variant[
    FAM: Int, dtype: DType, MR: Int, NV: Int, KU: Int
](
    label: String,
    m: Int, n: Int, k: Int, kc: Int, nc: Int, p: Int,
    m0: Int, n0: Int, k0: Int, kc0: Int, nc0: Int, p0: Int,
    epochs: Int,
    runs: Int,
) raises:
    """Time one variant (m, n, k, kc, nc, p) against the schedule's own
    (m0, n0, k0, kc0, nc0, p0), interleaved, and print the GFLOPS ratio."""
    var ws_v = Workspace()
    var ws_s = Workspace()
    var a = Matrix[dtype](m, k)
    var b = Matrix[dtype](k, n)
    var c = Matrix[dtype](m, n)
    var a0 = Matrix[dtype](m0, k0)
    var b0 = Matrix[dtype](k0, n0)
    var c0 = Matrix[dtype](m0, n0)
    fill(a, 17)
    fill(b, 13)
    fill(a0, 17)
    fill(b0, 13)
    run[FAM, dtype, MR, NV, KU](c, a, b, kc, nc, p, ws_v)
    run[FAM, dtype, MR, NV, KU](c0, a0, b0, kc0, nc0, p0, ws_s)

    var mean = Float64(0)
    var sq = Float64(0)
    var v_sum = Float64(0)
    var s_sum = Float64(0)
    for _ in range(epochs):
        var v_min = Float64(1e30)
        var s_min = Float64(1e30)
        for r in range(runs):
            if r % 2 == 0:
                var t0 = perf_counter_ns()
                run[FAM, dtype, MR, NV, KU](c, a, b, kc, nc, p, ws_v)
                var t1 = perf_counter_ns()
                run[FAM, dtype, MR, NV, KU](c0, a0, b0, kc0, nc0, p0, ws_s)
                var t2 = perf_counter_ns()
                v_min = min(v_min, Float64(t1 - t0))
                s_min = min(s_min, Float64(t2 - t1))
            else:
                var t0 = perf_counter_ns()
                run[FAM, dtype, MR, NV, KU](c0, a0, b0, kc0, nc0, p0, ws_s)
                var t1 = perf_counter_ns()
                run[FAM, dtype, MR, NV, KU](c, a, b, kc, nc, p, ws_v)
                var t2 = perf_counter_ns()
                s_min = min(s_min, Float64(t1 - t0))
                v_min = min(v_min, Float64(t2 - t1))
        var gv = gflops(m, n, k, v_min)
        var gs = gflops(m0, n0, k0, s_min)
        v_sum += gv
        s_sum += gs
        mean += gv / gs
        sq += (gv / gs) * (gv / gs)
    mean /= Float64(epochs)
    var sd = Float64(0)
    if epochs >= 2:
        sd = sqrt(max(0.0, (sq - Float64(epochs) * mean * mean) / Float64(epochs - 1)))
    print(
        "  ", label, "| variant", Int(v_sum / Float64(epochs)),
        "| schedule", Int(s_sum / Float64(epochs)),
        "| ratio", round3(mean), "+/-", round3(sd),
    )


def main() raises:
    var args = argv()
    var epochs = 5
    var runs = 6
    var i = 1
    while i < len(args):
        var arg = String(args[i])
        if arg == "--epochs" and i + 1 < len(args):
            epochs = Int(String(args[i + 1]))
            i += 1
        elif arg == "--runs" and i + 1 < len(args):
            runs = Int(String(args[i + 1]))
            i += 1
        i += 1

    print("=== 1. thread launch (model: SyncSpec.fork_warm_ns) ===")
    launch_cost()

    print("=== 2. register tile alone, one core, operands in L2, 512 k steps ===")
    tile_alone[DType.float64, 5, 5, 2]("f64 5x(5Z): A rows contiguous, B rows contiguous     ", 512, 1, 5, 40)
    tile_alone[DType.float64, 5, 5, 2]("f64 5x(5Z): A rows 2048 apart, B rows contiguous     ", 512, 2048, 1, 40)
    tile_alone[DType.float64, 5, 5, 2]("f64 5x(5Z): A rows contiguous, B rows 11008 apart    ", 512, 1, 5, 11008)
    tile_alone[DType.float64, 5, 5, 2]("f64 5x(5Z): A rows 2048 apart, B rows 11008 apart    ", 512, 2048, 1, 11008)
    tile_alone[DType.float64, 6, 4, 4]("f64 6x(4Z): packed A, packed B (sq2048 tile)         ", 512, 1, 6, 32)
    tile_alone[DType.float32, 6, 4, 4]("f32 6x(4Z): A rows 512 apart, packed B (sq512 tile)  ", 128, 512, 1, 64)

    if amx_tiles_granted():
        print("=== 2b. AMX K step alone, one core (model: AmxSpec tdp_cycles, tile_load_bpc, tile_load_l2_bpc) ===")
        amx_steps_alone("4 tdpbf16ps, no loads (tile compute peak)             ", 8, 64, False)
        amx_steps_alone("loads + tdp, 32 KB of tiles (L1), A rows together     ", 8, 64, True)
        amx_steps_alone("loads + tdp, 512 KB of tiles (L2), A rows together    ", 128, 64, True)
        amx_steps_alone("loads + tdp, 256 KB (L2), A rows 4096 B apart         ", 64, 4096, True)
        amx_steps_alone("loads + tdp, 256 KB (L2), A rows 4160 B apart         ", 64, 4160, True)

    print("=== 3. variants, GFLOPS ratio variant / schedule,", epochs, "epochs x peak of", runs, "===")
    print("prefill 96x11008x2048 f64, schedule kc=512 nc=80 pk=4, tile 5x(5Z) ku=2")
    variant[0, DType.float64, 5, 5, 2]("kc=64  (B chunk 64 rows: 64 pages)      ", 96, 11008, 2048, 64, 80, 4, 96, 11008, 2048, 512, 80, 4, epochs, runs)
    variant[0, DType.float64, 5, 5, 2]("kc=128                                  ", 96, 11008, 2048, 128, 80, 4, 96, 11008, 2048, 512, 80, 4, epochs, runs)
    variant[0, DType.float64, 5, 5, 2]("kc=256                                  ", 96, 11008, 2048, 256, 80, 4, 96, 11008, 2048, 512, 80, 4, epochs, runs)
    variant[0, DType.float64, 5, 5, 2]("nc=40  (one tile per chunk)             ", 96, 11008, 2048, 512, 40, 4, 96, 11008, 2048, 512, 80, 4, epochs, runs)
    variant[0, DType.float64, 5, 5, 2]("nc=320 (B chunk 1.3 MB)                 ", 96, 11008, 2048, 512, 320, 4, 96, 11008, 2048, 512, 80, 4, epochs, runs)
    variant[0, DType.float64, 5, 5, 2]("N=11009 (B row stride off the line grid)", 96, 11009, 2048, 512, 80, 4, 96, 11008, 2048, 512, 80, 4, epochs, runs)
    variant[0, DType.float64, 5, 5, 2]("K=2040 (A row stride 255 lines)         ", 96, 11008, 2040, 512, 80, 4, 96, 11008, 2048, 512, 80, 4, epochs, runs)
    variant[0, DType.float64, 5, 5, 2]("K=512 pk=1 (one slice on one core, x4)  ", 96, 11008, 512, 512, 80, 1, 96, 11008, 2048, 512, 80, 4, epochs, runs)

    print("decode 1x11008x2048 f64, schedule kc=512 nc=240 pk=4, tile 1x(15Z) ku=1")
    variant[0, DType.float64, 1, 15, 1]("kc=1 nc=11008 (B walked along its rows) ", 1, 11008, 2048, 1, 11008, 4, 1, 11008, 2048, 512, 240, 4, epochs, runs)
    variant[0, DType.float64, 1, 15, 1]("kc=8 nc=11008                           ", 1, 11008, 2048, 8, 11008, 4, 1, 11008, 2048, 512, 240, 4, epochs, runs)
    variant[0, DType.float64, 1, 15, 1]("kc=64 nc=240                            ", 1, 11008, 2048, 64, 240, 4, 1, 11008, 2048, 512, 240, 4, epochs, runs)
    variant[0, DType.float64, 1, 15, 1]("nc=120 (one tile per chunk)             ", 1, 11008, 2048, 512, 120, 4, 1, 11008, 2048, 512, 240, 4, epochs, runs)

    variant[0, DType.float64, 1, 15, 1]("pk=2 (two workers)                      ", 1, 11008, 2048, 512, 240, 2, 1, 11008, 2048, 512, 240, 4, epochs, runs)
    variant[0, DType.float64, 1, 15, 1]("pk=1 (one worker)                       ", 1, 11008, 2048, 512, 240, 1, 1, 11008, 2048, 512, 240, 4, epochs, runs)

    print("sq2048 2048x2048x2048 f64, schedule kc=1024 nc=128 pn=4, tile 6x(4Z) ku=4, shared packed A")
    variant[1, DType.float64, 6, 4, 4]("kc=512                                  ", 2048, 2048, 2048, 512, 128, 4, 2048, 2048, 2048, 1024, 128, 4, epochs, runs)
    variant[1, DType.float64, 6, 4, 4]("kc=256                                  ", 2048, 2048, 2048, 256, 128, 4, 2048, 2048, 2048, 1024, 128, 4, epochs, runs)
    variant[1, DType.float64, 6, 4, 4]("kc=256 nc=512 (slab 1 MB, panel in L1/L2)", 2048, 2048, 2048, 256, 512, 4, 2048, 2048, 2048, 1024, 128, 4, epochs, runs)
    variant[2, DType.float64, 6, 4, 4]("A read in place (packA=none)            ", 2048, 2048, 2048, 1024, 128, 4, 2048, 2048, 2048, 1024, 128, 4, epochs, runs)

    print("sq512-f32 512x512x512 f32, schedule kc=128 nc=64 pn=4, tile 6x(4Z) ku=4, A in place")
    variant[2, DType.float32, 6, 4, 4]("kc=256                                  ", 512, 512, 512, 256, 64, 4, 512, 512, 512, 128, 64, 4, epochs, runs)
    variant[2, DType.float32, 6, 4, 4]("kc=512 (no C reload between K blocks)   ", 512, 512, 512, 512, 64, 4, 512, 512, 512, 128, 64, 4, epochs, runs)
    variant[2, DType.float32, 6, 4, 4]("K=500 (A row stride off the 2 KB grid)  ", 512, 512, 500, 128, 64, 4, 512, 512, 512, 128, 64, 4, epochs, runs)
    variant[1, DType.float32, 6, 4, 4]("shared packed A (packA=shared)          ", 512, 512, 512, 128, 64, 4, 512, 512, 512, 128, 64, 4, epochs, runs)
    variant[2, DType.float32, 6, 4, 4]("M=N=K=2048 same schedule (64x the work) ", 2048, 2048, 2048, 128, 64, 4, 512, 512, 512, 128, 64, 4, epochs, runs)

    if amx_tiles_granted():
        print("sq2048-bf16 2048x2048x2048 bf16, schedule kc=2048 nc=192 pn=4, AMX 32x32 tile, A in place")
        variant[3, DType.bfloat16, 1, 1, 1]("K=2080 (A row stride 4160 B, off 4 KB)  ", 2048, 2048, 2080, 2080, 192, 4, 2048, 2048, 2048, 2048, 192, 4, epochs, runs)
        variant[3, DType.bfloat16, 1, 1, 1]("nc=32  (one panel per group)            ", 2048, 2048, 2048, 2048, 32, 4, 2048, 2048, 2048, 2048, 192, 4, epochs, runs)
        variant[3, DType.bfloat16, 1, 1, 1]("nc=96                                   ", 2048, 2048, 2048, 2048, 96, 4, 2048, 2048, 2048, 2048, 192, 4, epochs, runs)
        variant[3, DType.bfloat16, 1, 1, 1]("nc=320 (group 1.3 MB)                   ", 2048, 2048, 2048, 2048, 320, 4, 2048, 2048, 2048, 2048, 192, 4, epochs, runs)
        variant[3, DType.bfloat16, 1, 1, 1]("nc=512 (group 2 MB, the whole worker)   ", 2048, 2048, 2048, 2048, 512, 4, 2048, 2048, 2048, 2048, 192, 4, epochs, runs)
        variant[3, DType.bfloat16, 1, 1, 1]("kc=512 (K blocks through the f32 stage) ", 2048, 2048, 2048, 512, 192, 4, 2048, 2048, 2048, 2048, 192, 4, epochs, runs)
        variant[3, DType.bfloat16, 1, 1, 1]("N=2080 K=2080 (A and C off 4 KB)        ", 2048, 2080, 2080, 2080, 192, 4, 2048, 2048, 2048, 2048, 192, 4, epochs, runs)
