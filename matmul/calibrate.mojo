"""Measure a `Machine` (model.mojo) on the box this runs on.

Every probe runs on all cores at once through `fork_join`, like the kernels.
Each worker times its own reps and brackets each with an FMA burst, and the
rep's time is converted to core cycles with the clock those bursts read, so
turbo drift and time stolen by the host cancel out of every parameter. The probes are the
repo's own micro-kernel and pack routine with the operand residency
controlled, plus plain read sweeps:

  * the register tile with A, B and C in L2 at a deep and a shallow K (tile
    efficiency and the per-call cost)
  * the same tile with C spread over L3, and with A in L3 and in DRAM
  * read sweeps at L2, L3, half-L3 and DRAM sizes (stream costs, and how
    much of the L3 this process really owns)
  * the B pack from L2, L3 and DRAM at two row-segment lengths
"""

from matmul.cpu_cache import l2_cache_size, l3_cache_size
from matmul.fork_join import fork_join
from matmul.matrix import Matrix
from matmul.microkernel import full_microkernel
from matmul.model import Machine
from matmul.packed import _pack_b_slab
from std.collections import InlineArray, List
from std.memory.unsafe_pointer import alloc
from std.sys import num_physical_cores, simd_width_of, size_of
from std.sys.intrinsics import prefetch, PrefetchOptions
from std.time import perf_counter_ns

comptime _BURST = 300_000
comptime _CHAINS = 12
comptime _FMA_UNITS = 2.0


def _burst_local(iters: Int) -> Float64:
    """Core clock in GHz as the calling thread sees it: `_CHAINS` f64 FMA
    chains keep both FMA ports full for `iters` rounds, so the core retires
    `_FMA_UNITS` FMAs per cycle."""
    comptime W = simd_width_of[DType.float64]()
    var a = SIMD[DType.float64, W](1.0000001)
    var b = SIMD[DType.float64, W](0.9999999)
    var acc = InlineArray[SIMD[DType.float64, W], _CHAINS](uninitialized=True)
    comptime for i in range(_CHAINS):
        acc[i] = SIMD[DType.float64, W](Float64(i + 1))
    var t0 = perf_counter_ns()
    for _ in range(iters):
        comptime for i in range(_CHAINS):
            acc[i] = a.fma(acc[i], b)
    var t1 = perf_counter_ns()
    var s = SIMD[DType.float64, W](0)
    comptime for i in range(_CHAINS):
        s += acc[i]
    return (
        Float64(iters) * Float64(_CHAINS) / _FMA_UNITS / Float64(t1 - t0)
        + 0.0 * s.reduce_add()
    )


def clock_ghz(nw: Int) -> Float64:
    """The all-core clock: every core runs an FMA burst (about half a
    millisecond) and times it itself; the result is the mean over cores.
    Timing inside the thread keeps the reading independent of how long the
    burst is. A makespan over a short burst reads up to 15% low on a shared
    VM, because one of the cores is usually a little behind."""
    var out = alloc[Float64](nw)

    def chain(wid: Int) {read out}:
        out[wid] = _burst_local(_BURST)

    fork_join(chain, nw)
    var sum = 0.0
    for w in range(nw):
        sum += out[w]
    out.free()
    return sum / Float64(nw)


def median(mut v: List[Float64]) -> Float64:
    for i in range(1, len(v)):
        var x = v[i]
        var j = i - 1
        while j >= 0 and v[j] > x:
            v[j + 1] = v[j]
            j -= 1
        v[j + 1] = x
    return v[len(v) // 2]


def probe_cycles[F: def(Int) -> None](work: F, nw: Int, reps: Int) -> Float64:
    """Core cycles one `work(wid)` call takes while all `nw` cores run it at
    once. Each worker times its own calls and brackets each with FMA bursts
    for the clock; the result is the mean over workers of the per-worker
    median, so one slow core or a stolen time slice does not move it."""
    var cyc = alloc[Float64](nw * reps)

    def worker(wid: Int) {read work, read reps, read cyc}:
        work(wid)
        var prev = _burst_local(_BURST)
        for r in range(reps):
            var t0 = perf_counter_ns()
            work(wid)
            var t1 = perf_counter_ns()
            var cur = _burst_local(_BURST)
            cyc[wid * reps + r] = Float64(t1 - t0) * 0.5 * (prev + cur)
            prev = cur

    fork_join(worker, nw)
    var sum = 0.0
    for w in range(nw):
        var v = List[Float64]()
        for r in range(reps):
            v.append(cyc[w * reps + r])
        sum += median(v)
    cyc.free()
    return sum / Float64(nw)


def fork_cost_ns(nw: Int) -> Float64:
    """Launch and join of an empty parallel region (lower quartile of 40)."""

    def noop(wid: Int):
        pass

    var v = List[Float64]()
    for _ in range(40):
        var t0 = perf_counter_ns()
        fork_join(noop, nw)
        v.append(Float64(perf_counter_ns() - t0))
    _ = median(v)
    return v[len(v) // 4]


def straggle(nw: Int, iters: Int, reps: Int, fork_ns: Float64, mut mean_ns: Float64) -> Float64:
    """How much longer the slowest of `nw` equal workers takes than the mean
    worker, for a region of `iters` FMA rounds: the median over reps of
    (wall - fork) / mean in-thread time. Writes that mean time to `mean_ns`."""
    var t = alloc[Float64](nw)

    def chain(wid: Int) {read t, read iters}:
        var t0 = perf_counter_ns()
        var g = _burst_local(iters)
        t[wid] = Float64(perf_counter_ns() - t0) + 0.0 * g

    fork_join(chain, nw)
    var ratios = List[Float64]()
    var means = List[Float64]()
    for _ in range(reps):
        var t0 = perf_counter_ns()
        fork_join(chain, nw)
        var wall = Float64(perf_counter_ns() - t0)
        var sum = 0.0
        for w in range(nw):
            sum += t[w]
        var mean = sum / Float64(nw)
        ratios.append(max(1.0, (wall - fork_ns) / mean))
        means.append(mean)
    t.free()
    mean_ns = median(means)
    return median(ratios)


def _tile_probe[
    dtype: DType, MR: Int, NR_VECS: Int, KU: Int
](a: Matrix[dtype], nw: Int, kc: Int, jcols: Int, sweeps: Int, reps: Int, mut span: Float64) -> Float64:
    """Cycles per K-step of the real micro-kernel. Every worker sweeps all
    of `a` (rows x kc, read from source) against two private L1/L2 B panels,
    into a private C region `jcols` tiles wide. A positive `span` on entry
    asks for that many extra reps timed as a whole parallel region (the
    wall waits for the slowest worker); `span` returns their median in
    cycles per K-step."""
    comptime NELTS = simd_width_of[dtype]()
    comptime NR = NR_VECS * NELTS
    var m = a.rows
    var c = Matrix[dtype](m, nw * jcols * NR)
    for i in range(m):
        for j in range(nw * jcols * NR):
            c[i, j] = 0
    var a_view = a.noalias_view()
    var c_view = c.noalias_view()
    var bp_per = 2 * kc * NR
    var bp = alloc[Scalar[dtype]](nw * bp_per + NR, alignment=64)
    for i in range(nw * bp_per + NR):
        bp[i] = Scalar[dtype](i % 11) * 0.01
    var panels = m // MR

    def work(wid: Int) {read c_view, read a_view, read bp, read kc, read jcols, read panels, read sweeps, read bp_per}:
        var bpw = bp + wid * bp_per
        for _ in range(sweeps):
            for jp in range(jcols):
                var bp_panel = bpw + (jp % 2) * kc * NR
                var j = (wid * jcols + jp) * NR
                for ip in range(panels):
                    var i = ip * MR
                    full_microkernel[dtype, MR, NR_VECS, NELTS, NR, KU](
                        c_view.sub(i, j), a_view.addr(i, 0), 1, kc,
                        bp_panel, kc, False,
                    )

    var cyc = probe_cycles(work, nw, reps)
    var ksteps = Float64(sweeps * jcols * panels * kc)
    if span > 0.0:
        var walls = List[Float64]()
        var prev = clock_ghz(nw)
        for _ in range(Int(span)):
            var t0 = perf_counter_ns()
            fork_join(work, nw)
            var t1 = perf_counter_ns()
            var cur = clock_ghz(nw)
            walls.append(Float64(t1 - t0) * 0.5 * (prev + cur))
            prev = cur
        span = median(walls) / ksteps
    bp.free()
    return cyc / ksteps


def _tile_run[
    dtype: DType, MR: Int, NR_VECS: Int, KU: Int
](nw: Int, m: Int, kc: Int, jcols: Int, sweeps: Int, reps: Int, mut span: Float64) -> Float64:
    var a = Matrix[dtype](m, kc)
    for i in range(m):
        for j in range(kc):
            a[i, j] = Scalar[dtype]((i * 7 + j) % 13) * 0.01
    return _tile_probe[dtype, MR, NR_VECS, KU](a, nw, kc, jcols, sweeps, reps, span)


def _read_probe[dtype: DType](b: Matrix[dtype], nw: Int, bytes: Int, sweeps: Int, reps: Int) -> Float64:
    """Cycles per 64-byte line of a sequential read. Worker w sums the first
    `bytes` bytes of its own 1/nw slice of `b`'s storage."""
    comptime W = simd_width_of[dtype]()
    comptime E = size_of[Scalar[dtype]]()
    var b_view = b.noalias_view()
    var base = b_view.addr(0, 0)
    var slice = (b.rows * b.cols // nw) & ~(8 * W - 1)
    var n = min(slice, bytes // E) & ~(8 * W - 1)
    var sinks = alloc[Scalar[dtype]](nw)

    def work(wid: Int) {read base, read slice, read n, read sweeps, read sinks}:
        var p = base + wid * slice
        var acc = InlineArray[SIMD[dtype, W], 8](uninitialized=True)
        comptime for q in range(8):
            acc[q] = SIMD[dtype, W](0)
        for _ in range(sweeps):
            var i = 0
            while i < n:
                comptime for q in range(8):
                    acc[q] += (p + i).load[width=W](q * W)
                i += 8 * W
        var s = SIMD[dtype, W](0)
        comptime for q in range(8):
            s += acc[q]
        sinks[wid] = s.reduce_add()

    var cyc = probe_cycles(work, nw, reps)
    sinks.free()
    return cyc / (Float64(n * E) * Float64(sweeps) / 64.0)


def _col_probe[dtype: DType](b: Matrix[dtype], nw: Int, cols: Int, reps: Int) -> Float64:
    """Cycles per line of B for the GEMV kernel's access pattern: worker w
    takes the first `cols` columns of its own 1/nw column range of `b`, one
    16 KiB column block at a time, eight rows of B per pass over an L1 row
    of C, prefetching the same columns of the next eight rows."""
    comptime W = simd_width_of[dtype]()
    comptime E = size_of[Scalar[dtype]]()
    comptime RUN = 16384 // E
    comptime KU = 8
    var b_view = b.noalias_view()
    var k = b.rows // KU * KU
    var stride = b_view.stride
    var per = b.cols // nw
    var use = min(per, cols) // W * W
    var crow = alloc[Scalar[dtype]](nw * RUN, alignment=64)
    for i in range(nw * RUN):
        crow[i] = 0

    def work(wid: Int) {read b_view, read k, read stride, read per, read use, read crow}:
        var ci = crow + wid * RUN
        var x = SIMD[dtype, W](0.5)
        for j0 in range(wid * per, wid * per + use, RUN):
            var run = min(RUN, wid * per + use - j0)
            var base = b_view.addr(0, j0)
            for p in range(0, k, KU):
                var j = 0
                while j < run:
                    var acc = (ci + j).load[width=W]()
                    comptime for ku in range(KU):
                        prefetch[PrefetchOptions().for_read().high_locality().to_data_cache()](
                            base + (p + ku + KU) * stride + j
                        )
                        acc = x.fma((base + (p + ku) * stride + j).load[width=W](), acc)
                    (ci + j).store(acc)
                    j += W

    var cyc = probe_cycles(work, nw, reps)
    crow.free()
    return cyc / (Float64(k * use * E) / 64.0)


def _pack_probe[
    dtype: DType, NR_VECS: Int
](b: Matrix[dtype], nw: Int, kc: Int, tile_n: Int, sweeps: Int, reps: Int) -> Float64:
    """Cycles per source line of the real B pack. Worker w packs its own
    1/nw column range of `b`, K panel by K panel, slab by slab."""
    comptime NELTS = simd_width_of[dtype]()
    comptime NR = NR_VECS * NELTS
    comptime E = size_of[Scalar[dtype]]()
    var b_view = b.noalias_view()
    var k = b.rows
    var n_per = (b.cols // nw) // tile_n * tile_n
    var bp_per = kc * tile_n + NR
    var bp = alloc[Scalar[dtype]](nw * bp_per, alignment=64)
    for i in range(nw * bp_per):
        bp[i] = 0

    def work(wid: Int) {read b_view, read bp, read k, read n_per, read kc, read tile_n, read sweeps, read bp_per}:
        var bpw = bp + wid * bp_per
        for _ in range(sweeps):
            for pc in range(0, k, kc):
                var kcc = min(kc, k - pc)
                for j0 in range(wid * n_per, (wid + 1) * n_per, tile_n):
                    _pack_b_slab[dtype, NR, NR_VECS, NELTS](
                        b_view, bpw, pc, j0, kcc, tile_n
                    )

    var cyc = probe_cycles(work, nw, reps)
    bp.free()
    return cyc / (Float64(k * n_per * E) * Float64(sweeps) / 64.0)


def _filled[dtype: DType](rows: Int, cols: Int) -> Matrix[dtype]:
    var b = Matrix[dtype](rows, cols)
    for i in range(rows):
        for j in range(cols):
            b[i, j] = Scalar[dtype]((i + j) % 13) * 0.01
    return b^


def measure_machine[
    dtype: DType, MR: Int = 6, NR_VECS: Int = 4, KU: Int = 2
]() -> Machine:
    """Calibrate every `Machine` parameter for `dtype` in this process (a
    second or two). MR x NR_VECS is the register tile the kernels run on
    this target (6 x 4 on 32-register x86)."""
    comptime NELTS = simd_width_of[dtype]()
    comptime NR = NR_VECS * NELTS
    comptime E = size_of[Scalar[dtype]]()
    var nw = num_physical_cores()
    var l2 = l2_cache_size()
    if l2 <= 0:
        l2 = 1 << 20
    var l3 = l3_cache_size()
    if l3 <= 0:
        l3 = 32 << 20
    var mc = Machine()
    mc.cores = nw
    mc.fma_units = _FMA_UNITS
    mc.l2 = Float64(l2)

    var clocks = List[Float64]()
    for _ in range(15):
        clocks.append(clock_ghz(nw))
    mc.ghz = median(clocks)
    mc.fork_ns = fork_cost_ns(nw)

    var no_span = 0.0

    # Straggle: the same tile work timed as a whole parallel region against
    # its in-thread time, for regions of about 15 us, 150 us, 1.5 ms, 15 ms.
    var fork_cy = mc.fork_ns * mc.ghz
    var sp0 = 200.0
    var in0 = _tile_run[dtype, MR, NR_VECS, KU](nw, 16 * MR, 128, 1, 1, 15, sp0)
    mc.lag0 = min(1.0, max(0.0, (sp0 - fork_cy / Float64(16 * 128)) / in0 - 1.0))
    var sp1 = 100.0
    var in1 = _tile_run[dtype, MR, NR_VECS, KU](nw, 16 * MR, 256, 2, 4, 9, sp1)
    mc.lag1 = min(1.0, max(0.0, (sp1 - fork_cy / Float64(16 * 256 * 2 * 4)) / in1 - 1.0))
    var sp2 = 30.0
    var in2 = _tile_run[dtype, MR, NR_VECS, KU](nw, 16 * MR, 256, 2, 40, 7, sp2)
    mc.lag2 = min(1.0, max(0.0, sp2 / in2 - 1.0))
    var sp3 = 15.0
    var in3 = _tile_run[dtype, MR, NR_VECS, KU](nw, 16 * MR, 256, 2, 400, 3, sp3)
    mc.lag3 = min(1.0, max(0.0, sp3 / in3 - 1.0))

    # Register tile, everything in L2. At the deep K the pack-B-only
    # kernels run (a half-L2 B slab) the per-call cost vanishes and the
    # cycles per K-step are the tile efficiency; the same tile at K = 32
    # carries one call per 32 K-steps, which gives the cost per call.
    var t_tile = Float64(MR * NR_VECS) / _FMA_UNITS
    var kc_a = (l2 // 4) // (NR * E)
    var s = _tile_run[dtype, MR, NR_VECS, KU](nw, 4 * MR, kc_a, 1, 24, 9, no_span)
    var c32 = _tile_run[dtype, MR, NR_VECS, KU](nw, 16 * MR, 32, 2, 192, 9, no_span)
    var q = max(0.0, (c32 - s) * 32.0)
    mc.tile_eff = t_tile / s
    mc.call_cy = q

    # C spread over twice L2 per worker: the extra per C line.
    var c_lines = Float64(MR * NR * E) / 64.0
    var far_cols = max(4, 2 * l2 // (16 * MR * NR * E))
    var c_far = _tile_run[dtype, MR, NR_VECS, KU](nw, 16 * MR, 32, far_cols, 3, 9, no_span)
    mc.c_l3 = max(0.0, (c_far - c32) * 32.0 / c_lines)

    # A row streams from L3 and from DRAM under a half-L2 B panel.
    var a_lines = Float64(MR * E) / 64.0
    var base_a = s + q / Float64(kc_a)
    var m3 = max(2 * MR, (l3 // 24) // (kc_a * E) // MR * MR)
    var a3 = _tile_run[dtype, MR, NR_VECS, KU](nw, m3, kc_a, 2, 1, 5, no_span)
    mc.row_l3 = max(0.0, (a3 - base_a) / a_lines)
    var mm = (l3 + l3 // 2) // (kc_a * E) // MR * MR
    var am = _tile_run[dtype, MR, NR_VECS, KU](nw, mm, kc_a, 1, 1, 3, no_span)
    mc.row_mem = max(mc.row_l3, (am - base_a) / a_lines)

    # Dense streams: reads and the B pack, by source level.
    var k_s = 512
    var b_small = _filled[dtype](k_s, nw * ((l2 // 4) // (k_s * E) // (2 * NR) * (2 * NR)))
    mc.seq_l2 = _read_probe(b_small, nw, l2 // 4, 64, 9)
    mc.pack_l2 = _pack_probe[dtype, NR_VECS](b_small, nw, k_s, NR, 32, 9)

    var k_b = 2048
    var per3 = max(2 * l2, l3 // (8 * nw))
    var b_l3 = _filled[dtype](k_b, nw * (per3 // (k_b * E) // (2 * NR) * (2 * NR)))
    mc.seq_l3 = _read_probe(b_l3, nw, per3, 2, 7)
    mc.col_l3 = _col_probe(b_l3, nw, b_l3.cols, 7)
    var p3_4 = _pack_probe[dtype, NR_VECS](b_l3, nw, 2048, NR, 1, 7)
    var p3_8 = _pack_probe[dtype, NR_VECS](b_l3, nw, 256, 2 * NR, 1, 7)
    mc.hop_l3 = max(0.0, min(p3_4 - p3_8, 0.75 * p3_8) * 8.0)
    mc.pack_l3 = p3_8 - mc.hop_l3 / 8.0

    var perm = 2 * l3 // nw
    var b_mem = _filled[dtype](k_b, nw * (perm // (k_b * E) // (2 * NR) * (2 * NR)))
    mc.seq_mem = max(mc.seq_l3, _read_probe(b_mem, nw, perm, 1, 5))
    var pm_4 = _pack_probe[dtype, NR_VECS](b_mem, nw, 2048, NR, 1, 5)
    var pm_8 = _pack_probe[dtype, NR_VECS](b_mem, nw, 256, 2 * NR, 1, 5)
    mc.hop_mem = max(0.0, min(pm_4 - pm_8, 0.75 * pm_8) * 8.0)
    mc.pack_mem = pm_8 - mc.hop_mem / 8.0
    mc.c_mem = mc.c_l3 * mc.seq_mem / mc.seq_l3

    # How much of the L3 this process keeps: the GEMV stream at 1/2 and 1
    # times the nominal L3, placed between its cost at L3/8 (all L3) and at
    # 2 L3 (all DRAM).
    mc.l3 = Float64(l3)
    mc.col_mem = max(mc.col_l3, _col_probe(b_mem, nw, b_mem.cols, 3))
    var span = max(1e-9, mc.col_mem - mc.col_l3)
    var unit = l3 // (nw * k_b * E)  # columns per worker for one L3
    var at_half = _col_probe(b_mem, nw, unit // 2, 5)
    var at_1 = _col_probe(b_mem, nw, unit, 5)
    mc.mem_half = min(1.0, max(0.0, (at_half - mc.col_l3) / span))
    mc.mem_1 = min(1.0, max(mc.mem_half, (at_1 - mc.col_l3) / span))
    return mc^
