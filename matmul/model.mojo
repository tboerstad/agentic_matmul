"""A cycle-accounting model of the GEMM kernels. See docs/MODEL.md.

The model has two halves.

`Machine` describes the hardware with a handful of numbers, all in core
clock cycles so they survive turbo and frequency drift: how many cycles a
core spends per 64-byte cache line for each kind of memory access the
kernels make, at each cache level, plus the clock, the core count, the cache
sizes and the thread launch cost.

`predict` turns a kernel choice (`Route`, recorded by the drivers in
trace.mojo) and a shape into the cycles the busiest worker needs:

    cycles = K-steps * (tile / tile_eff + A lines * a + B lines * b)
           + tile calls * (call + C lines * c)
           + packed lines * pack

and the wall time is `cycles / GHz + fork`. Each term is counted from the
kernel's loop structure; each cost per line comes from `Machine`.

`calibrate.mojo` measures a `Machine` on the box it runs on. The presets at
the bottom describe the machines the docs were measured on.
"""

from matmul.trace import (
    Route,
    ROUTE_AMX,
    ROUTE_GEMV,
    ROUTE_GRID,
    ROUTE_NOPACK,
    ROUTE_PACKED,
)
from std.math import ceildiv

comptime LINE_BYTES: Float64 = 64.0

# A stream stays in L2 while the bytes touched between two visits to the
# same line are under half of L2, and is fully evicted at the whole L2 (a
# packed B slab runs free up to half of L2 and streams from L3 at the whole
# L2). Between the two the cost blends linearly.
comptime _L2_RAMP = 0.5


def _log10(x: Float64) -> Float64:
    """log10 for x > 0 without libm: reduce to [1, sqrt(10)) by half
    decades, then ln(y) = 2 atanh((y - 1) / (y + 1))."""
    var y = x
    var out = 0.0
    while y >= 3.1622776601683795:
        y /= 3.1622776601683795
        out += 0.5
    while y < 1.0:
        y *= 3.1622776601683795
        out -= 0.5
    var z = (y - 1.0) / (y + 1.0)
    var z2 = z * z
    var term = z
    var sum = 0.0
    for i in range(8):
        sum += term / Float64(2 * i + 1)
        term *= z2
    return out + 2.0 * sum / 2.302585092994046


def _ramp(ws: Float64, cap: Float64, start: Float64) -> Float64:
    var lo = start * cap
    if ws <= lo:
        return 0.0
    if ws >= cap:
        return 1.0
    return (ws - lo) / (cap - lo)


struct Machine(Copyable, Movable):
    """The hardware, in cycles per cache line. Costs marked "extra" are on
    top of the same access served from L2, which `tile_eff` already holds."""

    var cores: Int
    var ghz: Float64  # core clock under all-core SIMD load
    var fma_units: Float64  # FMA ports per core
    var l2: Float64  # per-core L2, bytes
    var l3: Float64  # shared L3, bytes
    # Fraction of a beyond-L2 stream served from DRAM when the whole
    # problem's footprint is half the L3 and one L3 (at two L3 it is all
    # DRAM). A machine that owns its L3 reads about (0, 0.2); a shared L3
    # loses lines to the neighbours well before it is full.
    var mem_half: Float64
    var mem_1: Float64
    var tile_eff: Float64  # register tile vs FMA peak, operands in L2
    var call_cy: Float64  # cycles per tile call (C tile load and store, L1)
    var seq_l2: Float64  # dense sequential read, cycles per line
    var seq_l3: Float64
    var seq_mem: Float64
    var col_l3: Float64  # the GEMV stream: 16 KiB column blocks, prefetched
    var col_mem: Float64
    var row_l3: Float64  # extra per line of the A row streams
    var row_mem: Float64
    var c_l3: Float64  # extra per C line loaded and stored
    var c_mem: Float64
    var pack_l2: Float64  # B pack, cycles per source line
    var pack_l3: Float64
    var hop_l3: Float64  # extra per row segment (a new page per row)
    var pack_mem: Float64
    var hop_mem: Float64
    var pack_a: Float64  # A pack (scalar transpose), cycles per line
    var fork_ns: Float64  # launch and join of one parallel region
    # Straggle: how much longer the slowest of the workers takes than the
    # mean worker, as a fraction, for regions of 15 us, 150 us, 1.5 ms and
    # 15 ms. Zero on a quiet dedicated machine.
    var lag0: Float64
    var lag1: Float64
    var lag2: Float64
    var lag3: Float64

    def __init__(out self):
        self.cores = 1
        self.ghz = 1.0
        self.fma_units = 2.0
        self.l2 = Float64(1 << 20)
        self.l3 = Float64(32 << 20)
        self.mem_half = 0.0
        self.mem_1 = 0.2
        self.tile_eff = 1.0
        self.call_cy = 0.0
        self.seq_l2 = 1.3
        self.seq_l3 = 7.0
        self.seq_mem = 14.0
        self.col_l3 = 7.0
        self.col_mem = 14.0
        self.row_l3 = 1.0
        self.row_mem = 4.0
        self.c_l3 = 7.0
        self.c_mem = 14.0
        self.pack_l2 = 5.0
        self.pack_l3 = 12.0
        self.hop_l3 = 0.0
        self.pack_mem = 8.0
        self.hop_mem = 70.0
        self.pack_a = 24.0
        self.fork_ns = 2000.0
        self.lag0 = 0.0
        self.lag1 = 0.0
        self.lag2 = 0.0
        self.lag3 = 0.0

    def extra(self, ws: Float64, total: Float64, x_l3: Float64, x_mem: Float64) -> Float64:
        """Cost per line beyond L2 for a stream whose per-core reuse distance
        is `ws` bytes, in a problem whose whole footprint is `total` bytes."""
        var f2 = _ramp(ws, self.l2, _L2_RAMP)
        var f3 = self.dram_fraction(total)
        return f2 * ((1.0 - f3) * x_l3 + f3 * x_mem)

    def dram_fraction(self, total: Float64) -> Float64:
        """Share of a beyond-L2 stream that comes from DRAM for a problem
        of `total` bytes: linear in log2(total / L3) through (1/8, 0),
        (1/2, mem_half), (1, mem_1), (2, 1)."""
        var x = _log10(total / self.l3) / 0.30102999566398120
        if x <= -3.0:
            return 0.0
        if x <= -1.0:
            return self.mem_half * (x + 3.0) / 2.0
        if x <= 0.0:
            return self.mem_half + (self.mem_1 - self.mem_half) * (x + 1.0)
        if x >= 1.0:
            return 1.0
        return self.mem_1 + (1.0 - self.mem_1) * x

    def blend(mut self, o: Self, w: Float64):
        """Move every measured parameter a fraction `w` of the way to `o`
        (a running mean over calibrations uses w = 1 / count)."""
        self.ghz += w * (o.ghz - self.ghz)
        self.mem_half += w * (o.mem_half - self.mem_half)
        self.mem_1 += w * (o.mem_1 - self.mem_1)
        self.tile_eff += w * (o.tile_eff - self.tile_eff)
        self.call_cy += w * (o.call_cy - self.call_cy)
        self.seq_l2 += w * (o.seq_l2 - self.seq_l2)
        self.seq_l3 += w * (o.seq_l3 - self.seq_l3)
        self.seq_mem += w * (o.seq_mem - self.seq_mem)
        self.col_l3 += w * (o.col_l3 - self.col_l3)
        self.col_mem += w * (o.col_mem - self.col_mem)
        self.row_l3 += w * (o.row_l3 - self.row_l3)
        self.row_mem += w * (o.row_mem - self.row_mem)
        self.c_l3 += w * (o.c_l3 - self.c_l3)
        self.c_mem += w * (o.c_mem - self.c_mem)
        self.pack_l2 += w * (o.pack_l2 - self.pack_l2)
        self.pack_l3 += w * (o.pack_l3 - self.pack_l3)
        self.hop_l3 += w * (o.hop_l3 - self.hop_l3)
        self.pack_mem += w * (o.pack_mem - self.pack_mem)
        self.hop_mem += w * (o.hop_mem - self.hop_mem)
        self.fork_ns += w * (o.fork_ns - self.fork_ns)
        self.lag0 += w * (o.lag0 - self.lag0)
        self.lag1 += w * (o.lag1 - self.lag1)
        self.lag2 += w * (o.lag2 - self.lag2)
        self.lag3 += w * (o.lag3 - self.lag3)

    def straggle(self, ns: Float64) -> Float64:
        """Wall time over mean worker time for a parallel region whose
        workers each need `ns`. The wall waits for the slowest core, and on
        a shared machine one core is usually a little behind; the gap
        shrinks as the region gets longer and the hiccups average out."""
        if self.cores <= 1 or ns <= 0.0:
            return 1.0
        # Linear in log10(duration) between the four measured points.
        var x = _log10(ns / 15e3)
        if x <= 0.0:
            return 1.0 + self.lag0
        if x >= 3.0:
            # Past 15 ms the hiccups average out like a random walk.
            return 1.0 + self.lag3 * (15e6 / ns) ** 0.5
        if x < 1.0:
            return 1.0 + self.lag0 + (self.lag1 - self.lag0) * x
        if x < 2.0:
            return 1.0 + self.lag1 + (self.lag2 - self.lag1) * (x - 1.0)
        return 1.0 + self.lag2 + (self.lag3 - self.lag2) * (x - 2.0)

    def peak_gflops(self, lanes: Int) -> Float64:
        """All-core FMA peak for a vector of `lanes` elements."""
        return Float64(self.cores) * self.ghz * Float64(lanes) * 2.0 * self.fma_units


struct Prediction(Copyable, Movable):
    """Cycles on the busiest worker, by cause, and the totals they imply."""

    var modeled: Bool
    var tile: Float64  # the FMAs at the port limit
    var loss: Float64  # tile inefficiency with everything in L2
    var call: Float64  # per-call C load and store from L1
    var a: Float64  # A stream from beyond L2
    var b: Float64  # B stream from beyond L2
    var c: Float64  # C tiles from beyond L2
    var pack_b: Float64
    var pack_a: Float64
    var share: Float64  # the busiest worker's share of the work, times cores
    var fork: Float64  # launch cost as a fraction of the wall time
    var lagx: Float64  # wall over mean worker time (straggle)
    var ns: Float64  # wall time
    var gflops: Float64
    var eta: Float64  # fraction of the all-core FMA peak

    def __init__(out self):
        self.modeled = False
        self.tile = 0.0
        self.loss = 0.0
        self.call = 0.0
        self.a = 0.0
        self.b = 0.0
        self.c = 0.0
        self.pack_b = 0.0
        self.pack_a = 0.0
        self.share = 1.0
        self.fork = 0.0
        self.lagx = 1.0
        self.ns = 0.0
        self.gflops = 0.0
        self.eta = 0.0

    def cycles(self) -> Float64:
        return (
            self.tile + self.loss + self.call + self.a + self.b + self.c
            + self.pack_b + self.pack_a
        )


def predict(mc: Machine, r: Route, m: Int, n: Int, k: Int) -> Prediction:
    """Time of one C = A * B of shape (m, k) x (k, n) on route `r`."""
    var p = Prediction()
    if r.family == ROUTE_AMX or r.lanes == 0:
        return p^
    var cores = Float64(mc.cores)
    var fm = Float64(m)
    var fn_ = Float64(n)
    var fk = Float64(k)
    var e = Float64(r.ebytes)
    var se = Float64(r.sbytes)
    var lanes = Float64(r.lanes)
    var peak_cy = lanes * 2.0 * mc.fma_units  # flops per core cycle
    var flops = 2.0 * fm * fn_ * fk
    var total = (fm * fk + fk * fn_ + fm * fn_) * se
    var d_seq3 = mc.seq_l3 - mc.seq_l2
    var d_seqm = mc.seq_mem - mc.seq_l2
    var shared = 0.0  # share of the work bound by the shared DRAM bandwidth

    if r.family == ROUTE_GEMV:
        # Each worker streams its column chunk of B once. One line of B
        # carries 64 / sbytes multiply-adds, far below what the FMA ports
        # could do in the time the line takes to arrive.
        var line_elems = 64 // r.sbytes
        var chunk = min(n, ceildiv(ceildiv(n, mc.cores), line_elems) * line_elems)
        var frac = Float64(chunk) / fn_
        var lines = fk * Float64(chunk) * se / LINE_BYTES
        var ws = fk * Float64(chunk) * se
        var stream = lines * (
            mc.seq_l2
            + mc.extra(ws, total, mc.col_l3 - mc.seq_l2, mc.col_mem - mc.seq_l2)
        )
        p.tile = frac * flops / peak_cy
        p.b = max(0.0, stream - p.tile)
        p.share = frac * cores
        # DRAM bandwidth is one shared pool: when a worker falls behind, the
        # others' lines arrive faster, so only the cache-fed part straggles.
        shared = mc.dram_fraction(total) * _ramp(ws, mc.l2, _L2_RAMP)
    elif (
        r.family == ROUTE_PACKED or r.family == ROUTE_GRID
        or r.family == ROUTE_NOPACK
    ):
        var mr = Float64(r.mr)
        var nr = Float64(r.nv) * lanes
        var b_lines = nr * e / LINE_BYTES  # B lines per K-step
        var a_lines = mr * se / LINE_BYTES  # A lines per K-step
        var c_lines = mr * nr * se / LINE_BYTES  # C lines per tile call
        var t_tile = mr * Float64(r.nv) / mc.fma_units
        var frac: Float64
        var kc: Float64
        var ws_a: Float64
        var ws_b: Float64
        var ws_c: Float64
        var calls: Float64
        var pack_lines = 0.0
        var pack_ws = 0.0
        var lpr = 1.0  # source lines per packed row segment
        var a_pack_lines = 0.0
        if r.family == ROUTE_PACKED:
            kc = Float64(min(r.kc, k))
            var panels = Float64(ceildiv(k, max(1, min(r.kc, k))))
            var tiles = ceildiv(n, r.tile_n)
            var cols = Float64(min(n, ceildiv(tiles, mc.cores) * r.tile_n))
            frac = cols / fn_
            var slab = kc * Float64(ceildiv(r.tile_n, r.nv * r.lanes)) * nr * e
            ws_b = slab + mr * kc * e
            if r.pack_a == 2:
                ws_a = fm * fk * e + slab
                a_pack_lines = fm * fk * se / LINE_BYTES / cores
            elif r.pack_a == 1:
                ws_a = fm * kc * e + slab
                a_pack_lines = fm * fk * se / LINE_BYTES
            else:
                ws_a = fm * kc * se + slab
            ws_c = fm * cols * se + ws_a
            calls = (fm / mr) * (cols / nr) * panels
            pack_lines = fk * cols * se / LINE_BYTES
            pack_ws = fk * cols * se + ws_c
            lpr = Float64(r.tile_n) * se / LINE_BYTES
        elif r.family == ROUTE_GRID:
            kc = fk
            frac = 1.0 / cores
            var slab = fk * nr * e
            var cols_w = Float64(ceildiv(ceildiv(n, r.nv * r.lanes), mc.cores))
            var blocked = (
                ceildiv(m, r.mr) > 8 and cols_w > 1.0
                and cols_w * slab <= Float64(1 << 20)
            )
            if blocked:
                ws_b = cols_w * slab + 8.0 * mr * fk * se
                ws_a = ws_b
            else:
                ws_b = slab + mr * fk * e
                ws_a = fm * fk * se + slab
            ws_c = fm * fn_ * se / cores + ws_a
            calls = (fm / mr) * (fn_ / nr) / cores
            # Each worker packs its own columns plus one boundary column.
            pack_lines = fk * min(fn_, fn_ / cores + nr) * se / LINE_BYTES
            pack_ws = fk * fn_ * se / cores + ws_c
            lpr = nr * se / LINE_BYTES
        else:
            var rows = Float64(ceildiv(m, mc.cores))
            frac = rows / fm
            kc = fk if r.kc == 0 else Float64(min(r.kc, k))
            ws_b = kc * fn_ * se + mr * kc * se
            ws_a = ws_b
            ws_c = rows * fn_ * se + ws_b
            calls = (rows / mr) * (fn_ / nr) * (fk / kc)
        var ksteps = frac * (fm / mr) * (fn_ / nr) * fk
        p.share = frac * cores
        p.tile = ksteps * t_tile
        p.loss = ksteps * t_tile * (1.0 / mc.tile_eff - 1.0)
        p.call = calls * mc.call_cy
        p.b = ksteps * b_lines * mc.extra(ws_b, total, d_seq3, d_seqm)
        p.a = ksteps * a_lines * mc.extra(ws_a, total, mc.row_l3, mc.row_mem)
        p.c = calls * c_lines * mc.extra(ws_c, total, mc.c_l3, mc.c_mem)
        p.pack_b = pack_lines * (
            mc.pack_l2
            + mc.extra(
                pack_ws, total,
                mc.pack_l3 + mc.hop_l3 / lpr - mc.pack_l2,
                mc.pack_mem + mc.hop_mem / lpr - mc.pack_l2,
            )
        )
        p.pack_a = a_pack_lines * mc.pack_a
    else:
        return p^
    p.modeled = True
    var work_ns = p.cycles() / mc.ghz
    p.lagx = 1.0 + (mc.straggle(work_ns) - 1.0) * (1.0 - shared)
    p.ns = work_ns * p.lagx + (mc.fork_ns if mc.cores > 1 else 0.0)
    p.fork = (mc.fork_ns if mc.cores > 1 else 0.0) / p.ns
    p.gflops = flops / p.ns
    p.eta = p.gflops / mc.peak_gflops(r.lanes)
    return p^


def amx_stream_eff(mc: Machine, level: Int) -> Float64:
    """Fraction of the register-only tile rate that the AMX kernel keeps
    when its operand tiles stream from cache `level` (1, 2 or 3). One K-step
    is four tdpbf16ps (16 cycles each at the tile unit's limit) fed by 64
    lines of tile loads; the two limits add in quadrature. docs/MODEL.md."""
    var core = 64.0
    var per_line = 0.65
    if level == 2:
        per_line = mc.seq_l2
    elif level >= 3:
        per_line = mc.seq_l3
    var data = 64.0 * per_line
    return core / (core * core + data * data) ** 0.5


# ---------------------------------------------------------------------------
# Presets: machines the docs were measured on, for predictions without a
# calibration run. docs/MODEL.md lists where each number comes from.
# ---------------------------------------------------------------------------


def machine_b_quiet() -> Machine:
    """Machine B (Granite Rapids 2.10 GHz, 4 cores, 2 MB L2, 260 MB L3) on
    the quiet boot docs/SOL.md reports. Clock and stream costs come from
    that boot's speed-of-light run (FMA 310 GFLOPS, L3 108 GB/s, DRAM
    57 GB/s; a bandwidth of G GB/s over P cores is P * GHz * 64 / G cycles
    per line). The per-line pack, A, C and call costs are the ones
    calibrate.mojo measures on the same CPU model. The L3 is its own and
    nothing straggles."""
    var mc = Machine()
    mc.cores = 4
    mc.ghz = 310.0 / (4.0 * 32.0)
    mc.l2 = Float64(2 << 20)
    mc.l3 = Float64(260 << 20)
    mc.mem_half = 0.0
    mc.mem_1 = 0.2
    mc.tile_eff = 0.985
    mc.call_cy = 80.0
    mc.seq_l2 = 1.3
    mc.seq_l3 = 4.0 * mc.ghz * 64.0 / 108.0
    mc.seq_mem = 4.0 * mc.ghz * 64.0 / 57.0
    mc.col_l3 = mc.seq_l3
    mc.col_mem = mc.seq_mem
    mc.row_l3 = 0.3
    mc.row_mem = 2.0
    mc.c_l3 = 5.0
    mc.c_mem = 10.0
    mc.pack_l2 = 6.5
    mc.pack_l3 = 12.5
    mc.hop_l3 = 0.0
    mc.pack_mem = 9.0
    mc.hop_mem = 56.0
    mc.fork_ns = 2000.0
    return mc^


def machine_haswell() -> Machine:
    """The 2-core Haswell-EP AVX2 box (2.30 GHz, 256 KB L2, 45 MB L3). f64
    FMA peak 81 GFLOPS at 4 lanes gives the clock; DRAM bandwidth is the
    17 GB/s its decode roofline implies; the L3 bandwidth and the per-line
    costs are assumed in proportion (unmeasured)."""
    var mc = Machine()
    mc.cores = 2
    mc.ghz = 81.0 / (2.0 * 16.0)
    mc.l2 = Float64(256 << 10)
    mc.l3 = Float64(45 << 20)
    mc.mem_half = 0.0
    mc.mem_1 = 0.2
    mc.tile_eff = 0.92
    mc.call_cy = 100.0
    mc.seq_l2 = 1.3
    mc.seq_mem = 2.0 * mc.ghz * 64.0 / 17.0
    mc.seq_l3 = 0.5 * mc.seq_mem
    mc.col_l3 = mc.seq_l3
    mc.col_mem = mc.seq_mem
    mc.row_l3 = 1.0
    mc.row_mem = 3.0
    mc.c_l3 = mc.seq_l3
    mc.c_mem = mc.seq_mem
    mc.pack_l2 = 6.5
    mc.pack_l3 = 1.3 * mc.seq_l3
    mc.hop_l3 = 0.0
    mc.pack_mem = mc.seq_mem
    mc.hop_mem = 0.0
    mc.fork_ns = 2000.0
    return mc^
