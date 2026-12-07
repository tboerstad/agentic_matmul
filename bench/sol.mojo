"""Measures this machine's speed of light in the benchmark's own process.

The ceilings are the all-core FMA peak, the AMX tile peak, and the all-core
read bandwidth out of L3 and out of DRAM. `MachineSol.roofline` turns them
into one ceiling per shape: the compute peak, or bandwidth times the shape's
arithmetic intensity, whichever is lower. Every number is specific to the
hardware and the boot. docs/SOL.md has the analysis.
"""

from matmul.amx import (
    amx_usable,
    tile_configure,
    tile_dpbf16ps,
    tile_load,
    tile_release,
    tile_store,
    tile_zero,
)
from std.algorithm.functional import parallelize
from std.benchmark import keep
from std.collections import InlineArray
from std.memory.unsafe_pointer import alloc
from std.sys import CompilationTarget, num_physical_cores, simd_width_of
from std.time import perf_counter_ns

comptime CHAINS = 16


def _total[
    org: MutOrigin
](rates: UnsafePointer[Float64, org], cores: Int) -> Float64:
    """Add up the per-core rates and free them."""
    var total = Float64(0)
    for w in range(cores):
        total += rates[w]
    rates.free()
    return total


def _fma_chain_rate[dtype: DType](worker: Int) -> Float64:
    """GFLOPS of 16 register-resident FMA chains on one core. Each chain is
    `acc = a * acc + b` with its own start value, so none can be merged and
    both FMA ports stay full."""
    comptime W = simd_width_of[dtype]()
    var iters = 20_000_000
    var a = SIMD[dtype, W](1.0000001)
    var b = SIMD[dtype, W](0.9999999)
    var acc = InlineArray[SIMD[dtype, W], CHAINS](uninitialized=True)
    comptime for i in range(CHAINS):
        acc[i] = b * Scalar[dtype](i + 1 + worker)
    var t0 = perf_counter_ns()
    for _ in range(iters):
        comptime for i in range(CHAINS):
            acc[i] = a.fma(acc[i], b)
    var elapsed = perf_counter_ns() - t0
    comptime for i in range(CHAINS):
        keep(acc[i])
    return Float64(iters * CHAINS * W * 2) / Float64(elapsed)


def fma_peak_gflops[dtype: DType]() -> Float64:
    """All-core FMA peak for `dtype` in GFLOPS."""
    var cores = num_physical_cores()
    var rates = alloc[Float64](cores)

    def worker(w: Int) {mut rates}:
        rates[w] = _fma_chain_rate[dtype](w)

    worker(0)  # reach steady turbo before the timed run
    parallelize(worker, cores, cores)
    return _total(rates, cores)


def _amx_chain_rate(worker: Int) -> Float64:
    """GFLOPS of four tdpbf16ps accumulator chains on one core. One tile op
    is 16 x 16 x 32 multiply-adds."""
    comptime if CompilationTarget.has_intel_amx():
        var iters = 250_000
        var src = alloc[BFloat16](16 * 32)
        var out = alloc[Float32](16 * 16)
        for i in range(16 * 32):
            src[i] = BFloat16(0.001)
        tile_configure()
        comptime for t in range(4):
            tile_zero[t]()
            tile_load[4 + t](src, 64)
        var t0 = perf_counter_ns()
        for _ in range(iters):
            tile_dpbf16ps[0, 4, 6]()
            tile_dpbf16ps[1, 4, 7]()
            tile_dpbf16ps[2, 5, 6]()
            tile_dpbf16ps[3, 5, 7]()
        var elapsed = perf_counter_ns() - t0
        tile_store[0](out)
        tile_release()
        keep(out[worker])
        src.free()
        out.free()
        return Float64(iters * 4 * 16 * 16 * 32 * 2) / Float64(elapsed)
    else:
        return 0.0


def amx_peak_gflops() -> Float64:
    """All-core AMX bf16 tile peak in GFLOPS, or 0 on a machine without AMX."""
    if not amx_usable():
        return 0.0
    var cores = num_physical_cores()
    var rates = alloc[Float64](cores)

    def worker(w: Int) {mut rates}:
        rates[w] = _amx_chain_rate(w)

    worker(0)  # reach steady turbo before the timed run
    parallelize(worker, cores, cores)
    return _total(rates, cores)


def read_bandwidth_gbs(bytes_per_core: Int, sweeps: Int) -> Float64:
    """All-core read bandwidth in GB/s: every core sums its own buffer
    `sweeps` times after a warm pass. The buffer size decides which level of
    the memory hierarchy this measures."""
    var cores = num_physical_cores()
    var n = max(bytes_per_core // 8, 32)
    var buffers = alloc[Float64](cores * n)
    for i in range(cores * n):
        buffers[i] = Float64(i & 1023)
    var rates = alloc[Float64](cores)

    def worker(w: Int) {read n, read sweeps, read buffers, mut rates}:
        var buf = buffers + w * n
        var acc = InlineArray[SIMD[DType.float64, 8], 4](
            fill=SIMD[DType.float64, 8](0)
        )
        var t0 = perf_counter_ns()
        for sweep in range(sweeps + 1):
            if sweep == 1:
                t0 = perf_counter_ns()
            for i in range(0, n - 31, 32):
                comptime for v in range(4):
                    acc[v] += buf.load[width=8](i + 8 * v)
        rates[w] = Float64(n * 8 * sweeps) / Float64(perf_counter_ns() - t0)
        keep(acc[0] + acc[1] + acc[2] + acc[3])

    parallelize(worker, cores, cores)
    buffers.free()
    return _total(rates, cores)


def l3_bytes() raises -> Int:
    """The L3 size Linux reports for cpu0, in bytes."""
    var text: String
    with open("/sys/devices/system/cpu/cpu0/cache/index3/size", "r") as f:
        text = f.read()
    var kilobytes = 0
    for byte in text.as_bytes():
        if byte >= 48 and byte <= 57:
            kilobytes = kilobytes * 10 + Int(byte) - 48
    return kilobytes * 1024


@fieldwise_init
struct Roofline(ImplicitlyCopyable, Movable):
    """The ceiling for one shape, and which limit sets it."""

    var gflops: Float64
    var bandwidth_bound: Bool


@fieldwise_init
struct MachineSol(Copyable, Movable):
    """This machine's measured ceilings."""

    var fma_peak: Float64  # GFLOPS, in the dtype the kernels compute in
    var amx_peak: Float64  # GFLOPS, 0 without AMX
    var l3_bw: Float64  # GB/s
    var dram_bw: Float64  # GB/s
    var l3_size: Int  # bytes

    def roofline(self, m: Int, n: Int, k: Int, elem_bytes: Int, amx: Bool) -> Roofline:
        """The speed of light for one product. The bandwidth limit charges the
        traffic nothing can avoid (read A and B once, write C once) at the L3
        rate when all three fit in L3 and at the DRAM rate otherwise. `amx`
        picks the tile peak as the compute limit."""
        var traffic = (m * k + k * n + m * n) * elem_bytes
        var bw = self.l3_bw if traffic <= self.l3_size else self.dram_bw
        var by_bandwidth = bw * 2.0 * Float64(m * n * k) / Float64(traffic)
        var by_compute = self.amx_peak if amx else self.fma_peak
        return Roofline(min(by_compute, by_bandwidth), by_bandwidth < by_compute)


def measure_sol[compute: DType]() raises -> MachineSol:
    """Measure the ceilings for kernels that compute in `compute`."""
    var l3 = l3_bytes()
    var cores = num_physical_cores()
    return MachineSol(
        fma_peak_gflops[compute](),
        amx_peak_gflops(),
        # Three quarters of L3 across the cores stays resident. 256 MB per
        # core overflows any L3.
        read_bandwidth_gbs(l3 * 3 // 4 // cores, 300),
        read_bandwidth_gbs(256 << 20, 4),
        l3,
    )
