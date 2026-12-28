"""f16 GEMM on bf16 AMX tiles for up to 32 columns, for a target with AMX-BF16 but
no AMX-FP16.

The split of every value into a hi and a lo part and the three products per tile
are those of hilo.mojo. That kernel splits a block of A for several K steps ahead,
which pays when many panels of B read it. With one panel each part is read once,
and the block being read, the next one being written and B together overflow the L1
(108 KB at 9 steps). Here the split runs one 32-deep K step ahead of the products,
in a ring of two 4 KB slots, and the sums stay in the tiles over the whole of K.
"""

from matmul.amx import (
    _amx_configure,
    _amx_release,
    _tile_dpbf16ps,
    _tile_load,
    _tile_store,
    _tile_zero,
    amx_awake,
    amx_note_awake,
    amx_threads_done,
)
from matmul.cpu_cache import physical_cores
from matmul.fork_join import fork_join, pool_warm_peek
from matmul.hilo import _F16, _STEP, _Top, _claim, _special, _split_b, _split_row, _store_c
from matmul.matrix import Matrix
from matmul.tile import Tile
from matmul.workspace import Scratch
from std.atomic import Atomic
from std.math import ceildiv
from std.sys import CompilationTarget
from std.sys.intrinsics import PrefetchOptions, prefetch

comptime _Bytes = Pointer[UInt8, MutUntrackedOrigin]
# Bytes before the split B of a thread: two ring slots and a block of sums.
comptime _ROOM = 3 * _STEP + 256
comptime _NEAR = PrefetchOptions().for_read().high_locality().to_data_cache()
comptime _FAR = PrefetchOptions().for_read().medium_locality().to_data_cache()


struct _Ahead[a_org: ImmOrigin](Movable):
    """One 32-row by 32-deep piece of A to split, `live` rows and `depth` values of
    each real."""

    var src: Pointer[Float16, Self.a_org]
    var step: Int
    var live: Int
    var depth: Int
    var dst: _Bytes

    def __init__(out self, a: Tile[_F16, Self.a_org], i: Int, live: Int, s: Int, dst: _Bytes):
        self.src = a.addr(i, 32 * s)
        self.step = a.stride
        self.live = live
        self.depth = a.cols - 32 * s
        self.dst = dst

    @always_inline
    def rows[NEXT: Bool](self, r0: Int, r1: Int, mut top: _Top):
        # Prefetched: these rows two K steps on, since a row of a deep A is a new
        # stream for the prefetchers, and with NEXT the same step 32 rows on.
        var t = top
        for r in range(r0, r1):
            var live = r < self.live
            var p = self.src + (r * self.step if live else 0)
            prefetch[_NEAR](p + 64)
            comptime if NEXT:
                prefetch[_FAR](p + 32 * self.step)
            _split_row(p, self.depth if live else 0, self.dst + (r // 16) * 1024 + (r % 16) * 64, t)
        top = t


@always_inline
def _ring_kernel[
    R: Int, N: Int, NEXT: Bool, a_org: ImmOrigin
](
    a: Tile[_F16, a_org], i: Int, rows: Int, next: Int, next_rows: Int, bp: _Bytes,
    ring: _Bytes, slot: Int, acc: Pointer[Float32, MutUntrackedOrigin], mut top: _Top,
) -> Int:
    """R x N tiles of sums for `rows` rows from i, over all of K, stored at `acc`
    as `_kernel` does. Slot `slot` of the ring holds the first step of these rows,
    and the returned one that of the `next_rows` rows from `next` (none if 0)."""

    @always_inline
    def dot() {}:
        _tile_dpbf16ps[0, 4, 6]()
        comptime if N == 2:
            _tile_dpbf16ps[1, 4, 7]()
        comptime if R == 2:
            _tile_dpbf16ps[2, 5, 6]()
            comptime if N == 2:
                _tile_dpbf16ps[3, 5, 7]()

    var steps = ceildiv(a.cols, 32)
    var w = slot
    _tile_zero[0]()
    _tile_zero[1]()
    _tile_zero[2]()
    _tile_zero[3]()
    for s in range(steps):
        var x = ring + w * _STEP
        var y = bp + s * _STEP
        w = 1 - w
        var on = s + 1 < steps
        var count = rows if on else next_rows
        var ahead = _Ahead(a, i if on else next, count, s + 1 if on else 0, ring + w * _STEP)
        var all = 0 if count == 0 else (16 if count <= 16 else 32)

        @always_inline
        def load_b(off: Int) {imm y}:
            _tile_load[6](y + off, 64)
            comptime if N == 2:
                _tile_load[7](y + off + 1024, 64)

        load_b(0)
        _tile_load[4](x + 2048, 64)
        comptime if R == 2:
            _tile_load[5](x + 3072, 64)
        dot()
        ahead.rows[NEXT](0, all // 3, top)
        _tile_load[4](x, 64)
        comptime if R == 2:
            _tile_load[5](x + 1024, 64)
        dot()
        ahead.rows[NEXT](all // 3, 2 * all // 3, top)
        load_b(2048)
        dot()
        ahead.rows[NEXT](2 * all // 3, all, top)
    _tile_store[0](acc, 64)
    comptime if N == 2:
        _tile_store[1](acc + 256, 64)
    comptime if R == 2:
        _tile_store[2](acc + 512, 64)
        comptime if N == 2:
            _tile_store[3](acc + 768, 64)
    return w


def _ring_worker[
    NEXT: Bool, a_org: ImmOrigin, b_org: ImmOrigin, c_org: MutOrigin
](
    c: Tile[_F16, c_org], a: Tile[_F16, a_org], b: Tile[_F16, b_org], buf: _Bytes, pre: Int,
    x: Int, w: Int, ctrs: Pointer[Int64, MutUntrackedOrigin], stop: Pointer[Int64, MutUntrackedOrigin],
):
    """The rows of thread `x` of `w`, 32 at a time, then rows left in the ranges of
    the others. Each thread splits all of B for itself: lines that another core has
    just written come over slowly (82x32x578 on 4 cores 41 us with a shared copy,
    11 us without). Sets `stop` at an inf or a NaN."""
    var m = a.rows
    var n = b.cols
    var blocks = ceildiv(m, 32)
    var acc = (buf + 2 * _STEP).unsafe_bitcast[Float32]()
    var top = _Top(0)
    var bs = buf + _ROOM
    if pre != 0:
        bs = _Bytes(unsafe_from_address=pre)
    else:
        top = _split_b(b, 0, n, 0, b.rows, 0, bs, top)
    _amx_configure()
    var at = _claim(ctrs, x, w, 1, 0, blocks, True)
    var slot = 0
    if at >= 0:
        _Ahead(a, 32 * at, min(32, m - 32 * at), 0, buf).rows[False](0, 32, top)
    while at >= 0:
        var next = _claim(ctrs, x, w, 1, 0, blocks, True)
        var i = 32 * at
        var rows = min(32, m - i)
        var ni = 32 * max(next, 0)
        var nrows = min(32, m - ni) if next >= 0 else 0
        if rows > 16 and n > 16:
            slot = _ring_kernel[2, 2, NEXT](a, i, rows, ni, nrows, bs, buf, slot, acc, top)
        elif rows > 16:
            slot = _ring_kernel[2, 1, NEXT](a, i, rows, ni, nrows, bs, buf, slot, acc, top)
        elif n > 16:
            slot = _ring_kernel[1, 2, NEXT](a, i, rows, ni, nrows, bs, buf, slot, acc, top)
        else:
            slot = _ring_kernel[1, 1, NEXT](a, i, rows, ni, nrows, bs, buf, slot, acc, top)
        if _special(top):
            _ = stop.unsafe_bitcast[Atomic[Int64]]()[].fetch_add(1)
        if stop.unsafe_bitcast[Atomic[Int64]]()[].load() != 0:
            break
        _store_c(c, acc.as_imm(), i, 0, rows, n)
        at = next
    _amx_release()


def f16_ring_gemm[NEXT: Bool = False](
    mut c: Matrix[_F16], a: Matrix[_F16], b: Matrix[_F16], workers: Int, pre: Int = 0,
) -> Bool:
    """C = A * B for up to 32 columns, rows shared out over up to `workers` threads.
    False, with C undefined, when A or B holds an inf or a NaN. `pre` is the address
    of B split by `hilo_split_b` (`b` is then read only for its shape), 0 to split it
    here. NEXT prefetches the next block of rows of A into the L2 (1.0-1.2x with an
    A past the L2, 0.8x once K passes about 5000).
    The caller guarantees AMX-BF16 (`amx_bf16_usable`)."""
    comptime if not CompilationTarget.has_intel_amx():
        # The tile intrinsics cannot be selected without the feature.
        return False
    if b.cols > 32:
        return False
    var cv = c.noalias_view()
    var av = a.noalias_view()
    var bv = b.noalias_view()
    var blocks = ceildiv(a.rows, 32)
    var w = max(1, min(workers, blocks))
    # A spare page between the threads. After them a line per thread that counts its
    # rows handed out, and one for `stop`.
    var per = (_ROOM + (ceildiv(a.cols, 32) * _STEP if pre == 0 else 0) + 8191) & ~4095
    var ws = Scratch(per * w + 64 * (w + 1) + 4096, huge=True)
    var base = _Bytes(unsafe_from_address=(Int(ws.ptr) + 4095) & ~4095)
    var ctrs = (base + per * w).unsafe_bitcast[Int64]()
    var stop = ctrs + 8 * w
    for x in range(w):
        ctrs[8 * x] = Int64((x * blocks) // w)
    stop[0] = 0

    def work(x: Int) {imm}:
        _ring_worker[NEXT](cv, av, bv, base + x * per, pre, x, w, ctrs, stop)

    fork_join(work, w)
    amx_threads_done(w)
    var ok = stop[0] == 0
    ws.release()
    return ok


def f16_ring_ok(m: Int, n: Int, k: Int, workers: Int) -> Bool:
    """The shapes for this kernel on one thread, or on four.

    Emerald Rapids, random shapes in turns with the routes before it, in one
    process. One core: 1.25x (geometric mean of 150 with 12 to 32 columns;
    2355x16x959 2.1x, 1917x32x857 1.7x, 742x32x1466 1.5x). Out: 9 columns or
    fewer, where the dot products of widedots.mojo lead (571x5x1980 0.6x), and
    few rows with a short K or few columns (33x26x383 0.93x, 34x12x639 0.75x), and
    from 17 columns a K past 9000 (300x32x30000 0.84x, 40x32x20000 0.62x).

    Four: 1.2x (80 shapes; 6450x13x1931 1.85x, 135x32x487 1.7x). Out: fewer rows
    than give each thread a block or two (96x21x481 0.72x), and a K deep against
    the rows, where a split of K leads (162x20x4739 0.79x, 300x32x20000
    0.83x). Under 230 rows that starts past K 2500 (171x32x2053 1.69x)."""
    if n > 32 or k < 14:
        return False
    if workers == 1:
        # Every block of 32 rows reads all of the split B, 1.1 MB at K 9000.
        if k > 9000 and n > 16:
            return False
        if m >= 49:
            return n >= 14 or (n >= 11 and m >= 65) or (n >= 10 and m >= 200)
        return m >= 22 and n >= 20 and k >= 600
    if workers != 4 or n < 11 or m < 129:
        return False
    if m < 230:
        return k <= (max(8 * m, 2500) if n > 16 else 8 * m)
    return k <= 7500 or m > 512


def f16_ring_run(
    mut c: Matrix[_F16], a: Matrix[_F16], b: Matrix[_F16], workers: Int, pre: Int = 0,
) -> Bool:
    """`f16_ring_gemm` with the prefetch that suits the shape."""
    var ok: Bool
    if workers == 1 and a.cols < 3000:
        ok = f16_ring_gemm[True](c, a, b, workers, pre)
    else:
        ok = f16_ring_gemm(c, a, b, workers, pre)
    # Not on smaller calls: the clock read costs them.
    if ok and a.rows * b.cols * a.cols >= (1 << 19):
        amx_note_awake()
    return ok


def f16_ring_now(m: Int, n: Int, k: Int) -> Bool:
    """Whether a product of 2^19 multiply-adds or more on one core, or 2^21 on four,
    runs on this kernel (`f16_ring_run` with all cores) at this moment. Smaller ones
    get to it from `f16_pick_try`. Four cores from 2^18: 1.23x in one process with
    that (64 random shapes), but 0.99x in separate ones (24)."""
    var work = m * n * k
    var cores = physical_cores()
    if work < (1 << (19 if cores == 1 else 21)) or not f16_ring_ok(m, n, k, cores):
        return False
    # The next routes ask again, so this question leaves no trace.
    if cores == 1:
        return work >= (1 << 21) or amx_awake[False](m, n, 2 * k // 3)
    return work >= (1 << 27) or pool_warm_peek()
