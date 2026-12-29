"""bf16 GEMM on AMX tiles for a shallow K and a narrow N: the workers split the
rows, and each one keeps its own copy of B.

The sweep of amx.mojo spends much of its time on these shapes outside the tile
products: storing the accumulators, rounding them into C, and moving operands
through the L2. Here each worker packs all of B into its L2 once, copies A
into the L1 one block of 32 rows (16 if there are few) at a time, and overlaps the end of a block with
the products of the next one. The accumulator tiles are stored one by one as
the next block first writes them, and the rows of C are rounded between its K
steps. The core runs the vector instructions while the tile unit works.

No two workers write the same row of C, so no line of C bounces between cores
within a call. The row blocks are claimed one at a time, so a slow core hands
its rows to the others; since each worker has all of B, taking over a block
costs no extra packing.
"""

from matmul.amx import (
    _AMX_NAP_BYTES,
    _HAS_AVX512_BF16,
    _amx_geometry_bf16,
    _amx_configure,
    _amx_release,
    _amx_stay_awake,
    _tile_dpbf16ps,
    _tile_load,
    _tile_load_nt,
    _tile_store,
    _tile_zero,
    amx_bf16_gemm_geo,
    amx_loop,
    amx_shape_ok,
    amx_threads_done,
)
from matmul.bf16few import bf16_row_bands_gemm, bf16_row_bands_ok
from matmul.cpu_cache import physical_cores
from matmul.fork_join import amx_recent, fork_join, pool_active_within, pool_ready
from matmul.hilo import _claim
from matmul.matrix import Matrix
from matmul.tile import Tile
from matmul.workspace import Scratch
from std.math import ceildiv
from std.sys import CompilationTarget
from std.sys.intrinsics import llvm_intrinsic, masked_load, masked_store, prefetch, PrefetchOptions

comptime _BF = DType.bfloat16
comptime _V32 = SIMD[DType.bfloat16, 32]
comptime _Bytes = Pointer[UInt8, MutUntrackedOrigin]
comptime _CPtr = Pointer[BFloat16, MutUntrackedOrigin]
comptime _Accs = Pointer[Float32, MutUntrackedOrigin]
# One K step of a 32-row (32-column) operand block: its two 1 KB tiles.
comptime _STEP = 2048
# Bytes added per 32-column panel of the packed B (see hilo.mojo).
comptime _SKEW = 256


@always_inline
def _lanes32(count: Int) -> SIMD[DType.bool, 32]:
    var lane = SIMD[DType.int16, 32]()
    comptime for e in range(32):
        lane[e] = Int16(e)
    return lane.lt(SIMD[DType.int16, 32](Int16(count)))


@always_inline
def _narrow_row(src: _Accs) -> _V32:
    """32 accumulators (two tiles side by side) rounded to bf16."""
    var lo = src.unsafe_load[width=16]()
    var hi = (src + 16).unsafe_load[width=16]()
    comptime if _HAS_AVX512_BF16:
        return llvm_intrinsic["llvm.x86.avx512bf16.cvtne2ps2bf16.512", _V32](hi, lo)
    else:
        return lo.join(hi).cast[DType.bfloat16]()


struct _BPack(TrivialRegisterPassable):
    """Where a pair-interleaved B lies: 32-column panels `panel` bytes apart,
    in each the 32-deep K steps `step` apart, the second 16-column tile `hi`
    past the first, and rows of `stride` bytes."""

    var base: _Bytes
    var panel: Int
    var step: Int
    var hi: Int
    var stride: Int

    @always_inline
    def __init__(out self, base: _Bytes, panel: Int, step: Int, hi: Int, stride: Int):
        self.base = base
        self.panel = panel
        self.step = step
        self.hi = hi
        self.stride = stride


struct _CBlock(TrivialRegisterPassable):
    """A block of up to 32 x 32 elements of C."""

    var ptr: _CPtr
    var step: Int
    var rows: Int
    var cols: Int

    @always_inline
    def __init__(out self, ptr: _CPtr, step: Int, rows: Int, cols: Int):
        self.ptr = ptr
        self.step = step
        self.rows = rows
        self.cols = cols

    @no_inline
    def store_edge(self, acc: _Accs):
        """Round a block of any size."""
        var mask = _lanes32(self.cols)
        for r in range(self.rows):
            masked_store[32](_narrow_row(acc + 32 * r), self.ptr + r * self.step, mask)


@always_inline
def _rows[U: Int](acc: _Accs, c: _CBlock, at: Int):
    """Round rows `at` .. `at` + U of a block with all its 32 rows."""
    if c.cols == 32:
        comptime for r in range(U):
            (c.ptr + (at + r) * c.step).unsafe_store(0, _narrow_row(acc + 32 * (at + r)))
    else:
        var mask = _lanes32(c.cols)
        comptime for r in range(U):
            masked_store[32](_narrow_row(acc + 32 * (at + r)), c.ptr + (at + r) * c.step, mask)


@always_inline
def _store_tiles[R: Int, N: Int](acc: _Accs):
    """The accumulators, row after row: 32 floats (128 bytes) per C row."""
    _tile_store[0](acc, 128)
    comptime if N == 2:
        _tile_store[1](acc + 16, 128)
    comptime if R == 2:
        _tile_store[2](acc + 512, 128)
        comptime if N == 2:
            _tile_store[3](acc + 528, 128)


@always_inline
def _kernel[
    R: Int, N: Int, U: Int
](
    ab: _Bytes, bp: _Bytes, b: _BPack, steps: Int, acc: _Accs, held: Bool, prev: _CBlock,
    cur: _CBlock, ahead: Bool,
):
    """R x N accumulator tiles (tmm0-3) over `steps` K steps, B's panel
    at `bp`; the result stays in the tiles. With `held` they still hold the block before, which goes to
    `acc` one tile at a time between the first products and is rounded into
    `prev`, U rows after each step. That block has all 32 rows; it may be one
    or two tiles wide, and tiles it did not use are stored too and masked off.
    With `ahead` the lines of `cur` are prefetched for write at the same
    pace."""

    @always_inline
    def turn[t: Int, off: Int]() {imm acc, imm held}:
        if held:
            _tile_store[t](acc + off, 128)
        _tile_zero[t]()

    @always_inline
    def load_ab(s: Int) {imm ab, imm bp, imm b}:
        var x = ab + s * _STEP
        var y = bp + s * b.step
        comptime if R == 2 and N == 2:
            _tile_load_nt[6](y, b.stride)
            _tile_load_nt[7](y + b.hi, b.stride)
        else:
            _tile_load[6](y, b.stride)
            comptime if N == 2:
                _tile_load[7](y + b.hi, b.stride)
        _tile_load[4](x, 64)
        comptime if R == 2:
            _tile_load[5](x + 1024, 64)

    var at = 0
    load_ab(0)
    turn[0, 0]()
    _tile_dpbf16ps[0, 4, 6]()
    comptime if N == 2:
        turn[1, 16]()
        _tile_dpbf16ps[1, 4, 7]()
    comptime if R == 2:
        turn[2, 512]()
        _tile_dpbf16ps[2, 5, 6]()
        comptime if N == 2:
            turn[3, 528]()
            _tile_dpbf16ps[3, 5, 7]()
    comptime if R == 2 and N == 1:
        # The block before may have been two tiles wide.
        if held:
            _tile_store[1](acc + 16, 128)
            _tile_store[3](acc + 528, 128)
    if held:
        _rows[U](acc, prev, 0)
        at = U
    for s in range(1, steps):
        load_ab(s)
        _tile_dpbf16ps[0, 4, 6]()
        comptime if N == 2:
            _tile_dpbf16ps[1, 4, 7]()
        comptime if R == 2:
            _tile_dpbf16ps[2, 5, 6]()
            comptime if N == 2:
                _tile_dpbf16ps[3, 5, 7]()
        if held and at < 32:
            _rows[U](acc, prev, at)
            at += U
        if ahead and (s - 1) * U < 32:
            comptime for r in range(U):
                var row = (s - 1) * U + r
                if row < cur.rows:
                    prefetch[PrefetchOptions().for_write().high_locality().to_data_cache()](
                        cur.ptr + row * cur.step
                    )
    if held:
        while at < 32:
            _rows[U](acc, prev, at)
            at += U


@always_inline
def _pack_a[a_org: ImmOrigin](a: Tile[_BF, a_org], i: Int, rows: Int, dst: _Bytes):
    """The `rows` rows of A from row i as 1 KB tiles, two per K step, K padded
    with zeros to whole steps and the rows to whole tiles."""
    var k = a.cols
    var whole = k // 32
    var left = k - 32 * whole
    var mask = _lanes32(left)
    var copied = 0
    for r in range(rows):
        copied += 2 * k
        if copied >= _AMX_NAP_BYTES:
            copied = 0
            # Tiles 0 to 3 may still hold the block before.
            _amx_stay_awake[7, 4, 6]()
        var src = a.addr(i + r, 0)
        var out = (dst + 64 * r).unsafe_bitcast[BFloat16]()
        for s in range(whole):
            (out + s * 1024).unsafe_store(0, (src + 32 * s).unsafe_load[width=32]())
        if left > 0:
            (out + whole * 1024).unsafe_store(0, masked_load[32](src + 32 * whole, mask, _V32(0)))
    for r in range(rows, 16 * ceildiv(rows, 16)):
        var out = (dst + 64 * r).unsafe_bitcast[BFloat16]()
        for s in range(ceildiv(k, 32)):
            (out + s * 1024).unsafe_store(0, _V32(0))


@always_inline
def _put_pair(d: _Bytes, v0: _V32, v1: _V32):
    var iv = v0.interleave(v1)
    var p = d.unsafe_bitcast[BFloat16]()
    p.unsafe_store(0, iv.slice[32, offset=0]())
    (p + 32).unsafe_store(0, iv.slice[32, offset=32]())


@no_inline
def _pack_b[b_org: ImmOrigin](b: Tile[_BF, b_org], panel: Int, dst: _Bytes):
    """All of B pair-interleaved, one 32-column panel every `panel` bytes: per
    row pair 128 bytes, the rows of its two 16-column tiles side by side. K is
    padded with zeros to whole 32-row steps."""
    var k = b.rows
    var full = b.cols // 32
    var left = b.cols - 32 * full
    var mask = _lanes32(left)
    var copied = 0
    for p in range(k // 2):
        copied += 128 * full
        if copied >= _AMX_NAP_BYTES:
            copied = 0
            _amx_stay_awake[7, 4, 6]()
        var r0 = b.addr(2 * p, 0)
        var r1 = b.addr(2 * p + 1, 0)
        var d = dst + 128 * p
        for t in range(full):
            _put_pair(d, (r0 + 32 * t).unsafe_load[width=32](), (r1 + 32 * t).unsafe_load[width=32]())
            d = d + panel
        if left > 0:
            _put_pair(d, masked_load[32](r0 + 32 * full, mask, _V32(0)), masked_load[32](r1 + 32 * full, mask, _V32(0)))
    for p in range(k // 2, 16 * ceildiv(k, 32)):
        for t in range(ceildiv(b.cols, 32)):
            var v = _V32(0)
            if 2 * p < k:
                v = masked_load[32](b.addr(2 * p, 32 * t), _lanes32(b.cols - 32 * t), _V32(0))
            _put_pair(dst + 128 * p + t * panel, v, _V32(0))


struct _Sweep(Movable):
    """The block of C whose accumulators are still in the tiles."""

    var held: Int  # 10 R + N of that block, 0 when there is none
    var acc: _Accs
    var c: _CBlock
    var ahead: Bool

    def __init__(out self, c: _CBlock, acc: _Accs, ahead: Bool):
        self.held = 0
        self.acc = acc
        self.c = c
        self.ahead = ahead

    @no_inline
    def flush(mut self):
        if self.held == 0:
            return
        if self.held == 22:
            _store_tiles[2, 2](self.acc)
        elif self.held == 21:
            _store_tiles[2, 1](self.acc)
        elif self.held == 12:
            _store_tiles[1, 2](self.acc)
        else:
            _store_tiles[1, 1](self.acc)
        self.c.store_edge(self.acc)
        self.held = 0

    @always_inline
    def block[R: Int, N: Int](mut self, ab: _Bytes, bp: _Bytes, b: _BPack, steps: Int, c: _CBlock):
        """The products of block `c`, storing the one before on the way."""
        if self.held != 10 * R + N and (R == 1 or self.held < 20) or self.c.rows < 32:
            self.flush()
        var held = self.held != 0

        @always_inline
        def go[U: Int]() {imm ab, imm bp, imm b, imm steps, imm self, imm held, imm c}:
            _kernel[R, N, U](ab, bp, b, steps, self.acc, held, self.c, c, self.ahead)

        if steps >= 9:
            go[4]()
        elif steps >= 5:
            go[8]()
        elif steps >= 3:
            go[16]()
        else:
            go[32]()
        self.held = 10 * R + N
        self.c = c


@always_inline
def _next_block(ctrs: Pointer[Int64, MutUntrackedOrigin], wi: Int, workers: Int, blocks: Int, last: Int) -> Int:
    """The row block after `last`, -1 when none is left. One thread just counts:
    the shared counter would make it wait for its tile products (4% on small
    calls)."""
    if workers == 1:
        return last + 1 if last + 1 < blocks else -1
    return _claim(ctrs, wi, workers, 1, 0, blocks, True)


def _worker[
    a_org: ImmOrigin, b_org: ImmOrigin
](
    c: Tile[_BF, MutUntrackedOrigin], a: Tile[_BF, a_org], b: Tile[_BF, b_org],
    wi: Int, workers: Int, ab: _Bytes, ctrs: Pointer[Int64, MutUntrackedOrigin],
    pre: _BPack, height: Int,
):
    """Packs B behind the A block at `ab`, unless `pre` holds it, and takes
    blocks of `height` rows (32 or 16) until none is left."""
    var m = a.rows
    var n = b.cols
    var blocks = ceildiv(m, height)
    var steps = ceildiv(a.cols, 32)
    var tiles = ceildiv(n, 32)
    var panel = steps * _STEP + _SKEW
    var acc = (ab + panel).unsafe_bitcast[Float32]()
    var own = ab + panel + 4096
    var packed = pre.panel > 0
    var bpk = pre if packed else _BPack(own, panel, _STEP, 64, 128)
    # Prefetching C pays at a shallow K only (653x238x84 1.08x, 392x906x66
    # 1.14x; level to 0.97x past K 200).
    var sw = _Sweep(_CBlock(c.addr(0, 0), c.stride, 0, 0), acc, a.cols <= 160)
    var next = _next_block(ctrs, wi, workers, blocks, -1)
    if next < 0:
        return
    _amx_configure()
    _amx_stay_awake[7, 4, 6]()
    if not packed:
        _pack_b(b, panel, own)
    while next >= 0:
        var i = height * next
        var rows = min(height, m - i)
        _pack_a(a, i, rows, ab)
        for t in range(tiles):
            var j = 32 * t
            var cols = min(32, n - j)
            var cb = _CBlock(c.addr(i, j), c.stride, rows, cols)
            var pb = bpk.base + t * bpk.panel
            if rows > 16 and cols > 16:
                sw.block[2, 2](ab, pb, bpk, steps, cb)
            elif rows > 16:
                sw.block[2, 1](ab, pb, bpk, steps, cb)
            elif cols > 16:
                sw.block[1, 2](ab, pb, bpk, steps, cb)
            else:
                sw.block[1, 1](ab, pb, bpk, steps, cb)
        next = _next_block(ctrs, wi, workers, blocks, next)
    sw.flush()
    if workers == 1:
        _amx_release(m * n * a.cols)
    else:
        _amx_release()


def bf16_rows_gemm(mut c: Matrix[_BF], a: Matrix[_BF], b: Matrix[_BF], workers: Int, pre: Int = 0, pre_panel: Int = 0):
    """C = A * B (see the module docstring), on up to `workers` threads, in
    blocks of 32 rows, or of 16 where that leaves a worker without one. `pre`
    is the address of B prepacked by `PackedB` with `pre_panel` bytes per
    32-column panel (B is then read only for its shape), 0 to pack it here.
    The caller guarantees AMX-BF16 (`amx_bf16_usable`)."""
    comptime if not CompilationTarget.has_intel_amx():
        # The tile intrinsics cannot be selected without the feature.
        return
    var height = 32 if ceildiv(a.rows, 32) >= workers else 16
    var mb = ceildiv(a.rows, height)
    var w = min(mb, max(1, workers))
    var panel = ceildiv(a.cols, 32) * _STEP + _SKEW
    # The A block, the accumulators, the B panels, and a page between workers.
    var per = (panel * (1 + (ceildiv(b.cols, 32) if pre == 0 else 0)) + 4096 + 8191) & ~4095
    var ws = Scratch(per * w + 64 * w + 4096, huge=True)
    var base = _Bytes(unsafe_from_address=(Int(ws.ptr) + 4095) & ~4095)
    var ctrs = (base + per * w).unsafe_bitcast[Int64]()
    for x in range(w):
        (ctrs + 8 * x)[0] = Int64((x * mb) // w)
    var cv = c.noalias_view()
    var ct = Tile[_BF, MutUntrackedOrigin](
        _CPtr(unsafe_from_address=Int(cv.ptr)), cv.rows, cv.cols, cv.stride
    )
    var av = a.noalias_view()
    var bv = b.noalias_view()

    # A `PackedB` tile: one whole-K panel after the other.
    var bpk = _BPack(_Bytes(unsafe_from_address=pre if pre != 0 else Int(base)), pre_panel, 1024, pre_panel // 2, 64)

    def work(x: Int) {imm ct, imm av, imm bv, imm w, imm base, imm per, imm ctrs, imm bpk, imm height}:
        _worker(ct, av, bv, x, w, base + x * per, ctrs, bpk, height)

    fork_join(work, w)
    # A call on one core says nothing about the others' tile units, and the
    # stamp cost tiny calls 10% (see `amx_bf16_gemm_geo`).
    if w > 1 or a.rows * a.cols * b.cols > (1 << 21):
        amx_threads_done(w)
    ws.release()


def _few_rows_ok(m: Int, n: Int, k: Int) -> Bool:
    """The products past 2^21 of 60 to 128 rows for `bf16_rows_gemm` on 3 or 4
    cores, in blocks of 16 rows where 32 leave a worker idle. The main sweep
    splits their columns, and with a ragged N its workers share a line in every
    row of C. Emerald Rapids, 4 cores, against that sweep: 82x211x171 1.5x,
    95x374x81 1.9x, 88x108x221 1.4x. Out: a longer K (67x132x499 0.7x), a wide
    N with it (82x366x372 0.7x, 80x260x340 0.85x) and fewer rows (55x295x213 0.9x)."""
    var cores = physical_cores()
    if cores < 3 or cores > 4 or m < 60 or m > 128 or n % 32 == 0 or n < 50:
        return False
    if m * n * k <= (1 << 21) or k < 48:
        return False
    return (n <= 300 and k <= 300) or (n <= 220 and k <= 350) or (n <= 420 and k <= 120)


def bf16_rows_ok(m: Int, n: Int, k: Int) -> Bool:
    """The bf16 shapes `bf16_rows_gemm` takes from the main AMX sweep, warm
    (see `bf16_rows_workers`). Emerald Rapids, both kernels taking turns in one
    process, random shapes in this range: 1.08-1.20x on 4 cores (geometric
    mean of 160, from a disturbed to a calm host; 1.09x right after an f32
    300^3 call) and 1.05-1.11x on one core.

    4 cores from 2^21: 200x400 to 2000x200 at K 70-270 read 1.0-1.3x
    (805x216x221 1.22x, 2064x209x249 1.23x, 300x160x116 1.28x). Up to
    2^21 both run on one core, unless `bf16_loop_gemm` takes the product.

    Over a prepacked B, whose sweep skips the pack too: 0.94-1.9x, median
    1.10x (30 shapes; 391x64x108 1.9x, 112x212x221 1.24x).

    Out, where the sweep was level or ahead: K past 248 (1998x195x272 0.90x,
    744x201x256 0.91x, 367x774x354 aside); N past 400, or 320 on one core (1274x429x242 0.95x, 0.85x on one core);
    under 80 columns past K 240 (1101x53x265 0.92x), under 104 past 1200 rows
    (2508x99x176 0.88x on one core), under 128 at a K multiple of 32
    (1685x97x96 0.93x, 370x112x224 0.95x), under 50 from 2^21 (959x41x208
    0.88x); N past 240 from 10^8 (2446x265x224 0.82x, 1793x365x186 0.88x).
    On several cores also N a multiple of 32 unless M is well over N and K is
    ragged: the sweep can then split the columns without sharing lines of C,
    and packs less B (256^3 0.74x, 320^3 0.67x, 311x320x192 0.80x). From 2^21
    fewer row blocks than cores (55x295x213 0.54x)."""
    var work = m * n * k
    if _few_rows_ok(m, n, k):
        return True
    if m < 48 or n < 36 or n > 400 or k < 48 or k > 248 or work < (1 << 19):
        return False
    if work > (1 << 21) and (k < 64 or n < 50):
        return False
    if work > 100_000_000 and n > 240:
        return False
    if k % 32 == 0 and (n > 288 or n < 128):
        return False
    if (n < 80 and k > 240) or (n < 104 and m > 1200):
        return False
    var cores = physical_cores()
    if cores > 1:
        if n % 32 == 0 and (k % 32 == 0 or 5 * m < 9 * n):
            return False
        # On more cores than measured, at least four row blocks for each copy
        # of B, whose pack costs about two.
        var blocks = cores if cores <= 4 else 4 * cores
        return work <= (1 << 21) or ceildiv(m, 32) >= blocks
    return n <= 320


def bf16_rows_workers(m: Int, n: Int, k: Int) -> Int:
    """How many threads to run a shape of `bf16_rows_ok` on at this moment, 0
    to leave it to the main sweep, for products `_loop_workers` does not
    thread. Past 2^22, where the sweep always threads, it holds up better when
    calls come milliseconds apart (1477x118x250 0.88x). From 2^21 to 2^22 all
    cores only right after another AMX call, as in `_amx_workers`, and only
    while the helpers are up. Up to 2^21 the calling thread, not past 320
    columns. Under 64 columns or K `bf16_small_ok` decides."""
    var cores = physical_cores()
    var alone = 1 if 64 <= n <= 320 and k >= 64 else 0
    if cores == 1:
        return alone
    var work = m * n * k
    if work > (1 << 22):
        return cores if pool_active_within(200_000) else 0
    if work <= (1 << 21):
        return alone
    if pool_ready(cores) and amx_recent(60_000):
        return cores
    return 0


def bf16_short_ok(m: Int, n: Int, k: Int) -> Bool:
    """The bf16 products with K from 8 to 15, on 17 rows or more, for one thread
    of `bf16_rows_gemm` while the tile unit is awake, and for all of them in a
    loop (`bf16_loop_gemm`). `amx_shape_ok` leaves them to the AVX-512 routes,
    because the main sweep runs their half-empty K steps slower than those.
    Emerald Rapids, 60 random shapes in loops, against AVX-512: 1.8x on one
    core and 1.95x on four (geometric means), 0.96x at worst. The last line is
    where one thread meets AVX-512, by the count of tile products.

    Out: a C so large that `amx_shape_ok` picks the main sweep, which is then
    about twice as fast (1057x566x14, 1002x689x10)."""
    if k < 8 or k > 15 or m < 17 or n < 12 or (m < 32 and n > 400) or n > 1800:
        return False
    if amx_shape_ok(m, n, k):
        return False
    return m * n * k >= 20000 + 1000 * (ceildiv(m, 16) * ceildiv(n, 16))


def _bf16_shallow_ok(m: Int, n: Int, k: Int) -> Bool:
    """The products with K from 5 to 7 that run faster on the tiles than on
    AVX-512, although at least three quarters of each A tile are zeros: past
    2^20 multiply-adds on one core and from 2^22 on two to four.

    Emerald Rapids, separate processes, against AVX-512, in loops: 58 random
    shapes to 2^27 on four cores 1.1-1.6x (K 7 1.1-1.6x, K 5 1.1-1.25x), 40 on
    one core 0.95-2.0x (geometric mean 1.4x). Below those sizes, and with fewer
    rows or columns (152x6510x5 0.83x, 14239x51x6 0.91x; on one core 52x8640x6
    0.82x), AVX-512 leads or is level, and also with a very wide N
    (2000x20000x5 0.77x, 1200x24000x7 0.91x; on one core 1000x20000x5 0.77x,
    250x15000x6 0.93x). K 4 gains 1.0-1.2x at best and stays there."""
    if k < 5 or k > 7 or n > (14000 if k == 7 else 10500):
        return False
    var work = m * n * k
    var cores = physical_cores()
    if cores == 1:
        return work > (1 << 20) and m >= 64 and n >= 12
    return cores <= 4 and work >= (1 << 22) and n >= 64 and m >= (200 if k >= 6 else 256)


def bf16_sweep_cold_ok(m: Int, n: Int, k: Int) -> Bool:
    """Whether a product of `bf16_short_sweep_ok` from 2^20 multiply-adds up
    earns back the wake-up of a sleeping tile unit in one call.

    From K = 8 it does. With K from 5 to 7 and calls 4 ms apart, fewer rows lose
    to AVX-512 (211x6915x6 0.62x, 520x6000x6 0.77x; on one core 85x5012x6 0.65x,
    760x900x7 0.72x) and more rows still win (1359x10310x6 1.11x, 2020x3487x7
    1.35x; on one core 1007x2258x7 1.29x, 3859x64x6 1.29x)."""
    if k >= 8:
        return True
    if physical_cores() == 1:
        if m < 750:
            # Calls this long never look awake to `amx_awake`: 200x12000x7
            # and 700x4000x7 1.5x in loops, 300x6000x5 0.93x 4 ms apart.
            return m >= 200 and m * n * k >= (3 << 22)
        return m * n * k >= (3 << 21) or n <= 64
    return m >= 900


def bf16_short_sweep_ok(m: Int, n: Int, k: Int) -> Bool:
    """The products with K from 5 to 7 of `_bf16_shallow_ok`, and those with K
    from 8 to 15 and a C smaller than `amx_shape_ok` asks for, that the main
    sweep (`amx_bf16_gemm`) still runs faster than AVX-512 and than
    `bf16_rows_gemm`. Under 2^20 the caller also asks whether the tile
    unit is awake (90x700x9 0.83x when calls are 60 ms apart).

    Emerald Rapids, one core, 25 random shapes with 20000 elements of C and
    more, in loops against the faster of those two: 1.0-2.0x (63x1905x12 2.0x,
    149x792x12 1.6x, 1348x163x11 1.5x, 27x712x13 level). Out: a smaller C
    (0.8-1.0x), fewer than 96 columns (506x84x15 0.92x) and nearly empty tiles
    (18x1300x9 0.89x, 20x1100x8 0.91x).

    On four cores AVX-512 uses all of them from 2^19 and leads up to 2^21
    (229x471x10 0.66x). From there the sweep reads 1.3-1.8x in loops
    (382x467x13 1.8x, 1235x225x11 1.3x) and 1.0-2.2x with calls 60 ms apart
    (16 shapes, geometric mean 1.6x), also where it stays on one thread. More
    than four cores are unmeasured."""
    if k < 8:
        return _bf16_shallow_ok(m, n, k)
    if k > 15 or m < 17 or n < 32 or m * n < 20000 or amx_shape_ok(m, n, k):
        return False
    var work = m * n * k
    if work >= (1 << 19) and physical_cores() > 1:
        return work >= (1 << 21) and m >= 128 and physical_cores() <= 4
    return n >= 96 and work >= 20000 + 1250 * (ceildiv(m, 16) * ceildiv(n, 16))


def bf16_small_ok(m: Int, n: Int, k: Int) -> Bool:
    """The products on tiles that one thread of `bf16_rows_gemm` runs faster than
    one of the main sweep, besides those of `bf16_rows_ok`. Emerald Rapids, 60
    random shapes with K from 16 up, in loops: 1.08x on one core and 1.17x on
    four, up to 2.1x. Out, against that sweep: a large C at one K step
    (241x206x28 0.82x, 93x382x27 0.84x, 201x127x32 0.87x), few rows with a
    longer K and N (18x156x132 0.83x, 19x84x115 0.87x), and from 2^19 a narrow
    N or a longer K (562x13x218 0.91x, 739x29x197 0.87x), from 2^20 also 33 to
    48 columns (512x36x96 0.87x, 470x43x96 0.77x).

    K 5 to 7 (`_bf16_shallow_ok`) takes it on one core while C has under 2^20
    elements (2249x256x7 1.15x, 881x448x7 1.11x of the main sweep)."""
    if k < 8:
        return physical_cores() == 1 and m >= 64 and n >= 32 and m * n < (1 << 20) and _bf16_shallow_ok(m, n, k)
    if k < 16:
        return bf16_short_ok(m, n, k) and not bf16_short_sweep_ok(m, n, k)
    if m < 17 or n > 420:
        return False
    if k <= 32:
        return n <= 128 and m * n <= 20000
    var work = m * n * k
    if work < (1 << 19):
        return m >= 32 or k <= 64 or n <= 64
    # On whole tiles of N and K the sweep reads A in place (one core, 16 shapes
    # 1.0-1.3x, 256x32x160 1.28x, 512x32x128 1.11x).
    if work >= (1 << 20) and ((n > 32 and n <= 48) or (n | k) % 32 == 0):
        return False
    return work <= (1 << 21) and k <= 160 and n >= 20 and n <= 100 and m >= 32


def bf16_rows_cost(m: Int, n: Int, k: Int) -> Int:
    """The estimated time of `bf16_rows_gemm` on one core with the tile unit
    awake, from 49 rows on, in 1/100 ns: the tile products, tiles of C, rows of
    C, tiles of A and rows of B it takes. The weights are a least squares fit to
    1440 random shapes up to 2^20 multiply-adds in loops on an Emerald Rapids
    core, half of them within 10%. One tile of columns has weights of its own."""
    var at = ceildiv(m, 16)
    var nt = ceildiv(n, 16)
    var steps = ceildiv(k, 32)
    if nt == 1:
        return 4080 + 2495 * at * steps + 237 * m + 292 * k
    return 1109 * at * nt * steps + 1597 * at * nt + 1037 * at * steps + (63 * m + 248 * k) * ceildiv(n, 32)


def _loop_rows_ok(m: Int, n: Int, k: Int, workers: Int) -> Bool:
    """The products up to 2^21 the row split takes in a loop: those it needs
    long enough for on one core that the threads pay. Emerald Rapids, 4 cores,
    against the fastest other kernel on one core or several, by that time: from
    2.4 us on 1.22x faster (441 random shapes, 0.84x at worst), at 2.0 to 2.4 us
    1.09x (0.92x at worst), below that slower. Out: 48 rows and fewer, which
    make three blocks of 16 (0.3-0.9x under 2^19), and a K under 12 with a wide
    N, which AVX-512 runs on all cores from 2^19 (54x1179x9 0.69x, 154x788x8
    0.75x; 776x97x9 1.4x)."""
    if m <= 48 or k > 500:
        return False
    # AVX-512 threads these over every core from 2^19, and more than four cores
    # are not measured.
    if k < 16 and m * n * k >= (1 << 19) and (n > 400 and k < 12 or physical_cores() > 4):
        return False
    if bf16_rows_cost(m, n, k) * (workers - 1) < 185_000 * workers:
        return False
    # Under 0.85M multiply-adds this split takes 5 or 15 us from one run to the
    # next on 100 columns and more, and AVX-512 6 us each time (187x310x11 0.42x,
    # 206x325x9 0.61x, 95x623x13 0.56x).
    if k < 16:
        var work = m * n * k
        return n < 100 or work < (1 << 19) or work >= 850_000
    # One thread of the main sweep, on whole tiles, is faster than this split on
    # four: 1.0-1.5x (35 shapes, 128x32x256 1.5x). At 96 rows it is slower
    # (96x32x288 0.81x).
    return n != 32 or m <= 96 or m > 192 or k < 192 or k % 32 != 0


def _loop_columns_ok(m: Int, n: Int, k: Int, workers: Int) -> Bool:
    """The products up to 2^21 the main sweep takes in a loop, with a j-tile
    or more for each worker. Whole j-tiles, so that no two workers share a
    line of C, against one core, in one process: 128^3 1.9x (the row split
    1.4x), 32x128x387 2.3x, 12x416x375 3.0x, 63x608x19 2.4x. Level: under 32
    rows past 1400 columns (17x1568x33, 31x1920x32), and under four row blocks
    on few j-tiles with a short K (59x192x64, 72x160x38). With a ragged N the workers share a line in every row of C, so
    few rows and many columns: 28x986x54 1.4x, 13x1070x98 1.3x;
    11x2051x48 and 14x2464x25 level, 57x471x44 0.92x, 67x164x139 0.8x,
    80x300x80 0.75x."""
    var work = m * n * k
    if work < (5 << 17) or ceildiv(n, 32) < workers or m < 9 or k < 16:
        return False
    if n % 32 != 0:
        return work >= (1 << 20) and 500 <= n <= 1400 and n >= 16 * m
    if m < 32:
        return n <= 1400
    return ceildiv(m, 32) >= workers or n >= 224 or (k >= 48 and work >= (3 << 18))


def bf16_loop_gemm(mut c: Matrix[_BF], a: Matrix[_BF], b: Matrix[_BF], pre: Int = 0, pre_panel: Int = 0) -> Bool:
    """C = A * B on several cores for a product of 2^17 to 2^21 multiply-adds
    (to 2^22 at K under 16; from 2^19 over a prepacked B), 2-6 us on one core,
    if it is one of a loop of them or follows a threaded AMX call (`amx_loop`).
    False, with nothing done, otherwise. `pre` and `pre_panel` as in
    `bf16_rows_gemm`.

    Emerald Rapids, 4 cores, against one core, 40 random shapes in loops of
    their own, separate processes: 1.0-2.5x, geometric mean 1.6x (32 more with
    under 32 rows or 33 columns 0.9-2.3x, 1.5x). Spaced calls
    and bursts of three stay on one core. At most four threads: more are not
    measured."""
    var m = a.rows
    var n = b.cols
    var k = a.cols
    var work = m * n * k
    var least = 1 << 17
    if pre != 0:
        least = 1 << 19
    # Past 2^21 the main sweep leads at K under 16, apart from a narrow C.
    var most = (1 << 22) if k < 16 and bf16_short_ok(m, n, k) and not bf16_short_sweep_ok(m, n, k) else (1 << 21)
    if work < least or work > most:
        return False
    var workers = min(physical_cores(), 4)
    if workers < 2:
        return False
    var columns = _loop_columns_ok(m, n, k, workers)
    var rows = _loop_rows_ok(m, n, k, workers)
    var bands = pre == 0 and bf16_row_bands_ok(m, n, k)
    if not (rows or columns or bands) or not amx_loop(workers):
        return False
    if bands:
        bf16_row_bands_gemm(c, a, b, workers)
        return True
    if rows and not (columns and n % 32 == 0 and (n == 128 or n >= 224 or k % 32 == 0)):
        bf16_rows_gemm(c, a, b, workers, pre, pre_panel)
        return True
    var g = _amx_geometry_bf16(m, k, n, True, True)
    # Packed in the call for up to 48 rows, B stays in the L1 and loads plain;
    # the hinted loads picked at a deep K cost 1.06-1.39x there (12x416x375).
    # Over a prepacked B or past 48 rows they pay (1.02-1.12x).
    var nt = 0 if pre == 0 and m <= 48 else g[4]
    amx_bf16_gemm_geo(c, a, b, g[0], g[1], g[2], workers, g[3], nt, pre=pre)
    return True
