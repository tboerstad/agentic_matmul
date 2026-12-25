"""bf16 GEMM on AMX tiles for up to 16 rows.

With so few rows each B element takes part in at most 16 products, and the
time goes into reading B. The sweep of amx.mojo works on 32 columns of B at a
time, so it crosses all K rows of B once per 32 columns, and four of its eight
tiles stand ready for 32 rows that these shapes do not have. Here one tile
holds all rows of A, and the four accumulators cover 64 columns: half as many
passes over B, each reading two whole lines of a row.

Each 32-deep step of B is pair-interleaved into a 4 KB buffer in the L1 right
before its four tile products, so the packed B is never written to the L2.
The tiles for A and C are configured with as many rows as A has, which makes
a tile product on 4 rows take a quarter of the time of one on 16.

On several cores the workers split the columns, or K where the columns are few
and K is deep: each worker then sums its part of K, and the caller adds the
parts and rounds them into C.
"""

from matmul.amx import (
    amx_awake,
    amx_loop,
    amx_note_awake,
    amx_one_caller,
    amx_small_bf16_ok,
    _amx_pack_step_ragged,
    _amx_release,
    _amx_store_c_pair,
    _amx_store_c_tile,
    _tile_dpbf16ps,
    _tile_load,
    _tile_load_nt,
    _tile_store,
    _tile_zero,
    amx_threads_done,
)
from matmul.cpu_cache import physical_cores
from matmul.fork_join import fork_join, pool_is_warm, pool_ready
from matmul.matrix import Matrix
from matmul.tile import Tile
from matmul.workspace import Scratch
from std.math import ceildiv
from std.memory import stack_allocation
from std.sys import CompilationTarget
from std.sys.intrinsics import PrefetchOptions, llvm_intrinsic, prefetch

comptime _BF = DType.bfloat16
comptime _BPtr = Pointer[BFloat16, MutUntrackedOrigin]
comptime _Accs = Pointer[Float32, MutUntrackedOrigin]
comptime _READ = PrefetchOptions().for_read().high_locality().to_data_cache()
# The accumulators of one strip of 64 columns: four 16x16 tiles.
comptime _STRIP = 1024


@always_inline
def _configure(rows: Int):
    """Tiles 0-3 (accumulators) and 4 (A) get `rows` rows, tiles 5-7 (B) 16."""
    var cfg = stack_allocation[64, UInt8, alignment=64]()
    for i in range(64):
        cfg[i] = 0
    cfg[0] = 1
    comptime for t in range(8):
        cfg[16 + 2 * t] = 64
        cfg[48 + t] = UInt8(rows) if t < 5 else 16
    llvm_intrinsic["llvm.x86.ldtilecfg", NoneType](cfg)


@always_inline
def _pack_pair[
    b_org: ImmOrigin
](row: Pointer[BFloat16, b_org], stride: Int, dst: _BPtr):
    """Two rows of B by 32 columns, pair-interleaved into one row of each of the
    two 1 KB tiles at `dst`."""
    var iv = row.unsafe_load[width=32]().interleave((row + stride).unsafe_load[width=32]())
    dst.unsafe_store(offset=0, val=iv.slice[32, offset=0]())
    (dst + 512).unsafe_store(offset=0, val=iv.slice[32, offset=32]())


@always_inline
def _load_b[t: Int, HINT: Bool](p: _BPtr):
    """Load one tile of B, with HINT in a way that leaves A in the L1."""
    comptime if HINT:
        _tile_load_nt[t](p, 64)
    else:
        _tile_load[t](p, 64)


@always_inline
def _strip[
    WIDE: Bool, FAR: Bool, PRE: Bool, b_org: ImmOrigin, a_org: ImmOrigin
](
    b: Tile[_BF, b_org], a: Tile[_BF, a_org], a_tail: _BPtr, buf: _BPtr,
    accs: _Accs, s0: Int, s1: Int, j0: Int, cols: Int, pre: _BPtr, panel: Int,
):
    """The products of the 32-deep K steps s0 .. s1 with the columns
    j0 .. j0 + cols of B, summed into `accs`: up to 64 columns with WIDE, else
    up to 32. `a_tail` holds the last K step of A padded with zeros, for a K
    that is not a multiple of 32. With PRE the tiles of B come from `pre`,
    prepacked by `PackedB` with `panel` elements per 32 columns, and `b` is
    read only for its shape. FAR is for a B past the caches near the core: it
    is fetched 32 rows early, or loaded with the hint if prepacked."""
    comptime HALVES = 2 if WIDE else 1
    var k = b.rows
    var whole = k // 32
    _tile_zero[0]()
    _tile_zero[1]()
    comptime if WIDE:
        _tile_zero[2]()
        _tile_zero[3]()
    for s in range(s0, s1):
        # Where this step's tiles lie, and how far apart those of the two
        # halves and those within a half are.
        var at = buf
        var next = 1024
        var hi = 512
        comptime if PRE:
            at = pre + (j0 // 32) * panel + 512 * s
            next = panel
            hi = panel // 2
        else:
            if s < whole and cols == 32 * HALVES:
                var row = b.addr(32 * s, j0)
                comptime for p in range(16):
                    comptime for h in range(HALVES):
                        comptime if FAR:
                            comptime for r in range(2):
                                prefetch[_READ](row + 32 * h + (32 + r) * b.stride)
                        _pack_pair(row + 32 * h, b.stride, buf + 1024 * h + 32 * p)
                    row = row.unsafe_offset(2 * b.stride)
            else:
                comptime for h in range(HALVES):
                    _amx_pack_step_ragged(
                        b, buf + 1024 * h, 32 * s, k, j0 + 32 * h, min(32, cols - 32 * h)
                    )
        if s < whole:
            _tile_load[4](a.addr(0, 32 * s), a.stride * 2)
        else:
            _tile_load[4](a_tail, 64)
        _load_b[5, PRE and FAR](at)
        _tile_dpbf16ps[0, 4, 5]()
        _load_b[6, PRE and FAR](at + hi)
        _tile_dpbf16ps[1, 4, 6]()
        comptime if WIDE:
            _load_b[7, PRE and FAR](at + next)
            _tile_dpbf16ps[2, 4, 7]()
            _load_b[5, PRE and FAR](at + next + hi)
            _tile_dpbf16ps[3, 4, 5]()
    _tile_store[0](accs, 64)
    _tile_store[1](accs + 256, 64)
    comptime if WIDE:
        _tile_store[2](accs + 512, 64)
        _tile_store[3](accs + 768, 64)


@always_inline
def _round_strip[
    c_org: MutOrigin
](c: Tile[_BF, c_org], accs: _Accs, j0: Int, cols: Int):
    """Round the `cols` columns of a strip into C from column j0 on."""
    for h in range(ceildiv(cols, 32)):
        var live = min(32, cols - 32 * h)
        var j = j0 + 32 * h
        if live == 32:
            _amx_store_c_pair(c, accs + 512 * h, 0, j, c.rows)
        else:
            _amx_store_c_tile(c, accs + 512 * h, 0, j, c.rows, min(16, live))
            if live > 16:
                _amx_store_c_tile(c, accs + 512 * h + 256, 0, j + 16, c.rows, live - 16)


@no_inline
def _few_worker[
    FAR: Bool, PRE: Bool, b_org: ImmOrigin, a_org: ImmOrigin, c_org: MutOrigin
](
    b: Tile[_BF, b_org], a: Tile[_BF, a_org], c: Tile[_BF, c_org],
    s0: Int, s1: Int, j0: Int, j1: Int, parts: _Accs, to_c: Bool,
    pre: _BPtr, panel: Int,
):
    """The columns j0 .. j1 of the product, j0 a multiple of 32, over the K
    steps s0 .. s1: rounded into C with `to_c`, else left in `parts`, one
    `_STRIP` after the other."""
    var buf = stack_allocation[2048, BFloat16, alignment=64]()
    var own = stack_allocation[_STRIP, Float32, alignment=64]()
    var a_tail = stack_allocation[512, BFloat16, alignment=64]()
    var k = a.cols
    var rem = k % 32
    if rem > 0 and 32 * s1 > k:
        for i in range(a.rows):
            var src = a.addr(i, k - rem)
            for e in range(32):
                a_tail[32 * i + e] = src[e] if e < rem else BFloat16(0)
    _configure(a.rows)
    var accs = own if to_c else parts
    var j = j0
    while j < j1:
        var cols = min(64, j1 - j)
        if cols > 32:
            _strip[True, FAR, PRE](b, a, a_tail, buf, accs, s0, s1, j, cols, pre, panel)
        else:
            _strip[False, FAR, PRE](b, a, a_tail, buf, accs, s0, s1, j, cols, pre, panel)
        if to_c:
            _round_strip(c, accs, j, cols)
        else:
            accs = accs + _STRIP
        j += 64
    _amx_release()


@no_inline
def _few_run[
    FAR: Bool, PRE: Bool
](
    mut c: Matrix[_BF], a: Matrix[_BF], b: Matrix[_BF], workers: Int, split_k: Bool,
    pre: Int, panel: Int,
):
    """The body of `bf16_few_gemm`."""
    var cv = c.noalias_view()
    var av = a.noalias_view()
    var bv = b.noalias_view()
    var n = b.cols
    var steps = ceildiv(a.cols, 32)
    var units = steps if split_k else ceildiv(n, 32)
    var w = min(units, max(1, workers))
    # Addresses that are never read: no sums to keep, or no packed B.
    var none = _Accs(unsafe_from_address=64)
    var pp = _BPtr(unsafe_from_address=pre if PRE else 64)
    if w == 1:
        _few_worker[FAR, PRE](bv, av, cv, 0, steps, 0, n, none, True, pp, panel)
        # As in `bf16_rows_gemm`: small calls skip the stamp.
        if a.rows * a.cols * n > (1 << 21):
            amx_threads_done(1)
        return

    if not split_k:
        def columns(x: Int) {imm cv, imm av, imm bv, imm n, imm w, imm units, imm steps, imm none, imm pp, imm panel}:
            _few_worker[FAR, PRE](
                bv, av, cv, 0, steps, 32 * ((x * units) // w),
                min(n, 32 * (((x + 1) * units) // w)), none, True, pp, panel,
            )

        fork_join(columns, w)
        amx_threads_done(w)
        return

    var strips = ceildiv(n, 64)
    # A spare line after each worker's sums, so that those of two workers do
    # not lie a whole number of pages apart.
    var per = strips * _STRIP + 16
    var ws = Scratch(per * w * 4 + 64)
    var base = _Accs(unsafe_from_address=(Int(ws.ptr) + 63) & ~63)

    def slices(x: Int) {imm cv, imm av, imm bv, imm n, imm w, imm units, imm base, imm per, imm pp, imm panel}:
        _few_worker[FAR, PRE](
            bv, av, cv, (x * units) // w, ((x + 1) * units) // w, 0, n,
            base + x * per, False, pp, panel,
        )

    fork_join(slices, w)
    amx_threads_done(w)
    for t in range(strips):
        var sums = base + t * _STRIP
        var cols = min(64, n - 64 * t)
        for q in range(ceildiv(cols, 16)):
            for i in range(a.rows):
                var at = sums + 256 * q + 16 * i
                var v = at.unsafe_load[width=16]()
                for x in range(1, w):
                    v += (at + x * per).unsafe_load[width=16]()
                at.unsafe_store(offset=0, val=v)
        _round_strip(cv, sums, 64 * t, cols)
    ws.release()


def bf16_few_gemm(
    mut c: Matrix[_BF], a: Matrix[_BF], b: Matrix[_BF], workers: Int,
    split_k: Bool = False, pre: Int = 0, panel: Int = 0,
):
    """C = A * B for up to 16 rows of A, on up to `workers` threads that split
    the columns, or K with `split_k`. `pre` is the address of B prepacked by
    `PackedB` with `panel` elements per 32 columns (B is then read only for its
    shape), 0 to pack it here. The caller guarantees AMX-BF16
    (`amx_bf16_usable`)."""
    comptime if not CompilationTarget.has_intel_amx():
        # The tile intrinsics cannot be selected without the feature.
        return
    var elems = a.cols * b.cols
    if pre != 0:
        # The hinted loads read 1.1-1.27x on 15 shapes with 2^18 to 2^22
        # elements, and 0.81x on 13x179x297.
        if elems >= (1 << 17):
            _few_run[True, True](c, a, b, workers, split_k, pre, panel)
        else:
            _few_run[False, True](c, a, b, workers, split_k, pre, panel)
    elif elems >= (1 << 19):
        # Fetching B early gains 1.05x once it comes from past the L2 (28
        # shapes with 1-44 MB of B on one Emerald Rapids core, 0.95-1.27x).
        _few_run[True, False](c, a, b, workers, split_k, 0, 0)
    else:
        _few_run[False, False](c, a, b, workers, split_k, 0, 0)


def _few_threads(m: Int, n: Int, k: Int, asks_again: Bool) -> Int:
    """How many threads this kernel should run a shape of up to 16 rows on at
    this moment, 0 to leave it to the other routes. Asks the pool and the tile
    unit's clock, so once per call. `asks_again` says that a route further on
    asks the clock too.

    Emerald Rapids, random shapes, against the routes it takes over: one core
    in loops 1.54x (geometric mean of 120) and 1.94x past K 2900 (32); 4 cores
    in loops 1.81x (2^18 to 2^22 multiply-adds, 40) and 1.26x (2^16 to 2^27,
    40), calls 4 ms apart 1.43x (60), right after an f32 300^3 call 1.28x
    (40), and over a prepacked B in loops 1.83x and 1.43x.

    Out, where it lost: K under 16, which leaves half of every tile product
    empty (10x146x12 0.7x, 15x4369x11 0.97x), the smallest products (15x15x15
    0.3x, 13x19x42 0.76x, 16x15x59 0.78x), and more than 8 rows on a K up to 48
    with a wide N, which is bound by writing C (15x5681x16 0.8x, 15x4437x42
    0.93x). On a core shared with another busy hardware thread it loses more
    than the older routes do (16x384x1536 1.34x alone, 0.8x shared).

    Under 2^19 multiply-adds only while the tile unit is awake (`amx_awake`)."""
    var work = m * n * k
    if m < 2 or m > 16 or k < 16:
        return 0
    if work < (22000 if k < 64 else (14000 if k < 128 else 6000)):
        return 0
    if m > 8 and k <= 48 and n >= 4000:
        return 0
    if work < (1 << 19):
        if asks_again and amx_small_bf16_ok(m, n, k):
            if not amx_awake[RECORD=False](m, n, k):
                return 0
        elif not amx_awake(m, n, k):
            return 0
    # The time follows the size of B, whatever the rows: about 2 us for 2^15
    # elements on one core. Under 3 * 2^14 four threads were slower than one.
    var elems = n * k
    # At least 3 * 2^12 elements of B for each thread (measured on 4 cores).
    var cores = min(physical_cores(), elems // (3 << 12))
    if cores <= 1 or elems < (3 << 14):
        return 1
    if elems <= (1 << 17):
        var four = min(cores, 4)
        if amx_loop(four) or (pool_ready(four) and amx_one_caller()):
            return four
        return 1
    if elems <= (1 << 19):
        return cores if pool_is_warm() else 1
    return cores


def bf16_few_try(
    mut c: Matrix[_BF], a: Matrix[_BF], b: Matrix[_BF], pre: Int = 0, panel: Int = 0
) -> Bool:
    """C = A * B with this kernel, if it is the one for the shape and the
    moment; False, with nothing done, otherwise. `pre` and `panel` as in
    `bf16_few_gemm`. The caller guarantees AMX-BF16
    (`amx_bf16_usable`)."""
    # Over a prepacked B the other routes were level or ahead there (13x179x297
    # 0.7x, 14x336x110 0.93x).
    if pre != 0 and a.rows > 10 and a.cols * b.cols < (1 << 17):
        return False
    var threads = _few_threads(a.rows, b.cols, a.cols, pre == 0)
    if threads == 0:
        return False
    var split_k = a.cols >= 8 * b.cols
    if split_k:
        # Each thread leaves a set of sums for the caller to add, so it needs
        # some depth to pay for it.
        threads = max(1, min(threads, ceildiv(a.cols, 32) // 5))
    bf16_few_gemm(c, a, b, threads, split_k, pre, panel)
    amx_note_awake()
    return True
