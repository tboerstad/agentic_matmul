"""bf16 GEMM on AMX tiles for up to 48 rows.

With so few rows each B element takes part in only a few products, and the
time goes into reading B. The sweep of amx.mojo works on 32 columns of B at a
time, so it crosses all K rows of B once per 32 columns, and four of its eight
tiles stand ready for 32 rows that these shapes do not have. Here one tile
holds all rows of A, and the four accumulators cover 64 columns: half as many
passes over B, each reading two whole lines of a row.

17 to 32 rows take two such blocks of A over 48 columns, and 33 to 48 rows
three over 32: six accumulators, one tile for A and one for B. The blocks have
equally many rows, and the last one may overlap the one before.

Each 32-deep step of B is pair-interleaved into a 4 KB buffer in the L1 right
before its tile products, so the packed B is never written to the L2.
The tiles for A and C are configured with as many rows as A has, which makes
a tile product on 4 rows take a quarter of the time of one on 16. A very deep K
is taken in pieces (`_piece`).

More rows, with few columns and a deep K, go in bands of up to 48 rows
(`bf16_bands_gemm`). Over a small B up to 192 rows are split over four cores, one
band each, and more with a narrow N (`bf16_row_bands_gemm`).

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
    _amx_load_config,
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
from matmul.fork_join import (
    fork_join, pool_free, pool_is_warm, pool_ready, pool_warm_peek, sole_begin, sole_end,
)
from matmul.matrix import Matrix
from matmul.tile import Tile
from matmul.workspace import Scratch
from std.math import ceildiv
from std.memory import stack_allocation
from std.sys import CompilationTarget
from std.sys.intrinsics import PrefetchOptions, masked_load, prefetch

comptime _BF = DType.bfloat16
comptime _BPtr = Pointer[BFloat16, MutUntrackedOrigin]
comptime _Accs = Pointer[Float32, MutUntrackedOrigin]
comptime _READ = PrefetchOptions().for_read().high_locality().to_data_cache()
# The sums of one strip: up to six 16x16 tiles.
comptime _STRIP = 1536


@always_inline
def _blocks(m: Int) -> Int:
    """How many tiles the rows of A fill: 1 to 3."""
    return ceildiv(m, 16)


@always_inline
def _panels(blocks: Int) -> Int:
    """How many 16-column panels of B a strip covers: the sums, one tile of A
    and one of B have to fit eight tiles."""
    return 4 if blocks == 1 else (3 if blocks == 2 else 2)


@always_inline
def _configure(rows: Int, blocks: Int):
    """Tile 6 (A) and the sums, from tile 0 on, get `rows` rows, the others (B)
    16."""
    var cfg = stack_allocation[64, UInt8, alignment=64]()
    for i in range(64):
        cfg[i] = 0
    cfg[0] = 1
    var sums = 4 if blocks == 1 else 6
    for t in range(8):
        cfg[16 + 2 * t] = 64
        cfg[48 + t] = UInt8(rows) if t < sums or t == 6 else 16
    _amx_load_config(cfg)


@always_inline
def _load_b[t: Int, HINT: Bool](p: _BPtr):
    """Load one tile of B, with HINT in a way that leaves A in the L1."""
    comptime if HINT:
        _tile_load_nt[t](p, 64)
    else:
        _tile_load[t](p, 64)


@always_inline
def _pack_step[
    P: Int, FAR: Bool, b_org: ImmOrigin
](b: Tile[_BF, b_org], buf: _BPtr, k0: Int, j0: Int):
    """Pair-interleave the B rows k0 .. k0 + 32 by the P panels from column j0
    into 1 KB tiles, one after the other."""
    var row = b.addr(k0, j0)
    comptime for p in range(16):
        comptime for h in range(ceildiv(P, 2)):
            comptime if FAR:
                comptime for r in range(2):
                    prefetch[_READ](row + 32 * h + (32 + r) * b.stride)
            var r0 = row + 32 * h
            var dst = buf + 1024 * h + 32 * p
            comptime if 2 * h + 2 <= P:
                var iv = r0.unsafe_load[width=32]().interleave(
                    (r0 + b.stride).unsafe_load[width=32]()
                )
                dst.unsafe_store(offset=0, val=iv.slice[32, offset=0]())
                (dst + 512).unsafe_store(offset=0, val=iv.slice[32, offset=32]())
            else:
                dst.unsafe_store(
                    offset=0,
                    val=r0.unsafe_load[width=16]().interleave(
                        (r0 + b.stride).unsafe_load[width=16]()
                    ),
                )
        row = row.unsafe_offset(2 * b.stride)


@always_inline
def _piece(n: Int, steps: Int) -> Int:
    """How many of a worker's `steps` K steps to take at a time over all its
    columns. A strip walks down B, and over some thousand rows it costs less to
    come back for the next strip after 1024 of them, with the sums put away in
    between. Emerald Rapids, one core, K 3000 to 8000: 1.06x (geometric mean of 40
    random shapes; 21x527x6967 1.6x, 13x418x6513 1.45x, 30x360x5623 1.14x), 4
    cores level (27x1075x6243 1.18x). Under 200 columns, or a K under 3500, it
    gained nothing."""
    return 32 if steps > 110 and n >= 200 else steps


@always_inline
def _strip[
    R: Int, P: Int, FAR: Bool, PRE: Bool, b_org: ImmOrigin, a_org: ImmOrigin
](
    b: Tile[_BF, b_org], a: Tile[_BF, a_org], a_tail: _BPtr, buf: _BPtr,
    accs: _Accs, rows: Int, s0: Int, s1: Int, j0: Int, cols: Int, pre: _BPtr, panel: Int, more: Bool,
):
    """The products of R blocks of `rows` rows of A, over the 32-deep K steps
    s0 .. s1, with the columns j0 .. j0 + cols of B (P panels of 16), summed
    into `accs`, or with `more` added to the sums there, one tile after the other,
    all panels of a block first. The last
    block ends with the last row of A, so it repeats rows of the one before it
    when the blocks hold more rows than A. `a_tail` holds the last K step of A
    padded with zeros, for a K that is not a multiple of 32. With PRE the tiles
    of B come from `pre`, prepacked by `PackedB` with `panel` elements per 32
    columns, and `b` is read only for its shape. FAR is for a B past the caches
    near the core: it is fetched 32 rows early, or loaded with the hint if
    prepacked."""
    var k = b.rows
    var whole = k // 32
    var first = j0 // 16
    comptime for t in range(R * P):
        if more:
            _tile_load[t](accs + 256 * t, 64)
        else:
            _tile_zero[t]()
    for s in range(s0, s1):
        comptime if not PRE:
            if s < whole and cols == 16 * P:
                _pack_step[P, FAR](b, buf, 32 * s, j0)
            else:
                comptime for h in range(ceildiv(P, 2)):
                    _amx_pack_step_ragged(
                        b, buf + 1024 * h, 32 * s, k, j0 + 32 * h, min(32, cols - 32 * h)
                    )
        comptime for x in range(R * P):
            # Panel by panel, the blocks up and down in turn, so that each
            # tile of A or B stays for two products where it can.
            comptime q = x // R if R > 1 else x
            comptime r = x % R if q % 2 == 0 else R - 1 - x % R
            comptime T = (4 + x % 2 if x % 3 != 2 else 7) if R == 1 else 7
            comptime if x == 0 or (R > 1 and x % R != 0):
                var i = min(r * rows, a.rows - rows)
                if s < whole:
                    _tile_load[6](a.addr(i, 32 * s), a.stride * 2)
                else:
                    _tile_load[6](a_tail + 32 * i, 64)
            comptime if R == 1 or x % R == 0:
                comptime if PRE:
                    var h = first + q
                    _load_b[T, FAR](pre + (h // 2) * panel + (h % 2) * (panel // 2) + 512 * s)
                else:
                    _load_b[T, False](buf + 512 * q)
            _tile_dpbf16ps[r * P + q, 6, T]()
    comptime for t in range(R * P):
        _tile_store[t](accs + 256 * t, 64)


@always_inline
def _round_strip[
    c_org: MutOrigin
](c: Tile[_BF, c_org], accs: _Accs, rows: Int, blocks: Int, panels: Int, j0: Int, cols: Int):
    """Round a strip of `cols` columns into C from column j0 on."""
    for r in range(blocks):
        var i = min(r * rows, c.rows - rows)
        for h in range(0, ceildiv(cols, 16), 2):
            var live = min(32, cols - 16 * h)
            var j = j0 + 16 * h
            var src = accs + 256 * (r * panels + h)
            if live == 32:
                _amx_store_c_pair(c, src, i, j, rows)
            else:
                _amx_store_c_tile(c, src, i, j, rows, min(16, live))
                if live > 16:
                    _amx_store_c_tile(c, src + 256, i, j + 16, rows, live - 16)


@no_inline
def _few_worker[
    R: Int, FAR: Bool, PRE: Bool, b_org: ImmOrigin, a_org: ImmOrigin, c_org: MutOrigin
](
    b: Tile[_BF, b_org], a: Tile[_BF, a_org], c: Tile[_BF, c_org],
    s0: Int, s1: Int, j0: Int, j1: Int, parts: _Accs, to_c: Bool,
    pre: _BPtr, panel: Int, piece: Int, alone: Bool = True,
):
    """The columns j0 .. j1 of the product, j0 a multiple of 32, over the K
    steps s0 .. s1: rounded into C with `to_c`, else left in `parts`, one
    `_STRIP` after the other. R is `_blocks` of the rows. `alone` is False on a
    thread that has all columns but not all rows."""
    comptime P = _panels(R)
    var buf = stack_allocation[2048, BFloat16, alignment=64]()
    var own = stack_allocation[_STRIP, Float32, alignment=64]()
    var a_tail = stack_allocation[1536, BFloat16, alignment=64]()
    var k = a.cols
    var rem = k % 32
    if rem > 0 and 32 * s1 > k:
        # Whole rows: a tile load right after element stores waits for them
        # to reach the L1 (0.5 us, 2.4x on 10x64x65).
        var lane = SIMD[DType.int16, 32]()
        comptime for e in range(32):
            lane[e] = Int16(e)
        var live = lane.lt(SIMD[DType.int16, 32](Int16(rem)))
        var none = SIMD[_BF, 32](0)
        for i in range(a.rows):
            (a_tail + 32 * i).unsafe_store(0, masked_load[32](a.addr(i, k - rem), live, none))
    var rows = ceildiv(a.rows, R)
    _configure(rows, R)
    var keep = not to_c or s1 - s0 > piece
    var p0 = s0
    while p0 < s1:
        var p1 = min(s1, p0 + piece)
        var accs = parts if keep else own
        var j = j0
        while j < j1:
            var cols = min(16 * P, j1 - j)
            var full = P
            comptime for q in range(1, P + 1):
                if ceildiv(cols, 16) == q:
                    full = q
                    _strip[R, q, FAR, PRE](
                        b, a, a_tail, buf, accs, rows, p0, p1, j, cols, pre, panel, p0 > s0
                    )
            if to_c and p1 == s1:
                _round_strip(c, accs, rows, R, full, j, cols)
            if keep:
                accs = accs + _STRIP
            j += 16 * P
        p0 = p1
    # The caller alone, on the whole product.
    if alone and to_c and j1 - j0 == b.cols:
        _amx_release(a.rows * k * b.cols)
    else:
        _amx_release()


@no_inline
def _few_run[
    R: Int, FAR: Bool, PRE: Bool
](
    mut c: Matrix[_BF], a: Matrix[_BF], b: Matrix[_BF], workers: Int, split_k: Bool,
    pre: Int, panel: Int, force: Int,
):
    """The body of `bf16_few_gemm`."""
    var cv = c.noalias_view()
    var av = a.noalias_view()
    var bv = b.noalias_view()
    var n = b.cols
    var steps = ceildiv(a.cols, 32)
    var units = steps if split_k else ceildiv(n, 32)
    var w = min(units, max(1, workers))
    var piece = force if force > 0 else _piece(n, ceildiv(steps, w) if split_k else steps)
    var width = 16 * _panels(R)
    var strips = ceildiv(n, width)
    # Room for the sums that outlive a strip: for the caller to add, or for the
    # next piece of K. A spare line after each worker's, so that those of two
    # workers do not lie a whole number of pages apart.
    var per = strips * _STRIP + 16
    var ws = Scratch(per * w * 4 + 64 if split_k or steps > piece else 0)
    var base = _Accs(unsafe_from_address=(Int(ws.ptr) + 63) & ~63)
    # An address that is never read: no packed B.
    var pp = _BPtr(unsafe_from_address=pre if PRE else 64)
    if w == 1:
        _few_worker[R, FAR, PRE](bv, av, cv, 0, steps, 0, n, base, True, pp, panel, piece)
        # As in `bf16_rows_gemm`: small calls skip the stamp.
        if a.rows * a.cols * n > (1 << 21):
            amx_threads_done(1)
        ws.release()
        return

    if not split_k:
        def columns(x: Int) {imm cv, imm av, imm bv, imm n, imm w, imm units, imm steps, imm base, imm per, imm pp, imm panel, imm piece}:
            _few_worker[R, FAR, PRE](
                bv, av, cv, 0, steps, 32 * ((x * units) // w),
                min(n, 32 * (((x + 1) * units) // w)), base + x * per, True, pp, panel, piece,
            )

        fork_join(columns, w)
        amx_threads_done(w)
        ws.release()
        return

    def slices(x: Int) {imm cv, imm av, imm bv, imm n, imm w, imm units, imm base, imm per, imm pp, imm panel, imm piece}:
        _few_worker[R, FAR, PRE](
            bv, av, cv, (x * units) // w, ((x + 1) * units) // w, 0, n,
            base + x * per, False, pp, panel, piece,
        )

    fork_join(slices, w)
    amx_threads_done(w)
    _add_parts[R](cv, base, per, w, a.rows, n)
    ws.release()


def bf16_few_gemm(
    mut c: Matrix[_BF], a: Matrix[_BF], b: Matrix[_BF], workers: Int,
    split_k: Bool = False, pre: Int = 0, panel: Int = 0, piece: Int = 0,
):
    """C = A * B for up to 48 rows of A, on up to `workers` threads that split
    the columns, or K with `split_k`. `pre` is the address of B prepacked by
    `PackedB` with `panel` elements per 32 columns (B is then read only for its
    shape), 0 to pack it here. `piece` sets how many 32-deep K steps to take at a
    time, 0 for `_piece` to choose. The caller guarantees AMX-BF16
    (`amx_bf16_usable`)."""
    comptime if not CompilationTarget.has_intel_amx():
        # The tile intrinsics cannot be selected without the feature.
        return
    var elems = a.cols * b.cols
    comptime for R in range(1, 4):
        if _blocks(a.rows) != R:
            continue
        if pre != 0:
            # The hinted loads read 1.1-1.27x on 15 shapes with 2^18 to 2^22
            # elements, and 0.81x on 13x179x297.
            if elems >= (1 << 17):
                _few_run[R, True, True](c, a, b, workers, split_k, pre, panel, piece)
            else:
                _few_run[R, False, True](c, a, b, workers, split_k, pre, panel, piece)
        elif elems >= (1 << 19):
            # Fetching B early gains 1.05x once it comes from past the L2 (28
            # shapes with 1-44 MB of B on one Emerald Rapids core, 0.95-1.27x).
            _few_run[R, True, False](c, a, b, workers, split_k, 0, 0, piece)
        else:
            _few_run[R, False, False](c, a, b, workers, split_k, 0, 0, piece)


# The rows of one band of `bf16_bands_gemm`, at most.
comptime _BAND = 48


@always_inline
def _rows_of[
    org: Origin
](t: Tile[_BF, org], i: Int, rows: Int) -> Tile[_BF, org]:
    return Tile[_BF, org](t.addr(i, 0), rows, t.cols, t.stride)


def bf16_bands_gemm(mut c: Matrix[_BF], a: Matrix[_BF], b: Matrix[_BF], workers: Int):
    """C = A * B for more rows than one strip holds, with K split over up to
    `workers` threads. Each takes its part of K in even bands of up to 48 rows,
    one after the other, and packs B anew for each: B has few columns here, and
    A is most of what is read. The caller adds up the sums. It guarantees
    AMX-BF16 (`amx_bf16_usable`)."""
    comptime if not CompilationTarget.has_intel_amx():
        return
    var cv = c.noalias_view()
    var av = a.noalias_view()
    var bv = b.noalias_view()
    var m = a.rows
    var n = b.cols
    var steps = ceildiv(a.cols, 32)
    var w = max(1, min(workers, steps))
    var bands = ceildiv(m, _BAND)
    # The sums of a band, and a spare line between those of two threads.
    var strips = ceildiv(n, 32)
    var band = strips * _STRIP
    var per = bands * band + 16
    var ws = Scratch(per * w * 4 + 64)
    var base = _Accs(unsafe_from_address=(Int(ws.ptr) + 63) & ~63)
    var far = a.cols * n >= (1 << 19)
    var none = _BPtr(unsafe_from_address=64)

    def slices(x: Int) {imm}:
        var s0 = x * steps // w
        var s1 = (x + 1) * steps // w
        for q in range(bands):
            var i = m * q // bands
            var rows = m * (q + 1) // bands - i
            var at = _rows_of(av, i, rows)
            var ct = _rows_of(cv, i, rows)
            var parts = base + x * per + q * band
            comptime for R in range(1, 4):
                if _blocks(rows) == R:
                    if far:
                        _few_worker[R, True, False](bv, at, ct, s0, s1, 0, n, parts, False, none, 0, steps)
                    else:
                        _few_worker[R, False, False](bv, at, ct, s0, s1, 0, n, parts, False, none, 0, steps)

    if w == 1:
        slices(0)
    else:
        fork_join(slices, w)
        amx_threads_done(w)
    for q in range(bands):
        var i = m * q // bands
        var rows = m * (q + 1) // bands - i
        var ct = _rows_of(cv, i, rows)
        comptime for R in range(1, 4):
            if _blocks(rows) == R:
                _add_parts[R](ct, base + q * band, per, w, rows, n)
    ws.release()


def bf16_row_bands_gemm(mut c: Matrix[_BF], a: Matrix[_BF], b: Matrix[_BF], workers: Int):
    """C = A * B with the rows split over up to `workers` threads, each taking
    its part in even bands of up to 48 rows. Every band packs B anew, a K step at a
    time in the L1. The caller guarantees AMX-BF16 (`amx_bf16_usable`)."""
    comptime if not CompilationTarget.has_intel_amx():
        return
    var cv = c.noalias_view()
    var av = a.noalias_view()
    var bv = b.noalias_view()
    var m = a.rows
    var n = b.cols
    var steps = ceildiv(a.cols, 32)
    var w = max(1, min(workers, m))
    var each = ceildiv(m, _BAND * w)
    var bands = w * each
    var far = a.cols * n >= (1 << 19)
    # Addresses that are never read: no packed B, no sums.
    var none = _BPtr(unsafe_from_address=64)
    var no_sums = _Accs(unsafe_from_address=64)

    def rows_part(x: Int) {imm}:
        for q in range(x * each, (x + 1) * each):
            var i = m * q // bands
            var rows = m * (q + 1) // bands - i
            var at = _rows_of(av, i, rows)
            var ct = _rows_of(cv, i, rows)
            comptime for R in range(1, 4):
                if _blocks(rows) == R:
                    # K in one piece, so no sums outlive a strip.
                    if far:
                        _few_worker[R, True, False](bv, at, ct, 0, steps, 0, n, no_sums, True, none, 0, steps, False)
                    else:
                        _few_worker[R, False, False](bv, at, ct, 0, steps, 0, n, no_sums, True, none, 0, steps, False)

    fork_join(rows_part, w)
    amx_threads_done(w)


@always_inline
def _add_parts[
    R: Int, c_org: MutOrigin
](c: Tile[_BF, c_org], base: _Accs, per: Int, w: Int, m: Int, n: Int):
    """Adds the sums of `w` threads, `per` floats apart, and rounds them into C."""
    comptime WIDTH = 16 * _panels(R)
    var rows = ceildiv(m, R)
    for t in range(ceildiv(n, WIDTH)):
        var sums = base + t * _STRIP
        var cols = min(WIDTH, n - WIDTH * t)
        for q in range(R * ceildiv(cols, 16)):
            for i in range(rows):
                var at = sums + 256 * q + 16 * i
                var v = at.unsafe_load[width=16]()
                for x in range(1, w):
                    v += (at + x * per).unsafe_load[width=16]()
                at.unsafe_store(offset=0, val=v)
        _round_strip(c, sums, rows, R, ceildiv(cols, 16), WIDTH * t, cols)


def _some_rows_ok(m: Int, n: Int, k: Int) -> Bool:
    """The shapes of 17 to 48 rows for this kernel. More rows share the cost of
    reading B, so the sweeps with 32-row blocks close the gap as the rows grow.

    Emerald Rapids, 110 random shapes against the routes it takes over: one
    core in loops 1.40x (geometric mean), 4 cores in loops 1.47x, right after
    an f32 300^3 call 1.45x, 4 ms apart 1.45x (60 shapes).

    Out, where it lost: 29 to 32 rows at a middling K, more than 32 rows with
    a short K (0.65-0.9x), more than 40 rows, a K under 200 with a wide N
    (24x1589x112 0.83x on one core), small products with 25 rows and more
    (26x22x104 0.86-0.95x), and on 4 cores a narrow N with a deep K from 33
    rows (39x33x4161 0.84x)."""
    if m <= 28:
        return (k >= 200 or n < 1000) and k >= (128 if m > 24 and n < 64 else 64)
    if m <= 32:
        return (n >= 2000 and k >= 250) or (n >= 256 and k >= 4000) or (n <= 24 and m < 32 and k >= 64)
    if m > 40 or k < 330:
        return False
    return n >= 64 or k < 4000 or physical_cores() == 1


def _idle_threads(m: Int, n: Int, k: Int) -> Int:
    """The threads for this kernel on shapes of 17 to 42 rows that
    `_some_rows_ok` leaves out and the other routes run on one core, 0 unless
    the helpers are up. The main sweep threads no product of under 32 rows up to
    2^22, and the loop rules of matmul/bf16rows.mojo want more row blocks or
    columns. Emerald Rapids, 4 cores, in loops: 17 to 31 rows from 2^21 to 2^22
    1.0-2.9x, geometric mean 1.8x (40 random shapes: 17x1080x148 2.9x,
    30x118x740 2.4x, 31x564x129 1.5x, 30x2645x29 level); 29 to 42 rows from
    2^20 to 2^21 1.0-2.0x, geometric mean 1.3x (21 shapes:
    33x253x249 1.9x, 34x182x294 1.7x, 36x114x505 level).
    Out there: a shorter K (36x163x173 0.87x, 31x226x129 0.92x) and a wide N
    (31x1300x117 0.8x)."""
    var work = m * n * k
    var cores = physical_cores()
    # More cores are unmeasured, and the column split uses all of them on part
    # of these shapes.
    if cores < 3 or cores > 4 or m < 17:
        return 0
    # From K 3000 a K split over the cores takes a narrow N.
    if (
        m < 32 and work > (1 << 21) and work <= (1 << 22) and k >= 28 and k < 3000
        and (k > 48 or n < 4000)
    ):
        # `pool_is_warm` says yes to calls 4 ms apart too, whose helpers sleep
        # (21x1264x101 0.43x).
        if amx_loop(cores) or (pool_ready(cores) and amx_one_caller()):
            return cores
        return 0
    if (
        m >= 29 and m <= 42 and n >= 88 and n <= 256 and n % 32 != 0 and k >= 180
        and work >= (1 << 20) and work <= (1 << 21)
    ):
        return cores if amx_loop(cores) else 0
    return 0


def _few_threads(m: Int, n: Int, k: Int, asks_again: Bool) -> Int:
    """How many threads this kernel should run a shape of up to 48 rows on at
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
    if m < 2 or m > 48 or k < 16:
        return 0
    if m > 16 and not _some_rows_ok(m, n, k):
        return _idle_threads(m, n, k)
    if work < (22000 if k < 64 else (14000 if k < 128 else 6000)):
        return 0
    if m > 8 and k <= 48 and n >= 4000:
        return 0
    # From 32 rows and 2^15 multiply-adds the route this kernel takes over runs
    # on tiles anyway.
    if work < (1 << 19) and (m < 32 or work < (1 << 15)):
        if asks_again and amx_small_bf16_ok(m, n, k):
            if not amx_awake[RECORD=False](m, n, k):
                return 0
        elif not amx_awake(m, n, k):
            return 0
    # Up to 16 rows the time follows the size of B, whatever the rows: about
    # 2 us for 2^15 elements on one core. Under 3 * 2^14 four threads were
    # slower than one. Each further block of rows adds about half of that.
    var elems = (n * k * (1 + _blocks(m))) // 2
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
    # 17 to 24 rows gain there for a middling N: 1.21x on one core (20 random
    # shapes) and 1.2x on four. Out: 25 to 28 rows (25x523x283 0.7x,
    # 28x245x1491 0.85x) and a wide N (24x1589x112 0.8x, 22x5834x467 0.76x).
    if pre != 0 and a.rows > 16 and (a.rows > 24 or b.cols < 100 or b.cols > 640 or a.cols < 200):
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


@always_inline
def _bands_one_ok(m: Int, n: Int, k: Int) -> Bool:
    """Where `bf16_bands_gemm` leads on one core: it reads A, most of these
    products, a tile row at a time from where it lies, and keeps B in the L1.
    Emerald Rapids, 200 random shapes against the dispatch in turns: 1.46x on
    average over the 99 that pass, none slower. More columns make B the larger
    part, which each band packs anew (175x34x627 0.73x)."""
    if k < 500 or m * n * k < (1 << 17):
        return False
    if m <= 48:
        return m > 40 and k >= (1300 if n >= 20 else 5000)
    if n > 16:
        return m <= (96 if n <= 35 else 70)
    if m <= 130:
        return True
    if m <= 200:
        return k >= 900 and (n <= 11 or (m <= 145 and k >= 1400))
    return m <= 470 and k >= 3500


@always_inline
def _bands_four_ok(m: Int, n: Int, k: Int) -> Bool:
    """The same with K split over four cores, against routes that split the rows
    or run on one: 1.74x on average over 68 of 200 random shapes, none slower. K
    has to be deep for each thread to earn back its own sums."""
    if m > 450 or k < (4000 if n == 4 else 900):
        return False
    if m <= 40:
        return m >= 33 and k >= 5000
    if m <= 48:
        return k >= 4000 or (k >= 1300 and m * n * k >= (1 << 19))
    # At 32 columns the row split writes whole tiles and lines of C, and leads
    # (96x32x2048 0.79x, 80x32x3000 0.89x).
    if n == 32 and k < 8000:
        return False
    return k >= 20 * m and (n <= 16 or (m <= 100 and k >= 1400))


def bf16_row_bands_ok(m: Int, n: Int, k: Int) -> Bool:
    """The shapes for `bf16_row_bands_gemm` on four cores: B small enough to be
    packed anew for every band. Emerald Rapids, 680 random shapes against the
    dispatch in turns in one process: 1.36x (geometric mean) on the 312 that pass.

    Out: a larger B (68x1190x109 0.71x), whole tiles of N from 128 columns past K 32,
    which the main sweep divides evenly (192x256x512 0.57x, 64x192x256 0.7x), whole
    tiles of N and K under 2^21 (96x64x128 0.73x, 64x64x256 0.63x right after an f32
    product), more than 192 rows, two bands and more for each thread, unless N is at
    most 32 (234x256x289 0.64x), a very deep K, where a split of K leads (52x12x15000
    0.77x, 260x30x8300 0.84x, 192x64x8191 0.75x), and small products, where the
    threads cost what they save."""
    if m < 49 or k < 16 or physical_cores() != 4:
        return False
    var elems = n * k
    var work = m * elems
    if m > 192:
        if k > (6000 if n <= 16 else (3000 if n < 32 else 1500)):
            return False
    elif k > (5000 if m < 100 else 12000) or (n > 32 and k > (4000 if m < 100 else 6000)):
        return False
    if n % 32 == 0 and k % 32 == 0 and k > 32 and work < (1 << 21):
        return False
    # The same for a last tile of N more than half full, from 96 to 176 rows
    # (112x158x128 0.55x, 128x127x128 0.63x, 160x126x128 0.78x; 14 of 14 fresh
    # shapes level or slower with bands).
    if 96 <= m <= 176 and n > 96 and n % 32 > 16 and k % 32 == 0 and k >= 96 and work < (3 << 20):
        return False
    if n <= 32:
        if n < 4 or m > (320 if n == 32 else 420) or k < 40:
            return False
        return elems <= (1 << 19) and work >= (300_000 if n <= 16 else 500_000)
    if m > 192 or work < 600_000:
        return False
    if n % 32 == 0 and k > 32:
        if n >= 128 and (k % 32 == 0 or m > 56):
            return False
        if n >= 128:
            return elems <= (1 << 16) and n < 640
    if n >= 256:
        return elems <= (62_000 if n >= 800 else 105_000)
    if n <= 64 or elems <= (1 << 17):
        return elems <= (1 << 18) or (m >= 100 and elems <= (1 << 19))
    return n <= 208 and k >= 300 and elems <= (400_000 if n <= 128 else 270_000)


def bf16_row_bands_try(mut c: Matrix[_BF], a: Matrix[_BF], b: Matrix[_BF]) -> Bool:
    """C = A * B with the rows split over four cores, if that is the fastest for the
    shape and the helpers are up; False, with nothing done, otherwise. Under 2^20
    `bf16_loop_gemm` decides, except about a narrow N, which would go to other
    routes first. For that one both ask `amx_loop`, so such a loop threads after
    about 9 calls instead of 16. The caller guarantees AMX-BF16 (`amx_bf16_usable`)."""
    var n = b.cols
    var work = a.rows * n * a.cols
    if work < (1 << 20) and n > 32:
        return False
    if not bf16_row_bands_ok(a.rows, n, a.cols) or not pool_warm_peek():
        return False
    if work < (1 << 20) and not amx_loop(4):
        return False
    var runs = sole_begin() and pool_ready(4)
    if runs:
        bf16_row_bands_gemm(c, a, b, 4)
        amx_note_awake()
    sole_end()
    return runs


def bf16_bands_try(mut c: Matrix[_BF], a: Matrix[_BF], b: Matrix[_BF]) -> Bool:
    """C = A * B in bands, where that is the fastest for the shape and the
    moment; False otherwise. The caller guarantees AMX-BF16
    (`amx_bf16_usable`). Core counts other than 1 and 4 are unmeasured."""
    var m = a.rows
    var n = b.cols
    var k = a.cols
    if m < 33 or n < 4 or n > 48:
        return False
    var cores = physical_cores()
    var one_ok = _bands_one_ok(m, n, k)
    var threads = 1
    if cores == 4 and _bands_four_ok(m, n, k):
        # Elements to read: 2^17 take one core about 14 us.
        var elems = k * (m + n)
        if elems > (1 << 19):
            threads = 4
        elif not one_ok:
            # The next routes ask the pool themselves.
            if pool_warm_peek():
                threads = 4
        elif elems > (1 << 17):
            threads = 4 if pool_is_warm() else 1
        elif amx_loop(4) or (pool_ready(4) and amx_one_caller()):
            threads = 4
    elif cores != 1:
        return False
    # Several threads calling at once each keep to their own core, and leave the
    # large products to the next routes, as does a pool that is off.
    var asked = threads > 1
    if asked and not (sole_begin() and pool_free()):
        threads = 1
        one_ok = one_ok and k * (m + n) <= (1 << 19)
    var runs = threads > 1 or one_ok
    if runs:
        bf16_bands_gemm(c, a, b, threads)
        amx_note_awake()
    if asked:
        sole_end()
    return runs
