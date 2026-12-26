"""f16 GEMM on bf16 AMX tiles for up to 48 rows, for a target with AMX-BF16 but
no AMX-FP16.

The split of every value into a hi and a lo part and the three bf16 products
per f16 product are those of hilo.mojo. That kernel splits B into the L2 first
and reads it back for every 32 rows of A. With few rows it is read back once or
twice, and once the split B outgrows the L2 the trip costs more than the
products. Here, as in bf16few.mojo, each 32-deep step of B is split into a
buffer in the L1 right before its tile products, for 64 columns at a time with
up to 16 rows of A, 48 with up to 32 and 32 with up to 48. A is split once per
worker.

On several cores the workers split the columns, or K where the columns are few
and K is deep. The split keeps the largest exponent it saw: with an inf or a
NaN in A or B the call returns False, C undefined, for another route to run.
"""

from matmul.amx import (
    amx_awake,
    amx_note_awake,
    _amx_load_config,
    _amx_release,
    _tile_dpbf16ps,
    _tile_load,
    _tile_store,
    _tile_zero,
    amx_threads_done,
)
from matmul.bf16few import _blocks, _panels
from matmul.cpu_cache import physical_cores
from matmul.fork_join import fork_join, pool_warm_peek
from matmul.hilo import f16_hilo_loop_ok, f16_hilo_small_ok, f16_hilo_wide_ok, hilo_gemm_grid, _F16, _Top, _exp_max, _load32, _special, _split_pair, _split_row
from matmul.matrix import Matrix
from matmul.tile import Tile
from matmul.workspace import Scratch
from std.math import ceildiv
from std.memory import stack_allocation
from std.sys import CompilationTarget
from std.sys.intrinsics import PrefetchOptions, prefetch

comptime _Bytes = Pointer[UInt8, MutUntrackedOrigin]
comptime _Accs = Pointer[Float32, MutUntrackedOrigin]
comptime _READ = PrefetchOptions().for_read().high_locality().to_data_cache()
# The sums of one strip: up to six 16x16 tiles.
comptime _STRIP = 1536
# Bytes of two 16-row (16-column) tiles, their hi parts and then their lo parts.
comptime _PAIR = 4096


@always_inline
def _configure(rows: Int, blocks: Int):
    """The sums, from tile 0 on, and the tiles of A (6, with one block 4 too)
    get `rows` rows, those of B 16."""
    var cfg = stack_allocation[64, UInt8, alignment=64]()
    for i in range(64):
        cfg[i] = 0
    cfg[0] = 1
    var last = 4 if blocks == 1 else 5
    for t in range(8):
        cfg[16 + 2 * t] = 64
        cfg[48 + t] = UInt8(rows) if t <= last or t == 6 else 16
    _amx_load_config(cfg)


@always_inline
def _split_step[
    P: Int, FAR: Bool, b_org: ImmOrigin
](b: Tile[_F16, b_org], buf: _Bytes, k0: Int, j0: Int, cols: Int, mut top: _Top):
    """Split the B rows k0 .. k0 + 32 by the `cols` columns from j0 (P panels
    of 16, zeros past the end of B) into `buf`, one `_PAIR` for two panels. FAR
    fetches B 32 rows early."""
    var whole = k0 + 32 <= b.rows and cols == 16 * P
    comptime for p in range(16):
        var q = k0 + 2 * p
        var live0 = whole or q < b.rows
        var live1 = whole or q + 1 < b.rows
        var r0 = b.addr(q if live0 else 0, j0)
        var r1 = b.addr(q + 1 if live1 else 0, j0)
        comptime for h in range(ceildiv(P, 2)):
            comptime if FAR:
                prefetch[_READ](r0 + 32 * h + 32 * b.stride)
                prefetch[_READ](r1 + 32 * h + 32 * b.stride)
            var d = buf + _PAIR * h + 64 * p
            comptime if 2 * h + 2 <= P:
                var v0 = (r0 + 32 * h).unsafe_load[width=32]() if whole else _load32(r0 + 32 * h, cols - 32 * h if live0 else 0)
                var v1 = (r1 + 32 * h).unsafe_load[width=32]() if whole else _load32(r1 + 32 * h, cols - 32 * h if live1 else 0)
                top = _exp_max(_exp_max(top, v0), v1)
                _split_pair(v0.slice[16](), v1.slice[16](), d)
                _split_pair(v0.slice[16, offset=16](), v1.slice[16, offset=16](), d + 1024)
            else:
                var v0 = _load32(r0 + 32 * h, min(16, cols - 32 * h) if live0 else 0)
                var v1 = _load32(r1 + 32 * h, min(16, cols - 32 * h) if live1 else 0)
                top = _exp_max(_exp_max(top, v0), v1)
                _split_pair(v0.slice[16](), v1.slice[16](), d)


@always_inline
def _strip[
    R: Int, P: Int, FAR: Bool, b_org: ImmOrigin
](
    b: Tile[_F16, b_org], ap: _Bytes, buf: _Bytes, accs: _Accs,
    s0: Int, s1: Int, j0: Int, cols: Int, mut top: _Top, more: Bool = False,
):
    """The products of R blocks of rows of the split A at `ap`, over the 32-deep
    K steps s0 .. s1, with the columns j0 .. j0 + cols of B (P panels of 16),
    summed into `accs`, one tile after the other, all panels of a block
    first. With `more` they are added to the sums there."""
    comptime A_STEP = _PAIR * ceildiv(R, 2)
    comptime for t in range(R * P):
        if more:
            _tile_load[t](accs + 256 * t, 64)
        else:
            _tile_zero[t]()
    for s in range(s0, s1):
        _split_step[P, FAR](b, buf, 32 * s, j0, cols, top)
        var a = ap + (s - s0) * A_STEP
        comptime for q in range(P):
            var bq = buf + _PAIR * (q // 2) + 1024 * (q % 2)
            comptime if R == 1:
                comptime if q == 0:
                    _tile_load[6](a, 64)
                    _tile_load[4](a + 2048, 64)
                _tile_load[7](bq, 64)
                _tile_dpbf16ps[q, 6, 7]()
                _tile_dpbf16ps[q, 4, 7]()
                _tile_load[5](bq + 2048, 64)
                _tile_dpbf16ps[q, 6, 5]()
            else:
                _tile_load[7](bq, 64)
                comptime for r in range(R):
                    var ar = a + _PAIR * (r // 2) + 1024 * (r % 2)
                    # Tile 6 holds the hi part of block 0 from the panel before.
                    comptime if r > 0 or q == 0:
                        _tile_load[6](ar, 64)
                    _tile_dpbf16ps[r * P + q, 6, 7]()
                comptime for r in range(R):
                    var ar = a + _PAIR * (r // 2) + 1024 * (r % 2)
                    _tile_load[6](ar + 2048, 64)
                    _tile_dpbf16ps[r * P + q, 6, 7]()
                _tile_load[7](bq + 2048, 64)
                comptime for x in range(R):
                    comptime r = R - 1 - x
                    _tile_load[6](a + _PAIR * (r // 2) + 1024 * (r % 2), 64)
                    _tile_dpbf16ps[r * P + q, 6, 7]()
    comptime for t in range(R * P):
        _tile_store[t](accs + 256 * t, 64)


@always_inline
def _round_strip[
    c_org: MutOrigin
](c: Tile[_F16, c_org], accs: _Accs, rows: Int, blocks: Int, panels: Int, j0: Int, cols: Int):
    """Round a strip of `cols` columns into C from column j0 on."""
    for r in range(blocks):
        var i0 = min(r * rows, c.rows - rows)
        for h in range(ceildiv(cols, 16)):
            var live = min(16, cols - 16 * h)
            for i in range(rows):
                var v = (accs + 256 * (r * panels + h) + 16 * i).unsafe_load[width=16]().cast[_F16]()
                var d = c.ptr + (i0 + i) * c.stride + j0 + 16 * h
                if live == 16:
                    d.unsafe_store(0, v)
                else:
                    for e in range(live):
                        d[e] = v[e]


@no_inline
def _few_worker[
    R: Int, FAR: Bool, b_org: ImmOrigin, a_org: ImmOrigin, c_org: MutOrigin
](
    b: Tile[_F16, b_org], a: Tile[_F16, a_org], c: Tile[_F16, c_org],
    s0: Int, s1: Int, j0: Int, j1: Int, parts: _Accs, to_c: Bool, bad: _Accs, ap: _Bytes, piece: Int,
):
    """The columns j0 .. j1 of the product, j0 a multiple of 32, over the K
    steps s0 .. s1: rounded into C with `to_c`, else left in `parts`, one
    `_STRIP` after the other. A is split into the room at `ap`, and `bad` is set
    to 1 if A or B holds an inf or a NaN. R is `_blocks` of the rows."""
    comptime P = _panels(R)
    comptime A_STEP = _PAIR * ceildiv(R, 2)
    var rows = ceildiv(a.rows, R)
    var top = _Top(0)
    var buf = stack_allocation[2 * _PAIR, UInt8, alignment=64]()
    var own = stack_allocation[_STRIP, Float32, alignment=64]()
    _configure(rows, R)
    var keep = not to_c or s1 - s0 > piece
    var p0 = s0
    while p0 < s1:
        var p1 = min(s1, p0 + piece)
        for r in range(R):
            var i0 = min(r * rows, a.rows - rows)
            for i in range(rows):
                for s in range(p0, p1):
                    _split_row(
                        a.addr(i0 + i, 32 * s), a.cols - 32 * s,
                        ap + (s - p0) * A_STEP + _PAIR * (r // 2) + 1024 * (r % 2) + 64 * i, top,
                    )
        var accs = parts if keep else own
        var j = j0
        while j < j1:
            var cols = min(16 * P, j1 - j)
            var full = P
            comptime for q in range(1, P + 1):
                if ceildiv(cols, 16) == q:
                    full = q
                    _strip[R, q, FAR](b, ap, buf, accs, p0, p1, j, cols, top, p0 > s0)
            if to_c and p1 == s1:
                _round_strip(c, accs, rows, R, full, j, cols)
            if keep:
                accs = accs + _STRIP
            j += 16 * P
        p0 = p1
    # The caller alone, on the whole product.
    if to_c and j1 - j0 == b.cols:
        _amx_release(a.rows * a.cols * b.cols)
    else:
        _amx_release()
    if _special(top):
        bad[0] = 1


def f16_few_gemm(
    mut c: Matrix[_F16], a: Matrix[_F16], b: Matrix[_F16], workers: Int, split_k: Bool = False, piece: Int = 0,
) -> Bool:
    """C = A * B for up to 48 rows of A, on up to `workers` threads that split
    the columns, or K with `split_k`. False, with C undefined, when A or B holds
    an inf or a NaN. The caller guarantees AMX-BF16 (`amx_bf16_usable`).
    `piece` sets how many 32-deep K steps to take at a time, 0 to choose."""
    comptime if not CompilationTarget.has_intel_amx():
        return False
    var ok = True
    comptime for R in range(1, 4):
        if _blocks(a.rows) == R:
            if a.cols * b.cols >= (1 << 19):
                ok = _few_run[R, True](c, a, b, workers, split_k, piece)
            else:
                ok = _few_run[R, False](c, a, b, workers, split_k, piece)
    return ok


@no_inline
def _few_run[
    R: Int, FAR: Bool
](mut c: Matrix[_F16], a: Matrix[_F16], b: Matrix[_F16], workers: Int, split_k: Bool, force: Int) -> Bool:
    """The body of `f16_few_gemm`."""
    var cv = c.noalias_view()
    var av = a.noalias_view()
    var bv = b.noalias_view()
    var n = b.cols
    var steps = ceildiv(a.cols, 32)
    var units = steps if split_k else ceildiv(n, 32)
    var w = min(units, max(1, workers))
    # On one core a K past 3500 is taken 1024 rows at a time, as in bf16few.mojo,
    # which also keeps the split A small: 1.19x (geometric mean of 40 random
    # shapes with K 3000 to 8000, with those it opened to this kernel). On 4
    # cores the pieces lost with a wide N (13x1907x3637 0.87x).
    var piece = force if force > 0 else (32 if w == 1 and steps > 110 else steps)
    var width = 16 * _panels(R)
    var strips = ceildiv(n, width)
    # Sums that outlive a strip: for the caller to add, or for the next piece of K.
    var per = strips * _STRIP + 16 if split_k or steps > piece else 0
    # Each worker splits A for itself; a spare line keeps their copies off each
    # other's cache sets.
    var a_per = min(piece, ceildiv(units, w) if split_k else steps) * _PAIR * ceildiv(R, 2) + 64
    # A line for each worker to say it saw an inf or a NaN, then its sums.
    var ws = Scratch((per * w + 16 * w) * 4 + a_per * w + 64)
    var bad = _Accs(unsafe_from_address=(Int(ws.ptr) + 63) & ~63)
    var base = bad + 16 * w
    var aps = (base + per * w).unsafe_bitcast[UInt8]()
    for x in range(w):
        bad[16 * x] = 0
    if w == 1:
        _few_worker[R, FAR](bv, av, cv, 0, steps, 0, n, base, True, bad, aps, piece)
    else:
        def part(x: Int) {imm cv, imm av, imm bv, imm n, imm w, imm units, imm steps, imm split_k, imm base, imm per, imm bad, imm aps, imm a_per, imm piece}:
            if split_k:
                _few_worker[R, FAR](
                    bv, av, cv, (x * units) // w, ((x + 1) * units) // w, 0, n,
                    base + x * per, False, bad + 16 * x, aps + x * a_per, piece,
                )
            else:
                _few_worker[R, FAR](
                    bv, av, cv, 0, steps, 32 * ((x * units) // w),
                    min(n, 32 * (((x + 1) * units) // w)), base + x * per, True, bad + 16 * x, aps + x * a_per, piece,
                )

        fork_join(part, w)
    amx_threads_done(w)
    var ok = True
    for x in range(w):
        ok = ok and bad[16 * x] == 0
    if w > 1 and split_k and ok:
        var rows = ceildiv(a.rows, R)
        for t in range(strips):
            var sums = base + t * _STRIP
            var cols = min(width, n - width * t)
            for q in range(R * ceildiv(cols, 16)):
                for i in range(rows):
                    var at = sums + 256 * q + 16 * i
                    var v = at.unsafe_load[width=16]()
                    for x in range(1, w):
                        v += (at + x * per).unsafe_load[width=16]()
                    at.unsafe_store(offset=0, val=v)
            _round_strip(cv, sums, rows, R, ceildiv(cols, 16), width * t, cols)
    ws.release()
    return ok


def _few_ok(m: Int, n: Int, k: Int, cores: Int) -> Bool:
    """The shapes for this kernel, on `cores` cores.

    Emerald Rapids, random shapes against the routes it takes over. 4 cores in
    loops: 1.38x (geometric mean of 60; 23x217x3364 2.0x, 16x863x1290 1.5x,
    37x676x1307 1.2x), right after an f32 300^3 call 1.45x (50) and 4 ms apart
    level. One core in loops: 1.32x with 10 to 28 rows (50), 1.15x with up to 48
    (60). While other tenants slow the machine it is only level on 4 cores.

    With 9 to 12 rows and a B past the L2 (2^20 elements), separate processes in
    loops: 1.6x on 4 cores (34 shapes) and 1.4x on one (30), up to 4x under 256
    columns, where the old routes leave cores idle (10x128x11559 4.1x,
    12x215x23558 2.3x). Out: 10x697x4579 0.90x, on one core 10x487x4430 0.81x
    and 9x389x6659 0.89x, and on 4 cores over 700 columns more than 3.2M
    elements (0.8-1.2x) or a K past 1700 (12x1231x1984 0.86x, 12x850x3500
    0.74x), unless N is a multiple of 32 (10x800x2600 1.28x, 12x736x3645
    1.23x).

    Out, where it lost: a K under 200, or 400 on 4 cores (12x92x666 and
    16x84x492 0.6x), a narrow N on one core (23x14x3224 0.84x), on 4 cores a wide
    N with a K so deep that the split A fills the L2 (31x788x5653 and
    14x900x7000 0.6x), and on one core many rows with a large B (40x3158x342
    0.91x)."""
    var elems = n * k
    if m < 8 or m > 48 or elems < 40000:
        return False
    if m <= 12 and elems > (1 << 20):
        if cores == 1:
            return m >= 9 and 100 <= n <= (550 if m >= 10 else 256) and (n <= 256 or k >= 12 * n)
        if m < 10 or n < 100 or k < 600 or (k > 4000 and k < 8 * n):
            return False
        return n <= 700 or (elems <= 3_200_000 and (k <= 1700 or n % 32 == 0))
    if cores == 1:
        # At N a multiple of 32 no load of B crosses a cache line, and it holds:
        # 1.46-1.76x (12 shapes, 37x480x2500 to 48x3424x2500), under K 300 not
        # (48x8000x208 0.87x).
        if m > 36 and elems > 900000 and (n % 32 != 0 or k < 300):
            return False
        return m >= 10 and n >= (32 if m <= 26 else 24) and k >= 200
    if k >= 600 and k >= 16 * n and n <= 100:
        return n >= 20 or (m >= 19 and n >= 6)
    # Split by columns, each core holds the split A for all of K.
    if (m <= 12 and k < (600 if m >= 10 and n >= 450 else 1000)) or elems < 80000 or (k > 5000 and k < 8 * n):
        return False
    return k >= (400 if m > 12 and n >= 100 else 600) and n >= (32 if m <= 26 else 20)


def f16_few_try(mut c: Matrix[_F16], a: Matrix[_F16], b: Matrix[_F16]) -> Bool:
    """C = A * B with this kernel, if it is the one for the shape and the
    moment; False otherwise, with C undefined. The caller guarantees AMX-BF16
    (`amx_bf16_usable`)."""
    var m = a.rows
    var n = b.cols
    var k = a.cols
    var cores = physical_cores()
    if cores == 1 and f16_hilo_wide_ok(m, n, k):
        # Only an inf or a NaN makes it decline, and this kernel would too.
        if not hilo_gemm_grid(c, a, b, 1, 1, 4, 4, 32):
            return False
        amx_note_awake()
        return True
    if not _few_ok(m, n, k, cores):
        return False
    var work = m * n * k
    if cores > 1 and work < (1 << 27) and not pool_warm_peek():
        return False
    if work < (1 << 21):
        # With an eighth of K, as before `f16_hilo_loop_ok`: only loops pass.
        if f16_hilo_loop_ok(m, n, k) or f16_hilo_small_ok(m, n, k):
            if not amx_awake[RECORD=False](m, n, k // 8):
                return False
        elif not amx_awake(m, n, k // 8):
            return False
    var split_k = k >= 8 * n
    # As in `bf16_few_try`: a thread leaves a set of sums for the caller to add.
    var threads = max(1, min(cores, ceildiv(k, 32) // 5)) if split_k else cores
    if not f16_few_gemm(c, a, b, threads, split_k):
        return False
    amx_note_awake()
    return True
