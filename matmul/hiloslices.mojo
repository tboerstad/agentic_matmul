"""f16 GEMM on bf16 AMX tiles with K split over the threads, for a target with
AMX-BF16 but no AMX-FP16.

The kernel and the split of every value into a hi and a lo part are those of
hilo.mojo. There the threads share out the rows or columns of C, and with the
rows shared out each of them splits all of B for itself. With a few row blocks per
thread that costs as much as the products. Here each thread takes its own slice of
K, so every part of A and B is split once, and leaves f32 sums for all of C,
which the threads then add up and round.
"""

from matmul.amx import _amx_configure, _amx_release, amx_threads_done
from matmul.cpu_cache import physical_cores
from matmul.fork_join import fork_join, pool_free, pool_warm_peek, sole_begin, sole_end
from matmul.hilo import _F16, _SKEW, _STEP, _Side, _kernel, _special, _split_b, _store_c, hilo_panel_bytes
from matmul.matrix import Matrix
from matmul.tile import Tile
from matmul.workspace import Scratch
from std.atomic import Atomic
from std.math import ceildiv
from std.sys import CompilationTarget

comptime _Bytes = Pointer[UInt8, MutUntrackedOrigin]
comptime _Accs = Pointer[Float32, MutUntrackedOrigin]
# Floats in the sums of one 32x32 block of C.
comptime _BLOCK = 1024
# 32-deep K steps to take at a time: 40 KB of split A stay in the L1, and 40 KB of
# B for each 32 columns in the L2. 16 and 24 steps read the same up to 512
# columns and 0.6-0.9x past them.
comptime _CHUNK = 10


def _slice_worker[
    a_org: ImmOrigin, b_org: ImmOrigin, c_org: MutOrigin
](
    c: Tile[_F16, c_org], a: Tile[_F16, a_org], b: Tile[_F16, b_org],
    s0: Int, s1: Int, chunk: Int, buf: _Bytes, sums: _Accs, pre: Int,
    stop: Pointer[Int64, MutUntrackedOrigin],
):
    """The products over the K steps s0 .. s1 with all rows of A and columns of
    B, summed into `sums`, one `_BLOCK` per 32x32 block of C, row block by row
    block. At an inf or a NaN it sets `stop`, and returns once any thread did."""
    var m = a.rows
    var n = b.cols
    var tiles = ceildiv(n, 32)
    var ablk = chunk * _STEP + _SKEW
    var bbuf = buf + 2 * ablk
    var panel = ablk if pre == 0 else hilo_panel_bytes(a.cols)
    var end = min(a.cols, 32 * s1)
    # C is only written from the sums; the side work splits the next block of A.
    var side = _Side(c, a, buf)
    _amx_configure()
    for k0 in range(32 * s0, end, 32 * chunk):
        var kreal = min(32 * chunk, end - k0)
        var steps = ceildiv(kreal, 32)
        if pre == 0:
            side.top = _split_b(b, 0, n, k0, kreal, panel, bbuf, side.top)
        else:
            bbuf = _Bytes(unsafe_from_address=pre + (k0 // 32) * _STEP)
        side.set_a(0, min(32, m), k0, kreal, buf)
        var aw = 0
        for i in range(0, m, 32):
            side.finish_a()
            if _special(side.top):
                _ = stop.unsafe_bitcast[Atomic[Int64]]()[].fetch_add(1)
            if stop.unsafe_bitcast[Atomic[Int64]]()[].load() != 0:
                _amx_release()
                return
            var ab = buf + aw * ablk
            aw = 1 - aw
            if i + 32 < m:
                side.set_a(i + 32, min(32, m - i - 32), k0, kreal, buf + aw * ablk)
            for t in range(tiles):
                var acc = sums + ((i // 32) * tiles + t) * _BLOCK
                var pb = (bbuf + t * panel).as_imm()
                var more = k0 > 32 * s0
                var wide = n - 32 * t > 16
                if m - i > 16 and wide:
                    _kernel[2, 2, True](ab.as_imm(), pb, steps, acc, more, side, 0, 2)
                elif m - i > 16:
                    _kernel[2, 1, False](ab.as_imm(), pb, steps, acc, more, side, 0, 2)
                elif wide:
                    _kernel[1, 2, False](ab.as_imm(), pb, steps, acc, more, side, 0, 2)
                else:
                    _kernel[1, 1, False](ab.as_imm(), pb, steps, acc, more, side, 0, 2)
    _amx_release()


def _add_up[
    c_org: MutOrigin
](c: Tile[_F16, c_org], sums: _Accs, per: Int, w: Int, i0: Int, i1: Int):
    """Adds the sums of `w` threads, `per` floats apart, for the row blocks
    i0 .. i1 and rounds them into C."""
    var tiles = ceildiv(c.cols, 32)
    for i in range(i0, i1):
        var rows = min(32, c.rows - 32 * i)
        for t in range(tiles):
            var cols = min(32, c.cols - 32 * t)
            var acc = sums + (i * tiles + t) * _BLOCK
            for h in range(1 if cols <= 16 else 2):
                for r in range(rows):
                    var at = acc + (r // 16) * 512 + (r % 16) * 16 + 256 * h
                    var v = at.unsafe_load[width=16]()
                    for x in range(1, w):
                        v += (at + x * per).unsafe_load[width=16]()
                    at.unsafe_store(offset=0, val=v)
            _store_c(c, acc.as_imm(), 32 * i, 32 * t, rows, cols)


def f16_slices_gemm(
    mut c: Matrix[_F16], a: Matrix[_F16], b: Matrix[_F16], workers: Int, chunk_req: Int = _CHUNK,
    pre: Int = 0,
) -> Bool:
    """C = A * B with K split over up to `workers` threads. False, with C
    undefined, when A or B holds an inf or a NaN. `pre` is the address of B split
    by `hilo_split_b` (`b` is then read only for its shape), 0 to split it here.
    The caller guarantees AMX-BF16 (`amx_bf16_usable`)."""
    comptime if not CompilationTarget.has_intel_amx():
        # The tile intrinsics cannot be selected without the feature.
        return False
    var cv = c.noalias_view()
    var av = a.noalias_view()
    var bv = b.noalias_view()
    var steps = ceildiv(a.cols, 32)
    var w = max(1, min(workers, steps))
    var blocks = ceildiv(a.rows, 32)
    var tiles = ceildiv(b.cols, 32)
    # Even chunks within a slice.
    var slice = ceildiv(steps, w)
    var chunk = ceildiv(slice, ceildiv(slice, chunk_req))
    # Per thread its split A and B, then its sums; a spare page in between.
    var room = (2 + (tiles if pre == 0 else 0)) * (chunk * _STEP + _SKEW)
    var per = (room + blocks * tiles * _BLOCK * 4 + 8191) & ~4095
    var ws = Scratch(per * w + 64 + 4096, huge=True)
    var base = _Bytes(unsafe_from_address=(Int(ws.ptr) + 4095) & ~4095)
    var stop = (base + per * w).unsafe_bitcast[Int64]()
    stop[0] = 0
    room = (room + 63) & ~63

    def slices(x: Int) {imm}:
        var at = base + x * per
        _slice_worker(
            cv, av, bv, x * steps // w, (x + 1) * steps // w, chunk, at,
            (at + room).unsafe_bitcast[Float32](), pre, stop,
        )

    fork_join(slices, w)
    amx_threads_done(w)
    var ok = stop[0] == 0
    if ok:
        var sums = (base + room).unsafe_bitcast[Float32]()
        # Sums under 8192 elements of C: one thread adds them in 2 us or less.
        if c.rows * c.cols <= 8192 or w == 1:
            _add_up(cv, sums, per // 4, w, 0, blocks)
        else:
            var parts = min(w, blocks)

            def rows(x: Int) {imm}:
                _add_up(cv, sums, per // 4, w, x * blocks // parts, (x + 1) * blocks // parts)

            fork_join(rows, parts)
    ws.release()
    return ok


def _slices_ok(m: Int, n: Int, k: Int) -> Bool:
    """The shapes for this kernel on four cores. Emerald Rapids, 234 random shapes
    in turns with the routes before it: 1.29x (geometric mean) on the 80 that
    pass, 0.85x at worst (121x34x881, now out), 193x98x4967 2.5x, 134x128x3354
    1.9x, 154x64x5445 1.9x, 257x111x2715 1.5x, 153x350x2242 1.35x.

    Out: a K short against the rows or columns, where the sums cost more than the
    shared split saves (413x256x476 0.8x, 155x1817x1074 0.6x), 32 columns or
    fewer under K 2500 (248x32x1990 0.9x) except 65 to 128 rows by 23 columns or
    more, two row blocks and a wide N under K 2000 (52x522x1215 0.87x), and more
    than 512 rows, where the row split is level (1108x320x3875 0.98x)."""
    if m < 49 or m > 512 or n < 17 or n > 608:
        return False
    if k < 3 * m or 2 * k < 3 * n:
        return False
    if m <= 64 and n > 256 and k < 2000:
        return False
    if n >= 23 and n <= 32 and m > 64 and m <= 128:
        # Too few rows for the kernel of hiloring.mojo: 1.3x in loops and right
        # after an f32 product, separate processes (75 shapes; 96x32x2100 1.8x).
        # At 23 and 24 columns the AVX-512 kernels lead or are level under K 2000
        # (100x24x900 0.72x, 128x24x1024 0.83x). With 17 to 21 the dot products are
        # level, and ahead right after an f32 product (68x19x4028 0.73x).
        return k >= max(8 * m, 2000 if n <= 24 else 900)
    return k >= (2500 if n <= 32 else (1200 if n <= 48 else 800))


def f16_slices_try(mut c: Matrix[_F16], a: Matrix[_F16], b: Matrix[_F16], pre: Int = 0) -> Bool:
    """C = A * B with this kernel, if it is the one for the shape and the
    moment; False otherwise, with C undefined. The caller guarantees AMX-BF16
    (`amx_bf16_usable`). `pre` as in `f16_slices_gemm`. Core counts other than 4
    are unmeasured."""
    var m = a.rows
    var n = b.cols
    var k = a.cols
    if physical_cores() != 4 or not _slices_ok(m, n, k):
        return False
    # Over a packed B the row split has no B to split either, and is ahead at a
    # shorter K. From 2000 on 1.08-1.9x of it (15 shapes, 122x96x6793 1.9x,
    # 69x162x2687 1.7x, 65x578x7153 1.08x), below 0.8-1.5x (52x522x1215 0.79x).
    if pre != 0 and k < 2000:
        return False
    # The terms of `f16_hilo_gemm`. The next routes ask the pool themselves.
    if m * n * k < (1 << 27) and not pool_warm_peek():
        return False
    # With several callers at once each keeps to its own core on the next routes.
    var ok = sole_begin() and pool_free() and f16_slices_gemm(c, a, b, 4, pre=pre)
    sole_end()
    return ok
