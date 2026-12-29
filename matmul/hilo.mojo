"""f16 GEMM on bf16 AMX tiles, for a target with AMX-BF16 but no AMX-FP16.

Every finite f16 x is hi + lo exactly: hi is x rounded to 8 significant
bits, lo = x - hi is at most 2^-8 of x with at most 3 significant bits, and
both are exact in bf16. So

    A*B = Al*Bh + Ah*Bh + Ah*Bl + Al*Bl

and the kernel runs the first three as `tdpbf16ps`, accumulated in f32. The
dropped Al*Bl is at most 2^-16 of each product, with no preferred sign.
Relative to sum |a||b| that is far below the f16 rounding of C; an element
whose products cancel to under 1/32 of that sum can feel it, where the f32
routes only have their own rounding.

`amx_f16_hilo_gemm` (amx.mojo) feeds the same three products to the bf16
sweep as one product over three copies of K. This kernel is written for the
split instead:

  * The products are chained so that neighbours share an operand: Al*Bh,
    then Ah*Bh (B stays in its tiles), then Ah*Bl (A stays). A K step loads
    8 tiles for its 12 tile products instead of 12, and the packed operands
    hold two parts instead of three copies.
  * Each worker splits its own rows of A, one 32-row block at a time into
    its L1, and its own columns of B, so no worker reads a buffer that
    another core has just written.
  * The workers form a rows x columns grid picked by a cost estimate
    (`_grid`), since splitting costs about as much per tile as three to
    four tile products and is repeated by every worker that shares the
    rows or the columns.
  * A worker that is done with its rows takes over blocks from the others on
    its columns. On a shared VM a core can run at half speed for seconds
    (another tenant on its sibling thread), and fixed ranges then wait for it:
    in such a phase 597x450x140 read 0.78x of the f16 routes before this
    kernel with fixed ranges and 1.16x with this.

A pair of parts sharing Ah cannot treat inf and NaN: inf * lo with lo = 0 is
NaN. The split keeps the largest exponent it saw, and when an operand holds
an inf or a NaN the call returns False with C undefined, for the caller to
run another route.
"""

from matmul.amx import (
    _amx_configure,
    _amx_release,
    _tile_dpbf16ps,
    _tile_load,
    _tile_load_nt,
    _tile_store,
    _tile_zero,
    amx_threads_done,
)
from matmul.cpu_cache import l2_cache_size, physical_cores
from matmul.fork_join import fork_join
from matmul.matrix import Matrix
from matmul.tile import Tile
from matmul.workspace import Scratch
from std.atomic import Atomic
from std.math import ceildiv
from std.memory import bitcast
from std.sys import CompilationTarget, num_physical_cores
from std.sys.intrinsics import llvm_intrinsic, masked_load, masked_store, prefetch, PrefetchOptions

comptime _F16 = DType.float16
comptime _V16 = SIMD[DType.float16, 16]
comptime _V32 = SIMD[DType.float16, 32]
comptime _U16 = SIMD[DType.uint32, 16]
# The largest magnitude bits seen, lane by lane.
comptime _Top = SIMD[DType.uint16, 32]
# One K step of a 32-row (32-column) operand block: hi and lo parts of its
# two 1 KB tiles.
comptime _STEP = 4096
# Bytes added per 32-column panel of the packed B, so that the panels' rows
# do not all fall in one L1 set (a panel is a multiple of 4 KB otherwise).
comptime _SKEW = 256


@always_inline
def _load32[
    org: ImmOrigin
](p: Pointer[Float16, org], count: Int) -> _V32:
    """The first `count` of 32 values at `p`, zeros in the other lanes."""
    if count >= 32:
        return p.unsafe_load[width=32]()
    if count <= 0:
        return _V32(0)
    var lane = SIMD[DType.int16, 32]()
    comptime for e in range(32):
        lane[e] = Int16(e)
    return masked_load[32](p, lane.lt(SIMD[DType.int16, 32](Int16(count))), _V32(0))


@always_inline
def _exp_max(top: _Top, v: _V32) -> _Top:
    return max(top, bitcast[DType.uint16, 32](v) & 0x7FFF)


@always_inline
def _special(top: _Top) -> Bool:
    """Whether a magnitude seen by `_exp_max` is an inf or a NaN."""
    return top.reduce_max() >= 0x7C00


@always_inline
def _round_hi(x: SIMD[DType.float32, 16]) -> _U16:
    """The f32 bits of `x` rounded to 8 significant bits (half away from
    zero): a bf16 value. Truncating instead saved nothing measurable and
    left lo up to twice as large, always with the sign of x."""
    return (bitcast[DType.uint32, 16](x) + 0x8000) & 0xFFFF0000


@always_inline
def _split_pair(v0: _V16, v1: _V16, d: Pointer[UInt8, MutUntrackedOrigin]):
    """One packed tile row, `v0` and `v1` pair-interleaved: the hi parts at
    `d` and the lo parts 2 KB on."""
    var x0 = v0.cast[DType.float32]()
    var x1 = v1.cast[DType.float32]()
    var h0 = _round_hi(x0)
    var h1 = _round_hi(x1)
    var l0 = bitcast[DType.uint32, 16](x0 - bitcast[DType.float32, 16](h0))
    var l1 = bitcast[DType.uint32, 16](x1 - bitcast[DType.float32, 16](h1))
    d.unsafe_bitcast[UInt32]().unsafe_store(0, h1 | (h0 >> 16))
    (d + 2048).unsafe_bitcast[UInt32]().unsafe_store(0, l1 | (l0 >> 16))


@no_inline
def _split_b[
    b_org: ImmOrigin
](
    b: Tile[_F16, b_org], j0: Int, cols: Int, k0: Int, kreal: Int, panel: Int,
    dst: Pointer[UInt8, MutUntrackedOrigin], seen: _Top,
) -> _Top:
    """Columns j0 .. j0 + cols of the rows k0 .. k0 + kreal of B as split
    32-column panels, `panel` bytes apart, zeros past the end of B. Returns
    `seen` with their magnitudes."""
    var top = seen
    var tiles = ceildiv(cols, 32)
    for p in range(16 * ceildiv(kreal, 32)):
        var q = 2 * p
        var out = dst + (p // 16) * _STEP + (p % 16) * 64
        var live0 = q < kreal
        var live1 = q + 1 < kreal
        var r0 = b.addr(k0 + (q if live0 else 0), j0)
        var r1 = b.addr(k0 + (q + 1 if live1 else 0), j0)
        var ahead = q + 17 < kreal
        for t in range(tiles):
            var o = 32 * t
            if ahead:
                prefetch[PrefetchOptions().for_read().high_locality().to_data_cache()](r0 + 16 * b.stride + o)
                prefetch[PrefetchOptions().for_read().high_locality().to_data_cache()](r1 + 16 * b.stride + o)
            var v0 = _load32(r0 + o, cols - o if live0 else 0)
            var v1 = _load32(r1 + o, cols - o if live1 else 0)
            top = _exp_max(_exp_max(top, v0), v1)
            var d = out + t * panel
            _split_pair(v0.slice[16](), v1.slice[16](), d)
            _split_pair(v0.slice[16, offset=16](), v1.slice[16, offset=16](), d + 1024)
    return top


@always_inline
def _split_row[
    a_org: ImmOrigin
](
    p: Pointer[Float16, a_org], count: Int, d: Pointer[UInt8, MutUntrackedOrigin],
    mut top: _Top,
):
    """One row of an A tile: 32 values of an A row (zeros past `count`), the
    hi parts at `d` and the lo parts 2 KB on."""
    var v = _load32(p, count)
    top = _exp_max(top, v)
    # The even and the odd values are the two halves of the packed pairs.
    var w = v.shuffle[
        0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30,
        1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31,
    ]()
    _split_pair(w.slice[16](), w.slice[16, offset=16](), d)


struct _Side[c_org: MutOrigin, a_org: ImmOrigin](Movable):
    """Vector work done between the tile products of a sweep: a tile product
    is one uop per 16 cycles, so the vector ports are nearly free meanwhile.
    In this order: the rows of the accumulator block stored last are rounded
    into C, rows of the next A block are split."""

    var c_row: Pointer[Float16, Self.c_org]
    var c_step: Int
    var acc: Pointer[Float32, MutUntrackedOrigin]
    var c_at: Int
    var c_end: Int
    # A: rows a_row .. a_rows of the block, `a_live` of them real.
    var a: Tile[_F16, Self.a_org]
    var a_i: Int
    var a_k: Int
    var a_kreal: Int
    var a_dst: Pointer[UInt8, MutUntrackedOrigin]
    var a_row: Int
    var a_rows: Int
    var a_live: Int
    var a_s: Int
    var a_steps: Int
    var top: _Top

    def __init__(
        out self, c: Tile[_F16, Self.c_org], a: Tile[_F16, Self.a_org],
        buf: Pointer[UInt8, MutUntrackedOrigin],
    ):
        self.c_row = c.ptr
        self.c_step = c.stride
        self.acc = buf.unsafe_bitcast[Float32]()
        self.c_at = 0
        self.c_end = 0
        self.a = a.copy()
        self.a_i = 0
        self.a_k = 0
        self.a_kreal = 0
        self.a_dst = buf
        self.a_row = 0
        self.a_rows = 0
        self.a_live = 0
        self.a_s = 0
        self.a_steps = 0
        self.top = _Top(0)

    @always_inline
    def set_a(mut self, i: Int, live: Int, k0: Int, kreal: Int, dst: Pointer[UInt8, MutUntrackedOrigin]):
        self.a_i = i
        self.a_live = live
        self.a_rows = 16 if live <= 16 else 32
        self.a_k = k0
        self.a_kreal = kreal
        self.a_steps = ceildiv(kreal, 32)
        self.a_dst = dst
        self.a_row = 0
        self.a_s = 0

    @always_inline
    def run(mut self, c_units: Int, a_units: Int):
        if self.c_at < self.c_end:
            var e = min(self.c_end, self.c_at + c_units)
            for r in range(self.c_at, e):
                var src = self.acc + (r // 16) * 512 + (r % 16) * 16
                var row = self.c_row + r * self.c_step
                row.unsafe_store(0, src.unsafe_load[width=16]().cast[_F16]())
                row.unsafe_store(16, (src + 256).unsafe_load[width=16]().cast[_F16]())
            self.c_at = e
            return
        if self.a_row < self.a_rows:
            self.split_a(a_units)

    @always_inline
    def split_a(mut self, units: Int):
        """Up to `units` pieces of 32 values of the current A row."""
        var r = self.a_row
        var live = r < self.a_live
        var src = self.a.addr(self.a_i + (r if live else 0), self.a_k)
        var out = self.a_dst + (r // 16) * 1024 + (r % 16) * 64
        var e = min(self.a_steps, self.a_s + units)
        var top = self.top
        for s in range(self.a_s, e):
            _split_row(src + 32 * s, (self.a_kreal - 32 * s) if live else 0, out + s * _STEP, top)
        self.top = top
        if e >= self.a_steps:
            self.a_s = 0
            self.a_row = r + 1
        else:
            self.a_s = e

    @no_inline
    def finish_a(mut self):
        self.finish_c()
        if self.a_s > 0:
            self.split_a(self.a_steps)
        var top = self.top
        for r in range(self.a_row, self.a_rows):
            var live = r < self.a_live
            var src = self.a.addr(self.a_i + (r if live else 0), self.a_k)
            var out = self.a_dst + (r // 16) * 1024 + (r % 16) * 64
            for s in range(self.a_steps):
                _split_row(src + 32 * s, (self.a_kreal - 32 * s) if live else 0, out + s * _STEP, top)
        self.top = top
        self.a_row = self.a_rows

    @always_inline
    def finish_c(mut self):
        while self.c_at < self.c_end:
            self.run(32, 0)


@always_inline
def _claim(
    ctr: Pointer[Int64, MutUntrackedOrigin], wi: Int, gm: Int, gn: Int,
    wj: Int, mb: Int, steal: Bool,
) -> Int:
    """The next 32-row block for the worker in grid row `wi`: one of its own
    range, then, when `steal`, one left in the range of another worker on
    the same columns. -1 when none is left. Each worker's range has its own
    counter line (8 words) at `ctr`."""
    for d in range(gm if steal else 1):
        var v = (wi + d) % gm
        var cell = ctr + 8 * (v * gn + wj)
        var end = ((v + 1) * mb) // gm
        if Int(cell[0]) >= end:
            continue
        var got = Int(cell.unsafe_bitcast[Atomic[Int64]]()[].fetch_add(1))
        if got < end:
            return got
    return -1


@always_inline
def _kernel[
    R: Int, N: Int, NT: Bool, a_org: ImmOrigin, b_org: ImmOrigin, s_org: MutOrigin,
    sc_org: MutOrigin, sa_org: ImmOrigin,
](
    ab: Pointer[UInt8, a_org], bp: Pointer[UInt8, b_org], steps: Int,
    acc: Pointer[Float32, s_org], load: Bool,
    mut side: _Side[sc_org, sa_org], cu: Int, au: Int,
):
    """R x N accumulator tiles (tmm0-3) over `steps` K steps, resumed from
    `acc` when `load` and stored back to it (tile (r, n) 256 * (2r + n)
    floats in)."""

    @always_inline
    def dot() {}:
        _tile_dpbf16ps[0, 4, 6]()
        comptime if N == 2:
            _tile_dpbf16ps[1, 4, 7]()
        comptime if R == 2:
            _tile_dpbf16ps[2, 5, 6]()
            comptime if N == 2:
                _tile_dpbf16ps[3, 5, 7]()

    if load:
        _tile_load[0](acc, 64)
        comptime if N == 2:
            _tile_load[1](acc + 256, 64)
        comptime if R == 2:
            _tile_load[2](acc + 512, 64)
            comptime if N == 2:
                _tile_load[3](acc + 768, 64)
    else:
        _tile_zero[0]()
        _tile_zero[1]()
        _tile_zero[2]()
        _tile_zero[3]()
    for s in range(steps):
        var x = ab + s * _STEP
        var y = bp + s * _STEP

        @always_inline
        def load_b(off: Int) {imm y}:
            comptime if NT:
                _tile_load_nt[6](y + off, 64)
                comptime if N == 2:
                    _tile_load_nt[7](y + off + 1024, 64)
            else:
                _tile_load[6](y + off, 64)
                comptime if N == 2:
                    _tile_load[7](y + off + 1024, 64)

        load_b(0)
        _tile_load[4](x + 2048, 64)
        comptime if R == 2:
            _tile_load[5](x + 3072, 64)
        dot()
        side.run(cu, au)
        _tile_load[4](x, 64)
        comptime if R == 2:
            _tile_load[5](x + 1024, 64)
        dot()
        side.run(cu, au)
        load_b(2048)
        dot()
        side.run(cu, au)
    _tile_store[0](acc, 64)
    comptime if N == 2:
        _tile_store[1](acc + 256, 64)
    comptime if R == 2:
        _tile_store[2](acc + 512, 64)
        comptime if N == 2:
            _tile_store[3](acc + 768, 64)


@always_inline
def _store_c[
    c_org: MutOrigin, s_org: ImmOrigin
](
    c: Tile[_F16, c_org], acc: Pointer[Float32, s_org], i0: Int, j0: Int,
    rows: Int, cols: Int,
):
    """Round a 32x32 accumulator block into C, keeping its live rows and
    columns."""
    var row = c.addr(i0, j0)
    var step = c.stride
    if cols == 32:
        for r in range(rows):
            var src = acc + (r // 16) * 512 + (r % 16) * 16
            row.unsafe_store(0, src.unsafe_load[width=16]().cast[_F16]())
            row.unsafe_store(16, (src + 256).unsafe_load[width=16]().cast[_F16]())
            row = row.unsafe_offset(step)
        return
    var lane = SIMD[DType.int32, 16]()
    comptime for e in range(16):
        lane[e] = Int32(e)
    var m0 = lane.lt(SIMD[DType.int32, 16](Int32(cols)))
    var m1 = lane.lt(SIMD[DType.int32, 16](Int32(cols - 16)))
    for r in range(rows):
        var src = acc + (r // 16) * 512 + (r % 16) * 16
        masked_store[16](src.unsafe_load[width=16]().cast[_F16](), row, m0)
        if cols > 16:
            masked_store[16]((src + 256).unsafe_load[width=16]().cast[_F16](), row + 16, m1)
        row = row.unsafe_offset(step)


def _worker[
    a_org: ImmOrigin, b_org: ImmOrigin, c_org: MutOrigin
](
    c: Tile[_F16, c_org], a: Tile[_F16, a_org], b: Tile[_F16, b_org],
    wi: Int, gm: Int, wj: Int, gn: Int, steps_b: Int, steps_a: Int, group: Int,
    buf: Pointer[UInt8, MutUntrackedOrigin], cu: Int, au: Int,
    ctrs: Pointer[Int64, MutUntrackedOrigin], pre: Int,
) -> Bool:
    """The work of grid cell (wi, wj): its columns of C, for its own rows and
    those it takes over from the other workers of its column range. Returns
    whether every operand value it split was finite."""
    var m = a.rows
    var mb = ceildiv(m, 32)
    var nb = ceildiv(b.cols, 32)
    var i0 = 32 * ((wi * mb) // gm)
    var j0 = 32 * ((wj * nb) // gn)
    var j1 = min(b.cols, 32 * (((wj + 1) * nb) // gn))
    if j0 >= j1:
        return True
    var ctr = ctrs
    var k = a.cols
    var panel = steps_b * _STEP + _SKEW
    var ablk = steps_a * _STEP + _SKEW
    var bbuf = buf + 2 * ablk
    var sc = (bbuf + (group * panel if pre == 0 else 0)).unsafe_bitcast[Float32]()
    var pre_panel = hilo_panel_bytes(k)
    var kc = 32 * steps_b
    var ka = 32 * steps_a
    # The accumulators of a whole group survive from one B chunk to the next.
    var keep = k > kc
    var side = _Side(c, a, buf)
    _amx_configure()
    for jg in range(j0, j1, 32 * group):
        var cols = min(32 * group, j1 - jg)
        var tiles = ceildiv(cols, 32)
        for k0 in range(0, k, kc):
            var kreal = min(kc, k - k0)
            var bp = bbuf
            var step = panel
            if pre == 0:
                side.top = _split_b(b, jg, cols, k0, kreal, panel, bbuf, side.top)
            else:
                step = pre_panel
                bp = Pointer[UInt8, MutUntrackedOrigin](
                    unsafe_from_address=pre + (jg // 32) * pre_panel + (k0 // 32) * _STEP
                )
            var aw = 0
            # Every group and B chunk hands out the rows anew. Rows whose
            # accumulators wait for the next chunk stay with their worker.
            var next = _claim(ctr, wi, gm, gn, wj, mb, not keep)
            if next >= 0:
                side.set_a(32 * next, min(32, m - 32 * next), k0, min(ka, kreal), buf)
            while next >= 0:
                var i = 32 * next
                var rows = min(32, m - i)
                next = _claim(ctr, wi, gm, gn, wj, mb, not keep)
                for kk in range(k0, k0 + kreal, ka):
                    var kr = min(ka, k0 + kreal - kk)
                    var steps = ceildiv(kr, 32)
                    side.finish_a()
                    if _special(side.top):
                        _amx_release()
                        return False
                    var ab = buf + aw * ablk
                    aw = 1 - aw
                    if kk + kr < k0 + kreal:
                        side.set_a(i, rows, kk + kr, min(ka, k0 + kreal - kk - kr), buf + aw * ablk)
                    elif next >= 0:
                        side.set_a(32 * next, min(32, m - 32 * next), k0, min(ka, kreal), buf + aw * ablk)
                    var last = kk + kr >= k
                    var row_sc = sc + (((i - i0) // 32) * group) * 1024 if keep else sc
                    for t in range(tiles):
                        var w = min(32, cols - 32 * t)
                        # With one K block two accumulator blocks take turns:
                        # one is rounded into C while the next fills.
                        var acc = sc + (t % 2) * 1024 if k <= ka else row_sc + t * 1024
                        var pb = bp + t * step + ((kk - k0) // 32) * _STEP
                        if rows > 16 and w > 16:
                            _kernel[2, 2, True](ab.as_imm(), pb.as_imm(), steps, acc, kk > 0, side, cu, au)
                        elif rows > 16:
                            _kernel[2, 1, False](ab.as_imm(), pb.as_imm(), steps, acc, kk > 0, side, cu, au)
                        elif w > 16:
                            _kernel[1, 2, False](ab.as_imm(), pb.as_imm(), steps, acc, kk > 0, side, cu, au)
                        else:
                            _kernel[1, 1, False](ab.as_imm(), pb.as_imm(), steps, acc, kk > 0, side, cu, au)
                        if last:
                            side.finish_c()
                            if w == 32:
                                side.c_row = c.addr(i, jg + 32 * t)
                                side.acc = acc
                                side.c_at = 0
                                side.c_end = rows
                            else:
                                _store_c(c, acc.as_imm(), i, jg + 32 * t, rows, w)
            side.finish_c()
            ctr = ctr + 8 * gm * gn
    if gm * gn == 1:
        _amx_release(m * b.cols * k)
    else:
        _amx_release()
    return not _special(side.top)


@always_inline
def hilo_panel_bytes(k: Int) -> Int:
    """Bytes from one 32-column panel to the next in a B split over the whole
    of K by `hilo_split_b`. The kernel reads K in chunks, one chunk of each
    panel of a group at a time. From 512 rows a pad puts neighbouring panels
    an odd multiple of 8 KB apart within the 128 KB that the L2 sets span, so
    that those chunks do not share sets (as `amx_prepacked_tile_elems`)."""
    var bytes = ceildiv(k, 32) * _STEP + _SKEW
    if k >= 512:
        bytes += (8192 + 16384 - (bytes - _SKEW) % 16384) % 16384
    return bytes


def hilo_split_b(b: Matrix[_F16], dst: Pointer[UInt8, MutUntrackedOrigin]) -> Bool:
    """Splits all of B for the `pre` of `f16_hilo_gemm`, one panel of
    `hilo_panel_bytes` after the other, 32-deep K step by K step. False when
    B holds an inf or a NaN, which the kernel cannot take."""
    var bv = b.noalias_view()
    var tiles = ceildiv(b.cols, 32)
    var panel = hilo_panel_bytes(b.rows)
    var w = max(1, min(num_physical_cores(), tiles))
    var ws = Scratch(64 * w)
    var bad = ws.ptr

    def work(x: Int) {imm bv, imm tiles, imm panel, imm w, imm bad, imm dst}:
        var top = _Top(0)
        var t1 = ((x + 1) * tiles) // w
        for t in range((x * tiles) // w, t1, 8):
            top = _split_b(
                bv, 32 * t, min(32 * min(8, t1 - t), bv.cols - 32 * t), 0, bv.rows,
                panel, dst + t * panel, top,
            )
        (bad + 64 * x)[0] = 1 if _special(top) else 0

    fork_join(work, w)
    var ok = True
    for x in range(w):
        if (bad + 64 * x)[0] != 0:
            ok = False
    ws.release()
    return ok


def hilo_gemm_grid(
    mut c: Matrix[_F16], a: Matrix[_F16], b: Matrix[_F16],
    gm: Int, gn: Int, steps_req: Int, sa_req: Int, group_req: Int,
    cu: Int = 4, au: Int = 2, pre: Int = 0,
) -> Bool:
    """`f16_hilo_gemm` on a given grid of gm x gn workers, each packing B in
    chunks of `steps_req` 32-deep K steps by `group_req` 32-column panels and
    sweeping A in blocks of `sa_req` steps. `cu` and `au` are the C rows and
    the split pieces of A done after each group of tile products. `pre` is
    the address of B split by `hilo_split_b` (`b` is then read only for its
    shape), 0 to split it here."""
    comptime if not CompilationTarget.has_intel_amx():
        # The tile intrinsics cannot be selected without the feature.
        return False
    var m = a.rows
    var n = b.cols
    var mb = ceildiv(m, 32)
    var nb = ceildiv(n, 32)
    var steps_b = min(steps_req, ceildiv(a.cols, 32))
    var steps_a = min(sa_req, steps_b)
    var group = min(group_req, ceildiv(nb, gn))
    var blocks = ceildiv(mb, gm)
    var per = 2 * (steps_a * _STEP + _SKEW) + (group * (steps_b * _STEP + _SKEW) if pre == 0 else 0) + (
        max(2, group) * 4096 if a.cols <= 32 * steps_b else blocks * group * 4096
    )
    # Page-aligned, and one page of gap between the workers.
    per = (per + 8191) & ~4095
    # After the workers' buffers: a flag line per worker, then per B group and
    # chunk a line per worker that counts its row blocks handed out.
    var rounds = ceildiv(ceildiv(nb, gn), group) * ceildiv(a.cols, 32 * steps_b)
    var ws = Scratch(per * gm * gn + 64 * gm * gn * (1 + rounds) + 4096, huge=True)
    var base = Pointer[UInt8, MutUntrackedOrigin](unsafe_from_address=(Int(ws.ptr) + 4095) & ~4095)
    var bad = base + per * gm * gn
    var ctrs = (bad + 64 * gm * gn).unsafe_bitcast[Int64]()
    for r in range(rounds):
        for w in range(gm * gn):
            (ctrs + 8 * (r * gm * gn + w))[0] = Int64(((w // gn) * mb) // gm)
    var cv = c.noalias_view()
    var av = a.noalias_view()
    var bv = b.noalias_view()

    def work(w: Int) {imm cv, imm av, imm bv, imm gm, imm gn, imm steps_b, imm steps_a, imm group, imm base, imm per, imm bad, imm cu, imm au, imm ctrs, imm pre}:
        var ok = _worker(
            cv, av, bv,
            w // gn, gm, w % gn, gn, steps_b, steps_a, group, base + w * per,
            cu, au, ctrs, pre,
        )
        (bad + 64 * w)[0] = 0 if ok else 1

    fork_join(work, gm * gn)
    amx_threads_done(gm * gn)
    var ok = True
    for w in range(gm * gn):
        if (bad + 64 * w)[0] != 0:
            ok = False
    ws.release()
    return ok


def _grid(m: Int, n: Int, k: Int, workers: Int) -> Tuple[Int, Int]:
    """The rows x columns grid of up to `workers` workers with the lowest
    estimated time of its largest worker, in ns on an Emerald Rapids core:
    a tile product 7.6 (12 per 32x32 block and K step), a split tile 60
    (all of the worker's B, its first A block, and the later A blocks at half
    that, since they overlap the sweep), a stored block 70, and a C line
    shared by two column ranges 40 per row."""
    var mb = ceildiv(m, 32)
    var nb = ceildiv(n, 32)
    var kb = ceildiv(k, 32)
    var best = Float64(1e30)
    var gm = 1
    var gn = 1
    var ragged = n % 32 != 0
    for x in range(1, workers + 1):
        for y in range(1, workers // x + 1):
            # Three workers of four read slower than one (140x310x55,
            # 149x133x126, 279x419x55).
            if x > mb or y > nb or (x * y == 3 and workers == 4):
                continue
            var r = ceildiv(mb, x)
            var q = ceildiv(nb, y)
            var a_reads = (r - 1) * ceildiv(q, 16)
            var t = Float64(kb) * (
                91.0 * Float64(r * q) + 120.0 * Float64(q)
                + 160.0 * Float64(ceildiv(q, 16)) + 90.0 * Float64(a_reads)
            ) + 70.0 * Float64(r * q)
            if ragged and y > 1:
                t += 40.0 * Float64(32 * r)
            if x * y > 1:
                t += 1500.0
            if t < best * 0.999:
                best = t
                gm = x
                gn = y
    return (gm, gn)


def f16_hilo_gemm_ok(m: Int, n: Int, k: Int) -> Bool:
    """The shapes `f16_hilo_gemm` takes (the dispatch also needs a warm pool
    under 2^27). Emerald Rapids, 4 cores, one process per call shape, samples
    from phases where all four cores ran at full speed; against the f16
    routes before it, 26 benchmark shapes read 1.80x (median) and 60 random
    shapes 1.52x (with fixed row ranges), none slower: 118x544x1076 2.2x, 155x1633x300 2.1x, 1867x57x1800 1.7x,
    163x429x350 1.6x, 493x757x721 1.6x, 1310x1873x217 1.4x, 362x173x53 1.2x.
    Right after an f32 300^3 call 1.0-1.8x, cold level; an f32 128^3 call
    right after a small one of these reads 0.80-0.9x (the FMA code follows
    tile code).

    From 42 to 59 rows, two row blocks, it needs N from 256, K from 128 and
    2^22 (random shapes against the old routes, separate processes: 1.5x
    warm, 1.3x right after an f32 300^3 call; 57x443x1437 1.58x, 48x500x500
    1.46x, 51x1540x1227 1.5x, 44x335x456 level). From 700 columns a K from 48
    will do (12 random shapes 0.95-1.4x, geometric mean 1.13x: 53x1118x90 1.4x,
    47x927x111 1.26x, 47x2732x117 level).
    On one core it takes smaller shapes (`_one_core_ok`), from 200 rows
    emptier tiles, narrower N and shorter K (`_tall_ok`), and where N is a
    multiple of 32 smaller products (`_aligned_ok`). 24 rows are enough for a
    wide N (`_few_wide_ok`). Any N from 256 with
    K from 128 needs only half tiles 3/4 full (65x390x952 and 71x337x481
    1.4x, 65x259x4732 level). On four cores `_part_tiles_ok` adds emptier tiles
    from 2^22.

    Out of the general rule: under 3 * 2^20, under 2^14 elements of C
    unless `_small_c_ok` or `_part_tiles_ok` takes them, under 42 rows or 48 columns
    (102x37x1336 0.75x) or K."""
    if physical_cores() == 1 and _one_core_ok(m, n, k):
        return True
    if _tall_ok(m, n, k) or _narrow_ok(m, n, k) or _aligned_ok(m, n, k) or _few_wide_ok(m, n, k):
        return True
    if _small_c_ok(m, n, k) or _part_tiles_ok(m, n, k):
        return True
    if n < 48 or k < 48 or m * n < (1 << 14) or m * n * k < (3 << 20):
        return False
    if m < 60:
        return (
            m >= 42 and n >= 256 and m * n * k >= (1 << 22)
            and (k >= 128 or n >= 700) and _half_tile_fill(m, n, k) >= 75
        )
    if n >= 256 and k >= 128 and _half_tile_fill(m, n, k) >= 75:
        return True
    # Partial tiles cost as much as whole ones.
    var padded = 32 * ceildiv(m, 32) * 32 * ceildiv(n, 32) * 32 * ceildiv(k, 32)
    return 100 * m * n * k >= 68 * padded


def _part_tiles_ok(m: Int, n: Int, k: Int) -> Bool:
    """From 2^22 multiply-adds on four cores the last tiles may be partly empty:
    the AVX-512 routes that got these shapes are further behind than that costs.
    Emerald Rapids, 590 random shapes the other rules refuse, in turns with those
    routes in one process: 1.39x on the 217 that pass (51x342x308 2.1x, 168x3196x68
    2.0x, 136x2672x39 1.9x). Separate processes, new shapes: 1.37x in loops (44) and
    right after an f32 product (18), level with calls 4 ms apart (14).

    Out: K under 19 (217x1404x12 0.66x), under 33 with few rows and less work
    (126x1291x27 0.81x), and under 60 rows a deep K or few columns, where a split of
    K leads (30x75x2009 0.44x). Also the short second K step of a K of 33 to 47 with
    more than 32 rows under 3 * 2^21 multiply-adds (131x1081x34 0.77x, 48x2750x33
    0.78x), unless N is a multiple of 32 (128x1024x36 2.0x), and a wide C with K
    under 23 (400x1024x19 0.73x, 200x2300x19 0.84x)."""
    var work = m * n * k
    if physical_cores() != 4 or work < (1 << 22) or m < 24 or k < 19:
        return False
    var fill = _half_tile_fill(m, n, k)
    if k < 23 and n >= 1000 and (work < (3 << 22) or (n % 1024 == 0 and m < 1000)):
        return False
    if k < 33:
        return n >= 48 and fill >= 50 and work >= ((11 << 19) if m >= 300 else (1 << 23))
    if m > 32 and k < 48 and n % 32 != 0 and work < (3 << 21):
        return False
    if m < 60:
        return n >= 256 and k <= 500 and fill >= 50
    return n >= (33 if m >= 1000 else 48) and k <= 800 and fill >= 42


def _tall_ok(m: Int, n: Int, k: Int) -> Bool:
    """Shapes of 200 rows and more: enough row blocks to divide over the
    cores, so the tiles may be emptier, N narrower and K shorter. Emerald
    Rapids, 4 cores, against the FMA routes in one process: 44 random shapes
    from 2^21 1.0-1.7x, median 1.2x (496x60x95 1.38x, 1290x86x48 1.3x,
    294x294x48 1.2x, 652x76x61 1.55x, 377x87x72 1.15x; K 28 to 47: 502x256x32
    1.3x, 236x1507x47 1.2x, 331x273x31 1.1x), and on one core 36 shapes
    0.96-1.8x. Spaced calls level; an f32 128^3 call right after one of these
    0.93-1.05x. From 600 rows and 2^21 a K just past one step of 32, or from
    21, gains as well: 31 random shapes in loops 0.9-1.7x, geometric mean 1.26x
    (1295x93x41 1.7x, 606x448x35 1.4x, 1474x440x24 1.4x, 1181x241x22 1.14x,
    839x64x42 0.91x), and under 600 rows a K from 38 (278x356x41 1.3x,
    257x905x39 1.2x).
    Out: 99x196x394 0.82x and 132x141x203 0.83x (too few rows), under 40
    columns below 2^23 (`_narrow_ok` takes most of those), a K of 27 and less
    with fewer rows (319x1024x22 0.75x, 266x606x26 0.91x), and there also
    half-empty tiles (246x1073x33 0.89x, 227x476x35 0.69x). `_part_tiles_ok`
    takes some of these back, timed against later routes."""
    var work = m * n * k
    var fill = _half_tile_fill(m, n, k)
    if m >= 600 and n >= 40 and work >= (1 << 21) and (
        (k >= 33 and fill >= 47) or (k >= 21 and fill >= 58)
    ):
        return True
    if m < 200 or fill < 57:
        return False
    if n >= 40 and k >= 48 and fill >= 65 and work >= (2 << 20):
        return True
    if n >= 96 and k >= 28 and fill >= 60 and work >= (5 << 19):
        return True
    if n >= 40 and k >= 38 and fill >= 57 and work >= (3 << 20):
        return True
    if m < 230:
        return False
    if n >= 48 and k >= 64 and m * n >= (1 << 14) and work >= (3 << 20):
        return True
    return m >= 600 and work >= (1 << 23) and (
        (n >= 19 and k >= 128) or (n >= 64 and k >= 28)
    )


def _small_c_ok(m: Int, n: Int, k: Int) -> Bool:
    """49 rows and more over 80 and more columns with under 2^14 elements of C
    and a deep K. Emerald Rapids, 4 cores, separate processes against the FMA
    routes: 26 random shapes in loops 1.0-1.6x, geometric mean 1.25x
    (51x122x1082 1.6x, 99x165x394 1.5x, 73x129x629 1.4x, 60x192x976 level),
    right after an f32 300^3 call the same, 4 ms apart level. Out: up to 48
    rows (47x86x997 0.66x), and smaller products (54x248x183 0.89x,
    50x51x491 0.79x). More cores are unmeasured."""
    return (
        physical_cores() <= 4 and m >= 49 and n >= 80 and m * n < (1 << 14) and k >= 250 and m * n * k >= (3 << 20)
        and _half_tile_fill(m, n, k) >= 60
    )


def _narrow_ok(m: Int, n: Int, k: Int) -> Bool:
    """17 to 47 columns on 192 rows and more, for all cores. Emerald Rapids, 4
    cores, against the FMA routes in one process, random shapes in loops:
    1.0-1.9x, geometric mean 1.2x (2528x36x56 1.93x, 1786x24x191 1.77x,
    768x28x62 1.62x, 1103x17x406 1.54x, 196x37x214 0.99x; in separate
    processes 276x31x827 1.11x, 1349x24x80 1.04x). Out: under 17
    columns (1097x15x97 0.85x, 592x12x591 1.04x), fewer rows (144x30x432
    0.86x), 17 to 21 columns under 2^22 (240x17x390 0.89x) and smaller
    products (1983x20x29 0.82x, 974x38x30 0.96x)."""
    var work = m * n * k
    if m < 192 or n < 17 or n >= 48 or k < 24 or work < (3 << 19):
        return False
    # More cores than blocks would leave some without work.
    if ceildiv(m, 32) * ceildiv(n, 32) < physical_cores():
        return False
    var fill = _half_tile_fill(m, n, k)
    if n < 22:
        return work >= (1 << 22) and fill >= 50
    return fill >= (50 if work >= (1 << 21) else 63)


def _few_wide_ok(m: Int, n: Int, k: Int) -> Bool:
    """24 to 59 rows, one or two row blocks, with an N wide enough to divide
    over the cores. Emerald Rapids, 4 cores, against the FMA routes in one
    process: 27x2497x856 1.5x, 40x975x994 1.4x, 28x1419x412 1.3x, 26x399x1223
    1.1x, 47x312x537 level. Out: narrower N (26x89x1735 0.58x, 36x91x1214
    0.7x) and less work with one block (23x1317x162 0.96x)."""
    return (
        24 <= m < 60 and n >= 256 and k >= 100 and m * n * k >= (7 << 20)
        and _half_tile_fill(m, n, k) >= 63
    )


def _half_tile_fill(m: Int, n: Int, k: Int) -> Int:
    """The share, in percent, of real elements in the tiles of a shape: a
    16-row or 16-column edge runs half a kernel."""
    return (100 * m * n * k) // (
        16 * ceildiv(m, 16) * 16 * ceildiv(n, 16) * 32 * ceildiv(k, 32)
    )


def _one_core_ok(m: Int, n: Int, k: Int) -> Bool:
    """Further shapes for one core, where no grid has to divide: from 2^19,
    with tiles that may be little more than half full. Emerald Rapids, one-core
    build, in one process with the FMA routes: 130 random shapes from 2^19 to
    40M 1.0-2.0x, median 1.3x (139x179x103 1.95x, 57x226x84 1.8x, 524x87x46
    1.6x, 60x96x92 1.4x, 438x56x47 1.5x, 84x290x70 1.5x, 38x78x1015 1.4x).
    Level or behind: under 2048 elements of C at a short K
    (`_one_core_small_c_ok`). From 60 rows `_one_core_half_ok` takes narrower
    N and emptier tiles."""
    var work = m * n * k
    # Smaller ones ask first whether the tile unit is awake
    # (`f16_hilo_loop_ok`): 758x38x41 0.77x when calls are 4 ms apart.
    if work >= (1 << 21) and _one_core_half_ok(m, n, k):
        return True
    if work >= (1 << 21) and (_one_core_few_ok(m, n, k) or _one_core_small_c_ok(m, n, k)):
        return True
    return (
        m >= 28 and n >= 24 and k >= 28 and m * n >= 2048 and work >= (1 << 19)
        and (n >= 40 or work >= (1 << 20)) and _half_tile_fill(m, n, k) >= 57
    )


def _one_core_half_ok(m: Int, n: Int, k: Int) -> Bool:
    """60 rows and more on one core with tiles from half full, so a narrower N
    and a shorter K. Emerald Rapids, one-core build, in one process with the
    FMA routes: 60 random shapes from 2^18 in loops 1.0-1.8x, median 1.3x
    (1236x113x27 1.83x, 1917x35x50 1.73x, 345x23x54 1.57x, 142x255x25 1.36x,
    68x36x197 level; in separate processes 267x28x76 1.12x, 295x31x81 1.17x).
    Out: under 17 columns (1020x10x75 0.88x), a K up to 18
    (402x306x15 0.75x) and emptier tiles (`_one_core_second_step_ok`)."""
    if m < 60 or n < 17 or m * n * k < (1 << 18):
        return False
    var fill = _half_tile_fill(m, n, k)
    return (k >= 21 and fill >= 50) or (k >= 19 and n >= 100 and fill >= 57)


def _one_core_second_step_ok(m: Int, n: Int, k: Int) -> Bool:
    """60 rows and more on one core at a K just past a step of 32: the second
    step may be nearly empty, since the FMA routes are further behind there
    than at K = 32. Only while the tile unit is awake. Emerald Rapids, one-core
    build, in one process with the FMA routes: 22 shapes in loops 1.1-1.8x,
    median 1.5x (736x120x34 1.8x, 726x200x33 1.7x, 1947x100x33 and 1370x52x33
    1.6x, 82x33x49 1.1x), but with calls 40 ms apart 0.83-0.96x (1370x52x33
    0.83x)."""
    if m < 60 or n < 17 or k < 33 or m * n * k < (1 << 18):
        return False
    # Fuller ones are in `_one_core_half_ok`, and asking about a product twice
    # makes the tile unit look awake.
    var fill = _half_tile_fill(m, n, k)
    return fill >= 40 and fill < 50


def _one_core_small_c_ok(m: Int, n: Int, k: Int) -> Bool:
    """Under 2048 elements of C with a deep K on one core, in one process with
    the FMA routes: 35 random shapes 1.0-1.6x, median 1.28x (31x57x1044 1.61x,
    56x26x1977 1.59x, 32x45x1492 1.45x, 46x40x700 1.18x). Out: a K under 560
    (76x18x483 0.94x, 40x40x340 and 33x61x300 0.89x)."""
    return m >= 28 and n >= 18 and k >= 560 and m * n < 2048


def _one_core_few_ok(m: Int, n: Int, k: Int) -> Bool:
    """15 to 27 rows on one core, in one process with the FMA routes: 90 random
    shapes 0.98-1.5x, median 1.18x (27x99x123 1.50x, 24x199x590 1.48x,
    19x155x2015 1.35x, 16x283x204 1.15x). Out: fewer rows (12x291x1198 0.98x,
    10x481x1548 0.74x), narrow N (18x31x671 0.88x), a short K (23x719x34 0.79x)
    and a split B past about the L2 (18x695x626 0.83x, 22x1586x264 0.90x)."""
    return m >= 15 and m < 28 and n >= 48 and k >= 80 and n * k <= (5 << 16)


def f16_hilo_small_ok(m: Int, n: Int, k: Int) -> Bool:
    """Products of 2^17 to 2^19 for one core, where the caller also asks
    whether the tile unit is awake (`amx_awake`). On several cores the FMA
    routes thread these and lead (0.4-0.7x). Emerald Rapids, one-core build,
    separate processes: loops 1.33x (15 random shapes, 1.05-1.77x), right
    after an f32 128^3 call 1.4x, calls 3 ms apart level."""
    var work = m * n * k
    if work < (1 << 17) or work >= (1 << 19) or physical_cores() != 1:
        return False
    return _one_core_half_ok(m, n, k) or (
        m >= 28 and n >= 40 and k >= 28 and m * n >= 2048
        and _half_tile_fill(m, n, k) >= 57
    )


def f16_hilo_loop_ok(m: Int, n: Int, k: Int) -> Bool:
    """Products for one core that gain only in loops, while the tile unit is
    awake: those of `_one_core_second_step_ok`, and under 2^21 more: 1.32x (60
    random shapes, one-core build, separate processes), but 0.76-1.07x 4 ms
    apart (19x77x591 0.76x, 84x24x693 0.88x).
    None of them are in `f16_hilo_small_ok`. The half-full tiles of
    `_one_core_half_ok` from 2^19 too."""
    var work = m * n * k
    if work < (1 << 18) or physical_cores() != 1:
        return False
    if _one_core_second_step_ok(m, n, k):
        return True
    if work >= (1 << 21):
        return False
    if _one_core_few_ok(m, n, k):
        # 17x78x275 0.95x.
        return m >= 19 or work >= (1 << 19)
    return work >= (1 << 19) and (_one_core_small_c_ok(m, n, k) or _one_core_half_ok(m, n, k))


def _aligned_ok(m: Int, n: Int, k: Int) -> Bool:
    """Shapes whose N is a multiple of 32, so that a grid can split the
    columns without sharing lines of C, below the general rule's size, with
    fewer rows or a K down to 32. Emerald
    Rapids, 4 cores, against the FMA routes in one process: 128^3 1.45x,
    128x192x96 1.5x, 96x192x128 1.35x, 136x416x32 1.1x, 48x8192x32,
    56x1024x60, 128x512x32 and 200x512x40 1.3-1.4x. Out: under 128 columns
    (113x96x152 0.92x, 204x64x148 0.96x), 77x192x78 0.86x, 171x192x71
    0.93x, 256x128x40 0.9x once."""
    return (
        n % 32 == 0 and n >= 128 and m >= 48 and k >= 32
        and m * n * k >= (3 << 19) and _half_tile_fill(m, n, k) >= 75
    )


def _whole_k_ok(m: Int, n: Int, kb: Int, gm: Int, gn: Int) -> Bool:
    """Whether to pack B for the whole of K (`kb` steps) at once and sweep A
    in blocks of at most 10 steps, for each worker of a gm x gn grid. With K
    in chunks, the accumulators of all rows go out to memory and back once
    per chunk. With all of K, each block of rows is finished before the next,
    and a worker can take over rows from another. The split A block (40 KB)
    then stays in the L1 between panels.

    B must fit the L2 beside it: up to 3/8 of it, or with at least 32
    blocks of rows to share the pack, half of it on one core and 5/8 on more.
    Emerald Rapids, in one process with the chunks, random shapes of 330 to 5800 rows: one core 0.95-1.3x, median
    1.05x (80 shapes; 4098x42x3123 1.30x, 3683x40x4022 1.29x, 3697x62x2543
    1.21x); 4 cores 1.0-2.3x (36 shapes, on a host that slowed single cores,
    which makes taking over rows count for more). Out: 654x67x4494 (1.7 MB)
    0.77x, 1742x314x1022 (1.25 MB) 0.91-0.96x on one core, 611x298x1009 (1.25
    MB, 20 blocks) 0.91x on 4, and under 12 blocks
    204x137x2616 0.93x, 102x44x1710 0.78x on 4 cores."""
    var l2 = l2_cache_size()
    var l2_eff = l2 if l2 > 0 else 2 * 1024 * 1024
    var blocks = ceildiv(m, 32)
    var panels = ceildiv(ceildiv(n, 32), gn)
    var eighths = 3 if blocks < 32 else (5 if gm > 1 else 4)
    return (
        kb > 24 and blocks >= 12 and blocks >= 4 * gm and panels <= 16
        and 8 * panels * kb * _STEP <= eighths * l2_eff
    )


def f16_hilo_wide_ok(m: Int, n: Int, k: Int) -> Bool:
    """The shapes with 13 to 48 rows over a wide B with a deep K that run in
    chunks of B 128 rows deep and 1024 columns wide on one core.

    The kernel for few rows (hilofew.mojo) reads B in strips of 32 to 64 columns,
    and in a B of this width every row of a strip is on another page, which the
    hardware prefetcher does not follow. Wide chunks read long stretches of each
    row. Emerald Rapids, one core, random shapes in one process with that kernel:
    1.0-2.1x (17x7058x4087 2.1x, 26x1412x4781 1.6x, 24x443x3479 1.4x). Out: 12
    rows (AVX-512 is level, 12x410x1950 0.80x), up to 16 rows with a smaller or
    narrow B (14x500x2000 0.78x, 14x430x2300 0.86x, 15x430x3600 0.88x), a
    shorter K (12x4554x1501 0.92x, 21x2112x701 0.86x), N under 400 (28x345x3661
    1.0x), and N a multiple of 32, where every piece of a row of B that the strips
    load is one cache line (13x3424x2500 0.74x, 33x1888x3500 0.79x)."""
    if m < 13 or m > 48 or n < 400 or k < 1900 or n % 32 == 0:
        return False
    return m > 16 or (n >= 560 and n * k >= 1500000)


def f16_hilo_gemm(
    mut c: Matrix[_F16], a: Matrix[_F16], b: Matrix[_F16], workers: Int = 0, pre: Int = 0,
) -> Bool:
    """C = A * B (see the module docstring). False, with C undefined, when A
    or B holds an inf or a NaN. `pre` as in `hilo_gemm_grid`."""
    var g = _grid(a.rows, b.cols, a.cols, workers if workers > 0 else num_physical_cores())
    var kb = ceildiv(a.cols, 32)
    # K chunks of about 16 steps: the split A block (64 KB) and 16 panels of
    # B (1 MB) stay in the L2.
    var steps = ceildiv(kb, max(1, (kb + 8) // 16))
    if _whole_k_ok(a.rows, b.cols, kb, g[0], g[1]):
        return hilo_gemm_grid(
            c, a, b, g[0], g[1], kb, ceildiv(kb, ceildiv(kb, 10)), 16, pre=pre
        )
    # On one core with a narrow B and a K too deep for that: K chunks that fill
    # 7/16 of the L2 with B, so that the accumulators move fewer times. Random
    # shapes of 800 to 3800 rows, in one process with the short chunks: median
    # 1.12x (1472x55x4837 1.20x, 1217x95x4023 1.22x, 2782x81x5118 1.19x). Out:
    # 3 or more panels with under 24 blocks of rows (564x93x3687 0.95x,
    # 366x159x4153 0.94x), 6 panels (1.0x), and 4 cores (0.75-1.0x), where the
    # longer chunks hold up the slowest worker.
    var panels = ceildiv(b.cols, 32)
    var blocks = ceildiv(a.rows, 32)
    if g[0] * g[1] == 1 and panels <= 5 and blocks >= (12 if panels <= 2 else 24) and kb > 24:
        var l2 = l2_cache_size()
        var room = 7 * (l2 if l2 > 0 else 2 * 1024 * 1024) // (16 * _STEP)
        var deep = ceildiv(kb, ceildiv(panels * kb, max(1, room)))
        if deep > steps:
            return hilo_gemm_grid(
                c, a, b, 1, 1, deep, ceildiv(deep, ceildiv(deep, 10)), 16, pre=pre
            )
    # 16 steps by 16 panels of split B are 1 MB, and with the accumulators and C
    # they crowd the L2. Half of that at a time reads level or better until the
    # accumulators of many rows, which go out and back once per chunk, cost more.
    # Random shapes, in one process with 16 steps: one core 1.18x (geometric mean
    # of 29 with 49 to 640 rows; 66x563x2532 1.37x, 167x800x704 1.48x, 657x196x640
    # 0.97x), 4 cores 1.05x (36 shapes; 57x2362x450 1.21x). Over a packed B 1.06x
    # and 1.04x. Out: a K that
    # one chunk held (1909x1066x416 0.91x) and more rows (1221x96x3860 0.74x on
    # one core, 2312x880x608 0.93x on 4).
    # Up to 128 columns B is far smaller than that, and with many rows the shorter
    # chunks only cost (2048x65x4096 0.89x, 1344x128x4096 0.90x). With few they still
    # pay (64x64x512 on 4 cores 1.3x and 1.5x, two machines).
    # Up to 23 steps were one chunk, over which a worker can take rows from another,
    # so there only with few rows each (695x1054x588 0.89-0.95x, 1525x749x472 0.95x).
    var each = ceildiv(blocks, g[0])
    if (b.cols > 128 or a.rows < 1000) and kb >= 14 and each <= (20 if g[0] * g[1] == 1 else 16) and (kb >= 24 or g[0] == 1 or each <= 3):
        steps = ceildiv(kb, (kb + 4) // 8)
    # At up to 4 steps, 32 panels of a B split beforehand take 512 KB at most,
    # and every group splits A anew (180x1300x64 and 180x1300x96 1.05x,
    # 600x2500x50 1.08x, 250x1000x32 0.94x).
    return hilo_gemm_grid(
        c, a, b, g[0], g[1], steps, steps, 32 if pre != 0 and steps <= 4 else 16, pre=pre
    )
