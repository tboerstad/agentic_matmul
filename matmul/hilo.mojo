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
    _HAS_AVX512_BF16,
    _amx_configure,
    _amx_release,
    _tile_dpbf16ps,
    _tile_load,
    _tile_load_nt,
    _tile_store,
    _tile_zero,
    amx_threads_done,
)
from matmul.cpu_cache import physical_cores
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
comptime _U16 = SIMD[DType.uint32, 16]
# One K step of a 32-row (32-column) operand block: hi and lo parts of its
# two 1 KB tiles.
comptime _STEP = 4096
# Bytes added per 32-column panel of the packed B, so that the panels' rows
# do not all fall in one L1 set (a panel is a multiple of 4 KB otherwise).
comptime _SKEW = 256


@always_inline
def _load16[
    org: ImmOrigin
](p: Pointer[Float16, org], count: Int) -> _V16:
    """The first `count` of 16 values at `p`, zeros in the other lanes."""
    if count >= 16:
        return p.unsafe_load[width=16]()
    if count <= 0:
        return _V16(0)
    var lane = SIMD[DType.int32, 16]()
    comptime for e in range(16):
        lane[e] = Int32(e)
    return masked_load[16](p, lane.lt(SIMD[DType.int32, 16](Int32(count))), _V16(0))


@always_inline
def _exp_max(top: SIMD[DType.uint16, 16], v: _V16) -> SIMD[DType.uint16, 16]:
    return max(top, bitcast[DType.uint16, 16](v) & 0x7FFF)


@always_inline
def _special(top: SIMD[DType.uint16, 16]) -> Bool:
    """Whether a magnitude seen by `_exp_max` is an inf or a NaN."""
    return top.reduce_max() >= 0x7C00


@always_inline
def _round_hi(x: SIMD[DType.float32, 16]) -> _U16:
    """The f32 bits of `x` rounded to 8 significant bits (half away from
    zero): a bf16 value. Truncating instead saved nothing measurable and
    left lo up to twice as large, always with the sign of x."""
    return (bitcast[DType.uint32, 16](x) + 0x8000) & 0xFFFF0000


@always_inline
def _split_pair[
    b_org: ImmOrigin, d_org: MutOrigin
](
    r0: Pointer[Float16, b_org], r1: Pointer[Float16, b_org],
    c0: Int, c1: Int, d: Pointer[UInt8, d_org],
    mut top: SIMD[DType.uint16, 16],
):
    """One packed row of a B tile: 16 columns of two B rows pair-interleaved,
    the hi parts at `d` and the lo parts 2 KB on."""
    var v0 = _load16(r0, c0)
    var v1 = _load16(r1, c1)
    top = _exp_max(_exp_max(top, v0), v1)
    var x0 = v0.cast[DType.float32]()
    var x1 = v1.cast[DType.float32]()
    var h0 = _round_hi(x0)
    var h1 = _round_hi(x1)
    var l0 = bitcast[DType.uint32, 16](x0 - bitcast[DType.float32, 16](h0))
    var l1 = bitcast[DType.uint32, 16](x1 - bitcast[DType.float32, 16](h1))
    d.unsafe_bitcast[UInt32]().unsafe_store(0, h1 | (h0 >> 16))
    (d + 2048).unsafe_bitcast[UInt32]().unsafe_store(0, l1 | (l0 >> 16))


@always_inline
def _split_row[
    a_org: ImmOrigin, d_org: MutOrigin
](
    p: Pointer[Float16, a_org], count: Int, d: Pointer[UInt8, d_org],
    mut top: SIMD[DType.uint16, 16],
):
    """One row of an A tile: 32 values of an A row (zeros past `count`), the
    hi parts at `d` and the lo parts 2 KB on."""
    var v0 = _load16(p, count)
    var v1 = _load16(p + min(16, max(count - 1, 0)), count - 16)
    top = _exp_max(_exp_max(top, v0), v1)
    var x0 = v0.cast[DType.float32]()
    var x1 = v1.cast[DType.float32]()
    var h0 = bitcast[DType.float32, 16](_round_hi(x0))
    var h1 = bitcast[DType.float32, 16](_round_hi(x1))
    d.unsafe_bitcast[BFloat16]().unsafe_store(0, _narrow2(h0, h1))
    (d + 2048).unsafe_bitcast[BFloat16]().unsafe_store(0, _narrow2(x0 - h0, x1 - h1))


@always_inline
def _narrow2(
    lo: SIMD[DType.float32, 16], hi: SIMD[DType.float32, 16]
) -> SIMD[DType.bfloat16, 32]:
    """32 f32 values that are exact in bf16, as bf16."""
    comptime if _HAS_AVX512_BF16:
        return llvm_intrinsic[
            "llvm.x86.avx512bf16.cvtne2ps2bf16.512", SIMD[DType.bfloat16, 32]
        ](hi, lo)
    else:
        return lo.join(hi).cast[DType.bfloat16]()


struct _Side[c_org: MutOrigin, a_org: ImmOrigin, b_org: ImmOrigin](Movable):
    """Vector work done between the tile products of a sweep: a tile product
    is one uop per 16 cycles, so the vector ports are nearly free meanwhile.
    In this order: the rows of the accumulator block stored last are rounded
    into C, rows of the next A block are split, rows of the next B group are
    split."""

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
    # B: packed rows b_p .. b_ps, 16-column tiles b_t .. b_ts of each.
    var b: Tile[_F16, Self.b_org]
    var b_j: Int
    var b_cols: Int
    var b_k: Int
    var b_kreal: Int
    var b_panel: Int
    var b_dst: Pointer[UInt8, MutUntrackedOrigin]
    var b_p: Int
    var b_ps: Int
    var b_t: Int
    var b_ts: Int
    var top: SIMD[DType.uint16, 16]

    def __init__(
        out self, c: Tile[_F16, Self.c_org], a: Tile[_F16, Self.a_org],
        b: Tile[_F16, Self.b_org], buf: Pointer[UInt8, MutUntrackedOrigin],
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
        self.b = b.copy()
        self.b_j = 0
        self.b_cols = 0
        self.b_k = 0
        self.b_kreal = 0
        self.b_panel = 0
        self.b_dst = buf
        self.b_p = 0
        self.b_ps = 0
        self.b_t = 0
        self.b_ts = 0
        self.top = SIMD[DType.uint16, 16](0)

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
    def set_b(mut self, j0: Int, cols: Int, k0: Int, kreal: Int, panel: Int, dst: Pointer[UInt8, MutUntrackedOrigin]):
        self.b_j = j0
        self.b_cols = cols
        self.b_k = k0
        self.b_kreal = kreal
        self.b_panel = panel
        self.b_dst = dst
        self.b_p = 0
        self.b_ps = 16 * ceildiv(kreal, 32)
        self.b_t = 0
        self.b_ts = 2 * ceildiv(cols, 32)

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
            var r = self.a_row
            var live = r < self.a_live
            var src = self.a.addr(self.a_i + (r if live else 0), self.a_k)
            var out = self.a_dst + (r // 16) * 1024 + (r % 16) * 64
            var e = min(self.a_steps, self.a_s + a_units)
            for s in range(self.a_s, e):
                _split_row(src + 32 * s, (self.a_kreal - 32 * s) if live else 0, out + s * _STEP, self.top)
            if e >= self.a_steps:
                self.a_s = 0
                self.a_row = r + 1
            else:
                self.a_s = e
            return
        if self.b_p < self.b_ps:
            var p = self.b_p
            var q = 2 * p
            var off = (p // 16) * _STEP + (p % 16) * 64
            var one = q < self.b_kreal
            var two = q + 1 < self.b_kreal
            var r0 = self.b.addr(self.b_k + (q if one else 0), self.b_j)
            var r1 = self.b.addr(self.b_k + (q + 1 if two else 0), self.b_j)
            if self.b_t == 0 and q + 17 < self.b_kreal:
                for o in range(0, self.b_cols, 32):
                    prefetch[PrefetchOptions().for_read().high_locality().to_data_cache()](r0 + 16 * self.b.stride + o)
                    prefetch[PrefetchOptions().for_read().high_locality().to_data_cache()](r1 + 16 * self.b.stride + o)
            var e = min(self.b_ts, self.b_t + a_units)
            for t in range(self.b_t, e):
                var left = self.b_cols - 16 * t
                var o = min(16 * t, self.b_cols - 1)
                _split_pair(
                    r0 + o, r1 + o, left if one else 0, left if two else 0,
                    self.b_dst + (t // 2) * self.b_panel + (t % 2) * 1024 + off, self.top,
                )
            if e >= self.b_ts:
                self.b_t = 0
                self.b_p = p + 1
            else:
                self.b_t = e

    @no_inline
    def finish_a(mut self):
        while self.c_at < self.c_end or self.a_row < self.a_rows:
            self.run(32, 64)

    @no_inline
    def finish_b(mut self):
        self.finish_a()
        while self.b_p < self.b_ps:
            self.run(32, 1024)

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
    sc_org: MutOrigin, sa_org: ImmOrigin, sb_org: ImmOrigin,
](
    ab: Pointer[UInt8, a_org], bp: Pointer[UInt8, b_org], steps: Int,
    acc: Pointer[Float32, s_org], load: Bool,
    mut side: _Side[sc_org, sa_org, sb_org], cu: Int, au: Int,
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
    buf: Pointer[UInt8, MutUntrackedOrigin], cu: Int, au: Int, bside: Bool,
    ctrs: Pointer[Int64, MutUntrackedOrigin],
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
    var nbuf = 2 if bside else 1
    var bbuf = buf + 2 * ablk
    var sc = (bbuf + nbuf * group * panel).unsafe_bitcast[Float32]()
    var kc = 32 * steps_b
    var ka = 32 * steps_a
    # The accumulators of a whole group survive from one B chunk to the next.
    var keep = k > kc
    var side = _Side(c, a, b, buf)
    _amx_configure()
    var bw = 0
    side.set_b(j0, min(32 * group, j1 - j0), 0, min(kc, k), panel, bbuf)
    for jg in range(j0, j1, 32 * group):
        var cols = min(32 * group, j1 - jg)
        var tiles = ceildiv(cols, 32)
        for k0 in range(0, k, kc):
            var kreal = min(kc, k - k0)
            side.finish_b()
            var bp = bbuf + bw * group * panel
            var more = k0 + kreal < k or jg + cols < j1
            if more and bside:
                bw = 1 - bw
            var nb = bbuf + bw * group * panel
            var nk = k0 + kreal if k0 + kreal < k else 0
            var nj = jg if k0 + kreal < k else jg + cols
            if more and bside:
                side.set_b(nj, min(32 * group, j1 - nj), nk, min(kc, k - nk), panel, nb)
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
                        var pb = bp + t * panel + ((kk - k0) // 32) * _STEP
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
            if more and not bside:
                side.set_b(nj, min(32 * group, j1 - nj), nk, min(kc, k - nk), panel, nb)
    _amx_release()
    return not _special(side.top)


def hilo_gemm_grid(
    mut c: Matrix[_F16], a: Matrix[_F16], b: Matrix[_F16],
    gm: Int, gn: Int, steps_req: Int, sa_req: Int, group_req: Int,
    cu: Int = 4, au: Int = 2, bside: Bool = False,
) -> Bool:
    """`f16_hilo_gemm` on a given grid of gm x gn workers, each packing B in
    chunks of `steps_req` 32-deep K steps by `group_req` 32-column panels and
    sweeping A in blocks of `sa_req` steps. `cu` and `au` are the C rows and
    the split pieces done after each group of tile products; `bside` also
    splits the next B group there, which needs a second B buffer."""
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
    var per = 2 * (steps_a * _STEP + _SKEW) + (2 if bside else 1) * group * (steps_b * _STEP + _SKEW) + (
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

    def work(w: Int) {imm cv, imm av, imm bv, imm gm, imm gn, imm steps_b, imm steps_a, imm group, imm base, imm per, imm bad, imm cu, imm au, imm bside, imm ctrs}:
        var ok = _worker(
            cv, av, bv,
            w // gn, gm, w % gn, gn, steps_b, steps_a, group, base + w * per,
            cu, au, bside, ctrs,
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
    1.46x, 51x1540x1227 1.5x, 44x335x456 level).
    On one core it takes smaller shapes (`_one_core_ok`), and from 230 rows
    emptier tiles, narrower N and shorter K (`_tall_ok`). Any N from 256 with
    K from 128 needs only half tiles 3/4 full (65x390x952 and 71x337x481
    1.4x, 65x259x4732 level).

    Out of the general rule: under 3 * 2^20 (140x310x55 and 306x147x50
    level), under 2^14 elements of C (128x76x913 and 76x180x3471 level: three
    or four blocks do not divide over the cores), under 42 rows (40x333x417 0.89x) or 48 columns
    or K (502x249x41 0.70x)."""
    if physical_cores() == 1 and _one_core_ok(m, n, k):
        return True
    if _tall_ok(m, n, k):
        return True
    if n < 48 or k < 48 or m * n < (1 << 14) or m * n * k < (3 << 20):
        return False
    if m < 60:
        return (
            m >= 42 and n >= 256 and k >= 128 and m * n * k >= (1 << 22)
            and _half_tile_fill(m, n, k) >= 75
        )
    if n >= 256 and k >= 128 and _half_tile_fill(m, n, k) >= 75:
        return True
    # Partial tiles cost as much as whole ones.
    var padded = 32 * ceildiv(m, 32) * 32 * ceildiv(n, 32) * 32 * ceildiv(k, 32)
    return 100 * m * n * k >= 68 * padded


def _tall_ok(m: Int, n: Int, k: Int) -> Bool:
    """Shapes of 230 rows and more: enough row blocks to divide over the
    cores, so the tiles may be emptier, N narrower and K shorter. Emerald
    Rapids, against the FMA routes in one process, shapes the general rule
    leaves out: 4 cores, 44 random shapes 0.98-1.9x, median 1.2x
    (3106x65x8172 1.4x, 1775x69x336 1.9x, 2003x704x44 1.5x, 1000x33x3000
    1.3x); 1 core, 36 shapes 0.96-1.8x, median 1.3x. Cold level, right after
    an f32 300^3 call 1.2x; an f32 128^3 call right after one of these reads
    0.72-0.97x, a few microseconds, so K under 64 needs 2^23 (294x294x48
    gained 4%, less than its follower lost).
    Out: 99x196x394 0.82x and 132x141x203 0.83x (too few rows), 251x21x1100
    0.80x, 408x24x434 0.86x, 1322x36x28 0.78x, 608x85x21 0.71x."""
    var work = m * n * k
    if m < 230 or _half_tile_fill(m, n, k) < 57:
        return False
    if n >= 48 and k >= 64 and m * n >= (1 << 14) and work >= (3 << 20):
        return True
    return m >= 600 and work >= (1 << 23) and (
        (n >= 19 and k >= 128) or (n >= 64 and k >= 28)
    )


def _half_tile_fill(m: Int, n: Int, k: Int) -> Int:
    """The share, in percent, of real elements in the tiles of a shape: a
    16-row or 16-column edge runs half a kernel."""
    return (100 * m * n * k) // (
        16 * ceildiv(m, 16) * 16 * ceildiv(n, 16) * 32 * ceildiv(k, 32)
    )


def _one_core_ok(m: Int, n: Int, k: Int) -> Bool:
    """Further shapes for one core, where no grid has to divide: from 32 rows
    and 2^20, with tiles at least 3/4 full. Emerald Rapids, one-core build, in
    one process with the FMA routes: 110 random shapes 1.0-2.2x, median 1.4x
    (69x368x1133 2.2x, 128^3 1.86x, 56x126x176 1.35x, 377x87x72 1.37x); under
    4096 elements of C it lost (38x78x1015 0.92x, 32x43 to 42x103 0.7-0.96x),
    and so did emptier tiles (84x290x70 0.88x, 438x56x47 0.77x)."""
    return (
        m >= 32 and n >= 64 and k >= 48 and m * n >= 4096
        and m * n * k >= (1 << 20) and _half_tile_fill(m, n, k) >= 75
    )


def f16_hilo_gemm(
    mut c: Matrix[_F16], a: Matrix[_F16], b: Matrix[_F16], workers: Int = 0,
) -> Bool:
    """C = A * B (see the module docstring). False, with C undefined, when A
    or B holds an inf or a NaN."""
    var g = _grid(a.rows, b.cols, a.cols, workers if workers > 0 else num_physical_cores())
    var kb = ceildiv(a.cols, 32)
    # K chunks of about 16 steps: the split A block (64 KB) and 16 panels of
    # B (1 MB) stay in the L2.
    var steps = ceildiv(kb, max(1, (kb + 8) // 16))
    return hilo_gemm_grid(c, a, b, g[0], g[1], steps, steps, 16)
