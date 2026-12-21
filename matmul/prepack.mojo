"""A bf16 or f16 B packed once for the AMX tile kernel, for weights that many
calls reuse (a model's layers over prefill and decode steps).

`matmul_dispatch` packs B into the VNNI pair layout of the tile products on
every call. Each worker packs the columns it sweeps, from wherever B is: for
a large B (prefill's 2048 x 11008 bf16 is 45 MB) that is a read of B from
the L3 or memory at well under the L3 bandwidth, and on Emerald Rapids it
took half of the call. oneDNN and MKL skip that copy for weights packed in
advance; `pack_b` does the same here:

    var pb = pack_b(w)          # once per weight matrix
    matmul_prepacked(c, a, pb)  # C = A * W, any number of times

`matmul_prepacked` takes the tile kernel's own route for the shape, K
splits included (`amx_bf16_gemm`, and the few-row K split ahead of it as
`matmul_dispatch` takes it), so its C matches `matmul_dispatch`'s up to the
rounding of the route: `matmul_dispatch` may also pick an FMA route for
some shapes, and its few-row ring and tail-row routes have no prepacked
form.
Without AMX (or off x86) `pack_b` keeps a plain copy of B and
`matmul_prepacked` is `matmul_dispatch` on it.

f16 on AMX-BF16 without AMX-FP16 (Sapphire and Emerald Rapids) packs the
virtual B of the exact hi/lo split (`amx_f16_hilo_gemm`, three times a bf16
B's tiles) and also keeps a plain copy: `matmul_prepacked` runs the hi/lo
sweep over the packed B, bit-identical to `amx_f16_hilo_gemm`, on the
shapes where that beat `matmul_dispatch` (`_f16_hilo_pre_ok`), and
`matmul_dispatch` on the copy elsewhere. On an AMX-FP16 build an f16
`pack_b` keeps only the plain copy for now.

Layout: B is cut into 32-column j-tiles, each one VNNI tile over the whole
padded K (`kc_len` rows) at jt * tile_elems (`amx_prepacked_tile_elems`), as
`_pack_vnni_group` writes a single K block into a worker's slot; rows past K
and columns past N are zeros. Within a tile the 32-deep K step s of a panel
sits at s * 512, so any K block or K slice of the kernel's geometry is one
offset into it.
"""

from matmul.amx import (
    _amx_geometry,
    _amx_tile_dtype,
    _pack_vnni_group,
    _pack_vnni_group_hilo,
    amx_bf16_gemm,
    amx_bf16_gemm_geo,
    amx_bf16_ksplit_few,
    amx_few_rows_ks,
    amx_prepacked_tile_elems,
    amx_usable,
)
from matmul.dispatch import matmul_dispatch
from matmul.fork_join import fork_join, pool_warm_peek
from matmul.matrix import Matrix
from std.ffi import external_call
from std.math import ceildiv
from std.memory.alloc import unsafe_alloc
from std.sys import num_physical_cores

comptime _BF16 = DType.bfloat16
comptime _F16 = DType.float16


struct PackedB[dtype: DType = _BF16](Movable):
    """A bf16 or f16 B (K x N) packed for `matmul_prepacked` (see the module
    doc). An f16 B on a host with AMX-BF16 but no AMX-FP16 (Sapphire and
    Emerald Rapids) is packed as the virtual B of the exact hi/lo split
    (`amx_f16_hilo_gemm`: hi(B), hi(B) without inf/NaN and lo(B) stacked
    along K, three times the tiles of a bf16 B), and keeps a plain copy for
    the shapes `matmul_prepacked` leaves to `matmul_dispatch`."""

    var k: Int
    var n: Int
    var kc_len: Int
    var num_kblocks: Int
    var num_j_tiles: Int
    var tile_elems: Int
    var amx: Bool
    # f16 only: B is packed as the hi/lo virtual B.
    var hilo: Bool
    # The VNNI tiles, on transparent huge pages (2 MB aligned), or an empty
    # buffer without AMX. Huge pages as for the kernel's own pack slots: a
    # group of packed tiles that the M sweep keeps in the L2 then spreads
    # evenly over the L2 sets (2048^3 0.84x of the in-call pack on 4 KB
    # pages).
    var buf: Pointer[UInt8, MutUntrackedOrigin]
    var bytes: Int
    # A copy of B without AMX, or nothing.
    var plain: Matrix[Self.dtype]
    # Stands in for B in the kernel's signature: its shape is B's, its data
    # is never read.
    var stub: Matrix[Self.dtype]

    def __init__(out self, b: Matrix[Self.dtype]):
        comptime assert (
            Self.dtype == _BF16 or Self.dtype == _F16
        ), "pack_b takes a bf16 or f16 B"
        self.k = b.rows
        self.n = b.cols
        var kp = 32 * ceildiv(self.k, 32)
        self.hilo = False
        self.amx = False
        comptime if Self.dtype == _BF16:
            self.amx = amx_usable[_BF16]() and self.k > 0 and self.n > 0
        elif _amx_tile_dtype[_F16]() == _BF16:
            # f16 on bf16 tiles: the hi/lo virtual B, 3 x kp deep.
            self.hilo = amx_usable[_BF16]() and self.k > 0 and self.n > 0
            self.amx = self.hilo
            kp = 3 * kp
        self.kc_len = kp
        self.num_kblocks = 1
        self.num_j_tiles = ceildiv(self.n, 32)
        self.tile_elems = amx_prepacked_tile_elems(kp)
        # B's shape, for the kernel's route and geometry choices.
        self.stub = Matrix[Self.dtype](1, 32)
        self.stub.rows = self.k
        self.stub.cols = self.n
        if self.amx:
            var elems = self.num_kblocks * self.num_j_tiles * self.tile_elems
            self.bytes = (elems * 2 + (2 << 20) - 1) & ~((2 << 20) - 1)
            self.buf = unsafe_alloc[UInt8](self.bytes, alignment=2 << 20)
            _ = external_call["madvise", Int32](self.buf, self.bytes, Int32(14))
            self.plain = Matrix[Self.dtype](0, 0)
            self._pack(b)
        else:
            self.bytes = 64
            self.buf = unsafe_alloc[UInt8](64, alignment=64)
            self.plain = Matrix[Self.dtype](0, 0)
        if not self.amx or self.hilo:
            self.plain = Matrix[Self.dtype](self.k, self.n)
            for i in range(self.k):
                for j in range(self.n):
                    self.plain[i, j] = b[i, j]

    def __del__(deinit self):
        self.buf.unsafe_free()

    def _pack(mut self, b: Matrix[Self.dtype]):
        """Pack every K block of every j-tile, the j-tiles split over the
        cores."""
        var b_view = b.noalias_view()
        var base = self.buf.unsafe_bitcast[BFloat16]()
        var n = self.n
        var kp = self.kc_len
        var kc_len = self.kc_len
        var hilo = self.hilo
        var nkb = self.num_kblocks
        var njt = self.num_j_tiles
        var te = self.tile_elems
        var nw = max(1, min(num_physical_cores(), njt))

        def worker(w: Int) {imm b_view, imm base, imm n, imm kp, imm kc_len, imm nkb, imm njt, imm te, imm nw, imm hilo}:
            var jt0 = (w * njt) // nw
            var jt1 = ((w + 1) * njt) // nw
            for kb in range(nkb):
                var k0 = kb * kc_len
                var kc = min(kc_len, kp - k0)
                for jt in range(jt0, jt1, 8):
                    var dst = base + (kb * njt + jt) * te
                    comptime if Self.dtype == _F16:
                        if hilo:
                            _pack_vnni_group_hilo(
                                b_view, dst, jt * 32, n, k0, kc, te, min(8, jt1 - jt)
                            )
                            continue
                    _pack_vnni_group(
                        b_view, dst, jt * 32, n, k0, kc, te, min(8, jt1 - jt)
                    )

        fork_join(worker, nw)


def pack_b[dtype: DType](b: Matrix[dtype]) -> PackedB[dtype]:
    """Pack a bf16 or f16 B once for `matmul_prepacked`."""
    return PackedB[dtype](b)


def matmul_prepacked[
    dtype: DType
](mut c: Matrix[dtype], a: Matrix[dtype], pb: PackedB[dtype]) raises:
    """C = A * B for a B packed by `pack_b`: the AMX tile sweep, without the
    per-call pack of B. A is M x K and C is M x N, with K and N those of the
    packed B."""
    if a.cols != pb.k or c.cols != pb.n or c.rows != a.rows:
        raise Error("matmul_prepacked: shape mismatch")
    if not pb.amx:
        matmul_dispatch(c, a, pb.plain)
        return
    var m = a.rows
    if m == 0:
        return
    var k = pb.k
    var n = pb.n
    comptime if dtype == _F16:
        # The hi/lo sweep over the prepacked virtual B, as
        # `amx_f16_hilo_gemm` runs it with B packed in the call.
        if _f16_hilo_pre_ok(m, n, k):
            var g = _amx_geometry(pb.kc_len)
            amx_bf16_gemm_geo(c, a, pb.stub, g[0], g[1], g[2], 0, pre=Int(pb.buf))
        else:
            matmul_dispatch(c, a, pb.plain)
        return
    # The few-row K split, on the same terms as in `matmul_dispatch`.
    var ks_few = amx_few_rows_ks(m, n, k)
    if ks_few > 0 and (
        (m * n * k >= (1 << 23) and (m < 64 or k >= 6000)) or pool_warm_peek()
    ):
        amx_bf16_ksplit_few(c, a, pb.stub, ks_few, Int(pb.buf))
        return
    amx_bf16_gemm(c, a, pb.stub, Int(pb.buf))


def _f16_hilo_pre_ok(m: Int, n: Int, k: Int) -> Bool:
    """The f16 shapes `matmul_prepacked` runs on the hi/lo sweep over the
    prepacked B; the rest go to `matmul_dispatch` on the plain copy.
    Emerald Rapids, 4 cores, separate processes against `matmul_dispatch`
    on the plain B: 96x11008x2048 1.91x, 128x300x1000 2.34x, 256x2048x2048
    1.61x, 16x1024x4096 1.44x, 128x1024x512 1.43x, 256x512x256 1.47x,
    12x2048x2048 1.31x, 69x368x1133 1.27x, 597x450x140 1.27x, 384^3 1.17x,
    512x4096x4096 1.17x, 1024^3 and 2048^3 1.05x. Out: few rows (the
    GEMV and few-row f16 routes: 1x4096x4096 0.31x, 4x11008x2048 0.54x,
    8x512x512 0.64x) and small N and K under 2^23 (the f16 FMA routes: 96^3
    0.36x, 128^3 0.44-0.57x, 192^3 0.78x), and under 16 rows or 2^22
    (12x512x512 0.92x, 40x300x300 0.95x)."""
    return (
        m >= 16 and m * n * k >= (1 << 22)
        and not (n <= 200 and k <= 200 and m * n * k < (1 << 23))
    )
