"""A bf16 B packed once for the AMX tile kernel, for weights that many calls
reuse (a model's layers over prefill and decode steps).

`matmul_dispatch` packs B into the VNNI pair layout of the tile products on
every call. Each worker packs the columns it sweeps, from wherever B is: for
a large B (prefill's 2048 x 11008 bf16 is 45 MB) that is a read of B from
the L3 or memory at well under the L3 bandwidth, and on Emerald Rapids it
took half of the call. oneDNN and MKL skip that copy for weights packed in
advance; `pack_b` does the same here:

    var pb = pack_b(w)          # once per weight matrix
    matmul_prepacked(c, a, pb)  # C = A * W, any number of times

`matmul_prepacked` returns the same C as `matmul_dispatch` up to the
rounding of the route: it always runs the AMX tile sweep, where
`matmul_dispatch` may pick a K split or an FMA route for some shapes.
Without AMX (or off x86) `pack_b` keeps a plain copy of B and
`matmul_prepacked` is `matmul_dispatch` on it.

Layout: B is cut into K blocks of `kc_len` rows (`_amx_geometry`'s depth
for this K, rounded to 32) and 32-column j-tiles. Block kb of j-tile jt is
one VNNI tile of `tile_elems` elements at (kb * num_j_tiles + jt) *
tile_elems, exactly what `_pack_vnni_group` writes into a worker's slot;
rows past K and columns past N are zeros.
"""

from matmul.amx import (
    _amx_geometry,
    _amx_geometry_bf16,
    _pack_vnni_group,
    amx_bf16_gemm_geo,
    amx_usable,
)
from matmul.dispatch import matmul_dispatch
from matmul.fork_join import fork_join
from matmul.matrix import Matrix
from std.ffi import external_call
from std.math import ceildiv
from std.memory.alloc import unsafe_alloc
from std.sys import num_physical_cores

comptime _BF16 = DType.bfloat16


struct PackedB(Movable):
    """A bf16 B (K x N) packed for `matmul_prepacked` (see the module doc)."""

    var k: Int
    var n: Int
    var kc_len: Int
    var num_kblocks: Int
    var num_j_tiles: Int
    var tile_elems: Int
    var amx: Bool
    # The VNNI tiles, on transparent huge pages (2 MB aligned), or an empty
    # buffer without AMX. Huge pages as for the kernel's own pack slots: a
    # group of packed tiles that the M sweep keeps in the L2 then spreads
    # evenly over the L2 sets (2048^3 0.84x of the in-call pack on 4 KB
    # pages).
    var buf: Pointer[UInt8, MutUntrackedOrigin]
    var bytes: Int
    # A copy of B without AMX, or nothing.
    var plain: Matrix[_BF16]
    # Stands in for B in the kernel's signature; never read with a
    # prepacked B.
    var stub: Matrix[_BF16]

    def __init__(out self, b: Matrix[_BF16]):
        self.k = b.rows
        self.n = b.cols
        var kp = 32 * ceildiv(self.k, 32)
        self.kc_len = min(32 * max(1, ceildiv(_amx_geometry(self.k)[0], 32)), kp)
        self.num_kblocks = ceildiv(kp, self.kc_len)
        self.num_j_tiles = ceildiv(self.n, 32)
        # The same tile stride as the pack slots: one spare 64-byte row per
        # 16-column panel keeps the panels off a common offset in a page.
        self.tile_elems = self.kc_len * 32 + 64
        self.amx = amx_usable[_BF16]() and self.k > 0 and self.n > 0
        self.stub = Matrix[_BF16](1, 32)
        if self.amx:
            var elems = self.num_kblocks * self.num_j_tiles * self.tile_elems
            self.bytes = (elems * 2 + (2 << 20) - 1) & ~((2 << 20) - 1)
            self.buf = unsafe_alloc[UInt8](self.bytes, alignment=2 << 20)
            _ = external_call["madvise", Int32](self.buf, self.bytes, Int32(14))
            self.plain = Matrix[_BF16](0, 0)
            self._pack(b)
        else:
            self.bytes = 64
            self.buf = unsafe_alloc[UInt8](64, alignment=64)
            self.plain = Matrix[_BF16](self.k, self.n)
            for i in range(self.k):
                for j in range(self.n):
                    self.plain[i, j] = b[i, j]

    def __del__(deinit self):
        self.buf.unsafe_free()

    def _pack(mut self, b: Matrix[_BF16]):
        """Pack every K block of every j-tile, the j-tiles split over the
        cores."""
        var b_view = b.noalias_view()
        var base = self.buf.unsafe_bitcast[BFloat16]()
        var n = self.n
        var kp = 32 * ceildiv(self.k, 32)
        var kc_len = self.kc_len
        var nkb = self.num_kblocks
        var njt = self.num_j_tiles
        var te = self.tile_elems
        var nw = max(1, min(num_physical_cores(), njt))

        def worker(w: Int) {imm b_view, imm base, imm n, imm kp, imm kc_len, imm nkb, imm njt, imm te, imm nw}:
            var jt0 = (w * njt) // nw
            var jt1 = ((w + 1) * njt) // nw
            for kb in range(nkb):
                var k0 = kb * kc_len
                var kc = min(kc_len, kp - k0)
                for jt in range(jt0, jt1, 8):
                    var dst = base + (kb * njt + jt) * te
                    _pack_vnni_group(
                        b_view, dst, jt * 32, n, k0, kc, te, min(8, jt1 - jt)
                    )

        fork_join(worker, nw)


def pack_b(b: Matrix[_BF16]) -> PackedB:
    """Pack a bf16 B once for `matmul_prepacked`."""
    return PackedB(b)


def matmul_prepacked(
    mut c: Matrix[_BF16], a: Matrix[_BF16], pb: PackedB
) raises:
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
    var kp = 32 * ceildiv(k, 32)
    # The geometry `amx_bf16_gemm` would take, at the packed K block. A
    # geometry that wants another depth (the thin route's whole K) falls
    # back to the plain one for this K.
    var g = _amx_geometry_bf16(m, k, n, True)
    var group = g[1]
    var mbb = g[2]
    var piece = g[3]
    var nt = g[4]
    if min(32 * max(1, ceildiv(g[0], 32)), kp) != pb.kc_len:
        var geo = _amx_geometry(k)
        group = geo[1]
        mbb = geo[2]
        piece = 0
        nt = 0
    amx_bf16_gemm_geo(
        c, a, pb.stub, pb.kc_len, group, mbb, 0, piece, nt, 0, 0,
        Int(pb.buf),
    )
