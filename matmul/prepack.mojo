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

`matmul_prepacked` takes the tile kernel's own route for the shape, K
splits included (`amx_bf16_gemm`, and the few-row K split ahead of it as
`matmul_dispatch` takes it), so its C matches `matmul_dispatch`'s up to the
rounding of the route: `matmul_dispatch` may also pick an FMA route for
some shapes, and its few-row ring and tail-row routes have no prepacked
form.
Without AMX (or off x86) `pack_b` keeps a plain copy of B and
`matmul_prepacked` is `matmul_dispatch` on it.

Layout: B is cut into 32-column j-tiles, each one VNNI tile over the whole
padded K (`kc_len` rows) at jt * tile_elems (`amx_prepacked_tile_elems`), as
`_pack_vnni_group` writes a single K block into a worker's slot; rows past K
and columns past N are zeros. Within a tile the 32-deep K step s of a panel
sits at s * 512, so any K block or K slice of the kernel's geometry is one
offset into it.
"""

from matmul.amx import (
    _pack_vnni_group,
    amx_bf16_gemm,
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
    # Stands in for B in the kernel's signature: its shape is B's, its data
    # is never read.
    var stub: Matrix[_BF16]

    def __init__(out self, b: Matrix[_BF16]):
        self.k = b.rows
        self.n = b.cols
        var kp = 32 * ceildiv(self.k, 32)
        self.kc_len = kp
        self.num_kblocks = 1
        self.num_j_tiles = ceildiv(self.n, 32)
        self.tile_elems = amx_prepacked_tile_elems(kp)
        self.amx = amx_usable[_BF16]() and self.k > 0 and self.n > 0
        # B's shape, for the kernel's route and geometry choices.
        self.stub = Matrix[_BF16](1, 32)
        self.stub.rows = self.k
        self.stub.cols = self.n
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
    # The few-row K split, on the same terms as in `matmul_dispatch`.
    var ks_few = amx_few_rows_ks(m, n, k)
    if ks_few > 0 and (
        (m * n * k >= (1 << 23) and (m < 64 or k >= 6000)) or pool_warm_peek()
    ):
        amx_bf16_ksplit_few(c, a, pb.stub, ks_few, Int(pb.buf))
        return
    amx_bf16_gemm(c, a, pb.stub, Int(pb.buf))
