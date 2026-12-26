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

`matmul_prepacked` takes the tile kernel's own route for the shape (one row of A
runs a vdpbf16ps GEMV over the packed tiles instead), K
splits included (`amx_bf16_gemm`, and the few-row K split and the row split
of narrow products ahead of it as `matmul_dispatch` takes them), so its C matches `matmul_dispatch`'s up to the
rounding of the route: `matmul_dispatch` may also pick an FMA route for
some shapes, and its few-row ring and tail-row routes have no prepacked
form.
Without AMX (or off x86) `pack_b` keeps a plain copy of B and
`matmul_prepacked` is `matmul_dispatch` on it.

f16 on AMX-BF16 without AMX-FP16 (Sapphire and Emerald Rapids) keeps two
forms of B: its exact hi and lo bf16 parts as `f16_hilo_gemm` reads them
(`hilo_split_b`), and a plain copy. `matmul_prepacked` runs that kernel
without its split of B, with the same bits in C, on the shapes where it beat
`matmul_dispatch` (`_f16_pre_ok`). `matmul_dispatch` on the copy takes the
rest, and any A or B that holds an inf or a NaN. A B of at most 32 rows is
packed as the virtual B of `amx_f16_hilo_gemm` instead (three times a bf16
B's tiles): at that depth the sweep over it led the split kernel by a tenth
on average (240x2300x32 1.25x, 182x1302x32 1.25x). On an AMX-FP16 build an f16
`pack_b` keeps only the plain copy for now.

Layout of a bf16 B: it is cut into 32-column j-tiles, each one VNNI tile over the whole
padded K (`kc_len` rows) at jt * tile_elems (`amx_prepacked_tile_elems`), as
`_pack_vnni_group` writes a single K block into a worker's slot; rows past K
and columns past N are zeros. Within a tile the 32-deep K step s of a panel
sits at s * 512, so any K block or K slice of the kernel's geometry is one
offset into it.
"""

from matmul.amx import (
    _dp_bf16,
    _amx_tile_dtype,
    _pack_vnni_group,
    _pack_vnni_group_hilo,
    _amx_geometry,
    amx_awake,
    amx_bf16_gemm,
    amx_bf16_gemm_geo,
    amx_bf16_ksplit_few,
    amx_few_rows_ks,
    amx_prepacked_tile_elems,
    amx_usable,
)
from matmul.bf16few import bf16_few_try
from matmul.bf16rows import bf16_loop_gemm, bf16_rows_gemm, bf16_rows_ok, bf16_rows_workers
from matmul.dispatch import matmul_dispatch
from matmul.f16pick import f16_pick, f16_pick_range
from matmul.hilo import f16_hilo_gemm, f16_hilo_gemm_ok, f16_hilo_loop_ok, f16_hilo_small_ok, hilo_panel_bytes, hilo_split_b
from matmul.hiloslices import f16_slices_try
from matmul.fork_join import fork_join, pool_warm_peek
from matmul.matrix import Matrix
from std.ffi import external_call
from std.math import ceildiv
from std.memory.alloc import unsafe_alloc
from std.memory import bitcast
from std.sys import CompilationTarget, num_physical_cores

comptime _BF16 = DType.bfloat16
comptime _F16 = DType.float16


struct PackedB[dtype: DType = _BF16](Movable):
    """A bf16 or f16 B (K x N) packed for `matmul_prepacked` (see the module
    doc). An f16 B on a host with AMX-BF16 but no AMX-FP16 (Sapphire and
    Emerald Rapids) is held as its hi and lo bf16 parts plus a plain copy,
    6 bytes per element. With at most 32 rows it is packed as the virtual B
    of `amx_f16_hilo_gemm` (`sweep`) next to the copy."""

    var k: Int
    var n: Int
    var kc_len: Int
    var num_kblocks: Int
    var num_j_tiles: Int
    var tile_elems: Int
    var amx: Bool
    # f16 only: B is packed as the virtual B of `amx_f16_hilo_gemm`.
    var sweep: Bool
    # f16 only: B is split into hi and lo parts (`hilo_split_b`), and whether
    # it is free of inf and NaN, which the kernel for them cannot take.
    var hilo: Bool
    var finite: Bool
    # The packed B, on transparent huge pages (2 MB aligned), or an empty
    # buffer without AMX. Huge pages as for the kernel's own pack slots: a
    # group of packed tiles that the M sweep keeps in the L2 then spreads
    # evenly over the L2 sets (2048^3 0.84x of the in-call pack on 4 KB
    # pages).
    var buf: Pointer[UInt8, MutUntrackedOrigin]
    var bytes: Int
    # A copy of B for f16 and without AMX, or nothing.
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
        self.sweep = False
        self.finite = True
        self.amx = False
        comptime if Self.dtype == _BF16:
            self.amx = amx_usable[_BF16]() and self.k > 0 and self.n > 0
        elif _amx_tile_dtype[_F16]() == _BF16:
            self.amx = amx_usable[_BF16]() and self.k > 0 and self.n > 0
            self.sweep = self.amx and self.k <= 32
            self.hilo = self.amx and self.k > 32
            if self.sweep:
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
            var need = self.num_kblocks * self.num_j_tiles * self.tile_elems * 2
            if self.hilo:
                need = self.num_j_tiles * hilo_panel_bytes(self.k)
            self.bytes = (need + (2 << 20) - 1) & ~((2 << 20) - 1)
            self.buf = unsafe_alloc[UInt8](self.bytes, alignment=2 << 20)
            _ = external_call["madvise", Int32](self.buf, self.bytes, Int32(14))
            self.plain = Matrix[Self.dtype](0, 0)
            comptime if Self.dtype == _F16:
                if self.hilo:
                    self.finite = hilo_split_b(rebind[Matrix[_F16]](b), self.buf)
                else:
                    self._pack(b)
            else:
                self._pack(b)
        else:
            self.bytes = 64
            self.buf = unsafe_alloc[UInt8](64, alignment=64)
            self.plain = Matrix[Self.dtype](0, 0)
        if not self.amx or self.hilo or self.sweep:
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
                    comptime if Self.dtype == _F16:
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
        if pb.sweep and _f16_sweep_ok(m, n, k):
            var g = _amx_geometry(pb.kc_len)
            amx_bf16_gemm_geo(c, a, pb.stub, g[0], g[1], g[2], 0, pre=Int(pb.buf))
            return
        # K split over the cores (matmul/hiloslices.mojo).
        if pb.hilo and pb.finite and f16_slices_try(
            rebind[Matrix[_F16]](c), rebind[Matrix[_F16]](a), rebind[Matrix[_F16]](pb.stub), Int(pb.buf),
        ):
            return
        # `f16_hilo_gemm` without its split of B. It declines an A with an
        # inf or a NaN.
        if pb.hilo and pb.finite and _f16_pre_ok(m, n, k) and f16_hilo_gemm(
            rebind[Matrix[_F16]](c), rebind[Matrix[_F16]](a), rebind[Matrix[_F16]](pb.stub),
            0, Int(pb.buf),
        ):
            return
        matmul_dispatch(c, a, pb.plain)
        return
    # One row: a GEMV over the packed tiles (`_gemv_prepacked`).
    comptime if dtype == _BF16 and CompilationTarget._has_feature["avx512bf16"]():
        # Cold (one call per 20 ms) under 8 MB of B the tile route's
        # one-row sweep held up better (see `_gemv_prepacked`).
        if m == 1 and (pb.kc_len * n * 2 >= (8 << 20) or pool_warm_peek()):
            _gemv_prepacked(c, a, pb)
            return
    # The row split of narrow products, on the same terms as in
    # `matmul_dispatch`, over the packed B.
    comptime if dtype == _BF16:
        # 2 to 48 rows (matmul/bf16few.mojo).
        if m >= 2 and m <= 48 and k >= 16 and bf16_few_try(
            rebind[Matrix[_BF16]](c), rebind[Matrix[_BF16]](a), rebind[Matrix[_BF16]](pb.stub),
            Int(pb.buf), pb.tile_elems,
        ):
            return
        if bf16_loop_gemm(
            rebind[Matrix[_BF16]](c), rebind[Matrix[_BF16]](a), rebind[Matrix[_BF16]](pb.stub),
            Int(pb.buf), pb.tile_elems * 2,
        ):
            return
        var rows_w = bf16_rows_workers(m, n, k) if bf16_rows_ok(m, n, k) else 0
        if rows_w > 0:
            bf16_rows_gemm(
                rebind[Matrix[_BF16]](c), rebind[Matrix[_BF16]](a), rebind[Matrix[_BF16]](pb.stub),
                rows_w, Int(pb.buf), pb.tile_elems * 2,
            )
            return
    # The few-row K split, from a deeper K than in `matmul_dispatch` past 128
    # rows (see `amx_few_rows_ks`).
    var ks_few = amx_few_rows_ks(m, n, k, packed=True)
    if ks_few > 0 and (
        (m * n * k >= (1 << 23) and (m < 64 or k >= 6000)) or pool_warm_peek()
    ):
        amx_bf16_ksplit_few(c, a, pb.stub, ks_few, Int(pb.buf))
        return
    amx_bf16_gemm(c, a, pb.stub, Int(pb.buf))


def _f16_sweep_ok(m: Int, n: Int, k: Int) -> Bool:
    """The f16 calls with K of at most 32 that `matmul_prepacked` runs on the
    sweep over the packed virtual B. Emerald Rapids, 4 cores, against
    `matmul_dispatch`: 182x1302x32 1.7x, 128x1300x32 1.7x, 150x700x32 1.6x."""
    return (
        ((m >= 16 and m * n * k >= (1 << 22)) or (m >= 12 and n >= 1024 and m * n * k >= (1 << 24)))
        and not (n <= 200 and k <= 200 and m * n * k < (1 << 23))
    )


def _f16_pre_ok(m: Int, n: Int, k: Int) -> Bool:
    """The f16 calls `matmul_prepacked` runs on `f16_hilo_gemm` with the split
    B of `pack_b`; the rest go to `matmul_dispatch` on the plain copy. The
    shapes the dispatch gives that kernel, and more, since the split of B was
    what cost it those with few rows. Emerald Rapids, 4 cores, in one process
    with `matmul_dispatch`: on its shapes 1.02-2.0x, median 1.3x."""
    var work = m * n * k
    if num_physical_cores() == 1:
        if work >= (1 << 19):
            if f16_hilo_gemm_ok(m, n, k) or _f16_pre_one_core_ok(m, n, k):
                return True
            return f16_hilo_loop_ok(m, n, k) and _f16_pre_awake(m, n, k, k // 8)
        var small = f16_hilo_small_ok(m, n, k) or f16_hilo_loop_ok(m, n, k)
        if not small and not _f16_pre_one_core_ok(m, n, k):
            return False
        # Two thirds of K as in `matmul_dispatch`.
        return _f16_pre_awake(m, n, k, 2 * k // 3)
    if not (f16_hilo_gemm_ok(m, n, k) or _f16_pre_more_ok(m, n, k)):
        return False
    # Smaller calls thread only while the pool is warm. From here on a call
    # every 4 ms gained too (32 random shapes 1.12x).
    return work >= (1 << 22) or pool_warm_peek()


def _f16_pre_awake(m: Int, n: Int, k: Int, k_weight: Int) -> Bool:
    """`amx_awake` with `k_weight` for K, counted once per call: after a no,
    `matmul_dispatch` takes the product and asks again itself if its estimate
    is for the tiles (`f16_pick_try`)."""
    var awake = amx_awake[RECORD=False](m, n, k_weight)
    if awake or not (f16_pick_range(m, n, k) and f16_pick(m, n, k).tiles):
        _ = amx_awake(m, n, k_weight)
    return awake


def _f16_pre_one_core_ok(m: Int, n: Int, k: Int) -> Bool:
    """Further shapes on one core. Emerald Rapids, one-core build, in one
    process with `matmul_dispatch`: 5 to 32 rows 1.1-2.7x, median 1.7x
    (22x533x147 2.6x, 13x596x185 2.5x, 8x537x770 1.8x). Out: 4 rows (level)
    and under 12 rows with a split B past the L2 (8x1067x909 0.62x,
    7x2306x518 0.57x)."""
    return (
        m >= 5 and n >= 40 and m * n * k >= (1 << 17)
        and (m >= 12 or n * k <= (1 << 19))
    )


def _f16_pre_more_ok(m: Int, n: Int, k: Int) -> Bool:
    """Further shapes on several cores. Emerald Rapids, 4 cores, in one
    process with `matmul_dispatch`: 5 to 32 rows 1.0-2.9x (15x1700x584 2.9x,
    10x1259x255 2.0x, 8x1350x90 1.45x), more rows 1.0-2.0x (77x226x209 1.6x,
    95x115x266 1.4x, 90x78x2131 1.3x, 186x62x973 1.4x). Out: 1 to 4 rows
    (0.35-1.3x), under 8 rows with a B past 2M elements (7x2593x2172 0.75x),
    few rows on a narrow N (10x81x758 0.9x, 27x49x493 0.74x) and the small
    end (55x376x53 0.7x, 152x104x43 0.8x, 88x27x279 0.7x)."""
    var work = m * n * k
    if m <= 32:
        return (
            m >= 5 and n >= 96 and k >= 64 and work >= (1 << 19)
            and (m >= 8 or n * k <= (1 << 21))
        ) or (m >= 12 and n >= 96 and work >= (1 << 22))
    if n >= 96:
        return (k >= 48 and work >= (1 << 21)) or work >= (1 << 22)
    if m < 150:
        return m >= 60 and n >= 64 and k >= 128 and work >= (1 << 22)
    return n >= 24 and k >= 100 and work >= (3 << 19)


def _gemv_prepacked[dtype: DType](mut c: Matrix[dtype], a: Matrix[dtype], pb: PackedB[dtype]):
    """C = a * B for one row of A over the prepacked bf16 B, with vdpbf16ps:
    a packed K row pair of a 16-column panel is exactly one vdpbf16ps
    operand, so each worker streams its j-tiles, each one contiguous run
    over the whole padded K, against a broadcast pair of A. The tile
    sweep's one-row route there ran 0.52-0.92x of `matmul_dispatch` on the
    plain B (1x1024x1024 0.52x, 1x11008x2048 0.80x). Against that route
    (Emerald Rapids, 4 cores, separate processes): warm 1x4096x4096 1.22x,
    1x11008x2048 1.20x, 1x2048x2048 4.6x, 1x1024x1024 3.7x, 1x300x1000
    1.7x, 1x512x512 1.3x; cold 1x4096x4096 and 1x11008x2048 1.10x,
    1x2048x2048 2.05x, and under 2 MB of B 0.82-0.97x (1x1024x1024 0.82x,
    1x300x1000 0.89x), so under 8 MB a cold call keeps the tile route
    (`matmul_prepacked`; then 1.01-1.21x of this GEMV cold, level warm).
    Against `matmul_dispatch` warm 1.03-2.3x."""
    var kp = pb.kc_len
    var k = pb.k
    var n = pb.n
    var njt = pb.num_j_tiles
    var te = pb.tile_elems
    var half = te // 2
    var base = pb.buf.unsafe_bitcast[BFloat16]()
    var c_view = c.noalias_view()
    var a_view = a.noalias_view()
    # A's K pairs as 32-bit words, zero past K (the packed rows past K are
    # zeros too, but A must not be read past its row).
    var npair = kp // 2
    var ap = unsafe_alloc[UInt32](npair)
    var arow = a_view.addr(0, 0).unsafe_bitcast[BFloat16]()
    for q in range(npair):
        var lo = arow[2 * q] if 2 * q < k else BFloat16(0)
        var hi = arow[2 * q + 1] if 2 * q + 1 < k else BFloat16(0)
        ap[q] = bitcast[DType.uint32, 1](SIMD[DType.bfloat16, 2](lo, hi))[0]
    # All cores from 64K pair-products per worker, and under 8 MB of B only
    # while the pool is warm: cold (one call per 20 ms) the fork cost more
    # than the split saved there (1x300x1000 0.54x, 1x1024x1024 0.81x of
    # the serial tile route).
    var nw = max(1, min(num_physical_cores(), njt, ceildiv(kp * n, 1 << 16)))
    if kp * n * 2 < (8 << 20) and not pool_warm_peek():
        nw = 1

    def worker(w: Int) {imm base, imm ap, imm c_view, imm n, imm njt, imm te, imm half, imm npair, imm nw}:
        var jt0 = (w * njt) // nw
        var jt1 = ((w + 1) * njt) // nw
        var out = c_view.addr(0, 0).unsafe_bitcast[BFloat16]()
        for jt in range(jt0, jt1):
            var t = base + jt * te
            var x0 = SIMD[DType.float32, 16](0)
            var x1 = SIMD[DType.float32, 16](0)
            var y0 = SIMD[DType.float32, 16](0)
            var y1 = SIMD[DType.float32, 16](0)
            var q = 0
            while q + 2 <= npair:
                var a0 = bitcast[DType.bfloat16, 32](SIMD[DType.uint32, 16](ap[q]))
                var a1 = bitcast[DType.bfloat16, 32](SIMD[DType.uint32, 16](ap[q + 1]))
                x0 = _dp_bf16(x0, a0, (t + q * 32).unsafe_load[width=32]())
                y0 = _dp_bf16(y0, a0, (t + half + q * 32).unsafe_load[width=32]())
                x1 = _dp_bf16(x1, a1, (t + (q + 1) * 32).unsafe_load[width=32]())
                y1 = _dp_bf16(y1, a1, (t + half + (q + 1) * 32).unsafe_load[width=32]())
                q += 2
            if q < npair:
                var a0 = bitcast[DType.bfloat16, 32](SIMD[DType.uint32, 16](ap[q]))
                x0 = _dp_bf16(x0, a0, (t + q * 32).unsafe_load[width=32]())
                y0 = _dp_bf16(y0, a0, (t + half + q * 32).unsafe_load[width=32]())
            var r = (x0 + x1).cast[_BF16]().join((y0 + y1).cast[_BF16]())
            var j0 = jt * 32
            if j0 + 32 <= n:
                (out + j0).unsafe_store(offset=0, val=r)
            else:
                for e in range(n - j0):
                    out[j0 + e] = r[e]

    fork_join(worker, nw)
    ap.unsafe_free()
