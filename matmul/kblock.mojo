"""Column-split no-pack GEMM with software prefetch of B, for a few rows of
C over a wide N whose B lives in L3.

At 9-32 rows each element of B feeds only a few FMAs, so the run time is the
time to bring B in from L3. The packed kernels copy B into panels first, and
that copy ran at about 80 GB/s while the FMAs waited (f32 9x5454x400: 100 us
of packing, 83 us of compute). The plain column split reads B in place but
walks it 3-4 cache lines per K step at a stride of a whole B row, which the
hardware prefetchers do not follow. This kernel reads B in place and asks
for each B row a few K steps ahead itself.

Every core owns a band of C's columns, in whole vectors. The band is walked
K panel by K panel, and inside a K panel one NR-wide column panel at a time:
all row blocks of C run over that KC x NR piece of B before the next piece.
The first row block prefetches B PFD K steps ahead, so the piece arrives
from L3 under its FMAs; the later row blocks prefetch PFD2 steps ahead and
read the same piece from L1/L2. The row blocks are made as even as possible
(R = ceil(m / ceil(m / MRMAX)) rows each) and the tile is R rows by
min(4, ACCS / R) vectors, so there is no short remainder block."""

from matmul.fork_join import fork_join, pool_warm_peek
from matmul.matrix import Matrix
from matmul.microkernel import RegisterTile, load_a_col, load_b_row
from matmul.nopack import _widen_a_into
from matmul.tile import Tile
from matmul.workspace import Scratch
from std.math import ceildiv
from std.sys import num_physical_cores, simd_width_of, size_of
from std.sys.intrinsics import PrefetchOptions, masked_load, prefetch


@always_inline
def _pf_row[
    dtype: DType, NR_VECS: Int, NELTS: Int, org: ImmOrigin
](b: Tile[dtype, org], p: Int):
    """Prefetch the NR-wide piece of B row p into L1 (one hint per vector
    plus the last element, in case the piece straddles one more line)."""
    var pf = b.addr(p, 0)
    comptime for l in range(NR_VECS):
        prefetch[PrefetchOptions().for_read().high_locality().to_data_cache()](
            pf + l * NELTS
        )
    prefetch[PrefetchOptions().for_read().high_locality().to_data_cache()](
        pf + (NR_VECS * NELTS - 1)
    )


@no_inline
def _kb_block[
    dtype: DType, R: Int, NR_VECS: Int, NELTS: Int, ACC: Bool, PFD: Int,
    c_org: MutOrigin, a_org: ImmOrigin, b_org: ImmOrigin, BDT: DType = dtype,
](
    c: Tile[dtype, c_org],
    a: Tile[dtype, a_org],
    b: Tile[BDT, b_org],
    i: Int,
):
    """Rows [i, i+R) of C over one column panel (c.cols <= NR) and the K
    range of the `a` / `b` views. ACC adds to C (later K panels); PFD > 0
    prefetches the B row PFD K steps ahead. Prefetching past the last row
    of the panel is harmless: a prefetch never faults."""
    comptime NR = NR_VECS * NELTS
    var k = a.cols
    if c.cols < NR:
        _kb_tail[dtype, R, NR_VECS, NELTS, ACC, BDT=BDT](c, a, b, i)
        return
    var tile = RegisterTile[dtype, R, NR_VECS, NELTS]()
    comptime if ACC:
        tile.load(c.sub(i, 0))
    # A `while` loop, not `for p in range(k)`: from Mojo 1.4 the range loop
    # of the zero-started (ACC=False) R=9 tile spilled 4 of its 27
    # accumulators and rotated the rest through vmovaps every K step (f32
    # 33x722x512 1.58x slower on a core); the while loop compiles as before.
    var p = 0
    while p < k:
        comptime if PFD > 0:
            _pf_row[BDT, NR_VECS, NELTS](b, p + PFD)
        tile.rank1_update(
            load_a_col[R, dtype](a.addr(i, p), a.stride),
            load_b_row[NR_VECS, NELTS, dtype](b.addr(p, 0)),
        )
        p += 1
    tile.store(c.sub(i, 0))


@no_inline
def _kb_block_s[
    dtype: DType, R: Int, NR_VECS: Int, NELTS: Int, ACC: Bool, PFD: Int,
    c_org: MutOrigin, a_org: ImmOrigin, b_org: ImmOrigin, BDT: DType = dtype,
](
    c: Tile[dtype, c_org],
    a: Tile[dtype, a_org],
    b: Tile[BDT, b_org],
    i: Int,
    buf: Pointer[Scalar[dtype], MutUntrackedOrigin],
):
    """`_kb_block` on a full NR-wide panel that also stores each B row it
    loads (in the compute dtype) to buf, one row per NR elements, each on a
    cache line: the panel's later row blocks read that copy."""
    comptime NR = NR_VECS * NELTS
    var k = a.cols
    var tile = RegisterTile[dtype, R, NR_VECS, NELTS]()
    comptime if ACC:
        tile.load(c.sub(i, 0))
    var p = 0
    while p < k:
        comptime if PFD > 0:
            _pf_row[BDT, NR_VECS, NELTS](b, p + PFD)
        var bv = load_b_row[NR_VECS, NELTS, dtype](b.addr(p, 0))
        tile.rank1_update(load_a_col[R, dtype](a.addr(i, p), a.stride), bv)
        comptime for v in range(NR_VECS):
            (buf + p * NR + v * NELTS).unsafe_store(bv[v])
        p += 1
    tile.store(c.sub(i, 0))


@no_inline
def _kb_tail[
    dtype: DType, R: Int, NR_VECS: Int, NELTS: Int, ACC: Bool,
    c_org: MutOrigin, a_org: ImmOrigin, b_org: ImmOrigin, BDT: DType = dtype,
](
    c: Tile[dtype, c_org],
    a: Tile[dtype, a_org],
    b: Tile[BDT, b_org],
    i: Int,
):
    """The band's last, narrower column panel, on a tile of just the vectors
    it needs with B read through a lane mask."""
    var nv = (c.cols + NELTS - 1) // NELTS
    comptime for v in range(1, NR_VECS + 1):
        if nv == v:
            _kb_tail_tile[dtype, R, v, NELTS, ACC, BDT=BDT](c, a, b, i)


@always_inline
def _kb_tail_tile[
    dtype: DType, R: Int, NV: Int, NELTS: Int, ACC: Bool,
    c_org: MutOrigin, a_org: ImmOrigin, b_org: ImmOrigin, BDT: DType = dtype,
](
    c: Tile[dtype, c_org],
    a: Tile[dtype, a_org],
    b: Tile[BDT, b_org],
    i: Int,
):
    var cols = c.cols
    var k = a.cols
    var lane = SIMD[DType.int32, NELTS]()
    comptime for e in range(NELTS):
        lane[e] = Int32(e)
    var masks = Array[SIMD[DType.bool, NELTS], NV](uninitialized=True)
    comptime for nr in range(NV):
        masks[nr] = lane.lt(SIMD[DType.int32, NELTS](Int32(cols - nr * NELTS)))
    var tile = RegisterTile[dtype, R, NV, NELTS]()
    comptime if ACC:
        tile.load_masked(c.sub(i, 0), R, cols)
    var p = 0
    while p < k:  # not a range loop: see _kb_block
        var bp = b.addr(p, 0)
        var bv = Array[SIMD[dtype, NELTS], NV](uninitialized=True)
        comptime for nr in range(NV):
            bv[nr] = masked_load[NELTS](
                bp + nr * NELTS, masks[nr], SIMD[BDT, NELTS](0)
            ).cast[dtype]()
        tile.rank1_update(load_a_col[R, dtype](a.addr(i, p), a.stride), bv)
        p += 1
    tile.store_masked_vec(c.sub(i, 0), R, cols)


@always_inline
def _kb_panel[
    dtype: DType, R: Int, NR_VECS: Int, NELTS: Int, ACC: Bool, PFD: Int,
    PFD2: Int, c_org: MutOrigin, a_org: ImmOrigin, b_org: ImmOrigin,
    BDT: DType = dtype, CPY: Bool = False,
](
    c: Tile[dtype, c_org],
    a: Tile[dtype, a_org],
    b: Tile[BDT, b_org],
    rows_per: Int,
    buf: Pointer[Scalar[dtype], MutUntrackedOrigin],
):
    """One K panel over a band: column panels outer, row blocks inner. Every
    row block has R rows except possibly a shorter last one.

    CPY: on a full-width column panel with three or more row blocks, the
    first block stores the B rows it loads to buf (`_kb_block_s`: KC rows of
    NR elements, each on a cache line, in the compute dtype) and the later
    blocks read that copy with no prefetch: their loads no longer straddle
    two lines when B's rows are unaligned (N * elem % 64 != 0), and a
    narrower B (f16, bf16) is converted once per panel instead of once per
    row block. The copy costs the first block NR_VECS stores per K step,
    which two row blocks did not pay back (f32 10x2001x900 0.91x; f16
    16x1000x1500 0.96x, 18x700x4000 0.97x, 12x3000x2000 1.07x).
    Same operands in the same order, so C is bit for bit the same."""
    comptime NR = NR_VECS * NELTS
    var m = a.rows
    for j in range(0, c.cols, NR):
        var w = min(NR, c.cols - j)
        var cp = Tile(c.ptr + j, m, w, c.stride)
        var bp = Tile(b.ptr + j, b.rows, w, b.stride)
        comptime if CPY:
            if w == NR and m > 2 * rows_per:
                _kb_block_s[dtype, R, NR_VECS, NELTS, ACC, PFD, BDT=BDT](cp, a, bp, 0, buf)
                var bb = Tile(buf.as_imm(), b.rows, NR, NR)
                for i in range(rows_per, m, rows_per):
                    var r = min(rows_per, m - i)
                    if r == R:
                        _kb_block[dtype, R, NR_VECS, NELTS, ACC, 0](cp, a, bb, i)
                    else:
                        comptime for t in range(1, R):
                            if r == t:
                                _kb_block[dtype, t, NR_VECS, NELTS, ACC, 0](cp, a, bb, i)
                continue
        for i in range(0, m, rows_per):
            var r = min(rows_per, m - i)
            if i == 0:
                _kb_block[dtype, R, NR_VECS, NELTS, ACC, PFD, BDT=BDT](cp, a, bp, i)
            elif r == R:
                _kb_block[dtype, R, NR_VECS, NELTS, ACC, PFD2, BDT=BDT](cp, a, bp, i)
            else:
                comptime for t in range(1, R):
                    if r == t:
                        _kb_block[dtype, t, NR_VECS, NELTS, ACC, PFD2, BDT=BDT](
                            cp, a, bp, i
                        )


@always_inline
def _nv[t: Int, ACCS: Int]() -> Int:
    """Vectors per row in a t-row tile. At 7 rows, 4 vectors make 28
    accumulators, which with the 4 B vectors and the A broadcast spill past
    the 32 vector registers; 3 fit. f32 at 7 rows per block (7, 13-14,
    19-21, 25-28 rows) ran 1.1-1.5x faster on 3 (9x5454x400 at 7 rows
    1.12x, 28x2254x1071 1.39x, 14x4000x381 1.48x), f16 20 and 28 rows
    1.0-1.27x."""
    comptime if t == 7:
        return min(3, ACCS // t)
    return min(4, ACCS // t)


def prefetch_ncols_gemm[
    dtype: DType,
    MRMAX: Int = 9,
    KC: Int = 512,
    PFD: Int = 8,
    PFD2: Int = 4,
    ACCS: Int = 28,
    WIDEN_BP: Bool = False,
    CPY: Int = 1,
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype]):
    """C = A * B over column bands per core, B read in place with software
    prefetch. MRMAX caps the rows per register tile and ACCS the
    accumulators per tile. f32 and f64 compute natively; any other dtype
    (f16, bf16) takes `_prefetch_ncols_widened`.

    CPY = 1: the first row block of each column panel keeps a copy of its
    piece of B for the other blocks (see `_kb_panel`), natively only when
    B's rows are unaligned (forced on N = 720 it read 0.98x), widened
    always. Emerald Rapids, 4 cores, warm, in one binary against CPY = 0:
    f32 33x722x1907 1.04-1.05x, 40x900x1500 1.03-1.06x, 96x1000x1000
    (KC 2048) 1.05-1.06x, 65x302x560 1.03-1.04x, 26x1000x2000 1.00-1.03x,
    20x2000x1000 level; f16 33x722x1907 1.05-1.07x, 40x900x1500 1.07x,
    20x2000x1000 1.07x, 26x1000x2000 1.05x, 25x256x700 1.03-1.05x,
    48x300x3000 level; bf16 33x722x1907 1.06x, 40x900x1500
    1.09x. CPY = 0: never."""
    comptime if dtype != DType.float32 and dtype != DType.float64:
        _prefetch_ncols_widened[dtype, MRMAX, KC, PFD, PFD2, ACCS, WIDEN_BP, CPY](c, a, b)
        return
    comptime NELTS = simd_width_of[dtype]()
    var c_view = c.noalias_view()
    var a_view = a.noalias_view()
    var b_view = b.noalias_view()
    var m = a_view.rows
    var n = c_view.cols
    var k = a_view.cols
    var vecs = ceildiv(n, NELTS)
    var nw = max(1, min(num_physical_cores(), vecs))
    var rows_per = ceildiv(m, ceildiv(m, MRMAX))
    comptime if CPY > 0:
        # Per worker one column panel of B over a K panel (KC x NR).
        if m > 2 * rows_per and (
            CPY == 2 or b_view.stride * size_of[Scalar[dtype]]() % 64 != 0
            or Int(b_view.ptr) % 64 != 0
        ) and pool_warm_peek():
            # Warm pool only: with B from DRAM (one call per 20 ms) the
            # first block's stores read 0.95x (f32 65x373x1506).
            var per = min(KC, k) * 4 * NELTS
            var scratch = Scratch(nw * per * size_of[Scalar[dtype]]())
            var base = scratch.ptr.unsafe_bitcast[Scalar[dtype]]()

            def cworker(wid: Int) {imm c_view, imm a_view, imm b_view, imm m, imm n, imm k, imm vecs, imm nw, imm rows_per, imm base, imm per}:
                var j0 = min(n, ((wid * vecs) // nw) * NELTS)
                var j1 = min(n, (((wid + 1) * vecs) // nw) * NELTS)
                if j1 <= j0:
                    return
                var cw = Tile(c_view.ptr + j0, m, j1 - j0, c_view.stride)
                var buf = base + wid * per
                for pc in range(0, k, KC):
                    var kc = min(KC, k - pc)
                    var ak = Tile(a_view.addr(0, pc), m, kc, a_view.stride)
                    var bk = Tile(b_view.addr(pc, j0), kc, j1 - j0, b_view.stride)
                    comptime for t in range(1, MRMAX + 1):
                        if rows_per == t:
                            comptime NV = _nv[t, ACCS]()
                            if pc == 0:
                                _kb_panel[dtype, t, NV, NELTS, False, PFD, PFD2, CPY=True](
                                    cw, ak, bk, rows_per, buf
                                )
                            else:
                                _kb_panel[dtype, t, NV, NELTS, True, PFD, PFD2, CPY=True](
                                    cw, ak, bk, rows_per, buf
                                )

            fork_join(cworker, nw)
            scratch.release()
            return

    def worker(wid: Int) {imm c_view, imm a_view, imm b_view, imm m, imm n, imm k, imm vecs, imm nw, imm rows_per}:
        var j0 = min(n, ((wid * vecs) // nw) * NELTS)
        var j1 = min(n, (((wid + 1) * vecs) // nw) * NELTS)
        if j1 <= j0:
            return
        var cw = Tile(c_view.ptr + j0, m, j1 - j0, c_view.stride)
        for pc in range(0, k, KC):
            var kc = min(KC, k - pc)
            var ak = Tile(a_view.addr(0, pc), m, kc, a_view.stride)
            var bk = Tile(b_view.addr(pc, j0), kc, j1 - j0, b_view.stride)
            # No copy of B here: the buffer argument is never written.
            var nobuf = c_view.ptr.unsafe_origin_cast[MutUntrackedOrigin]()
            comptime for t in range(1, MRMAX + 1):
                if rows_per == t:
                    comptime NV = _nv[t, ACCS]()
                    if pc == 0:
                        _kb_panel[dtype, t, NV, NELTS, False, PFD, PFD2](
                            cw, ak, bk, rows_per, nobuf
                        )
                    else:
                        _kb_panel[dtype, t, NV, NELTS, True, PFD, PFD2](
                            cw, ak, bk, rows_per, nobuf
                        )

    fork_join(worker, nw)


def _prefetch_ncols_widened[
    dtype: DType, MRMAX: Int, KC: Int, PFD: Int, PFD2: Int, ACCS: Int,
    WIDEN_BP: Bool = False, CPY: Int = 1,
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype]):
    """`prefetch_ncols_gemm` for a storage dtype narrower than f32. B is
    read in place in its own dtype and widened on load; each worker widens
    all of A (a few rows) into scratch and sums its band of C in f32
    scratch across the K panels, narrowing it into C once at the end, so
    the K panels add no rounding."""
    comptime CDT = DType.float32
    comptime NELTS = simd_width_of[CDT]()
    var c_view = c.noalias_view()
    var a_view = a.noalias_view()
    var b_view = b.noalias_view()
    var m = a_view.rows
    var n = c_view.cols
    var k = a_view.cols
    var vecs = ceildiv(n, NELTS)
    var nw = max(1, min(num_physical_cores(), vecs))
    var rows_per = ceildiv(m, ceildiv(m, MRMAX))
    var band = ceildiv(vecs, nw) * NELTS
    var a_len = (m * k + 15) // 16 * 16
    # With WIDEN_BP each worker also widens its band of every K panel of B
    # once into f32, which all its row blocks then read.
    var bp_len = ((min(KC, k) * band + 15) // 16 * 16) if WIDEN_BP else (min(KC, k) * 4 * NELTS if CPY > 0 else 0)
    var per = a_len + (m * band + 15) // 16 * 16 + bp_len
    # With WIDEN_BP the per-worker copies start 2 MB into the workspace, so
    # that the small calls that follow (whose own buffers sit at its start)
    # do not land on lines another core left modified.
    comptime SKIP = (1 << 19) if WIDEN_BP else 0
    var scratch = Scratch((max(1, nw * per) + SKIP) * 4)
    var base = scratch.ptr.unsafe_bitcast[Float32]() + SKIP

    def worker(wid: Int) {imm c_view, imm a_view, imm b_view, imm m, imm n, imm k, imm vecs, imm nw, imm rows_per, imm per, imm a_len, imm base, imm band}:
        var j0 = min(n, ((wid * vecs) // nw) * NELTS)
        var j1 = min(n, (((wid + 1) * vecs) // nw) * NELTS)
        if j1 <= j0:
            return
        var w = j1 - j0
        var ap = base + wid * per
        var cp = ap + a_len
        var bpp = cp + (m * band + 15) // 16 * 16
        _widen_a_into(a_view, 0, m, ap)
        var cw = Tile(cp, m, w, w)
        for pc in range(0, k, KC):
            var kc = min(KC, k - pc)
            var ak = Tile((ap + pc).as_imm(), m, kc, k)
            comptime if WIDEN_BP:
                for q in range(kc):
                    var src = b_view.addr(pc + q, j0)
                    var dst = bpp + q * w
                    var j = 0
                    while j + NELTS <= w:
                        (dst + j).unsafe_store((src + j).unsafe_load[width=NELTS]().cast[CDT]())
                        j += NELTS
                    while j < w:
                        dst[j] = src[j].cast[CDT]()
                        j += 1
                var bkw = Tile(bpp.as_imm(), kc, w, w)
                comptime for t in range(1, MRMAX + 1):
                    if rows_per == t:
                        comptime NV = _nv[t, ACCS]()
                        if pc == 0:
                            _kb_panel[CDT, t, NV, NELTS, False, PFD, PFD2](
                                cw, ak, bkw, rows_per, bpp
                            )
                        else:
                            _kb_panel[CDT, t, NV, NELTS, True, PFD, PFD2](
                                cw, ak, bkw, rows_per, bpp
                            )
                continue
            var bk = Tile(b_view.addr(pc, j0), kc, w, b_view.stride)
            comptime for t in range(1, MRMAX + 1):
                if rows_per == t:
                    comptime NV = _nv[t, ACCS]()
                    if pc == 0:
                        _kb_panel[CDT, t, NV, NELTS, False, PFD, PFD2, BDT=dtype, CPY=CPY > 0](
                            cw, ak, bk, rows_per, bpp
                        )
                    else:
                        _kb_panel[CDT, t, NV, NELTS, True, PFD, PFD2, BDT=dtype, CPY=CPY > 0](
                            cw, ak, bk, rows_per, bpp
                        )
        for r in range(m):
            var s = cp + r * w
            var d = c_view.row(r) + j0
            var j = 0
            while j + NELTS <= w:
                (d + j).unsafe_store((s + j).unsafe_load[width=NELTS]().cast[dtype]())
                j += NELTS
            while j < w:
                d[j] = s[j].cast[dtype]()
                j += 1

    fork_join(worker, nw)
    scratch.release()
