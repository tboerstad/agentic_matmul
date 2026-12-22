"""K-split GEMM for small M x N with a deep K."""

from matmul.cpu_cache import l2_cache_size
from matmul.fork_join import fork_join, pool_warm_peek
from matmul.matrix import Matrix
from matmul.microkernel import RegisterTile, compute_dtype, load_a_col, load_b_row
from matmul.nopack import _nopack_block, _nopack_rows, _widen_a_into, _widen_rows_lined
from matmul.tile import Tile
from matmul.workspace import Scratch
from std.math import ceildiv
from std.memory import stack_allocation
from std.sys import num_physical_cores, simd_width_of, size_of


# Rows of C from which `_ksplit_piece` copies a B slice with unaligned rows.
comptime _ALIGN_ROWS = 192
# Most tail columns `_widen_fused_block` takes (N = 4 vectors + 2).
comptime _FUSE_TMAX = 2


@no_inline
def _widen_fused_block[
    dtype: DType, R: Int, NR_VECS: Int, NELTS: Int, ACC: Bool,
    a_org: ImmOrigin, b_org: ImmOrigin,
](
    c: Tile[DType.float32, MutUntrackedOrigin],
    a: Tile[dtype, a_org],
    b: Tile[DType.float32, b_org],
    bt: Pointer[Float32, MutUntrackedOrigin],
    tail: Int,
    i: Int,
    ws: Pointer[Float32, MutUntrackedOrigin],
):
    """Rows [i, i+R) of the f32 partial C from A stored narrower (f16,
    bf16): its first NR columns on the register tile and its last `tail`
    columns (K-contiguous in bt, tail x K) as dot products, in one pass
    over K with A widened on the way.

    K is walked in chunks of two vectors. Each chunk of the R rows of A is
    widened into a buffer of R x 2 vectors that stays in L1 (at ws, behind
    the tail sums); the tile broadcasts from it, and the same vectors are
    then multiplied into each row's tail sums, which live in memory (tail x
    R x 2 vectors at ws: one load, FMA and store per vector and chunk).
    Widening the whole R x K block first wrote and read back 49 KB per row
    block at K = 2043, past the L1. The tail sums are the same two chains
    per row, final reduction and scalar remainder as the separate dot
    products of `_widen_ksplit_piece`, and the tile sees the same operands
    in the same K order, so C is bit for bit what that path gives."""
    comptime CDT = DType.float32
    comptime CH = 2 * NELTS
    comptime KU = 4 if R <= 6 else 1
    var k = a.cols
    var nm = c.cols - tail
    var tile = RegisterTile[CDT, R, NR_VECS, NELTS]()
    comptime if ACC:
        tile.load(c.sub(i, 0))
    for e in range(tail * R * 2):
        (ws + e * NELTS).unsafe_store(SIMD[CDT, NELTS](0))
    var wa = ws + _FUSE_TMAX * R * CH
    var kc = k - k % CH
    var p0 = 0
    while p0 < kc:
        comptime for r in range(R):
            comptime for u in range(2):
                (wa + r * CH + u * NELTS).unsafe_store(
                    a.addr(i + r, p0 + u * NELTS).unsafe_load[width=NELTS]().cast[CDT]()
                )
        var u0 = 0
        while u0 < CH:
            comptime for z in range(KU):
                tile.rank1_update(
                    load_a_col[R, CDT]((wa + u0 + z).as_imm(), CH),
                    load_b_row[NR_VECS, NELTS, CDT](b.addr(p0 + u0 + z, 0)),
                )
            u0 += KU
        for t in range(tail):
            var tb = bt + t * k + p0
            comptime for u in range(2):
                var tv = (tb + u * NELTS).unsafe_load[width=NELTS]()
                comptime for r in range(R):
                    var sp = ws + ((t * R + r) * 2 + u) * NELTS
                    sp.unsafe_store(
                        (wa + r * CH + u * NELTS).unsafe_load[width=NELTS]().fma(
                            tv, sp.unsafe_load[width=NELTS]()
                        )
                    )
        p0 += CH
    for p in range(kc, k):
        tile.rank1_update(
            load_a_col[R, CDT](a.addr(i, p), a.stride),
            load_b_row[NR_VECS, NELTS, CDT](b.addr(p, 0)),
        )
    tile.store(c.sub(i, 0))
    for t in range(tail):
        var tb = bt + t * k
        for r in range(R):
            var sp = ws + (t * R + r) * 2 * NELTS
            var acc = (
                sp.unsafe_load[width=NELTS]() + (sp + NELTS).unsafe_load[width=NELTS]()
            ).reduce_add()
            var ar = a.addr(i + r, 0)
            for p in range(kc, k):
                acc += ar[p].cast[CDT]() * tb[p]
            comptime if ACC:
                acc += c.addr(i + r, nm + t)[]
            c.addr(i + r, nm + t)[] = acc


@always_inline
def _ksplit_slice[
    dtype: DType, cdtype: DType, MR: Int, NR_VECS: Int, NELTS: Int,
    c_org: MutOrigin, a_org: ImmOrigin, b_org: ImmOrigin,
](
    c: Tile[dtype, c_org], a: Tile[dtype, a_org], b: Tile[dtype, b_org],
    bpk: Pointer[Scalar[dtype], MutUntrackedOrigin], ev: Bool = True,
):
    """One worker's K slice, in K pieces when the slice outgrows half the L2.

    With many row blocks and a slice past the L2, every block would stream
    the slice from L3 again. Column chunks (below) keep the slice's columns
    in the L2 but read A again per chunk; K pieces of at most half the L2
    read and write C again per piece. Pieces are taken when that costs less:
    on one core f32 3106x65x8172 has a 2.1 MB slice, and two column chunks
    (64 + 1) read its 100 MB A twice from memory. A slice between half and
    all of the L2 already thrashed it once A's rows and C joined it: f32
    1000x176x10000 (1.76 MB per core) ran at 200 GFLOPS, 1.64-1.71x in
    pieces, 1000x96x20000 1.78-1.86x, 577x98x19836 1.72-1.77x, 1000x120x12000
    (1.44 MB) 1.33x, 1000x128x10000 (1.28 MB) 1.2x. A slice of one tile width
    (N <= 64 in f32) has no column chunks to take, and used to sweep its
    half to whole L2 of B once per row block: in pieces 1000x64x20000 (1.28
    MB per core) 1.13x, 1000x64x26000 1.28x, 1000x64x32000 1.5-1.6x,
    400x48x36000 1.56x; on one core 3106x64x8172 1.57x, 1000x64x6500 1.33x,
    1000x64x5000 level."""
    comptime elem = size_of[Scalar[dtype]]()
    comptime VW = NR_VECS * NELTS
    var l2 = l2_cache_size()
    var bytes = b.rows * b.cols * elem
    if l2 > 0 and 2 * bytes > l2:
        if a.rows <= MR:
            # Keep partial C in L2 and walk B in short contiguous row strips so
            # large-B few-row calls stream sequentially across N. Narrow or
            # ragged N keeps the whole-K sweep: masked tail columns cost
            # more once per strip (4 rows, Emerald Rapids: f32 33 columns
            # 0.23x, 129 0.64x, 383 0.91x; 1027 columns 1.10x), and one to
            # three tail columns would sum their dot products per strip.
            var tail = b.cols % NELTS
            var strips = (tail == 0 and b.cols >= 128) or (tail > 3 and b.cols >= 1000)
            if strips and a.rows * b.cols * elem <= l2 // 2:
                var kp = 16 if elem == 4 else 8
                for p0 in range(0, b.rows, kp):
                    var kw = min(kp, b.rows - p0)
                    var ap = Tile[dtype, a_org](a.ptr + p0, a.rows, kw, a.stride)
                    var bq = Tile[dtype, b_org](b.addr(p0, 0), kw, b.cols, b.stride)
                    if p0 == 0:
                        _ksplit_piece[dtype, cdtype, MR, NR_VECS, NELTS](c, ap, bq, bpk, ev)
                    else:
                        _ksplit_piece[dtype, cdtype, MR, NR_VECS, NELTS, ACC=True](c, ap, bq, bpk, ev)
                return
        else:
            var cw = max(VW, (l2 // (2 * b.rows * elem)) // VW * VW)
            var nc = ceildiv(b.cols, cw)
            var kp = max(64, (l2 // (2 * b.cols * elem)) // 64 * 64)
            var np = ceildiv(b.rows, kp)
            # Not with one to three tail columns past a vector: their dot
            # products would be summed per piece (other bits), and f32
            # 300x49x20000 read 0.88x in pieces.
            var tail = b.cols % NELTS
            var dots = b.cols > NELTS and 1 <= tail <= 3
            if (nc == 1 and not dots) or (np - 1) * 2 * b.cols < (nc - 1) * b.rows:
                for p0 in range(0, b.rows, kp):
                    var kw = min(kp, b.rows - p0)
                    var ap = Tile[dtype, a_org](a.ptr + p0, a.rows, kw, a.stride)
                    var bq = Tile[dtype, b_org](b.addr(p0, 0), kw, b.cols, b.stride)
                    if p0 == 0:
                        _ksplit_piece[dtype, cdtype, MR, NR_VECS, NELTS](c, ap, bq, bpk, ev)
                    else:
                        _ksplit_piece[dtype, cdtype, MR, NR_VECS, NELTS, ACC=True](c, ap, bq, bpk, ev)
                return
    _ksplit_piece[dtype, cdtype, MR, NR_VECS, NELTS](c, a, b, bpk, ev)


@always_inline
def _ksplit_piece[
    dtype: DType, cdtype: DType, MR: Int, NR_VECS: Int, NELTS: Int,
    c_org: MutOrigin, a_org: ImmOrigin, b_org: ImmOrigin, ACC: Bool = False,
](
    c: Tile[dtype, c_org], a: Tile[dtype, a_org], b: Tile[dtype, b_org],
    bpk: Pointer[Scalar[dtype], MutUntrackedOrigin], ev: Bool = True,
):
    """`_ksplit_run` over B as it is, or over a copy of the slice whose rows
    start on a cache line.

    B rows that do not start on a cache line (N = 65: a row every 260
    bytes) make most of the tile's four B loads per K step straddle two
    lines. From _ALIGN_ROWS rows of C a slice of at most half the L2 is
    first copied to bpk with every row on a line (the row stride rounded up
    to whole vectors). The copy costs about two tile passes over the slice
    (f32 6x65x8172 0.44x, 64x65x4096 0.94x with it), and from there it pays:
    128x65x4096 1.02x, 300x65x8000 1.05-1.07x, 3106x65x8172 1.10-1.16x
    (1.08-1.10x on one core), 1000x65x12000 1.08-1.12x."""
    comptime elem = size_of[Scalar[dtype]]()
    comptime if dtype == cdtype:
        var l2 = l2_cache_size()
        if (
            a.rows >= _ALIGN_ROWS and b.cols >= NELTS
            and (b.stride * elem % 64 != 0 or Int(b.ptr) % 64 != 0)
            and (l2 <= 0 or 2 * b.rows * b.cols * elem <= l2)
        ):
            var ns = (b.cols + NELTS - 1) // NELTS * NELTS
            var last = b.cols - NELTS
            for p in range(b.rows):
                var src = b.addr(p, 0)
                var dst = bpk + p * ns
                var j = 0
                while j + NELTS <= b.cols:
                    (dst + j).unsafe_store((src + j).unsafe_load[width=NELTS]())
                    j += NELTS
                # The row's last columns, as one vector that ends with it.
                (dst + last).unsafe_store((src + last).unsafe_load[width=NELTS]())
            _ksplit_run[dtype, cdtype, MR, NR_VECS, NELTS, ACC=ACC](
                c, a, Tile(bpk.as_imm(), b.rows, b.cols, ns), ev
            )
            return
    _ksplit_run[dtype, cdtype, MR, NR_VECS, NELTS, ACC=ACC](c, a, b, ev)


@always_inline
def _even_blocks[dtype: DType, MR: Int, NR_VECS: Int, NELTS: Int](m: Int, n: Int) -> Bool:
    """Whether `_ksplit_run` cuts m rows over n whole-vector columns into
    even blocks of 6-9 rows on a three-vector tile (`_ksplit_even`) instead
    of blocks of MR = 6 rows on the four-vector one. f32 on 32 registers
    only, under _ALIGN_ROWS rows (measured there; from it the slice is
    copied and the 6x4 tile keeps its unrolled K loop).

    The 6x4 tile loads four B vectors per 24 FMAs and leaves m % 6 rows to
    a short block that streams the slice once more (7 rows: 6 + 1). A 9x3
    tile loads three per 27, and when the columns are a multiple of three
    vectors (or fewer than four) both run without a narrower last tile.
    Emerald Rapids, 4 cores, K = 7562, in one binary against the 6x4
    blocks: N = 85 (6 vectors) 7 rows 1.36x, 8 1.31x, 13 1.21x, 14 1.13x,
    16 1.07x, 18 1.06x, 19 1.14x, 25 1.17x, 27 1.11x, 32 1.10x, 36 1.05x,
    50 1.08x, 64-150 1.03-1.05x (10, 12, 24, 30 rows level: 10-12 keep the
    6x4 blocks); N = 96 1.07-1.08x at 18 rows, 1.05x at 100; N = 144 (9 vectors)
    14-27 rows 1.04-1.09x; N = 36-48 8-150 rows 1.10-1.30x. On five
    vectors (N = 80) only where a 1-2 row block goes away (7 rows 1.28x, 8
    1.18x, 13 1.13x, 14 1.07x, 19 1.10x, 20 1.07x, 25 1.08x; 16-150 rows
    otherwise 0.98-1.03x). Other widths lost from 15 rows (N = 64 0.84x,
    112 0.93-0.98x, 128 0.92x, 160 0.93x, 200 0.87x), but 7-9 rows as one
    block won on all but whole 4-vector tiles (N = 70 1.25x, 100 1.15x,
    112 1.09-1.16x, 160-200 1.07x; N = 64 0.92x, 128 level). Same K order
    per element: C is bit for bit the same."""
    comptime if not (
        dtype == DType.float32 and NELTS == 16 and MR == 6 and NR_VECS == 4
    ):
        return False
    if m < 7 or (10 <= m <= 12) or m >= _ALIGN_ROWS:
        return False
    var nv = ceildiv(n, NELTS)
    return (
        nv <= 3 or nv == 6 or nv == 9
        or (m <= 9 and nv % 4 != 0)
        or (nv == 5 and m <= 26 and 1 <= m % 6 <= 2)
    )


@always_inline
def _ksplit_even[
    dtype: DType, cdtype: DType, NELTS: Int,
    c_org: MutOrigin, a_org: ImmOrigin, b_org: ImmOrigin, ACC: Bool = False,
](c: Tile[dtype, c_org], a: Tile[dtype, a_org], b: Tile[dtype, b_org], i: Int, r: Int):
    """Rows [i, i+r) of C, 6 <= r <= 9, on an r x 3-vector tile."""
    comptime for t in range(6, 10):
        if r == t:
            _nopack_block[dtype, cdtype, t, 3, NELTS, ACC=ACC](c, a, b, i)


@always_inline
def _ksplit_run[
    dtype: DType, cdtype: DType, MR: Int, NR_VECS: Int, NELTS: Int,
    c_org: MutOrigin, a_org: ImmOrigin, b_org: ImmOrigin, ACC: Bool = False,
](c: Tile[dtype, c_org], a: Tile[dtype, a_org], b: Tile[dtype, b_org], ev: Bool = True):
    """All of C over a K range of A and B (added into C when ACC).

    Every MR-row block streams the slice of B. With more than one row block
    and a slice past the L2, the blocks would each fetch it again from L3
    (f32 10x943x4156: a 3.9 MB slice per core, imm twice), so the slice is
    walked in column chunks of at most half the L2, all row blocks per chunk:
    10x943x4156 1.29x, 16x943x4156 1.5x, 24x300x8000 1.56x. Chunking slices
    between half and all of the L2 lost on N = 256 (32x256x8000 0.94x)."""
    comptime elem = size_of[Scalar[dtype]]()
    # One to three columns past a whole vector (N = 65, 33, 129) would cost
    # the register tile a full masked vector per row and K step for them:
    # f32 3106x65x8172 ran at the speed of N = 80. They go instead through
    # dot products over K, each A row against a K-contiguous copy of the
    # tail column, right after the tile has brought that row block's A rows
    # into the cache. From four tail columns the dot products cost as much
    # as the masked vector (f32 18x68x7562, 64x72x8000 level or 0.95x).
    var tail = b.cols % NELTS
    comptime TAIL_BYTES = 32768
    comptime TMAX = 3
    if (
        b.cols > NELTS and 1 <= tail <= TMAX
        and tail * b.rows * elem <= TAIL_BYTES
        and (l2_cache_size() <= 0 or b.rows * b.cols * elem <= l2_cache_size())
    ):
        var kw = b.rows
        var nm = b.cols - tail
        var bt = stack_allocation[TAIL_BYTES // elem, Scalar[dtype], alignment=64]()
        for t in range(tail):
            for p in range(kw):
                bt[t * kw + p] = b.addr(p, nm + t)[]
        var cm = Tile[dtype, c_org](c.ptr, c.rows, nm, c.stride)
        var bm = Tile[dtype, b_org](b.ptr, b.rows, nm, b.stride)
        var even = ev and _even_blocks[dtype, MR, NR_VECS, NELTS](a.rows, nm)
        var nb = ceildiv(a.rows, 9 if even else MR)
        for bi in range(nb):
            var i = bi * MR
            var r = min(MR, a.rows - i)
            if even:
                i = (bi * a.rows) // nb
                r = ((bi + 1) * a.rows) // nb - i
                _ksplit_even[dtype, cdtype, NELTS, ACC=ACC](cm, a, bm, i, r)
            else:
                _nopack_rows[dtype, cdtype, MR, NR_VECS, NELTS, ACC=ACC](cm, a, bm, i, r)
            for ri in range(r):
                var ar = a.addr(i + ri, 0)
                for t in range(tail):
                    var bp = bt + t * kw
                    var s0 = SIMD[cdtype, NELTS](0)
                    var s1 = SIMD[cdtype, NELTS](0)
                    var p = 0
                    while p + 2 * NELTS <= kw:
                        s0 = (ar + p).unsafe_load[width=NELTS]().cast[cdtype]().fma(
                            (bp + p).unsafe_load[width=NELTS]().cast[cdtype](), s0
                        )
                        s1 = (ar + p + NELTS).unsafe_load[width=NELTS]().cast[cdtype]().fma(
                            (bp + p + NELTS).unsafe_load[width=NELTS]().cast[cdtype](), s1
                        )
                        p += 2 * NELTS
                    var acc = (s0 + s1).reduce_add()
                    while p < kw:
                        acc += ar[p].cast[cdtype]() * bp[p].cast[cdtype]()
                        p += 1
                    comptime if ACC:
                        acc += c.addr(i + ri, nm + t)[].cast[cdtype]()
                    c.addr(i + ri, nm + t)[] = acc.cast[dtype]()
        return
    if ev and _even_blocks[dtype, MR, NR_VECS, NELTS](a.rows, b.cols) and (
        l2_cache_size() <= 0 or b.rows * b.cols * elem <= l2_cache_size()
    ):
        var nb = ceildiv(a.rows, 9)
        for bi in range(nb):
            var i = (bi * a.rows) // nb
            _ksplit_even[dtype, cdtype, NELTS, ACC=ACC](
                c, a, b, i, ((bi + 1) * a.rows) // nb - i
            )
        return
    var cw = b.cols
    if a.rows > MR:
        comptime VW = NR_VECS * NELTS
        var l2 = l2_cache_size()
        if l2 > 0 and b.rows * b.cols * elem > l2:
            cw = max(VW, (l2 // (2 * b.rows * elem)) // VW * VW)
    for j0 in range(0, b.cols, cw):
        var w = min(cw, b.cols - j0)
        var cc = Tile[dtype, c_org](c.ptr + j0, c.rows, w, c.stride)
        var bc = Tile[dtype, b_org](b.ptr + j0, b.rows, w, b.stride)
        for i in range(0, a.rows, MR):
            _nopack_rows[dtype, cdtype, MR, NR_VECS, NELTS, ACC=ACC](
                cc, a, bc, i, min(MR, a.rows - i)
            )


def ksplit_gemm[
    dtype: DType, MR: Int, NR_VECS: Int
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype]):
    """C = A * B with K split across the cores. Each worker runs the no-pack
    register tile over its K slice into a private partial C (worker 0
    straight into C), then the partials are summed into C.

    The M-parallel no-pack kernel gives each core a few rows, and every
    MR-row block of those rows streams all of B again: on f64 64x64x4096
    (B is 2 MB) each core read B three times from L3 and ran at half of
    MKL. Split by K, each core streams only its quarter of B, which stays in
    its L2 across the row blocks, and the partial sums cost M x N adds per
    extra core. For storage dtypes that compute natively (f32, f64): the
    partials are kept in the storage dtype."""
    comptime CDT = compute_dtype[dtype]()
    comptime assert CDT == dtype, "ksplit_gemm keeps partials in the storage dtype"
    comptime NELTS = simd_width_of[CDT]()
    var c_view = c.noalias_view()
    var a_view = a.noalias_view()
    var b_view = b.noalias_view()
    var m = a_view.rows
    var n = c_view.cols
    var k = a_view.cols
    # At most one worker per 64-deep slice, so every worker (worker 0 above
    # all, which writes C itself) owns a nonempty slice.
    var nw = max(1, min(num_physical_cores(), ceildiv(k, 64)))
    var mn = m * n
    # The partials, then per worker room for its B slice with aligned rows
    # (`_ksplit_piece`), each a whole number of cache lines.
    var steps = ceildiv(k, 64)
    var p_len = (max(1, (nw - 1) * mn) + NELTS - 1) // NELTS * NELTS
    var b_len = 0
    if m >= _ALIGN_ROWS:
        # Only a slice or K piece of at most half the L2 is copied.
        var b_rows = ceildiv(steps, nw) * 64
        var l2 = l2_cache_size()
        if l2 > 0:
            b_rows = min(b_rows, l2 // (2 * n * size_of[Scalar[dtype]]()))
        b_len = b_rows * ((n + NELTS - 1) // NELTS * NELTS)
    var scratch = Scratch((p_len + nw * b_len) * size_of[Scalar[dtype]]())
    var parts = scratch.ptr.unsafe_bitcast[Scalar[dtype]]()
    var bpks = parts + p_len

    # Even 9-row blocks on a warm pool only: one call per 20 ms read 0.95x
    # on f32 18x85x7562 (B from DRAM). Asked only where they would run.
    var ev = (
        _even_blocks[dtype, MR, NR_VECS, NELTS](m, n)
        or _even_blocks[dtype, MR, NR_VECS, NELTS](m, n - n % NELTS)
    ) and pool_warm_peek()

    def worker(wid: Int) {imm c_view, imm a_view, imm b_view, imm parts, imm m, imm n, imm k, imm nw, imm mn, imm bpks, imm b_len, imm steps, imm ev}:
        # K slices on 64-element boundaries so each A row slice starts on a
        # cache line when A's rows do.
        var k0 = min(k, ((wid * steps) // nw) * 64)
        var k1 = min(k, (((wid + 1) * steps) // nw) * 64)
        var aw = Tile(a_view.ptr + k0, m, k1 - k0, a_view.stride)
        var bw = Tile(b_view.addr(k0, 0), k1 - k0, n, b_view.stride)
        if wid == 0:
            _ksplit_slice[dtype, CDT, MR, NR_VECS, NELTS](
                c_view, aw, bw, bpks + wid * b_len, ev
            )
        else:
            _ksplit_slice[dtype, CDT, MR, NR_VECS, NELTS](
                Tile(parts + (wid - 1) * mn, m, n, n), aw, bw, bpks + wid * b_len, ev
            )

    fork_join(worker, nw)

    # C += the partials, in worker order for each element; from 64K
    # elements of C the cores share the sum in whole cache lines (one core
    # reading every partial took 2.5% of f32 3106x65x8172).
    var lines = ceildiv(mn, NELTS)
    var rw = nw if mn >= (1 << 16) else 1

    def reduce(rid: Int) {imm c_view, imm parts, imm mn, imm nw, imm lines, imm rw}:
        var e = ((rid * lines) // rw) * NELTS
        var hi = min(mn, (((rid + 1) * lines) // rw) * NELTS)
        while e + NELTS <= hi:
            var v = (c_view.ptr + e).unsafe_load[width=NELTS]()
            for w in range(1, nw):
                v += (parts + (w - 1) * mn + e).unsafe_load[width=NELTS]()
            (c_view.ptr + e).unsafe_store(v)
            e += NELTS
        while e < hi:
            var sv = c_view.ptr[e]
            for w in range(1, nw):
                sv += parts[(w - 1) * mn + e]
            c_view.ptr[e] = sv
            e += 1

    if rw == 1:
        reduce(0)
    else:
        fork_join(reduce, rw)
    scratch.release()


@always_inline
def _widen_rows[
    src_dt: DType, s_org: ImmOrigin
](
    src: Tile[src_dt, s_org],
    r0: Int,
    rows: Int,
    dst: Pointer[Float32, MutUntrackedOrigin],
):
    """Rows [r0, r0+rows) of src, widened to f32 into a dense rows x cols
    buffer at dst."""
    _widen_a_into(src, r0, rows, dst)


@always_inline
def _widen_ksplit_piece[
    MR: Int, NR_VECS: Int, ACC: Bool, dtype: DType, a_org: ImmOrigin, b_org: ImmOrigin,
    ALW: Bool = True,
](
    a_view: Tile[dtype, a_org],
    b_view: Tile[dtype, b_org],
    cp: Pointer[Float32, MutUntrackedOrigin],
    bp: Pointer[Float32, MutUntrackedOrigin],
    ap: Pointer[Float32, MutUntrackedOrigin],
    m: Int,
    n: Int,
    k0: Int,
    kw: Int,
):
    """`widen_ksplit_gemm`'s work over K rows [k0, k0+kw): the f32 partial
    at cp (m x n) gets A's columns times B's rows there, added in when ACC."""
    comptime CDT = DType.float32
    comptime NELTS = simd_width_of[CDT]()
    comptime NR = NR_VECS * NELTS
    comptime TAIL_ELEMS = 8192
    var tc = stack_allocation[TAIL_ELEMS, Float32, alignment=64]()
    if NR <= n <= NR + _FUSE_TMAX and (n - NR) * kw <= TAIL_ELEMS:
        # N of one tile width plus at most two columns (f16
        # 3106x65x8172 1.22-1.27x, 1.3x on one core; 3106x64x8172 1.10x,
        # 300x66x8000 1.14x, 18x65x8172 1.11x, 64x66x4096 1.09x): B's
        # first NR columns are widened to rows of NR, each on a cache
        # line (N = 65 as dense rows of 65 put most B loads across two
        # lines), the tail columns to K-contiguous runs, and A is
        # widened inside the tile loop (`_widen_fused_block`).
        var ft = n - NR
        var ws = stack_allocation[
            (_FUSE_TMAX + 1) * MR * 2 * NELTS, Float32, alignment=64
        ]()
        for p in range(kw):
            var src = b_view.addr(k0 + p, 0)
            comptime for v in range(NR_VECS):
                (bp + p * NR + v * NELTS).unsafe_store(
                    (src + v * NELTS).unsafe_load[width=NELTS]().cast[CDT]()
                )
            for t in range(ft):
                tc[t * kw + p] = src[NR + t].cast[CDT]()
        var af = Tile(a_view.ptr + k0, m, kw, a_view.stride)
        var cf = Tile(cp, m, n, n)
        var bf = Tile(bp.as_imm(), kw, NR, NR)
        for i in range(0, m, MR):
            var r = min(MR, m - i)
            comptime for t in range(1, MR + 1):
                if r == t:
                    _widen_fused_block[dtype, t, NR_VECS, NELTS, ACC](
                        cf, af, bf, tc, ft, i, ws
                    )
        return
    # The B slice, widened (kw x n, dense).
    var bsrc = Tile(b_view.addr(k0, 0), kw, n, b_view.stride)
    # Each row of the copy on a cache line (a row stride of whole vectors;
    # dense rows of N floats put most of the tile's B loads across two
    # lines). f16, Emerald Rapids, 4 cores, warm, in one binary against the
    # dense copy: 200x190x3000 1.11-1.15x, 300x85x8000 1.07-1.13x,
    # 400x100x8000 1.03-1.10x, 3106x85x8172 1.06-1.09x; 300x96x8000 (whole
    # vectors: the dense copy as before) level. Same values in the same
    # order: C is bit for bit the same.
    var bs = ((n + NELTS - 1) // NELTS * NELTS) if ALW else n
    if bs == n:
        _widen_rows(bsrc, 0, kw, bp)
    else:
        _widen_rows_lined(bsrc, kw, bp, bs)
    var asrc = Tile(a_view.ptr + k0, m, kw, a_view.stride)
    var ct = Tile(cp, m, n, n)
    var bt = Tile(bp.as_imm(), kw, n, bs)
    # One or two columns past a whole vector (N = 65) would cost the
    # tile a full masked vector per row and K step: they go through dot
    # products of each widened A row against a K-contiguous copy of the
    # tail column instead (f16 3106x65x8172 ran at the speed of N = 80).
    var tail = n % NELTS
    if not (n > NELTS and 1 <= tail <= 2 and tail * kw <= TAIL_ELEMS):
        tail = 0
    var nm = n - tail
    for t in range(tail):
        for p in range(kw):
            tc[t * kw + p] = bp[p * bs + nm + t]
    var cm = Tile(cp, m, nm, n)
    var bm = Tile(bp.as_imm(), kw, nm, bs)
    for i in range(0, m, MR):
        var r = min(MR, m - i)
        _widen_rows(asrc, i, r, ap)
        var at = Tile(ap.as_imm().unsafe_offset(-i * kw), m, kw, kw)
        if tail == 0:
            _nopack_rows[CDT, CDT, MR, NR_VECS, NELTS, ACC=ACC](ct, at, bt, i, r)
            continue
        _nopack_rows[CDT, CDT, MR, NR_VECS, NELTS, ACC=ACC](cm, at, bm, i, r)
        for ri in range(r):
            var ar = ap + ri * kw
            for t in range(tail):
                var tb = tc + t * kw
                var s0 = SIMD[CDT, NELTS](0)
                var s1 = SIMD[CDT, NELTS](0)
                var p = 0
                while p + 2 * NELTS <= kw:
                    s0 = (ar + p).unsafe_load[width=NELTS]().fma(
                        (tb + p).unsafe_load[width=NELTS](), s0
                    )
                    s1 = (ar + p + NELTS).unsafe_load[width=NELTS]().fma(
                        (tb + p + NELTS).unsafe_load[width=NELTS](), s1
                    )
                    p += 2 * NELTS
                var acc = (s0 + s1).reduce_add()
                while p < kw:
                    acc += ar[p] * tb[p]
                    p += 1
                comptime if ACC:
                    acc += cp[(i + ri) * n + nm + t]
                cp[(i + ri) * n + nm + t] = acc


def widen_ksplit_gemm[
    dtype: DType, MR: Int, NR_VECS: Int, ALW: Bool = True
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype]):
    """`ksplit_gemm` for a storage dtype narrower than f32 (f16, bf16): each
    worker widens its K slice of B to f32 once, then widens A one MR-row
    block at a time into an L1-sized buffer and runs the f32 no-pack tile
    over it, into a private f32 partial C. The partials are summed in f32
    and narrowed into C once.

    For f16 on a thin N with many rows and a deep K, widening all of A to an
    f32 copy first (matmul/widen.mojo) writes and reads back twice A's bytes
    through memory: 3106x65x8172 spent a third of the call there. Here A is
    read once in f16 and the f32 copy of each block lives only in L1."""
    comptime CDT = DType.float32
    comptime NELTS = simd_width_of[CDT]()
    var c_view = c.noalias_view()
    var a_view = a.noalias_view()
    var b_view = b.noalias_view()
    var m = a_view.rows
    var n = c_view.cols
    var k = a_view.cols
    var nw = max(1, min(num_physical_cores(), ceildiv(k, 64)))
    var steps = ceildiv(k, 64)
    var kmax = ceildiv(steps, nw) * 64
    # A slice whose f32 copy outgrows three quarters of the L2 is widened and
    # run in K pieces of half the L2, each added into the worker's partial.
    var l2 = l2_cache_size()
    l2 = l2 if l2 > 0 else 2 * 1024 * 1024
    var kp = kmax
    if 4 * kmax * n * 4 > 3 * l2:
        kp = max(64, (l2 // (2 * n * 4)) // 64 * 64)
    var mn = m * n
    # Per worker: an f32 partial C (m x n), the f32 B slice (kmax x n), and
    # one f32 A block (MR x kmax), each rounded to a whole cache line.
    var c_len = (mn + 15) // 16 * 16
    var b_len = kp * ((n + 15) // 16 * 16)
    var a_len = (MR * kp + 15) // 16 * 16
    var per = c_len + b_len + a_len
    var scratch = Scratch(nw * per * 4)
    var base = scratch.ptr.unsafe_bitcast[Float32]()

    def worker(wid: Int) {imm a_view, imm b_view, imm base, imm m, imm n, imm k, imm nw, imm steps, imm per, imm c_len, imm b_len, imm kp}:
        var k0 = min(k, ((wid * steps) // nw) * 64)
        var k1 = min(k, (((wid + 1) * steps) // nw) * 64)
        var cp = base + wid * per
        var bp = cp + c_len
        var ap = bp + b_len
        var p0 = k0
        while p0 < k1:
            var kw = min(kp, k1 - p0)
            if p0 == k0:
                _widen_ksplit_piece[MR, NR_VECS, False, ALW=ALW](a_view, b_view, cp, bp, ap, m, n, p0, kw)
            else:
                _widen_ksplit_piece[MR, NR_VECS, True, ALW=ALW](a_view, b_view, cp, bp, ap, m, n, p0, kw)
            p0 += kw

    fork_join(worker, nw)

    # C = the sum of the partials, narrowed once; from 64K elements of C
    # the cores share the sum in whole cache lines (one core reading every
    # partial took ~5% of 3106x65x8172).
    comptime W = 16
    var lines = ceildiv(mn, W)
    var rw = nw if mn >= (1 << 16) else 1

    def reduce(rid: Int) {imm c_view, imm base, imm mn, imm nw, imm per, imm lines, imm rw}:
        var e = ((rid * lines) // rw) * W
        var hi = min(mn, (((rid + 1) * lines) // rw) * W)
        while e + W <= hi:
            var v = (base + e).unsafe_load[width=W]()
            for w in range(1, nw):
                v += (base + w * per + e).unsafe_load[width=W]()
            (c_view.ptr + e).unsafe_store(v.cast[dtype]())
            e += W
        while e < hi:
            var s = base[e]
            for w in range(1, nw):
                s += base[w * per + e]
            c_view.ptr[e] = s.cast[dtype]()
            e += 1

    if rw == 1:
        reduce(0)
    else:
        fork_join(reduce, rw)
    scratch.release()
