"""K-split GEMM for small M x N with a deep K."""

from matmul.cpu_cache import l2_cache_size
from matmul.fork_join import fork_join
from matmul.matrix import Matrix
from matmul.microkernel import compute_dtype
from matmul.nopack import _nopack_rows, _widen_a_into
from matmul.tile import Tile
from matmul.workspace import Scratch
from std.math import ceildiv
from std.memory import stack_allocation
from std.sys import num_physical_cores, simd_width_of, size_of


@always_inline
def _ksplit_slice[
    dtype: DType, cdtype: DType, MR: Int, NR_VECS: Int, NELTS: Int,
    c_org: MutOrigin, a_org: ImmOrigin, b_org: ImmOrigin,
](c: Tile[dtype, c_org], a: Tile[dtype, a_org], b: Tile[dtype, b_org]):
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
    (1.44 MB) 1.33x, 1000x128x10000 (1.28 MB) 1.2x."""
    comptime elem = size_of[Scalar[dtype]]()
    comptime VW = NR_VECS * NELTS
    var l2 = l2_cache_size()
    var bytes = b.rows * b.cols * elem
    if a.rows > MR and l2 > 0 and 2 * bytes > l2:
        var cw = max(VW, (l2 // (2 * b.rows * elem)) // VW * VW)
        var nc = ceildiv(b.cols, cw)
        var kp = max(64, (l2 // (2 * b.cols * elem)) // 64 * 64)
        var np = ceildiv(b.rows, kp)
        if (np - 1) * 2 * b.cols < (nc - 1) * b.rows:
            for p0 in range(0, b.rows, kp):
                var kw = min(kp, b.rows - p0)
                var ap = Tile[dtype, a_org](a.ptr + p0, a.rows, kw, a.stride)
                var bq = Tile[dtype, b_org](b.addr(p0, 0), kw, b.cols, b.stride)
                if p0 == 0:
                    _ksplit_piece[dtype, cdtype, MR, NR_VECS, NELTS](c, ap, bq)
                else:
                    _ksplit_piece[dtype, cdtype, MR, NR_VECS, NELTS, ACC=True](c, ap, bq)
            return
    _ksplit_piece[dtype, cdtype, MR, NR_VECS, NELTS](c, a, b)


@always_inline
def _ksplit_piece[
    dtype: DType, cdtype: DType, MR: Int, NR_VECS: Int, NELTS: Int,
    c_org: MutOrigin, a_org: ImmOrigin, b_org: ImmOrigin, ACC: Bool = False,
](c: Tile[dtype, c_org], a: Tile[dtype, a_org], b: Tile[dtype, b_org]):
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
        for i in range(0, a.rows, MR):
            var r = min(MR, a.rows - i)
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
    var scratch = Scratch(max(1, (nw - 1) * mn) * size_of[Scalar[dtype]]())
    var parts = scratch.ptr.unsafe_bitcast[Scalar[dtype]]()

    def worker(wid: Int) {imm c_view, imm a_view, imm b_view, imm parts, imm m, imm n, imm k, imm nw, imm mn}:
        # K slices on 64-element boundaries so each A row slice starts on a
        # cache line when A's rows do.
        var steps = ceildiv(k, 64)
        var k0 = min(k, ((wid * steps) // nw) * 64)
        var k1 = min(k, (((wid + 1) * steps) // nw) * 64)
        var aw = Tile(a_view.ptr + k0, m, k1 - k0, a_view.stride)
        var bw = Tile(b_view.addr(k0, 0), k1 - k0, n, b_view.stride)
        if wid == 0:
            _ksplit_slice[dtype, CDT, MR, NR_VECS, NELTS](c_view, aw, bw)
        else:
            _ksplit_slice[dtype, CDT, MR, NR_VECS, NELTS](
                Tile(parts + (wid - 1) * mn, m, n, n), aw, bw
            )

    fork_join(worker, nw)

    # Sum the partials into C row by row (C is m x n with stride n).
    for w in range(1, nw):
        var src = parts + (w - 1) * mn
        var e = 0
        while e + NELTS <= mn:
            var v = (c_view.ptr + e).unsafe_load[width=NELTS]()
            (c_view.ptr + e).unsafe_store(v + (src + e).unsafe_load[width=NELTS]())
            e += NELTS
        while e < mn:
            c_view.ptr[e] = c_view.ptr[e] + src[e]
            e += 1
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
    # The B slice, widened (kw x n, dense).
    var bsrc = Tile(b_view.addr(k0, 0), kw, n, b_view.stride)
    _widen_rows(bsrc, 0, kw, bp)
    var asrc = Tile(a_view.ptr + k0, m, kw, a_view.stride)
    var ct = Tile(cp, m, n, n)
    var bt = Tile(bp.as_imm(), kw, n, n)
    # One or two columns past a whole vector (N = 65) would cost the
    # tile a full masked vector per row and K step: they go through dot
    # products of each widened A row against a K-contiguous copy of the
    # tail column instead (f16 3106x65x8172 ran at the speed of N = 80).
    var tail = n % NELTS
    comptime TAIL_ELEMS = 8192
    if not (n > NELTS and 1 <= tail <= 2 and tail * kw <= TAIL_ELEMS):
        tail = 0
    var nm = n - tail
    var tc = stack_allocation[TAIL_ELEMS, Float32, alignment=64]()
    for t in range(tail):
        for p in range(kw):
            tc[t * kw + p] = bp[p * n + nm + t]
    var cm = Tile(cp, m, nm, n)
    var bm = Tile(bp.as_imm(), kw, nm, n)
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
    dtype: DType, MR: Int, NR_VECS: Int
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
    var b_len = (kp * n + 15) // 16 * 16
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
                _widen_ksplit_piece[MR, NR_VECS, False](a_view, b_view, cp, bp, ap, m, n, p0, kw)
            else:
                _widen_ksplit_piece[MR, NR_VECS, True](a_view, b_view, cp, bp, ap, m, n, p0, kw)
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
