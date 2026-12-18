"""No-pack kernels: serial (tiny) and M-parallel thin-N / small box.

Both read A and B straight from source. For a tiny or cache-resident shape
the data already fits L1/L2, so explicit packing buys nothing and the packed
kernel's packing + thread-launch overhead would dominate. Both are the same
per-block routine, `_nopack_rows`; only the driver differs (a plain loop vs
`fork_join`), so they are bit-identical to each other and to the packed
paths.
"""

from matmul.fork_join import fork_join, pool_warm_peek
from matmul.matrix import Matrix
from matmul.microkernel import (
    RegisterTile,
    compute_dtype,
    load_a_col,
    load_b_row,
)
from matmul.tile import Tile
from matmul.workspace import Scratch
from std.memory import stack_allocation
from std.atomic import Atomic
from std.math import ceildiv
from std.sys import num_physical_cores, simd_width_of, size_of
from std.sys.intrinsics import masked_load, masked_store


@no_inline
def _nopack_block[
    dtype: DType, cdtype: DType, R: Int, NR_VECS: Int, NELTS: Int,
    c_org: MutOrigin, a_org: ImmOrigin, b_org: ImmOrigin, ACC: Bool = False, ADT: DType = dtype, BDT: DType = dtype,
](
    c: Tile[dtype, c_org],
    a: Tile[ADT, a_org],
    b: Tile[BDT, b_org],
    i: Int,
):
    """Rows [i, i+R) of C over its full NR-wide columns on an R-row register
    tile: each B-load is reused across the R rows.

    Kept out of line on purpose: inlining one instance per row count into
    `_nopack_rows` slowed small serial shapes with a ragged N by about 5%
    (50x50x50, 48x50x50 in f64). The last n % NR columns run on the same
    R-row tile with masked B loads (`_nopack_block_tail`)."""
    comptime NR = NR_VECS * NELTS
    var n = c.cols
    var k = a.cols
    var j = 0
    while j + NR <= n:
        var tile = RegisterTile[cdtype, R, NR_VECS, NELTS]()
        comptime if ACC:
            tile.load(c.sub(i, j))
        # Unrolled 4 K-steps for tiles of up to 6 rows (f32 3000x64x500
        # 1.10x, 100x255x512 1.07x). Taller tiles keep one step: the 10x2
        # tile spilled once unrolled (2048x100x200 0.71x). A runtime gate on
        # K here (skip the unroll below K = 32) cost f64 40% through codegen
        # alone (3000x64x500 0.63x), so every K takes the same loop.
        # f32 only: f64 read 1.02-1.04x and f16 0.82-0.85x on small shapes
        # (128^3, 33x47x51).
        comptime KU = 4 if (R <= 6 and ADT == DType.float32) else 1
        var k4 = k - k % KU
        for p0 in range(0, k4, KU):
            comptime for u in range(KU):
                tile.rank1_update(
                    load_a_col[R, cdtype](a.addr(i, p0 + u), a.stride),
                    load_b_row[NR_VECS, NELTS, cdtype](b.addr(p0 + u, j)),
                )
        for p in range(k4, k):
            tile.rank1_update(
                load_a_col[R, cdtype](a.addr(i, p), a.stride),
                load_b_row[NR_VECS, NELTS, cdtype](b.addr(p, j)),
            )
        tile.store(c.sub(i, j))
        j += NR
    if j < n:
        _nopack_block_tail[dtype, cdtype, R, NR_VECS, NELTS, ACC=ACC, ADT=ADT, BDT=BDT](c, a, b, i, j)


@no_inline
def _nopack_block_tail[
    dtype: DType, cdtype: DType, R: Int, NR_VECS: Int, NELTS: Int,
    c_org: MutOrigin, a_org: ImmOrigin, b_org: ImmOrigin, ACC: Bool = False, ADT: DType = dtype, BDT: DType = dtype,
](
    c: Tile[dtype, c_org],
    a: Tile[ADT, a_org],
    b: Tile[BDT, b_org],
    i: Int,
    j: Int,
):
    """The last n - j < NR columns of rows [i, i+R) on an R-row register
    tile of just the vectors they need, with B rows read through a lane
    mask. The columns used to run one C row at a time with a single
    accumulator chain (and scalar lanes for a ragged width), which made a
    thin ragged N crawl: f32 3000x30x3000 ran 13 GFLOPS against MKL's 421.
    Same K order per element as before, so the result is unchanged. Out of
    line so the full-tile loop in `_nopack_block` compiles exactly as it did
    without it (inlined, f64 sq128-sq300 lost 6-17%)."""
    var nv = (c.cols - j + NELTS - 1) // NELTS
    comptime for v in range(1, NR_VECS + 1):
        if nv == v:
            _masked_tail_tile[dtype, cdtype, R, v, NELTS, ACC=ACC, ADT=ADT, BDT=BDT](c, a, b, i, j)


@always_inline
def _masked_tail_tile[
    dtype: DType, cdtype: DType, R: Int, NV: Int, NELTS: Int,
    c_org: MutOrigin, a_org: ImmOrigin, b_org: ImmOrigin, ACC: Bool = False, ADT: DType = dtype, BDT: DType = dtype,
](
    c: Tile[dtype, c_org],
    a: Tile[ADT, a_org],
    b: Tile[BDT, b_org],
    i: Int,
    j: Int,
):
    """`_nopack_block_tail` on an R x NV-vector tile."""
    var cols = c.cols - j
    var k = a.cols
    var lane = SIMD[DType.int32, NELTS]()
    comptime for e in range(NELTS):
        lane[e] = Int32(e)
    var masks = Array[SIMD[DType.bool, NELTS], NV](uninitialized=True)
    comptime for nr in range(NV):
        masks[nr] = lane.lt(SIMD[DType.int32, NELTS](Int32(cols - nr * NELTS)))
    var tile = RegisterTile[cdtype, R, NV, NELTS]()
    comptime if ACC:
        tile.load_masked(c.sub(i, j), R, cols)
    for p in range(k):
        var bp = b.addr(p, j)
        var bv = Array[SIMD[cdtype, NELTS], NV](uninitialized=True)
        comptime for nr in range(NV):
            bv[nr] = masked_load[NELTS](
                bp + nr * NELTS, masks[nr], SIMD[BDT, NELTS](0)
            ).cast[cdtype]()
        tile.rank1_update(load_a_col[R, cdtype](a.addr(i, p), a.stride), bv)
    tile.store_masked_vec(c.sub(i, j), R, cols)


@always_inline
def _nopack_rows[
    dtype: DType, cdtype: DType, MR: Int, NR_VECS: Int, NELTS: Int,
    c_org: MutOrigin, a_org: ImmOrigin, b_org: ImmOrigin, ACC: Bool = False, ADT: DType = dtype, BDT: DType = dtype,
](
    c: Tile[dtype, c_org],
    a: Tile[ADT, a_org],
    b: Tile[BDT, b_org],
    i: Int,
    r: Int,
):
    """Rows [i, i+r) of C across the full N, reading A and B straight from
    source (widened on load to the compute dtype). A full MR-row block
    (r == MR) uses the comptime-unrolled MR tile; a tail block (r < MR) runs
    on an r-row tile of its own, so its rows still share each B-load and keep
    r independent accumulator chains per column vector."""
    if r == MR:
        _nopack_block[dtype, cdtype, MR, NR_VECS, NELTS, ACC=ACC, ADT=ADT, BDT=BDT](c, a, b, i)
    else:
        comptime for t in range(1, MR):
            if r == t:
                _nopack_block[dtype, cdtype, t, NR_VECS, NELTS, ACC=ACC, ADT=ADT, BDT=BDT](c, a, b, i)



@always_inline
def _widen_a_into[
    dtype: DType, a_org: ImmOrigin
](
    a: Tile[dtype, a_org],
    r0: Int,
    rows: Int,
    dst: Pointer[Float32, MutUntrackedOrigin],
):
    """Rows [r0, r0+rows) of A widened to f32 into a dense buffer at dst.
    For f16/bf16 no-pack tiles: gathering an f16 scalar and broadcasting it
    costs two ALU ops per row per K step on the FMA ports, where an f32
    broadcast from memory runs on a load port."""
    comptime W = 16
    var cols = a.cols
    # Rows stored back to back widen as one run, and a row's tail (or the
    # run's) goes through one masked load and store: at short rows the
    # scalar tail cost more than the vectors (K = 30: 14 of 30 elements per
    # row one at a time).
    var runs = rows
    var run_len = cols
    if a.stride == cols:
        runs = 1
        run_len = rows * cols
    var lane = SIMD[DType.int32, W]()
    comptime for e in range(W):
        lane[e] = Int32(e)
    for r in range(runs):
        var s = a.row(r0 + r)
        var d = dst + r * cols
        var j = 0
        while j + W <= run_len:
            (d + j).unsafe_store((s + j).unsafe_load[width=W]().cast[DType.float32]())
            j += W
        if j < run_len:
            var mask = lane.lt(SIMD[DType.int32, W](Int32(run_len - j)))
            masked_store[W](
                masked_load[W](s + j, mask, SIMD[dtype, W](0)).cast[DType.float32](),
                d + j,
                mask,
            )


@always_inline
def _serial_widened[
    dtype: DType, CDT: DType, MR: Int, NR_VECS: Int, NELTS: Int,
    WIDEN_B: Bool, c_org: MutOrigin, a_org: ImmOrigin, b_org: ImmOrigin,
    p_org: MutOrigin,
](
    c: Tile[dtype, c_org],
    a: Tile[dtype, a_org],
    b: Tile[dtype, b_org],
    buf: Pointer[Float32, p_org],
):
    """`serial_gemm`'s widened sweep over a buffer of m*k (+ k*n) floats."""
    var m = a.rows
    var k = a.cols
    var n = b.cols
    var ap = buf.unsafe_origin_cast[MutUntrackedOrigin]()
    _widen_a_into(a, 0, m, ap)
    var at = Tile(ap.as_imm(), m, k, k)
    comptime if WIDEN_B:
        var bp = ap + m * k
        _widen_a_into(b, 0, k, bp)
        var bt = Tile(bp.as_imm(), k, n, n)
        for i in range(0, m, MR):
            _nopack_rows[
                dtype, CDT, MR, NR_VECS, NELTS,
                ADT=DType.float32, BDT=DType.float32,
            ](c, at, bt, i, min(MR, m - i))
    else:
        for i in range(0, m, MR):
            _nopack_rows[dtype, CDT, MR, NR_VECS, NELTS, ADT=DType.float32](
                c, at, b, i, min(MR, m - i)
            )


def serial_gemm[
    dtype: DType, MR: Int, NR_VECS: Int, FAST: Bool = False,
    WIDEN: Bool = False, WIDEN_B: Bool = True,
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype]):
    """Serial register-tiled GEMM for tiny shapes (no threads, no packing).

    Below the dispatch's tiny cutoff the parallel kernels' fixed cost (thread
    launch + per-worker buffers + packing) dwarfs the compute, running
    10-100x slower than this plain serial loop. MR=6, NR_VECS=2 measured
    best."""
    comptime CDT = compute_dtype[dtype, FAST]()
    comptime NELTS = simd_width_of[CDT]()
    var c_view = c.noalias_view()
    var a_view = a.noalias_view()
    var b_view = b.noalias_view()
    var m = a_view.rows
    comptime if WIDEN:
        # f16 / bf16: widen A (and B) to f32 first, as `nopack_gemm` does,
        # so the tile broadcasts and loads f32. Copies up to 48 KB live on
        # the stack: taking the shared workspace right after another call
        # (its busy flag's line on another core) cost a few tenths of a
        # microsecond, as long as the smallest of these jobs take.
        var k = a_view.cols
        var n = b_view.cols
        var need = m * k + (k * n if WIDEN_B else 0)
        comptime STACK = 12288
        if need <= STACK:
            var stack = stack_allocation[STACK, Float32, alignment=64]()
            _serial_widened[dtype, CDT, MR, NR_VECS, NELTS, WIDEN_B](
                c_view, a_view, b_view, stack
            )
        else:
            var scratch = Scratch(need * 4)
            _serial_widened[dtype, CDT, MR, NR_VECS, NELTS, WIDEN_B](
                c_view, a_view, b_view, scratch.ptr.unsafe_bitcast[Float32]()
            )
            scratch.release()
        return
    for i in range(0, m, MR):
        _nopack_rows[dtype, CDT, MR, NR_VECS, NELTS](
            c_view, a_view, b_view, i, min(MR, m - i)
        )


# Below this M*N*K the row-band kernels run static bands (no stealing), and
# the caller's band is longer by the work it does before the helpers start.
comptime _STATIC_MNK = 1 << 21
# The caller's head start over the pool's helpers in f32 flops: the helpers
# start their items about 0.45 us after the caller starts its own (Emerald
# Rapids, 4 cores, warm pool).
comptime _HEAD_FLOPS = 80000


@always_inline
def _head_rows[dtype: DType, HEAD: Int](m: Int, n: Int, k: Int, nw: Int) -> Int:
    """Rows the caller's band gets on top of an even share so that every
    band ends together: the head start's worth of rows, less the share of
    them an even split would have given the caller anyway."""
    comptime H = HEAD // 2 if dtype == DType.float64 else HEAD
    if nw <= 1:
        return 0
    return min((H * (nw - 1)) // (2 * n * k * nw), m // 4)


@always_inline
def _band_lo(w: Int, m: Int, nw: Int, extra: Int) -> Int:
    """First row of band w of nw: band 0 holds `extra` rows more than the
    others. With extra == 0 these are the even bands of ceildiv(m, nw)."""
    if w <= 0:
        return 0
    return min(m, extra + w * ceildiv(m - extra, nw))


def nopack_gemm[
    dtype: DType, MR: Int, NR_VECS: Int, FAST: Bool = False, KC: Int = 0,
    WIDEN: Bool = False, WIDEN_B: Bool = True,
    STATIC_MNK: Int = _STATIC_MNK, HEAD: Int = _HEAD_FLOPS, SKIP: Int = 0,
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype]):
    """M-parallel register-tiled GEMM with NO packing.

    Built for two regimes the N-parallel packed kernel handles badly:

      * thin-N (small N, large M*K): the packed kernel parallelizes only over
        N, so a thin N starves the cores. Here the work is along M.
      * small M-dominant box whose B fits L2: the packed kernel's packing +
        per-worker buffers + launch overhead dwarfs the compute when the whole
        problem is cache-resident.

    Every core owns a band of ceildiv(M, workers) rows of C and sweeps the
    full N, reading A/B straight from source. The band runs in MR-row blocks
    and ends in one shorter block on its own register tile when MR does not
    divide it (sq256 on 4 cores: 64 rows as ten 6-row blocks and one 4-row
    block), so the cores carry equal rows. The workers start through `fork_join`, whose
    launch is about 5 us cheaper than `parallelize` (see fork_join.mojo):
    sq128 went from 21 to 15 us in f64."""
    comptime CDT = compute_dtype[dtype, FAST]()
    comptime NELTS = simd_width_of[CDT]()
    var c_view = c.noalias_view()
    var a_view = a.noalias_view()
    var b_view = b.noalias_view()
    var m = a_view.rows
    var num_workers = num_physical_cores()
    comptime if WIDEN and not WIDEN_B and KC == 0:
        # B read in f16 saves every worker its own f32 copy of B; on one
        # core there is one copy, and from 33 rows with that copy within
        # 1 MB it pays for itself (one core, Emerald Rapids: 133x71x30 1.2x,
        # 64x80x100 1.19x, 100x100x1000 1.24x, 110x200x300 1.25x,
        # 56x126x176 1.12x; a 2.6 MB copy at 18 rows lost 0.41x).
        if num_workers == 1 and m >= 33 and a_view.cols * b_view.cols * 4 <= (1 << 20):
            nopack_gemm[dtype, MR, NR_VECS, FAST, KC, WIDEN=True, WIDEN_B=True, SKIP=SKIP](c, a, b)
            return
    var rows_per = ceildiv(m, num_workers)
    # f16 / bf16 read in place (no WIDEN) run several times slower per
    # FMA, so their bands are long at the same M*N*K and stealing still
    # paid there (f16 500x16x100 0.94x, 1024x16x64 0.96x static).
    comptime SLOW = (dtype == DType.float16 or dtype == DType.bfloat16) and not WIDEN
    var small = KC == 0 and not SLOW and m * a_view.cols * b_view.cols < STATIC_MNK
    var extra = _head_rows[dtype, HEAD](m, b_view.cols, a_view.cols, num_workers) if small else 0
    # Every worker walks the MR-row blocks of its own band in order through a
    # cursor of its own, and a worker that finishes takes the blocks left in
    # the other bands from their cursors: this VM's vCPUs ran identical
    # bands up to 2x apart, and the call waited for the slowest. On evenly
    # fast cores the work and its order are the static split's.
    var bblocks = ceildiv(rows_per, MR)
    # A small job keeps the static split: there the caller, ahead of the
    # helpers by its head start, finished first and took the last blocks of
    # every other band, whose C and A rows then moved between two cores'
    # caches on every call (4 cores, warm: f32 133x71x30 1.26x without
    # stealing, f16 1.24x; level from M*N*K = 2^21). The caller's head
    # start goes into a longer band of its own instead (`_head_rows`:
    # another 1.05-1.08x).
    var steal = KC == 0 and num_workers <= 64 and bblocks >= 2 and not small
    var cur = stack_allocation[64 * 8, Int64, alignment=64]()
    for w in range(min(num_workers, 64)):
        cur[w * 8] = 0
    var cur_a = cur.unsafe_bitcast[Atomic[Int64]]()
    comptime if WIDEN:
        comptime assert KC == 0, "WIDEN runs the single-panel sweep"
        # Each worker widens its own band of A to f32 first, so the tile's
        # A broadcasts read f32 straight from memory (see `_widen_a_into`),
        # and with WIDEN_B a private f32 copy of all of B, whose convert
        # then runs once per element instead of once per row block.
        var k = a_view.cols
        var n = b_view.cols
        var b_len = (k * n + 15) // 16 * 16 if WIDEN_B else 0
        # The B copies start on a cache line: right behind an A of m*k
        # floats they could sit half a line off, and every 64-byte B load of
        # the tile then straddled two lines.
        var a_len = (m * k + 15) // 16 * 16
        # SKIP floats left unused at the front: the widened copies, written
        # by every core, then sit past the region the next small call's
        # workers use first (see the f16 thin-N route in dispatch).
        var scratch = Scratch((max(1, a_len + num_workers * b_len) + SKIP) * 4)
        var aw = scratch.ptr.unsafe_bitcast[Float32]() + SKIP
        var bw0 = aw + a_len

        def wworker(worker_id: Int) {imm c_view, imm a_view, imm b_view, imm m, imm n, imm k, imm rows_per, imm aw, imm bw0, imm b_len, imm steal, imm bblocks, imm cur_a, imm num_workers, imm extra}:
            if steal:
                # A widened one block at a time, by whoever runs the block.
                var at = Tile(aw.as_imm(), m, k, k)
                var bp = bw0 + worker_id * b_len
                comptime if WIDEN_B:
                    _widen_a_into(b_view, 0, k, bp)
                for vv in range(num_workers):
                    var v = (worker_id + vv) % num_workers
                    var v0 = v * rows_per
                    var v1 = min(m, v0 + rows_per)
                    while True:
                        var blk = Int((cur_a + v * 8)[].fetch_add(1))
                        var i = v0 + blk * MR
                        if blk >= bblocks or i >= v1:
                            break
                        var r = min(MR, v1 - i)
                        _widen_a_into(a_view, i, r, aw + i * k)
                        comptime if WIDEN_B:
                            _nopack_rows[
                                dtype, CDT, MR, NR_VECS, NELTS,
                                ADT=DType.float32, BDT=DType.float32,
                            ](c_view, at, Tile(bp.as_imm(), k, n, n), i, r)
                        else:
                            _nopack_rows[
                                dtype, CDT, MR, NR_VECS, NELTS, ADT=DType.float32
                            ](c_view, at, b_view, i, r)
                return
            var i0 = _band_lo(worker_id, m, num_workers, extra)
            var i1 = _band_lo(worker_id + 1, m, num_workers, extra)
            if i1 <= i0:
                return
            # A widened one block at a time here too, so the tile reads the
            # block's rows back from L1.
            var at = Tile(aw.as_imm(), m, k, k)
            comptime if WIDEN_B:
                var bp = bw0 + worker_id * b_len
                _widen_a_into(b_view, 0, k, bp)
                var bt = Tile(bp.as_imm(), k, n, n)
                for i in range(i0, i1, MR):
                    _widen_a_into(a_view, i, min(MR, i1 - i), aw + i * k)
                    _nopack_rows[
                        dtype, CDT, MR, NR_VECS, NELTS,
                        ADT=DType.float32, BDT=DType.float32,
                    ](c_view, at, bt, i, min(MR, i1 - i))
            else:
                for i in range(i0, i1, MR):
                    _widen_a_into(a_view, i, min(MR, i1 - i), aw + i * k)
                    _nopack_rows[
                        dtype, CDT, MR, NR_VECS, NELTS, ADT=DType.float32
                    ](c_view, at, b_view, i, min(MR, i1 - i))

        fork_join(wworker, num_workers)
        scratch.release()
        return

    def worker(worker_id: Int) {imm c_view, imm a_view, imm b_view, imm m, imm rows_per, imm steal, imm bblocks, imm cur_a, imm num_workers, imm extra}:
        comptime if KC == 0:
            if steal:
                for vv in range(num_workers):
                    var v = (worker_id + vv) % num_workers
                    var v0 = v * rows_per
                    var v1 = min(m, v0 + rows_per)
                    while True:
                        var blk = Int((cur_a + v * 8)[].fetch_add(1))
                        var i = v0 + blk * MR
                        if blk >= bblocks or i >= v1:
                            break
                        _nopack_rows[dtype, CDT, MR, NR_VECS, NELTS](
                            c_view, a_view, b_view, i, min(MR, v1 - i)
                        )
                return
        var i0 = _band_lo(worker_id, m, num_workers, extra)
        var i1 = _band_lo(worker_id + 1, m, num_workers, extra)
        comptime if KC == 0:
            for i in range(i0, i1, MR):
                _nopack_rows[dtype, CDT, MR, NR_VECS, NELTS](
                    c_view, a_view, b_view, i, min(MR, i1 - i)
                )
        else:
            # K panels: the band sweeps all its row blocks over one KC-deep
            # panel of B before the next, so that panel stays in L2 instead
            # of the whole B streaming from L3 once per row block.
            var k = a_view.cols
            for pc in range(0, k, KC):
                var kc = min(KC, k - pc)
                var ak = Tile(a_view.addr(0, pc), m, kc, a_view.stride)
                var bk = Tile(b_view.addr(pc, 0), kc, b_view.cols, b_view.stride)
                for i in range(i0, i1, MR):
                    if pc == 0:
                        _nopack_rows[dtype, CDT, MR, NR_VECS, NELTS](
                            c_view, ak, bk, i, min(MR, i1 - i)
                        )
                    else:
                        _nopack_rows[dtype, CDT, MR, NR_VECS, NELTS, ACC=True](
                            c_view, ak, bk, i, min(MR, i1 - i)
                        )

    fork_join(worker, num_workers)


@no_inline
def _ncols_colsweep[
    dtype: DType, cdtype: DType, R: Int, RT: Int, NR_VECS: Int, NELTS: Int,
    c_org: MutOrigin, a_org: ImmOrigin, b_org: ImmOrigin, ADT: DType = dtype, BDT: DType = dtype,
](
    c: Tile[dtype, c_org],
    a: Tile[ADT, a_org],
    b: Tile[BDT, b_org],
    nb: Int,
):
    """All rows of C, one NR-wide column tile at a time: `nb` blocks of R
    rows and then (RT > 0) one of RT rows run on a tile's K x NR piece of B
    before the next tile, so every block after the first reads that piece
    from L1. Sweeping the whole band once per row block (`_nopack_block`
    per block) read all of the band's B from L2 once per block: f32 at 4
    cores 12x5233x19 1.10x, 18x3012x26 1.15-1.2x, 28x986x54 1.07x. Same K
    order per element, so the result is unchanged. The last n % NR columns
    go through `_nopack_block_tail` per block."""
    comptime NR = NR_VECS * NELTS
    var n = c.cols
    var k = a.cols
    var j = 0
    while j + NR <= n:
        for ib in range(nb):
            var tile = RegisterTile[cdtype, R, NR_VECS, NELTS]()
            for p in range(k):
                tile.rank1_update(
                    load_a_col[R, cdtype](a.addr(ib * R, p), a.stride),
                    load_b_row[NR_VECS, NELTS, cdtype](b.addr(p, j)),
                )
            tile.store(c.sub(ib * R, j))
        comptime if RT > 0:
            var tail = RegisterTile[cdtype, RT, NR_VECS, NELTS]()
            for p in range(k):
                tail.rank1_update(
                    load_a_col[RT, cdtype](a.addr(nb * R, p), a.stride),
                    load_b_row[NR_VECS, NELTS, cdtype](b.addr(p, j)),
                )
            tail.store(c.sub(nb * R, j))
        j += NR
    if j < n:
        for ib in range(nb):
            _nopack_block_tail[dtype, cdtype, R, NR_VECS, NELTS, ADT=ADT, BDT=BDT](c, a, b, ib * R, j)
        comptime if RT > 0:
            _nopack_block_tail[dtype, cdtype, RT, NR_VECS, NELTS, ADT=ADT, BDT=BDT](c, a, b, nb * R, j)


@always_inline
def _ncols_band[
    dtype: DType, cdtype: DType, MR: Int, NR_VECS: Int, NELTS: Int,
    c_org: MutOrigin, a_org: ImmOrigin, b_org: ImmOrigin, COLS: Bool = True, ADT: DType = dtype, BDT: DType = dtype,
](
    c: Tile[dtype, c_org],
    a: Tile[ADT, a_org],
    b: Tile[BDT, b_org],
):
    """One worker's band of columns of `nopack_ncols_gemm`, all rows. Up to
    MR rows are one register tile swept along the band. More rows are cut
    into blocks of equal height (at most MR; the last one takes what is
    left) and go column tile by column tile (`_ncols_colsweep`) while a
    tile's piece of B fits L1."""
    var m = a.rows
    comptime if COLS:
        # Only while a tile's K x NR piece of B fits L1 (32 KB): past that
        # every block reads it from L2 in either order (12x2000x400 0.97x).
        # Rows that MR already divides keep the sweep: there the order alone
        # changes and read 0.97x (24x4000x16, 16x2000x32).
        if m > MR and m % MR != 0 and a.cols * (NR_VECS * NELTS) * size_of[Scalar[BDT]]() <= 32768:
            var rb = ceildiv(m, ceildiv(m, MR))
            var nb = m // rb
            var rt = m - nb * rb
            comptime for t in range(2, MR + 1):
                if rb == t:
                    comptime for u in range(t):
                        if rt == u:
                            _ncols_colsweep[dtype, cdtype, t, u, NR_VECS, NELTS, ADT=ADT, BDT=BDT](c, a, b, nb)
            return
    for i in range(0, m, MR):
        _nopack_rows[dtype, cdtype, MR, NR_VECS, NELTS, ADT=ADT, BDT=BDT](
            c, a, b, i, min(MR, m - i)
        )


def nopack_ncols_gemm[
    dtype: DType, MR: Int, NR_VECS: Int, FAST: Bool = False,
    WIDEN: Bool = False, COLS: Bool = True,
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype]):
    """N-parallel no-pack GEMM for a few rows (M <= MR): every core owns a
    band of C's columns, in whole vectors, and runs the M-row register tile
    over it reading A and B from source. With a few rows the packed kernel's
    wide j-tiles leave cores idle (5x192x777 is 2 j-tiles of 128), and
    packing B buys nothing since each B element is used M times either way."""
    comptime CDT = compute_dtype[dtype, FAST]()
    comptime NELTS = simd_width_of[CDT]()
    var c_view = c.noalias_view()
    var a_view = a.noalias_view()
    var b_view = b.noalias_view()
    var m = a_view.rows
    var n = c_view.cols
    var vecs = ceildiv(n, NELTS)
    var nw = max(1, min(num_physical_cores(), vecs))
    comptime if WIDEN:
        # Every worker reads all of A, so each widens a private f32 copy
        # (a few rows: the copy is small next to its band of columns). B
        # stays f16: each element feeds only the few rows, so widening it
        # ahead of the tile saves nothing.
        var k = a_view.cols
        var per = (m * k + 15) // 16 * 16
        var scratch = Scratch(max(1, nw * per) * 4)
        var aw0 = scratch.ptr.unsafe_bitcast[Float32]()

        def wworker(wid: Int) {imm c_view, imm a_view, imm b_view, imm m, imm n, imm k, imm vecs, imm nw, imm per, imm aw0}:
            var j0 = min(n, ((wid * vecs) // nw) * NELTS)
            var j1 = min(n, (((wid + 1) * vecs) // nw) * NELTS)
            if j1 <= j0:
                return
            var ap = aw0 + wid * per
            _widen_a_into(a_view, 0, m, ap)
            var at = Tile(ap.as_imm(), m, k, k)
            var cw = Tile(c_view.ptr + j0, m, j1 - j0, c_view.stride)
            var bw = Tile(b_view.ptr + j0, b_view.rows, j1 - j0, b_view.stride)
            # f16 read level on the column-tile order (24x4000x16 0.97x):
            # the widened path keeps the row-block sweep.
            _ncols_band[dtype, CDT, MR, NR_VECS, NELTS, COLS=False, ADT=DType.float32](cw, at, bw)

        fork_join(wworker, nw)
        scratch.release()
        return

    # The column-tile order only on a warm pool: with B coming from DRAM
    # (one call per 20 ms) its K x NR pieces read B in short strided runs and
    # lost to the row sweep's streamed rows (28x986x54 0.86x cold).
    var cols_ok = COLS and pool_warm_peek()

    def worker(wid: Int) {imm c_view, imm a_view, imm b_view, imm m, imm n, imm vecs, imm nw, imm cols_ok}:
        var j0 = min(n, ((wid * vecs) // nw) * NELTS)
        var j1 = min(n, (((wid + 1) * vecs) // nw) * NELTS)
        if j1 <= j0:
            return
        var cw = Tile(c_view.ptr + j0, m, j1 - j0, c_view.stride)
        var bw = Tile(b_view.ptr + j0, b_view.rows, j1 - j0, b_view.stride)
        if cols_ok:
            _ncols_band[dtype, CDT, MR, NR_VECS, NELTS, COLS=True](cw, a_view, bw)
        else:
            _ncols_band[dtype, CDT, MR, NR_VECS, NELTS, COLS=False](cw, a_view, bw)

    fork_join(worker, nw)


@no_inline
def _zy_block[
    dtype: DType, R: Int, c_org: MutOrigin, a_org: ImmOrigin, b_org: ImmOrigin,
    NZ: Int = 1, ADT: DType = dtype, BDT: DType = dtype,
](
    c: Tile[dtype, c_org],
    a: Tile[ADT, a_org],
    b: Tile[BDT, b_org],
    i: Int,
):
    """Rows [i, i+R) of a C with W < N <= 1.5 W (W the full vector width:
    16 for f32, 8 for f64): one full-width and one half-width accumulator
    per row (for f32, a 16-lane and an 8-lane one). An 8-lane FMA takes one of the two FMA ports
    where a 16-lane one takes both halves of the fused pair, so a 24-wide
    row costs 1.5 FMA slots per K-step instead of the 2 that two 16-lane
    vectors (one a quarter empty) cost. Columns 16..N-1 go through a lane
    mask when N < 24. With NZ full-width vectors per row (NZ = 2 for
    2W < N <= 2.5W) the half-width one covers columns NZ*W onward."""
    # f16 runs with A and B widened to f32 by the caller (ADT = BDT = f32)
    # and accumulates in f32; f32 and f64 compute in their own dtype.
    comptime CDT = DType.float32 if dtype == DType.float16 else dtype
    comptime Z = simd_width_of[CDT]()
    comptime Y = Z // 2
    comptime ZW = NZ * Z
    var n = c.cols
    var k = a.cols
    var lane = SIMD[DType.int32, Y]()
    comptime for e in range(Y):
        lane[e] = Int32(e)
    var mask = lane.lt(SIMD[DType.int32, Y](Int32(n - ZW)))
    var z = Array[SIMD[CDT, Z], R * NZ](fill=0)
    var y = Array[SIMD[CDT, Y], R](fill=0)
    for p in range(k):
        var bp = b.addr(p, 0)
        var bz = Array[SIMD[CDT, Z], NZ](fill=0)
        comptime for v in range(NZ):
            bz[v] = bp.unsafe_load[width=Z](v * Z).cast[CDT]()
        var by = masked_load[Y](bp + ZW, mask, SIMD[BDT, Y](0)).cast[CDT]()
        var ap = a.addr(i, p)
        comptime for r in range(R):
            var av = ap[r * a.stride].cast[CDT]()
            comptime for v in range(NZ):
                z[r * NZ + v] = SIMD[CDT, Z](av).fma(bz[v], z[r * NZ + v])
            y[r] = SIMD[CDT, Y](av).fma(by, y[r])
    comptime for r in range(R):
        var cp = c.addr(i + r, 0)
        comptime for v in range(NZ):
            cp.unsafe_store(offset=v * Z, val=z[r * NZ + v].cast[dtype]())
        masked_store[Y](y[r].cast[dtype](), cp + ZW, mask)


@no_inline
def _zy_block_w[
    dtype: DType, R: Int, c_org: MutOrigin, a_org: ImmOrigin, b_org: ImmOrigin,
    NZ: Int = 1, BDT: DType = DType.float32, NV: Int = 2,
](
    c: Tile[dtype, c_org],
    a: Tile[dtype, a_org],
    b: Tile[BDT, b_org],
    i: Int,
    bout: Pointer[Float32, MutUntrackedOrigin],
):
    """`_zy_block` for f16 reading A in place: every 16 * NV K-steps the
    block widens that piece of its R rows of A into R * NV lines on the
    stack (one convert and one store per 16 elements) and the tile
    broadcasts f32 from there, so the widened A never leaves L1 and costs
    two FMA-port uops per 16 elements, 8% of the tile's. Widening a whole
    block's rows into the shared scratch ahead of the tile ran at L2 speed
    (12 elements/ns, stores into lines new to L1, split over two lines for
    most blocks) and took 17-20% of the call.

    B is f32 (BDT, the worker's widened copy). With BDT == dtype the block
    reads B in place instead, widens each row as it uses it and stores the
    f32 row at bout + p * n: a worker's first block builds its copy of B
    this way, in the shadow of the tile, instead of in a pass of its own."""
    comptime CDT = DType.float32
    comptime Z = simd_width_of[CDT]()
    comptime Y = Z // 2
    comptime ZW = NZ * Z
    comptime CH = Z * NV
    var n = c.cols
    var k = a.cols
    var lane = SIMD[DType.int32, Y]()
    comptime for e in range(Y):
        lane[e] = Int32(e)
    var mask = lane.lt(SIMD[DType.int32, Y](Int32(n - ZW)))
    var z = Array[SIMD[CDT, Z], R * NZ](fill=0)
    var y = Array[SIMD[CDT, Y], R](fill=0)
    var buf = stack_allocation[R * CH, Float32, alignment=64]()
    var p0 = 0
    while p0 < k:
        # The piece [base, base + CH) of the R rows; the last one is moved
        # back to end at K and resumes at q0 (K < CH: one masked piece).
        var base = p0
        var q0 = 0
        if k >= CH:
            if p0 + CH > k:
                base = k - CH
                q0 = p0 - base
            comptime for r in range(R):
                comptime for u in range(NV):
                    (buf + r * CH + u * Z).unsafe_store(
                        a.addr(i + r, base + u * Z).unsafe_load[width=Z]().cast[CDT]()
                    )
        else:
            var lz = SIMD[DType.int32, Z]()
            comptime for e in range(Z):
                lz[e] = Int32(e)
            comptime for u in range(NV):
                var mz = lz.lt(SIMD[DType.int32, Z](Int32(k - u * Z)))
                comptime for r in range(R):
                    (buf + r * CH + u * Z).unsafe_store(
                        masked_load[Z](
                            a.addr(i + r, u * Z), mz, SIMD[dtype, Z](0)
                        ).cast[CDT]()
                    )
        for q in range(q0, min(CH, k - base)):
            var bp = b.addr(base + q, 0)
            var bz = Array[SIMD[CDT, Z], NZ](fill=0)
            comptime for v in range(NZ):
                bz[v] = bp.unsafe_load[width=Z](v * Z).cast[CDT]()
            var by = masked_load[Y](bp + ZW, mask, SIMD[BDT, Y](0)).cast[CDT]()
            comptime if BDT != DType.float32:
                var bo = bout + (base + q) * n
                comptime for v in range(NZ):
                    bo.unsafe_store(offset=v * Z, val=bz[v])
                masked_store[Y](by, bo + ZW, mask)
            comptime for r in range(R):
                var av = buf[r * CH + q]
                comptime for v in range(NZ):
                    z[r * NZ + v] = SIMD[CDT, Z](av).fma(bz[v], z[r * NZ + v])
                y[r] = SIMD[CDT, Y](av).fma(by, y[r])
        p0 = base + CH
    comptime for r in range(R):
        var cp = c.addr(i + r, 0)
        comptime for v in range(NZ):
            cp.unsafe_store(offset=v * Z, val=z[r * NZ + v].cast[dtype]())
        masked_store[Y](y[r].cast[dtype](), cp + ZW, mask)


def nopack_zy_gemm[dtype: DType, R: Int, NZ: Int = 1, WIDEN: Bool = False](
    mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype]
):
    """M-parallel no-pack GEMM on the mixed full + half vector tile of
    `_zy_block` (dispatch's thin-N route: f32 16 < N <= 24 or 32 < N <= 40,
    f64 at half those widths). Row bands as in `nopack_gemm`; the band's
    last short block runs on a tile of its own height. f16 runs with WIDEN:
    A is widened inside the tile and B into a private f32 copy per worker
    (`_zy_block_w`)."""
    var c_view = c.noalias_view()
    var a_view = a.noalias_view()
    var b_view = b.noalias_view()
    var m = a_view.rows
    var num_workers = num_physical_cores()
    var rows_per = ceildiv(m, num_workers)
    comptime if WIDEN:
        # f16: the tile reads A in place and widens it piece by piece on
        # its stack (`_zy_block_w`); each worker keeps a private f32 copy of
        # all of B, which its first block widens as it goes. Against
        # widening each block's rows into the scratch and B in a pass up
        # front, in one process, warm: 229x24x167 1.18-1.22x, 500x17x500
        # 1.24x, 1000x24x300 1.21x, 256x18x256 1.13x, 200x21x150 1.15x,
        # 96x22x300 1.18x, 64x40x800 1.3x, 1000x33x1000 1.15-1.2x,
        # 3000x24x1000 1.7x (its band was widened whole up front); the
        # first call after a big one 229x24x167 1.5x (no scratch A to
        # fetch back), one call per 20 ms 1.0-1.15x.
        var k = a_view.cols
        var n = b_view.cols
        # The B copies start on a cache line.
        var b_len = (k * n + 15) // 16 * 16
        var scratch = Scratch(max(1, num_workers * b_len) * 4)
        var bw0 = scratch.ptr.unsafe_bitcast[Float32]()

        def wworker(worker_id: Int) {imm c_view, imm a_view, imm b_view, imm m, imm n, imm k, imm rows_per, imm bw0, imm b_len}:
            var i0 = worker_id * rows_per
            var i1 = min(m, i0 + rows_per)
            if i1 <= i0:
                return
            var bp = bw0 + worker_id * b_len
            var bt = Tile(bp.as_imm(), k, n, n)
            var r0 = min(R, i1 - i0)
            comptime for t in range(1, R + 1):
                if r0 == t:
                    _zy_block_w[dtype, t, NZ=NZ, BDT=dtype](
                        c_view, a_view, b_view, i0, bp
                    )
            for i in range(i0 + r0, i1, R):
                var r = min(R, i1 - i)
                if r == R:
                    _zy_block_w[dtype, R, NZ=NZ](c_view, a_view, bt, i, bp)
                else:
                    comptime for t in range(1, R):
                        if r == t:
                            _zy_block_w[dtype, t, NZ=NZ](c_view, a_view, bt, i, bp)

        fork_join(wworker, num_workers)
        scratch.release()
        return

    def worker(worker_id: Int) {imm c_view, imm a_view, imm b_view, imm m, imm rows_per}:
        var i0 = worker_id * rows_per
        var i1 = min(m, i0 + rows_per)
        for i in range(i0, i1, R):
            var r = min(R, i1 - i)
            if r == R:
                _zy_block[dtype, R, NZ=NZ](c_view, a_view, b_view, i)
            else:
                comptime for t in range(1, R):
                    if r == t:
                        _zy_block[dtype, t, NZ=NZ](c_view, a_view, b_view, i)

    fork_join(worker, num_workers)


# Up to this many multiply-adds `nopack_jbe_gemm` splits its rows
# statically, without the steal cursors (see `_jbe_static`).
comptime _JBE_STATIC_MNK = 1 << 22
# How long after the caller the helpers enter their items, in ns (EMR
# timeline, warm pool: 700-1000 ns after the call against 300-650 for the
# caller's item; 250 and 650 as the estimate both measured worse).
comptime _JBE_HELPER_LAG_NS = 425


@always_inline
def _jbe_static[
    dtype: DType, MR: Int, NR_VECS: Int, CHUNK: Int,
    c_org: MutOrigin, a_org: ImmOrigin, b_org: ImmOrigin,
](
    c_view: Tile[dtype, c_org], a_view: Tile[dtype, a_org],
    b_view: Tile[dtype, b_org], pw: Int, num_workers: Int,
):
    """`nopack_jbe_gemm` for a small job: one static row band per worker,
    the caller's (item 0) longer by the rows it can run while the helpers
    are still starting, and no stealing. On jobs this size the caller
    started ~0.4 us before the helpers, finished first and stole about one
    chunk per call whose A and C rows sat in another core's cache, and the
    claims on the other workers' cursor lines cost 170-250 ns even when
    nothing was left. Emerald Rapids, 4 cores, in one process against
    dispatch: f32 133x71x30 1.28-1.37x, 64^3 1.25-1.32x, 200x40x40
    1.26-1.35x, 28x986x54 1.18-1.30x, 377x87x72 1.05-1.07x; f64 133x71x30
    1.23-1.38x, 64^3 1.25-1.29x, 56x126x176 1.03-1.04x; bit-identical
    (each C element is computed by the same tile code)."""
    comptime NELTS = simd_width_of[dtype]()
    var m = a_view.rows
    var n = c_view.cols
    var k = a_view.cols
    # Row cost: n * k multiply-adds at ~0.0155 ns (f32) or 0.030 ns (f64).
    comptime C1024 = 31 if dtype == DType.float64 else 16
    var row_ns = max(1, (n * k * C1024) >> 10)
    var d = min(_JBE_HELPER_LAG_NS // row_ns, m // 3)
    var rh = max(1, (m - d + num_workers // 2) // num_workers)
    var rc = max(0, m - (num_workers - 1) * rh)

    def worker(worker_id: Int) {imm c_view, imm a_view, imm b_view, imm m, imm n, imm k, imm rh, imm rc, imm pw}:
        var v0 = 0 if worker_id == 0 else min(m, rc + (worker_id - 1) * rh)
        var v1 = min(m, v0 + (rc if worker_id == 0 else rh))
        var rows = v1 - v0
        if rows <= 0:
            return
        var rb = ceildiv(rows, ceildiv(rows, MR))
        var crow = CHUNK * rb
        for i0 in range(v0, v1, crow):
            var i1 = min(v1, i0 + crow)
            for j in range(0, n, pw):
                var w = min(pw, n - j)
                var cw = Tile(c_view.ptr + j, m, w, c_view.stride)
                var bw = Tile(b_view.ptr + j, k, w, b_view.stride)
                for i in range(i0, i1, rb):
                    _nopack_rows[dtype, dtype, MR, NR_VECS, NELTS](
                        cw, a_view, bw, i, min(rb, i1 - i)
                    )

    fork_join(worker, num_workers)


def nopack_jbe_gemm[
    dtype: DType, MR: Int, NR_VECS: Int, L1B: Int = 24576, CHUNK: Int = 4,
    STATIC_MNK: Int = _STATIC_MNK, HEAD: Int = _HEAD_FLOPS,
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype]):
    """`nopack_gemm` with even row blocks and L1-sized column panels. Each
    worker's row band is cut into blocks of at most MR rows of equal height
    (no short remainder block), the blocks go in chunks of CHUNK, and inside
    a chunk the columns go in panels whose K x W piece of B fits L1B bytes:
    every row block of the chunk runs over one panel before the next. Each
    band keeps its static order, and a finished worker steals whole chunks
    of other bands through their cursors."""
    comptime NELTS = simd_width_of[dtype]()
    comptime NR = NR_VECS * NELTS
    var c_view = c.noalias_view()
    var a_view = a.noalias_view()
    var b_view = b.noalias_view()
    var m = a_view.rows
    var n = c_view.cols
    var k = a_view.cols
    var num_workers = num_physical_cores()
    var rows_per = ceildiv(m, num_workers)
    # panel width: whole NR tiles, B piece within L1B; even split of n
    var wmax = max(NR, (L1B // (size_of[Scalar[dtype]]() * k)) // NR * NR)
    var npan = ceildiv(n, wmax)
    var pw = ceildiv(ceildiv(n, npan), NR) * NR
    # Not for f32 bands of many rows over at most 48 columns (200x40x40,
    # 300x40x40, 200x40x64), nor f32 at 64+ rows and K 32 or less
    # (133x71x30): there,
    # warm back to back in separate processes, the static split read
    # 0.83-0.97x of the stealing one on one of two hosts.
    var narrow_tall = dtype == DType.float32 and (
        (m >= 192 and n <= 48) or (m >= 64 and k <= 32)
    )
    if m * n * k <= _JBE_STATIC_MNK and num_workers > 1 and not narrow_tall:
        _jbe_static[dtype, MR, NR_VECS, CHUNK](c_view, a_view, b_view, pw, num_workers)
        return
    # even row blocks: no short remainder block per band
    var rb = ceildiv(rows_per, ceildiv(rows_per, MR))
    var crow = CHUNK * rb
    var nchunks = ceildiv(rows_per, crow)
    var cur = stack_allocation[64 * 8, Int64, alignment=64]()
    for w in range(min(num_workers, 64)):
        cur[w * 8] = 0
    var cur_a = cur.unsafe_bitcast[Atomic[Int64]]()
    # A small job runs static bands, the caller's longer by its head start
    # (see `nopack_gemm`), each cut into even blocks of its own.
    var small = m * n * k < STATIC_MNK
    var extra = _head_rows[dtype, HEAD](m, n, k, num_workers) if small else 0

    def worker(worker_id: Int) {imm c_view, imm a_view, imm b_view, imm m, imm n, imm k, imm rows_per, imm pw, imm crow, imm rb, imm nchunks, imm cur_a, imm num_workers, imm small, imm extra}:
        if small:
            var s0 = _band_lo(worker_id, m, num_workers, extra)
            var s1 = _band_lo(worker_id + 1, m, num_workers, extra)
            if s1 <= s0:
                return
            var sb = ceildiv(s1 - s0, ceildiv(s1 - s0, MR))
            for c0 in range(s0, s1, CHUNK * sb):
                var c1 = min(s1, c0 + CHUNK * sb)
                for j in range(0, n, pw):
                    var w = min(pw, n - j)
                    var cw = Tile(c_view.ptr + j, m, w, c_view.stride)
                    var bw = Tile(b_view.ptr + j, k, w, b_view.stride)
                    for i in range(c0, c1, sb):
                        _nopack_rows[dtype, dtype, MR, NR_VECS, NELTS](
                            cw, a_view, bw, i, min(sb, c1 - i)
                        )
            return
        for vv in range(num_workers):
            var v = (worker_id + vv) % num_workers
            var v0 = v * rows_per
            var v1 = min(m, v0 + rows_per)
            while True:
                var blk = Int((cur_a + v * 8)[].fetch_add(1))
                var i0 = v0 + blk * crow
                if blk >= nchunks or i0 >= v1:
                    break
                var i1 = min(v1, i0 + crow)
                for j in range(0, n, pw):
                    var w = min(pw, n - j)
                    var cw = Tile(c_view.ptr + j, m, w, c_view.stride)
                    var bw = Tile(b_view.ptr + j, k, w, b_view.stride)
                    for i in range(i0, i1, rb):
                        _nopack_rows[dtype, dtype, MR, NR_VECS, NELTS](
                            cw, a_view, bw, i, min(rb, i1 - i)
                        )

    fork_join(worker, num_workers)
