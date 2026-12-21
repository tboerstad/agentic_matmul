"""The packed GEMM drivers: the workhorse prefill kernel and the 2D grid.

`packed_gemm` packs A and B into cache-friendly panels and runs the
register-tile micro-kernel over them, parallelized across N (j-tiles).
`pack_b_only_2d` is its single-K-panel sibling for shapes whose column count
splits the cores unevenly: it packs only B and distributes a 2D
(column, MR-row-block) tile grid across workers. The dispatch in
`dispatch.mojo` decides which shapes run which driver.
"""

from matmul.cpu_cache import l2_cache_size
from matmul.fork_join import fork_join
from matmul.matrix import Matrix
from matmul.microkernel import (
    RegisterTile,
    compute_dtype,
    full_microkernel,
    load_a_col,
    load_b_row,
    masked_microkernel,
    partial_n_microkernel,
)
from matmul.kpack import _kpack_taildot_rows
from matmul.nopack import _widen_a_into
from matmul.tile import Tile
from matmul.workspace import Scratch
from std.atomic import Atomic
from std.math import ceildiv
from std.memory import stack_allocation
from std.sys import num_physical_cores, simd_width_of, size_of
from std.sys.intrinsics import llvm_intrinsic, prefetch, PrefetchOptions


@always_inline
def _pack_a_panel[
    dtype: DType, MR: Int, a_org: ImmOrigin, ap_org: MutOrigin,
    pdtype: DType,
](
    a: Tile[dtype, a_org],
    dst: Pointer[Scalar[pdtype], ap_org],
    i0: Int,
    pc: Int,
    kc: Int,
):
    """Pack MR rows of A (top-left (i0, pc), kc deep) as [k][MR], so each
    K-step's MR A scalars are contiguous. The pack widens to the compute
    dtype in the same touch (a no-op cast when they match). For 16-bit
    float16 and bfloat16 widening to float32, converting 8 elements per row
    lets LLVM emit vector conversions."""
    comptime if (dtype == DType.float16 or dtype == DType.bfloat16) and pdtype != dtype:
        var pk = 0
        while pk + 8 <= kc:
            comptime for mr in range(MR):
                var v = a.row(i0 + mr).unsafe_load[width=8](offset=pc + pk).cast[pdtype]()
                comptime for e in range(8):
                    dst[(pk + e) * MR + mr] = v[e]
            pk += 8
        while pk < kc:
            comptime for mr in range(MR):
                dst[pk * MR + mr] = a.row(i0 + mr)[pc + pk].cast[pdtype]()
            pk += 1
    else:
        for pk in range(kc):
            comptime for mr in range(MR):
                dst[pk * MR + mr] = a.row(i0 + mr)[pc + pk].cast[pdtype]()


@always_inline
def _pack_b_slab[
    dtype: DType, NR: Int, NR_VECS: Int, NELTS: Int,
    b_org: ImmOrigin, bp_org: MutOrigin, pdtype: DType,
](
    b: Tile[dtype, b_org],
    bp: Pointer[Scalar[pdtype], bp_org],
    pc: Int,
    j0: Int,
    kc: Int,
    tile_n: Int,
):
    """Pack a kc x tile_n slab of B (top-left (pc, j0)) into [panel][k][NR],
    software-prefetching the next k-row. The pack widens to the compute dtype
    in the same touch (see `_pack_a_panel`). A partial trailing panel is
    padded out to full NR with zeros, so the micro-kernel can run it as a
    full panel (the zero columns contribute nothing and the masked store
    keeps only the valid ones)."""
    var full_panels = tile_n // NR
    var rem = tile_n % NR
    for pk in range(kc):
        var row = b.addr(pc + pk, j0)
        prefetch[PrefetchOptions().for_read().high_locality().to_data_cache()](
            b.addr(pc + pk + 8, j0)
        )
        for jp in range(full_panels):
            var src = row + jp * NR
            var dst = bp + jp * kc * NR + pk * NR
            comptime for nv in range(NR_VECS):
                dst.unsafe_store[width=NELTS](
                    offset=nv * NELTS,
                    val=src.unsafe_load[width=NELTS](offset=nv * NELTS).cast[pdtype](),
                )
        if rem > 0:
            var src = row + full_panels * NR
            var dst = bp + full_panels * kc * NR + pk * NR
            for j in range(rem):
                dst[j] = src[j].cast[pdtype]()
            for j in range(rem, NR):
                dst[j] = Scalar[pdtype](0)


@always_inline
def _packed_jtile[
    MR: Int, NR_VECS: Int, NELTS: Int, NR: Int, KU: Int, SHARED_A: Bool,
    PACK_A: Bool, ct: DType, c_org: MutOrigin, dtype: DType,
    a_org: ImmOrigin, cdtype: DType,
](
    c_view: Tile[ct, c_org],
    a_view: Tile[dtype, a_org],
    ap_buf: Pointer[Scalar[cdtype], MutUntrackedOrigin],
    ap_worker: Pointer[Scalar[cdtype], MutUntrackedOrigin],
    bp_worker: Pointer[Scalar[cdtype], MutUntrackedOrigin],
    m: Int,
    k: Int,
    pc: Int,
    kc: Int,
    j0: Int,
    tile_n: Int,
    num_full_panels: Int,
    is_first_k: Bool,
):
    """One packed j-tile of `packed_gemm` for one K-panel: every NR-panel of
    the tile over the full MR-row i-panels and the M remainder. `c_view` is
    C itself, or the f32 staging copy of a narrow C (dtype `ct`)."""
    for jp in range(ceildiv(tile_n, NR)):
        var jr = jp * NR
        var cols = min(NR, tile_n - jr)
        var bp_panel = bp_worker + jp * kc * NR

        # Full MR-row i-panels. A partial NR-panel (cols < NR) runs
        # the SAME register-tiled sweep through the zero-padded pack
        # and masks the store to the valid columns.
        for ip in range(num_full_panels):
            var i = ip * MR
            if cols == NR:
                comptime if PACK_A:
                    var ap = (
                        ap_buf + i * k + pc * MR
                    ) if SHARED_A else (ap_worker + i * kc)
                    full_microkernel[ct, MR, NR_VECS, NELTS, NR, KU](
                        c_view.sub(i, j0 + jr), ap, MR, 1,
                        bp_panel, kc, is_first_k,
                    )
                else:
                    full_microkernel[ct, MR, NR_VECS, NELTS, NR, KU](
                        c_view.sub(i, j0 + jr),
                        a_view.addr(i, pc), 1, k,
                        bp_panel, kc, is_first_k,
                    )
            else:
                comptime if PACK_A:
                    var ap = (
                        ap_buf + i * k + pc * MR
                    ) if SHARED_A else (ap_worker + i * kc)
                    partial_n_microkernel[ct, MR, NR_VECS, NELTS, NR, KU](
                        c_view.sub(i, j0 + jr), ap, MR, 1,
                        bp_panel, kc, cols, is_first_k,
                    )
                else:
                    partial_n_microkernel[ct, MR, NR_VECS, NELTS, NR, KU](
                        c_view.sub(i, j0 + jr),
                        a_view.addr(i, pc), 1, k,
                        bp_panel, kc, cols, is_first_k,
                    )

        # M-remainder (m % MR rows): one masked block reusing the
        # same packed B panel.
        var i = num_full_panels * MR
        if i < m:
            masked_microkernel[ct, MR, NR_VECS, NELTS, NR](
                c_view.sub(i, j0 + jr), a_view.sub(i, pc),
                bp_panel, kc, m - i, cols, is_first_k,
            )


def packed_gemm[
    dtype: DType, MR: Int, NR: Int, KC: Int, KU: Int, TILE_N: Int,
    SHARED_A: Bool = False, PACK_A: Bool = True, FAST: Bool = False
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype]):
    """Packed C = A * B: pack A and B into cache-friendly panels, then run the
    `RegisterTile` micro-kernel over them, parallelized across N (j-tiles).

    Pointers are noalias to widen LLVM's hoisting; the NR_VECS B-loads per
    K-step are kept inline (not hidden behind a helper) so the compiler cannot
    re-issue them per accumulator row.

    SHARED_A packs the full A once up front instead of having every worker
    re-pack it per K-panel. Worth it when A is large next to the N-sweep (big
    squares, large M); off the wide/tall shapes A is tiny and the redundant
    per-worker pack is cheap. PACK_A=False skips A packing entirely and the
    micro-kernel gathers A columns straight from the row-major source (see
    docs/DESIGN.md).

    All arithmetic runs in the compute dtype (`compute_dtype`): the packed
    A/B panels are CDT elements (the pack widens bf16 to f32 as it copies),
    the unpacked-A gathers widen on load, and C stays in the storage dtype,
    cast at the register-tile boundary."""
    comptime CDT = compute_dtype[dtype, FAST]()
    comptime NELTS = simd_width_of[CDT]()
    comptime NR_VECS = NR // NELTS

    var c_view = c.noalias_view()
    var a_view = a.noalias_view()
    var b_view = b.noalias_view()
    var m = a_view.rows
    var n = c_view.cols
    var k = a_view.cols

    var num_j_tiles = ceildiv(n, TILE_N)
    var num_full_panels = m // MR
    var num_workers = num_physical_cores()

    var kc_eff = min(KC, k)
    var bp_per_worker = ceildiv(TILE_N, NR) * kc_eff * NR + KU * NR
    var bp_bytes = (num_workers * bp_per_worker * size_of[Scalar[CDT]]() + 63) & ~63

    var ap_per_worker: Int = 0
    var ap_elems: Int = 1  # min size-1 slice when PACK_A is off (A read unpacked)
    comptime if PACK_A:
        if SHARED_A:
            # One shared copy of packed A, laid out [i-panel][k][MR].
            # ap_per_worker = 0 so every worker indexes the same buffer.
            ap_elems = ceildiv(m, MR) * MR * k
        else:
            ap_per_worker = ceildiv(m, MR) * MR * kc_eff
            ap_elems = num_workers * ap_per_worker
    # A narrow storage dtype (bf16, f16 off native f16) over more than one
    # K-panel keeps C's partial sums in an f32 staging copy, so they are not
    # rounded to the storage dtype between panels (that rounded f16 once per
    # KC rows of K: max_rel 0.0016 at K = 8192 against 0.0005 staged, and
    # Precision.ACCURATE promises f32 accumulation for f16 and bf16).
    comptime STAGE_OK = CDT != dtype
    var staged = STAGE_OK and k > KC
    var ap_bytes = (ap_elems * size_of[Scalar[CDT]]() + 63) & ~63
    var stage_bytes = m * n * size_of[Scalar[CDT]]() if staged else 0
    var cur_off = (bp_bytes + ap_bytes + stage_bytes + 63) & ~63
    var scratch = Scratch(cur_off + num_workers * 64)
    var bp_buf = scratch.ptr.unsafe_bitcast[Scalar[CDT]]()
    # One K-panel with A read unpacked and C written in place: each j-tile is
    # a whole job. Every worker takes its own static share in order, through
    # a cursor of its own, and a worker that finishes takes the rest of the
    # others' shares from their cursors: this VM's vCPUs ran identical shares
    # 116-216 ms apart (f32 2048^3), and the call waited for the slowest.
    # On evenly fast cores the order and the work are those of the static
    # split (a shared counter there cost 5-15% on mid shapes).
    #
    # A shared packed A that fits half the L2 (few rows over a moderate K)
    # takes the same steal path one j-tile at a time over every K-panel:
    # f32 96x11008x2048 ran its static split per K-panel at 47% of SOL.
    var steal = not staged and num_j_tiles > num_workers and (
        (not PACK_A and k <= KC)
        or (PACK_A and SHARED_A and m * k * size_of[Scalar[CDT]]() <= l2_cache_size() // 2)
    )
    var cur = (scratch.ptr + cur_off).unsafe_bitcast[Int64]()
    var per_jt = ceildiv(num_j_tiles, num_workers)
    for w in range(num_workers):
        cur[w * 8] = Int64(w * per_jt)
    var cur_a = cur.unsafe_bitcast[Atomic[Int64]]()
    var ap_buf = (scratch.ptr + bp_bytes).unsafe_bitcast[Scalar[CDT]]()
    var stage_view = Tile[CDT, MutUntrackedOrigin](
        (scratch.ptr + bp_bytes + ap_bytes).unsafe_bitcast[Scalar[CDT]](), m, n, n
    )

    comptime if PACK_A:
        if SHARED_A:
            # Pre-pack the full A once, in parallel over full MR-row i-panels
            # (the m % MR remainder rows are read unpacked by the masked tail).
            # Each worker packs one contiguous run of panels.
            var panels_per = ceildiv(num_full_panels, num_workers)
            def pack_shared(worker_id: Int) {mut ap_buf, imm a_view, imm k, imm num_full_panels, imm panels_per}:
                var ip0 = worker_id * panels_per
                for ip in range(ip0, min(ip0 + panels_per, num_full_panels)):
                    _pack_a_panel[dtype, MR](
                        a_view, ap_buf + ip * MR * k, ip * MR, 0, k
                    )
            fork_join(pack_shared, num_workers)

    def worker(worker_id: Int) {imm c_view, imm a_view, imm b_view, mut bp_buf, mut ap_buf, imm m, imm n, imm k, imm num_j_tiles, imm num_full_panels, imm num_workers, imm bp_per_worker, imm ap_per_worker, imm staged, imm stage_view, imm steal, imm cur_a, imm per_jt}:
        comptime if not PACK_A or SHARED_A:
            if steal:
                var bp_w = bp_buf + worker_id * bp_per_worker
                for vv in range(num_workers):
                    var v = (worker_id + vv) % num_workers
                    var e = min((v + 1) * per_jt, num_j_tiles)
                    while True:
                        var jt = Int((cur_a + v * 8)[].fetch_add(1))
                        if jt >= e:
                            break
                        var j0 = jt * TILE_N
                        var tile_n = min(TILE_N, n - j0)
                        for pc in range(0, k, KC):
                            var kc = min(KC, k - pc)
                            _pack_b_slab[dtype, NR, NR_VECS, NELTS](
                                b_view, bp_w, pc, j0, kc, tile_n
                            )
                            _packed_jtile[MR, NR_VECS, NELTS, NR, KU, SHARED_A, PACK_A](
                                c_view, a_view, ap_buf, ap_buf, bp_w, m, k, pc,
                                kc, j0, tile_n, num_full_panels, pc == 0,
                            )
                return
        var per = ceildiv(num_j_tiles, num_workers)
        var jt0 = worker_id * per
        var jt1 = min(jt0 + per, num_j_tiles)
        if jt0 >= num_j_tiles:
            return

        var bp_worker = bp_buf + worker_id * bp_per_worker
        var ap_worker = ap_buf + worker_id * ap_per_worker

        for pc in range(0, k, KC):
            var kc = min(KC, k - pc)
            var is_first_k = pc == 0

            # Pack this K-panel of A, [i-panel][kc][MR]. Skipped under SHARED_A
            # (packed once up front) and under not-PACK_A (read unpacked).
            comptime if PACK_A:
                if not SHARED_A:
                    for ip in range(num_full_panels):
                        _pack_a_panel[dtype, MR](
                            a_view, ap_worker + ip * MR * kc, ip * MR, pc, kc
                        )

            for jt in range(jt0, jt1):
                var j0 = jt * TILE_N
                var tile_n = min(TILE_N, n - j0)

                _pack_b_slab[dtype, NR, NR_VECS, NELTS](
                    b_view, bp_worker, pc, j0, kc, tile_n
                )
                comptime if STAGE_OK:
                    if staged:
                        _packed_jtile[MR, NR_VECS, NELTS, NR, KU, SHARED_A, PACK_A](
                            stage_view, a_view, ap_buf, ap_worker, bp_worker,
                            m, k, pc, kc, j0, tile_n, num_full_panels,
                            is_first_k,
                        )
                        continue
                _packed_jtile[MR, NR_VECS, NELTS, NR, KU, SHARED_A, PACK_A](
                    c_view, a_view, ap_buf, ap_worker, bp_worker, m, k, pc,
                    kc, j0, tile_n, num_full_panels, is_first_k,
                )

        # Staged: narrow this worker's columns of the f32 partial sums into C
        # once, after the last K-panel.
        comptime if STAGE_OK:
            if staged:
                var j_lo = jt0 * TILE_N
                var j_hi = min(n, jt1 * TILE_N)
                for i in range(m):
                    var src = stage_view.addr(i, j_lo)
                    var dst = c_view.addr(i, j_lo)
                    var j = 0
                    while j + NELTS <= j_hi - j_lo:
                        dst.unsafe_store(
                            offset=j,
                            val=src.unsafe_load[width=NELTS](offset=j).cast[dtype](),
                        )
                        j += NELTS
                    while j < j_hi - j_lo:
                        dst[j] = src[j].cast[dtype]()
                        j += 1

    fork_join(worker, num_workers)
    scratch.release()


# Floats between the workers' widened row-group buffers in `pack_b_only_2d`
# (two pages and a line, as nopack's _WORKER_GAP).
comptime _GROUP_GAP = 2064


@always_inline
def pack_b_only_2d[
    dtype: DType, MR: Int, NR: Int, KU: Int, FAST: Bool = False
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype]):
    """Pack-B-only GEMM parallelized over a 2D (column, MR-row-block) grid.

    The N-parallel pack-B-only path (dispatch's square-ish route) hands each
    worker whole NR-wide columns; when the column count is not a multiple of
    the worker count the last round leaves cores idle, and no TILE_N choice
    removes that (the unit of work is a whole column). This path makes the
    unit of work one MR x NR C tile instead and distributes the columns x
    row-blocks grid evenly across workers in column-major order.

    Each worker packs into a private [k][NR] buffer the columns its contiguous
    tile range touches, reusing it across that column's row blocks, so B is
    packed once per worker-column with at most one shared boundary column
    repacked per worker pair. Single K-panel: each tile is one sweep over the
    whole K and C is stored once, at any K. The depth is the caller's cache
    decision. Most routes gate it to k <= 2048; the 16-register small-box
    route admits a deeper K because its L2 budget already bounds K*N (see
    `_small_box` in dispatch.mojo). A reads from source unpacked.
    docs/DESIGN.md "Small-N square"."""
    comptime CDT = compute_dtype[dtype, FAST]()
    comptime NELTS = simd_width_of[CDT]()
    comptime NR_VECS = NR // NELTS
    # f16 reads A from an f32 copy: a broadcast of an f16 A element costs
    # two ALU ops on the FMA ports per row and K step, where an f32
    # broadcast from memory runs on a load port. f16 332x8180x128 ran the
    # grid at 341 GFLOPS from f16 A and 514 on the shared widened A of
    # `_prefill` (Emerald Rapids, 4 cores, no AMX-FP16).
    comptime WIDEN_A = (
        dtype == DType.float16 or dtype == DType.bfloat16
    ) and CDT == DType.float32

    var c_view = c.noalias_view()
    var a_view = a.noalias_view()
    var b_view = b.noalias_view()
    var m = a_view.rows
    var n = c_view.cols
    var k = a_view.cols

    var num_cols = ceildiv(n, NR)
    var num_i_panels = ceildiv(m, MR)
    var num_workers = num_physical_cores()

    # Split the grid by FMA work. A partial last column runs only the vectors
    # its live columns touch (see `partial_n_microkernel`), so its tiles cost
    # last_vecs where a full tile costs NR_VECS. Weighting them keeps the
    # worker that owns that column from finishing early while the others
    # carry the extra full tiles.
    var full_tiles = (num_cols - 1) * num_i_panels
    var last_vecs = ceildiv(n - (num_cols - 1) * NR, NELTS)
    # f64 with one or two columns past the last whole vector: those columns
    # run as dot products along K over the A rows (`_kpack_taildot`), from a
    # contiguous copy of them per worker, next to the last column's whole
    # vectors. As a vector of their own they cost a full 1-vector tile per
    # row block, 7 loads per 6 FMAs (300x129x500 ran 0.80x of 300x136x500).
    # Emerald Rapids, separate processes, 4 cores: 300x161x1000 1.15x,
    # 100x97x1000 1.11x, 300x130x500 1.10x, 300x129x500 1.09x, 1000x97x500
    # 1.09x; 1 core 100x97x1000 1.10x, 300x161x1000 1.08x.
    var tcols = 0
    comptime if dtype == DType.float64 and not WIDEN_A:
        var lc = n - (num_cols - 1) * NR
        if n > NR and 1 <= lc % NELTS <= 2:
            tcols = lc % NELTS
            last_vecs = max(1, lc // NELTS)
    var full_cost = full_tiles * NR_VECS
    var total_cost = full_cost + num_i_panels * last_vecs

    @always_inline
    def tile_at(cost: Int) {imm full_tiles, imm last_vecs, imm full_cost} -> Int:
        # The first tile (column-major) whose work starts at or after `cost`.
        if cost <= full_cost:
            return ceildiv(cost, NR_VECS)
        return full_tiles + ceildiv(cost - full_cost, last_vecs)

    # Row blocking. Walking a worker's columns one at a time down all the
    # rows streams the whole of A through the cache once per column, and from
    # about 2000 rows A no longer stays in L2 between columns (f32
    # 2500x3000x127 ran 10% slower than at 1000 rows). When every column a
    # worker owns fits in half of L2 once packed, the worker packs them all
    # up front and sweeps them in groups of MB_PANELS row blocks instead, so
    # the group's A rows stay cached across its columns. Past that budget
    # (deeper K) the packed columns themselves spill, and the column walk
    # stays.
    comptime MB_PANELS = 8
    var max_cols = 1
    for w in range(num_workers):
        var s = tile_at(total_cost * w // num_workers)
        var e = tile_at(total_cost * (w + 1) // num_workers)
        if s < e:
            max_cols = max(max_cols, (e - 1) // num_i_panels - s // num_i_panels + 1)
    var blocked = (
        num_i_panels > MB_PANELS
        and max_cols > 1
        and max_cols * k * NR * size_of[Scalar[CDT]]() <= (1 << 20)
    )
    var buf_cols = max_cols if blocked else 1

    # One private [k][NR] column buffer per worker (B packed lazily as the
    # worker crosses into each column it owns), or buf_cols of them when
    # row blocking.
    var bp_bytes = num_workers * buf_cols * k * NR * size_of[Scalar[CDT]]()
    var cur_off = (bp_bytes + 63) & ~63
    # f16: A widened to f32 once (see WIDEN_A), from 2 MB in: the widening
    # fork writes it row band by row band from every core, and a small call
    # that follows uses the workspace's first lines, which then sat
    # modified in other cores' caches (256^3 after 400x2600x400 0.87x).
    var aw_off = max(cur_off + num_workers * 64, 2 << 20) if WIDEN_A else cur_off + num_workers * 64
    # Row blocking widens A per row group instead: each worker widens the
    # group it takes into a private buffer (GROWS rows, a gap apart) and
    # runs its columns from there. Every worker then widens all of A once
    # (f16 reads hit the source, clean in shared caches), where the shared
    # copy was written by each core in a row band and read by all: the
    # tiles reading lines another core had just written ran ~10% slower
    # than f32 on its own A (845x459x1159, 1171x634x671, 400x400x1200).
    comptime GROWS = MB_PANELS * MR
    var gw = WIDEN_A and blocked
    var gw_per = (GROWS * k + _GROUP_GAP + 15) // 16 * 16
    var aw_bytes = 0
    comptime if WIDEN_A:
        aw_bytes = num_workers * gw_per * 4 if gw else (m * k * 4 + 63) & ~63
    # The tail columns' copies, k values per column and worker, last so the
    # other regions keep their places.
    var tb_off = (aw_off + aw_bytes + 63) & ~63
    var tb_per = (2 * k + 7) // 8 * 8
    var scratch = Scratch(tb_off + (num_workers * tb_per * size_of[Scalar[CDT]]() if tcols > 0 else 0))
    var bp_buf = scratch.ptr.unsafe_bitcast[Scalar[CDT]]()
    var tb_buf = (scratch.ptr + tb_off).unsafe_bitcast[Scalar[CDT]]()
    var aw = (scratch.ptr + aw_off).unsafe_bitcast[Float32]()
    # Each worker walks its static share through a cursor of its own (runs
    # of a quarter column of tiles, or one row group when row blocking), and
    # a worker that finishes takes what is left of the others' shares from
    # their cursors, packing the columns it lands in: this VM's vCPUs ran
    # identical shares up to 1.7x apart, and the call waited for the
    # slowest. On evenly fast cores the work and its order are the static
    # split's.
    var ch = max(4, num_i_panels // 4)
    var num_rg = ceildiv(num_i_panels, MB_PANELS)
    var cur = (scratch.ptr + cur_off).unsafe_bitcast[Int64]()
    for w in range(num_workers):
        cur[w * 8] = Int64(0 if blocked else tile_at(total_cost * w // num_workers))
    var cur_a = cur.unsafe_bitcast[Atomic[Int64]]()

    @always_inline
    def run_tile(ip: Int, jr: Int, cols: Int, bp_panel: Pointer[Scalar[CDT], MutAnyOrigin], tbw: Pointer[Scalar[CDT], MutUntrackedOrigin]) {imm c_view, imm a_view, imm aw, imm m, imm n, imm k, imm tcols}:
        var i0 = ip * MR
        var rows = min(MR, m - i0)
        comptime if dtype == DType.float64 and not WIDEN_A:
            if tcols > 0 and jr + cols == n:
                var cv = cols - tcols
                if cv > 0:
                    if rows == MR:
                        partial_n_microkernel[dtype, MR, NR_VECS, NELTS, NR, KU](
                            c_view.sub(i0, jr), a_view.addr(i0, 0), 1, k,
                            bp_panel, k, cv, True,
                        )
                    else:
                        masked_microkernel[dtype, MR, NR_VECS, NELTS, NR](
                            c_view.sub(i0, jr), a_view.sub(i0, 0), bp_panel, k,
                            rows, cv, True,
                        )
                _kpack_taildot_rows[CDT, MR, FIRST=True](
                    rows, tcols,
                    Pointer[Scalar[CDT], MutUntrackedOrigin](unsafe_from_address=Int(c_view.addr(i0, n - tcols))),
                    c_view.stride,
                    a_view.addr(i0, 0).unsafe_bitcast[Scalar[CDT]](), a_view.stride, tbw, k,
                )
                return
        comptime if WIDEN_A:
            var at = Tile(aw.as_imm(), m, k, k)
            if rows == MR and cols == NR:
                full_microkernel[dtype, MR, NR_VECS, NELTS, NR, KU](
                    c_view.sub(i0, jr), at.addr(i0, 0), 1, k,
                    bp_panel, k, True,
                )
            elif rows == MR:
                partial_n_microkernel[dtype, MR, NR_VECS, NELTS, NR, KU](
                    c_view.sub(i0, jr), at.addr(i0, 0), 1, k,
                    bp_panel, k, cols, True,
                )
            else:
                masked_microkernel[dtype, MR, NR_VECS, NELTS, NR](
                    c_view.sub(i0, jr), at.sub(i0, 0), bp_panel, k,
                    rows, cols, True,
                )
            return
        if rows == MR and cols == NR:
            full_microkernel[dtype, MR, NR_VECS, NELTS, NR, KU](
                c_view.sub(i0, jr), a_view.addr(i0, 0), 1, k,
                bp_panel, k, True,
            )
        elif rows == MR:
            # Partial trailing column with all MR rows live: the full
            # KU-unrolled sweep, masking only the C store.
            partial_n_microkernel[dtype, MR, NR_VECS, NELTS, NR, KU](
                c_view.sub(i0, jr), a_view.addr(i0, 0), 1, k,
                bp_panel, k, cols, True,
            )
        else:
            # M-remainder rows (and possibly a partial column too): the
            # masked kernel reads A unpacked with a per-row guard and
            # stores only the live rows/columns.
            masked_microkernel[dtype, MR, NR_VECS, NELTS, NR](
                c_view.sub(i0, jr), a_view.sub(i0, 0), bp_panel, k,
                rows, cols, True,
            )

    @always_inline
    def run_tile_g(ip: Int, jr: Int, cols: Int, bp_panel: Pointer[Scalar[CDT], MutAnyOrigin], ab: Pointer[Float32, MutUntrackedOrigin], g0: Int) {imm c_view, imm m, imm k}:
        # run_tile with A from a row group's widened buffer (rows from g0).
        var i0 = ip * MR
        var rows = min(MR, m - i0)
        var at = Tile(ab.as_imm(), GROWS, k, k)
        var li = i0 - g0 * MR
        if rows == MR and cols == NR:
            full_microkernel[dtype, MR, NR_VECS, NELTS, NR, KU](
                c_view.sub(i0, jr), at.addr(li, 0), 1, k, bp_panel, k, True,
            )
        elif rows == MR:
            partial_n_microkernel[dtype, MR, NR_VECS, NELTS, NR, KU](
                c_view.sub(i0, jr), at.addr(li, 0), 1, k, bp_panel, k, cols, True,
            )
        else:
            masked_microkernel[dtype, MR, NR_VECS, NELTS, NR](
                c_view.sub(i0, jr), at.sub(li, 0), bp_panel, k, rows, cols, True,
            )

    def worker(worker_id: Int) {imm a_view, imm aw, imm m, imm tcols, imm tb_buf, imm tb_per, imm num_cols, imm gw, imm gw_per, imm run_tile_g, imm b_view, mut bp_buf, imm n, imm k, imm num_i_panels, imm num_workers, imm total_cost, imm tile_at, imm run_tile, imm blocked, imm buf_cols, imm ch, imm num_rg, imm cur_a}:
        var bp_base = bp_buf + worker_id * buf_cols * k * NR
        var tbw = tb_buf + worker_id * tb_per

        @always_inline
        def copy_tail() {imm b_view, imm tbw, imm n, imm k, imm tcols}:
            for p in range(k):
                var src = b_view.addr(p, n - tcols)
                for t in range(tcols):
                    tbw[t * k + p] = src[t].cast[CDT]()
        # The columns packed in this worker's buffer: [have_s, have_e].
        var have_s = -1
        var have_e = -2
        for vv in range(num_workers):
            var v = (worker_id + vv) % num_workers
            var start = tile_at(total_cost * v // num_workers)
            var end = tile_at(total_cost * (v + 1) // num_workers)
            if start >= end:
                continue
            var cell = cur_a + v * 8
            if blocked:
                var col_s = start // num_i_panels
                var col_e = (end - 1) // num_i_panels
                while True:
                    var g = Int(cell[].fetch_add(1))
                    if g >= num_rg:
                        break
                    if have_s != col_s or have_e != col_e:
                        for col in range(col_s, col_e + 1):
                            var jr = col * NR
                            _pack_b_slab[dtype, NR, NR_VECS, NELTS](
                                b_view, bp_base + (col - col_s) * k * NR, 0, jr, k,
                                min(NR, n - jr),
                            )
                            if tcols > 0 and col == num_cols - 1:
                                copy_tail()
                        have_s = col_s
                        have_e = col_e
                    var g0 = g * MB_PANELS
                    comptime if WIDEN_A:
                        if gw:
                            var ab = aw + worker_id * gw_per
                            var widened = False
                            for col in range(col_s, col_e + 1):
                                var lo = max(g0, start - col * num_i_panels)
                                var hi = min(
                                    min(g0 + MB_PANELS, num_i_panels),
                                    end - col * num_i_panels,
                                )
                                if lo >= hi:
                                    continue
                                if not widened:
                                    var r0 = g0 * MR
                                    var r1 = min(m, (g0 + MB_PANELS) * MR)
                                    _widen_a_into(a_view, r0, r1 - r0, ab)
                                    widened = True
                                var jr = col * NR
                                var cols = min(NR, n - jr)
                                var bp_panel = bp_base + (col - col_s) * k * NR
                                for ip in range(lo, hi):
                                    run_tile_g(ip, jr, cols, bp_panel, ab, g0)
                            continue
                    for col in range(col_s, col_e + 1):
                        var lo = max(g0, start - col * num_i_panels)
                        var hi = min(
                            min(g0 + MB_PANELS, num_i_panels),
                            end - col * num_i_panels,
                        )
                        var jr = col * NR
                        var cols = min(NR, n - jr)
                        var bp_panel = bp_base + (col - col_s) * k * NR
                        for ip in range(lo, hi):
                            run_tile(ip, jr, cols, bp_panel, tbw)
                continue
            # Column-major flat index so a run walks down a column: the
            # worker packs a column once on entry and reuses it down the rows.
            while True:
                var u0 = Int(cell[].fetch_add(Int64(ch)))
                if u0 >= end:
                    break
                for u in range(u0, min(u0 + ch, end)):
                    var col = u // num_i_panels
                    var ip = u % num_i_panels
                    var jr = col * NR
                    var cols = min(NR, n - jr)
                    if col != have_s:
                        _pack_b_slab[dtype, NR, NR_VECS, NELTS](
                            b_view, bp_base, 0, jr, k, cols
                        )
                        if tcols > 0 and col == num_cols - 1:
                            copy_tail()
                        have_s = col
                        have_e = -2
                    run_tile(ip, jr, cols, bp_base, tbw)

    comptime if WIDEN_A:
        def widen(worker_id: Int) {imm a_view, imm aw, imm m, imm k, imm num_workers}:
            var r0 = m * worker_id // num_workers
            var r1 = m * (worker_id + 1) // num_workers
            if r1 > r0:
                _widen_a_into(a_view, r0, r1 - r0, aw + r0 * k)

        if not gw:
            fork_join(widen, num_workers)
    fork_join(worker, num_workers)
    scratch.release()


def pack_b_all_msplit[
    dtype: DType, MR: Int, NR: Int, KU: Int, FAST: Bool = False
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype]):
    """Pack all of B once (the workers share the packing by column panels),
    then split M: each worker walks its row blocks, every column panel per
    row block, so C is written row block by row block in long runs.

    For a shallow K with many rows and wide N: the column-major 2D grid
    (`pack_b_only_2d`) steps down C a whole row block per tile, and with K
    this short writing C costs as much as the FMAs. Here the packed B
    (K x N) must stay cache-resident for every worker, so callers gate it
    to a B within the L2."""
    comptime CDT = compute_dtype[dtype, FAST]()
    comptime NELTS = simd_width_of[CDT]()
    comptime NR_VECS = NR // NELTS

    var c_view = c.noalias_view()
    var a_view = a.noalias_view()
    var b_view = b.noalias_view()
    var m = a_view.rows
    var n = c_view.cols
    var k = a_view.cols
    var num_cols = ceildiv(n, NR)
    var num_i_panels = ceildiv(m, MR)
    var num_workers = num_physical_cores()

    var scratch = Scratch(num_cols * k * NR * size_of[Scalar[CDT]]())
    var bp_all = scratch.ptr.unsafe_bitcast[Scalar[CDT]]()

    def packer(worker_id: Int) {imm b_view, mut bp_all, imm n, imm k, imm num_cols, imm num_workers}:
        var c0 = num_cols * worker_id // num_workers
        var c1 = num_cols * (worker_id + 1) // num_workers
        for col in range(c0, c1):
            var jr = col * NR
            _pack_b_slab[dtype, NR, NR_VECS, NELTS](
                b_view, bp_all + col * k * NR, 0, jr, k, min(NR, n - jr)
            )

    fork_join(packer, num_workers)

    def worker(worker_id: Int) {imm c_view, imm a_view, mut bp_all, imm m, imm n, imm k, imm num_cols, imm num_i_panels, imm num_workers}:
        var p0 = num_i_panels * worker_id // num_workers
        var p1 = num_i_panels * (worker_id + 1) // num_workers
        for ip in range(p0, p1):
            var i0 = ip * MR
            var rows = min(MR, m - i0)
            for col in range(num_cols):
                var jr = col * NR
                var cols = min(NR, n - jr)
                var bp_panel = bp_all + col * k * NR
                if rows == MR and cols == NR:
                    full_microkernel[dtype, MR, NR_VECS, NELTS, NR, KU](
                        c_view.sub(i0, jr), a_view.addr(i0, 0), 1, k,
                        bp_panel, k, True,
                    )
                elif rows == MR:
                    partial_n_microkernel[dtype, MR, NR_VECS, NELTS, NR, KU](
                        c_view.sub(i0, jr), a_view.addr(i0, 0), 1, k,
                        bp_panel, k, cols, True,
                    )
                else:
                    masked_microkernel[dtype, MR, NR_VECS, NELTS, NR](
                        c_view.sub(i0, jr), a_view.sub(i0, 0), bp_panel, k,
                        rows, cols, True,
                    )

    fork_join(worker, num_workers)
    scratch.release()


@always_inline
def _packed_kslice[
    MR: Int, NR: Int, KC: Int, KU: Int, TILE_N: Int, dtype: DType,
    c_org: MutOrigin, a_org: ImmOrigin, b_org: ImmOrigin,
](
    cw: Tile[dtype, c_org],
    a_view: Tile[dtype, a_org],
    b_view: Tile[dtype, b_org],
    ap: Pointer[Scalar[dtype], MutUntrackedOrigin],
    bp: Pointer[Scalar[dtype], MutUntrackedOrigin],
    k0: Int,
    k1: Int,
    num_full_panels: Int,
):
    """One worker of `packed_ksplit_gemm`: all of `cw` (C or a partial)
    over the K slice [k0, k1), packed K-panel by K-panel."""
    comptime NELTS = simd_width_of[dtype]()
    comptime NR_VECS = NR // NELTS
    var m = a_view.rows
    var n = cw.cols
    for pc in range(k0, k1, KC):
        var kc = min(KC, k1 - pc)
        for ip in range(num_full_panels):
            _pack_a_panel[dtype, MR](a_view, ap + ip * MR * kc, ip * MR, pc, kc)
        for j0 in range(0, n, TILE_N):
            var tile_n = min(TILE_N, n - j0)
            _pack_b_slab[dtype, NR, NR_VECS, NELTS](b_view, bp, pc, j0, kc, tile_n)
            _packed_jtile[MR, NR_VECS, NELTS, NR, KU, False, True](
                cw, a_view, ap, ap, bp, m, a_view.cols, pc, kc, j0, tile_n,
                num_full_panels, pc == k0,
            )


def packed_ksplit_gemm[
    dtype: DType, MR: Int, NR: Int, KC: Int, KU: Int, TILE_N: Int,
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype]):
    """Packed C = A * B with K split across the cores: each worker runs the
    packed j-tile sweep of `packed_gemm` over all of C for its own K slice,
    into a private partial C (worker 0 straight into C), and a second pass
    sums the partials into C, each worker taking a band of rows.

    `packed_gemm` splits only N, so a few dozen rows over a deep K hand
    every core a handful of j-tiles: N=909 is 8 tiles of 128 columns (the
    last 13 wide) over 4 cores, and N=1280 is 10 tiles, so cores sit idle
    in the last round. Split by K the work divides evenly whatever N is,
    each core still packs and streams only its quarter of B, and the extra
    cost is the M x N partial sums. Unlike `ksplit_gemm` (no pack, for
    small M x N) B is packed per K-panel, so the slice's B need not stay in
    L2 across the row blocks. For storage dtypes that compute natively
    (f32, f64): the partials are kept in the storage dtype."""
    comptime CDT = compute_dtype[dtype]()
    comptime assert CDT == dtype, "packed_ksplit_gemm keeps partials in the storage dtype"
    comptime NELTS = simd_width_of[CDT]()
    comptime NR_VECS = NR // NELTS
    comptime ALIGN = 64 // size_of[Scalar[dtype]]()

    # With one core there is no K split to run: the sweep would pack all of
    # B for a few dozen rows. The column bands pack each B piece while the
    # first row block runs over it, and that ran ahead on one core
    # (Emerald Rapids, separate processes): f64 24x120x5000 1.32x,
    # 16x256x4000 1.31x, 6x500x5000 1.29x, 32x64x8000 1.27x, 10x500x3000
    # 1.17x, 64x384x5000 1.13x, 200x300x3000 1.13x, 33x722x1907 1.08x;
    # f32 73x909x3793 1.10x, 150x600x1500 1.09x, 79x1323x3380 1.08x, the
    # rest level.
    if num_physical_cores() == 1:
        colband_gemm[dtype, MR, 4, 2](c, a, b, 512)
        return

    var c_view = c.noalias_view()
    var a_view = a.noalias_view()
    var b_view = b.noalias_view()
    var m = a_view.rows
    var n = c_view.cols
    var k = a_view.cols
    var num_full_panels = m // MR

    # At most one worker per 64-deep slice, so every worker (worker 0 above
    # all, which writes C itself) owns a nonempty slice.
    var nw = max(1, min(num_physical_cores(), ceildiv(k, 64)))
    var mn = m * n
    var bp_per = ceildiv(min(TILE_N, n), NR) * KC * NR + KU * NR
    var ap_per = ceildiv(m, MR) * MR * KC
    var per = (bp_per + ap_per + ALIGN - 1) & ~(ALIGN - 1)
    var parts_off = nw * per
    var scratch = Scratch(
        (parts_off + max(1, (nw - 1) * mn)) * size_of[Scalar[dtype]]() + 64
    )
    var buf = scratch.ptr.unsafe_bitcast[Scalar[dtype]]()
    var parts = buf + parts_off
    # The pass flag sits past the partials. Both passes run through one
    # closure type, so the helpers that ran the K slices stay spinning for
    # the reduction (a second closure type would send them away and spawn
    # new ones).
    var phase = (parts + max(1, (nw - 1) * mn)).unsafe_bitcast[Int]()
    phase[0] = 0

    def job(wid: Int) {imm c_view, imm a_view, imm b_view, imm buf, imm parts, imm phase, imm m, imm n, imm k, imm nw, imm mn, imm per, imm bp_per, imm num_full_panels}:
        if phase[0] == 0:
            # K slices on 64-element boundaries, so each A row slice starts on a
            # cache line when A's rows do.
            var steps = ceildiv(k, 64)
            var k0 = min(k, ((wid * steps) // nw) * 64)
            var k1 = min(k, (((wid + 1) * steps) // nw) * 64)
            var bp = buf + wid * per
            var ap = bp + bp_per
            if wid == 0:
                _packed_kslice[MR, NR, KC, KU, TILE_N](
                    c_view, a_view, b_view, ap, bp, k0, k1, num_full_panels
                )
            else:
                _packed_kslice[MR, NR, KC, KU, TILE_N](
                    Tile(parts + (wid - 1) * mn, m, n, n), a_view, b_view, ap, bp,
                    k0, k1, num_full_panels,
                )
        else:
            # Sum the partials into C, each worker one band of rows.
            for r in range((wid * m) // nw, ((wid + 1) * m) // nw):
                var crow = c_view.row(r)
                for w in range(1, nw):
                    var src = parts + (w - 1) * mn + r * n
                    var e = 0
                    while e + NELTS <= n:
                        (crow + e).unsafe_store(
                            (crow + e).unsafe_load[width=NELTS]()
                            + (src + e).unsafe_load[width=NELTS]()
                        )
                        e += NELTS
                    while e < n:
                        crow[e] = crow[e] + src[e]
                        e += 1

    fork_join(job, nw)
    phase[0] = 1
    fork_join(job, nw)
    scratch.release()


# ===========================================================================
# Column bands with K chunks and a fused B pack
# ===========================================================================


@no_inline
def _cb_tile[
    dtype: DType, R: Int, PV: Int, KU: Int, FIRST: Bool,
    c_org: MutOrigin, a_org: ImmOrigin,
](
    cp: Pointer[Scalar[dtype], c_org], cstride: Int,
    ap: Pointer[Scalar[dtype], a_org], astride: Int,
    bp: Pointer[Scalar[dtype], MutUntrackedOrigin], kc: Int,
):
    """R rows x PV vectors of C (+)= A[R x kc] * one packed B piece
    (kc x PV vectors). FIRST writes C without reading it."""
    comptime NE = simd_width_of[dtype]()
    comptime NR = PV * NE
    var ct = Tile[dtype, c_org](cp, R, NR, cstride)
    var tile = RegisterTile[dtype, R, PV, NE]()
    comptime if FIRST:
        comptime for mr in range(R):
            prefetch[PrefetchOptions().for_write().high_locality().to_data_cache()](
                ct.row(mr)
            )
    else:
        tile.load(ct)
    var ku = kc - kc % KU
    var bi = bp.as_imm()
    for p0 in range(0, ku, KU):
        comptime for u in range(KU):
            tile.rank1_update(
                load_a_col[R, dtype](ap + (p0 + u), astride),
                load_b_row[PV, NE, dtype](bi + (p0 + u) * NR),
            )
    for p in range(ku, kc):
        tile.rank1_update(
            load_a_col[R, dtype](ap + p, astride),
            load_b_row[PV, NE, dtype](bi + p * NR),
        )
    tile.store(ct)


@no_inline
def _cb_tile_pack[
    dtype: DType, R: Int, PV: Int, FIRST: Bool, PFD: Int,
    c_org: MutOrigin, a_org: ImmOrigin, b_org: ImmOrigin,
](
    cp: Pointer[Scalar[dtype], c_org], cstride: Int,
    ap: Pointer[Scalar[dtype], a_org], astride: Int,
    bs: Pointer[Scalar[dtype], b_org], bstride: Int,
    bp: Pointer[Scalar[dtype], MutUntrackedOrigin], kc: Int,
):
    """`_cb_tile` reading B in place (rows `bstride` apart) and writing the
    packed piece [k][PV vectors] to `bp` as it goes. The first tile on a
    piece takes the place of a packing pass: the copy's cache misses are
    served under its FMAs. It asks for the B row PFD steps ahead."""
    comptime NE = simd_width_of[dtype]()
    comptime NR = PV * NE
    comptime LN = 64 // size_of[Scalar[dtype]]()
    var ct = Tile[dtype, c_org](cp, R, NR, cstride)
    var tile = RegisterTile[dtype, R, PV, NE]()
    comptime if FIRST:
        comptime for mr in range(R):
            prefetch[PrefetchOptions().for_write().high_locality().to_data_cache()](
                ct.row(mr)
            )
    else:
        tile.load(ct)
    for p in range(kc):
        var src = bs + p * bstride
        comptime for l in range(PV):
            prefetch[PrefetchOptions().for_read().high_locality().to_data_cache()](
                src + (PFD * bstride + l * LN)
            )
        prefetch[PrefetchOptions().for_read().high_locality().to_data_cache()](
            src + (PFD * bstride + NR - 1)
        )
        var bv = load_b_row[PV, NE, dtype](src)
        comptime for v in range(PV):
            (bp + p * NR).unsafe_store[width=NE](offset=v * NE, val=bv[v])
        tile.rank1_update(load_a_col[R, dtype](ap + p, astride), bv)
    tile.store(ct)


def colband_gemm[
    dtype: DType, MR: Int, MAXV: Int, KU: Int, PFD: Int = 8
](
    mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype], kc_req: Int
):
    """C = A * B over one band of C's columns per core, K cut into chunks
    of about `kc_req` steps, B packed by the first tile that needs it.

    Every core owns a band of whole vectors, cut into panels of at most MAXV
    vectors of even width (11 vectors run as 4 + 4 + 3), so no worker packs
    a column another one also packs and no panel is a lone vector. Inside a
    K chunk a worker takes one panel at a time: the first row block reads
    its kc x panel piece of B in place and writes the packed copy
    (`_cb_tile_pack`), the others run over the copy. A is read in place.

    The last K chunk is shared out through one cursor per band, a few row
    blocks at a time. A worker that finishes its own band takes what is
    left of the others' last chunks, packing the pieces it lands in, so a
    slow core does not hold the call. Earlier chunks stay with their owner:
    a tile of chunk c reads the C its chunk c - 1 wrote. Every C element
    sees the same sums in the same order whoever runs the tile.

    For a K panel of B per column that does not fit the L2 next to A
    (69x368x1133 f64), and for a shallow K whose A fits the L2
    (597x450x140), where the 2D grid's row blocking re-reads the packed
    columns."""
    comptime NE = simd_width_of[dtype]()
    comptime ES = size_of[Scalar[dtype]]()
    var c_view = c.noalias_view()
    var a_view = a.noalias_view()
    var b_view = b.noalias_view()
    var m = a_view.rows
    var n = c_view.cols
    var k = a_view.cols
    var nv = ceildiv(n, NE)
    var nw = max(1, min(num_physical_cores(), 64, nv))
    var kc = ceildiv(ceildiv(k, ceildiv(k, kc_req)), KU) * KU
    var p_last = (ceildiv(k, kc) - 1) * kc
    var rows_per = ceildiv(m, ceildiv(m, MR))
    var nblk = ceildiv(m, rows_per)
    var ch = max(1, nblk // 4)
    var c_ptr = c_view.ptr
    var bp_len = kc * MAXV * NE
    # Per worker: one B piece, then one MR x MAXV*NE tile for a ragged
    # last column.
    var per = ((bp_len + MR * MAXV * NE) * ES + 4095) & ~4095
    # Each worker keeps a 2 MB slot at the same place from call to call, so
    # the next call's workers do not write lines this call's workers left
    # modified in another core's L2 (f64 64^3 right after 33x722x1907 read
    # 0.88x of main with slots sized per call).
    if nw > 1:
        per = max(per, 2 << 20)
    var scratch = Scratch(nw * per)
    var base = scratch.ptr.unsafe_bitcast[Scalar[dtype]]()
    # One line per band: [0] the cursor over its last chunk's tiles,
    # [1] 0 until its worker starts, 1 while it runs the earlier chunks,
    # 2 once the last chunk is open.
    var cells = stack_allocation[64 * 8, Int64, alignment=64]()
    for w in range(nw):
        cells[w * 8] = 0
        cells[w * 8 + 1] = 0
    var cells_a = cells.unsafe_bitcast[Atomic[Int64]]()

    def worker(wid: Int) {imm c_ptr, imm a_view, imm b_view, imm base, imm m, imm n, imm k, imm nw, imm nv, imm kc, imm p_last, imm rows_per, imm nblk, imm ch, imm per, imm bp_len, imm cells_a}:
        var bp = base + wid * (per // ES)
        var tmp = bp + bp_len

        @always_inline
        def run_tiles(band: Int, pi: Int, p0: Int, kw: Int, ib0: Int, ib1: Int, have: Bool) {imm c_ptr, imm a_view, imm b_view, imm bp, imm tmp, imm m, imm n, imm nw, imm nv, imm rows_per}:
            # Row blocks [ib0, ib1) of panel `pi` of `band` over K steps
            # [p0, p0 + kw). `have`: this worker's buffer holds the piece.
            var v_lo = (band * nv) // nw
            var nvw = ((band + 1) * nv) // nw - v_lo
            var npan = ceildiv(nvw, MAXV)
            var pv = nvw // npan + (1 if pi < nvw % npan else 0)
            var j0 = (v_lo + pi * (nvw // npan) + min(pi, nvw % npan)) * NE
            var w = min(pv * NE, n - j0)
            var nr = pv * NE
            var ragged = w < nr
            var packed = have
            for ib in range(ib0, ib1):
                var i = ib * rows_per
                var r = min(rows_per, m - i)
                var cp = c_ptr + (i * n + j0)
                var ap = a_view.addr(i, p0)
                if not packed:
                    packed = True
                    if not ragged:
                        comptime for v in range(1, MAXV + 1):
                            if pv == v:
                                comptime for t in range(1, MR + 1):
                                    if r == t:
                                        if p0 == 0:
                                            _cb_tile_pack[dtype, t, v, True, PFD](
                                                cp, n, ap, a_view.stride,
                                                b_view.addr(p0, j0), b_view.stride, bp, kw,
                                            )
                                        else:
                                            _cb_tile_pack[dtype, t, v, False, PFD](
                                                cp, n, ap, a_view.stride,
                                                b_view.addr(p0, j0), b_view.stride, bp, kw,
                                            )
                        continue
                    # A ragged last column: copy it zero padded to whole
                    # vectors.
                    for p in range(kw):
                        var src = b_view.addr(p0 + p, j0)
                        var dst = bp + p * nr
                        for j in range(w):
                            dst[j] = src[j]
                        for j in range(w, nr):
                            dst[j] = Scalar[dtype](0)
                comptime for v in range(1, MAXV + 1):
                    if pv == v:
                        comptime for t in range(1, MR + 1):
                            if r == t:
                                if ragged:
                                    # Run the tile on a full-width copy.
                                    if p0 > 0:
                                        for rr in range(r):
                                            for j in range(w):
                                                tmp[rr * nr + j] = cp[rr * n + j]
                                        _cb_tile[dtype, t, v, KU, False](
                                            tmp, nr, ap, a_view.stride, bp, kw
                                        )
                                    else:
                                        _cb_tile[dtype, t, v, KU, True](
                                            tmp, nr, ap, a_view.stride, bp, kw
                                        )
                                    for rr in range(r):
                                        for j in range(w):
                                            cp[rr * n + j] = tmp[rr * nr + j]
                                elif p0 == 0:
                                    _cb_tile[dtype, t, v, KU, True](
                                        cp, n, ap, a_view.stride, bp, kw
                                    )
                                else:
                                    _cb_tile[dtype, t, v, KU, False](
                                        cp, n, ap, a_view.stride, bp, kw
                                    )

        @always_inline
        def take(band: Int) {imm run_tiles, imm nw, imm nv, imm nblk, imm ch, imm k, imm p_last, imm cells_a}:
            # Run what is left of `band`'s last K chunk.
            var nvw = ((band + 1) * nv) // nw - (band * nv) // nw
            var total = ceildiv(nvw, MAXV) * nblk
            var cell = cells_a + band * 8
            var have_pi = -1
            while True:
                if Int(cell[].load()) >= total:
                    break
                var u0 = Int(cell[].fetch_add(Int64(ch)))
                if u0 >= total:
                    break
                var u = u0
                var u1 = min(u0 + ch, total)
                while u < u1:
                    var pi = u // nblk
                    var ib = u % nblk
                    var ib1 = min(nblk, ib + (u1 - u))
                    run_tiles(band, pi, p_last, k - p_last, ib, ib1, have_pi == pi)
                    have_pi = pi
                    u += ib1 - ib

        var state = cells_a + (wid * 8 + 1)
        state[].store(1)
        var own_v = ((wid + 1) * nv) // nw - (wid * nv) // nw
        var own_pan = ceildiv(own_v, MAXV)
        for p0 in range(0, p_last, kc):
            for pi in range(own_pan):
                run_tiles(wid, pi, p0, kc, 0, nblk, False)
        state[].store(2)
        take(wid)
        # The other bands' last chunks. A band whose worker has started but
        # not reached its last chunk is waited for: a running thread holds
        # it. A band nobody has started is left to whoever starts it.
        while True:
            var pending = False
            for vv in range(1, nw):
                var v = (wid + vv) % nw
                var s = Int((cells_a + (v * 8 + 1))[].load())
                if s == 2:
                    take(v)
                elif s == 1:
                    pending = True
            if not pending:
                break
            llvm_intrinsic["llvm.x86.sse2.pause", NoneType]()

    fork_join(worker, nw)
    scratch.release()
