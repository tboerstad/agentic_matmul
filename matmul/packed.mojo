"""The packed GEMM drivers: the workhorse prefill kernel and the 2D grid.

`packed_gemm` packs A and B into cache-friendly panels and runs the
register-tile micro-kernel over them, parallelized across N (j-tiles).
`pack_b_only_2d` is its single-K-panel sibling for shapes whose column count
splits the cores unevenly: it packs only B and distributes a 2D
(column, MR-row-block) tile grid across workers. The dispatch in
`dispatch.mojo` decides which shapes run which driver.
"""

from matmul.fork_join import fork_join
from matmul.matrix import Matrix
from matmul.microkernel import (
    compute_dtype,
    full_microkernel,
    masked_microkernel,
    partial_n_microkernel,
)
from matmul.tile import Tile
from matmul.workspace import Scratch
from std.atomic import Atomic
from std.math import ceildiv
from std.sys import num_physical_cores, simd_width_of, size_of
from std.sys.intrinsics import prefetch, PrefetchOptions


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
    dtype in the same touch (a no-op cast when they match). For float16
    widening to float32, converting 8 elements per row lets LLVM emit one
    vector conversion instead of one per scalar."""
    comptime if dtype == DType.float16 and pdtype != dtype:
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
    var scratch = Scratch(bp_bytes + ap_bytes + stage_bytes + 64)
    var bp_buf = scratch.ptr.unsafe_bitcast[Scalar[CDT]]()
    # With A read unpacked and C written in place, every j-tile is a job of
    # its own (all of its K-panels in order), so the workers claim j-tiles
    # from a shared counter instead of taking an even share each: the vCPUs
    # of this VM ran the same share 116-216 ms apart (2048^3 f32), and the
    # call waited for the slowest.
    var dynamic = (
        not PACK_A and not staged and num_j_tiles > num_workers
        and m * n * k >= (1 << 25)
    )
    var ctr_p = (scratch.ptr + bp_bytes + ap_bytes + stage_bytes).unsafe_bitcast[Int64]()
    ctr_p[0] = 0
    var ctr = ctr_p.unsafe_bitcast[Atomic[Int64]]()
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

    def worker(worker_id: Int) {imm c_view, imm a_view, imm b_view, mut bp_buf, mut ap_buf, imm m, imm n, imm k, imm num_j_tiles, imm num_full_panels, imm num_workers, imm bp_per_worker, imm ap_per_worker, imm staged, imm stage_view, imm dynamic, imm ctr}:
        comptime if not PACK_A:
            if dynamic:
                var bp_w = bp_buf + worker_id * bp_per_worker
                while True:
                    var jt = Int(ctr[].fetch_add(1))
                    if jt >= num_j_tiles:
                        return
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
    var scratch = Scratch(bp_bytes + 64)
    var bp_buf = scratch.ptr.unsafe_bitcast[Scalar[CDT]]()
    # Unblocked, the workers claim runs of CH tiles (column-major) from a
    # shared counter instead of an even share each: this VM's vCPUs ran
    # identical shares up to 1.7x apart, and the call waited for the
    # slowest. A run that enters a column packs it, so a column is packed
    # by at most a few workers.
    var total_units = num_cols * num_i_panels
    var ch = max(4, ceildiv(total_units, num_workers * 8))
    var ctr_p = (scratch.ptr + bp_bytes).unsafe_bitcast[Int64]()
    ctr_p[0] = 0
    var ctr = ctr_p.unsafe_bitcast[Atomic[Int64]]()

    @always_inline
    def run_tile(ip: Int, jr: Int, cols: Int, bp_panel: Pointer[Scalar[CDT], MutAnyOrigin]) {imm c_view, imm a_view, imm m, imm k}:
        var i0 = ip * MR
        var rows = min(MR, m - i0)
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

    var dynamic = m * n * k >= (1 << 25)
    # Row blocked and dynamic: the columns go in groups of buf_cols, and a
    # job is one group of MB_PANELS row blocks across one column group. A
    # worker packs a column group when it first takes a job there.
    var num_cg = ceildiv(num_cols, buf_cols)
    var num_rg = ceildiv(num_i_panels, MB_PANELS)
    def worker(worker_id: Int) {imm b_view, mut bp_buf, imm n, imm k, imm num_i_panels, imm num_workers, imm total_cost, imm tile_at, imm run_tile, imm blocked, imm buf_cols, imm total_units, imm ch, imm ctr, imm dynamic, imm num_cg, imm num_rg, imm num_cols}:
        if dynamic and blocked:
            var bp_g = bp_buf + worker_id * buf_cols * k * NR
            var cur_g = -1
            while True:
                var u = Int(ctr[].fetch_add(1))
                if u >= num_cg * num_rg:
                    return
                var g = u // num_rg
                var g0 = (u % num_rg) * MB_PANELS
                var c0 = g * buf_cols
                var c1 = min(num_cols, c0 + buf_cols)
                if g != cur_g:
                    for col in range(c0, c1):
                        var jr = col * NR
                        _pack_b_slab[dtype, NR, NR_VECS, NELTS](
                            b_view, bp_g + (col - c0) * k * NR, 0, jr, k,
                            min(NR, n - jr),
                        )
                    cur_g = g
                for col in range(c0, c1):
                    var jr = col * NR
                    var cols = min(NR, n - jr)
                    var bp_panel = bp_g + (col - c0) * k * NR
                    for ip in range(g0, min(g0 + MB_PANELS, num_i_panels)):
                        run_tile(ip, jr, cols, bp_panel)
        if dynamic:
            var bp_w = bp_buf + worker_id * k * NR
            var cur = -1
            while True:
                var s0 = Int(ctr[].fetch_add(Int64(ch)))
                if s0 >= total_units:
                    return
                for u in range(s0, min(s0 + ch, total_units)):
                    var col = u // num_i_panels
                    var jr = col * NR
                    var cols = min(NR, n - jr)
                    if col != cur:
                        _pack_b_slab[dtype, NR, NR_VECS, NELTS](
                            b_view, bp_w, 0, jr, k, cols
                        )
                        cur = col
                    run_tile(u % num_i_panels, jr, cols, bp_w)
        var start = tile_at(total_cost * worker_id // num_workers)
        var end = tile_at(total_cost * (worker_id + 1) // num_workers)
        if start >= end:
            return
        var bp_base = bp_buf + worker_id * buf_cols * k * NR
        if not blocked:
            var cur_col = -1
            # Column-major flat index so the worker's contiguous slice walks
            # whole columns: it packs a column once on entry and reuses it
            # down the rows.
            for u in range(start, end):
                var col = u // num_i_panels
                var ip = u % num_i_panels
                var jr = col * NR
                var cols = min(NR, n - jr)
                if col != cur_col:
                    _pack_b_slab[dtype, NR, NR_VECS, NELTS](
                        b_view, bp_base, 0, jr, k, cols
                    )
                    cur_col = col
                run_tile(ip, jr, cols, bp_base)
            return
        # Row blocked: the worker packs all its columns up front.
        var col_s = start // num_i_panels
        var col_e = (end - 1) // num_i_panels
        for col in range(col_s, col_e + 1):
            var jr = col * NR
            _pack_b_slab[dtype, NR, NR_VECS, NELTS](
                b_view, bp_base + (col - col_s) * k * NR, 0, jr, k,
                min(NR, n - jr),
            )
        for g0 in range(0, num_i_panels, MB_PANELS):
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
                    run_tile(ip, jr, cols, bp_panel)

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
