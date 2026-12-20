"""K split over packed B pieces with stealing, for thin N over a deep K.

The K range is cut into groups, `GM` per worker, each summed into a partial
C of its own. A worker runs its own groups in order, then takes the groups
other workers have not started yet. One group always runs whole on one
worker and in the same order, so the result is the same on every call.
Inside a group, B is copied piece by piece (about `kc_req` rows of K) into
contiguous panels padded to whole vectors, and every row block of A runs
over the piece before the next one is packed."""

from matmul.fork_join import fork_join
from matmul.matrix import Matrix
from matmul.microkernel import RegisterTile, load_a_col, load_b_row
from matmul.tile import Tile
from matmul.workspace import Scratch
from std.atomic import Atomic
from std.collections import Array
from std.math import ceildiv
from std.memory import unsafe_memcpy, unsafe_memset_zero, stack_allocation
from std.sys import num_physical_cores, simd_width_of, size_of
from std.sys.intrinsics import llvm_intrinsic


@no_inline
def _kpack_tile[
    dtype: DType, R: Int, PV: Int, a_org: ImmOrigin, FIRST: Bool
](
    cp: Pointer[Scalar[dtype], MutUntrackedOrigin], cstride: Int,
    ap: Pointer[Scalar[dtype], a_org], astride: Int,
    bp: Pointer[Scalar[dtype], MutUntrackedOrigin], kc: Int,
):
    """R rows x PV vectors of C (+)= A[R x kc] * one packed B panel
    (kc x PV vectors). FIRST writes C without reading it."""
    comptime NE = simd_width_of[dtype]()
    comptime NR = PV * NE
    var tile = RegisterTile[dtype, R, PV, NE]()
    comptime if not FIRST:
        tile.load(Tile[dtype, MutUntrackedOrigin](cp, R, NR, cstride))
    comptime KU = 4 if R <= 6 else 2
    var k4 = kc - kc % KU
    var bi = bp.as_imm()
    for p0 in range(0, k4, KU):
        comptime for u in range(KU):
            tile.rank1_update(
                load_a_col[R, dtype](ap + (p0 + u), astride),
                load_b_row[PV, NE, dtype](bi + (p0 + u) * NR),
            )
    for p in range(k4, kc):
        tile.rank1_update(
            load_a_col[R, dtype](ap + p, astride),
            load_b_row[PV, NE, dtype](bi + p * NR),
        )
    tile.store(Tile[dtype, MutUntrackedOrigin](cp, R, NR, cstride))


@always_inline
def _kpack_rows[
    dtype: DType, MR: Int, MAXV: Int, a_org: ImmOrigin, FIRST: Bool
](
    r: Int, pv: Int,
    cp: Pointer[Scalar[dtype], MutUntrackedOrigin], cstride: Int,
    ap: Pointer[Scalar[dtype], a_org], astride: Int,
    bp: Pointer[Scalar[dtype], MutUntrackedOrigin], kc: Int,
):
    comptime for v in range(1, MAXV + 1):
        if pv == v:
            comptime for t in range(1, MR + 1):
                if r == t:
                    _kpack_tile[dtype, t, v, FIRST=FIRST](cp, cstride, ap, astride, bp, kc)


@no_inline
def _kpack_taildot[
    dtype: DType, R: Int, T: Int, a_org: ImmOrigin, FIRST: Bool
](
    cp: Pointer[Scalar[dtype], MutUntrackedOrigin], cstride: Int,
    ap: Pointer[Scalar[dtype], a_org], astride: Int,
    tb: Pointer[Scalar[dtype], MutUntrackedOrigin], kw: Int,
):
    """C[R rows x T columns] (+)= A[R x kw] * the T tail columns of a B
    piece, column t packed as kw contiguous values at tb + t * kw. Each
    element is one dot product along K; one pass over the A rows serves
    every column, two vectors per step for one column."""
    comptime NE = simd_width_of[dtype]()
    comptime U = 2 if T == 1 else 1
    comptime STEP = U * NE
    var tbi = tb.as_imm()
    var kv = kw - kw % STEP
    var acc = Array[SIMD[dtype, NE], R * T * U](fill=SIMD[dtype, NE](0))
    for p in range(0, kv, STEP):
        var bv = Array[SIMD[dtype, NE], T * U](uninitialized=True)
        comptime for t in range(T):
            comptime for u in range(U):
                bv[t * U + u] = (tbi + t * kw + p + u * NE).unsafe_load[width=NE]()
        comptime for r in range(R):
            comptime for u in range(U):
                var av = (ap + r * astride + p + u * NE).unsafe_load[width=NE]()
                comptime for t in range(T):
                    acc[(r * T + t) * U + u] = av.fma(bv[t * U + u], acc[(r * T + t) * U + u])
    comptime for r in range(R):
        var ar = ap + r * astride
        comptime for t in range(T):
            var sv = acc[(r * T + t) * U]
            comptime if U == 2:
                sv += acc[(r * T + t) * U + 1]
            var s = sv.reduce_add()
            var bt = tbi + t * kw
            for p in range(kv, kw):
                s += ar[p] * bt[p]
            var dst = cp + r * cstride + t
            comptime if FIRST:
                dst[] = s
            else:
                dst[] = dst[] + s


@always_inline
def _kpack_taildot_rows[
    dtype: DType, MR: Int, a_org: ImmOrigin, FIRST: Bool
](
    r: Int, tcols: Int,
    cp: Pointer[Scalar[dtype], MutUntrackedOrigin], cstride: Int,
    ap: Pointer[Scalar[dtype], a_org], astride: Int,
    tb: Pointer[Scalar[dtype], MutUntrackedOrigin], kw: Int,
):
    comptime for t in range(1, MR + 1):
        if r == t:
            if tcols == 1:
                _kpack_taildot[dtype, t, 1, FIRST=FIRST](cp, cstride, ap, astride, tb, kw)
            else:
                _kpack_taildot[dtype, t, 2, FIRST=FIRST](cp, cstride, ap, astride, tb, kw)


def ksplit_packed_gemm[
    dtype: DType, MR: Int, MAXV: Int, GM: Int, KG: Int = 64, FUSE: Bool = False
](
    mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype], kc_req: Int
):
    """C = A * B, K split into GM groups per worker with packed B pieces of
    about `kc_req` rows (see the module docstring). The column vectors are
    shared out evenly over ceil(vectors / MAXV) panels (5 vectors run as
    3 + 2), so no panel is a lone vector. A second pass of the same closure
    adds the partials into C, rows split over the workers.

    f16 and bf16 compute in f32 (`WIDEN`): B pieces widen as they pack, each
    worker widens the A columns of its piece (all rows, kc deep) into its own
    buffer, and the f32 partials narrow into C when they are added."""
    comptime WIDEN = dtype == DType.float16 or dtype == DType.bfloat16
    comptime CDT = DType.float32 if WIDEN else dtype
    comptime NE = simd_width_of[CDT]()
    var c_view = c.noalias_view()
    var a_view = a.noalias_view()
    var b_view = b.noalias_view()
    var m = a_view.rows
    var n = c_view.cols
    var k = a_view.cols
    var nw = max(1, min(num_physical_cores(), 64, ceildiv(k, 64)))
    # Group boundaries fall on multiples of KG. At 64 the groups of a K that
    # is not a multiple of 64 * nw differ by up to 64 steps (K = 1133 on 4
    # cores: 256, 320, 256, 301), and the call waits for the longest.
    var steps = ceildiv(k, KG)
    var ng = max(1, min(nw * GM, ceildiv(k, 64)))
    var gper = ceildiv(ng, nw)
    var nv = ceildiv(n, NE)
    var nvw = nv * NE
    # f64 with one or two columns past the last whole vector: those columns
    # run as dot products along K next to the panels of whole vectors
    # (`_kpack_taildot`), where a vector of their own made every row block
    # pay a full vector of FMAs per K step for them (N = 65 is 9 vectors,
    # three panels of 3, for 8 1/8 vectors of work). Emerald Rapids,
    # separate processes, 4 cores: 3106x65x8172 1.15x, 3106x66x8172 1.11x,
    # 200x130x8000 1.12x; 1 core 3106x65x8172 1.09x, 3106x66x8172 1.10x,
    # 89x89x18833 1.06x; the rest level.
    var tcols = 0
    comptime if dtype == DType.float64:
        if n > NE and 1 <= n % NE <= 2:
            tcols = n % NE
    var nvp = nv - (1 if tcols > 0 else 0)
    var npan = ceildiv(nvp, MAXV)
    var gmax = ceildiv(steps, ng) * KG
    var npc = ceildiv(gmax, kc_req)
    var kc = ceildiv(ceildiv(gmax, npc), NE) * NE
    # One cursor per worker, a cache line apart.
    var cur = stack_allocation[64 * 8, Int64, alignment=64]()
    for w in range(nw):
        cur[w * 8] = Int64(w * gper)
    var cur_a = cur.unsafe_bitcast[Atomic[Int64]]()
    var c_len = m * nvw
    var bp_len = kc * nvw
    # WIDEN: each worker's f32 copy of the A columns of its piece.
    var ap_len = ((m * kc + 15) // 16 * 16) if WIDEN else 0
    var scratch = Scratch((ng * c_len + nw * (bp_len + ap_len)) * size_of[Scalar[CDT]]() + 64)
    var base = scratch.ptr.unsafe_bitcast[Scalar[CDT]]()
    var c_ptr = c_view.ptr
    var phase = 0
    # FUSE: groups finished so far, on a cache line of its own.
    var done_cell = stack_allocation[8, Int64, alignment=64]()
    done_cell[0] = 0
    var done_a = done_cell.unsafe_bitcast[Atomic[Int64]]()

    def worker(wid: Int) {imm phase, imm c_ptr, imm a_view, imm b_view, imm base, imm m, imm n, imm k, imm nw, imm ng, imm gper, imm nv, imm nvp, imm tcols, imm nvw, imm npan, imm kc, imm c_len, imm bp_len, imm ap_len, imm steps, imm cur_a, imm done_a}:
        @always_inline
        def add_rows() {imm c_ptr, imm base, imm m, imm n, imm nw, imm ng, imm nvw, imm c_len, imm wid}:
            # C = the partials added in group order.
            var rp = ceildiv(m, nw)
            for i in range(wid * rp, min(m, (wid + 1) * rp)):
                var crow = c_ptr + i * n
                var j = 0
                while j + NE <= n:
                    var s = (base + i * nvw + j).unsafe_load[width=NE]()
                    for g in range(1, ng):
                        s += (base + g * c_len + i * nvw + j).unsafe_load[width=NE]()
                    (crow + j).unsafe_store(s.cast[dtype]())
                    j += NE
                while j < n:
                    var s1 = base[i * nvw + j]
                    for g in range(1, ng):
                        s1 += base[g * c_len + i * nvw + j]
                    crow[j] = s1.cast[dtype]()
                    j += 1

        if phase == 1:
            add_rows()
            return
        var bp = base + ng * c_len + wid * (bp_len + ap_len)
        var apw = bp + bp_len
        for vv in range(nw):
            var v = (wid + vv) % nw
            var e = min((v + 1) * gper, ng)
            while True:
                var g = Int((cur_a + v * 8)[].fetch_add(1))
                if g >= e:
                    break
                var cp = base + g * c_len
                var k0 = min(k, ((g * steps) // ng) * KG)
                var k1 = min(k, (((g + 1) * steps) // ng) * KG)
                for p0 in range(k0, k1, kc):
                    var kw = min(kc, k1 - p0)
                    # Pack this piece of B panel by panel, zero padded to
                    # whole vectors.
                    var v0 = 0
                    var boff = 0
                    for pi in range(npan):
                        var pv = nvp // npan + (1 if pi < nvp % npan else 0)
                        var j0 = v0 * NE
                        var w = min(pv * NE, n - j0)
                        var dst = bp + boff
                        if w < pv * NE:
                            unsafe_memset_zero(dst, kw * pv * NE)
                        for p in range(kw):
                            comptime if WIDEN:
                                var s = b_view.addr(p0 + p, j0)
                                var d = dst + p * pv * NE
                                var j = 0
                                while j + NE <= w:
                                    (d + j).unsafe_store((s + j).unsafe_load[width=NE]().cast[CDT]())
                                    j += NE
                                while j < w:
                                    d[j] = s[j].cast[CDT]()
                                    j += 1
                            else:
                                unsafe_memcpy(dest=dst + p * pv * NE, src=b_view.addr(p0 + p, j0).unsafe_bitcast[Scalar[CDT]](), count=w)
                        v0 += pv
                        boff += kw * pv * NE
                    # The tail columns, each as kw contiguous values.
                    var tb = bp + boff
                    comptime if not WIDEN:
                        if tcols > 0:
                            for p in range(kw):
                                var s = b_view.addr(p0 + p, nvp * NE).unsafe_bitcast[Scalar[CDT]]()
                                for t in range(tcols):
                                    tb[t * kw + p] = s[t]
                    comptime if WIDEN:
                        # The A columns of this piece, all rows, as f32 at
                        # stride kw.
                        for r in range(m):
                            var s = a_view.addr(r, p0)
                            var d = apw + r * kw
                            var j = 0
                            while j + NE <= kw:
                                (d + j).unsafe_store((s + j).unsafe_load[width=NE]().cast[CDT]())
                                j += NE
                            while j < kw:
                                d[j] = s[j].cast[CDT]()
                                j += 1
                    for i in range(0, m, MR):
                        var r = min(MR, m - i)
                        v0 = 0
                        boff = 0
                        for pi in range(npan):
                            var pv = nvp // npan + (1 if pi < nvp % npan else 0)
                            comptime if WIDEN:
                                if p0 == k0:
                                    _kpack_rows[CDT, MR, MAXV, FIRST=True](
                                        r, pv, cp + i * nvw + v0 * NE, nvw,
                                        (apw + i * kw).as_imm(), kw, bp + boff, kw,
                                    )
                                else:
                                    _kpack_rows[CDT, MR, MAXV, FIRST=False](
                                        r, pv, cp + i * nvw + v0 * NE, nvw,
                                        (apw + i * kw).as_imm(), kw, bp + boff, kw,
                                    )
                            else:
                                if p0 == k0:
                                    _kpack_rows[CDT, MR, MAXV, FIRST=True](
                                        r, pv, cp + i * nvw + v0 * NE, nvw,
                                        a_view.addr(i, p0).unsafe_bitcast[Scalar[CDT]](), a_view.stride, bp + boff, kw,
                                    )
                                else:
                                    _kpack_rows[CDT, MR, MAXV, FIRST=False](
                                        r, pv, cp + i * nvw + v0 * NE, nvw,
                                        a_view.addr(i, p0).unsafe_bitcast[Scalar[CDT]](), a_view.stride, bp + boff, kw,
                                    )
                            v0 += pv
                            boff += kw * pv * NE
                        comptime if not WIDEN:
                            if tcols > 0:
                                if p0 == k0:
                                    _kpack_taildot_rows[CDT, MR, FIRST=True](
                                        r, tcols, cp + i * nvw + nvp * NE, nvw,
                                        a_view.addr(i, p0).unsafe_bitcast[Scalar[CDT]](), a_view.stride, tb, kw,
                                    )
                                else:
                                    _kpack_taildot_rows[CDT, MR, FIRST=False](
                                        r, tcols, cp + i * nvw + nvp * NE, nvw,
                                        a_view.addr(i, p0).unsafe_bitcast[Scalar[CDT]](), a_view.stride, tb, kw,
                                    )
                comptime if FUSE:
                    _ = done_a[].fetch_add(1)
        comptime if FUSE:
            # One fork-join instead of two. Every group is claimed by now,
            # each by a thread that is running it (a thread waits here only
            # after its own claims are finished), so the wait ends; then
            # this index adds its rows of the partials into C.
            while Int(done_a[].load()) < ng:
                llvm_intrinsic["llvm.x86.sse2.pause", NoneType]()
            add_rows()

    fork_join(worker, nw)
    comptime if not FUSE:
        phase = 1
        fork_join(worker, nw)
    scratch.release()
