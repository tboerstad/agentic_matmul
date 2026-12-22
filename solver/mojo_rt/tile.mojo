"""Architecture-parametric Mojo register-tile, packing, and row-dot primitives."""

from max.algorithm import parallelize
from matmul.fork_join import fork_join
from matmul.matrix import Matrix
from solver.mojo_rt.workspace import Workspace
from std.collections import Array
from std.memory import stack_allocation
from std.sys import simd_width_of, size_of
from std.sys.intrinsics import (
    PrefetchOptions,
    masked_load,
    masked_store,
    prefetch,
)


@always_inline
def _lane_iota[W: Int]() -> SIMD[DType.int32, W]:
    """Return lane indices `[0, 1, ..., W - 1]` as an int32 SIMD vector."""
    var lane = SIMD[DType.int32, W]()
    comptime for e in range(W):
        lane[e] = Int32(e)
    return lane


@always_inline
def _store_row_vecs[
    cdtype: DType,
    sd_c: DType,
    NV: Int,
    N_ACC: Int,
    co: MutOrigin,
](
    c_row: Pointer[Scalar[sd_c], co],
    acc: Array[SIMD[cdtype, simd_width_of[cdtype]()], N_ACC],
    row_base: Int,
    cols: Int,
    accumulate: Bool,
    lane: SIMD[DType.int32, simd_width_of[cdtype]()],
):
    """Store one row of `NV` accumulator vectors with full/masked tail handling."""
    comptime W = simd_width_of[cdtype]()
    comptime for v in range(NV):
        var col0 = v * W
        var dst = c_row.unsafe_offset(col0)
        var val = acc[row_base + v]
        if col0 + W <= cols:
            if accumulate:
                val = dst.unsafe_load[width=W]().cast[cdtype]() + val
            dst.unsafe_store(val.cast[sd_c]())
        elif col0 < cols:
            var mask = lane.lt(SIMD[DType.int32, W](Int32(cols - col0)))
            if accumulate:
                var prev = masked_load[W](
                    dst, mask, SIMD[sd_c, W](0)
                ).cast[cdtype]()
                val = prev + val
            masked_store[W](val.cast[sd_c](), dst, mask=mask)


@always_inline
def _tile_k_step[
    cdtype: DType,
    sd_a: DType,
    sd_b: DType,
    MR: Int,
    NV: Int,
    NH: Int,
    SETS: Int,
    BPF: Int,
    SLOT_OFF: Int,
    ao: Origin,
    bo: Origin,
](
    ak: Pointer[Scalar[sd_a], ao],
    a_rs: Int,
    bk: Pointer[Scalar[sd_b], bo],
    b_ks: Int,
    mut acc: Array[SIMD[cdtype, simd_width_of[cdtype]()], max(1, MR * NV * SETS)],
    mut acc_h: Array[
        SIMD[
            cdtype,
            simd_width_of[cdtype]() // 2 if simd_width_of[cdtype]() >= 2 else 1,
        ],
        max(1, MR * SETS * NH),
    ],
    mut bv: Array[SIMD[cdtype, simd_width_of[cdtype]()], max(1, NV)],
):
    comptime W = simd_width_of[cdtype]()
    comptime HW = W // 2 if W >= 2 else 1
    comptime NR = NV * W + NH * (W // 2)
    comptime LPE = 64 // size_of[Scalar[sd_b]]()

    comptime if BPF > 0:
        comptime for v in range((NR + LPE - 1) // LPE):
            prefetch[
                PrefetchOptions().for_read().high_locality().to_data_cache()
            ](bk.unsafe_offset(BPF * b_ks + v * LPE))
    comptime if NV > 0:
        comptime for v in range(NV):
            bv[v] = (
                bk.unsafe_offset(v * W)
                .unsafe_load[width=W]()
                .cast[cdtype]()
            )
    var bh = SIMD[cdtype, HW](0)
    comptime if NH == 1:
        bh = (
            bk.unsafe_offset(NV * W)
            .unsafe_load[width=HW]()
            .cast[cdtype]()
        )
    comptime if NV > 0 or NH == 1:
        comptime for r in range(MR):
            var av_s = ak[unsafe_offset = r * a_rs].cast[cdtype]()
            comptime if NV > 0:
                var av = SIMD[cdtype, W](av_s)
                comptime for v in range(NV):
                    comptime SLOT = SLOT_OFF * NV + r * NV + v
                    acc[SLOT] = av.fma(bv[v], acc[SLOT])
            comptime if NH == 1:
                var avh = SIMD[cdtype, HW](av_s)
                comptime HSLOT = SLOT_OFF * MR + r
                acc_h[HSLOT] = avh.fma(bh, acc_h[HSLOT])


@always_inline
def _store_full_tile[
    cdtype: DType,
    sd_c: DType,
    MR: Int,
    NV: Int,
    NH: Int,
    SETS: Int,
    ALLOW_ACC: Bool,
    co: MutOrigin,
](
    c: Pointer[Scalar[sd_c], co],
    c_rs: Int,
    acc: Array[SIMD[cdtype, simd_width_of[cdtype]()], max(1, MR * NV * SETS)],
    acc_h: Array[
        SIMD[
            cdtype,
            simd_width_of[cdtype]() // 2 if simd_width_of[cdtype]() >= 2 else 1,
        ],
        max(1, MR * SETS * NH),
    ],
    accumulate: Bool,
):
    comptime W = simd_width_of[cdtype]()
    comptime HW = W // 2 if W >= 2 else 1
    comptime if ALLOW_ACC:
        if accumulate:
            comptime for r in range(MR):
                comptime if NV > 0:
                    comptime for v in range(NV):
                        var dst = c.unsafe_offset(r * c_rs + v * W)
                        var cur = dst.unsafe_load[width=W]().cast[cdtype]()
                        dst.unsafe_store((cur + acc[r * NV + v]).cast[sd_c]())
                comptime if NH == 1:
                    var dst_h = c.unsafe_offset(r * c_rs + NV * W)
                    var cur_h = dst_h.unsafe_load[width=HW]().cast[cdtype]()
                    dst_h.unsafe_store((cur_h + acc_h[r]).cast[sd_c]())
            return
    comptime for r in range(MR):
        comptime if NV > 0:
            comptime for v in range(NV):
                c.unsafe_offset(r * c_rs + v * W).unsafe_store(
                    acc[r * NV + v].cast[sd_c]()
                )
        comptime if NH == 1:
            c.unsafe_offset(r * c_rs + NV * W).unsafe_store(
                acc_h[r].cast[sd_c]()
            )


@always_inline
def tile_core[
    cdtype: DType,
    sd_c: DType,
    sd_a: DType,
    sd_b: DType,
    MR: Int,
    NV: Int,
    NH: Int,
    KU: Int,
    PFL: Int,
    BPF: Int,
    FULL_N: Bool,
    co: MutOrigin,
    ao: Origin,
    bo: Origin,
    po: Origin,
](
    c: Pointer[Scalar[sd_c], co],
    c_rs: Int,
    a: Pointer[Scalar[sd_a], ao],
    a_rs: Int,
    a_ks: Int,
    b: Pointer[Scalar[sd_b], bo],
    b_ks: Int,
    kc: Int,
    cols: Int,
    accumulate: Bool,
    pf: Pointer[Scalar[sd_b], po],
    pf_stride: Int,
):
    """MR x (NV * W + NH * (W // 2)) GEMM micro-kernel over `kc` K steps."""
    comptime W = simd_width_of[cdtype]()
    comptime HW = W // 2 if W >= 2 else 1
    comptime NR = NV * W + NH * (W // 2)
    comptime SETS = KU if MR == 1 else 1
    comptime LPE = 64 // size_of[Scalar[sd_b]]()

    var acc = Array[SIMD[cdtype, W], max(1, MR * NV * SETS)](uninitialized=True)
    comptime if NV > 0:
        comptime for i in range(MR * NV * SETS):
            acc[i] = SIMD[cdtype, W](0)

    var acc_h = Array[SIMD[cdtype, HW], max(1, MR * SETS * NH)](
        uninitialized=True
    )
    comptime if NH == 1:
        comptime for i in range(MR * SETS):
            acc_h[i] = SIMD[cdtype, HW](0)

    comptime if FULL_N:
        comptime for r in range(MR):
            prefetch[
                PrefetchOptions().for_write().high_locality().to_data_cache()
            ](c.unsafe_offset(r * c_rs))
        comptime if SETS == 1:
            if accumulate:
                comptime for r in range(MR):
                    comptime if NV > 0:
                        comptime for v in range(NV):
                            acc[r * NV + v] = (
                                c.unsafe_offset(r * c_rs + v * W)
                                .unsafe_load[width=W]()
                                .cast[cdtype]()
                            )
                    comptime if NH == 1:
                        acc_h[r] = (
                            c.unsafe_offset(r * c_rs + NV * W)
                            .unsafe_load[width=HW]()
                            .cast[cdtype]()
                        )

    var bv = Array[SIMD[cdtype, W], max(1, NV)](uninitialized=True)
    var p = 0
    var pf_cur = pf

    while p + KU <= kc:
        comptime if PFL > 0:
            comptime for l in range(PFL):
                prefetch[
                    PrefetchOptions()
                    .for_read()
                    .medium_locality()
                    .to_data_cache()
                ](pf_cur.unsafe_offset(l * LPE))
            pf_cur = pf_cur.unsafe_offset(pf_stride)
        comptime for u in range(KU):
            _tile_k_step[
                cdtype, sd_a, sd_b, MR, NV, NH, SETS, BPF, u % SETS
            ](
                a.unsafe_offset((p + u) * a_ks),
                a_rs,
                b.unsafe_offset((p + u) * b_ks),
                b_ks,
                acc,
                acc_h,
                bv,
            )
        p += KU

    while p < kc:
        _tile_k_step[cdtype, sd_a, sd_b, MR, NV, NH, SETS, BPF, 0](
            a.unsafe_offset(p * a_ks),
            a_rs,
            b.unsafe_offset(p * b_ks),
            b_ks,
            acc,
            acc_h,
            bv,
        )
        p += 1

    comptime for u in range(1, SETS):
        comptime if NV > 0:
            comptime for v in range(NV):
                acc[v] += acc[u * NV + v]
        comptime if NH == 1:
            acc_h[0] += acc_h[u]

    comptime if FULL_N:
        _store_full_tile[cdtype, sd_c, MR, NV, NH, SETS, SETS != 1](
            c, c_rs, acc, acc_h, accumulate
        )
    else:
        if cols == NR:
            _store_full_tile[cdtype, sd_c, MR, NV, NH, SETS, True](
                c, c_rs, acc, acc_h, accumulate
            )
        else:
            var lane = _lane_iota[W]()
            comptime for r in range(MR):
                comptime if NV > 0:
                    _store_row_vecs[cdtype, sd_c, NV](
                        c.unsafe_offset(r * c_rs),
                        acc,
                        r * NV,
                        cols,
                        accumulate,
                        lane,
                    )
                comptime if NH == 1:
                    var col_h = NV * W
                    var dst_h = c.unsafe_offset(r * c_rs + col_h)
                    if col_h + HW <= cols:
                        var val_h = acc_h[r]
                        if accumulate:
                            val_h = (
                                dst_h.unsafe_load[width=HW]().cast[cdtype]()
                                + val_h
                            )
                        dst_h.unsafe_store(val_h.cast[sd_c]())
                    elif col_h < cols:
                        for l in range(cols - col_h):
                            var val_s = acc_h[r][l]
                            if accumulate:
                                val_s = (
                                    dst_h[unsafe_offset=l].cast[cdtype]()
                                    + val_s
                                )
                            dst_h[unsafe_offset=l] = val_s.cast[sd_c]()


@always_inline
def tile_mul[
    cdtype: DType,
    sd_c: DType,
    sd_a: DType,
    sd_b: DType,
    MR: Int,
    NV: Int,
    NH: Int,
    KU: Int,
    BPF: Int,
    FULL_N: Bool,
    co: MutOrigin,
    ao: Origin,
    bo: Origin,
](
    c: Pointer[Scalar[sd_c], co],
    c_rs: Int,
    a: Pointer[Scalar[sd_a], ao],
    a_rs: Int,
    a_ks: Int,
    b: Pointer[Scalar[sd_b], bo],
    b_ks: Int,
    kc: Int,
    cols: Int,
    accumulate: Bool,
):
    var b_imm = b.as_imm()
    tile_core[cdtype, sd_c, sd_a, sd_b, MR, NV, NH, KU, 0, BPF, FULL_N](
        c, c_rs, a, a_rs, a_ks, b_imm, b_ks, kc, cols, accumulate, b_imm, 0
    )


@always_inline
def tile_mul_pf[
    cdtype: DType,
    sd_c: DType,
    sd_a: DType,
    sd_b: DType,
    MR: Int,
    NV: Int,
    NH: Int,
    KU: Int,
    PFL: Int,
    FULL_N: Bool,
    co: MutOrigin,
    ao: Origin,
    bo: Origin,
    po: Origin,
](
    c: Pointer[Scalar[sd_c], co],
    c_rs: Int,
    a: Pointer[Scalar[sd_a], ao],
    a_rs: Int,
    a_ks: Int,
    b: Pointer[Scalar[sd_b], bo],
    b_ks: Int,
    kc: Int,
    cols: Int,
    accumulate: Bool,
    pf: Pointer[Scalar[sd_b], po],
    pf_stride: Int,
):
    tile_core[cdtype, sd_c, sd_a, sd_b, MR, NV, NH, KU, PFL, 0, FULL_N](
        c, c_rs, a, a_rs, a_ks, b, b_ks, kc, cols, accumulate, pf, pf_stride
    )


def tile_rows[
    cdtype: DType,
    sd_c: DType,
    sd_a: DType,
    sd_b: DType,
    MR: Int,
    NV: Int,
    NH: Int,
    KU: Int,
    co: MutOrigin,
    ao: Origin,
    bo: Origin,
](
    rows: Int,
    c: Pointer[Scalar[sd_c], co],
    c_rs: Int,
    a: Pointer[Scalar[sd_a], ao],
    a_rs: Int,
    a_ks: Int,
    b: Pointer[Scalar[sd_b], bo],
    b_ks: Int,
    kc: Int,
    cols: Int,
    accumulate: Bool,
):
    """Run an exact `rows`-row register tile (< MR) over packed or full B."""
    comptime for r in range(1, MR):
        if rows == r:
            tile_mul[cdtype, sd_c, sd_a, sd_b, r, NV, NH, KU, 0, False](
                c, c_rs, a, a_rs, a_ks, b, b_ks, kc, cols, accumulate
            )


@always_inline
def _masked_k_step[
    cdtype: DType,
    sd_a: DType,
    sd_b: DType,
    R: Int,
    NV: Int,
    ao: Origin,
    bo: Origin,
](
    ak: Pointer[Scalar[sd_a], ao],
    a_rs: Int,
    bk: Pointer[Scalar[sd_b], bo],
    masks: Array[SIMD[DType.bool, simd_width_of[cdtype]()], NV],
    mut acc: Array[SIMD[cdtype, simd_width_of[cdtype]()], R * NV],
):
    comptime W = simd_width_of[cdtype]()
    var bv = Array[SIMD[cdtype, W], NV](uninitialized=True)
    comptime for v in range(NV):
        bv[v] = masked_load[W](
            bk.unsafe_offset(v * W), masks[v], SIMD[sd_b, W](0)
        ).cast[cdtype]()
    comptime for r in range(R):
        var av = SIMD[cdtype, W](
            ak[unsafe_offset = r * a_rs].cast[cdtype]()
        )
        comptime for v in range(NV):
            acc[r * NV + v] = av.fma(bv[v], acc[r * NV + v])


@always_inline
def _masked_tile[
    cdtype: DType,
    sd_c: DType,
    sd_a: DType,
    sd_b: DType,
    R: Int,
    NV: Int,
    KU: Int,
    co: MutOrigin,
    ao: Origin,
    bo: Origin,
](
    c: Pointer[Scalar[sd_c], co],
    c_rs: Int,
    a: Pointer[Scalar[sd_a], ao],
    a_rs: Int,
    a_ks: Int,
    b: Pointer[Scalar[sd_b], bo],
    b_ks: Int,
    kc: Int,
    cols: Int,
    accumulate: Bool,
):
    """Thread-safe ragged right-edge tile over unpacked B via lane masks."""
    comptime W = simd_width_of[cdtype]()
    var lane = _lane_iota[W]()
    var masks = Array[SIMD[DType.bool, W], NV](uninitialized=True)
    comptime for v in range(NV):
        masks[v] = lane.lt(SIMD[DType.int32, W](Int32(cols - v * W)))

    var acc = Array[SIMD[cdtype, W], R * NV](uninitialized=True)
    comptime for i in range(R * NV):
        acc[i] = SIMD[cdtype, W](0)

    var p = 0
    while p + KU <= kc:
        comptime for u in range(KU):
            _masked_k_step[cdtype, sd_a, sd_b, R, NV](
                a.unsafe_offset((p + u) * a_ks),
                a_rs,
                b.unsafe_offset((p + u) * b_ks),
                masks,
                acc,
            )
        p += KU
    while p < kc:
        _masked_k_step[cdtype, sd_a, sd_b, R, NV](
            a.unsafe_offset(p * a_ks),
            a_rs,
            b.unsafe_offset(p * b_ks),
            masks,
            acc,
        )
        p += 1

    comptime for r in range(R):
        _store_row_vecs[cdtype, sd_c, NV](
            c.unsafe_offset(r * c_rs), acc, r * NV, cols, accumulate, lane
        )


def tile_edge[
    cdtype: DType,
    sd_c: DType,
    sd_a: DType,
    sd_b: DType,
    MR: Int,
    NV: Int,
    NH: Int,
    KU: Int,
    co: MutOrigin,
    ao: Origin,
    bo: Origin,
](
    rows: Int,
    cols: Int,
    c: Pointer[Scalar[sd_c], co],
    c_rs: Int,
    a: Pointer[Scalar[sd_a], ao],
    a_rs: Int,
    a_ks: Int,
    b: Pointer[Scalar[sd_b], bo],
    b_ks: Int,
    kc: Int,
    accumulate: Bool,
):
    """Thread-safe arbitrary edge block (1..MR rows, 1..NR cols) over unpacked B."""
    comptime W = simd_width_of[cdtype]()
    comptime MAX_NV = NV + NH
    var nv = (cols + W - 1) // W
    comptime for r in range(1, MR + 1):
        if rows == r:
            comptime for v in range(1, MAX_NV + 1):
                if nv == v:
                    _masked_tile[cdtype, sd_c, sd_a, sd_b, r, v, KU](
                        c, c_rs, a, a_rs, a_ks, b, b_ks, kc, cols, accumulate
                    )


@always_inline
def rowdot_tile[
    cdtype: DType,
    sd_c: DType,
    sd_a: DType,
    sd_b: DType,
    R: Int,
    NC: Int,
    U: Int,
    co: MutOrigin,
    ao: Origin,
    bo: Origin,
](
    c: Pointer[Scalar[sd_c], co],
    c_rs: Int,
    a: Pointer[Scalar[sd_a], ao],
    a_rs: Int,
    bt: Pointer[Scalar[sd_b], bo],
    b_cs: Int,
    k: Int,
    rows: Int,
):
    """K-vectorized dot products for `rows` (<= R) rows of A times `NC` transposed B columns."""
    comptime W = simd_width_of[cdtype]()
    comptime STEP = W * U

    comptime for rr in range(1, R + 1):
        if rows == rr:
            var acc = Array[SIMD[cdtype, W], rr * NC * U](
                fill=SIMD[cdtype, W](0)
            )
            var p = 0
            while p + STEP <= k:
                comptime for u in range(U):
                    var bv = Array[SIMD[cdtype, W], NC](
                        fill=SIMD[cdtype, W](0)
                    )
                    comptime for j in range(NC):
                        bv[j] = (
                            bt.unsafe_offset(j * b_cs + p + u * W)
                            .unsafe_load[width=W]()
                            .cast[cdtype]()
                        )
                    comptime for r in range(rr):
                        var av = (
                            a.unsafe_offset(r * a_rs + p + u * W)
                            .unsafe_load[width=W]()
                            .cast[cdtype]()
                        )
                        comptime for j in range(NC):
                            comptime Q = (r * NC + j) * U + u
                            acc[Q] = av.fma(bv[j], acc[Q])
                p += STEP
            comptime for r in range(rr):
                var ar = a.unsafe_offset(r * a_rs)
                var cr = c.unsafe_offset(r * c_rs)
                comptime for j in range(NC):
                    var v = acc[(r * NC + j) * U]
                    comptime for u in range(1, U):
                        v += acc[(r * NC + j) * U + u]
                    var s = v.reduce_add()
                    var bj = bt.unsafe_offset(j * b_cs)
                    for q in range(p, k):
                        s += (
                            ar[unsafe_offset=q].cast[cdtype]()
                            * bj[unsafe_offset=q].cast[cdtype]()
                        )
                    cr[unsafe_offset=j] = s.cast[sd_c]()


@always_inline
def pack_a_panel[
    sdtype: DType,
    pdtype: DType,
    MR: Int,
    ao: Origin,
    po: MutOrigin,
](
    a_row0: Pointer[Scalar[sdtype], ao],
    a_rs: Int,
    dst: Pointer[Scalar[pdtype], po],
    rows: Int,
    kc: Int,
):
    """Pack `rows` (<= MR) x `kc` of A into [k][MR] layout, casting `sdtype` -> `pdtype`."""
    if rows == MR:
        comptime VEC = (
            16 if simd_width_of[pdtype]() >= 16 else 8
        ) if (
            (sdtype == DType.float16 or sdtype == DType.bfloat16)
            and pdtype != sdtype
        ) else 4
        var p = 0
        comptime if MR % 2 == 0:
            while p + VEC <= kc:
                comptime for g in range(MR // 2):
                    var v0 = (
                        a_row0.unsafe_offset((2 * g) * a_rs + p)
                        .unsafe_load[width=VEC]()
                        .cast[pdtype]()
                    )
                    var v1 = (
                        a_row0.unsafe_offset((2 * g + 1) * a_rs + p)
                        .unsafe_load[width=VEC]()
                        .cast[pdtype]()
                    )
                    var iv = v0.interleave(v1)
                    comptime for e in range(VEC):
                        dst.unsafe_offset((p + e) * MR + 2 * g).unsafe_store(
                            iv.slice[2, offset = 2 * e]()
                        )
                p += VEC
        else:
            while p + VEC <= kc:
                comptime for r in range(MR):
                    var v = (
                        a_row0.unsafe_offset(r * a_rs + p)
                        .unsafe_load[width=VEC]()
                        .cast[pdtype]()
                    )
                    comptime for e in range(VEC):
                        dst[unsafe_offset = (p + e) * MR + r] = v[e]
                p += VEC
        while p < kc:
            comptime for r in range(MR):
                dst[unsafe_offset = p * MR + r] = (
                    a_row0[unsafe_offset = r * a_rs + p].cast[pdtype]()
                )
            p += 1
    else:
        for p in range(kc):
            for r in range(MR):
                if r < rows:
                    dst[unsafe_offset = p * MR + r] = (
                        a_row0[unsafe_offset = r * a_rs + p].cast[pdtype]()
                    )
                else:
                    dst[unsafe_offset = p * MR + r] = Scalar[pdtype](0)


@always_inline
def _widen_a_stack_full[
    cdtype: DType,
    sd_c: DType,
    sd_a: DType,
    sd_b: DType,
    MR: Int,
    NV: Int,
    NH: Int,
    KU: Int,
    co: MutOrigin,
    ao: Origin,
    bo: Origin,
](
    c: Pointer[Scalar[sd_c], co],
    c_rs: Int,
    a: Pointer[Scalar[sd_a], ao],
    a_rs: Int,
    b: Pointer[Scalar[sd_b], bo],
    b_ks: Int,
    kc: Int,
    accumulate: Bool,
):
    """Full MR x NR micro-kernel widening A into a 32-step L1 stack buffer."""
    comptime A_CHUNK = 32
    comptime W = simd_width_of[cdtype]()
    comptime HW = W // 2 if W >= 2 else 1
    var a_buf = stack_allocation[MR * A_CHUNK, Scalar[cdtype], alignment=64]()
    var acc = Array[SIMD[cdtype, W], max(1, MR * NV)](uninitialized=True)
    comptime if NV > 0:
        comptime for i in range(MR * NV):
            acc[i] = SIMD[cdtype, W](0)
    var acc_h = Array[SIMD[cdtype, HW], max(1, MR * NH)](uninitialized=True)
    comptime if NH == 1:
        comptime for i in range(MR):
            acc_h[i] = SIMD[cdtype, HW](0)
    var bv = Array[SIMD[cdtype, W], max(1, NV)](uninitialized=True)

    var pc0 = 0
    while pc0 < kc:
        var kchunk = min(A_CHUNK, kc - pc0)
        pack_a_panel[sd_a, cdtype, MR](
            a.unsafe_offset(pc0), a_rs, a_buf, MR, kchunk
        )
        var b_base = b.unsafe_offset(pc0 * b_ks)
        var p = 0
        while p + KU <= kchunk:
            comptime for u in range(KU):
                _tile_k_step[cdtype, cdtype, sd_b, MR, NV, NH, 1, 0, 0](
                    a_buf.unsafe_offset((p + u) * MR),
                    1,
                    b_base.unsafe_offset((p + u) * b_ks),
                    b_ks,
                    acc,
                    acc_h,
                    bv,
                )
            p += KU
        while p < kchunk:
            _tile_k_step[cdtype, cdtype, sd_b, MR, NV, NH, 1, 0, 0](
                a_buf.unsafe_offset(p * MR),
                1,
                b_base.unsafe_offset(p * b_ks),
                b_ks,
                acc,
                acc_h,
                bv,
            )
            p += 1
        pc0 += kchunk

    _store_full_tile[cdtype, sd_c, MR, NV, NH, 1, True](
        c, c_rs, acc, acc_h, accumulate
    )


@always_inline
def _widen_a_stack_masked[
    cdtype: DType,
    sd_c: DType,
    sd_a: DType,
    sd_b: DType,
    MR: Int,
    R: Int,
    V: Int,
    KU: Int,
    co: MutOrigin,
    ao: Origin,
    bo: Origin,
](
    c: Pointer[Scalar[sd_c], co],
    c_rs: Int,
    a: Pointer[Scalar[sd_a], ao],
    a_rs: Int,
    b: Pointer[Scalar[sd_b], bo],
    b_ks: Int,
    kc: Int,
    cols: Int,
    accumulate: Bool,
):
    """Edge micro-kernel widening A into a 32-step L1 stack buffer."""
    comptime A_CHUNK = 32
    comptime W = simd_width_of[cdtype]()
    var a_buf = stack_allocation[MR * A_CHUNK, Scalar[cdtype], alignment=64]()
    var lane = _lane_iota[W]()
    var masks = Array[SIMD[DType.bool, W], V](uninitialized=True)
    comptime for v in range(V):
        masks[v] = lane.lt(SIMD[DType.int32, W](Int32(cols - v * W)))
    var acc = Array[SIMD[cdtype, W], R * V](uninitialized=True)
    comptime for i in range(R * V):
        acc[i] = SIMD[cdtype, W](0)

    var pc0 = 0
    while pc0 < kc:
        var kchunk = min(A_CHUNK, kc - pc0)
        pack_a_panel[sd_a, cdtype, MR](
            a.unsafe_offset(pc0), a_rs, a_buf, R, kchunk
        )
        var b_base = b.unsafe_offset(pc0 * b_ks)
        var p = 0
        while p + KU <= kchunk:
            comptime for u in range(KU):
                _masked_k_step[cdtype, cdtype, sd_b, R, V](
                    a_buf.unsafe_offset((p + u) * MR),
                    1,
                    b_base.unsafe_offset((p + u) * b_ks),
                    masks,
                    acc,
                )
            p += KU
        while p < kchunk:
            _masked_k_step[cdtype, cdtype, sd_b, R, V](
                a_buf.unsafe_offset(p * MR),
                1,
                b_base.unsafe_offset(p * b_ks),
                masks,
                acc,
            )
            p += 1
        pc0 += kchunk

    comptime for r in range(R):
        _store_row_vecs[cdtype, sd_c, V](
            c.unsafe_offset(r * c_rs), acc, r * V, cols, accumulate, lane
        )


def tile_widen_a_stack[
    cdtype: DType,
    sd_c: DType,
    sd_a: DType,
    sd_b: DType,
    MR: Int,
    NV: Int,
    NH: Int,
    KU: Int,
    co: MutOrigin,
    ao: Origin,
    bo: Origin,
](
    rows: Int,
    cols: Int,
    c: Pointer[Scalar[sd_c], co],
    c_rs: Int,
    a: Pointer[Scalar[sd_a], ao],
    a_rs: Int,
    b: Pointer[Scalar[sd_b], bo],
    b_ks: Int,
    kc: Int,
    accumulate: Bool,
):
    """Widened-A micro-kernel keeping a 32-step A chunk in L1 stack memory."""
    comptime W = simd_width_of[cdtype]()
    comptime NR = NV * W + NH * (W // 2)
    comptime MAX_NV = NV + NH
    if rows == MR and cols == NR:
        _widen_a_stack_full[cdtype, sd_c, sd_a, sd_b, MR, NV, NH, KU](
            c, c_rs, a, a_rs, b, b_ks, kc, accumulate
        )
        return
    var nv = (cols + W - 1) // W
    comptime for r in range(1, MR + 1):
        if rows == r:
            comptime for v in range(1, MAX_NV + 1):
                if nv == v:
                    _widen_a_stack_masked[
                        cdtype, sd_c, sd_a, sd_b, MR, r, v, KU
                    ](c, c_rs, a, a_rs, b, b_ks, kc, cols, accumulate)


@always_inline
def pack_b_slab[
    sdtype: DType,
    pdtype: DType,
    NV: Int,
    NH: Int,
    PREFETCH: Bool,
    bo: Origin,
    po: MutOrigin,
](
    b_top: Pointer[Scalar[sdtype], bo],
    b_rs: Int,
    bp: Pointer[Scalar[pdtype], po],
    kc: Int,
    tile_n: Int,
    slab_kc_stride: Int,
    panel_pad: Int = 0,
):
    """Pack `kc` x `tile_n` of B into [panel][k][NR] panels, padding short trailing panels."""
    comptime W = simd_width_of[pdtype]()
    comptime HW = W // 2 if W >= 2 else 1
    comptime NR = NV * W + NH * (W // 2)
    comptime LINE = 64 // size_of[Scalar[sdtype]]()
    var full_panels = tile_n // NR
    var rem = tile_n % NR
    var panel_stride = slab_kc_stride * NR + panel_pad

    for p in range(kc):
        var src_row = b_top.unsafe_offset(p * b_rs)
        comptime if PREFETCH:
            if p + 8 < kc:
                var pf_row = b_top.unsafe_offset((p + 8) * b_rs)
                for o in range(0, tile_n, LINE):
                    prefetch[
                        PrefetchOptions()
                        .for_read()
                        .high_locality()
                        .to_data_cache()
                    ](pf_row.unsafe_offset(o))
        for jp in range(full_panels):
            var src = src_row.unsafe_offset(jp * NR)
            var dst = bp.unsafe_offset(jp * panel_stride + p * NR)
            comptime if NV > 0:
                comptime for v in range(NV):
                    dst.unsafe_store[width=W](
                        offset=v * W,
                        val=src.unsafe_load[width=W](offset=v * W).cast[
                            pdtype
                        ](),
                    )
            comptime if NH == 1:
                dst.unsafe_store[width=HW](
                    offset=NV * W,
                    val=src.unsafe_load[width=HW](offset=NV * W).cast[
                        pdtype
                    ](),
                )
        if rem > 0:
            var src = src_row.unsafe_offset(full_panels * NR)
            var dst = bp.unsafe_offset(full_panels * panel_stride + p * NR)
            for j in range(NR):
                if j < rem:
                    dst[unsafe_offset=j] = src[unsafe_offset=j].cast[pdtype]()
                else:
                    dst[unsafe_offset=j] = Scalar[pdtype](0)


@always_inline
def gemv_row_block[
    cdtype: DType,
    sd_c: DType,
    sd_a: DType,
    sd_b: DType,
    PF: Int,
    co: MutOrigin,
    ao: Origin,
    bo: Origin,
](
    c: Pointer[Scalar[sd_c], co],
    a: Pointer[Scalar[sd_a], ao],
    b: Pointer[Scalar[sd_b], bo],
    n: Int,
    j_lo: Int,
    j_hi: Int,
    k_lo: Int,
    k_hi: Int,
):
    """L1-blocked GEMV over columns [j_lo, j_hi) and rows [k_lo, k_hi)."""
    if j_lo >= j_hi or k_lo >= k_hi:
        return
    comptime W = simd_width_of[cdtype]()
    comptime STEP = 4 * W
    comptime KU_G = 8
    var blk = max(STEP, (16384 // size_of[Scalar[sd_c]]() // STEP) * STEP)
    var jb = j_lo
    while jb < j_hi:
        var jend = min(j_hi, jb + blk)
        var p = k_lo
        while p + KU_G <= k_hi:
            var first = p == k_lo
            var j = jb
            while j + STEP <= jend:
                var acc = Array[SIMD[cdtype, W], 8](uninitialized=True)
                if first:
                    comptime for v in range(4):
                        acc[v] = SIMD[cdtype, W](0)
                else:
                    comptime for v in range(4):
                        acc[v] = (
                            c.unsafe_load[width=W](offset=j + v * W)
                            .cast[cdtype]()
                        )
                comptime for v in range(4, 8):
                    acc[v] = SIMD[cdtype, W](0)

                comptime LPE = 64 // size_of[Scalar[sd_b]]()
                comptime for u in range(KU_G):
                    comptime CHAIN = (u & 1) * 4
                    var av = SIMD[cdtype, W](
                        a[unsafe_offset = p + u].cast[cdtype]()
                    )
                    var brow = b.unsafe_offset((p + u) * n + j)
                    comptime if PF > 0:
                        comptime for o in range(0, STEP, LPE):
                            prefetch[
                                PrefetchOptions()
                                .for_read()
                                .high_locality()
                                .to_data_cache()
                            ](b.unsafe_offset((p + u + PF) * n + j + o))
                    comptime for v in range(4):
                        acc[CHAIN + v] = av.fma(
                            brow.unsafe_load[width=W](offset=v * W).cast[
                                cdtype
                            ](),
                            acc[CHAIN + v],
                        )

                comptime for v in range(4):
                    acc[v] += acc[4 + v]
                    c.unsafe_store(
                        offset=j + v * W, val=acc[v].cast[sd_c]()
                    )
                j += STEP

            while j + W <= jend:
                var acc_t0 = SIMD[cdtype, W](0)
                if not first:
                    acc_t0 = c.unsafe_load[width=W](offset=j).cast[cdtype]()
                var acc_t1 = SIMD[cdtype, W](0)
                comptime for u in range(KU_G):
                    var av = SIMD[cdtype, W](
                        a[unsafe_offset = p + u].cast[cdtype]()
                    )
                    var bv = (
                        b.unsafe_offset((p + u) * n + j)
                        .unsafe_load[width=W]()
                        .cast[cdtype]()
                    )
                    comptime if (u & 1) == 0:
                        acc_t0 = av.fma(bv, acc_t0)
                    else:
                        acc_t1 = av.fma(bv, acc_t1)
                c.unsafe_store(offset=j, val=(acc_t0 + acc_t1).cast[sd_c]())
                j += W

            while j < jend:
                var s = Scalar[cdtype](0)
                if not first:
                    s = c[unsafe_offset=j].cast[cdtype]()
                comptime for u in range(KU_G):
                    s += (
                        a[unsafe_offset = p + u].cast[cdtype]()
                        * b[unsafe_offset = (p + u) * n + j].cast[cdtype]()
                    )
                c[unsafe_offset=j] = s.cast[sd_c]()
                j += 1

            p += KU_G

        while p < k_hi:
            var first = p == k_lo
            var av_s = a[unsafe_offset=p].cast[cdtype]()
            var av = SIMD[cdtype, W](av_s)
            var brow = b.unsafe_offset(p * n)
            var j = jb
            while j + W <= jend:
                var cur = SIMD[cdtype, W](0)
                if not first:
                    cur = c.unsafe_load[width=W](offset=j).cast[cdtype]()
                var bv = brow.unsafe_load[width=W](offset=j).cast[cdtype]()
                c.unsafe_store(offset=j, val=av.fma(bv, cur).cast[sd_c]())
                j += W
            while j < jend:
                var cur_s = Scalar[cdtype](0)
                if not first:
                    cur_s = c[unsafe_offset=j].cast[cdtype]()
                c[unsafe_offset=j] = (
                    cur_s + av_s * brow[unsafe_offset=j].cast[cdtype]()
                ).cast[sd_c]()
                j += 1
            p += 1

        jb += blk


@always_inline
def cast_range[
    src_dt: DType,
    dst_dt: DType,
    W: Int,
    dst_o: MutOrigin,
    src_o: Origin,
](
    dst: Pointer[Scalar[dst_dt], dst_o],
    src: Pointer[Scalar[src_dt], src_o],
    count: Int,
):
    """Elementwise cast of `count` elements from `src` to `dst` using SIMD width `W`."""
    var idx = 0
    while idx + W <= count:
        dst.unsafe_store(
            offset=idx, val=src.unsafe_load[width=W](offset=idx).cast[dst_dt]()
        )
        idx += W
    while idx < count:
        dst[unsafe_offset=idx] = src[unsafe_offset=idx].cast[dst_dt]()
        idx += 1


def rowdot_driver[
    SDT: DType,
    CDT: DType,
    R: Int,
    NC: Int,
    KU: Int,
    TRANSPOSE: Bool,
    NW_CAP: Int,
    LAUNCHER: Int,
](
    mut c: Matrix[SDT],
    a: Matrix[SDT],
    b: Matrix[SDT],
    mut ws: Workspace,
):
    """Execute a K-vectorized row-dot GEMM with optional B transpose and multi-threading."""
    var m = a.rows
    var n = b.cols
    var k = a.cols
    if m == 0 or n == 0:
        return
    var c_ptr = c.data.unsafe_ptr().unsafe_as_noalias()
    var a_ptr = a.data.unsafe_ptr().as_imm().unsafe_as_noalias()
    var b_ptr = b.data.unsafe_ptr().as_imm().unsafe_as_noalias()
    if k == 0:
        for i in range(m * n):
            c_ptr[unsafe_offset=i] = Scalar[SDT](0)
        return
    var groups = (m + R - 1) // R
    var nw = min(NW_CAP, groups)
    comptime if not TRANSPOSE:
        def worker(
            wid: Int,
        ) {mut c_ptr, imm a_ptr, imm b_ptr, imm m, imm n, imm k, imm groups, imm nw}:
            var g0 = (wid * groups) // nw
            var g1 = ((wid + 1) * groups) // nw
            for g in range(g0, g1):
                var i0 = g * R
                var rows = min(R, m - i0)
                rowdot_tile[CDT, SDT, SDT, SDT, R, NC, KU](
                    c_ptr.unsafe_offset(i0 * n),
                    n,
                    a_ptr.unsafe_offset(i0 * k),
                    k,
                    b_ptr,
                    k,
                    k,
                    rows,
                )

        comptime if LAUNCHER == 2:
            if nw <= 1:
                worker(0)
            else:
                parallelize(worker, nw, nw)
        elif LAUNCHER == 0:
            worker(0)
        else:
            if nw <= 1:
                worker(0)
            else:
                fork_join(worker, nw)
    else:
        var bt_elems = NC * k
        var phase_off = ((bt_elems * size_of[Scalar[SDT]]() + 63) // 64) * 64
        var scratch = ws.reserve(phase_off + 64)
        var bt = scratch.unsafe_bitcast[Scalar[SDT]]()
        var phase = scratch.unsafe_offset(phase_off).unsafe_bitcast[Int]()
        var ph0_w = min(nw, max(1, k // 256))
        var serial_t = bt_elems * size_of[Scalar[SDT]]() <= 65536 or ph0_w <= 1
        if serial_t:
            for p in range(k):
                var row = b_ptr.unsafe_offset(p * n)
                comptime for j in range(NC):
                    if j < n:
                        bt[unsafe_offset = j * k + p] = row[unsafe_offset=j]
            phase[unsafe_offset=0] = 1
        else:
            phase[unsafe_offset=0] = 0

        def run_phase(
            wid: Int,
        ) {
            mut c_ptr,
            mut bt,
            imm a_ptr,
            imm b_ptr,
            imm phase,
            imm m,
            imm n,
            imm k,
            imm groups,
            imm nw,
            imm ph0_w,
        }:
            if phase[unsafe_offset=0] == 0:
                var p0 = (wid * k) // ph0_w
                var p1 = ((wid + 1) * k) // ph0_w
                for p in range(p0, p1):
                    var row = b_ptr.unsafe_offset(p * n)
                    for j in range(min(n, NC)):
                        bt[unsafe_offset = j * k + p] = row[unsafe_offset=j]
                return
            var g0 = (wid * groups) // nw
            var g1 = ((wid + 1) * groups) // nw
            for g in range(g0, g1):
                var i0 = g * R
                var rows = min(R, m - i0)
                rowdot_tile[CDT, SDT, SDT, SDT, R, NC, KU](
                    c_ptr.unsafe_offset(i0 * n),
                    n,
                    a_ptr.unsafe_offset(i0 * k),
                    k,
                    bt,
                    k,
                    k,
                    rows,
                )

        if not serial_t:
            comptime if LAUNCHER == 2:
                if ph0_w <= 1:
                    run_phase(0)
                else:
                    parallelize(run_phase, ph0_w, ph0_w)
            elif LAUNCHER == 0:
                run_phase(0)
            else:
                if ph0_w <= 1:
                    run_phase(0)
                else:
                    fork_join(run_phase, ph0_w)
            phase[unsafe_offset=0] = 1
        comptime if LAUNCHER == 2:
            if nw <= 1:
                run_phase(0)
            else:
                parallelize(run_phase, nw, nw)
        elif LAUNCHER == 0:
            run_phase(0)
        else:
            if nw <= 1:
                run_phase(0)
            else:
                fork_join(run_phase, nw)

