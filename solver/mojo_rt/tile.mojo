"""Architecture-parametric Mojo register-tile, packing, and row-dot primitives."""

from std.collections import InlineArray
from std.sys import simd_width_of, size_of
from std.sys.intrinsics import (
    PrefetchOptions,
    masked_load,
    masked_store,
    prefetch,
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
    c: UnsafePointer[Scalar[sd_c], co],
    c_rs: Int,
    a: UnsafePointer[Scalar[sd_a], ao],
    a_rs: Int,
    a_ks: Int,
    b: UnsafePointer[Scalar[sd_b], bo],
    b_ks: Int,
    kc: Int,
    cols: Int,
    accumulate: Bool,
    pf: UnsafePointer[Scalar[sd_b], po],
    pf_stride: Int,
):
    """MR x (NV * W + NH * (W // 2)) GEMM micro-kernel over `kc` K steps."""
    comptime W = simd_width_of[cdtype]()
    comptime HW = W // 2 if W >= 2 else 1
    comptime NR = NV * W + NH * (W // 2)
    comptime SETS = KU if MR == 1 else 1
    comptime LPE = 64 // size_of[Scalar[sd_b]]()

    var acc = InlineArray[SIMD[cdtype, W], MR * NV * SETS](uninitialized=True)
    comptime for i in range(MR * NV * SETS):
        acc[i] = SIMD[cdtype, W](0)

    var acc_h = InlineArray[SIMD[cdtype, HW], max(1, MR * SETS * NH)](
        uninitialized=True
    )
    comptime if NH == 1:
        comptime for i in range(MR * SETS):
            acc_h[i] = SIMD[cdtype, HW](0)

    comptime if FULL_N:
        comptime for r in range(MR):
            prefetch[
                PrefetchOptions().for_write().high_locality().to_data_cache()
            ](c + r * c_rs)
        comptime if SETS == 1:
            if accumulate:
                comptime for r in range(MR):
                    comptime for v in range(NV):
                        acc[r * NV + v] = (
                            (c + (r * c_rs + v * W))
                            .load[width=W]()
                            .cast[cdtype]()
                        )
                    comptime if NH == 1:
                        acc_h[r] = (
                            (c + (r * c_rs + NV * W))
                            .load[width=HW]()
                            .cast[cdtype]()
                        )

    var bv = InlineArray[SIMD[cdtype, W], NV](uninitialized=True)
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
                ](pf_cur + l * LPE)
            pf_cur += pf_stride
        comptime for u in range(KU):
            var bk = b + (p + u) * b_ks
            var ak = a + (p + u) * a_ks
            comptime if BPF > 0:
                comptime for v in range((NR + LPE - 1) // LPE):
                    prefetch[
                        PrefetchOptions()
                        .for_read()
                        .high_locality()
                        .to_data_cache()
                    ](bk + (v + BPF) * LPE)
            comptime for v in range(NV):
                bv[v] = (bk + v * W).load[width=W]().cast[cdtype]()
            comptime if NH == 1:
                var bh = (bk + NV * W).load[width=HW]().cast[cdtype]()
                comptime for r in range(MR):
                    var av_s = ak[r * a_rs].cast[cdtype]()
                    var av = SIMD[cdtype, W](av_s)
                    comptime for v in range(NV):
                        comptime SLOT = (u % SETS) * NV + r * NV + v
                        acc[SLOT] = av.fma(bv[v], acc[SLOT])
                    var avh = SIMD[cdtype, HW](av_s)
                    comptime HSLOT = (u % SETS) * MR + r
                    acc_h[HSLOT] = avh.fma(bh, acc_h[HSLOT])
            else:
                comptime for r in range(MR):
                    var av = SIMD[cdtype, W](ak[r * a_rs].cast[cdtype]())
                    comptime for v in range(NV):
                        comptime SLOT = (u % SETS) * NV + r * NV + v
                        acc[SLOT] = av.fma(bv[v], acc[SLOT])
        p += KU

    while p < kc:
        var bk = b + p * b_ks
        var ak = a + p * a_ks
        comptime if BPF > 0:
            comptime for v in range((NR + LPE - 1) // LPE):
                prefetch[
                    PrefetchOptions()
                    .for_read()
                    .high_locality()
                    .to_data_cache()
                ](bk + (v + BPF) * LPE)
        comptime for v in range(NV):
            bv[v] = (bk + v * W).load[width=W]().cast[cdtype]()
        comptime if NH == 1:
            var bh = (bk + NV * W).load[width=HW]().cast[cdtype]()
            comptime for r in range(MR):
                var av_s = ak[r * a_rs].cast[cdtype]()
                var av = SIMD[cdtype, W](av_s)
                comptime for v in range(NV):
                    acc[r * NV + v] = av.fma(bv[v], acc[r * NV + v])
                var avh = SIMD[cdtype, HW](av_s)
                acc_h[r] = avh.fma(bh, acc_h[r])
        else:
            comptime for r in range(MR):
                var av = SIMD[cdtype, W](ak[r * a_rs].cast[cdtype]())
                comptime for v in range(NV):
                    acc[r * NV + v] = av.fma(bv[v], acc[r * NV + v])
        p += 1

    comptime for u in range(1, SETS):
        comptime for v in range(NV):
            acc[v] += acc[u * NV + v]
        comptime if NH == 1:
            acc_h[0] += acc_h[u]

    comptime if FULL_N:
        comptime if SETS == 1:
            comptime for r in range(MR):
                comptime for v in range(NV):
                    (c + (r * c_rs + v * W)).store(acc[r * NV + v].cast[sd_c]())
                comptime if NH == 1:
                    (c + (r * c_rs + NV * W)).store(acc_h[r].cast[sd_c]())
        else:
            if accumulate:
                comptime for r in range(MR):
                    comptime for v in range(NV):
                        var dst = c + (r * c_rs + v * W)
                        var cur = dst.load[width=W]().cast[cdtype]()
                        dst.store((cur + acc[r * NV + v]).cast[sd_c]())
                    comptime if NH == 1:
                        var dst_h = c + (r * c_rs + NV * W)
                        var cur_h = dst_h.load[width=HW]().cast[cdtype]()
                        dst_h.store((cur_h + acc_h[r]).cast[sd_c]())
            else:
                comptime for r in range(MR):
                    comptime for v in range(NV):
                        (c + (r * c_rs + v * W)).store(acc[r * NV + v].cast[sd_c]())
                    comptime if NH == 1:
                        (c + (r * c_rs + NV * W)).store(acc_h[r].cast[sd_c]())
    else:
        if cols == NR:
            if accumulate:
                comptime for r in range(MR):
                    comptime for v in range(NV):
                        var dst = c + (r * c_rs + v * W)
                        var cur = dst.load[width=W]().cast[cdtype]()
                        dst.store((cur + acc[r * NV + v]).cast[sd_c]())
                    comptime if NH == 1:
                        var dst_h = c + (r * c_rs + NV * W)
                        var cur_h = dst_h.load[width=HW]().cast[cdtype]()
                        dst_h.store((cur_h + acc_h[r]).cast[sd_c]())
            else:
                comptime for r in range(MR):
                    comptime for v in range(NV):
                        (c + (r * c_rs + v * W)).store(acc[r * NV + v].cast[sd_c]())
                    comptime if NH == 1:
                        (c + (r * c_rs + NV * W)).store(acc_h[r].cast[sd_c]())
        else:
            var lane = SIMD[DType.int32, W]()
            comptime for e in range(W):
                lane[e] = Int32(e)
            comptime for r in range(MR):
                comptime for v in range(NV):
                    var col0 = v * W
                    var dst = c + (r * c_rs + col0)
                    if col0 + W <= cols:
                        var val = acc[r * NV + v]
                        if accumulate:
                            val = dst.load[width=W]().cast[cdtype]() + val
                        dst.store(val.cast[sd_c]())
                    elif col0 < cols:
                        var mask = lane.lt(
                            SIMD[DType.int32, W](Int32(cols - col0))
                        )
                        var val = acc[r * NV + v]
                        if accumulate:
                            var prev = masked_load[W](
                                dst, mask, SIMD[sd_c, W](0)
                            ).cast[cdtype]()
                            val = prev + val
                        masked_store[W](val.cast[sd_c](), dst, mask)
                comptime if NH == 1:
                    var col_h = NV * W
                    var dst_h = c + (r * c_rs + col_h)
                    if col_h + HW <= cols:
                        var val_h = acc_h[r]
                        if accumulate:
                            val_h = dst_h.load[width=HW]().cast[cdtype]() + val_h
                        dst_h.store(val_h.cast[sd_c]())
                    elif col_h < cols:
                        for l in range(cols - col_h):
                            var val_s = acc_h[r][l]
                            if accumulate:
                                val_s = dst_h[l].cast[cdtype]() + val_s
                            dst_h[l] = val_s.cast[sd_c]()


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
    co: MutOrigin,
    ao: Origin,
    bo: Origin,
](
    c: UnsafePointer[Scalar[sd_c], co],
    c_rs: Int,
    a: UnsafePointer[Scalar[sd_a], ao],
    a_rs: Int,
    a_ks: Int,
    b: UnsafePointer[Scalar[sd_b], bo],
    b_ks: Int,
    kc: Int,
    cols: Int,
    accumulate: Bool,
):
    var none = InlineArray[Scalar[sd_b], 1](fill=0)
    tile_core[cdtype, sd_c, sd_a, sd_b, MR, NV, NH, KU, 0, 0, False](
        c, c_rs, a, a_rs, a_ks, b, b_ks, kc, cols, accumulate, none.unsafe_ptr(), 0
    )


@always_inline
def tile_mul_full[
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
    c: UnsafePointer[Scalar[sd_c], co],
    c_rs: Int,
    a: UnsafePointer[Scalar[sd_a], ao],
    a_rs: Int,
    a_ks: Int,
    b: UnsafePointer[Scalar[sd_b], bo],
    b_ks: Int,
    kc: Int,
    cols: Int,
    accumulate: Bool,
):
    var none = InlineArray[Scalar[sd_b], 1](fill=0)
    tile_core[cdtype, sd_c, sd_a, sd_b, MR, NV, NH, KU, 0, 0, True](
        c, c_rs, a, a_rs, a_ks, b, b_ks, kc, cols, accumulate, none.unsafe_ptr(), 0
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
    co: MutOrigin,
    ao: Origin,
    bo: Origin,
    po: Origin,
](
    c: UnsafePointer[Scalar[sd_c], co],
    c_rs: Int,
    a: UnsafePointer[Scalar[sd_a], ao],
    a_rs: Int,
    a_ks: Int,
    b: UnsafePointer[Scalar[sd_b], bo],
    b_ks: Int,
    kc: Int,
    cols: Int,
    accumulate: Bool,
    pf: UnsafePointer[Scalar[sd_b], po],
    pf_stride: Int,
):
    tile_core[cdtype, sd_c, sd_a, sd_b, MR, NV, NH, KU, PFL, 0, False](
        c, c_rs, a, a_rs, a_ks, b, b_ks, kc, cols, accumulate, pf, pf_stride
    )


@always_inline
def tile_mul_pf_full[
    cdtype: DType,
    sd_c: DType,
    sd_a: DType,
    sd_b: DType,
    MR: Int,
    NV: Int,
    NH: Int,
    KU: Int,
    PFL: Int,
    co: MutOrigin,
    ao: Origin,
    bo: Origin,
    po: Origin,
](
    c: UnsafePointer[Scalar[sd_c], co],
    c_rs: Int,
    a: UnsafePointer[Scalar[sd_a], ao],
    a_rs: Int,
    a_ks: Int,
    b: UnsafePointer[Scalar[sd_b], bo],
    b_ks: Int,
    kc: Int,
    cols: Int,
    accumulate: Bool,
    pf: UnsafePointer[Scalar[sd_b], po],
    pf_stride: Int,
):
    tile_core[cdtype, sd_c, sd_a, sd_b, MR, NV, NH, KU, PFL, 0, True](
        c, c_rs, a, a_rs, a_ks, b, b_ks, kc, cols, accumulate, pf, pf_stride
    )


@always_inline
def tile_mul_ahead[
    cdtype: DType,
    sd_c: DType,
    sd_a: DType,
    sd_b: DType,
    MR: Int,
    NV: Int,
    NH: Int,
    KU: Int,
    BPF: Int,
    co: MutOrigin,
    ao: Origin,
    bo: Origin,
](
    c: UnsafePointer[Scalar[sd_c], co],
    c_rs: Int,
    a: UnsafePointer[Scalar[sd_a], ao],
    a_rs: Int,
    a_ks: Int,
    b: UnsafePointer[Scalar[sd_b], bo],
    b_ks: Int,
    kc: Int,
    cols: Int,
    accumulate: Bool,
):
    var none = InlineArray[Scalar[sd_b], 1](fill=0)
    tile_core[cdtype, sd_c, sd_a, sd_b, MR, NV, NH, KU, 0, BPF, False](
        c, c_rs, a, a_rs, a_ks, b, b_ks, kc, cols, accumulate, none.unsafe_ptr(), 0
    )


@always_inline
def tile_mul_ahead_full[
    cdtype: DType,
    sd_c: DType,
    sd_a: DType,
    sd_b: DType,
    MR: Int,
    NV: Int,
    NH: Int,
    KU: Int,
    BPF: Int,
    co: MutOrigin,
    ao: Origin,
    bo: Origin,
](
    c: UnsafePointer[Scalar[sd_c], co],
    c_rs: Int,
    a: UnsafePointer[Scalar[sd_a], ao],
    a_rs: Int,
    a_ks: Int,
    b: UnsafePointer[Scalar[sd_b], bo],
    b_ks: Int,
    kc: Int,
    cols: Int,
    accumulate: Bool,
):
    var none = InlineArray[Scalar[sd_b], 1](fill=0)
    tile_core[cdtype, sd_c, sd_a, sd_b, MR, NV, NH, KU, 0, BPF, True](
        c, c_rs, a, a_rs, a_ks, b, b_ks, kc, cols, accumulate, none.unsafe_ptr(), 0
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
    c: UnsafePointer[Scalar[sd_c], co],
    c_rs: Int,
    a: UnsafePointer[Scalar[sd_a], ao],
    a_rs: Int,
    a_ks: Int,
    b: UnsafePointer[Scalar[sd_b], bo],
    b_ks: Int,
    kc: Int,
    cols: Int,
    accumulate: Bool,
):
    """Run an exact `rows`-row register tile (< MR) over packed or full B."""
    comptime for r in range(1, MR):
        if rows == r:
            tile_mul[cdtype, sd_c, sd_a, sd_b, r, NV, NH, KU](
                c, c_rs, a, a_rs, a_ks, b, b_ks, kc, cols, accumulate
            )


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
    c: UnsafePointer[Scalar[sd_c], co],
    c_rs: Int,
    a: UnsafePointer[Scalar[sd_a], ao],
    a_rs: Int,
    a_ks: Int,
    b: UnsafePointer[Scalar[sd_b], bo],
    b_ks: Int,
    kc: Int,
    cols: Int,
    accumulate: Bool,
):
    """Thread-safe ragged right-edge tile over unpacked B via lane masks."""
    comptime W = simd_width_of[cdtype]()
    var lane = SIMD[DType.int32, W]()
    comptime for e in range(W):
        lane[e] = Int32(e)
    var masks = InlineArray[SIMD[DType.bool, W], NV](uninitialized=True)
    comptime for v in range(NV):
        masks[v] = lane.lt(SIMD[DType.int32, W](Int32(cols - v * W)))

    var acc = InlineArray[SIMD[cdtype, W], R * NV](uninitialized=True)
    comptime for i in range(R * NV):
        acc[i] = SIMD[cdtype, W](0)

    var p = 0
    while p + KU <= kc:
        comptime for u in range(KU):
            var bk = b + (p + u) * b_ks
            var ak = a + (p + u) * a_ks
            var bv = InlineArray[SIMD[cdtype, W], NV](uninitialized=True)
            comptime for v in range(NV):
                bv[v] = masked_load[W](
                    bk + v * W, masks[v], SIMD[sd_b, W](0)
                ).cast[cdtype]()
            comptime for r in range(R):
                var av = SIMD[cdtype, W](ak[r * a_rs].cast[cdtype]())
                comptime for v in range(NV):
                    acc[r * NV + v] = av.fma(bv[v], acc[r * NV + v])
        p += KU
    while p < kc:
        var bk = b + p * b_ks
        var ak = a + p * a_ks
        var bv = InlineArray[SIMD[cdtype, W], NV](uninitialized=True)
        comptime for v in range(NV):
            bv[v] = masked_load[W](
                bk + v * W, masks[v], SIMD[sd_b, W](0)
            ).cast[cdtype]()
        comptime for r in range(R):
            var av = SIMD[cdtype, W](ak[r * a_rs].cast[cdtype]())
            comptime for v in range(NV):
                acc[r * NV + v] = av.fma(bv[v], acc[r * NV + v])
        p += 1

    comptime for r in range(R):
        comptime for v in range(NV):
            var col0 = v * W
            var dst = c + (r * c_rs + col0)
            if col0 + W <= cols:
                var val = acc[r * NV + v]
                if accumulate:
                    val = dst.load[width=W]().cast[cdtype]() + val
                dst.store(val.cast[sd_c]())
            elif col0 < cols:
                var val = acc[r * NV + v]
                if accumulate:
                    var prev = masked_load[W](
                        dst, masks[v], SIMD[sd_c, W](0)
                    ).cast[cdtype]()
                    val = prev + val
                masked_store[W](val.cast[sd_c](), dst, masks[v])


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
    c: UnsafePointer[Scalar[sd_c], co],
    c_rs: Int,
    a: UnsafePointer[Scalar[sd_a], ao],
    a_rs: Int,
    a_ks: Int,
    b: UnsafePointer[Scalar[sd_b], bo],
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
    c: UnsafePointer[Scalar[sd_c], co],
    c_rs: Int,
    a: UnsafePointer[Scalar[sd_a], ao],
    a_rs: Int,
    bt: UnsafePointer[Scalar[sd_b], bo],
    b_cs: Int,
    k: Int,
    rows: Int,
):
    """K-vectorized dot products for `rows` (<= R) rows of A times `NC` transposed B columns."""
    comptime W = simd_width_of[cdtype]()
    comptime STEP = W * U

    comptime for rr in range(1, R + 1):
        if rows == rr:
            var acc = InlineArray[SIMD[cdtype, W], rr * NC * U](
                fill=SIMD[cdtype, W](0)
            )
            var p = 0
            while p + STEP <= k:
                comptime for u in range(U):
                    var bv = InlineArray[SIMD[cdtype, W], NC](
                        fill=SIMD[cdtype, W](0)
                    )
                    comptime for j in range(NC):
                        bv[j] = (bt + j * b_cs + p + u * W).load[
                            width=W
                        ]().cast[cdtype]()
                    comptime for r in range(rr):
                        var av = (a + r * a_rs + p + u * W).load[
                            width=W
                        ]().cast[cdtype]()
                        comptime for j in range(NC):
                            comptime Q = (r * NC + j) * U + u
                            acc[Q] = av.fma(bv[j], acc[Q])
                p += STEP
            comptime for r in range(rr):
                var ar = a + r * a_rs
                var cr = c + r * c_rs
                comptime for j in range(NC):
                    var v = acc[(r * NC + j) * U]
                    comptime for u in range(1, U):
                        v += acc[(r * NC + j) * U + u]
                    var s = v.reduce_add()
                    var bj = bt + j * b_cs
                    for q in range(p, k):
                        s += ar[q].cast[cdtype]() * bj[q].cast[cdtype]()
                    cr[j] = s.cast[sd_c]()


@always_inline
def pack_a_panel[
    sdtype: DType,
    pdtype: DType,
    MR: Int,
    ao: Origin,
    po: MutOrigin,
](
    a_row0: UnsafePointer[Scalar[sdtype], ao],
    a_rs: Int,
    dst: UnsafePointer[Scalar[pdtype], po],
    rows: Int,
    kc: Int,
):
    """Pack `rows` (<= MR) x `kc` of A into [k][MR] layout, casting `sdtype` -> `pdtype`."""
    if rows == MR:
        comptime if (sdtype == DType.float16 or sdtype == DType.bfloat16) and pdtype != sdtype:
            var p = 0
            while p + 8 <= kc:
                comptime for r in range(MR):
                    var v = (a_row0 + r * a_rs + p).load[width=8]().cast[
                        pdtype
                    ]()
                    comptime for e in range(8):
                        dst[(p + e) * MR + r] = v[e]
                p += 8
            while p < kc:
                comptime for r in range(MR):
                    dst[p * MR + r] = a_row0[r * a_rs + p].cast[pdtype]()
                p += 1
        else:
            for p in range(kc):
                comptime for r in range(MR):
                    dst[p * MR + r] = a_row0[r * a_rs + p].cast[pdtype]()
    else:
        for p in range(kc):
            for r in range(MR):
                if r < rows:
                    dst[p * MR + r] = a_row0[r * a_rs + p].cast[pdtype]()
                else:
                    dst[p * MR + r] = Scalar[pdtype](0)


@always_inline
def pack_b_slab[
    sdtype: DType,
    pdtype: DType,
    NV: Int,
    NH: Int,
    bo: Origin,
    po: MutOrigin,
](
    b_top: UnsafePointer[Scalar[sdtype], bo],
    b_rs: Int,
    bp: UnsafePointer[Scalar[pdtype], po],
    kc: Int,
    tile_n: Int,
    slab_kc_stride: Int,
):
    """Pack `kc` x `tile_n` of B into [panel][k][NR] panels, padding short trailing panels."""
    comptime W = simd_width_of[pdtype]()
    comptime HW = W // 2 if W >= 2 else 1
    comptime NR = NV * W + NH * (W // 2)
    var full_panels = tile_n // NR
    var rem = tile_n % NR

    for p in range(kc):
        var src_row = b_top + p * b_rs
        prefetch[
            PrefetchOptions().for_read().high_locality().to_data_cache()
        ](b_top + (p + 8) * b_rs)
        for jp in range(full_panels):
            var src = src_row + jp * NR
            var dst = bp + jp * slab_kc_stride * NR + p * NR
            comptime for v in range(NV):
                dst.store[width=W](
                    offset=v * W,
                    val=src.load[width=W](offset=v * W).cast[pdtype](),
                )
            comptime if NH == 1:
                dst.store[width=HW](
                    offset=NV * W,
                    val=src.load[width=HW](offset=NV * W).cast[pdtype](),
                )
        if rem > 0:
            var src = src_row + full_panels * NR
            var dst = bp + full_panels * slab_kc_stride * NR + p * NR
            for j in range(NR):
                if j < rem:
                    dst[j] = src[j].cast[pdtype]()
                else:
                    dst[j] = Scalar[pdtype](0)


@always_inline
def pack_b_panel_all[
    sdtype: DType,
    pdtype: DType,
    NV: Int,
    NH: Int,
    bo: Origin,
    po: MutOrigin,
](
    b_row0: UnsafePointer[Scalar[sdtype], bo],
    b_rs: Int,
    bp_all: UnsafePointer[Scalar[pdtype], po],
    k0: Int,
    k_rows: Int,
    n_total: Int,
    slab_k: Int,
):
    """Pack rows [0, k_rows) relative to `b_row0` across all `n_total` columns for shared B."""
    comptime W = simd_width_of[pdtype]()
    comptime HW = W // 2 if W >= 2 else 1
    comptime NR = NV * W + NH * (W // 2)
    var full_panels = n_total // NR
    var rem = n_total % NR
    for local_p in range(k_rows):
        var p = k0 + local_p
        var src_row = b_row0 + local_p * b_rs
        for jp in range(full_panels):
            var src = src_row + jp * NR
            var dst = bp_all + jp * slab_k * NR + p * NR
            comptime for v in range(NV):
                dst.store[width=W](
                    offset=v * W,
                    val=src.load[width=W](offset=v * W).cast[pdtype](),
                )
            comptime if NH == 1:
                dst.store[width=HW](
                    offset=NV * W,
                    val=src.load[width=HW](offset=NV * W).cast[pdtype](),
                )
        if rem > 0:
            var src = src_row + full_panels * NR
            var dst = bp_all + full_panels * slab_k * NR + p * NR
            for j in range(NR):
                if j < rem:
                    dst[j] = src[j].cast[pdtype]()
                else:
                    dst[j] = Scalar[pdtype](0)
