"""Vectorized AMX runtime helpers for VNNI B-pack, A padding/packing, and C narrowing."""

from max.algorithm import parallelize
from matmul.fork_join import fork_join
from matmul.matrix import Matrix
from solver.mojo_rt.tile import _lane_iota
from solver.mojo_rt.workspace import Workspace
from std.memory import stack_allocation
from std.sys import CompilationTarget, size_of
from std.sys.intrinsics import (
    PrefetchOptions,
    llvm_intrinsic,
    masked_load,
    prefetch,
)

comptime _HAS_AVX512_BF16 = CompilationTarget._has_feature["avx512bf16"]()


@always_inline
def _cvtne2ps2bf16[
    dt: DType
](lo: SIMD[dt, 16], hi: SIMD[dt, 16]) -> SIMD[DType.bfloat16, 32]:
    """Pack two 16-wide float32 vectors into 32 bfloat16 lanes via AVX-512 BF16."""
    return llvm_intrinsic[
        "llvm.x86.avx512bf16.cvtne2ps2bf16.512",
        SIMD[DType.bfloat16, 32],
    ](hi.cast[DType.float32](), lo.cast[DType.float32]())


@always_inline
def _copy_pad_32[
    sdtype: DType,
    tdt: DType,
    ao: Origin,
    po: MutOrigin,
](
    src: Pointer[Scalar[sdtype], ao],
    dst: Pointer[Scalar[tdt], po],
    count: Int,
):
    """Copy `count` elements (< 32) into a 32-element destination row and zero-pad."""
    var p = 0
    while p + 16 <= count:
        dst.unsafe_offset(p).unsafe_store(
            src.unsafe_offset(p).unsafe_load[width=16]().cast[tdt]()
        )
        p += 16
    while p < count:
        dst[unsafe_offset=p] = src[unsafe_offset=p].cast[tdt]()
        p += 1
    while p < 32:
        dst[unsafe_offset=p] = Scalar[tdt](0)
        p += 1


@always_inline
def amx_pack_vnni_pair[
    sdtype: DType,
    tdt: DType,
    bo: ImmOrigin,
    bpo: MutOrigin,
    ROWS: Int,
](
    r0: Pointer[Scalar[sdtype], bo],
    r1: Pointer[Scalar[sdtype], bo],
    row: Pointer[Scalar[tdt], bpo],
    panel_elems: Int,
    cols: Int,
):
    """Pack one K-pair across `cols` columns of B into pair-interleaved VNNI panels."""
    var full_panels = cols // 16
    var tail = cols - 16 * full_panels
    for p in range(full_panels):
        var dst = row.unsafe_offset(p * panel_elems)
        comptime if (
            ROWS == 2
            and sdtype == DType.float32
            and tdt == DType.bfloat16
            and _HAS_AVX512_BF16
        ):
            var v0 = r0.unsafe_offset(16 * p).unsafe_load[width=16]()
            var v1 = r1.unsafe_offset(16 * p).unsafe_load[width=16]()
            var packed = _cvtne2ps2bf16(v0, v1)
            var p0 = packed.slice[16, offset=0]()
            var p1 = packed.slice[16, offset=16]()
            dst.unsafe_store(offset=0, val=p0.interleave(p1).cast[tdt]())
        else:
            var v0 = SIMD[sdtype, 16](0)
            var v1 = SIMD[sdtype, 16](0)
            comptime if ROWS >= 1:
                v0 = r0.unsafe_offset(16 * p).unsafe_load[width=16]()
            comptime if ROWS == 2:
                v1 = r1.unsafe_offset(16 * p).unsafe_load[width=16]()
            dst.unsafe_store(offset=0, val=v0.cast[tdt]().interleave(v1.cast[tdt]()))
    if tail > 0:
        var p = full_panels
        var dst = row.unsafe_offset(p * panel_elems)
        var lane = _lane_iota[16]()
        var mask = lane.lt(SIMD[DType.int32, 16](Int32(tail)))
        var v0 = SIMD[sdtype, 16](0)
        var v1 = SIMD[sdtype, 16](0)
        comptime if ROWS >= 1:
            v0 = masked_load[16](r0.unsafe_offset(16 * p), mask, SIMD[sdtype, 16](0))
        comptime if ROWS == 2:
            v1 = masked_load[16](r1.unsafe_offset(16 * p), mask, SIMD[sdtype, 16](0))
        dst.unsafe_store(offset=0, val=v0.cast[tdt]().interleave(v1.cast[tdt]()))


@always_inline
def amx_pack_vnni_group[
    sdtype: DType,
    tdt: DType,
    bo: Origin,
    bpo: MutOrigin,
](
    b_ptr: Pointer[Scalar[sdtype], bo],
    b_rs: Int,
    b_rows: Int,
    bp: Pointer[Scalar[tdt], bpo],
    j_base: Int,
    n: Int,
    k0: Int,
    kc_pad: Int,
    panel_elems: Int,
    num_panels: Int,
):
    """Row-outer VNNI pack for `num_panels` 16-col panels with full-span prefetch."""
    var cols = min(16 * num_panels, n - j_base)
    if cols <= 0:
        return
    var real = min(kc_pad, b_rows - k0)
    if real < 0:
        real = 0
    comptime LINE = 64 // size_of[Scalar[sdtype]]()
    var half_real = real // 2
    var b_imm = b_ptr.as_imm()
    for k2 in range(half_real):
        var r0 = b_imm.unsafe_offset((k0 + 2 * k2) * b_rs + j_base)
        var r1 = b_imm.unsafe_offset((k0 + 2 * k2 + 1) * b_rs + j_base)
        if 2 * k2 + 17 < real:
            var pf0 = b_imm.unsafe_offset((k0 + 2 * k2 + 16) * b_rs + j_base)
            var pf1 = b_imm.unsafe_offset((k0 + 2 * k2 + 17) * b_rs + j_base)
            for o in range(0, cols, LINE):
                prefetch[
                    PrefetchOptions().for_read().high_locality().to_data_cache()
                ](pf0.unsafe_offset(o))
                prefetch[
                    PrefetchOptions().for_read().high_locality().to_data_cache()
                ](pf1.unsafe_offset(o))
        amx_pack_vnni_pair[sdtype, tdt, ROWS=2](
            r0, r1, bp.unsafe_offset(k2 * 32), panel_elems, cols
        )
    var k2 = half_real
    if real % 2 == 1:
        var r0 = b_imm.unsafe_offset((k0 + real - 1) * b_rs + j_base)
        amx_pack_vnni_pair[sdtype, tdt, ROWS=1](
            r0, r0, bp.unsafe_offset(k2 * 32), panel_elems, cols
        )
        k2 += 1
    while k2 < kc_pad // 2:
        amx_pack_vnni_pair[sdtype, tdt, ROWS=0](
            b_imm, b_imm, bp.unsafe_offset(k2 * 32), panel_elems, cols
        )
        k2 += 1


@always_inline
def amx_store_c_pair[
    dtype: DType,
    co: MutOrigin,
    so: Origin,
](
    c_ptr: Pointer[Scalar[dtype], co],
    scratch: Pointer[Float32, so],
    i0: Int,
    j0: Int,
    c_rs: Int,
    rows: Int,
):
    """Narrow two side-by-side 16x16 f32 scratch tiles into 32 columns of C."""
    var row = c_ptr.unsafe_offset(i0 * c_rs + j0)
    comptime if dtype == DType.bfloat16 and _HAS_AVX512_BF16:
        for r in range(rows):
            var lo = scratch.unsafe_offset(r * 16).unsafe_load[width=16]()
            var hi = scratch.unsafe_offset(256 + r * 16).unsafe_load[width=16]()
            row.unsafe_store(
                offset=0,
                val=_cvtne2ps2bf16(lo, hi).cast[dtype](),
            )
            row = row.unsafe_offset(c_rs)
    else:
        for r in range(rows):
            var lo = scratch.unsafe_offset(r * 16).unsafe_load[width=16]()
            var hi = scratch.unsafe_offset(256 + r * 16).unsafe_load[width=16]()
            row.unsafe_store(offset=0, val=lo.join(hi).cast[dtype]())
            row = row.unsafe_offset(c_rs)


@always_inline
def amx_store_c_tile[
    dtype: DType,
    co: MutOrigin,
    so: Origin,
](
    c_ptr: Pointer[Scalar[dtype], co],
    scratch: Pointer[Float32, so],
    i0: Int,
    j0: Int,
    c_rs: Int,
    rows: Int,
    cols: Int,
):
    """Narrow one 16x16 f32 scratch tile into up to 16 columns of C."""
    var row = c_ptr.unsafe_offset(i0 * c_rs + j0)
    if cols == 16:
        for r in range(rows):
            var v = scratch.unsafe_offset(r * 16).unsafe_load[width=16]()
            row.unsafe_store(offset=0, val=v.cast[dtype]())
            row = row.unsafe_offset(c_rs)
    elif cols >= 4:
        var tmp = stack_allocation[16, Scalar[dtype]]()
        comptime for W in [8, 4]:
            if cols >= W and cols < 2 * W:
                for r in range(rows):
                    var v = (
                        scratch.unsafe_offset(r * 16)
                        .unsafe_load[width=16]()
                        .cast[dtype]()
                    )
                    tmp.unsafe_store(offset=0, val=v)
                    var t = tmp.unsafe_offset(cols - W).unsafe_load[width=W]()
                    row.unsafe_store(offset=0, val=v.slice[W, offset=0]())
                    row.unsafe_offset(cols - W).unsafe_store(offset=0, val=t)
                    row = row.unsafe_offset(c_rs)
    else:
        for r in range(rows):
            for j in range(cols):
                row[unsafe_offset=j] = scratch[unsafe_offset = r * 16 + j].cast[
                    dtype
                ]()
            row = row.unsafe_offset(c_rs)


@always_inline
def amx_pf_c[
    dtype: DType,
    co: MutOrigin,
](
    c_ptr: Pointer[Scalar[dtype], co],
    i0: Int,
    j0: Int,
    c_rs: Int,
    rows: Int,
    cols: Int,
):
    """Prefetch for write the cache lines touched by a rows x cols C store."""
    comptime ESZ = size_of[Scalar[dtype]]()
    for r in range(rows):
        var row = c_ptr.unsafe_offset((i0 + r) * c_rs + j0)
        prefetch[PrefetchOptions().for_write().high_locality().to_data_cache()](
            row
        )
        prefetch[PrefetchOptions().for_write().high_locality().to_data_cache()](
            row.unsafe_offset(cols - 1).unsafe_bitcast[UInt8]().unsafe_offset(
                ESZ - 1
            )
        )


@always_inline
def amx_pad_a_kstep[
    sdtype: DType,
    tdt: DType,
    ao: Origin,
    po: MutOrigin,
](
    a_ptr: Pointer[Scalar[sdtype], ao],
    a_rs: Int,
    ir: Int,
    k_off: Int,
    rows: Int,
    kk: Int,
    mr: Int,
    apad: Pointer[Scalar[tdt], po],
):
    """Copy a `rows` x `kk` slice of A into a zero-padded `mr` x 32 buffer."""
    for r in range(rows):
        var src_r = a_ptr.unsafe_offset((ir + r) * a_rs + k_off)
        var dst_r = apad.unsafe_offset(r * 32)
        _copy_pad_32(src_r, dst_r, kk)
    for r in range(rows, mr):
        var dst_r = apad.unsafe_offset(r * 32)
        dst_r.unsafe_store(offset=0, val=SIMD[tdt, 32](0))


@always_inline
def amx_pack_a_block[
    sdtype: DType,
    tdt: DType,
    ao: Origin,
    po: MutOrigin,
    TM: Int,
](
    a_ptr: Pointer[Scalar[sdtype], ao],
    a_rs: Int,
    ir: Int,
    pc: Int,
    rows: Int,
    kcur: Int,
    nsteps: Int,
    a_buf: Pointer[Scalar[tdt], po],
):
    """Pack `nsteps` 16x32 A tile steps for TM row tiles contiguously into `a_buf`."""
    var full_steps = min(nsteps, kcur // 32 if kcur > 0 else 0)
    var tail_kk = max(0, kcur - 32 * full_steps)
    comptime for tm_i in range(TM):
        var r_base = tm_i * 16
        for r in range(16):
            if r_base + r < rows:
                var src_row = a_ptr.unsafe_offset((ir + r_base + r) * a_rs + pc)
                for s in range(full_steps):
                    var dst_r = a_buf.unsafe_offset((s * TM + tm_i) * 512 + r * 32)
                    comptime if (
                        sdtype == DType.float32
                        and tdt == DType.bfloat16
                        and _HAS_AVX512_BF16
                    ):
                        var lo = src_row.unsafe_offset(32 * s).unsafe_load[width=16]()
                        var hi = src_row.unsafe_offset(32 * s + 16).unsafe_load[width=16]()
                        dst_r.unsafe_store(
                            offset=0,
                            val=_cvtne2ps2bf16(lo, hi).cast[tdt](),
                        )
                    else:
                        dst_r.unsafe_store(
                            offset=0,
                            val=src_row.unsafe_offset(32 * s)
                            .unsafe_load[width=32]()
                            .cast[tdt](),
                        )
                if full_steps < nsteps:
                    var src_tail = src_row.unsafe_offset(32 * full_steps)
                    var dst_tail = a_buf.unsafe_offset(
                        (full_steps * TM + tm_i) * 512 + r * 32
                    )
                    _copy_pad_32(src_tail, dst_tail, tail_kk)
                for s in range(full_steps + 1, nsteps):
                    a_buf.unsafe_offset((s * TM + tm_i) * 512 + r * 32).unsafe_store(
                        offset=0, val=SIMD[tdt, 32](0)
                    )
            else:
                for s in range(nsteps):
                    a_buf.unsafe_offset((s * TM + tm_i) * 512 + r * 32).unsafe_store(
                        offset=0, val=SIMD[tdt, 32](0)
                    )


@always_inline
def _amx_tile_load[
    STREAM_T1: Bool,
    T: Int,
    dtype: DType,
    o: Origin,
](ptr: Pointer[Scalar[dtype], o], stride: Int64):
    """Load AMX tile register `T` with optional non-temporal T1 streaming hint."""
    comptime if CompilationTarget.has_intel_amx():
        comptime if STREAM_T1:
            llvm_intrinsic["llvm.x86.tileloaddt164", NoneType](
                Int8(T), ptr, stride
            )
        else:
            llvm_intrinsic["llvm.x86.tileloadd64", NoneType](
                Int8(T), ptr, stride
            )


@always_inline
def _amx_tile_dp[CDT: DType, DST: Int, A: Int, B: Int]():
    """Execute one 16x32x16 AMX tile dot product into tile `DST`."""
    comptime if CompilationTarget.has_intel_amx():
        comptime if CDT == DType.bfloat16:
            llvm_intrinsic["llvm.x86.tdpbf16ps", NoneType](
                Int8(DST), Int8(A), Int8(B)
            )
        elif CompilationTarget._has_feature["amx-fp16"]():
            llvm_intrinsic["llvm.x86.tdpfp16ps", NoneType](
                Int8(DST), Int8(A), Int8(B)
            )


@always_inline
def _amx_k_step[
    CDT: DType,
    TN: Int,
    SUB_TM: Int,
    SUB_TN: Int,
    B_STREAM_T1: Bool,
    ao: Origin,
    bo: Origin,
](
    a_cur: Pointer[Scalar[CDT], ao],
    a_tile_off: Int,
    a_stride: Int64,
    b_cur: Pointer[Scalar[CDT], bo],
    b_panel_off: Int,
    b_stride: Int64,
):
    """Load A and B sub-tiles for one K=32 step and issue AMX tile dot products."""
    comptime for tm_i in range(SUB_TM):
        _amx_tile_load[not B_STREAM_T1, 4 + tm_i](
            a_cur.unsafe_offset(tm_i * a_tile_off), a_stride
        )
    comptime for tn_i in range(SUB_TN):
        _amx_tile_load[B_STREAM_T1, 6 + tn_i](
            b_cur.unsafe_offset(tn_i * b_panel_off), b_stride
        )
        comptime for tm_i in range(SUB_TM):
            _amx_tile_dp[CDT, tm_i * TN + tn_i, 4 + tm_i, 6 + tn_i]()


@no_inline
def _amx_k_sweep[
    CDT: DType,
    TN: Int,
    SUB_TM: Int,
    SUB_TN: Int,
    B_STREAM_T1: Bool,
    ao: Origin,
    bo: Origin,
](
    a_base: Pointer[Scalar[CDT], ao],
    a_tile_off: Int,
    a_kstep: Int,
    a_stride: Int64,
    b_base: Pointer[Scalar[CDT], bo],
    b_panel_off: Int,
    nsteps: Int,
):
    """2x-unrolled AMX K=32 sweep kept out-of-line so loop pointers stay in GPRs."""
    comptime if CompilationTarget.has_intel_amx() and (
        CDT == DType.bfloat16 or CompilationTarget._has_feature["amx-fp16"]()
    ):
        var a_cur = a_base
        var b_cur = b_base
        var b_stride = Int64(64)
        var s = 0
        while s + 1 < nsteps:
            _amx_k_step[CDT, TN, SUB_TM, SUB_TN, B_STREAM_T1](
                a_cur, a_tile_off, a_stride, b_cur, b_panel_off, b_stride
            )
            _amx_k_step[CDT, TN, SUB_TM, SUB_TN, B_STREAM_T1](
                a_cur.unsafe_offset(a_kstep),
                a_tile_off,
                a_stride,
                b_cur.unsafe_offset(512),
                b_panel_off,
                b_stride,
            )
            a_cur = a_cur.unsafe_offset(2 * a_kstep)
            b_cur = b_cur.unsafe_offset(1024)
            s += 2
        if s < nsteps:
            _amx_k_step[CDT, TN, SUB_TM, SUB_TN, B_STREAM_T1](
                a_cur, a_tile_off, a_stride, b_cur, b_panel_off, b_stride
            )


def amx_gemm_core[
    SDT: DType,
    CDT: DType,
    TM: Int,
    TN: Int,
    KC: Int,
    NC: Int,
    MODE: Int,
    ALWAYS_PACK_A: Bool,
    PACK_B_PANEL: Bool,
    B_STREAM_T1: Bool,
    NW_CAP: Int,
    LAUNCHER: Int,
](
    mut c: Matrix[SDT],
    a: Matrix[SDT],
    b: Matrix[SDT],
    mut ws: Workspace,
):
    """Execute AMX bf16/f16 GEMM across M-split, N-split, or 2D grid worker layouts."""
    comptime _AMX_SUPPORTED = CompilationTarget.has_intel_amx() and (
        CDT == DType.bfloat16 or CompilationTarget._has_feature["amx-fp16"]()
    )
    comptime if not _AMX_SUPPORTED:
        return
    else:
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

        comptime MR = TM * 16
        comptime NR = TN * 16
        comptime _PACK_A_ALWAYS = ALWAYS_PACK_A or (SDT != CDT)
        var num_mp = (m + MR - 1) // MR
        var num_cp = (n + NR - 1) // NR
        var total = num_mp * num_cp
        var nw = (
            min(NW_CAP, num_mp)
            if MODE == 0
            else (min(NW_CAP, num_cp) if MODE == 1 else min(NW_CAP, total))
        )

        var grp = 1 if PACK_B_PANEL else max(1, NC // NR)
        var kc_eff = max(
            32, min(((KC + 31) // 32) * 32, ((k + 31) // 32) * 32)
        )
        var steps_max = kc_eff // 32
        var staged = k > kc_eff
        var pf_c = m * n * size_of[Scalar[SDT]]() >= (1 << 20)
        var panel_elems = steps_max * 512 + 32
        var slab_elems = grp * TN * panel_elems
        var slab_bytes = ((slab_elems * 2 + 63) // 64) * 64
        var mb_panels = (
            max(1, min(64, (2048 * 1024) // max(1, grp * TM * TN * 1024)))
            if staged
            else num_mp
        )
        var stage_bytes_w = (mb_panels * grp * TM * TN * 1024) if staged else 0
        var a_tmp_bytes = (
            (steps_max * TM * 1024) if (_PACK_A_ALWAYS or (m % MR) != 0) else 0
        )
        var per_w_bytes = slab_bytes + stage_bytes_w + a_tmp_bytes
        var work_base = ws.reserve(nw * per_w_bytes + 64)

        def worker(
            wid: Int,
        ) {
            mut c_ptr,
            mut work_base,
            imm a_ptr,
            imm b_ptr,
            imm m,
            imm n,
            imm k,
            imm num_mp,
            imm num_cp,
            imm total,
            imm nw,
            imm grp,
            imm kc_eff,
            imm panel_elems,
            imm mb_panels,
            imm slab_bytes,
            imm stage_bytes_w,
            imm per_w_bytes,
            imm pf_c,
        }:
            var cp_lo = 0
            var cp_hi = num_cp
            var rp_lo = 0
            var rp_hi = num_mp
            var t_lo = 0
            var t_hi = total
            comptime if MODE == 0:
                rp_lo = (wid * num_mp) // nw
                rp_hi = ((wid + 1) * num_mp) // nw
                if rp_lo >= rp_hi:
                    return
            elif MODE == 1:
                cp_lo = (wid * num_cp) // nw
                cp_hi = ((wid + 1) * num_cp) // nw
                if cp_lo >= cp_hi:
                    return
            else:
                t_lo = (wid * total) // nw
                t_hi = ((wid + 1) * total) // nw
                if t_lo >= t_hi:
                    return
                cp_lo = t_lo // num_mp
                cp_hi = (t_hi - 1) // num_mp + 1

            var w_mem = work_base.unsafe_offset(wid * per_w_bytes)
            var slab = w_mem.unsafe_bitcast[Scalar[CDT]]()
            var stage_w = w_mem.unsafe_offset(slab_bytes).unsafe_bitcast[Float32]()
            var a_buf = (
                w_mem.unsafe_offset(slab_bytes + stage_bytes_w)
                .unsafe_bitcast[Scalar[CDT]]()
            )
            var apad = stack_allocation[MR * 32, Scalar[CDT], alignment=64]()
            var ctmp = stack_allocation[
                2 * TM * TN * 256, Float32, alignment=64
            ]()
            var cfg = stack_allocation[64, UInt8, alignment=64]()
            for i in range(64):
                cfg[unsafe_offset=i] = 0
            cfg[unsafe_offset=0] = 1
            comptime for t in range(8):
                cfg[unsafe_offset = 16 + 2 * t] = 64
                cfg[unsafe_offset = 48 + t] = 16
            llvm_intrinsic["llvm.x86.ldtilecfg", NoneType](cfg)

            var g0 = cp_lo
            while g0 < cp_hi:
                var g1 = min(cp_hi, g0 + grp)
                var grp_cur = g1 - g0
                var mbb = rp_lo
                while mbb < rp_hi:
                    var mbb_hi = min(rp_hi, mbb + mb_panels)
                    var pc = 0
                    while pc < k:
                        var kcur = min(kc_eff, k - pc)
                        var nsteps = (kcur + 31) // 32
                        var last_block = pc + kcur >= k
                        var p0 = g0
                        while p0 < g1:
                            var p1 = min(g1, p0 + 8)
                            amx_pack_vnni_group[SDT, CDT](
                                b_ptr,
                                n,
                                k,
                                slab.unsafe_offset((p0 - g0) * TN * panel_elems),
                                p0 * NR,
                                n,
                                pc,
                                nsteps * 32,
                                panel_elems,
                                (p1 - p0) * TN,
                            )
                            p0 = p1
                        for rp in range(mbb, mbb_hi):
                            var ir = rp * MR
                            var rows = min(MR, m - ir)
                            var sub_tm = 1
                            comptime if TM == 2:
                                if rows > 16:
                                    sub_tm = 2
                            comptime if MODE == 2:
                                var need_a = False
                                for cp in range(g0, g1):
                                    var idx = cp * num_mp + rp
                                    if idx >= t_lo and idx < t_hi:
                                        need_a = True
                                        break
                                if not need_a:
                                    continue

                            var use_pack_a = rows < MR
                            var direct_steps = 0 if use_pack_a else (kcur // 32)
                            comptime if _PACK_A_ALWAYS:
                                amx_pack_a_block[SDT, CDT, TM=TM](
                                    a_ptr, k, ir, pc, rows, kcur, nsteps, a_buf
                                )
                            else:
                                if use_pack_a:
                                    amx_pack_a_block[SDT, CDT, TM=TM](
                                        a_ptr,
                                        k,
                                        ir,
                                        pc,
                                        rows,
                                        kcur,
                                        nsteps,
                                        a_buf,
                                    )
                                elif direct_steps < nsteps:
                                    amx_pad_a_kstep[SDT, CDT](
                                        a_ptr,
                                        k,
                                        ir,
                                        pc + direct_steps * 32,
                                        rows,
                                        kcur - direct_steps * 32,
                                        MR,
                                        apad,
                                    )

                            for cp in range(g0, g1):
                                comptime if MODE == 2:
                                    var idx = cp * num_mp + rp
                                    if idx < t_lo or idx >= t_hi:
                                        continue
                                var jc = cp * NR
                                var cols = min(NR, n - jc)
                                var sub_tn = 1
                                comptime if TN == 2:
                                    if cols > 16:
                                        sub_tn = 2
                                var bpan = slab.unsafe_offset(
                                    (cp - g0) * TN * panel_elems
                                )
                                var st = stage_w.unsafe_offset(
                                    ((rp - mbb) * grp_cur + (cp - g0))
                                    * TM
                                    * TN
                                    * 256
                                )
                                var cbuf = ctmp.unsafe_offset(
                                    ((cp - g0) & 1) * TM * TN * 256
                                )
                                comptime for SUB_TM in range(1, TM + 1):
                                    comptime for SUB_TN in range(1, TN + 1):
                                        if (
                                            sub_tm == SUB_TM
                                            and sub_tn == SUB_TN
                                        ):
                                            if pc == 0:
                                                comptime for tm_i in range(
                                                    SUB_TM
                                                ):
                                                    comptime for tn_i in range(
                                                        SUB_TN
                                                    ):
                                                        llvm_intrinsic[
                                                            "llvm.x86.tilezero",
                                                            NoneType,
                                                        ](
                                                            Int8(
                                                                tm_i * TN + tn_i
                                                            )
                                                        )
                                            else:
                                                comptime for tm_i in range(
                                                    SUB_TM
                                                ):
                                                    comptime for tn_i in range(
                                                        SUB_TN
                                                    ):
                                                        _amx_tile_load[
                                                            False,
                                                            tm_i * TN + tn_i,
                                                        ](
                                                            st.unsafe_offset(
                                                                (
                                                                    tm_i * TN
                                                                    + tn_i
                                                                )
                                                                * 256
                                                            ),
                                                            Int64(64),
                                                        )

                                            comptime if _PACK_A_ALWAYS:
                                                _amx_k_sweep[
                                                    CDT,
                                                    TN,
                                                    SUB_TM,
                                                    SUB_TN,
                                                    B_STREAM_T1,
                                                ](
                                                    a_buf,
                                                    512,
                                                    TM * 512,
                                                    Int64(64),
                                                    bpan,
                                                    panel_elems,
                                                    nsteps,
                                                )
                                            else:
                                                if use_pack_a:
                                                    _amx_k_sweep[
                                                        CDT,
                                                        TN,
                                                        SUB_TM,
                                                        SUB_TN,
                                                        B_STREAM_T1,
                                                    ](
                                                        a_buf,
                                                        512,
                                                        TM * 512,
                                                        Int64(64),
                                                        bpan,
                                                        panel_elems,
                                                        nsteps,
                                                    )
                                                else:
                                                    if direct_steps > 0:
                                                        _amx_k_sweep[
                                                            CDT,
                                                            TN,
                                                            SUB_TM,
                                                            SUB_TN,
                                                            B_STREAM_T1,
                                                        ](
                                                            a_ptr.unsafe_offset(
                                                                ir * k + pc
                                                            ).unsafe_bitcast[
                                                                Scalar[CDT]
                                                            ](),
                                                            16 * k,
                                                            32,
                                                            Int64(k * 2),
                                                            bpan,
                                                            panel_elems,
                                                            direct_steps,
                                                        )
                                                    if direct_steps < nsteps:
                                                        _amx_k_sweep[
                                                            CDT,
                                                            TN,
                                                            SUB_TM,
                                                            SUB_TN,
                                                            B_STREAM_T1,
                                                        ](
                                                            apad,
                                                            512,
                                                            0,
                                                            Int64(64),
                                                            bpan.unsafe_offset(
                                                                direct_steps
                                                                * 512
                                                            ),
                                                            panel_elems,
                                                            1,
                                                        )

                                            if not last_block:
                                                comptime for tm_i in range(
                                                    SUB_TM
                                                ):
                                                    comptime for tn_i in range(
                                                        SUB_TN
                                                    ):
                                                        llvm_intrinsic[
                                                            "llvm.x86.tilestored64",
                                                            NoneType,
                                                        ](
                                                            Int8(
                                                                tm_i * TN + tn_i
                                                            ),
                                                            st.unsafe_offset(
                                                                (
                                                                    tm_i * TN
                                                                    + tn_i
                                                                )
                                                                * 256
                                                            ),
                                                            Int64(64),
                                                        )
                                            else:
                                                # Prefetch C after the K sweep because the sweep streams
                                                # more than L1 through the tiles and evicts earlier lines.
                                                if pf_c:
                                                    amx_pf_c[SDT](
                                                        c_ptr,
                                                        ir,
                                                        jc,
                                                        n,
                                                        rows,
                                                        cols,
                                                    )
                                                comptime for tm_i in range(
                                                    SUB_TM
                                                ):
                                                    comptime for tn_i in range(
                                                        SUB_TN
                                                    ):
                                                        llvm_intrinsic[
                                                            "llvm.x86.tilestored64",
                                                            NoneType,
                                                        ](
                                                            Int8(
                                                                tm_i * TN + tn_i
                                                            ),
                                                            cbuf.unsafe_offset(
                                                                (
                                                                    tm_i * TN
                                                                    + tn_i
                                                                )
                                                                * 256
                                                            ),
                                                            Int64(64),
                                                        )
                                                comptime if SUB_TN == 2:
                                                    if cols == 32:
                                                        comptime for tm_i in range(
                                                            SUB_TM
                                                        ):
                                                            amx_store_c_pair[
                                                                SDT
                                                            ](
                                                                c_ptr,
                                                                cbuf.unsafe_offset(
                                                                    (tm_i * TN)
                                                                    * 256
                                                                ),
                                                                ir + 16 * tm_i,
                                                                jc,
                                                                n,
                                                                min(
                                                                    16,
                                                                    rows
                                                                    - 16 * tm_i,
                                                                ),
                                                            )
                                                    else:
                                                        comptime for tm_i in range(
                                                            SUB_TM
                                                        ):
                                                            amx_store_c_tile[
                                                                SDT
                                                            ](
                                                                c_ptr,
                                                                cbuf.unsafe_offset(
                                                                    (tm_i * TN)
                                                                    * 256
                                                                ),
                                                                ir + 16 * tm_i,
                                                                jc,
                                                                n,
                                                                min(
                                                                    16,
                                                                    rows
                                                                    - 16 * tm_i,
                                                                ),
                                                                16,
                                                            )
                                                            amx_store_c_tile[
                                                                SDT
                                                            ](
                                                                c_ptr,
                                                                cbuf.unsafe_offset(
                                                                    (
                                                                        tm_i
                                                                        * TN
                                                                        + 1
                                                                    )
                                                                    * 256
                                                                ),
                                                                ir + 16 * tm_i,
                                                                jc + 16,
                                                                n,
                                                                min(
                                                                    16,
                                                                    rows
                                                                    - 16 * tm_i,
                                                                ),
                                                                cols - 16,
                                                            )
                                                else:
                                                    comptime for tm_i in range(
                                                        SUB_TM
                                                    ):
                                                        amx_store_c_tile[SDT](
                                                            c_ptr,
                                                            cbuf.unsafe_offset(
                                                                (tm_i * TN)
                                                                * 256
                                                            ),
                                                            ir + 16 * tm_i,
                                                            jc,
                                                            n,
                                                            min(
                                                                16,
                                                                rows
                                                                - 16 * tm_i,
                                                            ),
                                                            cols,
                                                        )
                        pc += kc_eff
                    mbb = mbb_hi
                g0 = g1
            llvm_intrinsic["llvm.x86.tilerelease", NoneType]()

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
