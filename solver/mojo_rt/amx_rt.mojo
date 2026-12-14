"""Vectorized AMX runtime helpers for VNNI B-pack, A padding/packing, and C narrowing."""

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
        var v0 = SIMD[sdtype, 16](0)
        var v1 = SIMD[sdtype, 16](0)
        comptime if ROWS >= 1:
            v0 = r0.unsafe_offset(16 * p).unsafe_load[width=16]()
        comptime if ROWS == 2:
            v1 = r1.unsafe_offset(16 * p).unsafe_load[width=16]()
        var dst = row.unsafe_offset(p * panel_elems)
        dst.unsafe_store(offset=0, val=v0.cast[tdt]().interleave(v1.cast[tdt]()))
    if tail > 0:
        var p = full_panels
        var dst = row.unsafe_offset(p * panel_elems)
        var lane = SIMD[DType.int32, 16]()
        comptime for e in range(16):
            lane[e] = Int32(e)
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
                val=llvm_intrinsic[
                    "llvm.x86.avx512bf16.cvtne2ps2bf16.512",
                    SIMD[DType.bfloat16, 32],
                ](hi, lo).cast[dtype](),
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
        var p = 0
        while p + 16 <= kk:
            dst_r.unsafe_offset(p).unsafe_store(
                src_r.unsafe_offset(p).unsafe_load[width=16]().cast[tdt]()
            )
            p += 16
        while p < kk:
            dst_r[unsafe_offset=p] = src_r[unsafe_offset=p].cast[tdt]()
            p += 1
        while p < 32:
            dst_r[unsafe_offset=p] = Scalar[tdt](0)
            p += 1
    for r in range(rows, mr):
        var dst_r = apad.unsafe_offset(r * 32)
        dst_r.unsafe_store(offset=0, val=SIMD[tdt, 16](0))
        dst_r.unsafe_store(offset=16, val=SIMD[tdt, 16](0))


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
    for s in range(nsteps):
        var kk = min(32, kcur - 32 * s)
        comptime for tm_i in range(TM):
            var a_tile = a_buf.unsafe_offset((s * TM + tm_i) * 512)
            var r_base = tm_i * 16
            for r in range(16):
                var dst_r = a_tile.unsafe_offset(r * 32)
                if r_base + r < rows:
                    var src_r = a_ptr.unsafe_offset(
                        (ir + r_base + r) * a_rs + pc + 32 * s
                    )
                    var p = 0
                    while p + 16 <= kk:
                        dst_r.unsafe_offset(p).unsafe_store(
                            src_r.unsafe_offset(p).unsafe_load[width=16]().cast[
                                tdt
                            ]()
                        )
                        p += 16
                    while p < kk:
                        dst_r[unsafe_offset=p] = src_r[unsafe_offset=p].cast[
                            tdt
                        ]()
                        p += 1
                    while p < 32:
                        dst_r[unsafe_offset=p] = Scalar[tdt](0)
                        p += 1
                else:
                    dst_r.unsafe_store(offset=0, val=SIMD[tdt, 16](0))
                    dst_r.unsafe_store(offset=16, val=SIMD[tdt, 16](0))
