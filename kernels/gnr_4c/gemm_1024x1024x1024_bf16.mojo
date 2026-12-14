from matmul import Matrix, matmul_dispatch
from matmul.amx import amx_usable
from matmul.fork_join import fork_join
from matmul.precision import Precision
from matmul.sol import (
    amx_bf16_peak_gflops,
    dram_read_bw_gbs,
    fma_peak_gflops,
    l3_read_bw_gbs,
)
from matmul.cpu_cache import l3_cache_size
from solver.mojo_rt import (
    Workspace,
    amx_pack_a_block,
    amx_pack_vnni_group,
    amx_pack_vnni_pair,
    amx_pad_a_kstep,
    amx_pf_c,
    amx_store_c_pair,
    amx_store_c_tile,
    pack_a_panel,
    pack_b_slab,
    rowdot_tile,
    tile_edge,
    tile_mul,
    tile_mul_pf,
    tile_rows,
)
from max.algorithm import parallelize
from std.collections import List
from std.math import abs, sqrt
from std.memory import stack_allocation
from std.sys import CompilationTarget, argv, num_physical_cores, simd_width_of, size_of
from std.sys.intrinsics import PrefetchOptions, llvm_intrinsic, prefetch
from std.time import perf_counter_ns

def gemm_1024x1024x1024_bf16(mut c: Matrix[DType.bfloat16], a: Matrix[DType.bfloat16], b: Matrix[DType.bfloat16], mut ws: Workspace):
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
            c_ptr[unsafe_offset=i] = Scalar[DType.bfloat16](0)
        return
    comptime if not CompilationTarget.has_intel_amx():
        matmul_dispatch(c, a, b)
        return
    else:
        comptime SDT = DType.bfloat16
        comptime CDT = DType.bfloat16
        if not amx_usable[CDT]():
            matmul_dispatch(c, a, b)
            return
        comptime KC = 1024
        comptime NC = 384
        comptime TM = 2
        comptime TN = 2
        comptime MR = 32
        comptime NR = 32
        var num_mp = (m + MR - 1) // MR
        var num_cp = (n + NR - 1) // NR
        var total = num_mp * num_cp
        var nw = min(4, total)
        var grp = max(1, 384 // NR)
        var kc_eff = max(32, min(((KC + 31) // 32) * 32, ((k + 31) // 32) * 32))
        var steps_max = kc_eff // 32
        var staged = k > kc_eff
        var panel_elems = steps_max * 512 + 32
        var slab_elems = grp * TN * panel_elems
        var slab_bytes = ((slab_elems * 2 + 63) // 64) * 64
        var mb_panels = max(1, min(64, (512 * 1024) // max(1, grp * TM * TN * 1024))) if staged else num_mp
        var stage_bytes_w = (mb_panels * grp * TM * TN * 1024) if staged else 0
        var a_tmp_bytes = (steps_max * TM * 1024) if (m % MR) != 0 else 0
        var per_w_bytes = slab_bytes + stage_bytes_w + a_tmp_bytes
        var work_base = ws.reserve(nw * per_w_bytes + 64)
        def worker(wid: Int) {mut c_ptr, mut work_base, imm a_ptr, imm b_ptr, imm m, imm n, imm k, imm num_mp, imm total, imm nw, imm grp, imm kc_eff, imm panel_elems, imm mb_panels, imm slab_bytes, imm stage_bytes_w, imm per_w_bytes}:
            var t_lo = (wid * total) // nw
            var t_hi = (wid + 1) * total // nw
            if t_lo >= t_hi:
                return
            var cp_lo = t_lo // num_mp
            var cp_hi = (t_hi - 1) // num_mp + 1
            var rp_lo = 0
            var rp_hi = num_mp
            var w_mem = work_base.unsafe_offset(wid * per_w_bytes)
            var slab = w_mem.unsafe_bitcast[Scalar[CDT]]()
            var stage_w = w_mem.unsafe_offset(slab_bytes).unsafe_bitcast[Float32]()
            var a_buf = w_mem.unsafe_offset(slab_bytes + stage_bytes_w).unsafe_bitcast[Scalar[CDT]]()
            var apad = stack_allocation[MR * 32, Scalar[CDT], alignment=64]()
            var ctmp = stack_allocation[2 * TM * TN * 256, Float32, alignment=64]()
            var cfg = stack_allocation[64, UInt8, alignment=64]()
            for i in range(64):
                cfg[unsafe_offset=i] = 0
            cfg[unsafe_offset=0] = 1
            comptime for t in range(8):
                cfg[unsafe_offset = 16 + 2 * t] = 64
                cfg[unsafe_offset = 48 + t] = 16
            llvm_intrinsic['llvm.x86.ldtilecfg', NoneType](cfg)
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
                            amx_pack_vnni_group[SDT, CDT](b_ptr, n, k, slab.unsafe_offset((p0 - g0) * TN * panel_elems), p0 * NR, n, pc, nsteps * 32, panel_elems, (p1 - p0) * TN)
                            p0 = p1
                        for rp in range(mbb, mbb_hi):
                            var ir = rp * MR
                            var rows = min(MR, m - ir)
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
                            if use_pack_a:
                                amx_pack_a_block[SDT, CDT, TM=TM](a_ptr, k, ir, pc, rows, kcur, nsteps, a_buf)
                            elif direct_steps < nsteps:
                                amx_pad_a_kstep[SDT, CDT](a_ptr, k, ir, pc + direct_steps * 32, rows, kcur - direct_steps * 32, MR, apad)
                            for cp in range(g0, g1):
                                var idx = cp * num_mp + rp
                                if idx < t_lo or idx >= t_hi:
                                    continue
                                var jc = cp * NR
                                var cols = min(NR, n - jc)
                                var bpan = slab.unsafe_offset((cp - g0) * TN * panel_elems)
                                var st = stage_w.unsafe_offset(((rp - mbb) * grp_cur + (cp - g0)) * TM * TN * 256)
                                var cbuf = ctmp.unsafe_offset(((cp - g0) & 1) * TM * TN * 256)
                                if last_block:
                                    amx_pf_c[SDT](c_ptr, ir, jc, n, rows, cols)
                                if pc == 0:
                                    comptime for t in range(TM * TN):
                                        llvm_intrinsic['llvm.x86.tilezero', NoneType](Int8(t))
                                else:
                                    comptime for t in range(TM * TN):
                                        llvm_intrinsic['llvm.x86.tileloadd64', NoneType](Int8(t), st.unsafe_offset(t * 256), Int64(64))
                                if use_pack_a:
                                    var s = 0
                                    while s + 2 <= nsteps:
                                        comptime for tm_i in range(TM):
                                            llvm_intrinsic['llvm.x86.tileloadd64', NoneType](Int8(4 + tm_i), a_buf.unsafe_offset(((s) * TM + tm_i) * 512), Int64(64))
                                        comptime for tn_i in range(TN):
                                            llvm_intrinsic['llvm.x86.tileloadd64', NoneType](Int8(6 + tn_i), bpan.unsafe_offset(tn_i * panel_elems + (s) * 512), Int64(64))
                                            comptime for tm_i in range(TM):
                                                llvm_intrinsic['llvm.x86.tdpbf16ps', NoneType](Int8(tm_i * TN + tn_i), Int8(4 + tm_i), Int8(6 + tn_i))
                                        comptime for tm_i in range(TM):
                                            llvm_intrinsic['llvm.x86.tileloadd64', NoneType](Int8(4 + tm_i), a_buf.unsafe_offset(((s + 1) * TM + tm_i) * 512), Int64(64))
                                        comptime for tn_i in range(TN):
                                            llvm_intrinsic['llvm.x86.tileloadd64', NoneType](Int8(6 + tn_i), bpan.unsafe_offset(tn_i * panel_elems + (s + 1) * 512), Int64(64))
                                            comptime for tm_i in range(TM):
                                                llvm_intrinsic['llvm.x86.tdpbf16ps', NoneType](Int8(tm_i * TN + tn_i), Int8(4 + tm_i), Int8(6 + tn_i))
                                        s += 2
                                    if s < nsteps:
                                        comptime for tm_i in range(TM):
                                            llvm_intrinsic['llvm.x86.tileloadd64', NoneType](Int8(4 + tm_i), a_buf.unsafe_offset(((s) * TM + tm_i) * 512), Int64(64))
                                        comptime for tn_i in range(TN):
                                            llvm_intrinsic['llvm.x86.tileloadd64', NoneType](Int8(6 + tn_i), bpan.unsafe_offset(tn_i * panel_elems + (s) * 512), Int64(64))
                                            comptime for tm_i in range(TM):
                                                llvm_intrinsic['llvm.x86.tdpbf16ps', NoneType](Int8(tm_i * TN + tn_i), Int8(4 + tm_i), Int8(6 + tn_i))
                                else:
                                    var arow = a_ptr.unsafe_offset(ir * k + pc)
                                    var s = 0
                                    while s + 2 <= direct_steps:
                                        comptime for tm_i in range(TM):
                                            llvm_intrinsic['llvm.x86.tileloadd64', NoneType](Int8(4 + tm_i), arow.unsafe_offset(tm_i * 16 * k + 32 * (s)), Int64(k * 2))
                                        comptime for tn_i in range(TN):
                                            llvm_intrinsic['llvm.x86.tileloadd64', NoneType](Int8(6 + tn_i), bpan.unsafe_offset(tn_i * panel_elems + (s) * 512), Int64(64))
                                            comptime for tm_i in range(TM):
                                                llvm_intrinsic['llvm.x86.tdpbf16ps', NoneType](Int8(tm_i * TN + tn_i), Int8(4 + tm_i), Int8(6 + tn_i))
                                        comptime for tm_i in range(TM):
                                            llvm_intrinsic['llvm.x86.tileloadd64', NoneType](Int8(4 + tm_i), arow.unsafe_offset(tm_i * 16 * k + 32 * (s + 1)), Int64(k * 2))
                                        comptime for tn_i in range(TN):
                                            llvm_intrinsic['llvm.x86.tileloadd64', NoneType](Int8(6 + tn_i), bpan.unsafe_offset(tn_i * panel_elems + (s + 1) * 512), Int64(64))
                                            comptime for tm_i in range(TM):
                                                llvm_intrinsic['llvm.x86.tdpbf16ps', NoneType](Int8(tm_i * TN + tn_i), Int8(4 + tm_i), Int8(6 + tn_i))
                                        s += 2
                                    if s < direct_steps:
                                        comptime for tm_i in range(TM):
                                            llvm_intrinsic['llvm.x86.tileloadd64', NoneType](Int8(4 + tm_i), arow.unsafe_offset(tm_i * 16 * k + 32 * (s)), Int64(k * 2))
                                        comptime for tn_i in range(TN):
                                            llvm_intrinsic['llvm.x86.tileloadd64', NoneType](Int8(6 + tn_i), bpan.unsafe_offset(tn_i * panel_elems + (s) * 512), Int64(64))
                                            comptime for tm_i in range(TM):
                                                llvm_intrinsic['llvm.x86.tdpbf16ps', NoneType](Int8(tm_i * TN + tn_i), Int8(4 + tm_i), Int8(6 + tn_i))
                                    if direct_steps < nsteps:
                                        comptime for tm_i in range(TM):
                                            llvm_intrinsic['llvm.x86.tileloadd64', NoneType](Int8(4 + tm_i), apad.unsafe_offset(tm_i * 16 * 32), Int64(64))
                                        comptime for tn_i in range(TN):
                                            llvm_intrinsic['llvm.x86.tileloadd64', NoneType](Int8(6 + tn_i), bpan.unsafe_offset(tn_i * panel_elems + (direct_steps) * 512), Int64(64))
                                            comptime for tm_i in range(TM):
                                                llvm_intrinsic['llvm.x86.tdpbf16ps', NoneType](Int8(tm_i * TN + tn_i), Int8(4 + tm_i), Int8(6 + tn_i))
                                if not last_block:
                                    comptime for t in range(TM * TN):
                                        llvm_intrinsic['llvm.x86.tilestored64', NoneType](Int8(t), st.unsafe_offset(t * 256), Int64(64))
                                else:
                                    comptime for t in range(TM * TN):
                                        llvm_intrinsic['llvm.x86.tilestored64', NoneType](Int8(t), cbuf.unsafe_offset(t * 256), Int64(64))
                                    comptime if TN == 2:
                                        if cols == 32:
                                            comptime for tm_i in range(TM):
                                                var r0 = 16 * tm_i
                                                if rows > r0:
                                                    amx_store_c_pair[SDT](c_ptr, cbuf.unsafe_offset((tm_i * TN) * 256), ir + r0, jc, n, min(16, rows - r0))
                                        else:
                                            comptime for tm_i in range(TM):
                                                comptime for tn_i in range(TN):
                                                    var r0 = 16 * tm_i
                                                    var c0 = 16 * tn_i
                                                    if rows > r0 and cols > c0:
                                                        amx_store_c_tile[SDT](c_ptr, cbuf.unsafe_offset((tm_i * TN + tn_i) * 256), ir + r0, jc + c0, n, min(16, rows - r0), min(16, cols - c0))
                                    else:
                                        comptime for tm_i in range(TM):
                                            comptime for tn_i in range(TN):
                                                var r0 = 16 * tm_i
                                                var c0 = 16 * tn_i
                                                if rows > r0 and cols > c0:
                                                    amx_store_c_tile[SDT](c_ptr, cbuf.unsafe_offset((tm_i * TN + tn_i) * 256), ir + r0, jc + c0, n, min(16, rows - r0), min(16, cols - c0))
                        pc += kc_eff
                    mbb = mbb_hi
                g0 = g1
            llvm_intrinsic['llvm.x86.tilerelease', NoneType]()
        if nw <= 1:
            worker(0)
        else:
            fork_join(worker, nw)
