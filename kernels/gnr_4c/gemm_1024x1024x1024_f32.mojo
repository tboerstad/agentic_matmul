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

def gemm_1024x1024x1024_f32(mut c: Matrix[DType.float32], a: Matrix[DType.float32], b: Matrix[DType.float32], mut ws: Workspace):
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
            c_ptr[unsafe_offset=i] = Scalar[DType.float32](0)
        return
    comptime SDT = DType.float32
    comptime CDT = DType.float32
    comptime CT = DType.float32
    comptime W = simd_width_of[CDT]()
    comptime NR = 4 * W + 0 * (W // 2)
    comptime MR = 6
    comptime NV = 4
    comptime NH = 0
    comptime KU = 2
    comptime KC = 1024
    comptime ES_CDT = size_of[Scalar[CDT]]()
    comptime ES_CT = size_of[Scalar[CT]]()
    comptime MB = 8
    var num_mp = (m + MR - 1) // MR
    var num_np = (n + NR - 1) // NR
    var total = num_mp * num_np
    var nw = min(4, total)
    var grp = max(1, (256 + NR - 1) // NR)
    var kc_eff = min(KC, k)
    var b_per_w = (((grp * kc_eff * NR) * ES_CDT + 63) // 64) * 64 // ES_CDT
    var a_per_w = 0
    var per_w = b_per_w + a_per_w
    var work_bytes = nw * per_w * ES_CDT
    var scratch = ws.reserve(work_bytes + 64)
    var work_buf = scratch.unsafe_bitcast[Scalar[CDT]]()
    var c_work = c_ptr
    def run_phase(wid: Int) {mut c_work, mut work_buf, imm a_ptr, imm b_ptr, imm m, imm n, imm k, imm num_mp, imm total, imm nw, imm grp, imm kc_eff, imm per_w}:
        var t0 = wid * total // nw
        var t1 = (wid + 1) * total // nw
        if t0 >= t1:
            return
        var cp_lo = t0 // num_mp
        var cp_hi = (t1 - 1) // num_mp + 1
        var bp = work_buf.unsafe_offset(wid * per_w)
        var g0 = cp_lo
        while g0 < cp_hi:
            var g1 = min(cp_hi, g0 + grp)
            var g_cols = min((g1 - g0) * NR, n - g0 * NR)
            var pc = 0
            while pc < k:
                var kcur = min(kc_eff, k - pc)
                var acc = pc > 0
                pack_b_slab[SDT, CDT, NV, NH, True](b_ptr.unsafe_offset(pc * n + g0 * NR), n, bp, kcur, g_cols, kcur)
                var gr = 0
                while gr < num_mp:
                    var gr_end = min(num_mp, gr + MB)
                    for cp in range(g0, g1):
                        var jc = cp * NR
                        var cols = min(NR, n - jc)
                        var bpan = bp.unsafe_offset((cp - g0) * kcur * NR)
                        for rp in range(gr, gr_end):
                            var idx = cp * num_mp + rp
                            if idx < t0 or idx >= t1:
                                continue
                            var ir = rp * MR
                            var rows = min(MR, m - ir)
                            var dst = c_work.unsafe_offset(ir * n + jc)
                            if rows == MR and cols == NR:
                                tile_mul[CDT, CT, SDT, CDT, MR, NV, NH, KU, 0, True](dst, n, a_ptr.unsafe_offset(ir * k + pc), k, 1, bpan, NR, kcur, NR, acc)
                            elif rows == MR:
                                tile_mul[CDT, CT, SDT, CDT, MR, NV, NH, KU, 0, False](dst, n, a_ptr.unsafe_offset(ir * k + pc), k, 1, bpan, NR, kcur, cols, acc)
                            else:
                                tile_rows[CDT, CT, SDT, CDT, MR, NV, NH, KU](rows, dst, n, a_ptr.unsafe_offset(ir * k + pc), k, 1, bpan, NR, kcur, cols, acc)
                    gr += MB
                pc += kc_eff
            g0 = g1
    if nw <= 1:
        run_phase(0)
    else:
        fork_join(run_phase, nw)
