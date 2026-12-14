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

def gemm_96x11008x2048_f64(mut c: Matrix[DType.float64], a: Matrix[DType.float64], b: Matrix[DType.float64], mut ws: Workspace):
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
            c_ptr[unsafe_offset=i] = Scalar[DType.float64](0)
        return
    comptime SDT = DType.float64
    comptime CDT = DType.float64
    comptime CT = DType.float64
    comptime W = simd_width_of[CDT]()
    comptime NR = 4 * W + 0 * (W // 2)
    comptime MR = 6
    comptime NV = 4
    comptime NH = 0
    comptime KU = 2
    comptime KC = 256
    comptime ES_CDT = size_of[Scalar[CDT]]()
    comptime ES_CT = size_of[Scalar[CT]]()
    comptime PFL = 1
    comptime PANEL_PAD = 64 // ES_CDT
    var nc = max(NR, ((256 + NR - 1) // NR) * NR)
    var jt = (n + nc - 1) // nc
    var nw = min(4, jt)
    var pan_per_chunk = (min(nc, n) + NR - 1) // NR
    var kc_eff = min(KC, k)
    var n_mp = (m + MR - 1) // MR
    var ap_per_w = (((n_mp * MR * kc_eff) * ES_CDT + 63) // 64) * 64 // ES_CDT
    var ap_elems = nw * ap_per_w
    var slab_elems = (((pan_per_chunk * (kc_eff * NR + PANEL_PAD)) * ES_CDT + 63) // 64) * 64 // ES_CDT
    var b_total_bytes = (ap_elems + nw * slab_elems) * ES_CDT
    var total_bytes = b_total_bytes + 128
    var scratch = ws.reserve(total_bytes)
    var ap_base = scratch.unsafe_bitcast[Scalar[CDT]]()
    var bp_base = ap_base.unsafe_offset(ap_elems)
    var c_work = c_ptr
    def run_phase(wid: Int) {mut c_work, mut ap_base, mut bp_base, imm a_ptr, imm b_ptr, imm m, imm n, imm k, imm nc, imm jt, imm nw, imm slab_elems, imm n_mp, imm ap_per_w}:
        var jt0 = wid * jt // nw
        var jt1 = (wid + 1) * jt // nw
        var bp = bp_base.unsafe_offset(wid * slab_elems)
        var ap_w = ap_base.unsafe_offset(wid * ap_per_w)
        var pc = 0
        while pc < k:
            var kcur = min(KC, k - pc)
            for ip in range(n_mp):
                var rows = min(MR, m - ip * MR)
                pack_a_panel[SDT, CDT, MR](a_ptr.unsafe_offset(ip * MR * k + pc), k, ap_w.unsafe_offset(ip * kcur * MR), rows, kcur)
            var acc = pc > 0
            for t in range(jt0, jt1):
                var jc = t * nc
                var ncur = min(nc, n - jc)
                var npan = (ncur + NR - 1) // NR
                pack_b_slab[SDT, CDT, NV, NH, True](b_ptr.unsafe_offset(pc * n + jc), n, bp, kcur, ncur, kcur, PANEL_PAD)
                var pf_src = b_ptr
                var pf_groups = 1
                var pf_need = 0
                var steps = max(1, kcur // KU)
                var full_calls = (m // MR) * npan
                var pc_n = pc
                var t_n = t + 1
                if t_n >= jt1:
                    pc_n = pc + KC
                    t_n = jt0
                if pc_n < k and t_n < jt1 and full_calls > 0:
                    var jc_n = t_n * nc
                    pf_src = b_ptr.unsafe_offset(pc_n * n + jc_n)
                    var pf_kn = min(KC, k - pc_n)
                    var lead = Int(pf_src) % 64
                    var row_lines = (lead + min(nc, n - jc_n) * size_of[Scalar[SDT]]() + 63) // 64
                    pf_groups = (row_lines + PFL - 1) // PFL
                    var segs = (pf_kn + steps - 1) // steps
                    pf_need = min(full_calls, segs * pf_groups)
                var call = 0
                var ir = 0
                while ir < m:
                    for jp in range(npan):
                        var rows = min(MR, m - ir)
                        var cols = min(NR, ncur - jp * NR)
                        var dst = c_work.unsafe_offset(ir * n + jc + jp * NR)
                        var bpan = bp.unsafe_offset(jp * (kcur * NR + PANEL_PAD))
                        if rows == MR:
                            var qq = call - (full_calls - pf_need)
                            call += 1
                            if qq >= 0:
                                var pf_ptr = pf_src.unsafe_offset((qq // pf_groups) * steps * n + (qq % pf_groups) * PFL * (64 // size_of[Scalar[CDT]]()))
                                if cols == NR:
                                    tile_mul_pf[CDT, CT, CDT, CDT, MR, NV, NH, KU, PFL, True](dst, n, ap_w.unsafe_offset((ir // MR) * kcur * MR), 1, MR, bpan, NR, kcur, NR, acc, pf_ptr, n)
                                else:
                                    tile_mul_pf[CDT, CT, CDT, CDT, MR, NV, NH, KU, PFL, False](dst, n, ap_w.unsafe_offset((ir // MR) * kcur * MR), 1, MR, bpan, NR, kcur, cols, acc, pf_ptr, n)
                            else:
                                if cols == NR:
                                    tile_mul[CDT, CT, CDT, CDT, MR, NV, NH, KU, 0, True](dst, n, ap_w.unsafe_offset((ir // MR) * kcur * MR), 1, MR, bpan, NR, kcur, NR, acc)
                                else:
                                    tile_mul[CDT, CT, CDT, CDT, MR, NV, NH, KU, 0, False](dst, n, ap_w.unsafe_offset((ir // MR) * kcur * MR), 1, MR, bpan, NR, kcur, cols, acc)
                        else:
                            tile_rows[CDT, CT, CDT, CDT, MR, NV, NH, KU](rows, dst, n, ap_w.unsafe_offset((ir // MR) * kcur * MR), 1, MR, bpan, NR, kcur, cols, acc)
                    ir += MR
            pc += KC
    if nw <= 1:
        run_phase(0)
    else:
        fork_join(run_phase, nw)
