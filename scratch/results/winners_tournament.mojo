"""Generated multi-shape round-robin tournament benchmark with shared SOL ceilings."""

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
    amx_gemm_core,
    cast_range,
    gemv_row_block,
    pack_a_panel,
    pack_b_slab,
    rowdot_driver,
    tile_edge,
    tile_mul,
    tile_mul_pf,
    tile_rows,
)
from max.algorithm import parallelize
from std.math import abs, sqrt
from std.sys import CompilationTarget, argv, num_physical_cores, simd_width_of, size_of
from std.collections import List
from std.time import perf_counter_ns


def _fill[dtype: DType](mut mat: Matrix[dtype], seed: Int):
    for i in range(mat.rows):
        for j in range(mat.cols):
            mat[i, j] = Scalar[dtype](Float64((i * mat.cols + j) % seed) * 0.0625)


def _warm_pool():
    var xs = List[Int64]()
    for _ in range(max(2, num_physical_cores())):
        xs.append(0)
    var p = xs.unsafe_ptr()
    def noop(wid: Int) {imm p}:
        p[unsafe_offset=wid] = Int64(wid)
    if num_physical_cores() > 1:
        fork_join(noop, num_physical_cores())

def _verify_match[dtype: DType](
    name: String,
    got: Matrix[dtype],
    ref_m: Matrix[dtype],
    tol: Float64,
    use_rel: Bool,
    quiet: Bool = True,
) raises:
    var worst = Float64(0.0)
    for i in range(got.rows):
        for j in range(got.cols):
            var g = Float64(got[i, j])
            var r = Float64(ref_m[i, j])
            var diff = abs(g - r)
            var metric = (diff / max(Float64(1e-3), abs(r))) if use_rel else diff
            if metric > worst:
                worst = metric
    if worst > tol:
        raise Error("VERIFY FAIL " + name + " worst=" + String(worst) + " tol=" + String(tol))
    if not quiet:
        print("PASS", name, "err=" + String(worst))


def _roofline_and_ach(
    m: Int,
    n: Int,
    k: Int,
    elem_bytes: Int,
    comp_peak_gf: Float64,
    tile_eff: Float64,
    l3_bw: Float64,
    dram_bw: Float64,
    l3_sz: Int,
) -> Tuple[Float64, Float64]:
    var bytes = Float64(m * k + k * n + m * n) * Float64(elem_bytes)
    var flops = 2.0 * Float64(m) * Float64(n) * Float64(k)
    var ai = flops / max(Float64(1.0), bytes)
    var bw = dram_bw if bytes > Float64(l3_sz) else l3_bw
    var bw_cap = ai * bw
    return (min(comp_peak_gf, bw_cap), min(comp_peak_gf * tile_eff, bw_cap))


def _summarize_tournament(
    name: String,
    g_ep: List[Float64],
    d_ep: List[Float64],
    rel_ep: List[Float64],
    roof_sol: Float64,
    ach_sol: Float64,
    pred_gf: Float64,
):
    var n = len(g_ep)
    var sum_g = Float64(0.0)
    var sum_d = Float64(0.0)
    var sum_r = Float64(0.0)
    var sum_rel = Float64(0.0)
    for i in range(n):
        sum_g += g_ep[i]
        sum_d += d_ep[i]
        sum_r += g_ep[i] / max(Float64(1e-9), d_ep[i])
        sum_rel += rel_ep[i]
    var mean_g = sum_g / Float64(n)
    var mean_d = sum_d / Float64(n)
    var mean_r = sum_r / Float64(n)
    var var_r = Float64(0.0)
    var mean_rel = sum_rel / Float64(n)
    var var_rel = Float64(0.0)
    for i in range(n):
        var diff = g_ep[i] / max(Float64(1e-9), d_ep[i]) - mean_r
        var_r += diff * diff
        var drel = rel_ep[i] - mean_rel
        var_rel += drel * drel
    var sd_r = sqrt(var_r / Float64(max(1, n - 1)))
    var sd_rel = sqrt(var_rel / Float64(max(1, n - 1)))
    var lo = mean_r - 2.0 * sd_r
    var hi = mean_r + 2.0 * sd_r
    var verdict = "WIN" if lo > 1.0 else ("LOSE" if hi < 1.0 else "tie")
    var pct_r = 100.0 * mean_g / max(Float64(1e-9), roof_sol)
    var pct_a = 100.0 * mean_g / max(Float64(1e-9), ach_sol)
    var mod_err = 100.0 * (mean_g / max(Float64(1e-9), pred_gf) - 1.0)
    print(
        "BENCH", name,
        "gen=" + String(mean_g),
        "disp=" + String(mean_d),
        "ratio=" + String(mean_r),
        "sd=" + String(sd_r),
        verdict,
        "rSOL=" + String(pct_r),
        "achSOL=" + String(pct_a),
        "pred=" + String(pred_gf),
        "err=" + String(mod_err),
        "rel=" + String(mean_rel),
        "rel_sd=" + String(sd_rel),
    )

def k_0_0(mut c: Matrix[DType.float64], a: Matrix[DType.float64], b: Matrix[DType.float64], mut ws: Workspace):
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
    comptime KC = 512
    comptime ES_CDT = size_of[Scalar[CDT]]()
    comptime ES_CT = size_of[Scalar[CT]]()
    comptime PFL = 0
    comptime PANEL_PAD = 64 // ES_CDT
    var nc = max(NR, ((128 + NR - 1) // NR) * NR)
    var jt = (n + nc - 1) // nc
    var nw = min(4, jt)
    var pan_per_chunk = (min(nc, n) + NR - 1) // NR
    var kc_eff = min(KC, k)
    var ap_elems = 0
    var slab_elems = (((pan_per_chunk * (kc_eff * NR + PANEL_PAD)) * ES_CDT + 63) // 64) * 64 // ES_CDT
    var work_bytes = (ap_elems + nw * slab_elems) * ES_CDT
    var scratch = ws.reserve(max(64, work_bytes + 64))
    var _s_cdt = scratch.unsafe_bitcast[Scalar[CDT]]()
    var ap_base = _s_cdt
    var bp_base = _s_cdt.unsafe_offset(ap_elems)
    var c_work = c_ptr
    def run_phase(wid: Int) {mut c_work, mut ap_base, mut bp_base, imm a_ptr, imm b_ptr, imm m, imm n, imm k, imm nc, imm jt, imm nw, imm slab_elems}:
        var jt0 = wid * jt // nw
        var jt1 = (wid + 1) * jt // nw
        var bp = bp_base.unsafe_offset(wid * slab_elems)
        for t in range(jt0, jt1):
            var jc = t * nc
            var ncur = min(nc, n - jc)
            var npan = (ncur + NR - 1) // NR
            var pc = 0
            while pc < k:
                var kcur = min(KC, k - pc)
                pack_b_slab[SDT, CDT, NV, NH, True](b_ptr.unsafe_offset(pc * n + jc), n, bp, kcur, ncur, kcur, PANEL_PAD)
                var acc = pc > 0
                var ir = 0
                while ir < m:
                    for jp in range(npan):
                        var rows = min(MR, m - ir)
                        var cols = min(NR, ncur - jp * NR)
                        var dst = c_work.unsafe_offset(ir * n + jc + jp * NR)
                        var bpan = bp.unsafe_offset(jp * (kcur * NR + PANEL_PAD))
                        if rows == MR and cols == NR:
                            tile_mul[CDT, CT, SDT, CDT, MR, NV, NH, KU, 0, True](dst, n, a_ptr.unsafe_offset(ir * k + pc), k, 1, bpan, NR, kcur, NR, acc)
                        elif rows == MR:
                            tile_mul[CDT, CT, SDT, CDT, MR, NV, NH, KU, 0, False](dst, n, a_ptr.unsafe_offset(ir * k + pc), k, 1, bpan, NR, kcur, cols, acc)
                        else:
                            tile_rows[CDT, CT, SDT, CDT, MR, NV, NH, KU](rows, dst, n, a_ptr.unsafe_offset(ir * k + pc), k, 1, bpan, NR, kcur, cols, acc)
                    ir += MR
                pc += KC
    if nw <= 1:
        run_phase(0)
    else:
        fork_join(run_phase, nw)

def k_1_0(mut c: Matrix[DType.float64], a: Matrix[DType.float64], b: Matrix[DType.float64], mut ws: Workspace):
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
    comptime KC = 1024
    comptime ES_CDT = size_of[Scalar[CDT]]()
    comptime ES_CT = size_of[Scalar[CT]]()
    comptime PFL = 0
    comptime PANEL_PAD = 64 // ES_CDT
    var nc = max(NR, ((64 + NR - 1) // NR) * NR)
    var jt = (n + nc - 1) // nc
    var nw = min(4, jt)
    var pan_per_chunk = (min(nc, n) + NR - 1) // NR
    var kc_eff = min(KC, k)
    var ap_elems = 0
    var slab_elems = (((pan_per_chunk * (kc_eff * NR + PANEL_PAD)) * ES_CDT + 63) // 64) * 64 // ES_CDT
    var work_bytes = (ap_elems + nw * slab_elems) * ES_CDT
    var scratch = ws.reserve(max(64, work_bytes + 64))
    var _s_cdt = scratch.unsafe_bitcast[Scalar[CDT]]()
    var ap_base = _s_cdt
    var bp_base = _s_cdt.unsafe_offset(ap_elems)
    var c_work = c_ptr
    def run_phase(wid: Int) {mut c_work, mut ap_base, mut bp_base, imm a_ptr, imm b_ptr, imm m, imm n, imm k, imm nc, imm jt, imm nw, imm slab_elems}:
        var jt0 = wid * jt // nw
        var jt1 = (wid + 1) * jt // nw
        var bp = bp_base.unsafe_offset(wid * slab_elems)
        for t in range(jt0, jt1):
            var jc = t * nc
            var ncur = min(nc, n - jc)
            var npan = (ncur + NR - 1) // NR
            var pc = 0
            while pc < k:
                var kcur = min(KC, k - pc)
                pack_b_slab[SDT, CDT, NV, NH, True](b_ptr.unsafe_offset(pc * n + jc), n, bp, kcur, ncur, kcur, PANEL_PAD)
                var acc = pc > 0
                var ir = 0
                while ir < m:
                    for jp in range(npan):
                        var rows = min(MR, m - ir)
                        var cols = min(NR, ncur - jp * NR)
                        var dst = c_work.unsafe_offset(ir * n + jc + jp * NR)
                        var bpan = bp.unsafe_offset(jp * (kcur * NR + PANEL_PAD))
                        if rows == MR and cols == NR:
                            tile_mul[CDT, CT, SDT, CDT, MR, NV, NH, KU, 0, True](dst, n, a_ptr.unsafe_offset(ir * k + pc), k, 1, bpan, NR, kcur, NR, acc)
                        elif rows == MR:
                            tile_mul[CDT, CT, SDT, CDT, MR, NV, NH, KU, 0, False](dst, n, a_ptr.unsafe_offset(ir * k + pc), k, 1, bpan, NR, kcur, cols, acc)
                        else:
                            tile_rows[CDT, CT, SDT, CDT, MR, NV, NH, KU](rows, dst, n, a_ptr.unsafe_offset(ir * k + pc), k, 1, bpan, NR, kcur, cols, acc)
                    ir += MR
                pc += KC
    if nw <= 1:
        run_phase(0)
    else:
        fork_join(run_phase, nw)

def k_2_0(mut c: Matrix[DType.float64], a: Matrix[DType.float64], b: Matrix[DType.float64], mut ws: Workspace):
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
    comptime PFL = 0
    comptime PANEL_PAD = 64 // ES_CDT
    var nc = max(NR, ((512 + NR - 1) // NR) * NR)
    var jt = (n + nc - 1) // nc
    var nw = min(4, jt)
    var pan_per_chunk = (min(nc, n) + NR - 1) // NR
    var kc_eff = min(KC, k)
    var ap_elems = 0
    var slab_elems = (((pan_per_chunk * (kc_eff * NR + PANEL_PAD)) * ES_CDT + 63) // 64) * 64 // ES_CDT
    var work_bytes = (ap_elems + nw * slab_elems) * ES_CDT
    var scratch = ws.reserve(max(64, work_bytes + 64))
    var _s_cdt = scratch.unsafe_bitcast[Scalar[CDT]]()
    var ap_base = _s_cdt
    var bp_base = _s_cdt.unsafe_offset(ap_elems)
    var c_work = c_ptr
    def run_phase(wid: Int) {mut c_work, mut ap_base, mut bp_base, imm a_ptr, imm b_ptr, imm m, imm n, imm k, imm nc, imm jt, imm nw, imm slab_elems}:
        var jt0 = wid * jt // nw
        var jt1 = (wid + 1) * jt // nw
        var bp = bp_base.unsafe_offset(wid * slab_elems)
        for t in range(jt0, jt1):
            var jc = t * nc
            var ncur = min(nc, n - jc)
            var npan = (ncur + NR - 1) // NR
            var pc = 0
            while pc < k:
                var kcur = min(KC, k - pc)
                pack_b_slab[SDT, CDT, NV, NH, True](b_ptr.unsafe_offset(pc * n + jc), n, bp, kcur, ncur, kcur, PANEL_PAD)
                var acc = pc > 0
                var ir = 0
                while ir < m:
                    for jp in range(npan):
                        var rows = min(MR, m - ir)
                        var cols = min(NR, ncur - jp * NR)
                        var dst = c_work.unsafe_offset(ir * n + jc + jp * NR)
                        var bpan = bp.unsafe_offset(jp * (kcur * NR + PANEL_PAD))
                        if rows == MR and cols == NR:
                            tile_mul[CDT, CT, SDT, CDT, MR, NV, NH, KU, 0, True](dst, n, a_ptr.unsafe_offset(ir * k + pc), k, 1, bpan, NR, kcur, NR, acc)
                        elif rows == MR:
                            tile_mul[CDT, CT, SDT, CDT, MR, NV, NH, KU, 0, False](dst, n, a_ptr.unsafe_offset(ir * k + pc), k, 1, bpan, NR, kcur, cols, acc)
                        else:
                            tile_rows[CDT, CT, SDT, CDT, MR, NV, NH, KU](rows, dst, n, a_ptr.unsafe_offset(ir * k + pc), k, 1, bpan, NR, kcur, cols, acc)
                    ir += MR
                pc += KC
    if nw <= 1:
        run_phase(0)
    else:
        fork_join(run_phase, nw)

def k_3_0(mut c: Matrix[DType.float64], a: Matrix[DType.float64], b: Matrix[DType.float64], mut ws: Workspace):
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
    comptime KC = 4096
    comptime ES_CDT = size_of[Scalar[CDT]]()
    comptime ES_CT = size_of[Scalar[CT]]()
    var n_mp = (m + MR - 1) // MR
    var nw = min(4, n_mp)
    var c_work = c_ptr
    def run_phase(wid: Int) {mut c_work, imm a_ptr, imm b_ptr, imm m, imm n, imm k, imm n_mp, imm nw}:
        var ip0 = (wid * n_mp) // nw
        var ip1 = ((wid + 1) * n_mp) // nw
        for ip in range(ip0, ip1):
            var i0 = ip * MR
            var rows = min(MR, m - i0)
            var pc = 0
            while pc < k:
                var kcur = min(KC, k - pc)
                var acc = pc > 0
                var j = 0
                while j < n:
                    var cols = min(NR, n - j)
                    var dst = c_work.unsafe_offset(i0 * n + j)
                    var bp = b_ptr.unsafe_offset(pc * n + j)
                    if rows == MR and cols == NR:
                        tile_mul[CDT, CT, DType.float64, DType.float64, MR, NV, NH, KU, 0, True](dst, n, a_ptr.unsafe_offset(i0 * k + pc), k, 1, bp, n, kcur, NR, acc)
                    elif cols == NR:
                        tile_rows[CDT, CT, DType.float64, DType.float64, MR, NV, NH, KU](rows, dst, n, a_ptr.unsafe_offset(i0 * k + pc), k, 1, bp, n, kcur, NR, acc)
                    else:
                        tile_edge[CDT, CT, DType.float64, DType.float64, MR, NV, NH, KU](rows, cols, dst, n, a_ptr.unsafe_offset(i0 * k + pc), k, 1, bp, n, kcur, acc)
                    j += NR
                pc += KC
    if nw <= 1:
        run_phase(0)
    else:
        fork_join(run_phase, nw)

def k_4_0(mut c: Matrix[DType.float32], a: Matrix[DType.float32], b: Matrix[DType.float32], mut ws: Workspace):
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
    comptime W = simd_width_of[CDT]()
    comptime NR = 6 * W + 0 * (W // 2)
    comptime MR = 1
    comptime NV = 6
    comptime NH = 0
    comptime KU = 4
    comptime KC = 48
    comptime ES_CDT = size_of[Scalar[CDT]]()
    comptime BPF = 0
    comptime NC = 4096
    var step = max(1, 64 // size_of[Scalar[SDT]]())
    var ks = max(step, (((k + step - 1) // step + 4 - 1) // 4) * step)
    var nact = max(1, (k + ks - 1) // ks)
    var kc_eff = min(KC, ks)
    var mn = m * n
    var ap_per = 0
    var bp_per = 0
    var per_w = (((ap_per + bp_per) * ES_CDT + 63) // 64) * 64 // ES_CDT
    var n_planes = nact - 1
    var planes_elems = (((max(1, n_planes) * mn) * ES_CDT + 63) // 64) * 64 // ES_CDT
    var work_bytes = (planes_elems) * ES_CDT
    var scratch = ws.reserve(max(64, work_bytes + 128))
    var _s_cdt = scratch.unsafe_bitcast[Scalar[CDT]]()
    var parts = _s_cdt
    var phase = scratch.unsafe_offset(work_bytes).unsafe_bitcast[Int]()
    phase[unsafe_offset=0] = 0
    def job(wid: Int) {mut c_ptr, mut parts, imm a_ptr, imm b_ptr, imm phase, imm m, imm n, imm k, imm ks, imm kc_eff, imm nact, imm mn}:
        if phase[unsafe_offset=0] == 0:
            var k0 = min(k, wid * ks)
            var k1 = min(k, k0 + ks)
            if k0 >= k1:
                return
            var write_direct_c = wid == 0
            if m == 1:
                if write_direct_c:
                    gemv_row_block[CDT, SDT, SDT, SDT, BPF](c_ptr, a_ptr, b_ptr, n, 0, n, k0, k1)
                else:
                    gemv_row_block[CDT, CDT, SDT, SDT, BPF](parts.unsafe_offset((wid - 1) * mn), a_ptr, b_ptr, n, 0, n, k0, k1)
                return
            var pc = k0
            var first = True
            while pc < k1:
                var kcur = min(kc_eff, k1 - pc)
                var acc = not first
                var jc = 0
                while jc < n:
                    var jend = min(n, jc + NC)
                    var ir = 0
                    while ir < m:
                        var rows = min(MR, m - ir)
                        var jr = jc
                        while jr < jend:
                            var cols = min(NR, jend - jr)
                            var bp = b_ptr.unsafe_offset(pc * n + jr)
                            if write_direct_c:
                                var dst_c = c_ptr.unsafe_offset(ir * n + jr)
                                if rows == MR and cols == NR:
                                    tile_mul[CDT, SDT, SDT, SDT, MR, NV, NH, KU, BPF, True](dst_c, n, a_ptr.unsafe_offset(ir * k + pc), k, 1, bp, n, kcur, NR, acc)
                                elif cols == NR:
                                    tile_rows[CDT, SDT, SDT, SDT, MR, NV, NH, KU](rows, dst_c, n, a_ptr.unsafe_offset(ir * k + pc), k, 1, bp, n, kcur, NR, acc)
                                else:
                                    tile_edge[CDT, SDT, SDT, SDT, MR, NV, NH, KU](rows, cols, dst_c, n, a_ptr.unsafe_offset(ir * k + pc), k, 1, bp, n, kcur, acc)
                            else:
                                var plane_off = (wid - 1) * mn
                                var dst_p = parts.unsafe_offset(plane_off + ir * n + jr)
                                if rows == MR and cols == NR:
                                    tile_mul[CDT, CDT, SDT, SDT, MR, NV, NH, KU, BPF, True](dst_p, n, a_ptr.unsafe_offset(ir * k + pc), k, 1, bp, n, kcur, NR, acc)
                                elif cols == NR:
                                    tile_rows[CDT, CDT, SDT, SDT, MR, NV, NH, KU](rows, dst_p, n, a_ptr.unsafe_offset(ir * k + pc), k, 1, bp, n, kcur, NR, acc)
                                else:
                                    tile_edge[CDT, CDT, SDT, SDT, MR, NV, NH, KU](rows, cols, dst_p, n, a_ptr.unsafe_offset(ir * k + pc), k, 1, bp, n, kcur, acc)
                            jr += NR
                        ir += MR
                    jc += NC
                pc += kc_eff
                first = False
            return
        var lo = (wid * mn) // nact
        var hi = ((wid + 1) * mn) // nact
        var idx = lo
        while idx + W <= hi:
            var sv = c_ptr.unsafe_load[width=W](offset=idx).cast[CDT]()
            for p in range(1, nact):
                sv += parts.unsafe_load[width=W](offset = (p - 1) * mn + idx)
            c_ptr.unsafe_store(offset=idx, val=sv.cast[SDT]())
            idx += W
        while idx < hi:
            var s = c_ptr[unsafe_offset=idx].cast[CDT]()
            for p in range(1, nact):
                s += parts[unsafe_offset = (p - 1) * mn + idx]
            c_ptr[unsafe_offset=idx] = s.cast[SDT]()
            idx += 1
    if nact == 1:
        job(0)
    else:
        fork_join(job, nact)
        phase[unsafe_offset=0] = 1
        fork_join(job, nact)

def k_5_0(mut c: Matrix[DType.float32], a: Matrix[DType.float32], b: Matrix[DType.float32], mut ws: Workspace):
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
    comptime NR = 1 * W + 1 * (W // 2)
    comptime MR = 10
    comptime NV = 1
    comptime NH = 1
    comptime KU = 2
    comptime KC = 512
    comptime ES_CDT = size_of[Scalar[CDT]]()
    comptime ES_CT = size_of[Scalar[CT]]()
    var n_mp = (m + MR - 1) // MR
    var nw = min(4, n_mp)
    var c_work = c_ptr
    def run_phase(wid: Int) {mut c_work, imm a_ptr, imm b_ptr, imm m, imm n, imm k, imm n_mp, imm nw}:
        var ip0 = (wid * n_mp) // nw
        var ip1 = ((wid + 1) * n_mp) // nw
        for ip in range(ip0, ip1):
            var i0 = ip * MR
            var rows = min(MR, m - i0)
            var pc = 0
            while pc < k:
                var kcur = min(KC, k - pc)
                var acc = pc > 0
                var j = 0
                while j < n:
                    var cols = min(NR, n - j)
                    var dst = c_work.unsafe_offset(i0 * n + j)
                    var bp = b_ptr.unsafe_offset(pc * n + j)
                    if rows == MR and cols == NR:
                        tile_mul[CDT, CT, DType.float32, DType.float32, MR, NV, NH, KU, 0, True](dst, n, a_ptr.unsafe_offset(i0 * k + pc), k, 1, bp, n, kcur, NR, acc)
                    elif cols == NR:
                        tile_rows[CDT, CT, DType.float32, DType.float32, MR, NV, NH, KU](rows, dst, n, a_ptr.unsafe_offset(i0 * k + pc), k, 1, bp, n, kcur, NR, acc)
                    else:
                        tile_edge[CDT, CT, DType.float32, DType.float32, MR, NV, NH, KU](rows, cols, dst, n, a_ptr.unsafe_offset(i0 * k + pc), k, 1, bp, n, kcur, acc)
                    j += NR
                pc += KC
    if nw <= 1:
        run_phase(0)
    else:
        fork_join(run_phase, nw)

def k_6_0(mut c: Matrix[DType.bfloat16], a: Matrix[DType.bfloat16], b: Matrix[DType.bfloat16], mut ws: Workspace):
    comptime if not CompilationTarget.has_intel_amx():
        matmul_dispatch(c, a, b)
        return
    else:
        comptime SDT = DType.bfloat16
        comptime CDT = DType.bfloat16
        if not amx_usable[CDT]():
            matmul_dispatch(c, a, b)
            return
        comptime KC = 512
        comptime NC = 512
        comptime TM = 2
        comptime TN = 2
        comptime B_STREAM_T1 = True
        amx_gemm_core[SDT, CDT, TM, TN, KC, NC, 2, False, False, B_STREAM_T1, 4, 1](
            c, a, b, ws
        )

def _run_tournament_0(
    mut ws: Workspace, epochs: Int, runs: Int,
    l3_bw: Float64, dram_bw: Float64, l3_sz: Int,
    f64_peak: Float64, f32_peak: Float64, amx_peak: Float64,
) raises:
    var a = Matrix[DType.float64](512, 512)
    var b = Matrix[DType.float64](512, 512)
    var c = Matrix[DType.float64](512, 512)
    var d = Matrix[DType.float64](512, 512)
    _fill(a, 17)
    _fill(b, 13)
    matmul_dispatch(d, a, b)
    k_0_0(c, a, b, ws)
    _verify_match('g0_win', c, d, 1e-07, False)
    var flops = 2.0 * Float64(512) * Float64(512) * Float64(512)
    var d_ep = List[Float64]()
    var g_ep_0 = List[Float64]()
    var rel_ep_0 = List[Float64]()
    for e in range(epochs):
        var d_min = Float64(1e30)
        var min_0 = Float64(1e30)
        for r in range(runs):
            for step in range(2):
                var slot = (step + e + r) % 2
                if slot == 0:
                    var t_s = perf_counter_ns()
                    k_0_0(c, a, b, ws)
                    min_0 = min(min_0, Float64(perf_counter_ns() - t_s))
                else:
                    var t_d = perf_counter_ns()
                    matmul_dispatch(d, a, b)
                    d_min = min(d_min, Float64(perf_counter_ns() - t_d))
        var best_gen = min_0
        d_ep.append(flops / d_min)
        g_ep_0.append(flops / min_0)
        rel_ep_0.append(best_gen / max(Float64(1e-9), min_0))
    var sp_0 = _roofline_and_ach(512, 512, 512, 8, f64_peak, 0.93735, l3_bw, dram_bw, l3_sz)
    _summarize_tournament('g0_win', g_ep_0, d_ep, rel_ep_0, sp_0[0], sp_0[1], 288.4750547296995)

def _run_tournament_1(
    mut ws: Workspace, epochs: Int, runs: Int,
    l3_bw: Float64, dram_bw: Float64, l3_sz: Int,
    f64_peak: Float64, f32_peak: Float64, amx_peak: Float64,
) raises:
    var a = Matrix[DType.float64](96, 1024)
    var b = Matrix[DType.float64](1024, 2048)
    var c = Matrix[DType.float64](96, 2048)
    var d = Matrix[DType.float64](96, 2048)
    _fill(a, 17)
    _fill(b, 13)
    matmul_dispatch(d, a, b)
    k_1_0(c, a, b, ws)
    _verify_match('g1_win', c, d, 1e-07, False)
    var flops = 2.0 * Float64(96) * Float64(2048) * Float64(1024)
    var d_ep = List[Float64]()
    var g_ep_0 = List[Float64]()
    var rel_ep_0 = List[Float64]()
    for e in range(epochs):
        var d_min = Float64(1e30)
        var min_0 = Float64(1e30)
        for r in range(runs):
            for step in range(2):
                var slot = (step + e + r) % 2
                if slot == 0:
                    var t_s = perf_counter_ns()
                    k_1_0(c, a, b, ws)
                    min_0 = min(min_0, Float64(perf_counter_ns() - t_s))
                else:
                    var t_d = perf_counter_ns()
                    matmul_dispatch(d, a, b)
                    d_min = min(d_min, Float64(perf_counter_ns() - t_d))
        var best_gen = min_0
        d_ep.append(flops / d_min)
        g_ep_0.append(flops / min_0)
        rel_ep_0.append(best_gen / max(Float64(1e-9), min_0))
    var sp_0 = _roofline_and_ach(96, 2048, 1024, 8, f64_peak, 0.93735, l3_bw, dram_bw, l3_sz)
    _summarize_tournament('g1_win', g_ep_0, d_ep, rel_ep_0, sp_0[0], sp_0[1], 253.72793364363127)

def _run_tournament_2(
    mut ws: Workspace, epochs: Int, runs: Int,
    l3_bw: Float64, dram_bw: Float64, l3_sz: Int,
    f64_peak: Float64, f32_peak: Float64, amx_peak: Float64,
) raises:
    var a = Matrix[DType.float64](512, 1024)
    var b = Matrix[DType.float64](1024, 2048)
    var c = Matrix[DType.float64](512, 2048)
    var d = Matrix[DType.float64](512, 2048)
    _fill(a, 17)
    _fill(b, 13)
    matmul_dispatch(d, a, b)
    k_2_0(c, a, b, ws)
    _verify_match('g2_win', c, d, 1e-07, False)
    var flops = 2.0 * Float64(512) * Float64(2048) * Float64(1024)
    var d_ep = List[Float64]()
    var g_ep_0 = List[Float64]()
    var rel_ep_0 = List[Float64]()
    for e in range(epochs):
        var d_min = Float64(1e30)
        var min_0 = Float64(1e30)
        for r in range(runs):
            for step in range(2):
                var slot = (step + e + r) % 2
                if slot == 0:
                    var t_s = perf_counter_ns()
                    k_2_0(c, a, b, ws)
                    min_0 = min(min_0, Float64(perf_counter_ns() - t_s))
                else:
                    var t_d = perf_counter_ns()
                    matmul_dispatch(d, a, b)
                    d_min = min(d_min, Float64(perf_counter_ns() - t_d))
        var best_gen = min_0
        d_ep.append(flops / d_min)
        g_ep_0.append(flops / min_0)
        rel_ep_0.append(best_gen / max(Float64(1e-9), min_0))
    var sp_0 = _roofline_and_ach(512, 2048, 1024, 8, f64_peak, 0.93735, l3_bw, dram_bw, l3_sz)
    _summarize_tournament('g2_win', g_ep_0, d_ep, rel_ep_0, sp_0[0], sp_0[1], 307.934282968854)

def _run_tournament_3(
    mut ws: Workspace, epochs: Int, runs: Int,
    l3_bw: Float64, dram_bw: Float64, l3_sz: Int,
    f64_peak: Float64, f32_peak: Float64, amx_peak: Float64,
) raises:
    var a = Matrix[DType.float64](32, 4096)
    var b = Matrix[DType.float64](4096, 32)
    var c = Matrix[DType.float64](32, 32)
    var d = Matrix[DType.float64](32, 32)
    _fill(a, 17)
    _fill(b, 13)
    matmul_dispatch(d, a, b)
    k_3_0(c, a, b, ws)
    _verify_match('g3_win', c, d, 1e-07, False)
    var flops = 2.0 * Float64(32) * Float64(32) * Float64(4096)
    var d_ep = List[Float64]()
    var g_ep_0 = List[Float64]()
    var rel_ep_0 = List[Float64]()
    for e in range(epochs):
        var d_min = Float64(1e30)
        var min_0 = Float64(1e30)
        for r in range(runs):
            for step in range(2):
                var slot = (step + e + r) % 2
                if slot == 0:
                    var t_s = perf_counter_ns()
                    k_3_0(c, a, b, ws)
                    min_0 = min(min_0, Float64(perf_counter_ns() - t_s))
                else:
                    var t_d = perf_counter_ns()
                    matmul_dispatch(d, a, b)
                    d_min = min(d_min, Float64(perf_counter_ns() - t_d))
        var best_gen = min_0
        d_ep.append(flops / d_min)
        g_ep_0.append(flops / min_0)
        rel_ep_0.append(best_gen / max(Float64(1e-9), min_0))
    var sp_0 = _roofline_and_ach(32, 32, 4096, 8, f64_peak, 0.93735, l3_bw, dram_bw, l3_sz)
    _summarize_tournament('g3_win', g_ep_0, d_ep, rel_ep_0, sp_0[0], sp_0[1], 322.694810911716)

def _run_tournament_4(
    mut ws: Workspace, epochs: Int, runs: Int,
    l3_bw: Float64, dram_bw: Float64, l3_sz: Int,
    f64_peak: Float64, f32_peak: Float64, amx_peak: Float64,
) raises:
    var a = Matrix[DType.float32](1, 2048)
    var b = Matrix[DType.float32](2048, 4096)
    var c = Matrix[DType.float32](1, 4096)
    var d = Matrix[DType.float32](1, 4096)
    _fill(a, 17)
    _fill(b, 13)
    matmul_dispatch(d, a, b)
    k_4_0(c, a, b, ws)
    _verify_match('g4_win', c, d, 0.0002, True)
    var flops = 2.0 * Float64(1) * Float64(4096) * Float64(2048)
    var d_ep = List[Float64]()
    var g_ep_0 = List[Float64]()
    var rel_ep_0 = List[Float64]()
    for e in range(epochs):
        var d_min = Float64(1e30)
        var min_0 = Float64(1e30)
        for r in range(runs):
            for step in range(2):
                var slot = (step + e + r) % 2
                if slot == 0:
                    var t_s = perf_counter_ns()
                    k_4_0(c, a, b, ws)
                    min_0 = min(min_0, Float64(perf_counter_ns() - t_s))
                else:
                    var t_d = perf_counter_ns()
                    matmul_dispatch(d, a, b)
                    d_min = min(d_min, Float64(perf_counter_ns() - t_d))
        var best_gen = min_0
        d_ep.append(flops / d_min)
        g_ep_0.append(flops / min_0)
        rel_ep_0.append(best_gen / max(Float64(1e-9), min_0))
    var sp_0 = _roofline_and_ach(1, 4096, 2048, 4, f32_peak, 0.93735, l3_bw, dram_bw, l3_sz)
    _summarize_tournament('g4_win', g_ep_0, d_ep, rel_ep_0, sp_0[0], sp_0[1], 26.863940647318735)

def _run_tournament_5(
    mut ws: Workspace, epochs: Int, runs: Int,
    l3_bw: Float64, dram_bw: Float64, l3_sz: Int,
    f64_peak: Float64, f32_peak: Float64, amx_peak: Float64,
) raises:
    var a = Matrix[DType.float32](1024, 512)
    var b = Matrix[DType.float32](512, 24)
    var c = Matrix[DType.float32](1024, 24)
    var d = Matrix[DType.float32](1024, 24)
    _fill(a, 17)
    _fill(b, 13)
    matmul_dispatch(d, a, b)
    k_5_0(c, a, b, ws)
    _verify_match('g5_win', c, d, 0.0002, True)
    var flops = 2.0 * Float64(1024) * Float64(24) * Float64(512)
    var d_ep = List[Float64]()
    var g_ep_0 = List[Float64]()
    var rel_ep_0 = List[Float64]()
    for e in range(epochs):
        var d_min = Float64(1e30)
        var min_0 = Float64(1e30)
        for r in range(runs):
            for step in range(2):
                var slot = (step + e + r) % 2
                if slot == 0:
                    var t_s = perf_counter_ns()
                    k_5_0(c, a, b, ws)
                    min_0 = min(min_0, Float64(perf_counter_ns() - t_s))
                else:
                    var t_d = perf_counter_ns()
                    matmul_dispatch(d, a, b)
                    d_min = min(d_min, Float64(perf_counter_ns() - t_d))
        var best_gen = min_0
        d_ep.append(flops / d_min)
        g_ep_0.append(flops / min_0)
        rel_ep_0.append(best_gen / max(Float64(1e-9), min_0))
    var sp_0 = _roofline_and_ach(1024, 24, 512, 4, f32_peak, 0.93735, l3_bw, dram_bw, l3_sz)
    _summarize_tournament('g5_win', g_ep_0, d_ep, rel_ep_0, sp_0[0], sp_0[1], 631.1289894370268)

def _run_tournament_6(
    mut ws: Workspace, epochs: Int, runs: Int,
    l3_bw: Float64, dram_bw: Float64, l3_sz: Int,
    f64_peak: Float64, f32_peak: Float64, amx_peak: Float64,
) raises:
    var a = Matrix[DType.bfloat16](512, 512)
    var b = Matrix[DType.bfloat16](512, 512)
    var c = Matrix[DType.bfloat16](512, 512)
    var d = Matrix[DType.bfloat16](512, 512)
    _fill(a, 17)
    _fill(b, 13)
    matmul_dispatch(d, a, b)
    k_6_0(c, a, b, ws)
    _verify_match('g6_win', c, d, 0.025, True)
    var flops = 2.0 * Float64(512) * Float64(512) * Float64(512)
    var d_ep = List[Float64]()
    var g_ep_0 = List[Float64]()
    var rel_ep_0 = List[Float64]()
    for e in range(epochs):
        var d_min = Float64(1e30)
        var min_0 = Float64(1e30)
        for r in range(runs):
            for step in range(2):
                var slot = (step + e + r) % 2
                if slot == 0:
                    var t_s = perf_counter_ns()
                    k_6_0(c, a, b, ws)
                    min_0 = min(min_0, Float64(perf_counter_ns() - t_s))
                else:
                    var t_d = perf_counter_ns()
                    matmul_dispatch(d, a, b)
                    d_min = min(d_min, Float64(perf_counter_ns() - t_d))
        var best_gen = min_0
        d_ep.append(flops / d_min)
        g_ep_0.append(flops / min_0)
        rel_ep_0.append(best_gen / max(Float64(1e-9), min_0))
    var sp_0 = _roofline_and_ach(512, 512, 512, 2, amx_peak, 0.9186813836950218, l3_bw, dram_bw, l3_sz)
    _summarize_tournament('g6_win', g_ep_0, d_ep, rel_ep_0, sp_0[0], sp_0[1], 5135.86340730446)

def main() raises:
    var args = argv()
    var epochs = 10
    var runs = 12
    var i = 1
    while i < len(args):
        var arg = String(args[i])
        if arg == '--epochs' and i + 1 < len(args):
            epochs = Int(String(args[i + 1]))
            i += 1
        elif arg == '--runs' and i + 1 < len(args):
            runs = Int(String(args[i + 1]))
            i += 1
        i += 1
    _warm_pool()
    var l3_sz = l3_cache_size()
    var l3_bw = l3_read_bw_gbs()
    var dram_bw = dram_read_bw_gbs()
    var f64_peak = fma_peak_gflops[DType.float64]()
    var f32_peak = fma_peak_gflops[DType.float32]()
    var amx_peak = amx_bf16_peak_gflops()
    print('SOL_CEILINGS f64=' + String(f64_peak) + ' f32=' + String(f32_peak) + ' amx=' + String(amx_peak) + ' l3_gbs=' + String(l3_bw) + ' dram_gbs=' + String(dram_bw) + ' l3_sz=' + String(l3_sz))
    var ws = Workspace()
    _run_tournament_0(ws, epochs, runs, l3_bw, dram_bw, l3_sz, f64_peak, f32_peak, amx_peak)
    _run_tournament_1(ws, epochs, runs, l3_bw, dram_bw, l3_sz, f64_peak, f32_peak, amx_peak)
    _run_tournament_2(ws, epochs, runs, l3_bw, dram_bw, l3_sz, f64_peak, f32_peak, amx_peak)
    _run_tournament_3(ws, epochs, runs, l3_bw, dram_bw, l3_sz, f64_peak, f32_peak, amx_peak)
    _run_tournament_4(ws, epochs, runs, l3_bw, dram_bw, l3_sz, f64_peak, f32_peak, amx_peak)
    _run_tournament_5(ws, epochs, runs, l3_bw, dram_bw, l3_sz, f64_peak, f32_peak, amx_peak)
    _run_tournament_6(ws, epochs, runs, l3_bw, dram_bw, l3_sz, f64_peak, f32_peak, amx_peak)

