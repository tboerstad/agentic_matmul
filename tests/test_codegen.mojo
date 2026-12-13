"""Generated numerical correctness suite across all schedule families."""

from matmul import Matrix, matmul_dispatch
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
    pack_a_panel,
    pack_b_panel_all,
    pack_b_slab,
    rowdot_tile,
    tile_edge,
    tile_mul,
    tile_mul_ahead,
    tile_mul_ahead_full,
    tile_mul_full,
    tile_mul_pf,
    tile_mul_pf_full,
    tile_rows,
)
from std.algorithm.functional import parallelize
from std.collections import List
from std.ffi import external_call
from std.math import abs, sqrt
from std.memory import stack_allocation
from std.sys import CompilationTarget, argv, num_physical_cores, simd_width_of, size_of
from std.sys.intrinsics import llvm_intrinsic
from std.time import perf_counter_ns


def _fill[dtype: DType](mut mat: Matrix[dtype], seed: Int):
    for i in range(mat.rows):
        for j in range(mat.cols):
            var v = Float64(((i * 17 + j * 13 + seed) % 29) - 14) * 0.0625
            mat[i, j] = Scalar[dtype](v)


def _ref_gemm[dtype: DType](a: Matrix[dtype], b: Matrix[dtype]) -> Matrix[dtype]:
    var m = a.rows
    var n = b.cols
    var k = a.cols
    var r = Matrix[dtype](m, n)
    for i in range(m):
        for j in range(n):
            var s = Float64(0.0)
            for p in range(k):
                s += Float64(a[i, p]) * Float64(b[p, j])
            r[i, j] = Scalar[dtype](s)
    return r^


def _check_close[dtype: DType](name: String, got: Matrix[dtype], ref_m: Matrix[dtype], tol: Float64, use_rel: Bool) raises:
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
        raise Error("FAIL " + name + " worst=" + String(worst) + " tol=" + String(tol))
    print("PASS", name, "err=" + String(worst))

def k_0(mut c: Matrix[DType.float64], a: Matrix[DType.float64], b: Matrix[DType.float64], mut ws: Workspace):
    var m = a.rows
    var n = b.cols
    var k = a.cols
    if m == 0 or n == 0:
        return
    var c_ptr = c.data.unsafe_ptr()
    var a_ptr = a.data.unsafe_ptr()
    var b_ptr = b.data.unsafe_ptr()
    if k == 0:
        for i in range(m * n):
            c_ptr[i] = Scalar[DType.float64](0)
        return
    comptime SDT = DType.float64
    comptime CDT = DType.float64
    comptime R = 1
    comptime NC = 1
    comptime KU = 1
    var groups = (m + R - 1) // R
    var nw = min(2, groups)
    def worker(wid: Int) {mut c_ptr, read a_ptr, read b_ptr, read m, read n, read k, read groups, read nw}:
        var g0 = (wid * groups) // nw
        var g1 = ((wid + 1) * groups) // nw
        for g in range(g0, g1):
            var i0 = g * R
            var rows = min(R, m - i0)
            rowdot_tile[CDT, SDT, SDT, SDT, R, NC, KU](
                c_ptr + i0 * n, n, a_ptr + i0 * k, k, b_ptr, k, k, rows
            )
    if nw <= 1:
        worker(0)
    else:
        fork_join(worker, nw)

def k_1(mut c: Matrix[DType.float32], a: Matrix[DType.float32], b: Matrix[DType.float32], mut ws: Workspace):
    var m = a.rows
    var n = b.cols
    var k = a.cols
    if m == 0 or n == 0:
        return
    var c_ptr = c.data.unsafe_ptr()
    var a_ptr = a.data.unsafe_ptr()
    var b_ptr = b.data.unsafe_ptr()
    if k == 0:
        for i in range(m * n):
            c_ptr[i] = Scalar[DType.float32](0)
        return
    comptime SDT = DType.float32
    comptime CDT = DType.float32
    comptime R = 1
    comptime NC = 3
    comptime KU = 1
    var groups = (m + R - 1) // R
    var nw = min(2, groups)
    var bt_elems = NC * k
    var scratch = ws.reserve(bt_elems * size_of[Scalar[SDT]]() + 128)
    var bt = scratch.bitcast[Scalar[SDT]]()
    var phase = (scratch + ((bt_elems * size_of[Scalar[SDT]]() + 63) // 64 * 64)).bitcast[Int]()
    phase[0] = 0
    var ph0_w = min(nw, max(1, k // 256))
    def run_phase(wid: Int) {mut c_ptr, mut bt, read a_ptr, read b_ptr, read phase, read m, read n, read k, read groups, read nw, read ph0_w}:
        if phase[0] == 0:
            var p0 = (wid * k) // ph0_w
            var p1 = ((wid + 1) * k) // ph0_w
            for p in range(p0, p1):
                var row = b_ptr + p * n
                for j in range(min(n, NC)):
                    bt[j * k + p] = row[j]
            return
        var g0 = (wid * groups) // nw
        var g1 = ((wid + 1) * groups) // nw
        for g in range(g0, g1):
            var i0 = g * R
            var rows = min(R, m - i0)
            rowdot_tile[CDT, SDT, SDT, SDT, R, NC, KU](
                c_ptr + i0 * n, n, a_ptr + i0 * k, k, bt, k, k, rows
            )
    if ph0_w <= 1:
        run_phase(0)
    else:
        fork_join(run_phase, ph0_w)
    phase[0] = 1
    if nw <= 1:
        run_phase(0)
    else:
        fork_join(run_phase, nw)

def k_2(mut c: Matrix[DType.float64], a: Matrix[DType.float64], b: Matrix[DType.float64], mut ws: Workspace):
    var m = a.rows
    var n = b.cols
    var k = a.cols
    if m == 0 or n == 0:
        return
    var c_ptr = c.data.unsafe_ptr()
    var a_ptr = a.data.unsafe_ptr()
    var b_ptr = b.data.unsafe_ptr()
    if k == 0:
        for i in range(m * n):
            c_ptr[i] = Scalar[DType.float64](0)
        return
    comptime SDT = DType.float64
    comptime CDT = DType.float64
    comptime CT = DType.float64
    comptime W = simd_width_of[CDT]()
    comptime NR = 3 * W + 0 * (W // 2)
    comptime MR = 4
    comptime NV = 3
    comptime NH = 0
    comptime KU = 2
    comptime PFL = 0
    comptime KC = 64
    comptime ES_CDT = size_of[Scalar[CDT]]()
    comptime ES_CT = size_of[Scalar[CT]]()
    var nc = max(NR, ((24 + NR - 1) // NR) * NR)
    var n_mp = (m + MR - 1) // MR
    var jt = (n + nc - 1) // nc
    var nw = min(2, jt)
    var pan_per_chunk = (min(nc, n) + NR - 1) // NR
    var kc_eff = min(KC, k)
    var ap_elems = 0
    ap_elems = ((ap_elems * ES_CDT + 63) // 64) * 64 // ES_CDT
    var slab_elems = ((kc_eff * pan_per_chunk * NR * ES_CDT + 63) // 64) * 64 // ES_CDT
    var b_total_bytes = (ap_elems + nw * slab_elems) * ES_CDT
    var c_stage_bytes = 0
    var total_bytes = b_total_bytes + 128
    var scratch = ws.reserve(total_bytes)
    var ap_base = scratch.bitcast[Scalar[CDT]]()
    var bp_base = ap_base + ap_elems
    var c_work = c_ptr
    var phase = (scratch + (b_total_bytes + c_stage_bytes)).bitcast[Int]()
    phase[0] = 0
    def run_phase(wid: Int) {mut c_work, mut ap_base, mut bp_base, read a_ptr, read b_ptr, read m, read n, read k, read nc, read jt, read nw, read n_mp, read slab_elems}:
        var bp = bp_base + wid * slab_elems
        var jt0 = wid * jt // nw
        var jt1 = (wid + 1) * jt // nw
        for t in range(jt0, jt1):
            var jc = t * nc
            var ncur = min(nc, n - jc)
            var npan = (ncur + NR - 1) // NR
            var pc = 0
            while pc < k:
                var kcur = min(KC, k - pc)
                pack_b_slab[SDT, CDT, NV, NH](b_ptr + (pc * n + jc), n, bp, kcur, ncur, kcur)
                var acc = pc > 0
                var ir = 0
                while ir < m:
                    for jp in range(npan):
                        var rows = min(MR, m - ir)
                        var cols = min(NR, ncur - jp * NR)
                        var dst = c_work + (ir * n + jc + jp * NR)
                        var bpan = bp + jp * kcur * NR
                        if rows == MR and cols == NR:
                            tile_mul_full[CDT, CT, SDT, CDT, MR, NV, NH, KU](dst, n, a_ptr + (ir * k + pc), k, 1, bpan, NR, kcur, NR, acc)
                        elif rows == MR:
                            tile_mul[CDT, CT, SDT, CDT, MR, NV, NH, KU](dst, n, a_ptr + (ir * k + pc), k, 1, bpan, NR, kcur, cols, acc)
                        else:
                            tile_rows[CDT, CT, SDT, CDT, MR, NV, NH, KU](rows, dst, n, a_ptr + (ir * k + pc), k, 1, bpan, NR, kcur, cols, acc)
                    ir += MR
                pc += KC
    if nw <= 1:
        run_phase(0)
    else:
        fork_join(run_phase, nw)

def k_3(mut c: Matrix[DType.float64], a: Matrix[DType.float64], b: Matrix[DType.float64], mut ws: Workspace):
    var m = a.rows
    var n = b.cols
    var k = a.cols
    if m == 0 or n == 0:
        return
    var c_ptr = c.data.unsafe_ptr()
    var a_ptr = a.data.unsafe_ptr()
    var b_ptr = b.data.unsafe_ptr()
    if k == 0:
        for i in range(m * n):
            c_ptr[i] = Scalar[DType.float64](0)
        return
    comptime SDT = DType.float64
    comptime CDT = DType.float64
    comptime CT = DType.float64
    comptime W = simd_width_of[CDT]()
    comptime NR = 3 * W + 0 * (W // 2)
    comptime MR = 4
    comptime NV = 3
    comptime NH = 0
    comptime KU = 2
    comptime PFL = 1
    comptime KC = 48
    comptime ES_CDT = size_of[Scalar[CDT]]()
    comptime ES_CT = size_of[Scalar[CT]]()
    var nc = max(NR, ((24 + NR - 1) // NR) * NR)
    var n_mp = (m + MR - 1) // MR
    var jt = (n + nc - 1) // nc
    var nw = min(2, jt)
    var pan_per_chunk = (min(nc, n) + NR - 1) // NR
    var kc_eff = min(KC, k)
    var ap_elems = 0
    ap_elems = nw * n_mp * MR * kc_eff
    ap_elems = ((ap_elems * ES_CDT + 63) // 64) * 64 // ES_CDT
    var slab_elems = ((kc_eff * pan_per_chunk * NR * ES_CDT + 63) // 64) * 64 // ES_CDT
    var b_total_bytes = (ap_elems + nw * slab_elems) * ES_CDT
    var c_stage_bytes = 0
    var total_bytes = b_total_bytes + 128
    var scratch = ws.reserve(total_bytes)
    var ap_base = scratch.bitcast[Scalar[CDT]]()
    var bp_base = ap_base + ap_elems
    var c_work = c_ptr
    var phase = (scratch + (b_total_bytes + c_stage_bytes)).bitcast[Int]()
    phase[0] = 0
    def run_phase(wid: Int) {mut c_work, mut ap_base, mut bp_base, read a_ptr, read b_ptr, read m, read n, read k, read nc, read jt, read nw, read n_mp, read slab_elems}:
        var bp = bp_base + wid * slab_elems
        var ap_w = ap_base + wid * (n_mp * MR * min(KC, k))
        var jt0 = wid * jt // nw
        var jt1 = (wid + 1) * jt // nw
        var pc = 0
        while pc < k:
            var kcur = min(KC, k - pc)
            for ip in range(n_mp):
                var rows = min(MR, m - ip * MR)
                pack_a_panel[SDT, CDT, MR](a_ptr + (ip * MR * k + pc), k, ap_w + ip * kcur * MR, rows, kcur)
            var acc = pc > 0
            for t in range(jt0, jt1):
                var jc = t * nc
                var ncur = min(nc, n - jc)
                var npan = (ncur + NR - 1) // NR
                pack_b_slab[SDT, CDT, NV, NH](b_ptr + (pc * n + jc), n, bp, kcur, ncur, kcur)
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
                    pf_src = b_ptr + (pc_n * n + jc_n)
                    var pf_kn = min(KC, k - pc_n)
                    var lead = Int(pf_src) % 64
                    var row_lines = (lead + min(nc, n - jc_n) * size_of[Scalar[SDT]]() + 63) // 64
                    pf_groups = (row_lines + PFL - 1) // PFL
                    var segs = (pf_kn + steps - 1) // steps
                    pf_need = min(full_calls, segs * pf_groups)
                var call = 0
                for jp in range(npan):
                    var ir = 0
                    while ir < m:
                        var rows = min(MR, m - ir)
                        var cols = min(NR, ncur - jp * NR)
                        var dst = c_work + (ir * n + jc + jp * NR)
                        var bpan = bp + jp * kcur * NR
                        if rows == MR:
                            var qq = call - (full_calls - pf_need)
                            call += 1
                            if qq >= 0:
                                var pf_ptr = pf_src + ((qq // pf_groups) * steps * n + (qq % pf_groups) * PFL * (64 // size_of[Scalar[CDT]]()))
                                if cols == NR:
                                    tile_mul_pf_full[CDT, CT, CDT, CDT, MR, NV, NH, KU, PFL](dst, n, ap_w + (ir // MR) * kcur * MR, 1, MR, bpan, NR, kcur, NR, acc, pf_ptr, n)
                                else:
                                    tile_mul_pf[CDT, CT, CDT, CDT, MR, NV, NH, KU, PFL](dst, n, ap_w + (ir // MR) * kcur * MR, 1, MR, bpan, NR, kcur, cols, acc, pf_ptr, n)
                            else:
                                if cols == NR:
                                    tile_mul_full[CDT, CT, CDT, CDT, MR, NV, NH, KU](dst, n, ap_w + (ir // MR) * kcur * MR, 1, MR, bpan, NR, kcur, NR, acc)
                                else:
                                    tile_mul[CDT, CT, CDT, CDT, MR, NV, NH, KU](dst, n, ap_w + (ir // MR) * kcur * MR, 1, MR, bpan, NR, kcur, cols, acc)
                        else:
                            tile_rows[CDT, CT, CDT, CDT, MR, NV, NH, KU](rows, dst, n, ap_w + (ir // MR) * kcur * MR, 1, MR, bpan, NR, kcur, cols, acc)
                        ir += MR
            pc += KC
    if nw <= 1:
        run_phase(0)
    else:
        fork_join(run_phase, nw)

def k_4(mut c: Matrix[DType.float64], a: Matrix[DType.float64], b: Matrix[DType.float64], mut ws: Workspace):
    var m = a.rows
    var n = b.cols
    var k = a.cols
    if m == 0 or n == 0:
        return
    var c_ptr = c.data.unsafe_ptr()
    var a_ptr = a.data.unsafe_ptr()
    var b_ptr = b.data.unsafe_ptr()
    if k == 0:
        for i in range(m * n):
            c_ptr[i] = Scalar[DType.float64](0)
        return
    comptime SDT = DType.float64
    comptime CDT = DType.float64
    comptime CT = DType.float64
    comptime W = simd_width_of[CDT]()
    comptime NR = 3 * W + 0 * (W // 2)
    comptime MR = 4
    comptime NV = 3
    comptime NH = 0
    comptime KU = 2
    comptime PFL = 0
    comptime KC = 48
    comptime ES_CDT = size_of[Scalar[CDT]]()
    comptime ES_CT = size_of[Scalar[CT]]()
    var nc = max(NR, ((24 + NR - 1) // NR) * NR)
    var n_mp = (m + MR - 1) // MR
    var jt = (n + nc - 1) // nc
    var nw = min(2, jt)
    var pan_per_chunk = (min(nc, n) + NR - 1) // NR
    var kc_eff = min(KC, k)
    var ap_elems = 0
    ap_elems = n_mp * MR * k
    ap_elems = ((ap_elems * ES_CDT + 63) // 64) * 64 // ES_CDT
    var slab_elems = ((kc_eff * pan_per_chunk * NR * ES_CDT + 63) // 64) * 64 // ES_CDT
    var b_total_bytes = (ap_elems + nw * slab_elems) * ES_CDT
    var c_stage_bytes = 0
    var total_bytes = b_total_bytes + 128
    var scratch = ws.reserve(total_bytes)
    var ap_base = scratch.bitcast[Scalar[CDT]]()
    var bp_base = ap_base + ap_elems
    var c_work = c_ptr
    var phase = (scratch + (b_total_bytes + c_stage_bytes)).bitcast[Int]()
    phase[0] = 0
    def run_phase(wid: Int) {mut c_work, mut ap_base, mut bp_base, read a_ptr, read b_ptr, read phase, read m, read n, read k, read nc, read jt, read nw, read n_mp, read slab_elems}:
        if phase[0] == 0:
            var ip0 = wid * n_mp // nw
            var ip1 = (wid + 1) * n_mp // nw
            var pc = 0
            while pc < k:
                var kcur = min(KC, k - pc)
                for ip in range(ip0, ip1):
                    var rows = min(MR, m - ip * MR)
                    var dst = ap_base + (pc * n_mp * MR + ip * kcur * MR)
                    pack_a_panel[SDT, CDT, MR](a_ptr + (ip * MR * k + pc), k, dst, rows, kcur)
                pc += KC
            return
        var bp = bp_base + wid * slab_elems
        var jt0 = wid * jt // nw
        var jt1 = (wid + 1) * jt // nw
        for t in range(jt0, jt1):
            var jc = t * nc
            var ncur = min(nc, n - jc)
            var npan = (ncur + NR - 1) // NR
            var pc = 0
            while pc < k:
                var kcur = min(KC, k - pc)
                pack_b_slab[SDT, CDT, NV, NH](b_ptr + (pc * n + jc), n, bp, kcur, ncur, kcur)
                var acc = pc > 0
                var ir = 0
                while ir < m:
                    for jp in range(npan):
                        var rows = min(MR, m - ir)
                        var cols = min(NR, ncur - jp * NR)
                        var dst = c_work + (ir * n + jc + jp * NR)
                        var bpan = bp + jp * kcur * NR
                        if rows == MR and cols == NR:
                            tile_mul_full[CDT, CT, CDT, CDT, MR, NV, NH, KU](dst, n, ap_base + (pc * n_mp * MR + (ir // MR) * kcur * MR), 1, MR, bpan, NR, kcur, NR, acc)
                        elif rows == MR:
                            tile_mul[CDT, CT, CDT, CDT, MR, NV, NH, KU](dst, n, ap_base + (pc * n_mp * MR + (ir // MR) * kcur * MR), 1, MR, bpan, NR, kcur, cols, acc)
                        else:
                            tile_rows[CDT, CT, CDT, CDT, MR, NV, NH, KU](rows, dst, n, ap_base + (pc * n_mp * MR + (ir // MR) * kcur * MR), 1, MR, bpan, NR, kcur, cols, acc)
                    ir += MR
                pc += KC
    if nw <= 1:
        run_phase(0)
    else:
        fork_join(run_phase, nw)
    phase[0] = 1
    if nw <= 1:
        run_phase(0)
    else:
        fork_join(run_phase, nw)

def k_5(mut c: Matrix[DType.bfloat16], a: Matrix[DType.bfloat16], b: Matrix[DType.bfloat16], mut ws: Workspace):
    var m = a.rows
    var n = b.cols
    var k = a.cols
    if m == 0 or n == 0:
        return
    var c_ptr = c.data.unsafe_ptr()
    var a_ptr = a.data.unsafe_ptr()
    var b_ptr = b.data.unsafe_ptr()
    if k == 0:
        for i in range(m * n):
            c_ptr[i] = Scalar[DType.bfloat16](0)
        return
    comptime SDT = DType.bfloat16
    comptime CDT = DType.float32
    comptime CT = DType.float32
    comptime W = simd_width_of[CDT]()
    comptime NR = 3 * W + 0 * (W // 2)
    comptime MR = 4
    comptime NV = 3
    comptime NH = 0
    comptime KU = 2
    comptime PFL = 0
    comptime KC = 48
    comptime ES_CDT = size_of[Scalar[CDT]]()
    comptime ES_CT = size_of[Scalar[CT]]()
    var nc = max(NR, ((24 + NR - 1) // NR) * NR)
    var n_mp = (m + MR - 1) // MR
    var jt = (n + nc - 1) // nc
    var nw = min(2, jt)
    var pan_per_chunk = (min(nc, n) + NR - 1) // NR
    var kc_eff = min(KC, k)
    var ap_elems = 0
    ap_elems = nw * n_mp * MR * kc_eff
    ap_elems = ((ap_elems * ES_CDT + 63) // 64) * 64 // ES_CDT
    var slab_elems = ((kc_eff * pan_per_chunk * NR * ES_CDT + 63) // 64) * 64 // ES_CDT
    var b_total_bytes = (ap_elems + nw * slab_elems) * ES_CDT
    var c_stage_bytes = ((m * n * ES_CT + 63) // 64) * 64
    var total_bytes = b_total_bytes + c_stage_bytes + 128
    var scratch = ws.reserve(total_bytes)
    var ap_base = scratch.bitcast[Scalar[CDT]]()
    var bp_base = ap_base + ap_elems
    var c_work = (scratch + b_total_bytes).bitcast[Scalar[CT]]()
    var phase = (scratch + (b_total_bytes + c_stage_bytes)).bitcast[Int]()
    phase[0] = 0
    def run_phase(wid: Int) {mut c_ptr, mut c_work, mut ap_base, mut bp_base, read a_ptr, read b_ptr, read phase, read m, read n, read k, read nc, read jt, read nw, read n_mp, read slab_elems}:
        if phase[0] == 1:
            var tot = m * n
            var lo = (wid * tot) // nw
            var hi = ((wid + 1) * tot) // nw
            for idx in range(lo, hi):
                c_ptr[idx] = c_work[idx].cast[SDT]()
            return
        var bp = bp_base + wid * slab_elems
        var ap_w = ap_base + wid * (n_mp * MR * min(KC, k))
        var jt0 = wid * jt // nw
        var jt1 = (wid + 1) * jt // nw
        var pc = 0
        while pc < k:
            var kcur = min(KC, k - pc)
            for ip in range(n_mp):
                var rows = min(MR, m - ip * MR)
                pack_a_panel[SDT, CDT, MR](a_ptr + (ip * MR * k + pc), k, ap_w + ip * kcur * MR, rows, kcur)
            var acc = pc > 0
            for t in range(jt0, jt1):
                var jc = t * nc
                var ncur = min(nc, n - jc)
                var npan = (ncur + NR - 1) // NR
                pack_b_slab[SDT, CDT, NV, NH](b_ptr + (pc * n + jc), n, bp, kcur, ncur, kcur)
                var ir = 0
                while ir < m:
                    for jp in range(npan):
                        var rows = min(MR, m - ir)
                        var cols = min(NR, ncur - jp * NR)
                        var dst = c_work + (ir * n + jc + jp * NR)
                        var bpan = bp + jp * kcur * NR
                        if rows == MR and cols == NR:
                            tile_mul_full[CDT, CT, CDT, CDT, MR, NV, NH, KU](dst, n, ap_w + (ir // MR) * kcur * MR, 1, MR, bpan, NR, kcur, NR, acc)
                        elif rows == MR:
                            tile_mul[CDT, CT, CDT, CDT, MR, NV, NH, KU](dst, n, ap_w + (ir // MR) * kcur * MR, 1, MR, bpan, NR, kcur, cols, acc)
                        else:
                            tile_rows[CDT, CT, CDT, CDT, MR, NV, NH, KU](rows, dst, n, ap_w + (ir // MR) * kcur * MR, 1, MR, bpan, NR, kcur, cols, acc)
                    ir += MR
            pc += KC
    if nw <= 1:
        run_phase(0)
    else:
        fork_join(run_phase, nw)
    phase[0] = 1
    if nw <= 1:
        run_phase(0)
    else:
        fork_join(run_phase, nw)

def k_6(mut c: Matrix[DType.float16], a: Matrix[DType.float16], b: Matrix[DType.float16], mut ws: Workspace):
    var m = a.rows
    var n = b.cols
    var k = a.cols
    if m == 0 or n == 0:
        return
    var c_ptr = c.data.unsafe_ptr()
    var a_ptr = a.data.unsafe_ptr()
    var b_ptr = b.data.unsafe_ptr()
    if k == 0:
        for i in range(m * n):
            c_ptr[i] = Scalar[DType.float16](0)
        return
    comptime SDT = DType.float16
    comptime CDT = DType.float32
    comptime CT = DType.float32
    comptime W = simd_width_of[CDT]()
    comptime NR = 3 * W + 0 * (W // 2)
    comptime MR = 4
    comptime NV = 3
    comptime NH = 0
    comptime KU = 2
    comptime PFL = 0
    comptime KC = 48
    comptime ES_CDT = size_of[Scalar[CDT]]()
    comptime ES_CT = size_of[Scalar[CT]]()
    var nc = max(NR, ((24 + NR - 1) // NR) * NR)
    var n_mp = (m + MR - 1) // MR
    var jt = (n + nc - 1) // nc
    var nw = min(2, jt)
    var pan_per_chunk = (min(nc, n) + NR - 1) // NR
    var kc_eff = min(KC, k)
    var ap_elems = 0
    ap_elems = n_mp * MR * k
    ap_elems = ((ap_elems * ES_CDT + 63) // 64) * 64 // ES_CDT
    var slab_elems = ((kc_eff * pan_per_chunk * NR * ES_CDT + 63) // 64) * 64 // ES_CDT
    var b_total_bytes = (ap_elems + nw * slab_elems) * ES_CDT
    var c_stage_bytes = ((m * n * ES_CT + 63) // 64) * 64
    var total_bytes = b_total_bytes + c_stage_bytes + 128
    var scratch = ws.reserve(total_bytes)
    var ap_base = scratch.bitcast[Scalar[CDT]]()
    var bp_base = ap_base + ap_elems
    var c_work = (scratch + b_total_bytes).bitcast[Scalar[CT]]()
    var phase = (scratch + (b_total_bytes + c_stage_bytes)).bitcast[Int]()
    phase[0] = 0
    def run_phase(wid: Int) {mut c_ptr, mut c_work, mut ap_base, mut bp_base, read a_ptr, read b_ptr, read phase, read m, read n, read k, read nc, read jt, read nw, read n_mp, read slab_elems}:
        if phase[0] == 0:
            var ip0 = wid * n_mp // nw
            var ip1 = (wid + 1) * n_mp // nw
            var pc = 0
            while pc < k:
                var kcur = min(KC, k - pc)
                for ip in range(ip0, ip1):
                    var rows = min(MR, m - ip * MR)
                    var dst = ap_base + (pc * n_mp * MR + ip * kcur * MR)
                    pack_a_panel[SDT, CDT, MR](a_ptr + (ip * MR * k + pc), k, dst, rows, kcur)
                pc += KC
            return
        if phase[0] == 2:
            var tot = m * n
            var lo = (wid * tot) // nw
            var hi = ((wid + 1) * tot) // nw
            for idx in range(lo, hi):
                c_ptr[idx] = c_work[idx].cast[SDT]()
            return
        var bp = bp_base + wid * slab_elems
        var jt0 = wid * jt // nw
        var jt1 = (wid + 1) * jt // nw
        for t in range(jt0, jt1):
            var jc = t * nc
            var ncur = min(nc, n - jc)
            var npan = (ncur + NR - 1) // NR
            var pc = 0
            while pc < k:
                var kcur = min(KC, k - pc)
                pack_b_slab[SDT, CDT, NV, NH](b_ptr + (pc * n + jc), n, bp, kcur, ncur, kcur)
                var acc = pc > 0
                var ir = 0
                while ir < m:
                    for jp in range(npan):
                        var rows = min(MR, m - ir)
                        var cols = min(NR, ncur - jp * NR)
                        var dst = c_work + (ir * n + jc + jp * NR)
                        var bpan = bp + jp * kcur * NR
                        if rows == MR and cols == NR:
                            tile_mul_full[CDT, CT, CDT, CDT, MR, NV, NH, KU](dst, n, ap_base + (pc * n_mp * MR + (ir // MR) * kcur * MR), 1, MR, bpan, NR, kcur, NR, acc)
                        elif rows == MR:
                            tile_mul[CDT, CT, CDT, CDT, MR, NV, NH, KU](dst, n, ap_base + (pc * n_mp * MR + (ir // MR) * kcur * MR), 1, MR, bpan, NR, kcur, cols, acc)
                        else:
                            tile_rows[CDT, CT, CDT, CDT, MR, NV, NH, KU](rows, dst, n, ap_base + (pc * n_mp * MR + (ir // MR) * kcur * MR), 1, MR, bpan, NR, kcur, cols, acc)
                    ir += MR
                pc += KC
    if nw <= 1:
        run_phase(0)
    else:
        fork_join(run_phase, nw)
    phase[0] = 1
    if nw <= 1:
        run_phase(0)
    else:
        fork_join(run_phase, nw)
    phase[0] = 2
    if nw <= 1:
        run_phase(0)
    else:
        fork_join(run_phase, nw)

def k_7(mut c: Matrix[DType.float64], a: Matrix[DType.float64], b: Matrix[DType.float64], mut ws: Workspace):
    var m = a.rows
    var n = b.cols
    var k = a.cols
    if m == 0 or n == 0:
        return
    var c_ptr = c.data.unsafe_ptr()
    var a_ptr = a.data.unsafe_ptr()
    var b_ptr = b.data.unsafe_ptr()
    if k == 0:
        for i in range(m * n):
            c_ptr[i] = Scalar[DType.float64](0)
        return
    comptime SDT = DType.float64
    comptime CDT = DType.float64
    comptime CT = DType.float64
    comptime W = simd_width_of[CDT]()
    comptime NR = 3 * W + 0 * (W // 2)
    comptime MR = 4
    comptime NV = 3
    comptime NH = 0
    comptime KU = 2
    comptime BPF = 0
    comptime KC = 48
    comptime NC = 24
    comptime ES_CDT = size_of[Scalar[CDT]]()
    comptime ES_CT = size_of[Scalar[CT]]()
    var vecs = (n + W - 1) // W
    var nw = min(2, vecs)
    var n_mp = (m + MR - 1) // MR
    var kc_eff = min(KC, k)
    var ap_per = (((n_mp * MR * kc_eff * ES_CDT + 63) // 64) * 64 // ES_CDT) if True else 0
    var ap_bytes = nw * ap_per * ES_CDT
    var c_stage_bytes = (((m * n * ES_CT + 63) // 64) * 64) if False else 0
    var scratch = ws.reserve(max(64, ap_bytes + c_stage_bytes + 128))
    var ap_buf = scratch.bitcast[Scalar[CDT]]()
    var c_work = c_ptr
    var phase = (scratch + ap_bytes + c_stage_bytes).bitcast[Int]()
    phase[0] = 0
    def run_phase(wid: Int) {mut c_work, mut ap_buf, read a_ptr, read b_ptr, read m, read n, read k, read vecs, read nw, read n_mp, read kc_eff, read ap_per}:
        var j0 = ((wid * vecs) // nw) * W
        var j1 = min(n, (((wid + 1) * vecs) // nw) * W)
        if j0 >= j1:
            return
        var ap_w = ap_buf + wid * ap_per
        var pc = 0
        var first = True
        while pc < k:
            var kcur = min(kc_eff, k - pc)
            var acc = not first
            for ip in range(n_mp):
                var rows = min(MR, m - ip * MR)
                pack_a_panel[SDT, CDT, MR](a_ptr + (ip * MR * k + pc), k, ap_w + ip * kcur * MR, rows, kcur)
            var jc = j0
            while jc < j1:
                var jend = min(j1, jc + NC)
                var ir = 0
                while ir < m:
                    var rows = min(MR, m - ir)
                    var jr = jc
                    while jr < jend:
                        var cols = min(NR, jend - jr)
                        var dst = c_work + (ir * n + jr)
                        var bp = b_ptr + (pc * n + jr)
                        if rows == MR and cols == NR:
                            tile_mul_ahead_full[CDT, CT, DType.float64, SDT, MR, NV, NH, KU, BPF](dst, n, ap_w + (ir // MR) * kcur * MR, 1, MR, bp, n, kcur, NR, acc)
                        else:
                            tile_edge[CDT, CT, DType.float64, SDT, MR, NV, NH, KU](rows, cols, dst, n, ap_w + (ir // MR) * kcur * MR, 1, MR, bp, n, kcur, acc)
                        jr += NR
                    ir += MR
                jc += NC
            pc += kc_eff
            first = False
    if nw <= 1:
        run_phase(0)
    else:
        fork_join(run_phase, nw)

def k_8(mut c: Matrix[DType.float64], a: Matrix[DType.float64], b: Matrix[DType.float64], mut ws: Workspace):
    var m = a.rows
    var n = b.cols
    var k = a.cols
    if m == 0 or n == 0:
        return
    var c_ptr = c.data.unsafe_ptr()
    var a_ptr = a.data.unsafe_ptr()
    var b_ptr = b.data.unsafe_ptr()
    if k == 0:
        for i in range(m * n):
            c_ptr[i] = Scalar[DType.float64](0)
        return
    comptime SDT = DType.float64
    comptime CDT = DType.float64
    comptime W = simd_width_of[CDT]()
    comptime NR = 3 * W + 0 * (W // 2)
    comptime MR = 4
    comptime NV = 3
    comptime NH = 0
    comptime KU = 2
    comptime KC = 64
    comptime ES_CDT = size_of[Scalar[CDT]]()
    var nc = max(NR, ((24 + NR - 1) // NR) * NR)
    var step = max(1, 64 // size_of[Scalar[SDT]]())
    var ks = max(step, (((k + step - 1) // step + 2 - 1) // 2) * step)
    var nact = max(1, (k + ks - 1) // ks)
    var n_mp = (m + MR - 1) // MR
    var mn = m * n
    var pan_per_chunk = (min(nc, n) + NR - 1) // NR
    var kc_eff = min(KC, ks)
    var ap_per = (n_mp * MR * kc_eff) if True else 0
    var bp_per = pan_per_chunk * kc_eff * NR
    var per_w = ((ap_per + bp_per) * ES_CDT + 63) // 64 * 64 // ES_CDT
    var n_planes = nact if False else (nact - 1)
    var planes_elems = ((max(1, n_planes) * mn * ES_CDT + 63) // 64) * 64 // ES_CDT
    var total_elems = nact * per_w + planes_elems
    var scratch = ws.reserve(total_elems * ES_CDT + 128).bitcast[Scalar[CDT]]()
    var parts = scratch + nact * per_w
    var phase = (parts + planes_elems).bitcast[Int]()
    phase[0] = 0
    def job(wid: Int) {mut c_ptr, mut scratch, mut parts, read a_ptr, read b_ptr, read phase, read m, read n, read k, read ks, read kc_eff, read nc, read nact, read n_mp, read mn, read per_w, read ap_per}:
        if phase[0] == 0:
            var k0 = min(k, wid * ks)
            var k1 = min(k, k0 + ks)
            if k0 >= k1:
                return
            var ap_w = scratch + wid * per_w
            var bp_w = ap_w + ap_per
            var dst_base_w = (parts + wid * mn) if (False or wid > 0) else parts
            var write_direct_c = (not False) and (wid == 0)
            var jc = 0
            while jc < n:
                var ncur = min(nc, n - jc)
                var npan = (ncur + NR - 1) // NR
                var pc = k0
                var first = True
                while pc < k1:
                    var kcur = min(kc_eff, k1 - pc)
                    pack_b_slab[SDT, CDT, NV, NH](b_ptr + (pc * n + jc), n, bp_w, kcur, ncur, kcur)
                    for ip in range(n_mp):
                        var rows = min(MR, m - ip * MR)
                        pack_a_panel[SDT, CDT, MR](a_ptr + (ip * MR * k + pc), k, ap_w + ip * kcur * MR, rows, kcur)
                    var acc = not first
                    var ir = 0
                    while ir < m:
                        var rows = min(MR, m - ir)
                        for jp in range(npan):
                            var cols = min(NR, ncur - jp * NR)
                            var bpan = bp_w + jp * kcur * NR
                            if write_direct_c:
                                var dst_c = c_ptr + (ir * n + jc + jp * NR)
                                if rows == MR:
                                    tile_mul[CDT, SDT, CDT, CDT, MR, NV, NH, KU](dst_c, n, ap_w + (ir // MR) * kcur * MR, 1, MR, bpan, NR, kcur, cols, acc)
                                else:
                                    tile_rows[CDT, SDT, CDT, CDT, MR, NV, NH, KU](rows, dst_c, n, ap_w + (ir // MR) * kcur * MR, 1, MR, bpan, NR, kcur, cols, acc)
                            else:
                                var plane_off = (wid if False else (wid - 1)) * mn
                                var dst_p = parts + (plane_off + ir * n + jc + jp * NR)
                                if rows == MR:
                                    tile_mul[CDT, CDT, CDT, CDT, MR, NV, NH, KU](dst_p, n, ap_w + (ir // MR) * kcur * MR, 1, MR, bpan, NR, kcur, cols, acc)
                                else:
                                    tile_rows[CDT, CDT, CDT, CDT, MR, NV, NH, KU](rows, dst_p, n, ap_w + (ir // MR) * kcur * MR, 1, MR, bpan, NR, kcur, cols, acc)
                        ir += MR
                    pc += kc_eff
                    first = False
                jc += nc
            return
        var lo = (wid * mn) // nact
        var hi = ((wid + 1) * mn) // nact
        for idx in range(lo, hi):
            var s = c_ptr[idx].cast[CDT]()
            for p in range(1, nact):
                s += parts[(p - 1) * mn + idx]
            c_ptr[idx] = s.cast[SDT]()
    if nact == 1:
        job(0)
    else:
        if nact <= 1:
                job(0)
        else:
                parallelize(job, nact, nact)
        phase[0] = 1
        if nact <= 1:
                job(0)
        else:
                parallelize(job, nact, nact)

def k_9(mut c: Matrix[DType.bfloat16], a: Matrix[DType.bfloat16], b: Matrix[DType.bfloat16], mut ws: Workspace):
    var m = a.rows
    var n = b.cols
    var k = a.cols
    if m == 0 or n == 0:
        return
    var c_ptr = c.data.unsafe_ptr()
    var a_ptr = a.data.unsafe_ptr()
    var b_ptr = b.data.unsafe_ptr()
    if k == 0:
        for i in range(m * n):
            c_ptr[i] = Scalar[DType.bfloat16](0)
        return
    comptime SDT = DType.bfloat16
    comptime CDT = DType.float32
    comptime W = simd_width_of[CDT]()
    comptime NR = 3 * W + 0 * (W // 2)
    comptime MR = 4
    comptime NV = 3
    comptime NH = 0
    comptime KU = 2
    comptime KC = 64
    comptime ES_CDT = size_of[Scalar[CDT]]()
    var nc = max(NR, ((24 + NR - 1) // NR) * NR)
    var step = max(1, 64 // size_of[Scalar[SDT]]())
    var ks = max(step, (((k + step - 1) // step + 2 - 1) // 2) * step)
    var nact = max(1, (k + ks - 1) // ks)
    var n_mp = (m + MR - 1) // MR
    var mn = m * n
    var pan_per_chunk = (min(nc, n) + NR - 1) // NR
    var kc_eff = min(KC, ks)
    var ap_per = (n_mp * MR * kc_eff) if True else 0
    var bp_per = pan_per_chunk * kc_eff * NR
    var per_w = ((ap_per + bp_per) * ES_CDT + 63) // 64 * 64 // ES_CDT
    var n_planes = nact if True else (nact - 1)
    var planes_elems = ((max(1, n_planes) * mn * ES_CDT + 63) // 64) * 64 // ES_CDT
    var total_elems = nact * per_w + planes_elems
    var scratch = ws.reserve(total_elems * ES_CDT + 128).bitcast[Scalar[CDT]]()
    var parts = scratch + nact * per_w
    var phase = (parts + planes_elems).bitcast[Int]()
    phase[0] = 0
    def job(wid: Int) {mut c_ptr, mut scratch, mut parts, read a_ptr, read b_ptr, read phase, read m, read n, read k, read ks, read kc_eff, read nc, read nact, read n_mp, read mn, read per_w, read ap_per}:
        if phase[0] == 0:
            var k0 = min(k, wid * ks)
            var k1 = min(k, k0 + ks)
            if k0 >= k1:
                return
            var ap_w = scratch + wid * per_w
            var bp_w = ap_w + ap_per
            var dst_base_w = (parts + wid * mn) if (True or wid > 0) else parts
            var write_direct_c = (not True) and (wid == 0)
            var jc = 0
            while jc < n:
                var ncur = min(nc, n - jc)
                var npan = (ncur + NR - 1) // NR
                var pc = k0
                var first = True
                while pc < k1:
                    var kcur = min(kc_eff, k1 - pc)
                    pack_b_slab[SDT, CDT, NV, NH](b_ptr + (pc * n + jc), n, bp_w, kcur, ncur, kcur)
                    for ip in range(n_mp):
                        var rows = min(MR, m - ip * MR)
                        pack_a_panel[SDT, CDT, MR](a_ptr + (ip * MR * k + pc), k, ap_w + ip * kcur * MR, rows, kcur)
                    var acc = not first
                    var ir = 0
                    while ir < m:
                        var rows = min(MR, m - ir)
                        for jp in range(npan):
                            var cols = min(NR, ncur - jp * NR)
                            var bpan = bp_w + jp * kcur * NR
                            if write_direct_c:
                                var dst_c = c_ptr + (ir * n + jc + jp * NR)
                                if rows == MR:
                                    tile_mul[CDT, SDT, CDT, CDT, MR, NV, NH, KU](dst_c, n, ap_w + (ir // MR) * kcur * MR, 1, MR, bpan, NR, kcur, cols, acc)
                                else:
                                    tile_rows[CDT, SDT, CDT, CDT, MR, NV, NH, KU](rows, dst_c, n, ap_w + (ir // MR) * kcur * MR, 1, MR, bpan, NR, kcur, cols, acc)
                            else:
                                var plane_off = (wid if True else (wid - 1)) * mn
                                var dst_p = parts + (plane_off + ir * n + jc + jp * NR)
                                if rows == MR:
                                    tile_mul[CDT, CDT, CDT, CDT, MR, NV, NH, KU](dst_p, n, ap_w + (ir // MR) * kcur * MR, 1, MR, bpan, NR, kcur, cols, acc)
                                else:
                                    tile_rows[CDT, CDT, CDT, CDT, MR, NV, NH, KU](rows, dst_p, n, ap_w + (ir // MR) * kcur * MR, 1, MR, bpan, NR, kcur, cols, acc)
                        ir += MR
                    pc += kc_eff
                    first = False
                jc += nc
            return
        var lo = (wid * mn) // nact
        var hi = ((wid + 1) * mn) // nact
        for idx in range(lo, hi):
            var s = parts[idx]
            for w in range(1, nact):
                s += parts[w * mn + idx]
            c_ptr[idx] = s.cast[SDT]()
    if nact == 1:
        job(0)
        phase[0] = 1
        job(0)
    else:
        if nact <= 1:
                job(0)
        else:
                fork_join(job, nact)
        phase[0] = 1
        if nact <= 1:
                job(0)
        else:
                fork_join(job, nact)

def k_10(mut c: Matrix[DType.float64], a: Matrix[DType.float64], b: Matrix[DType.float64], mut ws: Workspace):
    var m = a.rows
    var n = b.cols
    var k = a.cols
    if m == 0 or n == 0:
        return
    var c_ptr = c.data.unsafe_ptr()
    var a_ptr = a.data.unsafe_ptr()
    var b_ptr = b.data.unsafe_ptr()
    if k == 0:
        for i in range(m * n):
            c_ptr[i] = Scalar[DType.float64](0)
        return
    comptime SDT = DType.float64
    comptime CDT = DType.float64
    comptime CT = DType.float64
    comptime W = simd_width_of[CDT]()
    comptime NR = 3 * W + 0 * (W // 2)
    comptime MR = 4
    comptime NV = 3
    comptime NH = 0
    comptime KU = 2
    comptime KC = 48
    comptime MB = 4
    comptime ES_CDT = size_of[Scalar[CDT]]()
    comptime ES_CT = size_of[Scalar[CT]]()
    var num_mp = (m + MR - 1) // MR
    var num_np = (n + NR - 1) // NR
    var total = num_mp * num_np
    var nw = min(2, total)
    var grp = 1
    var kc_eff = min(KC, k)
    var b_per_w = ((grp * kc_eff * NR * ES_CDT + 63) // 64) * 64 // ES_CDT
    var a_per_w = (((MR * kc_eff * ES_CDT + 63) // 64) * 64 // ES_CDT)
    var per_w = b_per_w + a_per_w
    var work_bytes = nw * per_w * ES_CDT
    var scratch = ws.reserve(work_bytes + 64)
    var work_buf = scratch.bitcast[Scalar[CDT]]()
    var c_work = c_ptr
    def run_phase(wid: Int) {mut c_work, mut work_buf, read a_ptr, read b_ptr, read m, read n, read k, read num_mp, read total, read nw, read grp, read kc_eff, read per_w, read b_per_w}:
        var t0 = wid * total // nw
        var t1 = (wid + 1) * total // nw
        if t0 >= t1:
            return
        var cp_lo = t0 // num_mp
        var cp_hi = (t1 - 1) // num_mp + 1
        var bp = work_buf + wid * per_w
        var ap = bp + b_per_w
        var g0 = cp_lo
        while g0 < cp_hi:
            var g1 = min(cp_hi, g0 + grp)
            var g_cols = min((g1 - g0) * NR, n - g0 * NR)
            var pc = 0
            while pc < k:
                var kcur = min(kc_eff, k - pc)
                var acc = pc > 0
                pack_b_slab[SDT, CDT, NV, NH](b_ptr + (pc * n + g0 * NR), n, bp, kcur, g_cols, kcur)
                for cp in range(g0, g1):
                    var jc = cp * NR
                    var cols = min(NR, n - jc)
                    var bpan = bp + (cp - g0) * kcur * NR
                    for rp in range(num_mp):
                        var idx = cp * num_mp + rp
                        if idx < t0 or idx >= t1:
                            continue
                        var ir = rp * MR
                        var rows = min(MR, m - ir)
                        var dst = c_work + (ir * n + jc)
                        pack_a_panel[SDT, CDT, MR](a_ptr + (ir * k + pc), k, ap, rows, kcur)
                        if rows == MR and cols == NR:
                            tile_mul_full[CDT, CT, CDT, CDT, MR, NV, NH, KU](dst, n, ap, 1, MR, bpan, NR, kcur, NR, acc)
                        elif rows == MR:
                            tile_mul[CDT, CT, CDT, CDT, MR, NV, NH, KU](dst, n, ap, 1, MR, bpan, NR, kcur, cols, acc)
                        else:
                            tile_rows[CDT, CT, CDT, CDT, MR, NV, NH, KU](rows, dst, n, ap, 1, MR, bpan, NR, kcur, cols, acc)
                pc += kc_eff
            g0 = g1
    if nw <= 1:
        run_phase(0)
    else:
        fork_join(run_phase, nw)

def k_11(mut c: Matrix[DType.float32], a: Matrix[DType.float32], b: Matrix[DType.float32], mut ws: Workspace):
    var m = a.rows
    var n = b.cols
    var k = a.cols
    if m == 0 or n == 0:
        return
    var c_ptr = c.data.unsafe_ptr()
    var a_ptr = a.data.unsafe_ptr()
    var b_ptr = b.data.unsafe_ptr()
    if k == 0:
        for i in range(m * n):
            c_ptr[i] = Scalar[DType.float32](0)
        return
    comptime SDT = DType.float32
    comptime CDT = DType.float32
    comptime CT = DType.float32
    comptime W = simd_width_of[CDT]()
    comptime NR = 3 * W + 0 * (W // 2)
    comptime MR = 4
    comptime NV = 3
    comptime NH = 0
    comptime KU = 2
    comptime KC = 48
    comptime MB = 4
    comptime ES_CDT = size_of[Scalar[CDT]]()
    comptime ES_CT = size_of[Scalar[CT]]()
    var num_mp = (m + MR - 1) // MR
    var num_np = (n + NR - 1) // NR
    var total = num_mp * num_np
    var nw = min(2, total)
    var grp = max(1, (24 + NR - 1) // NR)
    var kc_eff = min(KC, k)
    var b_per_w = ((grp * kc_eff * NR * ES_CDT + 63) // 64) * 64 // ES_CDT
    var a_per_w = 0
    var per_w = b_per_w + a_per_w
    var work_bytes = nw * per_w * ES_CDT
    var scratch = ws.reserve(work_bytes + 64)
    var work_buf = scratch.bitcast[Scalar[CDT]]()
    var c_work = c_ptr
    def run_phase(wid: Int) {mut c_work, mut work_buf, read a_ptr, read b_ptr, read m, read n, read k, read num_mp, read total, read nw, read grp, read kc_eff, read per_w}:
        var t0 = wid * total // nw
        var t1 = (wid + 1) * total // nw
        if t0 >= t1:
            return
        var cp_lo = t0 // num_mp
        var cp_hi = (t1 - 1) // num_mp + 1
        var bp = work_buf + wid * per_w
        var g0 = cp_lo
        while g0 < cp_hi:
            var g1 = min(cp_hi, g0 + grp)
            var g_cols = min((g1 - g0) * NR, n - g0 * NR)
            var pc = 0
            while pc < k:
                var kcur = min(kc_eff, k - pc)
                var acc = pc > 0
                pack_b_slab[SDT, CDT, NV, NH](b_ptr + (pc * n + g0 * NR), n, bp, kcur, g_cols, kcur)
                var gr = 0
                while gr < num_mp:
                    var gr_end = min(num_mp, gr + MB)
                    for cp in range(g0, g1):
                        var jc = cp * NR
                        var cols = min(NR, n - jc)
                        var bpan = bp + (cp - g0) * kcur * NR
                        for rp in range(gr, gr_end):
                            var idx = cp * num_mp + rp
                            if idx < t0 or idx >= t1:
                                continue
                            var ir = rp * MR
                            var rows = min(MR, m - ir)
                            var dst = c_work + (ir * n + jc)
                            if rows == MR and cols == NR:
                                tile_mul_full[CDT, CT, SDT, CDT, MR, NV, NH, KU](dst, n, a_ptr + (ir * k + pc), k, 1, bpan, NR, kcur, NR, acc)
                            elif rows == MR:
                                tile_mul[CDT, CT, SDT, CDT, MR, NV, NH, KU](dst, n, a_ptr + (ir * k + pc), k, 1, bpan, NR, kcur, cols, acc)
                            else:
                                tile_rows[CDT, CT, SDT, CDT, MR, NV, NH, KU](rows, dst, n, a_ptr + (ir * k + pc), k, 1, bpan, NR, kcur, cols, acc)
                    gr += MB
                pc += kc_eff
            g0 = g1
    if nw <= 1:
        run_phase(0)
    else:
        fork_join(run_phase, nw)

def k_12(mut c: Matrix[DType.float64], a: Matrix[DType.float64], b: Matrix[DType.float64], mut ws: Workspace):
    var m = a.rows
    var n = b.cols
    var k = a.cols
    if m == 0 or n == 0:
        return
    var c_ptr = c.data.unsafe_ptr()
    var a_ptr = a.data.unsafe_ptr()
    var b_ptr = b.data.unsafe_ptr()
    if k == 0:
        for i in range(m * n):
            c_ptr[i] = Scalar[DType.float64](0)
        return
    comptime SDT = DType.float64
    comptime CDT = DType.float64
    comptime CT = DType.float64
    comptime W = simd_width_of[CDT]()
    comptime NR = 3 * W + 0 * (W // 2)
    comptime MR = 4
    comptime NV = 3
    comptime NH = 0
    comptime KU = 2
    comptime KC = 48
    comptime ES_CDT = size_of[Scalar[CDT]]()
    comptime ES_CT = size_of[Scalar[CT]]()
    var n_mp = (m + MR - 1) // MR
    var nw = min(2, n_mp)
    var c_work = c_ptr
    def run_phase(wid: Int) {mut c_work, read a_ptr, read b_ptr, read m, read n, read k, read n_mp, read nw}:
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
                while j + NR <= n:
                    var dst = c_work + (i0 * n + j)
                    if rows == MR:
                        tile_mul_full[CDT, CT, DType.float64, DType.float64, MR, NV, NH, KU](dst, n, a_ptr + (i0 * k + pc), k, 1, b_ptr + (pc * n + j), n, kcur, NR, acc)
                    else:
                        tile_rows[CDT, CT, DType.float64, DType.float64, MR, NV, NH, KU](rows, dst, n, a_ptr + (i0 * k + pc), k, 1, b_ptr + (pc * n + j), n, kcur, NR, acc)
                    j += NR
                if j < n:
                    tile_edge[CDT, CT, DType.float64, DType.float64, MR, NV, NH, KU](rows, n - j, c_work + (i0 * n + j), n, a_ptr + (i0 * k + pc), k, 1, b_ptr + (pc * n + j), n, kcur, acc)
                pc += KC
    if nw <= 1:
        run_phase(0)
    else:
        fork_join(run_phase, nw)

def k_13(mut c: Matrix[DType.float64], a: Matrix[DType.float64], b: Matrix[DType.float64], mut ws: Workspace):
    var m = a.rows
    var n = b.cols
    var k = a.cols
    if m == 0 or n == 0:
        return
    var c_ptr = c.data.unsafe_ptr()
    var a_ptr = a.data.unsafe_ptr()
    var b_ptr = b.data.unsafe_ptr()
    if k == 0:
        for i in range(m * n):
            c_ptr[i] = Scalar[DType.float64](0)
        return
    comptime SDT = DType.float64
    comptime CDT = DType.float64
    comptime CT = DType.float64
    comptime W = simd_width_of[CDT]()
    comptime NR = 3 * W + 0 * (W // 2)
    comptime MR = 4
    comptime NV = 3
    comptime NH = 0
    comptime KU = 2
    comptime KC = 48
    comptime ES_CDT = size_of[Scalar[CDT]]()
    comptime ES_CT = size_of[Scalar[CT]]()
    var n_mp = (m + MR - 1) // MR
    var nw = min(2, n_mp)
    var npan = (n + NR - 1) // NR
    var ap_all_elems = 0
    var bp_all_elems = (((npan * k * NR * ES_CDT + 63) // 64) * 64 // ES_CDT)
    var ap_w = 0
    var bp_w = 0
    var per_w = ap_w + bp_w
    var buf_bytes = (ap_all_elems + bp_all_elems + nw * per_w) * ES_CDT
    var c_stage_bytes = 0
    var scratch = ws.reserve(max(64, buf_bytes + c_stage_bytes + 128))
    var bp_all = scratch.bitcast[Scalar[CDT]]() + ap_all_elems
    var c_work = c_ptr
    var phase = (scratch + buf_bytes + c_stage_bytes).bitcast[Int]()
    phase[0] = 0
    def run_phase(wid: Int) {mut c_work, mut bp_all, read a_ptr, read b_ptr, read phase, read m, read n, read k, read n_mp, read nw, read npan}:
        if phase[0] == 0:
            var k0 = (wid * k) // nw
            var k1 = ((wid + 1) * k) // nw
            pack_b_panel_all[SDT, CDT, NV, NH](b_ptr + k0 * n, n, bp_all, k0, k1 - k0, n, k)
            return
        var ip0 = (wid * n_mp) // nw
        var ip1 = ((wid + 1) * n_mp) // nw
        for ip in range(ip0, ip1):
            var i0 = ip * MR
            var rows = min(MR, m - i0)
            var pc = 0
            while pc < k:
                var kcur = min(KC, k - pc)
                var acc = pc > 0
                for jp in range(npan):
                    var cols = min(NR, n - jp * NR)
                    var bpan = bp_all + (jp * k * NR + pc * NR)
                    var dst = c_work + (i0 * n + jp * NR)
                    if rows == MR and cols == NR:
                        tile_mul_full[CDT, CT, DType.float64, DType.float64, MR, NV, NH, KU](dst, n, a_ptr + (i0 * k + pc), k, 1, bpan, NR, kcur, NR, acc)
                    elif rows == MR:
                        tile_mul[CDT, CT, DType.float64, DType.float64, MR, NV, NH, KU](dst, n, a_ptr + (i0 * k + pc), k, 1, bpan, NR, kcur, cols, acc)
                    else:
                        tile_rows[CDT, CT, DType.float64, DType.float64, MR, NV, NH, KU](rows, dst, n, a_ptr + (i0 * k + pc), k, 1, bpan, NR, kcur, cols, acc)
                pc += KC
    if nw <= 1:
        run_phase(0)
    else:
        fork_join(run_phase, nw)
    phase[0] = 1
    if nw <= 1:
        run_phase(0)
    else:
        fork_join(run_phase, nw)

def k_14(mut c: Matrix[DType.bfloat16], a: Matrix[DType.bfloat16], b: Matrix[DType.bfloat16], mut ws: Workspace):
    var m = a.rows
    var n = b.cols
    var k = a.cols
    if m == 0 or n == 0:
        return
    var c_ptr = c.data.unsafe_ptr()
    var a_ptr = a.data.unsafe_ptr()
    var b_ptr = b.data.unsafe_ptr()
    if k == 0:
        for i in range(m * n):
            c_ptr[i] = Scalar[DType.bfloat16](0)
        return
    comptime SDT = DType.bfloat16
    comptime CDT = DType.float32
    comptime CT = DType.float32
    comptime W = simd_width_of[CDT]()
    comptime NR = 2 * W + 0 * (W // 2)
    comptime MR = 4
    comptime NV = 2
    comptime NH = 0
    comptime KU = 2
    comptime KC = 48
    comptime ES_CDT = size_of[Scalar[CDT]]()
    comptime ES_CT = size_of[Scalar[CT]]()
    var n_mp = (m + MR - 1) // MR
    var nw = min(2, n_mp)
    var npan = (n + NR - 1) // NR
    var kc_eff = min(KC, k)
    var ap_all_elems = 0
    var bp_all_elems = (((npan * k * NR * ES_CDT + 63) // 64) * 64 // ES_CDT)
    var ap_w = (((MR * kc_eff * ES_CDT + 63) // 64) * 64 // ES_CDT)
    var bp_w = 0
    var per_w = ap_w + bp_w
    var buf_bytes = (ap_all_elems + bp_all_elems + nw * per_w) * ES_CDT
    var c_stage_bytes = (((m * n * ES_CT + 63) // 64) * 64)
    var scratch = ws.reserve(max(64, buf_bytes + c_stage_bytes + 128))
    var bp_all = scratch.bitcast[Scalar[CDT]]() + ap_all_elems
    var work_buf = scratch.bitcast[Scalar[CDT]]() + ap_all_elems + bp_all_elems
    var c_work = (scratch + buf_bytes).bitcast[Scalar[CT]]()
    var phase = (scratch + buf_bytes + c_stage_bytes).bitcast[Int]()
    phase[0] = 0
    def run_phase(wid: Int) {mut c_ptr, mut c_work, mut bp_all, mut work_buf, read a_ptr, read b_ptr, read phase, read m, read n, read k, read n_mp, read nw, read npan, read per_w}:
        if phase[0] == 0:
            var k0 = (wid * k) // nw
            var k1 = ((wid + 1) * k) // nw
            pack_b_panel_all[SDT, CDT, NV, NH](b_ptr + k0 * n, n, bp_all, k0, k1 - k0, n, k)
            return
        if phase[0] == 2:
            var tot = m * n
            var lo = (wid * tot) // nw
            var hi = ((wid + 1) * tot) // nw
            for idx in range(lo, hi):
                c_ptr[idx] = c_work[idx].cast[SDT]()
            return
        var ip0 = (wid * n_mp) // nw
        var ip1 = ((wid + 1) * n_mp) // nw
        var ap = work_buf + wid * per_w
        for ip in range(ip0, ip1):
            var i0 = ip * MR
            var rows = min(MR, m - i0)
            var pc = 0
            while pc < k:
                var kcur = min(KC, k - pc)
                var acc = pc > 0
                pack_a_panel[SDT, CDT, MR](a_ptr + (i0 * k + pc), k, ap, rows, kcur)
                for jp in range(npan):
                    var cols = min(NR, n - jp * NR)
                    var bpan = bp_all + (jp * k * NR + pc * NR)
                    var dst = c_work + (i0 * n + jp * NR)
                    if rows == MR and cols == NR:
                        tile_mul_full[CDT, CT, DType.float32, DType.float32, MR, NV, NH, KU](dst, n, ap, 1, MR, bpan, NR, kcur, NR, acc)
                    elif rows == MR:
                        tile_mul[CDT, CT, DType.float32, DType.float32, MR, NV, NH, KU](dst, n, ap, 1, MR, bpan, NR, kcur, cols, acc)
                    else:
                        tile_rows[CDT, CT, DType.float32, DType.float32, MR, NV, NH, KU](rows, dst, n, ap, 1, MR, bpan, NR, kcur, cols, acc)
                pc += KC
    if nw <= 1:
        run_phase(0)
    else:
        fork_join(run_phase, nw)
    phase[0] = 1
    if nw <= 1:
        run_phase(0)
    else:
        fork_join(run_phase, nw)
    phase[0] = 2
    if nw <= 1:
        run_phase(0)
    else:
        fork_join(run_phase, nw)

def k_15(mut c: Matrix[DType.float16], a: Matrix[DType.float16], b: Matrix[DType.float16], mut ws: Workspace):
    var m = a.rows
    var n = b.cols
    var k = a.cols
    if m == 0 or n == 0:
        return
    var c_ptr = c.data.unsafe_ptr()
    var a_ptr = a.data.unsafe_ptr()
    var b_ptr = b.data.unsafe_ptr()
    if k == 0:
        for i in range(m * n):
            c_ptr[i] = Scalar[DType.float16](0)
        return
    comptime SDT = DType.float16
    comptime CDT = DType.float32
    comptime CT = DType.float32
    comptime W = simd_width_of[CDT]()
    comptime NR = 2 * W + 0 * (W // 2)
    comptime MR = 4
    comptime NV = 2
    comptime NH = 0
    comptime KU = 2
    comptime KC = 48
    comptime ES_CDT = size_of[Scalar[CDT]]()
    comptime ES_CT = size_of[Scalar[CT]]()
    var n_mp = (m + MR - 1) // MR
    var nw = min(2, n_mp)
    var ap_all_elems = (((m * k * ES_CDT + 63) // 64) * 64 // ES_CDT)
    var bp_all_elems = 0
    var ap_w = 0
    var bp_w = 0
    var per_w = ap_w + bp_w
    var buf_bytes = (ap_all_elems + bp_all_elems + nw * per_w) * ES_CDT
    var c_stage_bytes = (((m * n * ES_CT + 63) // 64) * 64)
    var scratch = ws.reserve(max(64, buf_bytes + c_stage_bytes + 128))
    var ap_all = scratch.bitcast[Scalar[CDT]]()
    var c_work = (scratch + buf_bytes).bitcast[Scalar[CT]]()
    var phase = (scratch + buf_bytes + c_stage_bytes).bitcast[Int]()
    phase[0] = 0
    def run_phase(wid: Int) {mut c_ptr, mut c_work, mut ap_all, read a_ptr, read b_ptr, read phase, read m, read n, read k, read n_mp, read nw}:
        if phase[0] == 0:
            var i0 = (wid * m) // nw
            var i1 = ((wid + 1) * m) // nw
            for idx in range(i0 * k, i1 * k):
                ap_all[idx] = a_ptr[idx].cast[CDT]()
            return
        if phase[0] == 2:
            var tot = m * n
            var lo = (wid * tot) // nw
            var hi = ((wid + 1) * tot) // nw
            for idx in range(lo, hi):
                c_ptr[idx] = c_work[idx].cast[SDT]()
            return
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
                while j + NR <= n:
                    var dst = c_work + (i0 * n + j)
                    if rows == MR:
                        tile_mul_full[CDT, CT, DType.float32, DType.float16, MR, NV, NH, KU](dst, n, ap_all + (i0 * k + pc), k, 1, b_ptr + (pc * n + j), n, kcur, NR, acc)
                    else:
                        tile_rows[CDT, CT, DType.float32, DType.float16, MR, NV, NH, KU](rows, dst, n, ap_all + (i0 * k + pc), k, 1, b_ptr + (pc * n + j), n, kcur, NR, acc)
                    j += NR
                if j < n:
                    tile_edge[CDT, CT, DType.float32, DType.float16, MR, NV, NH, KU](rows, n - j, c_work + (i0 * n + j), n, ap_all + (i0 * k + pc), k, 1, b_ptr + (pc * n + j), n, kcur, acc)
                pc += KC
    if nw <= 1:
        run_phase(0)
    else:
        fork_join(run_phase, nw)
    phase[0] = 1
    if nw <= 1:
        run_phase(0)
    else:
        fork_join(run_phase, nw)
    phase[0] = 2
    if nw <= 1:
        run_phase(0)
    else:
        fork_join(run_phase, nw)

def k_16(mut c: Matrix[DType.float64], a: Matrix[DType.float64], b: Matrix[DType.float64], mut ws: Workspace):
    var m = a.rows
    var n = b.cols
    var k = a.cols
    if m == 0 or n == 0:
        return
    var c_ptr = c.data.unsafe_ptr()
    var a_ptr = a.data.unsafe_ptr()
    var b_ptr = b.data.unsafe_ptr()
    if k == 0:
        for i in range(m * n):
            c_ptr[i] = Scalar[DType.float64](0)
        return
    comptime SDT = DType.float64
    comptime CDT = DType.float64
    comptime CT = DType.float64
    comptime W = simd_width_of[CDT]()
    comptime NR = 3 * W + 0 * (W // 2)
    comptime MR = 4
    comptime NV = 3
    comptime NH = 0
    comptime KU = 2
    comptime BPF = 0
    comptime KC = 32
    comptime NC = 24
    comptime ES_CDT = size_of[Scalar[CDT]]()
    comptime ES_CT = size_of[Scalar[CT]]()
    var vecs = (n + W - 1) // W
    var nw = min(2, vecs)
    var n_mp = (m + MR - 1) // MR
    var kc_eff = min(KC, k)
    var ap_per = (((n_mp * MR * kc_eff * ES_CDT + 63) // 64) * 64 // ES_CDT) if False else 0
    var ap_bytes = nw * ap_per * ES_CDT
    var c_stage_bytes = (((m * n * ES_CT + 63) // 64) * 64) if False else 0
    var scratch = ws.reserve(max(64, ap_bytes + c_stage_bytes + 128))
    var ap_buf = scratch.bitcast[Scalar[CDT]]()
    var c_work = c_ptr
    var phase = (scratch + ap_bytes + c_stage_bytes).bitcast[Int]()
    phase[0] = 0
    def run_phase(wid: Int) {mut c_work, mut ap_buf, read a_ptr, read b_ptr, read m, read n, read k, read vecs, read nw, read n_mp, read kc_eff, read ap_per}:
        var j0 = ((wid * vecs) // nw) * W
        var j1 = min(n, (((wid + 1) * vecs) // nw) * W)
        if j0 >= j1:
            return
        var ap_w = ap_buf + wid * ap_per
        var pc = 0
        var first = True
        while pc < k:
            var kcur = min(kc_eff, k - pc)
            var acc = not first
            var jc = j0
            while jc < j1:
                var jend = min(j1, jc + NC)
                var ir = 0
                while ir < m:
                    var rows = min(MR, m - ir)
                    var jr = jc
                    while jr < jend:
                        var cols = min(NR, jend - jr)
                        var dst = c_work + (ir * n + jr)
                        var bp = b_ptr + (pc * n + jr)
                        if rows == MR and cols == NR:
                            tile_mul_ahead_full[CDT, CT, DType.float64, SDT, MR, NV, NH, KU, BPF](dst, n, a_ptr + (ir * k + pc), k, 1, bp, n, kcur, NR, acc)
                        else:
                            tile_edge[CDT, CT, DType.float64, SDT, MR, NV, NH, KU](rows, cols, dst, n, a_ptr + (ir * k + pc), k, 1, bp, n, kcur, acc)
                        jr += NR
                    ir += MR
                jc += NC
            pc += kc_eff
            first = False
    if nw <= 1:
        run_phase(0)
    else:
        fork_join(run_phase, nw)

def k_17(mut c: Matrix[DType.bfloat16], a: Matrix[DType.bfloat16], b: Matrix[DType.bfloat16], mut ws: Workspace):
    var m = a.rows
    var n = b.cols
    var k = a.cols
    if m == 0 or n == 0:
        return
    var c_ptr = c.data.unsafe_ptr()
    var a_ptr = a.data.unsafe_ptr()
    var b_ptr = b.data.unsafe_ptr()
    if k == 0:
        for i in range(m * n):
            c_ptr[i] = Scalar[DType.bfloat16](0)
        return
    comptime SDT = DType.bfloat16
    comptime CDT = DType.float32
    comptime CT = DType.float32
    comptime W = simd_width_of[CDT]()
    comptime NR = 2 * W + 0 * (W // 2)
    comptime MR = 4
    comptime NV = 2
    comptime NH = 0
    comptime KU = 2
    comptime BPF = 0
    comptime KC = 32
    comptime NC = 16
    comptime ES_CDT = size_of[Scalar[CDT]]()
    comptime ES_CT = size_of[Scalar[CT]]()
    var vecs = (n + W - 1) // W
    var nw = min(2, vecs)
    var n_mp = (m + MR - 1) // MR
    var kc_eff = min(KC, k)
    var ap_per = (((n_mp * MR * kc_eff * ES_CDT + 63) // 64) * 64 // ES_CDT) if True else 0
    var ap_bytes = nw * ap_per * ES_CDT
    var c_stage_bytes = (((m * n * ES_CT + 63) // 64) * 64) if True else 0
    var scratch = ws.reserve(max(64, ap_bytes + c_stage_bytes + 128))
    var ap_buf = scratch.bitcast[Scalar[CDT]]()
    var c_work = (scratch + ap_bytes).bitcast[Scalar[CT]]()
    var phase = (scratch + ap_bytes + c_stage_bytes).bitcast[Int]()
    phase[0] = 0
    def run_phase(wid: Int) {mut c_ptr, mut c_work, mut ap_buf, read a_ptr, read b_ptr, read phase, read m, read n, read k, read vecs, read nw, read n_mp, read kc_eff, read ap_per}:
        if phase[0] == 1:
            var tot = m * n
            var lo = (wid * tot) // nw
            var hi = ((wid + 1) * tot) // nw
            for idx in range(lo, hi):
                c_ptr[idx] = c_work[idx].cast[SDT]()
            return
        var j0 = ((wid * vecs) // nw) * W
        var j1 = min(n, (((wid + 1) * vecs) // nw) * W)
        if j0 >= j1:
            return
        var ap_w = ap_buf + wid * ap_per
        var pc = 0
        var first = True
        while pc < k:
            var kcur = min(kc_eff, k - pc)
            var acc = not first
            for ip in range(n_mp):
                var rows = min(MR, m - ip * MR)
                pack_a_panel[SDT, CDT, MR](a_ptr + (ip * MR * k + pc), k, ap_w + ip * kcur * MR, rows, kcur)
            var jc = j0
            while jc < j1:
                var jend = min(j1, jc + NC)
                var ir = 0
                while ir < m:
                    var rows = min(MR, m - ir)
                    var jr = jc
                    while jr < jend:
                        var cols = min(NR, jend - jr)
                        var dst = c_work + (ir * n + jr)
                        var bp = b_ptr + (pc * n + jr)
                        if rows == MR and cols == NR:
                            tile_mul_ahead_full[CDT, CT, DType.float32, SDT, MR, NV, NH, KU, BPF](dst, n, ap_w + (ir // MR) * kcur * MR, 1, MR, bp, n, kcur, NR, acc)
                        else:
                            tile_edge[CDT, CT, DType.float32, SDT, MR, NV, NH, KU](rows, cols, dst, n, ap_w + (ir // MR) * kcur * MR, 1, MR, bp, n, kcur, acc)
                        jr += NR
                    ir += MR
                jc += NC
            pc += kc_eff
            first = False
    if nw <= 1:
        run_phase(0)
    else:
        fork_join(run_phase, nw)
    phase[0] = 1
    if nw <= 1:
        run_phase(0)
    else:
        fork_join(run_phase, nw)

def k_18(mut c: Matrix[DType.bfloat16], a: Matrix[DType.bfloat16], b: Matrix[DType.bfloat16], mut ws: Workspace):
    var m = a.rows
    var n = b.cols
    var k = a.cols
    if m == 0 or n == 0:
        return
    var c_ptr = c.data.unsafe_ptr()
    var a_ptr = a.data.unsafe_ptr()
    var b_ptr = b.data.unsafe_ptr()
    if k == 0:
        for i in range(m * n):
            c_ptr[i] = Scalar[DType.bfloat16](0)
        return
    comptime SDT = DType.bfloat16
    comptime CDT = DType.float32
    comptime W = simd_width_of[CDT]()
    comptime NR = 2 * W + 0 * (W // 2)
    comptime MR = 4
    comptime NV = 2
    comptime NH = 0
    comptime KU = 2
    comptime BPF = 0
    comptime KC = 64
    comptime NC = 16
    comptime ES_CDT = size_of[Scalar[CDT]]()
    var step = max(1, 64 // size_of[Scalar[SDT]]())
    var ks = max(step, (((k + step - 1) // step + 2 - 1) // 2) * step)
    var nact = max(1, (k + ks - 1) // ks)
    var kc_eff = min(KC, ks)
    var mn = m * n
    var n_mp = (m + MR - 1) // MR
    var ap_per = (((n_mp * MR * kc_eff * ES_CDT + 63) // 64) * 64 // ES_CDT) if False else 0
    var n_planes = nact if True else (nact - 1)
    var planes_elems = ((max(1, n_planes) * mn * ES_CDT + 63) // 64) * 64 // ES_CDT
    var scratch = ws.reserve((nact * ap_per + planes_elems) * ES_CDT + 128).bitcast[Scalar[CDT]]()
    var parts = scratch + nact * ap_per
    var phase = (parts + planes_elems).bitcast[Int]()
    phase[0] = 0
    def job(wid: Int) {mut c_ptr, mut scratch, mut parts, read a_ptr, read b_ptr, read phase, read m, read n, read k, read ks, read kc_eff, read nact, read mn, read ap_per, read n_mp}:
        if phase[0] == 0:
            var k0 = min(k, wid * ks)
            var k1 = min(k, k0 + ks)
            if k0 >= k1:
                return
            var ap_w = scratch + wid * ap_per
            var write_direct_c = (not True) and (wid == 0)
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
                            var bp = b_ptr + (pc * n + jr)
                            if write_direct_c:
                                var dst = c_ptr + (ir * n + jr)
                                if rows == MR and cols == NR:
                                    tile_mul_ahead_full[CDT, SDT, DType.bfloat16, SDT, MR, NV, NH, KU, BPF](dst, n, a_ptr + (ir * k + pc), k, 1, bp, n, kcur, NR, acc)
                                else:
                                    tile_edge[CDT, SDT, DType.bfloat16, SDT, MR, NV, NH, KU](rows, cols, dst, n, a_ptr + (ir * k + pc), k, 1, bp, n, kcur, acc)
                            else:
                                var plane_off = (wid if True else (wid - 1)) * mn
                                var dst_p = parts + (plane_off + ir * n + jr)
                                if rows == MR and cols == NR:
                                    tile_mul_ahead_full[CDT, CDT, DType.bfloat16, SDT, MR, NV, NH, KU, BPF](dst_p, n, a_ptr + (ir * k + pc), k, 1, bp, n, kcur, NR, acc)
                                else:
                                    tile_edge[CDT, CDT, DType.bfloat16, SDT, MR, NV, NH, KU](rows, cols, dst_p, n, a_ptr + (ir * k + pc), k, 1, bp, n, kcur, acc)
                            jr += NR
                        ir += MR
                    jc += NC
                pc += kc_eff
                first = False
            return
        var lo = (wid * mn) // nact
        var hi = ((wid + 1) * mn) // nact
        for idx in range(lo, hi):
            var s = parts[idx]
            for w in range(1, nact):
                s += parts[w * mn + idx]
            c_ptr[idx] = s.cast[SDT]()
    if nact == 1:
        job(0)
        phase[0] = 1
        job(0)
    else:
        if nact <= 1:
                job(0)
        else:
                fork_join(job, nact)
        phase[0] = 1
        if nact <= 1:
                job(0)
        else:
                fork_join(job, nact)

def k_19(mut c: Matrix[DType.float64], a: Matrix[DType.float64], b: Matrix[DType.float64], mut ws: Workspace):
    var m = a.rows
    var n = b.cols
    var k = a.cols
    if m == 0 or n == 0:
        return
    var c_ptr = c.data.unsafe_ptr()
    var a_ptr = a.data.unsafe_ptr()
    var b_ptr = b.data.unsafe_ptr()
    if k == 0:
        for i in range(m * n):
            c_ptr[i] = Scalar[DType.float64](0)
        return
    comptime SDT = DType.float64
    comptime CDT = DType.float64
    comptime W = simd_width_of[CDT]()
    comptime NR = 3 * W + 0 * (W // 2)
    comptime MR = 4
    comptime NV = 3
    comptime NH = 0
    comptime KU = 2
    comptime BPF = 0
    comptime KC = 64
    comptime NC = 24
    comptime ES_CDT = size_of[Scalar[CDT]]()
    var step = max(1, 64 // size_of[Scalar[SDT]]())
    var ks = max(step, (((k + step - 1) // step + 2 - 1) // 2) * step)
    var nact = max(1, (k + ks - 1) // ks)
    var kc_eff = min(KC, ks)
    var mn = m * n
    var n_mp = (m + MR - 1) // MR
    var ap_per = (((n_mp * MR * kc_eff * ES_CDT + 63) // 64) * 64 // ES_CDT) if False else 0
    var n_planes = nact if False else (nact - 1)
    var planes_elems = ((max(1, n_planes) * mn * ES_CDT + 63) // 64) * 64 // ES_CDT
    var scratch = ws.reserve((nact * ap_per + planes_elems) * ES_CDT + 128).bitcast[Scalar[CDT]]()
    var parts = scratch + nact * ap_per
    var phase = (parts + planes_elems).bitcast[Int]()
    phase[0] = 0
    def job(wid: Int) {mut c_ptr, mut scratch, mut parts, read a_ptr, read b_ptr, read phase, read m, read n, read k, read ks, read kc_eff, read nact, read mn, read ap_per, read n_mp}:
        if phase[0] == 0:
            var k0 = min(k, wid * ks)
            var k1 = min(k, k0 + ks)
            if k0 >= k1:
                return
            var ap_w = scratch + wid * ap_per
            var write_direct_c = (not False) and (wid == 0)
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
                            var bp = b_ptr + (pc * n + jr)
                            if write_direct_c:
                                var dst = c_ptr + (ir * n + jr)
                                if rows == MR and cols == NR:
                                    tile_mul_ahead_full[CDT, SDT, DType.float64, SDT, MR, NV, NH, KU, BPF](dst, n, a_ptr + (ir * k + pc), k, 1, bp, n, kcur, NR, acc)
                                else:
                                    tile_edge[CDT, SDT, DType.float64, SDT, MR, NV, NH, KU](rows, cols, dst, n, a_ptr + (ir * k + pc), k, 1, bp, n, kcur, acc)
                            else:
                                var plane_off = (wid if False else (wid - 1)) * mn
                                var dst_p = parts + (plane_off + ir * n + jr)
                                if rows == MR and cols == NR:
                                    tile_mul_ahead_full[CDT, CDT, DType.float64, SDT, MR, NV, NH, KU, BPF](dst_p, n, a_ptr + (ir * k + pc), k, 1, bp, n, kcur, NR, acc)
                                else:
                                    tile_edge[CDT, CDT, DType.float64, SDT, MR, NV, NH, KU](rows, cols, dst_p, n, a_ptr + (ir * k + pc), k, 1, bp, n, kcur, acc)
                            jr += NR
                        ir += MR
                    jc += NC
                pc += kc_eff
                first = False
            return
        var lo = (wid * mn) // nact
        var hi = ((wid + 1) * mn) // nact
        for idx in range(lo, hi):
            var s = c_ptr[idx].cast[CDT]()
            for p in range(1, nact):
                s += parts[(p - 1) * mn + idx]
            c_ptr[idx] = s.cast[SDT]()
    if nact == 1:
        job(0)
    else:
        if nact <= 1:
                job(0)
        else:
                fork_join(job, nact)
        phase[0] = 1
        if nact <= 1:
                job(0)
        else:
                fork_join(job, nact)

def k_20(mut c: Matrix[DType.float32], a: Matrix[DType.float32], b: Matrix[DType.float32], mut ws: Workspace):
    var m = a.rows
    var n = b.cols
    var k = a.cols
    if m == 0 or n == 0:
        return
    var c_ptr = c.data.unsafe_ptr()
    var a_ptr = a.data.unsafe_ptr()
    var b_ptr = b.data.unsafe_ptr()
    if k == 0:
        for i in range(m * n):
            c_ptr[i] = Scalar[DType.float32](0)
        return
    comptime SDT = DType.float32
    comptime CDT = DType.float32
    comptime CT = DType.float32
    comptime W = simd_width_of[CDT]()
    comptime NR = 2 * W + 0 * (W // 2)
    comptime MR = 1
    comptime NV = 2
    comptime NH = 0
    comptime KU = 2
    comptime BPF = 0
    comptime KC = 64
    comptime NC = 16
    comptime ES_CDT = size_of[Scalar[CDT]]()
    comptime ES_CT = size_of[Scalar[CT]]()
    var vecs = (n + W - 1) // W
    var nw = min(1, vecs)
    var n_mp = (m + MR - 1) // MR
    var kc_eff = min(KC, k)
    var ap_per = (((n_mp * MR * kc_eff * ES_CDT + 63) // 64) * 64 // ES_CDT) if False else 0
    var ap_bytes = nw * ap_per * ES_CDT
    var c_stage_bytes = (((m * n * ES_CT + 63) // 64) * 64) if False else 0
    var scratch = ws.reserve(max(64, ap_bytes + c_stage_bytes + 128))
    var ap_buf = scratch.bitcast[Scalar[CDT]]()
    var c_work = c_ptr
    var phase = (scratch + ap_bytes + c_stage_bytes).bitcast[Int]()
    phase[0] = 0
    def run_phase(wid: Int) {mut c_work, mut ap_buf, read a_ptr, read b_ptr, read m, read n, read k, read vecs, read nw, read n_mp, read kc_eff, read ap_per}:
        var j0 = ((wid * vecs) // nw) * W
        var j1 = min(n, (((wid + 1) * vecs) // nw) * W)
        if j0 >= j1:
            return
        var ap_w = ap_buf + wid * ap_per
        var pc = 0
        var first = True
        while pc < k:
            var kcur = min(kc_eff, k - pc)
            var acc = not first
            var jc = j0
            while jc < j1:
                var jend = min(j1, jc + NC)
                var ir = 0
                while ir < m:
                    var rows = min(MR, m - ir)
                    var jr = jc
                    while jr < jend:
                        var cols = min(NR, jend - jr)
                        var dst = c_work + (ir * n + jr)
                        var bp = b_ptr + (pc * n + jr)
                        if rows == MR and cols == NR:
                            tile_mul_ahead_full[CDT, CT, DType.float32, SDT, MR, NV, NH, KU, BPF](dst, n, a_ptr + (ir * k + pc), k, 1, bp, n, kcur, NR, acc)
                        else:
                            tile_edge[CDT, CT, DType.float32, SDT, MR, NV, NH, KU](rows, cols, dst, n, a_ptr + (ir * k + pc), k, 1, bp, n, kcur, acc)
                        jr += NR
                    ir += MR
                jc += NC
            pc += kc_eff
            first = False
    run_phase(0)

def k_21(mut c: Matrix[DType.float64], a: Matrix[DType.float64], b: Matrix[DType.float64], mut ws: Workspace):
    var m = a.rows
    var n = b.cols
    var k = a.cols
    if m == 0 or n == 0:
        return
    var c_ptr = c.data.unsafe_ptr()
    var a_ptr = a.data.unsafe_ptr()
    var b_ptr = b.data.unsafe_ptr()
    if k == 0:
        for i in range(m * n):
            c_ptr[i] = Scalar[DType.float64](0)
        return
    comptime SDT = DType.float64
    comptime CDT = DType.float64
    comptime CT = DType.float64
    comptime W = simd_width_of[CDT]()
    comptime NR = 1 * W + 0 * (W // 2)
    comptime MR = 1
    comptime NV = 1
    comptime NH = 0
    comptime KU = 1
    comptime BPF = 0
    comptime KC = 1
    comptime NC = 4
    comptime ES_CDT = size_of[Scalar[CDT]]()
    comptime ES_CT = size_of[Scalar[CT]]()
    var vecs = (n + W - 1) // W
    var nw = min(1, vecs)
    var n_mp = (m + MR - 1) // MR
    var kc_eff = min(KC, k)
    var ap_per = (((n_mp * MR * kc_eff * ES_CDT + 63) // 64) * 64 // ES_CDT) if False else 0
    var ap_bytes = nw * ap_per * ES_CDT
    var c_stage_bytes = (((m * n * ES_CT + 63) // 64) * 64) if False else 0
    var scratch = ws.reserve(max(64, ap_bytes + c_stage_bytes + 128))
    var ap_buf = scratch.bitcast[Scalar[CDT]]()
    var c_work = c_ptr
    var phase = (scratch + ap_bytes + c_stage_bytes).bitcast[Int]()
    phase[0] = 0
    def run_phase(wid: Int) {mut c_work, mut ap_buf, read a_ptr, read b_ptr, read m, read n, read k, read vecs, read nw, read n_mp, read kc_eff, read ap_per}:
        var j0 = ((wid * vecs) // nw) * W
        var j1 = min(n, (((wid + 1) * vecs) // nw) * W)
        if j0 >= j1:
            return
        var ap_w = ap_buf + wid * ap_per
        var pc = 0
        var first = True
        while pc < k:
            var kcur = min(kc_eff, k - pc)
            var acc = not first
            var jc = j0
            while jc < j1:
                var jend = min(j1, jc + NC)
                var ir = 0
                while ir < m:
                    var rows = min(MR, m - ir)
                    var jr = jc
                    while jr < jend:
                        var cols = min(NR, jend - jr)
                        var dst = c_work + (ir * n + jr)
                        var bp = b_ptr + (pc * n + jr)
                        if rows == MR and cols == NR:
                            tile_mul_ahead_full[CDT, CT, DType.float64, SDT, MR, NV, NH, KU, BPF](dst, n, a_ptr + (ir * k + pc), k, 1, bp, n, kcur, NR, acc)
                        else:
                            tile_edge[CDT, CT, DType.float64, SDT, MR, NV, NH, KU](rows, cols, dst, n, a_ptr + (ir * k + pc), k, 1, bp, n, kcur, acc)
                        jr += NR
                    ir += MR
                jc += NC
            pc += kc_eff
            first = False
    run_phase(0)

def k_22(mut c: Matrix[DType.float32], a: Matrix[DType.float32], b: Matrix[DType.float32], mut ws: Workspace):
    var m = a.rows
    var n = b.cols
    var k = a.cols
    if m == 0 or n == 0:
        return
    var c_ptr = c.data.unsafe_ptr()
    var a_ptr = a.data.unsafe_ptr()
    var b_ptr = b.data.unsafe_ptr()
    if k == 0:
        for i in range(m * n):
            c_ptr[i] = Scalar[DType.float32](0)
        return
    comptime SDT = DType.float32
    comptime CDT = DType.float32
    comptime CT = DType.float32
    comptime W = simd_width_of[CDT]()
    comptime NR = 3 * W + 0 * (W // 2)
    comptime MR = 4
    comptime NV = 3
    comptime NH = 0
    comptime KU = 2
    comptime KC = 48
    comptime MB = 4
    comptime ES_CDT = size_of[Scalar[CDT]]()
    comptime ES_CT = size_of[Scalar[CT]]()
    var num_mp = (m + MR - 1) // MR
    var num_np = (n + NR - 1) // NR
    var total = num_mp * num_np
    var nw = min(2, total)
    var grp = 1
    var kc_eff = min(KC, k)
    var b_per_w = ((grp * kc_eff * NR * ES_CDT + 63) // 64) * 64 // ES_CDT
    var a_per_w = 0
    var per_w = b_per_w + a_per_w
    var work_bytes = nw * per_w * ES_CDT
    var scratch = ws.reserve(work_bytes + 64)
    var work_buf = scratch.bitcast[Scalar[CDT]]()
    var c_work = c_ptr
    def run_phase(wid: Int) {mut c_work, mut work_buf, read a_ptr, read b_ptr, read m, read n, read k, read num_mp, read total, read nw, read grp, read kc_eff, read per_w}:
        var t0 = wid * total // nw
        var t1 = (wid + 1) * total // nw
        if t0 >= t1:
            return
        var cp_lo = t0 // num_mp
        var cp_hi = (t1 - 1) // num_mp + 1
        var bp = work_buf + wid * per_w
        var g0 = cp_lo
        while g0 < cp_hi:
            var g1 = min(cp_hi, g0 + grp)
            var g_cols = min((g1 - g0) * NR, n - g0 * NR)
            var pc = 0
            while pc < k:
                var kcur = min(kc_eff, k - pc)
                var acc = pc > 0
                pack_b_slab[SDT, CDT, NV, NH](b_ptr + (pc * n + g0 * NR), n, bp, kcur, g_cols, kcur)
                for cp in range(g0, g1):
                    var jc = cp * NR
                    var cols = min(NR, n - jc)
                    var bpan = bp + (cp - g0) * kcur * NR
                    for rp in range(num_mp):
                        var idx = cp * num_mp + rp
                        if idx < t0 or idx >= t1:
                            continue
                        var ir = rp * MR
                        var rows = min(MR, m - ir)
                        var dst = c_work + (ir * n + jc)
                        if rows == MR and cols == NR:
                            tile_mul_full[CDT, CT, SDT, CDT, MR, NV, NH, KU](dst, n, a_ptr + (ir * k + pc), k, 1, bpan, NR, kcur, NR, acc)
                        elif rows == MR:
                            tile_mul[CDT, CT, SDT, CDT, MR, NV, NH, KU](dst, n, a_ptr + (ir * k + pc), k, 1, bpan, NR, kcur, cols, acc)
                        else:
                            tile_rows[CDT, CT, SDT, CDT, MR, NV, NH, KU](rows, dst, n, a_ptr + (ir * k + pc), k, 1, bpan, NR, kcur, cols, acc)
                pc += kc_eff
            g0 = g1
    if nw <= 1:
        run_phase(0)
    else:
        fork_join(run_phase, nw)

def _run_0(mut ws: Workspace) raises:
    var a = Matrix[DType.float64](13, 97)
    var b = Matrix[DType.float64](97, 1)
    var c = Matrix[DType.float64](13, 1)
    _fill(a, 3)
    _fill(b, 7)
    k_0(c, a, b, ws)
    var ref_m = _ref_gemm(a, b)
    _check_close('rowdot_f64_none', c, ref_m, 1e-07, False)

def _run_1(mut ws: Workspace) raises:
    var a = Matrix[DType.float32](17, 131)
    var b = Matrix[DType.float32](131, 3)
    var c = Matrix[DType.float32](17, 3)
    _fill(a, 4)
    _fill(b, 8)
    k_1(c, a, b, ws)
    var ref_m = _ref_gemm(a, b)
    _check_close('rowdot_f32_tcols', c, ref_m, 0.0002, True)

def _run_2(mut ws: Workspace) raises:
    var a = Matrix[DType.float64](67, 99)
    var b = Matrix[DType.float64](99, 73)
    var c = Matrix[DType.float64](67, 73)
    _fill(a, 5)
    _fill(b, 9)
    k_2(c, a, b, ws)
    var ref_m = _ref_gemm(a, b)
    _check_close('packed_a_none_apmajor', c, ref_m, 1e-07, False)

def _run_3(mut ws: Workspace) raises:
    var a = Matrix[DType.float64](71, 133)
    var b = Matrix[DType.float64](133, 83)
    var c = Matrix[DType.float64](71, 83)
    _fill(a, 6)
    _fill(b, 10)
    k_3(c, a, b, ws)
    var ref_m = _ref_gemm(a, b)
    _check_close('packed_perworker_bpmajor_pf', c, ref_m, 1e-07, False)

def _run_4(mut ws: Workspace) raises:
    var a = Matrix[DType.float64](65, 131)
    var b = Matrix[DType.float64](131, 79)
    var c = Matrix[DType.float64](65, 79)
    _fill(a, 7)
    _fill(b, 11)
    k_4(c, a, b, ws)
    var ref_m = _ref_gemm(a, b)
    _check_close('packed_a_shared', c, ref_m, 1e-07, False)

def _run_5(mut ws: Workspace) raises:
    var a = Matrix[DType.bfloat16](53, 95)
    var b = Matrix[DType.bfloat16](95, 67)
    var c = Matrix[DType.bfloat16](53, 67)
    _fill(a, 8)
    _fill(b, 12)
    k_5(c, a, b, ws)
    var ref_m = _ref_gemm(a, b)
    _check_close('packed_bf16_widen_pw', c, ref_m, 0.025, True)

def _run_6(mut ws: Workspace) raises:
    var a = Matrix[DType.float16](51, 87)
    var b = Matrix[DType.float16](87, 61)
    var c = Matrix[DType.float16](51, 61)
    _fill(a, 9)
    _fill(b, 13)
    k_6(c, a, b, ws)
    var ref_m = _ref_gemm(a, b)
    _check_close('packed_f16_widen_shared', c, ref_m, 0.025, True)

def _run_7(mut ws: Workspace) raises:
    var a = Matrix[DType.float64](37, 77)
    var b = Matrix[DType.float64](77, 43)
    var c = Matrix[DType.float64](37, 43)
    _fill(a, 10)
    _fill(b, 14)
    k_7(c, a, b, ws)
    var ref_m = _ref_gemm(a, b)
    _check_close('kc_mc_nc_per_worker_a_f64', c, ref_m, 1e-07, False)

def _run_8(mut ws: Workspace) raises:
    var a = Matrix[DType.float64](29, 193)
    var b = Matrix[DType.float64](193, 37)
    var c = Matrix[DType.float64](29, 37)
    _fill(a, 11)
    _fill(b, 15)
    k_8(c, a, b, ws)
    var ref_m = _ref_gemm(a, b)
    _check_close('packed_ksplit_f64', c, ref_m, 1e-07, False)

def _run_9(mut ws: Workspace) raises:
    var a = Matrix[DType.bfloat16](29, 193)
    var b = Matrix[DType.bfloat16](193, 37)
    var c = Matrix[DType.bfloat16](29, 37)
    _fill(a, 12)
    _fill(b, 16)
    k_9(c, a, b, ws)
    var ref_m = _ref_gemm(a, b)
    _check_close('packed_ksplit_bf16_stagec', c, ref_m, 0.025, True)

def _run_10(mut ws: Workspace) raises:
    var a = Matrix[DType.float64](67, 99)
    var b = Matrix[DType.float64](99, 73)
    var c = Matrix[DType.float64](67, 73)
    _fill(a, 13)
    _fill(b, 17)
    k_10(c, a, b, ws)
    var ref_m = _ref_gemm(a, b)
    _check_close('grid2d_col_pw', c, ref_m, 1e-07, False)

def _run_11(mut ws: Workspace) raises:
    var a = Matrix[DType.float32](65, 101)
    var b = Matrix[DType.float32](101, 75)
    var c = Matrix[DType.float32](65, 75)
    _fill(a, 14)
    _fill(b, 18)
    k_11(c, a, b, ws)
    var ref_m = _ref_gemm(a, b)
    _check_close('grid2d_rowblock_group', c, ref_m, 0.0002, True)

def _run_12(mut ws: Workspace) raises:
    var a = Matrix[DType.float64](61, 89)
    var b = Matrix[DType.float64](89, 23)
    var c = Matrix[DType.float64](61, 23)
    _fill(a, 15)
    _fill(b, 19)
    k_12(c, a, b, ws)
    var ref_m = _ref_gemm(a, b)
    _check_close('mc_kc_nc_nopack_f64', c, ref_m, 1e-07, False)

def _run_13(mut ws: Workspace) raises:
    var a = Matrix[DType.float64](63, 95)
    var b = Matrix[DType.float64](95, 19)
    var c = Matrix[DType.float64](63, 19)
    _fill(a, 16)
    _fill(b, 20)
    k_13(c, a, b, ws)
    var ref_m = _ref_gemm(a, b)
    _check_close('mc_kc_nc_shared_all_f64', c, ref_m, 1e-07, False)

def _run_14(mut ws: Workspace) raises:
    var a = Matrix[DType.bfloat16](49, 79)
    var b = Matrix[DType.bfloat16](79, 35)
    var c = Matrix[DType.bfloat16](49, 35)
    _fill(a, 17)
    _fill(b, 21)
    k_14(c, a, b, ws)
    var ref_m = _ref_gemm(a, b)
    _check_close('mc_kc_nc_widen_bf16', c, ref_m, 0.025, True)

def _run_15(mut ws: Workspace) raises:
    var a = Matrix[DType.float16](45, 73)
    var b = Matrix[DType.float16](73, 21)
    var c = Matrix[DType.float16](45, 21)
    _fill(a, 18)
    _fill(b, 22)
    k_15(c, a, b, ws)
    var ref_m = _ref_gemm(a, b)
    _check_close('mc_kc_nc_widen_a_nopack_b_f16', c, ref_m, 0.025, True)

def _run_16(mut ws: Workspace) raises:
    var a = Matrix[DType.float64](41, 83)
    var b = Matrix[DType.float64](83, 69)
    var c = Matrix[DType.float64](41, 69)
    _fill(a, 19)
    _fill(b, 23)
    k_16(c, a, b, ws)
    var ref_m = _ref_gemm(a, b)
    _check_close('kc_mc_nc_nopack_f64', c, ref_m, 1e-07, False)

def _run_17(mut ws: Workspace) raises:
    var a = Matrix[DType.bfloat16](39, 75)
    var b = Matrix[DType.bfloat16](75, 67)
    var c = Matrix[DType.bfloat16](39, 67)
    _fill(a, 20)
    _fill(b, 24)
    k_17(c, a, b, ws)
    var ref_m = _ref_gemm(a, b)
    _check_close('kc_mc_nc_widen_a_bf16', c, ref_m, 0.025, True)

def _run_18(mut ws: Workspace) raises:
    var a = Matrix[DType.bfloat16](23, 167)
    var b = Matrix[DType.bfloat16](167, 29)
    var c = Matrix[DType.bfloat16](23, 29)
    _fill(a, 21)
    _fill(b, 25)
    k_18(c, a, b, ws)
    var ref_m = _ref_gemm(a, b)
    _check_close('widen_bf16_nopack_ks', c, ref_m, 0.025, True)

def _run_19(mut ws: Workspace) raises:
    var a = Matrix[DType.float64](23, 167)
    var b = Matrix[DType.float64](167, 29)
    var c = Matrix[DType.float64](23, 29)
    _fill(a, 22)
    _fill(b, 26)
    k_19(c, a, b, ws)
    var ref_m = _ref_gemm(a, b)
    _check_close('kc_mc_nc_ksplit_f64', c, ref_m, 1e-07, False)

def _run_20(mut ws: Workspace) raises:
    var a = Matrix[DType.float32](1, 65)
    var b = Matrix[DType.float32](65, 17)
    var c = Matrix[DType.float32](1, 17)
    _fill(a, 23)
    _fill(b, 27)
    k_20(c, a, b, ws)
    var ref_m = _ref_gemm(a, b)
    _check_close('serial_m1_f32', c, ref_m, 0.0002, True)

def _run_21(mut ws: Workspace) raises:
    var a = Matrix[DType.float64](1, 1)
    var b = Matrix[DType.float64](1, 1)
    var c = Matrix[DType.float64](1, 1)
    _fill(a, 24)
    _fill(b, 28)
    k_21(c, a, b, ws)
    var ref_m = _ref_gemm(a, b)
    _check_close('tiny_1x1_f64', c, ref_m, 1e-07, False)

def _run_22(mut ws: Workspace) raises:
    var a = Matrix[DType.float32](59, 81)
    var b = Matrix[DType.float32](81, 67)
    var c = Matrix[DType.float32](59, 67)
    _fill(a, 25)
    _fill(b, 29)
    k_22(c, a, b, ws)
    var ref_m = _ref_gemm(a, b)
    _check_close('grid2d_col_a_none_f32', c, ref_m, 0.0002, True)

def main() raises:
    var ws = Workspace()
    _run_0(ws)
    _run_1(ws)
    _run_2(ws)
    _run_3(ws)
    _run_4(ws)
    _run_5(ws)
    _run_6(ws)
    _run_7(ws)
    _run_8(ws)
    _run_9(ws)
    _run_10(ws)
    _run_11(ws)
    _run_12(ws)
    _run_13(ws)
    _run_14(ws)
    _run_15(ws)
    _run_16(ws)
    _run_17(ws)
    _run_18(ws)
    _run_19(ws)
    _run_20(ws)
    _run_21(ws)
    _run_22(ws)
    print("ALL CODEGEN TESTS PASSED")

