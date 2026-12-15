from matmul import Matrix, matmul_dispatch
from matmul.amx import amx_usable
from matmul.fork_join import fork_join
from matmul.precision import Precision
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
from std.math import abs
from std.sys import CompilationTarget, simd_width_of, size_of
from std.time import perf_counter_ns

def gemm_512x512x512_f64(mut c: Matrix[DType.float64], a: Matrix[DType.float64], b: Matrix[DType.float64], mut ws: Workspace):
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

def gemm_96x2048x1024_f64(mut c: Matrix[DType.float64], a: Matrix[DType.float64], b: Matrix[DType.float64], mut ws: Workspace):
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

def gemm_512x2048x1024_f64(mut c: Matrix[DType.float64], a: Matrix[DType.float64], b: Matrix[DType.float64], mut ws: Workspace):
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

def gemm_32x32x4096_f64(mut c: Matrix[DType.float64], a: Matrix[DType.float64], b: Matrix[DType.float64], mut ws: Workspace):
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

def gemm_1x4096x2048_f32(mut c: Matrix[DType.float32], a: Matrix[DType.float32], b: Matrix[DType.float32], mut ws: Workspace):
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

def gemm_1024x24x512_f32(mut c: Matrix[DType.float32], a: Matrix[DType.float32], b: Matrix[DType.float32], mut ws: Workspace):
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

def gemm_512x512x512_bf16(mut c: Matrix[DType.bfloat16], a: Matrix[DType.bfloat16], b: Matrix[DType.bfloat16], mut ws: Workspace):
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
