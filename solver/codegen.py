"""Schedule-driven Mojo GEMM code generator across SIMD and AMX families."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from solver.hardware import DType, HardwareSpec
from solver.lower_bound import compute_achievable_sol, compute_lower_bound
from solver.schedule import Problem, Schedule, check_feasibility

_MOJO_DTYPE: dict[DType, str] = {
    DType.F64: "DType.float64",
    DType.F32: "DType.float32",
    DType.BF16: "DType.bfloat16",
    DType.F16: "DType.float16",
}


def can_emit(hw: HardwareSpec, prob: Problem, sched: Schedule) -> bool:
    """Return True when `emit_kernel_fn` can emit a valid, race-free Mojo kernel."""
    if prob.m < 0 or prob.n < 0 or prob.k < 0:
        return False
    if check_feasibility(hw, prob, sched):
        return False
    if sched.engine == "amx":
        if hw.amx is None:
            return False
        if sched.compute_dtype not in (DType.BF16, DType.F16):
            return False
        if sched.pk != 1:
            return False
        if sched.mr not in (16, 32) or sched.nr_full_vecs not in (1, 2) or sched.nr_half_vecs != 0:
            return False
        if sched.pack_b not in ("per_worker_group", "per_worker_panel"):
            return False
        if sched.pack_a not in ("none", "per_worker", "widen_per_worker"):
            return False
        return True

    # SIMD schedules.
    if sched.vec_axis == "k":
        return (
            sched.pm >= 1
            and sched.pn == 1
            and sched.pk == 1
            and not sched.grid_2d
            and sched.nr_half_vecs == 0
            and 1 <= sched.nr_full_vecs <= 8
            and sched.nr_full_vecs == prob.n
            and sched.pack_a == "none"
            and sched.pack_b in ("none", "transpose_cols")
        )

    if sched.loop_order == "nc_kc_mc":
        if sched.pk > 1:
            return (
                sched.pm == 1
                and sched.pn == 1
                and not sched.grid_2d
                and sched.pack_b == "per_worker_panel"
                and sched.pack_a in ("none", "per_worker", "widen_per_worker")
                and sched.sweep_order == "a_panel_major"
                and not sched.sw_prefetch_b
            )
        return (
            sched.pm == 1
            and sched.pn >= 1
            and sched.pk == 1
            and not sched.grid_2d
            and sched.pack_b == "per_worker_panel"
            and sched.pack_a in ("none", "per_worker", "shared", "widen_per_worker", "widen_shared")
        )

    if sched.loop_order in ("grid2d_col", "grid2d_rowblock"):
        return (
            sched.grid_2d
            and sched.pk == 1
            and sched.pack_a in ("none", "per_worker")
            and sched.pack_b in ("per_worker_panel", "per_worker_group")
        )

    if sched.loop_order == "mc_kc_nc":
        return (
            sched.pn == 1
            and sched.pk == 1
            and not sched.grid_2d
            and sched.pack_a in ("none", "widen_per_worker", "widen_shared")
            and sched.pack_b in ("none", "shared_all", "widen_per_worker", "widen_shared")
        )

    if sched.loop_order == "kc_mc_nc":
        return (
            not sched.grid_2d
            and sched.pack_b == "none"
            and sched.pack_a in ("none", "widen_per_worker", "per_worker")
            and sched.pm == 1
            and (sched.pk == 1 or sched.pn == 1)
        )

    return False


def _launch_block(launcher: str, call_name: str, workers_expr: str) -> str:
    """Emit the single-phase fork/join or serial dispatch statement."""
    if launcher == "serial":
        return f"    {call_name}(0)\n"
    if launcher == "parallelize":
        return (
            f"    if {workers_expr} <= 1:\n"
            f"        {call_name}(0)\n"
            f"    else:\n"
            f"        parallelize({call_name}, {workers_expr}, {workers_expr})\n"
        )
    return (
        f"    if {workers_expr} <= 1:\n"
        f"        {call_name}(0)\n"
        f"    else:\n"
        f"        fork_join({call_name}, {workers_expr})\n"
    )


def _needs_c_stage(prob: Problem, sched: Schedule) -> bool:
    if sched.engine == "amx":
        return False
    if prob.storage_dtype == sched.compute_dtype:
        return False
    if sched.stage_c_f32 or sched.pk > 1 or sched.pack_a == "widen_shared":
        return True
    if sched.kc < prob.k and sched.loop_order in (
        "nc_kc_mc",
        "kc_mc_nc",
        "mc_kc_nc",
        "grid2d_col",
        "grid2d_rowblock",
    ):
        return True
    return False


def _compute_pfl(hw: HardwareSpec, prob: Problem, sched: Schedule) -> int:
    if not sched.sw_prefetch_b or sched.pack_b != "per_worker_panel" or sched.pk > 1:
        return 0
    if prob.storage_dtype != sched.compute_dtype:
        return 0
    if prob.m <= 0 or prob.n <= 0 or prob.k <= 0:
        return 0
    nr = max(1, sched.effective_nr(hw))
    mr = max(1, sched.mr)
    kc = min(prob.k, max(1, sched.kc))
    nc = min(prob.n, max(nr, sched.nc))
    se = prob.storage_dtype.bytes
    row_lines = max(1, (nc * se + 63) // 64)
    full_calls = max(1, (prob.m // mr) * ((nc + nr - 1) // nr))
    steps = max(1, kc // max(1, sched.ku))
    pfl = (kc * row_lines + full_calls * steps - 1) // (full_calls * steps)
    return max(1, min(8, pfl))


def _zero_c_check(sdt: str) -> str:
    return (
        f"    var m = a.rows\n"
        f"    var n = b.cols\n"
        f"    var k = a.cols\n"
        f"    if m == 0 or n == 0:\n"
        f"        return\n"
        f"    var c_ptr = c.data.unsafe_ptr()\n"
        f"    var a_ptr = a.data.unsafe_ptr()\n"
        f"    var b_ptr = b.data.unsafe_ptr()\n"
        f"    if k == 0:\n"
        f"        for i in range(m * n):\n"
        f"            c_ptr[unsafe_offset=i] = Scalar[{sdt}](0)\n"
        f"        return\n"
    )


def _emit_rowdot(hw: HardwareSpec, prob: Problem, sched: Schedule, fn_name: str) -> str:
    sdt = _MOJO_DTYPE[prob.storage_dtype]
    cdt = _MOJO_DTYPE[sched.compute_dtype]
    r_val = sched.mr
    nc_val = sched.nr_full_vecs
    ku_val = sched.ku
    nw_cap = max(1, sched.active_workers())
    transpose = prob.n > 1 or sched.pack_b == "transpose_cols"

    lines = [
        f"def {fn_name}(mut c: Matrix[{sdt}], a: Matrix[{sdt}], b: Matrix[{sdt}], mut ws: Workspace):",
        _zero_c_check(sdt).rstrip("\n"),
        f"    comptime SDT = {sdt}",
        f"    comptime CDT = {cdt}",
        f"    comptime R = {r_val}",
        f"    comptime NC = {nc_val}",
        f"    comptime KU = {ku_val}",
        f"    var groups = (m + R - 1) // R",
        f"    var nw = min({nw_cap}, groups)",
    ]
    if not transpose:
        lines += [
            "    def worker(wid: Int) {mut c_ptr, imm a_ptr, imm b_ptr, imm m, imm n, imm k, imm groups, imm nw}:",
            "        var g0 = (wid * groups) // nw",
            "        var g1 = ((wid + 1) * groups) // nw",
            "        for g in range(g0, g1):",
            "            var i0 = g * R",
            "            var rows = min(R, m - i0)",
            "            rowdot_tile[CDT, SDT, SDT, SDT, R, NC, KU](",
            "                c_ptr.unsafe_offset(i0 * n), n, a_ptr.unsafe_offset(i0 * k), k, b_ptr, k, k, rows",
            "            )",
            _launch_block(sched.launcher, "worker", "nw").rstrip("\n"),
        ]
    else:
        lines += [
            "    var bt_elems = NC * k",
            "    var scratch = ws.reserve(bt_elems * size_of[Scalar[SDT]]() + 128)",
            "    var bt = scratch.unsafe_bitcast[Scalar[SDT]]()",
            "    var phase = scratch.unsafe_offset((bt_elems * size_of[Scalar[SDT]]() + 63) // 64 * 64).unsafe_bitcast[Int]()",
            "    phase[unsafe_offset=0] = 0",
            "    var ph0_w = min(nw, max(1, k // 256))",
            "    def run_phase(wid: Int) {mut c_ptr, mut bt, imm a_ptr, imm b_ptr, imm phase, imm m, imm n, imm k, imm groups, imm nw, imm ph0_w}:",
            "        if phase[unsafe_offset=0] == 0:",
            "            var p0 = (wid * k) // ph0_w",
            "            var p1 = ((wid + 1) * k) // ph0_w",
            "            for p in range(p0, p1):",
            "                var row = b_ptr.unsafe_offset(p * n)",
            "                for j in range(min(n, NC)):",
            "                    bt[unsafe_offset = j * k + p] = row[unsafe_offset=j]",
            "            return",
            "        var g0 = (wid * groups) // nw",
            "        var g1 = ((wid + 1) * groups) // nw",
            "        for g in range(g0, g1):",
            "            var i0 = g * R",
            "            var rows = min(R, m - i0)",
            "            rowdot_tile[CDT, SDT, SDT, SDT, R, NC, KU](",
            "                c_ptr.unsafe_offset(i0 * n), n, a_ptr.unsafe_offset(i0 * k), k, bt, k, k, rows",
            "            )",
            _launch_block(sched.launcher, "run_phase", "ph0_w").rstrip("\n"),
            "    phase[unsafe_offset=0] = 1",
            _launch_block(sched.launcher, "run_phase", "nw").rstrip("\n"),
        ]
    return "\n".join(lines) + "\n"


def _emit_packed(hw: HardwareSpec, prob: Problem, sched: Schedule, fn_name: str) -> str:
    """Emit nc_kc_mc (a_panel_major or b_panel_major, optional shared A, PFL, k-split)."""
    sdt = _MOJO_DTYPE[prob.storage_dtype]
    cdt = _MOJO_DTYPE[sched.compute_dtype]
    mr = sched.mr
    nv = sched.nr_full_vecs
    nh = sched.nr_half_vecs
    ku = sched.ku
    kc_val = max(1, sched.kc)
    nc_val = max(1, sched.nc)
    shared_a = sched.pack_a in ("shared", "widen_shared")
    pack_a_any = sched.pack_a != "none"
    b_panel_major = sched.sweep_order == "b_panel_major"
    stage_c = _needs_c_stage(prob, sched)
    ct_str = cdt if stage_c else sdt
    pfl = _compute_pfl(hw, prob, sched)
    pn_cap = max(1, sched.pn)
    pk_cap = max(1, sched.pk)

    if pk_cap > 1:
        return _emit_packed_ksplit(prob, sched, fn_name)

    lines = [
        f"def {fn_name}(mut c: Matrix[{sdt}], a: Matrix[{sdt}], b: Matrix[{sdt}], mut ws: Workspace):",
        _zero_c_check(sdt).rstrip("\n"),
        f"    comptime SDT = {sdt}",
        f"    comptime CDT = {cdt}",
        f"    comptime CT = {ct_str}",
        f"    comptime W = simd_width_of[CDT]()",
        f"    comptime NR = {nv} * W + {nh} * (W // 2)",
        f"    comptime MR = {mr}",
        f"    comptime NV = {nv}",
        f"    comptime NH = {nh}",
        f"    comptime KU = {ku}",
        f"    comptime PFL = {pfl}",
        f"    comptime KC = {kc_val}",
        f"    comptime ES_CDT = size_of[Scalar[CDT]]()",
        f"    comptime ES_CT = size_of[Scalar[CT]]()",
        f"    var nc = max(NR, (({nc_val} + NR - 1) // NR) * NR)",
        "    var jt = (n + nc - 1) // nc",
        f"    var nw = min({pn_cap}, jt)",
        "    var pan_per_chunk = (min(nc, n) + NR - 1) // NR",
        "    var kc_eff = min(KC, k)",
    ]
    pw_a = pack_a_any and not shared_a
    if shared_a or pw_a:
        lines.append("    var n_mp = (m + MR - 1) // MR")
    if shared_a:
        lines.append("    var ap_elems = ((n_mp * MR * k * ES_CDT + 63) // 64) * 64 // ES_CDT")
    elif pw_a:
        lines += [
            "    var ap_per_w = ((n_mp * MR * kc_eff * ES_CDT + 63) // 64) * 64 // ES_CDT",
            "    var ap_elems = nw * ap_per_w",
        ]
    else:
        lines.append("    var ap_elems = 0")
    lines += [
        "    var slab_elems = ((kc_eff * pan_per_chunk * NR * ES_CDT + 63) // 64) * 64 // ES_CDT",
        "    var b_total_bytes = (ap_elems + nw * slab_elems) * ES_CDT",
    ]
    if stage_c:
        lines += [
            "    var c_stage_bytes = ((m * n * ES_CT + 63) // 64) * 64",
            "    var total_bytes = b_total_bytes + c_stage_bytes + 128",
        ]
    else:
        if shared_a:
            lines.append("    var c_stage_bytes = 0")
        lines.append("    var total_bytes = b_total_bytes + 128")
    lines += [
        "    var scratch = ws.reserve(total_bytes)",
        "    var ap_base = scratch.unsafe_bitcast[Scalar[CDT]]()",
        "    var bp_base = ap_base.unsafe_offset(ap_elems)",
    ]
    if stage_c:
        lines.append("    var c_work = scratch.unsafe_offset(b_total_bytes).unsafe_bitcast[Scalar[CT]]()")
    else:
        lines.append("    var c_work = c_ptr")
    if shared_a:
        lines += [
            "    var phase = scratch.unsafe_offset(b_total_bytes + c_stage_bytes).unsafe_bitcast[Int]()",
            "    phase[unsafe_offset=0] = 0",
        ]

    caps = ["mut c_ptr", "mut c_work"] if stage_c else ["mut c_work"]
    caps.extend(["mut ap_base", "mut bp_base", "imm a_ptr", "imm b_ptr"])
    if shared_a:
        caps.append("imm phase")
    caps.extend(["imm m", "imm n", "imm k", "imm nc", "imm jt", "imm nw", "imm slab_elems"])
    if shared_a or pw_a:
        caps.append("imm n_mp")
    if pw_a:
        caps.append("imm ap_per_w")
    lines.append(f"    def run_phase(wid: Int) {{{', '.join(caps)}}}:")

    if shared_a:
        lines += [
            "        if phase[unsafe_offset=0] == 0:",
            "            var ip0 = wid * n_mp // nw",
            "            var ip1 = (wid + 1) * n_mp // nw",
            "            var pc = 0",
            "            while pc < k:",
            "                var kcur = min(KC, k - pc)",
            "                for ip in range(ip0, ip1):",
            "                    var rows = min(MR, m - ip * MR)",
            "                    var dst = ap_base.unsafe_offset(pc * n_mp * MR + ip * kcur * MR)",
            "                    pack_a_panel[SDT, CDT, MR](a_ptr.unsafe_offset(ip * MR * k + pc), k, dst, rows, kcur)",
            "                pc += KC",
            "            return",
        ]

    lines.append("        var bp = bp_base.unsafe_offset(wid * slab_elems)")
    if pw_a:
        lines.append("        var ap_w = ap_base.unsafe_offset(wid * ap_per_w)")
    lines += [
        "        var jt0 = wid * jt // nw",
        "        var jt1 = (wid + 1) * jt // nw",
    ]

    def emit_tile_call(indent: str) -> list[str]:
        out: list[str] = []
        a_expr = (
            "ap_base.unsafe_offset(pc * n_mp * MR + (ir // MR) * kcur * MR), 1, MR"
            if shared_a
            else ("ap_w.unsafe_offset((ir // MR) * kcur * MR), 1, MR" if pack_a_any else "a_ptr.unsafe_offset(ir * k + pc), k, 1")
        )
        sd_a_t = "CDT" if pack_a_any else "SDT"
        out.append(f"{indent}var rows = min(MR, m - ir)")
        out.append(f"{indent}var cols = min(NR, ncur - jp * NR)")
        out.append(f"{indent}var dst = c_work.unsafe_offset(ir * n + jc + jp * NR)")
        out.append(f"{indent}var bpan = bp.unsafe_offset(jp * kcur * NR)")
        if pfl > 0:
            out.append(f"{indent}if rows == MR:")
            out.append(f"{indent}    var qq = call - (full_calls - pf_need)")
            out.append(f"{indent}    call += 1")
            out.append(f"{indent}    if qq >= 0:")
            out.append(
                f"{indent}        var pf_ptr = pf_src.unsafe_offset((qq // pf_groups) * steps * n + (qq % pf_groups) * PFL * (64 // size_of[Scalar[CDT]]()))"
            )
            out.append(f"{indent}        if cols == NR:")
            out.append(
                f"{indent}            tile_mul_pf_full[CDT, CT, {sd_a_t}, CDT, MR, NV, NH, KU, PFL](dst, n, {a_expr}, bpan, NR, kcur, NR, acc, pf_ptr, n)"
            )
            out.append(f"{indent}        else:")
            out.append(
                f"{indent}            tile_mul_pf[CDT, CT, {sd_a_t}, CDT, MR, NV, NH, KU, PFL](dst, n, {a_expr}, bpan, NR, kcur, cols, acc, pf_ptr, n)"
            )
            out.append(f"{indent}    else:")
            out.append(f"{indent}        if cols == NR:")
            out.append(
                f"{indent}            tile_mul_full[CDT, CT, {sd_a_t}, CDT, MR, NV, NH, KU](dst, n, {a_expr}, bpan, NR, kcur, NR, acc)"
            )
            out.append(f"{indent}        else:")
            out.append(
                f"{indent}            tile_mul[CDT, CT, {sd_a_t}, CDT, MR, NV, NH, KU](dst, n, {a_expr}, bpan, NR, kcur, cols, acc)"
            )
            out.append(f"{indent}else:")
            out.append(
                f"{indent}    tile_rows[CDT, CT, {sd_a_t}, CDT, MR, NV, NH, KU](rows, dst, n, {a_expr}, bpan, NR, kcur, cols, acc)"
            )
        else:
            out.append(f"{indent}if rows == MR and cols == NR:")
            out.append(
                f"{indent}    tile_mul_full[CDT, CT, {sd_a_t}, CDT, MR, NV, NH, KU](dst, n, {a_expr}, bpan, NR, kcur, NR, acc)"
            )
            out.append(f"{indent}elif rows == MR:")
            out.append(
                f"{indent}    tile_mul[CDT, CT, {sd_a_t}, CDT, MR, NV, NH, KU](dst, n, {a_expr}, bpan, NR, kcur, cols, acc)"
            )
            out.append(f"{indent}else:")
            out.append(
                f"{indent}    tile_rows[CDT, CT, {sd_a_t}, CDT, MR, NV, NH, KU](rows, dst, n, {a_expr}, bpan, NR, kcur, cols, acc)"
            )
        return out

    def emit_sweep(indent: str) -> list[str]:
        if b_panel_major:
            return [
                f"{indent}for jp in range(npan):",
                f"{indent}    var ir = 0",
                f"{indent}    while ir < m:",
                *emit_tile_call(indent + "        "),
                f"{indent}        ir += MR",
            ]
        return [
            f"{indent}var ir = 0",
            f"{indent}while ir < m:",
            f"{indent}    for jp in range(npan):",
            *emit_tile_call(indent + "        "),
            f"{indent}    ir += MR",
        ]

    if pw_a:
        lines += [
            "        var pc = 0",
            "        while pc < k:",
            "            var kcur = min(KC, k - pc)",
            "            for ip in range(n_mp):",
            "                var rows = min(MR, m - ip * MR)",
            "                pack_a_panel[SDT, CDT, MR](a_ptr.unsafe_offset(ip * MR * k + pc), k, ap_w.unsafe_offset(ip * kcur * MR), rows, kcur)",
            "            var acc = pc > 0",
            "            for t in range(jt0, jt1):",
            "                var jc = t * nc",
            "                var ncur = min(nc, n - jc)",
            "                var npan = (ncur + NR - 1) // NR",
            "                pack_b_slab[SDT, CDT, NV, NH](b_ptr.unsafe_offset(pc * n + jc), n, bp, kcur, ncur, kcur)",
        ]
        if pfl > 0:
            lines += [
                "                var pf_src = b_ptr",
                "                var pf_groups = 1",
                "                var pf_need = 0",
                "                var steps = max(1, kcur // KU)",
                "                var full_calls = (m // MR) * npan",
                "                var pc_n = pc",
                "                var t_n = t + 1",
                "                if t_n >= jt1:",
                "                    pc_n = pc + KC",
                "                    t_n = jt0",
                "                if pc_n < k and t_n < jt1 and full_calls > 0:",
                "                    var jc_n = t_n * nc",
                "                    pf_src = b_ptr.unsafe_offset(pc_n * n + jc_n)",
                "                    var pf_kn = min(KC, k - pc_n)",
                "                    var lead = Int(pf_src) % 64",
                "                    var row_lines = (lead + min(nc, n - jc_n) * size_of[Scalar[SDT]]() + 63) // 64",
                "                    pf_groups = (row_lines + PFL - 1) // PFL",
                "                    var segs = (pf_kn + steps - 1) // steps",
                "                    pf_need = min(full_calls, segs * pf_groups)",
                "                var call = 0",
            ]
        lines.extend(emit_sweep("                "))
        lines.append("            pc += KC")
    else:
        lines += [
            "        for t in range(jt0, jt1):",
            "            var jc = t * nc",
            "            var ncur = min(nc, n - jc)",
            "            var npan = (ncur + NR - 1) // NR",
            "            var pc = 0",
            "            while pc < k:",
            "                var kcur = min(KC, k - pc)",
            "                pack_b_slab[SDT, CDT, NV, NH](b_ptr.unsafe_offset(pc * n + jc), n, bp, kcur, ncur, kcur)",
        ]
        if pfl > 0:
            lines += [
                "                var pf_src = b_ptr",
                "                var pf_groups = 1",
                "                var pf_need = 0",
                "                var steps = max(1, kcur // KU)",
                "                var full_calls = (m // MR) * npan",
                "                var pc_n = pc + KC",
                "                var t_n = t",
                "                if pc_n >= k:",
                "                    pc_n = 0",
                "                    t_n = t + 1",
                "                if t_n < jt1 and full_calls > 0:",
                "                    var jc_n = t_n * nc",
                "                    pf_src = b_ptr.unsafe_offset(pc_n * n + jc_n)",
                "                    var pf_kn = min(KC, k - pc_n)",
                "                    var lead = Int(pf_src) % 64",
                "                    var row_lines = (lead + min(nc, n - jc_n) * size_of[Scalar[SDT]]() + 63) // 64",
                "                    pf_groups = (row_lines + PFL - 1) // PFL",
                "                    var segs = (pf_kn + steps - 1) // steps",
                "                    pf_need = min(full_calls, segs * pf_groups)",
                "                var call = 0",
            ]
        lines.append("                var acc = pc > 0")
        lines.extend(emit_sweep("                "))
        lines.append("                pc += KC")

    if stage_c:
        lines += [
            "        var j_lo = jt0 * nc",
            "        var j_hi = min(n, jt1 * nc)",
            "        for i in range(m):",
            "            var src_row = c_work.unsafe_offset(i * n)",
            "            var dst_row = c_ptr.unsafe_offset(i * n)",
            "            var j = j_lo",
            "            while j + W <= j_hi:",
            "                dst_row.unsafe_store(offset=j, val=src_row.unsafe_load[width=W](offset=j).cast[SDT]())",
            "                j += W",
            "            while j < j_hi:",
            "                dst_row[unsafe_offset=j] = src_row[unsafe_offset=j].cast[SDT]()",
            "                j += 1",
        ]

    if shared_a:
        lines.append(_launch_block(sched.launcher, "run_phase", "nw").rstrip("\n"))
        lines.append("    phase[unsafe_offset=0] = 1")
        lines.append(_launch_block(sched.launcher, "run_phase", "nw").rstrip("\n"))
    else:
        lines.append(_launch_block(sched.launcher, "run_phase", "nw").rstrip("\n"))

    return "\n".join(lines) + "\n"


def _emit_packed_ksplit(prob: Problem, sched: Schedule, fn_name: str) -> str:
    """Emit packed nc_kc_mc with pk > 1 and single-closure reduction."""
    sdt = _MOJO_DTYPE[prob.storage_dtype]
    cdt = _MOJO_DTYPE[sched.compute_dtype]
    mr = sched.mr
    nv = sched.nr_full_vecs
    nh = sched.nr_half_vecs
    ku = sched.ku
    kc_val = max(1, sched.kc)
    nc_val = max(1, sched.nc)
    pk_cap = max(1, sched.pk)
    stage_c = _needs_c_stage(prob, sched)
    pack_a_any = sched.pack_a != "none"
    sd_a_t = "CDT" if pack_a_any else "SDT"

    lines = [
        f"def {fn_name}(mut c: Matrix[{sdt}], a: Matrix[{sdt}], b: Matrix[{sdt}], mut ws: Workspace):",
        _zero_c_check(sdt).rstrip("\n"),
        f"    comptime SDT = {sdt}",
        f"    comptime CDT = {cdt}",
        f"    comptime W = simd_width_of[CDT]()",
        f"    comptime NR = {nv} * W + {nh} * (W // 2)",
        f"    comptime MR = {mr}",
        f"    comptime NV = {nv}",
        f"    comptime NH = {nh}",
        f"    comptime KU = {ku}",
        f"    comptime KC = {kc_val}",
        f"    comptime ES_CDT = size_of[Scalar[CDT]]()",
        f"    var nc = max(NR, (({nc_val} + NR - 1) // NR) * NR)",
        "    var step = max(1, 64 // size_of[Scalar[SDT]]())",
        f"    var ks = max(step, (((k + step - 1) // step + {pk_cap} - 1) // {pk_cap}) * step)",
        "    var nact = max(1, (k + ks - 1) // ks)",
        "    var mn = m * n",
        "    var pan_per_chunk = (min(nc, n) + NR - 1) // NR",
        "    var kc_eff = min(KC, ks)",
    ]
    if pack_a_any:
        lines += [
            "    var n_mp = (m + MR - 1) // MR",
            "    var ap_per = n_mp * MR * kc_eff",
        ]
    else:
        lines.append("    var ap_per = 0")
    lines += [
        "    var bp_per = pan_per_chunk * kc_eff * NR",
        "    var per_w = ((ap_per + bp_per) * ES_CDT + 63) // 64 * 64 // ES_CDT",
        "    var n_planes = nact" if stage_c else "    var n_planes = nact - 1",
        "    var planes_elems = ((max(1, n_planes) * mn * ES_CDT + 63) // 64) * 64 // ES_CDT",
        "    var total_elems = nact * per_w + planes_elems",
        "    var scratch = ws.reserve(total_elems * ES_CDT + 128).unsafe_bitcast[Scalar[CDT]]()",
        "    var parts = scratch.unsafe_offset(nact * per_w)",
        "    var phase = parts.unsafe_offset(planes_elems).unsafe_bitcast[Int]()",
        "    phase[unsafe_offset=0] = 0",
    ]
    job_caps = [
        "mut c_ptr",
        "mut scratch",
        "mut parts",
        "imm a_ptr",
        "imm b_ptr",
        "imm phase",
        "imm m",
        "imm n",
        "imm k",
        "imm ks",
        "imm kc_eff",
        "imm nc",
        "imm nact",
        "imm mn",
        "imm per_w",
        "imm ap_per",
    ]
    if pack_a_any:
        job_caps.append("imm n_mp")
    lines += [
        f"    def job(wid: Int) {{{', '.join(job_caps)}}}:",
        "        if phase[unsafe_offset=0] == 0:",
        "            var k0 = min(k, wid * ks)",
        "            var k1 = min(k, k0 + ks)",
        "            if k0 >= k1:",
        "                return",
        "            var ap_w = scratch.unsafe_offset(wid * per_w)",
        "            var bp_w = ap_w.unsafe_offset(ap_per)",
    ]
    if not stage_c:
        lines.append("            var write_direct_c = wid == 0")
    lines += [
        "            var jc = 0",
        "            while jc < n:",
        "                var ncur = min(nc, n - jc)",
        "                var npan = (ncur + NR - 1) // NR",
        "                var pc = k0",
        "                var first = True",
        "                while pc < k1:",
        "                    var kcur = min(kc_eff, k1 - pc)",
        "                    pack_b_slab[SDT, CDT, NV, NH](b_ptr.unsafe_offset(pc * n + jc), n, bp_w, kcur, ncur, kcur)",
    ]
    if pack_a_any:
        lines += [
            "                    for ip in range(n_mp):",
            "                        var rows = min(MR, m - ip * MR)",
            "                        pack_a_panel[SDT, CDT, MR](a_ptr.unsafe_offset(ip * MR * k + pc), k, ap_w.unsafe_offset(ip * kcur * MR), rows, kcur)",
        ]
    a_arg = "ap_w.unsafe_offset((ir // MR) * kcur * MR), 1, MR" if pack_a_any else "a_ptr.unsafe_offset(ir * k + pc), k, 1"
    lines += [
        "                    var acc = not first",
        "                    var ir = 0",
        "                    while ir < m:",
        "                        var rows = min(MR, m - ir)",
        "                        for jp in range(npan):",
        "                            var cols = min(NR, ncur - jp * NR)",
        "                            var bpan = bp_w.unsafe_offset(jp * kcur * NR)",
    ]
    if stage_c:
        lines += [
            "                            var plane_off = wid * mn",
            "                            var dst_p = parts.unsafe_offset(plane_off + ir * n + jc + jp * NR)",
            "                            if rows == MR and cols == NR:",
            f"                                tile_mul_full[CDT, CDT, {sd_a_t}, CDT, MR, NV, NH, KU](dst_p, n, {a_arg}, bpan, NR, kcur, NR, acc)",
            "                            elif rows == MR:",
            f"                                tile_mul[CDT, CDT, {sd_a_t}, CDT, MR, NV, NH, KU](dst_p, n, {a_arg}, bpan, NR, kcur, cols, acc)",
            "                            else:",
            f"                                tile_rows[CDT, CDT, {sd_a_t}, CDT, MR, NV, NH, KU](rows, dst_p, n, {a_arg}, bpan, NR, kcur, cols, acc)",
        ]
    else:
        lines += [
            "                            if write_direct_c:",
            "                                var dst_c = c_ptr.unsafe_offset(ir * n + jc + jp * NR)",
            "                                if rows == MR and cols == NR:",
            f"                                    tile_mul_full[CDT, SDT, {sd_a_t}, CDT, MR, NV, NH, KU](dst_c, n, {a_arg}, bpan, NR, kcur, NR, acc)",
            "                                elif rows == MR:",
            f"                                    tile_mul[CDT, SDT, {sd_a_t}, CDT, MR, NV, NH, KU](dst_c, n, {a_arg}, bpan, NR, kcur, cols, acc)",
            "                                else:",
            f"                                    tile_rows[CDT, SDT, {sd_a_t}, CDT, MR, NV, NH, KU](rows, dst_c, n, {a_arg}, bpan, NR, kcur, cols, acc)",
            "                            else:",
            "                                var plane_off = (wid - 1) * mn",
            "                                var dst_p = parts.unsafe_offset(plane_off + ir * n + jc + jp * NR)",
            "                                if rows == MR and cols == NR:",
            f"                                    tile_mul_full[CDT, CDT, {sd_a_t}, CDT, MR, NV, NH, KU](dst_p, n, {a_arg}, bpan, NR, kcur, NR, acc)",
            "                                elif rows == MR:",
            f"                                    tile_mul[CDT, CDT, {sd_a_t}, CDT, MR, NV, NH, KU](dst_p, n, {a_arg}, bpan, NR, kcur, cols, acc)",
            "                                else:",
            f"                                    tile_rows[CDT, CDT, {sd_a_t}, CDT, MR, NV, NH, KU](rows, dst_p, n, {a_arg}, bpan, NR, kcur, cols, acc)",
        ]
    lines += [
        "                        ir += MR",
        "                    pc += kc_eff",
        "                    first = False",
        "                jc += nc",
        "            return",
        "        var lo = (wid * mn) // nact",
        "        var hi = ((wid + 1) * mn) // nact",
    ]
    if stage_c:
        lines += [
            "        for idx in range(lo, hi):",
            "            var s = parts[unsafe_offset=idx]",
            "            for w in range(1, nact):",
            "                s += parts[unsafe_offset = w * mn + idx]",
            "            c_ptr[unsafe_offset=idx] = s.cast[SDT]()",
        ]
    else:
        lines += [
            "        for idx in range(lo, hi):",
            "            var s = c_ptr[unsafe_offset=idx].cast[CDT]()",
            "            for p in range(1, nact):",
            "                s += parts[unsafe_offset = (p - 1) * mn + idx]",
            "            c_ptr[unsafe_offset=idx] = s.cast[SDT]()",
        ]
    launch_many = (
        "        parallelize(job, nact, nact)"
        if sched.launcher == "parallelize"
        else ("        job(0)" if sched.launcher == "serial" else "        fork_join(job, nact)")
    )
    lines += [
        "    if nact == 1:",
        "        job(0)",
    ]
    if stage_c:
        lines += [
            "        phase[unsafe_offset=0] = 1",
            "        job(0)",
        ]
    lines += [
        "    else:",
        launch_many,
        "        phase[unsafe_offset=0] = 1",
        launch_many,
    ]
    return "\n".join(lines) + "\n"


def _emit_grid2d(hw: HardwareSpec, prob: Problem, sched: Schedule, fn_name: str) -> str:
    """Emit grid2d_col or grid2d_rowblock schedule."""
    sdt = _MOJO_DTYPE[prob.storage_dtype]
    cdt = _MOJO_DTYPE[sched.compute_dtype]
    mr = sched.mr
    nv = sched.nr_full_vecs
    nh = sched.nr_half_vecs
    ku = sched.ku
    kc_val = max(1, sched.kc)
    nc_val = max(1, sched.nc)
    rowblock = sched.loop_order == "grid2d_rowblock"
    pack_a = sched.pack_a == "per_worker"
    stage_c = _needs_c_stage(prob, sched)
    ct_str = cdt if stage_c else sdt
    nw_cap = max(1, sched.active_workers())

    lines = [
        f"def {fn_name}(mut c: Matrix[{sdt}], a: Matrix[{sdt}], b: Matrix[{sdt}], mut ws: Workspace):",
        _zero_c_check(sdt).rstrip("\n"),
        f"    comptime SDT = {sdt}",
        f"    comptime CDT = {cdt}",
        f"    comptime CT = {ct_str}",
        f"    comptime W = simd_width_of[CDT]()",
        f"    comptime NR = {nv} * W + {nh} * (W // 2)",
        f"    comptime MR = {mr}",
        f"    comptime NV = {nv}",
        f"    comptime NH = {nh}",
        f"    comptime KU = {ku}",
        f"    comptime KC = {kc_val}",
        f"    comptime MB = {max(1, sched.mc // mr)}",
        f"    comptime ES_CDT = size_of[Scalar[CDT]]()",
        f"    comptime ES_CT = size_of[Scalar[CT]]()",
        "    var num_mp = (m + MR - 1) // MR",
        "    var num_np = (n + NR - 1) // NR",
        "    var total = num_mp * num_np",
        f"    var nw = min({nw_cap}, total)",
        "    var grp = 1" if not rowblock else f"    var grp = max(1, ({nc_val} + NR - 1) // NR)",
        "    var kc_eff = min(KC, k)",
        "    var b_per_w = ((grp * kc_eff * NR * ES_CDT + 63) // 64) * 64 // ES_CDT",
        (
            "    var a_per_w = ((("
            + ("MB * " if rowblock else "")
            + "MR * kc_eff * ES_CDT + 63) // 64) * 64 // ES_CDT)"
            if pack_a
            else "    var a_per_w = 0"
        ),
        "    var per_w = b_per_w + a_per_w",
        "    var work_bytes = nw * per_w * ES_CDT",
    ]
    if stage_c:
        lines += [
            "    var c_stage_bytes = ((m * n * ES_CT + 63) // 64) * 64",
            "    var scratch = ws.reserve(work_bytes + c_stage_bytes + 128)",
            "    var work_buf = scratch.unsafe_bitcast[Scalar[CDT]]()",
            "    var c_work = scratch.unsafe_offset(work_bytes).unsafe_bitcast[Scalar[CT]]()",
            "    var phase = scratch.unsafe_offset(work_bytes + c_stage_bytes).unsafe_bitcast[Int]()",
            "    phase[unsafe_offset=0] = 0",
        ]
    else:
        lines += [
            "    var scratch = ws.reserve(work_bytes + 64)",
            "    var work_buf = scratch.unsafe_bitcast[Scalar[CDT]]()",
            "    var c_work = c_ptr",
        ]

    sd_a_t = "CDT" if pack_a else "SDT"
    g_caps = ["mut c_ptr", "mut c_work"] if stage_c else ["mut c_work"]
    g_caps += ["mut work_buf", "imm a_ptr", "imm b_ptr", "imm m", "imm n", "imm k", "imm num_mp", "imm total", "imm nw", "imm grp", "imm kc_eff", "imm per_w"]
    if pack_a:
        g_caps.append("imm b_per_w")
    if stage_c:
        g_caps.append("imm phase")
    lines.append(f"    def run_phase(wid: Int) {{{', '.join(g_caps)}}}:")
    if stage_c:
        lines += [
            "        if phase[unsafe_offset=0] == 1:",
            "            var tot = m * n",
            "            var lo = (wid * tot) // nw",
            "            var hi = ((wid + 1) * tot) // nw",
            "            for idx in range(lo, hi):",
            "                c_ptr[unsafe_offset=idx] = c_work[unsafe_offset=idx].cast[SDT]()",
            "            return",
        ]
    lines += [
        "        var t0 = wid * total // nw",
        "        var t1 = (wid + 1) * total // nw",
        "        if t0 >= t1:",
        "            return",
        "        var cp_lo = t0 // num_mp",
        "        var cp_hi = (t1 - 1) // num_mp + 1",
        "        var bp = work_buf.unsafe_offset(wid * per_w)",
    ]
    if pack_a:
        lines.append("        var ap = bp.unsafe_offset(b_per_w)")
    lines += [
        "        var g0 = cp_lo",
        "        while g0 < cp_hi:",
        "            var g1 = min(cp_hi, g0 + grp)",
        "            var g_cols = min((g1 - g0) * NR, n - g0 * NR)",
        "            var pc = 0",
        "            while pc < k:",
        "                var kcur = min(kc_eff, k - pc)",
        "                var acc = pc > 0",
        "                pack_b_slab[SDT, CDT, NV, NH](b_ptr.unsafe_offset(pc * n + g0 * NR), n, bp, kcur, g_cols, kcur)",
    ]
    if rowblock:
        lines += [
            "                var gr = 0",
            "                while gr < num_mp:",
            "                    var gr_end = min(num_mp, gr + MB)",
        ]
        if pack_a:
            lines += [
                "                    for rp in range(gr, gr_end):",
                "                        var ir = rp * MR",
                "                        var rows = min(MR, m - ir)",
                "                        pack_a_panel[SDT, CDT, MR](a_ptr.unsafe_offset(ir * k + pc), k, ap.unsafe_offset((rp - gr) * kcur * MR), rows, kcur)",
            ]
            a_arg = "ap.unsafe_offset((rp - gr) * kcur * MR), 1, MR"
        else:
            a_arg = "a_ptr.unsafe_offset(ir * k + pc), k, 1"
        lines += [
            "                    for cp in range(g0, g1):",
            "                        var jc = cp * NR",
            "                        var cols = min(NR, n - jc)",
            "                        var bpan = bp.unsafe_offset((cp - g0) * kcur * NR)",
            "                        for rp in range(gr, gr_end):",
            "                            var idx = cp * num_mp + rp",
            "                            if idx < t0 or idx >= t1:",
            "                                continue",
            "                            var ir = rp * MR",
            "                            var rows = min(MR, m - ir)",
            "                            var dst = c_work.unsafe_offset(ir * n + jc)",
            "                            if rows == MR and cols == NR:",
            f"                                tile_mul_full[CDT, CT, {sd_a_t}, CDT, MR, NV, NH, KU](dst, n, {a_arg}, bpan, NR, kcur, NR, acc)",
            "                            elif rows == MR:",
            f"                                tile_mul[CDT, CT, {sd_a_t}, CDT, MR, NV, NH, KU](dst, n, {a_arg}, bpan, NR, kcur, cols, acc)",
            "                            else:",
            f"                                tile_rows[CDT, CT, {sd_a_t}, CDT, MR, NV, NH, KU](rows, dst, n, {a_arg}, bpan, NR, kcur, cols, acc)",
            "                    gr += MB",
        ]
    else:
        lines += [
            "                for cp in range(g0, g1):",
            "                    var jc = cp * NR",
            "                    var cols = min(NR, n - jc)",
            "                    var bpan = bp.unsafe_offset((cp - g0) * kcur * NR)",
            "                    for rp in range(num_mp):",
            "                        var idx = cp * num_mp + rp",
            "                        if idx < t0 or idx >= t1:",
            "                            continue",
            "                        var ir = rp * MR",
            "                        var rows = min(MR, m - ir)",
            "                        var dst = c_work.unsafe_offset(ir * n + jc)",
        ]
        if pack_a:
            lines.append(
                "                        pack_a_panel[SDT, CDT, MR](a_ptr.unsafe_offset(ir * k + pc), k, ap, rows, kcur)"
            )
            a_arg = "ap, 1, MR"
        else:
            a_arg = "a_ptr.unsafe_offset(ir * k + pc), k, 1"
        lines += [
            "                        if rows == MR and cols == NR:",
            f"                            tile_mul_full[CDT, CT, {sd_a_t}, CDT, MR, NV, NH, KU](dst, n, {a_arg}, bpan, NR, kcur, NR, acc)",
            "                        elif rows == MR:",
            f"                            tile_mul[CDT, CT, {sd_a_t}, CDT, MR, NV, NH, KU](dst, n, {a_arg}, bpan, NR, kcur, cols, acc)",
            "                        else:",
            f"                            tile_rows[CDT, CT, {sd_a_t}, CDT, MR, NV, NH, KU](rows, dst, n, {a_arg}, bpan, NR, kcur, cols, acc)",
        ]
    lines += [
        "                pc += kc_eff",
        "            g0 = g1",
        _launch_block(sched.launcher, "run_phase", "nw").rstrip("\n"),
    ]
    if stage_c:
        lines += [
            "    phase[unsafe_offset=0] = 1",
            _launch_block(sched.launcher, "run_phase", "nw").rstrip("\n"),
        ]
    return "\n".join(lines) + "\n"


def _emit_mc_kc_nc(hw: HardwareSpec, prob: Problem, sched: Schedule, fn_name: str) -> str:
    """Emit M-split/serial nopack, shared_all B, or widened pre-packed paths."""
    sdt = _MOJO_DTYPE[prob.storage_dtype]
    cdt = _MOJO_DTYPE[sched.compute_dtype]
    mr = sched.mr
    nv = sched.nr_full_vecs
    nh = sched.nr_half_vecs
    ku = sched.ku
    kc_val = max(1, sched.kc)
    pm_cap = max(1, sched.pm)
    shared_a = sched.pack_a == "widen_shared"
    pw_a = sched.pack_a == "widen_per_worker"
    shared_b = sched.pack_b in ("shared_all", "widen_shared")
    pw_b = sched.pack_b == "widen_per_worker"
    needs_pw = pw_a or pw_b
    needs_phase0 = shared_a or shared_b
    stage_c = _needs_c_stage(prob, sched)
    needs_phase = needs_phase0 or stage_c
    ct_str = cdt if stage_c else sdt
    sd_a_t = cdt if (shared_a or pw_a) else sdt
    sd_b_t = cdt if (shared_b or pw_b) else sdt

    lines = [
        f"def {fn_name}(mut c: Matrix[{sdt}], a: Matrix[{sdt}], b: Matrix[{sdt}], mut ws: Workspace):",
        _zero_c_check(sdt).rstrip("\n"),
        f"    comptime SDT = {sdt}",
        f"    comptime CDT = {cdt}",
        f"    comptime CT = {ct_str}",
        f"    comptime W = simd_width_of[CDT]()",
        f"    comptime NR = {nv} * W + {nh} * (W // 2)",
        f"    comptime MR = {mr}",
        f"    comptime NV = {nv}",
        f"    comptime NH = {nh}",
        f"    comptime KU = {ku}",
        f"    comptime KC = {kc_val}",
        "    comptime ES_CDT = size_of[Scalar[CDT]]()",
        "    comptime ES_CT = size_of[Scalar[CT]]()",
        "    var n_mp = (m + MR - 1) // MR",
        f"    var nw = min({pm_cap}, n_mp)",
    ]
    if shared_b or pw_b:
        lines.append("    var npan = (n + NR - 1) // NR")
    if needs_pw:
        lines.append("    var kc_eff = min(KC, k)")

    ap_all_expr = "(((m * k * ES_CDT + 63) // 64) * 64 // ES_CDT)" if shared_a else "0"
    bp_all_expr = "(((npan * k * NR * ES_CDT + 63) // 64) * 64 // ES_CDT)" if shared_b else "0"
    ap_w_expr = "(((MR * kc_eff * ES_CDT + 63) // 64) * 64 // ES_CDT)" if pw_a else "0"
    bp_w_expr = "(((npan * kc_eff * NR * ES_CDT + 63) // 64) * 64 // ES_CDT)" if pw_b else "0"

    needs_scratch = needs_phase0 or needs_pw or stage_c
    if needs_scratch:
        lines += [
            f"    var ap_all_elems = {ap_all_expr}",
            f"    var bp_all_elems = {bp_all_expr}",
            f"    var ap_w = {ap_w_expr}",
            f"    var bp_w = {bp_w_expr}",
            "    var per_w = ap_w + bp_w",
            "    var buf_bytes = (ap_all_elems + bp_all_elems + nw * per_w) * ES_CDT",
            "    var c_stage_bytes = (((m * n * ES_CT + 63) // 64) * 64)" if stage_c else "    var c_stage_bytes = 0",
            "    var scratch = ws.reserve(max(64, buf_bytes + c_stage_bytes + 128))",
        ]
        if shared_a:
            lines.append("    var ap_all = scratch.unsafe_bitcast[Scalar[CDT]]()")
        if shared_b:
            lines.append("    var bp_all = scratch.unsafe_bitcast[Scalar[CDT]]().unsafe_offset(ap_all_elems)")
        if needs_pw:
            lines.append("    var work_buf = scratch.unsafe_bitcast[Scalar[CDT]]().unsafe_offset(ap_all_elems + bp_all_elems)")
        if stage_c:
            lines.append("    var c_work = scratch.unsafe_offset(buf_bytes).unsafe_bitcast[Scalar[CT]]()")
        else:
            lines.append("    var c_work = c_ptr")
        if needs_phase:
            lines.append("    var phase = scratch.unsafe_offset(buf_bytes + c_stage_bytes).unsafe_bitcast[Int]()")
            lines.append("    phase[unsafe_offset=0] = 0")
    else:
        lines.append("    var c_work = c_ptr")

    captures = ["mut c_ptr", "mut c_work"] if stage_c else ["mut c_work"]
    if shared_a:
        captures.append("mut ap_all")
    if shared_b:
        captures.append("mut bp_all")
    if needs_pw:
        captures.append("mut work_buf")
    captures.extend(["imm a_ptr", "imm b_ptr"])
    if needs_phase:
        captures.append("imm phase")
    captures.extend(["imm m", "imm n", "imm k", "imm n_mp", "imm nw"])
    if shared_b or pw_b:
        captures.append("imm npan")
    if needs_pw:
        captures.append("imm per_w")
        if pw_a and pw_b:
            captures.append("imm bp_w")

    lines.append(f"    def run_phase(wid: Int) {{{', '.join(captures)}}}:")

    compute_phase = 1 if needs_phase0 else 0
    if needs_phase0:
        lines.append("        if phase[unsafe_offset=0] == 0:")
        if shared_b:
            lines += [
                "            var k0 = (wid * k) // nw",
                "            var k1 = ((wid + 1) * k) // nw",
                "            pack_b_panel_all[SDT, CDT, NV, NH](b_ptr.unsafe_offset(k0 * n), n, bp_all, k0, k1 - k0, n, k)",
            ]
        if shared_a:
            lines += [
                "            var i0 = (wid * m) // nw",
                "            var i1 = ((wid + 1) * m) // nw",
                "            for idx in range(i0 * k, i1 * k):",
                "                ap_all[unsafe_offset=idx] = a_ptr[unsafe_offset=idx].cast[CDT]()",
            ]
        lines.append("            return")
    if stage_c:
        c_phase = compute_phase + 1
        lines += [
            f"        if phase[unsafe_offset=0] == {c_phase}:",
            "            var tot = m * n",
            "            var lo = (wid * tot) // nw",
            "            var hi = ((wid + 1) * tot) // nw",
            "            for idx in range(lo, hi):",
            "                c_ptr[unsafe_offset=idx] = c_work[unsafe_offset=idx].cast[SDT]()",
            "            return",
        ]

    lines += [
        "        var ip0 = (wid * n_mp) // nw",
        "        var ip1 = ((wid + 1) * n_mp) // nw",
    ]

    a_src_base = "ap_all" if shared_a else "a_ptr"

    def _emit_row_panel_b(indent: str) -> list[str]:
        a_expr = "ap" if pw_a else f"{a_src_base}.unsafe_offset(i0 * k + pc)"
        rsa_expr = "1" if pw_a else "k"
        csa_expr = "MR" if pw_a else "1"
        block: list[str] = []
        if pw_a:
            block.append(f"{indent}pack_a_panel[SDT, CDT, MR](a_ptr.unsafe_offset(i0 * k + pc), k, ap, rows, kcur)")
        if shared_b or pw_b:
            bpan_expr = "bp.unsafe_offset(jp * kcur * NR)" if pw_b else "bp_all.unsafe_offset(jp * k * NR + pc * NR)"
            block += [
                f"{indent}for jp in range(npan):",
                f"{indent}    var cols = min(NR, n - jp * NR)",
                f"{indent}    var bpan = {bpan_expr}",
                f"{indent}    var dst = c_work.unsafe_offset(i0 * n + jp * NR)",
                f"{indent}    if rows == MR and cols == NR:",
                f"{indent}        tile_mul_full[CDT, CT, {sd_a_t}, {sd_b_t}, MR, NV, NH, KU](dst, n, {a_expr}, {rsa_expr}, {csa_expr}, bpan, NR, kcur, NR, acc)",
                f"{indent}    elif rows == MR:",
                f"{indent}        tile_mul[CDT, CT, {sd_a_t}, {sd_b_t}, MR, NV, NH, KU](dst, n, {a_expr}, {rsa_expr}, {csa_expr}, bpan, NR, kcur, cols, acc)",
                f"{indent}    else:",
                f"{indent}        tile_rows[CDT, CT, {sd_a_t}, {sd_b_t}, MR, NV, NH, KU](rows, dst, n, {a_expr}, {rsa_expr}, {csa_expr}, bpan, NR, kcur, cols, acc)",
            ]
        else:
            block += [
                f"{indent}var j = 0",
                f"{indent}while j + NR <= n:",
                f"{indent}    var dst = c_work.unsafe_offset(i0 * n + j)",
                f"{indent}    if rows == MR:",
                f"{indent}        tile_mul_full[CDT, CT, {sd_a_t}, {sd_b_t}, MR, NV, NH, KU](dst, n, {a_expr}, {rsa_expr}, {csa_expr}, b_ptr.unsafe_offset(pc * n + j), n, kcur, NR, acc)",
                f"{indent}    else:",
                f"{indent}        tile_rows[CDT, CT, {sd_a_t}, {sd_b_t}, MR, NV, NH, KU](rows, dst, n, {a_expr}, {rsa_expr}, {csa_expr}, b_ptr.unsafe_offset(pc * n + j), n, kcur, NR, acc)",
                f"{indent}    j += NR",
                f"{indent}if j < n:",
                f"{indent}    tile_edge[CDT, CT, {sd_a_t}, {sd_b_t}, MR, NV, NH, KU](rows, n - j, c_work.unsafe_offset(i0 * n + j), n, {a_expr}, {rsa_expr}, {csa_expr}, b_ptr.unsafe_offset(pc * n + j), n, kcur, acc)",
            ]
        return block

    if pw_b:
        lines.append("        var bp = work_buf.unsafe_offset(wid * per_w)")
        if pw_a:
            lines.append("        var ap = bp.unsafe_offset(bp_w)")
        lines += [
            "        var pc = 0",
            "        while pc < k:",
            "            var kcur = min(KC, k - pc)",
            "            var acc = pc > 0",
            "            pack_b_slab[SDT, CDT, NV, NH](b_ptr.unsafe_offset(pc * n), n, bp, kcur, n, kcur)",
            "            for ip in range(ip0, ip1):",
            "                var i0 = ip * MR",
            "                var rows = min(MR, m - i0)",
        ]
        lines.extend(_emit_row_panel_b("                "))
        lines.append("            pc += KC")
    else:
        if pw_a:
            lines.append("        var ap = work_buf.unsafe_offset(wid * per_w)")
        lines += [
            "        for ip in range(ip0, ip1):",
            "            var i0 = ip * MR",
            "            var rows = min(MR, m - i0)",
            "            var pc = 0",
            "            while pc < k:",
            "                var kcur = min(KC, k - pc)",
            "                var acc = pc > 0",
        ]
        lines.extend(_emit_row_panel_b("                "))
        lines.append("                pc += KC")

    if needs_phase0:
        lines += [
            _launch_block(sched.launcher, "run_phase", "nw").rstrip("\n"),
            "    phase[unsafe_offset=0] = 1",
        ]
    lines.append(_launch_block(sched.launcher, "run_phase", "nw").rstrip("\n"))
    if stage_c:
        lines += [
            f"    phase[unsafe_offset=0] = {compute_phase + 1}",
            _launch_block(sched.launcher, "run_phase", "nw").rstrip("\n"),
        ]
    return "\n".join(lines) + "\n"


def _emit_kc_mc_nc(hw: HardwareSpec, prob: Problem, sched: Schedule, fn_name: str) -> str:
    """Emit kc_mc_nc (column-split nopack/prefetch_ncols or k-split)."""
    sdt = _MOJO_DTYPE[prob.storage_dtype]
    cdt = _MOJO_DTYPE[sched.compute_dtype]
    mr = sched.mr
    nv = sched.nr_full_vecs
    nh = sched.nr_half_vecs
    ku = sched.ku
    kc_val = max(1, sched.kc)
    nc_val = max(1, sched.nc)
    bpf = (
        (32 if prob.n * prob.storage_dtype.bytes >= 4096 else max(4, (max(1, sched.effective_nr(hw)) * prob.storage_dtype.bytes + 63) // 64 + 2))
        if sched.sw_prefetch_b
        else 0
    )
    stage_c = _needs_c_stage(prob, sched)
    ct_str = cdt if stage_c else sdt
    pack_a_pw = sched.pack_a in ("widen_per_worker", "per_worker")
    sd_a_t = cdt if pack_a_pw else sdt

    if sched.pk > 1:
        pk_cap = sched.pk
        lines = [
            f"def {fn_name}(mut c: Matrix[{sdt}], a: Matrix[{sdt}], b: Matrix[{sdt}], mut ws: Workspace):",
            _zero_c_check(sdt).rstrip("\n"),
            f"    comptime SDT = {sdt}",
            f"    comptime CDT = {cdt}",
            f"    comptime W = simd_width_of[CDT]()",
            f"    comptime NR = {nv} * W + {nh} * (W // 2)",
            f"    comptime MR = {mr}",
            f"    comptime NV = {nv}",
            f"    comptime NH = {nh}",
            f"    comptime KU = {ku}",
            f"    comptime BPF = {bpf}",
            f"    comptime KC = {kc_val}",
            f"    comptime NC = {nc_val}",
            "    comptime ES_CDT = size_of[Scalar[CDT]]()",
            "    var step = max(1, 64 // size_of[Scalar[SDT]]())",
            f"    var ks = max(step, (((k + step - 1) // step + {pk_cap} - 1) // {pk_cap}) * step)",
            "    var nact = max(1, (k + ks - 1) // ks)",
            "    var kc_eff = min(KC, ks)",
            "    var mn = m * n",
        ]
        if pack_a_pw:
            lines += [
                "    var n_mp = (m + MR - 1) // MR",
                "    var ap_per = ((n_mp * MR * kc_eff * ES_CDT + 63) // 64) * 64 // ES_CDT",
            ]
        else:
            lines.append("    var ap_per = 0")
        lines += [
            "    var n_planes = nact" if stage_c else "    var n_planes = nact - 1",
            "    var planes_elems = ((max(1, n_planes) * mn * ES_CDT + 63) // 64) * 64 // ES_CDT",
            "    var scratch = ws.reserve((nact * ap_per + planes_elems) * ES_CDT + 128).unsafe_bitcast[Scalar[CDT]]()",
            "    var parts = scratch.unsafe_offset(nact * ap_per)",
            "    var phase = parts.unsafe_offset(planes_elems).unsafe_bitcast[Int]()",
            "    phase[unsafe_offset=0] = 0",
        ]
        job_caps = ["mut c_ptr", "mut parts"]
        if pack_a_pw:
            job_caps.append("mut scratch")
        job_caps += [
            "imm a_ptr",
            "imm b_ptr",
            "imm phase",
            "imm m",
            "imm n",
            "imm k",
            "imm ks",
            "imm kc_eff",
            "imm nact",
            "imm mn",
        ]
        if pack_a_pw:
            job_caps += ["imm ap_per", "imm n_mp"]
        lines += [
            f"    def job(wid: Int) {{{', '.join(job_caps)}}}:",
            "        if phase[unsafe_offset=0] == 0:",
            "            var k0 = min(k, wid * ks)",
            "            var k1 = min(k, k0 + ks)",
            "            if k0 >= k1:",
            "                return",
        ]
        if pack_a_pw:
            lines.append("            var ap_w = scratch.unsafe_offset(wid * ap_per)")
        if not stage_c:
            lines.append("            var write_direct_c = wid == 0")
        lines += [
            "            var pc = k0",
            "            var first = True",
            "            while pc < k1:",
            "                var kcur = min(kc_eff, k1 - pc)",
            "                var acc = not first",
        ]
        if pack_a_pw:
            lines += [
                "                for ip in range(n_mp):",
                "                    var rows = min(MR, m - ip * MR)",
                "                    pack_a_panel[SDT, CDT, MR](a_ptr.unsafe_offset(ip * MR * k + pc), k, ap_w.unsafe_offset(ip * kcur * MR), rows, kcur)",
            ]
        a_arg = "ap_w.unsafe_offset((ir // MR) * kcur * MR), 1, MR" if pack_a_pw else "a_ptr.unsafe_offset(ir * k + pc), k, 1"
        lines += [
            "                var jc = 0",
            "                while jc < n:",
            "                    var jend = min(n, jc + NC)",
            "                    var ir = 0",
            "                    while ir < m:",
            "                        var rows = min(MR, m - ir)",
            "                        var jr = jc",
            "                        while jr < jend:",
            "                            var cols = min(NR, jend - jr)",
            "                            var bp = b_ptr.unsafe_offset(pc * n + jr)",
        ]
        if stage_c:
            lines += [
                "                            var plane_off = wid * mn",
                "                            var dst_p = parts.unsafe_offset(plane_off + ir * n + jr)",
                "                            if rows == MR and cols == NR:",
                f"                                tile_mul_ahead_full[CDT, CDT, {sd_a_t}, SDT, MR, NV, NH, KU, BPF](dst_p, n, {a_arg}, bp, n, kcur, NR, acc)",
                "                            else:",
                f"                                tile_edge[CDT, CDT, {sd_a_t}, SDT, MR, NV, NH, KU](rows, cols, dst_p, n, {a_arg}, bp, n, kcur, acc)",
            ]
        else:
            lines += [
                "                            if write_direct_c:",
                "                                var dst = c_ptr.unsafe_offset(ir * n + jr)",
                "                                if rows == MR and cols == NR:",
                f"                                    tile_mul_ahead_full[CDT, SDT, {sd_a_t}, SDT, MR, NV, NH, KU, BPF](dst, n, {a_arg}, bp, n, kcur, NR, acc)",
                "                                else:",
                f"                                    tile_edge[CDT, SDT, {sd_a_t}, SDT, MR, NV, NH, KU](rows, cols, dst, n, {a_arg}, bp, n, kcur, acc)",
                "                            else:",
                "                                var plane_off = (wid - 1) * mn",
                "                                var dst_p = parts.unsafe_offset(plane_off + ir * n + jr)",
                "                                if rows == MR and cols == NR:",
                f"                                    tile_mul_ahead_full[CDT, CDT, {sd_a_t}, SDT, MR, NV, NH, KU, BPF](dst_p, n, {a_arg}, bp, n, kcur, NR, acc)",
                "                                else:",
                f"                                    tile_edge[CDT, CDT, {sd_a_t}, SDT, MR, NV, NH, KU](rows, cols, dst_p, n, {a_arg}, bp, n, kcur, acc)",
            ]
        lines += [
            "                            jr += NR",
            "                        ir += MR",
            "                    jc += NC",
            "                pc += kc_eff",
            "                first = False",
            "            return",
            "        var lo = (wid * mn) // nact",
            "        var hi = ((wid + 1) * mn) // nact",
        ]
        if stage_c:
            lines += [
                "        for idx in range(lo, hi):",
                "            var s = parts[unsafe_offset=idx]",
                "            for w in range(1, nact):",
                "                s += parts[unsafe_offset = w * mn + idx]",
                "            c_ptr[unsafe_offset=idx] = s.cast[SDT]()",
            ]
        else:
            lines += [
                "        for idx in range(lo, hi):",
                "            var s = c_ptr[unsafe_offset=idx].cast[CDT]()",
                "            for p in range(1, nact):",
                "                s += parts[unsafe_offset = (p - 1) * mn + idx]",
                "            c_ptr[unsafe_offset=idx] = s.cast[SDT]()",
            ]
        launch_many = (
            "        parallelize(job, nact, nact)"
            if sched.launcher == "parallelize"
            else ("        job(0)" if sched.launcher == "serial" else "        fork_join(job, nact)")
        )
        lines += [
            "    if nact == 1:",
            "        job(0)",
        ]
        if stage_c:
            lines += [
                "        phase[unsafe_offset=0] = 1",
                "        job(0)",
            ]
        lines += [
            "    else:",
            launch_many,
            "        phase[unsafe_offset=0] = 1",
            launch_many,
        ]
        return "\n".join(lines) + "\n"

    # Column-split (pn > 1) or serial (pn == 1) kc_mc_nc.
    pn_cap = max(1, sched.pn)
    lines = [
        f"def {fn_name}(mut c: Matrix[{sdt}], a: Matrix[{sdt}], b: Matrix[{sdt}], mut ws: Workspace):",
        _zero_c_check(sdt).rstrip("\n"),
        f"    comptime SDT = {sdt}",
        f"    comptime CDT = {cdt}",
        f"    comptime CT = {ct_str}",
        f"    comptime W = simd_width_of[CDT]()",
        f"    comptime NR = {nv} * W + {nh} * (W // 2)",
        f"    comptime MR = {mr}",
        f"    comptime NV = {nv}",
        f"    comptime NH = {nh}",
        f"    comptime KU = {ku}",
        f"    comptime BPF = {bpf}",
        f"    comptime KC = {kc_val}",
        f"    comptime NC = {nc_val}",
        "    comptime ES_CDT = size_of[Scalar[CDT]]()",
        "    comptime ES_CT = size_of[Scalar[CT]]()",
        "    var vecs = (n + W - 1) // W",
        f"    var nw = min({pn_cap}, vecs)",
        "    var kc_eff = min(KC, k)",
    ]
    if pack_a_pw or stage_c:
        if pack_a_pw:
            lines += [
                "    var n_mp = (m + MR - 1) // MR",
                "    var ap_per = ((n_mp * MR * kc_eff * ES_CDT + 63) // 64) * 64 // ES_CDT",
                "    var ap_bytes = nw * ap_per * ES_CDT",
            ]
        else:
            lines.append("    var ap_bytes = 0")
        lines += [
            "    var c_stage_bytes = ((m * n * ES_CT + 63) // 64) * 64" if stage_c else "    var c_stage_bytes = 0",
            "    var scratch = ws.reserve(max(64, ap_bytes + c_stage_bytes + 128))",
        ]
        if pack_a_pw:
            lines.append("    var ap_buf = scratch.unsafe_bitcast[Scalar[CDT]]()")
        lines.append(
            "    var c_work = scratch.unsafe_offset(ap_bytes).unsafe_bitcast[Scalar[CT]]()"
            if stage_c
            else "    var c_work = c_ptr"
        )
        if stage_c:
            lines += [
                "    var phase = scratch.unsafe_offset(ap_bytes + c_stage_bytes).unsafe_bitcast[Int]()",
                "    phase[unsafe_offset=0] = 0",
            ]
    else:
        lines.append("    var c_work = c_ptr")

    rp_caps = ["mut c_ptr", "mut c_work"] if stage_c else ["mut c_work"]
    if pack_a_pw:
        rp_caps.append("mut ap_buf")
    rp_caps += ["imm a_ptr", "imm b_ptr"]
    if stage_c:
        rp_caps.append("imm phase")
    rp_caps += ["imm m", "imm n", "imm k", "imm vecs", "imm nw", "imm kc_eff"]
    if pack_a_pw:
        rp_caps += ["imm n_mp", "imm ap_per"]
    lines.append(f"    def run_phase(wid: Int) {{{', '.join(rp_caps)}}}:")
    if stage_c:
        lines += [
            "        if phase[unsafe_offset=0] == 1:",
            "            var tot = m * n",
            "            var lo = (wid * tot) // nw",
            "            var hi = ((wid + 1) * tot) // nw",
            "            for idx in range(lo, hi):",
            "                c_ptr[unsafe_offset=idx] = c_work[unsafe_offset=idx].cast[SDT]()",
            "            return",
        ]
    lines += [
        "        var j0 = ((wid * vecs) // nw) * W",
        "        var j1 = min(n, (((wid + 1) * vecs) // nw) * W)",
        "        if j0 >= j1:",
        "            return",
    ]
    if pack_a_pw:
        lines.append("        var ap_w = ap_buf.unsafe_offset(wid * ap_per)")
    lines += [
        "        var pc = 0",
        "        var first = True",
        "        while pc < k:",
        "            var kcur = min(kc_eff, k - pc)",
        "            var acc = not first",
    ]
    if pack_a_pw:
        lines += [
            "            for ip in range(n_mp):",
            "                var rows = min(MR, m - ip * MR)",
            "                pack_a_panel[SDT, CDT, MR](a_ptr.unsafe_offset(ip * MR * k + pc), k, ap_w.unsafe_offset(ip * kcur * MR), rows, kcur)",
        ]
    a_arg = "ap_w.unsafe_offset((ir // MR) * kcur * MR), 1, MR" if pack_a_pw else "a_ptr.unsafe_offset(ir * k + pc), k, 1"
    lines += [
        "            var jc = j0",
        "            while jc < j1:",
        "                var jend = min(j1, jc + NC)",
        "                var ir = 0",
        "                while ir < m:",
        "                    var rows = min(MR, m - ir)",
        "                    var jr = jc",
        "                    while jr < jend:",
        "                        var cols = min(NR, jend - jr)",
        "                        var dst = c_work.unsafe_offset(ir * n + jr)",
        "                        var bp = b_ptr.unsafe_offset(pc * n + jr)",
        "                        if rows == MR and cols == NR:",
        f"                            tile_mul_ahead_full[CDT, CT, {sd_a_t}, SDT, MR, NV, NH, KU, BPF](dst, n, {a_arg}, bp, n, kcur, NR, acc)",
        "                        else:",
        f"                            tile_edge[CDT, CT, {sd_a_t}, SDT, MR, NV, NH, KU](rows, cols, dst, n, {a_arg}, bp, n, kcur, acc)",
        "                        jr += NR",
        "                    ir += MR",
        "                jc += NC",
        "            pc += kc_eff",
        "            first = False",
        _launch_block(sched.launcher, "run_phase", "nw").rstrip("\n"),
    ]
    if stage_c:
        lines += [
            "    phase[unsafe_offset=0] = 1",
            _launch_block(sched.launcher, "run_phase", "nw").rstrip("\n"),
        ]
    return "\n".join(lines) + "\n"


def _emit_amx(hw: HardwareSpec, prob: Problem, sched: Schedule, fn_name: str) -> str:
    """Emit AMX bf16/f16 GEMM on 16x16 tiles using Intel X86 tile intrinsics."""
    sdt = _MOJO_DTYPE[prob.storage_dtype]
    cdt = _MOJO_DTYPE[sched.compute_dtype]
    tdp_intr = "llvm.x86.tdpbf16ps" if sched.compute_dtype == DType.BF16 else "llvm.x86.tdpfp16ps"
    tm = sched.mr // 16
    tn = sched.nr_full_vecs
    mr_val = tm * 16
    nr_val = tn * 16
    kc_val = max(32, sched.kc)
    nc_val = max(nr_val, sched.nc)
    pack_a_en = sched.pack_a in ("per_worker", "widen_per_worker")
    pf_a_en = sched.sw_prefetch_a and not pack_a_en
    disp_param = f"[{sdt}, Precision.FAST]" if prob.allow_fast else ""
    target_gate = (
        "CompilationTarget.has_intel_amx()"
        if sched.compute_dtype == DType.BF16
        else "(CompilationTarget.has_intel_amx() and CompilationTarget._has_feature['amx-fp16']())"
    )
    mode_m = sched.pm > 1 and sched.pn == 1 and not sched.grid_2d
    mode_n = sched.pn > 1 and sched.pm == 1 and not sched.grid_2d
    mode_grid2d = not mode_m and not mode_n
    grp_expr = "1" if sched.pack_b == "per_worker_panel" else f"max(1, {nc_val} // NR)"

    lines = [
        f"def {fn_name}(mut c: Matrix[{sdt}], a: Matrix[{sdt}], b: Matrix[{sdt}], mut ws: Workspace):",
        _zero_c_check(sdt).rstrip("\n"),
        f"    comptime if not {target_gate}:",
        f"        matmul_dispatch{disp_param}(c, a, b)",
        "        return",
        "    else:",
        f"        comptime SDT = {sdt}",
        f"        comptime CDT = {cdt}",
        "        if not amx_usable[CDT]():",
        f"            matmul_dispatch{disp_param}(c, a, b)",
        "            return",
        f"        comptime KC = {kc_val}",
        f"        comptime NC = {nc_val}",
        f"        comptime TM = {tm}",
        f"        comptime TN = {tn}",
        f"        comptime MR = {mr_val}",
        f"        comptime NR = {nr_val}",
        "        var num_mp = (m + MR - 1) // MR",
        "        var num_cp = (n + NR - 1) // NR",
    ]
    if mode_m:
        lines.append(f"        var nw = min({max(1, sched.pm)}, num_mp)")
    elif mode_n:
        lines.append(f"        var nw = min({max(1, sched.pn)}, num_cp)")
    else:
        lines += [
            "        var total = num_mp * num_cp",
            f"        var nw = min({max(1, sched.active_workers())}, total)",
        ]
    lines += [
        f"        var grp = {grp_expr}",
        "        var kc_eff = max(32, min(((KC + 31) // 32) * 32, ((k + 31) // 32) * 32))",
        "        var steps_max = kc_eff // 32",
        "        var staged = k > kc_eff",
        "        var m_pad = num_mp * MR",
        "        var n_pad = num_cp * NR",
        "        var stage_bytes = (m_pad * n_pad * 4) if staged else 0",
        "        var slab_bytes = grp * steps_max * TN * 1024",
        "        var a_tmp_bytes = steps_max * TM * 1024" if pack_a_en else "        var a_tmp_bytes = 0",
        "        var per_w_bytes = slab_bytes + a_tmp_bytes",
        "        var scratch = ws.reserve(stage_bytes + nw * per_w_bytes + 64)",
        "        var stage = scratch.unsafe_bitcast[Float32]()",
        "        var work_base = scratch.unsafe_offset(stage_bytes)",
    ]
    w_caps = [
        "mut c_ptr",
        "mut stage",
        "mut work_base",
        "imm a_ptr",
        "imm b_ptr",
        "imm m",
        "imm n",
        "imm k",
        "imm num_mp",
    ]
    if not mode_grid2d:
        w_caps.append("imm num_cp")
    else:
        w_caps.append("imm total")
    w_caps += [
        "imm nw",
        "imm grp",
        "imm kc_eff",
        "imm n_pad",
        "imm per_w_bytes",
    ]
    if pack_a_en:
        w_caps.append("imm slab_bytes")

    lines.append(f"        def worker(wid: Int) {{{', '.join(w_caps)}}}:")
    if mode_m:
        lines += [
            "            var rp_lo = (wid * num_mp) // nw",
            "            var rp_hi = ((wid + 1) * num_mp) // nw",
            "            if rp_lo >= rp_hi:",
            "                return",
            "            var cp_lo = 0",
            "            var cp_hi = num_cp",
        ]
    elif mode_n:
        lines += [
            "            var cp_lo = (wid * num_cp) // nw",
            "            var cp_hi = ((wid + 1) * num_cp) // nw",
            "            if cp_lo >= cp_hi:",
            "                return",
        ]
    else:
        lines += [
            "            var t_lo = (wid * total) // nw",
            "            var t_hi = (wid + 1) * total // nw",
            "            if t_lo >= t_hi:",
            "                return",
            "            var cp_lo = t_lo // num_mp",
            "            var cp_hi = (t_hi - 1) // num_mp + 1",
        ]
    lines.append("            var slab = work_base.unsafe_offset(wid * per_w_bytes)")
    if pack_a_en:
        lines.append("            var a_buf = slab.unsafe_offset(slab_bytes).unsafe_bitcast[Scalar[CDT]]()")
    else:
        lines.append("            var apad = stack_allocation[MR * 32, Scalar[CDT], alignment=64]()")
    lines += [
        "            var ctmp = stack_allocation[TM * TN * 256, Float32, alignment=64]()",
        "            var cfg = stack_allocation[64, UInt8, alignment=64]()",
        "            for i in range(64):",
        "                cfg[unsafe_offset=i] = 0",
        "            cfg[unsafe_offset=0] = 1",
        "            comptime for t in range(8):",
        "                cfg[unsafe_offset = 16 + 2 * t] = 64",
        "                cfg[unsafe_offset = 48 + t] = 16",
        "            llvm_intrinsic['llvm.x86.ldtilecfg', NoneType](cfg)",
        "            var g0 = cp_lo",
        "            while g0 < cp_hi:",
        "                var g1 = min(cp_hi, g0 + grp)",
        "                var pc = 0",
        "                while pc < k:",
        "                    var kcur = min(kc_eff, k - pc)",
        "                    var nsteps = (kcur + 31) // 32",
        "                    var last_block = pc + kcur >= k",
        "                    for s in range(nsteps):",
        "                        for l in range(16):",
        "                            var k_even = pc + 32 * s + 2 * l",
        "                            var k_odd = k_even + 1",
        "                            for cp in range(g0, g1):",
        "                                comptime for t in range(TN):",
        "                                    var col = cp * NR + 16 * t",
        "                                    var dst = slab.unsafe_offset((((cp - g0) * nsteps + s) * TN + t) * 1024 + l * 64).unsafe_bitcast[Scalar[CDT]]()",
        "                                    if col + 16 <= n and k_odd < pc + kcur:",
        "                                        var v0 = b_ptr.unsafe_offset(k_even * n + col).unsafe_load[width=16]()",
        "                                        var v1 = b_ptr.unsafe_offset(k_odd * n + col).unsafe_load[width=16]()",
        "                                        dst.unsafe_store(v0.cast[CDT]().interleave(v1.cast[CDT]()))",
        "                                    else:",
        "                                        for j in range(16):",
        "                                            var ev = Scalar[CDT](0)",
        "                                            var od = Scalar[CDT](0)",
        "                                            if col + j < n:",
        "                                                if k_even < pc + kcur:",
        "                                                    ev = b_ptr[unsafe_offset = k_even * n + col + j].cast[CDT]()",
        "                                                if k_odd < pc + kcur:",
        "                                                    od = b_ptr[unsafe_offset = k_odd * n + col + j].cast[CDT]()",
        "                                            dst[unsafe_offset = 2 * j] = ev",
        "                                            dst[unsafe_offset = 2 * j + 1] = od",
    ]
    rp_range = "range(rp_lo, rp_hi)" if mode_m else "range(num_mp)"
    lines += [
        f"                    for rp in {rp_range}:",
        "                        var ir = rp * MR",
        "                        var rows = min(MR, m - ir)",
    ]
    if pack_a_en:
        if mode_grid2d:
            lines += [
                "                        var need_a = False",
                "                        for cp in range(g0, g1):",
                "                            var idx = cp * num_mp + rp",
                "                            if idx >= t_lo and idx < t_hi:",
                "                                need_a = True",
                "                                break",
                "                        if not need_a:",
                "                            continue",
            ]
        lines += [
            "                        for s in range(nsteps):",
            "                            var kk = min(32, kcur - 32 * s)",
            "                            comptime for tm_i in range(TM):",
            "                                var a_tile = a_buf.unsafe_offset((s * TM + tm_i) * 512)",
            "                                var r_base = tm_i * 16",
            "                                for r in range(16):",
            "                                    var dst_r = a_tile.unsafe_offset(r * 32)",
            "                                    if r_base + r < rows:",
            "                                        var src_r = a_ptr.unsafe_offset((ir + r_base + r) * k + pc + 32 * s)",
            "                                        var p = 0",
            "                                        while p + 16 <= kk:",
            "                                            dst_r.unsafe_offset(p).unsafe_store(src_r.unsafe_offset(p).unsafe_load[width=16]().cast[CDT]())",
            "                                            p += 16",
            "                                        while p < kk:",
            "                                            dst_r[unsafe_offset=p] = src_r[unsafe_offset=p].cast[CDT]()",
            "                                            p += 1",
            "                                        while p < 32:",
            "                                            dst_r[unsafe_offset=p] = Scalar[CDT](0)",
            "                                            p += 1",
            "                                    else:",
            "                                        for p in range(32):",
            "                                            dst_r[unsafe_offset=p] = Scalar[CDT](0)",
        ]
    lines.append("                        for cp in range(g0, g1):")
    if mode_grid2d:
        lines += [
            "                            var idx = cp * num_mp + rp",
            "                            if idx < t_lo or idx >= t_hi:",
            "                                continue",
        ]
    lines += [
        "                            var jc = cp * NR",
        "                            var cols = min(NR, n - jc)",
        "                            var bpan = slab.unsafe_offset((cp - g0) * nsteps * TN * 1024)",
        "                            var st = stage.unsafe_offset(ir * n_pad + jc)",
        "                            if pc == 0:",
        "                                comptime for t in range(TM * TN):",
        "                                    llvm_intrinsic['llvm.x86.tilezero', NoneType](Int8(t))",
        "                            else:",
        "                                comptime for tm_i in range(TM):",
        "                                    comptime for tn_i in range(TN):",
        "                                        llvm_intrinsic['llvm.x86.tileloadd64', NoneType](Int8(tm_i * TN + tn_i), st.unsafe_offset(tm_i * 16 * n_pad + tn_i * 16), Int64(n_pad * 4))",
    ]
    if pack_a_en:
        lines += [
            "                            for s in range(nsteps):",
            "                                comptime for tm_i in range(TM):",
            "                                    llvm_intrinsic['llvm.x86.tileloadd64', NoneType](Int8(4 + tm_i), a_buf.unsafe_offset((s * TM + tm_i) * 512), Int64(64))",
            "                                comptime for tn_i in range(TN):",
            "                                    llvm_intrinsic['llvm.x86.tileloadd64', NoneType](Int8(6 + tn_i), bpan.unsafe_offset((s * TN + tn_i) * 1024), Int64(64))",
            "                                comptime for tm_i in range(TM):",
            "                                    comptime for tn_i in range(TN):",
            f"                                        llvm_intrinsic['{tdp_intr}', NoneType](Int8(tm_i * TN + tn_i), Int8(4 + tm_i), Int8(6 + tn_i))",
        ]
    else:
        same_dt = prob.storage_dtype == sched.compute_dtype
        lines += [
            "                            var arow = a_ptr.unsafe_offset(ir * k + pc)",
            "                            var direct_steps = (kcur // 32) if rows == MR else 0" if same_dt else "                            var direct_steps = 0",
            "                            for s in range(direct_steps):",
        ]
        if pf_a_en:
            lines += [
                "                                if s + 2 < direct_steps:",
                "                                    comptime for r in range(MR):",
                "                                        prefetch[PrefetchOptions().for_read().high_locality().to_data_cache()](arow.unsafe_offset(r * k + 32 * (s + 2)))",
            ]
        lines += [
            "                                comptime for tm_i in range(TM):",
            "                                    llvm_intrinsic['llvm.x86.tileloadd64', NoneType](Int8(4 + tm_i), arow.unsafe_offset(tm_i * 16 * k + 32 * s), Int64(k * 2))",
            "                                comptime for tn_i in range(TN):",
            "                                    llvm_intrinsic['llvm.x86.tileloadd64', NoneType](Int8(6 + tn_i), bpan.unsafe_offset((s * TN + tn_i) * 1024), Int64(64))",
            "                                comptime for tm_i in range(TM):",
            "                                    comptime for tn_i in range(TN):",
            f"                                        llvm_intrinsic['{tdp_intr}', NoneType](Int8(tm_i * TN + tn_i), Int8(4 + tm_i), Int8(6 + tn_i))",
            "                            for s in range(direct_steps, nsteps):",
            "                                for i in range(MR * 32):",
            "                                    apad[unsafe_offset=i] = Scalar[CDT](0)",
            "                                var kk = min(32, kcur - 32 * s)",
            "                                for r in range(rows):",
            "                                    for p in range(kk):",
            "                                        apad[unsafe_offset = r * 32 + p] = arow[unsafe_offset = r * k + 32 * s + p].cast[CDT]()",
            "                                comptime for tm_i in range(TM):",
            "                                    llvm_intrinsic['llvm.x86.tileloadd64', NoneType](Int8(4 + tm_i), apad.unsafe_offset(tm_i * 16 * 32), Int64(64))",
            "                                comptime for tn_i in range(TN):",
            "                                    llvm_intrinsic['llvm.x86.tileloadd64', NoneType](Int8(6 + tn_i), bpan.unsafe_offset((s * TN + tn_i) * 1024), Int64(64))",
            "                                comptime for tm_i in range(TM):",
            "                                    comptime for tn_i in range(TN):",
            f"                                        llvm_intrinsic['{tdp_intr}', NoneType](Int8(tm_i * TN + tn_i), Int8(4 + tm_i), Int8(6 + tn_i))",
        ]
    lines += [
        "                            if not last_block:",
        "                                comptime for tm_i in range(TM):",
        "                                    comptime for tn_i in range(TN):",
        "                                        llvm_intrinsic['llvm.x86.tilestored64', NoneType](Int8(tm_i * TN + tn_i), st.unsafe_offset(tm_i * 16 * n_pad + tn_i * 16), Int64(n_pad * 4))",
        "                            else:",
        "                                comptime for tm_i in range(TM):",
        "                                    comptime for tn_i in range(TN):",
        "                                        comptime t_id = tm_i * TN + tn_i",
        "                                        llvm_intrinsic['llvm.x86.tilestored64', NoneType](Int8(t_id), ctmp.unsafe_offset(t_id * 256), Int64(64))",
        "                                comptime for tm_i in range(TM):",
        "                                    comptime for tn_i in range(TN):",
        "                                        comptime t_id = tm_i * TN + tn_i",
        "                                        var r0 = 16 * tm_i",
        "                                        var c0 = 16 * tn_i",
        "                                        if rows > r0 and cols > c0:",
        "                                            var rv = min(16, rows - r0)",
        "                                            var cv = min(16, cols - c0)",
        "                                            var dst_c = c_ptr.unsafe_offset((ir + r0) * n + jc + c0)",
        "                                            for r in range(rv):",
        "                                                for j in range(cv):",
        "                                                    dst_c[unsafe_offset = r * n + j] = ctmp[unsafe_offset = t_id * 256 + r * 16 + j].cast[SDT]()",
        "                    pc += kc_eff",
        "                g0 = g1",
        "            llvm_intrinsic['llvm.x86.tilerelease', NoneType]()",
    ]
    lines.extend(
        "    " + ln if ln else ""
        for ln in _launch_block(sched.launcher, "worker", "nw").rstrip("\n").splitlines()
    )
    return "\n".join(lines) + "\n"


def emit_kernel_fn(hw: HardwareSpec, prob: Problem, sched: Schedule, fn_name: str) -> str:
    """Emit one standalone Mojo GEMM kernel implementing `(prob, sched)`."""
    if not can_emit(hw, prob, sched):
        raise ValueError(f"cannot emit schedule {sched} for {prob} on {hw.name}")
    if sched.engine == "amx":
        return _emit_amx(hw, prob, sched, fn_name)
    if sched.vec_axis == "k":
        return _emit_rowdot(hw, prob, sched, fn_name)
    if sched.loop_order == "nc_kc_mc":
        return _emit_packed(hw, prob, sched, fn_name)
    if sched.loop_order in ("grid2d_col", "grid2d_rowblock"):
        return _emit_grid2d(hw, prob, sched, fn_name)
    if sched.loop_order == "mc_kc_nc":
        return _emit_mc_kc_nc(hw, prob, sched, fn_name)
    return _emit_kc_mc_nc(hw, prob, sched, fn_name)


def emit_module_header() -> str:
    """Return standard imports shared by generated Mojo tests and benchmarks."""
    return (
        "from matmul import Matrix, matmul_dispatch\n"
        "from matmul.amx import amx_usable\n"
        "from matmul.fork_join import fork_join\n"
        "from matmul.precision import Precision\n"
        "from matmul.sol import (\n"
        "    amx_bf16_peak_gflops,\n"
        "    dram_read_bw_gbs,\n"
        "    fma_peak_gflops,\n"
        "    l3_read_bw_gbs,\n"
        ")\n"
        "from matmul.cpu_cache import l3_cache_size\n"
        "from solver.mojo_rt import (\n"
        "    Workspace,\n"
        "    pack_a_panel,\n"
        "    pack_b_panel_all,\n"
        "    pack_b_slab,\n"
        "    rowdot_tile,\n"
        "    tile_edge,\n"
        "    tile_mul,\n"
        "    tile_mul_ahead,\n"
        "    tile_mul_ahead_full,\n"
        "    tile_mul_full,\n"
        "    tile_mul_pf,\n"
        "    tile_mul_pf_full,\n"
        "    tile_rows,\n"
        ")\n"
        "from max.algorithm import parallelize\n"
        "from std.collections import List\n"
        "from std.math import abs, sqrt\n"
        "from std.memory import stack_allocation\n"
        "from std.sys import CompilationTarget, argv, num_physical_cores, simd_width_of, size_of\n"
        "from std.sys.intrinsics import PrefetchOptions, llvm_intrinsic, prefetch\n"
        "from std.time import perf_counter_ns\n"
    )


def _tol_for_dtype(dt: DType) -> tuple[float, str]:
    if dt == DType.F64:
        return 1e-7, "abs"
    if dt == DType.F32:
        return 2e-4, "rel"
    return 2.5e-2, "rel"


def emit_test_file(
    cases: Sequence[tuple[str, HardwareSpec, Problem, Schedule]],
) -> str:
    """Emit a self-contained Mojo correctness test against a clean scalar reference."""
    parts = [
        '"""Generated numerical correctness suite across all schedule families."""\n',
        emit_module_header(),
        """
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
""",
    ]

    runners: list[str] = []
    calls: list[str] = []
    for idx, (label, hw, prob, sched) in enumerate(cases):
        fn_name = f"k_{idx}"
        parts.append(emit_kernel_fn(hw, prob, sched, fn_name))
        sdt = _MOJO_DTYPE[prob.storage_dtype]
        tol, mode = _tol_for_dtype(prob.storage_dtype)
        use_rel = "True" if mode == "rel" else "False"
        runners.append(
            f"def _run_{idx}(mut ws: Workspace) raises:\n"
            f"    var a = Matrix[{sdt}]({prob.m}, {prob.k})\n"
            f"    var b = Matrix[{sdt}]({prob.k}, {prob.n})\n"
            f"    var c = Matrix[{sdt}]({prob.m}, {prob.n})\n"
            f"    _fill(a, {idx + 3})\n"
            f"    _fill(b, {idx + 7})\n"
            f"    {fn_name}(c, a, b, ws)\n"
            f"    var ref_m = _ref_gemm(a, b)\n"
            f"    _check_close('{label}', c, ref_m, {tol}, {use_rel})\n"
        )
        calls.append(f"    _run_{idx}(ws)\n")

    parts.extend(runners)
    parts.append(
        "def main() raises:\n"
        "    var ws = Workspace()\n"
        + "".join(calls)
        + '    print("ALL CODEGEN TESTS PASSED")\n'
    )
    return "\n".join(parts) + "\n"


@dataclass(frozen=True)
class BenchSpec:
    name: str
    hw: HardwareSpec
    prob: Problem
    sched: Schedule


def emit_bench_file(
    cases: Sequence[BenchSpec],
    epochs: int = 10,
    runs: int = 12,
) -> str:
    """Emit a compiled A/B benchmark harness against matmul_dispatch with SOL metrics."""
    parts = [
        '"""Generated A/B benchmark harness with in-process SOL ceilings."""\n',
        emit_module_header(),
        """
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
    var roof = min(comp_peak_gf, bw_cap)
    var ach = min(comp_peak_gf * tile_eff, bw_cap)
    return (roof, ach)


def _summarize(
    name: String,
    g_ep: List[Float64],
    d_ep: List[Float64],
    roof_sol: Float64,
    ach_sol: Float64,
    pred_gf: Float64,
):
    var n = len(g_ep)
    var sum_g = Float64(0.0)
    var sum_d = Float64(0.0)
    var sum_r = Float64(0.0)
    for i in range(n):
        sum_g += g_ep[i]
        sum_d += d_ep[i]
        sum_r += g_ep[i] / max(Float64(1e-9), d_ep[i])
    var mean_g = sum_g / Float64(n)
    var mean_d = sum_d / Float64(n)
    var mean_r = sum_r / Float64(n)
    var var_r = Float64(0.0)
    for i in range(n):
        var diff = g_ep[i] / max(Float64(1e-9), d_ep[i]) - mean_r
        var_r += diff * diff
    var sd_r = sqrt(var_r / Float64(max(1, n - 1)))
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
    )
""",
    ]

    runners: list[str] = []
    calls: list[str] = []
    for idx, case in enumerate(cases):
        fn_name = f"k_{idx}"
        parts.append(emit_kernel_fn(case.hw, case.prob, case.sched, fn_name))
        sdt = _MOJO_DTYPE[case.prob.storage_dtype]
        from solver.cost_model import evaluate

        cost = evaluate(case.hw, case.prob, case.sched)
        if case.sched.engine == "amx" and case.hw.amx is not None:
            eff = case.hw.amx.tdp_cycles / (
                case.hw.amx.tdp_cycles + 1024.0 / max(1.0, case.hw.amx.tile_load_bpc)
            )
        else:
            eff = case.hw.tile_efficiency_for(case.sched.compute_dtype)
        elem_b = case.prob.storage_dtype.bytes
        disp_param = f"[{sdt}, Precision.FAST]" if case.prob.allow_fast else ""
        tol, mode = _tol_for_dtype(case.prob.storage_dtype)
        if case.prob.allow_fast and case.prob.storage_dtype in (DType.F32, DType.F16):
            tol, mode = 5e-2, "rel"
        use_rel = "True" if mode == "rel" else "False"
        peak_expr = (
            "amx_peak"
            if case.sched.engine == "amx"
            else ("f64_peak" if case.sched.compute_dtype == DType.F64 else "f32_peak")
        )
        runners.append(
            f"def _bench_{idx}(\n"
            f"    mut ws: Workspace,\n"
            f"    epochs: Int,\n"
            f"    runs: Int,\n"
            f"    l3_bw: Float64,\n"
            f"    dram_bw: Float64,\n"
            f"    l3_sz: Int,\n"
            f"    f64_peak: Float64,\n"
            f"    f32_peak: Float64,\n"
            f"    amx_peak: Float64,\n"
            f") raises:\n"
            f"    var a = Matrix[{sdt}]({case.prob.m}, {case.prob.k})\n"
            f"    var b = Matrix[{sdt}]({case.prob.k}, {case.prob.n})\n"
            f"    var c = Matrix[{sdt}]({case.prob.m}, {case.prob.n})\n"
            f"    var d = Matrix[{sdt}]({case.prob.m}, {case.prob.n})\n"
            f"    _fill(a, 17)\n"
            f"    _fill(b, 13)\n"
            f"    {fn_name}(c, a, b, ws)\n"
            f"    matmul_dispatch{disp_param}(d, a, b)\n"
            f"    _verify_match('{case.name}', c, d, {tol}, {use_rel})\n"
            f"    var flops = 2.0 * Float64({case.prob.m}) * Float64({case.prob.n}) * Float64({case.prob.k})\n"
            f"    var g_ep = List[Float64]()\n"
            f"    var d_ep = List[Float64]()\n"
            f"    for e in range(epochs):\n"
            f"        var g_min = Float64(1e30)\n"
            f"        var d_min = Float64(1e30)\n"
            f"        for r in range(runs):\n"
            f"            if (r + e) % 2 == 1:\n"
            f"                var td = perf_counter_ns()\n"
            f"                matmul_dispatch{disp_param}(d, a, b)\n"
            f"                d_min = min(d_min, Float64(perf_counter_ns() - td))\n"
            f"            var tg = perf_counter_ns()\n"
            f"            {fn_name}(c, a, b, ws)\n"
            f"            g_min = min(g_min, Float64(perf_counter_ns() - tg))\n"
            f"            if (r + e) % 2 == 0:\n"
            f"                var td = perf_counter_ns()\n"
            f"                matmul_dispatch{disp_param}(d, a, b)\n"
            f"                d_min = min(d_min, Float64(perf_counter_ns() - td))\n"
            f"        g_ep.append(flops / g_min)\n"
            f"        d_ep.append(flops / d_min)\n"
            f"    var sol_pair = _roofline_and_ach({case.prob.m}, {case.prob.n}, {case.prob.k}, {elem_b}, {peak_expr}, {eff}, l3_bw, dram_bw, l3_sz)\n"
            f"    _summarize('{case.name}', g_ep, d_ep, sol_pair[0], sol_pair[1], {cost.gflops})\n"
        )
        calls.append(
            f"    if only == '' or only in String('{case.name}'):\n"
            f"        _bench_{idx}(ws, epochs, runs, l3_bw, dram_bw, l3_sz, f64_peak, f32_peak, amx_peak)\n"
        )

    parts.extend(runners)
    parts.append(
        f"def main() raises:\n"
        f"    var args = argv()\n"
        f"    var epochs = {epochs}\n"
        f"    var runs = {runs}\n"
        f"    var only = String('')\n"
        f"    var i = 1\n"
        f"    while i < len(args):\n"
        f"        var arg = String(args[i])\n"
        f"        if arg == '--epochs' and i + 1 < len(args):\n"
        f"            epochs = Int(String(args[i + 1]))\n"
        f"            i += 1\n"
        f"        elif arg == '--runs' and i + 1 < len(args):\n"
        f"            runs = Int(String(args[i + 1]))\n"
        f"            i += 1\n"
        f"        elif arg == '--only' and i + 1 < len(args):\n"
        f"            only = String(args[i + 1])\n"
        f"            i += 1\n"
        f"        i += 1\n"
        f"    _warm_pool()\n"
        f"    var l3_sz = l3_cache_size()\n"
        f"    var l3_bw = l3_read_bw_gbs()\n"
        f"    var dram_bw = dram_read_bw_gbs()\n"
        f"    var f64_peak = fma_peak_gflops[DType.float64]()\n"
        f"    var f32_peak = fma_peak_gflops[DType.float32]()\n"
        f"    var amx_peak = amx_bf16_peak_gflops()\n"
        f"    print('SOL_CEILINGS f64=' + String(f64_peak) + ' f32=' + String(f32_peak) + ' amx=' + String(amx_peak) + ' l3_gbs=' + String(l3_bw) + ' dram_gbs=' + String(dram_bw) + ' l3_sz=' + String(l3_sz))\n"
        f"    var ws = Workspace()\n"
        + "".join(calls)
    )
    return "\n".join(parts) + "\n"


def emit_tournament_file(
    hw: HardwareSpec,
    prob: Problem,
    specs: Sequence[BenchSpec],
    epochs: int = 8,
    runs: int = 10,
) -> str:
    """Emit a single-shape round-robin tournament benchmark across candidate kernels."""
    if not specs:
        raise ValueError("specs must contain at least one candidate")
    sdt = _MOJO_DTYPE[prob.storage_dtype]
    elem_b = prob.storage_dtype.bytes
    disp_param = f"[{sdt}, Precision.FAST]" if prob.allow_fast else ""
    tol, mode = _tol_for_dtype(prob.storage_dtype)
    if prob.allow_fast and prob.storage_dtype in (DType.F32, DType.F16):
        tol, mode = 5e-2, "rel"
    use_rel = "True" if mode == "rel" else "False"
    ncand = len(specs)
    from solver.cost_model import evaluate

    parts = [
        '"""Generated single-shape round-robin tournament benchmark with SOL metrics."""\n',
        emit_module_header(),
        """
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
    var roof = min(comp_peak_gf, bw_cap)
    var ach = min(comp_peak_gf * tile_eff, bw_cap)
    return (roof, ach)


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
    var mean_rel = sum_rel / Float64(n)
    var var_r = Float64(0.0)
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
""",
    ]

    meta: list[tuple[str, float, str, float]] = []
    for idx, case in enumerate(specs):
        fn_name = f"k_{idx}"
        parts.append(emit_kernel_fn(case.hw, case.prob, case.sched, fn_name))
        cost = evaluate(case.hw, case.prob, case.sched)
        if case.sched.engine == "amx" and case.hw.amx is not None:
            eff = case.hw.amx.tdp_cycles / (
                case.hw.amx.tdp_cycles + 1024.0 / max(1.0, case.hw.amx.tile_load_bpc)
            )
        else:
            eff = case.hw.tile_efficiency_for(case.sched.compute_dtype)
        peak_expr = (
            "amx_peak"
            if case.sched.engine == "amx"
            else ("f64_peak" if case.sched.compute_dtype == DType.F64 else "f32_peak")
        )
        meta.append((case.name, cost.gflops, peak_expr, eff))

    warm_calls = "\n".join(
        f"    k_{i}(c, a, b, ws)\n    _verify_match('{specs[i].name}', c, d, {tol}, {use_rel})"
        for i in range(ncand)
    )
    ep_lists = "\n".join(
        f"    var g_ep_{i} = List[Float64]()\n    var rel_ep_{i} = List[Float64]()"
        for i in range(ncand)
    )
    min_inits = "\n".join(f"        var min_{i} = Float64(1e30)" for i in range(ncand))

    slot_arms = []
    for i in range(ncand):
        kw = "if" if i == 0 else "elif"
        slot_arms.append(
            f"                {kw} slot == {i}:\n"
            f"                    var t_s = perf_counter_ns()\n"
            f"                    k_{i}(c, a, b, ws)\n"
            f"                    min_{i} = min(min_{i}, Float64(perf_counter_ns() - t_s))"
        )
    slot_arms.append(
        f"                else:\n"
        f"                    var t_d = perf_counter_ns()\n"
        f"                    matmul_dispatch{disp_param}(d, a, b)\n"
        f"                    d_min = min(d_min, Float64(perf_counter_ns() - t_d))"
    )
    slot_block = "\n".join(slot_arms)

    best_expr = "min_0"
    for i in range(1, ncand):
        best_expr = f"min({best_expr}, min_{i})"

    appends = "\n".join(
        f"        g_ep_{i}.append(flops / min_{i})\n"
        f"        rel_ep_{i}.append(best_gen / max(Float64(1e-9), min_{i}))"
        for i in range(ncand)
    )
    summaries = "\n".join(
        f"    var sp_{i} = _roofline_and_ach({prob.m}, {prob.n}, {prob.k}, {elem_b}, {meta[i][2]}, {meta[i][3]}, l3_bw, dram_bw, l3_sz)\n"
        f"    _summarize_tournament('{meta[i][0]}', g_ep_{i}, d_ep, rel_ep_{i}, sp_{i}[0], sp_{i}[1], {meta[i][1]})"
        for i in range(ncand)
    )

    parts.append(
        f"def _run_tournament(\n"
        f"    mut ws: Workspace,\n"
        f"    epochs: Int,\n"
        f"    runs: Int,\n"
        f"    l3_bw: Float64,\n"
        f"    dram_bw: Float64,\n"
        f"    l3_sz: Int,\n"
        f"    f64_peak: Float64,\n"
        f"    f32_peak: Float64,\n"
        f"    amx_peak: Float64,\n"
        f") raises:\n"
        f"    var a = Matrix[{sdt}]({prob.m}, {prob.k})\n"
        f"    var b = Matrix[{sdt}]({prob.k}, {prob.n})\n"
        f"    var c = Matrix[{sdt}]({prob.m}, {prob.n})\n"
        f"    var d = Matrix[{sdt}]({prob.m}, {prob.n})\n"
        f"    _fill(a, 17)\n"
        f"    _fill(b, 13)\n"
        f"    matmul_dispatch{disp_param}(d, a, b)\n"
        f"{warm_calls}\n"
        f"    var flops = 2.0 * Float64({prob.m}) * Float64({prob.n}) * Float64({prob.k})\n"
        f"    var d_ep = List[Float64]()\n"
        f"{ep_lists}\n"
        f"    for e in range(epochs):\n"
        f"        var d_min = Float64(1e30)\n"
        f"{min_inits}\n"
        f"        for r in range(runs):\n"
        f"            for step in range({ncand + 1}):\n"
        f"                var slot = (step + e + r) % {ncand + 1}\n"
        f"{slot_block}\n"
        f"        var best_gen = {best_expr}\n"
        f"        d_ep.append(flops / d_min)\n"
        f"{appends}\n"
        f"{summaries}\n"
    )

    parts.append(
        f"def main() raises:\n"
        f"    var args = argv()\n"
        f"    var epochs = {epochs}\n"
        f"    var runs = {runs}\n"
        f"    var i = 1\n"
        f"    while i < len(args):\n"
        f"        var arg = String(args[i])\n"
        f"        if arg == '--epochs' and i + 1 < len(args):\n"
        f"            epochs = Int(String(args[i + 1]))\n"
        f"            i += 1\n"
        f"        elif arg == '--runs' and i + 1 < len(args):\n"
        f"            runs = Int(String(args[i + 1]))\n"
        f"            i += 1\n"
        f"        i += 1\n"
        f"    _warm_pool()\n"
        f"    var l3_sz = l3_cache_size()\n"
        f"    var l3_bw = l3_read_bw_gbs()\n"
        f"    var dram_bw = dram_read_bw_gbs()\n"
        f"    var f64_peak = fma_peak_gflops[DType.float64]()\n"
        f"    var f32_peak = fma_peak_gflops[DType.float32]()\n"
        f"    var amx_peak = amx_bf16_peak_gflops()\n"
        f"    print('SOL_CEILINGS f64=' + String(f64_peak) + ' f32=' + String(f32_peak) + ' amx=' + String(amx_peak) + ' l3_gbs=' + String(l3_bw) + ' dram_gbs=' + String(dram_bw) + ' l3_sz=' + String(l3_sz))\n"
        f"    var ws = Workspace()\n"
        f"    _run_tournament(ws, epochs, runs, l3_bw, dram_bw, l3_sz, f64_peak, f32_peak, amx_peak)\n"
    )
    return "\n".join(parts) + "\n"


def emit_adaptive_kernel(
    hw: HardwareSpec,
    prob: Problem,
    sched_safe: Schedule,
    sched_fast: Schedule,
    fn_name: str,
    recheck_every: int = 64,
    hysteresis: float = 0.05,
) -> str:
    """Emit a zero-overhead single kernel or hysteresis-guarded 2-variant selector."""
    if sched_safe == sched_fast:
        return emit_kernel_fn(hw, prob, sched_safe, fn_name)

    sdt = _MOJO_DTYPE[prob.storage_dtype]
    safe_name = f"_{fn_name}_safe"
    fast_name = f"_{fn_name}_fast"
    recheck = max(4, int(recheck_every))
    hyst = max(0.0, float(hysteresis))

    safe_src = emit_kernel_fn(hw, prob, sched_safe, safe_name)
    fast_src = emit_kernel_fn(hw, prob, sched_fast, fast_name)
    sel_name = f"{fn_name}_selector"

    selector_src = f"""struct {sel_name}:
    var active: Int
    var calls: Int
    var safe_ns: Float64
    var fast_ns: Float64

    def __init__(out self):
        self.active = 0
        self.calls = 0
        self.safe_ns = 0.0
        self.fast_ns = 0.0

    def run(
        mut self,
        mut c: Matrix[{sdt}],
        a: Matrix[{sdt}],
        b: Matrix[{sdt}],
        mut ws: Workspace,
    ):
        if self.calls == 0:
            {safe_name}(c, a, b, ws)
            self.active = 0
            self.calls = 1
            return
        if self.calls == 1:
            {fast_name}(c, a, b, ws)
            self.calls = 2
            return
        if self.calls == 2:
            var t0 = perf_counter_ns()
            {safe_name}(c, a, b, ws)
            self.safe_ns = Float64(perf_counter_ns() - t0)
            self.calls = 3
            return
        if self.calls == 3:
            var t0 = perf_counter_ns()
            {fast_name}(c, a, b, ws)
            self.fast_ns = Float64(perf_counter_ns() - t0)
            self.active = 1 if self.fast_ns < self.safe_ns else 0
            self.calls = 4
            return
        var slot = self.calls % {recheck}
        self.calls += 1
        if slot == 0:
            var t0 = perf_counter_ns()
            if self.active == 0:
                {safe_name}(c, a, b, ws)
                self.safe_ns = Float64(perf_counter_ns() - t0)
            else:
                {fast_name}(c, a, b, ws)
                self.fast_ns = Float64(perf_counter_ns() - t0)
            return
        if slot == 1:
            var t0 = perf_counter_ns()
            if self.active == 0:
                {fast_name}(c, a, b, ws)
                self.fast_ns = Float64(perf_counter_ns() - t0)
                if self.fast_ns * {1.0 + hyst} < self.safe_ns:
                    self.active = 1
            else:
                {safe_name}(c, a, b, ws)
                self.safe_ns = Float64(perf_counter_ns() - t0)
                if self.safe_ns * {1.0 + hyst} < self.fast_ns:
                    self.active = 0
            return
        if self.active == 0:
            {safe_name}(c, a, b, ws)
        else:
            {fast_name}(c, a, b, ws)


def {fn_name}(
    mut c: Matrix[{sdt}],
    a: Matrix[{sdt}],
    b: Matrix[{sdt}],
    mut ws: Workspace,
    mut sel: {sel_name},
):
    sel.run(c, a, b, ws)
"""
    return safe_src + "\n" + fast_src + "\n" + selector_src

