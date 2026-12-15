"""Schedule-driven Mojo GEMM code generator across SIMD and AMX families."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from solver.hardware import DType, HardwareSpec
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
        return sched.pack_a in ("none", "per_worker", "widen_per_worker")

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
        if sched.grid_2d:
            return False
        if sched.pm > 1:
            return (
                sched.pn == 1
                and sched.pk == 1
                and sched.pack_a == "none"
                and sched.pack_b in ("none", "shared_all")
                and not sched.sw_prefetch_b
            )
        return (
            sched.pack_b == "none"
            and sched.pack_a in ("none", "widen_per_worker", "per_worker")
            and sched.pm == 1
            and (sched.pk == 1 or sched.pn == 1)
        )

    return False


def _launcher_code(launcher: str) -> int:
    if launcher == "serial":
        return 0
    if launcher == "parallelize":
        return 2
    return 1


def _launch_block(launcher: str, call_name: str, workers_expr: str, indent: str = "    ") -> str:
    """Emit the single-phase fork/join or serial dispatch statement."""
    if launcher == "serial":
        return f"{indent}{call_name}(0)\n"
    fn = "parallelize" if launcher == "parallelize" else "fork_join"
    call = (
        f"{indent}    parallelize({call_name}, {workers_expr}, {workers_expr})\n"
        if fn == "parallelize"
        else f"{indent}    fork_join({call_name}, {workers_expr})\n"
    )
    return (
        f"{indent}if {workers_expr} <= 1:\n"
        f"{indent}    {call_name}(0)\n"
        f"{indent}else:\n"
        f"{call}"
    )


def _needs_c_stage(prob: Problem, sched: Schedule) -> bool:
    return sched.needs_c_stage(prob)


def _compute_pfl(hw: HardwareSpec, prob: Problem, sched: Schedule) -> int:
    return sched.compute_pfl(hw, prob)


def _bpf_for_schedule(prob: Problem, sched: Schedule) -> int:
    if not sched.sw_prefetch_b:
        return 0
    if prob.n * prob.storage_dtype.bytes >= 4096:
        return 8
    return 4


def _align64_elems(expr: str, es: str = "ES_CDT") -> str:
    return f"((({expr}) * {es} + 63) // 64) * 64 // {es}"


def _align64_bytes(expr: str) -> str:
    return f"((({expr}) + 63) // 64) * 64"


class _ScratchLayout:
    """Emit 64-byte-aligned scratch buffers, C staging pointer, and phase cell."""

    def __init__(self) -> None:
        self._elem_regions: list[tuple[str, str]] = []

    def add_elems(self, var_name: str, count_expr: str) -> None:
        self._elem_regions.append((var_name, count_expr))

    def emit(
        self,
        *,
        stage_c: bool,
        need_phase: bool,
        has_work: bool = True,
        emit_c_work: bool = True,
    ) -> list[str]:
        if not has_work and not stage_c and not need_phase:
            return ["    var c_work = c_ptr"] if emit_c_work else []
        lines: list[str] = []
        terms = [cnt for _, cnt in self._elem_regions]
        work_expr = f"({' + '.join(terms)}) * ES_CDT" if terms else "0"
        has_buf = work_expr != "0"
        c_off = "work_bytes" if has_buf else "0"
        if has_buf:
            lines.append(f"    var work_bytes = {work_expr}")
        if stage_c:
            lines.append(f"    var c_stage_bytes = {_align64_bytes('m * n * ES_CT')}")
            p_off = f"{c_off} + c_stage_bytes" if has_buf else "c_stage_bytes"
        else:
            p_off = c_off
        pad = 128 if need_phase else 64
        res_terms = [
            *(["work_bytes"] if has_buf else []),
            *(["c_stage_bytes"] if stage_c else []),
            str(pad),
        ]
        lines.append(f"    var scratch = ws.reserve(max(64, {' + '.join(res_terms)}))")
        if self._elem_regions:
            lines.append("    var _s_cdt = scratch.unsafe_bitcast[Scalar[CDT]]()")
            off_acc: list[str] = []
            for name, cnt in self._elem_regions:
                if not off_acc:
                    lines.append(f"    var {name} = _s_cdt")
                else:
                    lines.append(f"    var {name} = _s_cdt.unsafe_offset({' + '.join(off_acc)})")
                off_acc.append(cnt)
        if emit_c_work:
            if stage_c:
                c_ptr_expr = (
                    f"scratch.unsafe_offset({c_off}).unsafe_bitcast[Scalar[CT]]()"
                    if has_buf
                    else "scratch.unsafe_bitcast[Scalar[CT]]()"
                )
                lines.append(f"    var c_work = {c_ptr_expr}")
            else:
                lines.append("    var c_work = c_ptr")
        if need_phase:
            ph_expr = (
                f"scratch.unsafe_offset({p_off}).unsafe_bitcast[Int]()"
                if p_off != "0"
                else "scratch.unsafe_bitcast[Int]()"
            )
            lines += [
                f"    var phase = {ph_expr}",
                "    phase[unsafe_offset=0] = 0",
            ]
        return lines


def _zero_c_check(sdt: str) -> str:
    return (
        f"    var m = a.rows\n"
        f"    var n = b.cols\n"
        f"    var k = a.cols\n"
        f"    if m == 0 or n == 0:\n"
        f"        return\n"
        f"    var c_ptr = c.data.unsafe_ptr().unsafe_as_noalias()\n"
        f"    var a_ptr = a.data.unsafe_ptr().as_imm().unsafe_as_noalias()\n"
        f"    var b_ptr = b.data.unsafe_ptr().as_imm().unsafe_as_noalias()\n"
        f"    if k == 0:\n"
        f"        for i in range(m * n):\n"
        f"            c_ptr[unsafe_offset=i] = Scalar[{sdt}](0)\n"
        f"        return\n"
    )


def _emit_simd_prologue(
    prob: Problem,
    sched: Schedule,
    fn_name: str,
    *,
    ct_str: str | None = None,
    extra_comptimes: Sequence[tuple[str, str | int]] = (),
) -> list[str]:
    sdt = _MOJO_DTYPE[prob.storage_dtype]
    cdt = _MOJO_DTYPE[sched.compute_dtype]
    lines = [
        f"def {fn_name}(mut c: Matrix[{sdt}], a: Matrix[{sdt}], b: Matrix[{sdt}], mut ws: Workspace):",
        _zero_c_check(sdt).rstrip("\n"),
        f"    comptime SDT = {sdt}",
        f"    comptime CDT = {cdt}",
    ]
    if ct_str is not None:
        lines.append(f"    comptime CT = {ct_str}")
    lines += [
        "    comptime W = simd_width_of[CDT]()",
        f"    comptime NR = {sched.nr_full_vecs} * W + {sched.nr_half_vecs} * (W // 2)",
        f"    comptime MR = {sched.mr}",
        f"    comptime NV = {sched.nr_full_vecs}",
        f"    comptime NH = {sched.nr_half_vecs}",
        f"    comptime KU = {sched.ku}",
        f"    comptime KC = {max(1, sched.kc)}",
        "    comptime ES_CDT = size_of[Scalar[CDT]]()",
    ]
    if ct_str is not None:
        lines.append("    comptime ES_CT = size_of[Scalar[CT]]()")
    for name, val in extra_comptimes:
        lines.append(f"    comptime {name} = {val}")
    return lines


def _emit_tile_call(
    indent: str,
    ct_t: str,
    sd_a_t: str,
    sd_b_t: str,
    dst: str,
    a_arg: str,
    b_arg: str,
    b_ks: str,
    *,
    packed_b: bool = True,
    bpf_expr: str = "0",
) -> list[str]:
    if packed_b:
        return [
            f"{indent}if rows == MR and cols == NR:",
            f"{indent}    tile_mul[CDT, {ct_t}, {sd_a_t}, {sd_b_t}, MR, NV, NH, KU, {bpf_expr}, True]({dst}, n, {a_arg}, {b_arg}, {b_ks}, kcur, NR, acc)",
            f"{indent}elif rows == MR:",
            f"{indent}    tile_mul[CDT, {ct_t}, {sd_a_t}, {sd_b_t}, MR, NV, NH, KU, {bpf_expr}, False]({dst}, n, {a_arg}, {b_arg}, {b_ks}, kcur, cols, acc)",
            f"{indent}else:",
            f"{indent}    tile_rows[CDT, {ct_t}, {sd_a_t}, {sd_b_t}, MR, NV, NH, KU](rows, {dst}, n, {a_arg}, {b_arg}, {b_ks}, kcur, cols, acc)",
        ]
    return [
        f"{indent}if rows == MR and cols == NR:",
        f"{indent}    tile_mul[CDT, {ct_t}, {sd_a_t}, {sd_b_t}, MR, NV, NH, KU, {bpf_expr}, True]({dst}, n, {a_arg}, {b_arg}, {b_ks}, kcur, NR, acc)",
        f"{indent}elif cols == NR:",
        f"{indent}    tile_rows[CDT, {ct_t}, {sd_a_t}, {sd_b_t}, MR, NV, NH, KU](rows, {dst}, n, {a_arg}, {b_arg}, {b_ks}, kcur, NR, acc)",
        f"{indent}else:",
        f"{indent}    tile_edge[CDT, {ct_t}, {sd_a_t}, {sd_b_t}, MR, NV, NH, KU](rows, cols, {dst}, n, {a_arg}, {b_arg}, {b_ks}, kcur, acc)",
    ]


def _emit_c_narrow_phase(phase_id: int) -> list[str]:
    return [
        f"        if phase[unsafe_offset=0] == {phase_id}:",
        "            var tot = m * n",
        "            var lo = (wid * tot) // nw",
        "            var hi = ((wid + 1) * tot) // nw",
        "            cast_range[CT, SDT, W](c_ptr.unsafe_offset(lo), c_work.unsafe_offset(lo), hi - lo)",
        "            return",
    ]


def _emit_pack_a_loop(indent: str, dst_buf: str, pc_expr: str = "pc") -> list[str]:
    return [
        f"{indent}for ip in range(n_mp):",
        f"{indent}    var rows = min(MR, m - ip * MR)",
        f"{indent}    pack_a_panel[SDT, CDT, MR](a_ptr.unsafe_offset(ip * MR * k + {pc_expr}), k, {dst_buf}.unsafe_offset(ip * kcur * MR), rows, kcur)",
    ]


def _emit_rowdot(prob: Problem, sched: Schedule, fn_name: str) -> str:
    sdt = _MOJO_DTYPE[prob.storage_dtype]
    cdt = _MOJO_DTYPE[sched.compute_dtype]
    nw_cap = max(1, sched.active_workers())
    transpose = "True" if (prob.n > 1 or sched.pack_b == "transpose_cols") else "False"
    launcher_id = _launcher_code(sched.launcher)
    return (
        f"def {fn_name}(mut c: Matrix[{sdt}], a: Matrix[{sdt}], b: Matrix[{sdt}], mut ws: Workspace):\n"
        f"    rowdot_driver[{sdt}, {cdt}, {sched.mr}, {sched.nr_full_vecs}, {sched.ku}, {transpose}, {nw_cap}, {launcher_id}](c, a, b, ws)\n"
    )


def _emit_pfl_setup(pw_a: bool) -> list[str]:
    advance = (
        [
            "                var pc_n = pc",
            "                var t_n = t + 1",
            "                if t_n >= jt1:",
            "                    pc_n = pc + KC",
            "                    t_n = jt0",
            "                if pc_n < k and t_n < jt1 and full_calls > 0:",
        ]
        if pw_a
        else [
            "                var pc_n = pc + KC",
            "                var t_n = t",
            "                if pc_n >= k:",
            "                    pc_n = 0",
            "                    t_n = t + 1",
            "                if t_n < jt1 and full_calls > 0:",
        ]
    )
    return [
        "                var pf_src = b_ptr",
        "                var pf_groups = 1",
        "                var pf_need = 0",
        "                var steps = max(1, kcur // KU)",
        "                var full_calls = (m // MR) * npan",
        *advance,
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


def _emit_packed(hw: HardwareSpec, prob: Problem, sched: Schedule, fn_name: str) -> str:
    """Emit nc_kc_mc (a_panel_major or b_panel_major, optional shared A, and PFL)."""
    sdt = _MOJO_DTYPE[prob.storage_dtype]
    cdt = _MOJO_DTYPE[sched.compute_dtype]
    nc_val = max(1, sched.nc)
    shared_a = sched.pack_a in ("shared", "widen_shared")
    pack_a_any = sched.pack_a != "none"
    pw_a = pack_a_any and not shared_a
    b_panel_major = sched.sweep_order == "b_panel_major"
    stage_c = _needs_c_stage(prob, sched)
    ct_str = cdt if stage_c else sdt
    pfl = _compute_pfl(hw, prob, sched)
    mc_pack_a = pw_a and (sched.mc < prob.m)
    mc_blocked = (sched.mc < prob.m) and b_panel_major and (pfl <= 0) and (not mc_pack_a)
    mc_blk = max(sched.mr, (sched.mc // sched.mr) * sched.mr)
    pn_cap = max(1, sched.pn)

    extra_ct: list[tuple[str, str | int]] = [("PFL", pfl), ("PANEL_PAD", "64 // ES_CDT")]
    if mc_blocked or mc_pack_a:
        extra_ct.append(("MC_BLK", mc_blk))
    if mc_pack_a:
        extra_ct.append(("MC_PANELS", mc_blk // sched.mr))
    lines = _emit_simd_prologue(prob, sched, fn_name, ct_str=ct_str, extra_comptimes=extra_ct)
    lines += [
        f"    var nc = max(NR, (({nc_val} + NR - 1) // NR) * NR)",
        "    var jt = (n + nc - 1) // nc",
        f"    var nw = min({pn_cap}, jt)",
        "    var pan_per_chunk = (min(nc, n) + NR - 1) // NR",
        "    var kc_eff = min(KC, k)",
    ]
    need_n_mp = shared_a or (pw_a and not mc_pack_a)
    if need_n_mp:
        lines.append("    var n_mp = (m + MR - 1) // MR")
    if shared_a:
        lines.append(f"    var ap_elems = {_align64_elems('n_mp * MR * k')}")
    elif mc_pack_a:
        lines += [
            f"    var ap_per_w = {_align64_elems('MC_PANELS * MR * kc_eff')}",
            "    var ap_elems = nw * ap_per_w",
        ]
    elif pw_a:
        lines += [
            f"    var ap_per_w = {_align64_elems('n_mp * MR * kc_eff')}",
            "    var ap_elems = nw * ap_per_w",
        ]
    else:
        lines.append("    var ap_elems = 0")
    lines.append(f"    var slab_elems = {_align64_elems('pan_per_chunk * (kc_eff * NR + PANEL_PAD)')}")
    layout = _ScratchLayout()
    layout.add_elems("ap_base", "ap_elems")
    layout.add_elems("bp_base", "nw * slab_elems")
    lines.extend(layout.emit(stage_c=stage_c, need_phase=shared_a))

    caps = ["mut c_ptr", "mut c_work"] if stage_c else ["mut c_work"]
    caps.extend(["mut ap_base", "mut bp_base", "imm a_ptr", "imm b_ptr"])
    if shared_a:
        caps.append("imm phase")
    caps.extend(["imm m", "imm n", "imm k", "imm nc", "imm jt", "imm nw", "imm slab_elems"])
    if need_n_mp:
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

    lines += [
        "        var jt0 = wid * jt // nw",
        "        var jt1 = (wid + 1) * jt // nw",
        "        var bp = bp_base.unsafe_offset(wid * slab_elems)",
    ]
    if pw_a:
        lines.append("        var ap_w = ap_base.unsafe_offset(wid * ap_per_w)")

    a_expr = (
        "ap_base.unsafe_offset(pc * n_mp * MR + (ir // MR) * kcur * MR), 1, MR"
        if shared_a
        else (
            "ap_w.unsafe_offset(((ir - ic) // MR) * kcur * MR), 1, MR"
            if mc_pack_a
            else ("ap_w.unsafe_offset((ir // MR) * kcur * MR), 1, MR" if pw_a else "a_ptr.unsafe_offset(ir * k + pc), k, 1")
        )
    )
    sd_a_t = "CDT" if pack_a_any else "SDT"

    def emit_tile_call(indent: str) -> list[str]:
        out = [
            f"{indent}var rows = min(MR, m - ir)",
            f"{indent}var cols = min(NR, ncur - jp * NR)",
            f"{indent}var dst = c_work.unsafe_offset(ir * n + jc + jp * NR)",
            f"{indent}var bpan = bp.unsafe_offset(jp * (kcur * NR + PANEL_PAD))",
        ]
        if pfl <= 0:
            return out + _emit_tile_call(indent, "CT", sd_a_t, "CDT", "dst", a_expr, "bpan", "NR")
        out += [
            f"{indent}if rows == MR:",
            f"{indent}    var qq = call - (full_calls - pf_need)",
            f"{indent}    call += 1",
            f"{indent}    if qq >= 0:",
            f"{indent}        var pf_ptr = pf_src.unsafe_offset((qq // pf_groups) * steps * n + (qq % pf_groups) * PFL * (64 // size_of[Scalar[SDT]]()))",
            f"{indent}        if cols == NR:",
            f"{indent}            tile_mul_pf[CDT, CT, {sd_a_t}, CDT, MR, NV, NH, KU, PFL, True](dst, n, {a_expr}, bpan, NR, kcur, NR, acc, pf_ptr, n)",
            f"{indent}        else:",
            f"{indent}            tile_mul_pf[CDT, CT, {sd_a_t}, CDT, MR, NV, NH, KU, PFL, False](dst, n, {a_expr}, bpan, NR, kcur, cols, acc, pf_ptr, n)",
            f"{indent}    else:",
            f"{indent}        if cols == NR:",
            f"{indent}            tile_mul[CDT, CT, {sd_a_t}, CDT, MR, NV, NH, KU, 0, True](dst, n, {a_expr}, bpan, NR, kcur, NR, acc)",
            f"{indent}        else:",
            f"{indent}            tile_mul[CDT, CT, {sd_a_t}, CDT, MR, NV, NH, KU, 0, False](dst, n, {a_expr}, bpan, NR, kcur, cols, acc)",
            f"{indent}else:",
            f"{indent}    tile_rows[CDT, CT, {sd_a_t}, CDT, MR, NV, NH, KU](rows, dst, n, {a_expr}, bpan, NR, kcur, cols, acc)",
        ]
        return out

    def emit_sweep(indent: str, ir_lo: str = "0", ir_hi: str = "m") -> list[str]:
        if mc_blocked:
            return [
                f"{indent}var ic = {ir_lo}",
                f"{indent}while ic < {ir_hi}:",
                f"{indent}    var ic_hi = min({ir_hi}, ic + MC_BLK)",
                f"{indent}    for jp in range(npan):",
                f"{indent}        var ir = ic",
                f"{indent}        while ir < ic_hi:",
                *emit_tile_call(indent + "            "),
                f"{indent}            ir += MR",
                f"{indent}    ic += MC_BLK",
            ]
        if b_panel_major:
            return [
                f"{indent}for jp in range(npan):",
                f"{indent}    var ir = {ir_lo}",
                f"{indent}    while ir < {ir_hi}:",
                *emit_tile_call(indent + "        "),
                f"{indent}        ir += MR",
            ]
        return [
            f"{indent}var ir = {ir_lo}",
            f"{indent}while ir < {ir_hi}:",
            f"{indent}    for jp in range(npan):",
            *emit_tile_call(indent + "        "),
            f"{indent}    ir += MR",
        ]

    if mc_pack_a:
        lines += [
            "        for t in range(jt0, jt1):",
            "            var jc = t * nc",
            "            var ncur = min(nc, n - jc)",
            "            var npan = (ncur + NR - 1) // NR",
            "            var pc = 0",
            "            while pc < k:",
            "                var kcur = min(KC, k - pc)",
            "                pack_b_slab[SDT, CDT, NV, NH, True](b_ptr.unsafe_offset(pc * n + jc), n, bp, kcur, ncur, kcur, PANEL_PAD)",
        ]
        if pfl > 0:
            lines.extend(_emit_pfl_setup(False))
        lines += [
            "                var acc = pc > 0",
            "                var ic = 0",
            "                while ic < m:",
            "                    var ic_hi = min(m, ic + MC_BLK)",
            "                    var ip_lo = ic // MR",
            "                    var ip_hi = (ic_hi + MR - 1) // MR",
            "                    for ip in range(ip_lo, ip_hi):",
            "                        var rows = min(MR, m - ip * MR)",
            "                        pack_a_panel[SDT, CDT, MR](a_ptr.unsafe_offset(ip * MR * k + pc), k, ap_w.unsafe_offset((ip - ip_lo) * kcur * MR), rows, kcur)",
            *emit_sweep("                    ", "ic", "ic_hi"),
            "                    ic += MC_BLK",
            "                pc += KC",
        ]
    elif pw_a:
        lines += [
            "        var pc = 0",
            "        while pc < k:",
            "            var kcur = min(KC, k - pc)",
            *_emit_pack_a_loop("            ", "ap_w"),
            "            var acc = pc > 0",
            "            for t in range(jt0, jt1):",
            "                var jc = t * nc",
            "                var ncur = min(nc, n - jc)",
            "                var npan = (ncur + NR - 1) // NR",
            "                pack_b_slab[SDT, CDT, NV, NH, True](b_ptr.unsafe_offset(pc * n + jc), n, bp, kcur, ncur, kcur, PANEL_PAD)",
        ]
        if pfl > 0:
            lines.extend(_emit_pfl_setup(True))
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
            "                pack_b_slab[SDT, CDT, NV, NH, True](b_ptr.unsafe_offset(pc * n + jc), n, bp, kcur, ncur, kcur, PANEL_PAD)",
        ]
        if pfl > 0:
            lines.extend(_emit_pfl_setup(False))
        lines.append("                var acc = pc > 0")
        lines.extend(emit_sweep("                "))
        lines.append("                pc += KC")

    if stage_c:
        lines += [
            "        var j_lo = jt0 * nc",
            "        var j_hi = min(n, jt1 * nc)",
            "        if j_hi > j_lo:",
            "            for i in range(m):",
            "                var row_off = i * n + j_lo",
            "                cast_range[CT, SDT, W](c_ptr.unsafe_offset(row_off), c_work.unsafe_offset(row_off), j_hi - j_lo)",
        ]

    if shared_a:
        lines += [
            _launch_block(sched.launcher, "run_phase", "nw").rstrip("\n"),
            "    phase[unsafe_offset=0] = 1",
        ]
    lines.append(_launch_block(sched.launcher, "run_phase", "nw").rstrip("\n"))
    return "\n".join(lines) + "\n"


def _emit_ksplit(
    prob: Problem, sched: Schedule, fn_name: str, *, packed_b: bool
) -> str:
    """Emit K-split (pk > 1) kernel for either packed-B (`nc_kc_mc`) or unpacked-B (`kc_mc_nc`)."""
    pk_cap = max(1, sched.pk)
    stage_c = _needs_c_stage(prob, sched)
    pack_a_pw = sched.pack_a != "none"
    sd_a_t = "CDT" if pack_a_pw else "SDT"
    sd_b_t = "CDT" if packed_b else "SDT"
    bpf = 0 if packed_b else _bpf_for_schedule(prob, sched)
    extras: list[tuple[str, str | int]] = []
    if not packed_b:
        extras = [("BPF", bpf), ("NC", max(1, sched.nc))]

    lines = _emit_simd_prologue(prob, sched, fn_name, extra_comptimes=extras)
    if packed_b:
        lines.append(f"    var nc = max(NR, (({max(1, sched.nc)} + NR - 1) // NR) * NR)")
    lines += [
        "    var step = max(1, 64 // size_of[Scalar[SDT]]())",
        f"    var ks = max(step, (((k + step - 1) // step + {pk_cap} - 1) // {pk_cap}) * step)",
        "    var nact = max(1, (k + ks - 1) // ks)",
        "    var kc_eff = min(KC, ks)",
        "    var mn = m * n",
    ]
    if pack_a_pw:
        lines += [
            "    var n_mp = (m + MR - 1) // MR",
            f"    var ap_per = {_align64_elems('n_mp * MR * kc_eff')}",
        ]
    else:
        lines.append("    var ap_per = 0")
    if packed_b:
        lines += [
            "    var pan_per_chunk = (min(nc, n) + NR - 1) // NR",
            "    var bp_per = pan_per_chunk * kc_eff * NR",
        ]
    else:
        lines.append("    var bp_per = 0")
    lines += [
        f"    var per_w = {_align64_elems('ap_per + bp_per')}",
        "    var n_planes = nact" if stage_c else "    var n_planes = nact - 1",
        f"    var planes_elems = {_align64_elems('max(1, n_planes) * mn')}",
    ]
    layout = _ScratchLayout()
    if pack_a_pw or packed_b:
        layout.add_elems("work_buf", "nact * per_w")
    layout.add_elems("parts", "planes_elems")
    lines.extend(layout.emit(stage_c=False, need_phase=True, emit_c_work=False))

    job_caps = ["mut c_ptr", "mut parts"]
    if pack_a_pw or packed_b:
        job_caps.append("mut work_buf")
    job_caps += ["imm a_ptr", "imm b_ptr", "imm phase", "imm m", "imm n", "imm k", "imm ks", "imm kc_eff", "imm nact", "imm mn"]
    if pack_a_pw or packed_b:
        job_caps.append("imm per_w")
    if pack_a_pw:
        job_caps.append("imm n_mp")
    if packed_b:
        job_caps += ["imm ap_per", "imm nc"]

    lines += [
        f"    def job(wid: Int) {{{', '.join(job_caps)}}}:",
        "        if phase[unsafe_offset=0] == 0:",
        "            var k0 = min(k, wid * ks)",
        "            var k1 = min(k, k0 + ks)",
        "            if k0 >= k1:",
        "                return",
    ]
    if pack_a_pw:
        lines.append("            var ap_w = work_buf.unsafe_offset(wid * per_w)")
    if packed_b:
        lines.append("            var bp_w = work_buf.unsafe_offset(wid * per_w + ap_per)")
    if not stage_c:
        lines.append("            var write_direct_c = wid == 0")

    a_arg = "ap_w.unsafe_offset((ir // MR) * kcur * MR), 1, MR" if pack_a_pw else "a_ptr.unsafe_offset(ir * k + pc), k, 1"
    b_arg = "bpan, NR" if packed_b else "bp, n"
    bpf_expr = "0" if packed_b else "BPF"

    def _ks_tile(indent: str, ct_t: str, dst_expr: str) -> list[str]:
        return _emit_tile_call(
            indent, ct_t, sd_a_t, sd_b_t, dst_expr, a_arg, *b_arg.split(", "),
            packed_b=packed_b, bpf_expr=bpf_expr,
        )

    def _ks_store_dispatch(indent: str, c_off: str) -> list[str]:
        if stage_c:
            return [
                f"{indent}var plane_off = wid * mn",
                f"{indent}var dst_p = parts.unsafe_offset(plane_off + {c_off})",
                *_ks_tile(indent, "CDT", "dst_p"),
            ]
        return [
            f"{indent}if write_direct_c:",
            f"{indent}    var dst_c = c_ptr.unsafe_offset({c_off})",
            *_ks_tile(indent + "    ", "SDT", "dst_c"),
            f"{indent}else:",
            f"{indent}    var plane_off = (wid - 1) * mn",
            f"{indent}    var dst_p = parts.unsafe_offset(plane_off + {c_off})",
            *_ks_tile(indent + "    ", "CDT", "dst_p"),
        ]

    if packed_b:
        lines += [
            "            var jc = 0",
            "            while jc < n:",
            "                var ncur = min(nc, n - jc)",
            "                var npan = (ncur + NR - 1) // NR",
            "                var pc = k0",
            "                var first = True",
            "                while pc < k1:",
            "                    var kcur = min(kc_eff, k1 - pc)",
            "                    pack_b_slab[SDT, CDT, NV, NH, True](b_ptr.unsafe_offset(pc * n + jc), n, bp_w, kcur, ncur, kcur)",
            *(_emit_pack_a_loop("                    ", "ap_w") if pack_a_pw else []),
            "                    var acc = not first",
            "                    var ir = 0",
            "                    while ir < m:",
            "                        var rows = min(MR, m - ir)",
            "                        for jp in range(npan):",
            "                            var cols = min(NR, ncur - jp * NR)",
            "                            var bpan = bp_w.unsafe_offset(jp * kcur * NR)",
            *_ks_store_dispatch("                            ", "ir * n + jc + jp * NR"),
            "                        ir += MR",
            "                    pc += kc_eff",
            "                    first = False",
            "                jc += nc",
        ]
    else:
        gemv_ks_lines: list[str] = []
        if prob.m == 1 and sched.mr == 1 and not pack_a_pw:
            if stage_c:
                gemv_ks_lines = [
                    "            if m == 1:",
                    "                gemv_row_block[CDT, CDT, SDT, SDT, BPF](parts.unsafe_offset(wid * mn), a_ptr, b_ptr, n, 0, n, k0, k1)",
                    "                return",
                ]
            else:
                gemv_ks_lines = [
                    "            if m == 1:",
                    "                if write_direct_c:",
                    "                    gemv_row_block[CDT, SDT, SDT, SDT, BPF](c_ptr, a_ptr, b_ptr, n, 0, n, k0, k1)",
                    "                else:",
                    "                    gemv_row_block[CDT, CDT, SDT, SDT, BPF](parts.unsafe_offset((wid - 1) * mn), a_ptr, b_ptr, n, 0, n, k0, k1)",
                    "                return",
                ]
        lines += [
            *gemv_ks_lines,
            "            var pc = k0",
            "            var first = True",
            "            while pc < k1:",
            "                var kcur = min(kc_eff, k1 - pc)",
            "                var acc = not first",
            *(_emit_pack_a_loop("                ", "ap_w") if pack_a_pw else []),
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
            *_ks_store_dispatch("                            ", "ir * n + jr"),
            "                            jr += NR",
            "                        ir += MR",
            "                    jc += NC",
            "                pc += kc_eff",
            "                first = False",
        ]

    lines += [
        "            return",
        "        var lo = (wid * mn) // nact",
        "        var hi = ((wid + 1) * mn) // nact",
        "        var idx = lo",
    ]
    if stage_c:
        lines += [
            "        while idx + W <= hi:",
            "            var sv = parts.unsafe_load[width=W](offset=idx)",
            "            for w in range(1, nact):",
            "                sv += parts.unsafe_load[width=W](offset = w * mn + idx)",
            "            c_ptr.unsafe_store(offset=idx, val=sv.cast[SDT]())",
            "            idx += W",
            "        while idx < hi:",
            "            var s = parts[unsafe_offset=idx]",
            "            for w in range(1, nact):",
            "                s += parts[unsafe_offset = w * mn + idx]",
            "            c_ptr[unsafe_offset=idx] = s.cast[SDT]()",
            "            idx += 1",
        ]
    else:
        lines += [
            "        while idx + W <= hi:",
            "            var sv = c_ptr.unsafe_load[width=W](offset=idx).cast[CDT]()",
            "            for p in range(1, nact):",
            "                sv += parts.unsafe_load[width=W](offset = (p - 1) * mn + idx)",
            "            c_ptr.unsafe_store(offset=idx, val=sv.cast[SDT]())",
            "            idx += W",
            "        while idx < hi:",
            "            var s = c_ptr[unsafe_offset=idx].cast[CDT]()",
            "            for p in range(1, nact):",
            "                s += parts[unsafe_offset = (p - 1) * mn + idx]",
            "            c_ptr[unsafe_offset=idx] = s.cast[SDT]()",
            "            idx += 1",
        ]
    launch_many = (
        "        parallelize(job, nact, nact)"
        if sched.launcher == "parallelize"
        else ("        job(0)" if sched.launcher == "serial" else "        fork_join(job, nact)")
    )
    lines += [
        "    if nact == 1:",
        "        job(0)",
        *(["        phase[unsafe_offset=0] = 1", "        job(0)"] if stage_c else []),
        "    else:",
        launch_many,
        "        phase[unsafe_offset=0] = 1",
        launch_many,
    ]
    return "\n".join(lines) + "\n"


def _emit_grid2d(prob: Problem, sched: Schedule, fn_name: str) -> str:
    """Emit grid2d_col or grid2d_rowblock schedule."""
    sdt = _MOJO_DTYPE[prob.storage_dtype]
    cdt = _MOJO_DTYPE[sched.compute_dtype]
    nc_val = max(1, sched.nc)
    rowblock = sched.loop_order == "grid2d_rowblock"
    pack_a = sched.pack_a == "per_worker"
    stage_c = _needs_c_stage(prob, sched)
    ct_str = cdt if stage_c else sdt
    nw_cap = max(1, sched.active_workers())

    lines = _emit_simd_prologue(
        prob, sched, fn_name, ct_str=ct_str, extra_comptimes=[("MB", max(1, sched.mc // sched.mr))]
    )
    lines += [
        "    var num_mp = (m + MR - 1) // MR",
        "    var num_np = (n + NR - 1) // NR",
        "    var total = num_mp * num_np",
        f"    var nw = min({nw_cap}, total)",
        "    var grp = 1" if not rowblock else f"    var grp = max(1, ({nc_val} + NR - 1) // NR)",
        "    var kc_eff = min(KC, k)",
        f"    var b_per_w = {_align64_elems('grp * kc_eff * NR')}",
        (
            f"    var a_per_w = {_align64_elems(('MB * ' if rowblock else '') + 'MR * kc_eff')}"
            if pack_a
            else "    var a_per_w = 0"
        ),
        "    var per_w = b_per_w + a_per_w",
    ]
    layout = _ScratchLayout()
    layout.add_elems("work_buf", "nw * per_w")
    lines.extend(layout.emit(stage_c=stage_c, need_phase=stage_c))

    sd_a_t = "CDT" if pack_a else "SDT"
    g_caps = ["mut c_ptr", "mut c_work"] if stage_c else ["mut c_work"]
    g_caps += ["mut work_buf", "imm a_ptr", "imm b_ptr", "imm m", "imm n", "imm k", "imm num_mp", "imm total", "imm nw", "imm grp", "imm kc_eff", "imm per_w"]
    if pack_a:
        g_caps.append("imm b_per_w")
    if stage_c:
        g_caps.append("imm phase")
    lines.append(f"    def run_phase(wid: Int) {{{', '.join(g_caps)}}}:")
    if stage_c:
        lines.extend(_emit_c_narrow_phase(1))
    lines += [
        "        var t0 = wid * total // nw",
        "        var t1 = (wid + 1) * total // nw",
        "        if t0 >= t1:",
        "            return",
        "        var cp_lo = t0 // num_mp",
        "        var cp_hi = (t1 - 1) // num_mp + 1",
        "        var bp = work_buf.unsafe_offset(wid * per_w)",
        *(["        var ap = bp.unsafe_offset(b_per_w)"] if pack_a else []),
        "        var g0 = cp_lo",
        "        while g0 < cp_hi:",
        "            var g1 = min(cp_hi, g0 + grp)",
        "            var g_cols = min((g1 - g0) * NR, n - g0 * NR)",
        "            var pc = 0",
        "            while pc < k:",
        "                var kcur = min(kc_eff, k - pc)",
        "                var acc = pc > 0",
        "                pack_b_slab[SDT, CDT, NV, NH, True](b_ptr.unsafe_offset(pc * n + g0 * NR), n, bp, kcur, g_cols, kcur)",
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
            *_emit_tile_call("                            ", "CT", sd_a_t, "CDT", "dst", a_arg, "bpan", "NR"),
            "                    gr += MB",
        ]
    else:
        a_arg = "ap, 1, MR" if pack_a else "a_ptr.unsafe_offset(ir * k + pc), k, 1"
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
            *(
                ["                        pack_a_panel[SDT, CDT, MR](a_ptr.unsafe_offset(ir * k + pc), k, ap, rows, kcur)"]
                if pack_a
                else []
            ),
            *_emit_tile_call("                        ", "CT", sd_a_t, "CDT", "dst", a_arg, "bpan", "NR"),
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


def _emit_mc_kc_nc(prob: Problem, sched: Schedule, fn_name: str) -> str:
    """Emit M-split/serial nopack, shared_all B, widened pre-packed, or thin-N kc-outer paths."""
    sdt = _MOJO_DTYPE[prob.storage_dtype]
    cdt = _MOJO_DTYPE[sched.compute_dtype]
    pm_cap = max(1, sched.pm)
    shared_a = sched.pack_a == "widen_shared"
    pw_a = sched.pack_a == "widen_per_worker"
    shared_b = sched.pack_b in ("shared_all", "widen_shared")
    pw_b = sched.pack_b == "widen_per_worker"
    k_outer = pw_b or (sched.loop_order == "kc_mc_nc")
    needs_pw = pw_a or pw_b
    needs_phase0 = shared_a or shared_b
    stage_c = _needs_c_stage(prob, sched)
    needs_phase = needs_phase0 or stage_c
    ct_str = cdt if stage_c else sdt
    sd_a_t = cdt if (shared_a or pw_a) else sdt
    sd_b_t = cdt if (shared_b or pw_b) else sdt
    step_k = "kc_eff" if (k_outer or needs_pw) else "KC"

    lines = _emit_simd_prologue(prob, sched, fn_name, ct_str=ct_str)
    lines += [
        "    var n_mp = (m + MR - 1) // MR",
        f"    var nw = min({pm_cap}, n_mp)",
    ]
    if shared_b or pw_b:
        lines.append("    var npan = (n + NR - 1) // NR")
    if k_outer or needs_pw:
        lines.append("    var kc_eff = min(KC, k)")

    layout = _ScratchLayout()
    if shared_a:
        lines.append(f"    var ap_all_elems = {_align64_elems('m * k')}")
        layout.add_elems("ap_all", "ap_all_elems")
    if shared_b:
        lines.append(f"    var bp_all_elems = {_align64_elems('npan * k * NR')}")
        layout.add_elems("bp_all", "bp_all_elems")
    if needs_pw:
        lines += [
            f"    var ap_w = {_align64_elems('MR * kc_eff')}" if pw_a else "    var ap_w = 0",
            f"    var bp_w = {_align64_elems('npan * kc_eff * NR')}" if pw_b else "    var bp_w = 0",
            "    var per_w = ap_w + bp_w",
        ]
        layout.add_elems("work_buf", "nw * per_w")
    lines.extend(layout.emit(stage_c=stage_c, need_phase=needs_phase, has_work=(needs_phase0 or needs_pw)))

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
    if k_outer or needs_pw:
        captures.append("imm kc_eff")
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
                "            pack_b_slab[SDT, CDT, NV, NH, False](b_ptr.unsafe_offset(k0 * n), n, bp_all.unsafe_offset(k0 * NR), k1 - k0, n, k)",
            ]
        if shared_a:
            lines += [
                "            var i0 = (wid * m) // nw",
                "            var i1 = ((wid + 1) * m) // nw",
                "            var off_a = i0 * k",
                "            cast_range[SDT, CDT, W](ap_all.unsafe_offset(off_a), a_ptr.unsafe_offset(off_a), (i1 - i0) * k)",
            ]
        lines.append("            return")
    if stage_c:
        lines.extend(_emit_c_narrow_phase(compute_phase + 1))

    lines += [
        "        var ip0 = (wid * n_mp) // nw",
        "        var ip1 = ((wid + 1) * n_mp) // nw",
    ]
    a_src_base = "ap_all" if shared_a else "a_ptr"

    def _emit_row_panel_b(indent: str) -> list[str]:
        a_expr = "ap" if pw_a else f"{a_src_base}.unsafe_offset(i0 * k + pc)"
        a_arg = f"{a_expr}, 1, MR" if pw_a else f"{a_expr}, k, 1"
        block: list[str] = []
        if pw_a:
            block.append(f"{indent}pack_a_panel[SDT, CDT, MR]({a_src_base}.unsafe_offset(i0 * k + pc), k, ap, rows, kcur)")
        if shared_b or pw_b:
            bpan_expr = "bp_all.unsafe_offset(jp * k * NR + pc * NR)" if shared_b else "bp.unsafe_offset(jp * kcur * NR)"
            block += [
                f"{indent}for jp in range(npan):",
                f"{indent}    var cols = min(NR, n - jp * NR)",
                f"{indent}    var bpan = {bpan_expr}",
                f"{indent}    var dst = c_work.unsafe_offset(i0 * n + jp * NR)",
                *_emit_tile_call(indent + "    ", "CT", sd_a_t, sd_b_t, "dst", a_arg, "bpan", "NR"),
            ]
        else:
            block += [
                f"{indent}var j = 0",
                f"{indent}while j < n:",
                f"{indent}    var cols = min(NR, n - j)",
                f"{indent}    var dst = c_work.unsafe_offset(i0 * n + j)",
                f"{indent}    var bp = b_ptr.unsafe_offset(pc * n + j)",
                *_emit_tile_call(indent + "    ", "CT", sd_a_t, sd_b_t, "dst", a_arg, "bp", "n", packed_b=False),
                f"{indent}    j += NR",
            ]
        return block

    if k_outer:
        if pw_b:
            lines.append("        var bp = work_buf.unsafe_offset(wid * per_w)")
            if pw_a:
                lines.append("        var ap = bp.unsafe_offset(bp_w)")
        lines += [
            "        var pc = 0",
            "        while pc < k:",
            f"            var kcur = min({step_k}, k - pc)",
            "            var acc = pc > 0",
            *(["            pack_b_slab[SDT, CDT, NV, NH, True](b_ptr.unsafe_offset(pc * n), n, bp, kcur, n, kcur)"] if pw_b else []),
            "            for ip in range(ip0, ip1):",
            "                var i0 = ip * MR",
            "                var rows = min(MR, m - i0)",
            *_emit_row_panel_b("                "),
            f"            pc += {step_k}",
        ]
    else:
        if pw_a:
            lines.append("        var ap = work_buf.unsafe_offset(wid * per_w)")
        lines += [
            "        for ip in range(ip0, ip1):",
            "            var i0 = ip * MR",
            "            var rows = min(MR, m - i0)",
            "            var pc = 0",
            "            while pc < k:",
            f"                var kcur = min({step_k}, k - pc)",
            "                var acc = pc > 0",
            *_emit_row_panel_b("                "),
            f"                pc += {step_k}",
        ]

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


def _emit_kc_mc_nc(prob: Problem, sched: Schedule, fn_name: str) -> str:
    """Emit column-split nopack/prefetch_ncols kc_mc_nc path."""
    sdt = _MOJO_DTYPE[prob.storage_dtype]
    cdt = _MOJO_DTYPE[sched.compute_dtype]
    bpf = _bpf_for_schedule(prob, sched)
    stage_c = _needs_c_stage(prob, sched)
    ct_str = cdt if stage_c else sdt
    pack_a_pw = sched.pack_a in ("widen_per_worker", "per_worker")
    sd_a_t = cdt if pack_a_pw else sdt
    pn_cap = max(1, sched.pn)

    lines = _emit_simd_prologue(
        prob, sched, fn_name, ct_str=ct_str, extra_comptimes=[("BPF", bpf), ("NC", max(1, sched.nc))]
    )
    lines += [
        "    var vecs = (n + W - 1) // W",
        f"    var nw = min({pn_cap}, vecs)",
        "    var kc_eff = min(KC, k)",
    ]
    layout = _ScratchLayout()
    if pack_a_pw:
        lines += [
            "    var n_mp = (m + MR - 1) // MR",
            f"    var ap_per = {_align64_elems('n_mp * MR * kc_eff')}",
        ]
        layout.add_elems("ap_buf", "nw * ap_per")
    lines.extend(layout.emit(stage_c=stage_c, need_phase=stage_c, has_work=pack_a_pw))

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
        lines.extend(_emit_c_narrow_phase(1))
    gemv_kc_lines: list[str] = []
    if prob.m == 1 and sched.mr == 1 and not pack_a_pw and sched.pm == 1:
        gemv_kc_lines = [
            "        if m == 1:",
            "            gemv_row_block[CDT, CT, SDT, SDT, BPF](c_work, a_ptr, b_ptr, n, j0, j1, 0, k)",
            "            return",
        ]
    a_arg = "ap_w.unsafe_offset((ir // MR) * kcur * MR), 1, MR" if pack_a_pw else "a_ptr.unsafe_offset(ir * k + pc), k, 1"
    lines += [
        "        var j0 = ((wid * vecs) // nw) * W",
        "        var j1 = min(n, (((wid + 1) * vecs) // nw) * W)",
        "        if j0 >= j1:",
        "            return",
        *gemv_kc_lines,
        *(["        var ap_w = ap_buf.unsafe_offset(wid * ap_per)"] if pack_a_pw else []),
        "        var pc = 0",
        "        var first = True",
        "        while pc < k:",
        "            var kcur = min(kc_eff, k - pc)",
        "            var acc = not first",
        *(_emit_pack_a_loop("            ", "ap_w") if pack_a_pw else []),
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
        *_emit_tile_call("                        ", "CT", sd_a_t, "SDT", "dst", a_arg, "bp", "n", packed_b=False, bpf_expr="BPF"),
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


def _emit_amx(prob: Problem, sched: Schedule, fn_name: str) -> str:
    """Emit AMX bf16/f16 GEMM wrapper delegating to `amx_gemm_core`."""
    sdt = _MOJO_DTYPE[prob.storage_dtype]
    cdt = _MOJO_DTYPE[sched.compute_dtype]
    tm = sched.mr // 16
    tn = sched.nr_full_vecs
    nr_val = tn * 16
    kc_val = max(32, sched.kc)
    nc_val = max(nr_val, sched.nc)
    pack_a_en = sched.pack_a in ("per_worker", "widen_per_worker")
    same_dt = prob.storage_dtype == sched.compute_dtype
    always_pack_a = "True" if (pack_a_en or not same_dt) else "False"
    disp_param = f"[{sdt}, Precision.FAST]" if prob.allow_fast else ""
    target_gate = (
        "CompilationTarget.has_intel_amx()"
        if sched.compute_dtype == DType.BF16
        else "(CompilationTarget.has_intel_amx() and CompilationTarget._has_feature['amx-fp16']())"
    )
    if sched.pm > 1 and sched.pn == 1 and not sched.grid_2d:
        mode_id = 0
        nw_cap = max(1, sched.pm)
    elif sched.pn > 1 and sched.pm == 1 and not sched.grid_2d:
        mode_id = 1
        nw_cap = max(1, sched.pn)
    else:
        mode_id = 2
        nw_cap = max(1, sched.active_workers())
    pack_b_panel = "True" if sched.pack_b == "per_worker_panel" else "False"
    b_stream_t1 = "True" if ((sched.pack_b == "per_worker_group") and (nc_val > nr_val)) else "False"
    launcher_id = _launcher_code(sched.launcher)

    lines = [
        f"def {fn_name}(mut c: Matrix[{sdt}], a: Matrix[{sdt}], b: Matrix[{sdt}], mut ws: Workspace):",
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
        f"        comptime B_STREAM_T1 = {b_stream_t1}",
        f"        amx_gemm_core[SDT, CDT, TM, TN, KC, NC, {mode_id}, {always_pack_a}, {pack_b_panel}, B_STREAM_T1, {nw_cap}, {launcher_id}](",
        "            c, a, b, ws",
        "        )",
    ]
    return "\n".join(lines) + "\n"


def emit_kernel_fn(hw: HardwareSpec, prob: Problem, sched: Schedule, fn_name: str) -> str:
    """Emit one standalone Mojo GEMM kernel implementing `(prob, sched)`."""
    if not can_emit(hw, prob, sched):
        raise ValueError(f"cannot emit schedule {sched} for {prob} on {hw.name}")
    if sched.engine == "amx":
        return _emit_amx(prob, sched, fn_name)
    if sched.vec_axis == "k":
        return _emit_rowdot(prob, sched, fn_name)
    if sched.pk > 1:
        return _emit_ksplit(prob, sched, fn_name, packed_b=(sched.loop_order == "nc_kc_mc"))
    if sched.loop_order == "nc_kc_mc":
        return _emit_packed(hw, prob, sched, fn_name)
    if sched.loop_order in ("grid2d_col", "grid2d_rowblock"):
        return _emit_grid2d(prob, sched, fn_name)
    if sched.loop_order == "mc_kc_nc" or (sched.loop_order == "kc_mc_nc" and sched.pm > 1):
        return _emit_mc_kc_nc(prob, sched, fn_name)
    return _emit_kc_mc_nc(prob, sched, fn_name)


def emit_module_header(*, include_bench: bool = True, include_amx: bool = True) -> str:
    """Return standard imports shared by generated Mojo tests, kernels, and benchmarks."""
    lines = ["from matmul import Matrix, matmul_dispatch"]
    if include_amx:
        lines.append("from matmul.amx import amx_usable")
    lines.append("from matmul.fork_join import fork_join")
    if include_bench or include_amx:
        lines.append("from matmul.precision import Precision")
    if include_bench:
        lines += [
            "from matmul.sol import (",
            "    amx_bf16_peak_gflops,",
            "    dram_read_bw_gbs,",
            "    fma_peak_gflops,",
            "    l3_read_bw_gbs,",
            ")",
            "from matmul.cpu_cache import l3_cache_size",
        ]
    rt_syms = [
        "Workspace",
        *(["amx_gemm_core"] if include_amx else []),
        "cast_range",
        "gemv_row_block",
        "pack_a_panel",
        "pack_b_slab",
        "rowdot_driver",
        "tile_edge",
        "tile_mul",
        "tile_mul_pf",
        "tile_rows",
    ]
    lines += [
        "from solver.mojo_rt import (",
        *[f"    {sym}," for sym in rt_syms],
        ")",
        "from max.algorithm import parallelize",
        "from std.math import abs, sqrt" if include_bench else "from std.math import abs",
        (
            "from std.sys import CompilationTarget, argv, num_physical_cores, simd_width_of, size_of"
            if include_bench
            else "from std.sys import CompilationTarget, simd_width_of, size_of"
        ),
    ]
    if include_bench:
        lines.append("from std.collections import List")
    lines.append("from std.time import perf_counter_ns")
    return "\n".join(lines) + "\n"


def _tol_for_dtype(dt: DType, allow_fast: bool = False) -> tuple[float, str]:
    if allow_fast and dt in (DType.F32, DType.F16):
        return 5e-2, "rel"
    if dt == DType.F64:
        return 1e-7, "abs"
    if dt == DType.F32:
        return 2e-4, "rel"
    return 2.5e-2, "rel"


_VERIFY_MATCH_MOJO = """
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
"""


def emit_test_file(
    cases: Sequence[tuple[str, HardwareSpec, Problem, Schedule]],
) -> str:
    """Emit a self-contained Mojo correctness test against a clean scalar reference."""
    has_amx = any(sched.engine == "amx" for _, _, _, sched in cases)
    parts = [
        '"""Generated numerical correctness suite across all schedule families."""\n',
        emit_module_header(include_bench=False, include_amx=has_amx),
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
""",
        _VERIFY_MATCH_MOJO,
    ]

    runners: list[str] = []
    calls: list[str] = []
    for idx, (label, hw, prob, sched) in enumerate(cases):
        fn_name = f"k_{idx}"
        parts.append(emit_kernel_fn(hw, prob, sched, fn_name))
        sdt = _MOJO_DTYPE[prob.storage_dtype]
        tol, mode = _tol_for_dtype(prob.storage_dtype, allow_fast=prob.allow_fast)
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
            f"    _verify_match('{label}', c, ref_m, {tol}, {use_rel}, False)\n"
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


_BENCH_HELPERS_MOJO = """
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
""" + _VERIFY_MATCH_MOJO + """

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
"""


def _emit_summarize_mojo(with_rel: bool) -> str:
    fn_name = "_summarize_tournament" if with_rel else "_summarize"
    rel_param = "    rel_ep: List[Float64],\n" if with_rel else ""
    rel_init = "    var sum_rel = Float64(0.0)\n" if with_rel else ""
    rel_accum = "        sum_rel += rel_ep[i]\n" if with_rel else ""
    rel_mean = "    var mean_rel = sum_rel / Float64(n)\n    var var_rel = Float64(0.0)\n" if with_rel else ""
    rel_var = "        var drel = rel_ep[i] - mean_rel\n        var_rel += drel * drel\n" if with_rel else ""
    rel_sd = "    var sd_rel = sqrt(var_rel / Float64(max(1, n - 1)))\n" if with_rel else ""
    rel_print = '        "rel=" + String(mean_rel),\n        "rel_sd=" + String(sd_rel),\n' if with_rel else ""
    return (
        f"\ndef {fn_name}(\n"
        f"    name: String,\n"
        f"    g_ep: List[Float64],\n"
        f"    d_ep: List[Float64],\n"
        f"{rel_param}"
        f"    roof_sol: Float64,\n"
        f"    ach_sol: Float64,\n"
        f"    pred_gf: Float64,\n"
        f"):\n"
        f"    var n = len(g_ep)\n"
        f"    var sum_g = Float64(0.0)\n"
        f"    var sum_d = Float64(0.0)\n"
        f"    var sum_r = Float64(0.0)\n"
        f"{rel_init}"
        f"    for i in range(n):\n"
        f"        sum_g += g_ep[i]\n"
        f"        sum_d += d_ep[i]\n"
        f"        sum_r += g_ep[i] / max(Float64(1e-9), d_ep[i])\n"
        f"{rel_accum}"
        f"    var mean_g = sum_g / Float64(n)\n"
        f"    var mean_d = sum_d / Float64(n)\n"
        f"    var mean_r = sum_r / Float64(n)\n"
        f"    var var_r = Float64(0.0)\n"
        f"{rel_mean}"
        f"    for i in range(n):\n"
        f"        var diff = g_ep[i] / max(Float64(1e-9), d_ep[i]) - mean_r\n"
        f"        var_r += diff * diff\n"
        f"{rel_var}"
        f"    var sd_r = sqrt(var_r / Float64(max(1, n - 1)))\n"
        f"{rel_sd}"
        f"    var lo = mean_r - 2.0 * sd_r\n"
        f"    var hi = mean_r + 2.0 * sd_r\n"
        f'    var verdict = "WIN" if lo > 1.0 else ("LOSE" if hi < 1.0 else "tie")\n'
        f"    var pct_r = 100.0 * mean_g / max(Float64(1e-9), roof_sol)\n"
        f"    var pct_a = 100.0 * mean_g / max(Float64(1e-9), ach_sol)\n"
        f"    var mod_err = 100.0 * (mean_g / max(Float64(1e-9), pred_gf) - 1.0)\n"
        f"    print(\n"
        f'        "BENCH", name,\n'
        f'        "gen=" + String(mean_g),\n'
        f'        "disp=" + String(mean_d),\n'
        f'        "ratio=" + String(mean_r),\n'
        f'        "sd=" + String(sd_r),\n'
        f"        verdict,\n"
        f'        "rSOL=" + String(pct_r),\n'
        f'        "achSOL=" + String(pct_a),\n'
        f'        "pred=" + String(pred_gf),\n'
        f'        "err=" + String(mod_err),\n'
        f"{rel_print}"
        f"    )\n"
    )


def _case_bench_meta(case: BenchSpec) -> tuple[float, str, float]:
    from solver.cost_model import evaluate

    cost = evaluate(case.hw, case.prob, case.sched)
    eff = case.hw.achievable_efficiency(case.sched.engine, case.sched.compute_dtype)
    peak_expr = (
        "amx_peak"
        if case.sched.engine == "amx"
        else ("f64_peak" if case.sched.compute_dtype == DType.F64 else "f32_peak")
    )
    return cost.gflops, peak_expr, eff


def calibrated_sol_tuple(hw: HardwareSpec) -> tuple[float, float, float, float, float, int]:
    """Derive `(f64_peak, f32_peak, amx_peak, l3_bw_gbs, dram_bw_gbs, l3_sz)` from `hw`."""
    cores = max(1, hw.cores)
    simd_ghz = hw.effective_ghz("simd", cores)
    f64_peak = float(cores) * hw.peak_flops_per_cycle_per_core(DType.F64, "simd") * simd_ghz
    f32_peak = float(cores) * hw.peak_flops_per_cycle_per_core(DType.F32, "simd") * simd_ghz
    amx_peak = 0.0
    if hw.amx is not None and hw.amx.supports_bf16:
        amx_ghz = hw.effective_ghz("amx", cores)
        amx_peak = float(cores) * hw.peak_flops_per_cycle_per_core(DType.BF16, "amx") * amx_ghz
    l3_bw = float(cores) * hw.l3.effective_bw_bpc(cores) * simd_ghz
    dram_bw = float(cores) * hw.dram.effective_bw_bpc(cores) * simd_ghz
    l3_sz = max(1, int(hw.l3.capacity_bytes))
    return (f64_peak, f32_peak, amx_peak, l3_bw, dram_bw, l3_sz)


def _emit_bench_main(
    epochs: int,
    runs: int,
    body: str,
    *,
    allow_only: bool,
    calibrated_sol: tuple[float, float, float, float, float, int] | None = None,
) -> str:
    only_decl = "    var only = String('')\n" if allow_only else ""
    only_arg = (
        "        elif arg == '--only' and i + 1 < len(args):\n"
        "            only = String(args[i + 1])\n"
        "            i += 1\n"
        if allow_only
        else ""
    )
    if calibrated_sol is None:
        sol_lines = (
            f"    var l3_sz = l3_cache_size()\n"
            f"    var l3_bw = l3_read_bw_gbs()\n"
            f"    var dram_bw = dram_read_bw_gbs()\n"
            f"    var f64_peak = fma_peak_gflops[DType.float64]()\n"
            f"    var f32_peak = fma_peak_gflops[DType.float32]()\n"
            f"    var amx_peak = amx_bf16_peak_gflops()\n"
        )
    else:
        f64_p, f32_p, amx_p, l3_bw, dram_bw, l3_sz = calibrated_sol
        sol_lines = (
            f"    var l3_sz = {int(l3_sz)}\n"
            f"    var l3_bw = Float64({l3_bw:.6f})\n"
            f"    var dram_bw = Float64({dram_bw:.6f})\n"
            f"    var f64_peak = Float64({f64_p:.6f})\n"
            f"    var f32_peak = Float64({f32_p:.6f})\n"
            f"    var amx_peak = Float64({amx_p:.6f})\n"
        )
    return (
        f"def main() raises:\n"
        f"    var args = argv()\n"
        f"    var epochs = {epochs}\n"
        f"    var runs = {runs}\n"
        f"{only_decl}"
        f"    var i = 1\n"
        f"    while i < len(args):\n"
        f"        var arg = String(args[i])\n"
        f"        if arg == '--epochs' and i + 1 < len(args):\n"
        f"            epochs = Int(String(args[i + 1]))\n"
        f"            i += 1\n"
        f"        elif arg == '--runs' and i + 1 < len(args):\n"
        f"            runs = Int(String(args[i + 1]))\n"
        f"            i += 1\n"
        f"{only_arg}"
        f"        i += 1\n"
        f"    _warm_pool()\n"
        f"{sol_lines}"
        f"    print('SOL_CEILINGS f64=' + String(f64_peak) + ' f32=' + String(f32_peak) + ' amx=' + String(amx_peak) + ' l3_gbs=' + String(l3_bw) + ' dram_gbs=' + String(dram_bw) + ' l3_sz=' + String(l3_sz))\n"
        f"    var ws = Workspace()\n"
        f"{body}"
    )


def emit_bench_file(
    cases: Sequence[BenchSpec],
    epochs: int = 10,
    runs: int = 12,
    calibrated_sol: tuple[float, float, float, float, float, int] | None = None,
) -> str:
    """Emit a compiled A/B benchmark harness against matmul_dispatch with SOL metrics."""
    has_amx = any(case.sched.engine == "amx" for case in cases)
    parts = [
        '"""Generated A/B benchmark harness with in-process SOL ceilings."""\n',
        emit_module_header(include_bench=True, include_amx=has_amx),
        _BENCH_HELPERS_MOJO,
        _emit_summarize_mojo(with_rel=False),
    ]

    runners: list[str] = []
    calls: list[str] = []
    for idx, case in enumerate(cases):
        fn_name = f"k_{idx}"
        parts.append(emit_kernel_fn(case.hw, case.prob, case.sched, fn_name))
        sdt = _MOJO_DTYPE[case.prob.storage_dtype]
        pred_gf, peak_expr, eff = _case_bench_meta(case)
        elem_b = case.prob.storage_dtype.bytes
        disp_param = f"[{sdt}, Precision.FAST]" if case.prob.allow_fast else ""
        tol, mode = _tol_for_dtype(case.prob.storage_dtype, allow_fast=case.prob.allow_fast)
        use_rel = "True" if mode == "rel" else "False"
        runners.append(
            f"def _bench_{idx}(\n"
            f"    mut ws: Workspace, epochs: Int, runs: Int,\n"
            f"    l3_bw: Float64, dram_bw: Float64, l3_sz: Int,\n"
            f"    f64_peak: Float64, f32_peak: Float64, amx_peak: Float64,\n"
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
            f"    _summarize('{case.name}', g_ep, d_ep, sol_pair[0], sol_pair[1], {pred_gf})\n"
        )
        calls.append(
            f"    if only == '' or only in String('{case.name}'):\n"
            f"        _bench_{idx}(ws, epochs, runs, l3_bw, dram_bw, l3_sz, f64_peak, f32_peak, amx_peak)\n"
        )

    parts.extend(runners)
    parts.append(
        _emit_bench_main(
            epochs,
            runs,
            "".join(calls),
            allow_only=True,
            calibrated_sol=calibrated_sol,
        )
    )
    return "\n".join(parts) + "\n"


def _emit_tournament_runner_fn(
    runner_name: str,
    fn_prefix: str,
    prob: Problem,
    specs: Sequence[BenchSpec],
) -> tuple[list[str], str]:
    sdt = _MOJO_DTYPE[prob.storage_dtype]
    elem_b = prob.storage_dtype.bytes
    disp_param = f"[{sdt}, Precision.FAST]" if prob.allow_fast else ""
    tol, mode = _tol_for_dtype(prob.storage_dtype, allow_fast=prob.allow_fast)
    use_rel = "True" if mode == "rel" else "False"
    ncand = len(specs)

    kernel_defs: list[str] = []
    meta: list[tuple[str, float, str, float]] = []
    for idx, case in enumerate(specs):
        fn_name = f"{fn_prefix}_{idx}"
        kernel_defs.append(emit_kernel_fn(case.hw, case.prob, case.sched, fn_name))
        pred_gf, peak_expr, eff = _case_bench_meta(case)
        meta.append((case.name, pred_gf, peak_expr, eff))

    warm_calls = "\n".join(
        f"    {fn_prefix}_{i}(c, a, b, ws)\n    _verify_match('{specs[i].name}', c, d, {tol}, {use_rel})"
        for i in range(ncand)
    )
    ep_lists = "\n".join(
        f"    var g_ep_{i} = List[Float64]()\n    var rel_ep_{i} = List[Float64]()"
        for i in range(ncand)
    )
    min_inits = "\n".join(f"        var min_{i} = Float64(1e30)" for i in range(ncand))
    slot_arms = [
        f"                {'if' if i == 0 else 'elif'} slot == {i}:\n"
        f"                    var t_s = perf_counter_ns()\n"
        f"                    {fn_prefix}_{i}(c, a, b, ws)\n"
        f"                    min_{i} = min(min_{i}, Float64(perf_counter_ns() - t_s))"
        for i in range(ncand)
    ]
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

    runner_src = (
        f"def {runner_name}(\n"
        f"    mut ws: Workspace, epochs: Int, runs: Int,\n"
        f"    l3_bw: Float64, dram_bw: Float64, l3_sz: Int,\n"
        f"    f64_peak: Float64, f32_peak: Float64, amx_peak: Float64,\n"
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
    return kernel_defs, runner_src


def _emit_tournament_module(
    doc: str,
    shape_groups: Sequence[tuple[str, Problem, Sequence[BenchSpec]]],
    epochs: int,
    runs: int,
    calibrated_sol: tuple[float, float, float, float, float, int] | None,
    *,
    single_runner_name: str | None = None,
) -> str:
    if not shape_groups:
        raise ValueError("shape_groups must contain at least one group")
    has_amx = any(
        case.sched.engine == "amx"
        for _, _, specs in shape_groups
        for case in specs
    )
    parts = [
        f'"""{doc}"""\n',
        emit_module_header(include_bench=True, include_amx=has_amx),
        _BENCH_HELPERS_MOJO,
        _emit_summarize_mojo(with_rel=True),
    ]
    runner_srcs: list[str] = []
    calls: list[str] = []
    for g_idx, (_tag, prob, specs) in enumerate(shape_groups):
        if not specs:
            raise ValueError(f"group {g_idx} must contain at least one candidate")
        rname = single_runner_name if single_runner_name is not None else f"_run_tournament_{g_idx}"
        fn_prefix = "k" if single_runner_name is not None else f"k_{g_idx}"
        kdefs, rsrc = _emit_tournament_runner_fn(rname, fn_prefix, prob, specs)
        parts.extend(kdefs)
        runner_srcs.append(rsrc)
        calls.append(
            f"    {rname}(ws, epochs, runs, l3_bw, dram_bw, l3_sz, f64_peak, f32_peak, amx_peak)\n"
        )
    parts.extend(runner_srcs)
    parts.append(
        _emit_bench_main(
            epochs,
            runs,
            "".join(calls),
            allow_only=False,
            calibrated_sol=calibrated_sol,
        )
    )
    return "\n".join(parts) + "\n"


def emit_tournament_file(
    hw: HardwareSpec,
    prob: Problem,
    specs: Sequence[BenchSpec],
    epochs: int = 8,
    runs: int = 10,
    calibrated_sol: tuple[float, float, float, float, float, int] | None = None,
) -> str:
    """Emit a single-shape round-robin tournament benchmark across candidate kernels."""
    if not specs:
        raise ValueError("specs must contain at least one candidate")
    return _emit_tournament_module(
        "Generated single-shape round-robin tournament benchmark with SOL metrics.",
        [("single", prob, specs)],
        epochs,
        runs,
        calibrated_sol,
        single_runner_name="_run_tournament",
    )


def emit_batch_tournament_file(
    hw: HardwareSpec,
    shape_groups: Sequence[tuple[str, Problem, Sequence[BenchSpec]]],
    epochs: int = 8,
    runs: int = 10,
    calibrated_sol: tuple[float, float, float, float, float, int] | None = None,
) -> str:
    """Emit a multi-shape round-robin tournament sharing one compile and SOL header."""
    return _emit_tournament_module(
        "Generated multi-shape round-robin tournament benchmark with shared SOL ceilings.",
        shape_groups,
        epochs,
        runs,
        calibrated_sol,
    )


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
