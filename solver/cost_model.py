"""First-principles Execution-Cache-Memory (ECM) and reuse-volume cost model.

Derives runtime for any feasible Schedule directly from:
  1. Exact discrete tile work on the busiest worker (including M/N/K remainder
     tiles, lane masking, and 2D load balance).
  2. Core pipeline bottlenecks: FMA port throughput, FMA dependency chain
     latency, load/store ports, in-loop widening port pressure, and AMX tile
     issue throughput.
  3. Cache capacity misses, power-of-two set-associativity aliasing, hardware
     prefetcher page-crossing limits, and DTLB/STLB page-walk misses across L1,
     L2, L3, and DRAM.
  4. Explicit packing, pre-widening, K-split reduction, C narrowing, and
     parallel barrier costs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from solver.hardware import CacheLevel, DType, HardwareSpec
from solver.lower_bound import LowerBound, compute_lower_bound
from solver.schedule import Problem, Schedule, ceildiv, check_feasibility

LINE_BYTES = 64.0
HOP_FIT_LINES = 8.0


@dataclass(frozen=True)
class CostBreakdown:
    """Detailed predicted time and bottleneck decomposition for one Schedule."""

    feasible: bool
    violations: tuple[str, ...]
    active_workers: int
    total_ns: float
    gflops: float
    eta_peak: float
    pct_sol: float
    lower_bound_ns: float
    compute_cycles: float
    memory_cycles: float
    tlb_cycles: float
    pack_a_cycles: float
    pack_b_cycles: float
    reduce_narrow_cycles: float
    sync_ns: float
    q_l1_bytes: float
    q_l2_bytes: float
    q_l3_bytes: float
    q_dram_bytes: float
    eff_l1_cap: int
    eff_l2_cap: int
    bottleneck: str
    load_imbalance: float


def _is_mc_pack_a(prob: Problem, sched: Schedule) -> bool:
    """Return True when nc_kc_mc packs an MC x KC block of A per worker into L2."""
    return (
        sched.engine == "simd"
        and sched.loop_order == "nc_kc_mc"
        and sched.pk <= 1
        and sched.pack_a in ("per_worker", "widen_per_worker")
        and sched.mc < prob.m
    )


def _miss_fraction(working_set: float, eff_capacity: float, start_frac: float = 0.55) -> float:
    """Smooth capacity miss fraction between `start_frac * cap` and `1.0 * cap`."""
    if eff_capacity <= 0.0:
        return 1.0
    lo = start_frac * eff_capacity
    if working_set <= lo:
        return 0.0
    if working_set >= eff_capacity:
        return 1.0
    return (working_set - lo) / (eff_capacity - lo)


def _effective_capacity(
    level: CacheLevel, stride_bytes: int, contiguous_line_span: int
) -> int:
    """Effective cache capacity seen by a strided walk under set associativity."""
    if level.capacity_bytes <= 0 or level.associativity <= 0:
        return level.capacity_bytes
    if stride_bytes < level.line_bytes or stride_bytes % level.line_bytes != 0:
        return level.capacity_bytes
    stride_lines = stride_bytes // level.line_bytes
    sets = level.num_sets
    g = math.gcd(stride_lines, sets)
    if g <= 1:
        return level.capacity_bytes
    eff_sets = min(sets, max(1, contiguous_line_span) * (sets // g))
    return min(level.capacity_bytes, eff_sets * level.associativity * level.line_bytes)


def _tlb_miss_cycles(
    hw: HardwareSpec, pages_touched: float, access_steps: float, l1_overlap: float = 1.0
) -> float:
    """DTLB and STLB miss cycles when distinct active pages exceed TLB entries."""
    if pages_touched <= hw.tlb.l1_entries:
        return 0.0
    l1_excess_ratio = min(1.0, (pages_touched - hw.tlb.l1_entries) / max(1.0, pages_touched))
    l2_excess_ratio = (
        min(1.0, (pages_touched - hw.tlb.l2_entries) / max(1.0, pages_touched))
        if pages_touched > hw.tlb.l2_entries
        else 0.0
    )
    return access_steps * (
        l1_excess_ratio * hw.tlb.l1_miss_cycles * l1_overlap
        + l2_excess_ratio * hw.tlb.l2_miss_cycles
    )


def _row_hop_cycles(level: CacheLevel, lines: float, stream_bpc: float, active: int, cores: int) -> float:
    """Cycles of one row hop that reads `lines` cache lines out of `level`."""
    near = min(lines, HOP_FIT_LINES)
    if level.hop_cycles_1t > 0.0 or level.hop_line_cycles_1t > 0.0:
        cost = (level.hop_cycles + near * level.hop_line_cycles) * float(active) / float(max(1, cores))
        cost = max(cost, level.hop_cycles_1t + near * level.hop_line_cycles_1t)
    else:
        cost = level.hop_cycles + near * level.hop_line_cycles
    return cost + (lines - near) * LINE_BYTES / max(1e-9, stream_bpc)


def _backing_probs(
    hw: HardwareSpec, total_footprint: float, warm_inputs: bool
) -> tuple[float, float]:
    """Return `(p_l3_beyond_l2, p_dram_beyond_l2)` for steady-state backing store."""
    if not warm_inputs:
        return 0.0, 1.0
    c_l3 = float(hw.l3.capacity_bytes)
    if total_footprint <= 0.75 * c_l3:
        return 1.0, 0.0
    p_dram = _miss_fraction(total_footprint, 1.1 * c_l3, 0.75 / 1.1)
    if total_footprint >= c_l3:
        p_dram = min(1.0, max((total_footprint - c_l3) / total_footprint, p_dram))
    return 1.0 - p_dram, p_dram


def _assign_busiest_worker(
    hw: HardwareSpec, prob: Problem, sched: Schedule
) -> dict[str, float]:
    """Compute exact busiest-worker geometry, tile calls, and load imbalance."""
    m, n, k = prob.m, prob.n, prob.k
    nr = sched.effective_nr(hw)
    lanes = hw.lanes(sched.compute_dtype)

    if sched.pk == 1:
        k_w = k
    elif sched.engine == "amx":
        k_elems = hw.amx.k_elems if hw.amx else 32
        k_w = min(k, ceildiv(ceildiv(k, k_elems), sched.pk) * k_elems)
    else:
        step = max(1, min(64, int(LINE_BYTES) // prob.storage_dtype.bytes))
        k_w = min(k, ceildiv(ceildiv(k, step), sched.pk) * step)

    if sched.grid_2d:
        workers = sched.active_workers()
        num_cols = ceildiv(n, nr)
        num_mp = ceildiv(m, sched.mr)
        if sched.engine == "amx":
            col_vecs = 2
            last_vecs = 1 if (n - (num_cols - 1) * nr) <= 16 else 2
        else:
            col_vecs = sched.nr_full_vecs + sched.nr_half_vecs
            last_vecs = ceildiv(n - (num_cols - 1) * nr, lanes)
        full_tiles = (num_cols - 1) * num_mp
        full_cost = full_tiles * col_vecs
        total_cost = full_cost + num_mp * last_vecs

        def tile_at(cost: int) -> int:
            if cost <= full_cost:
                return ceildiv(cost, col_vecs)
            return full_tiles + ceildiv(cost - full_cost, last_vecs)

        max_fma_weight = 0.0
        max_full_tiles = 0.0
        max_tail_m_tiles = 0.0
        max_tail_n_tiles = 0.0
        max_cols_touched = 1
        last_m_rows = m - (num_mp - 1) * sched.mr
        last_n_cols = n - (num_cols - 1) * nr

        for w in range(workers):
            s_idx = tile_at(total_cost * w // workers)
            e_idx = tile_at(total_cost * (w + 1) // workers)
            if s_idx >= e_idx:
                continue
            max_cols_touched = max(max_cols_touched, (e_idx - 1) // num_mp - (s_idx // num_mp) + 1)
            w_weight = w_full = w_tm = w_tn = 0.0
            for idx in range(s_idx, e_idx):
                c_idx, r_idx = divmod(idx, num_mp)
                rows = last_m_rows if r_idx == num_mp - 1 else sched.mr
                cols = last_n_cols if c_idx == num_cols - 1 else nr
                nv = col_vecs if c_idx < num_cols - 1 else last_vecs
                w_weight += float(rows * nv)
                if rows == sched.mr and cols == nr:
                    w_full += 1.0
                elif rows == sched.mr:
                    w_tn += 1.0
                else:
                    w_tm += 1.0
            if w_weight > max_fma_weight:
                max_fma_weight = w_weight
                max_full_tiles = w_full
                max_tail_m_tiles = w_tm
                max_tail_n_tiles = w_tn

        m_w = min(m, sched.mr * num_mp)
        n_w = min(n, max_cols_touched * nr)
        unit_cols = 16 if sched.engine == "amx" else lanes
        ideal_weight = float(m) * float(ceildiv(n, unit_cols)) / float(workers)
        return {
            "k_w": float(k_w),
            "m_w": float(m_w),
            "n_w": float(n_w),
            "cols_packed": float(min(n, max_cols_touched * nr)),
            "full_tiles": max_full_tiles,
            "tail_m_tiles": max_tail_m_tiles,
            "tail_n_tiles": max_tail_n_tiles,
            "last_m_rows": float(last_m_rows),
            "last_n_cols": float(last_n_cols),
            "imbalance": max(1.0, max_fma_weight / max(1.0, ideal_weight)),
            "total_tiles": float(num_cols * num_mp),
        }

    if sched.pack_a == "none" and sched.pm > 1:
        m_w = min(m, ceildiv(m, sched.pm))
    else:
        m_w = min(m, ceildiv(ceildiv(m, sched.mr), sched.pm) * sched.mr)

    if sched.pn == 1:
        n_w = n
    elif sched.pack_b in ("per_worker_panel", "per_worker_group"):
        n_w = min(n, ceildiv(ceildiv(n, sched.nc), sched.pn) * sched.nc)
    elif sched.vec_axis == "k":
        n_w = ceildiv(n, sched.pn)
    else:
        n_w = min(n, ceildiv(ceildiv(n, lanes), sched.pn) * lanes)

    mp_w = m_w // sched.mr
    m_rem = m_w - mp_w * sched.mr
    np_w = max(0, n_w // nr)
    n_rem = n_w - np_w * nr

    full_tiles = float(mp_w * np_w)
    tail_m_tiles = float(np_w) if m_rem > 0 else 0.0
    tail_n_tiles = float(mp_w) if n_rem > 0 else 0.0
    corner_tiles = 1.0 if (m_rem > 0 and n_rem > 0) else 0.0
    if mp_w == 0 and np_w == 0 and m_rem > 0 and n_rem > 0:
        tail_m_tiles = 1.0
        corner_tiles = 0.0

    ideal_mnk = float(m) * float(n) * float(k) / float(sched.active_workers())
    return {
        "k_w": float(k_w),
        "m_w": float(m_w),
        "n_w": float(n_w),
        "cols_packed": float(n_w),
        "full_tiles": full_tiles,
        "tail_m_tiles": tail_m_tiles + corner_tiles,
        "tail_n_tiles": tail_n_tiles,
        "last_m_rows": float(m_rem if m_rem > 0 else sched.mr),
        "last_n_cols": float(n_rem if n_rem > 0 else nr),
        "imbalance": max(1.0, (float(m_w) * float(n_w) * float(k_w)) / max(1.0, ideal_mnk)),
        "total_tiles": full_tiles + tail_m_tiles + tail_n_tiles + corner_tiles,
    }


def _simd_step_cycles(
    hw: HardwareSpec,
    prob: Problem,
    sched: Schedule,
    rows: int,
    nv_full: int,
    nv_half: int,
    a_widens: bool,
    b_widens: bool,
) -> float:
    """Core pipeline cycles per K-step for one SIMD micro-tile block."""
    if sched.vec_axis == "k":
        lanes = hw.lanes(sched.compute_dtype)
        ku = sched.ku
        u_fma = float(rows * nv_full * ku)
        t_fma = u_fma / hw.fma_units
        t_lat = hw.fma_latency
        t_loads = float((rows + nv_full) * ku) / hw.load_ports
        widen_ops = (
            float(rows + nv_full) * float(ku) * hw.widen_vec_alu_cost
            if prob.storage_dtype != sched.compute_dtype
            else 0.0
        )
        t_ports = (u_fma + widen_ops * hw.fma_units) / hw.fma_units
        return (max(t_fma, t_lat, t_loads, t_ports) + 0.2) / float(ku * lanes)

    nv_total = nv_full + nv_half
    nv_eff = float(nv_full) + hw.half_vec_fma_cost * float(nv_half)
    u_fma = float(rows) * nv_eff
    t_fma = u_fma / hw.fma_units
    t_lat = hw.fma_latency / float(max(1, sched.ku)) if rows == 1 else hw.fma_latency
    widen_cycles = (
        (float(rows) * hw.widen_scalar_alu_cost if a_widens else 0.0)
        + (float(nv_total) * hw.widen_vec_alu_cost if b_widens else 0.0)
    )
    t_ports = (u_fma + widen_cycles * hw.fma_units) / hw.fma_units
    pf_ops = 0.5 * float(nv_total) if sched.sw_prefetch_b else 0.0
    t_loads = (float(nv_total) + float(rows) + pf_ops) / hw.load_ports
    step = max(t_fma, t_lat, t_ports, t_loads) + 0.15 / float(min(4, max(1, sched.ku)))
    if rows > 1:
        ref_load_ratio = (10.0 / 24.0) if hw.vec_regs >= 32 else (7.0 / 12.0)
        load_ratio = float(rows + nv_total) / max(1.0, u_fma)
        excess_loads = max(0.0, load_ratio - ref_load_ratio) * u_fma
        step += excess_loads * (0.24 / hw.load_ports)
    if hw.vec_regs >= 32 and sched.ku >= 4 and rows > 1:
        live_regs = rows * nv_total + 3 * nv_total
        if live_regs > hw.vec_regs:
            step += float(live_regs - hw.vec_regs) * (1.2 / hw.load_ports)
    return step


def _eval_core_cycles(
    hw: HardwareSpec,
    prob: Problem,
    sched: Schedule,
    nr: int,
    lanes: int,
    k_w: float,
    k_steps_w: float,
    k_panels: float,
    full_tiles: float,
    tail_m_tiles: float,
    tail_n_tiles: float,
    last_m_rows: int,
    last_n_cols: int,
    total_tile_calls: float,
    a_is_packed: bool,
    a_widens_in_loop: bool,
    b_widens_in_loop: bool,
) -> tuple[float, float, float]:
    """Return `(compute_cycles, nonoverlap_cycles, amx_c_store_cycles)` on busiest worker."""
    if sched.engine == "amx":
        assert hw.amx is not None
        tm = sched.mr // hw.amx.tile_m
        tn = sched.nr_full_vecs
        t_step_full = float(tm * tn) * hw.amx.tdp_cycles
        amx_tile_ops = (full_tiles + tail_m_tiles + tail_n_tiles) * k_steps_w * t_step_full
        c_tile_bytes = float(sched.mr * nr * 4)
        if hw.amx.store_narrow_cy > 0.0:
            epilogue_per_call = (
                12.0
                + (float(tm * tn) / 4.0) * hw.amx.store_narrow_cy
                + ((c_tile_bytes / (lanes * 4.0)) / hw.load_ports + 18.0 if k_panels > 1.0 else 0.0)
            )
        else:
            epilogue_per_call = (
                28.0
                + float(tm * tn) * (16.0 + 1024.0 / hw.l1.bw_per_core_bpc)
                + (c_tile_bytes / (lanes * 4.0)) * (2.0 / hw.fma_units + 1.0 / hw.store_ports)
                + (18.0 if k_panels > 1.0 else 0.0)
            )
        pad_a_cycles = (
            float(k_steps_w) * (float(sched.mr * hw.amx.k_elems * 2) / hw.l1.bw_per_core_bpc + 8.0)
            if (not a_is_packed and prob.m < hw.amx.tile_m)
            else 0.0
        )
        return amx_tile_ops + hw.amx.tile_cfg_cycles + pad_a_cycles, 0.0, total_tile_calls * epilogue_per_call

    t_full = _simd_step_cycles(
        hw, prob, sched, sched.mr, sched.nr_full_vecs, sched.nr_half_vecs,
        a_widens_in_loop, b_widens_in_loop,
    )
    t_tail_m = (
        _simd_step_cycles(
            hw, prob, sched, last_m_rows, sched.nr_full_vecs, sched.nr_half_vecs,
            a_widens_in_loop, b_widens_in_loop,
        )
        if tail_m_tiles > 0
        else 0.0
    )
    tail_nv = ceildiv(last_n_cols, lanes)
    t_tail_n = (
        _simd_step_cycles(
            hw, prob, sched, sched.mr, tail_nv, 0,
            a_widens_in_loop, b_widens_in_loop,
        )
        if tail_n_tiles > 0
        else 0.0
    )

    acc_vecs = float(sched.mr * (sched.nr_full_vecs + sched.nr_half_vecs))
    if hw.tile_call_oh_cy > 0.0:
        probe_vecs = 24.0 if hw.vec_regs >= 32 else 12.0
        base_oh = max(4.0, hw.tile_call_oh_cy - probe_vecs / hw.store_ports)
    else:
        base_oh = 18.0
    full_call_oh = base_oh + acc_vecs * (
        1.0 / hw.store_ports + (1.0 / hw.load_ports if k_panels > 1.0 else 0.0)
    )
    if sched.vec_axis == "k":
        full_call_oh += float(sched.mr * sched.nr_full_vecs) * 8.0
    masked_penalty = 12.0 if (tail_m_tiles > 0 or tail_n_tiles > 0) else 0.0

    tile_eff = max(0.5, min(1.0, hw.tile_efficiency_for(sched.compute_dtype)))
    compute_cycles = (
        k_w * (full_tiles * t_full + tail_m_tiles * t_tail_m + tail_n_tiles * t_tail_n) / tile_eff
        + total_tile_calls * full_call_oh
        + k_panels * (tail_m_tiles + tail_n_tiles) * masked_penalty
    )

    load_rate = hw.l1.bw_per_core_bpc / float(hw.vec_bytes)
    if sched.vec_axis == "k":
        loads_full = float(sched.mr + sched.nr_full_vecs) / float(lanes)
        loads_tm = float(last_m_rows + sched.nr_full_vecs) / float(lanes)
        loads_tn = float(sched.mr + tail_nv) / float(lanes)
    else:
        loads_full = float(sched.mr + sched.nr_full_vecs + sched.nr_half_vecs)
        loads_tm = float(last_m_rows + sched.nr_full_vecs + sched.nr_half_vecs)
        loads_tn = float(sched.mr + tail_nv)
    nonoverlap_cycles = k_w * (
        full_tiles * loads_full + tail_m_tiles * loads_tm + tail_n_tiles * loads_tn
    ) / load_rate
    return compute_cycles, nonoverlap_cycles, 0.0


def _eval_loop_working_sets(
    sched: Schedule,
    m: int,
    nr: int,
    se: int,
    a_elem: int,
    b_elem: int,
    c_elem: int,
    m_w: float,
    n_w: float,
    k_w: float,
    cols_packed: float,
    eff_kc: float,
    eff_mc: float,
    eff_nc: float,
    b_is_packed: bool,
    eff_l2_b: int,
    mc_pack_a: bool = False,
) -> tuple[float, float, float, float, float, float, float, float, float, float, float, float, float]:
    """Return L1/L2 working sets and unique operand bytes for `sched.loop_order`."""
    ws_b_group_l2 = 0.0
    b_slab_bytes = 0.0
    b_panel_bytes = 0.0
    a_panel_bytes = 0.0
    b_src_stream = 0.0
    b_reuse_bytes = 0.0

    if sched.loop_order == "nc_kc_mc":
        b_panel_bytes = eff_kc * float(nr * b_elem)
        b_slab_raw = eff_kc * min(eff_nc, n_w) * float(b_elem)
        b_slab_bytes = max(b_panel_bytes, b_slab_raw) if b_is_packed else b_slab_raw
        a_panel_bytes = min(m_w, float(sched.mr)) * eff_kc * float(a_elem)
        c_panel_bytes = min(m_w, float(sched.mr)) * float(nr * c_elem)
        c_strip_bytes = min(m_w, float(sched.mr)) * min(eff_nc, n_w) * float(c_elem)
        b_reuse_bytes = (
            b_slab_bytes
            if (m_w > sched.mr and eff_nc > nr and min(eff_nc, n_w) > nr)
            else b_panel_bytes
        )
        b_src_stream = eff_kc * min(eff_nc, n_w) * float(se) if b_is_packed else 0.0
        a_mc_bytes = min(m_w, eff_mc) * eff_kc * float(a_elem)
        if sched.sweep_order == "b_panel_major":
            ws_b_l1 = b_panel_bytes + a_panel_bytes
            ws_b_l2 = b_panel_bytes + a_panel_bytes + c_panel_bytes
            ws_a_l1 = a_mc_bytes + b_panel_bytes
            ws_a_l2 = ws_a_l1
        else:
            ws_a_l1 = a_panel_bytes + b_panel_bytes
            ws_a_l2 = a_panel_bytes + b_reuse_bytes
            ws_b_l1 = b_reuse_bytes + a_panel_bytes
            ws_b_l2 = b_reuse_bytes + a_panel_bytes + c_strip_bytes
        if sched.pack_a in ("per_worker", "widen_per_worker") and not mc_pack_a:
            b_all_stream = eff_kc * n_w * float(se) if b_is_packed else 0.0
            ws_c_l2 = m_w * n_w * float(c_elem) + m_w * eff_kc * float(a_elem) + b_slab_bytes + b_all_stream
        elif mc_pack_a:
            ws_c_l2 = m_w * min(eff_nc, n_w) * float(c_elem) + a_mc_bytes + b_slab_bytes + b_src_stream
        else:
            ws_c_l2 = m_w * min(eff_nc, n_w) * float(c_elem) + m_w * eff_kc * float(a_elem) + b_slab_bytes + b_src_stream
        a_unique_bytes = m_w * k_w * float(a_elem)
        b_unique_bytes = k_w * n_w * float(b_elem)

    elif sched.loop_order == "mc_kc_nc":
        a_strip_bytes = float(sched.mr) * eff_kc * float(a_elem)
        ws_a_l1 = a_strip_bytes + float(nr) * eff_kc * float(b_elem)
        ws_a_l2 = ws_a_l1
        ws_b_l1 = eff_kc * n_w * float(b_elem) + a_strip_bytes
        ws_b_l2 = ws_b_l1 + float(sched.mr) * n_w * float(c_elem)
        ws_c_l2 = float(sched.mr) * n_w * float(c_elem) + eff_kc * n_w * float(b_elem)
        a_unique_bytes = m_w * k_w * float(a_elem)
        b_unique_bytes = k_w * n_w * float(b_elem)

    elif sched.loop_order == "kc_mc_nc":
        chunk_b_bytes = eff_kc * eff_nc * float(b_elem)
        ws_a_l1 = m_w * eff_kc * float(a_elem) + float(nr) * eff_kc * float(b_elem)
        ws_a_l2 = m_w * eff_kc * float(a_elem) + chunk_b_bytes
        ws_b_l1 = chunk_b_bytes + float(sched.mr) * eff_kc * float(a_elem)
        ws_b_l2 = ws_b_l1
        if m_w <= sched.mr and (b_is_packed or eff_l2_b >= chunk_b_bytes):
            ws_b_l2 = float(sched.mr) * float(nr) * float(b_elem)
            ws_a_l2 = m_w * eff_kc * float(a_elem)
        ws_c_l2 = m_w * n_w * float(c_elem) + chunk_b_bytes
        a_unique_bytes = m_w * k_w * float(a_elem)
        b_unique_bytes = k_w * n_w * float(b_elem)

    elif sched.loop_order == "grid2d_col":
        b_col_bytes = eff_kc * float(nr * b_elem)
        ws_b_l1 = b_col_bytes
        ws_b_l2 = b_col_bytes + float(sched.mr) * eff_kc * float(a_elem)
        ws_a_l1 = float(m) * eff_kc * float(a_elem) + b_col_bytes
        ws_a_l2 = ws_a_l1
        ws_c_l2 = float(m_w) * float(n_w) * float(c_elem) + b_col_bytes
        a_unique_bytes = float(m_w) * k_w * float(a_elem)
        b_unique_bytes = k_w * cols_packed * float(b_elem)

    else:
        b_group_bytes = eff_kc * eff_nc * float(b_elem)
        b_panel_bytes = eff_kc * float(nr * b_elem)
        a_block_bytes = eff_mc * eff_kc * float(a_elem)
        ws_b_l1 = b_panel_bytes + float(sched.mr) * eff_kc * float(a_elem)
        ws_b_l2 = b_panel_bytes + a_block_bytes
        ws_b_group_l2 = b_group_bytes + a_block_bytes
        ws_a_l1 = a_block_bytes + b_panel_bytes
        ws_a_l2 = a_block_bytes + b_group_bytes
        ws_c_l2 = eff_mc * eff_nc * float(c_elem) + a_block_bytes
        a_unique_bytes = float(m_w) * k_w * float(a_elem) * max(1.0, cols_packed / max(float(nr), eff_nc))
        b_unique_bytes = k_w * cols_packed * float(b_elem)

    return (
        ws_a_l1, ws_a_l2, ws_b_l1, ws_b_l2, ws_b_group_l2, ws_c_l2,
        a_unique_bytes, b_unique_bytes, b_slab_bytes, b_panel_bytes, a_panel_bytes,
        b_src_stream, b_reuse_bytes,
    )


def _eval_pack_a(
    hw: HardwareSpec,
    prob: Problem,
    sched: Schedule,
    active: int,
    se: int,
    ce: int,
    m_w: float,
    k_w: float,
    eff_kc: float,
    k_panels: float,
    src_stride_a: int,
    src_bw: float,
    in_l2_warm: bool,
    amx_groups: float = 1.0,
    amx_miss_a_grp: float = 0.0,
    eff_mc: float = 0.0,
    chunk_passes: float = 1.0,
    mc_pack_a: bool = False,
    b_slab_bytes: float = 0.0,
    n_w: float = 0.0,
    eff_nc: float = 0.0,
    c_elem: int = 0,
    l2_knee: float = 0.7,
) -> tuple[float, float]:
    if sched.pack_a in ("per_worker", "widen_per_worker"):
        if sched.engine == "amx":
            # `_emit_amx` packs one MR x eff_kc panel inside each column group loop.
            pa_lines_once = (float(m_w) * k_w * float(se)) / LINE_BYTES
            pa_lines = pa_lines_once * amx_groups
            a_panel_bytes = float(sched.mr) * eff_kc * float(ce)
            spill_l3 = _miss_fraction(a_panel_bytes, float(hw.l2.capacity_bytes), 0.7)
            dst_bw_a = hw.l2.bw_per_core_bpc * (1.0 - spill_l3) + hw.l3.effective_bw_bpc(active) * spill_l3
            far_groups = (0.0 if in_l2_warm else 1.0) + max(0.0, amx_groups - 1.0) * amx_miss_a_grp
            near_groups = max(0.0, amx_groups - far_groups)
            alu_per_line = 3.5 if sched.pack_a == "widen_per_worker" else 14.0
            tlb_a_pack = (
                _tlb_miss_cycles(
                    hw,
                    float(m_w),
                    amx_groups * k_panels * float(m_w) * max(1.0, (eff_kc * float(se)) / float(hw.tlb.page_bytes)),
                    l1_overlap=0.2,
                )
                if (src_stride_a >= hw.tlb.page_bytes and sched.pack_a == "per_worker")
                else 0.0
            )
            cycles = (
                pa_lines_once * far_groups * (LINE_BYTES / src_bw)
                + pa_lines_once * near_groups * (LINE_BYTES / hw.l2.bw_per_core_bpc)
                + pa_lines * (LINE_BYTES / dst_bw_a + alu_per_line)
                + tlb_a_pack
            )
            return cycles, pa_lines_once * LINE_BYTES * (far_groups + amx_groups * spill_l3)

        alu_per_line = 3.5 if sched.pack_a == "widen_per_worker" else 5.5
        if mc_pack_a:
            pa_lines_once = (float(m_w) * k_w * float(se)) / LINE_BYTES
            pa_lines = pa_lines_once * chunk_passes
            a_panel_bytes = eff_mc * eff_kc * float(ce)
            spill_l3 = _miss_fraction(a_panel_bytes, float(hw.l2.capacity_bytes), 0.7)
            dst_bw_a = hw.l2.bw_per_core_bpc * (1.0 - spill_l3) + hw.l3.effective_bw_bpc(active) * spill_l3
            ws_a_chunk = float(m_w) * k_w * float(se) + b_slab_bytes + float(m_w) * min(eff_nc, n_w) * float(c_elem)
            miss_a_chunk = _miss_fraction(ws_a_chunk, float(hw.l2.capacity_bytes), l2_knee)
            far_chunks = (0.0 if in_l2_warm else 1.0) + max(0.0, chunk_passes - 1.0) * miss_a_chunk
            near_chunks = max(0.0, chunk_passes - far_chunks)
            tlb_a_pack = (
                _tlb_miss_cycles(
                    hw,
                    eff_mc,
                    chunk_passes * k_panels * float(m_w) * max(1.0, (eff_kc * float(se)) / float(hw.tlb.page_bytes)),
                    l1_overlap=0.2,
                )
                if (src_stride_a >= hw.tlb.page_bytes and sched.pack_a == "per_worker")
                else 0.0
            )
            cycles = (
                pa_lines_once * far_chunks * (LINE_BYTES / src_bw)
                + pa_lines_once * near_chunks * (LINE_BYTES / hw.l2.bw_per_core_bpc)
                + pa_lines * (LINE_BYTES / dst_bw_a + alu_per_line)
                + tlb_a_pack
            )
            return cycles, pa_lines_once * LINE_BYTES * (far_chunks + chunk_passes * spill_l3)

        pa_lines = (float(m_w) * k_w * float(se)) / LINE_BYTES
        a_panel_bytes = float(m_w) * eff_kc * float(ce)
        spill_l3 = _miss_fraction(a_panel_bytes, float(hw.l2.capacity_bytes), 0.7)
        dst_bw_a = hw.l2.bw_per_core_bpc * (1.0 - spill_l3) + hw.l3.effective_bw_bpc(active) * spill_l3
        tlb_a_pack = (
            _tlb_miss_cycles(
                hw,
                float(m_w),
                k_panels * float(m_w) * max(1.0, (eff_kc * float(se)) / float(hw.tlb.page_bytes)),
                l1_overlap=0.2,
            )
            if (src_stride_a >= hw.tlb.page_bytes and sched.pack_a == "per_worker")
            else 0.0
        )
        cycles = pa_lines * (LINE_BYTES / src_bw + LINE_BYTES / dst_bw_a + alu_per_line) + tlb_a_pack
        return cycles, (0.0 if in_l2_warm else pa_lines * LINE_BYTES * (1.0 + spill_l3))
    if sched.pack_a in ("shared", "widen_shared"):
        pa_lines = (float(prob.m) * float(prob.k) * float(se)) / LINE_BYTES / float(active)
        pa_worker_bytes = (float(prob.m) * float(prob.k) * float(ce)) / float(active)
        spill_l3 = _miss_fraction(pa_worker_bytes, float(hw.l2.capacity_bytes), 0.7)
        dst_bw_a = hw.l2.bw_per_core_bpc * (1.0 - spill_l3) + hw.l3.effective_bw_bpc(active) * spill_l3
        alu_per_line = 2.0 if sched.pack_a == "widen_shared" else 5.0
        cycles = pa_lines * (LINE_BYTES / src_bw + LINE_BYTES / dst_bw_a + alu_per_line)
        return cycles, (0.0 if in_l2_warm else pa_lines * LINE_BYTES * (1.0 + spill_l3))
    return 0.0, 0.0


def _eval_pack_b(
    hw: HardwareSpec,
    prob: Problem,
    sched: Schedule,
    active: int,
    se: int,
    a_elem: int,
    b_elem: int,
    c_elem: int,
    m_w: float,
    n_w: float,
    k_w: float,
    cols_packed: float,
    eff_kc: float,
    eff_nc: float,
    k_panels: float,
    src_stride_b: int,
    src_bw: float,
    in_l2_warm: bool,
    p_l3_backing: float,
    p_dram_backing: float,
    l2_knee: float,
    compute_cycles: float,
    nr: int = 0,
) -> tuple[float, float, float, float]:
    pack_b_cycles = 0.0
    pack_b_l3_bytes = 0.0
    pb_lines = 0.0
    alu_b = 2.0
    num_row_hops = 0.0
    n, k = prob.n, prob.k

    if sched.pack_b in ("per_worker_panel", "per_worker_group", "shared_all", "widen_shared", "widen_per_worker", "transpose_cols"):
        if sched.pack_b in ("shared_all", "widen_shared"):
            pb_bytes = float(k) * float(n) * float(se) / float(active)
        elif sched.pack_b == "widen_per_worker":
            pb_bytes = float(k_w) * float(n) * float(se)
        elif sched.pack_b == "transpose_cols":
            pb_bytes = float(k_w) * float(n) * float(se) / float(active)
        else:
            pb_bytes = k_w * cols_packed * float(se)
        pb_lines = pb_bytes / LINE_BYTES
        alu_b = 5.0 if sched.engine == "amx" else 2.0
        if sched.engine == "amx" and hw.amx is not None and hw.amx.pack_b_cy_per_line > 0.0:
            alu_b = max(1.0, hw.amx.pack_b_cy_per_line - 2.0 * LINE_BYTES / hw.l2.bw_per_core_bpc)
        strip_w_bytes = float(eff_nc * se) if sched.pack_b == "per_worker_group" else float(min(int(n_w), sched.nc) * se)
        if sched.engine == "amx" and sched.pack_b == "per_worker_group" and nr > 0:
            g_panels = max(1, int(round(eff_nc)) // nr)
            n_sub = ceildiv(g_panels, 8)
            strip_w_bytes = (eff_nc / float(n_sub)) * float(se)
        if sched.pack_b in ("shared_all", "widen_shared", "widen_per_worker"):
            strip_w_bytes = float(n * se)
        lines_per_row_hop = max(1.0, strip_w_bytes / LINE_BYTES)
        row_passes = max(1.0, pb_lines / lines_per_row_hop / max(1.0, k_w))
        num_row_hops = k_w * row_passes
        row_hop_tlb = (
            _tlb_miss_cycles(hw, eff_kc, num_row_hops, l1_overlap=0.2)
            if src_stride_b >= hw.tlb.page_bytes
            else 0.0
        )
        row_stream_mult = 2.0 if sched.engine == "amx" else 1.0
        hop_latency = (
            (hw.l3.latency_cycles * 0.22 * row_stream_mult / lines_per_row_hop)
            if src_stride_b >= hw.tlb.page_bytes
            else 0.0
        )
        slab_bytes_b = eff_kc * min(eff_nc, n_w) * float(se)
        b_spill = (
            _miss_fraction(slab_bytes_b, float(hw.l2.capacity_bytes), l2_knee)
            if sched.pack_b in ("per_worker_panel", "per_worker_group")
            else 0.0
        )
        dst_bw_b = hw.l2.bw_per_core_bpc * (1.0 - b_spill) + hw.l3.effective_bw_bpc(active) * b_spill
        pack_b_cycles = pb_lines * (
            LINE_BYTES / src_bw + LINE_BYTES / dst_bw_b + alu_b + hop_latency
        ) + row_hop_tlb
        if (
            hw.dram.hop_cycles > 0.0
            and hw.l3.hop_cycles > 0.0
            and src_stride_b >= hw.tlb.page_bytes
            and strip_w_bytes < float(src_stride_b)
            and not in_l2_warm
        ):
            hop_cost = p_l3_backing * _row_hop_cycles(
                hw.l3, lines_per_row_hop, hw.l3.effective_bw_bpc(active), active, hw.cores
            ) + p_dram_backing * _row_hop_cycles(
                hw.dram, lines_per_row_hop, hw.dram.effective_bw_bpc(active), active, hw.cores
            )
            pack_b_cycles = num_row_hops * hop_cost + pb_lines * (LINE_BYTES / dst_bw_b + alu_b)
        if not in_l2_warm:
            pack_b_l3_bytes = pb_lines * LINE_BYTES * (1.0 + b_spill)

    pf_b_xfer_bytes = 0.0
    pf_load_cycles = 0.0
    if (
        sched.sw_prefetch_b
        and sched.engine == "simd"
        and sched.pack_b == "per_worker_panel"
        and sched.loop_order == "nc_kc_mc"
    ):
        n_chunks_w = max(1.0, float(ceildiv(int(round(n_w)), max(1, int(round(eff_nc))))))
        slabs_per_worker = k_panels * n_chunks_w
        pf_next_frac = (slabs_per_worker - 1.0) / slabs_per_worker if slabs_per_worker > 1.0 else 0.0
        if pack_b_l3_bytes > 0.0:
            if slabs_per_worker <= 1.0:
                held = 0.0
            else:
                slab_bytes = eff_kc * eff_nc * float(b_elem)
                a_rows = (
                    float(min(int(m_w), max(sched.mr, sched.mc)))
                    if (sched.mc < prob.m and (sched.sweep_order == "b_panel_major" or _is_mc_pack_a(prob, sched)))
                    else float(m_w)
                )
                sweep_l2_bytes = slab_bytes + a_rows * eff_kc * float(a_elem) + float(m_w) * min(eff_nc, n_w) * float(c_elem)
                cap_held = 1.0 - _miss_fraction(sweep_l2_bytes + slab_bytes, float(hw.l2.capacity_bytes), l2_knee)
                slab_compute_cy = compute_cycles / slabs_per_worker
                pf_lat_cy = p_l3_backing * hw.l3.latency_cycles + p_dram_backing * hw.dram.latency_cycles
                lat_cover = min(1.0, slab_compute_cy / max(1.0, 2.0 * pf_lat_cy))
                held = pf_next_frac * cap_held * lat_cover
                if src_stride_b >= hw.tlb.page_bytes:
                    held = min(held, 0.25)
            l2_copy_cycles = (
                pb_lines * (2.0 * LINE_BYTES / hw.l2.bw_per_core_bpc + alu_b)
                + num_row_hops * hw.l2.latency_cycles
                + 0.7 * row_hop_tlb
            )
            pack_b_cycles = (1.0 - held) * pack_b_cycles + held * l2_copy_cycles
            pf_b_xfer_bytes = held * pb_lines * LINE_BYTES
        if pf_next_frac > 0.0:
            pf_load_cycles = pf_next_frac * (k_w * cols_packed * float(se) / LINE_BYTES / hw.load_ports)

    return pack_b_cycles, pack_b_l3_bytes, pf_b_xfer_bytes, pf_load_cycles


def _eval_tlb_cycles(
    hw: HardwareSpec,
    prob: Problem,
    sched: Schedule,
    se: int,
    nr: int,
    m_w: float,
    n_w: float,
    cols_packed: float,
    eff_kc: float,
    eff_mc: float,
    eff_nc: float,
    k_panels: float,
    stride_a: int,
    stride_b: int,
    a_is_packed: bool,
    b_is_packed: bool,
    strided_b_conflict_cycles: float,
) -> float:
    tlb_cycles = strided_b_conflict_cycles
    if not a_is_packed and stride_a >= hw.tlb.page_bytes:
        rows_active_a = float(min(prob.m, int(eff_mc) if sched.loop_order == "grid2d_rowblock" else int(m_w)))
        pages_a = rows_active_a * max(1.0, (eff_kc * float(se)) / float(hw.tlb.page_bytes))
        n_panels_reuse = (
            max(1.0, cols_packed / max(float(nr), eff_nc))
            if sched.loop_order == "grid2d_rowblock"
            else max(1.0, n_w / float(nr))
        )
        a_panel_switches = k_panels * n_panels_reuse * max(1.0, rows_active_a / float(sched.mr))
        tlb_cycles += _tlb_miss_cycles(hw, pages_a, a_panel_switches)

    if not b_is_packed and stride_b >= hw.tlb.page_bytes:
        pages_b = eff_kc * max(1.0, (float(nr) * float(se)) / float(hw.tlb.page_bytes))
        m_sweeps_b = max(1.0, m_w / float(sched.mr))
        b_steps = k_panels * m_sweeps_b * max(1.0, n_w / float(nr)) * eff_kc
        tlb_cycles += _tlb_miss_cycles(hw, pages_b, b_steps)
    elif not b_is_packed and stride_b > 0:
        pages_b = (eff_kc * float(stride_b)) / float(hw.tlb.page_bytes)
        if pages_b > hw.tlb.l1_entries:
            m_sweeps_b = max(1.0, m_w / float(sched.mr))
            b_page_cross = k_panels * m_sweeps_b * max(1.0, n_w / float(nr)) * pages_b
            tlb_cycles += _tlb_miss_cycles(hw, pages_b, b_page_cross, l1_overlap=0.20)

    if sched.grid_2d and (prob.m * prob.n * se) > hw.l2.capacity_bytes and sched.loop_order == "grid2d_col":
        if prob.n * se >= hw.tlb.page_bytes:
            pages_c = float(prob.m) * float(sched.mr) * 0.25
            c_steps = (float(m_w) / float(sched.mr)) * max(1.0, cols_packed / float(nr))
            tlb_cycles += _tlb_miss_cycles(hw, pages_c, c_steps)
    return tlb_cycles


def _eval_reduce_narrow(
    hw: HardwareSpec,
    prob: Problem,
    sched: Schedule,
    active: int,
    lanes: int,
    se: int,
    c_elem: int,
    m_w: float,
    n_w: float,
    k_panels: float,
    in_l2_footprint: bool,
    far_bw: float,
    l2_knee: float,
    amx_c_store_cycles: float,
) -> float:
    reduce_narrow_cycles = 0.0
    if sched.pk > 1:
        mn_per_worker = float(prob.m * prob.n) / float(active)
        red_bytes = float(sched.pk - 1 + 2) * mn_per_worker * float(c_elem)
        red_bw = hw.l2.effective_bw_bpc(active) if in_l2_footprint else far_bw
        reduce_narrow_cycles = red_bytes / red_bw + (mn_per_worker / float(lanes)) / hw.fma_units
    elif sched.stage_c_f32 or (sched.pack_a == "widen_shared" and prob.storage_dtype != sched.compute_dtype):
        mn_per_worker = float(prob.m * prob.n) / float(active)
        nar_bytes = mn_per_worker * float(4 + se)
        nar_bw = hw.l2.effective_bw_bpc(active) if in_l2_footprint else far_bw
        reduce_narrow_cycles = nar_bytes / nar_bw

    if sched.engine == "amx":
        c_worker_bytes = float(prob.m * prob.n * se) / float(active)
        c_miss_l2 = _miss_fraction(float(m_w * n_w * se), float(hw.l2.capacity_bytes), l2_knee)
        far_c_bw = max(1e-9, far_bw)
        c_store_bw = hw.l2.bw_per_core_bpc * (1.0 - c_miss_l2) + far_c_bw * c_miss_l2
        c_rfo_mult = 1.0 + c_miss_l2 * (hw.l3.write_allocate_factor - 1.0)
        if hw.amx is not None and hw.amx.store_narrow_cy > 0.0:
            amx_c_store_cycles += c_miss_l2 * c_worker_bytes * max(
                0.0, c_rfo_mult / far_c_bw - 1.0 / hw.l2.bw_per_core_bpc
            )
        else:
            amx_c_store_cycles += c_worker_bytes * c_rfo_mult / c_store_bw
        if k_panels > 1.0:
            stage_bytes = float(prob.m * prob.n * 4) / float(active)
            stage_bw = max(
                1.0,
                hw.amx.tile_load_l2_bpc if hw.amx is not None else hw.l2.bw_per_core_bpc,
            )
            stage_tiles = (float(prob.m * prob.n) / float(active)) / float(max(1, 16 * 16))
            amx_c_store_cycles += (k_panels - 1.0) * (
                2.0 * stage_bytes / stage_bw + 2.0 * stage_tiles * 6.0
            )
        reduce_narrow_cycles += amx_c_store_cycles
    return reduce_narrow_cycles


def _eval_sync_ns(hw: HardwareSpec, prob: Problem, sched: Schedule, active: int) -> float:
    if active <= 1 or sched.launcher == "serial":
        return 0.0
    if sched.launcher == "parallelize" and hw.sync.parallelize_ns > 0.0:
        launch = hw.sync.parallelize_ns if prob.warm_pool else hw.sync.fork_cold_ns
        barrier = hw.sync.parallelize_ns
    else:
        launch = hw.sync.fork_warm_ns if prob.warm_pool else hw.sync.fork_cold_ns
        barrier = hw.sync.phase_barrier_ns
    extra_barriers = 0
    if sched.pack_a in ("shared", "widen_shared"):
        extra_barriers += 1
    if sched.pack_b in ("shared_all", "widen_shared"):
        extra_barriers += 1
    if sched.pk > 1:
        extra_barriers += 1
    return launch + float(extra_barriers) * barrier


def evaluate(
    hw: HardwareSpec,
    prob: Problem,
    sched: Schedule,
    warm_inputs: bool = True,
    lb: LowerBound | None = None,
    check: bool = True,
) -> CostBreakdown:
    """Evaluate expected runtime and detailed bottleneck breakdown of `sched`."""
    violations = tuple(check_feasibility(hw, prob, sched)) if check else ()
    eff_lb = lb if lb is not None else compute_lower_bound(
        hw, prob, engine=sched.engine, compute_dtype=sched.compute_dtype, warm_inputs=warm_inputs
    )
    if violations:
        return CostBreakdown(
            feasible=False,
            violations=violations,
            active_workers=sched.active_workers(),
            total_ns=float("inf"),
            gflops=0.0,
            eta_peak=0.0,
            pct_sol=0.0,
            lower_bound_ns=eff_lb.total_ns,
            compute_cycles=float("inf"),
            memory_cycles=float("inf"),
            tlb_cycles=0.0,
            pack_a_cycles=0.0,
            pack_b_cycles=0.0,
            reduce_narrow_cycles=0.0,
            sync_ns=0.0,
            q_l1_bytes=0.0,
            q_l2_bytes=0.0,
            q_l3_bytes=0.0,
            q_dram_bytes=0.0,
            eff_l1_cap=hw.l1.capacity_bytes,
            eff_l2_cap=hw.l2.capacity_bytes,
            bottleneck="infeasible",
            load_imbalance=1.0,
        )

    m, n, k = prob.m, prob.n, prob.k
    se = prob.storage_dtype.bytes
    ce = sched.compute_dtype.bytes
    lanes = hw.lanes(sched.compute_dtype)
    nr = sched.effective_nr(hw)
    active = sched.active_workers()

    geom = _assign_busiest_worker(hw, prob, sched)
    m_w, n_w, k_w, cols_packed = geom["m_w"], geom["n_w"], geom["k_w"], geom["cols_packed"]
    eff_kc = float(min(int(k_w), sched.kc))
    eff_mc = float(min(int(m_w), sched.mc))
    eff_nc = float(min(int(n_w), sched.nc))
    if sched.engine == "amx":
        k_steps_w = float(ceildiv(int(k_w), hw.amx.k_elems if hw.amx else 32))
        k_panels = float(ceildiv(int(k_w), max(32, sched.kc)))
    else:
        k_steps_w = k_w
        k_panels = float(ceildiv(int(k_w), max(1, sched.kc)))

    # 1. Core execution cycles on busiest worker.
    a_is_packed = sched.pack_a in ("per_worker", "shared", "widen_shared", "widen_per_worker")
    b_is_packed = sched.pack_b in ("per_worker_panel", "per_worker_group", "shared_all", "widen_shared", "widen_per_worker")
    a_widens_in_loop = prob.storage_dtype != sched.compute_dtype and sched.pack_a == "none"
    b_widens_in_loop = prob.storage_dtype != sched.compute_dtype and sched.pack_b == "none"

    full_tiles = geom["full_tiles"]
    tail_m_tiles = geom["tail_m_tiles"]
    tail_n_tiles = geom["tail_n_tiles"]
    last_m_rows = int(geom["last_m_rows"])
    last_n_cols = int(geom["last_n_cols"])
    total_tile_calls = k_panels * (full_tiles + tail_m_tiles + tail_n_tiles)

    compute_cycles, nonoverlap_cycles, amx_c_store_cycles = _eval_core_cycles(
        hw, prob, sched, nr, lanes, k_w, k_steps_w, k_panels,
        full_tiles, tail_m_tiles, tail_n_tiles, last_m_rows, last_n_cols,
        total_tile_calls, a_is_packed, a_widens_in_loop, b_widens_in_loop,
    )

    # 2. Effective cache capacities under strided access and working sets.
    a_elem = ce if a_is_packed else se
    b_elem = ce if b_is_packed else se
    c_elem = 4 if (sched.stage_c_f32 or sched.pk > 1) else se

    src_stride_a = k * se
    src_stride_b = n * se
    stride_a = src_stride_a if not a_is_packed else int(eff_kc) * sched.mr * ce
    stride_b = src_stride_b if not b_is_packed else nr * ce

    if sched.loop_order == "mc_kc_nc":
        b_sweep_bytes = int(n_w) * b_elem
    elif sched.loop_order == "kc_mc_nc":
        b_sweep_bytes = int(eff_nc) * b_elem if sched.pk > 1 else nr * b_elem
    else:
        b_sweep_bytes = nr * b_elem

    b_span_lines = max(1, b_sweep_bytes // 64)
    a_span_lines = max(1, int(eff_kc * a_elem) // 64)

    eff_l1_b = _effective_capacity(hw.l1, stride_b, b_span_lines) if not b_is_packed else hw.l1.capacity_bytes
    eff_l2_b = _effective_capacity(hw.l2, stride_b, b_span_lines) if not b_is_packed else hw.l2.capacity_bytes
    eff_l1_a = _effective_capacity(hw.l1, stride_a, a_span_lines) if not a_is_packed else hw.l1.capacity_bytes
    eff_l2_a = _effective_capacity(hw.l2, stride_a, a_span_lines) if not a_is_packed else hw.l2.capacity_bytes
    eff_l1_cap = min(eff_l1_a, eff_l1_b)
    eff_l2_cap = min(eff_l2_a, eff_l2_b)

    scratch_bytes = 0.0
    if sched.pk > 1:
        scratch_bytes += float(sched.pk - 1) * float(m * n * c_elem)
    elif sched.stage_c_f32:
        scratch_bytes += float(m * n * 4)
    if sched.pack_a == "shared":
        scratch_bytes += float(m * k * ce)
    elif sched.pack_a == "widen_shared":
        scratch_bytes += float(m * k * 4 + m * n * 4)
    if sched.pack_b == "shared_all":
        scratch_bytes += float(k * n * ce)
    elif sched.pack_b == "widen_shared":
        scratch_bytes += float(k * n * 4)

    total_footprint = float(m * k * se + k * n * se + m * n * se) + scratch_bytes
    p_l3_backing, p_dram_backing = _backing_probs(hw, total_footprint, warm_inputs)
    c_agg_l2 = float(hw.l2.capacity_bytes * max(1, active))
    in_l2_footprint = total_footprint <= 0.7 * c_agg_l2
    in_l2_warm = warm_inputs and in_l2_footprint
    far_bw = hw.l3.effective_bw_bpc(active) * p_l3_backing + hw.dram.effective_bw_bpc(active) * p_dram_backing
    src_bw = hw.l2.effective_bw_bpc(active) if in_l2_warm else far_bw

    if sched.engine == "amx":
        a_step_bytes = float(sched.mr) * float(hw.amx.k_elems * 2) if hw.amx else 0.0
        b_step_bytes = float(nr) * float(hw.amx.k_elems * 2) if hw.amx else 0.0
        a_split_mult = (
            hw.amx.split_line_factor
            if (hw.amx and not a_is_packed and (k * se) % 64 != 0)
            else 1.0
        )
        a_l1_raw = (full_tiles + tail_m_tiles + tail_n_tiles) * k_steps_w * a_step_bytes * a_split_mult
        b_l1_raw = (full_tiles + tail_m_tiles + tail_n_tiles) * k_steps_w * b_step_bytes
    elif sched.vec_axis == "k":
        a_l1_raw = (full_tiles + tail_m_tiles + tail_n_tiles) * float(sched.mr) * k_w * float(a_elem)
        b_l1_raw = (full_tiles + tail_m_tiles + tail_n_tiles) * float(sched.nr_full_vecs) * k_w * float(b_elem)
    else:
        a_l1_raw = k_w * (
            full_tiles * float(sched.mr * a_elem)
            + tail_m_tiles * float(last_m_rows * a_elem)
            + tail_n_tiles * float(sched.mr * a_elem)
        )
        b_l1_raw = k_w * (
            full_tiles * float(nr * b_elem)
            + tail_m_tiles * float(nr * b_elem)
            + tail_n_tiles * float(last_n_cols * b_elem)
        )

    c_tiles_total_bytes = total_tile_calls * float(sched.mr * nr * c_elem)
    c_write_bytes = float(m_w * n_w * c_elem) * (k_panels + (k_panels - 1.0))

    mc_pack_a = _is_mc_pack_a(prob, sched)
    (
        ws_a_l1, ws_a_l2, ws_b_l1, ws_b_l2, ws_b_group_l2, ws_c_l2,
        a_unique_bytes, b_unique_bytes, b_slab_bytes, b_panel_bytes, a_panel_bytes,
        b_src_stream, b_reuse_bytes,
    ) = _eval_loop_working_sets(
        sched, m, nr, se, a_elem, b_elem, c_elem, m_w, n_w, k_w, cols_packed,
        eff_kc, eff_mc, eff_nc, b_is_packed, eff_l2_b, mc_pack_a=mc_pack_a,
    )

    l1_knee = hw.l1.knee_frac if hw.l1.knee_frac > 0.0 else 0.50
    l2_knee = (
        hw.l2.knee_frac
        if hw.l2.knee_frac > 0.0
        else min(0.70, max(0.55, 1.0 - 5.0 / float(max(8, hw.l2.associativity))))
    )
    ws_a_l1_eff = ws_a_l1
    ws_a_l2_eff = ws_a_l2
    if not a_is_packed and b_is_packed:
        # Strided unpacked A touches only eff_cap / cap of the cache sets, while
        # contiguous packed B spreads uniformly across all sets.
        if sched.loop_order == "nc_kc_mc":
            a_self = (
                min(m_w, eff_mc) * eff_kc * float(a_elem)
                if sched.sweep_order == "b_panel_major"
                else a_panel_bytes
            )
        elif sched.loop_order == "grid2d_rowblock":
            a_self = eff_mc * eff_kc * float(a_elem)
        elif sched.loop_order == "grid2d_col":
            a_self = float(m) * eff_kc * float(a_elem)
        elif sched.loop_order == "kc_mc_nc":
            a_self = m_w * eff_kc * float(a_elem)
        else:
            a_self = float(sched.mr) * eff_kc * float(a_elem)
        ws_a_l1_eff = a_self + max(0.0, ws_a_l1 - a_self) * (
            float(eff_l1_a) / float(max(1, hw.l1.capacity_bytes))
        )
        ws_a_l2_eff = a_self + max(0.0, ws_a_l2 - a_self) * (
            float(eff_l2_a) / float(max(1, hw.l2.capacity_bytes))
        )

    miss_a_l1 = _miss_fraction(ws_a_l1_eff, float(eff_l1_a), l1_knee)
    miss_b_l1 = _miss_fraction(ws_b_l1, float(eff_l1_b), l1_knee)
    miss_a_l2 = _miss_fraction(ws_a_l2_eff, float(eff_l2_a), l2_knee)
    miss_b_l2 = _miss_fraction(ws_b_l2, float(eff_l2_b), l2_knee)
    miss_c_l2 = _miss_fraction(ws_c_l2, float(hw.l2.capacity_bytes), l2_knee) if k_panels > 1.0 else 0.0
    miss_c_l1 = _miss_fraction(ws_c_l2, float(hw.l1.capacity_bytes), l1_knee)

    if (
        sched.sw_prefetch_b
        and sched.engine == "simd"
        and sched.pack_b == "per_worker_panel"
        and sched.loop_order == "nc_kc_mc"
        and sched.pk <= 1
        and prob.storage_dtype == sched.compute_dtype
        and b_reuse_bytes > 0.0
    ):
        # During active next-slab prefetching, both the current B slab and prefetched lines occupy L2.
        n_chunks_w = max(1.0, float(ceildiv(int(round(n_w)), max(1, int(round(eff_nc))))))
        slabs_per_worker = k_panels * n_chunks_w
        pf_next_frac = (slabs_per_worker - 1.0) / slabs_per_worker if slabs_per_worker > 1.0 else 0.0
        if pf_next_frac > 0.0:
            nc_eff_i = max(nr, int(round(eff_nc)))
            kc_eff_i = max(1, int(round(eff_kc)))
            row_lines = max(1, (nc_eff_i * se + 63) // 64)
            full_calls_slab = max(1, (int(round(m_w)) // sched.mr) * ceildiv(nc_eff_i, nr))
            steps_slab = max(1, kc_eff_i // max(1, sched.ku))
            pfl = max(1, min(8, ceildiv(kc_eff_i * row_lines, full_calls_slab * steps_slab)))
            pf_groups = ceildiv(row_lines, pfl)
            segs = ceildiv(kc_eff_i, steps_slab)
            pf_need = min(full_calls_slab, segs * pf_groups)
            pf_active_frac = pf_next_frac * (float(pf_need) / float(full_calls_slab))
            miss_b_pf = _miss_fraction(ws_b_l2 + b_slab_bytes, float(eff_l2_b), l2_knee)
            miss_b_l2 = (1.0 - pf_active_frac) * miss_b_l2 + pf_active_frac * miss_b_pf

    a_line_amplification = 1.0
    a_rows_thrash = False
    a_rows_set_sat = False
    if not a_is_packed and stride_a >= int(LINE_BYTES) and stride_a % int(LINE_BYTES) == 0:
        l1_sets = hw.l1.num_sets
        distinct_sets = max(1, l1_sets // math.gcd(stride_a // int(LINE_BYTES), l1_sets))
        rows_per_set = ceildiv(sched.mr, distinct_sets)
        b_step_lines = ceildiv(nr * b_elem, int(LINE_BYTES))
        ways_needed = rows_per_set + max(2, b_step_lines + 2)
        a_rows_thrash = ways_needed > hw.l1.associativity
        a_rows_set_sat = (
            ways_needed >= hw.l1.associativity
            and stride_a >= hw.tlb.page_bytes
            and stride_a % hw.tlb.page_bytes == 0
        )
    if (
        not a_is_packed
        and sched.vec_axis == "n"
        and sched.engine == "simd"
        and stride_a >= int(LINE_BYTES)
        and miss_a_l1 > 0.0
    ):
        if a_rows_thrash:
            max_amp = LINE_BYTES / float(a_elem)
            a_line_amplification = 1.0 + miss_a_l1 * (max_amp - 1.0)
            if stride_a >= hw.tlb.page_bytes:
                compute_cycles += miss_a_l1 * 0.45 * k_w * (full_tiles + tail_m_tiles + tail_n_tiles)
        elif a_rows_set_sat:
            compute_cycles += miss_a_l1 * 0.45 * k_w * (full_tiles + tail_m_tiles + tail_n_tiles)

    amx_groups = 1.0
    amx_miss_a_grp = 0.0
    if sched.engine == "amx":
        amx_groups = max(1.0, cols_packed / max(float(nr), eff_nc))
        a_once_amx = float(m_w) * k_w * float(se)
        b_grp_stream = 2.0 * k_w * eff_nc * float(se)
        eff_l2_a_src = _effective_capacity(hw.l2, src_stride_a, max(1, int(eff_kc * se) // 64))
        ws_a_grp = a_once_amx + b_grp_stream * (
            float(eff_l2_a_src) / float(max(1, hw.l2.capacity_bytes))
        )
        amx_miss_a_grp = _miss_fraction(ws_a_grp, float(eff_l2_a_src), l2_knee)
        if not a_is_packed:
            a_unique_bytes = a_once_amx * (1.0 + max(0.0, amx_groups - 1.0) * amx_miss_a_grp)

    a_miss_l2_bytes = a_unique_bytes + miss_a_l2 * max(0.0, a_l1_raw - a_unique_bytes)
    if a_is_packed:
        if sched.pack_a in ("per_worker", "widen_per_worker"):
            if sched.engine == "amx":
                pack_a_ws = float(sched.mr) * eff_kc * float(a_elem) + eff_kc * eff_nc * float(b_elem)
                miss_pack_a_l2 = _miss_fraction(pack_a_ws, float(hw.l2.capacity_bytes), l2_knee)
            else:
                pack_a_ws = m_w * eff_kc * float(a_elem) + (b_reuse_bytes if sched.loop_order == "nc_kc_mc" else 0.0)
                miss_pack_a_l2 = _miss_fraction(pack_a_ws, float(eff_l2_a), l2_knee)
            a_miss_l2_bytes = (
                miss_pack_a_l2 * a_unique_bytes
                + miss_a_l2 * max(0.0, a_l1_raw - a_unique_bytes)
            )
        elif ws_a_l2 <= float(eff_l2_a):
            a_miss_l2_bytes = a_unique_bytes

    chunk_passes = (
        max(1.0, float(ceildiv(int(round(n_w)), max(1, int(round(eff_nc))))))
        if mc_pack_a
        else 1.0
    )
    if sched.loop_order == "nc_kc_mc" and sched.engine == "simd":
        a_pass_bytes = float(m_w) * k_w * float(a_elem)
        if not mc_pack_a:
            chunk_passes = max(1.0, n_w / max(1.0, eff_nc))
        if sched.pack_a in ("per_worker", "widen_per_worker"):
            ws_a_pass = float(m_w) * eff_kc * float(a_elem) + b_slab_bytes + b_src_stream + float(m_w) * min(eff_nc, n_w) * float(c_elem)
        else:
            ws_a_pass = a_pass_bytes + k_w * eff_nc * float(se) + float(m_w) * eff_nc * float(c_elem)
        miss_a_pass = _miss_fraction(ws_a_pass, float(eff_l2_a), l2_knee)
        ws_a_panel = (
            (min(float(m_w), eff_mc) * eff_kc * float(a_elem) + b_panel_bytes)
            if sched.sweep_order == "b_panel_major"
            else (a_panel_bytes + b_slab_bytes)
        )
        miss_a_panel = _miss_fraction(ws_a_panel, float(hw.l2.capacity_bytes), l2_knee)
        if mc_pack_a:
            pack_a_ws = eff_mc * eff_kc * float(a_elem) + (
                b_panel_bytes if sched.sweep_order == "b_panel_major" else b_reuse_bytes
            )
            a_first_base = _miss_fraction(pack_a_ws, float(hw.l2.capacity_bytes), l2_knee)
            a_first_bytes = a_pass_bytes * chunk_passes * a_first_base
        else:
            if sched.pack_a in ("per_worker", "widen_per_worker"):
                pack_a_ws = m_w * eff_kc * float(a_elem) + b_reuse_bytes
                a_first_base = _miss_fraction(pack_a_ws, float(eff_l2_a), l2_knee)
            else:
                a_first_base = 1.0
            a_first_bytes = a_pass_bytes * (a_first_base + max(0.0, chunk_passes - 1.0) * miss_a_pass)
        a_miss_l2_bytes = min(
            a_l1_raw,
            a_first_bytes + miss_a_panel * max(0.0, a_l1_raw - a_pass_bytes * chunk_passes),
        )

    if sched.loop_order == "grid2d_rowblock":
        num_rb = max(1.0, m_w / max(float(sched.mr), eff_mc))
        b_rb_reads = min(b_l1_raw, b_unique_bytes * num_rb)
        miss_b_grp = _miss_fraction(ws_b_group_l2, float(eff_l2_b), l2_knee)
        b_init = 0.0 if (b_is_packed and ws_b_group_l2 <= float(eff_l2_b)) else b_unique_bytes
        b_miss_l2_bytes = (
            b_init
            + miss_b_grp * max(0.0, b_rb_reads - b_unique_bytes)
            + miss_b_l2 * max(0.0, b_l1_raw - b_rb_reads)
        )
    else:
        b_miss_l2_bytes = b_unique_bytes + miss_b_l2 * max(0.0, b_l1_raw - b_unique_bytes)
        if b_is_packed and ws_b_l2 <= float(eff_l2_b):
            if sched.pack_b in ("per_worker_panel", "per_worker_group"):
                b_pack_ws = (b_slab_bytes + b_src_stream) if sched.engine == "simd" else b_slab_bytes
                miss_b_slab = (
                    _miss_fraction(b_pack_ws, float(eff_l2_b), l2_knee)
                    if sched.loop_order == "nc_kc_mc"
                    else 0.0
                )
                b_miss_l2_bytes = miss_b_slab * b_unique_bytes + miss_b_l2 * max(0.0, b_l1_raw - b_unique_bytes)
            else:
                b_miss_l2_bytes = b_unique_bytes

    if in_l2_warm and eff_l2_cap >= 0.8 * hw.l2.capacity_bytes:
        if not a_is_packed:
            a_miss_l2_bytes = miss_a_l2 * a_l1_raw
        if not b_is_packed:
            b_miss_l2_bytes = miss_b_l2 * b_l1_raw
        miss_c_l2 = 0.0

    c_cold_l3 = (
        float(m_w * n_w * c_elem) * hw.l3.write_allocate_factor
        if not in_l2_footprint
        and not (sched.grid_2d and m_w * n_w * se <= 0.5 * hw.l2.capacity_bytes)
        else 0.0
    )
    c_acc_read_l3 = miss_c_l2 * max(0.0, k_panels - 1.0) * float(m_w * n_w * c_elem)
    c_acc_wb_l3 = c_acc_read_l3
    c_l3_bytes = c_cold_l3 + c_acc_read_l3 + c_acc_wb_l3

    if sched.loop_order == "mc_kc_nc":
        a_l3_slice = float(active) * float(sched.mr) * eff_kc * float(a_elem)
        b_l3_slice = eff_kc * min(float(n), float(active) * n_w) * float(b_elem)
    elif sched.loop_order == "grid2d_rowblock":
        a_l3_slice = min(float(m), float(active) * eff_mc) * eff_kc * float(a_elem)
        b_l3_slice = float(active) * eff_kc * eff_nc * float(b_elem)
    else:
        a_row_slice = eff_mc if mc_pack_a else m_w
        a_l3_slice = min(float(m), float(active) * a_row_slice) * eff_kc * float(a_elem)
        b_l3_slice = float(active) * eff_kc * min(eff_nc, n_w) * float(b_elem)

    miss_ab_l3 = _miss_fraction(a_l3_slice + b_l3_slice, float(hw.l3.capacity_bytes), 0.75)
    miss_c_l3 = (
        _miss_fraction(float(m * n * c_elem) + a_l3_slice, float(hw.l3.capacity_bytes), 0.75)
        if k_panels > 1.0
        else 0.0
    )

    a_once_bytes = float(m_w) * k_w * float(a_elem)
    b_once_bytes = k_w * cols_packed * float(b_elem)
    a_coherency_bytes = 0.0
    b_coherency_bytes = 0.0
    a_once_dram = a_once_bytes
    b_once_dram = b_once_bytes
    if active > 1:
        remote_frac = float(active - 1) / float(active)
        if sched.pack_a in ("shared", "widen_shared"):
            mod_l2_frac_a = 1.0 - _miss_fraction(
                float(m * k * a_elem) / float(active), float(hw.l2.capacity_bytes), l2_knee
            )
            a_coherency_bytes = min(a_miss_l2_bytes, a_once_bytes) * remote_frac * mod_l2_frac_a
            a_once_dram = a_once_bytes * (1.0 - mod_l2_frac_a)
        if sched.pack_b in ("shared_all", "widen_shared"):
            mod_l2_frac_b = 1.0 - _miss_fraction(
                float(k * n * b_elem) / float(active), float(hw.l2.capacity_bytes), l2_knee
            )
            b_coherency_bytes = min(b_miss_l2_bytes, b_once_bytes) * remote_frac * mod_l2_frac_b
            b_once_dram = b_once_bytes * (1.0 - mod_l2_frac_b)

    a_dram_bytes = p_dram_backing * min(a_once_dram, a_miss_l2_bytes) + miss_ab_l3 * max(0.0, a_miss_l2_bytes - a_once_bytes)
    b_dram_bytes = p_dram_backing * min(b_once_dram, b_miss_l2_bytes) + miss_ab_l3 * max(0.0, b_miss_l2_bytes - b_once_bytes)
    c_dram_bytes = p_dram_backing * c_cold_l3 + miss_c_l3 * (c_acc_read_l3 + c_acc_wb_l3)

    q_l3_compute = a_miss_l2_bytes + b_miss_l2_bytes + c_l3_bytes
    q_dram_compute = a_dram_bytes + b_dram_bytes + c_dram_bytes

    b_l3_bw_penalty = 1.0
    strided_b_conflict_cycles = 0.0
    if (
        not b_is_packed
        and not sched.sw_prefetch_b
        and src_stride_b >= hw.tlb.page_bytes
        and sched.vec_axis == "n"
        and m > 1
    ):
        if miss_b_l2 > 0.1 or b_miss_l2_bytes > 0.3 * b_unique_bytes:
            b_l3_bw_penalty = 2.0
            if sched.loop_order == "kc_mc_nc" and eff_l2_b < k_w * float(nr * b_elem):
                n_cols_w = max(1.0, n_w / float(nr))
                strided_b_conflict_cycles = miss_b_l2 * n_cols_w * k_w * (hw.l3.latency_cycles * 0.28)
        elif sched.loop_order == "kc_mc_nc" and eff_nc < n_w and not in_l2_footprint:
            strip_lines = max(1.0, (eff_nc * float(b_elem)) / LINE_BYTES)
            n_strips = max(1.0, n_w / eff_nc)
            strided_b_conflict_cycles = (
                n_strips * k_w * (hw.l3.latency_cycles * 0.20 / strip_lines)
                + _tlb_miss_cycles(hw, eff_kc, n_strips * k_w)
            )

    b_hop_cycles = 0.0
    b_hop_l3_bytes = 0.0
    b_hop_dram_bytes = 0.0
    hop_calibrated = hw.dram.hop_cycles > 0.0 and hw.l3.hop_cycles > 0.0
    if (
        hop_calibrated
        and sched.engine != "amx"
        and not b_is_packed
        and stride_b >= hw.tlb.page_bytes
        and eff_kc > 1.0
        and b_miss_l2_bytes > 0.0
    ):
        tile_row_bytes = float(nr * b_elem)
        chunk_row_bytes = max(tile_row_bytes, eff_nc * float(b_elem))
        active_streams = eff_kc + (min(m_w, float(sched.mr)) if not a_is_packed else 1.0)
        hop_bytes = chunk_row_bytes if active_streams <= float(hw.l2.prefetch_streams) else tile_row_bytes
        hop_lines = max(1.0, hop_bytes / LINE_BYTES)
        b_hop_dram_bytes = min(b_dram_bytes, b_miss_l2_bytes)
        b_hop_l3_bytes = b_miss_l2_bytes - b_hop_dram_bytes
        b_hop_cycles = (b_hop_l3_bytes / hop_bytes) * _row_hop_cycles(
            hw.l3, hop_lines, hw.l3.effective_bw_bpc(active), active, hw.cores
        ) + (b_hop_dram_bytes / hop_bytes) * _row_hop_cycles(
            hw.dram, hop_lines, hw.dram.effective_bw_bpc(active), active, hw.cores
        )
        b_l3_bw_penalty = 1.0
        strided_b_conflict_cycles = 0.0

    q_l2_compute = max(
        q_l3_compute,
        a_unique_bytes * (0.2 + 0.8 * miss_a_l1)
        + b_unique_bytes * (0.2 + 0.8 * miss_b_l1)
        + miss_a_l1 * max(0.0, a_l1_raw * a_line_amplification - a_unique_bytes)
        + miss_b_l1 * max(0.0, b_l1_raw - b_unique_bytes)
        + float(m_w * n_w * c_elem),
    )
    q_l1_compute = max(q_l2_compute, a_l1_raw + b_l1_raw + c_tiles_total_bytes)

    # 3. Packing, pre-widening, K-split reduction, and C narrowing costs.
    pack_a_cycles, pack_a_l3_bytes = _eval_pack_a(
        hw, prob, sched, active, se, ce, m_w, k_w, eff_kc, k_panels, src_stride_a, src_bw, in_l2_warm,
        amx_groups=amx_groups, amx_miss_a_grp=amx_miss_a_grp,
        eff_mc=eff_mc, chunk_passes=chunk_passes, mc_pack_a=mc_pack_a,
        b_slab_bytes=b_slab_bytes, n_w=n_w, eff_nc=eff_nc, c_elem=c_elem, l2_knee=l2_knee,
    )
    pack_b_cycles, pack_b_l3_bytes, pf_b_xfer_bytes, pf_load_cycles = _eval_pack_b(
        hw, prob, sched, active, se, a_elem, b_elem, c_elem, m_w, n_w, k_w, cols_packed,
        eff_kc, eff_nc, k_panels, src_stride_b, src_bw, in_l2_warm,
        p_l3_backing, p_dram_backing, l2_knee, compute_cycles,
        nr=nr,
    )
    compute_cycles += pf_load_cycles

    # 4. TLB miss cycles during the inner compute sweeps.
    tlb_cycles = _eval_tlb_cycles(
        hw, prob, sched, se, nr, m_w, n_w, cols_packed, eff_kc, eff_mc, eff_nc, k_panels,
        stride_a, stride_b, a_is_packed, b_is_packed, strided_b_conflict_cycles,
    )

    # 5. K-split parallel reduction and C narrowing.
    reduce_narrow_cycles = _eval_reduce_narrow(
        hw, prob, sched, active, lanes, se, c_elem, m_w, n_w, k_panels,
        in_l2_footprint, far_bw, l2_knee, amx_c_store_cycles,
    )

    # 6. Combine ECM roofline and compulsory lower-bound guarantee.
    total_bytes = float(m * k * se + k * n * se + m * n * se)
    comp_l3_per_w = (max(0.0, total_bytes - float(hw.l3.capacity_bytes)) if warm_inputs else total_bytes) / float(active)
    comp_l2_per_w = max(0.0, total_bytes - float(hw.l2.capacity_bytes * active)) / float(active)
    comp_l1_per_w = max(0.0, total_bytes - float(hw.l1.capacity_bytes * active)) / float(active)

    q_dram = max(comp_l3_per_w, q_dram_compute + p_dram_backing * (pack_a_l3_bytes + pack_b_l3_bytes))
    q_l3 = max(q_dram, comp_l3_per_w, q_l3_compute + pack_a_l3_bytes + pack_b_l3_bytes)
    q_l2 = max(q_l3, comp_l2_per_w, q_l2_compute)
    q_l1 = max(q_l2, comp_l1_per_w, q_l1_compute)

    bw_l1 = hw.l1.effective_bw_bpc(active)
    bw_l2 = hw.l2.effective_bw_bpc(active)
    if sched.engine == "amx" and hw.amx is not None:
        bw_l1 = hw.amx.tile_load_bpc
        bw_l2 = hw.amx.tile_load_l2_bpc
    bw_l3 = hw.l3.effective_bw_bpc(active)
    bw_dram = hw.dram.effective_bw_bpc(active)

    strided_b_frac = (b_miss_l2_bytes / max(1.0, q_l3_compute)) if b_l3_bw_penalty > 1.0 else 0.0
    eff_penalty = 1.0 + strided_b_frac * (b_l3_bw_penalty - 1.0)
    bw_coh = hw.effective_handoff_bpc(active)

    src_l1 = max(0.0, q_l1_compute - q_l2_compute)
    src_l2 = max(0.0, q_l2_compute - q_l3_compute)
    src_l3 = max(0.0, q_l3_compute - q_dram_compute)
    t_bw_l1 = src_l1 / bw_l1
    t_bw_l2 = src_l2 / bw_l2
    t_bw_l3 = (src_l3 * eff_penalty) / bw_l3
    t_bw_dram = (q_dram_compute * eff_penalty) / bw_dram

    if sched.engine == "amx" and hw.amx is not None:
        memory_cycles = (
            t_bw_l1
            + t_bw_l2
            + t_bw_l3
            + t_bw_dram
            + min(src_l3, a_coherency_bytes + b_coherency_bytes) * max(0.0, 1.0 / bw_coh - 1.0 / bw_l3)
        )
        strided = hw.amx.tile_load_strided_bpc
        if not a_is_packed and 0.0 < strided < hw.amx.tile_load_l2_bpc:
            if src_stride_a >= hw.tlb.page_bytes:
                memory_cycles += a_l1_raw * (1.0 / strided - 1.0 / hw.amx.tile_load_l2_bpc)
            elif src_stride_a >= 1024 and (src_stride_a & (src_stride_a - 1)) == 0:
                conflict = 0.75 if src_stride_a >= 2048 else 0.45
                memory_cycles += conflict * a_l1_raw * (1.0 / strided - 1.0 / hw.amx.tile_load_l2_bpc)
        if sched.sw_prefetch_a and not a_is_packed:
            memory_cycles += (a_l1_raw / LINE_BYTES) / hw.load_ports
        compute_phase_cycles = compute_cycles + memory_cycles + tlb_cycles
    else:
        if sched.loop_order == "nc_kc_mc" and sched.sweep_order != "b_panel_major":
            npan_chunk = max(1.0, min(eff_nc, n_w) / float(nr))
            c_edge_l3_target = c_acc_read_l3 / npan_chunk
        else:
            c_edge_l3_target = c_acc_read_l3 + c_cold_l3
        c_far_dram = min(c_dram_bytes, c_edge_l3_target, q_dram_compute)
        c_far_l3 = min(max(0.0, c_edge_l3_target - c_far_dram), src_l3)
        c_edge_cycles = c_far_l3 / bw_l3 + c_far_dram / bw_dram
        c_near_share = miss_c_l1 * (1.0 - miss_c_l2)
        chunks_per_pass = (
            max(1.0, n_w / max(1.0, eff_nc))
            if sched.loop_order in ("nc_kc_mc", "kc_mc_nc")
            else 1.0
        )
        c_band_visits = k_panels * (float(m_w) / float(sched.mr)) * chunks_per_pass
        c_edge_cycles += c_near_share * (
            c_band_visits * float(sched.mr) * hw.l2.latency_cycles
            + c_write_bytes / hw.l2.bw_per_core_bpc
        )
        ovl_l3 = max(0.0, src_l3 - c_far_l3 - min(b_hop_l3_bytes, src_l3))
        ovl_dram = max(0.0, q_dram_compute - c_far_dram - min(b_hop_dram_bytes, q_dram_compute))
        a_hop_cycles = 0.0
        a_exposed = 0.0
        if (
            hop_calibrated
            and not a_is_packed
            and sched.vec_axis == "n"
            and src_stride_a >= int(LINE_BYTES)
            and a_miss_l2_bytes > 0.0
        ):
            piece_bytes = max(float(a_elem), eff_kc * float(a_elem))
            piece_lines = max(1.0, piece_bytes / LINE_BYTES)
            near_lines = min(piece_lines, HOP_FIT_LINES)
            a_exposed = near_lines / piece_lines
            a_far_dram = min(a_dram_bytes, ovl_dram)
            a_far_l3 = min(max(0.0, a_miss_l2_bytes - a_dram_bytes), ovl_l3)
            a_hop_cycles = (a_far_l3 / piece_bytes) * _row_hop_cycles(
                hw.l3, near_lines, hw.l3.effective_bw_bpc(active), active, hw.cores
            ) + (a_far_dram / piece_bytes) * _row_hop_cycles(
                hw.dram, near_lines, hw.dram.effective_bw_bpc(active), active, hw.cores
            )
            if sched.mr <= max(4, hw.l2.prefetch_streams // 2) and piece_lines > HOP_FIT_LINES:
                atten = min(1.0, HOP_FIT_LINES / piece_lines)
                a_hop_cycles *= atten
            ovl_l3 -= a_exposed * a_far_l3
            ovl_dram -= a_exposed * a_far_dram
        coh_l3 = min(ovl_l3, a_coherency_bytes + b_coherency_bytes)
        ovl_l3_rem = max(0.0, ovl_l3 - coh_l3)
        inv_l1 = 1.0 / bw_l1
        xfer_l2 = src_l2 * max(0.0, 1.0 / bw_l2 - inv_l1)
        xfer_l3 = ovl_l3_rem * eff_penalty * max(0.0, 1.0 / bw_l3 - inv_l1)
        xfer_coh = coh_l3 * max(0.0, 1.0 / bw_coh - inv_l1)
        xfer_dram = ovl_dram * eff_penalty * max(0.0, 1.0 / bw_dram - inv_l1)
        xfer_pf = pf_b_xfer_bytes * (p_l3_backing / bw_l3 + p_dram_backing / bw_dram)
        memory_cycles = nonoverlap_cycles + xfer_l2 + xfer_l3 + xfer_coh + xfer_dram + xfer_pf
        a_far_share = min(1.0, a_miss_l2_bytes / max(1.0, a_l1_raw))
        a_share_left = 1.0 - a_exposed
        a_coh_ovl = min(a_share_left * a_coherency_bytes, coh_l3)
        a_ovl_dram = min(a_share_left * a_dram_bytes, ovl_dram)
        a_ovl_l3 = min(a_share_left * max(0.0, a_miss_l2_bytes - a_coherency_bytes - a_dram_bytes), ovl_l3_rem)
        a_far_xfer = (
            eff_penalty * (
                a_ovl_l3 * max(0.0, 1.0 / bw_l3 - inv_l1)
                + a_ovl_dram * max(0.0, 1.0 / bw_dram - inv_l1)
            )
            + a_coh_ovl * max(0.0, 1.0 / bw_coh - inv_l1)
        )
        even_cycles = memory_cycles - a_far_xfer
        overlapped_cycles = max(
            a_far_share * compute_cycles, a_far_share * even_cycles + a_far_xfer
        ) + max(
            (1.0 - a_far_share) * compute_cycles, (1.0 - a_far_share) * even_cycles
        )
        compute_phase_cycles = overlapped_cycles + c_edge_cycles + b_hop_cycles + a_hop_cycles + tlb_cycles
        memory_cycles += c_edge_cycles + b_hop_cycles + a_hop_cycles

    compulsory_cycles = max(
        comp_l1_per_w / hw.l1.effective_bw_bpc(active),
        comp_l2_per_w / hw.l2.effective_bw_bpc(active),
        comp_l3_per_w / bw_l3,
        comp_l3_per_w / bw_dram,
    )
    work_cycles = max(
        compute_phase_cycles + pack_a_cycles + pack_b_cycles + reduce_narrow_cycles,
        compulsory_cycles,
    )
    sync_ns = _eval_sync_ns(hw, prob, sched, active)
    eff_ghz = hw.ghz
    if sched.engine == "amx" and hw.amx is not None and hw.amx.allcore_ghz > 0.0 and active > 1:
        eff_ghz = min(hw.ghz, hw.amx.allcore_ghz)
    total_ns = work_cycles / eff_ghz + sync_ns
    gflops = prob.flops() / total_ns

    phase_terms = [
        ("compute", compute_cycles),
        ("L1_bw" if t_bw_l1 >= max(t_bw_l2, t_bw_l3, t_bw_dram) else
         "L2_bw" if t_bw_l2 >= max(t_bw_l3, t_bw_dram) else
         "L3_bw" if t_bw_l3 >= t_bw_dram else "DRAM_bw", memory_cycles),
        ("tlb", tlb_cycles),
        ("pack_a", pack_a_cycles),
        ("pack_b", pack_b_cycles),
        ("reduce_narrow", reduce_narrow_cycles),
        ("sync", sync_ns * hw.ghz),
    ]
    bottleneck = max(phase_terms, key=lambda kv: kv[1])[0]

    return CostBreakdown(
        feasible=True,
        violations=(),
        active_workers=active,
        total_ns=total_ns,
        gflops=gflops,
        eta_peak=gflops / hw.peak_gflops(sched.compute_dtype, sched.engine),
        pct_sol=100.0 * (eff_lb.total_ns / total_ns),
        lower_bound_ns=eff_lb.total_ns,
        compute_cycles=compute_cycles,
        memory_cycles=memory_cycles,
        tlb_cycles=tlb_cycles,
        pack_a_cycles=pack_a_cycles,
        pack_b_cycles=pack_b_cycles,
        reduce_narrow_cycles=reduce_narrow_cycles,
        sync_ns=sync_ns,
        q_l1_bytes=q_l1,
        q_l2_bytes=q_l2,
        q_l3_bytes=q_l3,
        q_dram_bytes=q_dram,
        eff_l1_cap=eff_l1_cap,
        eff_l2_cap=eff_l2_cap,
        bottleneck=bottleneck,
        load_imbalance=geom["imbalance"],
    )
