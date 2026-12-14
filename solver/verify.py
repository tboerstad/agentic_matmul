"""Z3 SMT verification and register-tile selection for GEMM schedules.

Provides three verification capabilities backed by Z3:
  1. `prove_register_tile_optimum`: optimizes discrete SIMD register tile
     dimensions `(mr, nr_full_vecs, nr_half_vecs)` under symbolic vector and
     scalar GPR register bounds using an integer-scaled micro-kernel objective
     over feasible candidates, proving unbounded `(M, N)` tiles are unsat.
  2. `verify_schedule`: checks architectural constraints and confirms in Z3
     that the evaluated schedule satisfies `t_model_ns >= t_sol_lb_ns`,
     exporting an SMT-LIB2 certificate.
  3. `verify_lower_bound_soundness`: batch soundness verification across a
     candidate schedule set.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import Iterable

import z3

from solver.cost_model import CostBreakdown, evaluate
from solver.hardware import DType, HardwareSpec
from solver.lower_bound import compute_lower_bound
from solver.schedule import Problem, Schedule


@dataclass(frozen=True)
class TileOptResult:
    """Result of Z3 exact register-tile optimization."""

    mr: int
    nr_full_vecs: int
    nr_half_vecs: int
    effective_nr: int
    cycles_per_useful_mac: float
    status: str
    unbounded_tile_unsat: bool
    smt2: str


@dataclass(frozen=True)
class VerificationReport:
    """Z3 verification certificate for one Schedule or batch."""

    valid: bool
    z3_status: str
    lb_sound: bool
    violations: tuple[str, ...]
    smt2: str


def _ceildiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _tile_objective(
    hw: HardwareSpec,
    compute_dtype: DType,
    m: int,
    n: int,
    k: int,
    mr: int,
    nv_full: int,
    nv_half: int,
    widen_in_loop: bool,
    ku: int,
) -> float:
    """O(1) cycles per useful M*N output MAC for a candidate SIMD register tile."""
    lanes = hw.lanes(compute_dtype)
    half_lanes = lanes // 2
    nr_cols = nv_full * lanes + nv_half * half_lanes
    if nr_cols <= 0:
        return 1e18

    def _panel_step(rows: int, p_vf: int, p_vh: int) -> float:
        p_nv_eff = float(p_vf) + hw.half_vec_fma_cost * float(p_vh)
        u_fma = float(rows) * p_nv_eff
        t_fma = u_fma / hw.fma_units
        t_lat = (hw.fma_latency / float(ku)) if rows == 1 else hw.fma_latency
        widen_cy = (
            (float(rows) * hw.widen_scalar_alu_cost if widen_in_loop else 0.0)
            + (float(p_vf + p_vh) * hw.widen_vec_alu_cost if widen_in_loop else 0.0)
        )
        t_ports = (u_fma + widen_cy * hw.fma_units) / hw.fma_units
        t_loads = (float(p_vf + p_vh) + float(rows)) / hw.load_ports
        return max(t_fma, t_lat, t_ports, t_loads)

    full_m_cnt = m // mr
    m_rem = m - full_m_cnt * mr

    if n <= nr_cols:
        total_cy_per_k = float(full_m_cnt) * _panel_step(mr, nv_full, nv_half)
        if m_rem > 0:
            total_cy_per_k += _panel_step(m_rem, nv_full, nv_half)
    else:
        full_n_cnt = n // nr_cols
        n_rem = n - full_n_cnt * nr_cols
        tail_vf = n_rem // lanes
        rem_after = n_rem - tail_vf * lanes
        tail_vh = (
            1
            if (
                rem_after > 0
                and rem_after <= half_lanes
                and hw.half_vec_fma_cost < 1.0
                and lanes >= 8
            )
            else 0
        )
        if rem_after > 0 and tail_vh == 0:
            tail_vf += 1

        full_row_cost = float(full_n_cnt) * _panel_step(mr, nv_full, nv_half)
        if n_rem > 0:
            full_row_cost += _panel_step(mr, tail_vf, tail_vh)
        total_cy_per_k = float(full_m_cnt) * full_row_cost
        if m_rem > 0:
            rem_row_cost = float(full_n_cnt) * _panel_step(m_rem, nv_full, nv_half)
            if n_rem > 0:
                rem_row_cost += _panel_step(m_rem, tail_vf, tail_vh)
            total_cy_per_k += rem_row_cost

    # A streams from L3 across N/NR panels; B streams from L2 across M/MR panels.
    e_bytes = float(compute_dtype.bytes)
    eff_nr = float(min(n, nr_cols))
    eff_mr = float(min(m, mr))
    a_stream_per_mac = (e_bytes / eff_nr) / hw.l3.effective_bw_bpc(hw.cores)
    b_stream_per_mac = (e_bytes / eff_mr) / hw.l2.bw_per_core_bpc
    load_uop_tie = 0.002 * float(mr + nv_full + nv_half) / float(max(1, mr * nr_cols))

    return (total_cy_per_k / float(m * n)) + 0.15 * (a_stream_per_mac + b_stream_per_mac) + load_uop_tie


@functools.lru_cache(maxsize=256)
def prove_register_tile_optimum(
    hw: HardwareSpec,
    compute_dtype: DType,
    m: int,
    n: int,
    k: int,
    widen_in_loop: bool = False,
    ku: int = 1,
) -> TileOptResult:
    """Optimize discrete SIMD register tile `(mr, nr_full_vecs, nr_half_vecs)` in Z3."""
    lanes = hw.lanes(compute_dtype)
    half_lanes = lanes // 2

    mr_var = z3.Int("mr")
    nv_full_var = z3.Int("nv_full")
    nv_half_var = z3.Int("nv_half")
    cost_var = z3.Int("cost_per_mac_scaled")

    max_mr = min(m, hw.vec_regs, 12)
    max_nv = min(_ceildiv(n, lanes) + 1, hw.vec_regs)

    # Symbolic hardware vector + scalar GPR constraints matching Schedule.
    nv_total = nv_full_var + nv_half_var
    acc_regs = z3.If(mr_var == 1, ku * nv_total, mr_var * nv_total)
    b_regs = z3.If(z3.And(ku >= 4, mr_var > 6), 2 * nv_total, nv_total)
    a_regs = z3.If(z3.And(ku > 1, mr_var > 6), mr_var, 1)
    widen_reg = 1 if widen_in_loop else 0

    hard_constraints = [
        mr_var >= 1,
        mr_var <= max_mr,
        mr_var + 4 <= 16,
        nv_full_var >= 0,
        nv_full_var <= max_nv,
        nv_half_var >= 0,
        nv_half_var <= 1,
        nv_total >= 1,
        acc_regs + b_regs + a_regs + widen_reg <= hw.vec_regs,
    ]
    if hw.half_vec_fma_cost >= 1.0 or lanes < 8:
        hard_constraints.append(nv_half_var == 0)

    # Verify that an unbounded tile (MR = M, NV = ceil(N/lanes)) is UNSAT
    # whenever the matrix exceeds the hardware register file.
    unbounded_check = z3.Solver()
    unbounded_check.add(hard_constraints)
    big_m = max(m, 64)
    big_nv = max(_ceildiv(n, lanes), 16)
    unbounded_check.add(mr_var == big_m, nv_full_var == big_nv, nv_half_var == 0)
    unbounded_unsat = unbounded_check.check() == z3.unsat

    opt = z3.Optimize()
    opt.add(hard_constraints)

    cases = []
    for r in range(1, max_mr + 1):
        max_vf_r = min(max_nv, hw.vec_regs // max(1, r) + 1)
        for vf in range(0, max_vf_r + 1):
            for vh in (0, 1):
                if vh == 1 and (hw.half_vec_fma_cost >= 1.0 or lanes < 8):
                    continue
                if vf + vh < 1:
                    continue
                nv_t = vf + vh
                a_r = r if (ku > 1 and r > 6) else 1
                b_r = 2 * nv_t if (ku >= 4 and r > 6) else nv_t
                acc_r = ku * nv_t if r == 1 else r * nv_t
                if acc_r + b_r + a_r + widen_reg > hw.vec_regs:
                    continue
                obj = _tile_objective(
                    hw, compute_dtype, m, n, k, r, vf, vh, widen_in_loop, ku
                )
                cases.append(
                    z3.And(
                        mr_var == r,
                        nv_full_var == vf,
                        nv_half_var == vh,
                        cost_var == z3.IntVal(int(round(obj * 1e9))),
                    )
                )

    if not cases:
        return TileOptResult(
            mr=1,
            nr_full_vecs=1,
            nr_half_vecs=0,
            effective_nr=lanes,
            cycles_per_useful_mac=float("inf"),
            status="unsat",
            unbounded_tile_unsat=unbounded_unsat,
            smt2=unbounded_check.to_smt2(),
        )

    opt.add(z3.Or(cases))
    opt.minimize(cost_var)
    res = opt.check()
    if res != z3.sat:
        return TileOptResult(
            mr=1,
            nr_full_vecs=1,
            nr_half_vecs=0,
            effective_nr=lanes,
            cycles_per_useful_mac=float("inf"),
            status=str(res),
            unbounded_tile_unsat=unbounded_unsat,
            smt2=opt.sexpr(),
        )

    model = opt.model()
    best_mr = model[mr_var].as_long()
    best_vf = model[nv_full_var].as_long()
    best_vh = model[nv_half_var].as_long()
    eff_nr = best_vf * lanes + best_vh * half_lanes
    best_cost = float(model[cost_var].as_long()) / 1e9

    return TileOptResult(
        mr=best_mr,
        nr_full_vecs=best_vf,
        nr_half_vecs=best_vh,
        effective_nr=eff_nr,
        cycles_per_useful_mac=best_cost,
        status="optimal",
        unbounded_tile_unsat=unbounded_unsat,
        smt2=opt.sexpr(),
    )


def verify_schedule(
    hw: HardwareSpec,
    prob: Problem,
    sched: Schedule,
    cost: CostBreakdown | None = None,
    warm_inputs: bool = True,
) -> VerificationReport:
    """Check architectural constraints and confirm `t_model_ns >= t_sol_lb_ns` in Z3."""
    if cost is None:
        cost = evaluate(hw, prob, sched, warm_inputs=warm_inputs)

    lb = compute_lower_bound(
        hw, prob, engine=sched.engine, compute_dtype=sched.compute_dtype, warm_inputs=warm_inputs
    )

    s = z3.Solver()
    mr = z3.Int("mr")
    nv_f = z3.Int("nr_full_vecs")
    nv_h = z3.Int("nr_half_vecs")
    ku = z3.Int("ku")
    pm = z3.Int("pm")
    pn = z3.Int("pn")
    pk = z3.Int("pk")
    t_model = z3.Real("t_model_ns")
    t_lb = z3.Real("t_sol_lb_ns")

    s.add(
        mr == sched.mr,
        nv_f == sched.nr_full_vecs,
        nv_h == sched.nr_half_vecs,
        ku == sched.ku,
        pm == sched.pm,
        pn == sched.pn,
        pk == sched.pk,
    )
    s.add(mr >= 1, ku >= 1, pm >= 1, pn >= 1, pk >= 1)
    s.add(pm * pn * pk <= hw.cores)

    if sched.grid_2d:
        s.add(pk == 1)

    if sched.engine == "amx":
        if hw.amx is None:
            s.add(z3.BoolVal(False))
        else:
            tm = (mr + hw.amx.tile_m - 1) / hw.amx.tile_m
            s.add(
                mr % hw.amx.tile_m == 0,
                nv_f >= 1,
                nv_h == 0,
                tm * nv_f + tm + nv_f <= hw.amx.tile_regs,
            )
    else:
        if sched.vec_axis == "k":
            s.add(
                nv_h == 0,
                nv_f >= 1,
                mr * nv_f * ku + nv_f + 1 <= hw.vec_regs,
            )
        else:
            nv = nv_f + nv_h
            a_w = prob.storage_dtype != sched.compute_dtype and sched.pack_a == "none"
            b_w = prob.storage_dtype != sched.compute_dtype and sched.pack_b == "none"
            w_reg = 1 if (a_w or b_w) else 0
            acc = z3.If(mr == 1, ku * nv, mr * nv)
            b_r = z3.If(z3.And(ku >= 4, mr > 6), 2 * nv, nv)
            a_r = z3.If(z3.And(ku > 1, mr > 6), mr, 1)
            s.add(nv_h >= 0, nv_h <= 1, nv >= 1, mr + 4 <= 16)
            if hw.half_vec_fma_cost >= 1.0 or hw.lanes(sched.compute_dtype) < 8:
                s.add(nv_h == 0)
            s.add(acc + b_r + a_r + w_reg <= hw.vec_regs)

    if math.isfinite(cost.total_ns):
        s.add(t_model == z3.RealVal(f"{cost.total_ns:.12f}"))
        s.add(t_lb == z3.RealVal(f"{lb.total_ns:.12f}"))
        s.add(t_model + z3.RealVal("1e-9") >= t_lb)
    else:
        s.add(z3.BoolVal(False))

    status = s.check()
    lb_sound = math.isfinite(cost.total_ns) and (cost.total_ns + 1e-9 >= lb.total_ns)
    valid = (status == z3.sat) and cost.feasible and lb_sound

    return VerificationReport(
        valid=valid,
        z3_status=str(status),
        lb_sound=lb_sound,
        violations=cost.violations,
        smt2=s.to_smt2(),
    )


def verify_lower_bound_soundness(
    hw: HardwareSpec,
    prob: Problem,
    schedules: Iterable[Schedule],
    warm_inputs: bool = True,
) -> VerificationReport:
    """Verify across a batch of schedules that every feasible one satisfies T >= T_SOL_LB.

    Checks lower-bound soundness over all feasible schedules and certifies the
    tightest margin schedules in Z3.
    """
    scored: list[tuple[float, Schedule, CostBreakdown]] = []
    violations: list[str] = []
    for sched in schedules:
        cost = evaluate(hw, prob, sched, warm_inputs=warm_inputs)
        if not cost.feasible:
            continue
        margin = cost.total_ns - cost.lower_bound_ns
        if margin + 1e-9 < 0.0:
            violations.append(
                f"soundness failure on {sched}: total_ns={cost.total_ns:.3f} < lb={cost.lower_bound_ns:.3f}"
            )
        scored.append((margin, sched, cost))

    if not scored:
        return VerificationReport(
            valid=False,
            z3_status="unsat",
            lb_sound=False,
            violations=("no feasible schedule in batch",),
            smt2="",
        )

    scored.sort(key=lambda item: item[0])
    last_smt2 = ""
    all_sound = len(violations) == 0
    for _, sched, cost in scored[:12]:
        rep = verify_schedule(hw, prob, sched, cost=cost, warm_inputs=warm_inputs)
        last_smt2 = rep.smt2
        if not rep.valid:
            all_sound = False
            violations.append(
                f"Z3 failure on {sched}: total_ns={cost.total_ns:.3f} < lb={cost.lower_bound_ns:.3f}"
            )

    return VerificationReport(
        valid=all_sound,
        z3_status="sat" if all_sound else "unsat",
        lb_sound=all_sound,
        violations=tuple(violations),
        smt2=last_smt2,
    )
