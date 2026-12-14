"""Global schedule optimizer over the compositional Schedule IR.

Generates principled, hardware-derived candidate schedules across:
  - Legal engines (`simd`, `amx`) and compute dtypes
  - Exact Z3-optimal and Pareto register tiles (outer-product, mixed
    full+half vector, 1-row K-unrolled GEMV, K-vectorized rowdot, AMX tiles)
  - 3D parallel decompositions `(pm, pn, pk)` and load-balanced 2D grids
  - Critical cache-blocking sizes derived from `(L1, L2, L3)` capacities
  - Loop orders, per-operand packing, pre-widening, and software prefetching

Uses admissible branch-and-bound lower bounding to prune dominated schedules
before calling `evaluate`, verifies the optimum with Z3, and computes the gap
to the provable Speed-of-Light lower bound.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Callable, Iterable

from solver.cost_model import CostBreakdown, evaluate
from solver.hardware import DType, HardwareSpec
from solver.lower_bound import AchievableSOL, LowerBound, compute_achievable_sol, compute_lower_bound
from solver.schedule import (
    EngineKind,
    Problem,
    Schedule,
    check_feasibility,
    map_to_repo_kernel,
)
from solver.verify import VerificationReport, prove_register_tile_optimum, verify_schedule


@dataclass(frozen=True)
class CandidateResult:
    schedule: Schedule
    cost: CostBreakdown
    kernel_name: str


@dataclass(frozen=True)
class SolveResult:
    problem: Problem
    hardware: HardwareSpec
    best: CandidateResult
    top_candidates: tuple[CandidateResult, ...]
    lower_bound: LowerBound
    simd_lower_bound: LowerBound
    verification: VerificationReport | None
    evaluated_count: int
    pruned_count: int
    achievable_sol: AchievableSOL | None = None
    policy_used: str = "bare_metal"
    worst_case_regret_pct: float = 0.0
    regime_gflops: tuple[tuple[str, float], ...] = ()
    contended_best: CandidateResult | None = None
    quiet_best: CandidateResult | None = None


def _ceildiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _parallel_configs(hw: HardwareSpec, prob: Problem) -> list[tuple[int, int, int, bool]]:
    """All principled parallel partitions `(pm, pn, pk, grid_2d)` up to `hw.cores`."""
    configs: list[tuple[int, int, int, bool]] = [(1, 1, 1, False)]
    p = hw.cores
    if p <= 1:
        return configs

    worker_counts = sorted({2, p} if p > 2 else {p})
    for w in worker_counts:
        if w > p:
            continue
        configs.append((w, 1, 1, False))  # M-split
        configs.append((1, w, 1, False))  # N-split
        configs.append((1, 1, w, False))  # K-split
        configs.append((1, w, 1, True))  # 2D grid over M x N tiles
    if p >= 4:
        configs.append((2, p // 2, 1, False))
    return list(dict.fromkeys(configs))


def _simd_tiles(
    hw: HardwareSpec, prob: Problem, cdt: DType, use_z3_tiles: bool = True
) -> list[tuple[str, int, int, int, int]]:
    """Return `(vec_axis, mr, nr_full, nr_half, ku)` candidates from hardware rules."""
    lanes = hw.lanes(cdt)
    m, n, k = prob.m, prob.n, prob.k
    tiles: list[tuple[str, int, int, int, int]] = []

    if m == 1:
        tiles.append(("n", 1, 1, 0, 8))
        # One-row tiles from the register budget: each unroll depth with the
        # widest tile whose accumulators (ku * nv), B vectors (nv) and A
        # broadcast still fit, less one register when an operand is widened.
        spare = 2 if prob.storage_dtype != cdt else 1
        for ku in (1, 2, 4, 8):
            nv = (hw.vec_regs - spare) // (ku + 1)
            if nv >= 1:
                tiles.append(("n", 1, nv, 0, ku))
    if 2 <= m <= 5 and hw.vec_regs >= 16:
        max_nv = 4 if hw.vec_regs >= 32 else 2
        tiles.append(("n", m, max_nv, 0, 2 if hw.vec_regs >= 32 else 4))

    # Row-dot (K-vectorized) when N is tiny.
    if n <= 8:
        for r in (4, 8):
            if r * n + n + 1 <= hw.vec_regs:
                tiles.append(("k", r, n, 0, 1))
            if r * n * 2 + n + 1 <= hw.vec_regs:
                tiles.append(("k", r, n, 0, 2))

    # Z3 exact register-tile optimum for (m, n, k) on both packed and unpacked modes.
    if use_z3_tiles:
        for widen in (False, True) if prob.storage_dtype != cdt else (False,):
            for ku_opt in (1, 2) if hw.vec_regs >= 32 else (1, 4):
                z3_opt = prove_register_tile_optimum(
                    hw, cdt, m, n, k, widen_in_loop=widen, ku=ku_opt
                )
                if z3_opt.status == "optimal":
                    tiles.append(
                        ("n", z3_opt.mr, z3_opt.nr_full_vecs, z3_opt.nr_half_vecs, ku_opt)
                    )

    # Canonical Pareto register tiles covering wide, tall, square, and thin-N shapes.
    if hw.vec_regs >= 32:
        canonical = [
            ("n", 6, 4, 0, 2),
            ("n", 6, 4, 0, 4),
            ("n", 6, 2, 0, 4),
            ("n", 8, 3, 0, 2),
            ("n", 10, 2, 0, 1),
            ("n", 9, 3, 0, 1),
            ("n", 12, 1, 0, 1),
            ("n", 6, 1, 0, 1),
            ("n", 12, 1, 1, 1),
            ("n", 9, 2, 1, 1),
        ]
    else:
        canonical = [
            ("n", 4, 3, 0, 4),
            ("n", 6, 2, 0, 4),
            ("n", 6, 1, 0, 4),
            ("n", 4, 2, 0, 4),
        ]
    for t in canonical:
        tiles.append(t)

    # Deduplicate while preserving order.
    return list(dict.fromkeys(tiles))


def _kc_candidates(hw: HardwareSpec, k: int, nr_bytes: int) -> list[int]:
    """Critical K-panel depths derived from L1/L2 capacities."""
    cands = {k}
    for cap_frac in (hw.l1.capacity_bytes // 2, hw.l2.capacity_bytes // 4, hw.l2.capacity_bytes // 2, hw.l2.capacity_bytes):
        if nr_bytes > 0:
            depth = max(32, min(k, (cap_frac // nr_bytes // 32) * 32))
            if depth > 0:
                cands.add(depth)
    for rung in (64, 128, 256, 512, 1024, 2048, 4096):
        if rung < k:
            cands.add(rung)
    return sorted(cands)


def _tlb_kc(hw: HardwareSpec, k: int, stride_bytes: int) -> int | None:
    """K depth whose page-strided walk stays inside the L1 DTLB.

    A tile that reads B in place touches one new page per K step when a row
    of B is a page or more long. The next tile walks the same rows again, so
    a depth of at most three quarters of the DTLB entries (the rest hold A,
    C and the stack) makes those walks hit. Returns None when rows of B are
    shorter than a page or the depth would not be below K.
    """
    if stride_bytes < hw.tlb.page_bytes:
        return None
    depth = max(16, (hw.tlb.l1_entries * 3 // 4) // 16 * 16)
    return depth if depth < k else None


def _stream_kc(hw: HardwareSpec, k: int, stride_bytes: int, ku: int) -> int | None:
    """K depth the hardware prefetcher can follow along the rows of B.

    A tile that reads B in place walks `kc` rows side by side. While that is
    no more rows than the L2 prefetcher tracks streams, each row is fetched
    as an ordinary stream and no step pays a row hop. Returns the deepest
    such block that is a whole number of unrolled steps, or None when rows
    of B are shorter than a page or the depth would not be below K.
    """
    if stride_bytes < hw.tlb.page_bytes:
        return None
    step = max(1, ku)
    depth = max(step, (hw.l2.prefetch_streams // step) * step)
    return depth if depth < k else None


def _amx_kc_candidates(hw: HardwareSpec, k: int, tile_bytes: int) -> list[int]:
    cands = {min(k, 32 * _ceildiv(k, 32))}
    for rung in (512, 1024, 2048, 3072):
        if rung < k:
            cands.add(rung)
    if tile_bytes > 0:
        cap = (hw.l2.capacity_bytes // 2 // tile_bytes) * 32
        if 32 <= cap < k:
            cands.add(cap)
    return sorted(cands)


def _admissible_tile_worker_lb_ns(
    hw: HardwareSpec,
    prob: Problem,
    engine: EngineKind,
    cdt: DType,
    mr: int,
    nr_cols: int,
    pm: int,
    pn: int,
    pk: int,
    grid_2d: bool,
    base_lb: LowerBound,
) -> float:
    """Admissible lower bound on time for a given tile + parallelism assignment."""
    active = pm * pn * pk
    m, n, k = prob.m, prob.n, prob.k
    peak_core_fpc = hw.peak_flops_per_cycle_per_core(cdt, engine)
    worker_flops = prob.flops() / float(active)
    compute_lb_cy = worker_flops / peak_core_fpc
    # Scale compulsory memory LB conservatively when fewer than all cores run.
    core_ratio = float(hw.cores) / float(active)
    bw_lb_cy = max(
        base_lb.l1_cycles * core_ratio if not hw.l1.shared else base_lb.l1_cycles,
        base_lb.l2_cycles * core_ratio if not hw.l2.shared else base_lb.l2_cycles,
        base_lb.l3_cycles,
        base_lb.dram_cycles,
    )
    sync_lb = 0.0 if active <= 1 else (hw.sync.fork_warm_ns if prob.warm_pool else hw.sync.fork_cold_ns)
    return max(compute_lb_cy, bw_lb_cy) / hw.ghz + sync_lb


def generate_candidates(
    hw: HardwareSpec,
    prob: Problem,
    allow_amx: bool = True,
    use_z3_tiles: bool = True,
    warm_inputs: bool = True,
) -> Iterable[tuple[float, Schedule]]:
    """Yield `(admissible_lb_ns, schedule)` pairs across the unified schedule space."""
    m, n, k = prob.m, prob.n, prob.k
    modes = prob.legal_compute_modes(hw)
    if not allow_amx:
        modes = [mode for mode in modes if mode[0] != "amx"]

    par_configs = _parallel_configs(hw, prob)
    seen: set[Schedule] = set()

    for engine, cdt in modes:
        lb = compute_lower_bound(
            hw, prob, engine=engine, compute_dtype=cdt, warm_inputs=warm_inputs
        )
        if engine == "amx" and hw.amx is not None:
            amx_tiles = [(32, 2), (32, 1), (16, 2), (16, 1)]
            for mr, tn in amx_tiles:
                nr = tn * hw.amx.tile_n
                tm = mr // hw.amx.tile_m
                if tm * tn + tm + tn > hw.amx.tile_regs:
                    continue
                kcs = _amx_kc_candidates(hw, k, nr * 2)
                for pm, pn, pk, grid_2d in par_configs:
                    if grid_2d or pk > 1:
                        continue
                    if pm > 1 and pn > 1:
                        continue
                    tile_lb = _admissible_tile_worker_lb_ns(
                        hw, prob, engine, cdt, mr, nr, pm, pn, pk, grid_2d, lb
                    )
                    for kc in kcs:
                        max_grp = max(1, (hw.l2.capacity_bytes * 3 // 8) // max(1, kc * nr * 2))
                        grp_nc = min(n, max_grp * nr)
                        pa_opts = (
                            ("per_worker", "widen_per_worker")
                            if prob.storage_dtype == DType.F32
                            else ("none", "per_worker")
                        )
                        for pa in pa_opts:
                            for pb, lo, mc, nc in (
                                ("per_worker_group", "nc_kc_mc", min(m, 32), grp_nc),
                                ("per_worker_group", "mc_kc_nc", min(m, 32), min(n, max(nr, grp_nc))),
                                ("per_worker_panel", "nc_kc_mc", m, nr),
                            ):
                                # Row-major group reuse modeled via grid2d_rowblock when grp > nr and pm == 1.
                                if pb == "per_worker_group" and grp_nc > nr and pm == 1:
                                  for pf_a in ((False, True) if pa == "none" else (False,)):
                                    s_grp = Schedule(
                                        engine="amx",
                                        compute_dtype=cdt,
                                        vec_axis="n",
                                        mr=mr,
                                        nr_full_vecs=tn,
                                        nr_half_vecs=0,
                                        ku=1,
                                        kc=kc,
                                        mc=mr,
                                        nc=grp_nc,
                                        loop_order="grid2d_rowblock",
                                        pm=pm,
                                        pn=pn,
                                        pk=pk,
                                        grid_2d=True,
                                        pack_a=pa,
                                        pack_b="per_worker_group",
                                        sw_prefetch_b=False,
                                        stage_c_f32=kc < k,
                                        sw_prefetch_a=pf_a,
                                        launcher="serial" if pm * pn * pk == 1 else "spin_pool",
                                    )
                                    if s_grp not in seen:
                                        seen.add(s_grp)
                                        yield tile_lb, s_grp
                                s = Schedule(
                                    engine="amx",
                                    compute_dtype=cdt,
                                    vec_axis="n",
                                    mr=mr,
                                    nr_full_vecs=tn,
                                    nr_half_vecs=0,
                                    ku=1,
                                    kc=kc,
                                    mc=mc,
                                    nc=nc,
                                    loop_order=lo,  # type: ignore[arg-type]
                                    pm=pm,
                                    pn=pn,
                                    pk=pk,
                                    grid_2d=False,
                                    pack_a=pa,
                                    pack_b=pb,  # type: ignore[arg-type]
                                    sw_prefetch_b=False,
                                    stage_c_f32=kc < k,
                                    launcher="serial" if pm * pn * pk == 1 else "spin_pool",
                                )
                                if s not in seen:
                                    seen.add(s)
                                    yield tile_lb, s
            continue

        # SIMD schedules.
        lanes = hw.lanes(cdt)
        s_tiles = _simd_tiles(hw, prob, cdt, use_z3_tiles=use_z3_tiles)
        widen_needed = prob.storage_dtype != cdt

        for vec_axis, mr, nv_f, nv_h, ku in s_tiles:
            if vec_axis == "k":
                for pm, pn, pk, grid_2d in par_configs:
                    if grid_2d or pn > 1 or pk > 1:
                        continue
                    s = Schedule(
                        engine="simd",
                        compute_dtype=cdt,
                        vec_axis="k",
                        mr=mr,
                        nr_full_vecs=nv_f,
                        nr_half_vecs=0,
                        ku=ku,
                        kc=k,
                        mc=mr,
                        nc=nv_f,
                        loop_order="mc_kc_nc",
                        pm=pm,
                        pn=1,
                        pk=1,
                        grid_2d=False,
                        pack_a="none",
                        pack_b="transpose_cols" if n > 1 else "none",
                        sw_prefetch_b=False,
                        stage_c_f32=False,
                        launcher="serial" if pm == 1 else "spin_pool",
                    )
                    if s not in seen:
                        seen.add(s)
                        yield lb.total_ns, s
                continue

            nr_cols = nv_f * lanes + nv_h * (lanes // 2)
            for pm, pn, pk, grid_2d in par_configs:
                # Skip M-parallel for M=1 or column-split when useless.
                if m == 1 and (pm > 1 or grid_2d):
                    continue
                if n <= lanes and pn > 1 and not grid_2d:
                    continue

                tile_lb = _admissible_tile_worker_lb_ns(
                    hw, prob, engine, cdt, mr, nr_cols, pm, pn, pk, grid_2d, lb
                )

                # 1) N-parallel / Serial Goto packed BLIS family (nc_kc_mc).
                if not grid_2d and pm == 1 and pk == 1:
                    kcs = _kc_candidates(hw, k, nr_cols * cdt.bytes)
                    tn_opts = sorted(
                        {nr_cols, min(n, 2 * nr_cols), min(n, 4 * nr_cols), min(n, 8 * nr_cols)}
                    )
                    pa_opts = ("none", "per_worker", "shared")
                    # Prefetching the next slab's source only applies when B
                    # is stored at the compute precision (no widening pack).
                    pf_opts = (False,) if widen_needed else (False, True)
                    for kc in kcs:
                        for tn in tn_opts:
                            if tn < nr_cols:
                                continue
                            sweep_opts = (
                                ("a_panel_major", "b_panel_major")
                                if (tn > nr_cols and m > mr)
                                else ("a_panel_major",)
                            )
                            for pa, pf_b in ((pa, pf_b) for pa in pa_opts for pf_b in pf_opts):
                                for sw_ord in sweep_opts:
                                    s = Schedule(
                                        engine="simd",
                                        compute_dtype=cdt,
                                        vec_axis="n",
                                        mr=mr,
                                        nr_full_vecs=nv_f,
                                        nr_half_vecs=nv_h,
                                        ku=ku,
                                        kc=kc,
                                        mc=m,
                                        nc=tn,
                                        loop_order="nc_kc_mc",
                                        pm=1,
                                        pn=pn,
                                        pk=1,
                                        grid_2d=False,
                                        pack_a=pa,  # type: ignore[arg-type]
                                        pack_b="per_worker_panel",
                                        sw_prefetch_b=pf_b,
                                        stage_c_f32=(widen_needed and kc < k),
                                        sweep_order=sw_ord,  # type: ignore[arg-type]
                                        launcher="serial" if pn == 1 else "spin_pool",
                                    )
                                    if s not in seen:
                                        seen.add(s)
                                        yield tile_lb, s

                # 2) 2D grid pack-B-only family (grid2d_col & grid2d_rowblock).
                if grid_2d:
                    for lo in ("grid2d_col", "grid2d_rowblock"):
                        nc_grp = nr_cols if lo == "grid2d_col" else min(n, nr_cols * max(2, (hw.l2.capacity_bytes // 2) // max(1, k * nr_cols * cdt.bytes)))
                        s = Schedule(
                            engine="simd",
                            compute_dtype=cdt,
                            vec_axis="n",
                            mr=mr,
                            nr_full_vecs=nv_f,
                            nr_half_vecs=nv_h,
                            ku=ku,
                            kc=k,
                            mc=min(m, 8 * mr) if lo == "grid2d_rowblock" else m,
                            nc=max(nr_cols, nc_grp),
                            loop_order=lo,  # type: ignore[arg-type]
                            pm=pm,
                            pn=pn,
                            pk=1,
                            grid_2d=True,
                            pack_a="none",
                            pack_b="per_worker_group" if lo == "grid2d_rowblock" else "per_worker_panel",
                            sw_prefetch_b=False,
                            stage_c_f32=False,
                            launcher="serial" if pm * pn == 1 else "spin_pool",
                        )
                        if s not in seen:
                            seen.add(s)
                            yield tile_lb, s

                # 3) M-parallel / serial nopack & pack_b_all_msplit (mc_kc_nc).
                if not grid_2d and pn == 1 and pk == 1:
                    kcs_np = [k]
                    if k > 1024:
                        kcs_np.append(min(k, max(256, (hw.l2.capacity_bytes // 2) // max(1, n * cdt.bytes))))
                        kcs_np.append(1024)
                    tlb_kc = _tlb_kc(hw, k, n * prob.storage_dtype.bytes)
                    if tlb_kc is not None:
                        kcs_np.append(tlb_kc)
                    stream_kc = _stream_kc(hw, k, n * prob.storage_dtype.bytes, ku)
                    if stream_kc is not None:
                        kcs_np.append(stream_kc)
                    for kc in sorted(set(kcs_np)):
                        for pa, pb in (
                            [("none", "none"), ("none", "shared_all")]
                            + ([("widen_per_worker", "widen_per_worker"), ("widen_shared", "widen_shared")] if widen_needed else [])
                        ):
                            if pb == "shared_all" and pm == 1:
                                continue
                            s = Schedule(
                                engine="simd",
                                compute_dtype=cdt,
                                vec_axis="n",
                                mr=mr,
                                nr_full_vecs=nv_f,
                                nr_half_vecs=nv_h,
                                ku=ku,
                                kc=kc,
                                mc=mr,
                                nc=n,
                                loop_order="mc_kc_nc",
                                pm=pm,
                                pn=1,
                                pk=1,
                                grid_2d=False,
                                pack_a=pa,  # type: ignore[arg-type]
                                pack_b=pb,  # type: ignore[arg-type]
                                sw_prefetch_b=False,
                                stage_c_f32=False,
                                launcher="serial" if pm == 1 else "spin_pool",
                            )
                            if s not in seen:
                                seen.add(s)
                                yield tile_lb, s

                # 4) Column-split (pn > 1, pm == 1, pk == 1) nopack & prefetch_ncols.
                if not grid_2d and pn > 1 and pm == 1 and pk == 1:
                    n_w_est = _ceildiv(n, pn)
                    kcs_col = [k]
                    if k >= 256:
                        kcs_col.append(min(k, max(128, (hw.l2.capacity_bytes // 2) // max(1, nr_cols * cdt.bytes))))
                    tlb_kc = _tlb_kc(hw, k, n * prob.storage_dtype.bytes)
                    if tlb_kc is not None:
                        kcs_col.append(tlb_kc)
                    stream_kc = _stream_kc(hw, k, n * prob.storage_dtype.bytes, ku)
                    if stream_kc is not None:
                        kcs_col.append(stream_kc)
                    for kc in sorted(set(kcs_col)):
                        for pf in (False, True):
                            for pa in (("none", "widen_per_worker") if widen_needed else ("none",)):
                                s = Schedule(
                                    engine="simd",
                                    compute_dtype=cdt,
                                    vec_axis="n",
                                    mr=mr,
                                    nr_full_vecs=nv_f,
                                    nr_half_vecs=nv_h,
                                    ku=ku,
                                    kc=kc,
                                    mc=m,
                                    nc=min(n_w_est, nr_cols) if pf else n_w_est,
                                    loop_order="kc_mc_nc",
                                    pm=1,
                                    pn=pn,
                                    pk=1,
                                    grid_2d=False,
                                    pack_a=pa,  # type: ignore[arg-type]
                                    pack_b="none",
                                    sw_prefetch_b=pf,
                                    stage_c_f32=False,
                                    launcher="spin_pool",
                                )
                                if s not in seen:
                                    seen.add(s)
                                    yield tile_lb, s

                # 5) K-split family (pk > 1).
                if not grid_2d and pk > 1 and pm == 1 and pn == 1:
                    k_slice = _ceildiv(k, pk)
                    cw_l2 = max(nr_cols, min(n, ((hw.l2.capacity_bytes // 2) // max(1, k_slice * cdt.bytes)) // nr_cols * nr_cols))
                    nc_opts = sorted({n, cw_l2, min(n, 2 * nr_cols)})
                    tlb_kc = _tlb_kc(hw, k_slice, n * prob.storage_dtype.bytes)
                    inplace_kcs = [k_slice] + ([tlb_kc] if tlb_kc is not None else [])
                    stream_kc = _stream_kc(hw, k_slice, n * prob.storage_dtype.bytes, ku)
                    if stream_kc is not None and stream_kc not in inplace_kcs:
                        inplace_kcs.append(stream_kc)
                    if stream_kc is not None:
                        # Shallower blocks leave prefetcher streams for the
                        # other operands. The cost model ranks the depths.
                        depth = 4
                        while depth < stream_kc:
                            if depth % max(1, ku) == 0 and depth not in inplace_kcs:
                                inplace_kcs.append(depth)
                            depth *= 2
                    for nc_val in nc_opts:
                        for pb, pa, lo, kc_val, pf_b in (
                            *[("none", "none", "kc_mc_nc", kc_ip, False) for kc_ip in inplace_kcs],
                            # The same walk with each B row requested ahead of
                            # the loads, for the full-width chunk whose rows
                            # are long streams.
                            *[
                                ("none", "none", "kc_mc_nc", kc_ip, True)
                                for kc_ip in inplace_kcs
                                if nc_val == n and not widen_needed
                            ],
                            ("per_worker_panel", "per_worker", "nc_kc_mc", min(k_slice, 512), False),
                            *(
                                [("none", "widen_per_worker", "kc_mc_nc", kc_ip, False) for kc_ip in inplace_kcs]
                                if widen_needed
                                else []
                            ),
                        ):
                            s = Schedule(
                                engine="simd",
                                compute_dtype=cdt,
                                vec_axis="n",
                                mr=mr,
                                nr_full_vecs=nv_f,
                                nr_half_vecs=nv_h,
                                ku=ku,
                                kc=kc_val,
                                mc=m,
                                nc=nc_val,
                                loop_order=lo,  # type: ignore[arg-type]
                                pm=1,
                                pn=1,
                                pk=pk,
                                grid_2d=False,
                                pack_a=pa,  # type: ignore[arg-type]
                                pack_b=pb,  # type: ignore[arg-type]
                                sw_prefetch_b=pf_b,
                                stage_c_f32=widen_needed,
                                launcher="spin_pool",
                            )
                            if s not in seen:
                                seen.add(s)
                                yield tile_lb, s


def _structural_family_key(s: Schedule) -> tuple:
    return (
        s.engine,
        s.loop_order,
        s.sweep_order,
        s.pm,
        s.pn,
        s.pk,
        s.grid_2d,
        s.pack_a,
        s.pack_b,
        s.mr,
        s.nr_full_vecs,
        s.nr_half_vecs,
        s.sw_prefetch_b,
    )


def resolve_policy(hw: HardwareSpec, policy: str = "auto") -> str:
    """Resolve optimization policy (`auto`, `bare_metal`, or `robust`)."""
    if policy == "auto":
        return "robust" if hw.is_noisy_host else "bare_metal"
    if policy in ("bare_metal", "robust"):
        return policy
    raise ValueError(f"unsupported optimization policy: {policy!r}")


def vm_regimes(hw: HardwareSpec) -> tuple[tuple[str, HardwareSpec], ...]:
    """Generate contended, nominal, and quiet shared-resource operating regimes.

    Private core geometry (ISA, registers, L1/L2 capacities, private bandwidths, TLB)
    stays constant across regimes while shared L3 capacity, shared bandwidths, clock
    drift, and launch overheads vary cleanly.
    """
    min_contended_l3 = hw.l2.capacity_bytes * hw.cores * 2
    contended_l3_cap = max(min_contended_l3, int(hw.l3.capacity_bytes * 0.35))
    contended_l3_cap = min(hw.l3.capacity_bytes, contended_l3_cap)

    spread_half = max(0.05, hw.host.ghz_spread_pct / 200.0)
    ghz_low = hw.ghz * max(0.85, 1.0 - spread_half)
    ghz_high = hw.ghz * min(1.15, 1.0 + spread_half)

    contended_hw = replace(
        hw,
        ghz=ghz_low,
        l3=replace(
            hw.l3,
            capacity_bytes=contended_l3_cap,
            bw_per_core_bpc=hw.l3.bw_per_core_bpc * 0.75,
            bw_agg_bpc=hw.l3.bw_agg_bpc * 0.75,
        ),
        dram=replace(
            hw.dram,
            bw_per_core_bpc=hw.dram.bw_per_core_bpc * 0.75,
            bw_agg_bpc=hw.dram.bw_agg_bpc * 0.75,
        ),
        sync=replace(
            hw.sync,
            fork_warm_ns=hw.sync.fork_warm_ns * 1.5,
            phase_barrier_ns=hw.sync.phase_barrier_ns * 1.5,
            parallelize_ns=hw.sync.parallelize_ns * 1.5,
        ),
    )

    quiet_l3_cap = (
        hw.host.cpuid_l3_bytes
        if hw.host.cpuid_l3_bytes > hw.l3.capacity_bytes
        else int(hw.l3.capacity_bytes * 1.25)
    )
    quiet_hw = replace(
        hw,
        ghz=ghz_high,
        l3=replace(
            hw.l3,
            capacity_bytes=max(hw.l3.capacity_bytes, quiet_l3_cap),
            bw_per_core_bpc=hw.l3.bw_per_core_bpc * 1.15,
            bw_agg_bpc=hw.l3.bw_agg_bpc * 1.15,
        ),
        dram=replace(
            hw.dram,
            bw_per_core_bpc=hw.dram.bw_per_core_bpc * 1.15,
            bw_agg_bpc=hw.dram.bw_agg_bpc * 1.15,
        ),
    )
    return (
        ("contended", contended_hw),
        ("nominal", hw),
        ("quiet", quiet_hw),
    )


def _minimax_robust_ranking(
    hw: HardwareSpec,
    prob: Problem,
    evaluated_cands: list[CandidateResult],
    warm_inputs: bool = True,
    pool_limit: int = 48,
) -> tuple[
    list[CandidateResult],
    float,
    tuple[tuple[str, float], ...],
    CandidateResult,
    CandidateResult,
]:
    """Rank candidates by worst-case regret across shared-VM operating regimes."""
    sorted_nom = sorted(evaluated_cands, key=lambda c: c.cost.total_ns)
    best_nom_ns = sorted_nom[0].cost.total_ns
    pool: list[CandidateResult] = []
    seen_scheds: set[Schedule] = set()
    seen_families: set[tuple] = set()

    for c in sorted_nom[:24]:
        if c.schedule not in seen_scheds:
            pool.append(c)
            seen_scheds.add(c.schedule)
            seen_families.add(_structural_family_key(c.schedule))

    for c in sorted_nom:
        if len(pool) >= pool_limit:
            break
        if c.cost.total_ns > best_nom_ns * 1.25:
            break
        fk = _structural_family_key(c.schedule)
        if fk not in seen_families and c.schedule not in seen_scheds:
            pool.append(c)
            seen_scheds.add(c.schedule)
            seen_families.add(fk)

    for c in sorted_nom:
        if len(pool) >= pool_limit:
            break
        if c.schedule not in seen_scheds:
            pool.append(c)
            seen_scheds.add(c.schedule)

    regimes = vm_regimes(hw)
    per_cand_regimes: list[dict[str, float]] = []
    min_regime_ns: dict[str, float] = {name: float("inf") for name, _ in regimes}

    for cand in pool:
        reg_times: dict[str, float] = {}
        for r_name, reg_hw in regimes:
            ev = cand.cost if r_name == "nominal" else evaluate(
                reg_hw, prob, cand.schedule, warm_inputs=warm_inputs
            )
            t_ns = ev.total_ns if ev.feasible else float("inf")
            reg_times[r_name] = t_ns
            if t_ns < min_regime_ns[r_name]:
                min_regime_ns[r_name] = t_ns
        per_cand_regimes.append(reg_times)

    scored: list[tuple[float, float, int, CandidateResult]] = []
    contended_idx = 0
    contended_min = float("inf")
    quiet_idx = 0
    quiet_min = float("inf")

    for idx, (cand, reg_times) in enumerate(zip(pool, per_cand_regimes)):
        if reg_times["contended"] < contended_min:
            contended_min = reg_times["contended"]
            contended_idx = idx
        if reg_times["quiet"] < quiet_min:
            quiet_min = reg_times["quiet"]
            quiet_idx = idx
        worst_reg = 0.0
        for r_name, t_ns in reg_times.items():
            best_r = min_regime_ns[r_name]
            if math.isinf(t_ns):
                worst_reg = 10.0
            elif best_r > 0.0 and not math.isinf(best_r):
                worst_reg = max(worst_reg, (t_ns - best_r) / best_r)
        scored.append((round(worst_reg, 6), cand.cost.total_ns, idx, cand))

    scored.sort(key=lambda item: (item[0], item[1]))
    winner_regret, _, win_idx, winner_cand = scored[0]
    flops = prob.flops()
    win_regimes = tuple(
        (r_name, flops / per_cand_regimes[win_idx][r_name])
        for r_name, _ in regimes
        if 0.0 < per_cand_regimes[win_idx][r_name] < float("inf")
    )
    ranked_pool = [item[3] for item in scored]
    return (
        ranked_pool,
        100.0 * winner_regret,
        win_regimes,
        pool[contended_idx],
        pool[quiet_idx],
    )


def select_diverse_shortlist(
    hw: HardwareSpec,
    prob: Problem,
    k: int = 8,
    slack: float = 0.15,
    allow_amx: bool = True,
    warm_inputs: bool = True,
    filter_fn: Callable[[HardwareSpec, Problem, Schedule], bool] | None = None,
    policy: str = "auto",
) -> list[CandidateResult]:
    """Select up to `k` fast, structurally diverse schedules near the optimum."""
    eff_policy = resolve_policy(hw, policy)
    raw = list(
        generate_candidates(
            hw, prob, allow_amx=allow_amx, use_z3_tiles=True, warm_inputs=warm_inputs
        )
    )
    raw.sort(key=lambda item: item[0])

    evaluated_cands: list[CandidateResult] = []
    best_ns = float("inf")
    lb_mult = 1.25 if eff_policy == "robust" else 1.0

    for cand_lb, sched in raw:
        if cand_lb > best_ns * (1.0 + slack) * lb_mult and len(evaluated_cands) >= k:
            continue
        if check_feasibility(hw, prob, sched):
            continue
        if filter_fn is not None and not filter_fn(hw, prob, sched):
            continue
        cost = evaluate(hw, prob, sched, warm_inputs=warm_inputs)
        if not cost.feasible:
            continue
        cand = CandidateResult(
            schedule=sched,
            cost=cost,
            kernel_name=map_to_repo_kernel(hw, prob, sched),
        )
        evaluated_cands.append(cand)
        if cost.total_ns < best_ns:
            best_ns = cost.total_ns

    assert evaluated_cands, f"no feasible schedule found for {prob} on {hw.name}"
    evaluated_cands.sort(key=lambda c: c.cost.total_ns)

    if eff_policy == "robust":
        ranked_pool, _, _, contended_best, quiet_best = _minimax_robust_ranking(
            hw, prob, evaluated_cands, warm_inputs=warm_inputs
        )
        chosen: list[CandidateResult] = [ranked_pool[0]]
        seen_scheds = {ranked_pool[0].schedule}
        first_sk = _structural_family_key(ranked_pool[0].schedule)
        seen_struct = {first_sk}
        seen_blocking = {(first_sk, ranked_pool[0].schedule.kc, ranked_pool[0].schedule.nc)}

        for anchor in (evaluated_cands[0], contended_best, quiet_best):
            if len(chosen) >= k:
                break
            if anchor.schedule not in seen_scheds and anchor.cost.total_ns <= evaluated_cands[0].cost.total_ns * (1.0 + max(slack, 0.20)):
                chosen.append(anchor)
                seen_scheds.add(anchor.schedule)
                sk = _structural_family_key(anchor.schedule)
                seen_struct.add(sk)
                seen_blocking.add((sk, anchor.schedule.kc, anchor.schedule.nc))
        candidate_stream = ranked_pool[1:] + evaluated_cands
    else:
        chosen = [evaluated_cands[0]]
        seen_scheds = {evaluated_cands[0].schedule}
        first_sk = _structural_family_key(evaluated_cands[0].schedule)
        seen_struct = {first_sk}
        seen_blocking = {(first_sk, evaluated_cands[0].schedule.kc, evaluated_cands[0].schedule.nc)}
        candidate_stream = evaluated_cands[1:]

    cutoff = evaluated_cands[0].cost.total_ns * (1.0 + slack)

    for cand in candidate_stream:
        if len(chosen) >= k or cand.cost.total_ns > cutoff:
            continue
        sk = _structural_family_key(cand.schedule)
        if sk not in seen_struct and cand.schedule not in seen_scheds:
            chosen.append(cand)
            seen_scheds.add(cand.schedule)
            seen_struct.add(sk)
            seen_blocking.add((sk, cand.schedule.kc, cand.schedule.nc))

    for cand in candidate_stream:
        if len(chosen) >= k or cand.cost.total_ns > cutoff:
            continue
        sk = _structural_family_key(cand.schedule)
        bk = (sk, cand.schedule.kc, cand.schedule.nc)
        if bk not in seen_blocking and cand.schedule not in seen_scheds:
            chosen.append(cand)
            seen_scheds.add(cand.schedule)
            seen_blocking.add(bk)

    if len(chosen) < k:
        for cand in candidate_stream:
            if len(chosen) >= k:
                break
            sk = _structural_family_key(cand.schedule)
            bk = (sk, cand.schedule.kc, cand.schedule.nc)
            if bk not in seen_blocking and cand.schedule not in seen_scheds:
                chosen.append(cand)
                seen_scheds.add(cand.schedule)
                seen_blocking.add(bk)

    return chosen


def solve(
    hw: HardwareSpec,
    prob: Problem,
    top_k: int = 5,
    allow_amx: bool = True,
    verify_with_z3: bool = True,
    warm_inputs: bool = True,
    repo_only: bool = False,
    filter_fn: Callable[[HardwareSpec, Problem, Schedule], bool] | None = None,
    policy: str = "auto",
) -> SolveResult:
    """Find the optimal Schedule for `(hw, prob)` using bare-metal or robust minimax policy."""
    eff_policy = resolve_policy(hw, policy)
    modes = prob.legal_compute_modes(hw)
    if not allow_amx:
        modes = [m for m in modes if m[0] != "amx"]

    simd_modes = [m for m in modes if m[0] == "simd"]
    simd_lb = compute_lower_bound(
        hw, prob, engine="simd", compute_dtype=simd_modes[0][1] if simd_modes else None, warm_inputs=warm_inputs
    )

    best_lbs = [
        compute_lower_bound(hw, prob, engine=e, compute_dtype=d, warm_inputs=warm_inputs)
        for e, d in modes
    ]
    overall_lb = min(best_lbs, key=lambda lb: lb.total_ns)

    # Sort candidates by admissible lower bound first so branch-and-bound prunes aggressively.
    raw = list(
        generate_candidates(
            hw,
            prob,
            allow_amx=allow_amx,
            use_z3_tiles=verify_with_z3,
            warm_inputs=warm_inputs,
        )
    )
    raw.sort(key=lambda item: item[0])

    best_ns = float("inf")
    best_cand: CandidateResult | None = None
    distinct_best: dict[str, CandidateResult] = {}
    all_evals: list[CandidateResult] = []
    evaluated = 0
    pruned = 0
    prune_mult = 1.25 if eff_policy == "robust" else 1.0

    for cand_lb, sched in raw:
        if cand_lb > best_ns * prune_mult and len(distinct_best) >= top_k:
            pruned += 1
            continue
        if check_feasibility(hw, prob, sched):
            continue
        if filter_fn is not None and not filter_fn(hw, prob, sched):
            continue
        kname = map_to_repo_kernel(hw, prob, sched)
        if repo_only and kname.startswith("NEW_KERNEL_CANDIDATE"):
            continue
        cost = evaluate(hw, prob, sched, warm_inputs=warm_inputs)
        evaluated += 1
        if not cost.feasible:
            continue
        cand = CandidateResult(schedule=sched, cost=cost, kernel_name=kname)
        if eff_policy == "robust":
            all_evals.append(cand)
        if cost.total_ns < best_ns:
            best_ns = cost.total_ns
            best_cand = cand
        prev = distinct_best.get(kname)
        if prev is None or cost.total_ns < prev.cost.total_ns:
            distinct_best[kname] = cand

    assert best_cand is not None, f"no feasible schedule found for {prob} on {hw.name}"

    worst_regret_pct = 0.0
    regime_gf: tuple[tuple[str, float], ...] = ()
    contended_best: CandidateResult | None = best_cand
    quiet_best: CandidateResult | None = best_cand

    if eff_policy == "robust":
        ranked_pool, worst_regret_pct, regime_gf, contended_best, quiet_best = (
            _minimax_robust_ranking(hw, prob, all_evals, warm_inputs=warm_inputs)
        )
        best_cand = ranked_pool[0]
        for c in ranked_pool[:top_k]:
            prev = distinct_best.get(c.kernel_name)
            if prev is None or c.schedule == best_cand.schedule:
                distinct_best[c.kernel_name] = c

    top = tuple(
        sorted(distinct_best.values(), key=lambda c: c.cost.total_ns)[:top_k]
    )
    verification = (
        verify_schedule(hw, prob, best_cand.schedule, cost=best_cand.cost, warm_inputs=warm_inputs)
        if verify_with_z3
        else None
    )
    achievable = compute_achievable_sol(
        hw,
        prob,
        engine=best_cand.schedule.engine,
        compute_dtype=best_cand.schedule.compute_dtype,
        warm_inputs=warm_inputs,
    )

    return SolveResult(
        problem=prob,
        hardware=hw,
        best=best_cand,
        top_candidates=top,
        lower_bound=overall_lb,
        simd_lower_bound=simd_lb,
        verification=verification,
        evaluated_count=evaluated,
        pruned_count=pruned,
        achievable_sol=achievable,
        policy_used=eff_policy,
        worst_case_regret_pct=worst_regret_pct,
        regime_gflops=regime_gf,
        contended_best=contended_best,
        quiet_best=quiet_best,
    )
