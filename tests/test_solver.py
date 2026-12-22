"""Tests for the solver-ready hardware model, Z3 verifier, optimizer, and C probe."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from solver.benchmark_crossovers import run_crossovers
from solver.calibrate import calibrate_machine
from solver.hardware import (
    DType,
    HardwareSpec,
    get_preset,
    granite_rapids_4c,
    granite_rapids_4c_no_amx_fp16,
    haswell_2c,
    skylake_4c,
)
from solver.optimize import generate_candidates, solve
from solver.schedule import Problem, Schedule, check_feasibility
from solver.verify import (
    prove_register_tile_optimum,
    verify_lower_bound_soundness,
    verify_schedule,
)


def test_feasibility_simd_and_gpr_limits() -> None:
    """SIMD tile shapes respect vector register budgets and GPR limits."""
    gnr = granite_rapids_4c()
    hsw = haswell_2c()
    prob_large = Problem(2048, 2048, 2048, DType.F64)

    # AVX-512 allows 6x4 with ku=2 (24 + 4 + 1 = 29 <= 32 registers).
    ok_6x4 = Schedule(
        compute_dtype=DType.F64,
        mr=6,
        nr_full_vecs=4,
        ku=2,
        kc=512,
        mc=6,
        nc=64,
        pm=1,
        pn=4,
        pack_a="per_worker",
        pack_b="per_worker_panel",
    )
    assert check_feasibility(gnr, prob_large, ok_6x4) == []

    # AVX-512 rejects tiles exceeding 32 ZMM registers or GPR limits.
    bad_7x4 = Schedule(
        compute_dtype=DType.F64,
        mr=7,
        nr_full_vecs=4,
        ku=1,
        kc=512,
        mc=7,
        nc=64,
        pm=1,
        pn=4,
    )
    assert check_feasibility(gnr, prob_large, bad_7x4)

    bad_6x5 = Schedule(
        compute_dtype=DType.F64,
        mr=6,
        nr_full_vecs=5,
        ku=1,
        kc=512,
        mc=6,
        nc=80,
        pm=1,
        pn=4,
    )
    assert check_feasibility(gnr, prob_large, bad_6x5)

    bad_10x2_ku4 = Schedule(
        compute_dtype=DType.F64,
        mr=10,
        nr_full_vecs=2,
        ku=4,
        kc=512,
        mc=10,
        nc=64,
        pm=1,
        pn=4,
    )
    assert check_feasibility(gnr, prob_large, bad_10x2_ku4)

    # 13 A row pointers plus 4 base/stride registers exceed the 16 x86-64 GPR budget.
    bad_gpr = Schedule(
        compute_dtype=DType.F64,
        mr=13,
        nr_full_vecs=1,
        ku=1,
        kc=512,
        mc=13,
        nc=8,
        pm=1,
        pn=4,
    )
    assert any("GPR" in v for v in check_feasibility(gnr, prob_large, bad_gpr))

    # AVX2 permits 4x3 and 6x2 with ku=4 on 2 cores, and rejects 6x4 and 4x4.
    for mr, nr_full in ((4, 3), (6, 2)):
        sched = Schedule(
            compute_dtype=DType.F64,
            mr=mr,
            nr_full_vecs=nr_full,
            ku=4,
            kc=512,
            mc=mr,
            nc=32,
            pm=1,
            pn=2,
            pack_a="per_worker",
            pack_b="per_worker_panel",
        )
        assert check_feasibility(hsw, prob_large, sched) == []

    for mr, nr_full in ((6, 4), (4, 4)):
        sched = Schedule(
            compute_dtype=DType.F64,
            mr=mr,
            nr_full_vecs=nr_full,
            ku=1,
            kc=512,
            mc=mr,
            nc=32,
            pm=1,
            pn=2,
        )
        assert check_feasibility(hsw, prob_large, sched)


def test_feasibility_amx_precision_and_parallelism() -> None:
    """AMX tile budget, target ISA gates, precision rules, and worker bounds hold."""
    gnr = granite_rapids_4c()
    gnr_no_fp16 = granite_rapids_4c_no_amx_fp16()
    hsw = haswell_2c()
    skx = skylake_4c()

    prob_bf16 = Problem(2048, 2048, 2048, DType.BF16)
    amx_2x2 = Schedule(
        engine="amx",
        compute_dtype=DType.BF16,
        mr=32,
        nr_full_vecs=2,
        ku=1,
        kc=2048,
        mc=32,
        nc=320,
        loop_order="grid2d_rowblock",
        pm=1,
        pn=4,
        grid_2d=True,
        pack_a="none",
        pack_b="per_worker_group",
    )
    assert check_feasibility(gnr, prob_bf16, amx_2x2) == []

    # 2x3 accumulator grid needs 2*3 + 2 + 3 = 11 AMX tiles (> 8).
    amx_2x3 = Schedule(
        engine="amx",
        compute_dtype=DType.BF16,
        mr=32,
        nr_full_vecs=3,
        ku=1,
        kc=2048,
        mc=32,
        nc=320,
        loop_order="grid2d_rowblock",
        pm=1,
        pn=4,
        grid_2d=True,
        pack_a="none",
        pack_b="per_worker_group",
    )
    assert check_feasibility(gnr, prob_bf16, amx_2x3)

    # Machines lacking AMX reject AMX schedules.
    assert check_feasibility(hsw, prob_bf16, amx_2x2)
    assert check_feasibility(skx, prob_bf16, amx_2x2)

    # AMX f16 requires has_amx_fp16 on the target spec.
    prob_f16 = Problem(2048, 2048, 2048, DType.F16)
    amx_f16 = Schedule(
        engine="amx",
        compute_dtype=DType.F16,
        mr=32,
        nr_full_vecs=2,
        ku=1,
        kc=2048,
        mc=32,
        nc=320,
        loop_order="grid2d_rowblock",
        pm=1,
        pn=4,
        grid_2d=True,
        pack_a="none",
        pack_b="per_worker_group",
    )
    assert check_feasibility(gnr, prob_f16, amx_f16) == []
    assert check_feasibility(gnr_no_fp16, prob_f16, amx_f16)

    # F32 storage routed through BF16 AMX requires allow_fast=True and packed A.
    prob_f32_acc = Problem(2048, 2048, 2048, DType.F32, allow_fast=False)
    prob_f32_fast = Problem(2048, 2048, 2048, DType.F32, allow_fast=True)
    amx_f32_unpacked = amx_2x2
    amx_f32_packed = Schedule(
        engine="amx",
        compute_dtype=DType.BF16,
        mr=32,
        nr_full_vecs=2,
        ku=1,
        kc=2048,
        mc=32,
        nc=320,
        loop_order="grid2d_rowblock",
        pm=1,
        pn=4,
        grid_2d=True,
        pack_a="per_worker",
        pack_b="per_worker_group",
    )
    assert check_feasibility(gnr, prob_f32_acc, amx_f32_packed)
    assert check_feasibility(gnr, prob_f32_fast, amx_f32_unpacked)
    assert check_feasibility(gnr, prob_f32_fast, amx_f32_packed) == []

    # Worker count and grid_2d constraints.
    too_many_workers = Schedule(
        compute_dtype=DType.F64,
        mr=6,
        nr_full_vecs=4,
        ku=2,
        kc=512,
        mc=6,
        nc=64,
        pm=2,
        pn=4,
        pk=1,
    )
    assert check_feasibility(gnr, Problem(2048, 2048, 2048, DType.F64), too_many_workers)

    bad_grid_pk = Schedule(
        compute_dtype=DType.F64,
        mr=6,
        nr_full_vecs=4,
        ku=2,
        kc=512,
        mc=6,
        nc=64,
        loop_order="grid2d_col",
        pm=1,
        pn=2,
        pk=2,
        grid_2d=True,
    )
    assert check_feasibility(gnr, Problem(2048, 2048, 2048, DType.F64), bad_grid_pk)


def test_z3_register_tile_optimality_proofs() -> None:
    """Z3 proves exact register-tile optimality and unbounded infeasibility."""
    gnr = granite_rapids_4c()
    hsw = haswell_2c()

    cases = [
        (gnr, DType.F64, 2048, 2048, 2048, 2, (6, 4, 0)),
        (hsw, DType.F64, 2048, 2048, 2048, 1, (4, 3, 0)),
        (hsw, DType.F64, 6, 2048, 512, 1, (6, 2, 0)),
        (gnr, DType.F32, 3000, 24, 640, 1, (12, 1, 1)),
        (gnr, DType.F32, 3000, 12, 3000, 1, (12, 1, 0)),
    ]
    for hw, dt, m, n, k, ku, expected in cases:
        res = prove_register_tile_optimum(hw, dt, m, n, k, ku=ku)
        assert res.status == "optimal"
        assert res.unbounded_tile_unsat is True
        assert (res.mr, res.nr_full_vecs, res.nr_half_vecs) == expected


@pytest.mark.parametrize("preset_name", ["granite_rapids_4c", "emerald_rapids_4c", "haswell_2c", "skylake_4c"])
@pytest.mark.parametrize("warm_inputs", [True, False])
def test_z3_schedule_and_lower_bound_soundness(preset_name: str, warm_inputs: bool) -> None:
    """Every generated candidate satisfies Z3 constraints and T_model >= T_SOL_LB."""
    hw = get_preset(preset_name)
    for dt in (DType.F64, DType.F32, DType.BF16, DType.F16):
        prob = Problem(256, 512, 256, dt)
        cands = [s for _, s in generate_candidates(hw, prob)]
        assert len(cands) > 0
        report = verify_lower_bound_soundness(hw, prob, cands, warm_inputs=warm_inputs)
        assert report.valid, f"{preset_name} {dt.value} warm={warm_inputs}: {report.violations}"
        assert report.lb_sound

    # Confirm verify_schedule rejects an infeasible schedule with unsat status.
    bad_sched = Schedule(
        compute_dtype=DType.F64,
        mr=7,
        nr_full_vecs=4,
        ku=1,
        kc=512,
        mc=7,
        nc=64,
        pm=1,
        pn=min(4, hw.cores),
    )
    bad_rep = verify_schedule(hw, Problem(256, 256, 256, DType.F64), bad_sched)
    assert not bad_rep.valid
    assert bad_rep.z3_status == "unsat"


def test_empirical_crossovers_all_pass() -> None:
    """All 24 empirical hardware crossover benchmarks agree with experiment."""
    results = run_crossovers()
    assert len(results) == 24
    failures = [f"{r.idx}. {r.name}: {r.detail}" for r in results if not r.passed]
    assert failures == []


def test_optimizer_end_to_end() -> None:
    """Optimizer picks Z3-verified schedules within the SOL bound across engines."""
    gnr = granite_rapids_4c()
    hsw = haswell_2c()

    r_prefill = solve(gnr, Problem(96, 11008, 2048, DType.F64), verify_with_z3=True)
    assert r_prefill.verification is not None and r_prefill.verification.valid
    assert r_prefill.best.cost.pct_sol <= 100.0
    # docs/SOL.md measured 237 GFLOPS for this shape on Machine B.
    assert r_prefill.best.cost.gflops >= 230.0

    r_amx = solve(gnr, Problem(2048, 2048, 2048, DType.BF16), verify_with_z3=True)
    assert r_amx.verification is not None and r_amx.verification.valid
    assert r_amx.best.schedule.engine == "amx"
    assert r_amx.best.kernel_name == "amx_bf16_gemm"
    assert r_amx.best.cost.pct_sol <= 100.0

    r_fast = solve(gnr, Problem(2048, 2048, 2048, DType.F32, allow_fast=True), verify_with_z3=True)
    assert r_fast.verification is not None and r_fast.verification.valid
    assert r_fast.best.schedule.engine == "amx"
    assert r_fast.best.schedule.compute_dtype == DType.BF16
    assert r_fast.best.schedule.pack_a != "none"

    r_hsw = solve(hsw, Problem(2048, 2048, 2048, DType.F64), verify_with_z3=True)
    assert r_hsw.verification is not None and r_hsw.verification.valid
    assert r_hsw.best.cost.pct_sol <= 100.0
    assert r_hsw.best.cost.gflops >= 65.0
    assert r_hsw.best.schedule.mr * r_hsw.best.schedule.nr_full_vecs <= 12


def test_live_calibration_and_json_roundtrip(tmp_path: Path) -> None:
    """C microbenchmark calibrates this VM and serialized specs solve cleanly."""
    json_path = tmp_path / "live_hw.json"
    hw = calibrate_machine(out_path=json_path)
    assert json_path.exists()
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["cores"] >= 1

    loaded = HardwareSpec.from_json(json_path)
    assert loaded.cores >= 1
    assert loaded.ghz > 0.0
    assert loaded.l1.capacity_bytes > 0
    assert loaded.l2.capacity_bytes >= loaded.l1.capacity_bytes
    assert loaded.dram.bw_agg_bpc > 0.0

    res = solve(loaded, Problem(256, 256, 256, DType.F64), verify_with_z3=True)
    assert res.verification is not None and res.verification.valid
    assert 0.0 < res.best.cost.pct_sol <= 100.0


@pytest.mark.parametrize(
    "cli_args",
    [
        ["solve", "--machine", "granite_rapids_4c", "--shape", "96x11008x2048", "--dtype", "f64"],
        ["verify", "--machine", "haswell_2c"],
        ["crossovers"],
        ["compare-doc"],
        ["codegen", "--machine", "haswell_2c", "--shape", "96x256x128", "--dtype", "f64"],
    ],
)
def test_cli_subcommands(cli_args: list[str]) -> None:
    """Every solver CLI subcommand runs and exits cleanly."""
    proc = subprocess.run(
        [sys.executable, "-m", "solver", *cli_args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"


def test_hardware_spec_from_dict_backward_compatible() -> None:
    """Loading legacy hardware JSON without new optional fields fills sensible defaults."""
    gnr = granite_rapids_4c()
    d = gnr.to_dict()
    for field in ("tile_efficiency_f32", "tile_call_oh_cy", "coherency_handoff_bpc"):
        d.pop(field, None)
    d["l1"].pop("knee_frac", None)
    d["l2"].pop("knee_frac", None)
    d["sync"].pop("parallelize_ns", None)
    assert d["amx"] is not None
    d["amx"].pop("store_narrow_cy", None)
    d["amx"].pop("pack_b_cy_per_line", None)

    restored = HardwareSpec.from_dict(d)
    assert restored.cores == gnr.cores
    assert restored.amx is not None
    assert restored.amx.store_narrow_cy == 0.0
    assert restored.amx.pack_b_cy_per_line == 0.0
    assert restored.coherency_handoff_bpc == 0.0


def test_achievable_sol_respects_roofline_and_amx_load_gap() -> None:
    """Achievable SOL stays at or below roofline SOL and models AMX tile load serialization."""
    from solver.lower_bound import compute_achievable_sol, compute_lower_bound

    gnr = granite_rapids_4c()
    p_f64 = Problem(512, 512, 512, DType.F64)
    lb_f64 = compute_lower_bound(gnr, p_f64)
    ach_f64 = compute_achievable_sol(gnr, p_f64)
    assert ach_f64.achievable_gflops <= lb_f64.sol_gflops + 1e-9

    p_bf16 = Problem(512, 512, 512, DType.BF16, DType.BF16)
    lb_amx = compute_lower_bound(gnr, p_bf16, engine="amx", compute_dtype=DType.BF16)
    ach_amx = compute_achievable_sol(gnr, p_bf16, engine="amx", compute_dtype=DType.BF16)
    assert ach_amx.achievable_gflops < lb_amx.sol_gflops


def test_sweep_order_changes_l1_l2_working_sets() -> None:
    """Panel-major sweep ordering changes L1/L2 miss volume in nc_kc_mc."""
    from dataclasses import replace

    from solver.cost_model import evaluate

    gnr = granite_rapids_4c()
    prob = Problem(512, 1024, 512, DType.F64)
    sched_a = Schedule(
        engine="simd",
        compute_dtype=DType.F64,
        mr=6,
        nr_full_vecs=4,
        ku=2,
        kc=64,
        mc=512,
        nc=128,
        loop_order="nc_kc_mc",
        pm=1,
        pn=4,
        pk=1,
        pack_a="none",
        pack_b="per_worker_panel",
        sweep_order="a_panel_major",
    )
    sched_b = replace(sched_a, sweep_order="b_panel_major")
    cost_a = evaluate(gnr, prob, sched_a)
    cost_b = evaluate(gnr, prob, sched_b)
    assert cost_a.feasible and cost_b.feasible
    assert cost_a.q_l2_bytes != cost_b.q_l2_bytes


def test_coherency_handoff_penalizes_shared_pack_a() -> None:
    """Shared packed A pays Modified-to-Shared coherency handoff across cores."""
    from dataclasses import replace

    from solver.cost_model import evaluate

    gnr = granite_rapids_4c()
    prob = Problem(512, 512, 512, DType.F32)
    sched_shared = Schedule(
        engine="simd",
        compute_dtype=DType.F32,
        mr=6,
        nr_full_vecs=4,
        ku=2,
        kc=512,
        mc=48,
        nc=64,
        loop_order="nc_kc_mc",
        pm=1,
        pn=4,
        pk=1,
        pack_a="shared",
        pack_b="per_worker_panel",
    )
    slow_coh = replace(gnr, coherency_handoff_bpc=2.0)
    assert evaluate(slow_coh, prob, sched_shared).total_ns > evaluate(gnr, prob, sched_shared).total_ns


def test_sw_prefetch_b_gives_no_credit_for_single_slab() -> None:
    """When workers process a single B slab, sw_prefetch_b saves zero cycles."""
    from dataclasses import replace

    from solver.cost_model import evaluate

    gnr = granite_rapids_4c()
    prob = Problem(512, 128, 1024, DType.F64)
    sched_off = Schedule(
        engine="simd",
        compute_dtype=DType.F64,
        mr=6,
        nr_full_vecs=4,
        ku=2,
        kc=512,
        mc=512,
        nc=32,
        loop_order="nc_kc_mc",
        pm=1,
        pn=4,
        pk=1,
        pack_a="per_worker",
        pack_b="per_worker_panel",
        sw_prefetch_b=False,
    )
    sched_on = replace(sched_off, sw_prefetch_b=True)
    cost_off = evaluate(gnr, prob, sched_off)
    cost_on = evaluate(gnr, prob, sched_on)
    assert cost_on.memory_cycles >= cost_off.memory_cycles


def test_active_streams_prefetcher_limit_sensitivity() -> None:
    """Strided row walks charge finer page hops when active streams exceed L2 stream count."""
    from dataclasses import replace

    from solver.cost_model import evaluate

    base_hsw = haswell_2c()
    hw = replace(
        base_hsw,
        l3=replace(base_hsw.l3, hop_cycles=33.0, hop_line_cycles=4.0),
        dram=replace(base_hsw.dram, hop_cycles=10.0, hop_line_cycles=21.0),
    )
    prob = Problem(4096, 1024, 256, DType.F64)
    sched = Schedule(
        engine="simd",
        compute_dtype=DType.F64,
        mr=4,
        nr_full_vecs=3,
        ku=2,
        kc=12,
        mc=4096,
        nc=48,
        loop_order="kc_mc_nc",
        pm=1,
        pn=2,
        pk=1,
        pack_a="none",
        pack_b="none",
    )
    hw_few = replace(hw, l2=replace(hw.l2, prefetch_streams=8))
    hw_many = replace(hw, l2=replace(hw.l2, prefetch_streams=32))
    assert evaluate(hw_few, prob, sched).memory_cycles > evaluate(hw_many, prob, sched).memory_cycles


def test_lane_waste_and_dead_halfvec_feasibility() -> None:
    """Feasibility rejects oversized SIMD widths for narrow N and dead half-vectors."""
    gnr = granite_rapids_4c()

    narrow_n = Problem(128, 1, 128, DType.F32)
    bad_width = Schedule(
        engine="simd",
        compute_dtype=DType.F32,
        vec_axis="n",
        mr=6,
        nr_full_vecs=2,
        nr_half_vecs=0,
        ku=2,
        kc=128,
        mc=6,
        nc=32,
        loop_order="nc_kc_mc",
        pm=1,
        pn=1,
        pk=1,
        pack_a="none",
        pack_b="per_worker_panel",
    )
    errs_width = check_feasibility(gnr, narrow_n, bad_width)
    assert any("wastes empty vectors" in e for e in errs_width)

    small_n = Problem(128, 8, 128, DType.F64)
    bad_half = Schedule(
        engine="simd",
        compute_dtype=DType.F64,
        vec_axis="n",
        mr=4,
        nr_full_vecs=2,
        nr_half_vecs=1,
        ku=2,
        kc=128,
        mc=4,
        nc=20,
        loop_order="nc_kc_mc",
        pm=1,
        pn=1,
        pk=1,
        pack_a="none",
        pack_b="per_worker_panel",
    )
    errs_half = check_feasibility(gnr, small_n, bad_half)
    assert any("dead lanes" in e for e in errs_half)


def test_select_diverse_shortlist_starts_with_rank1() -> None:
    """Diverse shortlist keeps rank-1 first and returns distinct strategies within slack."""
    from solver.optimize import select_diverse_shortlist

    hsw = haswell_2c()
    prob = Problem(512, 512, 512, DType.F64)
    best_only = solve(hsw, prob, verify_with_z3=True)
    shortlist = select_diverse_shortlist(hsw, prob, k=6, slack=0.15)
    assert len(shortlist) >= 2
    assert shortlist[0].schedule == best_only.best.schedule
    assert len({c.schedule for c in shortlist}) == len(shortlist)


def test_codegen_can_emit_and_mojo_syntax() -> None:
    """Codegen emits valid Mojo across SIMD families and Granite Rapids AMX."""
    from solver.codegen import can_emit, emit_kernel_fn

    hsw = haswell_2c()
    gnr = granite_rapids_4c()

    simd_cases = [
        ("k_rowdot", Problem(64, 2, 256, DType.F32), Schedule(engine="simd", compute_dtype=DType.F32, vec_axis="k", mr=4, nr_full_vecs=2, nr_half_vecs=0, ku=1, kc=256, mc=4, nc=2, loop_order="mc_kc_nc", pm=2, pn=1, pk=1, pack_a="none", pack_b="transpose_cols")),
        ("k_packed", Problem(256, 256, 256, DType.F64), Schedule(engine="simd", compute_dtype=DType.F64, mr=4, nr_full_vecs=3, nr_half_vecs=0, ku=2, kc=128, mc=32, nc=24, loop_order="nc_kc_mc", pm=1, pn=2, pk=1, pack_a="per_worker", pack_b="per_worker_panel")),
        ("k_grid2d", Problem(128, 128, 128, DType.F64), Schedule(engine="simd", compute_dtype=DType.F64, mr=4, nr_full_vecs=3, nr_half_vecs=0, ku=2, kc=128, mc=128, nc=24, loop_order="grid2d_col", pm=1, pn=2, pk=1, grid_2d=True, pack_a="none", pack_b="per_worker_panel")),
        ("k_mckcnc", Problem(128, 64, 128, DType.F64), Schedule(engine="simd", compute_dtype=DType.F64, mr=4, nr_full_vecs=3, nr_half_vecs=0, ku=2, kc=64, mc=4, nc=64, loop_order="mc_kc_nc", pm=2, pn=1, pk=1, pack_a="none", pack_b="shared_all")),
        ("k_kcmcnc", Problem(128, 128, 128, DType.F64), Schedule(engine="simd", compute_dtype=DType.F64, mr=4, nr_full_vecs=3, nr_half_vecs=0, ku=2, kc=64, mc=128, nc=24, loop_order="kc_mc_nc", pm=1, pn=2, pk=1, pack_a="none", pack_b="none")),
        ("k_ksplit", Problem(32, 32, 512, DType.F64), Schedule(engine="simd", compute_dtype=DType.F64, mr=4, nr_full_vecs=3, nr_half_vecs=0, ku=2, kc=256, mc=32, nc=32, loop_order="kc_mc_nc", pm=1, pn=1, pk=2, pack_a="none", pack_b="none")),
    ]
    for name, prob, sched in simd_cases:
        assert can_emit(hsw, prob, sched), name
        src = emit_kernel_fn(hsw, prob, sched, name)
        assert f"def {name}(" in src
        assert "Matrix[" in src

    p_bf16 = Problem(512, 512, 512, DType.BF16)
    s_bf16 = solve(gnr, p_bf16, verify_with_z3=True, filter_fn=can_emit).best.schedule
    assert s_bf16.engine == "amx"
    src_amx_bf16 = emit_kernel_fn(gnr, p_bf16, s_bf16, "k_amx_bf16")
    assert "amx_gemm_core[" in src_amx_bf16
    assert "comptime CDT = DType.bfloat16" in src_amx_bf16

    p_f16 = Problem(512, 512, 512, DType.F16)
    s_f16 = solve(gnr, p_f16, verify_with_z3=True, filter_fn=can_emit).best.schedule
    assert s_f16.engine == "amx"
    src_amx_f16 = emit_kernel_fn(gnr, p_f16, s_f16, "k_amx_f16")
    assert "amx_gemm_core[" in src_amx_f16
    assert "comptime CDT = DType.float16" in src_amx_f16
    assert "amx-fp16" in src_amx_f16

    amx_rt = (REPO_ROOT / "solver/mojo_rt/amx_rt.mojo").read_text(encoding="utf-8")
    assert "llvm.x86.tdpbf16ps" in amx_rt
    assert "llvm.x86.tdpfp16ps" in amx_rt


def test_wisdom_cache_roundtrip_and_isolation(tmp_path: Path) -> None:
    """WisdomCache persists schedules by hardware, shape, dtype, and precision flag."""
    from solver.autotune import WisdomCache

    cache_path = tmp_path / "wisdom.json"
    cache = WisdomCache(cache_path)
    s1 = Schedule(compute_dtype=DType.F32, mr=4, nr_full_vecs=3, kc=128)
    s2 = Schedule(compute_dtype=DType.F32, mr=4, nr_full_vecs=2, kc=64)

    p_acc = Problem(128, 128, 128, DType.F32, allow_fast=False)
    p_fast = Problem(128, 128, 128, DType.F32, allow_fast=True)
    cache.put("hsw", p_acc, s1, stats={"ratio": 1.01})
    cache.put("hsw", p_fast, s2, stats={"ratio": 1.05})

    reloaded = WisdomCache(cache_path)
    assert reloaded.get("hsw", p_acc) == s1
    assert reloaded.get("hsw", p_fast) == s2
    assert reloaded.get("gnr", p_acc) is None


def test_host_profile_and_fingerprint() -> None:
    """HostProfile serializes cleanly, keeps backwards compatibility, and fingerprints SKUs."""
    from dataclasses import replace

    from solver.hardware import HostProfile

    gnr = granite_rapids_4c()
    assert not gnr.is_noisy_host
    assert gnr.fingerprint().endswith("_bm")

    d = gnr.to_dict()
    d.pop("host", None)
    legacy = HardwareSpec.from_dict(d)
    assert legacy.host == HostProfile()

    vm_hw = replace(
        haswell_2c(),
        host=HostProfile(
            is_virtualized=True,
            cpu_vendor="GenuineIntel",
            cpu_signature=0x306F0,
            cpuid_l3_bytes=45 * 1024 * 1024,
            ghz_spread_pct=8.5,
            l3_retention=0.55,
        ),
    )
    assert vm_hw.is_noisy_host
    assert vm_hw.fingerprint().endswith("_vm")
    assert vm_hw.fingerprint() != gnr.fingerprint()

    reloaded = HardwareSpec.from_dict(vm_hw.to_dict())
    assert reloaded.host == vm_hw.host
    assert HardwareSpec.from_dict(replace(gnr, host=HostProfile(ghz_spread_pct=6.0)).to_dict()).is_noisy_host
    assert HardwareSpec.from_dict(replace(gnr, host=HostProfile(l3_retention=0.65)).to_dict()).is_noisy_host


def test_vm_regimes_preserve_private_caches() -> None:
    """vm_regimes keeps private L1/L2/TLB/ISA fixed while varying shared L3, DRAM, sync, and clock."""
    from solver.optimize import vm_regimes

    gnr = granite_rapids_4c()
    regimes = dict(vm_regimes(gnr))
    assert set(regimes.keys()) == {"contended", "nominal", "quiet"}

    cont = regimes["contended"]
    nom = regimes["nominal"]
    quiet = regimes["quiet"]

    assert cont.l1 == nom.l1 == quiet.l1
    assert cont.l2 == nom.l2 == quiet.l2
    assert cont.tlb == nom.tlb == quiet.tlb
    assert cont.vec_regs == nom.vec_regs == quiet.vec_regs
    assert cont.l3.capacity_bytes <= nom.l3.capacity_bytes <= quiet.l3.capacity_bytes
    assert cont.l3.bw_agg_bpc < nom.l3.bw_agg_bpc < quiet.l3.bw_agg_bpc
    assert cont.dram.bw_agg_bpc < nom.dram.bw_agg_bpc < quiet.dram.bw_agg_bpc
    assert cont.sync.fork_warm_ns > nom.sync.fork_warm_ns


def test_minimax_robust_vs_bare_metal_policy() -> None:
    """Auto policy routes bare metal vs noisy VM cleanly and minimax caps worst-case regret."""
    from dataclasses import replace

    from solver.cost_model import evaluate
    from solver.hardware import HostProfile
    from solver.optimize import resolve_policy, select_diverse_shortlist, vm_regimes

    gnr = granite_rapids_4c()
    assert resolve_policy(gnr, "auto") == "bare_metal"
    prob = Problem(512, 512, 512, DType.F64)
    res_bm = solve(gnr, prob, policy="auto", verify_with_z3=False)
    assert res_bm.policy_used == "bare_metal"
    assert res_bm.worst_case_regret_pct == 0.0

    vm_gnr = replace(
        gnr,
        l3=replace(gnr.l3, capacity_bytes=36 * 1024 * 1024),
        host=HostProfile(is_virtualized=True, cpu_vendor="GenuineIntel", cpu_signature=0xA06D0, cpuid_l3_bytes=260 * 1024 * 1024, ghz_spread_pct=10.0, l3_retention=0.14),
    )
    assert resolve_policy(vm_gnr, "auto") == "robust"
    p_large = Problem(512, 4096, 2048, DType.F64)
    res_rob = solve(vm_gnr, p_large, policy="auto", verify_with_z3=True)
    res_nom = solve(vm_gnr, p_large, policy="bare_metal", verify_with_z3=False)
    assert res_rob.policy_used == "robust"
    assert res_rob.verification is not None and res_rob.verification.valid
    assert res_rob.contended_best is not None and res_rob.quiet_best is not None

    regimes = vm_regimes(vm_gnr)
    shortlist = select_diverse_shortlist(vm_gnr, p_large, k=6, policy="robust")
    assert shortlist[0].schedule == res_rob.best.schedule

    # Compare worst-case regret across regimes against bare-metal nominal pick.
    rob_worst = max(
        evaluate(reg_hw, p_large, res_rob.best.schedule).total_ns
        / max(1.0, evaluate(reg_hw, p_large, res_nom.best.schedule).total_ns)
        for _, reg_hw in regimes
    )
    assert rob_worst < 1.50


def test_tournament_emission_and_variance_gating(tmp_path: Path) -> None:
    """Tournament codegen interleaves candidates and variance gating guards WisdomCache."""
    from dataclasses import replace

    from solver.autotune import MeasuredCandidate, WisdomCache, _pick_tournament_winner
    from solver.codegen import BenchSpec, can_emit, emit_tournament_file
    from solver.hardware import HostProfile
    from solver.optimize import CandidateResult, select_diverse_shortlist

    hw = haswell_2c()
    prob = Problem(128, 128, 128, DType.F64)
    sl = select_diverse_shortlist(hw, prob, k=3, filter_fn=can_emit)
    specs = [BenchSpec(f"s{i}", hw, prob, c.schedule) for i, c in enumerate(sl[:2])]
    t_src = emit_tournament_file(hw, prob, specs, epochs=2, runs=2)
    assert "_summarize_tournament" in t_src
    assert "(step + e + r) %" in t_src
    assert "rel=" in t_src and "rel_sd=" in t_src

    c0 = CandidateResult(schedule=sl[0].schedule, cost=sl[0].cost, kernel_name="k0")
    c1 = CandidateResult(schedule=sl[1].schedule, cost=sl[1].cost, kernel_name="k1")
    m0_tie = MeasuredCandidate("s0", c0, 60.0, 60.0, 1.00, 0.02, "tie", 95.0, 96.0, 58.0, 3.0, rel_score=0.992, rel_sd=0.02)
    m1_tie = MeasuredCandidate("s1", c1, 60.5, 60.0, 1.008, 0.02, "tie", 95.8, 96.8, 57.5, 5.0, rel_score=1.000, rel_sd=0.02)
    win_tie, conf_tie = _pick_tournament_winner([m0_tie, m1_tie], epochs=8, max_noise_sd=0.08)
    assert win_tie.name == "s0"
    assert conf_tie is True

    m0_lose = MeasuredCandidate("s0", c0, 50.0, 60.0, 0.83, 0.01, "LOSE", 80.0, 81.0, 58.0, -13.0, rel_score=0.83, rel_sd=0.01)
    m1_win = MeasuredCandidate("s1", c1, 61.0, 60.0, 1.017, 0.01, "tie", 96.0, 97.0, 57.5, 6.0, rel_score=1.00, rel_sd=0.01)
    win_clear, conf_clear = _pick_tournament_winner([m0_lose, m1_win], epochs=8, max_noise_sd=0.08)
    assert win_clear.name == "s1"
    assert conf_clear is True

    m1_noisy = MeasuredCandidate("s1", c1, 61.0, 60.0, 1.017, 0.12, "tie", 96.0, 97.0, 57.5, 6.0, rel_score=1.00, rel_sd=0.11)
    _, conf_noisy = _pick_tournament_winner([m0_lose, m1_noisy], epochs=8, max_noise_sd=0.08)
    assert conf_noisy is False

    vm_hw = replace(hw, host=HostProfile(is_virtualized=True, cpu_vendor="GenuineIntel", cpu_signature=0x306F0))
    cache = WisdomCache(tmp_path / "pol_wisdom.json")
    cache.put(hw, prob, sl[0].schedule, policy="bare_metal")
    cache.put(vm_hw, prob, sl[1].schedule, policy="robust")
    assert cache.get(hw, prob, policy="bare_metal") == sl[0].schedule
    assert cache.get(vm_hw, prob, policy="robust") == sl[1].schedule
    assert cache.get(hw, prob, policy="robust") is None


def test_adaptive_codegen_single_and_dual() -> None:
    """emit_adaptive_kernel omits selector overhead when schedules match and includes hysteresis otherwise."""
    from solver.codegen import can_emit, emit_adaptive_kernel
    from solver.optimize import select_diverse_shortlist

    hw = haswell_2c()
    prob = Problem(128, 128, 128, DType.F64)
    sl = select_diverse_shortlist(hw, prob, k=3, filter_fn=can_emit)
    s_single = emit_adaptive_kernel(hw, prob, sl[0].schedule, sl[0].schedule, "single_k")
    assert "def single_k(" in s_single
    assert "selector" not in s_single

    s_dual = emit_adaptive_kernel(
        hw, prob, sl[0].schedule, sl[1].schedule, "dual_k", recheck_every=32, hysteresis=0.05
    )
    assert "def _dual_k_safe(" in s_dual
    assert "def _dual_k_fast(" in s_dual
    assert "struct dual_k_selector:" in s_dual
    assert "self.calls % 32" in s_dual
    assert "* 1.05" in s_dual


def test_calibrate_multisample_and_host_telemetry() -> None:
    """Multi-sample calibration measures host cpuid vendor/signature, clock spread, and L3 retention."""
    hw = calibrate_machine(samples=2)
    assert hw.cores >= 1
    assert hw.host.cpu_vendor != ""
    assert hw.host.cpu_signature > 0
    assert hw.host.cpuid_l3_bytes > 0
    assert isinstance(hw.host.is_virtualized, bool)
    assert hw.host.ghz_spread_pct >= 0.0
    assert 0.0 < hw.host.l3_retention <= 1.0
    assert hw.fingerprint().endswith("_vm" if hw.host.is_virtualized else "_bm")


def _resolve_mojo_bin() -> str:
    import shutil

    from solver.autotune import _default_mojo_bin

    candidate = _default_mojo_bin()
    if Path(candidate).exists():
        return candidate
    found = shutil.which(candidate)
    if found:
        return found
    pytest.skip("mojo compiler not found")


def _build_and_run_mojo(tmp_path: Path, stem: str, src: str) -> str:
    """Write Mojo source, build executable with repo include path, run it, and return stdout."""
    src_path = tmp_path / f"{stem}.mojo"
    bin_path = tmp_path / stem
    src_path.write_text(src, encoding="utf-8")
    mojo_bin = _resolve_mojo_bin()
    subprocess.run(
        [mojo_bin, "build", "-I", str(REPO_ROOT), str(src_path), "-o", str(bin_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    proc = subprocess.run([str(bin_path)], check=True, capture_output=True, text=True)
    return proc.stdout


def _build_mojo_asm(
    tmp_path: Path, stem: str, src: str, target_cpu: str = "graniterapids"
) -> str:
    """Write Mojo source, compile assembly for `target_cpu`, and return the assembly text."""
    src_path = tmp_path / f"{stem}.mojo"
    asm_path = tmp_path / f"{stem}.s"
    src_path.write_text(src, encoding="utf-8")
    mojo_bin = _resolve_mojo_bin()
    subprocess.run(
        [
            mojo_bin,
            "build",
            "-I",
            str(REPO_ROOT),
            "--target-cpu",
            target_cpu,
            "--emit",
            "asm",
            str(src_path),
            "-o",
            str(asm_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return asm_path.read_text(encoding="utf-8")


def test_adaptive_mojo_execution(tmp_path: Path) -> None:
    """Compiled dual-variant adaptive selector kernel executes 70 calls cleanly with zero error."""
    from solver.codegen import can_emit, emit_adaptive_kernel, emit_module_header
    from solver.optimize import select_diverse_shortlist

    hw = haswell_2c()
    prob = Problem(64, 64, 64, DType.F64)
    sl = select_diverse_shortlist(hw, prob, k=3, filter_fn=can_emit)
    assert len(sl) >= 2
    header = emit_module_header().replace("from matmul import Matrix, matmul_dispatch\n", "from matmul import Matrix\n")
    src = (
        header
        + "\n"
        + emit_adaptive_kernel(
            hw,
            prob,
            sl[0].schedule,
            sl[1].schedule,
            "adap_64",
            recheck_every=16,
            hysteresis=0.05,
        )
        + """
def main() raises:
    var ws = Workspace()
    var a = Matrix[DType.float64](64, 64)
    var b = Matrix[DType.float64](64, 64)
    var c = Matrix[DType.float64](64, 64)
    var r = Matrix[DType.float64](64, 64)
    for i in range(64):
        for j in range(64):
            a[i, j] = Float64((i + j) % 7) * 0.25
            b[i, j] = Float64((i * 3 + j) % 5) * 0.25
    for i in range(64):
        for j in range(64):
            var s = Float64(0.0)
            for p in range(64):
                s += a[i, p] * b[p, j]
            r[i, j] = s
    var sel = adap_64_selector()
    for _ in range(70):
        adap_64(c, a, b, ws, sel)
    var err = Float64(0.0)
    for i in range(64):
        for j in range(64):
            err = max(err, abs(c[i, j] - r[i, j]))
    print("ADAPTIVE active=" + String(sel.active) + " calls=" + String(sel.calls) + " err=" + String(err))
"""
    )
    stdout = _build_and_run_mojo(tmp_path, "adaptive_test", src)
    assert "calls=70" in stdout
    assert "err=0.0" in stdout


def test_codegen_mojo_execution(tmp_path: Path) -> None:
    """Dynamically generated Mojo test suite compiles and passes across all schedule families."""
    from solver.codegen import can_emit, emit_test_file

    hsw = haswell_2c()
    gnr = granite_rapids_4c()
    cases = [
        ("rowdot_f64_none", hsw, Problem(13, 1, 257, DType.F64), Schedule(engine="simd", compute_dtype=DType.F64, vec_axis="k", mr=4, nr_full_vecs=1, ku=2, kc=257, mc=4, nc=1, loop_order="mc_kc_nc", pm=2, pn=1, pk=1, pack_a="none", pack_b="none")),
        ("rowdot_f32_tcols", hsw, Problem(17, 3, 257, DType.F32), Schedule(engine="simd", compute_dtype=DType.F32, vec_axis="k", mr=4, nr_full_vecs=3, ku=1, kc=257, mc=4, nc=3, loop_order="mc_kc_nc", pm=2, pn=1, pk=1, pack_a="none", pack_b="transpose_cols")),
        ("packed_a_none_apmajor", hsw, Problem(67, 73, 131, DType.F64), Schedule(engine="simd", compute_dtype=DType.F64, mr=4, nr_full_vecs=3, ku=2, kc=64, mc=67, nc=24, loop_order="nc_kc_mc", pm=1, pn=2, pk=1, pack_a="none", pack_b="per_worker_panel", sweep_order="a_panel_major")),
        ("packed_perworker_bpmajor_pf", hsw, Problem(71, 83, 135, DType.F64), Schedule(engine="simd", compute_dtype=DType.F64, mr=4, nr_full_vecs=3, ku=2, kc=64, mc=71, nc=24, loop_order="nc_kc_mc", pm=1, pn=2, pk=1, pack_a="per_worker", pack_b="per_worker_panel", sweep_order="b_panel_major", sw_prefetch_b=True)),
        ("packed_a_shared", hsw, Problem(65, 79, 129, DType.F64), Schedule(engine="simd", compute_dtype=DType.F64, mr=4, nr_full_vecs=3, ku=2, kc=64, mc=65, nc=24, loop_order="nc_kc_mc", pm=1, pn=2, pk=1, pack_a="shared", pack_b="per_worker_panel")),
        ("packed_bf16_widen_pw", hsw, Problem(53, 67, 130, DType.BF16), Schedule(engine="simd", compute_dtype=DType.F32, mr=4, nr_full_vecs=2, ku=2, kc=64, mc=53, nc=32, loop_order="nc_kc_mc", pm=1, pn=2, pk=1, pack_a="widen_per_worker", pack_b="per_worker_panel")),
        ("packed_f16_widen_shared", hsw, Problem(51, 61, 130, DType.F16), Schedule(engine="simd", compute_dtype=DType.F32, mr=4, nr_full_vecs=2, ku=2, kc=64, mc=51, nc=32, loop_order="nc_kc_mc", pm=1, pn=2, pk=1, pack_a="widen_shared", pack_b="per_worker_panel")),
        ("kc_mc_nc_per_worker_a_f64", hsw, Problem(37, 43, 130, DType.F64), Schedule(engine="simd", compute_dtype=DType.F64, mr=4, nr_full_vecs=3, ku=2, kc=64, mc=37, nc=24, loop_order="kc_mc_nc", pm=1, pn=2, pk=1, pack_a="per_worker", pack_b="none")),
        ("packed_ksplit_f64", hsw, Problem(29, 37, 257, DType.F64), Schedule(engine="simd", compute_dtype=DType.F64, mr=4, nr_full_vecs=3, ku=2, kc=64, mc=29, nc=24, loop_order="nc_kc_mc", pm=1, pn=1, pk=2, pack_a="per_worker", pack_b="per_worker_panel")),
        ("packed_ksplit_bf16_stagec", hsw, Problem(29, 37, 257, DType.BF16), Schedule(engine="simd", compute_dtype=DType.F32, mr=4, nr_full_vecs=2, ku=2, kc=64, mc=29, nc=32, loop_order="nc_kc_mc", pm=1, pn=1, pk=2, pack_a="widen_per_worker", pack_b="per_worker_panel", stage_c_f32=True)),
        ("grid2d_col_pw", hsw, Problem(67, 73, 130, DType.F64), Schedule(engine="simd", compute_dtype=DType.F64, mr=4, nr_full_vecs=3, ku=2, kc=64, mc=67, nc=24, loop_order="grid2d_col", pm=1, pn=2, pk=1, grid_2d=True, pack_a="per_worker", pack_b="per_worker_panel")),
        ("grid2d_rowblock_group", hsw, Problem(65, 75, 130, DType.F32), Schedule(engine="simd", compute_dtype=DType.F32, mr=4, nr_full_vecs=3, ku=2, kc=64, mc=16, nc=48, loop_order="grid2d_rowblock", pm=1, pn=2, pk=1, grid_2d=True, pack_a="none", pack_b="per_worker_group")),
        ("mc_kc_nc_nopack_f64", hsw, Problem(61, 23, 130, DType.F64), Schedule(engine="simd", compute_dtype=DType.F64, mr=4, nr_full_vecs=2, ku=2, kc=64, mc=32, nc=23, loop_order="mc_kc_nc", pm=2, pn=1, pk=1, pack_a="none", pack_b="none")),
        ("mc_kc_nc_shared_all_f64", hsw, Problem(63, 19, 130, DType.F64), Schedule(engine="simd", compute_dtype=DType.F64, mr=4, nr_full_vecs=2, ku=2, kc=64, mc=32, nc=19, loop_order="mc_kc_nc", pm=2, pn=1, pk=1, pack_a="none", pack_b="shared_all")),
        ("mc_kc_nc_widen_bf16", hsw, Problem(49, 35, 130, DType.BF16), Schedule(engine="simd", compute_dtype=DType.F32, mr=4, nr_full_vecs=2, ku=2, kc=64, mc=28, nc=35, loop_order="mc_kc_nc", pm=2, pn=1, pk=1, pack_a="widen_shared", pack_b="widen_shared")),
        ("mc_kc_nc_widen_a_nopack_b_f16", hsw, Problem(45, 21, 130, DType.F16), Schedule(engine="simd", compute_dtype=DType.F32, mr=4, nr_full_vecs=2, ku=2, kc=64, mc=24, nc=21, loop_order="mc_kc_nc", pm=2, pn=1, pk=1, pack_a="widen_per_worker", pack_b="none")),
        ("kc_mc_nc_nopack_f64", hsw, Problem(41, 69, 130, DType.F64), Schedule(engine="simd", compute_dtype=DType.F64, mr=4, nr_full_vecs=3, ku=2, kc=64, mc=41, nc=24, loop_order="kc_mc_nc", pm=1, pn=2, pk=1, pack_a="none", pack_b="none")),
        ("kc_mc_nc_widen_a_bf16", hsw, Problem(39, 67, 130, DType.BF16), Schedule(engine="simd", compute_dtype=DType.F32, mr=4, nr_full_vecs=2, ku=2, kc=64, mc=39, nc=32, loop_order="kc_mc_nc", pm=1, pn=2, pk=1, pack_a="widen_per_worker", pack_b="none")),
        ("widen_bf16_nopack_ks", hsw, Problem(23, 29, 257, DType.BF16), Schedule(engine="simd", compute_dtype=DType.F32, mr=4, nr_full_vecs=2, ku=2, kc=64, mc=23, nc=29, loop_order="kc_mc_nc", pm=1, pn=1, pk=2, pack_a="none", pack_b="none")),
        ("kc_mc_nc_ksplit_f64", hsw, Problem(23, 29, 257, DType.F64), Schedule(engine="simd", compute_dtype=DType.F64, mr=4, nr_full_vecs=3, ku=2, kc=64, mc=23, nc=24, loop_order="kc_mc_nc", pm=1, pn=1, pk=2, pack_a="per_worker", pack_b="none")),
        ("serial_m1_f32", hsw, Problem(1, 17, 130, DType.F32), Schedule(engine="simd", compute_dtype=DType.F32, mr=1, nr_full_vecs=2, ku=2, kc=64, mc=1, nc=16, loop_order="nc_kc_mc", pm=1, pn=1, pk=1, pack_a="none", pack_b="per_worker_panel", launcher="serial")),
        ("tiny_1x1_f64", hsw, Problem(1, 1, 17, DType.F64), Schedule(engine="simd", compute_dtype=DType.F64, mr=1, nr_full_vecs=1, ku=1, kc=17, mc=1, nc=1, loop_order="mc_kc_nc", pm=1, pn=1, pk=1, pack_a="none", pack_b="none", launcher="serial")),
        ("grid2d_col_a_none_f32", hsw, Problem(59, 67, 130, DType.F32), Schedule(engine="simd", compute_dtype=DType.F32, mr=4, nr_full_vecs=3, ku=2, kc=64, mc=59, nc=24, loop_order="grid2d_col", pm=1, pn=2, pk=1, grid_2d=True, pack_a="none", pack_b="per_worker_panel")),
        ("nh1_f64", gnr, Problem(17, 13, 33, DType.F64), Schedule(engine="simd", compute_dtype=DType.F64, mr=4, nr_full_vecs=1, nr_half_vecs=1, ku=2, kc=33, mc=17, nc=12, loop_order="nc_kc_mc", pm=1, pn=1, pk=1, pack_a="none", pack_b="per_worker_panel")),
        ("nv0_nh1_f32", gnr, Problem(17, 8, 33, DType.F32), Schedule(engine="simd", compute_dtype=DType.F32, mr=4, nr_full_vecs=0, nr_half_vecs=1, ku=2, kc=33, mc=17, nc=8, loop_order="nc_kc_mc", pm=1, pn=1, pk=1, pack_a="none", pack_b="per_worker_panel")),
        ("kc_mc_nc_pfb", hsw, Problem(37, 45, 70, DType.F64), Schedule(engine="simd", compute_dtype=DType.F64, mr=4, nr_full_vecs=3, nr_half_vecs=0, ku=2, kc=32, mc=37, nc=24, loop_order="kc_mc_nc", pm=1, pn=2, pk=1, pack_a="none", pack_b="none", sw_prefetch_b=True)),
        ("grid2d_bf16_kcltk", hsw, Problem(37, 29, 70, DType.BF16), Schedule(engine="simd", compute_dtype=DType.F32, mr=4, nr_full_vecs=2, nr_half_vecs=0, ku=2, kc=32, mc=16, nc=16, loop_order="grid2d_rowblock", pm=1, pn=2, pk=1, grid_2d=True, pack_a="per_worker", pack_b="per_worker_group")),
        ("packed_pw_a_odd_m_kc", hsw, Problem(65, 63, 70, DType.F64), Schedule(engine="simd", compute_dtype=DType.F64, mr=4, nr_full_vecs=3, nr_half_vecs=0, ku=2, kc=32, mc=32, nc=24, loop_order="nc_kc_mc", pm=1, pn=2, pk=1, pack_a="per_worker", pack_b="per_worker_panel")),
        ("amx_bf16_fb", gnr, Problem(64, 64, 64, DType.BF16), Schedule(engine="amx", compute_dtype=DType.BF16, mr=32, nr_full_vecs=2, nr_half_vecs=0, ku=1, kc=64, mc=32, nc=64, loop_order="nc_kc_mc", pm=2, pn=1, pk=1, pack_a="none", pack_b="per_worker_group")),
        ("amx_f16_fb", gnr, Problem(64, 64, 64, DType.F16), Schedule(engine="amx", compute_dtype=DType.F16, mr=16, nr_full_vecs=1, nr_half_vecs=0, ku=1, kc=32, mc=16, nc=16, loop_order="mc_kc_nc", pm=1, pn=2, pk=1, pack_a="per_worker", pack_b="per_worker_panel")),
        ("amx_f32_fast_fb", gnr, Problem(64, 64, 64, DType.F32, allow_fast=True), Schedule(engine="amx", compute_dtype=DType.BF16, mr=32, nr_full_vecs=2, nr_half_vecs=0, ku=1, kc=32, mc=32, nc=64, loop_order="grid2d_rowblock", pm=1, pn=2, pk=1, grid_2d=True, pack_a="widen_per_worker", pack_b="per_worker_group")),
        ("mc_blk_a_none", hsw, Problem(69, 77, 131, DType.F64), Schedule(engine="simd", compute_dtype=DType.F64, mr=4, nr_full_vecs=3, ku=2, kc=64, mc=16, nc=48, loop_order="nc_kc_mc", pm=1, pn=2, pk=1, pack_a="none", pack_b="per_worker_panel", sweep_order="b_panel_major")),
        ("mc_blk_a_pw", hsw, Problem(65, 73, 130, DType.F64), Schedule(engine="simd", compute_dtype=DType.F64, mr=4, nr_full_vecs=3, ku=2, kc=64, mc=16, nc=48, loop_order="nc_kc_mc", pm=1, pn=2, pk=1, pack_a="per_worker", pack_b="per_worker_panel", sweep_order="b_panel_major")),
        ("mc_pa_a_major_f64", hsw, Problem(69, 77, 131, DType.F64), Schedule(engine="simd", compute_dtype=DType.F64, mr=4, nr_full_vecs=3, ku=2, kc=64, mc=16, nc=48, loop_order="nc_kc_mc", pn=2, pack_a="per_worker", pack_b="per_worker_panel", sweep_order="a_panel_major", sw_prefetch_b=False)),
        ("mc_pa_a_major_pf_f32", hsw, Problem(73, 81, 135, DType.F32), Schedule(engine="simd", compute_dtype=DType.F32, mr=4, nr_full_vecs=3, ku=2, kc=64, mc=16, nc=48, loop_order="nc_kc_mc", pn=2, pack_a="per_worker", pack_b="per_worker_panel", sweep_order="a_panel_major", sw_prefetch_b=True)),
        ("mc_pa_b_major_pf_f64", hsw, Problem(65, 73, 130, DType.F64), Schedule(engine="simd", compute_dtype=DType.F64, mr=4, nr_full_vecs=3, ku=2, kc=64, mc=16, nc=48, loop_order="nc_kc_mc", pn=2, pack_a="per_worker", pack_b="per_worker_panel", sweep_order="b_panel_major", sw_prefetch_b=True)),
        ("mc_pa_widen_f16", hsw, Problem(67, 75, 129, DType.F16), Schedule(engine="simd", compute_dtype=DType.F32, mr=4, nr_full_vecs=3, ku=2, kc=64, mc=16, nc=48, loop_order="nc_kc_mc", pn=2, pack_a="widen_per_worker", pack_b="per_worker_panel", sweep_order="a_panel_major", sw_prefetch_b=False, stage_c_f32=True)),
        ("gemv_f32_nopf", gnr, Problem(1, 257, 129, DType.F32), Schedule(engine="simd", compute_dtype=DType.F32, mr=1, nr_full_vecs=4, ku=4, kc=32, mc=1, nc=128, loop_order="kc_mc_nc", pn=2, pack_a="none", pack_b="none", sw_prefetch_b=False)),
        ("gemv_f32_pf", gnr, Problem(1, 257, 129, DType.F32), Schedule(engine="simd", compute_dtype=DType.F32, mr=1, nr_full_vecs=4, ku=4, kc=32, mc=1, nc=128, loop_order="kc_mc_nc", pn=2, pack_a="none", pack_b="none", sw_prefetch_b=True)),
        ("gemv_f32_ksplit", gnr, Problem(1, 257, 129, DType.F32), Schedule(engine="simd", compute_dtype=DType.F32, mr=1, nr_full_vecs=4, ku=4, kc=64, mc=1, nc=257, loop_order="kc_mc_nc", pn=1, pk=2, pack_a="none", pack_b="none")),
        ("gemv_f32_short_k", gnr, Problem(1, 257, 7, DType.F32), Schedule(engine="simd", compute_dtype=DType.F32, mr=1, nr_full_vecs=4, ku=4, kc=7, mc=1, nc=128, loop_order="kc_mc_nc", pn=2, pack_a="none", pack_b="none", sw_prefetch_b=False)),
        ("gemv_bf16_stage_c", gnr, Problem(1, 131, 97, DType.BF16), Schedule(engine="simd", compute_dtype=DType.F32, mr=1, nr_full_vecs=4, ku=4, kc=32, mc=1, nc=128, loop_order="kc_mc_nc", pn=2, pack_a="none", pack_b="none", sw_prefetch_b=False)),
        ("msplit_kcmcnc_f32_none", gnr, Problem(65, 24, 160, DType.F32), Schedule(engine="simd", compute_dtype=DType.F32, mr=10, nr_full_vecs=1, nr_half_vecs=1, ku=2, kc=64, mc=65, nc=24, loop_order="kc_mc_nc", pm=2, pn=1, pk=1, pack_a="none", pack_b="none")),
        ("msplit_kcmcnc_f32_sharedb", gnr, Problem(65, 24, 160, DType.F32), Schedule(engine="simd", compute_dtype=DType.F32, mr=10, nr_full_vecs=1, nr_half_vecs=1, ku=2, kc=64, mc=65, nc=24, loop_order="kc_mc_nc", pm=2, pn=1, pk=1, pack_a="none", pack_b="shared_all")),
        ("msplit_kcmcnc_f16_stagec", gnr, Problem(65, 24, 160, DType.F16), Schedule(engine="simd", compute_dtype=DType.F32, mr=8, nr_full_vecs=1, nr_half_vecs=1, ku=2, kc=64, mc=65, nc=24, loop_order="kc_mc_nc", pm=2, pn=1, pk=1, pack_a="none", pack_b="none", stage_c_f32=True)),
        ("rowdot_serial_t_f32", gnr, Problem(67, 2, 135, DType.F32), Schedule(engine="simd", compute_dtype=DType.F32, vec_axis="k", mr=4, nr_full_vecs=2, ku=2, kc=135, mc=4, nc=2, loop_order="mc_kc_nc", pm=2, pn=1, pk=1, pack_a="none", pack_b="transpose_cols")),
        ("pack_a_f16_even_mr", gnr, Problem(67, 65, 73, DType.F16), Schedule(engine="simd", compute_dtype=DType.F32, mr=6, nr_full_vecs=2, ku=2, kc=32, mc=67, nc=32, loop_order="nc_kc_mc", pn=2, pack_a="per_worker", pack_b="per_worker_panel", stage_c_f32=True)),
        ("kcmcnc_f64_bpf_row_ahead", gnr, Problem(65, 63, 131, DType.F64), Schedule(engine="simd", compute_dtype=DType.F64, mr=4, nr_full_vecs=3, ku=2, kc=64, mc=65, nc=24, loop_order="kc_mc_nc", pn=2, pack_a="none", pack_b="none", sw_prefetch_b=True)),
    ]
    assert len(cases) == 48
    for label, hw, prob, sched in cases:
        assert can_emit(hw, prob, sched), label

    stdout = _build_and_run_mojo(tmp_path, "codegen_test", emit_test_file(cases))
    for label, _, _, _ in cases:
        assert f"PASS {label}" in stdout
    assert "ALL CODEGEN TESTS PASSED" in stdout
    assert "FAIL" not in stdout


def test_codegen_bugfix_guards_and_emissions() -> None:
    """Verify tightened can_emit guards, BPF, _needs_c_stage, _compute_pfl, and AMX/bench emissions."""
    from solver.codegen import (
        BenchSpec,
        _compute_pfl,
        _needs_c_stage,
        can_emit,
        emit_adaptive_kernel,
        emit_bench_file,
        emit_kernel_fn,
        emit_tournament_file,
    )

    hsw = haswell_2c()
    gnr = granite_rapids_4c()

    # nc_kc_mc pk > 1 guards
    assert not can_emit(hsw, Problem(64, 64, 128, DType.F64), Schedule(engine="simd", compute_dtype=DType.F64, mr=4, nr_full_vecs=2, kc=64, mc=64, nc=16, loop_order="nc_kc_mc", pm=1, pn=2, pk=2, pack_a="none", pack_b="per_worker_panel"))
    assert not can_emit(hsw, Problem(64, 64, 128, DType.F64), Schedule(engine="simd", compute_dtype=DType.F64, mr=4, nr_full_vecs=2, kc=64, mc=64, nc=32, loop_order="nc_kc_mc", pm=1, pn=1, pk=2, sweep_order="b_panel_major", pack_a="none", pack_b="per_worker_panel"))
    assert not can_emit(hsw, Problem(64, 64, 128, DType.F64), Schedule(engine="simd", compute_dtype=DType.F64, mr=4, nr_full_vecs=2, kc=64, mc=64, nc=16, loop_order="nc_kc_mc", pm=1, pn=1, pk=2, sw_prefetch_b=True, pack_a="none", pack_b="per_worker_panel"))
    # kc_mc_nc pk > 1 and pn > 1 rejected
    assert not can_emit(gnr, Problem(64, 64, 256, DType.F64), Schedule(engine="simd", compute_dtype=DType.F64, mr=4, nr_full_vecs=2, kc=64, mc=64, nc=32, loop_order="kc_mc_nc", pm=1, pn=2, pk=2, pack_a="none", pack_b="none"))
    # AMX tile shape bounds
    assert not can_emit(gnr, Problem(64, 64, 64, DType.BF16), Schedule(engine="amx", compute_dtype=DType.BF16, mr=24, nr_full_vecs=2, kc=64, mc=24, nc=32, loop_order="nc_kc_mc", pm=2, pn=1, pk=1, pack_a="none", pack_b="per_worker_group"))
    assert not can_emit(gnr, Problem(64, 64, 64, DType.BF16), Schedule(engine="amx", compute_dtype=DType.BF16, mr=16, nr_full_vecs=3, kc=64, mc=16, nc=48, loop_order="nc_kc_mc", pm=2, pn=1, pk=1, pack_a="none", pack_b="per_worker_group"))

    # _needs_c_stage on grid2d_* when kc < k and sdt != cdt
    p_bf16 = Problem(64, 64, 128, DType.BF16)
    s_g2d_col = Schedule(engine="simd", compute_dtype=DType.F32, mr=4, nr_full_vecs=2, kc=32, mc=64, nc=16, loop_order="grid2d_col", pm=1, pn=2, pk=1, grid_2d=True, pack_a="none", pack_b="per_worker_panel")
    s_g2d_rb = Schedule(engine="simd", compute_dtype=DType.F32, mr=4, nr_full_vecs=2, kc=32, mc=16, nc=32, loop_order="grid2d_rowblock", pm=1, pn=2, pk=1, grid_2d=True, pack_a="none", pack_b="per_worker_group")
    assert _needs_c_stage(p_bf16, s_g2d_col)
    assert _needs_c_stage(p_bf16, s_g2d_rb)

    # _compute_pfl returns 0 when sdt != cdt
    s_widen_pf = Schedule(engine="simd", compute_dtype=DType.F32, mr=4, nr_full_vecs=2, kc=64, mc=64, nc=32, loop_order="nc_kc_mc", pm=1, pn=2, pk=1, pack_a="none", pack_b="per_worker_panel", sw_prefetch_b=True)
    assert _compute_pfl(hsw, p_bf16, s_widen_pf) == 0

    # _emit_kc_mc_nc BPF >= 4 when sw_prefetch_b=True
    p_f64 = Problem(64, 64, 128, DType.F64)
    s_kcmcnc_pf = Schedule(engine="simd", compute_dtype=DType.F64, mr=4, nr_full_vecs=3, kc=64, mc=64, nc=24, loop_order="kc_mc_nc", pm=1, pn=2, pk=1, pack_a="none", pack_b="none", sw_prefetch_b=True)
    kcmcnc_src = emit_kernel_fn(hsw, p_f64, s_kcmcnc_pf, "k_pf")
    assert "comptime BPF = 4" in kcmcnc_src

    # AMX emissions: amx_usable (no syscall), amx-fp16 gate, no uint16 float-to-int cast, TM=1/TN=1
    s_amx_f16 = Schedule(engine="amx", compute_dtype=DType.F16, mr=16, nr_full_vecs=1, nr_half_vecs=0, ku=1, kc=32, mc=16, nc=16, loop_order="mc_kc_nc", pm=1, pn=2, pk=1, pack_a="per_worker", pack_b="per_worker_panel")
    amx_f16_src = emit_kernel_fn(gnr, Problem(64, 64, 64, DType.F16), s_amx_f16, "k_amx16")
    assert "amx_usable[CDT]()" in amx_f16_src
    assert "syscall" not in amx_f16_src
    assert "amx-fp16" in amx_f16_src
    assert ".cast[DType.uint16]()" not in amx_f16_src
    assert "comptime TM = 1" in amx_f16_src and "comptime TN = 1" in amx_f16_src

    # Bench & tournament harnesses include verification and Mojo 1.4.0 string check
    s0 = Schedule(engine="simd", compute_dtype=DType.F64, mr=4, nr_full_vecs=3, kc=64, mc=64, nc=24, loop_order="nc_kc_mc", pm=1, pn=2, pk=1, pack_a="none", pack_b="per_worker_panel")
    s1 = s_kcmcnc_pf
    b_src = emit_bench_file([BenchSpec("s0", hsw, p_f64, s0)], epochs=1, runs=2)
    t_src = emit_tournament_file(hsw, p_f64, [BenchSpec("s0", hsw, p_f64, s0), BenchSpec("s1", hsw, p_f64, s1)], epochs=1, runs=2)
    assert "_verify_match(" in b_src
    assert "only in String(" in b_src
    assert "_verify_match(" in t_src

    # Adaptive kernel warms both safe and fast before timing calls 2 and 3
    a_src = emit_adaptive_kernel(hsw, p_f64, s0, s1, "adap_k")
    assert "if self.calls == 0:" in a_src
    assert "if self.calls == 1:" in a_src
    assert "if self.calls == 2:" in a_src
    assert "if self.calls == 3:" in a_src


def test_generate_candidates_forwards_warm_inputs() -> None:
    """generate_candidates passes warm_inputs through to compute_lower_bound."""
    hw = haswell_2c()
    prob = Problem(1, 1024, 1024, DType.F64)
    warm_lbs = [lb for lb, _ in generate_candidates(hw, prob, warm_inputs=True)]
    cold_lbs = [lb for lb, _ in generate_candidates(hw, prob, warm_inputs=False)]
    assert min(cold_lbs) > min(warm_lbs)


def test_autotune_raises_on_missing_candidate_row(monkeypatch: pytest.MonkeyPatch) -> None:
    """measure_candidates raises RuntimeError when a candidate BENCH row is missing."""
    from types import SimpleNamespace

    from solver.autotune import measure_candidates
    from solver.cost_model import evaluate
    from solver.optimize import CandidateResult

    hw = haswell_2c()
    prob = Problem(64, 64, 64, DType.F64)
    s0 = Schedule(engine="simd", compute_dtype=DType.F64, mr=4, nr_full_vecs=3, kc=64, mc=64, nc=24, loop_order="nc_kc_mc", pm=1, pn=2, pk=1, pack_a="none", pack_b="per_worker_panel")
    s1 = Schedule(engine="simd", compute_dtype=DType.F64, mr=4, nr_full_vecs=3, kc=64, mc=64, nc=24, loop_order="kc_mc_nc", pm=1, pn=2, pk=1, pack_a="none", pack_b="none")
    cands = [
        CandidateResult(schedule=s0, cost=evaluate(hw, prob, s0), kernel_name="packed_gemm"),
        CandidateResult(schedule=s1, cost=evaluate(hw, prob, s1), kernel_name="nopack_gemm"),
    ]

    def fake_run(cmd, cwd=None, check=False, capture_output=False, text=False):
        if "build" in cmd:
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        return SimpleNamespace(
            returncode=0,
            stdout="BENCH s0 gen=50.0 disp=50.0 ratio=1.0 sd=0.01 tie rSOL=80.0 achSOL=82.0 pred=50.0 err=0.0 rel=1.0 rel_sd=0.01\n",
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="missing benchmark rows"):
        measure_candidates(hw, prob, cands, epochs=1, runs=1, mojo_bin="mojo")


def test_f64_cost_model_regressions() -> None:
    """Verify AVX-512 spill penalty, slab L2 eviction, emitted dedup, and clean baseline anchoring."""
    from dataclasses import replace

    from solver.codegen import can_emit
    from solver.cost_model import _simd_step_cycles, evaluate
    from solver.optimize import _emitted_equiv_key, select_diverse_shortlist, solve

    gnr = granite_rapids_4c()
    gnr_vm = replace(gnr, host=replace(gnr.host, is_virtualized=True))
    sq512 = Problem(512, 512, 512, DType.F64)

    s_ku2 = Schedule(
        engine="simd",
        compute_dtype=DType.F64,
        mr=6,
        nr_full_vecs=4,
        ku=2,
        kc=256,
        mc=512,
        nc=32,
        loop_order="nc_kc_mc",
        pn=4,
        pack_a="none",
        pack_b="per_worker_panel",
    )
    s_ku4 = replace(s_ku2, ku=4)
    assert _simd_step_cycles(gnr, sq512, s_ku4, 6, 4, 0, False, False) > _simd_step_cycles(
        gnr, sq512, s_ku2, 6, 4, 0, False, False
    )
    assert evaluate(gnr, sq512, s_ku4).gflops < evaluate(gnr, sq512, s_ku2).gflops

    dn_prob = Problem(512, 2048, 11008, DType.F64)
    s_giant_slab = Schedule(
        engine="simd",
        compute_dtype=DType.F64,
        mr=6,
        nr_full_vecs=4,
        ku=2,
        kc=4096,
        mc=512,
        nc=256,
        loop_order="nc_kc_mc",
        pn=4,
        pack_a="none",
        pack_b="per_worker_panel",
        sweep_order="b_panel_major",
    )
    s_l2_slab = replace(s_giant_slab, kc=2048, nc=64, sweep_order="a_panel_major")
    c_giant = evaluate(gnr, dn_prob, s_giant_slab)
    c_l2 = evaluate(gnr, dn_prob, s_l2_slab)
    assert c_giant.q_l3_bytes > c_l2.q_l3_bytes
    assert c_giant.gflops < c_l2.gflops

    up_prob = Problem(512, 11008, 2048, DType.F64)
    sl = select_diverse_shortlist(gnr_vm, up_prob, k=6, allow_amx=False, filter_fn=can_emit)
    best_res = solve(gnr_vm, up_prob, allow_amx=False, filter_fn=can_emit)
    assert len(sl) == 6
    assert sl[0].schedule == best_res.best.schedule
    assert len({_emitted_equiv_key(up_prob, c.schedule) for c in sl}) == len(sl)
    assert any(
        c.schedule.engine == "simd"
        and c.schedule.loop_order == "nc_kc_mc"
        and c.schedule.pack_a == "none"
        and not c.schedule.sw_prefetch_b
        for c in sl
    )


def test_simd_5x5_4x6_and_mc_blocking_mojo_execution() -> None:
    """Verify 5x5/4x6 AVX-512 canonical tiles and MC-blocked b_panel_major emission."""
    from solver.codegen import emit_kernel_fn
    from solver.optimize import _simd_tiles

    gnr = granite_rapids_4c()
    tiles = _simd_tiles(gnr, Problem(512, 512, 512, DType.F64), DType.F64, False)
    assert ("n", 5, 5, 0, 2) in tiles
    assert ("n", 4, 6, 0, 2) in tiles
    assert ("n", 6, 4, 0, 4) not in tiles

    mc_gnr_src = emit_kernel_fn(
        gnr,
        Problem(512, 512, 512, DType.F64),
        Schedule(
            engine="simd",
            compute_dtype=DType.F64,
            mr=5,
            nr_full_vecs=5,
            ku=2,
            kc=256,
            mc=120,
            nc=80,
            loop_order="nc_kc_mc",
            pn=4,
            pack_a="none",
            pack_b="per_worker_panel",
            sweep_order="b_panel_major",
        ),
        "k_5x5_mc",
    )
    assert "comptime MR = 5" in mc_gnr_src
    assert "comptime NV = 5" in mc_gnr_src
    assert "comptime PANEL_PAD = 64 // ES_CDT" in mc_gnr_src
    assert "comptime MC_BLK = 120" in mc_gnr_src



def test_amx_rt_helpers_mojo_execution(tmp_path: Path) -> None:
    """Compile and execute vectorized amx_rt helpers on bf16 and f32 tensors."""
    mojo_src = """from matmul import Matrix
from solver.mojo_rt import (
    Workspace,
    amx_pack_a_block,
    amx_pack_vnni_group,
    amx_pad_a_kstep,
    amx_store_c_pair,
    amx_store_c_tile,
)
from std.memory import stack_allocation


def test_vnni_group() raises:
    var b = Matrix[DType.bfloat16](35, 23)
    for k in range(35):
        for j in range(23):
            b[k, j] = Float32((k * 17 + j) % 29 - 14).cast[DType.bfloat16]()
    var bp = stack_allocation[2 * 1056, BFloat16, alignment=64]()
    for i in range(2 * 1056):
        bp[unsafe_offset=i] = Float32(-1.0).cast[DType.bfloat16]()
    amx_pack_vnni_group[DType.bfloat16, DType.bfloat16](
        b.data.unsafe_ptr().as_imm(), 23, 35, bp, 0, 23, 0, 64, 1056, 2
    )
    for k2 in range(32):
        for col in range(32):
            var p = col // 16
            var jloc = col % 16
            var got_ev = Float32(bp[unsafe_offset = p * 1056 + k2 * 32 + 2 * jloc])
            var got_od = Float32(bp[unsafe_offset = p * 1056 + k2 * 32 + 2 * jloc + 1])
            var exp_ev = Float32(b[2 * k2, col]) if (2 * k2 < 35 and col < 23) else Float32(0)
            var exp_od = Float32(b[2 * k2 + 1, col]) if (2 * k2 + 1 < 35 and col < 23) else Float32(0)
            if got_ev != exp_ev or got_od != exp_od:
                raise Error("vnni mismatch at k2=" + String(k2) + " col=" + String(col))


    var b_f32 = Matrix[DType.float32](35, 23)
    for k in range(35):
        for j in range(23):
            b_f32[k, j] = Float32((k * 13 + j) % 23 - 11) * Float32(0.5)
    for i in range(2 * 1056):
        bp[unsafe_offset=i] = Float32(-1.0).cast[DType.bfloat16]()
    amx_pack_vnni_group[DType.float32, DType.bfloat16](
        b_f32.data.unsafe_ptr().as_imm(), 23, 35, bp, 0, 23, 0, 64, 1056, 2
    )
    for k2 in range(32):
        for col in range(32):
            var p = col // 16
            var jloc = col % 16
            var got_ev = Float32(bp[unsafe_offset = p * 1056 + k2 * 32 + 2 * jloc])
            var got_od = Float32(bp[unsafe_offset = p * 1056 + k2 * 32 + 2 * jloc + 1])
            var exp_ev = Float32(b_f32[2 * k2, col].cast[DType.bfloat16]()) if (2 * k2 < 35 and col < 23) else Float32(0)
            var exp_od = Float32(b_f32[2 * k2 + 1, col].cast[DType.bfloat16]()) if (2 * k2 + 1 < 35 and col < 23) else Float32(0)
            if got_ev != exp_ev or got_od != exp_od:
                raise Error("f32 vnni mismatch at k2=" + String(k2) + " col=" + String(col))


def test_c_stores() raises:
    var c = Matrix[DType.bfloat16](20, 40)
    for i in range(20):
        for j in range(40):
            c[i, j] = Float32(-9.0).cast[DType.bfloat16]()
    var pair_buf = stack_allocation[512, Float32, alignment=64]()
    for r in range(16):
        for j in range(16):
            pair_buf[unsafe_offset = r * 16 + j] = Float32(r * 10 + j) * Float32(0.125)
            pair_buf[unsafe_offset = 256 + r * 16 + j] = Float32(r * 10 + 16 + j) * Float32(0.125)
    amx_store_c_pair[DType.bfloat16](c.data.unsafe_ptr(), pair_buf, 1, 2, 40, 10)
    for r in range(10):
        for j in range(32):
            var exp = (Float32(r * 10 + j) * Float32(0.125)).cast[DType.bfloat16]()
            if c[1 + r, 2 + j] != exp:
                raise Error("store pair mismatch")
    if Float32(c[1, 34]) != Float32(-9.0):
        raise Error("store pair overwrote neighbor")

    var tile_buf = stack_allocation[256, Float32, alignment=64]()
    for r in range(16):
        for j in range(16):
            tile_buf[unsafe_offset = r * 16 + j] = Float32(r * 20 + j + 1)
    for cols in [16, 11, 6, 3]:
        var cf = Matrix[DType.float32](6, 20)
        for i in range(6):
            for j in range(20):
                cf[i, j] = Float32(-77.0)
        amx_store_c_tile[DType.float32](cf.data.unsafe_ptr(), tile_buf, 1, 1, 20, 4, cols)
        for r in range(4):
            for j in range(cols):
                if cf[1 + r, 1 + j] != Float32(r * 20 + j + 1):
                    raise Error("tile store mismatch cols=" + String(cols))
            if cf[1 + r, 1 + cols] != Float32(-77.0):
                raise Error("tile store clobbered cols=" + String(cols))


def test_a_pack_and_pad() raises:
    var a = Matrix[DType.bfloat16](19, 40)
    for i in range(19):
        for p in range(40):
            a[i, p] = Float32((i * 11 + p) % 19 - 9).cast[DType.bfloat16]()
    var apad = stack_allocation[32 * 32, BFloat16, alignment=64]()
    amx_pad_a_kstep[DType.bfloat16, DType.bfloat16](a.data.unsafe_ptr().as_imm(), 40, 2, 19, 7, 21, 32, apad)
    for r in range(32):
        for p in range(32):
            var exp = a[2 + r, 19 + p] if (r < 7 and p < 21) else BFloat16(0)
            if apad[unsafe_offset = r * 32 + p] != exp:
                raise Error("pad_a mismatch")

    var a_buf = stack_allocation[2 * 2 * 512, BFloat16, alignment=64]()
    amx_pack_a_block[DType.bfloat16, DType.bfloat16, TM=2](
        a.data.unsafe_ptr().as_imm(), 40, 0, 0, 19, 40, 2, a_buf
    )
    for s in range(2):
        for tm_i in range(2):
            for r in range(16):
                for p in range(32):
                    var ar = tm_i * 16 + r
                    var ap = s * 32 + p
                    var exp = a[ar, ap] if (ar < 19 and ap < 40) else BFloat16(0)
                    var got = a_buf[unsafe_offset = (s * 2 + tm_i) * 512 + r * 32 + p]
                    if got != exp:
                        raise Error("pack_a_block mismatch")

    var a_long = Matrix[DType.bfloat16](19, 75)
    for i in range(19):
        for p in range(75):
            a_long[i, p] = Float32((i * 7 + p) % 29 - 14).cast[DType.bfloat16]()
    var a_long_buf = stack_allocation[3 * 2 * 512, BFloat16, alignment=64]()
    amx_pack_a_block[DType.bfloat16, DType.bfloat16, TM=2](
        a_long.data.unsafe_ptr().as_imm(), 75, 0, 0, 19, 75, 3, a_long_buf
    )
    for s in range(3):
        for tm_i in range(2):
            for r in range(16):
                for p in range(32):
                    var ar = tm_i * 16 + r
                    var ap = s * 32 + p
                    var exp = a_long[ar, ap] if (ar < 19 and ap < 75) else BFloat16(0)
                    var got = a_long_buf[unsafe_offset = (s * 2 + tm_i) * 512 + r * 32 + p]
                    if got != exp:
                        raise Error("pack_a_block long bf16 mismatch")

    var a_f32 = Matrix[DType.float32](19, 75)
    for i in range(19):
        for p in range(75):
            a_f32[i, p] = Float32((i * 5 + p) % 31 - 15) * Float32(0.25)
    amx_pack_a_block[DType.float32, DType.bfloat16, TM=2](
        a_f32.data.unsafe_ptr().as_imm(), 75, 0, 0, 19, 75, 3, a_long_buf
    )
    for s in range(3):
        for tm_i in range(2):
            for r in range(16):
                for p in range(32):
                    var ar = tm_i * 16 + r
                    var ap = s * 32 + p
                    var exp = a_f32[ar, ap].cast[DType.bfloat16]() if (ar < 19 and ap < 75) else BFloat16(0)
                    var got = a_long_buf[unsafe_offset = (s * 2 + tm_i) * 512 + r * 32 + p]
                    if got != exp:
                        raise Error("pack_a_block long f32 mismatch")


def main() raises:
    test_vnni_group()
    test_c_stores()
    test_a_pack_and_pad()
    print("AMX_RT_OK")
"""
    stdout = _build_and_run_mojo(tmp_path, "amx_rt_test", mojo_src)
    assert "AMX_RT_OK" in stdout


def test_amx_codegen_and_cost_model_improvements() -> None:
    """Verify AMX allcore clock scaling, sub-page L1 conflicts, sub-tile pruning, and vectorized codegen."""
    from dataclasses import replace

    from solver.codegen import emit_kernel_fn
    from solver.cost_model import evaluate
    from solver.lower_bound import compute_achievable_sol, compute_lower_bound
    from solver.optimize import _amx_kc_candidates, _gen_amx_candidates

    gnr = granite_rapids_4c()
    assert gnr.amx is not None
    gnr_throttled = replace(gnr, amx=replace(gnr.amx, allcore_ghz=1.65))
    prob_amx = Problem(1024, 1024, 1024, DType.BF16)
    s_amx = Schedule(
        engine="amx",
        compute_dtype=DType.BF16,
        mr=32,
        nr_full_vecs=2,
        ku=1,
        kc=1024,
        mc=32,
        nc=256,
        loop_order="grid2d_rowblock",
        pn=4,
        grid_2d=True,
        pack_a="none",
        pack_b="per_worker_group",
        sw_prefetch_a=False,
    )
    c_base = evaluate(gnr, prob_amx, s_amx)
    c_throt = evaluate(gnr_throttled, prob_amx, s_amx)
    assert c_throt.total_ns > c_base.total_ns
    lb = compute_lower_bound(gnr_throttled, prob_amx, engine="amx", compute_dtype=DType.BF16)
    ach = compute_achievable_sol(gnr_throttled, prob_amx, engine="amx", compute_dtype=DType.BF16)
    assert ach.achievable_gflops <= lb.sol_gflops

    c_pfa = evaluate(gnr, prob_amx, replace(s_amx, sw_prefetch_a=True))
    assert c_pfa.total_ns > c_base.total_ns

    c_pow2 = evaluate(gnr, Problem(1024, 1024, 1024, DType.BF16), replace(s_amx, kc=1024))
    c_nonpow2 = evaluate(gnr, Problem(1024, 1024, 1056, DType.BF16), replace(s_amx, kc=1056))
    assert c_pow2.gflops < c_nonpow2.gflops

    assert 256 in _amx_kc_candidates(gnr, 2048, 64)

    lb_512 = compute_lower_bound(gnr, Problem(512, 512, 512, DType.BF16), engine="amx")
    cands_512 = [s for _, s in _gen_amx_candidates(gnr, Problem(512, 512, 512, DType.BF16), DType.BF16, lb_512, [(1, 4, 1, False)])]
    assert all((s.mr, s.nr_full_vecs) == (32, 2) for s in cands_512)
    assert all(not s.sw_prefetch_a for s in cands_512)

    lb_edge = compute_lower_bound(gnr, Problem(490, 490, 512, DType.BF16), engine="amx")
    cands_edge = [s for _, s in _gen_amx_candidates(gnr, Problem(490, 490, 512, DType.BF16), DType.BF16, lb_edge, [(1, 4, 1, False)])]
    assert any((s.mr, s.nr_full_vecs) == (32, 1) for s in cands_edge)
    assert any((s.mr, s.nr_full_vecs) == (16, 2) for s in cands_edge)

    amx_src = emit_kernel_fn(
        gnr,
        Problem(1024, 1024, 4096, DType.BF16),
        replace(s_amx, kc=1024, nc=64),
        "k_amx_opt",
    )
    assert "amx_gemm_core[" in amx_src
    assert "comptime B_STREAM_T1 = True" in amx_src
    amx_rt = (REPO_ROOT / "solver/mojo_rt/amx_rt.mojo").read_text(encoding="utf-8")
    for token in ("amx_pack_vnni_group", "amx_store_c_pair", "amx_pf_c", "panel_elems", "s + 1", "stage_w"):
        assert token in amx_rt
    assert "to_data_cache()](arow" not in amx_rt
    assert "dst_c[unsafe_offset = r * n + j]" not in amx_rt


def test_batch_autotune_and_skip_sol_probe(tmp_path: Path) -> None:
    """Verify calibrated SOL bypasses runtime probe and select_kernels_batch tunes multiple shapes."""
    from solver.autotune import WisdomCache, select_kernels_batch
    from solver.codegen import BenchSpec, calibrated_sol_tuple, emit_tournament_file
    from solver.optimize import select_diverse_shortlist

    hsw = haswell_2c()
    p0 = Problem(32, 32, 32, DType.F64)
    p1 = Problem(48, 48, 48, DType.F64)
    sl0 = select_diverse_shortlist(hsw, p0, k=2)
    tour_src = emit_tournament_file(
        hsw,
        p0,
        [BenchSpec(name=f"s{i}", hw=hsw, prob=p0, sched=c.schedule) for i, c in enumerate(sl0)],
        epochs=1,
        runs=1,
        calibrated_sol=calibrated_sol_tuple(hsw),
    )
    assert "fma_peak_gflops[" not in tour_src
    assert "l3_read_bw_gbs()" not in tour_src

    cache_path = tmp_path / "batch_wisdom.json"
    cache = WisdomCache(cache_path)
    mojo_bin = _resolve_mojo_bin()
    res1 = select_kernels_batch(
        hsw,
        [p0, p1],
        k=2,
        epochs=1,
        runs=1,
        cache=cache,
        mojo_bin=mojo_bin,
        skip_sol_probe=True,
    )
    assert len(res1) == 2
    assert len(res1[0].measured) >= 1 and len(res1[1].measured) >= 1
    assert cache_path.exists()

    res2 = select_kernels_batch(
        hsw,
        [p0, p1],
        k=2,
        epochs=1,
        runs=1,
        cache=WisdomCache(cache_path),
        mojo_bin=mojo_bin,
        skip_sol_probe=True,
    )
    assert len(res2) == 2
    assert res2[0].picked.schedule == res1[0].picked.schedule
    assert res2[1].picked.schedule == res1[1].picked.schedule
    assert res2[0].measured == () and res2[1].measured == ()


def _calibrated_gnr_hw() -> HardwareSpec:
    from solver.hardware import AmxSpec, CacheLevel, HostProfile, SyncSpec, TlbSpec

    return HardwareSpec(
        name="calibrated_gnr_4c",
        cores=4,
        ghz=3.485,
        vec_regs=32,
        vec_bytes=64,
        fma_units=2.0,
        fma_latency=3.878,
        load_ports=3.0,
        store_ports=2.0,
        half_vec_fma_cost=0.5,
        widen_scalar_alu_cost=1.0,
        widen_vec_alu_cost=0.5,
        has_avx512_fp16=True,
        l1=CacheLevel("L1", 49152, 12, 64, False, 128.0, 512.0, 5.0, 1.5, 24, knee_frac=0.85),
        l2=CacheLevel("L2", 2097152, 16, 64, False, 50.0, 200.0, 14.0, 1.5, 24, knee_frac=0.705),
        l3=CacheLevel(
            "L3", 334845907, 16, 64, True, 8.64, 30.3, 55.0, 2.0, 16,
            hop_cycles=19.05, hop_line_cycles=10.56, hop_cycles_1t=37.61, hop_line_cycles_1t=4.64,
        ),
        dram=CacheLevel(
            "DRAM", 68719476736, 1, 64, True, 5.0, 18.18, 210.0, 2.0, 12,
            hop_cycles=20.53, hop_line_cycles=22.19, hop_cycles_1t=33.67, hop_line_cycles_1t=17.39,
        ),
        tlb=TlbSpec(4096, 64, 1536, 6.59, 31.98),
        sync=SyncSpec(585.0, 55664.0, 438.75, 6500.0),
        amx=AmxSpec(
            8, 16, 16, 64, 17.87, 288.1, 89.0, 109.3, 200.0, 1.7, True, True,
            store_narrow_cy=297.8, pack_b_cy_per_line=4.5, allcore_ghz=3.442,
        ),
        tile_efficiency=0.9266,
        tile_efficiency_f32=0.9355,
        tile_call_oh_cy=21.31,
        coherency_handoff_bpc=8.01,
        host=HostProfile(is_virtualized=True, cpu_vendor="GenuineIntel", cpu_signature=0xA06D1),
    )


def test_gnr_live_cost_model_fixes() -> None:
    """Verify calibrated GNR fixes for AMX prefill pack_a and prefill f64 kc=512 L2 cliff."""
    from solver.cost_model import evaluate
    from solver.schedule import Schedule

    hw = _calibrated_gnr_hw()

    p_bf16 = Problem(96, 11008, 2048, DType.BF16)
    res_bf16 = solve(hw, p_bf16, verify_with_z3=False)
    assert res_bf16.best.schedule.engine == "amx"
    assert res_bf16.best.schedule.pack_a == "none"
    assert res_bf16.best.schedule.kc == 2048

    for lo, g2d, kc, nc in (
        ("nc_kc_mc", False, 2048, 192),
        ("grid2d_rowblock", True, 2048, 192),
        ("grid2d_rowblock", True, 1024, 384),
    ):
        s_none = Schedule(
            engine="amx", compute_dtype=DType.BF16, mr=32, nr_full_vecs=2, ku=1,
            kc=kc, mc=32, nc=nc, loop_order=lo, pm=1, pn=4, pk=1, grid_2d=g2d,
            pack_a="none", pack_b="per_worker_group", stage_c_f32=(kc < 2048),
        )
        s_pack = Schedule(
            engine="amx", compute_dtype=DType.BF16, mr=32, nr_full_vecs=2, ku=1,
            kc=kc, mc=32, nc=nc, loop_order=lo, pm=1, pn=4, pk=1, grid_2d=g2d,
            pack_a="per_worker", pack_b="per_worker_group", stage_c_f32=(kc < 2048),
        )
        assert evaluate(hw, p_bf16, s_none).gflops > evaluate(hw, p_bf16, s_pack).gflops

    p_f64 = Problem(96, 11008, 2048, DType.F64)
    s_256_pw = Schedule(
        compute_dtype=DType.F64, mr=6, nr_full_vecs=4, ku=2, kc=256, mc=96, nc=256,
        loop_order="nc_kc_mc", pm=1, pn=4, pk=1, pack_a="per_worker",
        pack_b="per_worker_panel", sw_prefetch_b=True,
    )
    s_256_np = Schedule(
        compute_dtype=DType.F64, mr=6, nr_full_vecs=4, ku=2, kc=256, mc=96, nc=256,
        loop_order="nc_kc_mc", pm=1, pn=4, pk=1, pack_a="none",
        pack_b="per_worker_panel", sw_prefetch_b=True,
    )
    s_512_pf = Schedule(
        compute_dtype=DType.F64, mr=6, nr_full_vecs=4, ku=2, kc=512, mc=96, nc=256,
        loop_order="nc_kc_mc", pm=1, pn=4, pk=1, pack_a="none",
        pack_b="per_worker_panel", sw_prefetch_b=True,
    )
    s_512_nopf = Schedule(
        compute_dtype=DType.F64, mr=6, nr_full_vecs=4, ku=2, kc=512, mc=96, nc=256,
        loop_order="nc_kc_mc", pm=1, pn=4, pk=1, pack_a="none",
        pack_b="per_worker_panel", sw_prefetch_b=False,
    )
    gf_256_pw = evaluate(hw, p_f64, s_256_pw).gflops
    gf_256_np = evaluate(hw, p_f64, s_256_np).gflops
    gf_512_pf = evaluate(hw, p_f64, s_512_pf).gflops
    gf_512_nopf = evaluate(hw, p_f64, s_512_nopf).gflops
    assert gf_256_pw > gf_256_np
    assert gf_512_pf < 0.7 * gf_256_np
    assert gf_512_nopf < gf_256_np

    s_sq1024 = Schedule(
        compute_dtype=DType.F64, mr=6, nr_full_vecs=4, ku=2, kc=1024, mc=1024, nc=128,
        loop_order="nc_kc_mc", pm=1, pn=4, pk=1, pack_a="none",
        pack_b="per_worker_panel", sw_prefetch_b=True,
    )
    assert evaluate(hw, Problem(1024, 1024, 1024, DType.F64), s_sq1024).gflops > 330.0


def test_gnr_tile_ranking_tlb_and_mc_pack_a() -> None:
    """Verify AVX-512 tile ranking, sub-page TLB behavior, and MC-blocked pack_a ranking."""
    from solver.cost_model import evaluate
    from solver.optimize import _emitted_equiv_key

    hw = _calibrated_gnr_hw()

    p127 = Problem(127, 513, 301, DType.F64)
    best_127 = solve(hw, p127, allow_amx=False, verify_with_z3=False, policy="bare_metal").best.schedule
    assert best_127.mr * (best_127.nr_full_vecs + best_127.nr_half_vecs) >= 24
    s_6x4 = Schedule(
        compute_dtype=DType.F64, mr=6, nr_full_vecs=4, ku=2, kc=301, mc=48, nc=416,
        loop_order="grid2d_rowblock", pm=1, pn=4, pk=1, grid_2d=True,
        pack_a="none", pack_b="per_worker_group",
    )
    s_6x2 = Schedule(
        compute_dtype=DType.F64, mr=6, nr_full_vecs=2, ku=4, kc=301, mc=48, nc=432,
        loop_order="grid2d_rowblock", pm=1, pn=4, pk=1, grid_2d=True,
        pack_a="none", pack_b="per_worker_group",
    )
    assert evaluate(hw, p127, s_6x4).gflops > evaluate(hw, p127, s_6x2).gflops

    p384 = Problem(384, 384, 384, DType.F64)
    best_384 = solve(hw, p384, allow_amx=False, verify_with_z3=False, policy="bare_metal").best.schedule
    assert best_384.pack_b != "none"
    s_384_pk = Schedule(
        compute_dtype=DType.F64, mr=6, nr_full_vecs=4, ku=2, kc=384, mc=384, nc=96,
        loop_order="nc_kc_mc", pm=1, pn=4, pk=1, pack_a="none", pack_b="per_worker_panel",
    )
    s_384_np = Schedule(
        compute_dtype=DType.F64, mr=6, nr_full_vecs=4, ku=2, kc=384, mc=6, nc=384,
        loop_order="mc_kc_nc", pm=4, pn=1, pk=1, pack_a="none", pack_b="none",
    )
    assert evaluate(hw, p384, s_384_pk).gflops > evaluate(hw, p384, s_384_np).gflops

    p256 = Problem(256, 256, 256, DType.F64)
    best_256 = solve(hw, p256, allow_amx=False, verify_with_z3=False, policy="bare_metal").best.schedule
    assert best_256.loop_order == "mc_kc_nc"
    assert best_256.pack_b == "none"

    for prob, kc in ((Problem(2048, 2048, 2048, DType.F32), 512), (Problem(2048, 2048, 2048, DType.F64), 256)):
        s_mc = Schedule(
            compute_dtype=prob.storage_dtype, mr=6, nr_full_vecs=4, ku=2, kc=kc,
            mc=192, nc=512, loop_order="nc_kc_mc", pm=1, pn=4, pk=1,
            pack_a="per_worker", pack_b="per_worker_panel", sweep_order="a_panel_major",
        )
        s_full = Schedule(
            compute_dtype=prob.storage_dtype, mr=6, nr_full_vecs=4, ku=2, kc=kc,
            mc=2048, nc=512, loop_order="nc_kc_mc", pm=1, pn=4, pk=1,
            pack_a="per_worker", pack_b="per_worker_panel", sweep_order="a_panel_major",
        )
        assert evaluate(hw, prob, s_mc).gflops > evaluate(hw, prob, s_full).gflops
        assert _emitted_equiv_key(prob, s_mc) != _emitted_equiv_key(prob, s_full)


def test_mc_pack_a_and_vectorized_pack_a_mojo_execution(tmp_path: Path) -> None:
    """Compile and verify vectorized pack_a_panel across dtypes and MR tile heights."""
    pack_unit_src = """from matmul import Matrix
from solver.mojo_rt import pack_a_panel
from std.memory import stack_allocation


def check_pack[sdtype: DType, pdtype: DType, MR: Int](rows: Int, kc: Int) raises:
    var a = Matrix[sdtype](rows, kc)
    for r in range(rows):
        for p in range(kc):
            a[r, p] = Float32((r * 19 + p * 3) % 29 - 11).cast[sdtype]()
    var dst = stack_allocation[MR * 32, Scalar[pdtype], alignment=64]()
    for i in range(MR * kc):
        dst[unsafe_offset=i] = Scalar[pdtype](-99)
    pack_a_panel[sdtype, pdtype, MR](a.data.unsafe_ptr().as_imm(), kc, dst, rows, kc)
    for p in range(kc):
        for r in range(MR):
            var exp = a[r, p].cast[pdtype]() if r < rows else Scalar[pdtype](0)
            if dst[unsafe_offset = p * MR + r] != exp:
                raise Error("pack_a_panel mismatch")


def main() raises:
    for rows in [4, 2]:
        check_pack[DType.float64, DType.float64, 4](rows, 13)
        check_pack[DType.float32, DType.float32, 4](rows, 13)
        check_pack[DType.float16, DType.float32, 4](rows, 13)
    for rows in [5, 3]:
        check_pack[DType.float64, DType.float64, 5](rows, 13)
        check_pack[DType.float32, DType.float32, 5](rows, 13)
        check_pack[DType.float16, DType.float32, 5](rows, 13)
    for rows in [6, 4]:
        check_pack[DType.float64, DType.float64, 6](rows, 13)
        check_pack[DType.float32, DType.float32, 6](rows, 13)
        check_pack[DType.float16, DType.float32, 6](rows, 13)
    print("PACK_A_PANEL_OK")
"""
    stdout = _build_and_run_mojo(tmp_path, "pack_a_panel_test", pack_unit_src)
    assert "PACK_A_PANEL_OK" in stdout



def test_amx_graniterapids_asm_codegen(tmp_path: Path) -> None:
    """Emit AMX kernels, check streaming T1 hints, and verify spill-free bf16/f16 GNR sweep assembly."""
    from solver.codegen import emit_kernel_fn, emit_module_header

    gnr = granite_rapids_4c()
    p1 = Problem(1024, 1024, 1024, DType.BF16)
    p_stg = Problem(1024, 1024, 4096, DType.BF16)
    p_odd = Problem(100, 50, 75, DType.BF16)
    p_f16 = Problem(1024, 1024, 1024, DType.F16)

    s_grp = Schedule(
        engine="amx", compute_dtype=DType.BF16, mr=32, nr_full_vecs=2, ku=1,
        kc=1024, mc=32, nc=256, loop_order="nc_kc_mc", pn=4,
        pack_a="none", pack_b="per_worker_group",
    )
    s_pan = Schedule(
        engine="amx", compute_dtype=DType.BF16, mr=32, nr_full_vecs=2, ku=1,
        kc=1024, mc=1024, nc=32, loop_order="nc_kc_mc", pn=4,
        pack_a="none", pack_b="per_worker_panel",
    )
    s_stg = Schedule(
        engine="amx", compute_dtype=DType.BF16, mr=32, nr_full_vecs=2, ku=1,
        kc=1024, mc=32, nc=256, loop_order="grid2d_rowblock", pn=4, grid_2d=True,
        pack_a="per_worker", pack_b="per_worker_group", stage_c_f32=True,
    )
    s_odd = Schedule(
        engine="amx", compute_dtype=DType.BF16, mr=32, nr_full_vecs=2, ku=1,
        kc=64, mc=32, nc=64, loop_order="nc_kc_mc", pn=2,
        pack_a="none", pack_b="per_worker_group", stage_c_f32=True,
    )
    s_f16 = Schedule(
        engine="amx", compute_dtype=DType.F16, mr=32, nr_full_vecs=2, ku=1,
        kc=1024, mc=32, nc=256, loop_order="nc_kc_mc", pn=4,
        pack_a="none", pack_b="per_worker_group",
    )

    src_grp = emit_kernel_fn(gnr, p1, s_grp, "k_grp")
    src_pan = emit_kernel_fn(gnr, p1, s_pan, "k_pan")
    src_stg = emit_kernel_fn(gnr, p_stg, s_stg, "k_stg")
    src_odd = emit_kernel_fn(gnr, p_odd, s_odd, "k_odd")
    src_f16 = emit_kernel_fn(gnr, p_f16, s_f16, "k_f16")

    assert "comptime B_STREAM_T1 = True" in src_grp
    assert "comptime B_STREAM_T1 = False" in src_pan
    assert "amx_gemm_core[" in src_stg
    assert "amx_gemm_core[" in src_f16 and "amx-fp16" in src_f16

    amx_rt = (REPO_ROOT / "solver/mojo_rt/amx_rt.mojo").read_text(encoding="utf-8")
    for token in ("llvm.x86.tileloaddt164", "llvm.x86.tileloadd64", "if pf_c:", "amx_pf_c[SDT]", "2048 * 1024"):
        assert token in amx_rt

    full_src = (
        emit_module_header()
        + "\n"
        + src_grp
        + "\n"
        + src_pan
        + "\n"
        + src_stg
        + "\n"
        + src_odd
        + "\n"
        + src_f16
        + "\ndef main():\n"
        + "    var ws = Workspace()\n"
        + "    var a = Matrix[DType.bfloat16](1024, 1024)\n"
        + "    var b = Matrix[DType.bfloat16](1024, 1024)\n"
        + "    var c = Matrix[DType.bfloat16](1024, 1024)\n"
        + "    k_grp(c, a, b, ws)\n"
        + "    k_pan(c, a, b, ws)\n"
        + "    var a2 = Matrix[DType.bfloat16](1024, 4096)\n"
        + "    var b2 = Matrix[DType.bfloat16](4096, 1024)\n"
        + "    k_stg(c, a2, b2, ws)\n"
        + "    var a3 = Matrix[DType.bfloat16](100, 75)\n"
        + "    var b3 = Matrix[DType.bfloat16](75, 50)\n"
        + "    var c3 = Matrix[DType.bfloat16](100, 50)\n"
        + "    k_odd(c3, a3, b3, ws)\n"
        + "    var a4 = Matrix[DType.float16](1024, 1024)\n"
        + "    var b4 = Matrix[DType.float16](1024, 1024)\n"
        + "    var c4 = Matrix[DType.float16](1024, 1024)\n"
        + "    k_f16(c4, a4, b4, ws)\n"
    )
    asm = _build_mojo_asm(tmp_path, "gnr_amx", full_src, target_cpu="graniterapids")
    for op in ("tileloaddt1", "tileloadd", "tdpbf16ps", "tdpfp16ps", "vcvtne2ps2bf16", "ldtilecfg", "tilerelease"):
        assert op in asm

    fns: dict[str, list[str]] = {}
    cur_fn: str | None = None
    for line in asm.splitlines():
        if line.endswith(":") and not line.startswith(".") and not line.startswith(" "):
            cur_fn = line[:-1]
            fns[cur_fn] = []
        elif cur_fn is not None:
            fns[cur_fn].append(line)

    sweep_fns = [body for name, body in fns.items() if "_amx_k_sweep" in name]
    assert sweep_fns
    checked_loops = 0
    for body in sweep_fns:
        expect_label = False
        loop_label: str | None = None
        loop_lines: list[str] = []
        for line in body:
            stripped = line.strip()
            if stripped.startswith(".p2align"):
                expect_label = True
                loop_label = None
                loop_lines = []
                continue
            if expect_label and stripped.endswith(":"):
                loop_label = stripped[:-1]
                expect_label = False
                continue
            if loop_label is not None:
                loop_lines.append(stripped)
                parts = stripped.split(None, 1)
                if parts and parts[0] in ("jl", "jb", "jne", "jle") and len(parts) > 1 and parts[1] == loop_label:
                    if any(("tdpbf16ps" in item or "tdpfp16ps" in item) for item in loop_lines):
                        checked_loops += 1
                        assert not any("(%rsp)" in item for item in loop_lines), loop_lines
                    loop_label = None
    assert checked_loops >= len(sweep_fns)



def test_shortlist_diversity_and_dead_prefetch_dedup() -> None:
    """Verify two-tier shortlist diversity includes MC-blocked pack_a and collapses dead prefetch."""
    from dataclasses import replace

    from solver.codegen import _compute_pfl, can_emit
    from solver.optimize import _emitted_equiv_key, select_diverse_shortlist

    gnr = granite_rapids_4c()
    gnr_vm = replace(gnr, host=replace(gnr.host, is_virtualized=True))

    p_2048_f32 = Problem(2048, 2048, 2048, DType.F32)
    sl_2048 = select_diverse_shortlist(
        gnr_vm, p_2048_f32, k=6, filter_fn=can_emit, policy="auto"
    )
    assert len(sl_2048) == 6
    assert any(
        c.schedule.loop_order == "nc_kc_mc"
        and c.schedule.pack_a == "per_worker"
        and c.schedule.mc < 2048
        for c in sl_2048
    ), sl_2048
    assert len({replace(c.schedule, sw_prefetch_b=False) for c in sl_2048}) == len(sl_2048)

    p_384_f64 = Problem(384, 384, 384, DType.F64)
    sl_384 = select_diverse_shortlist(
        gnr_vm, p_384_f64, k=6, filter_fn=can_emit, policy="auto"
    )
    assert len(sl_384) == 6
    assert len({_emitted_equiv_key(p_384_f64, c.schedule) for c in sl_384}) == 6

    s_single_pf_off = Schedule(
        engine="simd",
        compute_dtype=DType.F64,
        mr=6,
        nr_full_vecs=4,
        ku=2,
        kc=384,
        mc=384,
        nc=96,
        loop_order="nc_kc_mc",
        pn=4,
        pack_a="none",
        pack_b="per_worker_panel",
        sw_prefetch_b=False,
    )
    s_single_pf_on = replace(s_single_pf_off, sw_prefetch_b=True)
    assert _compute_pfl(gnr, p_384_f64, s_single_pf_on) == 0
    assert _emitted_equiv_key(p_384_f64, s_single_pf_off) == _emitted_equiv_key(
        p_384_f64, s_single_pf_on
    )


def test_gemv_rowdot_msplit_and_vectorized_codegen_emissions() -> None:
    """Verify codegen emits gemv_row_block, M-split kc_mc_nc, serial rowdot transpose, and SIMD helpers."""
    from solver.codegen import can_emit, emit_kernel_fn

    gnr = granite_rapids_4c()

    s_rowdot = Schedule(
        engine="simd",
        compute_dtype=DType.F32,
        vec_axis="k",
        mr=8,
        nr_full_vecs=2,
        ku=1,
        kc=2048,
        mc=8,
        nc=2,
        loop_order="mc_kc_nc",
        pm=4,
        pn=1,
        pk=1,
        pack_a="none",
        pack_b="transpose_cols",
    )
    tile_rt = (REPO_ROOT / "solver/mojo_rt/tile.mojo").read_text(encoding="utf-8")
    rowdot_src = emit_kernel_fn(gnr, Problem(1024, 2, 2048, DType.F32), s_rowdot, "k_rd")
    assert "rowdot_driver[" in rowdot_src
    assert "bt_elems * size_of[Scalar[SDT]]() <= 65536" in tile_rt

    s_ks = Schedule(
        engine="simd",
        compute_dtype=DType.F32,
        mr=1,
        nr_full_vecs=6,
        ku=4,
        kc=64,
        mc=1,
        nc=11008,
        loop_order="kc_mc_nc",
        pm=1,
        pn=1,
        pk=4,
        pack_a="none",
        pack_b="none",
    )
    ks_src = emit_kernel_fn(gnr, Problem(1, 11008, 2048, DType.F32), s_ks, "k_ks")
    assert "gemv_row_block[CDT," in ks_src
    assert "unsafe_load[width=W]" in ks_src

    s_widen = Schedule(
        engine="simd",
        compute_dtype=DType.F32,
        mr=6,
        nr_full_vecs=4,
        ku=2,
        kc=128,
        mc=6,
        nc=128,
        loop_order="mc_kc_nc",
        pm=4,
        pn=1,
        pk=1,
        pack_a="widen_shared",
        pack_b="widen_shared",
        stage_c_f32=True,
    )
    widen_src = emit_kernel_fn(gnr, Problem(128, 128, 256, DType.F16), s_widen, "k_wd")
    assert "cast_range[SDT, CDT, W]" in widen_src
    assert "cast_range[CT, SDT, W]" in widen_src
    assert "src.unsafe_load[width=W](offset=idx).cast[dst_dt]()" in tile_rt

    s_gemv = Schedule(
        engine="simd",
        compute_dtype=DType.F32,
        mr=1,
        nr_full_vecs=6,
        ku=4,
        kc=32,
        mc=1,
        nc=96,
        loop_order="kc_mc_nc",
        pm=1,
        pn=4,
        pk=1,
        pack_a="none",
        pack_b="none",
        sw_prefetch_b=True,
    )
    gemv_src = emit_kernel_fn(gnr, Problem(1, 11008, 2048, DType.F32), s_gemv, "k_gv")
    assert "gemv_row_block[CDT, CT, SDT, SDT, BPF]" in gemv_src

    p_thin = Problem(3000, 24, 640, DType.F32)
    for pb in ("none", "shared_all"):
        s_ms = Schedule(
            engine="simd",
            compute_dtype=DType.F32,
            mr=10,
            nr_full_vecs=1,
            nr_half_vecs=1,
            ku=2,
            kc=256,
            mc=3000,
            nc=24,
            loop_order="kc_mc_nc",
            pm=4,
            pn=1,
            pk=1,
            pack_a="none",
            pack_b=pb,  # type: ignore[arg-type]
        )
        assert can_emit(gnr, p_thin, s_ms)
        ms_src = emit_kernel_fn(gnr, p_thin, s_ms, f"k_ms_{pb}")
        idx_pc = ms_src.index("while pc < k:")
        idx_ip = ms_src.index("for ip in range(ip0, ip1):")
        assert idx_pc < idx_ip


def test_gemv_graniterapids_asm_no_prefetch_or_spills(tmp_path: Path) -> None:
    """Verify Granite Rapids ASM for pf=False gemv_row_block has zero spills or prefetches in the FMA loop."""
    from solver.codegen import emit_kernel_fn, emit_module_header

    gnr = granite_rapids_4c()
    s_gemv = Schedule(
        engine="simd",
        compute_dtype=DType.F32,
        mr=1,
        nr_full_vecs=6,
        ku=4,
        kc=64,
        mc=1,
        nc=11008,
        loop_order="kc_mc_nc",
        pm=1,
        pn=4,
        pk=1,
        pack_a="none",
        pack_b="none",
        sw_prefetch_b=False,
    )
    k_src = emit_kernel_fn(gnr, Problem(1, 11008, 2048, DType.F32), s_gemv, "gemv_gr")
    full_src = (
        emit_module_header()
        + "\n"
        + k_src
        + "\ndef main():\n"
        + "    var ws = Workspace()\n"
        + "    var a = Matrix[DType.float32](1, 2048)\n"
        + "    var b = Matrix[DType.float32](2048, 11008)\n"
        + "    var c = Matrix[DType.float32](1, 11008)\n"
        + "    gemv_gr(c, a, b, ws)\n"
    )
    asm = _build_mojo_asm(tmp_path, "gnr_gemv", full_src, target_cpu="graniterapids")
    blocks: list[list[str]] = []
    cur: list[str] = []
    for line in asm.splitlines():
        if line.startswith(".LBB"):
            blocks.append(cur)
            cur = [line]
        else:
            cur.append(line)
    blocks.append(cur)
    best_blk = max(blocks, key=lambda b: sum("vfmadd" in x for x in b))
    assert sum("vfmadd" in x for x in best_blk) >= 16
    assert sum("prefetch" in x for x in best_blk) == 0
    assert not any("(%rsp)" in x for x in best_blk), best_blk


def test_assign_busiest_worker_o1_matches_bruteforce() -> None:
    """Verify O(1) per-worker 2D grid geometry matches brute-force tile simulation."""
    from solver.cost_model import _assign_busiest_worker
    from solver.schedule import ceildiv

    def bruteforce_grid2d(
        hw: HardwareSpec, prob: Problem, sched: Schedule
    ) -> tuple[float, float, float, float, float, float]:
        m, n = prob.m, prob.n
        nr = sched.effective_nr(hw)
        lanes = hw.lanes(sched.compute_dtype)
        workers = sched.active_workers()
        num_cols = ceildiv(n, nr)
        num_mp = ceildiv(m, sched.mr)
        unit_cols = 16 if sched.engine == "amx" else lanes
        col_vecs = sched.nr_full_vecs + sched.nr_half_vecs
        last_n_cols = n - (num_cols - 1) * nr
        last_vecs = ceildiv(last_n_cols, unit_cols)
        last_m_rows = m - (num_mp - 1) * sched.mr

        tile_costs = [
            col_vecs if (idx // num_mp) < (num_cols - 1) else last_vecs
            for idx in range(num_cols * num_mp)
        ]
        total_cost = sum(tile_costs)

        def tile_at(cost: int) -> int:
            acc = 0
            for idx, tc in enumerate(tile_costs):
                if acc >= cost:
                    return idx
                acc += tc
            return len(tile_costs)

        max_fma_weight = 0.0
        max_full = max_tm = max_tn = 0.0
        max_cols = 1
        for w in range(workers):
            s_idx = tile_at(total_cost * w // workers)
            e_idx = tile_at(total_cost * (w + 1) // workers)
            if s_idx >= e_idx:
                continue
            cols_touched = (e_idx - 1) // num_mp - (s_idx // num_mp) + 1
            max_cols = max(max_cols, cols_touched)
            w_weight = 0.0
            w_full = w_tm = w_tn = 0
            for idx in range(s_idx, e_idx):
                cp, rp = divmod(idx, num_mp)
                full_m = rp < (num_mp - 1) or last_m_rows == sched.mr
                full_n = cp < (num_cols - 1) or last_n_cols == nr
                rows = sched.mr if full_m else last_m_rows
                vecs = col_vecs if cp < (num_cols - 1) else last_vecs
                w_weight += float(vecs * rows)
                if not full_n:
                    w_tn += 1
                elif full_m:
                    w_full += 1
                else:
                    w_tm += 1
            if w_weight > max_fma_weight:
                max_fma_weight = w_weight
                max_full = float(w_full)
                max_tm = float(w_tm)
                max_tn = float(w_tn)
        ideal = float(m) * float(ceildiv(n, unit_cols)) / float(workers)
        packed = float(min(n, max_cols * nr))
        return (
            max_full,
            max_tm,
            max_tn,
            packed,
            packed,
            max(1.0, max_fma_weight / max(1.0, ideal)),
        )

    gnr = granite_rapids_4c()
    hsw = haswell_2c()
    cases = [
        (hsw, Problem(64, 96, 64, DType.F64), Schedule(engine="simd", compute_dtype=DType.F64, mr=4, nr_full_vecs=3, ku=2, kc=64, mc=64, nc=24, loop_order="grid2d_col", pm=1, pn=2, pk=1, grid_2d=True, pack_a="none", pack_b="per_worker_panel")),
        (gnr, Problem(127, 513, 301, DType.F64), Schedule(engine="simd", compute_dtype=DType.F64, mr=6, nr_full_vecs=4, nr_half_vecs=1, ku=2, kc=301, mc=48, nc=80, loop_order="grid2d_rowblock", pm=2, pn=2, pk=1, grid_2d=True, pack_a="none", pack_b="per_worker_group")),
        (gnr, Problem(490, 490, 512, DType.BF16), Schedule(engine="amx", compute_dtype=DType.BF16, mr=32, nr_full_vecs=2, ku=1, kc=512, mc=32, nc=128, loop_order="grid2d_rowblock", pm=2, pn=2, pk=1, grid_2d=True, pack_a="none", pack_b="per_worker_group")),
        (gnr, Problem(17, 17, 64, DType.BF16), Schedule(engine="amx", compute_dtype=DType.BF16, mr=16, nr_full_vecs=1, ku=1, kc=64, mc=16, nc=16, loop_order="grid2d_rowblock", pm=2, pn=2, pk=1, grid_2d=True, pack_a="none", pack_b="per_worker_group")),
    ]
    for hw, prob, sched in cases:
        g = _assign_busiest_worker(hw, prob, sched)
        bf = bruteforce_grid2d(hw, prob, sched)
        assert g.full_tiles == pytest.approx(bf[0], abs=1e-12)
        assert g.tail_m_tiles == pytest.approx(bf[1], abs=1e-12)
        assert g.tail_n_tiles == pytest.approx(bf[2], abs=1e-12)
        assert g.cols_packed == pytest.approx(bf[3], abs=1e-12)
        assert g.n_w == pytest.approx(bf[4], abs=1e-12)
        assert g.imbalance == pytest.approx(bf[5], abs=1e-12)


def test_decode_gemv_emitted_equiv_dedup() -> None:
    """Verify decode GEMV schedules collapse non-emitted blocking differences while keeping prefetch and split distinct."""
    from dataclasses import replace

    from solver.optimize import _emitted_equiv_key

    gnr = granite_rapids_4c()
    prob = Problem(1, 4096, 2048, DType.F32)
    s_base = Schedule(
        engine="simd", compute_dtype=DType.F32, mr=1, nr_full_vecs=6, ku=4,
        kc=64, mc=1, nc=256, loop_order="kc_mc_nc", pm=1, pn=4, pk=1,
        pack_a="none", pack_b="none", sw_prefetch_b=False,
    )
    assert s_base.uses_decode_gemv(prob)
    s_diff_nc_ku = replace(s_base, nc=512, ku=2, nr_full_vecs=4)
    assert _emitted_equiv_key(prob, s_base, gnr) == _emitted_equiv_key(prob, s_diff_nc_ku, gnr)
    s_pf = replace(s_base, sw_prefetch_b=True)
    s_pn2 = replace(s_base, pn=2)
    assert _emitted_equiv_key(prob, s_base, gnr) != _emitted_equiv_key(prob, s_pf, gnr)
    assert _emitted_equiv_key(prob, s_base, gnr) != _emitted_equiv_key(prob, s_pn2, gnr)


def test_eval_pack_b_prefetch_matches_codegen_pfl() -> None:
    """Verify Schedule.compute_pfl agrees with codegen helper and zero pfl gives no prefetch delta."""
    from dataclasses import replace

    from solver.codegen import _compute_pfl
    from solver.cost_model import evaluate

    gnr = granite_rapids_4c()
    hsw = haswell_2c()
    cases = [
        (gnr, Problem(384, 384, 384, DType.F64), Schedule(engine="simd", compute_dtype=DType.F64, mr=6, nr_full_vecs=4, ku=2, kc=384, mc=384, nc=96, loop_order="nc_kc_mc", pm=1, pn=4, pk=1, pack_a="none", pack_b="per_worker_panel", sw_prefetch_b=True)),
        (gnr, Problem(512, 512, 512, DType.F64), Schedule(engine="simd", compute_dtype=DType.F64, mr=6, nr_full_vecs=4, ku=2, kc=128, mc=512, nc=96, loop_order="nc_kc_mc", pm=1, pn=4, pk=1, pack_a="none", pack_b="per_worker_panel", sw_prefetch_b=True)),
        (hsw, Problem(64, 64, 128, DType.BF16), Schedule(engine="simd", compute_dtype=DType.F32, mr=4, nr_full_vecs=2, ku=2, kc=64, mc=64, nc=32, loop_order="nc_kc_mc", pm=1, pn=2, pk=1, pack_a="none", pack_b="per_worker_panel", sw_prefetch_b=True)),
        (hsw, Problem(71, 83, 135, DType.F64), Schedule(engine="simd", compute_dtype=DType.F64, mr=4, nr_full_vecs=3, ku=2, kc=64, mc=71, nc=24, loop_order="nc_kc_mc", pm=1, pn=2, pk=1, pack_a="per_worker", pack_b="per_worker_panel", sweep_order="b_panel_major", sw_prefetch_b=True)),
    ]
    for hw, prob, sched in cases:
        pfl = sched.compute_pfl(hw, prob)
        assert pfl == _compute_pfl(hw, prob, sched)
        if pfl == 0:
            s_off = replace(sched, sw_prefetch_b=False)
            assert evaluate(hw, prob, sched).total_ns == evaluate(hw, prob, s_off).total_ns


def test_emit_test_file_forwards_allow_fast_tol() -> None:
    """Verify emit_test_file forwards allow_fast when choosing verification tolerances."""
    from solver.codegen import emit_test_file

    hsw = haswell_2c()
    sched = Schedule(
        engine="simd", compute_dtype=DType.F32, mr=4, nr_full_vecs=3, ku=2,
        kc=64, mc=32, nc=24, loop_order="nc_kc_mc", pm=1, pn=2, pk=1,
        pack_a="none", pack_b="per_worker_panel",
    )
    fast_src = emit_test_file([("fast_f32", hsw, Problem(32, 32, 64, DType.F32, allow_fast=True), sched)])
    strict_src = emit_test_file([("strict_f32", hsw, Problem(32, 32, 64, DType.F32, allow_fast=False), sched)])
    assert "_verify_match('fast_f32', c, ref_m, 0.05, True, False)" in fast_src
    assert "_verify_match('strict_f32', c, ref_m, 0.0002, True, False)" in strict_src


def test_cache_level_shared_threads_effective_capacity() -> None:
    """SMT-shared L1/L2 halves per-worker capacity while default shared_threads=1 is unchanged."""
    from dataclasses import replace

    gnr = granite_rapids_4c()
    assert gnr.l1.shared_threads == 1
    assert gnr.l1.effective_capacity_bytes(4, 4) == gnr.l1.capacity_bytes
    assert gnr.l2.effective_capacity_bytes(4, 4) == gnr.l2.capacity_bytes

    l1_smt = replace(gnr.l1, shared_threads=2)
    l2_smt = replace(gnr.l2, shared_threads=2)
    assert l1_smt.effective_capacity_bytes(4, 4) == l1_smt.capacity_bytes // 2
    assert l2_smt.effective_capacity_bytes(4, 4) == l2_smt.capacity_bytes // 2
    assert l2_smt.effective_capacity_bytes(1, 4) == l2_smt.capacity_bytes
    assert l2_smt.effective_capacity_bytes(2, 4) == l2_smt.capacity_bytes


def test_a_rows_thrash_thin_n24_f32() -> None:
    """12x(1Z+1Y) on 1024x24x512 f32 stays competitive without false L1 row thrashing."""
    from dataclasses import replace

    from solver.cost_model import evaluate

    gnr = replace(
        granite_rapids_4c(),
        l1=replace(granite_rapids_4c().l1, capacity_bytes=32768, associativity=8, line_bytes=64),
    )
    prob = Problem(1024, 24, 512, DType.F32)
    s_12x = Schedule(
        engine="simd",
        compute_dtype=DType.F32,
        mr=12,
        nr_full_vecs=1,
        nr_half_vecs=1,
        ku=1,
        kc=512,
        mc=12,
        nc=24,
        loop_order="mc_kc_nc",
        pm=4,
        pn=1,
        pk=1,
        pack_a="none",
        pack_b="none",
    )
    s_6x = replace(s_12x, mr=6, nr_full_vecs=2, nr_half_vecs=0, mc=6)
    c_12x = evaluate(gnr, prob, s_12x)
    c_6x = evaluate(gnr, prob, s_6x)
    assert c_12x.feasible and c_6x.feasible
    assert c_12x.gflops >= 0.9 * c_6x.gflops

    s_12x_pb = replace(s_12x, pack_b="shared_all")
    c_12x_pb = evaluate(gnr, prob, s_12x_pb)
    assert c_12x_pb.feasible
    assert c_12x.total_ns < c_12x_pb.total_ns


def test_f64_up_m512_prefers_pk1_over_pk4() -> None:
    """512x11008x2048 f64 prefers pk=1 packed_gemm over pk=4 partial-C DRAM spilling."""
    from solver.cost_model import evaluate

    gnr = granite_rapids_4c()
    prob = Problem(512, 11008, 2048, DType.F64)
    s_pk1 = Schedule(
        engine="simd",
        compute_dtype=DType.F64,
        mr=6,
        nr_full_vecs=4,
        ku=2,
        kc=2048,
        mc=512,
        nc=64,
        loop_order="nc_kc_mc",
        pn=4,
        pk=1,
        pack_a="none",
        pack_b="per_worker_panel",
    )
    s_pk4 = Schedule(
        engine="simd",
        compute_dtype=DType.F64,
        mr=6,
        nr_full_vecs=4,
        ku=2,
        kc=512,
        mc=512,
        nc=64,
        loop_order="nc_kc_mc",
        pn=1,
        pk=4,
        pack_a="none",
        pack_b="per_worker_panel",
    )
    c_pk1 = evaluate(gnr, prob, s_pk1)
    c_pk4 = evaluate(gnr, prob, s_pk4)
    assert c_pk1.feasible and c_pk4.feasible
    assert c_pk1.total_ns < c_pk4.total_ns


def test_single_panel_widen_shared_skips_c_stage() -> None:
    """Single-panel widen_shared on 512x128x512 bf16/f16 skips C staging and narrowing."""
    from solver.codegen import emit_kernel_fn

    gnr = granite_rapids_4c()
    for dt in (DType.BF16, DType.F16):
        prob = Problem(512, 128, 512, dt)
        sched = Schedule(
            engine="simd",
            compute_dtype=DType.F32,
            mr=6,
            nr_full_vecs=4,
            ku=2,
            kc=512,
            mc=6,
            nc=128,
            loop_order="mc_kc_nc",
            pm=4,
            pn=1,
            pk=1,
            pack_a="widen_shared",
            pack_b="widen_shared",
        )
        assert not sched.needs_c_stage(prob)
        src = emit_kernel_fn(gnr, prob, sched, f"ws_{dt.value}")
        assert "c_stage_bytes" not in src
        assert "cast_range[CT, SDT" not in src


def test_mc_kc_nc_widen_per_worker_stack_mojo_execution(tmp_path: Path) -> None:
    """Compile and numerically verify L1-stack-chunked mc_kc_nc widen_per_worker kernels."""
    from solver.codegen import can_emit, emit_test_file

    gnr = granite_rapids_4c()
    cases = [
        (
            "wstack_bf16_128",
            gnr,
            Problem(128, 128, 128, DType.BF16),
            Schedule(
                engine="simd", compute_dtype=DType.F32, mr=6, nr_full_vecs=4, ku=2,
                kc=128, mc=6, nc=128, loop_order="mc_kc_nc", pm=4, pn=1, pk=1,
                pack_a="widen_per_worker", pack_b="widen_per_worker",
            ),
        ),
        (
            "wstack_f16_128",
            gnr,
            Problem(128, 128, 128, DType.F16),
            Schedule(
                engine="simd", compute_dtype=DType.F32, mr=6, nr_full_vecs=4, ku=2,
                kc=128, mc=6, nc=128, loop_order="mc_kc_nc", pm=4, pn=1, pk=1,
                pack_a="widen_per_worker", pack_b="widen_per_worker",
            ),
        ),
        (
            "wstack_f16_box512",
            gnr,
            Problem(512, 128, 512, DType.F16),
            Schedule(
                engine="simd", compute_dtype=DType.F32, mr=6, nr_full_vecs=4, ku=2,
                kc=512, mc=6, nc=128, loop_order="mc_kc_nc", pm=4, pn=1, pk=1,
                pack_a="widen_per_worker", pack_b="widen_per_worker",
            ),
        ),
        (
            "wstack_f16_thin64",
            gnr,
            Problem(512, 64, 2048, DType.F16),
            Schedule(
                engine="simd", compute_dtype=DType.F32, mr=6, nr_full_vecs=4, ku=2,
                kc=2048, mc=6, nc=64, loop_order="mc_kc_nc", pm=4, pn=1, pk=1,
                pack_a="widen_per_worker", pack_b="widen_per_worker",
            ),
        ),
        (
            "wstack_f16_odd",
            gnr,
            Problem(131, 67, 99, DType.F16),
            Schedule(
                engine="simd", compute_dtype=DType.F32, mr=6, nr_full_vecs=4, ku=2,
                kc=99, mc=6, nc=67, loop_order="mc_kc_nc", pm=4, pn=1, pk=1,
                pack_a="widen_per_worker", pack_b="widen_per_worker",
            ),
        ),
        (
            "wstack_bf16_odd",
            gnr,
            Problem(131, 67, 99, DType.BF16),
            Schedule(
                engine="simd", compute_dtype=DType.F32, mr=6, nr_full_vecs=4, ku=2,
                kc=99, mc=6, nc=67, loop_order="mc_kc_nc", pm=4, pn=1, pk=1,
                pack_a="widen_per_worker", pack_b="widen_per_worker",
            ),
        ),
        (
            "wstack_f16_unpacked_b",
            gnr,
            Problem(131, 67, 99, DType.F16),
            Schedule(
                engine="simd", compute_dtype=DType.F32, mr=6, nr_full_vecs=4, ku=2,
                kc=99, mc=6, nc=67, loop_order="mc_kc_nc", pm=4, pn=1, pk=1,
                pack_a="widen_per_worker", pack_b="none",
            ),
        ),
        (
            "wstack_f16_nh1",
            gnr,
            Problem(131, 24, 99, DType.F16),
            Schedule(
                engine="simd", compute_dtype=DType.F32, mr=12, nr_full_vecs=1, nr_half_vecs=1, ku=1,
                kc=99, mc=12, nc=24, loop_order="mc_kc_nc", pm=4, pn=1, pk=1,
                pack_a="widen_per_worker", pack_b="widen_per_worker",
            ),
        ),
    ]
    for label, hw, prob, sched in cases:
        assert can_emit(hw, prob, sched), label
    stdout = _build_and_run_mojo(tmp_path, "wstack_test", emit_test_file(cases))
    for label, _, _, _ in cases:
        assert f"PASS {label}" in stdout
    assert "FAIL" not in stdout


def test_smt_in_l2_warm_and_sync_barriers() -> None:
    """Verify SMT L2-warm path, nc_kc_mc inline narrowing barrier count, and mc_kc_nc A coherency."""
    from dataclasses import replace

    from solver.cost_model import _eval_sync_ns, evaluate

    gnr = granite_rapids_4c()
    gnr_smt = replace(
        gnr,
        l1=replace(gnr.l1, shared_threads=2),
        l2=replace(gnr.l2, shared_threads=2),
    )

    p_small = Problem(64, 64, 64, DType.F32)
    s_small = Schedule(
        engine="simd", compute_dtype=DType.F32, mr=6, nr_full_vecs=4, ku=2,
        kc=64, mc=6, nc=64, loop_order="mc_kc_nc", pm=4, pn=1, pk=1,
        pack_a="none", pack_b="none",
    )
    c_warm = evaluate(gnr_smt, p_small, s_small, warm_inputs=True)
    c_cold = evaluate(gnr_smt, p_small, s_small, warm_inputs=False)
    assert c_warm.q_l3_bytes < 0.25 * c_cold.q_l3_bytes

    p_bf16 = Problem(512, 128, 512, DType.BF16)
    s_nc_staged = Schedule(
        engine="simd", compute_dtype=DType.F32, mr=6, nr_full_vecs=4, ku=2,
        kc=256, mc=512, nc=64, loop_order="nc_kc_mc", pm=1, pn=4, pk=1,
        pack_a="none", pack_b="per_worker_panel",
    )
    s_mc_staged = Schedule(
        engine="simd", compute_dtype=DType.F32, mr=6, nr_full_vecs=4, ku=2,
        kc=256, mc=6, nc=128, loop_order="mc_kc_nc", pm=4, pn=1, pk=1,
        pack_a="widen_per_worker", pack_b="widen_per_worker",
    )
    s_mc_single_ws = replace(
        s_mc_staged, kc=512, pack_a="widen_shared", pack_b="widen_shared"
    )
    assert s_nc_staged.needs_c_stage(p_bf16)
    assert s_mc_staged.needs_c_stage(p_bf16)
    assert not s_mc_single_ws.needs_c_stage(p_bf16)
    assert _eval_sync_ns(gnr_smt, p_bf16, s_nc_staged, 4) == gnr_smt.sync.fork_warm_ns
    assert _eval_sync_ns(gnr_smt, p_bf16, s_mc_staged, 4) == (
        gnr_smt.sync.fork_warm_ns + gnr_smt.sync.phase_barrier_ns
    )
    assert _eval_sync_ns(gnr_smt, p_bf16, s_mc_single_ws, 4) == (
        gnr_smt.sync.fork_warm_ns + gnr_smt.sync.phase_barrier_ns
    )

    s_mc_ws_a = replace(
        s_mc_staged, kc=512, pack_a="widen_shared", pack_b="widen_per_worker"
    )
    c_coh_fast = evaluate(replace(gnr_smt, coherency_handoff_bpc=20.0), p_bf16, s_mc_ws_a)
    c_coh_slow = evaluate(replace(gnr_smt, coherency_handoff_bpc=2.0), p_bf16, s_mc_ws_a)
    assert c_coh_fast.total_ns == c_coh_slow.total_ns

