"""CLI entry point for the solver-ready GEMM hardware and schedule model."""

from __future__ import annotations

import argparse
import sys

from pathlib import Path

from solver.autotune import AutotuneResult, WisdomCache, select_kernel, select_kernels_batch
from solver.benchmark_crossovers import compare_documented_tables, run_crossovers
from solver.calibrate import calibrate_machine
from solver.codegen import (
    BenchSpec,
    can_emit,
    emit_adaptive_kernel,
    emit_bench_file,
    emit_kernel_fn,
    emit_module_header,
)
from solver.hardware import DType, HardwareSpec, get_preset
from solver.optimize import generate_candidates, solve
from solver.schedule import Problem
from solver.verify import prove_register_tile_optimum, verify_lower_bound_soundness


def _parse_shape(spec: str) -> tuple[int, int, int]:
    parts = spec.lower().split("x")
    if len(parts) != 3:
        raise ValueError(f"expected MxNxK shape, got {spec!r}")
    return int(parts[0]), int(parts[1]), int(parts[2])


def _load_problem(args: argparse.Namespace) -> tuple[HardwareSpec, Problem]:
    hw = get_preset(args.machine)
    m, n, k = _parse_shape(args.shape)
    dt = DType(args.dtype)
    prob = Problem(m, n, k, dt, allow_fast=args.fast, warm_pool=not args.cold_pool)
    return hw, prob


def _add_problem_args(parser: argparse.ArgumentParser, *, shape_required: bool = True) -> None:
    parser.add_argument("--machine", default="granite_rapids_4c")
    parser.add_argument("--shape", required=shape_required, default=None)
    parser.add_argument("--dtype", default="f64", choices=["f64", "f32", "bf16", "f16"])
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--no-amx", action="store_true")
    parser.add_argument("--cold-pool", action="store_true")
    parser.add_argument("--policy", default="auto", choices=["auto", "bare_metal", "robust"])


def _cmd_solve(args: argparse.Namespace) -> int:
    hw, prob = _load_problem(args)
    res = solve(
        hw,
        prob,
        top_k=args.top,
        allow_amx=not args.no_amx,
        verify_with_z3=True,
        policy=args.policy,
    )

    b = res.best
    s = b.schedule
    c = b.cost
    lb = res.lower_bound
    ach = res.achievable_sol
    print(f"Machine: {hw.name} ({hw.cores} cores @ {hw.ghz:.3f} GHz, vec={hw.vec_regs}x{hw.vec_bytes}B)")
    print(f"Policy:  {res.policy_used} (fingerprint={hw.fingerprint()}, worst_case_regret={res.worst_case_regret_pct:.2f}%)")
    print(f"Problem: {prob.m}x{prob.n}x{prob.k} storage={prob.storage_dtype.value} fast={args.fast}")
    print(
        f"SOL LB:  {lb.sol_gflops:.1f} GFLOPS ({lb.total_ns:.1f} ns, bound={lb.bound_by}, "
        f"engine={lb.engine}/{lb.compute_dtype.value})"
    )
    if ach is not None:
        pct_ach = 100.0 * (ach.achievable_total_ns / c.total_ns)
        print(
            f"Ach SOL: {ach.achievable_gflops:.1f} GFLOPS ({ach.achievable_total_ns:.1f} ns, "
            f"bound={ach.bound_by}, best={pct_ach:.1f}% AchSOL)"
        )
    print(
        f"Best:    {c.gflops:.1f} GFLOPS ({c.total_ns:.1f} ns, {c.pct_sol:.1f}% SOL, "
        f"{100.0*c.eta_peak:.1f}% peak, bottleneck={c.bottleneck})"
    )
    print(
        f"Kernel:  {b.kernel_name} | engine={s.engine} compute={s.compute_dtype.value} "
        f"tile={s.mr}x({s.nr_full_vecs}Z+{s.nr_half_vecs}Y) axis={s.vec_axis} ku={s.ku}"
    )
    print(
        f"Blocking: kc={s.kc} mc={s.mc} nc={s.nc} order={s.loop_order} sweep={s.sweep_order} "
        f"par=({s.pm},{s.pn},{s.pk},2d={s.grid_2d}) launcher={s.launcher} "
        f"packA={s.pack_a} packB={s.pack_b} pf={s.sw_prefetch_b}"
    )
    if res.verification is not None:
        print(
            f"Z3 proof: valid={res.verification.valid} status={res.verification.z3_status} "
            f"lb_sound={res.verification.lb_sound}"
        )
    print(f"Search:  evaluated={res.evaluated_count} pruned={res.pruned_count}")
    print("Top distinct families:")
    for rank, cand in enumerate(res.top_candidates, start=1):
        cs = cand.schedule
        cc = cand.cost
        print(
            f"  {rank}. {cand.kernel_name:24s} {cc.gflops:8.1f} GF ({cc.pct_sol:5.1f}% SOL) "
            f"tile={cs.mr}x{cs.effective_nr(hw)} par=({cs.pm},{cs.pn},{cs.pk},2d={cs.grid_2d}) "
            f"kc={cs.kc} pack=({cs.pack_a},{cs.pack_b})"
        )
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    hw = get_preset(args.machine)
    shapes = [
        (1, 11008, 2048, DType.F64),
        (96, 11008, 2048, DType.F64),
        (2048, 2048, 2048, DType.F64),
        (6, 2048, 512, DType.F64),
        (3000, 24, 640, DType.F32),
        (2048, 2048, 2048, DType.BF16),
    ]
    all_ok = True
    print(f"Z3 formal verification on {hw.name}:")
    for m, n, k, dt in shapes:
        cdt = DType.F32 if dt in (DType.BF16, DType.F16) else dt
        ku_test = 2 if (hw.vec_regs >= 32 and m >= 96 and n > 24) else 1
        tile_opt = prove_register_tile_optimum(hw, cdt, m, n, k, ku=ku_test)
        prob = Problem(m, n, k, dt)
        cands = [s for _, s in generate_candidates(hw, prob)]
        sound = verify_lower_bound_soundness(hw, prob, cands)
        ok = tile_opt.status == "optimal" and tile_opt.unbounded_tile_unsat and sound.valid
        all_ok = all_ok and ok
        print(
            f"  {m:4d}x{n:5d}x{k:4d} {dt.value:4s} (ku={ku_test}): tile_opt={tile_opt.mr}x({tile_opt.nr_full_vecs}+{tile_opt.nr_half_vecs}) "
            f"unbounded_unsat={tile_opt.unbounded_tile_unsat} "
            f"soundness({len(cands)} cands)={sound.valid}"
        )
        if not sound.valid:
            for v in sound.violations[:3]:
                print(f"    VIOLATION: {v}")
    return 0 if all_ok else 1


def _cmd_crossovers(_: argparse.Namespace) -> int:
    res = run_crossovers()
    passed = sum(1 for r in res if r.passed)
    for r in res:
        tag = "PASS" if r.passed else "FAIL"
        print(f"[{tag}] {r.idx:2d}. {r.name}: {r.detail}")
    print(f"\nPassed {passed} / {len(res)} empirical crossovers")
    return 0 if passed == len(res) else 1


def _cmd_compare_doc(args: argparse.Namespace) -> int:
    print(compare_documented_tables(mode=args.mode))
    return 0


def _cmd_calibrate(args: argparse.Namespace) -> int:
    spec = calibrate_machine(args.out, samples=args.samples)
    print(spec.to_json())
    return 0


def _cmd_codegen(args: argparse.Namespace) -> int:
    hw, prob = _load_problem(args)
    res = solve(
        hw,
        prob,
        allow_amx=not args.no_amx,
        verify_with_z3=True,
        filter_fn=can_emit,
        policy=args.policy,
    )
    fn_name = f"gemm_{prob.m}x{prob.n}x{prob.k}_{prob.storage_dtype.value}"
    if args.bench:
        code = emit_bench_file([BenchSpec(name=f"{prob.m}x{prob.n}x{prob.k}_{prob.storage_dtype.value}", hw=hw, prob=prob, sched=res.best.schedule)])
    elif args.adaptive:
        safe_s = res.contended_best.schedule if res.contended_best is not None else res.best.schedule
        fast_s = res.quiet_best.schedule if res.quiet_best is not None else res.best.schedule
        has_amx = safe_s.engine == "amx" or fast_s.engine == "amx"
        code = emit_module_header(include_bench=False, include_amx=has_amx) + "\n" + emit_adaptive_kernel(hw, prob, safe_s, fast_s, fn_name)
    else:
        code = emit_module_header(include_bench=False, include_amx=(res.best.schedule.engine == "amx")) + "\n" + emit_kernel_fn(hw, prob, res.best.schedule, fn_name)
    if args.out is not None:
        Path(args.out).write_text(code, encoding="utf-8")
        print(f"wrote {args.out}")
    else:
        print(code)
    return 0


def _parse_batch_shapes(
    spec: str,
    default_dt: DType,
    allow_fast: bool,
    warm_pool: bool,
) -> list[Problem]:
    probs: list[Problem] = []
    for raw in spec.split(","):
        tok = raw.strip()
        if not tok:
            continue
        if ":" in tok:
            shape_s, dt_s = tok.split(":", 1)
            dt = DType(dt_s.strip())
        else:
            shape_s = tok
            dt = default_dt
        m, n, k = _parse_shape(shape_s)
        probs.append(Problem(m, n, k, dt, allow_fast=allow_fast, warm_pool=warm_pool))
    return probs


def _print_autotune_result(hw: HardwareSpec, at: AutotuneResult, *, show_shape: bool = False) -> None:
    ps = at.picked.schedule
    if show_shape:
        p = at.problem
        print(f"=== {p.m}x{p.n}x{p.k} ({p.storage_dtype.value}) ===")
    print(
        f"Policy: {at.policy_used} (fingerprint={hw.fingerprint()}, "
        f"confident={at.confident}, cached={at.cached_written})"
    )
    print(
        f"Mode={at.mode} picked={at.picked.kernel_name} engine={ps.engine}/{ps.compute_dtype.value} "
        f"tile={ps.mr}x({ps.nr_full_vecs}Z+{ps.nr_half_vecs}Y) order={ps.loop_order}/{ps.sweep_order} "
        f"kc={ps.kc} nc={ps.nc} par=({ps.pm},{ps.pn},{ps.pk},2d={ps.grid_2d}) "
        f"pack=({ps.pack_a},{ps.pack_b}) pf={ps.sw_prefetch_b}"
    )
    print(f"Predicted: {at.picked.cost.gflops:.1f} GF ({at.picked.cost.pct_sol:.1f}% SOL) | regret={at.regret_pct:.2f}%")
    if at.measured:
        print("Shortlist measurements:")
        for mc in at.measured:
            rel_txt = f" rel={mc.rel_score:.3f}+/-{mc.rel_sd:.3f}" if mc.rel_score > 0.0 else ""
            print(
                f"  {mc.name:7s} gen={mc.gen_gflops:7.1f} disp={mc.disp_gflops:7.1f} "
                f"ratio={mc.ratio:.3f}+/-{mc.ratio_sd:.3f} {mc.verdict:4s} "
                f"rSOL={mc.pct_roofline_sol:5.1f}% achSOL={mc.pct_achievable_sol:5.1f}% "
                f"pred={mc.pred_gflops:7.1f} ({mc.model_err_pct:+.1f}%){rel_txt}"
            )
    if at.surprise_detail is not None:
        print(f"SURPRISE: {at.surprise_detail}")


def _cmd_autotune(args: argparse.Namespace) -> int:
    hw = get_preset(args.machine)
    cache = WisdomCache(args.cache) if args.cache is not None else None
    if args.shapes:
        probs = _parse_batch_shapes(
            args.shapes,
            DType(args.dtype),
            allow_fast=args.fast,
            warm_pool=not args.cold_pool,
        )
        if not probs:
            raise SystemExit("--shapes must contain at least one MxNxK entry")
        results = select_kernels_batch(
            hw,
            probs,
            mode=args.mode,
            k=args.k,
            slack=args.slack,
            cache=cache,
            epochs=args.epochs,
            runs=args.runs,
            allow_amx=not args.no_amx,
            policy=args.policy,
            skip_sol_probe=args.skip_sol_probe,
        )
        for at in results:
            _print_autotune_result(hw, at, show_shape=True)
        return 0

    if not args.shape:
        raise SystemExit("autotune requires either --shape or --shapes")
    _, prob = _load_problem(args)
    at = select_kernel(
        hw,
        prob,
        mode=args.mode,
        k=args.k,
        slack=args.slack,
        cache=cache,
        epochs=args.epochs,
        runs=args.runs,
        allow_amx=not args.no_amx,
        policy=args.policy,
        skip_sol_probe=args.skip_sol_probe,
    )
    _print_autotune_result(hw, at, show_shape=False)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m solver")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_solve = sub.add_parser("solve", help="Find optimal Schedule for a shape and machine")
    _add_problem_args(p_solve)
    p_solve.add_argument("--top", type=int, default=5)
    p_solve.set_defaults(func=_cmd_solve)

    p_ver = sub.add_parser("verify", help="Run Z3 optimality and soundness proofs")
    p_ver.add_argument("--machine", default="granite_rapids_4c")
    p_ver.set_defaults(func=_cmd_verify)

    p_x = sub.add_parser("crossovers", help="Evaluate 24 empirical A/B crossovers")
    p_x.set_defaults(func=_cmd_crossovers)

    p_doc = sub.add_parser("compare-doc", help="Compare zero-fit predictions to docs/SOL.md")
    p_doc.add_argument("--mode", default="optimal", choices=["repo", "optimal", "both"])
    p_doc.set_defaults(func=_cmd_compare_doc)

    p_cal = sub.add_parser("calibrate", help="Run C microbenchmark probe on this host")
    p_cal.add_argument("--out", default=None)
    p_cal.add_argument("--samples", type=int, default=1)
    p_cal.set_defaults(func=_cmd_calibrate)

    p_cg = sub.add_parser("codegen", help="Emit standalone Mojo GEMM kernel or benchmark")
    _add_problem_args(p_cg)
    p_cg.add_argument("--adaptive", action="store_true")
    p_cg.add_argument("--bench", action="store_true")
    p_cg.add_argument("--out", default=None)
    p_cg.set_defaults(func=_cmd_codegen)

    p_at = sub.add_parser("autotune", help="Run zero-shot or diverse-shortlist autotuning")
    _add_problem_args(p_at, shape_required=False)
    p_at.add_argument("--shapes", default=None, help="Comma-separated MxNxK[:dtype] batch list")
    p_at.add_argument("--skip-sol-probe", action="store_true", help="Reuse calibrated SOL ceilings instead of live probing")
    p_at.add_argument("--mode", default="autotune", choices=["zero-shot", "autotune"])
    p_at.add_argument("--k", type=int, default=8)
    p_at.add_argument("--slack", type=float, default=0.15)
    p_at.add_argument("--epochs", type=int, default=5)
    p_at.add_argument("--runs", type=int, default=8)
    p_at.add_argument("--cache", default=None)
    p_at.set_defaults(func=_cmd_autotune)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
