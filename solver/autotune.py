"""Autotuner and wisdom cache for schedule-generated Mojo GEMM kernels."""

from __future__ import annotations

import json
import math
import re
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

from solver.codegen import (
    BenchSpec,
    calibrated_sol_tuple,
    can_emit,
    emit_batch_tournament_file,
    emit_bench_file,
    emit_tournament_file,
)
from solver.cost_model import CostBreakdown, evaluate
from solver.hardware import DType, HardwareSpec
from solver.optimize import CandidateResult, resolve_policy, select_diverse_shortlist, solve
from solver.schedule import Problem, Schedule, map_to_repo_kernel

_BENCH_RE = re.compile(
    r"^BENCH\s+(?P<name>\S+)\s+gen=(?P<gen>\S+)\s+disp=(?P<disp>\S+)\s+"
    r"ratio=(?P<ratio>\S+)\s+sd=(?P<sd>\S+)\s+(?P<verdict>\S+)\s+"
    r"rSOL=(?P<rsol>\S+)\s+achSOL=(?P<achsol>\S+)\s+"
    r"pred=(?P<pred>\S+)\s+err=(?P<err>\S+)"
    r"(?:\s+rel=(?P<rel>\S+)\s+rel_sd=(?P<rel_sd>\S+))?"
)


def _sched_to_dict(s: Schedule) -> dict[str, Any]:
    d = asdict(s)
    d["compute_dtype"] = s.compute_dtype.value
    return d


def _sched_from_dict(d: dict[str, Any]) -> Schedule:
    data = dict(d)
    data["compute_dtype"] = DType(data["compute_dtype"])
    return Schedule(**data)


def _default_mojo_bin() -> str:
    repo_root = Path(__file__).resolve().parent.parent
    venv_mojo = repo_root / ".venv" / "bin" / "mojo"
    if venv_mojo.exists():
        return str(venv_mojo)
    return "mojo"


@dataclass(frozen=True)
class MeasuredCandidate:
    name: str
    candidate: CandidateResult
    gen_gflops: float
    disp_gflops: float
    ratio: float
    ratio_sd: float
    verdict: str
    pct_roofline_sol: float
    pct_achievable_sol: float
    pred_gflops: float
    model_err_pct: float
    rel_score: float = 0.0
    rel_sd: float = 0.0


@dataclass(frozen=True)
class AutotuneResult:
    problem: Problem
    hardware: HardwareSpec
    mode: str
    picked: CandidateResult
    rank1: CandidateResult
    shortlist: tuple[CandidateResult, ...]
    measured: tuple[MeasuredCandidate, ...] = ()
    regret_pct: float = 0.0
    surprise_pct: float | None = None
    surprise_detail: str | None = None
    policy_used: str = "bare_metal"
    confident: bool = True
    cached_written: bool = False
    worst_case_regret_pct: float = 0.0


class WisdomCache:
    """JSON cache mapping `(hardware_fingerprint, shape, dtype, allow_fast, policy)` to winning schedules."""

    def __init__(self, path: Path | str | None = None):
        self.path = Path(path) if path is not None else None
        self._entries: dict[str, dict[str, Any]] = {}
        if self.path is not None and self.path.exists():
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self._entries = raw

    @staticmethod
    def _hw_id(hw_or_name: HardwareSpec | str) -> str:
        if isinstance(hw_or_name, HardwareSpec):
            return hw_or_name.fingerprint()
        return str(hw_or_name)

    @staticmethod
    def key(
        hw_or_name: HardwareSpec | str,
        prob: Problem,
        policy: str = "bare_metal",
    ) -> str:
        hw_id = WisdomCache._hw_id(hw_or_name)
        return f"{hw_id}|{prob.m}x{prob.n}x{prob.k}|{prob.storage_dtype.value}|fast={int(prob.allow_fast)}|pol={policy}"

    def get(
        self,
        hw_or_name: HardwareSpec | str,
        prob: Problem,
        policy: str = "bare_metal",
    ) -> Schedule | None:
        rec = self._entries.get(self.key(hw_or_name, prob, policy=policy))
        if rec is None:
            return None
        return _sched_from_dict(rec["schedule"])

    def put(
        self,
        hw_or_name: HardwareSpec | str,
        prob: Problem,
        sched: Schedule,
        stats: dict[str, Any] | None = None,
        policy: str = "bare_metal",
    ) -> None:
        self._entries[self.key(hw_or_name, prob, policy=policy)] = {
            "schedule": _sched_to_dict(sched),
            "stats": stats or {},
        }
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self._entries, indent=2) + "\n", encoding="utf-8")


def _format_surprise(
    hw: HardwareSpec,
    prob: Problem,
    rank1: MeasuredCandidate,
    winner: MeasuredCandidate,
    regret_pct: float,
) -> tuple[float | None, str | None]:
    max_s = max(regret_pct, abs(rank1.model_err_pct))
    if max_s <= 3.0:
        return None, None
    c1: CostBreakdown = rank1.candidate.cost
    cw: CostBreakdown = winner.candidate.cost
    detail = (
        f"model surprise {max_s:.1f}% on {prob.m}x{prob.n}x{prob.k} {prob.storage_dtype.value}: "
        f"rank1={rank1.name} meas={rank1.gen_gflops:.1f} GF vs pred={rank1.pred_gflops:.1f} GF "
        f"(err={rank1.model_err_pct:+.1f}%, bn={c1.bottleneck}, "
        f"cmp={c1.compute_cycles/hw.ghz:.0f}ns mem={c1.memory_cycles/hw.ghz:.0f}ns "
        f"pa={c1.pack_a_cycles/hw.ghz:.0f}ns pb={c1.pack_b_cycles/hw.ghz:.0f}ns "
        f"sync={c1.sync_ns:.0f}ns); "
        f"winner={winner.name} meas={winner.gen_gflops:.1f} GF pred={winner.pred_gflops:.1f} GF "
        f"(bn={cw.bottleneck}, regret={regret_pct:.2f}%)"
    )
    return max_s, detail


def _parse_measured_rows(
    stdout: str,
    cand_map: dict[str, CandidateResult],
) -> dict[str, MeasuredCandidate]:
    by_name: dict[str, MeasuredCandidate] = {}
    for line in stdout.splitlines():
        m = _BENCH_RE.match(line.strip())
        if not m:
            continue
        nm = m.group("name")
        if nm not in cand_map:
            continue
        cand = cand_map[nm]
        rel_str = m.group("rel")
        rel_sd_str = m.group("rel_sd")
        by_name[nm] = MeasuredCandidate(
            name=nm,
            candidate=cand,
            gen_gflops=float(m.group("gen")),
            disp_gflops=float(m.group("disp")),
            ratio=float(m.group("ratio")),
            ratio_sd=float(m.group("sd")),
            verdict=m.group("verdict"),
            pct_roofline_sol=float(m.group("rsol")),
            pct_achievable_sol=float(m.group("achsol")),
            pred_gflops=float(m.group("pred")),
            model_err_pct=float(m.group("err")),
            rel_score=float(rel_str) if rel_str is not None else 0.0,
            rel_sd=float(rel_sd_str) if rel_sd_str is not None else 0.0,
        )
    return by_name


def measure_candidates(
    hw: HardwareSpec,
    prob: Problem,
    candidates: list[CandidateResult],
    epochs: int = 5,
    runs: int = 8,
    mojo_bin: str | Path | None = None,
    tournament: bool = True,
    skip_sol_probe: bool = False,
) -> list[MeasuredCandidate]:
    """Compile and run an interleaved round-robin tournament or sequential benchmark."""
    repo_root = Path(__file__).resolve().parent.parent
    mojo = str(mojo_bin) if mojo_bin is not None else _default_mojo_bin()
    cal_sol = calibrated_sol_tuple(hw) if skip_sol_probe else None
    specs = [
        BenchSpec(name=f"s{i}", hw=hw, prob=prob, sched=cand.schedule)
        for i, cand in enumerate(candidates)
    ]
    if tournament:
        src = emit_tournament_file(
            hw, prob, specs, epochs=epochs, runs=runs, calibrated_sol=cal_sol
        )
    else:
        src = emit_bench_file(
            specs, epochs=epochs, runs=runs, calibrated_sol=cal_sol
        )

    with tempfile.TemporaryDirectory() as tmp:
        src_path = Path(tmp) / "autotune_bench.mojo"
        bin_path = Path(tmp) / "autotune_bench"
        src_path.write_text(src, encoding="utf-8")
        subprocess.run(
            [mojo, "build", "-I", str(repo_root), str(src_path), "-o", str(bin_path)],
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
        )
        run_proc = subprocess.run(
            [str(bin_path)],
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
        )

    cand_map = {f"s{i}": cand for i, cand in enumerate(candidates)}
    by_name = _parse_measured_rows(run_proc.stdout, cand_map)

    missing = [f"s{i}" for i in range(len(candidates)) if f"s{i}" not in by_name]
    if missing:
        raise RuntimeError(
            f"missing benchmark rows for candidates {missing}; stdout={run_proc.stdout!r}"
        )
    return [by_name[f"s{i}"] for i in range(len(candidates))]


def _pick_tournament_winner(
    measured: list[MeasuredCandidate],
    epochs: int,
    max_noise_sd: float,
) -> tuple[MeasuredCandidate, bool]:
    """Select the empirically best candidate with variance tie-breaking toward rank-1."""
    use_rel = all(m.rel_score > 0.0 for m in measured)

    def _score(m: MeasuredCandidate) -> float:
        return m.rel_score if use_rel else m.ratio

    def _sd(m: MeasuredCandidate) -> float:
        return m.rel_sd if use_rel else m.ratio_sd

    best_m = max(measured, key=lambda m: (_score(m), m.ratio, m.gen_gflops))
    rank1_m = measured[0]
    winner_m = best_m
    if best_m is not rank1_m:
        se = math.sqrt(_sd(best_m) ** 2 + _sd(rank1_m) ** 2) / math.sqrt(max(1, epochs))
        score_gap = _score(best_m) - _score(rank1_m)
        if score_gap <= max(0.015, 1.5 * se) and rank1_m.ratio >= best_m.ratio - 0.015:
            winner_m = rank1_m

    confident = (winner_m.ratio_sd <= max_noise_sd) and (
        (not use_rel) or (winner_m.rel_sd <= max_noise_sd)
    )
    return winner_m, confident


def _finalize_autotune_result(
    hw: HardwareSpec,
    prob: Problem,
    shortlist: list[CandidateResult],
    measured: list[MeasuredCandidate],
    eff_policy: str,
    epochs: int,
    runs: int,
    max_noise_sd: float,
    cache: WisdomCache | None,
) -> AutotuneResult:
    if not measured:
        return AutotuneResult(
            problem=prob,
            hardware=hw,
            mode="autotune",
            picked=shortlist[0],
            rank1=shortlist[0],
            shortlist=tuple(shortlist),
            policy_used=eff_policy,
            confident=False,
        )

    winner_m, confident = _pick_tournament_winner(
        measured, epochs=epochs, max_noise_sd=max_noise_sd
    )
    rank1_m = measured[0]
    if winner_m.rel_score > 0.0 and rank1_m.rel_score > 0.0:
        w_metric, r1_metric = winner_m.rel_score, rank1_m.rel_score
    else:
        w_metric, r1_metric = winner_m.ratio, rank1_m.ratio
    regret_pct = max(0.0, 100.0 * (1.0 - r1_metric / max(1e-9, w_metric)))
    surprise_pct, surprise_detail = _format_surprise(
        hw, prob, rank1_m, winner_m, regret_pct
    )

    cached_written = False
    if cache is not None and confident:
        cache.put(
            hw,
            prob,
            winner_m.candidate.schedule,
            policy=eff_policy,
            stats={
                "fingerprint": hw.fingerprint(),
                "policy": eff_policy,
                "is_virtualized": hw.host.is_virtualized,
                "gen_gflops": winner_m.gen_gflops,
                "disp_gflops": winner_m.disp_gflops,
                "ratio": winner_m.ratio,
                "ratio_sd": winner_m.ratio_sd,
                "rel_score": winner_m.rel_score,
                "rel_sd": winner_m.rel_sd,
                "ach_sol_pct": winner_m.pct_achievable_sol,
                "regret_pct": regret_pct,
                "epochs": epochs,
                "runs": runs,
            },
        )
        cached_written = True

    return AutotuneResult(
        problem=prob,
        hardware=hw,
        mode="autotune",
        picked=winner_m.candidate,
        rank1=shortlist[0],
        shortlist=tuple(shortlist),
        measured=tuple(measured),
        regret_pct=regret_pct,
        surprise_pct=surprise_pct,
        surprise_detail=surprise_detail,
        policy_used=eff_policy,
        confident=confident,
        cached_written=cached_written,
    )


def select_kernel(
    hw: HardwareSpec,
    prob: Problem,
    mode: str = "zero-shot",
    k: int = 8,
    slack: float = 0.15,
    cache: WisdomCache | None = None,
    epochs: int = 5,
    runs: int = 8,
    allow_amx: bool = True,
    mojo_bin: str | Path | None = None,
    policy: str = "auto",
    tournament: bool = True,
    max_noise_sd: float = 0.08,
    skip_sol_probe: bool = False,
) -> AutotuneResult:
    """Choose the best schedule zero-shot or by variance-gated shortlist autotuning."""
    if mode not in ("zero-shot", "autotune"):
        raise ValueError(f"unsupported mode: {mode!r}")
    eff_policy = resolve_policy(hw, policy)

    if mode == "zero-shot":
        res = solve(
            hw,
            prob,
            allow_amx=allow_amx,
            verify_with_z3=True,
            filter_fn=can_emit,
            policy=eff_policy,
        )
        return AutotuneResult(
            problem=prob,
            hardware=hw,
            mode="zero-shot",
            picked=res.best,
            rank1=res.best,
            shortlist=(res.best,),
            policy_used=eff_policy,
            worst_case_regret_pct=res.worst_case_regret_pct,
        )

    if cache is not None:
        cached_sched = cache.get(hw, prob, policy=eff_policy)
        if cached_sched is not None and can_emit(hw, prob, cached_sched):
            c_cost = evaluate(hw, prob, cached_sched)
            if c_cost.feasible:
                c_cand = CandidateResult(
                    schedule=cached_sched,
                    cost=c_cost,
                    kernel_name=map_to_repo_kernel(hw, prob, cached_sched),
                )
                return AutotuneResult(
                    problem=prob,
                    hardware=hw,
                    mode="autotune",
                    picked=c_cand,
                    rank1=c_cand,
                    shortlist=(c_cand,),
                    policy_used=eff_policy,
                )

    shortlist = select_diverse_shortlist(
        hw,
        prob,
        k=k,
        slack=slack,
        allow_amx=allow_amx,
        filter_fn=can_emit,
        policy=eff_policy,
    )
    measured = measure_candidates(
        hw,
        prob,
        shortlist,
        epochs=epochs,
        runs=runs,
        mojo_bin=mojo_bin,
        tournament=tournament,
        skip_sol_probe=skip_sol_probe,
    )
    return _finalize_autotune_result(
        hw, prob, shortlist, measured, eff_policy, epochs, runs, max_noise_sd, cache
    )


def select_kernels_batch(
    hw: HardwareSpec,
    probs: Sequence[Problem],
    mode: str = "autotune",
    k: int = 8,
    slack: float = 0.15,
    cache: WisdomCache | None = None,
    epochs: int = 5,
    runs: int = 8,
    allow_amx: bool = True,
    mojo_bin: str | Path | None = None,
    policy: str = "auto",
    max_noise_sd: float = 0.08,
    skip_sol_probe: bool = False,
) -> list[AutotuneResult]:
    """Autotune a batch of problems in one compiled Mojo tournament binary."""
    if mode not in ("zero-shot", "autotune"):
        raise ValueError(f"unsupported mode: {mode!r}")
    if not probs:
        return []
    eff_policy = resolve_policy(hw, policy)

    results: list[AutotuneResult | None] = [None] * len(probs)
    pending: list[tuple[int, Problem, list[CandidateResult]]] = []

    for idx, prob in enumerate(probs):
        if mode == "zero-shot":
            results[idx] = select_kernel(
                hw, prob, mode="zero-shot", allow_amx=allow_amx, policy=eff_policy
            )
            continue
        if cache is not None:
            cached_sched = cache.get(hw, prob, policy=eff_policy)
            if cached_sched is not None and can_emit(hw, prob, cached_sched):
                c_cost = evaluate(hw, prob, cached_sched)
                if c_cost.feasible:
                    c_cand = CandidateResult(
                        schedule=cached_sched,
                        cost=c_cost,
                        kernel_name=map_to_repo_kernel(hw, prob, cached_sched),
                    )
                    results[idx] = AutotuneResult(
                        problem=prob,
                        hardware=hw,
                        mode="autotune",
                        picked=c_cand,
                        rank1=c_cand,
                        shortlist=(c_cand,),
                        policy_used=eff_policy,
                    )
                    continue
        sl = select_diverse_shortlist(
            hw,
            prob,
            k=k,
            slack=slack,
            allow_amx=allow_amx,
            filter_fn=can_emit,
            policy=eff_policy,
        )
        pending.append((idx, prob, sl))

    if pending:
        repo_root = Path(__file__).resolve().parent.parent
        mojo = str(mojo_bin) if mojo_bin is not None else _default_mojo_bin()
        cal_sol = calibrated_sol_tuple(hw) if skip_sol_probe else None
        cand_map: dict[str, CandidateResult] = {}
        shape_groups: list[tuple[str, Problem, list[BenchSpec]]] = []
        for g_pos, (_p_idx, prob, sl) in enumerate(pending):
            specs: list[BenchSpec] = []
            for s_i, cand in enumerate(sl):
                nm = f"g{g_pos}_s{s_i}"
                cand_map[nm] = cand
                specs.append(BenchSpec(name=nm, hw=hw, prob=prob, sched=cand.schedule))
            shape_groups.append((f"g{g_pos}", prob, specs))

        src = emit_batch_tournament_file(
            hw, shape_groups, epochs=epochs, runs=runs, calibrated_sol=cal_sol
        )
        with tempfile.TemporaryDirectory() as tmp:
            src_path = Path(tmp) / "batch_autotune.mojo"
            bin_path = Path(tmp) / "batch_autotune"
            src_path.write_text(src, encoding="utf-8")
            subprocess.run(
                [mojo, "build", "-I", str(repo_root), str(src_path), "-o", str(bin_path)],
                cwd=repo_root,
                check=True,
                capture_output=True,
                text=True,
            )
            run_proc = subprocess.run(
                [str(bin_path)],
                cwd=repo_root,
                check=True,
                capture_output=True,
                text=True,
            )

        by_name = _parse_measured_rows(run_proc.stdout, cand_map)
        for g_pos, (p_idx, prob, sl) in enumerate(pending):
            missing = [f"g{g_pos}_s{s_i}" for s_i in range(len(sl)) if f"g{g_pos}_s{s_i}" not in by_name]
            if missing:
                raise RuntimeError(
                    f"missing benchmark rows for batch candidates {missing}; stdout={run_proc.stdout!r}"
                )
            measured = [by_name[f"g{g_pos}_s{s_i}"] for s_i in range(len(sl))]
            results[p_idx] = _finalize_autotune_result(
                hw, prob, sl, measured, eff_policy, epochs, runs, max_noise_sd, cache
            )

    return [r for r in results if r is not None]
