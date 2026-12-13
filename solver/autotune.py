"""Autotuner and wisdom cache for schedule-generated Mojo GEMM kernels."""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from solver.codegen import BenchSpec, can_emit, emit_bench_file
from solver.cost_model import CostBreakdown, evaluate
from solver.hardware import DType, HardwareSpec
from solver.optimize import CandidateResult, select_diverse_shortlist, solve
from solver.schedule import Problem, Schedule, map_to_repo_kernel

_BENCH_RE = re.compile(
    r"^BENCH\s+(?P<name>\S+)\s+gen=(?P<gen>\S+)\s+disp=(?P<disp>\S+)\s+"
    r"ratio=(?P<ratio>\S+)\s+sd=(?P<sd>\S+)\s+(?P<verdict>\S+)\s+"
    r"rSOL=(?P<rsol>\S+)\s+achSOL=(?P<achsol>\S+)\s+"
    r"pred=(?P<pred>\S+)\s+err=(?P<err>\S+)"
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


@dataclass(frozen=True)
class AutotuneResult:
    problem: Problem
    hardware: HardwareSpec
    mode: str
    picked: CandidateResult
    rank1: CandidateResult
    shortlist: tuple[CandidateResult, ...]
    measured: tuple[MeasuredCandidate, ...]
    regret_pct: float
    surprise_pct: float | None
    surprise_detail: str | None


class WisdomCache:
    """JSON cache mapping `(hardware, shape, dtype, allow_fast)` to winning schedules."""

    def __init__(self, path: Path | str | None = None):
        self.path = Path(path) if path is not None else None
        self._entries: dict[str, dict[str, Any]] = {}
        if self.path is not None and self.path.exists():
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self._entries = raw

    @staticmethod
    def key(hw_name: str, prob: Problem) -> str:
        return f"{hw_name}|{prob.m}x{prob.n}x{prob.k}|{prob.storage_dtype.value}|fast={int(prob.allow_fast)}"

    def get(self, hw_name: str, prob: Problem) -> Schedule | None:
        rec = self._entries.get(self.key(hw_name, prob))
        if rec is None:
            return None
        return _sched_from_dict(rec["schedule"])

    def put(
        self,
        hw_name: str,
        prob: Problem,
        sched: Schedule,
        stats: dict[str, Any] | None = None,
    ) -> None:
        self._entries[self.key(hw_name, prob)] = {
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


def measure_candidates(
    hw: HardwareSpec,
    prob: Problem,
    candidates: list[CandidateResult],
    epochs: int = 5,
    runs: int = 8,
    mojo_bin: str | Path | None = None,
) -> list[MeasuredCandidate]:
    """Compile and run an interleaved A/B benchmark over `candidates`."""
    repo_root = Path(__file__).resolve().parent.parent
    mojo = str(mojo_bin) if mojo_bin is not None else _default_mojo_bin()
    specs = [
        BenchSpec(name=f"s{i}", hw=hw, prob=prob, sched=cand.schedule)
        for i, cand in enumerate(candidates)
    ]
    src = emit_bench_file(specs, epochs=epochs, runs=runs)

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

    by_name: dict[str, MeasuredCandidate] = {}
    cand_map = {f"s{i}": cand for i, cand in enumerate(candidates)}
    for line in run_proc.stdout.splitlines():
        m = _BENCH_RE.match(line.strip())
        if not m:
            continue
        nm = m.group("name")
        cand = cand_map[nm]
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
        )

    return [by_name[f"s{i}"] for i in range(len(candidates)) if f"s{i}" in by_name]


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
) -> AutotuneResult:
    """Choose the best schedule zero-shot or by measuring a diverse shortlist."""
    if mode not in ("zero-shot", "autotune"):
        raise ValueError(f"unsupported mode: {mode!r}")

    if mode == "zero-shot":
        res = solve(
            hw,
            prob,
            allow_amx=allow_amx,
            verify_with_z3=True,
            filter_fn=can_emit,
        )
        return AutotuneResult(
            problem=prob,
            hardware=hw,
            mode="zero-shot",
            picked=res.best,
            rank1=res.best,
            shortlist=(res.best,),
            measured=(),
            regret_pct=0.0,
            surprise_pct=None,
            surprise_detail=None,
        )

    if cache is not None:
        cached_sched = cache.get(hw.name, prob)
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
                    measured=(),
                    regret_pct=0.0,
                    surprise_pct=None,
                    surprise_detail=None,
                )

    shortlist = select_diverse_shortlist(
        hw,
        prob,
        k=k,
        slack=slack,
        allow_amx=allow_amx,
        filter_fn=can_emit,
    )
    measured = measure_candidates(
        hw, prob, shortlist, epochs=epochs, runs=runs, mojo_bin=mojo_bin
    )
    if not measured:
        return AutotuneResult(
            problem=prob,
            hardware=hw,
            mode="autotune",
            picked=shortlist[0],
            rank1=shortlist[0],
            shortlist=tuple(shortlist),
            measured=(),
            regret_pct=0.0,
            surprise_pct=None,
            surprise_detail=None,
        )

    winner_m = max(measured, key=lambda m: (m.ratio, m.gen_gflops))
    rank1_m = measured[0]
    regret_pct = max(
        0.0, 100.0 * (1.0 - rank1_m.ratio / max(1e-9, winner_m.ratio))
    )
    surprise_pct, surprise_detail = _format_surprise(
        hw, prob, rank1_m, winner_m, regret_pct
    )

    if cache is not None:
        cache.put(
            hw.name,
            prob,
            winner_m.candidate.schedule,
            stats={
                "gen_gflops": winner_m.gen_gflops,
                "disp_gflops": winner_m.disp_gflops,
                "ratio": winner_m.ratio,
                "ratio_sd": winner_m.ratio_sd,
                "regret_pct": regret_pct,
            },
        )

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
    )
