"""Solver-ready hardware specification, Schedule IR, and ECM/Z3 optimizer."""

from solver.cost_model import CostBreakdown, evaluate
from solver.hardware import (
    PRESETS,
    AmxSpec,
    CacheLevel,
    DType,
    HardwareSpec,
    HostProfile,
    SyncSpec,
    TlbSpec,
    get_preset,
)
from solver.lower_bound import LowerBound, compute_lower_bound
from solver.optimize import CandidateResult, SolveResult, resolve_policy, solve, vm_regimes
from solver.schedule import (
    Problem,
    Schedule,
    check_feasibility,
    map_to_repo_kernel,
)
from solver.verify import (
    TileOptResult,
    VerificationReport,
    prove_register_tile_optimum,
    verify_lower_bound_soundness,
    verify_schedule,
)

__all__ = [
    "AmxSpec",
    "CacheLevel",
    "CandidateResult",
    "CostBreakdown",
    "DType",
    "HardwareSpec",
    "HostProfile",
    "LowerBound",
    "PRESETS",
    "Problem",
    "Schedule",
    "SolveResult",
    "SyncSpec",
    "TileOptResult",
    "TlbSpec",
    "VerificationReport",
    "check_feasibility",
    "compute_lower_bound",
    "evaluate",
    "get_preset",
    "map_to_repo_kernel",
    "prove_register_tile_optimum",
    "resolve_policy",
    "solve",
    "verify_lower_bound_soundness",
    "verify_schedule",
    "vm_regimes",
]
