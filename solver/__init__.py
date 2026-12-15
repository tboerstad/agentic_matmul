"""Solver-ready hardware specification, Schedule IR, and ECM/Z3 optimizer."""

from solver.autotune import AutotuneResult, WisdomCache, select_kernel, select_kernels_batch
from solver.calibrate import calibrate_machine
from solver.codegen import BenchSpec, can_emit, emit_adaptive_kernel, emit_kernel_fn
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
from solver.lower_bound import (
    AchievableSOL,
    LowerBound,
    compute_achievable_sol,
    compute_lower_bound,
)
from solver.optimize import (
    CandidateResult,
    SolveResult,
    resolve_policy,
    select_diverse_shortlist,
    solve,
    vm_regimes,
)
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
    "AchievableSOL",
    "AmxSpec",
    "AutotuneResult",
    "BenchSpec",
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
    "WisdomCache",
    "calibrate_machine",
    "can_emit",
    "check_feasibility",
    "compute_achievable_sol",
    "compute_lower_bound",
    "emit_adaptive_kernel",
    "emit_kernel_fn",
    "evaluate",
    "get_preset",
    "map_to_repo_kernel",
    "prove_register_tile_optimum",
    "resolve_policy",
    "select_diverse_shortlist",
    "select_kernel",
    "select_kernels_batch",
    "solve",
    "verify_lower_bound_soundness",
    "verify_schedule",
    "vm_regimes",
]
