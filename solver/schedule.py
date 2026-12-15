"""Compositional Schedule IR and architectural feasibility checks.

Every kernel family in the repository and any new loop/blocking combination
is represented as a point in one unified Schedule space. Hardware feasibility
rules (register budget, AMX tile budget, ISA/dtype support, parallelism limits)
are stated explicitly so both the evaluator and formal Z3 verifier enforce the
exact same constraints.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Optional

from solver.hardware import DType, HardwareSpec

EngineKind = Literal["simd", "amx"]
VecAxis = Literal["n", "k"]
LoopOrder = Literal[
    "nc_kc_mc",
    "mc_kc_nc",
    "kc_mc_nc",
    "grid2d_col",
    "grid2d_rowblock",
]
PackAKind = Literal[
    "none",
    "per_worker",
    "shared",
    "widen_shared",
    "widen_per_worker",
]
PackBKind = Literal[
    "none",
    "per_worker_panel",
    "per_worker_group",
    "shared_all",
    "transpose_cols",
    "widen_shared",
    "widen_per_worker",
]
SweepOrder = Literal["a_panel_major", "b_panel_major"]
LauncherKind = Literal["serial", "spin_pool", "parallelize"]


def ceildiv(a: int, b: int) -> int:
    return (a + b - 1) // b


@dataclass(frozen=True)
class Problem:
    """One GEMM problem instance C[m, n] = A[m, k] * B[k, n]."""

    m: int
    n: int
    k: int
    storage_dtype: DType
    compute_dtype: Optional[DType] = None
    allow_fast: bool = False
    warm_pool: bool = True

    def flops(self) -> float:
        return 2.0 * float(self.m) * float(self.n) * float(self.k)

    def legal_compute_modes(self, hw: HardwareSpec) -> list[tuple[EngineKind, DType]]:
        """Legal (engine, compute_dtype) pairs on `hw`."""
        modes: list[tuple[EngineKind, DType]] = []
        s = self.storage_dtype
        if s is DType.F64:
            modes.append(("simd", DType.F64))
        elif s is DType.F32:
            modes.append(("simd", DType.F32))
            if self.allow_fast and hw.amx is not None and hw.amx.supports_bf16:
                modes.append(("amx", DType.BF16))
        elif s is DType.BF16:
            modes.append(("simd", DType.F32))
            if hw.amx is not None and hw.amx.supports_bf16:
                modes.append(("amx", DType.BF16))
        elif s is DType.F16:
            modes.append(("simd", DType.F32))
            if self.allow_fast and hw.has_avx512_fp16:
                modes.append(("simd", DType.F16))
            if hw.amx is not None and hw.amx.supports_fp16:
                modes.append(("amx", DType.F16))
        if self.compute_dtype is not None:
            modes = [m for m in modes if m[1] is self.compute_dtype]
        return modes


def simd_vec_regs_for(
    mr: int, nr_full_vecs: int, nr_half_vecs: int, ku: int, widen_reg: int
) -> int:
    """Vector registers needed in an N-vectorized SIMD inner loop."""
    nv = nr_full_vecs + nr_half_vecs
    # A 1-row reduction kernel (GEMV) keeps ku vector accumulators across K.
    acc_regs = (ku * nv) if mr == 1 else (mr * nv)
    b_regs = nv * (2 if (ku >= 4 and mr > 6) else 1)
    a_regs = mr if (ku > 1 and mr > 6) else 1
    return acc_regs + b_regs + a_regs + widen_reg


@dataclass(frozen=True)
class Schedule:
    """One complete GEMM execution schedule."""

    engine: EngineKind = "simd"
    compute_dtype: DType = DType.F64
    vec_axis: VecAxis = "n"
    mr: int = 6
    nr_full_vecs: int = 4
    nr_half_vecs: int = 0
    ku: int = 2
    kc: int = 512
    mc: int = 6
    nc: int = 64
    loop_order: LoopOrder = "nc_kc_mc"
    pm: int = 1
    pn: int = 4
    pk: int = 1
    grid_2d: bool = False
    pack_a: PackAKind = "none"
    pack_b: PackBKind = "per_worker_panel"
    sw_prefetch_b: bool = False
    stage_c_f32: bool = False
    # Software prefetch of the A rows the next row block reads in place.
    sw_prefetch_a: bool = False
    sweep_order: SweepOrder = "a_panel_major"
    launcher: LauncherKind = "spin_pool"

    def active_workers(self) -> int:
        return self.pm * self.pn * self.pk

    def effective_nr(self, hw: HardwareSpec) -> int:
        if self.engine == "amx":
            tile_n = hw.amx.tile_n if hw.amx is not None else 16
            return tile_n * self.nr_full_vecs
        if self.vec_axis == "k":
            return self.nr_full_vecs
        lanes = hw.lanes(self.compute_dtype)
        return self.nr_full_vecs * lanes + self.nr_half_vecs * (lanes // 2)

    def packed_nc(self, hw: HardwareSpec) -> int:
        """Column chunk width rounded up to whole register-tile panels."""
        nr = max(1, self.effective_nr(hw))
        return max(nr, ceildiv(max(1, self.nc), nr) * nr)

    def uses_mc_pack_a(self, prob: Problem) -> bool:
        """True when nc_kc_mc packs an MC x KC block of A per worker into L2."""
        return (
            self.engine == "simd"
            and self.loop_order == "nc_kc_mc"
            and self.pk <= 1
            and self.pack_a in ("per_worker", "widen_per_worker")
            and self.mc < prob.m
        )

    def needs_c_stage(self, prob: Problem) -> bool:
        """True when narrowed storage C requires an f32 accumulation staging buffer."""
        if self.engine == "amx" or prob.storage_dtype == self.compute_dtype:
            return False
        if self.stage_c_f32 or self.pk > 1 or self.pack_a == "widen_shared":
            return True
        if prob.m == 1 and self.mr == 1 and self.loop_order == "kc_mc_nc":
            return True
        return self.kc < prob.k and self.loop_order in (
            "nc_kc_mc",
            "kc_mc_nc",
            "mc_kc_nc",
            "grid2d_col",
            "grid2d_rowblock",
        )

    def compute_pfl(self, hw: HardwareSpec, prob: Problem) -> int:
        """Lines per K step to prefetch from the next packed-B slab (0 when disabled)."""
        if (
            not self.sw_prefetch_b
            or self.engine != "simd"
            or self.loop_order != "nc_kc_mc"
            or self.pack_b != "per_worker_panel"
            or self.pk > 1
            or prob.storage_dtype != self.compute_dtype
            or prob.m <= 0
            or prob.n <= 0
            or prob.k <= 0
        ):
            return 0
        nr = max(1, self.effective_nr(hw))
        mr = max(1, self.mr)
        kc = min(prob.k, max(1, self.kc))
        nc_blk = self.packed_nc(hw)
        if kc >= prob.k and ceildiv(prob.n, nc_blk) <= max(1, self.pn):
            return 0
        nc = min(prob.n, nc_blk)
        row_lines = max(1, ceildiv(nc * prob.storage_dtype.bytes, 64))
        full_calls = max(1, (prob.m // mr) * ceildiv(nc, nr))
        steps = max(1, kc // max(1, self.ku))
        pfl = ceildiv(kc * row_lines, full_calls * steps)
        return max(1, min(8, pfl))

    def uses_decode_gemv(self, prob: Problem) -> bool:
        """True when the schedule routes to the L1-blocked gemv_row_block path."""
        return (
            self.engine == "simd"
            and self.vec_axis == "n"
            and self.loop_order == "kc_mc_nc"
            and prob.m == 1
            and self.mr == 1
            and self.pm == 1
            and self.pack_a == "none"
            and self.pack_b == "none"
        )

    def required_vec_regs(self, prob: Problem) -> int:
        """Vector registers needed in the SIMD inner loop."""
        if self.engine != "simd":
            return 0
        if self.vec_axis == "k":
            return self.mr * self.nr_full_vecs * self.ku + self.nr_full_vecs + 1
        a_widens = prob.storage_dtype != self.compute_dtype and self.pack_a == "none"
        b_widens = prob.storage_dtype != self.compute_dtype and self.pack_b == "none"
        widen_reg = 1 if (a_widens or b_widens) else 0
        return simd_vec_regs_for(
            self.mr, self.nr_full_vecs, self.nr_half_vecs, self.ku, widen_reg
        )

    def required_amx_tiles(self, hw: HardwareSpec) -> int:
        """AMX TMM tile registers needed (C accumulators + A + B operands)."""
        if self.engine != "amx" or hw.amx is None:
            return 0
        tm = math.ceil(self.mr / hw.amx.tile_m)
        tn = self.nr_full_vecs
        return tm * tn + tm + tn


def check_feasibility(
    hw: HardwareSpec, prob: Problem, sched: Schedule
) -> list[str]:
    """Return a list of violated hard architectural constraints (empty if feasible)."""
    errors: list[str] = []

    if prob.m <= 0 or prob.n <= 0 or prob.k <= 0:
        errors.append("problem dimensions must be positive")
    if sched.mr <= 0 or sched.ku <= 0 or sched.kc <= 0 or sched.mc <= 0 or sched.nc <= 0:
        errors.append("tile and blocking sizes must be positive")
    if sched.pm <= 0 or sched.pn <= 0 or sched.pk <= 0:
        errors.append("parallelism counts must be positive")

    legal_modes = prob.legal_compute_modes(hw)
    if (sched.engine, sched.compute_dtype) not in legal_modes:
        errors.append(
            f"illegal (engine={sched.engine}, compute={sched.compute_dtype.value}) "
            f"for storage={prob.storage_dtype.value} on {hw.name}"
        )

    workers = sched.active_workers()
    if workers > hw.cores:
        errors.append(f"active workers {workers} exceeds hardware cores {hw.cores}")
    if sched.launcher == "serial" and workers > 1:
        errors.append("serial launcher requires active_workers == 1")

    if sched.grid_2d:
        if sched.pk != 1:
            errors.append("grid_2d schedule requires pk == 1")
        if sched.loop_order not in ("grid2d_col", "grid2d_rowblock"):
            errors.append("grid_2d schedule requires a grid2d loop_order")
    else:
        if sched.loop_order in ("grid2d_col", "grid2d_rowblock"):
            errors.append("grid2d loop_order requires grid_2d=True")

    if sched.pk > 1 and sched.pack_b == "shared_all":
        errors.append("pk > 1 cannot share a single full-K packed B without K slicing")

    if sched.engine == "amx":
        if hw.amx is None:
            errors.append("target hardware has no AMX unit")
        else:
            if sched.vec_axis != "n":
                errors.append("AMX engine requires vec_axis == 'n'")
            if sched.nr_half_vecs != 0:
                errors.append("AMX engine requires nr_half_vecs == 0")
            if sched.mr % hw.amx.tile_m != 0:
                errors.append(f"AMX mr={sched.mr} must be a multiple of {hw.amx.tile_m}")
            if sched.nr_full_vecs < 1:
                errors.append("AMX requires nr_full_vecs >= 1")
            if sched.required_amx_tiles(hw) > hw.amx.tile_regs:
                errors.append(
                    f"AMX tile count {sched.required_amx_tiles(hw)} exceeds "
                    f"tile_regs={hw.amx.tile_regs}"
                )
            if sched.pack_b not in ("per_worker_panel", "per_worker_group", "shared_all"):
                errors.append("AMX requires VNNI-packed B")
            if prob.storage_dtype == DType.F32 and sched.pack_a not in (
                "per_worker",
                "widen_per_worker",
                "shared",
            ):
                errors.append("f32 FAST AMX requires per-block A conversion to bf16")
    else:
        if sched.nr_half_vecs not in (0, 1):
            errors.append("nr_half_vecs must be 0 or 1")
        if sched.vec_axis == "k":
            if sched.nr_half_vecs != 0:
                errors.append("dot-product vec_axis='k' requires nr_half_vecs == 0")
            if sched.nr_full_vecs < 1:
                errors.append("dot-product vec_axis='k' requires nr_full_vecs >= 1")
            if sched.pack_a != "none":
                errors.append("dot-product vec_axis='k' reads contiguous A rows unpacked")
        else:
            if sched.nr_full_vecs + sched.nr_half_vecs < 1:
                errors.append("SIMD vec_axis='n' requires at least one output vector")
            lanes = hw.lanes(sched.compute_dtype)
            if sched.nr_half_vecs == 1 and not hw.supports_half_vec(sched.compute_dtype):
                errors.append("half-vector mixed tile requires AVX-512 width and fused port split")
            n_vecs_cap = max(1, (prob.n + lanes - 1) // lanes) * lanes
            if sched.nr_full_vecs > 1 and sched.nr_full_vecs * lanes > n_vecs_cap:
                errors.append(
                    f"SIMD tile width {sched.nr_full_vecs * lanes} wastes empty vectors for N={prob.n}"
                )
            if sched.nr_half_vecs == 1 and sched.nr_full_vecs * lanes >= prob.n:
                errors.append(
                    f"SIMD half-vector adds dead lanes when full vectors ({sched.nr_full_vecs * lanes}) already cover N={prob.n}"
                )
        if sched.mr + 4 > 16:
            errors.append(f"SIMD mr={sched.mr} exceeds 16 scalar GPR pointer limit (mr <= 12)")
        regs = sched.required_vec_regs(prob)
        if regs > hw.vec_regs:
            errors.append(
                f"SIMD register requirement {regs} exceeds vec_regs={hw.vec_regs}"
            )

    return errors


def map_to_repo_kernel(
    hw: HardwareSpec, prob: Problem, sched: Schedule
) -> str:
    """Map an abstract Schedule to its closest kernel implementation in matmul/."""
    if sched.engine == "amx":
        return "amx_bf16_gemm"
    if sched.vec_axis == "k":
        return "rowdot_gemm"
    if sched.active_workers() == 1 and sched.pack_a == "none" and sched.pack_b == "none":
        return "serial_gemm"
    if prob.m == 1 and sched.mr == 1 and sched.pack_b == "none":
        return "decode_gemv"
    if sched.pack_a == "widen_shared" and sched.pack_b == "widen_shared":
        return "widen_f32_cascade"
    if sched.pk > 1:
        if sched.pack_a == "widen_per_worker" and sched.pack_b == "none":
            return "widen_ksplit_gemm"
        if sched.pack_b == "none" and sched.pack_a == "none":
            return "ksplit_gemm"
        if sched.pack_b != "none":
            return "packed_ksplit_gemm"
        return "NEW_KERNEL_CANDIDATE(ksplit_variant)"
    if sched.grid_2d and sched.pack_b in ("per_worker_panel", "per_worker_group") and sched.pack_a == "none":
        return "pack_b_only_2d"
    if sched.pack_b == "shared_all" and sched.pm > 1:
        return "pack_b_all_msplit"
    if sched.pack_b == "none":
        if sched.nr_half_vecs == 1:
            return "nopack_zy_gemm"
        if sched.pn > 1 and sched.pm == 1:
            if sched.sw_prefetch_b:
                return "prefetch_ncols_gemm"
            return "nopack_ncols_gemm"
        if sched.pm > 1 and sched.pn == 1:
            return "nopack_gemm"
        return "NEW_KERNEL_CANDIDATE(2d_nopack)"
    if sched.pn > 1 or sched.active_workers() == 1:
        if sched.pack_b in ("per_worker_panel", "per_worker_group"):
            return "packed_gemm"
    return (
        f"NEW_KERNEL_CANDIDATE({sched.loop_order},p=({sched.pm},{sched.pn},{sched.pk}),"
        f"pack=({sched.pack_a},{sched.pack_b}))"
    )
