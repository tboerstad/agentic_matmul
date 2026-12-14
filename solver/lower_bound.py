"""Provable Speed-of-Light (SOL) lower bounds for GEMM.

Combines the all-core compute ceiling (SIMD FMA or AMX tile ops) with per-level
memory I/O lower bounds:
  1. Compulsory footprint overflow across each cache level boundary.
  2. The Irony-Toledo-Tiskin (2004) / Ballard et al. (2011) Hong-Kung I/O lower
     bound derived from the Loomis-Whitney inequality on fast-memory capacity.

Every valid schedule executing M*N*K multiply-adds must spend at least
`total_ns` nanoseconds under the stated cache residency assumption.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from solver.hardware import DType, HardwareSpec
from solver.schedule import EngineKind, Problem


@dataclass(frozen=True)
class LowerBound:
    """Provable lower bound on GEMM execution time and GFLOPS ceiling."""

    engine: EngineKind
    compute_dtype: DType
    compute_cycles: float
    l1_bytes: float
    l2_bytes: float
    l3_bytes: float
    dram_bytes: float
    l1_cycles: float
    l2_cycles: float
    l3_cycles: float
    dram_cycles: float
    total_cycles: float
    total_ns: float
    sol_gflops: float
    bound_by: str


def _hong_kung_bytes(
    macs_per_core: float, cap_bytes: int, elem_bytes: int, active_cores: int
) -> float:
    """Irony-Toledo-Tiskin / Hong-Kung aggregate I/O lower bound in bytes."""
    if cap_bytes <= 0 or macs_per_core <= 0.0:
        return 0.0
    m_fast = float(cap_bytes) / float(elem_bytes)
    if m_fast <= 0.0:
        return 0.0
    elems_per_core = max(
        0.0, macs_per_core / (2.0 * math.sqrt(2.0) * math.sqrt(m_fast)) - m_fast
    )
    return elems_per_core * float(elem_bytes) * float(active_cores)


def compute_lower_bound(
    hw: HardwareSpec,
    prob: Problem,
    engine: EngineKind = "simd",
    compute_dtype: DType | None = None,
    warm_inputs: bool = True,
) -> LowerBound:
    """Compute a provably sound lower bound for `(hw, prob, engine, compute_dtype)`.

    When `warm_inputs` is True, operands are assumed resident in the smallest
    aggregate cache level whose capacity holds `A + B + C`, matching the
    keep-hot steady-state harness semantics. When False, all operands start
    cold in DRAM.
    """
    if compute_dtype is None:
        legal = [mode for mode in prob.legal_compute_modes(hw) if mode[0] == engine]
        if not legal:
            raise ValueError(
                f"no legal compute dtype for engine={engine} and storage={prob.storage_dtype.value}"
            )
        compute_dtype = legal[0][1]

    flops = prob.flops()
    macs = flops * 0.5
    s_bytes = prob.storage_dtype.bytes

    peak_fpc_total = float(hw.cores) * hw.peak_flops_per_cycle_per_core(
        compute_dtype, engine
    )
    if peak_fpc_total <= 0.0:
        raise ValueError(f"engine {engine} has zero peak on {hw.name}")
    compute_cycles = flops / peak_fpc_total

    bytes_a = float(prob.m * prob.k * s_bytes)
    bytes_b = float(prob.k * prob.n * s_bytes)
    bytes_c = float(prob.m * prob.n * s_bytes)
    total_bytes = bytes_a + bytes_b + bytes_c

    c_l1_agg = float(hw.l1.capacity_bytes * hw.cores)
    c_l2_agg = float(hw.l2.capacity_bytes * hw.cores)
    c_l3_agg = float(hw.l3.capacity_bytes)

    macs_per_core = macs / float(hw.cores)

    # Compulsory traffic across each boundary.
    comp_l1 = max(0.0, total_bytes - c_l1_agg)
    comp_l2 = max(0.0, total_bytes - c_l2_agg)
    comp_l3 = max(0.0, total_bytes - c_l3_agg) if warm_inputs else total_bytes
    comp_dram = comp_l3

    # Hong-Kung reuse I/O bounds per cache level.
    hk_l1 = _hong_kung_bytes(macs_per_core, hw.l1.capacity_bytes, s_bytes, hw.cores)
    hk_l2 = _hong_kung_bytes(macs_per_core, hw.l2.capacity_bytes, s_bytes, hw.cores)
    l3_per_core = hw.l3.capacity_bytes // hw.cores
    hk_l3 = _hong_kung_bytes(macs_per_core, l3_per_core, s_bytes, hw.cores)

    dram_bytes = comp_dram
    l3_bytes = max(comp_l3, hk_l3, dram_bytes)
    l2_bytes = max(comp_l2, hk_l2, l3_bytes)
    l1_bytes = max(comp_l1, hk_l1, l2_bytes)

    l1_cycles = l1_bytes / hw.l1.bw_agg_bpc
    l2_cycles = l2_bytes / hw.l2.bw_agg_bpc
    l3_cycles = l3_bytes / hw.l3.bw_agg_bpc
    dram_cycles = dram_bytes / hw.dram.bw_agg_bpc

    candidates = [
        ("compute", compute_cycles),
        ("L1", l1_cycles),
        ("L2", l2_cycles),
        ("L3", l3_cycles),
        ("DRAM", dram_cycles),
    ]
    bound_by, total_cycles = max(candidates, key=lambda kv: kv[1])
    total_ns = total_cycles / hw.ghz
    sol_gflops = flops / total_ns if total_ns > 0.0 else float("inf")

    return LowerBound(
        engine=engine,
        compute_dtype=compute_dtype,
        compute_cycles=compute_cycles,
        l1_bytes=l1_bytes,
        l2_bytes=l2_bytes,
        l3_bytes=l3_bytes,
        dram_bytes=dram_bytes,
        l1_cycles=l1_cycles,
        l2_cycles=l2_cycles,
        l3_cycles=l3_cycles,
        dram_cycles=dram_cycles,
        total_cycles=total_cycles,
        total_ns=total_ns,
        sol_gflops=sol_gflops,
        bound_by=bound_by,
    )


@dataclass(frozen=True)
class AchievableSOL:
    """Realistic ISA-achievable Speed of Light accounting for measured tile efficiency
    and non-overlapping AMX tile loads, paired with the provable roofline bound."""

    roofline: LowerBound
    achievable_compute_cycles: float
    achievable_total_cycles: float
    achievable_total_ns: float
    achievable_gflops: float
    bound_by: str


def compute_achievable_sol(
    hw: HardwareSpec,
    prob: Problem,
    engine: EngineKind = "simd",
    compute_dtype: DType | None = None,
    warm_inputs: bool = True,
) -> AchievableSOL:
    """Compute realistic ISA-achievable SOL alongside the provable LowerBound."""
    lb = compute_lower_bound(
        hw, prob, engine=engine, compute_dtype=compute_dtype, warm_inputs=warm_inputs
    )
    flops = prob.flops()
    if engine == "amx" and hw.amx is not None:
        # Best-case 2x2 AMX tile step shares 2 A tiles + 2 B tiles (4096 B) across
        # 4 tdp ops (= 1024 B/tdp) at the L1 tile load rate.
        flops_per_tdp = 2.0 * hw.amx.tile_m * hw.amx.tile_n * hw.amx.k_elems
        cycles_per_tdp = hw.amx.tdp_cycles + 1024.0 / max(1.0, hw.amx.tile_load_bpc)
        ach_compute = flops / (float(hw.cores) * (flops_per_tdp / cycles_per_tdp))
    else:
        eff = max(0.5, min(1.0, hw.tile_efficiency_for(lb.compute_dtype)))
        ach_compute = lb.compute_cycles / eff

    candidates = [
        ("compute", ach_compute),
        ("L1", lb.l1_cycles),
        ("L2", lb.l2_cycles),
        ("L3", lb.l3_cycles),
        ("DRAM", lb.dram_cycles),
    ]
    bound_by, total_cycles = max(candidates, key=lambda kv: kv[1])
    eff_ghz = hw.ghz
    if engine == "amx" and hw.amx is not None and hw.amx.allcore_ghz > 0.0 and hw.cores > 1:
        eff_ghz = min(hw.ghz, hw.amx.allcore_ghz)
    total_ns = total_cycles / eff_ghz
    ach_gf = flops / total_ns if total_ns > 0.0 else float("inf")
    return AchievableSOL(
        roofline=lb,
        achievable_compute_cycles=ach_compute,
        achievable_total_cycles=total_cycles,
        achievable_total_ns=total_ns,
        achievable_gflops=ach_gf,
        bound_by=bound_by,
    )
