"""Print the solver's best Schedule and cost-term breakdown for the five cases.

Run from the repo root:

    .venv/bin/python scratch/model_report.py scratch/machine/vm_live.json

It only reads the solver package. The schedule lines are what the kernels in
scratch/cases.mojo were written from, and the term breakdown is what
docs/SCRATCH_KERNELS.md uses to say which model term a measured loss points at.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from solver.hardware import DType, get_preset  # noqa: E402
from solver.optimize import solve  # noqa: E402
from solver.schedule import Problem  # noqa: E402

CASES = [
    ("prefill", 96, 11008, 2048, DType.F64),
    ("decode", 1, 11008, 2048, DType.F64),
    ("sq2048", 2048, 2048, 2048, DType.F64),
    ("sq512-f32", 512, 512, 512, DType.F32),
    ("sq2048-bf16", 2048, 2048, 2048, DType.BF16),
]


def main() -> int:
    machine = sys.argv[1] if len(sys.argv) > 1 else "scratch/machine/vm_live.json"
    hw = get_preset(machine)
    print(f"machine {hw.name}: {hw.cores} cores @ {hw.ghz:.3f} GHz")
    for dt in (DType.F64, DType.F32):
        print(f"  model SIMD peak {dt.value}: {hw.peak_gflops(dt, 'simd'):.1f} GFLOPS")
    if hw.amx is not None:
        print(f"  model AMX peak bf16: {hw.peak_gflops(DType.BF16, 'amx'):.1f} GFLOPS")
    for label, m, n, k, dt in CASES:
        res = solve(hw, Problem(m, n, k, dt), verify_with_z3=True)
        s, c = res.best.schedule, res.best.cost
        ghz = hw.ghz
        print(f"\n== {label}: {m}x{n}x{k} {dt.value}")
        print(
            f"  schedule: engine={s.engine} tile={s.mr}x({s.nr_full_vecs}Z+{s.nr_half_vecs}Y) "
            f"ku={s.ku} kc={s.kc} mc={s.mc} nc={s.nc} order={s.loop_order} "
            f"par=({s.pm},{s.pn},{s.pk},2d={s.grid_2d}) packA={s.pack_a} packB={s.pack_b} "
            f"pf={s.sw_prefetch_b} stage_c_f32={s.stage_c_f32}"
        )
        print(
            f"  predicted: {c.gflops:.1f} GFLOPS, {c.pct_sol:.1f}% of model SOL "
            f"({res.lower_bound.sol_gflops:.1f} GFLOPS, bound={res.lower_bound.bound_by}), "
            f"bottleneck={c.bottleneck}"
        )
        print(
            f"  terms (ms on the busiest worker): compute={c.compute_cycles / ghz / 1e6:.3f} "
            f"memory={c.memory_cycles / ghz / 1e6:.3f} tlb={c.tlb_cycles / ghz / 1e6:.3f} "
            f"pack_a={c.pack_a_cycles / ghz / 1e6:.3f} pack_b={c.pack_b_cycles / ghz / 1e6:.3f} "
            f"reduce_narrow={c.reduce_narrow_cycles / ghz / 1e6:.3f} sync={c.sync_ns / 1e6:.4f} "
            f"total={c.total_ns / 1e6:.3f}"
        )
        print(
            f"  traffic (MB on the busiest worker): L1={c.q_l1_bytes / 1e6:.1f} "
            f"L2={c.q_l2_bytes / 1e6:.1f} L3={c.q_l3_bytes / 1e6:.1f} DRAM={c.q_dram_bytes / 1e6:.1f} "
            f"| effective L1={c.eff_l1_cap // 1024} KiB L2={c.eff_l2_cap // 1024} KiB "
            f"| imbalance={c.load_imbalance:.3f}"
        )
        v = res.verification
        if v is not None:
            print(f"  Z3: valid={v.valid} status={v.z3_status} lb_sound={v.lb_sound}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
