"""Counterfactual A/B crossover suite and documented SOL table validation.

Tests whether the principled hardware + Schedule IR + ECM model ranks known
empirical kernel crossovers in the right direction across AVX-512, AVX2,
f64/f32/bf16/f16, and AMX regimes, and compares zero-fit solver predictions
against documented machine tables in docs/SOL.md.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from solver.cost_model import evaluate
from solver.hardware import (
    DType,
    HardwareSpec,
    granite_rapids_4c,
    granite_rapids_4c_no_amx_fp16,
    haswell_2c,
)
from solver.optimize import solve
from solver.schedule import Problem, Schedule, check_feasibility
from solver.verify import prove_register_tile_optimum


@dataclass(frozen=True)
class CrossoverResult:
    idx: int
    name: str
    passed: bool
    detail: str


def _median(vals: list[float]) -> float:
    s = sorted(vals)
    return s[len(s) // 2]


def run_crossovers() -> list[CrossoverResult]:
    """Evaluate all 24 documented empirical A/B crossovers."""
    gnr = granite_rapids_4c()
    emr = granite_rapids_4c_no_amx_fp16()
    hsw = haswell_2c()
    results: list[CrossoverResult] = []

    def check_ab(
        idx: int,
        name: str,
        hw: HardwareSpec,
        prob: Problem,
        winner: Schedule,
        loser: Schedule,
    ):
        cw = evaluate(hw, prob, winner)
        cl = evaluate(hw, prob, loser)
        ok = cw.feasible and cl.feasible and cw.total_ns < cl.total_ns
        detail = (
            f"winner={cw.gflops:.1f} GF ({cw.total_ns:.0f} ns) vs "
            f"loser={cl.gflops:.1f} GF ({cl.total_ns:.0f} ns)"
        )
        results.append(CrossoverResult(idx, name, ok, detail))

    # 1. AVX-512 register tile: 6x4 feasible & optimal at packed KU=2, 7x4 infeasible (spill).
    t_avx512 = prove_register_tile_optimum(gnr, DType.F64, 2048, 2048, 2048, ku=2)
    s_7x4 = Schedule(mr=7, nr_full_vecs=4, compute_dtype=DType.F64, pn=4)
    v_7x4 = check_feasibility(gnr, Problem(2048, 2048, 2048, DType.F64), s_7x4)
    ok1 = t_avx512.mr == 6 and t_avx512.nr_full_vecs == 4 and len(v_7x4) > 0
    results.append(
        CrossoverResult(
            1,
            "AVX-512 tile: 6x4 optimal & 7x4 infeasible",
            ok1,
            f"Z3 opt={t_avx512.mr}x{t_avx512.nr_full_vecs}, 7x4 violations={v_7x4}",
        )
    )

    # 2. AVX2 register tile: 4x3 optimal (12 accumulators), 6x4 infeasible.
    t_avx2 = prove_register_tile_optimum(hsw, DType.F64, 1024, 1024, 1024)
    s_6x4_hsw = Schedule(mr=6, nr_full_vecs=4, compute_dtype=DType.F64, pn=2)
    v_6x4_hsw = check_feasibility(hsw, Problem(1024, 1024, 1024, DType.F64), s_6x4_hsw)
    ok2 = t_avx2.mr == 4 and t_avx2.nr_full_vecs == 3 and len(v_6x4_hsw) > 0
    results.append(
        CrossoverResult(
            2,
            "AVX2 tile: 4x3 optimal & 6x4 infeasible",
            ok2,
            f"Z3 opt={t_avx2.mr}x{t_avx2.nr_full_vecs}, 6x4 violations={v_6x4_hsw}",
        )
    )

    # 3. AVX-512 thin-N 3000x12x3000 f32: 12x1 beats 6x1 (FMA latency hiding).
    check_ab(
        3,
        "AVX-512 thin-N 3000x12x3000 f32: 12x1 beats 6x1",
        gnr,
        Problem(3000, 12, 3000, DType.F32),
        Schedule(compute_dtype=DType.F32, mr=12, nr_full_vecs=1, ku=1, kc=3000, mc=12, nc=12, loop_order="mc_kc_nc", pm=4, pn=1, pack_a="none", pack_b="none"),
        Schedule(compute_dtype=DType.F32, mr=6, nr_full_vecs=1, ku=1, kc=3000, mc=6, nc=12, loop_order="mc_kc_nc", pm=4, pn=1, pack_a="none", pack_b="none"),
    )

    # 4. AVX-512 thin-N 3000x24x640 f32: 12x(1Z+1Y) beats 10x2.
    check_ab(
        4,
        "AVX-512 thin-N 3000x24x640 f32: 12x(1Z+1Y) beats 10x2",
        gnr,
        Problem(3000, 24, 640, DType.F32),
        Schedule(compute_dtype=DType.F32, mr=12, nr_full_vecs=1, nr_half_vecs=1, ku=1, kc=640, mc=12, nc=24, loop_order="mc_kc_nc", pm=4, pn=1, pack_a="none", pack_b="none"),
        Schedule(compute_dtype=DType.F32, mr=10, nr_full_vecs=2, nr_half_vecs=0, ku=1, kc=640, mc=10, nc=24, loop_order="mc_kc_nc", pm=4, pn=1, pack_a="none", pack_b="none"),
    )

    # 5. AVX2 6x2048x512 f64: 6x2 beats 4x3 (no masked 2-row tail).
    check_ab(
        5,
        "AVX2 M=6 6x2048x512 f64: 6x2 beats 4x3",
        hsw,
        Problem(6, 2048, 512, DType.F64),
        Schedule(compute_dtype=DType.F64, mr=6, nr_full_vecs=2, ku=4, kc=512, mc=6, nc=32, loop_order="nc_kc_mc", pm=1, pn=2, pack_a="per_worker", pack_b="per_worker_panel"),
        Schedule(compute_dtype=DType.F64, mr=4, nr_full_vecs=3, ku=4, kc=512, mc=4, nc=32, loop_order="nc_kc_mc", pm=1, pn=2, pack_a="per_worker", pack_b="per_worker_panel"),
    )

    # 6. Prefill 96x11008x2048 f64: PACK_A=per_worker, KC=256 beats PACK_A=none.
    check_ab(
        6,
        "Prefill 96x11008x2048 f64: PACK_A=per_worker beats PACK_A=none",
        gnr,
        Problem(96, 11008, 2048, DType.F64),
        Schedule(compute_dtype=DType.F64, mr=6, nr_full_vecs=4, ku=2, kc=256, mc=96, nc=64, loop_order="nc_kc_mc", pm=1, pn=4, pack_a="per_worker", pack_b="per_worker_panel"),
        Schedule(compute_dtype=DType.F64, mr=6, nr_full_vecs=4, ku=2, kc=256, mc=96, nc=64, loop_order="nc_kc_mc", pm=1, pn=4, pack_a="none", pack_b="per_worker_panel"),
    )

    # 7. Square 2048x2048x2048 f64: PACK_A=none, KC=2048 beats PACK_A=per_worker.
    check_ab(
        7,
        "Square 2048^3 f64: PACK_A=none beats PACK_A=per_worker",
        gnr,
        Problem(2048, 2048, 2048, DType.F64),
        Schedule(compute_dtype=DType.F64, mr=6, nr_full_vecs=4, ku=2, kc=2048, mc=2048, nc=32, loop_order="nc_kc_mc", pm=1, pn=4, pack_a="none", pack_b="per_worker_panel"),
        Schedule(compute_dtype=DType.F64, mr=6, nr_full_vecs=4, ku=2, kc=2048, mc=2048, nc=32, loop_order="nc_kc_mc", pm=1, pn=4, pack_a="per_worker", pack_b="per_worker_panel"),
    )

    # 8. Widened f16 ACCURATE 256^3 (no AMX-FP16): pre-widening beats on-the-fly widening.
    check_ab(
        8,
        "f16 ACCURATE 256^3 (no AMX-FP16): pre-widening beats in-loop widen",
        emr,
        Problem(256, 256, 256, DType.F16),
        Schedule(compute_dtype=DType.F32, mr=6, nr_full_vecs=4, ku=4, kc=256, mc=6, nc=256, loop_order="mc_kc_nc", pm=4, pn=1, pack_a="widen_per_worker", pack_b="widen_per_worker"),
        Schedule(compute_dtype=DType.F32, mr=6, nr_full_vecs=4, ku=4, kc=256, mc=6, nc=256, loop_order="mc_kc_nc", pm=4, pn=1, pack_a="none", pack_b="none"),
    )

    # 9. L2 half-capacity cliff on 2048^3 f64 (2 MB L2): KC=2048, nc=32 beats KC=4096, nc=64 (simulated on K=4096).
    check_ab(
        9,
        "L2 cliff on 2048x2048x4096 f64: half-L2 KC=2048,nc=32 beats whole-L2 KC=4096,nc=64",
        gnr,
        Problem(2048, 2048, 4096, DType.F64),
        Schedule(compute_dtype=DType.F64, mr=6, nr_full_vecs=4, ku=2, kc=2048, mc=2048, nc=32, loop_order="nc_kc_mc", pm=1, pn=4, pack_a="none", pack_b="per_worker_panel"),
        Schedule(compute_dtype=DType.F64, mr=6, nr_full_vecs=4, ku=2, kc=4096, mc=2048, nc=64, loop_order="nc_kc_mc", pm=1, pn=4, pack_a="none", pack_b="per_worker_panel"),
    )

    # 10. sq256 vs sq1024 f64: nopack beats packed on sq256, packed beats nopack on sq1024.
    c256_np = evaluate(gnr, Problem(256, 256, 256, DType.F64), Schedule(compute_dtype=DType.F64, mr=6, nr_full_vecs=4, ku=2, kc=256, mc=6, nc=256, loop_order="mc_kc_nc", pm=4, pn=1, pack_a="none", pack_b="none"))
    c256_pk = evaluate(gnr, Problem(256, 256, 256, DType.F64), Schedule(compute_dtype=DType.F64, mr=6, nr_full_vecs=4, ku=2, kc=256, mc=256, nc=32, loop_order="nc_kc_mc", pm=1, pn=4, pack_a="none", pack_b="per_worker_panel"))
    c1024_np = evaluate(gnr, Problem(1024, 1024, 1024, DType.F64), Schedule(compute_dtype=DType.F64, mr=6, nr_full_vecs=4, ku=2, kc=1024, mc=6, nc=1024, loop_order="mc_kc_nc", pm=4, pn=1, pack_a="none", pack_b="none"))
    c1024_pk = evaluate(gnr, Problem(1024, 1024, 1024, DType.F64), Schedule(compute_dtype=DType.F64, mr=6, nr_full_vecs=4, ku=2, kc=1024, mc=1024, nc=32, loop_order="nc_kc_mc", pm=1, pn=4, pack_a="none", pack_b="per_worker_panel"))
    ok10 = (c256_np.total_ns <= c256_pk.total_ns * 1.03) and (c1024_pk.total_ns < c1024_np.total_ns)
    results.append(
        CrossoverResult(
            10,
            "sq256 vs sq1024 f64: nopack wins sq256, packed wins sq1024",
            ok10,
            f"sq256 np={c256_np.gflops:.1f} vs pk={c256_pk.gflops:.1f}; "
            f"sq1024 pk={c1024_pk.gflops:.1f} vs np={c1024_np.gflops:.1f}",
        )
    )

    # 11. 4 KB stride conflict on sq512 f64: packed beats nopack.
    check_ab(
        11,
        "4 KB stride aliasing sq512 f64: packed beats nopack",
        gnr,
        Problem(512, 512, 512, DType.F64),
        Schedule(compute_dtype=DType.F64, mr=6, nr_full_vecs=4, ku=2, kc=512, mc=512, nc=32, loop_order="nc_kc_mc", pm=1, pn=4, pack_a="none", pack_b="per_worker_panel"),
        Schedule(compute_dtype=DType.F64, mr=6, nr_full_vecs=4, ku=2, kc=512, mc=6, nc=512, loop_order="mc_kc_nc", pm=4, pn=1, pack_a="none", pack_b="none"),
    )

    # 12. 4 KB stride conflict on 8x1024x1000 f32: ksplit beats nopack_ncols.
    check_ab(
        12,
        "4 KB stride conflict 8x1024x1000 f32: ksplit beats nopack_ncols",
        gnr,
        Problem(8, 1024, 1000, DType.F32),
        Schedule(compute_dtype=DType.F32, mr=6, nr_full_vecs=4, ku=4, kc=256, mc=8, nc=512, loop_order="kc_mc_nc", pm=1, pn=1, pk=4, pack_a="none", pack_b="none"),
        Schedule(compute_dtype=DType.F32, mr=8, nr_full_vecs=3, ku=1, kc=1000, mc=8, nc=256, loop_order="kc_mc_nc", pm=1, pn=4, pk=1, pack_a="none", pack_b="none"),
    )

    # 13. Tiny 32x32x32 f64: serial (P=1) beats 4-core parallel.
    check_ab(
        13,
        "Tiny 32x32x32 f64: serial (P=1) beats 4-core parallel",
        gnr,
        Problem(32, 32, 32, DType.F64),
        Schedule(compute_dtype=DType.F64, mr=6, nr_full_vecs=2, ku=2, kc=32, mc=6, nc=32, loop_order="mc_kc_nc", pm=1, pn=1, pk=1, pack_a="none", pack_b="none"),
        Schedule(compute_dtype=DType.F64, mr=6, nr_full_vecs=2, ku=2, kc=32, mc=6, nc=32, loop_order="mc_kc_nc", pm=4, pn=1, pk=1, pack_a="none", pack_b="none"),
    )

    # 14. Uneven column split sq320 f32: grid2d beats 1D N-split packed.
    check_ab(
        14,
        "Uneven columns sq320 f32: grid2d beats 1D N-split packed",
        gnr,
        Problem(320, 320, 320, DType.F32),
        Schedule(compute_dtype=DType.F32, mr=6, nr_full_vecs=4, ku=2, kc=320, mc=320, nc=64, loop_order="grid2d_col", pm=1, pn=4, pk=1, grid_2d=True, pack_a="none", pack_b="per_worker_panel"),
        Schedule(compute_dtype=DType.F32, mr=6, nr_full_vecs=4, ku=2, kc=320, mc=320, nc=64, loop_order="nc_kc_mc", pm=1, pn=4, pk=1, grid_2d=False, pack_a="none", pack_b="per_worker_panel"),
    )

    # 15. Deep-K small-C 64x64x4096 f64: ksplit (pk=4) beats M-parallel nopack & N-parallel packed.
    c15_ks = evaluate(gnr, Problem(64, 64, 4096, DType.F64), Schedule(compute_dtype=DType.F64, mr=6, nr_full_vecs=4, ku=2, kc=1024, mc=64, nc=64, loop_order="kc_mc_nc", pm=1, pn=1, pk=4, pack_a="none", pack_b="none"))
    c15_np = evaluate(gnr, Problem(64, 64, 4096, DType.F64), Schedule(compute_dtype=DType.F64, mr=6, nr_full_vecs=4, ku=2, kc=4096, mc=6, nc=64, loop_order="mc_kc_nc", pm=4, pn=1, pk=1, pack_a="none", pack_b="none"))
    c15_pk = evaluate(gnr, Problem(64, 64, 4096, DType.F64), Schedule(compute_dtype=DType.F64, mr=6, nr_full_vecs=4, ku=2, kc=2048, mc=64, nc=32, loop_order="nc_kc_mc", pm=1, pn=4, pk=1, pack_a="none", pack_b="per_worker_panel"))
    ok15 = c15_ks.total_ns < c15_np.total_ns and c15_ks.total_ns < c15_pk.total_ns
    results.append(
        CrossoverResult(
            15,
            "Deep-K small-C 64x64x4096 f64: ksplit beats nopack and packed",
            ok15,
            f"ksplit={c15_ks.gflops:.1f} vs nopack={c15_np.gflops:.1f}, packed={c15_pk.gflops:.1f}",
        )
    )

    # 16. Few-row wide-L3 9x5454x400 f32: prefetch_ncols beats packed and unprefetched ncols.
    c16_pf = evaluate(gnr, Problem(9, 5454, 400, DType.F32), Schedule(compute_dtype=DType.F32, mr=9, nr_full_vecs=3, ku=1, kc=400, mc=9, nc=48, loop_order="kc_mc_nc", pm=1, pn=4, pk=1, pack_a="none", pack_b="none", sw_prefetch_b=True))
    c16_pk = evaluate(gnr, Problem(9, 5454, 400, DType.F32), Schedule(compute_dtype=DType.F32, mr=6, nr_full_vecs=4, ku=2, kc=256, mc=9, nc=128, loop_order="nc_kc_mc", pm=1, pn=4, pk=1, pack_a="per_worker", pack_b="per_worker_panel"))
    c16_np = evaluate(gnr, Problem(9, 5454, 400, DType.F32), Schedule(compute_dtype=DType.F32, mr=8, nr_full_vecs=3, ku=1, kc=400, mc=9, nc=1376, loop_order="kc_mc_nc", pm=1, pn=4, pk=1, pack_a="none", pack_b="none", sw_prefetch_b=False))
    ok16 = c16_pf.total_ns < c16_pk.total_ns and c16_pf.total_ns < c16_np.total_ns
    results.append(
        CrossoverResult(
            16,
            "Few-row wide-L3 9x5454x400 f32: prefetch_ncols beats packed and nopack_ncols",
            ok16,
            f"pf={c16_pf.gflops:.1f} vs pk={c16_pk.gflops:.1f}, np={c16_np.gflops:.1f}",
        )
    )

    # 17. Shallow-K huge-C 3000x3000x40 f32: pack_b_all_msplit beats column-major grid2d.
    check_ab(
        17,
        "Shallow-K huge-C 3000x3000x40 f32: pack_b_all_msplit beats grid2d_col",
        gnr,
        Problem(3000, 3000, 40, DType.F32),
        Schedule(compute_dtype=DType.F32, mr=6, nr_full_vecs=4, ku=2, kc=40, mc=6, nc=3000, loop_order="mc_kc_nc", pm=4, pn=1, pk=1, pack_a="none", pack_b="shared_all"),
        Schedule(compute_dtype=DType.F32, mr=6, nr_full_vecs=4, ku=2, kc=40, mc=3000, nc=64, loop_order="grid2d_col", pm=1, pn=4, pk=1, grid_2d=True, pack_a="none", pack_b="per_worker_panel"),
    )

    # 18. Matrix-vector / 2-col 4096x2x4096 f32: rowdot (vec_axis='k') beats N-vectorized nopack.
    check_ab(
        18,
        "4096x2x4096 f32: rowdot (vec_axis='k') beats N-vectorized nopack",
        gnr,
        Problem(4096, 2, 4096, DType.F32),
        Schedule(compute_dtype=DType.F32, vec_axis="k", mr=8, nr_full_vecs=2, nr_half_vecs=0, ku=1, kc=4096, mc=8, nc=2, loop_order="mc_kc_nc", pm=4, pn=1, pk=1, pack_a="none", pack_b="transpose_cols"),
        Schedule(compute_dtype=DType.F32, vec_axis="n", mr=6, nr_full_vecs=1, nr_half_vecs=0, ku=1, kc=4096, mc=6, nc=2, loop_order="mc_kc_nc", pm=4, pn=1, pk=1, pack_a="none", pack_b="none"),
    )

    # 19. Decode 1x11008x2048 f64: streaming GEMV beats packing B.
    # The GEMV takes ku rows of B at a time and walks them along N, so its K
    # block is ku rows deep. (kc = K would describe a walk down 2048 pages of
    # one column strip, which the page-hop accounting rightly charges.)
    check_ab(
        19,
        "Decode 1x11008x2048 f64: streaming GEMV beats packed",
        gnr,
        Problem(1, 11008, 2048, DType.F64),
        Schedule(compute_dtype=DType.F64, mr=1, nr_full_vecs=1, ku=8, kc=8, mc=1, nc=2752, loop_order="kc_mc_nc", pm=1, pn=4, pk=1, pack_a="none", pack_b="none", sw_prefetch_b=True),
        Schedule(compute_dtype=DType.F64, mr=1, nr_full_vecs=4, ku=2, kc=256, mc=1, nc=64, loop_order="nc_kc_mc", pm=1, pn=4, pk=1, pack_a="none", pack_b="per_worker_panel"),
    )

    # 20. AMX 2048^3 bf16: group-packed AMX beats AVX-512 and beats ungrouped per-tile AMX.
    c20_grp = evaluate(gnr, Problem(2048, 2048, 2048, DType.BF16), Schedule(engine="amx", compute_dtype=DType.BF16, mr=32, nr_full_vecs=2, ku=1, kc=2048, mc=32, nc=320, loop_order="grid2d_rowblock", pm=1, pn=4, pk=1, grid_2d=True, pack_a="none", pack_b="per_worker_group"))
    c20_per = evaluate(gnr, Problem(2048, 2048, 2048, DType.BF16), Schedule(engine="amx", compute_dtype=DType.BF16, mr=32, nr_full_vecs=2, ku=1, kc=2048, mc=2048, nc=32, loop_order="nc_kc_mc", pm=1, pn=4, pk=1, pack_a="none", pack_b="per_worker_panel"))
    c20_avx = evaluate(gnr, Problem(2048, 2048, 2048, DType.BF16), Schedule(engine="simd", compute_dtype=DType.F32, mr=6, nr_full_vecs=4, ku=2, kc=2048, mc=2048, nc=64, loop_order="nc_kc_mc", pm=1, pn=4, pk=1, pack_a="shared", pack_b="per_worker_panel"))
    ok20 = c20_grp.total_ns < c20_per.total_ns and c20_grp.total_ns < c20_avx.total_ns
    results.append(
        CrossoverResult(
            20,
            "AMX 2048^3 bf16: group-packed AMX beats per-tile AMX and AVX-512",
            ok20,
            f"grp_amx={c20_grp.gflops:.0f} vs per_amx={c20_per.gflops:.0f}, avx512={c20_avx.gflops:.0f}",
        )
    )

    # 21. AMX prefill 96x11008x2048 bf16: row-outer group pack beats per-tile pack.
    check_ab(
        21,
        "AMX prefill 96x11008x2048 bf16: group-packed beats per-tile pack",
        gnr,
        Problem(96, 11008, 2048, DType.BF16),
        Schedule(engine="amx", compute_dtype=DType.BF16, mr=32, nr_full_vecs=2, ku=1, kc=2048, mc=32, nc=320, loop_order="grid2d_rowblock", pm=1, pn=4, pk=1, grid_2d=True, pack_a="none", pack_b="per_worker_group"),
        Schedule(engine="amx", compute_dtype=DType.BF16, mr=32, nr_full_vecs=2, ku=1, kc=2048, mc=96, nc=32, loop_order="nc_kc_mc", pm=1, pn=4, pk=1, pack_a="none", pack_b="per_worker_panel"),
    )

    # 22. AMX vs AVX-512 at M=4 (4x2048x2048 bf16): AVX-512 beats AMX.
    check_ab(
        22,
        "Few-row 4x2048x2048 bf16: AVX-512 beats AMX",
        gnr,
        Problem(4, 2048, 2048, DType.BF16),
        Schedule(engine="simd", compute_dtype=DType.F32, mr=4, nr_full_vecs=4, ku=2, kc=256, mc=4, nc=128, loop_order="nc_kc_mc", pm=1, pn=4, pk=1, pack_a="per_worker", pack_b="per_worker_panel"),
        Schedule(engine="amx", compute_dtype=DType.BF16, mr=32, nr_full_vecs=2, ku=1, kc=2048, mc=32, nc=320, loop_order="grid2d_rowblock", pm=1, pn=4, pk=1, grid_2d=True, pack_a="none", pack_b="per_worker_group"),
    )

    # 23. Shallow K=2 (2048x777x2 bf16): AVX-512 nopack beats AMX.
    check_ab(
        23,
        "Shallow K=2 2048x777x2 bf16: AVX-512 nopack beats AMX",
        gnr,
        Problem(2048, 777, 2, DType.BF16),
        Schedule(engine="simd", compute_dtype=DType.F32, mr=6, nr_full_vecs=4, ku=1, kc=2, mc=6, nc=777, loop_order="mc_kc_nc", pm=4, pn=1, pk=1, pack_a="none", pack_b="none"),
        Schedule(engine="amx", compute_dtype=DType.BF16, mr=32, nr_full_vecs=2, ku=1, kc=32, mc=32, nc=320, loop_order="grid2d_rowblock", pm=1, pn=4, pk=1, grid_2d=True, pack_a="none", pack_b="per_worker_group"),
    )

    # 24. AMX 128x128x128 bf16: serial AMX (P=1) beats 4-core AMX.
    check_ab(
        24,
        "AMX 128x128x128 bf16: serial AMX (P=1) beats 4-core AMX",
        gnr,
        Problem(128, 128, 128, DType.BF16),
        Schedule(engine="amx", compute_dtype=DType.BF16, mr=32, nr_full_vecs=2, ku=1, kc=128, mc=32, nc=128, loop_order="nc_kc_mc", pm=1, pn=1, pk=1, pack_a="none", pack_b="per_worker_group"),
        Schedule(engine="amx", compute_dtype=DType.BF16, mr=32, nr_full_vecs=2, ku=1, kc=128, mc=32, nc=128, loop_order="nc_kc_mc", pm=1, pn=4, pk=1, pack_a="none", pack_b="per_worker_group"),
    )

    return results


def compare_documented_tables(mode: str = "optimal") -> str:
    """Compare zero-fit solver predictions against documented Machine B and Haswell tables."""
    if mode == "both":
        return compare_documented_tables("repo") + "\n\n" + compare_documented_tables("optimal")
    if mode not in ("repo", "optimal"):
        raise ValueError(f"unsupported mode: {mode!r}")
    repo_only = mode == "repo"
    mode_tag = "repo kernels" if repo_only else "optimal unconstrained"

    gnr = granite_rapids_4c()
    hsw = haswell_2c()
    lines: list[str] = []

    gnr_f64_rows = [
        ("decode", 1, 11008, 2048, 25),
        ("prefill", 96, 11008, 2048, 237),
        ("sq512", 512, 512, 512, 285),
        ("sq1024", 1024, 1024, 1024, 299),
        ("sq2048", 2048, 2048, 2048, 302),
        ("M512-g", 512, 4096, 4096, 268),
        ("up-m256", 256, 11008, 2048, 255),
        ("up-m512", 512, 11008, 2048, 277),
        ("dn-m512", 512, 2048, 11008, 282),
        ("sq128", 128, 128, 128, 279),
        ("sq256", 256, 256, 256, 270),
        ("sq384", 384, 384, 384, 284),
        ("box512", 512, 128, 512, 268),
        ("oddN", 512, 11007, 2048, 275),
        ("sq300", 300, 300, 300, 258),
        ("sq320", 320, 320, 320, 278),
    ]
    lines.append(f"=== granite_rapids_4c (f64, {mode_tag} vs docs/SOL.md) ===")
    lines.append("shape     M     N     K | solver_GF | doc_GF |  err% | %SOL | picked_kernel")
    errs: list[float] = []
    for name, m, n, k, doc_gf in gnr_f64_rows:
        res = solve(gnr, Problem(m, n, k, DType.F64), verify_with_z3=False, repo_only=repo_only)
        gf = res.best.cost.gflops
        err = 100.0 * (gf - doc_gf) / doc_gf
        errs.append(abs(err))
        lines.append(
            f"{name:8s} {m:4d} {n:5d} {k:5d} | {gf:9.1f} | {doc_gf:6d} | {err:+5.1f} | {res.best.cost.pct_sol:4.0f} | {res.best.kernel_name}"
        )
    lines.append(f"median |err| = {_median(errs):.1f}% (mean = {sum(errs)/len(errs):.1f}%)")
    lines.append("")

    gnr_amx_rows = [
        ("prefill", 96, 11008, 2048, 1689),
        ("up-m256", 256, 11008, 2048, 2229),
        ("up-m512", 512, 11008, 2048, 2867),
        ("oddN", 512, 11007, 2048, 2787),
        ("sq2048", 2048, 2048, 2048, 3342),
        ("sq1024", 1024, 1024, 1024, 2764),
        ("M512-g", 512, 4096, 4096, 2478),
        ("dn-m512", 512, 2048, 11008, 1914),
        ("sq384", 384, 384, 384, 2023),
        ("sq512", 512, 512, 512, 2293),
        ("box512", 512, 128, 512, 1655),
        ("sq320", 320, 320, 320, 1614),
    ]
    lines.append(f"=== granite_rapids_4c (bf16 AMX, {mode_tag} vs docs/SOL.md) ===")
    lines.append("shape     M     N     K | solver_GF | doc_GF |  err% | %SOL | picked_kernel")
    errs_amx: list[float] = []
    for name, m, n, k, doc_gf in gnr_amx_rows:
        res = solve(gnr, Problem(m, n, k, DType.BF16), verify_with_z3=False, repo_only=repo_only)
        gf = res.best.cost.gflops
        err = 100.0 * (gf - doc_gf) / doc_gf
        errs_amx.append(abs(err))
        lines.append(
            f"{name:8s} {m:4d} {n:5d} {k:5d} | {gf:9.1f} | {doc_gf:6d} | {err:+5.1f} | {res.best.cost.pct_sol:4.0f} | {res.best.kernel_name}"
        )
    lines.append(f"median |err| = {_median(errs_amx):.1f}% (mean = {sum(errs_amx)/len(errs_amx):.1f}%)")
    lines.append("")

    hsw_rows = [
        ("prefill", 96, 11008, 2048, DType.F64, 57),
        ("sq512", 512, 512, 512, DType.F64, 68),
        ("sq1024", 1024, 1024, 1024, DType.F64, 69),
        ("sq2048", 2048, 2048, 2048, DType.F64, 66),
        ("up-m512", 512, 11008, 2048, DType.F64, 66),
        ("sq128", 128, 128, 128, DType.F64, 56),
        ("box512", 512, 128, 512, DType.F64, 69),
        ("prefill", 96, 11008, 2048, DType.F32, 118),
        ("sq512", 512, 512, 512, DType.F32, 144),
        ("sq1024", 1024, 1024, 1024, DType.F32, 142),
        ("sq2048", 2048, 2048, 2048, DType.F32, 142),
        ("up-m512", 512, 11008, 2048, DType.F32, 139),
        ("sq128", 128, 128, 128, DType.F32, 102),
        ("box512", 512, 128, 512, DType.F32, 139),
    ]
    lines.append(f"=== haswell_2c (AVX2 f64/f32, {mode_tag} vs docs/SOL.md) ===")
    lines.append("shape     dt   M     N     K | solver_GF | doc_GF |  err% | %SOL | picked_kernel")
    errs_hsw: list[float] = []
    for name, m, n, k, dt, doc_gf in hsw_rows:
        res = solve(hsw, Problem(m, n, k, dt), verify_with_z3=False, repo_only=repo_only)
        gf = res.best.cost.gflops
        err = 100.0 * (gf - doc_gf) / doc_gf
        errs_hsw.append(abs(err))
        lines.append(
            f"{name:8s} {dt.value:3s} {m:4d} {n:5d} {k:5d} | {gf:9.1f} | {doc_gf:6d} | {err:+5.1f} | {res.best.cost.pct_sol:4.0f} | {res.best.kernel_name}"
        )
    lines.append(f"median |err| = {_median(errs_hsw):.1f}% (mean = {sum(errs_hsw)/len(errs_hsw):.1f}%)")
    return "\n".join(lines)
