"""Turn solver schedules into runnable scratch kernels and score the model.

A point is one (shape, dtype, Schedule). This script

  gen     writes a Mojo bench (one function per point) and a JSON sidecar
          holding each point's schedule,
  score   joins the bench's POINT lines with the model's prediction for each
          schedule and prints the errors,
  cases   writes scratch/cases.mojo: the five headline cases, each on the
          solver's best schedule that the scratch kernels implement,
  show    lists the points of a set with the current model's predictions.

Point sets:

  fixed     explicit schedules on the five headline shapes (train) and on
            twelve other shapes (held out). They are measured once. Every
            model iteration is scored against the same measurements, so a
            model change cannot move the data.
  short     the model's shortlist (its 8 best implementable schedules) on
            each headline shape, timed against matmul_dispatch.
  pick:M:R  per shape, the shortlisted schedule that did best in a shortlist
            run (sidecar M, output R; join several files with +).
  best      the solver's best implementable schedule on the headline shapes.
  heldbest  the same on the held-out shapes.

Run from the repo root with .venv/bin/python.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import statistics
import sys
from pathlib import Path

# SOLVER_ROOT points at another checkout whose solver/ package should be scored
# (for example a worktree of an earlier commit) against the same measurements.
sys.path.insert(0, os.environ.get("SOLVER_ROOT", str(Path(__file__).resolve().parent.parent)))

from solver.cost_model import evaluate  # noqa: E402
from solver.hardware import DType, get_preset  # noqa: E402
from solver.optimize import generate_candidates, solve  # noqa: E402
from solver.schedule import Problem, Schedule, check_feasibility  # noqa: E402

# Cache lines a row stream of B is requested ahead of the tile when a
# schedule reads B in place with sw_prefetch_b. Sweeps override it per point.
# Distance of the K-split kernel's stream prefetch: half a 4 KiB page, so a
# row's next page is requested while the loads are still half a page away.
PREFETCH_AHEAD_LINES = 32

# Size of the shortlist the model hands to the measurement (see `short`).
SHORTLIST = 8
SHORTLIST_SLACK = 0.15

MOJO_DTYPE = {DType.F64: "DType.float64", DType.F32: "DType.float32", DType.BF16: "DType.bfloat16"}

HEADLINE = [
    ("prefill", 96, 11008, 2048, DType.F64),
    ("decode", 1, 11008, 2048, DType.F64),
    ("sq2048", 2048, 2048, 2048, DType.F64),
    ("sq512-f32", 512, 512, 512, DType.F32),
    ("sq2048-bf16", 2048, 2048, 2048, DType.BF16),
]

HELDOUT = [
    ("up-m512", 512, 11008, 2048, DType.F64),
    ("dn-m512", 512, 2048, 11008, DType.F64),
    ("sq1024", 1024, 1024, 1024, DType.F64),
    ("m512g-f32", 512, 4096, 4096, DType.F32),
    ("up-m256-f32", 256, 11008, 2048, DType.F32),
    ("thin-f32", 3000, 24, 640, DType.F32),
    ("deepk", 64, 64, 4096, DType.F64),
    ("fewrow", 8, 4096, 4096, DType.F64),
    ("decode-f32", 1, 11008, 2048, DType.F32),
    ("prefill-bf16", 96, 11008, 2048, DType.BF16),
    ("sq1024-bf16", 1024, 1024, 1024, DType.BF16),
    ("dn-m512-bf16", 512, 2048, 11008, DType.BF16),
]


# ---------------------------------------------------------------------------
# Schedules of the three scratch kernel families
# ---------------------------------------------------------------------------
def ks(dt, m, mr, nv, ku, kc, nc, pk, pf=False) -> Schedule:
    """K split, operands read in place (scratch/ksplit.mojo)."""
    return Schedule(
        engine="simd", compute_dtype=dt, vec_axis="n", mr=mr, nr_full_vecs=nv, nr_half_vecs=0,
        ku=ku, kc=kc, mc=m, nc=nc, loop_order="kc_mc_nc", pm=1, pn=1, pk=pk, grid_2d=False,
        pack_a="none", pack_b="none", sw_prefetch_b=pf, stage_c_f32=False,
    )


def pk(dt, m, mr, nv, ku, kc, nc, pn, pack_a, pf=False) -> Schedule:
    """N split with packed B panels (scratch/packed.mojo)."""
    return Schedule(
        engine="simd", compute_dtype=dt, vec_axis="n", mr=mr, nr_full_vecs=nv, nr_half_vecs=0,
        ku=ku, kc=kc, mc=m, nc=nc, loop_order="nc_kc_mc", pm=1, pn=pn, pk=1, grid_2d=False,
        pack_a="shared" if pack_a else "none", pack_b="per_worker_panel",
        sw_prefetch_b=pf, stage_c_f32=False,
    )


def ax(kc, nc, pn, pfa=False) -> Schedule:
    """AMX bf16 tile grid with packed B groups (scratch/amx.mojo)."""
    return Schedule(
        engine="amx", compute_dtype=DType.BF16, vec_axis="n", mr=32, nr_full_vecs=2,
        nr_half_vecs=0, ku=1, kc=kc, mc=32, nc=nc, loop_order="grid2d_rowblock", pm=1, pn=pn,
        pk=1, grid_2d=True, pack_a="none", pack_b="per_worker_group", sw_prefetch_b=False,
        stage_c_f32=False, sw_prefetch_a=pfa,
    )


def family(prob: Problem, s: Schedule) -> str | None:
    """Name of the scratch kernel that implements `s`, or None."""
    if s.nr_half_vecs != 0 or s.stage_c_f32 or s.vec_axis != "n":
        return None
    packed_shape = (
        s.engine == "simd" and s.loop_order == "nc_kc_mc" and s.pack_b == "per_worker_panel"
    )
    ksplit_shape = (
        s.engine == "simd" and s.loop_order == "kc_mc_nc" and s.pack_a == "none"
        and s.pack_b == "none" and s.pm == 1 and s.pn == 1 and not s.grid_2d
    )
    if s.sw_prefetch_b and not (packed_shape or ksplit_shape):
        return None
    if s.sw_prefetch_a and s.engine != "amx":
        return None
    if s.engine == "amx":
        ok = (
            prob.storage_dtype is DType.BF16 and s.loop_order == "grid2d_rowblock"
            and s.pack_a == "none" and s.pack_b == "per_worker_group" and s.mr == 32
            and s.nr_full_vecs == 2 and s.pm == 1 and s.pk == 1
        )
        return "amx" if ok else None
    if s.compute_dtype is not prob.storage_dtype or prob.storage_dtype is DType.BF16:
        return None
    if (
        s.loop_order == "kc_mc_nc" and s.pack_a == "none" and s.pack_b == "none"
        and s.pm == 1 and s.pn == 1 and not s.grid_2d
    ):
        return "ksplit"
    if (
        s.loop_order == "nc_kc_mc" and s.pack_b == "per_worker_panel"
        and s.pack_a in ("none", "shared") and s.pm == 1 and s.pk == 1 and not s.grid_2d
    ):
        return "packed"
    return None


def prefetch_lines_per_step(prob: Problem, s: Schedule) -> int:
    """Cache lines of the next B slab one unrolled K step requests in the
    packed kernel, so that the tile calls of one slab sweep cover the slab:
    a row piece of the slab is `nc` columns, the sweep has
    (m // mr) * (nc / nr) tile calls of kc / ku steps each, and the slab has
    kc rows."""
    lanes = 64 // prob.storage_dtype.bytes
    nr = s.nr_full_vecs * lanes
    nc = min(s.nc, prob.n)
    row_lines = -(-nc * prob.storage_dtype.bytes // 64)
    calls = max(1, (prob.m // s.mr) * -(-nc // nr))
    return max(1, -(-row_lines * s.ku // calls))


def mojo_call(prob: Problem, s: Schedule, ahead_lines: int | None = None) -> str:
    fam = family(prob, s)
    dt = MOJO_DTYPE[prob.storage_dtype]
    if fam == "ksplit":
        ahead = (ahead_lines or PREFETCH_AHEAD_LINES) if s.sw_prefetch_b else 0
        return (
            f"ksplit_gemm[{dt}, {s.mr}, {s.nr_full_vecs}, {s.ku}, {ahead}]"
            f"(c, a, b, {s.kc}, {s.nc}, {s.pk}, ws)"
        )
    if fam == "packed":
        pa = "True" if s.pack_a == "shared" else "False"
        pf = prefetch_lines_per_step(prob, s) if s.sw_prefetch_b else 0
        return (
            f"packed_gemm[{dt}, {s.mr}, {s.nr_full_vecs}, {s.ku}, {pa}, {pf}]"
            f"(c, a, b, {s.kc}, {s.nc}, {s.pn}, ws)"
        )
    if fam == "amx":
        ahead_a = "True" if s.sw_prefetch_a else "False"
        return f"amx_gemm(c, a, b, {s.kc}, {s.nc}, {s.pn}, {ahead_a}, ws)"
    raise ValueError(f"no scratch kernel implements {s}")


def describe(s: Schedule) -> str:
    return (
        f"engine={s.engine} tile={s.mr}x({s.nr_full_vecs}Z+{s.nr_half_vecs}Y) ku={s.ku} "
        f"kc={s.kc} mc={s.mc} nc={s.nc} order={s.loop_order} "
        f"par=({s.pm},{s.pn},{s.pk},2d={s.grid_2d}) packA={s.pack_a} packB={s.pack_b}"
        + (" prefetchB" if s.sw_prefetch_b else "")
        + (" prefetchA" if s.sw_prefetch_a else "")
    )


def best_implementable(hw, prob: Problem):
    """The cheapest candidate the scratch kernels implement, and the overall best."""
    best = None
    for _lb, s in generate_candidates(hw, prob, allow_amx=True, use_z3_tiles=False):
        if family(prob, s) is None or check_feasibility(hw, prob, s):
            continue
        c = evaluate(hw, prob, s)
        if c.feasible and (best is None or c.total_ns < best[1].total_ns):
            best = (s, c)
    overall = solve(hw, prob, verify_with_z3=False)
    return best, overall


# ---------------------------------------------------------------------------
# Point sets
# ---------------------------------------------------------------------------
def fixed_points(cores: int) -> list[dict]:
    """Explicit schedules. `group` is train or heldout."""
    p = cores
    f64, f32 = DType.F64, DType.F32
    pts: list[tuple[str, str, tuple, Schedule]] = []

    def add(group, shape, tag, sched):
        pts.append((group, f"{shape[0]}:{tag}", shape, sched))

    pf = HEADLINE[0]
    for kc in (64, 128, 256, 512):
        add("train", pf, f"ks5x5-kc{kc}-nc80", ks(f64, 96, 5, 5, 2, kc, 80, p))
    add("train", pf, "ks5x5-kc512-nc40", ks(f64, 96, 5, 5, 2, 512, 40, p))
    add("train", pf, "ks5x5-kc512-nc320", ks(f64, 96, 5, 5, 2, 512, 320, p))
    add("train", pf, "ks6x4-kc128-nc64", ks(f64, 96, 6, 4, 4, 128, 64, p))
    add("train", pf, "pk6x4-kc1024-nc128-A", pk(f64, 96, 6, 4, 4, 1024, 128, p, True))
    add("train", pf, "pk6x4-kc256-nc128-A", pk(f64, 96, 6, 4, 4, 256, 128, p, True))
    add("train", pf, "pk6x4-kc512-nc128", pk(f64, 96, 6, 4, 4, 512, 128, p, False))

    dc = HEADLINE[1]
    for w in sorted({p, max(1, p // 2), 1}, reverse=True):
        add("train", dc, f"ks1x15-kc512-nc240-pk{w}", ks(f64, 1, 1, 15, 1, 512, 240, w))
    add("train", dc, "ks1x15-kc1-nc11008", ks(f64, 1, 1, 15, 1, 1, 11008, p))

    sq = HEADLINE[2]
    for kc in (1024, 512, 256):
        add("train", sq, f"pk6x4-kc{kc}-nc128-A", pk(f64, 2048, 6, 4, 4, kc, 128, p, True))
    add("train", sq, "pk6x4-kc256-nc512-A", pk(f64, 2048, 6, 4, 4, 256, 512, p, True))
    add("train", sq, "pk6x4-kc1024-nc128", pk(f64, 2048, 6, 4, 4, 1024, 128, p, False))

    s5 = HEADLINE[3]
    for kc in (128, 256, 512):
        add("train", s5, f"pk6x4-kc{kc}-nc64", pk(f32, 512, 6, 4, 4, kc, 64, p, False))
    add("train", s5, "pk6x4-kc128-nc64-A", pk(f32, 512, 6, 4, 4, 128, 64, p, True))

    bf = HEADLINE[4]
    for nc in (32, 96, 192, 320, 512):
        add("train", bf, f"ax-kc2048-nc{nc}", ax(2048, nc, p))
    add("train", bf, "ax-kc512-nc192", ax(512, 192, p))

    h = {x[0]: x for x in HELDOUT}
    add("heldout", h["up-m512"], "pk6x4-kc512-nc128-A", pk(f64, 512, 6, 4, 4, 512, 128, p, True))
    add("heldout", h["up-m512"], "ks5x5-kc128-nc80", ks(f64, 512, 5, 5, 2, 128, 80, p))
    add("heldout", h["dn-m512"], "pk6x4-kc512-nc128-A", pk(f64, 512, 6, 4, 4, 512, 128, p, True))
    add("heldout", h["sq1024"], "pk6x4-kc512-nc128", pk(f64, 1024, 6, 4, 4, 512, 128, p, False))
    add("heldout", h["sq1024"], "pk6x4-kc256-nc256-A", pk(f64, 1024, 6, 4, 4, 256, 256, p, True))
    add("heldout", h["m512g-f32"], "pk6x4-kc512-nc256-A", pk(f32, 512, 6, 4, 4, 512, 256, p, True))
    add("heldout", h["up-m256-f32"], "pk6x4-kc256-nc128-A", pk(f32, 256, 6, 4, 4, 256, 128, p, True))
    add("heldout", h["up-m256-f32"], "ks5x5-kc64-nc160", ks(f32, 256, 5, 5, 2, 64, 160, p))
    add("heldout", h["thin-f32"], "ks12x1-kc160-nc16", ks(f32, 3000, 12, 1, 4, 160, 16, p))
    add("heldout", h["deepk"], "ks6x4-kc1024-nc64", ks(f64, 64, 6, 4, 4, 1024, 64, p))
    add("heldout", h["fewrow"], "ks4x6-kc64-nc96", ks(f64, 8, 4, 6, 2, 64, 96, p))
    add("heldout", h["decode-f32"], "ks1x15-kc512-nc240", ks(f32, 1, 1, 15, 1, 512, 240, p))
    add("heldout", h["prefill-bf16"], "ax-kc2048-nc192", ax(2048, 192, p))
    add("heldout", h["sq1024-bf16"], "ax-kc1024-nc128", ax(1024, 128, p))
    add("heldout", h["dn-m512-bf16"], "ax-kc2048-nc192", ax(2048, 192, p))

    out = []
    for group, name, shape, sched in pts:
        out.append({"group": group, "name": name, "shape": shape, "sched": sched, "ab": False})
    return out


def best_points(hw, shapes, group: str) -> list[dict]:
    out = []
    for shape in shapes:
        label, m, n, k, dt = shape
        prob = Problem(m, n, k, dt)
        best, overall = best_implementable(hw, prob)
        if best is None:
            print(f"# {label}: no implementable candidate", file=sys.stderr)
            continue
        out.append({
            "group": group, "name": f"{label}:best", "shape": shape, "sched": best[0], "ab": True,
            "overall_kernel": overall.best.kernel_name, "overall_gflops": overall.best.cost.gflops,
            "overall_sched": describe(overall.best.schedule),
        })
    return out


def top_points(hw, case: str, count: int) -> list[dict]:
    """The model's `count` best implementable schedules for one case, each
    timed against matmul_dispatch. This shows whether the model's ranking
    near its optimum holds on the machine."""
    shape = {h[0]: h for h in HEADLINE + HELDOUT}[case]
    label, m, n, k, dt = shape
    prob = Problem(m, n, k, dt)
    cands = []
    for _lb, s in generate_candidates(hw, prob, allow_amx=True, use_z3_tiles=False):
        if family(prob, s) is None or check_feasibility(hw, prob, s):
            continue
        c = evaluate(hw, prob, s)
        if c.feasible:
            cands.append((c.total_ns, len(cands), s))
    cands.sort(key=lambda t: t[:2])
    # Candidates the model puts further behind its best than its own typical
    # error are left out.
    cands = [t for t in cands if t[0] <= cands[0][0] * (1.0 + SHORTLIST_SLACK)]
    return [
        {"group": "train", "name": f"{case}:top{i}", "shape": shape, "sched": s, "ab": True}
        for i, (_ns, _i, s) in enumerate(cands[:count])
    ]


def short_points(hw, shapes, group: str) -> list[dict]:
    """The model's SHORTLIST best implementable schedules for every shape.
    The model's error is larger than the spread of its top candidates, so
    the last step of the choice is a measurement: every shortlisted schedule
    is timed against matmul_dispatch and `picked_points` keeps the best."""
    out = []
    for shape in shapes:
        for p in top_points(hw, shape[0], SHORTLIST):
            p["group"] = group
            p["name"] = p["name"].replace(":top", ":s")
            out.append(p)
    return out


def picked_points(meta_paths: list[str], result_paths: list[str]) -> list[dict]:
    """Per shape, the shortlisted schedule with the highest lower bound
    (mean - 2 sd) on its ratio against matmul_dispatch in a shortlist run."""
    shape_of = {h[0]: h for h in HEADLINE + HELDOUT}
    res = read_results(result_paths)
    best: dict[str, tuple[float, dict]] = {}
    for mp in meta_paths:
        for entry in json.loads(Path(mp).read_text(encoding="utf-8")):
            rec = res.get(entry["name"])
            if rec is None:
                continue
            case = entry["name"].split(":")[0]
            sm = max(rec["samples"], key=lambda x: x["ratio"] - 2 * x["ratio_sd"])
            score = sm["ratio"] - 2 * sm["ratio_sd"]
            if case not in best or score > best[case][0]:
                best[case] = (score, entry)
    return [
        {
            "group": entry["group"], "name": f"{case}:pick", "shape": shape_of[case],
            "sched": sched_from_json(entry["sched"]), "ab": True, "from": entry["name"],
        }
        for case, (_score, entry) in best.items()
    ]


def sweep_points(name: str, cores: int) -> list[dict]:
    """Explicit schedules around one headline case, each timed against
    matmul_dispatch. These are diagnostics: they show what the kernels can
    reach, so a mis-ranking by the model can be traced to a mechanism."""
    p = cores
    f64, f32 = DType.F64, DType.F32
    shape = {h[0]: h for h in HEADLINE + HELDOUT}
    pts: list[tuple[str, Schedule]] = []
    aheads: dict[str, int] = {}
    if name == "decode":
        for nv, ku in ((15, 1), (10, 2), (6, 4)):
            for kc in (4, 8, 16):
                if kc % ku:
                    continue
                for ahead in (0, 4, 8, 16, 32):
                    tag = f"ks1x{nv}-ku{ku}-kc{kc}" + (f"-pf{ahead}" if ahead else "")
                    pts.append((tag, ks(f64, 1, 1, nv, ku, kc, 11008, p, ahead > 0)))
                    aheads[tag] = ahead
    elif name == "prefill":
        for kc, nc in ((128, 128), (128, 256), (256, 128), (256, 256), (512, 128), (1024, 128)):
            for pf in (False, True):
                tag = f"pk6x4-kc{kc}-nc{nc}-A" + ("-pf" if pf else "")
                pts.append((tag, pk(f64, 96, 6, 4, 4, kc, nc, p, True, pf)))
        for kc, nc in ((128, 256), (256, 128)):
            pts.append((f"pk6x4-kc{kc}-nc{nc}-pf", pk(f64, 96, 6, 4, 4, kc, nc, p, False, True)))
            pts.append((f"pk6x4-ku2-kc{kc}-nc{nc}-A-pf", pk(f64, 96, 6, 4, 2, kc, nc, p, True, True)))
    elif name == "prefill@2":
        for kc, nc in ((128, 256), (128, 512), (64, 256), (256, 64), (512, 32), (512, 64)):
            pts.append((f"pk6x4-kc{kc}-nc{nc}-A-pf", pk(f64, 96, 6, 4, 4, kc, nc, p, True, True)))
        pts.append(("pk6x4-kc128-nc256-A", pk(f64, 96, 6, 4, 4, 128, 256, p, True, False)))
        pts.append(("pk6x4-kc128-nc256-pf", pk(f64, 96, 6, 4, 4, 128, 256, p, False, True)))
        pts.append(("pk6x4-kc512-nc32-A", pk(f64, 96, 6, 4, 4, 512, 32, p, True, False)))
        pts.append(("pk10x2-ku1-kc1024-nc16-A-pf", pk(f64, 96, 10, 2, 1, 1024, 16, p, True, True)))
        pts.append(("pk9x3-ku1-kc1024-nc24-A-pf", pk(f64, 96, 9, 3, 1, 1024, 24, p, True, True)))
        pts.append(("pk8x3-ku2-kc128-nc240-A-pf", pk(f64, 96, 8, 3, 2, 128, 240, p, True, True)))
    elif name == "sq512-f32@3":
        pts.append(("pk6x4-ku4-kc512-nc128", pk(f32, 512, 6, 4, 4, 512, 128, p, False)))
        for mr, nv, ku in ((16, 1, 1), (16, 1, 2), (12, 2, 1), (8, 2, 2), (8, 3, 1), (20, 1, 1)):
            for nc in (128, 16 * nv * 2):
                tag = f"pk{mr}x{nv}-ku{ku}-kc512-nc{nc}"
                pts.append((tag, pk(f32, 512, mr, nv, ku, 512, nc, p, False)))
    elif name == "decode@3":
        for kc in (6, 8, 12):
            for pf in (False, True):
                tag = f"ks1x15-ku1-kc{kc}" + ("-pf" if pf else "")
                pts.append((tag, ks(f64, 1, 1, 15, 1, kc, 11008, p, pf)))
    elif name == "sq2048":
        for kc, nc in ((2048, 64), (1024, 64), (1024, 128), (512, 128), (512, 256), (256, 256)):
            for pa in (False, True):
                for pf in (False, True):
                    tag = f"pk6x4-ku2-kc{kc}-nc{nc}" + ("-A" if pa else "") + ("-pf" if pf else "")
                    pts.append((tag, pk(f64, 2048, 6, 4, 2, kc, nc, p, pa, pf)))
        pts.append(("pk6x4-ku4-kc1024-nc128-A", pk(f64, 2048, 6, 4, 4, 1024, 128, p, True)))
        pts.append(("pk8x3-ku2-kc1024-nc96-A", pk(f64, 2048, 8, 3, 2, 1024, 96, p, True)))
    elif name == "sq512-f32":
        for kc, nc in ((512, 64), (512, 128), (256, 64), (256, 128), (128, 128)):
            for pa in (False, True):
                for pf in (False, True):
                    tag = f"pk6x4-ku4-kc{kc}-nc{nc}" + ("-A" if pa else "") + ("-pf" if pf else "")
                    pts.append((tag, pk(f32, 512, 6, 4, 4, kc, nc, p, pa, pf)))
        pts.append(("pk6x4-ku2-kc512-nc64", pk(f32, 512, 6, 4, 2, 512, 64, p, False)))
        pts.append(("pk8x3-ku2-kc512-nc48", pk(f32, 512, 8, 3, 2, 512, 48, p, False)))
        pts.append(("ks6x4-ku4-kc128-nc512", ks(f32, 512, 6, 4, 4, 128, 512, p)))
    elif name == "sq2048-bf16":
        for kc, nc in ((2048, 128), (2048, 192), (2048, 256), (1024, 256)):
            for pfa in (False, True):
                tag = f"ax-kc{kc}-nc{nc}" + ("-pfa" if pfa else "")
                pts.append((tag, ax(kc, nc, p, pfa)))
    else:
        raise ValueError(name)
    case = name.split("@")[0]
    return [
        {
            "group": "train", "name": f"{case}:{tag}", "shape": shape[case], "sched": sched,
            "ab": True, "ahead": aheads.get(tag),
        }
        for tag, sched in pts
    ]


def points_of(set_name: str, hw) -> list[dict]:
    if set_name.startswith("sweep:"):
        return sweep_points(set_name.split(":", 1)[1], hw.cores)
    if set_name.startswith("top:"):
        _, case, count = set_name.split(":")
        return top_points(hw, case, int(count))
    if set_name == "short":
        return short_points(hw, HEADLINE, "train")
    if set_name.startswith("short:"):
        names = set_name.split(":")[1].split("+")
        return short_points(hw, [h for h in HEADLINE + HELDOUT if h[0] in names], "train")
    if set_name == "heldshort":
        return short_points(hw, HELDOUT, "heldout")
    if set_name.startswith("pick:"):
        _, metas, results = set_name.split(":")
        return picked_points(metas.split("+"), results.split("+"))
    if set_name == "fixed":
        return fixed_points(hw.cores)
    if set_name == "best":
        return best_points(hw, HEADLINE, "train")
    if set_name == "heldbest":
        return best_points(hw, HELDOUT, "heldout")
    raise ValueError(set_name)


def sched_to_json(s: Schedule) -> dict:
    d = dataclasses.asdict(s)
    d["compute_dtype"] = s.compute_dtype.value
    return d


def sched_from_json(d: dict) -> Schedule:
    d = dict(d)
    d["compute_dtype"] = DType(d["compute_dtype"])
    return Schedule(**d)


# ---------------------------------------------------------------------------
# Mojo generation
# ---------------------------------------------------------------------------
POINT_TEMPLATE_AB = '''
def point_{idx}(mut ws: Workspace, epochs: Int, runs: Int) raises:
    """{name}: {m}x{n}x{k} {dtv}. {desc}"""
    var a = Matrix[{dt}]({m}, {k})
    var b = Matrix[{dt}]({k}, {n})
    var c = Matrix[{dt}]({m}, {n})
    var d = Matrix[{dt}]({m}, {n})
    fill(a, 17)
    fill(b, 13)
    var flops = 2.0 * Float64({m}) * Float64({n}) * Float64({k})
    var fma_peak = fma_peak_gflops[DType.float64]()
    var amx_peak = {amx_peak}
    {call}
    matmul_dispatch(d, a, b)
    # Alone first: the kernel's steady-state GFLOPS, which is what the model
    # predicts. Then interleaved with matmul_dispatch for the A/B ratio.
    var alone = List[Float64]()
    for _ in range(epochs):
        var a_min = Float64(1e30)
        for _ in range(runs):
            var ta = perf_counter_ns()
            {call}
            a_min = min(a_min, Float64(perf_counter_ns() - ta))
        alone.append(flops / a_min)
    var s_ep = List[Float64]()
    var d_ep = List[Float64]()
    for e in range(epochs):
        var s_min = Float64(1e30)
        var d_min = Float64(1e30)
        for r in range(runs):
            if (r + e) % 2 == 1:
                var td = perf_counter_ns()
                matmul_dispatch(d, a, b)
                d_min = min(d_min, Float64(perf_counter_ns() - td))
            var t0 = perf_counter_ns()
            {call}
            s_min = min(s_min, Float64(perf_counter_ns() - t0))
            if (r + e) % 2 == 0:
                var td = perf_counter_ns()
                matmul_dispatch(d, a, b)
                d_min = min(d_min, Float64(perf_counter_ns() - td))
        s_ep.append(flops / s_min)
        d_ep.append(flops / d_min)
    report_ab("{name}", alone, s_ep, d_ep, fma_peak, amx_peak)
'''

POINT_TEMPLATE = '''
def point_{idx}(mut ws: Workspace, epochs: Int, runs: Int) raises:
    """{name}: {m}x{n}x{k} {dtv}. {desc}"""
    var a = Matrix[{dt}]({m}, {k})
    var b = Matrix[{dt}]({k}, {n})
    var c = Matrix[{dt}]({m}, {n})
    fill(a, 17)
    fill(b, 13)
    var flops = 2.0 * Float64({m}) * Float64({n}) * Float64({k})
    var fma_peak = fma_peak_gflops[DType.float64]()
    var amx_peak = {amx_peak}
    {call}
    var s_ep = List[Float64]()
    var d_ep = List[Float64]()
    for _ in range(epochs):
        var s_min = Float64(1e30)
        for _ in range(runs):
            var t0 = perf_counter_ns()
            {call}
            s_min = min(s_min, Float64(perf_counter_ns() - t0))
        s_ep.append(flops / s_min)
    report("{name}", s_ep, d_ep, fma_peak, amx_peak)
'''

HEADER = '''"""Generated by scratch/harness.py gen. Do not edit by hand.

Usage: mojo -I . {path} [--epochs N] [--runs M] [--only SUBSTRING]
"""

from matmul import Matrix, matmul_dispatch
from matmul.sol import amx_bf16_peak_gflops, fma_peak_gflops
from scratch.amx import amx_gemm, amx_tiles_granted
from scratch.ksplit import ksplit_gemm
from scratch.packed import packed_gemm
from scratch.pointlib import fill, launch_cost_ns, report, report_ab
from scratch.workspace import Workspace
from std.collections import List
from std.sys import argv
from std.time import perf_counter_ns
'''

MAIN_HEAD = '''

def main() raises:
    var args = argv()
    var epochs = 5
    var runs = 6
    var only = String("")
    var i = 1
    while i < len(args):
        var arg = String(args[i])
        if arg == "--epochs" and i + 1 < len(args):
            epochs = Int(String(args[i + 1]))
            i += 1
        elif arg == "--runs" and i + 1 < len(args):
            runs = Int(String(args[i + 1]))
            i += 1
        elif arg == "--only" and i + 1 < len(args):
            only = String(args[i + 1])
            i += 1
        i += 1
    var have_amx = amx_tiles_granted()
    var ws = Workspace()
    print("POINTS epochs", epochs, "runs", runs)
    print("LAUNCH", launch_cost_ns())
'''


def cmd_gen(args) -> int:
    hw = get_preset(args.machine)
    pts = []
    for set_name in args.set.split(","):
        pts += points_of(set_name, hw)
    body = [HEADER.format(path=args.out)]
    main = [MAIN_HEAD]
    meta = []
    for idx, p in enumerate(pts):
        label, m, n, k, dt = p["shape"]
        prob = Problem(m, n, k, dt)
        s = p["sched"]
        viol = check_feasibility(hw, prob, s)
        if viol:
            print(f"# skip {p['name']}: {viol}", file=sys.stderr)
            continue
        is_amx = s.engine == "amx"
        template = POINT_TEMPLATE_AB if p["ab"] else POINT_TEMPLATE
        body.append(template.format(
            idx=idx, name=p["name"], m=m, n=n, k=k, dtv=dt.value, dt=MOJO_DTYPE[dt],
            desc=describe(s), call=mojo_call(prob, s, p.get("ahead")),
            amx_peak="amx_bf16_peak_gflops()" if is_amx else "0.0",
        ))
        guard = f'(only == "" or String("{p["name"]}").find(only) >= 0)'
        if is_amx:
            guard += " and have_amx"
        main.append(f"    if {guard}:\n        point_{idx}(ws, epochs, runs)\n")
        entry = {
            "name": p["name"], "group": p["group"], "shape": [m, n, k], "dtype": dt.value,
            "sched": sched_to_json(s), "ab": p["ab"],
        }
        for key in ("overall_kernel", "overall_gflops", "overall_sched"):
            if key in p:
                entry[key] = p[key]
        meta.append(entry)
    Path(args.out).write_text("".join(body) + "".join(main), encoding="utf-8")
    Path(args.meta).write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {args.out} ({len(meta)} points) and {args.meta}")
    return 0


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def read_results(paths: list[str]) -> dict[str, dict]:
    """Parse POINT lines. A name measured in several files keeps every sample."""
    out: dict[str, dict] = {}
    for path in paths:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[0] == "LAUNCH":
                out.setdefault("__launch__", {"samples": []})["samples"].append(float(parts[1]))
                continue
            if len(parts) == 11 and parts[0] == "ABPOINT":
                name = parts[1]
                vals = [float(x) for x in parts[2:]]
                rec = out.setdefault(name, {"samples": []})
                rec["samples"].append({
                    "gflops": vals[0], "sd": vals[1], "best": vals[0], "interleaved": vals[2],
                    "dispatch": vals[3], "ratio": vals[4], "ratio_sd": vals[5], "ratio_min": vals[6],
                    "fma_peak": vals[7], "amx_peak": vals[8],
                })
                continue
            if len(parts) != 10 or parts[0] != "POINT":
                continue
            name = parts[1]
            vals = [float(x) for x in parts[2:]]
            rec = out.setdefault(name, {"samples": []})
            rec["samples"].append({
                "gflops": vals[0], "sd": vals[1], "best": vals[2], "dispatch": vals[3],
                "ratio": vals[4], "ratio_sd": vals[5], "fma_peak": vals[6], "amx_peak": vals[7],
            })
    return out


def predict(hw, entry, sample, normalize: bool):
    """Model GFLOPS for one point. With `normalize`, the spec's clock is set to
    the all-core FMA rate measured in the bench process just before the point
    ran, so clock drift between calibration and bench does not count as model
    error. L1 and L2 rates stay in bytes per cycle (they follow the core
    clock). L3 and DRAM rates are held in bytes per second."""
    m, n, k = entry["shape"]
    prob = Problem(m, n, k, DType(entry["dtype"]))
    s = sched_from_json(entry["sched"])
    h = hw
    if normalize and sample["fma_peak"] > 0.0:
        per_cycle = hw.cores * hw.peak_flops_per_cycle_per_core(DType.F64, "simd")
        ghz = sample["fma_peak"] / per_cycle
        scale = hw.ghz / ghz
        l3 = dataclasses.replace(
            hw.l3, bw_per_core_bpc=hw.l3.bw_per_core_bpc * scale, bw_agg_bpc=hw.l3.bw_agg_bpc * scale)
        dram = dataclasses.replace(
            hw.dram, bw_per_core_bpc=hw.dram.bw_per_core_bpc * scale, bw_agg_bpc=hw.dram.bw_agg_bpc * scale)
        h = dataclasses.replace(hw, ghz=ghz, l3=l3, dram=dram)
    return evaluate(h, prob, s), h


def with_runtime_launch(hw, launch_ns: float):
    """The scratch kernels start every parallel phase with the standard
    library's `parallelize`. Its measured launch cost replaces the C probe's
    spin-pool figure, which describes a different thread runtime."""
    if launch_ns <= 0.0:
        return hw
    sync = dataclasses.replace(hw.sync, fork_warm_ns=launch_ns, phase_barrier_ns=launch_ns)
    return dataclasses.replace(hw, sync=sync)


def cmd_score(args) -> int:
    hw = get_preset(args.machine)
    metas = []
    for mp in args.meta.split(","):
        metas += json.loads(Path(mp).read_text(encoding="utf-8"))
    res = read_results(args.results.split(","))
    launch = args.launch_ns
    if launch <= 0.0 and "__launch__" in res:
        launch = statistics.median(res["__launch__"]["samples"])
    hw = with_runtime_launch(hw, launch)
    rows = []
    for entry in metas:
        rec = res.get(entry["name"])
        if rec is None:
            continue
        # Several samples of one point: use the one with the highest GFLOPS
        # relative to the FMA peak measured beside it (the least disturbed run).
        sample = max(rec["samples"], key=lambda x: x["gflops"] / max(1.0, x["fma_peak"]))
        cost_n, h = predict(hw, entry, sample, True)
        cost_r, _ = predict(hw, entry, sample, False)
        rows.append({
            "entry": entry, "sample": sample, "pred": cost_n.gflops, "pred_raw": cost_r.gflops,
            "err": cost_n.gflops / sample["gflops"] - 1.0,
            "err_raw": cost_r.gflops / sample["gflops"] - 1.0,
            "bottleneck": cost_n.bottleneck,
        })
    print(f"machine {hw.name} | {len(rows)} points | err = predicted / measured - 1")
    print(f"{'point':44s} {'meas':>7s} {'pred':>7s} {'err%':>7s} {'raw%':>7s} {'peak':>5s}  bottleneck")
    for group in ("train", "heldout"):
        grp = [r for r in rows if r["entry"]["group"] == group]
        if not grp:
            continue
        print(f"-- {group}")
        # Held-out rows stay hidden while the model is being changed, so no
        # change can be steered by them. Only their summary line is printed.
        for r in (grp if (group == "train" or args.show_heldout) else []):
            s = r["sample"]
            print(
                f"{r['entry']['name']:44s} {s['gflops']:7.1f} {r['pred']:7.1f} "
                f"{100 * r['err']:+7.1f} {100 * r['err_raw']:+7.1f} {s['fma_peak']:5.0f}  {r['bottleneck']}"
            )
        for r in grp:
            sm = r["sample"]
            if sm.get("dispatch", 0.0) > 0.0 and (group == "train" or args.show_heldout):
                lo, hi = sm["ratio"] - 2 * sm["ratio_sd"], sm["ratio"] + 2 * sm["ratio_sd"]
                verdict = "WIN" if lo > 1.0 else ("LOSE" if hi < 1.0 else "tie")
                print(
                    f"   A/B {r['entry']['name']:24s} scratch {sm.get('interleaved', sm['gflops']):7.1f} "
                    f"dispatch {sm['dispatch']:7.1f} ratio {sm['ratio']:.3f} +/- {sm['ratio_sd']:.3f} {verdict}"
                )
        errs = [abs(r["err"]) for r in grp]
        signed = [r["err"] for r in grp]
        within = sum(1 for e in errs if e <= 0.15)
        print(
            f"   {group}: n={len(grp)} median|err|={100 * statistics.median(errs):.1f}% "
            f"mean|err|={100 * statistics.mean(errs):.1f}% bias={100 * statistics.mean(signed):+.1f}% "
            f"max|err|={100 * max(errs):.1f}% within15%={within}/{len(grp)}"
        )
        # Ranking: per shape, how far below the measured best is the schedule
        # the model ranks first among the measured ones.
        by_shape: dict[str, list] = {}
        if group != "train" and not args.show_heldout:
            regs = []
            tmp: dict[str, list] = {}
            for r in grp:
                tmp.setdefault(r["entry"]["name"].split(":")[0], []).append(r)
            for rs in tmp.values():
                if len(rs) >= 2:
                    pick = max(rs, key=lambda r: r["pred"])
                    top = max(rs, key=lambda r: r["sample"]["gflops"])
                    regs.append(1.0 - pick["sample"]["gflops"] / top["sample"]["gflops"])
            if regs:
                print(f"   {group}: mean ranking regret {100 * statistics.mean(regs):.1f}%")
            continue
        for r in grp:
            by_shape.setdefault(r["entry"]["name"].split(":")[0], []).append(r)
        regrets = []
        for shape, rs in by_shape.items():
            if len(rs) < 2:
                continue
            pick = max(rs, key=lambda r: r["pred"])
            top = max(rs, key=lambda r: r["sample"]["gflops"])
            regret = 1.0 - pick["sample"]["gflops"] / top["sample"]["gflops"]
            regrets.append(regret)
            print(
                f"   rank {shape}: model picks {pick['entry']['name'].split(':')[1]}, "
                f"measured best {top['entry']['name'].split(':')[1]}, regret {100 * regret:.1f}%"
            )
        if regrets:
            print(f"   {group}: mean ranking regret {100 * statistics.mean(regrets):.1f}%")
    if args.json:
        Path(args.json).write_text(json.dumps([
            {"name": r["entry"]["name"], "group": r["entry"]["group"], "measured": r["sample"]["gflops"],
             "pred": r["pred"], "pred_raw": r["pred_raw"], "dispatch": r["sample"]["dispatch"],
             "ratio": r["sample"]["ratio"], "ratio_sd": r["sample"]["ratio_sd"],
             "fma_peak": r["sample"]["fma_peak"], "amx_peak": r["sample"]["amx_peak"],
             "sched": describe(sched_from_json(r["entry"]["sched"]))}
            for r in rows
        ], indent=1) + "\n", encoding="utf-8")
    return 0


def cmd_show(args) -> int:
    hw = get_preset(args.machine)
    for set_name in args.set.split(","):
        for p in points_of(set_name, hw):
            label, m, n, k, dt = p["shape"]
            prob = Problem(m, n, k, dt)
            if check_feasibility(hw, prob, p["sched"]):
                print(f"{p['name']:44s} infeasible: {check_feasibility(hw, prob, p['sched'])}")
                continue
            c = evaluate(hw, prob, p["sched"])
            extra = ""
            if "overall_kernel" in p:
                extra = f" | solver overall best: {p['overall_kernel']} {p['overall_gflops']:.1f} GF"
            print(f"{p['name']:44s} {c.gflops:8.1f} GF {c.bottleneck:10s} {describe(p['sched'])}{extra}")
    return 0


CASES_HEAD = '''"""The five cases: one kernel per solver schedule.

Generated by `scratch/harness.py cases --machine {machine}`. Each function is
one line of schedule. The solver's cost model ranks the candidates of the
families the scratch kernels implement and keeps a shortlist. One timed run
of the shortlist against matmul_dispatch picks the schedule (with no
shortlist run given, the model's first choice is used). The drivers they
call implement the schedule's loop order and packing.
"""

from matmul.matrix import Matrix
from scratch.amx import amx_gemm
from scratch.ksplit import ksplit_gemm
from scratch.packed import packed_gemm
from scratch.workspace import Workspace
from std.collections import List
'''

CASE_FUNCS = ["prefill_f64", "decode_f64", "sq2048_f64", "sq512_f32", "sq2048_bf16"]


def cmd_cases(args) -> int:
    hw = get_preset(args.machine)
    out = [CASES_HEAD.format(machine=args.machine)]
    preds = []
    picks = {}
    if args.pick_meta:
        for p in picked_points(args.pick_meta.split(","), args.pick_results.split(",")):
            picks[p["name"].split(":")[0]] = p
    for func, shape in zip(CASE_FUNCS, HEADLINE):
        label, m, n, k, dt = shape
        prob = Problem(m, n, k, dt)
        best, overall = best_implementable(hw, prob)
        s, c = best
        if label in picks:
            s = picks[label]["sched"]
            c = evaluate(hw, prob, s)
            print(f"{label}: measured pick {picks[label]['from']}")
        preds.append(c.gflops)
        raises = " raises" if s.engine == "amx" else ""
        out.append(
            f"\n\ndef {func}(\n    mut c: Matrix[{MOJO_DTYPE[dt]}],\n    a: Matrix[{MOJO_DTYPE[dt]}],\n"
            f"    b: Matrix[{MOJO_DTYPE[dt]}],\n    mut ws: Workspace,\n){raises}:\n"
            f'    """{m}x{n}x{k} {dt.value}. {describe(s)}.\n'
            f'    Predicted {c.gflops:.1f} GFLOPS."""\n'
            f"    {mojo_call(prob, s)}\n"
        )
        print(f"{label}: {describe(s)} -> {c.gflops:.1f} GF "
              f"(solver overall best: {overall.best.kernel_name} {overall.best.cost.gflops:.1f} GF)")
    out.append(
        "\n\ndef predicted_gflops() -> List[Float64]:\n"
        '    """The solver\'s GFLOPS for the five schedules above, in order."""\n'
        f"    return [{', '.join(f'{p:.1f}' for p in preds)}]\n"
    )
    Path(args.out).write_text("".join(out), encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--machine", required=True)
    g.add_argument("--set", default="fixed")
    g.add_argument("--out", required=True)
    g.add_argument("--meta", required=True)
    g.set_defaults(fn=cmd_gen)
    s = sub.add_parser("score")
    s.add_argument("--machine", required=True)
    s.add_argument("--meta", required=True)
    s.add_argument("--results", required=True)
    s.add_argument("--json", default="")
    s.add_argument("--launch-ns", type=float, default=0.0,
                   help="launch cost of one parallelize call; default: the bench's LAUNCH line")
    s.add_argument("--show-heldout", action="store_true")
    s.set_defaults(fn=cmd_score)
    w = sub.add_parser("show")
    w.add_argument("--machine", required=True)
    w.add_argument("--set", default="fixed")
    w.set_defaults(fn=cmd_show)
    c = sub.add_parser("cases")
    c.add_argument("--machine", required=True)
    c.add_argument("--out", default="scratch/cases.mojo")
    c.add_argument("--pick-meta", default="", help="sidecar(s) of a shortlist run")
    c.add_argument("--pick-results", default="", help="output(s) of that run")
    c.set_defaults(fn=cmd_cases)
    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
