"""Rebuild the autotune winners and emit (a) a tournament file per winner vs matmul_dispatch,
(b) standalone kernel sources."""
import sys
from pathlib import Path
from solver.optimize import select_diverse_shortlist
from solver.optimize import resolve_policy
from solver.codegen import BenchSpec, can_emit, emit_batch_tournament_file, emit_kernel_fn, emit_module_header
from solver.hardware import DType, get_preset
from solver.schedule import Problem

hw = get_preset("scratch/machine/gnr_4c_live.json")
pol = resolve_policy(hw, "auto")
# (shape, dtype, winner index from scratch/results/gnr_autotune.txt)
W = [((512,512,512),"f64",1),((96,2048,1024),"f64",5),((512,2048,1024),"f64",1),((32,32,4096),"f64",0),
     ((1,4096,2048),"f32",1),((1024,24,512),"f32",0),((512,512,512),"bf16",0)]
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
groups = []; kernels = [emit_module_header(include_bench=False, include_amx=True)]
for gi, ((m,n,k), dt, wi) in enumerate(W):
    prob = Problem(m,n,k,DType(dt))
    sl = select_diverse_shortlist(hw, prob, k=6, slack=0.15, allow_amx=True, filter_fn=can_emit, policy=pol)
    c = sl[wi]; s = c.schedule
    print(f"g{gi} {m}x{n}x{k} {dt}: {c.kernel_name} tile={s.mr}x({s.nr_full_vecs}Z+{s.nr_half_vecs}Y) "
          f"order={s.loop_order} kc={s.kc} nc={s.nc} par=({s.pm},{s.pn},{s.pk},2d={s.grid_2d}) pack=({s.pack_a},{s.pack_b})")
    groups.append((f"g{gi}", prob, [BenchSpec(name=f"g{gi}_win", hw=hw, prob=prob, sched=s)]))
    kernels.append(emit_kernel_fn(hw, prob, s, f"gemm_{m}x{n}x{k}_{dt}"))
(out/"winners_tournament.mojo").write_text(emit_batch_tournament_file(hw, groups, epochs=10, runs=12))
(out/"winner_kernels.mojo").write_text("\n".join(kernels))
