# Solver-generated kernels, Granite Rapids 4-core VM (2026-12-14)

Generated with the PR #203 solver (`solver-sol-framework` @ c40d227) on an
`Intel Xeon Processor @ 2.30GHz` VM (CPUID a06d1, Granite Rapids), 4 cores,
AVX-512 + AMX, KVM. Calibrated all-core clock 3.44 GHz. Numbers are specific
to this boot. Your results will differ.

## How they were made

```bash
python -m solver calibrate --out hw.json
python -m solver autotune --machine hw.json --k 6 --epochs 8 --runs 10 --cache wisdom.json \
  --shapes 512x512x512:f64,1024x1024x1024:f64,96x11008x2048:f64,512x11008x2048:f64,1024x1024x1024:f32,1024x1024x1024:bf16
```

`hw.json` is the probe output and `wisdom.json` the winning schedule per shape.
Each `gemm_*.mojo` is the tournament winner emitted with `emit_kernel_fn`
(it imports `solver.mojo_rt`, so build from the repo root with `-I .`).
All six passed the harness correctness check in a fresh confirmation run.

## Winning schedules

| Shape | dtype | Engine | Loop order | Tile | Pack (A, B) | kc / nc |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| 512x512x512 | f64 | AVX-512 | grid2d_rowblock | 6x4 vec | none / per_worker_group | 512 / 256 |
| 1024x1024x1024 | f64 | AVX-512 | nc_kc_mc + B prefetch | 6x4 vec | none / per_worker_panel | 1024 / 128 |
| 96x11008x2048 (prefill) | f64 | AVX-512 | nc_kc_mc + B prefetch | 6x4 vec | none / per_worker_panel | 256 / 256 |
| 512x11008x2048 (up-m512) | f64 | AVX-512 | grid2d_col | 4x6 vec | none / per_worker_panel | 2048 / 48 |
| 1024x1024x1024 | f32 | AVX-512 | grid2d_rowblock | 6x4 vec | none / per_worker_group | 1024 / 256 |
| 1024x1024x1024 | bf16 | AMX | grid2d_rowblock | 32x32 (2x2 tiles) | none / per_worker_group | 1024 / 384 |

## Comparison (GFLOPS, higher is better)

`solver` and `dispatch` are measured in the same process, interleaved (autotune
run / confirmation run, mean of per-epoch peaks); the verdict is the 2σ test on
their ratio. The other columns come from separate processes, so treat
differences under ~5-10% as noise. MKL and OpenBLAS are the peak over 4 epochs x
10 reps (`bench/competitors.py`); Mojo `linalg` is from `bench/focus.mojo`
(5 epochs). %SOL is the confirmation-run solver GFLOPS over that process's
measured FMA peak (f64 442, f32 887, AMX bf16 10665 GFLOPS).

| Shape | dtype | solver | dispatch | solver vs dispatch | Mojo linalg | MKL | OpenBLAS | solver %SOL |
| :-- | :-- | --: | --: | :-- | --: | --: | --: | --: |
| sq512 | f64 | 317 / 341 | 304 / 321 | 1.04 / 1.06, tie | 208 | 305 | 254 | 77% |
| sq1024 | f64 | 328 / 336 | 338 / 335 | 0.97 / 1.00, tie | 317 | 314 | 297 | 76% |
| prefill | f64 | 284 / 247 | 291 / 256 | 0.97 tie / 0.96 LOSE | 192 | 283 | 247 | 56% |
| up-m512 | f64 | 304 / 310 | 317 / 313 | 0.96 / 0.99, tie | 296 | 305 | 307 | 70% |
| sq1024 | f32 | 682 / 689 | 680 / 683 | 1.00 / 1.01, tie | 602 | 648 | 600 | 78% |
| sq1024 | bf16 | 4008 / 4154 | 4234 / 4504 | 0.95 / 0.92, LOSE | 399 | 2196 | n/a | 39% |

## Takeaways

- On f64 and f32 the solver kernels tie the hand-written `matmul_dispatch` on
  every shape except prefill (a small, repeatable loss in the second run). Both
  match or beat MKL and OpenBLAS, and clearly beat Mojo `linalg` on sq512 f64.
- bf16 is the first live AMX run of the solver codegen (open item 4 in
  docs/SOL_FRAMEWORK.md). It compiles and is correct, and runs at ~1.9x MKL and
  ~10x Mojo `linalg`, but loses to `matmul_dispatch`'s AMX path by 5-8%.
- The cost model overpredicts on this host by 10-24% (it expected 380 GF on
  sq512 f64 and 5284 GF on sq1024 bf16). The shortlist tournament still
  matters: on up-m512 the model's rank-1 pick ran 7% slower than the winner, and
  the other AMX candidates ran at 33-82% of the winner.
