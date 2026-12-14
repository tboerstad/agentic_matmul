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

`hw.json` is the probe output and `schedules.json` the emitted schedule per kernel.
Each `gemm_*.mojo` is the tournament winner emitted with `emit_kernel_fn`
(it imports `solver.mojo_rt`, so build from the repo root with `-I .`).
All nine passed the harness correctness check in a fresh confirmation run.
The bf16 kernels come from a second tournament (`--dtype bf16 --k 8 --epochs 10 --runs 12`)
run after the emitter fix described below.

## Follow-up: emitter fix and what the live measurements showed

One change to `solver/codegen.py` (`_emit_amx`): the write prefetch of the C
block now runs after the K sweep, right before the tile stores. It used to run
before the sweep, which streams about 128 KB of A and B tiles through a 48 KB
L1, so the prefetched lines were gone by the time of the store. Measured against
`matmul_dispatch` in one process (same schedule, 8 epochs):

| bf16 shape | prefetch before sweep | no prefetch | prefetch after sweep |
| :-- | --: | --: | --: |
| 1024x1024x1024 | 0.952 | 0.954 | 0.988 |
| 512x512x512 | 0.990 | 0.978 | 1.067 |
| 96x11008x2048 | 0.919 | 0.928 | 0.935 |
| 512x11008x2048 | 0.972 | 0.981 | 0.987 |

Other things measured on this host:

- Work stealing is not what separates the two on 1024-cube bf16.
  `matmul_dispatch` uses a static column split there (`_amx_split_m` is false),
  the same structure as the solver pick. A static row split in the solver lost
  on three of four shapes (0.35 to 0.74) and tied on 512-cube.
- Packed A lost on every AMX shape tried (0.67 to 0.88 of dispatch). The cost
  model still ranks packed A first for prefill bf16 (2918 vs 2465 GF predicted,
  measured 0.99 vs 1.04 to 1.07). Adding the strided-A penalty that the probe
  currently skips (`tile_load_strided_bpc` 109 > `tile_load_l2_bpc` 89) would
  push further toward packed A, so it would tighten the absolute prediction on
  1024-cube and worsen the prefill pick.
- The f64 overprediction is not a clock problem. `hw.json` gives a 446 GF f64
  peak and the in-process all-core FMA peak measured 442 to 458 GF.
- Prefill f64: packing A per worker (crossover 6) is worth about 2% here
  (0.959 to 0.980 in one harness), enough to turn the small loss into a tie.
  The model misses a cliff at kc=512 on that shape (301 GF predicted, 176
  measured).

## Emitted schedules

| Shape | dtype | Engine | Loop order | Tile | Pack (A, B) | kc / nc |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| 512x512x512 | f64 | AVX-512 | grid2d_rowblock | 6x4 vec | none / per_worker_group | 512 / 256 |
| 1024x1024x1024 | f64 | AVX-512 | nc_kc_mc + B prefetch | 6x4 vec | none / per_worker_panel | 1024 / 128 |
| 96x11008x2048 (prefill) | f64 | AVX-512 | nc_kc_mc + B prefetch | 6x4 vec | per_worker / per_worker_panel | 256 / 256 |
| 512x11008x2048 (up-m512) | f64 | AVX-512 | grid2d_col | 4x6 vec | none / per_worker_panel | 2048 / 48 |
| 1024x1024x1024 | f32 | AVX-512 | grid2d_rowblock | 6x4 vec | none / per_worker_group | 1024 / 256 |
| 1024x1024x1024 | bf16 | AMX | grid2d_rowblock | 32x32 | none / per_worker_group | 1024 / 384 |
| 512x512x512 | bf16 | AMX | grid2d_rowblock | 32x32 | none / per_worker_group | 512 / 512 |
| 96x11008x2048 (prefill) | bf16 | AMX | nc_kc_mc, column split | 32x32 | none / per_worker_group | 2048 / 192 |
| 512x11008x2048 (up-m512) | bf16 | AMX | nc_kc_mc, column split | 32x32 | none / per_worker_group | 2048 / 192 |

## Comparison (GFLOPS, higher is better)

`solver` and `dispatch` are measured interleaved in one process (12 epochs, mean
of per-epoch peaks); the verdict is the 2-sigma test on their ratio. MKL,
OpenBLAS (`bench/competitors.py`, peak over 4 epochs) and Mojo `linalg`
(`bench/focus.mojo`, 5 epochs) ran in separate processes, so treat differences
under 5 to 10% against those columns as noise. %SOL is solver GFLOPS over the
shape's roofline measured in the same process (FMA peak f64 458, f32 917, AMX
bf16 13444 GFLOPS in this run; the peaks move a few percent between launches).

| Shape | dtype | solver | dispatch | ratio +/- sd | verdict | Mojo linalg | MKL | OpenBLAS | solver %SOL |
| :-- | :-- | --: | --: | :-- | :-- | --: | --: | --: | --: |
| sq512 | f64 | 339 | 321 | 1.056 +/- 0.031 | tie | 208 | 305 | 254 | 74% |
| sq1024 | f64 | 338 | 336 | 1.006 +/- 0.007 | tie | 317 | 314 | 297 | 74% |
| prefill | f64 | 259 | 259 | 0.999 +/- 0.016 | tie | 192 | 283 | 247 | 57% |
| up-m512 | f64 | 306 | 307 | 0.996 +/- 0.006 | tie | 296 | 305 | 307 | 67% |
| sq1024 | f32 | 686 | 677 | 1.014 +/- 0.011 | tie | 602 | 648 | 600 | 75% |
| sq1024 | bf16 | 4323 | 4372 | 0.989 +/- 0.034 | tie | 399 | 2196 | n/a | 32% |
| sq512 | bf16 | 4388 | 3738 | 1.205 +/- 0.248 | tie (noisy; 1.12 WIN in two earlier 16-epoch runs) | 234 | 2698 | n/a | 42% |
| prefill | bf16 | 2040 | 2048 | 0.996 +/- 0.019 | tie | 382 | 1699 | n/a | 37% |
| up-m512 | bf16 | 3737 | 3768 | 0.991 +/- 0.011 | tie | 438 | 2295 | n/a | 28% |

Before the emitter fix the bf16 kernels lost to dispatch (sq1024 0.92 to 0.95,
prefill 0.89 to 0.92), and prefill f64 lost at 0.96 without packed A.
