# PR #203 solver on a live Granite Rapids host: generated kernels vs the other solutions

Host: Intel Xeon (Granite Rapids, family 6 model 173) @ 2.30 GHz base, 4 cores, AVX-512 + AMX-BF16/FP16, KVM.
`sol/run.sh`: f64 FMA peak 310 GF, f32 868 GF, DRAM 51 GB/s, L3 93 GB/s (4 threads).
`python -m solver calibrate --samples 2` gave ghz=2.98, ghz_spread 28.8%, l3_retention 0.24, so `--policy auto` chose `robust`.
Toolchain: Mojo 1.4.0 (modular 27.1.0.dev2026121305) on both trees.

## Method

1. `python -m solver autotune --machine scratch/machine/gnr_4c_live.json --shapes ... --k 6 --epochs 8 --runs 10`
   (one batch tournament, 6 shortlist candidates per shape vs the PR branch's `matmul_dispatch`). Log: `gnr_autotune.txt`.
2. `emit_winners.py` rebuilds each picked schedule (deterministic shortlist) and emits a winners-only
   tournament (`winners_tournament.mojo`, 10 epochs x 12 reps, winner interleaved with dispatch, output
   verified against dispatch) and the standalone kernels (`winner_kernels.mojo`).
3. The same tournament source was compiled twice: with `-I` the PR branch (dispatch = PR base, #202) and
   with `-I` an `origin/main` worktree (130fc8d, #230) plus the PR's `solver/` runtime. 2 runs vs PR base,
   4 runs vs main (`run_pr*.txt`, `run_main*.txt`).
4. MKL (cblas, 4 threads) and NumPy/OpenBLAS via `bench/competitors.py` on the same shapes, 2 processes x
   6 epochs x 20 reps each (`blas.jsonl`).

## Picked schedules

| shape | M x N x K | dtype | picked kernel | tile | blocking / parallel |
|---|---|---|---|---|---|
| sq512 | 512x512x512 | f64 | packed_gemm | 6x4Z | nc_kc_mc kc=512 nc=128, pn=4, pack B per worker |
| prefill96 | 96x2048x1024 | f64 | packed_gemm | 6x4Z | nc_kc_mc kc=1024 nc=64, pn=4, pack B per worker |
| up512 | 512x2048x1024 | f64 | packed_gemm | 6x4Z | nc_kc_mc kc=256 nc=512, pn=4, pack B per worker |
| deepk | 32x32x4096 | f64 | nopack_gemm | 6x4Z | mc_kc_nc kc=4096, pm=4 |
| decode | 1x4096x2048 | f32 | decode_gemv | 1x6Z | K split pk=4 |
| thin24 | 1024x24x512 | f32 | nopack_zy_gemm | 10x(1Z+1Y) | mc_kc_nc kc=512, pm=4 |
| sq512 | 512x512x512 | bf16 | amx_bf16_gemm | 32x2 tiles | grid2d_rowblock, pack B per worker group |

## Generated kernel vs matmul_dispatch (same process, ratio = gen / dispatch, 2-sigma verdict per run)

| shape | vs PR-base dispatch (2 runs) | vs main dispatch (4 runs) | gen %SOL | main disp %SOL |
|---|---|---|---|---|
| sq512-f64 | 1.023 tie, 1.064 tie | 0.867 LOSE, 0.788 tie, 1.039 tie, 1.032 tie | 76% | 70% |
| prefill96-f64 | 0.999 tie, 0.974 tie | 0.966, 0.994, 0.976, 0.994 (all tie) | 59% | 61% |
| up512-f64 | 0.985 tie, 1.014 tie | 0.935, 0.983, 1.004, 0.992 (all tie) | 76% | 76% |
| deepk-f64 | 1.142 tie, 0.838 LOSE | 0.838 LOSE, 0.843 LOSE, 0.770 tie, 0.852 LOSE | 126%* | 147%* |
| decode-f32 | 1.029 tie, 1.019 tie | 1.027 tie, 1.010 tie, 1.039 WIN, 1.062 tie | 209%* | 213%* |
| thin24-f32 | 0.965 tie, 1.034 WIN | 1.021 tie, 1.033 WIN, 1.022 tie, 1.011 tie | 102%* | 101%* |
| sq512-bf16 (AMX) | 1.115 WIN, 1.148 tie | 0.991, 1.020, 1.001, 1.001 (all tie) | 53% | 55% |

%SOL is the tournament's in-process roofline (FMA peak probe, L3/DRAM bandwidth x intensity), median over runs.
The in-process f64 FMA probe itself swung 349 to 439 GF between launches on this host, so treat %SOL as +/-10%.
`*` marks shapes the cold-DRAM roofline calls bandwidth-bound while the harness keeps operands cache-hot (over 100%).

## Absolute GFLOPS vs MKL and OpenBLAS (separate processes, medians; cross-process noise is large)

| shape | gen (PR solver) | main dispatch | MKL | NumPy/OpenBLAS |
|---|---|---|---|---|
| sq512-f64 | 281-309 | 292 | 296 | 235 |
| prefill96-f64 | 229-247 | 233-255 | 239 | 220 |
| up512-f64 | 292-322 | 292-325 | 267 | 282 |
| deepk-f64 | 245 | 291 | 171 | 44 |
| decode-f32 | 49-54 | 48-53 | 51 | 47 |
| thin24-f32 | 486-576 | 492-562 | 446 | 304 |
| sq512-bf16 | 4000-4637 | 3536-4594 (PR base: 3536) | 3115 (cblas_gemm_bf16bf16f32, f32 C) | n/a |

Ranges are the medians of the PR-build and main-build runs (same generated source, different launches).

## Model accuracy on this host

Zero-fit predictions were optimistic on every compute-bound shape: sq512-f64 -3% (winner run), up512 -7 to -17%,
prefill -9 to -21%, deepk -24%, thin24 -9 to -38%, sq512-bf16 -13 to -28% (pred 5136 GF). decode-f32 was
pessimistic (+79 to +120%) because the harness keeps the 32 MB B matrix in the 504 MB L3.
Rank-1 was not the measured winner on 3 of 7 shapes (regret: sq512-f64 3.8%, prefill 10.9%, up512 3.4%).
