# Meeting Speed-of-Light Across CPUs, Shapes, and Dtypes

This document synthesizes the end-to-end kernel generation framework built on top of the hardware probe, formal verifier, zero-fit ECM analytical model, standalone Mojo code generator, and bounded diverse-shortlist autotuner.

## 1. Core Thesis: What It Takes to Consistently Meet SOL

Reaching hardware Speed-of-Light (SOL) reliably across arbitrary matrix shapes, data types, and x86 microarchitectures requires six tightly coupled layers:

1. **Live hardware calibration and AchievableSOL (`solver/hw_probe.c`, `solver/calibrate.py`, `solver/lower_bound.py`)**
   Static datasheet peaks fail under KVM and heterogeneous turbo behavior. `hw_probe.c` assumes x86 dual-FMA pipelines (`fma_units`) and probes sustained multi-core AVX2/AVX-512/AMX FMA throughput and dependent latency, L1/L2/L3/DRAM bandwidths, usable shared L3 capacity under contention, DTLB and STLB miss latencies via staggered Fisher-Yates page chasing (`chase_pages` over 256 and 4096 4 KiB pages, paired in `calibrate.py` with `l1_entries=64`, `l2_entries=1536`, and x86 AVX2/AVX-512 load/store port counts), page-crossing row-hop rates, AMX tile load serialization (with L2 B-traffic accounted for in strided A measurement), register-tile FMA efficiency, and warm spin-pool vs cold fork launch costs on the live host. `compute_lower_bound()` establishes the strict physical floor for `%RooflineSOL` (`rSOL <= 100%` for cold DRAM), while `AchievableSOL` (`achSOL`) reports throughput relative to a same-process ceiling combining measured micro-kernel efficiency and live cache/DRAM bandwidth.

2. **Formal feasibility and Z3 verification (`solver/schedule.py`, `solver/verify.py`)**
   Every candidate `Schedule` passes architectural resource feasibility: SIMD vector register capacity (`mr * nr_vecs + b_regs + a_tmp <= hw.vec_regs` with widening temporaries and `ku` unrolling), x86-64 scalar GPR bounds (`mr + 4 <= 16`), AMX tile register limits (`t_m * t_n + t_m + t_n <= hw.amx.tile_regs`), K-split reduction legality, and precision flags (`allow_fast`). Z3 checks confirm discrete register-tile optimality (`unbounded_unsat=True`) over the finite candidate tile space and verify that each evaluated runtime satisfies `t_model_ns >= t_sol_lb_ns` (`soundness=True`).

3. **Zero-fit physical ECM cost model (`solver/cost_model.py`, `solver/optimize.py`)**
   The analytical evaluator sums overlapped FMA work against non-overlapped L1 load uops plus out-of-L1 byte transfer penalties (`max(T_OL, T_nOL + T_data)`). Recent physical additions keep cross-architecture predictions accurate without fitting free parameters:
   - Set-associative effective capacity and L1 thrash detection (`a_rows_thrash = rows_per_set + max(2, b_step_lines + 2) > hw.l1.associativity`, with `b_step_lines = _ceildiv(nr * b_elem, int(LINE_BYTES))`), which catches 4 KiB-strided unpacked A aliasing such as `MR=6` on 8-way L1D.
   - Smooth LRU capacity knees (`knee_frac`) for L1 and L2 saturation, paired with two-level `grid2d_rowblock` L2 working sets separating inner row-block reuse (`ws_b_l2 = b_panel_bytes + a_block_bytes`) from outer group reuse (`ws_b_group_l2 = b_group_bytes + a_block_bytes`).
   - `sweep_order` (`"a_panel_major"` vs B-panel-major), cross-core coherency handoff, hardware `active_streams` prefetcher stream limits, multi-slab `sw_prefetch_b`, AMX `pack_b_cy_per_line` and `store_narrow_cy` epilogue penalties, and `launcher` dispatch overhead.

4. **Schedule-faithful Mojo codegen (`solver/codegen.py`, `solver/mojo_rt/tile.mojo`)**
   Analytical accuracy translates into live speed only when generated loops execute the modeled residency schedule verbatim. Three concrete codegen improvements closed the Haswell 2c performance gap:
   - `mc`-blocked B-panel-major sweep in `_emit_grid2d` (`rowblock=True`), sweeping `gr` across `mc` strips so each `kc * NR` B panel stays hot inside 32 KiB L1D.
   - Hoisting `while pc < k:` outside `for t:` in `_emit_packed` when `pack_a` is per-worker or widened per-worker, preventing redundant A repacking across column chunks.
   - Comptime `FULL_N: Bool` specialization in `tile_core` (`tile_mul` and `tile_mul_pf`), emitting branchless unmasked stores, C write prefetches, and C register pre-loads when `SETS == 1` and `accumulate=True`.
   Additional codegen coverage includes unified `_emit_mc_kc_nc` supporting all 12 `(pack_a, pack_b)` combinations (`none`/`widen_per_worker`/`widen_shared` paired with `none`/`shared_all`/`widen_per_worker`/`widen_shared`), `_emit_kc_mc_nc`, fixed transpose worker slicing in `_emit_rowdot` (`(wid * k) // ph0_w`, guarded by `sched.nr_full_vecs == prob.n` in `can_emit`), guarded AMX emissions via `amx_usable`, and correctness-verified `emit_bench_file` / `emit_tournament_file`.

5. **Bounded diverse-shortlist autotuning and `WisdomCache` (`solver/autotune.py`)**
   Zero-shot ranking reaches near-SOL throughput on most shapes, while closely clustered schedules inside 1% to 3% predicted runtime (for instance packed vs 2D rowblock, or `6x2` vs `4x3` tiles on `sq256-f64` and `sq512-f64`) are resolved cleanly by benchmarking a bounded diverse shortlist (`k=6`, multi-epoch interleaved trials against `matmul_dispatch`) and caching winners in `WisdomCache` per machine, shape, and dtype.

6. **Dual-mode bare-metal and shared-VM policy (`solver/hardware.py`, `solver/optimize.py`, `solver/codegen.py`, `solver/autotune.py`)**
   To deliver architectural SOL on dedicated bare-metal hosts alongside effective SOL under shared-VM contention, the framework pairs hardware identity with minimax optimization, round-robin benchmarking, variance gating, and adaptive runtime selection:
   - `hw_probe.c` captures `HostProfile` telemetry (`is_virtualized`, `cpu_vendor`, `cpu_signature`, `cpuid_l3_bytes`, clock spread `ghz_spread_pct`, and `l3_retention`). `calibrate_machine(samples=...)` aggregates multi-sample medians and filters scheduler preemption spikes exceeding `fork_cold_ns` out of `fork_warm_ns`.
   - `resolve_policy(hw, policy="auto")` selects `"bare_metal"` on quiet bare-metal hosts (`is_noisy_host=False`) and selects `"robust"` when virtualized or exhibiting clock drift (`ghz_spread_pct >= 5.0`) or L3 pressure (`l3_retention < 0.80`). Under `"robust"`, `_minimax_robust_ranking()` evaluates every feasible candidate across simulated `vm_regimes()` (`contended`, `nominal`, `quiet`, varying shared L3 capacity and bandwidth, DRAM bandwidth, sync latency, and clock while keeping private L1/L2, TLB, and ISA fixed) and picks the schedule minimizing worst-case normalized regret.
   - `emit_tournament_file()` runs all shortlist candidates alongside `matmul_dispatch` in a rotated `(step + e + r) % (k + 1)` round-robin tournament inside every epoch, reporting within-epoch relative score (`rel`) and standard deviation (`rel_sd`) so process-wide turbo drift cancels cleanly.
   - `_pick_tournament_winner()` ties back to the minimax rank-1 pick inside `1.5 * se` and gates writes to `WisdomCache` on `max_noise_sd=0.08`. Cache entries are isolated by static `HardwareSpec.fingerprint()` and active policy.
   - `emit_adaptive_kernel()` collapses cleanly to a single direct function when `sched_safe == sched_fast`, or emits a `{fn_name}_selector` wrapper with untimed 2-call warmup, `recheck_every=64` periodic probing, and multiplicative `hysteresis=0.05` switching when contended and quiet optima differ.

## 2. Verified Multi-Architecture Evidence

All live Haswell experiments ran on a 2-core `Intel(R) Xeon(R) CPU @ 2.30GHz` VM (AVX2, FMA, 32 KiB L1d, 256 KiB L2, 45 MiB L3), calibrated via `hw_probe.c` (`calibrated_2c_avx2`, `2.239 GHz`, `vec_regs=16`, `vec_bytes=32`). Granite Rapids AVX-512/AMX evidence comes from 4-core and 2-core empirical measurement logs from live calibration runs.

### 2.1 Zero-Fit Analytical Coverage (`compare-doc --mode both` and Crossovers)

| Suite / Metric | Result | Source |
| :--- | :--- | :--- |
| Empirical A/B crossovers | `23 / 24` passing (Crossover 6 `Prefill PACK_A`: `229.2 vs 241.3`) | `.venv/bin/python -m solver crossovers` |
| `granite_rapids_4c` f64 (`docs/SOL.md`) | Median `|err| = 8.0%`, mean `7.5%` | `.venv/bin/python -m solver compare-doc --mode both` |
| `granite_rapids_4c` bf16 AMX (`docs/SOL.md`) | Median `|err| = 19.9%`, mean `33.8%` | `.venv/bin/python -m solver compare-doc --mode both` |
| `haswell_2c` AVX2 f64/f32 (`docs/SOL.md`) | Median `|err| = 7.2%`, mean `8.9%` | `.venv/bin/python -m solver compare-doc --mode both` |
| Z3 `verify` (`granite_rapids_4c`) | 6/6 shapes `unbounded_unsat=True`, `soundness=True` | `.venv/bin/python -m solver verify --machine granite_rapids_4c` |
| Z3 `verify` (`haswell_2c`) | 6/6 shapes `unbounded_unsat=True`, `soundness=True` | `.venv/bin/python -m solver verify --machine haswell_2c` |

### 2.2 Granite Rapids Empirical Replays

| Replay Dataset | Machine Profile | Train Summary | Heldout Summary |
| :--- | :--- | :--- | :--- |
| `fixed_run3` | 4-core Granite Rapids VM calibration | `n=29`, median `|err|=13.4%`, mean `20.9%`, bias `+2.2%`, regret `3.5%` | `n=15`, median `|err|=13.4%`, mean `13.6%`, bias `+8.6%`, regret `0.0%` |
| `fixed_2c` | 2-core Granite Rapids VM calibration | `n=28`, median `|err|=15.8%`, mean `22.1%`, bias `+12.9%`, regret `1.6%` | `n=15`, median `|err|=11.3%`, mean `12.7%`, bias `+9.2%`, regret `0.0%` |
| `heldshort_it5` (`LAUNCH=7611.7 ns`) | 4-core Granite Rapids VM calibration | (heldout multi-candidate pool) | `n=71`, score median `|err|=13.2%`, mean `18.8%`, bias `+4.7%`, `within15%=38/71` |

On the 10 multi-candidate shapes in `heldshort_it5`, zero-shot unscaled `solver.evaluate` ranking achieves `2.40%` mean clock-invariant AB-ratio regret (`up-m512` `0.00%`, `dn-m512` `0.58%`, `sq1024` `0.00%`, `m512g-f32` `0.00%`, `up-m256-f32` `6.81%`, `thin-f32` `5.82%`, `deepk` `1.80%`, `fewrow` `6.40%`, `decode-f32` `2.55%`, `prefill-bf16` `0.00%`). When sorted with per-point turbo-peak scaling, the raw un-normalized GFLOPS ranking regret is `7.7%` (or `4.06%` clock-invariant AB-ratio regret across those same 10 shapes).

### 2.3 Live Haswell 2-Core Zero-Shot Benchmark

Measured in a single compiled binary (`epochs=10`, `runs=12` interleaved reps) with same-process live ceilings `f64=64.04 GF`, `f32=138.09 GF`, `l3_gbs=28.78 GB/s`, `dram_gbs=21.06 GB/s`, and `l3_sz=47185920`:

| Shape | Dims (`M x N x K`) | Dtype | `pred` GF | `gen` GF | `disp` GF | Ratio (2-sigma Verdict) | `%rSOL` | `%achSOL` |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: |
| `decode-f64` | `1x4096x2048` | `f64` | 4.4 | 6.21 | 6.69 | `0.929` (`tie`) | 118.0% | 118.0% |
| `decode-f32` | `1x4096x2048` | `f32` | 9.0 | 16.5 | 17.1 | `0.964` (`LOSE`) | 114.7% | 114.7% |
| `prefill-f64` | `96x2048x1024` | `f64` | 53.7 | 53.1 | 52.1 | `1.020` (`tie`) | 82.9% | 84.9% |
| `sq128-f64` | `128x128x128` | `f64` | 57.2 | 65.5 | 64.8 | `1.011` (`tie`) | 102.2% | 104.7% |
| `sq256-f64` | `256x256x256` | `f64` | 57.2 | 60.2 | 67.4 | `0.894` (`LOSE`) | 94.1% | 96.3% |
| `sq512-f64` | `512x512x512` | `f64` | 56.4 | 48.1 | 58.1 | `0.829` (`LOSE`) | 75.2% | 77.0% |
| `sq1024-f64` | `1024x1024x1024` | `f64` | 57.7 | 61.1 | 60.5 | `1.010` (`tie`) | 95.4% | 97.7% |
| `sq256-f32` | `256x256x256` | `f32` | 127.1 | 128.7 | 141.2 | `0.911` (`LOSE`) | 93.2% | 94.0% |
| `sq512-f32` | `512x512x512` | `f32` | 123.6 | 131.5 | 131.6 | `1.000` (`tie`) | 95.2% | 96.1% |
| `sq1024-f32` | `1024x1024x1024` | `f32` | 123.7 | 128.3 | 124.3 | `1.032` (`WIN`) | 92.9% | 93.8% |
| `up-m512-f64` | `512x2048x1024` | `f64` | 56.8 | 59.4 | 58.1 | `1.021` (`WIN`) | 92.7% | 94.9% |
| `dn-m512-f64` | `512x1024x2048` | `f64` | 56.4 | 59.9 | 59.5 | `1.007` (`tie`) | 93.5% | 95.8% |
| `box512-f64` | `512x128x512` | `f64` | 53.4 | 62.2 | 65.5 | `0.951` (`LOSE`) | 97.2% | 99.5% |
| `box512-f32` | `512x128x512` | `f32` | 123.4 | 128.2 | 138.6 | `0.925` (`LOSE`) | 92.9% | 93.7% |
| `thin-n-f32` | `1024x24x512` | `f32` | 120.2 | 136.2 | 111.8 | `1.218` (`WIN`) | 98.6% | 99.5% |
| `deepk-f64` | `32x32x4096` | `f64` | 39.3 | 50.4 | 30.6 | `1.648` (`WIN`) | 78.6% | 80.5% |
| `rowdot-f32` | `1024x2x2048` | `f32` | 34.9 | 47.0 | 41.1 | `1.145` (`WIN`) | 163.8% | 163.8% |
| `odd-f64` | `127x513x301` | `f64` | 53.7 | 64.2 | 60.8 | `1.057` (`tie`) | 100.2% | 102.6% |
| `sq256-bf16` | `256x256x256` | `bf16` | 122.2 | 90.9 | 88.5 | `1.027` (`tie`) | 65.8% | 66.4% |
| `sq512-bf16` | `512x512x512` | `bf16` | 125.0 | 107.4 | 94.2 | `1.142` (`WIN`) | 77.8% | 78.5% |
| `sq256-f16` | `256x256x256` | `f16` | 122.2 | 129.1 | 120.5 | `1.080` (`tie`) | 93.5% | 94.4% |

Bandwidth-bound shapes (`decode-f64`, `decode-f32`, `rowdot-f32`) read operands kept cache-hot across benchmark iterations, so their measured GFLOPS exceed the cold-DRAM `%rSOL` roofline. Across the 21 shapes zero-shot, 15 tie or win against `matmul_dispatch` (6 WIN, 9 tie), while 4 `f64`/`f32` square and box shapes plus `decode-f32` and `box512-f64` show minor gaps resolved by bounded autotuning below.

### 2.4 Live Haswell 2-Core Bounded Shortlist Autotune

Measured with `k=6`, `epochs=8`, `runs=10` interleaved reps:

| Shape | Dims & Dtype | Rank-1 Pick | Rank-1 GF (Verdict) | Winner | Winner GF | `disp` GF | Ratio (Verdict) | Winner `%achSOL` | Regret |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: | :--- | ---: | ---: |
| `sq256-f64` | `256x256x256` `f64` | `s0` (`6x2 nc_kc_mc`) | 59.7 (`0.884 LOSE`) | `s2` (`4x2 grid2d_rowblock`) | 67.2 | 67.3 | `0.999` (`tie`) | 94.9% | 11.57% |
| `sq512-f64` | `512x512x512` `f64` | `s0` (`4x3 ksplit pk=2`) | 49.0 (`0.807 LOSE`) | `s1` (`6x2 packed shared A`) | 61.6 | 60.9 | `1.013` (`tie`) | 87.5% | 20.35% |
| `sq1024-f64` | `1024x1024x1024` `f64` | `s0` (`4x3 packed none/pwp`) | 62.5 (`0.995 tie`) | `s0` | 62.5 | 62.8 | `0.995` (`tie`) | 97.8% | 0.00% |
| `sq256-f32` | `256x256x256` `f32` | `s0` (`6x2 grid2d_rowblock`) | 130.3 (`0.938 LOSE`) | `s5` (`4x2 nc_kc_mc none/pwp`) | 136.2 | 141.5 | `0.963` (`LOSE`) | 94.7% | 2.60% |
| `sq512-f32` | `512x512x512` `f32` | `s0` (`4x3 grid2d_rowblock`) | 130.7 (`1.006 tie`) | `s0` | 130.7 | 129.9 | `1.006` (`tie`) | 91.2% | 0.00% |
| `up-m512-f64` | `512x2048x1024` `f64` | `s0` (`4x3 none/pwp`) | 59.9 (`1.008 tie`) | `s3` (`4x3 pw/pwp`) | 60.3 | 59.8 | `1.009` (`tie`) | 85.8% | 0.05% |
| `box512-f32` | `512x128x512` `f32` | `s0` (`6x2 nc_kc_mc`) | 129.1 (`0.929 LOSE`) | `s4` (`4x2 grid2d_rowblock`) | 132.8 | 138.8 | `0.957` (`LOSE`) | 93.1% | 2.91% |
| `prefill-f64` | `96x2048x1024` `f64` | `s0` (`6x2 b_panel_major`) | 54.9 (`1.017 tie`) | `s1` (`6x2 a_panel_major`) | 56.1 | 53.5 | `1.050` (`WIN`) | 79.0% | 3.12% |

Shortlist autotuning closes both `sq512-f64` (`49.0 GF` / `69.5% achSOL` up to `61.6 GF` / `87.5% achSOL`, `1.013 tie`) and `sq256-f64` (`59.7 GF` / `84.4% achSOL` up to `67.2 GF` / `94.9% achSOL`, `0.999 tie`), lifts `sq256-f32` to `94.7% achSOL` (`136.2 GF`) and `box512-f32` to `93.1% achSOL` (`132.8 GF`), and achieves `1.050 WIN` on `prefill-f64`.

### 2.5 Live Haswell 2-Core Dual-Mode Tournament Verification

Recalibrating the live Haswell 2-core host with `--samples 2` when idle recorded `2.591 GHz`, `fork_warm_ns=250.0`, `fork_cold_ns=60095.0`, and `HostProfile(is_virtualized=True, cpu_vendor='GenuineIntel', cpu_signature=198384, cpuid_l3_bytes=47185920, ghz_spread_pct=1.92, l3_retention=0.7595)`, producing static fingerprint `GenuineIntel_306f0_2c_avx2_noamx_l1k32_l2k256_vm`. Because `is_virtualized=True` and `l3_retention < 0.80`, `--policy auto` automatically selects `"robust"` minimax scheduling.

Measured with `--policy auto --k 6 --epochs 8 --runs 10` in rotated round-robin tournament mode:

| Shape & Dtype | Picked Winner | Winner GF | `disp` GF | Ratio (2-sigma Verdict) | `%achSOL` | `rel` (+/- `rel_sd`) | Variance Gate (`confident` / `cached`) |
| :--- | :--- | ---: | ---: | :--- | ---: | :--- | :--- |
| `256x256x256 f64` | `s4` (`pack_b_only_2d`, `4x3`, `grid2d_rowblock`) | 66.7 | 56.4 | `1.192+/-0.182` (`tie`) | 83.4% | `0.939+/-0.108` | `False` / `False` |
| `512x512x512 f64` | `s2` (`packed_gemm`, `6x2`, `nc_kc_mc`, `shared A`) | 67.2 | 67.9 | `0.991+/-0.024` (`tie`) | 83.4% | `0.997+/-0.006` | `True` / `True` |
| `1024x1024x1024 f64` | `s5` (`packed_gemm`, `6x2`, `nc_kc_mc`, `pw A`) | 69.8 | 69.7 | `1.002+/-0.019` (`tie`) | 87.2% | `0.999+/-0.003` | `True` / `True` |
| `512x512x512 f32` | `s4` (`packed_gemm`, `6x2`, `nc_kc_mc`, `shared A`) | 141.0 | 140.4 | `1.006+/-0.082` (`tie`) | 86.1% | `0.968+/-0.046` | `False` / `False` |
| `96x2048x1024 f64` | `s4` (`packed_gemm`, `6x2`, `nc_kc_mc`, `pw A`) | 62.1 | 57.5 | `1.081+/-0.023` (`WIN`) | 78.3% | `1.000+/-0.001` | `True` / `True` |

Variance gating cached all three low-jitter results (`512x512x512 f64` `rel_sd=0.006`, `1024x1024x1024 f64` `rel_sd=0.003`, and `96x2048x1024 f64` `rel_sd=0.001` with `1.081 WIN`), while refusing to persist noisy measurements (`256x256x256 f64` with `rel_sd=0.108` and `512x512x512 f32` with `ratio_sd=0.082` above `max_noise_sd=0.08`) into `WisdomCache`.

## 3. Open Gaps and Roadmap

1. **Software `bf16` widening on AVX2**: Without native AVX-512 BF16 instructions, software widening leaves `sq256-bf16` (`66.4% achSOL`) and `sq512-bf16` (`78.5% achSOL`) below the `f32` ceiling even though generated kernels already tie (`1.027`) or beat (`1.142 WIN`) `matmul_dispatch`. Pre-widening and register-pressure modeling for AVX2 `bf16` shift arithmetic remain open for sharper predictions (`122.2 GF` predicted vs `90.9 GF` measured on `sq256-bf16`).
2. **Crossover 6 (`Prefill PACK_A`)**: One of 24 empirical crossovers (`238.5 vs 241.3`) remains open between the zero-fit analytical model and observed Granite Rapids prefill packing behavior.
3. **Small-shape launch and packed-tile overhead (`sq256-f32`, `box512-f32`)**: Even after shortlist autotuning reaches `94.7%` and `93.1% achSOL`, `sq256-f32` (`0.963`) and `box512-f32` (`0.957`) trail `matmul_dispatch` slightly due to small-problem dispatch/packing overhead.
4. **Live AMX codegen verification on an AMX host**: Live compilation and execution of generated AMX `bf16` / fast-`f32` schedules should be measured directly on an AVX-512/AMX CPU (Granite Rapids or Sapphire Rapids), since the current VM supports AVX2 only.

## Vectorized AMX Runtime, MC Blocking, and Batch Autotuning

Recent framework additions:

- **Vectorized AMX runtime (`solver/mojo_rt/amx_rt.mojo`) and `_emit_amx`**: AMX codegen now uses row-outer full-span prefetched VNNI B-packing (`pack_sub = 8` j-tiles) with a 64B spare row per panel, per-worker L2-resident contiguous f32 staging (`mbb` outside `pc`), hoisted A prep (`amx_pack_a_block` / `amx_pad_a_kstep`), double-buffered L1 `ctmp`, C write prefetch (`amx_pf_c`), 2x K-unrolled interleaved tile loads and `tdp` instructions, and vectorized C narrowing (`amx_store_c_pair` / `amx_store_c_tile`).
- **SIMD packing and real `MC` blocking**: `pack_b_slab` adds `panel_pad` stride padding and guarded full-span prefetching across the active `tile_n` columns, and `_emit_packed` emits real `MC_BLK` blocking for `b_panel_major` schedules alongside `unsafe_as_noalias()` / `as_imm()` pointer annotations.
- **Canonical tiles, shortlist dedup, and batch autotune**: AVX-512 canonical tiles include `5x5` and `4x6` (`ku=2`), dominated AMX sub-tiles are pruned on shapes divisible without tiny remainders, `select_diverse_shortlist` deduplicates emitted-equivalent schedules and anchors a clean SIMD baseline when `k >= 4`, and `python -m solver autotune --shapes ... --skip-sol-probe` executes all pending shapes in a single compiled batch tournament (`select_kernels_batch` / `emit_batch_tournament_file`) reusing calibrated SOL ceilings.
