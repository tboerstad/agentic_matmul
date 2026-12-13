# Solver-Ready GEMM Hardware and Schedule Model

The `solver` package models CPU GEMM execution from physical hardware parameters, proves schedule validity and register-tile optimality in Z3 SMT, establishes provable Speed-of-Light (SOL) lower bounds, and optimizes schedules over an Execution-Cache-Memory (ECM) analytical cost model.

All parameters describe physical hardware capabilities or schedule choices directly, keeping the model free of shape-specific magic constants and fitted regression tables.

## Package Layout

```
solver/
  __init__.mojo           Mojo package marker for solver.mojo_rt imports
  hardware.py             HardwareSpec, CacheLevel, TlbSpec, AmxSpec, SyncSpec, presets
  schedule.py             Problem, Schedule IR, feasibility checks, map_to_repo_kernel
  lower_bound.py          compute_lower_bound and AchievableSOL roofline/achievable bounds
  cost_model.py           ECM + associativity + L1/L2/L3 working-set + TLB + epilogue evaluation
  verify.py               Z3 SMT register-tile optimality proofs and schedule verification
  optimize.py             Compositional candidate generation and global schedule optimization
  codegen.py              Mojo kernel emitter across SIMD and AMX schedule families
  autotune.py             Bounded diverse-shortlist autotuner, benchmark runner, and WisdomCache
  mojo_rt/                Mojo runtime (`__init__.mojo`, `tile.mojo`, `workspace.mojo`)
  hw_probe.c              Standalone C microbenchmark for CPU/cache/TLB/fork-join probing
  calibrate.py            Compiles hw_probe.c and builds a live JSON-serializable HardwareSpec
  benchmark_crossovers.py 24 empirical A/B crossover tests and docs/SOL.md comparison
  __main__.py             CLI entry point (`python -m solver`)
tests/
  test_solver.py          Pytest suite covering feasibility, Z3 proofs, crossovers, calibration, CLI
  test_codegen.mojo       23-case SIMD schedule-family codegen verification suite
```

## Hardware Spec and Schedule IR

`HardwareSpec` (`solver/hardware.py`) captures machine geometry and sustained rates:
- Compute units: core count, sustained frequency (`ghz`), SIMD vector register count (`vec_regs`) and width (`vec_bytes`), FMA units per core, dependent FMA latency, load/store port counts, widening ALU costs, and optional `avx512fp16` support.
- Memory hierarchy (`CacheLevel` for L1, L2, L3, DRAM): capacity in bytes, associativity, cache-line size, shared flag, per-core and aggregate bytes/cycle bandwidth, latency cycles, write-allocate factor, and hardware prefetch stream count.
- Address translation and synchronization: `TlbSpec` (4 KiB page size, L1 DTLB / L2 STLB entry counts and miss latencies), `SyncSpec` (warm spin-pool wakeup, cold thread fork, and barrier latency in nanoseconds), and optional `AmxSpec` (8 tile registers, `16x64B` tile geometry, `tdp` throughput, tile load bandwidth, and `tilecfg` overhead).

Preset specs cover `granite_rapids_4c`, `emerald_rapids_4c`, `skylake_4c`, and `haswell_2c`. Live specs can be generated on any x86 Linux host via `calibrate_machine()`.

`Schedule` (`solver/schedule.py`) expresses any kernel execution strategy compositionally through engine choice (`"simd"` or `"amx"`), compute dtype, vectorization axis (`"n"` or `"k"`), register tile `(mr, nr_full_vecs, nr_half_vecs)`, unroll factor `ku`, cache blocking `(kc, mc, nc)`, loop ordering (`"nc_kc_mc"`, `"mc_kc_nc"`, `"kc_mc_nc"`, `"grid2d_col"`, `"grid2d_rowblock"`), `sweep_order` (for example `"a_panel_major"` vs B-panel-major), parallel split `(pm, pn, pk, grid_2d)`, `launcher`, packing modes (`pack_a`, `pack_b`), multi-slab software B prefetching (`sw_prefetch_b`), and `stage_c_f32`.

`check_feasibility()` enforces:
1. SIMD register capacity: `mr * nr_vecs + b_regs + a_tmp <= hw.vec_regs` (accounting for in-loop widening temporaries and `ku` unrolling) plus x86-64 scalar GPR limits (`mr + 4 <= 16`).
2. AMX tile budget: `t_m * t_n + t_m + t_n <= hw.amx.tile_regs` and ISA support checks on the target hardware.
3. Precision rules: `f32` storage executed in `bf16` AMX requires `allow_fast=True` and packed `A` (`pack_a != "none"`).
4. Parallel geometry: `pm * pn * pk <= hw.cores`, single `pk` on 2D grid queues, and valid K-split C reduction when `pk > 1`.

`map_to_repo_kernel()` projects a winning schedule onto the corresponding implementation name in `matmul/` (such as `packed_gemm`, `pack_b_only_2d`, `nopack_gemm`, `ksplit_gemm`, `prefetch_ncols_gemm`, `rowdot_gemm`, `serial_gemm`, or `amx_bf16_gemm`).

## Provable SOL Lower Bound and AchievableSOL

`compute_lower_bound()` (`solver/lower_bound.py`) bounds minimum execution time under stated cache residency (`warm_inputs`):
- **Compute ceiling**: `2 * M * N * K / (cores * peak_flops_per_cycle_per_core * ghz)`.
- **Compulsory boundary overflow**: aggregate bytes `(M*K + K*N + M*N) * storage_bytes` exceeding the aggregate capacity of each cache level (`L1`, `L2`, `L3`) or DRAM.
- **Hong-Kung / Irony-Toledo-Tiskin I/O bound**: minimum data transfers between levels of capacity $C_{\text{fast}}$ bytes:
  $$Q \ge \max\left(0, \frac{\text{MACs}_{\text{core}}}{2\sqrt{2}\sqrt{C_{\text{fast}}/s}} - \frac{C_{\text{fast}}}{s}\right) \cdot s \cdot P$$

The overall lower bound `total_ns` takes the maximum over compute and all memory-level transfer times. Every evaluated cost breakdown guarantees `total_ns >= lower_bound_ns`, ensuring `%RooflineSOL` (`rSOL`) stays at or below 100% under cold-DRAM assumptions. `AchievableSOL` (`achSOL`) complements the theoretical roofline by factoring in measured micro-kernel FMA efficiency and live cache/DRAM ceilings from the same run.

## ECM Analytical Cost Model

`evaluate()` (`solver/cost_model.py`) computes per-worker steady-state latency and throughput from six physical terms:
1. **Micro-kernel compute pipeline**: balances FMA throughput, load/store port issue pressure, dependent FMA latency chains (limiting tall-K serial or rowdot reductions), half-vector tail costs, and in-loop widening vector ALU instructions.
2. **Set-associative effective capacity and L1 thrash budget**: for strided unpacked operands whose row stride shares a large power-of-2 factor with cache set count, `_effective_capacity()` shrinks usable L1/L2 capacity to `(contiguous_line_span * sets / gcd(stride_lines, sets)) * associativity * line_bytes`. Unpacked strided A rows check `a_rows_thrash = rows_per_set + max(2, b_step_lines + 2) > hw.l1.associativity` (with `b_step_lines = _ceildiv(nr * b_elem, int(LINE_BYTES))`), capturing 4 KiB-strided aliasing such as `MR=6` on 8-way L1D.
3. **Hierarchical L1, L2, and L3 working-set misses**: each loop order and `sweep_order` defines the active working set per core (`L1`, `L2`) and across shared cores (`L3`). `grid2d_rowblock` distinguishes two-level L2 reuse: inner row-block reuse (`ws_b_l2 = b_panel_bytes + a_block_bytes`) versus outer group reuse (`ws_b_group_l2 = b_group_bytes + a_block_bytes`). Capacity re-read misses use smooth LRU saturation curves above the `knee_frac` L1/L2 capacity knees, keeping shared L3 hits distinct from compulsory DRAM transfers and accounting for cross-core coherency handoff traffic.
4. **Hardware prefetcher, active stream limits, and TLB misses**: models hardware `active_streams` limits, multi-slab `sw_prefetch_b` schedules, and strided row walks exceeding 4 KiB pages that charge L1 DTLB / L2 STLB miss penalties (`l1_overlap=0.2` hides L1 DTLB hits under L3 line fills during packing while charging full page-walk latency above STLB capacity).
5. **Packing, K-split, and AMX epilogue overhead**: models pack read/write bandwidth, transpose/widening ALU cost, K-split partial C reduction and barrier synchronization, and AMX costs including `pack_b_cy_per_line`, `store_narrow_cy`, and serialized `tileloadd`/`tilestored` L2/L3 pressure.
6. **Parallel imbalance and synchronization**: computes exact busiest-worker tile assignment (`m_w`, `n_w`, `k_w`, and greedy 2D queue makespan), then adds `launcher` warmup/dispatch and phase barrier latencies.

### How the terms combine (revised after the live-VM test)

The first version took the larger of compute time and each bandwidth time,
which hides memory time under compute whenever the two are close. A test of
solver schedules on a live VM (docs/SCRATCH_KERNELS.md) measured every case
20% to 61% below its prediction. The rule now follows the
Execution-Cache-Memory model, and the changes are documented with their
evidence in docs/MODEL_ITERATIONS.md:

- **ECM sum.** The compute phase is `max(T_OL, T_nOL + T_data)`. `T_OL` is the
  FMA work. `T_nOL` is the load uops of the tile at the L1 load rate. `T_data`
  charges each byte once, at the rate of the farthest level it comes from,
  as the extra time over an L1 load.
- **Traffic outside the FMA loop adds.** The C tile is loaded and stored at
  tile boundaries, and the first fetch of a row piece of an in-place B stalls
  the tile. Both are added on top of the overlapped part.
- **Page hops.** A tile that reads B in place lands on a new page every K
  step when a row of B is a page or longer, so the DTLB reuse cycle is `kc`
  pages. The generator offers K depths that fit the DTLB and K depths the
  prefetcher can follow as streams.
- **Row hops.** Short reads at page-crossing strides (an in-place B walked by
  tiles, or the source of a narrow packed strip) are charged at a measured
  cost per hop, `hop_cycles + lines * hop_line_cycles`, for L3 and for DRAM.
- **A rows in one L1 set.** Unpacked A is charged the line-per-element
  penalty when the live rows plus `b_step_lines` overflow one L1 set.
- **AMX.** Tile loads add to the `tdpbf16ps` time (measured: no overlap), at
  measured L1, L2 and page-strided rates.
- **Tile efficiency.** The K loop runs at the FMA rate a real register tile
  reaches, measured against the bare FMA chains behind the clock (0.92 on the
  test VM). Presets carry 1.0.

## Mojo Codegen and Bounded Shortlist Autotuning

`solver/codegen.py` (`can_emit`, `_emit_rowdot`, `_emit_packed`, `_emit_mc_kc_nc`, `_emit_kc_mc_nc`, `_emit_grid2d`, `emit_bench_file`) generates standalone Mojo kernels directly from a verified `Schedule`:
- Unified `_emit_mc_kc_nc` supports all 12 `(pack_a, pack_b)` combinations (`none`/`widen_per_worker`/`widen_shared` paired with `none`/`shared_all`/`widen_per_worker`/`widen_shared`).
- `_emit_packed` hoists `while pc < k:` outside the column-chunk loop for per-worker packed A so A panels stay packed across column tiles.
- `_emit_grid2d` (`rowblock=True`) uses an `mc`-blocked B-panel-major sweep matching L1/L2 residency assumptions.
- Full interior micro-tiles specialize via comptime `FULL_N: Bool` (`tile_core`, `tile_mul_full`, `tile_mul_pf_full`, `tile_mul_ahead_full` in `solver/mojo_rt/tile.mojo`) to emit branchless unmasked stores, C write prefetches, and C pre-loads when `SETS == 1` and `accumulate=True`.

`solver/autotune.py` pairs zero-shot analytical ranking with bounded diverse-shortlist autotuning (`k` top diverse candidates benchmarked across interleaved multi-epoch runs against `matmul_dispatch`) and saves winning schedules per machine, shape, and dtype in `WisdomCache`.

## Z3 SMT Formal Verification

`solver/verify.py` translates hardware and schedule constraints into Z3 SMT queries:
- `prove_register_tile_optimum(hw, compute_dtype, m, n, k, widen_in_loop=False, ku=1)`: uses `z3.Optimize` over integer register tile dimensions (`mr`, `nr_full`, `nr_half`) subject to exact SIMD vector register pressure and scalar GPR limits, maximizing useful MACs per micro-kernel cycle step. It also explicitly checks that unbounded-tile relaxation (`vec_regs` constraint removed and capped only by matrix dimensions when finite) returns `unsat` when constrained below `cost`, proving physical register exhaustion limits tile growth.
- `verify_schedule(hw, prob, sched)`: checks every hardware and schedule constraint in Z3 and verifies `cost.total_ns >= lb.total_ns` against the provable SOL lower bound.
- `verify_lower_bound_soundness(hw, prob, schedules)`: checks all candidate schedules across warm and cold input assumptions.

## Live Calibration and CLI Usage

`solver/hw_probe.c` measures actual CPU topology and memory subsystem metrics directly in pure C + pthreads without hardcoded CPU tables:
- `cpuid` leaf inspection for physical cache sizes, associativity, line size, AVX2/AVX-512F/AVX-512-FP16/AMX flags, and virtual/physical core topology.
- Multi-threaded dependent and independent FMA microbenchmarks for sustained turbo clock, FMA pipeline latency, and dual-FMA throughput.
- Read/stream sweeps over L1, L2, L3, and DRAM arrays for per-core and aggregate bytes/cycle bandwidths.
- Random pointer-chasing page strides for L1 DTLB and L2 STLB miss latencies.
- Warm spin-pool vs cold pthread fork latency measurement.
- A footprint sweep of all-core read rate against total size, which gives the L3 capacity a shared VM actually keeps resident (often far below the cpuid figure).
- Row hops: reads of 2 and 8 lines at a page-crossing stride, out of L3 and out of DRAM, with all cores and with one core.
- AMX: the `tdpbf16ps` step alone, and with tile loads from L1, from L2 and from page-strided rows.
- Tile efficiency: a packed register tile over L1-resident operands, timed against the FMA chains before and after it.
- The probe counts the cores its affinity mask allows, so `taskset -c 0,1 python -m solver calibrate` describes a 2-core machine.

Run commands from the repository root with `.venv/bin/python`:

```bash
# Calibrate the local machine and write a reusable HardwareSpec JSON file
.venv/bin/python -m solver calibrate --out /tmp/haswell_live.json

# Optimize and Z3-verify a schedule on a preset or calibrated JSON file
.venv/bin/python -m solver solve --machine granite_rapids_4c --shape 96x11008x2048 --dtype f64
.venv/bin/python -m solver solve --machine granite_rapids_4c --shape 2048x2048x2048 --dtype bf16
.venv/bin/python -m solver solve --machine /tmp/haswell_live.json --shape 1024x1024x1024 --dtype f64

# Run formal Z3 register-tile optimality proofs and candidate soundness checks
.venv/bin/python -m solver verify --machine granite_rapids_4c
.venv/bin/python -m solver verify --machine haswell_2c

# Evaluate all 24 empirical hardware crossover benchmarks
.venv/bin/python -m solver crossovers

# Compare zero-fit solver predictions against docs/SOL.md tables
.venv/bin/python -m solver compare-doc --mode both

# Multi-sample live hardware calibration with HostProfile telemetry
.venv/bin/python -m solver calibrate --samples 2 --out scratch/machine/live_hw.json

# Emit a standalone Mojo kernel (or hysteresis-guarded adaptive selector with --adaptive)
.venv/bin/python -m solver codegen --machine granite_rapids_4c --shape 96x512x2048 --dtype f64 --policy auto --adaptive

# Autotune a bounded diverse shortlist in round-robin tournament mode with fingerprinted WisdomCache
.venv/bin/python -m solver autotune --machine granite_rapids_4c --policy auto --shape 256x256x256 --dtype f64 --mode autotune --k 6 --epochs 8 --runs 10 --cache scratch/wisdom.json

# Run the solver pytest suite
.venv/bin/pytest -q tests/test_solver.py

# Compile and run the 23-case Mojo codegen verification suite
.venv/bin/mojo build -I . tests/test_codegen.mojo -o /tmp/test_codegen && /tmp/test_codegen
```

## Validation Summary

Current verified state after the ECM, associativity, two-level L2, codegen, autotuner, and dual-mode bare-metal/VM updates (iteration history in `docs/MODEL_ITERATIONS.md`; framework synthesis in `docs/SOL_FRAMEWORK.md`):
- **Crossovers**: `23 / 24` empirical A/B crossover tests pass (Crossover 6, `Prefill PACK_A`, remains open at `238.5 vs 241.3`).
- **`compare-doc --mode both`** (zero-fit solver vs `docs/SOL.md`): `granite_rapids_4c` f64 median `8.0%` (`mean=7.5%`), bf16 AMX median `19.9%` (`mean=33.8%`), and `haswell_2c` AVX2 median `7.1%` (`mean=8.7%`).
- **Granite Rapids replay**: multi-candidate `heldshort_it5.txt` (`vm_cal5_1.json`) reaches `2.40%` mean clock-invariant regret across 10 shapes (raw un-normalized `harness.py score`: heldout median `|err|=13.2%`, `mean|err|=18.8%`, `bias=+4.7%`); `fixed_run3.txt` (`vm_cal5_1.json`) reaches `3.5%` train regret (`n=29`) and `0.0%` heldout regret (`n=15`); `fixed_2c.txt` (`vm_2c.json`) reaches `1.6%` train regret (`n=28`) and `0.0%` heldout regret (`n=15`).
- **Test gates**: `.venv/bin/pytest -q tests/test_solver.py` passes `36` tests (including dual-mode minimax policy, `HostProfile` fingerprinting, round-robin tournament variance gating, multi-sample calibration, and compiled adaptive Mojo execution), `.venv/bin/mojo build -I . tests/test_codegen.mojo` passes all `23` SIMD schedule-family cases (`err=0.0`), Z3 `verify` proves `unbounded_unsat=True` and `soundness=True` on both `granite_rapids_4c` and calibrated `haswell_2c_live.json`, and `tests/test_dispatch.mojo` and `tests/test_dtypes.mojo` pass.

The list below is the record of the first version.


- **Empirical crossovers**: 24 / 24 pass via `.venv/bin/python -m solver crossovers` (covering register-tile optimality on AVX-512 and AVX2, thin-N half-vector `12x(1Z+1Y)`, M=6 AVX2 `6x2`, pre-widening f16 vs in-loop widening, `PACK_A` tradeoffs across aspect ratios, half-L2 `KC` cliff at `2048x2048x4096`, `nopack` vs `packed` L2 transitions and 4 KiB aliasing, serial cutoffs, 2D grids on uneven N, `ksplit` deep-K, software-prefetched `9x5454x400`, `rowdot` `k`-vectorization, decode GEMV, and AMX group packing vs AVX-512 fallback).
- **Z3 formal verification**:
  - `granite_rapids_4c`: proves `1x(15+0)` on `1x11008x2048 f64`, `6x(4+0)` at `ku=2` on `96x11008x2048 f64` and `2048x2048x2048 f64` and `2048x2048x2048 bf16`, `6x(4+0)` on `6x2048x512 f64`, and `12x(1+1)` on `3000x24x640 f32`. All unbounded checks return `unsat` and all 12,846 candidate checks verify sound against SOL (`T_model >= T_SOL_LB`).
  - `haswell_2c`: proves `1x(7+0)` on `1x11008x2048 f64`, `4x(3+0)` on `96x11008x2048 f64` and `2048x2048x2048 f64` and `3000x24x640 f32`, and `6x(2+0)` on `6x2048x512 f64` and `2048x2048x2048 bf16`, with all 4,428 candidate checks verifying sound against SOL.
- **Zero-fit `docs/SOL.md` comparison (`compare-doc`)**:
  - `granite_rapids_4c` `f64` (16 shapes): median absolute error `7.1%` (`mean = 7.6%`), all schedules within `<= 98%` SOL.
  - `haswell_2c` AVX2 `f64`/`f32` (14 shapes): median absolute error `9.5%` (`mean = 12.7%`), all schedules within `78%` to `96%` SOL (`sq2048 f64` at `77.6` GFLOPS / `96%` SOL, `up-m512 f64` at `75.6` GFLOPS / `93%` SOL, `sq2048 f32` at `155.2` GFLOPS / `96%` SOL).
  - `granite_rapids_4c` `bf16` AMX (12 shapes): solver optimal schedules reach `24%` to `58%` SOL (`2399` to `5748` GFLOPS), above current empirical AMX numbers (`1614` to `3342` GFLOPS).
- **Live host calibration (`calibrate`)**: compiles and runs `hw_probe.c` on the 2-core AVX2 VM (`2.261 GHz`, 32 KiB L1, 256 KiB L2, 45 MiB L3, 5.58 B/cy aggregate DRAM bandwidth) and feeds directly into `solve` with Z3 verification.
- **Test suite**: `.venv/bin/pytest -v tests/test_solver.py` passes all 18 tests in 33.54s.
