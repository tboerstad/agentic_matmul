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
  verify.py               Z3 SMT register-tile optimization and runtime bound verification
  optimize.py             Compositional candidate generation and global schedule optimization
  codegen.py              Mojo kernel emitter across SIMD and AMX schedule families
  autotune.py             Bounded diverse-shortlist autotuner, benchmark runner, and WisdomCache
  mojo_rt/                Mojo runtime (`__init__.mojo`, `tile.mojo`, `amx_rt.mojo`, `workspace.mojo`)
  hw_probe.c              Standalone C microbenchmark for CPU/cache/TLB/fork-join probing
  calibrate.py            Compiles hw_probe.c and builds a live JSON-serializable HardwareSpec
  benchmark_crossovers.py 24 empirical A/B crossover tests and docs/SOL.md comparison
  __main__.py             CLI entry point (`python -m solver`)
tests/
  test_solver.py          Pytest suite covering feasibility, Z3 checks, dynamic codegen, calibration, CLI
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
1. **Micro-kernel compute pipeline**: balances FMA throughput, load/store port issue pressure, dependent FMA latency chains (limiting tall-K serial or rowdot reductions), half-vector tail costs, and in-loop widening vector ALU instructions. AVX-512 tiles using `ku >= 4` whose live register footprint exceeds `vec_regs` (`rows * nv_total + 3 * nv_total > vec_regs`, such as `6x4 ku=4`) receive an explicit register spill charge per K step, and SIMD tiles whose load-to-FMA ratio exceeds the full-register ISA reference tile (`6x4` on AVX-512, `4x3` on AVX2) pay proportional dispatch contention per K step (keeping full `6x4`/`5x5`/`4x6` tiles ahead of narrower `6x2 ku=4` tiles on shapes such as `127x513x301`). On AMX, `AmxSpec.allcore_ghz` captures sustained multi-core TMUL clock and scales `total_ns` and `compute_achievable_sol` (`min(hw.ghz, allcore_ghz)` when `active > 1`), while `compute_lower_bound` keeps `hw.ghz`.
2. **Set-associative effective capacity and L1 thrash budget**: for strided unpacked operands whose row stride shares a large power-of-2 factor with cache set count, `_effective_capacity()` shrinks usable L1/L2 capacity to `(contiguous_line_span * sets / gcd(stride_lines, sets)) * associativity * line_bytes`. When strided unpacked A shares L1/L2 with contiguous packed B, set contention scales packed B by A's occupied set fraction (`eff_cap / cap`). Unpacked strided A rows check `a_rows_thrash = rows_per_set + max(2, b_step_lines + 2) > hw.l1.associativity` (`b_step_lines = _ceildiv(nr * b_elem, int(LINE_BYTES))`), capturing 4 KiB-strided aliasing (`MR=6` on 8-way L1D) and L1 set-saturation penalties (`ways_needed >= associativity`), while sub-page power-of-two A strides (`1 KiB`, `2 KiB`) pay partial L1 set-conflict bandwidth penalties.
3. **Hierarchical L1, L2, and L3 working-set misses**: each loop order and `sweep_order` defines the active working set per core (`L1`, `L2`) and across shared cores (`L3`). `grid2d_rowblock` separates inner row-block reuse (`ws_b_l2 = b_panel_bytes + a_block_bytes`) from outer group reuse (`ws_b_group_l2 = b_group_bytes + a_block_bytes`). Under `nc_kc_mc` with `a_panel_major`, `ws_b_l2` includes the full `MR`-by-`eff_nc` C strip (`c_strip_bytes`) and `miss_b_slab` includes the concurrent source B stream, while `b_panel_major` bounds A residency per panel sweep with L2-sized `MC` blocks (`sched.mc < prob.m`). Packed-B slabs and shared per-worker packed A model partial L3 spill when exceeding L2, active multi-slab `sw_prefetch_b` schedules blend `miss_b_l2` with next-slab eviction pressure across the prefetched call fraction, and unpacked narrow-MR strips attenuate row-hop penalties on deep contiguous `K` blocks. Capacity re-read misses use smooth LRU saturation curves above the `knee_frac` L1/L2 capacity knees, distinguishing shared L3 hits from compulsory DRAM transfers and cross-core coherency handoff traffic.
4. **Hardware prefetcher, active stream limits, and TLB misses**: models hardware `active_streams` limits, multi-slab `sw_prefetch_b` (bounded by the active M block `eff_mc` / `m_w` and capped by STLB page-strided B sources), AMX `sw_prefetch_a` issue overhead, and strided row walks exceeding 4 KiB pages that charge L1 DTLB / L2 STLB miss penalties (`l1_overlap=0.2` hides L1 DTLB hits under L3 line fills during packing while charging full page-walk latency above STLB capacity). Sub-page strided B walks whose active `eff_kc * stride_b` working set exceeds `l1_entries` pages also charge overlapped DTLB misses (steering `384^3 f64` at 288 pages to packed B while keeping `256^3 f64` unpacked).
5. **Packing, K-split, and AMX epilogue overhead**: models pack read/write bandwidth, transpose/widening ALU cost, K-split partial C reduction and barrier synchronization, and tile-boundary `c_edge_cycles` counting unhidden C accumulate reads alongside overlapped C writebacks. For AMX, `amx_pack_a_block` reruns across each column group (`amx_groups`) and B packs in strips of at most 8 column panels, keeping unpacked inter-group A re-reads, `_eval_pack_a`, and `_eval_pack_b` consistent while charging `pack_b_cy_per_line`, `store_narrow_cy`, serialized `tileloadd`/`tilestored` pressure, and `kc < k` intermediate `f32` accumulator spill/reload separately from final C narrowing and store.
6. **Parallel imbalance and synchronization**: computes exact busiest-worker tile assignment (`m_w`, `n_w`, `k_w`, and greedy 2D queue makespan), then adds `launcher` warmup/dispatch and phase barrier latencies.

### How the terms combine (revised after live-VM calibration)

The first version took the larger of compute time and each bandwidth time,
which hides memory time under compute whenever the two are close. Measuring
solver schedules on a live VM showed every case 20% to 61% below that naive max
prediction. The model now follows the Execution-Cache-Memory (ECM) structure:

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

`solver/codegen.py` (`can_emit`, `_emit_rowdot`, `_emit_packed`, `_emit_mc_kc_nc`, `_emit_kc_mc_nc`, `_emit_grid2d`, `_emit_amx`, `emit_test_file`, `emit_bench_file`, `emit_tournament_file`, `emit_batch_tournament_file`, `emit_adaptive_kernel`) emits standalone Mojo kernels calling `solver/mojo_rt/tile.mojo` and `solver/mojo_rt/amx_rt.mojo`:
- `_emit_packed` emits `MC`-blocked `jc -> pc -> pack_B -> ic(MC) -> pack_A(MC x KC) -> sweep` loops when `sched.mc < prob.m` under `pack_a in ("per_worker", "widen_per_worker")` to keep per-worker A L2-resident across tall `M` shapes inside a single worker, while `pack_b_slab` applies `panel_pad` stride padding, guarded full-span column prefetching, and `unsafe_as_noalias()` / `as_imm()` pointer annotations.
- Unified `_emit_mc_kc_nc` handles all 12 `(pack_a, pack_b)` combinations (`none`/`widen_per_worker`/`widen_shared` paired with `none`/`shared_all`/`widen_per_worker`/`widen_shared`) as well as M-parallel `k_outer` (`kc`-outer L1-B-blocked) execution for thin-`N` shapes.
- `_emit_grid2d` (`rowblock=True`) uses an `mc`-blocked B-panel-major sweep matching L1/L2 residency assumptions.
- `_emit_kc_mc_nc` and `_emit_ksplit` dispatch `M == 1` decode shapes to L1-blocked dual-chain `gemv_row_block` with tuned row-ahead `BPF` prefetch (`8` for `>= 4 KiB` B rows, `4` otherwise), and `_tile_k_step` advances `BPF` prefetches along `K`.
- `_emit_rowdot` delegates to `rowdot_driver` in `tile.mojo` and transposes small B matrices (`<= 64 KiB`) serially on the calling thread (`bt_elems * size_of[Scalar[SDT]]() <= 65536`).
- Full interior micro-tiles specialize via comptime `FULL_N: Bool` (`tile_core`, `tile_mul`, and `tile_mul_pf` in `tile.mojo`), `pack_a_panel` vectorizes full and widened packing (`4`-wide and `interleave` for even `MR`), and K-split reduction, C narrowing, and `cast_range` use `W`-wide SIMD loops.
- `_emit_amx` delegates to `amx_gemm_core` and its spill-free `@no_inline` `_amx_k_sweep` loop in `amx_rt.mojo`, using `llvm.x86.tileloaddt164` on the streaming operand (`B` for multi-tile `per_worker_group`, `A` for `per_worker_panel`), skipping unused half-tiles (`rows <= 16` or `cols <= 16`) on partial edges, gating `amx_pf_c` on C matrices of at least `1 MiB`, double-buffering L1 `ctmp` (up to `2 MiB`), packing VNNI B in 8-panel strips with a 64B spare row, using single-instruction `vcvtne2ps2bf16` and 512-bit stores in `amx_pack_vnni_pair` / `amx_pack_a_block` / `amx_pad_a_kstep`, and narrowing outputs via `amx_store_c_pair` / `amx_store_c_tile`.

`solver/optimize.py` and `solver/autotune.py` include AVX-512 `5x5` and `4x6` (`ku=2`) canonical tiles, prune dominated AMX sub-tiles when shapes divide cleanly, run a two-tier `select_diverse_shortlist` architecture pass (`_arch_family_key`) ahead of micro-tile diversity with emitted-equivalence deduplication (`_emitted_equiv_key` and `Schedule.compute_pfl`) and a clean SIMD anchor when `k >= 4`, benchmark the bounded shortlist in interleaved multi-epoch tournaments (`select_kernels_batch` / `python -m solver autotune --shapes ... --skip-sol-probe`), and persist winners in `WisdomCache`.

## Z3 SMT Verification and Register-Tile Optimization

`solver/verify.py` uses Z3 for discrete register-tile selection and schedule constraint checking:
- `prove_register_tile_optimum(hw, compute_dtype, m, n, k, widen_in_loop=False, ku=1)`: encodes symbolic SIMD vector register capacity and scalar GPR limits in `z3.Optimize`, evaluates an integer-scaled micro-kernel objective over discrete candidate tuples `(mr, nr_full, nr_half)`, and checks in a separate solver that an unbounded tile exceeding `vec_regs` is `unsat`.
- `verify_schedule(hw, prob, sched)`: checks architectural constraints (tile register budgets, unroll/parallel splits, grid constraints) in Z3 and confirms that the evaluated runtime satisfies `cost.total_ns + 1e-9 >= lb.total_ns`, exporting an SMT-LIB2 certificate.
- `verify_lower_bound_soundness(hw, prob, schedules)`: checks all feasible candidate schedules against the SOL lower bound and certifies the tightest margins in Z3.

## Live Calibration and CLI Usage

`solver/hw_probe.c` measures CPU topology and memory subsystem metrics directly in C + pthreads and `solver/calibrate.py` maps them into `HardwareSpec`:
- `cpuid` leaf inspection for physical cache sizes, associativity, line size, AVX2/AVX-512F/AVX-512-FP16/AMX flags, and thread topology.
- Multi-threaded dependent and independent FMA microbenchmarks assuming dual-FMA x86 execution pipelines (`fma_units`) to measure sustained turbo clock and FMA pipeline latency.
- Read/stream sweeps over L1, L2, L3, and DRAM arrays for per-core and aggregate bytes/cycle bandwidths.
- Deterministic Fisher-Yates single-cycle pointer chasing over staggered 4 KiB pages (`chase_pages`) to measure L1 DTLB (256-page vs 16-page delta) and L2 STLB (4096-page vs 256-page delta) miss latencies; `calibrate.py` pairs these probes with standard x86 page geometry (`page_bytes=4096`, `l1_entries=64`, `l2_entries=1536`) and AVX2/AVX-512 load/store port counts.
- Warm spin-pool vs cold pthread fork latency measurement (`fork_warm_ns` and `fork_cold_ns`, mapped with `phase_barrier_ns` and `parallelize_ns`).
- Footprint sweep of all-core read rate against buffer size to measure usable L3 capacity under VM/host pressure.
- Row hops: reads of 2 and 8 lines at a page-crossing stride from L3 and DRAM across all cores and single core.
- AMX: `tdpbf16ps` step alone, plus tile loads from L1, L2 (with L2 B-traffic subtracted for strided A), and page-strided rows.
- Tile efficiency: packed register tile over L1-resident operands timed against adjacent FMA chains.
- The probe counts cores allowed by the process affinity mask, so `taskset -c 0,1 python -m solver calibrate` characterizes a 2-core slice.

Run commands from the repository root with `.venv/bin/python`:

```bash
# Calibrate the local machine and write a reusable HardwareSpec JSON file
.venv/bin/python -m solver calibrate --out /tmp/haswell_live.json

# Optimize and Z3-verify a schedule on a preset or calibrated JSON file
.venv/bin/python -m solver solve --machine granite_rapids_4c --shape 96x11008x2048 --dtype f64
.venv/bin/python -m solver solve --machine granite_rapids_4c --shape 2048x2048x2048 --dtype bf16
.venv/bin/python -m solver solve --machine /tmp/haswell_live.json --shape 1024x1024x1024 --dtype f64

# Run Z3 register-tile optimization and runtime bound verification
.venv/bin/python -m solver verify --machine granite_rapids_4c
.venv/bin/python -m solver verify --machine haswell_2c

# Evaluate all 24 empirical hardware crossover benchmarks
.venv/bin/python -m solver crossovers

# Compare zero-fit solver predictions against docs/SOL.md tables
.venv/bin/python -m solver compare-doc --mode both

# Multi-sample live hardware calibration with HostProfile telemetry
.venv/bin/python -m solver calibrate --samples 2 --out /tmp/live_hw.json

# Emit a standalone Mojo kernel (or hysteresis-guarded adaptive selector with --adaptive)
.venv/bin/python -m solver codegen --machine granite_rapids_4c --shape 96x512x2048 --dtype f64 --policy auto --adaptive

# Autotune a bounded diverse shortlist in round-robin tournament mode with fingerprinted WisdomCache
.venv/bin/python -m solver autotune --machine granite_rapids_4c --policy auto --shape 256x256x256 --dtype f64 --mode autotune --k 6 --epochs 8 --runs 10 --cache /tmp/wisdom.json

# Run the solver pytest suite (including dynamic Mojo execution across all schedule families)
.venv/bin/pytest -v tests/test_solver.py
```

## Validation Summary

Current verified state after the ECM, associativity, two-level L2, codegen, autotuner, and dual-mode bare-metal/VM updates (framework synthesis in `docs/SOL_FRAMEWORK.md`):
- **Crossovers**: `24 / 24` empirical A/B crossover tests pass.
- **`compare-doc --mode both`** (zero-fit solver vs `docs/SOL.md`): `granite_rapids_4c` f64 median `5.9%` (`mean=5.9%`), bf16 AMX median `17.4%` (`mean=31.1%`), and `haswell_2c` AVX2 median `5.4%` (`mean=8.3%`).
- **Granite Rapids replay**: multi-candidate empirical replays reach `2.40%` mean clock-invariant regret across 10 shapes (`heldshort_it5` `n=71` median `|err|=13.2%`), `3.5%` train regret / `0.0%` heldout regret on 4c (`n=29`/`n=15`), and `1.6%` train regret / `0.0%` heldout regret on 2c (`n=28`/`n=15`).
- **Test gates**: `.venv/bin/pytest -v tests/test_solver.py` covers `56` tests (including dual-mode minimax policy, `HostProfile` fingerprinting, round-robin tournament variance gating, multi-sample calibration, compiled adaptive Mojo execution, calibrated GNR prefill/cliff/ranking checks, MC-blocked `pack_a` execution, GNR bf16/f16 AMX and decode GEMV assembly verification, two-tier shortlist diversity dedup, O(1) 2D grid worker geometry, decode GEMV equivalence dedup, prefetch equivalence, tolerance forwarding, and dynamic Mojo correctness across `48` SIMD/half-vec/AMX-fallback schedule configurations), and Z3 `verify` passes on both `granite_rapids_4c` and `haswell_2c`.



