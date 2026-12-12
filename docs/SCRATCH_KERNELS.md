# Scratch kernels: testing the solver's schedules on a live VM

This is an end-to-end test of the hardware model in `solver/`
(docs/SOLVER_MODEL.md). On one VM:

1. calibrate a `HardwareSpec` with `python -m solver calibrate`,
2. ask the solver for the best `Schedule` on five shape/dtype cases,
3. write one GEMM kernel per case in `scratch/` from that schedule alone,
4. measure each kernel against `matmul_dispatch` in the same process, and
   against the solver's own prediction.

Short version: the five kernels are correct, none beats `matmul_dispatch`
(three clear losses, one loss that became a tie on the second launch, one
tie), and **the solver over-predicts every case by 20% to 61%**. The gaps all
point the same way: the model treats memory time as fully hidden under
compute, and prices page-crossing strided reads at streaming bandwidth.

Everything below was measured on one shared VM on 2026-12-12. The numbers are
hardware- and boot-specific, and this VM's memory bandwidth moved by 20%
within the session (see "Calibrated spec"). Re-measure before comparing.

## Hardware identification

```
Model name:        Intel(R) Xeon(R) Processor @ 2.30GHz   (family 6, model 173, stepping 1: Granite Rapids)
CPU(s):            4, 1 thread per core, 1 socket, 1 NUMA node
Hypervisor:        KVM (guest kernel 6.18.44-fc), 15.7 GB RAM
SIMD:              AVX-512 F/DQ/BW/VL/VNNI/BF16/FP16, AVX2, FMA
AMX:               amx_tile, amx_bf16, amx_int8
L1d / L1i:         48 KiB / 64 KiB per core
L2:                2 MiB per core
L3:                504 MiB, one instance, shared by cpus 0-3 as the guest sees it
Pages:             4 KiB (transparent huge pages are madvise-only, none in use)
numpy BLAS:        OpenBLAS 0.3.34 (scipy-openblas64, DYNAMIC_ARCH). Not used here.
Toolchain:         Mojo 1.0.0b3.dev2026070806 (the setup.sh pin), gcc 13.3.0
```

This is a third machine class next to Machine A and Machine B of AGENTS.md:
same core count and ISA as Machine B, a higher clock, and a much larger L3
figure. The paper peak from the AGENTS.md formula is
2.3 GHz x 8 x 2 x 2 x 4 = 294 GFLOPS f64. The measured all-core peak is 423
to 444 GFLOPS (`sol/run.sh`), so the VM runs AVX-512 FMA at about 3.3 to
3.5 GHz.

The 504 MiB L3 is what cpuid reports, which is the host socket's whole L3.
A 4-vCPU guest does not own it. This matters below.

## Calibrated spec, and where it disagrees with sol/run.sh

`python -m solver calibrate` was run three times and `bash sol/run.sh` twice.
Calibration 1 and sol run 1 were taken back to back before any kernel work,
on an idle machine. Calibrations 2 and 3 and sol run 2 were taken later in
the same session. Bandwidths from the spec are converted with that
calibration's own clock (bytes/cycle x GHz).

| quantity | calibrate 1 | sol/run.sh 1 | calibrate 2 | calibrate 3 | sol/run.sh 2 |
|---|---|---|---|---|---|
| all-core AVX-512 clock, GHz | 3.294 | 3.47 implied | 3.416 | 3.395 | 3.30 implied |
| f64 FMA peak, 4 cores, GFLOPS | 421.7 | 444.3 | 437.3 | 434.6 | 423.0 |
| f32 FMA peak, 4 cores, GFLOPS | 843.3 | 889.8 | 874.5 | 869.2 | 810.0 |
| DRAM read, 1 thread, GB/s | 12.2 | 17.0 | 17.4 | 12.2 | 11.1 |
| DRAM read, 4 threads, GB/s | 55.3 | 60.5 | 54.6 | 48.3 | 42.8 |
| L3 read, 1 thread, GB/s | 21.0 | 28.5 | 29.1 | 19.2 | 19.9 |
| L3 read, 4 threads, GB/s | 89.3 | 106.5 | 101.5 | 75.4 | 73.7 |
| L2 read, 1 thread, GB/s | 165 | 176 | 172 | 168 | 170 |
| L2 read, 4 threads, GB/s | 661 | 704 | 689 | 670 | 647 |
| L1 read, 1 thread, GB/s | 422 | 267 | 437 | 435 | 241 |

The spec the kernels were derived from is calibration 1,
`scratch/machine/vm_live.json`:

```
4 cores @ 3.294 GHz, 32 vector registers x 64 B, 2 FMA units, FMA latency 3.87 cycles
L1   48 KiB 12-way   128 B/cycle per core (a floor, see below)
L2    2 MiB 16-way   50.2 B/cycle per core
L3  504 MiB 16-way   6.36 B/cycle one core, 27.1 B/cycle all cores, shared
DRAM                 3.70 B/cycle one core, 16.8 B/cycle all cores
TLB  64 / 1536 entries, 6.5 / 111.6 cycles per miss, 4 KiB pages
sync warm fork 836 ns, cold fork 67.7 us, barrier 627 ns
AMX  8 tiles 16 x 64 B, tdp 16 cycles, tile load 84 B/cycle (L1) and 44 B/cycle (L2), bf16 and fp16
model peaks: 421.7 GFLOPS f64, 843.3 GFLOPS f32, 13493 GFLOPS AMX bf16
```

Where the two disagree:

- **Same-minute pair (calibrate 1 against sol run 1): calibrate reads low
  everywhere.** FMA peak 5% low, 4-thread DRAM 9% low, 4-thread L3 16% low,
  single-thread DRAM and L3 26 to 28% low.
- **The spread between runs of the same tool is as large as that gap.**
  4-thread L3 read: 75 to 102 GB/s across three calibrations, 74 to 107 GB/s
  across two sol runs. 4-thread DRAM: 48 to 55 and 43 to 61. One calibration
  is one sample of a noisy quantity on this VM. Recalibrating moved the
  solver's predictions by -10% to +20% (decode: 20.9 became 18.8 and 25.2
  GFLOPS) and, on
  calibration 3, changed the prefill tile from 5x(5Z) ku=2 nc=80 to 4x(6Z)
  ku=1 nc=96. The other four schedules were the same on all three.
- **L1 bandwidth is a clamp in the spec.** `calibrate.py` takes
  `max(measured, 2 x vec_bytes)` = 128 B/cycle, which is 422 GB/s here.
  `sol/run.sh` measures 241 to 267 GB/s on one thread with its 4-chain loop.
- **L3 capacity.** The spec carries cpuid's 504 MiB. `sol/run.sh` sizes its
  "L3" read at 33.6 MB per thread (134 MB in all) and gets 74 to 107 GB/s.
  `matmul/sol.mojo` sizes it at 3/4 of the detected L3 (378 MB in all) and
  got 51 to 68 GB/s in the bench processes, against 46 to 63 GB/s for DRAM
  in the same process. A 378 MB footprint behaves like DRAM on this guest,
  so the usable L3 is well below what the spec says.
- **AMX is not measured by either tool.** `calibrate.py` fills `AmxSpec`
  with defaults. `matmul/sol.mojo` measured a tile peak of 11.1 to 12.9
  TFLOPS in the bench processes against the spec's 13.5.
- **Thread launch.** The spec's 0.7 to 0.86 us warm fork is the C probe's own
  spin pool. An empty `parallelize` over 4 workers in Mojo costs 6.4 to
  7.3 us at best and 8 to 11 us on average (`scratch/probe.mojo`).

## Cases and schedules

Suggested set kept, with one choice to make for f32. `512x512x512 f32` was
picked because it is a different regime from the other four (operands are
cache-resident, a call lasts under half a millisecond, so launch cost and
per-call overhead show) and because the solver gives it a different packing
than sq2048 (A read in place). The CPU has `amx_tile` and `amx_bf16`, so the
bf16 AMX case is included.

Each schedule is the "Best" line of
`python -m solver solve --machine scratch/machine/vm_live.json --shape ... --dtype ...`
(`scratch/model_report.py` prints all five with the model's term breakdown).
All five came back with `Z3 proof: valid=True status=sat lb_sound=True`.

| case | shape, dtype | register tile, ku | kc / mc / nc | loop order | packing A / B | parallel split (pm, pn, pk) | predicted GFLOPS | predicted % of model SOL |
|---|---|---|---|---|---|---|---|---|
| prefill | 96x11008x2048 f64 | 5x(5Z+0Y) = 5x40, ku=2 | 512 / 96 / 80 | kc_mc_nc | none / none | (1, 1, 4): K split | 389.7 | 92.4% of 421.7, compute-bound |
| decode | 1x11008x2048 f64 | 1x(15Z+0Y) = 1x120, ku=1 | 512 / 1 / 240 | kc_mc_nc | none / none | (1, 1, 4): K split | 20.9 | 12.0% of 173.2, L3 bandwidth |
| sq2048 | 2048x2048x2048 f64 | 6x(4Z+0Y) = 6x32, ku=4 | 1024 / 2048 / 128 | nc_kc_mc | shared / per_worker_panel | (1, 4, 1): N split | 404.3 | 95.9% of 421.7, compute-bound |
| sq512-f32 | 512x512x512 f32 | 6x(4Z+0Y) = 6x64, ku=4 | 128 / 512 / 64 | nc_kc_mc | none / per_worker_panel | (1, 4, 1): N split | 804.2 | 95.4% of 843.3, compute-bound |
| sq2048-bf16 | 2048x2048x2048 bf16 | AMX 32x(2 tiles) = 32x32, ku=1 | 2048 / 32 / 192 | grid2d_rowblock | none / per_worker_group | (1, 4, 1) on a 2D tile grid | 7243.0 | 53.7% of 13493, L2 bandwidth |

No schedule sets `sw_prefetch_b` or `stage_c_f32`.

## The kernels

All new code is in `scratch/`. Nothing in `matmul/` or `solver/` changed.

| file | what it is |
|---|---|
| `scratch/tile.mojo` | the SIMD register tile: MR rows x NV vectors of C held in registers over a K run, KU-unrolled. Operands are addressed through strides, so one loop serves packed and in-place A and B. A one-row tile keeps KU accumulator sets, which is the register count the solver's feasibility check charges it. |
| `scratch/ksplit.mojo` | `order=kc_mc_nc`, `pk` workers, no packing. Worker 0 writes its K slice's partial into C, the others into scratch planes, and a second parallel pass adds them. Used by prefill and decode. |
| `scratch/packed.mojo` | `order=nc_kc_mc`, `pn` workers over N chunks, per-worker packed B panels, A either packed once and shared or read in place. Used by sq2048 and sq512-f32. |
| `scratch/amx.mojo` | AMX bf16 on a 2D grid of 32x32 tiles, per-worker packed B groups, A read in place, C rounded to bf16 once. Used by sq2048-bf16. |
| `scratch/cases.mojo` | the five cases, each one call with the solver's values as literals. |
| `scratch/workspace.mojo` | a caller-owned, grow-only scratch buffer. |
| `scratch/test_scratch.mojo` | correctness checks. |
| `scratch/bench.mojo` | the A/B bench. |
| `scratch/probe.mojo` | one-change-at-a-time diagnostics for the gaps. |
| `scratch/model_report.py` | prints the solver's schedule and cost terms for the five cases. |
| `scratch/machine/` | the three calibrated specs and both `sol/run.sh` outputs. |
| `scratch/results/` | raw output of both bench launches and the probe. |

What is reused from the repo: `Matrix`, the standard library (`SIMD`,
`InlineArray`, `parallelize`, `alloc`, `llvm_intrinsic`), and in the bench
only, `matmul/sol.mojo`, `l3_cache_size`, and the two gate functions
`amx_usable` / `amx_shape_ok_for` that say whether `matmul_dispatch` sends a
bf16 shape to its AMX kernel (that decides the roofline). The kernels do not
import `fork_join`. They launch workers with the standard library's
`parallelize`.

Two things were read in the forbidden files, and are stated here for that
reason. First, the AMX instruction wrappers and the `arch_prctl` permission
call in `matmul/amx.mojo` (lines 105 to 131, 176 to 190 and 285 to 363), to
learn how Mojo reaches `tileloadd`, `tdpbf16ps` and `ldtilecfg` and how the
permission result is checked. `scratch/amx.mojo`
has its own wrappers over the same LLVM intrinsics. None of the tile kernel,
pack routines or blocking logic was read. Second, the top of
`matmul/gemv.mojo`, after all five kernels were written and measured, to
explain the decode gap.

Blocking and tile values come from the solver output only. Where a shape
leaves a remainder, the kernels use the same schedule values and handle the
edge: a tile built for exactly the remaining rows, whole vectors then scalar
columns for an in-place B, zero-padded panels for a packed B, a zero-padded
copy for short AMX tiles.

## Correctness

`mojo -I . scratch/test_scratch.mojo` runs every kernel on its own shape and
on four to six odd-sized shapes (row, column and K tails, several K blocks,
K slices shorter than `kc`, problems smaller than one tile). Each result is
checked against a naive float64 reference over the same dtype-rounded inputs
and against `matmul_dispatch`, with the repo's tolerances: absolute 1e-7 for
f64 (`tests/test_dispatch.mojo`), relative 1e-4 for f32 and 0.02 for bf16
(`tests/test_dtypes.mojo`). C starts full of junk.

All 31 checks pass. Worst errors: f64 7.4e-12, f32 4.8e-7 relative, bf16
0.0039 relative. The AMX kernel is bit-identical to `matmul_dispatch` on all
seven bf16 shapes.

The repo's own gates also pass on this VM with the pinned compiler:
`tests/test_dispatch.mojo` (224 OK), `tests/test_dtypes.mojo` (366 OK),
`pytest tests/test_solver.py` (18 passed).

## Results

`mojo -I . scratch/bench.mojo`: 10 epochs, each a peak over 12 interleaved
A/B reps of the scratch kernel and `matmul_dispatch` on the same operands in
one process, rep order alternating. Ratio is scratch / dispatch, mean and
sample stdev over epochs, with the 2-sigma verdict of `bench/focus.mojo`.
%SOL divides each kernel's mean GFLOPS by the shape's roofline from
`matmul/sol.mojo`, measured in that process. Model error is measured scratch
GFLOPS over predicted, minus one.

Launch 1 (`scratch/results/bench_run1.txt`). Measured in this process: FMA
peak 393 GFLOPS f64 and 861 f32, AMX tile peak 12891 GFLOPS, L3 read
68 GB/s, DRAM read 63 GB/s.

| case | solver schedule | predicted GFLOPS | scratch GFLOPS | dispatch GFLOPS | ratio, verdict | %SOL scratch | %SOL dispatch | model error |
|---|---|---|---|---|---|---|---|---|
| prefill 96x11008x2048 f64 | K split x4, 5x(5Z) ku=2, kc=512 nc=80, no packing | 389.7 | 151 | 259 | 0.585 +/- 0.014 **LOSE** | 38.5 (compute) | 65.9 | **-61%** |
| decode 1x11008x2048 f64 | K split x4, 1x(15Z) ku=1, kc=512 nc=240, no packing | 20.9 | 13.0 | 16.1 | 0.807 +/- 0.025 **LOSE** | 75.6 (bw) | 93.8 | **-38%** |
| sq2048 2048x2048x2048 f64 | N split x4, 6x(4Z) ku=4, kc=1024 nc=128, shared packed A, packed B panels | 404.3 | 322 | 339 | 0.950 +/- 0.018 **LOSE** | 82.1 (compute) | 86.4 | **-20%** |
| sq512-f32 512x512x512 f32 | N split x4, 6x(4Z) ku=4, kc=128 nc=64, A in place, packed B panels | 804.2 | 575 | 650 | 0.885 +/- 0.029 **LOSE** | 66.8 (compute) | 75.5 | **-28%** |
| sq2048-bf16 2048x2048x2048 bf16 | AMX 32x32 grid x4, kc=2048 nc=192, A in place, packed B groups | 7243.0 | 4298 | 4398 | 0.978 +/- 0.023 tie | 33.3 (compute, AMX peak) | 34.1 | **-41%** |

Launch 2 (`scratch/results/bench_run2.txt`), a separate, later process with
lower ceilings (FMA peak 366 f64, 886 f32, AMX 12478, L3 read 51,
DRAM read 46). Absolute GFLOPS are not comparable across the two launches.
Ratios and verdicts are:

| case | scratch | dispatch | ratio, verdict | %SOL scratch | %SOL dispatch | model error |
|---|---|---|---|---|---|---|
| prefill | 142 | 246 | 0.578 +/- 0.011 LOSE | 38.9 | 67.3 | -63% |
| decode | 11.8 | 14.4 | 0.827 +/- 0.082 LOSE | 91.3 | 111.2 | -44% |
| sq2048 | 316 | 335 | 0.943 +/- 0.014 LOSE | 86.4 | 91.6 | -22% |
| sq512-f32 | 547 | 609 | 0.898 +/- 0.069 tie | 61.7 | 68.8 | -32% |
| sq2048-bf16 | 4160 | 4338 | 0.959 +/- 0.021 tie | 33.3 | 34.8 | -43% |

Reading the two together:

- prefill, decode and sq2048 lose in both launches. sq512-f32 loses in the
  first and is a tie in the second (same mean, wider spread: a 0.4 ms call is
  exposed to this VM's scheduling noise). sq2048-bf16 is a tie in both.
- **The prediction is off by more than 15% in all five cases, and always
  high: 20% to 63%.** No case is inside 15%.
- Decode's %SOL uses the L3 read rate because the 180 MB footprint is under
  the detected 504 MiB. The dispatch reading above 100% in launch 2 is the
  cold-roofline effect AGENTS.md describes.

## Where each kernel loses, and which model term it points at

`scratch/probe.mojo` changes one thing at a time against the schedule's own
values, interleaved in one process (5 epochs, peak of 6 reps; raw output in
`scratch/results/probe_run1.txt`, an earlier launch of the same variants
agreed except where noted). Term names are the numbered terms of
docs/SOLVER_MODEL.md and the variables of `solver/cost_model.py`.

### prefill: the strided unpacked B term (term 4), and kc=512

The schedule reads B in place, 512 rows down a 40-column strip. B's rows are
88 KB apart, so every k step lands on a new page 22 pages on.

| measurement | result |
|---|---|
| 5x(5Z) tile alone, one core, operands in L2, B rows contiguous | 94 GFLOPS |
| same, B rows 11008 doubles apart | 64 to 68 GFLOPS |
| the kernel on one K slice with one worker | 40 to 43 GFLOPS per core (the 4-worker run is 4 x 36 to 38) |
| variant kc=64 | 1.37 and 1.40 x the schedule |
| variant kc=128 | 1.32 and 1.25 x |
| variant kc=256 | 1.10 and 1.06 x |
| variant nc=40 / nc=320 | 0.99 to 1.00 / 0.66 to 0.68 x |
| variant K=2040 (A row stride off the power of two) | 1.00 x |
| variant N=11009 (B row stride off the line grid) | 0.93 x |

So the loss is per core, it is there with everything resident in L2 (30%),
it grows when each new kc x nc chunk of B has to come from beyond L2 with no
prefetch stream to help, and it shrinks as the walk gets shorter. A's
aliasing is not involved. The model charges this schedule 0.077 ms of TLB and
strided-B cost out of 11.1 ms (`strided_b_conflict_cycles` plus
`_tlb_miss_cycles`), prices the 162 MB per worker that misses L2 at streaming
L3 bandwidth, and then drops it: memory is 10.74 ms and compute is 10.77 ms,
and the model takes `max(compute_cycles, memory_cycles)`. With that term near
zero the solver had no reason to prefer a short kc, and it ranked the packed
families 18% below this schedule (319 GFLOPS). The measured order is the
reverse: `matmul_dispatch` reaches 259.

### decode: L3 capacity for the prediction, split and prefetch for the loss

Prediction. The model sees a 504 MiB L3, counts the 180 MB B as L3-resident,
and prices it at the L3 rate (27.1 B/cycle, 89 GB/s): 20.9 GFLOPS. On this
guest a footprint that size reads at the DRAM rate (see "L3 capacity" above).
Priced at the calibrated DRAM rate (16.8 B/cycle, 55.3 GB/s) the same
schedule is 0.25 flops/byte x 55.3 = 13.8 GFLOPS. Measured: 13.0.

Loss against dispatch. Blocking is not the cause: kc=1, kc=8 (B walked along
its rows), kc=64 and nc=120 all stay inside noise (0.86 to 1.12, stdev up to
0.32). Worker scaling is close to linear (one worker 0.285, two workers
0.517 of four), so each worker is held by its own fetch rate: 9 to 13 GB/s, which
is what a single streaming thread reads from DRAM here (11 to 17 GB/s). What is left is
the schedule's `par=(1,1,4)` K split and `pf=False`. `matmul_dispatch` splits
the columns of C and issues software prefetches for the next rows of B, and
reads at the full 4-thread DRAM rate (16.1 GFLOPS = 64 GB/s in launch 1). The
solver had that family (`prefetch_ncols_gemm`) at 20.6 against 20.9 for the K
split. It cannot tell them apart: the strided-B and prefetch terms are
switched off for M = 1 (`and m > 1` in `cost_model.py`), so every family is
priced at the same bandwidth. This attribution is the least certain of the
five, since no scratch variant with prefetch was built.

### sq2048: the micro-kernel compute term (term 1), and the clock

The schedule itself is sound. Its neighbours are all within 6%: kc=512 at
0.97 to 0.99, kc=256 at 0.95 to 0.96, reading A in place instead of packing
it at 0.97 to 1.00, and kc=256 with nc=512 (the same 1 MB slab in panels a
quarter as deep) at 1.04 to 1.06. That last one would close most of the 5%
gap to dispatch.

The 20% prediction error splits in two:

- The denominator. The spec's 3.294 GHz gives a 421.7 GFLOPS peak. The
  all-core peak measured inside the bench process was 393 and 366. That is 7
  to 13 points of the error, and it is launch-to-launch drift of this VM's
  AVX-512 clock, which a one-off calibration cannot follow.
- The efficiency. The model has the 6x(4Z) tile at about 12.1 cycles per k
  step, against the 12.0 that two FMA units allow for 24 FMAs, and hides 27.6 ms of L2 traffic under
  41.0 ms of compute. Measured alone on one core with packed operands in L2,
  the tile reaches 98 GFLOPS against a one-core FMA peak of 110: 89%. The whole kernel reaches 82 to 86% of the in-process peak, and
  `matmul_dispatch` 86 to 92%. The model predicted 95.9%.

### sq512-f32: kc=128, and per-call overhead

The solver picks kc=128 so the 32 KB B panel stays in L1. With kc=128 every C tile is written and read back four
times and each worker packs eight panels. The variant with kc=512 (one K
block, a 131 KB panel in L2) ran at 1.19 +/- 0.03 x the schedule in one probe
launch and 1.10 +/- 0.06 in the other. kc=256 was 1.07 in one and 0.94 in the
other, so only the direction of kc=512 is solid. The tile alone reaches 199
GFLOPS on one core against a one-core f32 peak of 228 (87%), the same
shortfall as sq2048.

Thread launch is under-modelled by a factor of ten (7 to 11 us for an empty
`parallelize` against the spec's 0.84 us) but that is 2% of a 470 us call.
The same schedule on 2048x2048x2048 f32 runs at 0.85 to 0.90 of the 512 cube's
GFLOPS, so launch cost is not what holds the small problem back.

### sq2048-bf16: uncalibrated AMX load terms, and hidden A traffic

The schedule holds against its neighbours: nc=32 at 0.58 to 0.62, nc=96 at
0.88 to 0.91, nc=320 at 0.89 (noisy), nc=512 at 0.52, kc=512 at 0.65. The
solver's nc=192 and kc=2048 are the best values probed, and the kernel ties
`matmul_dispatch`.

The prediction is 41% high. One K step is 4 tile loads and 4 tdpbf16ps. On
one core, alone:

| K step | measured | model |
|---|---|---|
| 4 tdpbf16ps, no loads | 20.1 ns | 64 cycles = 19.4 ns |
| with loads, 32 KB of tiles in L1 | 24.5 ns | compute hides them: 19.4 ns |
| with loads from L2, A tile rows together | 27.1 to 29.7 ns | 93 cycles = 28.3 ns |
| with loads from L2, A tile rows 4096 B apart (packA=none, K=2048) | 36.4 ns | 28.3 ns |
| with loads from L2, A tile rows 4160 B apart | 33.1 ns | 28.3 ns |
| the whole kernel, per K step and worker | 61 ns | 36.2 ns |

The preset `tile_load_l2_bpc` is right for tiles whose rows sit together.
Reading A in place puts the 16 rows of a tile on 16 pages, and that costs 11% to
34% more (less when the rows are off the 4 KiB grid), which the AMX terms do
not see. The remaining 25 ns per step is
outside the loop: packing B, rounding and storing C, and re-reading every
131 KB row block of A from beyond L2 once per column group through those
same strided loads. The model counts that traffic (28.7 MB per worker from
L3) and then hides it under `max(compute_cycles, memory_cycles)`.

One more effect the model has no term for: with N = 2048 the rows of C and B
are exactly 4096 B apart. The variant with N = K = 2080 ran at 1.10 +/- 0.10
and 1.11 +/- 0.02 x, while K = 2080 alone ran at 1.00 to 1.01.
`_effective_capacity` looks at A and B reads in the compute loop only.

### The common thread

Every gap is on the memory side, and the same two modelling choices are
behind them:

1. `compute_phase_cycles = max(compute_cycles, memory_cycles) + tlb_cycles`.
   Memory time under the compute time costs nothing. In all five kernels the
   measured time is closer to a sum.
2. Strided reads that cross a page every step are priced at the streaming
   bandwidth of the level they come from, plus a small TLB charge. Measured,
   they cost 30% with the data already in L2 (prefill tile, AMX A tiles) and
   much more on a first touch from beyond L2.

On top of that, three inputs are not what this VM delivers: the L3 capacity
(cpuid's host figure), the AMX constants (presets) and the all-core clock
(one sample of a quantity that drifts 10% between launches).

## Reproduce

```bash
git fetch origin claude/gifted-hamilton-3my9hc && git checkout claude/gifted-hamilton-3my9hc
bash setup.sh                     # needs whl.modular.com and us-central1-python.pkg.dev reachable
source .venv/bin/activate
uv pip install z3-solver pytest

# hardware and ceilings
lscpu | grep -E "Model name|CPU\(s\)|MHz|cache|Flags"
python -m solver calibrate --out scratch/machine/vm_live.json
bash sol/run.sh

# schedules and predictions (one case, then all five with cost terms)
python -m solver solve --machine scratch/machine/vm_live.json --shape 96x11008x2048 --dtype f64
python scratch/model_report.py scratch/machine/vm_live.json

# correctness
mojo -I . scratch/test_scratch.mojo

# the table: 10 epochs x peak of 12 interleaved reps
mojo -I . scratch/bench.mojo
mojo -I . scratch/bench.mojo --quick      # one epoch, sanity only

# diagnostics behind the attribution
mojo -I . scratch/probe.mojo
```

Recalibrating overwrites `vm_live.json`. If the solver then prints different
values, the literals in `scratch/cases.mojo` and the `predicted` list in
`scratch/bench.mojo` are the two places that carry them.

## Limits of this test

- One VM, one session. The ratios and verdicts repeated across two
  launches. The absolute GFLOPS did not, and should not be quoted alone.
- The kernels are plain implementations of the schedules. They add nothing
  the schedule does not ask for (no software prefetch, no alignment tricks),
  and they were not tuned after measuring. A more careful implementation of
  the same schedule could move a few percent. It would not close 20 to 60%.
- The bench runs under the JIT (`mojo file.mojo`), like `bench/focus.mojo`.
  `matmul/fork_join.mojo` documents that it takes its plain task path there,
  so both sides launch workers through runtime tasks.
- The probe is 5 epochs per variant. Where its two launches disagreed
  (sq512-f32 kc=256) the text says so.
