# Speed-of-light (SOL) and SOTA analysis

Measured 2026-07-06 on the 2.10 GHz Xeon (Machine B class: 4 cores, AVX-512,
2 MB/core L2, 260 MB shared L3, KVM). The CPU also reports `amx_bf16`,
`amx_tile`, `amx_int8`, `avx512_fp16`, and `avx512_bf16`, which matter for the
low-precision ideas below. All compute and bandwidth ceilings here are
**empirical**, measured in the same boot as the kernel benchmarks with the
microbenchmarks in `sol/` (`bash sol/run.sh`). Re-measure on your machine
before comparing; every number is hardware- and even boot-specific.

This file says how fast a shape could go. docs/MODEL.md says how fast each
kernel does go and why: a cycle-per-cache-line model of the machine that
splits a shape's time into the FMA limit, tile loss, A, B and C traffic,
pack, straggle and launch, and is checked against the running code by
`bench/model.mojo`.

## Compute SOL: measured FMA peak beats the paper formula

The paper formula in AGENTS.md uses the base clock:

```
2.1 GHz x 8 lanes x 2 (FMA) x 2 units x 4 cores = 268.8 GFLOPS f64
```

Measured with a 16-chain AVX-512 FMA microbenchmark (`sol/sol_fma.c`), the
cores turbo well above base under full-width FMA load:

| | 1 core | 4 cores | implied clock |
|---|---|---|---|
| f64 FMA peak | 82 GFLOPS | **310 GFLOPS** | 2.57 / 2.43 GHz |
| f32 FMA peak | 166 GFLOPS | **666 GFLOPS** | same |

The measured all-core peak is 15% above the paper number. Use the measured
peak as the denominator for efficiency claims, and re-measure it in the same
boot as the kernel run (turbo policy varies across VM placements).

Derived ceilings for the narrow types on this part:

- **f16 (avx512_fp16 native FMA): ~1330 GFLOPS** (2x the f32 peak: 32 lanes).
- **bf16 via f32-convert: ~666 GFLOPS** (compute in f32 after upconvert).
- **bf16 via AMX (`tdpbf16ps`): ~9.8 TFLOPS paper** (1024 flops/cycle/core at
  ~2.4 GHz). Unvalidated on this machine; even 30% of it is ~3 TFLOPS.

## Memory SOL

Measured with an AVX-512 read sweep at cache-sized footprints (`sol/sol_bw.c`):

| Level | 1 thread | 4 threads |
|---|---|---|
| DRAM read | 14.6 GB/s | **57 GB/s** |
| L3 read | 27.7 GB/s | **108 GB/s** |
| L2 read | ~116 GB/s | ~513 GB/s |
| L1 read | ~205 GB/s (ILP-limited) | |

Roofline ridge points (f64, 4 cores): compute peak / DRAM BW = 5.4 flops/byte,
compute peak / L3 BW = 2.9 flops/byte. Every `bench/focus.mojo` shape except decode
has arithmetic intensity 10 to 170 flops/byte, so **the whole suite except
decode is compute-bound** with SOL = 310 GFLOPS (f64). Decode
(1x11008x2048) has AI = 0.25 flops/byte; its B matrix is 180 MB, which fits
the 260 MB L3, so its roofline is **27 GFLOPS at L3 bandwidth** (14 GFLOPS if
B ever streams from DRAM).

## Where the kernels stand vs SOL (f64, this boot)

`bench/focus.mojo` 10 epochs, mean of per-epoch peak GFLOPS, same boot as the
310 GFLOPS FMA measurement:

| Shape | dispatch | linalg | % of SOL (dispatch) |
|---|---|---|---|
| decode | 18 | 9 | 67% of L3 roofline (27) |
| **prefill** | 237 | 217 | **76%** |
| sq512 | 285 | 290 | 92% |
| sq1024 | 299 | 302 | 96% |
| sq2048 | 302 | 301 | **97%** |
| M512-g | 268 | 281 | 86% |
| up-m256 | 255 | 264 | 82% |
| up-m512 | 277 | 284 | 89% |
| dn-m512 | 282 | 283 | 91% |
| sq128 | 157 | 159 | 51% (few-µs op, overhead-bound) |
| sq256 | 270 | 264 | 87% |
| sq384 | 284 | 283 | 92% |
| box512 | 268 | 258 | 86% |
| oddN | 275 | 282 | 89% |
| sq300 | 258 | 236 | 83% |
| sq320 | 278 | 269 | 90% |

The SOL lens inverts the linalg-relative picture. The big squares, long
treated as the open problem because they show ~0.96-0.99 vs linalg, sit at
96-97% of the machine's measured FMA peak: **both kernels are at the wall
there, and there is almost nothing left to win.** The headline prefill, a
1.09 WIN vs linalg, is the largest real compute-bound gap in the suite at
76% of SOL (~70 GFLOPS on the table). Decode is at 72 GB/s effective
bandwidth vs the measured 108 GB/s L3 read ceiling.

## Per-dtype snapshot (quick single-epoch, absolute GFLOPS)

| Shape | f64 disp | f32 disp | f16 disp | f16 linalg | bf16 disp | bf16 linalg |
|---|---|---|---|---|---|---|
| prefill | 237 | 484 | 850 | 327 | **5** | 263 |
| sq1024 | 299 | 589 | 1021 | 355 | **5** | 286 |
| sq2048 | 302 | 617 | 1014 | 353 | **5** | 296 |
| decode | 18 | 36 | 93 | 43 | **5** | 33 |
| dtype SOL | 310 | 666 | ~1330 | | ~666 (AVX-512) / ~9800 (AMX) | |

Two headlines:

- **f16 is a large undocumented win**: the generic microkernel lowers to
  native `avx512_fp16` FMA and runs 2.4-2.9x faster than linalg (which stays
  around 350 GFLOPS) at ~77% of the 2x-f32 ceiling.
- **bf16 was broken at the time of this table**: the generic microkernel
  dropped to 4-5 GFLOPS, 0.02x linalg, because LLVM has no bf16 SIMD FMA to
  lower to and emulated element-wise. Fixed since (idea 2 below, DONE): bf16
  now computes in f32 and every shape is a WIN or tie vs linalg. The bf16
  columns above are the historical broken numbers. On AMX parts (this
  machine), bf16 shapes with M >= 8 (any N and K) now dispatch to
  the tdpbf16ps tile kernel (idea 3 below, DONE) and run 1.1-2.4 TFLOPS,
  past even the f16 column's AVX-512 ceiling.

## SOTA baselines (bench/sota.py, this boot, separate processes)

Prefill (96x11008x2048, f64), peak GFLOPS: MKL 233, NumPy multi 216,
NumPy 1-thread 209, SciPy dgemm 159. Dispatch's 237 interleaved mean-of-peaks
still leads, and MKL is now the strongest external baseline (bench/sota.py
gained MKL since the README tables were written).

Decode (1x11008x2048, f64), peak GFLOPS: MKL 24.7, NumPy 1-thread 23.4,
NumPy multi 9.4, SciPy 6.3. **MKL's 24.7 GFLOPS is 99 GB/s effective, near
the 108 GB/s measured L3 read ceiling. Dispatch measured 18 GFLOPS (72 GB/s)
in the same boot.** Cross-process comparisons are noisy (see the methodology
note in README.md), yet the gap to the measured roofline is consistent:
decode has ~1.5x headroom on this part, and OpenBLAS reaches ~23 GFLOPS with
a single thread.

---

# Five ideas for the next agents

Ordered by expected value. Judge every kernel change with `mojo
bench/focus.mojo` (2-sigma verdict), never a single ratio.

## 1. SOL-aware verdicts: report % of roofline, not just ratio-vs-linalg — DONE

Implemented. `matmul/sol.mojo` is a Mojo port of `sol/sol_fma.c` and `sol/sol_bw.c`
(plus an L3-size probe added to `matmul/cpu_cache.mojo`): it self-measures the
all-core FMA peak (in the dtype under test), L3 and DRAM read bandwidth, and
the detected L3 size in the same process as the kernel run. `bench/focus.mojo` now
measures those ceilings once up front, prints a SOL banner, and adds a **%SOL**
column (dispatch GFLOPS / roofline, where roofline = min(FMA peak, BW ×
arithmetic intensity) with the bandwidth chosen as L3 when the working set fits
the detected L3, else DRAM) plus a `compute`/`bw` bound tag on every shape.

The lens change is immediate: on a Machine-A-class box (2.80 GHz, 1 MB/core L2,
33 MB L3), `bench/focus.mojo` reports `sq2048` as a LOSE vs linalg (0.987) yet at
92% of SOL (at the wall), and `prefill` as a WIN vs linalg (1.117) at only 63%
of SOL (the real gap). Decode reads above 100% of its cold-DRAM roofline
because its 180 MB B cannot fit this 33 MB L3, so the harness's keep-B-hot reps
beat a true cold pass, which is exactly the honesty gap idea 5 calls out.

Because the numbers are re-measured every run, they transfer across machines
and Mojo nightlies, where the linalg denominator keeps moving. The original
motivation held: the linalg-relative lens repeatedly pointed agents at the
wrong work (the near-wall squares vs the real prefill gap). The tables above in
this file are from a specific Machine-B boot and will differ from any given
run; trust the `bench/focus.mojo` banner for the machine you are on.

## 2. Fix bf16: 4-5 GFLOPS today, 0.02x linalg, a 60x bug-class win — DONE

Implemented as prescribed: bf16 keeps bf16 storage for A, B and C and
computes in f32 (`gemm.compute_dtype`). The upconversion rides the pack for
the packed kernels (`_pack_a_panel`/`_pack_b_slab` widen as they copy, so
packed panels are f32 and the hot K-sweep is exactly the f32 microkernel),
the no-pack and GEMV paths widen on load (`load_a_col`/`load_b_row` take a
cast target), and C narrows once per register-tile store. The decode GEMV
accumulates into an f32 staging row (a bf16 accumulator would round to 8
mantissa bits every KU steps) while B streams in bf16 at half the f32 bytes.
Tile geometry (NELTS/NR/TILE_N) and the byte-based routing gates follow the
compute dtype, so bf16 rides the f32-measured dispatch map; the storage-byte
gates initially routed bf16 sq320 onto the no-pack path at 0.54 vs linalg,
and routing by compute bytes brought it back (DESIGN.md "bf16: keep bf16
storage, compute in f32"). Every cast folds away when storage equals
compute: test_dispatch (f64) still prints max_err 0.0.

Measured on a Machine-A-class box (2.80 GHz Skylake, 4 cores, no
avx512_bf16), bench/focus.mojo 10 epochs, 2-sigma verdicts, before -> after:

| Shape | before (disp / ratio) | after (disp / ratio) |
|---|---|---|
| decode | 2 / 0.29 | **42 / 3.87 WIN** |
| prefill | 1 / 0.006 | **216 / 1.22 WIN** |
| sq2048 | 1 / 0.005 | **242 / 1.10 WIN** |
| up-m512 | 1 / 0.005 | **405 / 1.85 WIN** |
| dn-m512 | 0 / 0.005 | **242 / 1.06 WIN** |
| sq300 | 0 / 0.013 | **161 / 1.43 WIN** |

All 16 shapes: 14 WIN, 2 tie (sq128, sq256), no losses. The wide-N band
lands at 360-405 GFLOPS, past the ~350 the f16 path gets from linalg and
approaching the f32 kernels on the same shapes. Correctness is gated by
`tests/test_dtypes.mojo`, which now covers every dispatch route in bf16
against a naive f64 reference: max_rel ~0.006, the single f32-to-bf16
rounding of C. `bench/focus.mojo` measures its SOL banner in the compute dtype,
so the bf16 %SOL column is a real f32-peak roofline instead of the
emulated-FMA rate. `avx512_bf16`'s `vdpbf16ps` remains an optional second
step on machines that have it (this one does not).

## 3. AMX tile microkernel for bf16: raise the ceiling ~15x — DONE

Implemented as prescribed (`matmul/amx.mojo`, dispatched from `matmul_dispatch`;
design details in DESIGN.md "AMX bf16"). The xstate request is the one
`arch_prctl(ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA)` syscall via
`external_call`, memoized with the cpuid AMX-TILE/AMX-BF16 check; the tile
ops (`ldtilecfg`, `tileloadd`, `tdpbf16ps`, `tilestored`, `tilerelease`) are
LLVM's immediate-tile-register AMX intrinsics via `llvm_intrinsic`,
comptime-gated on `CompilationTarget.has_intel_amx()` so non-AMX targets
compile the old cascade unchanged (Mojo cannot express the `x86_amx` IR
type the register-allocated `*.internal` intrinsic family needs, so the
fixed-register family is the fit). The kernel
is N-parallel over 32-column j-tiles: B is VNNI pair-interleaved per j-tile
(`SIMD.interleave`), A is read unpacked by `tileloadd`'s strided row gather,
and each 32x32 C block is a 2x2 grid of f32 accumulator tiles that stays in
tile registers across the whole K sweep (C stored once, then narrowed to
bf16). Gated to bf16 with m % 32 == n % 16 == k % 32 == 0 above the tiny
cutoff on a machine that grants AMX; everything else falls through to the
existing cascade unchanged (test_dispatch f64 max_err 0.0, and the f64
suite re-ran clean).

Measured on this Machine-B-class box (2.10 GHz Granite Rapids, 4 cores),
bench/focus.mojo --dtype bf16, 10 epochs, 2-sigma verdicts, mean dispatch GFLOPS:

| Shape | before (f32-compute path) | after (AMX) | vs linalg |
|---|---|---|---|
| sq2048 | ~296 | **2438** | 6.67 WIN |
| sq384 | ~250 | **2262** | 6.67 WIN |
| sq1024 | ~286 | **2247** | 6.20 WIN |
| dn-m512 | ~300 | **1923** | 5.46 WIN |
| M512-g | ~330 | **1912** | 5.36 WIN |
| up-m512 | ~405 | **1829** | 5.19 WIN |
| prefill | ~500 | **1051** | 3.21 WIN |

All 16 shapes WIN (decode and sq300 stay on the AVX-512 routes: M=1 and
m/k % 32 != 0). The squares land at ~25% of the ~9.8 TFLOPS AMX paper peak —
inside the "even 25-30%" band above — and ~3.7x past the 666 GFLOPS AVX-512
f32 ceiling. Two follow-ups have since landed (DESIGN.md "Second pass"): the
gate now takes any N (a partial trailing panel packs zero-padded and masks
its C store), which moves oddN (n=11007, previously a fall-through at ~550
GFLOPS) onto the tiles, and `matmul/sol.mojo` measures a `tdpbf16ps` peak so the
bf16 %SOL column judges AMX-routed shapes against the real tile ceiling
instead of reading 250-370% of the AVX-512 peak.

A third pass (DESIGN.md "Third pass: j-tile groups with a row-outer B
pack") re-validated both on a Granite Rapids box and then restructured the
loop: each worker packs B in groups of j-tiles sized to 3/8 of the L2,
row-outer (one visit per B row pair for the whole group, which is what the
wide-N pack was missing), and sweeps M blocks outer with the group's j-tiles
inner so the A block is reused from L2. bench/focus.mojo --dtype bf16, 10
epochs, same boot, mean dispatch GFLOPS before -> after (bit-identical
output):

| Shape | before | after | gain | vs linalg |
|---|---|---|---|---|
| prefill | 1077 | **1689** | 1.57x | 5.15 WIN |
| up-m256 | 1601 | **2229** | 1.39x | 6.52 WIN |
| up-m512 | 1712 | **2867** | 1.67x | 8.17 WIN |
| oddN | 1614 | **2787** | 1.73x | 8.06 WIN |
| sq2048 | 2347 | **3342** | 1.42x | 9.10 WIN |
| sq1024 | 2299 | **2764** | 1.20x | 7.53 WIN |
| M512-g | 1753 | **2478** | 1.41x | 6.96 WIN |
| dn-m512 | 1712 | 1914 | 1.12x | 5.43 WIN |
| sq384 | 1993 | 2023 | 1.02x | 5.95 WIN |
| sq512 | 2208 | 2293 | 1.04x | 6.59 WIN |
| box512 | 1464 | 1655 | 1.13x | 5.02 WIN |
| sq320 | 1450 | 1614 | 1.11x | 5.71 WIN |

The wide-N band, the open item above, moved the most: prefill 1.08 -> 1.69
TFLOPS and up-m512 to 2.87. The squares now reach 33% of the measured
10.1 TFLOPS tile peak (sq2048 3.34 TFLOPS). dn-m512 (K=11008, one 704 KB
j-tile per group, so no grouping) gains only from the fixed pack prefetch.
Nothing lost outside noise; the tiny shapes (sq128, sq300, decode) do not
route to the tiles and are unchanged.

A fourth pass (DESIGN.md "Fourth pass: any M and K, tall-K blocks, a
reusable workspace") took the gate to every shape with M >= 8 (partial A
blocks and K steps load from zero-padded copies), split a tall K into
2048-deep blocks, moved the pack buffers to a reusable workspace, covered the
whole group span with the pack prefetch, and runs tiny products on the
calling thread. Measured on a 2.30 GHz AMX box (4 cores, 2 MB/core L2) with
the committed kernel and the new one interleaved in one process, 8 epochs,
mean of per-epoch peak GFLOPS and the new/old ratio:

| Shape | before | after | new/old |
|---|---|---|---|
| 1000 x 1000 x 1000 | 264 | **2256** | 8.56 +/- 0.40 |
| 100 x 2048 x 2048 | 367 | **1334** | 3.64 +/- 0.24 |
| sq300 | 238 | **784** | 3.31 +/- 0.28 |
| 77 x 777 x 7777 | 276 | **884** | 3.22 +/- 0.27 |
| sq128 | 304 | **698** | 2.35 +/- 0.38 |
| 16 x 11008 x 2048 | 184 | **426** | 2.33 +/- 0.13 |
| dn-m512 (K=11008) | 1664 | **2308** | 1.39 +/- 0.07 |
| prefill | 1206 | 1426 | 1.19 +/- 0.08 |
| sq256 | 1072 | 1239 | 1.19 +/- 0.23 |
| sq384 | 1735 | 2025 | 1.17 +/- 0.04 |
| oddN | 2179 | 2453 | 1.13 +/- 0.03 |
| sq320 | 1436 | 1607 | 1.12 +/- 0.01 |
| M512-g (K=4096) | 1890 | 2041 | 1.08 +/- 0.03 |
| sq512 | 1910 | 2052 | 1.08 +/- 0.10 |
| sq1024, sq2048, up-m256, up-m512 | | | 1.03-1.05, inside noise |

The shapes that were falling through to the AVX-512 routes move the most,
and the tall K is the largest gain among the shapes that were already on
the tiles. The f64 and f32 kernels are not touched by this pass.

The same pass closed the open item recorded here before, "a packed A or
K-blocking that keeps one operand in L1", as a measured dead end on this
box: both lose (0.77x and 0.68x of the current sweep, compute only). A
phase split of sq2048 shows where the time goes instead: K sweep 3.0 ms,
C narrow and store 0.8 ms, B pack 0.6 ms. The sweep alone runs at 5.7
TFLOPS against 6.8 TFLOPS for a pure L2-resident tile stream on four
cores, so the remaining gap to the register-only tile peak is the L2 feed
itself, and what is left to win is the C store (a non-temporal full-line
store would drop the read-for-ownership) and the pack.

## 4. Take prefill from 76% to ~90% of SOL: C traffic and pack overlap — DEAD END (measured)

Both halves of this idea were implemented and measured on a Machine-B-class
box, and neither pays; the full experiment tables are in DESIGN.md "Dead
end: the prefill-band C-traffic and pack-overlap ideas". Summary: the
C-stored-once deeper k-panel (pack-B-only KC=2048, the m > 192 treatment)
runs 0.83 vs the current rung at M=96 — at small M the deep panel breaks the
L2 residency of the packed-A panel + B slab + C tile, which the KC=256
geometry is the only one to preserve (every KC/TILE_N/pack-choice neighbor
was swept; all lose). A phase-split measurement (pack-only / compute-only
variants of the same kernel) shows the real structure: the B pack is 16% of
runtime at M=96 and runs at its own per-core copy-throughput floor, compute
alone reaches 92% of the FMA peak, and the two are strictly serialized.
Prefetch-based overlap (full-row pack prefetch at any distance; bursts of
next-slab prefetches between microkernel sweeps at t0/t1/t2 locality) is a
wash to a 2-5% LOSS. The rung's ~76% of SOL equals ~96% of the serialized
pack+compute model, so ~90% of SOL is unreachable with this kernel
architecture; the levers left are a second memory agent per core (SMT /
dedicated pack thread) or fewer B bytes per flop (narrower dtypes — which is
what idea 3's AMX path now delivers for bf16).

## 5. Decode: close the gap to the L3 roofline, and make the benchmark honest

UPDATE (2026-07-08, Machine-B-class boot): the performance half no longer
reproduces. Decode re-measured 25 GFLOPS = ~101 GB/s effective, ~94% of the
same-process 108 GB/s L3 read ceiling and above the MKL 24.7 cited below —
the 18 GFLOPS / 72 GB/s standing was boot-specific. The idea's tuning
suggestions all measured worse or flat (2 workers 0.50x, 3 workers 0.76x,
KU=16 0.97x, doubled prefetch distance 0.98x; DESIGN.md "SOL.md idea 5
note"). What remains open from this idea is the benchmark-honesty half (the
cold-B variant below) and fewer-byte weight formats (bf16 decode now rides
idea 2's path at ~2.1x linalg; int8 weights would halve bytes again).

Original analysis: decode sits at 72 GB/s effective vs a measured 108 GB/s
L3 read ceiling, and
MKL demonstrates 99 GB/s (24.7 GFLOPS) on the same machine, so ~1.4x is on
the table. Profile where the bytes go: per-worker chunk size vs L1
(the current L1-resident column chunks), prefetch distance, and whether
4-way j-parallelism self-interferes in L3 (NumPy reaches 23 GFLOPS with ONE
thread; try 2-3 workers). Second, the benchmark keeps B hot in L3 across
reps, which a real single-pass decode never sees; add a cold-B variant
(rotate through several 180 MB B buffers so each rep starts uncached) so
wins are real. Past the roofline, the only lever is fewer bytes: f16 decode
already measures 93 GFLOPS, and the bf16 path (idea 2, now DONE: bf16 decode
measured 42 GFLOPS / 3.9x linalg on a Machine-A box) halves bytes again. An
int8-weight GEMV with f32 accumulate would quadruple effective decode
throughput vs f64 at the same bandwidth.

## Honorable mentions

- Add MKL to the interleaved harness as a second baseline (it is now the
  strongest external SOTA on this machine, and bench/sota.py's cross-process
  numbers are not comparable to bench/focus.mojo ratios).
- A one-shot per-machine autotune cache for the tunables the docs call
  hardware-specific (KC, TILE_N, MR, the L2/3 cut): measure once, store, load
  at dispatch. Machines A and B already want opposite KC picks.
- sq128-class few-µs shapes idle at ~51% of SOL on launch/sync overhead; a
  persistent worker pool (avoid per-call `parallelize` setup) is the known
  fix if anyone cares about that band.

## 16-register x86 (AVX2) note

Note: the table below was measured on a separate **2-core Intel Xeon
Haswell-EP @ 2.30 GHz VM** (AVX2 + FMA + F16C, 256 KiB/core L2, 45 MiB L3,
without AVX-512F or `avx512fp16`) and is separate from the 4-core AVX-512
tables earlier in this file.

Two updates fix SOL accuracy and `float16` headroom on 16-register x86 CPUs:

1. `matmul/sol.mojo` uses `_CHAINS = 10` on 16-register x86 targets (`is_x86()
   and not has_avx512f()`). The earlier 16-chain loop spilled YMM registers to
   the stack and under-reported the true AVX2 ceiling by roughly 40%
   (46 GFLOPS `f64` and 92 GFLOPS `f32` vs true measured dual-FMA peaks of
   73-81 GFLOPS and 145-165 GFLOPS).
2. `matmul/microkernel.mojo` widens `float16` to `float32` in `compute_dtype`
   on x86 targets without `avx512fp16`. That raises the effective `f16`
   ceiling from scalar emulation (~0.23 GFLOPS) to the `f32` FMA peak while
   keeping native `avx512fp16` on parts that support it.

10-epoch `bench/focus.mojo` standings on the 2-core 2.30 GHz AVX2 VM
(measured same-process FMA peaks: `f64` 81 GFLOPS, `f32` 164 GFLOPS, `bf16`
165 GFLOPS, `f16` 164 GFLOPS; all 16 shapes per dtype: **55 WIN, 9 tie,
0 LOSE**):

| Shape | f64 GFLOPS (%SOL) | f32 GFLOPS (%SOL) | bf16 GFLOPS (%SOL) | f16 GFLOPS (%SOL) |
|---|---|---|---|---|
| decode | 5 (116% bw) | 12 (117% bw) | 26 (87% bw) | 26 (77% bw) |
| prefill | 57 (70%) | 118 (71%) | 109 (65%) | 126 (77%) |
| sq512 | 68 (83%) | 144 (87%) | 115 (69%) | 133 (81%) |
| sq1024 | 69 (85%) | 142 (86%) | 128 (77%) | 136 (82%) |
| sq2048 | 66 (81%) | 142 (86%) | 129 (78%) | 132 (80%) |
| up-m512 | 66 (80%) | 139 (84%) | 136 (82%) | 139 (84%) |
| sq128 | 56 (68%) | 102 (62%) | 48 (29%) | 69 (42%) |
| box512 | 69 (84%) | 139 (84%) | 99 (59%) | 117 (71%) |

