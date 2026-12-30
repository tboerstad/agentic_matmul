# matmul

An experiment in writing optimized matmul kernels in Mojo using only [Claude Code](https://claude.com/claude-code) on mobile (iOS). The goal is fast matmul: maximizing GFLOPS across shapes and element types, staying competitive with the Mojo stdlib `linalg.matmul` and OpenBLAS. The original target, and still the headline benchmark, is the two float64 matrix shapes from the Qwen 2.5 VL 3B MLP projections:

- **Decode:** 1 × 11008 × 2048 (memory-bandwidth bound)
- **Prefill:** 96 × 11008 × 2048 (compute-bound)

Beyond those, the dispatch kernel and the `bench/focus.mojo` harness now run a
wider shape set and other element types (`--dtype f32/f16/bf16`). The
cache-blocking constants are byte-based, so every dtype gets the cache
footprint the kernels were tuned at in f64. Before that, float32 trailed
`linalg` by 3-7% across the whole compute-bound wide-N band: the KC cap gave
f32 half the panel depth in bytes, and the wide TILE_N left N=11008 at 21.5
j-tiles per core (a ~2-3% straggler tax f64 never saw because its narrower NR
split the same N evenly). The heavy wide-N band now uses the finer
TILE_N=4*NELTS (as the tall-K band already did) with a 16 KB-per-column KC
cap, which lifts the f32 band to parity (interleaved A/B: up-m512 0.970 to
0.999, M512-g 0.964 to 1.001, oddN 0.961 to 1.004, up-m256 0.945 to 0.984)
with f64 tie-or-better on the same shapes (see docs/DESIGN.md "Wide-N heavy
band"). The float32 small-box band is routed granularity-aware: the
byte-based small-box gates admit twice the N×K area in f32 while the no-pack /
1D-column hazards scale with the doubled NR=64, which had sunk sq300-f32 to
0.25× linalg and sq320-f32 to 0.73×; routing those through `_square_ish`'s
balanced 2D grid lifts them 3.8× and 1.5× to ~parity (see docs/DESIGN.md
"Small-box f32 routing"). bfloat16 keeps bf16 storage and computes in f32
(AVX-512 has no bf16 SIMD FMA, so a bf16 accumulator emulates element-wise
at 1-5 GFLOPS): the pack stages widen A/B panels to f32 as they copy, the
no-pack and GEMV paths widen on load, and C narrows once per tile store.
That took every bf16 shape from 0.005-0.07× linalg to a WIN or tie over 10
epochs (prefill 1 → 216 GFLOPS at 1.22× linalg, decode 2 → 42 at 3.9×; see
docs/DESIGN.md "bf16: keep bf16 storage, compute in f32" and docs/SOL.md idea 2). On
CPUs with Intel AMX (`amx_tile` + `amx_bf16`, e.g. Granite Rapids), bf16
additionally dispatches to a `tdpbf16ps` tile kernel (`matmul/amx.mojo`, LLVM AMX
intrinsics via `llvm_intrinsic`; docs/SOL.md idea 3) for every shape with M >= 8 (partial tiles are zero-padded):
2x2 f32 accumulator tiles stay in tile registers across the whole K sweep,
A is read unpacked by `tileloadd`'s strided gather, and B is VNNI
pair-interleaved per group of j-tiles (a row-outer pack sized to 3/8 of the
L2, with the A block reused across the group). That raises the bf16 ceiling
roughly 9-10x past both linalg and the machine's AVX-512 f32 peak (sq2048
~3.6 TFLOPS, the heavy wide-N band 2.6-3.2 TFLOPS, prefill ~1.7 TFLOPS on
the 2.10 GHz 4-core Granite Rapids box; the j-tile grouping alone was
1.4-1.7x over the first tile kernel, see docs/DESIGN.md "AMX bf16", third
pass).

On parts with AMX-FP16 (Granite Rapids) f16 runs the same tile kernel with
`tdpfp16ps`, for M >= 64, K >= 128, N >= 128 and M*N*K >= 2^23: 2.0-2.5x the
AVX-512 FP16 path on the large shapes (sq2048 ~3.3 TFLOPS, level with
PyTorch/oneDNN) and 1.3-2.3x on the small squares (sq256 to sq512, box512).
Smaller, thinner or shallower f16 shapes keep the AVX-512 FP16 routes, which
beat the tile kernel there (docs/DESIGN.md "AMX fp16"). The tile kernel
launches its workers through `fork_join`, and runs a product under 2^25 on
two cores.

`matmul_dispatch[dtype, precision]` takes a `Precision` mode
(`matmul/precision.mojo`). `Precision.ACCURATE`, the default, matches torch's
defaults: f64 and f32 compute in their own dtype, and f16 and bf16 accumulate
in f32 on every route (the packed kernel keeps a narrow C's partial sums in an
f32 staging copy across K-panels). f16 max_rel against an f64 reference is
about 5e-4 at any K, the same as torch. `Precision.FAST` is opt-in: on an AMX
part f32 past 8 columns runs through the bf16 tile kernel (A rounded to bf16 per
block inside each worker, B as it packs, f32 accumulation), like
`torch.set_float32_matmul_precision("medium")`, with the same error as torch
there (max_rel 1e-3 to 6e-3); and f16 keeps native f16 accumulation on
avx512fp16 targets (max_rel ~1% at K=3072, ~8% at K=8192). On the 4-core
Granite Rapids VM FAST f32 ran 2.65x ACCURATE f32 and 1.34x torch "medium"
(geomean over the 16 competitor shapes). On a part without AMX-FP16
(measured with a `--target-cpu sapphirerapids` build) ACCURATE f16 runs at the
f32 FMA rate, 0.46x the old f16-accumulating path, and FAST keeps that path.

For a bf16 weight that many calls reuse, `pack_b(w)` packs it once into the
AMX tile layout and `matmul_prepacked(c, a, pb)` runs C = A * W without the
per-call pack of B (`matmul/prepack.mojo`), as oneDNN and MKL do for weights
packed in advance. On the 4-core Emerald Rapids VM that ran 1.06-2.3x the
plain call (prefill 96x11008x2048 1.59x, 512x4096x4096 1.21x, 32x4096x4096
2.2x), except where the plain call splits a deep K over the cores
(334x384x6690, 1589x1174x5840: 0.89-0.90x). Without AMX it keeps a plain copy
of B and calls `matmul_dispatch`.

An f16 weight works the same way. On AMX-BF16 parts without AMX-FP16 (Sapphire and
Emerald Rapids) `pack_b` keeps the exact hi/lo bf16 split of B next to a plain copy (6
bytes per element), and `matmul_prepacked` runs the f16 kernel (`matmul/hilo.mojo`)
without its split of B: on the 4-core Emerald Rapids VM about 1.3x `matmul_dispatch` on
mid and large shapes, and up to 2.9x with 5 to 32 rows. Shapes that kernel does not suit run
`matmul_dispatch` on the copy. On AMX-FP16 builds an f16 `pack_b` only keeps a plain copy
for now.

On 16-register x86 CPUs (AVX2/FMA without AVX-512F), `matmul_dispatch` switches
via `_IS_16_REG` to 12-accumulator zero-spill tiles (`4 x 3*NELTS` and
`6 x 2*NELTS`, `KU=4`) and direct L2/3 box gating (`matmul/dispatch.mojo`).
The 32-register AVX-512, AMX, and NEON targets keep their dispatch tile picks.
Three supporting changes reach beyond 16-register x86. On every x86 target
lacking `avx512fp16` (AVX2, and the AVX-512 parts before Sapphire Rapids),
`compute_dtype` widens `float16` to `float32` (native `avx512fp16` arithmetic
stays where supported), paired with 8-wide vectorized `float16 -> float32`
A-panel packing (see `tests/test_dtypes.mojo` for 21 `float16` route tests).
On every target, the packed kernels take their pack buffers from a reusable
`Scratch` workspace (`matmul/workspace.mojo`; the kept buffer serves requests
up to 64 MiB and a larger pack allocates per call), and `matmul/gemv.mojo`
steps by one 64-byte cache line (`VEC_W = max(64 / elem_bytes, NELTS)`) and
sub-blocks large decode chunks to 16 KiB L1d slices. On the 4-core AVX-512
Xeon the new kernels return bit-identical output and tie the previous ones
at 2 sigma on all 16 shapes measured (docs/DESIGN.md "Reach beyond
16-register x86"). NEON is unbuilt and unmeasured. `matmul/sol.mojo` uses 10
FMA chains on 16-register x86 so `%SOL` denominators reflect the true dual-FMA
hardware ceiling. Across 10-epoch 2-sigma `bench/focus.mojo` runs on a 2-core
2.30 GHz Haswell-EP AVX2 VM, dispatch achieves 55 WIN, 9 tie, and 0 losses
across `f64`, `f32`, `bf16`, and `f16` (see `docs/DESIGN.md` and
`docs/SOL.md`).

See docs/SOL.md for the speed-of-light analysis (measured FMA peak and memory
bandwidth ceilings, per-shape rooflines, % of SOL standings, and five
prioritized ideas for the next agents).

## Results

Peak GFLOPS by hardware (higher is better):

### Prefill (96 × 11008 × 2048)

| Kernel | Xeon Skylake 2.80 GHz (4c) | Xeon Emerald Rapids 2.10 GHz (4c) |
|---|---|---|
| SciPy dgemm | 144.6 | 200.8 |
| NumPy | 216.9 | 235.6 |
| **Mojo (agentic matmul)** | 208.4 | **256.6** |
| Mojo linalg (stdlib) | 182.4 | **247.5** |

### Decode (1 × 11008 × 2048)

| Kernel | Xeon Skylake 2.80 GHz (4c) | Xeon Emerald Rapids 2.10 GHz (4c) |
|---|---|---|
| SciPy dgemm | **5.5** | 8.4 |
| NumPy | 13.4 | 25.0 |
| **Mojo (agentic matmul)** | 13.9 | **28.5** |
| Mojo linalg (stdlib) | 5.9 | 11.4 |

## Layout

```
matmul/           the library (a Mojo package)
  dispatch.mojo     matmul_dispatch: shape gates, cache heuristics, tile picks
  microkernel.mojo  RegisterTile, operand loaders, the three micro-kernels
  packed.mojo       packed_gemm (the workhorse) and the pack-B-only 2D grid
  gemv.mojo         decode_gemv (M = 1)
  packtile.mojo     medium f32/f64 products, B copied under the first row block of each tile
  rowstream.mojo    few rows over a B past the L1 or L2, read in row order (f32, f64)
  widestream.mojo   the same for f16 and bf16, a few rows
  colblock.mojo     shallow K over a big C, written in row order (f32, f64)
  smalltile.mojo    small f32/f64 products on even row blocks and column tiles
  dotrows.mojo      f32 with 1-13 columns and f64 with 1-8, dot products in whole vectors
  widedots.mojo     f16/bf16 with 2 to 20 columns, dot products in whole vectors; splits the rows or K over the cores
  fewsums.mojo      f32/f64 with 1-4 rows and few columns, several sums per element
  onerow.mojo       f32/f64 with one row, 12 rows of B per pass over C
  shortk.mojo       f32/f64 with K up to 14, B held in registers
  walktile.mojo     register tiles that walk pointers through A and B
  nopack.mojo       serial_gemm (tiny) and nopack_gemm (M-parallel, no packing)
  amx.mojo          Intel AMX bf16/f16 tile kernel (tdpbf16ps, tdpfp16ps)
  bf16few.mojo      bf16 on AMX tiles for up to 48 rows, and for more over a small B: 32 to 64 columns of B at a time through the L1
  hilofew.mojo      f16 on bf16 AMX tiles for up to 48 rows: B split into hi and lo parts in the L1
  hiloring.mojo     f16 on bf16 AMX tiles for up to 32 columns: A split one K step ahead of the products
  hiloslices.mojo   f16 on bf16 AMX tiles with K split over the cores: 49 to 512 rows, up to 608 columns, a deep K
  bf16pick.mojo     small and mid bf16 products on AMX tiles or AVX-512: picks the kernel by estimated time
  f16pick.mojo      small and mid f16 products on bf16 AMX tiles or AVX-512: picks the kernel by estimated time
  trial.mojo        shapes whose fastest route changes with the machine: a loop times the routes and keeps the best
  f16rows.mojo      f16 with 2 to 11 rows on AVX-512, B read in place: splits K or the columns over the cores
  bf16rows.mojo     bf16 on AMX tiles for N <= 400, K <= 248: rows split, each worker with its own copy of B
  prepack.mojo      pack_b / matmul_prepacked: a bf16 or f16 B packed once for AMX
  matrix.mojo       Matrix, the row-major 2D buffer the kernels operate on
  tile.mojo         Tile, a zero-cost window into a row-major buffer
  cpu_cache.mojo    memoized cpuid L2/L3 detection
  workspace.mojo    Scratch, reusable 64-byte aligned pack workspace
  sol.mojo          speed-of-light self-measurement (Mojo port of sol/)
bench/            benchmarks (focus.mojo, sweep.mojo, linalg_baseline.mojo, sota.py) and the
                  speed check against an older version (regress.py)
tests/            correctness suites (test_basic, test_dispatch, test_dtypes, test_nan_inf, test_prepack, test_solver)
examples/         demo.mojo, the post-setup smoke test
docs/             DESIGN.md, SOL.md, COMPARISON.md, SOLVER_MODEL.md, SOL_FRAMEWORK.md
sol/              C speed-of-light tools (FMA peak + memory bandwidth)
solver/           solver-ready GEMM hardware model, SOL bounds, Z3 proofs, optimizer, C probe
```

## Kernels

The library keeps only the state-of-the-art kernels — the earlier evolution
steps (naive, tiled, simd, parallel, register-blocked, packed, comptime, goto,
and the v2 prefill kernel) have been removed. `matmul_dispatch` routes each
shape to the fastest of these four:

Every kernel is built on two shared, zero-cost abstractions:

- **`RegisterTile`** (`matmul/microkernel.mojo`) — an MR×(NR_VECS·NELTS) block of C held in
  SIMD registers and swept over K with `rank1_update`. The compiler flattens its
  `Array` accumulator into registers, so the FMA/load/store it emits is
  byte-for-byte identical to a hand-numbered register nest.
- **`Tile`** (`matmul/tile.mojo`) — a rows×cols window into a row-major buffer (rows
  `stride` apart), generic over origin so one type names both read-only operands
  and the writable C target. Its accessors (`sub`, `row`, `addr`) are all
  `@always_inline` over the same offset arithmetic the kernels would write by
  hand, so it is a zero-cost rename of `ptr + i*stride + j` — the kernels speak in
  tiles instead of raw pointer math. Each kernel gets its operands from
  `Matrix.noalias_view()` once at the top and threads those views (not raw
  pointers) through its workers; `Matrix.view()` is the plain (non-noalias)
  variant for callers off the hot path.

The four kernels:

- **`packed_gemm`** — the workhorse packed GEMM: per-worker A/B-panel
  packing, the `RegisterTile` micro-kernel with hoisted B-loads + noalias,
  a register-tiled masked tail (`masked_microkernel`) for the M- and
  N-remainders, and an optional shared single pack of A.
- **`decode_gemv`** — j-parallel GEMV with L1-resident column chunks and
  software prefetch, for decode shapes (M = 1). Streams B exactly once.
- **`nopack_gemm`** — M-parallel, no-packing register-tiled kernel for the
  two regimes the N-parallel prefill kernel handles badly: thin-N (small N,
  large M·K) and small M-dominant boxes whose B stays L2-resident.
- **`serial_gemm`** — serial register-tiled kernel for tiny shapes, where
  any thread launch / packing overhead dwarfs the compute.

## Dispatch logic

`matmul_dispatch` routes each shape to the kernel and tile that measured best for
it (see the comment in `matmul_dispatch` for the authoritative table):

- `M·N·K < 2^19` (tiny): serial register-tiled `serial_gemm` — no thread
  launch, allocation, or packing. Avoids the fixed parallel-kernel overhead that
  made tiny GEMMs 7–30× slower than `linalg` (sq8 0.03× → 2.37× after).
- `M == 1`: decode GEMV (streams B once).
- `2 ≤ M ≤ 5`: the packed micro-kernel with `MR = M` — packs B once and reuses it
  across all rows (vs the GEMV re-streaming all of B per row, ~2× slower at M=4).
- **Small box, M-dominant, B fits L2** (`M ≥ 64`, `M ≥ N`, B = `K·N·8` fits L2):
  M-parallel, no-packing `nopack_gemm` — each core owns a band of C's rows and
  sweeps the full N, reading A/B straight from source (B stays L2-resident, so
  packing buys nothing). The packed prefill kernel's packing + thread-launch
  overhead dwarfs the tiny compute on these cache-resident shapes; this branch
  pays none of it. Fixes the worst shapes in the general sweep — sq128 0.65→1.0,
  sq96 0.71→1.16, 512×128×512 0.56→0.84. The tile is **MR=6** (24 accumulators,
  deepest ILP) at every M. Each core takes ceildiv(M, cores) rows and finishes
  them with one shorter block on a register tile of the leftover height (sq256:
  ten 6-row blocks and one 4-row block per core). The tail used to run one row at
  a time (a 1×NR tile), so the route picked MR=4 whenever 6 did not divide M;
  the leftover-height tile made that fallback unnecessary (f32 sq256 +8% total
  work). See docs/DESIGN.md. The B-fits-L2 test is
  **L2-adaptive**:
  a compile-time 512 KB tier (kept cpuid-free for the few-µs tiny boxes) plus a
  `B ≤ L2/3` tier (`_box_l2_budget`, only reached once B > 512 KB, where the op
  is large enough that the one-time memoized cpuid is free). The no-pack route
  re-reads all of B per MR-row block, so B must stay L2-resident *alongside* the
  packed-A micro-panel + C + prefetch headroom across the whole M-sweep — which
  holds only to ~1/3 of L2. On the 2 MB-L2 Xeon that admits up to sq288
  (B≈648 KB) and **excludes** sq320+ (B≥800 KB): re-measured interleaved A/B vs
  the packed square-ish path, no-pack wins only to sq288 (~0.92–1.00) and loses
  badly above it (sq320 ~0.67, sq352 ~0.56, sq384 ~0.42, 640×256×512 ~0.47),
  where the packed path runs 0.78–0.95. (An earlier, more generous `(2·L2)/3`
  ≈ 1.35 MB cut sent sq320–sq416 + tall boxes to no-pack — they were then the
  worst losses in the whole sweep; the old no-pack "wins" there were measured on
  an older Mojo nightly whose `linalg.matmul` was slower and have since flipped.)
  On a 1 MB-L2 part L2/3 = 341 KB sits below the 512 KB tier-1, so it keeps
  no-pack only for B ≤ 512 KB. The `M ≥ N` gate keeps it unreachable for every
  wide/headline shape (Qwen up/down proj are `N ≫ M`).
- `M ≥ 6`: parallel `packed_gemm` (N-parallel: each worker owns a band of
  j-tiles, reading the dominant B matrix from DRAM once into private L2). Tile and
  KC are selected per regime — narrow NR=16 for `N ≤ 192` (so a small N still
  splits into ≥ num_workers j-tiles), 8×24 only for very-wide-N small-M (Qwen
  up-proj small batch), 6×32 elsewhere; KC scaled up where the L2 allows it.
  For `M ≥ 192` the heavy bands pack only B and read A from source (the
  wide-N band keeps `SHARED_A` for the widened dtypes); see docs/DESIGN.md.

Tunable parameters (tile MR×NR, KC, KU) are hardware-specific — see notes below.

## Current standing vs `linalg.matmul`

Validated on the Qwen MLP sweep (M = 1..512, both projection orientations) on
the 2.10 GHz Xeon (4 cores, AVX-512, float64), measured interleaved so both
kernels see the same turbo/thermal state:

- **21/22 Qwen shapes WIN.** Decode (M=1) wins ~2.4–2.6×; small/mid-M wins
  1.05–3.4×; the lone exception is down-proj M=512 at ~0.99 (parity).
- Beats NumPy (OpenBLAS) and SciPy dgemm on all 22 shapes.
- General-shape `--full` sweep: a clear majority WIN after the small-N /
  wide-N-small-M / square-large-M / small-box fixes (the exact tally swings
  ±several with VM turbo/thermal, so judge per-shape via interleaved A/B, not the
  single-run count). Two recent levers: (1) the square-ish branch is now a
  **pack-B-only / TileK=K** GEMM matching stdlib linalg (found by reading linalg's
  open source + emit-asm: on a square A is as large as B, so linalg packs only B,
  reads A unpacked, and sweeps the whole K so C is stored once). We do the same
  (PACK_A=False, KC >= min(K,2048), TileN = 4·NELTS): interleaved A/B vs the old
  pack-both square path is sq512 +19%, sq768 +14%, sq1024 +12%, sq1536 +12%, sq2048
  +6.5% (all 2σ WIN), bit-identical to naive. The branch used to step TileN by K
  (128/64/32), tuned for the big squares, which quietly handed the small ones an
  **unbalanced** tiling: sq384 (K=384) got TileN=64 → 6 j-tiles across 4 cores
  ([2,2,1,1]), the worst loss in the whole suite (and sq300, sq320 the same way).
  Collapsing the branch to the **finest TileN=4·NELTS** (12 j-tiles for sq384,
  3/core, balanced) removes it. In the full bench/focus.mojo harness (10 epochs, 2σ
  verdict) sq384 goes **0.828 LOSE → 1.007 tie**, sq1024 0.974 LOSE → 0.983 tie,
  sq512 0.962 → 0.987, sq2048/sq256 unchanged — nothing in the band regresses,
  bit-identical (see docs/DESIGN.md "Small-N square"). The squares whose column count is
  not a multiple of the core count (sq300, sq320 → 10 columns / 4 cores, a [3,3,3,1]
  makespan) kept a residual loss that no TileN choice fixes; `pack_b_only_2d` now
  splits each column into MR-row blocks so the **columns × row-blocks** grid balances
  (sq320 540 tiles / 4 cores, 135 each), gated to where the grid makespan beats the
  column makespan by ≥1/8. In bench/focus.mojo (10 epochs, 2σ) sq320 goes **0.883 LOSE →
  1.021 tie** (221 → 261 GFLOPS) and sq300 1.021 tie → **1.080 WIN**, bit-identical
  (see docs/DESIGN.md "Small-N square residual"). The same pack-B-only path also
  takes the **big boxes** (B ~ 512 KB,
  the top of the small-box window) off the no-pack route — sq256, 512×128×512 and
  256×128×512 lift ~+10–14% (bonly/no-pack) and move from LOSE to parity, while
  the genuinely small boxes (sq96/128/192) keep no-pack (B > 384 KB cut); (2) the
  small-box M-parallel route
  flipped the two worst shapes in the whole sweep — square sq96/sq128, which
  interleaved-A/B (peak/40) lifts 0.65–0.71 → 1.0–1.16 — plus the tall
  cache-resident boxes (512×128×512 0.56→0.84, 256×128×512 0.63→0.90); a later
  MR-divides-M tile pick on that route (MR=6 only when M%6==0, else MR=4) lifted
  the no-tail-divisible boxes another step — sq256, the single worst shape in the
  robust peak sweep at ~0.84, to ~0.95, and 256×128×512 to ~1.08 (see the
  small-box bullet above and docs/DESIGN.md). Residual losses are the mid/large packed
  squares (sq512 ~0.96, sq768/1024 ~0.93–0.97 at robust peak) and low-arithmetic-
  intensity corners (K=128, odd N/K) where `linalg`'s masked AVX-512 remainder
  handling wins. The big-square gap is algorithmic (pack/compute overlap or
  M-blocking), not a tile pick.

### Key findings from tuning

The micro-kernel itself is not the bottleneck on most shapes: `packed_gemm`
and `linalg.matmul` compile to the same 6×32/8×24 register tile running
`vfmadd231pd` at ~2 FMA/cycle. The wins and losses came from everything *around*
it:

- **Load balance.** The kernel parallelizes over N (j-tiles), so the tile must
  split N evenly across workers. `N=2048` balances perfectly with NR=32
  (TILE_N=64 → 32 even tiles); a small N starves cores unless NR shrinks. Most
  per-shape wins trace back to picking a tile that tiles N cleanly.
- **Masked M-remainder.** Handling `m % MR` leftover rows as one register-blocked
  masked block (instead of row-by-row) freed the tile choice from needing
  `MR | M`, flipping 5 losing shapes to wins. Verified bit-identical
  (`test_dispatch` max_err 0.0).
- **Masked N-remainder.** The mirror image: the last j-tile of an
  N-not-a-multiple-of-NR shape ends in a partial NR-panel. It used to be computed
  by a row-by-row `vectorize` tail that swept K once per row with only NR_VECS-deep
  ILP — far too shallow to hide FMA latency, so the partial tile ran at a fraction
  of the microkernel's throughput and dragged down the straggler worker. Because
  the packed B panel is already zero-padded to full NR, the fix runs the *same*
  register-blocked MR×NR_VECS microkernel on it (the zero columns contribute
  nothing) and masks only the C store to the valid columns — full-NELTS SIMD for
  each complete lane, a scalar tail for the straddling lane. The cost had scaled
  with the remainder width (worst at a 31-wide remainder): on the 2.10 GHz Xeon
  `512×11007×2048` ran **0.85→1.01** vs `linalg`, with the multiple-of-NR
  `512×11008×2048` already at parity. Every N now holds ~parity regardless of its
  remainder. Bit-identical (`test_dispatch` max_err 0.0 across remainder widths
  7/8/24/31 on both the wide-N and square-ish branches). A later pass finished
  the job: that shared masked tile was still a cold-path loop (no K-unroll, a
  per-row guard on every K-step), which is fine for the thin M-remainder slice
  it was built for and far too slow when the whole trailing column of an
  N-not-multiple-of-NR shape is made of it. f32 made that visible (NR doubles
  to 64, so sq300's 44-wide remainder column is 1 of 5 columns, 20% of all
  tiles, and the shape sat at **0.81 LOSE** while the remainder-free sq320 ran
  1.05). Full-rows partial-N tiles now run `partial_n_microkernel`, the same
  KU-unrolled sweep as the full kernel masking only the C load/store: sq300-f32
  **0.812 LOSE → 0.985 tie** (395 → 492 GFLOPS) and sq300-f64 lifts to a
  **1.084 WIN** (251 → 271 GFLOPS), bit-identical (see docs/DESIGN.md "Partial-N
  panels at full throughput").
- **K-unroll must not exceed the register file.** The 6×32 micro-kernel holds
  `MR·NR_VECS = 24` SIMD accumulators, and the comptime k-unroll `KU` keeps
  `KU·NR_VECS` B-vectors live per unrolled step. `KU=2` needs `24 + 8 = 32` zmm
  registers — exactly the AVX-512 file — while `KU=4` needs `24 + 16 = 40` and
  spills. The `KU` had drifted to 4 on the shared `_prefill` 6×32 path; restoring
  `KU=2` is bit-identical (codegen-only; `test_dispatch` max_err 0.0) and
  measured — head-to-head KU2-vs-KU4, peak/30 ×3 on the 2.80 GHz Skylake VM — a
  **uniform win across the heavy-GEMM band**: up-proj/down-proj M=256 **+3 %**
  (flips 0.96–0.99 LOSE→WIN), M=512 **+3–6 %**, h4k/ffn-up8k M=512 +2–5 %, the
  big squares sq1536/sq2048 +2–4 %; and neutral-to-slight-win (never a
  regression) on small-M (M≤64), small-N, and the headline prefill M=96
  (+0.3–1.7 %). The `NR_VECS=2` narrow-N tile (only 12 accumulators) doesn't
  spill at `KU=4`, so it keeps it.
- **KC is cache-size-dependent.** On the 1 MB-L2 Skylake, KC=512 is best; on the
  2 MB-L2 Xeon, KC=2048 (fewer k-panels, less C re-traffic) wins large-M — the
  *opposite* conclusion. Every KC/tile pick in the file is hardware-specific; the
  large-M and square-ish branches resolve the split at runtime from the detected
  L2 (a hardcoded square-ish KC=1024 that helped the Xeon cost the Skylake ~15%
  on sq2048), reserving the cpuid probe for shapes big enough to absorb its cost.
- **Packing is pure overhead when the whole problem is cache-resident.** For a
  small box where B fits L2, the packed prefill kernel's A/B packing + per-worker
  buffer alloc + parallelize launch cost more than the matmul itself; routing to
  the M-parallel no-pack kernel won 1.0–1.6× where the packed path lost 0.65–0.79.
- **Don't probe the hardware on the hot path.** `l2_cache_size()` issues ~6
  `cpuid` instructions, which on a KVM guest trap to the hypervisor at **~61 µs
  per call** — fatal on a few-µs GEMM (it sank sq96 to 0.19× when the dispatch
  gate queried it live). The small-box gate uses a compile-time L2 constant; the
  live query stays in the large-M branches where the op is milliseconds.

### Dead ends (measured, do not re-attempt without new evidence)

- **2-D `MC×KC` cache blocking** and **2-D `(M,N)` worker split** — both built and
  measured *slower*. On these large-L3 parts (33–260 MB) A already fits in L3, so
  the "redundant" A re-reads v3 does are cheap L3 traffic, not DRAM; splitting M
  only adds redundant B-packing. Packed-A L2 residency is not the bottleneck.
- **In-kernel packed-B prefetch** — neutral-to-harmful (0.98–1.01); ILP + HW
  prefetcher already hide the L2→L1 latency.
- **Masked-SIMD / zero-edge tiles** — a zero-edge 4×32 lost at every M, so the
  scalar M-remainder is not the bottleneck.
- **`SHARED_A`** (pack A once, share across N-workers) — by default every
  N-worker re-packs the full A (M·KC per k-panel), `num_workers` redundant
  copies. This was long held to be **a wash on the wide/tall headline shapes**
  (N ≫ M) — true, but only because the headline is M=96, where A is tiny next
  to the N-sweep so the per-worker re-pack is cheap L3 traffic. The reasoning
  does **not** extend up the M axis: once M grows, A is no longer small and the
  `num_workers`× re-pack is a real cost. Interleaved A/B (peak/30) on the
  2.10 GHz Xeon found a clean crossover at **M ≈ 192** on *every* orientation:
  M ≤ 128 a wash (up-proj M=96 +0.6%, down-proj M=96 −1% — so the headlines
  stay on the per-worker path), M ≥ 192 a clean **+3–10%** that flips the whole
  large-M band LOSE→WIN — up-proj M=512 0.96→0.99 (`ShA/cur` 1.03), h4k-m512
  (512×4096×4096) 0.99→1.04, N4000 0.91→1.01, ffn-up8k 0.98→1.03, down-proj
  M=512 0.93→0.97. `SHARED_A=True` is therefore now enabled from the **square-ish,
  wide-N, AND tall-K branches for M ≥ 192** (previously square-ish only); the
  small-M bands and both Qwen headline shapes keep the byte-for-byte per-worker
  path. Bit-identical (`test_dispatch` max_err 0.0 across both orientations
  and the gate boundary). On the big squares it had already lifted sq512
  ~0.85→0.90 and sq2048 ~0.86→0.92.

### Still open

Micro-kernel parity with `linalg` on the heaviest GEMMs (square M ≥ 256, now
~0.90–0.94 after the square-ish shared-A pack, where both kernels sit at ~55–66%
of the 358 GFLOPS f64 peak). The large-M **wide-N** band had drifted back to a
2–4% loss on a newer nightly (the `KU=2` fix flipped it to WIN, but `linalg` then
got faster across nightlies and the half-L2 `KC=1024` k-panel's extra C re-traffic
became the whole margin). It is now **back at parity/WIN** after switching that
band to a single *C-stored-once* k-panel — `KC = min(K, 2048)` in `_l2_resident_kc`,
the same TileK `linalg` uses (interleaved A/B, 8 epochs: up-proj M=256 0.96→1.00,
M=512 0.97→1.00, odd-N 0.96→1.00, 512×4096×4096 0.99→**1.02 WIN**; bit-identical,
2 MB Machine B unchanged — see docs/DESIGN.md *`_l2_resident_kc`*). The residual loss is
now just the heavy **squares** (sq512 ~0.96, sq1024 ~0.98). The **tall-K
down-proj** (dn-m512, K=11008), long the other stable loss, reached parity in two
passes. First the band stopped inheriting the wide-N `KC=2048` single-panel pick,
which backfires on tall K (K=11008 can never fit one panel, so "C stored once" is
unreachable, while the M·KC packed-A panel overflows L2): capping `KC` at 1024 on
the finer `TILE_N=4·NELTS` lifted a noisy 0.90±0.073 (0.71 tail) to a stable
0.956±0.011. Then the rung dropped the A-pack entirely (pack-B-only, the square-ish
treatment): on a tall K the A matrix is the dominant operand (dn-m512's A is 45 MB,
past L3), so the shared pre-pack was a full extra DRAM sweep, and without a packed-A
panel to keep resident the KC cap returns to the deeper C-stored-once 2048.
Interleaved A/B old→new: dn-m384 0.974→1.005, **dn-m512 0.968→0.995**, dn-k4096
0.955→0.998 (ffn-dn8k gives back 2% and stays a 1.05 WIN); in full bench/focus.mojo
**dn-m512 0.956±0.011 LOSE → 1.002±0.006 tie**, dead parity (bit-identical,
`test_dispatch` max_err 0.0 — see docs/DESIGN.md *Tall-K large-M, second pass*). The
same pass exposed that a packed-B tile sized to the *whole* per-core L2 is a cliff
(f32 512×4096×4096 ran 0.844 at the whole-L2 KC=4096 tile vs 0.991 at half-L2
KC=2048, a 17% gap); `_l2_resident_kc` now sizes the tile at **half** the L2, which
also lifts the f32 tall-K band +3.6–6.5% to ≥1.0 (see docs/DESIGN.md *Half-L2 packed-B
tile*). Closing the heavy squares to full parity likely needs pack/compute
overlap — substantial and unproven on this hardware.
The odd-N remainder
(N=11007 was ~0.85–0.88) is now **fixed** by the masked-N partial-panel
microkernel (see *Masked N-remainder* above): the partial tile runs at full
microkernel throughput and the shape holds parity (1.01). Closing the square gap
likely needs pack/compute overlap — substantial and unproven on this hardware.
The thin-N and small-box cache-resident gaps are
handled by the M-parallel no-pack route; its L2-fit cut is L2-adaptive
(compile-time 512 KB tier + a `B ≤ L2/3` tier). The no-pack route only wins
while B stays well inside L2 (≈ up to sq288 on the 2 MB Xeon); past that B
spills mid-M-sweep and the packed square-ish path wins, so the cut excludes
sq320+ and the tall boxes. (An earlier `(2·L2)/3` ≈ 1.35 MB cut admitted that
whole band to no-pack — once `linalg.matmul` improved in a newer nightly those
shapes flipped to the *worst* losses in the sweep, sq384 0.42; re-routing them
back to packed lifts them to 0.78–0.95.)

> **Methodology note:** ratios from a single `bench/sweep.mojo` run swing ±5–10% at
> M ≥ 128 from turbo/thermal state on shared VMs, and we kept misreading those
> swings as real wins or losses (up-m512 has shown 0.79 in one launch and 1.04 in
> another with byte-identical code). Judge a kernel change with `bench/focus.mojo`,
> which is built for exactly this: it runs the shape set for N independent epochs
> (default 10), each a peak over ~12 interleaved A/B reps, and reports the ratio's
> mean ± stdev with a 2σ verdict (WIN / LOSE / tie). A shape is only a real win or
> loss when its 2σ band clears 1.0; a `tie` (band straddles 1.0) is within
> run-to-run noise no matter what a single run printed. Never judge off one ratio,
> and never compare absolute GFLOPS across separate process launches.

## Setup

```bash
bash setup.sh
```

## Run

All Mojo commands run from the repo root with `-I .` so the `matmul` package
resolves:

```bash
source .venv/bin/activate
mojo -I . examples/demo.mojo             # smoke test: multiply two matrices
mojo -I . bench/linalg_baseline.mojo     # Mojo stdlib linalg.matmul baseline
mojo -I . bench/sweep.mojo --iterate     # FAST: dispatch vs linalg on corner/edge shapes (default)
mojo -I . bench/sweep.mojo --full        # SLOW: full per-M sweep over many aspect ratios + general grid
mojo -I . bench/focus.mojo               # JUDGE A CHANGE: mean ± stdev + 2σ verdict over 10 epochs
mojo -I . bench/focus.mojo --quick       # fast single-epoch sanity check (NOT for judging)
python bench/regress.py origin/main      # BEFORE A MERGE: did any of 262 fixed shapes get slower than main?
python bench/sota.py                     # NumPy/SciPy/MKL benchmarks
bash sol/run.sh                          # measure this machine's SOL (FMA peak + memory BW)
mojo -I . tests/test_basic.mojo          # unit tests on small hand-checked shapes
mojo -I . tests/test_packtile.mojo       # copy-as-you-go tiles vs naive, f32 and f64
mojo -I . tests/test_rowstream.mojo      # row-order B stream vs naive, f32 and f64
mojo -I . tests/test_widestream.mojo    # the same for f16 and bf16
mojo -I . tests/test_colblock.mojo       # row-order sweep over C vs naive, f32 and f64
mojo -I . tests/test_smalltile.mojo      # small-product sweeps vs naive, f32 and f64
mojo -I . tests/test_dotrows.mojo       # dot products for 1-13 columns (f64: 1-8) vs naive
mojo -I . tests/test_widedots.mojo      # the same for f16 and bf16, 1-32 columns
mojo -I . tests/test_fewsums.mojo       # 1-4 rows by a few columns vs naive, f32 and f64
mojo -I . tests/test_onerow.mojo        # one row by many columns vs naive, f32 and f64
mojo -I . tests/test_shortk.mojo        # K up to 14 vs naive, f32 and f64
mojo -I . tests/test_amx_small.mojo      # small bf16 products on the AMX tiles, called in a loop
mojo -I . tests/test_dispatch.mojo       # dispatch correctness vs naive (all branches + edge cases)
mojo -I . tests/test_dtypes.mojo         # f32 small-box routing + bf16 all-route correctness (vs f64 naive)
mojo -I . tests/test_nan_inf.mojo        # NaN/Inf propagation on every route and dtype, f16 overflow check
mojo build -I . -o /tmp/tfj tests/test_fork_join.mojo && /tmp/tfj  # the spin pool (compiled code only)
bash tests/test_fork_join_exit.sh        # no crash when main returns right after a threaded call
python -m solver calibrate --out /tmp/hw.json                               # probe this host into HardwareSpec JSON
python -m solver solve --machine granite_rapids_4c --shape 96x11008x2048    # optimize and Z3-verify schedule
python -m solver verify --machine granite_rapids_4c                         # Z3 register-tile optimization and SOL runtime checks
python -m solver crossovers                                                 # verify 24 empirical A/B hardware crossovers
python -m solver compare-doc                                                # zero-fit comparison vs docs/SOL.md
pytest -v tests/test_solver.py                                              # test solver model, verifier, and probe
```

### Build target on AMX parts

The AMX and AVX-512 FP16/BF16 kernels are chosen at compile time from the
build target, and on some cloud VMs Mojo's host detection misses them: on a
4-core Xeon VM that reports CPU model 167, the default (native) target has
AVX-512F but no AMX, no `avx512fp16` and no `avx512bf16`, although cpuid
reports all of them. There, build with an explicit target:

```bash
mojo build --target-cpu sapphirerapids -I . ...  # AMX-BF16 (Sapphire/Emerald Rapids)
mojo build --target-cpu graniterapids -I . ...   # AMX-BF16 and AMX-FP16 (Granite Rapids)
```

Pick `graniterapids` when cpuid leaf 7 subleaf 1 EAX bit 21 (AMX-FP16) is set,
even if `/proc/cpuinfo` does not list `amx_fp16` (some kernels hide it). On
that model-167 VM it is set: a `graniterapids` build runs f16 on the AMX-FP16
tiles 4-7x faster than an `emeraldrapids` build (512^3 4.5 against 0.7
TFLOPS), while bf16, f32 and f64 run the same on both. A quick check:

```bash
printf '#include <cpuid.h>\n#include <stdio.h>\nint main(){unsigned a,b,c,d;__cpuid_count(7,1,a,b,c,d);printf("amx_fp16=%%u\\n",(a>>21)&1);}' | gcc -x c - -o /tmp/amxfp16 && /tmp/amxfp16
```
