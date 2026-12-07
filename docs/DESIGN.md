# Design

How the library is put together, why each number in `matmul/plan.mojo` is what
it is, where it is still slow, and what was tried and rejected.

The measurements come from two machines. Both are 4-core Intel Xeon (Granite
Rapids) VMs under KVM with AVX-512 and AMX, 48 KB L1d and 2 MB L2 per core,
running Mojo 1.0.0b3:

- **Machine B**, 2.10 GHz, 260 MB L3. Waking the thread pool costs about
  7 µs. The panel depths, slab widths and read-ahead were surveyed here.
- **Machine C**, 2.30 GHz, 504 MB L3. An idle vCPU halts, and waking the
  thread pool costs 20 to 300 µs. The serial limits, the AMX limits and the
  row limit of the stream plan were measured here, and so were the results in
  README.md.

A number below names its machine where the two differ. Expect different
numbers elsewhere.

## The pieces

### `Tile` and `Matrix` (matrix.mojo)

`Matrix` owns a row-major buffer. `Tile(ptr, rows, cols, stride)` is a window
into one, and it is the only operand type the kernels take: a whole matrix, a
column of C, a K panel of A and a packed slab are all tiles. A tile carries
its origin in its type. A store through a read-only operand is a compile
error, and so is a call that passes two writable tiles over the same memory.

### The micro-kernel (grid.mojo)

`microkernel[dtype, R, NV]` computes C[R rows x NV vectors] (+)= A * B over
one K panel. The C block lives in a `RegisterTile`, an `InlineArray` of SIMD
values that the compiler flattens into registers, for the whole K sweep. It is
loaded when a previous panel already contributed and stored once.

- The full tile is MR = 6 rows by MAX_NV = 4 vectors, 24 accumulators. The K
  sweep is unrolled by KU = 8 // NV, which keeps 8 B vectors live. 24 + 8 is
  the whole AVX-512 register file. Unrolling the full tile by 4 needs 40
  registers, spills, and measured 2 to 6% slower on the heavy GEMMs.
- R and NV are compile-time parameters. `_sweep` instantiates all 24
  combinations with `comptime for`, so the last M % 6 rows and a column
  narrower than 4 vectors run the same unrolled code as the full tile.
- A ragged right edge has no code path of its own. The C load and store are
  masked to the tile's width, and a column that crosses the edge reads a
  zero-padded copy of B. The padding adds zeros, so a ragged N runs at full
  speed. Scalar loops used to load and store the edge, and they cost a ragged
  tiny call 65 to 90 ns (8 x 7 x 8 f64 took 158 ns and takes 95).
- `_sweep` runs every tile of a slab in one call and stays out of line. Both
  halves were measured on single-row products, where a tile is a few
  nanoseconds of arithmetic. With the 24 kernels inlined into the loop nest
  every tile cost 30 to 40 ns on top of its arithmetic, because that one
  function had more live values than registers. One out-of-line call per tile
  cost about 10 ns. The loop over tiles inside the call costs 2 to 4 ns.

### The grid (grid.mojo)

`grid_gemm` cuts C into ceil(M / 6) row blocks and into columns of up to 4
vectors. The columns are balanced: N is cut into SIMD vectors and those are
dealt evenly to the fewest columns that hold them. N = 300 in f32 is 19
vectors, which become columns of 3, 4, 4, 4 and 4 vectors, so no worker is
left with a thin straggler.

Tiles are numbered column by column and each worker owns one contiguous run
of that numbering:

- a wide C gives each worker whole columns, the classic split over N
- a thin C gives each worker a band of rows of the same column, a split over M
- anything between splits mid-column, and the workers' loads differ by at
  most one tile

Per worker the loops run K panels outermost (`kc` steps each), then slabs. A
slab is up to `slab` adjacent columns that the worker owns over the same rows,
so it is a rectangle of C, and one `_sweep` call runs all of its tiles. A
column the worker shares with a neighbour and a ragged last column are slabs
of their own. For every slab the worker reaches B one of two ways:

- **in place**: the micro-kernel reads B's rows where they are
- **copied**: `_copy` moves the slab's columns of the K panel into a dense
  buffer the worker owns, zero-padded at a ragged edge

`_sweep` cuts its slab into tiles of 4 vectors and lets the last one be
narrower. In a slab of several columns those tiles can sit differently from
the grid's balanced columns. The grid decides which worker owns what, and a
slab is one owner's rectangle, which any tiling covers.

A is read where it is. One worker runs on the calling thread and never
touches the thread pool.

### Storage dtype and compute dtype

AVX-512 has no bf16 FMA, so bf16 is stored in 16 bits and computed in f32
(`compute_dtype`). The micro-kernel only ever sees f32 A and f32 C. Each
worker:

- widens the rows of A it reads into its own buffer, once per K panel
- gets B widened by the slab copy, or widens it in the kernel's load when B
  is read in place
- accumulates C in a wide buffer and rounds each slab into C when its last
  K panel is done, so every element is rounded exactly once

Measured on 300 x 300 x 300 bf16 with 4 workers, per call (Machine B):

| Where A is widened and C is rounded | Time |
|---|---|
| two serial passes around the kernel | 235 µs (32 widening, 22 rounding, and a slower kernel because every line of A and C changes cores) |
| A widened in the kernel's broadcast | 284 to 300 µs (the conversion competes with the FMAs for the same two ports) |
| per-worker buffers, as now | 160 µs with B copied two columns at a time, 175 µs one column at a time, 180 µs with B read in place |

### The AMX kernel (amx.mojo)

`tdpbf16ps` multiplies a 16 x 32 bf16 tile by a 32 x 16 one into a 16 x 16
f32 tile. Each worker owns a run of 32-column j-tiles and walks it in groups.
Per group it interleaves B into the pair layout the instruction reads. Then
every 32-row block of A runs each j-tile of the group against a 2 x 2 set of
accumulator tiles that stay in registers for the whole K sweep, so C is
written once. A is read in place, 16 rows by 32 columns per tile load, which
is why M and K must be multiples of 32. Any N works.

`amx_usable()` asks Linux for the tile state (`arch_prctl`), so the answer is
right on a CPU or kernel without AMX. On a build for a target without AMX the
tile intrinsics are compiled out and `plan` never returns `Amx`.

### The plan (plan.mojo)

`plan[dtype](m, n, k) -> Plan` is the routing policy, and `Plan` is
`Variant[Grid, Amx]`. Each case is a small struct that carries every number
its kernel needs (`Grid(workers, kc, slab, pack_b, stream)`,
`Amx(workers, group)`), so a plan can be printed, tested and overridden. The
tests run the grid kernel under hand-built plans that `plan` would never
pick, and the benchmarks compare plans the same way.

## What the grid replaced

| Old route | Old kernel | Now |
|---|---|---|
| tiny products | `serial_gemm` | `Grid(workers=1, kc=K, in place)` |
| M = 1 | `decode_gemv` | `Grid(kc=16, in place)` |
| M = 2..5 | packed kernel with MR = M | `Grid(kc=32, in place, read ahead)`, up to M = 16 |
| thin N, small boxes | `nopack_gemm`, parallel over M | in place, and the grid splits by rows when N is thin |
| narrow N | packed kernel with a 16-column tile | balanced columns |
| square-ish | pack-B-only kernel plus a 2D variant | `Grid(kc=min(K, 2048), slab=1, copied)` |
| wide N, tall K | `packed_gemm` with and without a shared packed A | the same plan |
| prefill band | `packed_gemm` at KC 256 or 512 | `Grid(kc=min(K, 512), slab=2, copied)` |
| ragged N, ragged M | `partial_n_microkernel`, `masked_microkernel` | `microkernel` at a smaller NV or R, masked at the edge |
| L2 size | `cpuid` probe, memoized | constants (see the gaps below) |

## The numbers in plan.mojo

One grid column is four SIMD vectors, which is 256 bytes per K step of
compute-dtype B in every dtype. So a panel depth means the same number of
bytes in f32 and f64. Ratios in this section are against the old library's
kernel for the same shape, in one process on the same operands, unless a
sentence says otherwise.

**`IN_PLACE_BYTES = 512 KB`.** A B this small stays in L2 for the whole
product, and copying it costs more than it saves. The old library found the
same thing: its no-pack route won 1.0 to 1.6 times where packing lost 0.65 to
0.79. The whole K range is one panel. For a single row over a small B,
shallower panels were slower: 1 x 96 x 100 f64 ran at 0.55, 0.70 and 0.80
with panels of 8, 16 and 32 steps and at 0.89 with one (Machine C). A small
bf16 B is copied anyway, because the copy is where it gets widened: 160 µs
against 180 µs in place on 300³ (Machine B).

**`IN_PLACE_SLAB = 16`.** An in-place plan copies nothing, so its slab only
sets how many columns one `_sweep` call covers. On a single row the call is
most of a tile's cost: 1 x 4096 x 8 f64 ran at 0.30 with one-column slabs,
0.77 with 16 and 0.79 with 4096 (Machine B).

**`GEMV_KC = 16`.** One row of C over a B too big for the plan above. Each
tile sweeps 16 rows of B, so the hardware prefetchers follow 16 streams.
Geomean over 8 single-row shapes from 1 x 2048 x 2048 to 1 x 32768 x 1024,
f64 / f32 / bf16 (Machine B): depth 16 1.08 / 1.06 / 1.12, depth 32 1.04 /
1.05 / 0.95 (1 x 22016 x 2048 bf16 falls to 0.49), depth 8 no better. bf16
reads each row one tile ahead, as the stream plan does: 1.21 against 1.12 on
Machine B and 1.02 against 0.93 on Machine C, and no loss on a small B. f64
and f32 read without it. It gains them nothing on a large B (1.07 / 1.01) and
costs a B that fits in L2 a third of its speed (1 x 4096 x 32 f64 0.70
against 1.04, 1 x 4096 x 64 f32 0.60 against 1.01).

**`STREAM_M = 16`, `STREAM_KC = 32`.** With few rows there is little work per
byte of B, so B should pass the cores once and nothing should be copied. Each
tile sweeps 32 rows of B and prefetches every row one tile ahead. Geomean
over 9 shapes with 2 to 8 rows, f64 / f32 / bf16 (Machine B): depth 32 with
read-ahead 1.58 / 1.55 / 1.68, depth 32 without 1.42 / 1.44 / 1.58, depth 24
with 1.67 / 1.58 / 1.64, depth 16 with 1.64 / 1.49 / 1.53. Read-ahead matters
most on a wide B: 6 x 11008 x 2048 f64 runs at 2.10 with it and 1.28
without. Depth 16 loses on short rows from 5 rows up (8 x 575 x 1100 f64:
0.98 against 1.17 at depth 32).

The row limit comes from running this plan and the packed plan below on one
shape (Machine C). The stream plan's speed over the packed plan's:

| Shape | f64 | f32 | bf16 |
|---|---|---|---|
| 9 x 4096 x 2048 | 1.73 | 1.65 | 1.58 |
| 12 x 11008 x 2048 | 1.71 | 1.44 | 1.70 |
| 16 x 4096 x 2048 | 1.44 | 1.36 | 1.27 |
| 16 x 2048 x 512 | 1.45 | 1.28 | 1.08 |
| 24 x 4096 x 2048 | 1.26 | 1.29 | 1.08 |
| 32 x 4096 x 2048 | 1.14 | 1.13 | (AMX) |
| 48 x 4096 x 2048 | 0.89 | 0.88 | |
| 12 x 575 x 1100 | 0.91 | 1.06 | 0.77 |
| 16 x 1024 x 1024 | 1.10 | 0.96 | 0.82 |
| 24 x 1024 x 1024 | 1.00 | 0.73 | |
| 32 x 2048 x 512 | 0.84 | 0.96 | (AMX) |

Over a B of tens of megabytes streaming wins up to about 32 rows. Over a B of
a few megabytes the packed plan is level or ahead from about 12 rows. 16
keeps the large gains and gives up as much as 23% on the small ones.

**`SMALL_M = 256`, `SMALL_M_KC = 512`, `slab = 2`.** Up to 256 rows a K panel
of A (at most 1 MB) stays in L2 next to the packed B, so the panel is kept
shallow and B is copied two columns at a time, 256 KB per slab. The rows of B
are far apart on a wide product, and copying two columns per visit halves the
visits. One-column slabs measured 0.92 to 0.97 of two. Slabs of 4 and 8
columns lose. Depths 256 and 512 are equal on average (Machine B). On
Machine C the same pair came first or level among eight depth and slab
combinations on 64, 96 and 128 rows.

**`DEEP_KC = 2048`, `slab = 1`.** 512 KB of packed B, a quarter of L2. With K
up to 2048 that is a single panel, so C is stored once. Deeper is a cliff:
the old library measured f32 512 x 4096 x 4096 at 0.844 with a slab the size
of L2 against 0.991 at half of it.

**`SERIAL_BYTES = 16 MB`, `B_READ_ROWS = 6`.** One core's work is counted as
(m + 6)·n·k elements of the compute dtype. The FMAs take about 2.8 µs per MB
of m·n·k, and reading B once costs a core about as much as 6 more rows of
them (19.8 µs per MB on 1 x 512 x 512 f64, Machine C). 16 MB is about 45 µs
of one core. Without the 6 rows a single row over 8 MB of B counted as half
the limit and ran on one core for 250 µs.

What the other cores cost is the thread pool round trip, and that depends on
the host. On Machine B 128³ f64 takes 26 µs on four workers and 47 on one,
so four workers pay from about 4 MB. On Machine C 96³ f64 takes 19 µs on one
core, 71 to 89 µs on four when the calls come back to back, and 260 to 320 µs
after a pause, and four workers only pay from about 200³. With the limit at
4 MB, 96³ f64 ran 13 times slower than on one core there. At 16 MB a product
just under the limit gives up about 2.5 times on Machine B, and one just over
it gives up 1.6 to 2.2 times on Machine C with a warm pool.

**`AMX_MIN_WORK = 2^14`, `AMX_SERIAL_WORK = 2^25`, `AMX_GROUP_BYTES = 768 KB`.**
On one core the tiles beat the grid from 32 x 16 x 32 up (1.5 times there,
3.4 times at 64³, 4.7 times at 128³) and lose on 32 x 1 x 32 (0.86 µs
against 0.59), so the kernel takes products from 2^14 multiply-adds. One
core of tiles does about half a million multiply-adds per µs, and the pool
is all cost below a few tens of µs of that: 128³ takes 5 µs on one core and
33 µs on four, 256³ 34 against 100, 512³ 288 against 312, 1024³ 1881 against
775 (Machine C). `AMX_SERIAL_WORK` is about 65 µs of one core. A group of
j-tiles packs 768 KB of B, 3/8 of L2, the best of the budgets the old library
swept.

## Measuring

`bench/focus.mojo` is the judge: 10 epochs, each the peak of 12 interleaved
runs against `linalg`, a 2σ verdict, and %SOL from ceilings measured in the
same process. Lessons from building this version, where every claim was a
paired run of the new kernel against the old one:

- **Give every kernel the same A, B and C.** With separate copies of B,
  shapes whose B is tens of megabytes showed differences of up to 1.5 times
  in either direction that vanished when both read the same memory. Separate
  C buffers did the same to small shapes: byte-identical code read 0.83 and
  then 0.96 on f32 300³.
- **Where the operands land decides shapes at the edge of L1.** Identical
  code differed 1.5 to 2.6 times between two launches on such shapes.
- **Cache state decides the bandwidth-bound shapes.** The benchmark loop
  holds decode's B in L3. A real decode step usually finds it in DRAM.
  Sweeping a 512 MB buffer before each timed call gives the cold state, at
  the price of much more noise.
- **Thread state leaks between plans.** A 4-worker call right after a serial
  call pays the wake-up, which is up to 300 µs on Machine C. Small parallel
  products there swing between runs by 2 times and more.
- **The machine changes under you.** The FMA peak read 294, 329 and 349
  GFLOPS in three launches on one day on Machine B. Only ratios taken in one
  process mean anything.
- **A constant tuned on one host needs a second host.** The 4 MB serial
  limit was right on Machine B and 13 times wrong on Machine C.

## Known gaps

Against the old library, in one process on the same operands (Machine C,
median of 48 interleaved runs; a range is over three to five launches):

- **The fixed cost of a call, about 70 ns.** An allocation (19 ns), about 8
  integer divisions for the grid, and `plan` (5 ns). 1 x 1 x 1 runs at 0.13
  to 0.17 and 8 x 8 x 8 f64 at 0.42 to 0.57. From 7 x 13 x 11 up the grid is
  ahead (1.6 to 4.1 times there).
- **Single rows over a small B.** 1 x 64 x 64 runs at 0.78 to 0.90 in f64,
  0.66 to 0.72 in f32 and 0.46 to 0.58 in bf16, 1 x 100 x 100 at 0.53 to
  0.91, 1 x 1024 x 8 at 0.60 to 0.75 and 1 x 4096 x 8 at 0.80 to 0.92. The
  1 x 32 tile is bound by its loads (dead ends), and the cost per call and
  per `_sweep` is a large share of products this small. From about 1 MB of B
  the two libraries are level.
- **Decode in f32.** 0.83 to 0.96 of the old GEMV over five launches, median
  0.87, where f64 (0.97 to 1.04) and bf16 (0.98 to 1.10) are level. No plan
  value closes it: panel depths of 8 to 32, slabs of 4 to 64 columns and
  read-ahead all landed between 0.83 and 0.95. Two other single rows are
  behind: f64 1 x 5504 x 2048 at 0.86 and bf16 1 x 22016 x 2048 at 0.72 to
  0.89.
- **Prefill.** f64 at 0.88 to 1.00 (five launches of that shape alone: 0.91
  to 0.96) and f32 at 0.92 to 0.99. The old route packed A, used panels of
  256 steps and stored each tile's part of B as a dense block. Each of the
  three was tried on the grid and none closed it (dead ends).
- **Two mid-size f64 shapes.** 257 x 575 x 1100 at 0.92 and 128 x 32 x 2048
  at 0.93. Both are ahead in f32 (1.27 and 1.20) and in bf16.
- **The stream row limit is one number.** 9 to 16 rows over a few megabytes
  of B run up to 23% slower streamed than packed, and 17 to 32 rows over
  tens of megabytes would run 1.1 to 1.3 times faster streamed (the table
  under `STREAM_M`). A limit that also looked at the size of B would take
  both.
- **Thread wake-up is a constant.** `SERIAL_BYTES` is a compromise between a
  host that wakes its pool in 7 µs and one that takes 20 to 300 µs. On
  Machine C single-row products of 2.4 to 16 MB run 2 to 3 times slower on
  four workers than on one, as they did in the old library, and every
  parallel product under a few hundred microseconds is noisy. A product
  just under the limit gives up the best case of a warm pool, which is what
  the benchmark's peak of 12 runs keeps: 128³ f32 stays on one core at 170
  to 184 GFLOPS where `linalg` on its pool reads 215 to 248, near 0.78 in a
  typical epoch.
- **Cache sizes are constants** for a 2 MB L2. A 1 MB L2 wants shallower
  panels. Probing at run time costs a `cpuid`, 61 µs under KVM, so the
  result would have to be cached outside `plan`.

## Dead ends

Measured in this version:

- **Copying A's K panel into a dense slab (packing A), f64 and f32.** Within
  noise on the wide shapes (0.99 against 0.98 in place) and 5 to 12% worse
  on tall K such as 128 x 512 x 4096.
- **Prefetching the next panel's rows of B in the stream plan.** Three
  localities and depths 8, 16 and 32: neutral or worse, warm and cold. The
  read-ahead that works runs along the rows of the current panel.
- **Copying B for bf16 streams.** 0.55 of reading it in place.
- **Two or three workers.** `parallelize` with fewer workers than cores ran
  slower than one worker (96 x 96 x 500 f32: 54 µs with two, 41 µs with one,
  25 µs with four, Machine B), so a plan uses one worker or all of them.
- **Narrower tiles for single rows, and a tile-width field in `Grid`.**
  Two-vector tiles with read-ahead measured 1.11 / 1.01 / 1.13 against
  1.08 / 1.06 / 1.12 for the full tile without it, so no plan needed the
  field and it was removed.
- **Several accumulator sets for narrow tiles.** A tile with fewer than 8
  accumulators leaves an FMA port idle, because each accumulator waits 4
  cycles for its own result. Rotating the K steps over independent copies
  cut a 1 x 8 tile from 1.23 to 0.39 ns per K step and a 1 x 16 tile from
  1.24 to 0.73. The common 1 x 32 tile only went from 1.29 to 1.14, because
  it is bound by its loads. 12 more lines for dot-product shapes only.
- **A stack buffer for tiny calls.** It would save the 19 ns allocation out
  of about 70 ns per call, and `grid_gemm` is at the 80-line limit.
- **Dense blocks in the packed slab (the old library's layout).** Each tile's
  columns of the slab stored as a block of their own, which gives the kernel
  one sequential stream per tile. 0.92 to 1.02 of the row-major slab over 8
  shapes of 17 to 256 rows in f64 and f32, median 0.97 (Machine C).
- **Read-ahead for f32 single rows.** 4 to 7% faster on a B of 11008 columns
  and wider, 9% slower on 1 x 4096 x 4096, and a third slower on a B that
  fits in L2.

Measured on the old kernels, and the mechanism has not changed:

- **Reading B in place on a wide, deep product.** 0.73 at KC 256 and 0.22 at
  KC 2048 on prefill.
- **Blocking M (GotoBLAS loop 3) or a 2D MC x KC block for the squares.**
  Ties or losses. A fits in this L3, so re-reading it is cheap.
- **Prefetching packed B inside the kernel.** 0.98 to 1.01.
- **Overlapping prefill's B pack with compute, full-row pack prefetch, and
  next-slab prefetch bursts.** A wash, a wash, and 2 to 5% slower. The pack
  is about 16% of prefill and runs in series with the arithmetic, which puts
  that plan's ceiling near 76% of the compute peak.
- **AMX.** Software prefetch in the K loop loses 5 to 25%. Packing A costs
  more than it saves.
