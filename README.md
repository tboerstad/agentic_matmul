# matmul

An experiment in writing optimized matmul kernels in Mojo using only [Claude Code](https://claude.com/claude-code) on mobile (iOS). The goal is fast matmul: maximizing GFLOPS across shapes and element types, staying competitive with the Mojo stdlib `linalg.matmul` and OpenBLAS. The original target, and still the headline benchmark, is the two float64 matrix shapes from the Qwen 2.5 VL 3B MLP projections:

- **Decode:** 1 × 11008 × 2048 (memory-bandwidth bound)
- **Prefill:** 96 × 11008 × 2048 (compute-bound)

```mojo
from matmul import Matrix, matmul

var a = Matrix[DType.float32](96, 2048, fill=0.5)
var b = Matrix[DType.float32](2048, 11008, fill=0.25)
var c = Matrix[DType.float32](96, 11008)
matmul(c, a, b)  # C = A * B, in float64, float32 or bfloat16
```

## How it works

The library is about 750 lines in four files, with one idea per file.

**One micro-kernel** (`matmul/grid.mojo`). `microkernel[dtype, R, NV]` holds an
R-row by NV-vector block of C in AVX-512 registers, sweeps K over it, and
stores it once. The full tile is 6 rows by 4 vectors: 24 accumulators plus 8
live B vectors fill the 32 zmm registers exactly. A ragged edge is the same
function at a smaller R or NV with a masked load and store, so there is no
remainder kernel and no scalar loop.

**One loop nest** (`grid_gemm`, same file). C is cut into a 2D grid of those
tiles and each worker owns a contiguous run of it, so a wide C splits by
columns and a thin C splits by rows with no special case. Per K panel a worker
takes its columns a slab at a time. It reads the slab's part of B where it is
or copies it into a dense buffer of its own, and one call sweeps every tile of
the slab. A deep panel with a copied slab is the classic packed GEMM. A
shallow panel read in place is a streaming GEMV. Both are the same loop with
different numbers.

**One routing function** (`matmul/plan.mojo`). `plan(m, n, k)` is a pure
function that returns a `Plan`, a discriminated union (`Variant[Grid, Amx]`)
whose cases carry every number their kernel needs. The kernels hold no shape
heuristics, so this table is the whole policy:

| Shape | Plan | Meaning |
|---|---|---|
| bf16 on an AMX machine, M and K multiples of 32, M·N·K from 2^14 | `Amx(workers, group)` | the tile-register kernel |
| B up to 512 KB (f64, f32) | `Grid(kc=K, slab=16, in place)` | the product is cache resident, copy nothing |
| M = 1 | `Grid(kc=16, slab=16, in place)` | a GEMV: read B once, 16 rows at a time (bf16 also reads each row one tile ahead) |
| M up to 16 | `Grid(kc=32, slab=16, in place, read ahead)` | read B once, 32 rows at a time, each row one tile ahead |
| M up to 256 | `Grid(kc=min(K, 512), slab=2, copied)` | small-M GEMM |
| everything else | `Grid(kc=min(K, 2048), slab=1, copied)` | large GEMM |

A product worth under about 45 µs of one core runs on the calling thread:
16 MB of (M + 6)·N·K elements on the grid (the 6 rows stand for reading B),
2^25 multiply-adds on the tiles. Every other product uses all physical cores.

**One AMX kernel** (`matmul/amx.mojo`) for bf16 on CPUs that have it.
`tdpbf16ps` does about 16 times the flops per cycle of an AVX-512 f32 FMA.

bf16 without AMX runs on the grid in f32. Each worker widens the rows of A and
the columns of B it is about to use into its own buffers, accumulates C wide,
and rounds each slab once.

docs/DESIGN.md explains each choice, the measurement behind every constant,
the known gaps, and the dead ends.

## Results

Measured 2026-12-07 on a 4-core Granite Rapids VM: Intel Xeon @ 2.30 GHz,
AVX-512 and AMX, 2 MB of L2 per core, 504 MB of L3, KVM, Mojo 1.0.0b3
(Machine C in docs/DESIGN.md). The ceilings these runs measured for
themselves: FMA peak 428 GFLOPS in f64 and 785 to 850 in f32, AMX peak about
11,400, L3 read 43 to 57 GB/s, DRAM read 40 to 43 GB/s. Every number below is
specific to that machine and boot.

`mojo -I . bench/focus.mojo`: 10 epochs, each the peak of 12 interleaved runs
of `matmul` and the stdlib `linalg.matmul`. A cell is `matmul` over `linalg`,
mean ± stdev. **WIN** marks a mean more than 2σ above 1.0. No cell is a LOSE
(2σ below 1.0), here or on the 18 corner shapes of `--set sweep`. docs/SOL.md
has both sets in GFLOPS and as a share of each shape's roofline.

| Shape | M x N x K | f64 | f32 | bf16 |
|---|---|---|---|---|
| decode | 1 x 11008 x 2048 | 2.04 ± 0.08 **WIN** | 1.78 ± 0.10 **WIN** | 2.17 ± 0.29 **WIN** |
| prefill | 96 x 11008 x 2048 | 1.15 ± 0.06 **WIN** | 1.11 ± 0.05 **WIN** | 4.77 ± 0.29 **WIN** |
| sq512 | 512 x 512 x 512 | 0.97 ± 0.04 | 1.04 ± 0.08 | 6.13 ± 0.87 **WIN** |
| sq1024 | 1024 x 1024 x 1024 | 1.01 ± 0.04 | 1.04 ± 0.12 | 7.28 ± 0.55 **WIN** |
| sq2048 | 2048 x 2048 x 2048 | 1.02 ± 0.04 | 1.03 ± 0.02 | 7.75 ± 0.97 **WIN** |
| M512-g | 512 x 4096 x 4096 | 1.02 ± 0.02 | 1.02 ± 0.02 | 6.07 ± 0.84 **WIN** |
| up-m256 | 256 x 11008 x 2048 | 1.00 ± 0.02 | 0.98 ± 0.05 | 6.11 ± 0.57 **WIN** |
| up-m512 | 512 x 11008 x 2048 | 1.01 ± 0.03 | 1.01 ± 0.01 | 6.93 ± 0.28 **WIN** |
| dn-m512 | 512 x 2048 x 11008 | 1.03 ± 0.03 | 1.04 ± 0.04 | 4.41 ± 0.32 **WIN** |
| sq128 | 128 x 128 x 128 | 0.90 ± 0.05 | 1.67 ± 2.84 | 3.24 ± 0.81 **WIN** |
| sq256 | 256 x 256 x 256 | 1.00 ± 0.01 | 0.96 ± 0.03 | 3.79 ± 0.87 **WIN** |
| sq384 | 384 x 384 x 384 | 1.03 ± 0.04 | 0.99 ± 0.06 | 5.41 ± 1.43 **WIN** |
| box512 | 512 x 128 x 512 | 1.10 ± 0.07 | 1.02 ± 0.10 | 4.49 ± 1.13 **WIN** |
| oddN | 512 x 11007 x 2048 | 1.01 ± 0.02 | 1.03 ± 0.03 | 6.49 ± 0.75 **WIN** |
| sq300 | 300 x 300 x 300 | 1.14 ± 0.05 **WIN** | 0.97 ± 0.04 | 1.34 ± 0.11 **WIN** |
| sq320 | 320 x 320 x 320 | 1.05 ± 0.02 **WIN** | 1.07 ± 0.04 | 4.03 ± 0.77 **WIN** |

The bf16 column is the AMX kernel wherever M and K are multiples of 32.
`linalg` has no AMX path, which is why those ratios are so large. decode,
sq300 and every bf16 product on a CPU without AMX take the grid kernel.

128³ is where the serial limit shows. In f32 `matmul` runs it on one core at
170 to 184 GFLOPS. `linalg` wakes its thread pool and reads 215 to 248 when
the pool answers quickly, so a typical epoch is near 0.78 (three single
epochs afterwards read 0.73, 0.79 and 0.80), and one epoch with a slow pool
puts the mean at 1.67 ± 2.84. In f64 `matmul` wakes its own pool for 128³ and
reads 0.90. docs/DESIGN.md has the trade under `SERIAL_BYTES`.

OpenBLAS and MKL on the two headline shapes, in f64 GFLOPS. The Python rows
are the peak of 20 runs of `python bench/sota.py`, a separate process, so
compare loosely. The Mojo rows are from the run above.

| Kernel | Decode 1 x 11008 x 2048 | Prefill 96 x 11008 x 2048 |
|---|---|---|
| SciPy `dgemm` | 3.8 | 128 |
| NumPy (OpenBLAS) | 11.0 | 195 |
| MKL | 10.3 | 245 |
| Mojo `linalg` (stdlib) | 6 | 195 |
| **`matmul`** | 12 | 224 |

MKL is ahead on prefill.

## Against the design it replaced

The earlier library routed every shape through a cascade of ten branches to
six kernel drivers and three micro-kernels. The grid kernel covers all of them.

| | Before | Now |
|---|---|---|
| Library lines (`matmul/`, without the SOL probe) | 1,975 | 765 |
| Code lines (no blanks, comments or docstrings) | 1,114 | 511 |
| Runtime `if` / `elif` | 61 | 20 |
| Functions | 78 | 36 |
| Kernel drivers | 6 | 2 |
| Micro-kernels | 3 | 1 |
| Routing functions | 12 | 2 |
| Files | 10 | 5 |
| Test files | 3 | 1 |

Speed against the old library, measured in one process with both kernels
reading the same A and B and writing the same C (median of 48 interleaved
runs, new over old):

| M x N x K | f64 | f32 | bf16 |
|---|---|---|---|
| 1 x 11008 x 2048 (decode) | 0.96 | 0.88 | 1.12 |
| 96 x 11008 x 2048 (prefill) | 0.88 | 0.98 | 1.10 |
| 512 x 512 x 512 | 1.01 | 1.01 | 1.07 |
| 1024 x 1024 x 1024 | 1.00 | 1.00 | 1.07 |
| 2048 x 2048 x 2048 | 0.99 | 1.00 | 1.07 |
| 512 x 4096 x 4096 | 1.04 | 1.20 | 1.03 |
| 256 x 11008 x 2048 | 0.99 | 0.98 | 1.07 |
| 512 x 11008 x 2048 | 1.07 | 0.97 | 1.08 |
| 512 x 2048 x 11008 | 1.00 | 1.05 | 1.10 |
| 512 x 11007 x 2048 (ragged N) | 1.00 | 0.97 | 1.07 |
| 128 x 128 x 128 | 0.90 | 1.80 | 6.37 |
| 256 x 256 x 256 | 0.99 | 1.09 | 2.94 |
| 300 x 300 x 300 | 0.98 | 1.01 | 1.48 |
| 512 x 128 x 512 | 0.98 | 1.01 | 1.03 |
| 2 x 11008 x 2048 (few rows) | 1.79 | 1.47 | 1.70 |
| 8 x 4096 x 2048 | 1.58 | 1.70 | 1.64 |
| 16 x 4096 x 2048 | 1.21 | 1.22 | 1.26 |
| 32 x 4096 x 2048 | 1.05 | 0.99 | 1.07 |
| 64 x 512 x 4096 (tall K) | 1.08 | 1.27 | 1.10 |
| 257 x 575 x 1100 (ragged) | 0.92 | 1.27 | 1.78 |
| 512 x 16 x 512 (thin N) | 1.00 | 0.88 | 6.06 |
| 64 x 100 x 300 | 1.36 | 2.54 | 2.69 |
| 96 x 96 x 96 (small) | 7.32 | 8.69 | 22.86 |
| 64 x 64 x 64 | 1.15 | 1.18 | 3.71 |
| 33 x 47 x 51 | 4.75 | 13.17 | 15.63 |
| 7 x 13 x 11 | 1.59 | 3.36 | 4.13 |
| 8 x 8 x 8 | 0.57 | 2.56 | 2.68 |
| 1 x 1 x 1 | 0.16 | 0.16 | 0.13 |
| 1 x 100 x 100 (single row) | 0.85 | 0.69 | 0.53 |
| 1 x 1024 x 8 | 0.71 | 0.60 | 0.70 |
| 1 x 4096 x 1024 | 1.02 | 0.99 | 1.06 |

Geometric means over every shape of that run, 72 per dtype:

| Shape set | f64 | f32 | bf16 |
|---|---|---|---|
| The 16 focus shapes | 0.99 | 1.04 | 1.34 |
| 16 corner shapes, 2 to 512 rows | 1.14 | 1.28 | 1.92 |
| 14 shapes of 1 to 8 rows over a B of 2 to 360 MB | 1.24 | 1.17 | 1.23 |
| 14 more, mostly single rows | 1.14 | 1.15 | 1.13 |
| 12 tiny products, up to 96 x 96 x 96 | 1.65 | 2.52 | 3.18 |

The 96 x 96 x 96 row measures this host's thread wake-up: the old library
sent that product to four workers, and waking them here takes 20 to 300 µs.
Shapes near 1.0 move by a few percent between launches. Over five launches
the headline shapes read 0.97 to 1.04 (f64 decode), 0.91 to 0.96 (f64
prefill), 0.83 to 0.96 (f32 decode), 0.92 to 0.99 (f32 prefill), 0.98 to 1.10
(bf16 decode) and 1.10 to 1.24 (bf16 prefill).

So the rewrite is level with the old library on the large GEMMs, 1.2 to 1.8
times faster on 2 to 16 rows over a wide B, and 3 to 6 times faster on small
bf16 products, which now run the AMX tiles on one core. It is behind in four
places: the fixed cost of one call (1 x 1 x 1 at 0.13 to 0.17, 8 x 8 x 8 in
f64 at 0.42 to 0.57), single rows over a B of a few hundred KB or less (0.5
to 0.9), decode in f32 (0.83 to 0.96) and prefill in f64 (0.88 to 0.96).
docs/DESIGN.md lists every gap with what was tried.

## Layout

```
matmul/        the library (a Mojo package)
  plan.mojo      matmul, and plan: the pure function that picks a kernel
  grid.mojo      the AVX-512 kernel: one micro-kernel over a 2D tile grid
  amx.mojo       the Intel AMX kernel for bf16
  matrix.mojo    Matrix and Tile
bench/         focus.mojo (the benchmark), sol.mojo (machine ceilings), sota.py
tests/         test_matmul.mojo
tools/         lint.py
examples/      demo.mojo, the post-setup smoke test
docs/          DESIGN.md, SOL.md
```

## Setup

```bash
bash setup.sh
```

## Run

All Mojo commands run from the repo root with `-I .` so the `matmul` package
resolves:

```bash
source .venv/bin/activate
mojo -I . examples/demo.mojo               # smoke test
mojo -I . tests/test_matmul.mojo           # correctness: every tile shape, every plan, f64/f32/bf16
python3 tools/lint.py                      # the code rules this repo holds itself to
mojo -I . bench/focus.mojo                 # judge a change: mean ± stdev and a 2σ verdict over 10 epochs
mojo -I . bench/focus.mojo --quick         # one epoch, for the edit loop only
mojo -I . bench/focus.mojo --dtype f32     # also bf16
mojo -I . bench/focus.mojo --set sweep     # corner and edge shapes
mojo -I . bench/focus.mojo --sol           # this machine's ceilings: FMA peak, AMX peak, L3 and DRAM bandwidth
python bench/sota.py                       # NumPy, SciPy and MKL on the headline shapes
```

Ratios from a single run swing 5 to 10% with the turbo and thermal state of a
shared VM. Judge a change by the default `bench/focus.mojo` verdicts, never by
one ratio, and never compare GFLOPS between two launches.
