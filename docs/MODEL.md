# A hardware model for the GEMM kernels

docs/SOL.md says how fast a shape could go. This document says how fast each
kernel does go, and why, as arithmetic: a short list of machine parameters,
one time formula per kernel family, and a harness that checks the prediction
against the running code.

- `matmul/model.mojo`: the `Machine` parameters and `predict(machine, route, m, n, k)`
- `matmul/calibrate.mojo`: `measure_machine[dtype]()`, which measures a `Machine` on the box it runs on
- `matmul/trace.mojo`: records which kernel and geometry dispatch picked (the `Route`)
- `bench/model.mojo`: predicted against measured, per shape

```bash
mojo build -I . bench/model.mojo -o /tmp/model
/tmp/model                 # f64: 5 epochs of calibrate + measure, then the table
/tmp/model --dtype f32
/tmp/model --machine       # only print this machine's parameters
/tmp/model --preset        # predict the documented quiet Machine B table, nothing timed
```

## 1. The idea in one paragraph

Every kernel in this repo is a loop over **K-steps** of a register tile. One
K-step of the 6x4 AVX-512 tile is 24 FMAs, 4 lines of B and 0.75 lines of A.
The FMAs cost a fixed 12 cycles on two FMA ports. Everything else the kernel
does is moving 64-byte cache lines: B into the tile, A into the broadcasts, C
in and out once per tile call, B through the pack. So the time of a GEMM is

```
cycles = K-steps x (tile / tile_eff  +  A lines x a  +  B lines x b)
       + tile calls x (call  +  C lines x c)
       + packed lines x pack
wall   = straggle(T) x cycles / GHz  +  fork
```

where the counts (K-steps, lines, calls) follow from the shape and the kernel's
blocking, and the costs (cycles per line) are properties of the machine: they
depend only on which cache level the line comes from. That is the whole model.
Counting is exact. The costs are measured once per machine.

## 2. Units: cycles and lines

All costs are in **core clock cycles per 64-byte line**. Cycles, because
GFLOPS on these VMs swing 20% with turbo and host load while the cycle count
of a loop does not. Lines, because the cache hierarchy moves lines, whatever
the dtype.

The clock is read with FMA bursts: 12 register-only FMA chains keep both FMA
ports full, so a burst of R rounds takes 6R cycles and its wall time gives
GHz. Each core times its own burst. Every timed rep (in calibration and in
validation) is bracketed by bursts and converted to cycles with the clock
they read.

**Efficiency (eta)** is flops per core cycle over the FMA limit
(`lanes x 2 x FMA units` per core per cycle), the same thing as GFLOPS over
the all-core FMA peak. For a bandwidth-bound shape it is far below 1 by
construction (decode carries 16 flops per line of B).

## 3. The machine

| Parameter | Meaning | How `calibrate.mojo` measures it |
|---|---|---|
| `cores`, `ghz` | core count, clock under all-core SIMD load | FMA bursts, timed in each thread |
| `l2`, `l3` | cache sizes | cpuid |
| `tile_eff` | register tile vs the FMA port limit, A, B, C all in L2 | the real micro-kernel at K = 2048 on a half-L2 B slab |
| `call_cy` | cycles per tile call (zero the tile, load and store C from L1) | the same tile at K = 256 |
| `seq_l2/l3/mem` | dense sequential read, per line | read sweeps at L2, L3/8 and 2 L3 footprints |
| `col_l3/mem` | the GEMV stream (16 KiB column blocks, 8 rows, prefetched) | that access pattern at L3/8 and 2 L3 |
| `row_l3/mem` | extra per line of the A row streams when A is beyond L2 | the micro-kernel with A sized for L3 and for DRAM |
| `c_l3`, `c_mem` | extra per C line when the C tiles are beyond L2 | the micro-kernel with C spread over 2 L2 |
| `pack_l2`, `pack_l3` + `hop_l3`, `pack_mem` + `hop_mem` | B pack per source line, plus a cost per row segment (each row of a column strip is a new page) | the real `_pack_b_slab` at 4 and 8 lines per row, from L2, L3, DRAM |
| `pack_a` | A pack per line (scalar transpose) | fixed at 24 cycles (1% of prefill) |
| `mem_half`, `mem_1` | share of an L3-sized stream that comes from DRAM at a footprint of L3/2 and L3 | the GEMV stream at those footprints |
| `fork_ns` | launch and join of a parallel region | empty `fork_join` |
| `lag0..lag3` | straggle: wall over mean worker time, minus 1, at 15 us, 150 us, 1.5 ms, 15 ms | the tile probe timed as a region against the same work timed in-thread |

Three rules decide which cost applies:

1. **L2 residency by reuse distance.** A stream is free (inside `tile_eff`)
   while the bytes a core touches between two visits to the same line stay
   under half of L2. Its cost ramps linearly to the L3 cost at the whole L2.
   Measured: the tile runs at the same speed for a B panel from 16 KB to
   1 MB on a 2 MB L2, at 0.58x for 1.5 MB, and at 0.38x from 2 MB on.
2. **L3 residency by footprint.** Beyond L2 a line comes from L3 or DRAM.
   The DRAM share grows with the whole problem's footprint (A + B + C)
   through the measured points `mem_half` and `mem_1` and reaches 1 at 2 L3.
   On a machine that owns its L3 those are about 0 and 0.2. On a shared VM
   they can be 0.5 and 0.75: the neighbours evict the lines.
3. **Sparse streams are cheap.** The six A row streams of the tile deliver
   0.75 lines per 12-cycle K-step. The prefetcher keeps up, so A from L3
   costs about a cycle per line where a saturated read costs seven. Dense
   streams (B, the pack, GEMV) pay the full per-line cost.

## 4. The kernels

`total = (m k + k n + m n) x bytes`, `P = cores`, `MR x NV` the tile
(`NR = NV x lanes` columns), `e` the element bytes. Per K-step the tile reads
`NR e / 64` lines of B and `MR e / 64` lines of A; per call it loads and
stores `MR NR e / 64` lines of C.

**Packed, N-parallel (`packed_gemm`: the prefill and square-ish routes).**
Workers take `ceil(tiles / P)` j-tiles of `TILE_N` columns; the busiest one
owns `cols = min(n, ceil(tiles / P) TILE_N)` columns.

```
K-steps = (m / MR)(cols / NR) k
calls   = (m / MR)(cols / NR) ceil(k / KC)
B slab reuse distance  = KC x TILE_N x e            (must stay under L2 / 2)
A reuse distance       = m x KC x e + slab          (source A or per-worker pack)
C reuse distance       = m x cols x e + A's
pack B lines           = k x cols x e / 64, TILE_N e / 64 lines per row segment
pack A lines           = m x k x e / 64 per worker (per-worker pack), 0 for source A
```

**2D grid (`pack_b_only_2d`).** Same tile, single K panel, the column x
row-block grid split evenly: every worker gets `1/P` of the K-steps and packs
`n / P + NR` columns. No imbalance term.

**No-pack (`nopack_gemm`).** M-parallel, B read from source: no pack term,
the B reuse distance is the whole of B (`k n e`), the busiest worker owns
`ceil(m / P)` rows.

**GEMV (`decode_gemv`).** Each worker streams its column chunk of B once:

```
cycles = k x chunk x e / 64 lines  x  col cost(level of B)
```

One line carries `64 / e` multiply-adds, so the FMA ports idle and the cost
per line is the whole story.

**Wall time.** `fork_join` waits for the slowest worker, so
`wall = straggle(T) x cycles / GHz + fork`. On a quiet dedicated machine
straggle is 1. On a shared VM one of the cores is usually a little behind;
the gap is measured at four region lengths and interpolated, and past 15 ms
it falls as `1 / sqrt(T)`. DRAM-bound work is exempt in proportion to its
DRAM share (the bandwidth is one shared pool: a worker that falls behind
leaves more of it to the others).

### A worked example

sq2048 f64 on the quiet Machine B preset (2.42 GHz, `tile_eff` 0.985). Dispatch
runs pack-B-only at KC = 2048, TILE_N = 32, so each of the 4 workers owns 512
columns.

| Term | Count | Cost in cycles | Cycles |
|---|---|---|---|
| K-steps | (2048 / 6) x (512 / 32) x 2048 = 11.2M | 12 / 0.985 + 0.75 A lines x 0.3 = 12.4 | 138.7M |
| Tile calls | (2048 / 6) x (512 / 32) x 1 panel = 5,461 | 80 + 24 C lines x 5 = 200 | 1.1M |
| Pack B | 2048 x 512 x 8 / 64 = 131,072 lines | 12.5 (from L3, no hop cost) | 1.6M |
| Total | | | 141.4M |

B adds nothing per K-step: its slab is 2048 x 32 x 8 = 512 KB, under half of
the 2 MB L2 (rule 1). A is 32 MB and streams from L3, but sparsely (rule 3).
The footprint is 96 MB of a 260 MB L3, so nothing comes from DRAM (rule 2).
141.4M cycles at 2.42 GHz is 58 ms, and 2 x 2048^3 flops in 58 ms is 294
GFLOPS against 302 documented. The FMAs alone are 11.2M x 12 = 134M cycles,
so the shape runs at 95% of the port limit, and nearly all of the gap is
`tile_eff`.

Change one input and the same table gives the other shapes. Prefill (M = 96,
KC = 256) has eight K panels, so eight times the calls per K-step and C tiles
that come back from L3 each panel, and a pack fixed by K x N while the
K-steps shrink with M. Decode has no tile at all: its time is lines of B
times the cost of a line.

## 5. What the model explains

Each line is a finding from README.md, docs/SOL.md or docs/DESIGN.md and the
term of the model that produces it.

| Finding | Model |
|---|---|
| Big squares sit at 96 to 97% of the FMA peak on a quiet boot | K = 2048 panels: the call and C terms are under 1%, the pack is 1 to 2%, A from L3 costs under 2%. What is left is `tile_eff`. |
| Prefill sits at 76% of the peak; its compute phase alone at 92% | KC = 256 makes the per-call cost 2 to 6% and the C tiles (revisited once per K panel from L3) another 3 to 8%; the pack is 16 to 20%. |
| Prefill's pack share falls with M (19% at M = 64, 16% at 96, 10% at 192) | pack lines are fixed by K x N, K-steps grow with M: share = pack / (pack + c M). The model gives 20% at 96, 12% at 192 and 33% at 48 on this VM. |
| Decode runs at the L3 read bandwidth when B fits the L3, at half that when it streams from DRAM | GEMV time is lines x `col` cost; the level follows the footprint rule. |
| Decode on 2 of 4 workers runs at 0.50x, on 3 at 0.76x | the cost per line is per core, so the stream rate is proportional to the workers. |
| Keep the packed B tile under half of L2; a whole-L2 tile is a cliff | rule 1: at a reuse distance of the whole L2 the four B lines per K-step come from L3 (4 x 5.5 extra cycles on a 12-cycle step). |
| The no-pack cut sits at B <= L2 / 3 | no-pack reads the whole of B once per row block, so B itself is the reuse distance; past half of L2 it pays the same B-stream cost. |
| KC = min(K, 2048), C stored once | calls and C lines scale as 1 / KC, and at one K panel C is written once. |
| sq384 on 64-column tiles (6 tiles, 4 cores) ran at 0.82x; 32-column tiles fixed it | the busiest worker's share: `ceil(6 / 4) x 4 / 6 = 1.33`. The 2D grid removes the term for column counts that do not divide. |
| Packing A is a loss when A streams from L3 (packed A 1.09 to 1.12x slower) | a per-worker A pack costs `m k e / 64` lines at 24 cycles (9% on sq2048), and it buys only the `row_l3` cost, about 1 to 2%. |
| sq128 is launch-bound | 11 us of FMAs at the peak plus a 2 us fork plus a tile call cost that K = 128 cannot amortize; on a noisy VM straggle at 15 us adds 40 to 70%. |
| The same code reads 97% of SOL on one boot and 69% on another | three machine parameters move with the VM's state: `tile_eff` (0.82 to 0.94 here against 0.985 quiet), straggle (0 to 25% at 1.5 ms), and the DRAM share of L3-sized streams. The kernel terms do not move. |
| AMX: the tile stream keeps 92% / 64% / 15% of the register-only tdpbf16ps rate from L1 / L2 / L3 | one AMX K-step is 4 tile ops (64 cycles at the unit's limit) fed by 64 lines of tile loads; the two limits add in quadrature: `64 / sqrt(64^2 + (64 x cost)^2)` gives 0.84 / 0.61 / 0.14 (`amx_stream_eff`). |

## 6. Validation

### 6.1 This machine (shared 4-vCPU Granite Rapids VM)

`/tmp/model` (5 epochs; each epoch calibrates, then measures all shapes;
the prediction uses the mean of the five calibrations). `eta meas` is the
mean over epochs of the per-epoch median, `sd` its spread between epochs.
The last columns split the predicted wall time in percent.

```
mean of the 5 calibrations (the machine the predictions use):
  machine: cores 4 | GHz 2.77 | FMA peak 355 GFLOPS | L2 2.0 MB | L3 260 MB, DRAM share at 1/2, 1 L3: 0.53 0.73 | fork 2.0 us | lag 0.61 0.26 0.14 0.08
    tile_eff 0.929 | call 152 | seq L2/L3/mem 1.45 6.39 14.20 | col L3/mem 6.29 13.34 | row L3/mem 2.12 3.38 | C L3 8.3
    pack L2 6.74 | pack L3 line/hop 11.26 0.0 | pack mem line/hop 11.20 50.9

shape        M     N     K  route         tile   kc   tn |  ms   | eta meas    sd | eta model |   err% | tile loss call A B C pack | lag fork
decode       1 11008  2048           gemv  1x1    0    0 |  2.83 |    0.046 0.006 |     0.045 |   -1.7 | 4 0 0 0 91 0 0 | 5 0
prefill     96 11008  2048         packAB  6x4  256   64 | 20.58 |    0.549 0.062 |     0.592 |    7.9 | 59 5 3 0 0 7 20 | 7 0
sq512      512   512   512         pack-B  6x4  512   32 |  1.16 |    0.697 0.067 |     0.654 |   -6.2 | 65 5 2 9 0 2 3 | 14 0
sq1024    1024  1024  1024         pack-B  6x4 1024   32 |  8.37 |    0.688 0.099 |     0.722 |    4.9 | 72 6 1 10 0 1 2 | 9 0
sq2048    2048  2048  2048         pack-B  6x4 2048   32 | 64.19 |    0.749 0.070 |     0.754 |    0.6 | 75 6 0 12 0 1 1 | 4 0
M512-g     512  4096  4096         pack-B  6x4 2048   32 | 67.79 |    0.648 0.065 |     0.714 |   10.1 | 71 5 0 13 0 1 5 | 4 0
up-m256    256 11008  2048         pack-B  6x4 2048   32 | 48.74 |    0.579 0.108 |     0.667 |   15.1 | 67 5 0 12 0 1 10 | 4 0
up-m512    512 11008  2048         pack-B  6x4 2048   32 | 91.52 |    0.639 0.068 |     0.710 |   11.2 | 71 5 0 13 0 1 6 | 3 0
dn-m512    512  2048 11008         pack-B  6x4 2048   32 | 91.68 |    0.648 0.052 |     0.709 |    9.5 | 71 5 0 13 0 1 6 | 3 0
sq128      128   128   128         nopack  6x4    0    0 |  0.02 |    0.399 0.043 |     0.486 |   22.0 | 49 4 5 0 0 0 0 | 35 8
sq256      256   256   256         pack-B  6x4  256   32 |  0.15 |    0.587 0.050 |     0.641 |    9.2 | 64 5 3 0 0 0 3 | 23 1
sq384      384   384   384         pack-B  6x4  384   32 |  0.47 |    0.652 0.082 |     0.676 |    3.7 | 68 5 2 2 0 1 4 | 17 0
box512     512   128   512         pack-B  6x4  512   32 |  0.31 |    0.629 0.042 |     0.613 |   -2.5 | 61 5 2 8 0 2 3 | 19 1
oddN       512 11007  2048         pack-B  6x4 2048   32 | 91.52 |    0.680 0.047 |     0.710 |    4.4 | 71 5 0 13 0 1 6 | 3 0
sq300      300   300   300         grid2d  6x4  300   32 |  0.23 |    0.534 0.115 |     0.669 |   25.3 | 67 5 3 0 0 0 4 | 20 1
sq320      320   320   320         grid2d  6x4  320   32 |  0.27 |    0.564 0.089 |     0.680 |   20.5 | 68 5 3 0 0 0 4 | 19 1
dec-4k       1  4096  4096           gemv  1x1    0    0 |  2.01 |    0.049 0.003 |     0.047 |   -3.6 | 5 0 0 0 89 0 0 | 6 0
pre-192    192 11008  2048         packAB  6x4  256   64 | 36.46 |    0.612 0.026 |     0.669 |    9.2 | 67 5 3 0 0 8 12 | 5 0
pre-48      48 11008  2048         packAB  6x4  256   64 | 11.96 |    0.448 0.057 |     0.510 |   13.8 | 51 4 3 0 0 1 33 | 8 0
sq768      768   768   768         pack-B  6x4  512   32 |  3.76 |    0.651 0.056 |     0.678 |    4.1 | 68 5 2 9 0 3 2 | 11 0
sq1536    1536  1536  1536         pack-B  6x4 1024   32 | 27.83 |    0.690 0.075 |     0.733 |    6.3 | 73 6 1 11 0 2 1 | 6 0
wide-1k   1024  8192  1024         pack-B  6x4 1024   32 | 66.69 |    0.687 0.053 |     0.725 |    5.5 | 73 6 1 13 0 2 3 | 4 0
dec-big      1 30000  2048           gemv  1x1    0    0 |  9.08 |    0.034 0.002 |     0.038 |   12.1 | 4 0 0 0 96 0 0 | 0 0
dec-sm       1  2048  2048           gemv  1x1    0    0 |  0.37 |    0.059 0.002 |     0.064 |    8.7 | 6 0 0 0 75 0 0 | 18 1
sq288      288   288   288         grid2d  6x4  288   32 |  0.20 |    0.590 0.040 |     0.662 |   12.3 | 66 5 3 0 0 0 4 | 20 1
sq352      352   352   352         grid2d  6x4  352   32 |  0.35 |    0.616 0.063 |     0.695 |   12.9 | 69 5 3 0 0 0 4 | 19 1
sq448      448   448   448         grid2d  6x4  448   32 |  0.70 |    0.679 0.066 |     0.725 |    6.8 | 73 6 2 0 0 0 3 | 16 0
sq192      192   192   192         nopack  6x4    0    0 |  0.07 |    0.573 0.042 |     0.590 |    2.9 | 59 5 4 0 0 0 0 | 30 3
sq96        96    96    96         nopack  6x4    0    0 |  0.01 |    0.284 0.026 |     0.427 |   50.5 | 43 3 6 0 0 0 0 | 31 17

all modeled shapes         | count 29 | mean |err| 10.5 % | median |err| 8.7 % | worst 50.5 %
shapes of 0.2 ms and longer | count 25 | mean |err| 8.8 % | median |err| 7.9 % | worst 25.3 %
```

Read the `sd` column first: on this VM the measured efficiency of one shape
moves by 5 to 15% between epochs a few seconds apart, and the calibration
moves with it (`tile_eff` read 0.82 to 0.94 across calibrations of one run).
Four runs of this harness during development gave a median error of 5%, 6%,
9.5% and 8% on the shapes of 0.2 ms and longer, with a run-wide bias of up to
10% in either direction (the run shown reads about 7% fast across the board). The model is at the noise floor of this machine, and the
errors are not concentrated in a kernel family: the prefill rungs, the deep-K
pack-B-only squares, the 2D grid and the GEMV all sit in the same band. The
sub-0.1 ms shapes (sq96, sq128) are launch-jitter territory.

### 6.2 Float32

`/tmp/model --dtype f32`: the same model with 16 lanes and 4-byte elements;
dispatch takes different routes (wider tiles, no-pack up to sq448) and the
model follows them through the trace.

```
mean of the 5 calibrations (the machine the predictions use):
  machine: cores 4 | GHz 2.66 | FMA peak 681 GFLOPS | L2 2.0 MB | L3 260 MB, DRAM share at 1/2, 1 L3: 0.50 0.80 | fork 1.6 us | lag 0.58 0.20 0.14 0.16
    tile_eff 0.877 | call 192 | seq L2/L3/mem 1.47 7.17 14.63 | col L3/mem 6.91 13.06 | row L3/mem 1.00 2.03 | C L3 6.7
    pack L2 6.87 | pack L3 line/hop 12.57 0.0 | pack mem line/hop 8.72 60.7

shape        M     N     K  route         tile   kc   tn |  ms   | eta meas    sd | eta model |   err% | tile loss call A B C pack | lag fork
decode       1 11008  2048           gemv  1x1    0    0 |  1.31 |    0.057 0.003 |     0.050 |  -11.8 | 5 0 0 0 86 0 0 | 9 0
prefill     96 11008  2048         packAB  6x4  256  128 | 11.45 |    0.552 0.081 |     0.555 |    0.5 | 57 8 4 0 0 1 17 | 13 0
sq512      512   512   512         grid2d  6x4  512   64 |  0.56 |    0.659 0.080 |     0.703 |    6.8 | 70 10 2 0 0 0 3 | 14 0
sq1024    1024  1024  1024         pack-B  6x4 1024   64 |  4.42 |    0.691 0.056 |     0.713 |    3.2 | 71 10 1 2 0 1 2 | 13 0
sq2048    2048  2048  2048         pack-B  6x4 2048   64 | 33.71 |    0.720 0.072 |     0.748 |    3.9 | 75 10 1 3 0 1 1 | 10 0
M512-g     512  4096  4096         pack-B  6x4 4096   64 | 41.72 |    0.675 0.099 |     0.605 |  -10.4 | 60 8 0 3 15 0 4 | 9 0
up-m256    256 11008  2048         pack-B  6x4 2048   64 | 25.48 |    0.616 0.044 |     0.665 |    8.0 | 67 9 1 3 0 1 9 | 11 0
up-m512    512 11008  2048         pack-B  6x4 2048   64 | 47.05 |    0.690 0.092 |     0.720 |    4.3 | 72 10 1 3 0 1 5 | 8 0
dn-m512    512  2048 11008         pack-B  6x4 4096   64 | 56.74 |    0.706 0.063 |     0.597 |  -15.4 | 60 8 0 3 17 0 4 | 8 0
sq128      128   128   128         nopack  6x4    0    0 |  0.01 |    0.316 0.035 |     0.441 |   39.6 | 44 6 6 0 0 0 0 | 33 12
sq256      256   256   256         nopack  6x4    0    0 |  0.08 |    0.617 0.048 |     0.601 |   -2.7 | 60 8 4 0 0 0 0 | 26 2
sq384      384   384   384         nopack  6x4    0    0 |  0.24 |    0.677 0.088 |     0.703 |    3.8 | 70 10 3 0 0 0 0 | 16 1
box512     512   128   512         nopack  6x4    0    0 |  0.15 |    0.669 0.103 |     0.677 |    1.2 | 68 9 2 0 0 0 0 | 20 1
oddN       512 11007  2048         pack-B  6x4 2048   64 | 47.05 |    0.696 0.092 |     0.720 |    3.6 | 72 10 1 3 0 1 5 | 8 0
sq300      300   300   300         nopack  6x4    0    0 |  0.12 |    0.547 0.045 |     0.646 |   18.2 | 65 9 3 0 0 0 0 | 22 1
sq320      320   320   320         nopack  6x4    0    0 |  0.14 |    0.631 0.069 |     0.666 |    5.5 | 67 9 3 0 0 0 0 | 20 1
dec-4k       1  4096  4096           gemv  1x1    0    0 |  0.93 |    0.061 0.004 |     0.053 |  -13.0 | 5 0 0 0 84 0 0 | 10 0
pre-192    192 11008  2048         packAB  6x4  256  128 | 21.33 |    0.578 0.101 |     0.596 |    3.1 | 61 9 4 0 0 5 10 | 12 0
pre-48      48 11008  2048         packAB  6x4  256  128 |  6.72 |    0.449 0.053 |     0.473 |    5.4 | 48 7 3 0 0 0 29 | 13 0
sq768      768   768   768         grid2d  6x4  768   64 |  1.83 |    0.792 0.062 |     0.729 |   -8.0 | 73 10 2 0 0 0 3 | 12 0
sq1536    1536  1536  1536         pack-B  6x4 1024   64 | 15.06 |    0.729 0.077 |     0.707 |   -3.1 | 71 10 1 2 0 1 1 | 13 0
wide-1k   1024  8192  1024         pack-B  6x4 1024   64 | 34.71 |    0.692 0.098 |     0.727 |    5.0 | 73 10 1 3 0 1 2 | 10 0
dec-big      1 30000  2048           gemv  1x1    0    0 |  4.32 |    0.036 0.003 |     0.042 |   15.0 | 4 0 0 0 92 0 0 | 3 0
dec-sm       1  2048  2048           gemv  1x1    0    0 |  0.21 |    0.056 0.004 |     0.060 |    7.1 | 6 0 0 0 77 0 0 | 17 1
sq288      288   288   288         nopack  6x4    0    0 |  0.11 |    0.590 0.095 |     0.634 |    7.5 | 63 9 4 0 0 0 0 | 23 1
sq352      352   352   352         nopack  6x4    0    0 |  0.18 |    0.625 0.078 |     0.695 |   11.1 | 69 10 3 0 0 0 0 | 17 1
sq448      448   448   448         nopack  6x4    0    0 |  0.37 |    0.710 0.075 |     0.716 |    0.9 | 72 10 3 0 0 0 0 | 15 0
sq192      192   192   192         nopack  6x4    0    0 |  0.04 |    0.554 0.043 |     0.524 |   -5.5 | 52 7 4 0 0 0 0 | 32 4
sq96        96    96    96         nopack 10x2    0    0 |  0.01 |    0.189 0.016 |     0.364 |   93.3 | 36 5 7 0 0 0 0 | 29 23

all modeled shapes         | count 29 | mean |err| 10.9 % | median |err| 5.5 % | worst 93.3 %
shapes of 0.2 ms and longer | count 20 | mean |err| 6.6 % | median |err| 5.4 % | worst 15.4 %
```

### 6.3 The documented quiet boot (Machine B)

`/tmp/model --preset` predicts the docs/SOL.md standings table from a preset
machine, with nothing timed: the clock and the stream costs come from that
boot's own speed-of-light numbers (FMA 310 GFLOPS, L3 108 GB/s, DRAM
57 GB/s), the pack, C and hop costs are the ones measured on this CPU model,
straggle is zero (the table is a peak over reps) and the L3 is its own. Three
numbers were fitted to the table: `tile_eff` 0.985, `call_cy` 80 and
`row_l3` 0.3.

```
shape        M     N     K  route         tile   kc   tn | model GFLOPS | doc GFLOPS |  err%
decode       1 11008  2048           gemv  1x1    0    0 |           25 |         25 |   0.6
prefill     96 11008  2048         packAB  6x4  256   64 |          226 |        237 |  -4.5
sq512      512   512   512         pack-B  6x4  512   32 |          277 |        285 |  -2.7
sq1024    1024  1024  1024         pack-B  6x4 1024   32 |          288 |        299 |  -3.6
sq2048    2048  2048  2048         pack-B  6x4 2048   32 |          294 |        302 |  -2.6
M512-g     512  4096  4096         pack-B  6x4 2048   32 |          282 |        268 |   5.1
up-m256    256 11008  2048         pack-B  6x4 2048   32 |          267 |        255 |   4.5
up-m512    512 11008  2048         pack-B  6x4 2048   32 |          278 |        277 |   0.4
dn-m512    512  2048 11008         pack-B  6x4 2048   32 |          278 |        282 |  -1.5
sq128      128   128   128         nopack  6x4    0    0 |          255 |        279 |  -8.6
sq256      256   256   256         pack-B  6x4  256   32 |          279 |        270 |   3.4
sq384      384   384   384         pack-B  6x4  384   32 |          278 |        284 |  -2.0
box512     512   128   512         pack-B  6x4  512   32 |          276 |        268 |   2.9
oddN       512 11007  2048         pack-B  6x4 2048   32 |          278 |        275 |   1.1
sq300      300   300   300         grid2d  6x4  300   32 |          279 |        258 |   8.2
sq320      320   320   320         grid2d  6x4  320   32 |          281 |        278 |   1.2

documented shapes | count 16 | mean |err| 3.3 % | median |err| 2.9 % | worst 8.6 %
```

Two rows use the current kernels' documented numbers where the older table
predates them: decode at 25 GFLOPS (SOL.md idea 5) and sq128 at 15 us
(DESIGN.md, the `fork_join` launcher). Fitting three numbers to sixteen leaves
thirteen free comparisons; the median error is 2.9% and the worst is sq128
at 8.6%.

## 7. Limits

- **Sub-0.1 ms shapes** are dominated by launch jitter. The model carries the
  mean of it (fork and straggle at 15 us); single runs scatter by 30% or more.
- **Routes without a trace** (serial, K-split, thin-N, row-dot, widening) are
  reported as not modeled. AMX wall time is not modeled either; only its
  stream law is (section 5).
- **The calibration is noisy on a shared VM.** `tile_eff` moves by 5 to 10%
  between calibrations a second apart. The harness averages the machine over
  its epochs; a single calibration predicts a single run no better than the
  machine holds still.
- **A power-of-two N in GEMV** (row pitch a multiple of the cache way size)
  thrashes L1 and L2 sets. 1 x 32768 x 2048 ran a third slower than the
  model predicts; 1 x 30000 x 2048 is within 12 to 22%, the weakest of the
  GEMV rows (a B of twice the L3 is where the DRAM cost is extrapolated).
- **Narrow dtypes.** The harness calibrates f64 and f32. bf16 and f16 routes
  that compute in f32 are traced with their storage and compute widths, but
  the widening no-pack and K-split f16 routes copy their operands to f32
  first, and that copy has no term in the model yet.
- **Other machines.** `measure_machine` runs anywhere the library builds, with
  the tile the target uses (`MR`, `NR_VECS` parameters; 6x4 on AVX-512). The
  Haswell preset is derived from that box's documented peaks and is
  unvalidated beyond them. A whole-L2 packed tile on a 1 MB L2 was documented
  as a 15 to 17% loss end to end; the model's ramp, measured on a 2 MB L2,
  predicts a larger one.

## 8. Using it

To see where a shape's time goes, read its row of the harness table: the
split columns are shares of the predicted wall time (tile = FMAs at the port
limit, loss = `1 - tile_eff`, then call, A, B, C, pack, lag, fork) and
`share` is the busiest worker's load relative to an even split.

To ask what a change would buy, edit the route and call `predict` again: a
deeper KC, a different TILE_N, source A against packed A. The %SOL column of
`bench/focus.mojo` says how far a shape is from the wall. This model says
which term is in the way.
