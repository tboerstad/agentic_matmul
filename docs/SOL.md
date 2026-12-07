# Speed of light

What this machine can do at best, how the benchmark measures it, and how far
each shape is from it. Every number is specific to the hardware and to the
boot, so `bench/focus.mojo` measures the ceilings again in its own process on
every run (`bench/sol.mojo`). `mojo -I . bench/focus.mojo --sol` prints them
and stops.

## The ceilings

**Compute.** The all-core FMA peak: every core runs 16 independent AVX-512
FMA chains on registers, with no memory traffic. The paper formula uses the
base clock and undershoots:

```
2.3 GHz x 8 doubles x 2 (FMA) x 2 FMA units x 4 cores = 294.4 GFLOPS f64
```

Machine C, seven launches on 2026-12-07: 333 to 428 GFLOPS in f64 (13 to
45% over the paper number) and 785 to 890 in f32. The AMX peak read 8,600 to
12,600 GFLOPS, L3 read 39 to 57 GB/s and DRAM read 36 to 51 GB/s. That spread
between launches is why the benchmark measures them again on every run.

**AMX.** The same idea with `tdpbf16ps` on the tile registers. One
instruction is 16 x 16 x 32 multiply-adds, about 16 times the flops per cycle
of an f32 FMA.

**Memory.** All-core read bandwidth, with every core summing a buffer of its
own. A buffer set that fills three quarters of L3 measures the L3 rate, and
256 MB per core measures DRAM.

## The roofline

No kernel can avoid reading A and B once and writing C once. For an
M x N x K product that traffic is (M·K + K·N + M·N) elements. The bandwidth
limit is the read rate times the flops per byte of that traffic, at the L3
rate when the traffic fits in L3 and at the DRAM rate otherwise. The roofline
is the lower of the compute peak and the bandwidth limit, and the benchmark
tags each shape `compute` or `bw` to say which one binds.

Every focus shape except decode does 10 to 170 flops per byte and is compute
bound. Decode (1 x 11008 x 2048) does 0.25 flops per byte. Its B is 180 MB in
f64, which fits this 504 MB L3, so its roofline is the L3 read rate.

Reading %SOL:

- A compute-bound shape stops short of 100%, because the B copy and the C
  traffic run in series with the arithmetic. How far short depends on the
  host. The two largest squares read 96 and 97% on Machine B (old library)
  and 73 to 80% on Machine C, level with `linalg` on both.
- A bandwidth-bound shape over 100% was served from a warmer cache than the
  roofline assumed. The benchmark loop keeps B in L3 between runs, which a
  real single-pass decode does not get.
- The ceilings are measured once, at the start of the process. On a shared
  VM the machine can slow down afterwards, and then every shape reads low
  together. A ceiling measured in a slow moment does the opposite and lifts
  the whole column, as in the f64 sweep table below. Compare %SOL between
  shapes of one run, and re-run when a whole column looks off.

## Standings

Machine C, 2026-12-07, `mojo -I . bench/focus.mojo` for each dtype: the mean
over 10 epochs of the peak of 12 runs, in GFLOPS and as a share of the
shape's roofline. `bw` marks a roofline set by bandwidth. (AMX) marks a bf16
shape on the tile kernel, whose compute peak is the AMX peak. The ratios to
`linalg` from the same runs are in README.md.

Ceilings of these runs: f64 FMA 428 GFLOPS, L3 49 GB/s, DRAM 43 GB/s. f32
FMA 850, L3 57, DRAM 42. bf16 FMA 785 (it computes in f32), AMX 11,153,
L3 43, DRAM 40.

| Shape | M x N x K | f64 GFLOPS | %SOL | f32 GFLOPS | %SOL | bf16 GFLOPS | %SOL |
|---|---|---|---|---|---|---|---|
| decode | 1 x 11008 x 2048 | 12 | 102 bw | 33 | 118 bw | 71 | 163 bw |
| prefill | 96 x 11008 x 2048 | 224 | 52 compute | 506 | 59 compute | 1675 | 42 bw (AMX) |
| sq512 | 512 x 512 x 512 | 281 | 65 compute | 540 | 63 compute | 2269 | 30 bw (AMX) |
| sq1024 | 1024 x 1024 x 1024 | 315 | 73 compute | 633 | 74 compute | 2807 | 25 compute (AMX) |
| sq2048 | 2048 x 2048 x 2048 | 322 | 75 compute | 681 | 80 compute | 3382 | 30 compute (AMX) |
| M512-g | 512 x 4096 x 4096 | 290 | 67 compute | 615 | 72 compute | 2384 | 21 compute (AMX) |
| up-m256 | 256 x 11008 x 2048 | 265 | 61 compute | 496 | 58 compute | 2493 | 25 bw (AMX) |
| up-m512 | 512 x 11008 x 2048 | 292 | 68 compute | 602 | 70 compute | 2838 | 25 compute (AMX) |
| dn-m512 | 512 x 2048 x 11008 | 296 | 69 compute | 584 | 68 compute | 1799 | 16 compute (AMX) |
| sq128 | 128 x 128 x 128 | 143 | 33 compute | 170 | 19 compute | 474 | 25 bw (AMX) |
| sq256 | 256 x 256 x 256 | 267 | 62 compute | 421 | 49 compute | 1000 | 26 bw (AMX) |
| sq384 | 384 x 384 x 384 | 284 | 66 compute | 483 | 56 compute | 1893 | 33 bw (AMX) |
| box512 | 512 x 128 x 512 | 282 | 65 compute | 501 | 59 compute | 1521 | 40 bw (AMX) |
| oddN | 512 x 11007 x 2048 | 299 | 69 compute | 614 | 72 compute | 2571 | 23 compute (AMX) |
| sq300 | 300 x 300 x 300 | 245 | 57 compute | 486 | 57 compute | 328 | 41 compute |
| sq320 | 320 x 320 x 320 | 262 | 61 compute | 559 | 65 compute | 1207 | 25 bw (AMX) |

The corner shapes, `--set sweep`. Ceilings of these runs: f64 FMA 333, L3 45,
DRAM 48. f32 FMA 890, L3 50, DRAM 44. bf16 FMA 818, AMX 8,583, L3 39,
DRAM 44. The f64 run launched into a slower state (FMA 333 against 428
above), so its compute-bound shares read about a quarter higher than the
first table's would for the same rate.

| Shape | M x N x K | f64 GFLOPS | %SOL | f32 GFLOPS | %SOL | bf16 GFLOPS | %SOL |
|---|---|---|---|---|---|---|---|
| m2-wide | 2 x 11008 x 2048 | 29 | 131 bw | 73 | 146 bw | 114 | 145 bw |
| m4 | 4 x 2048 x 512 | 66 | 146 bw | 111 | 112 bw | 136 | 88 bw |
| m8-wide | 8 x 4096 x 2048 | 87 | 96 bw | 214 | 107 bw | 237 | 76 bw |
| m9-wide | 9 x 4096 x 2048 | 99 | 98 bw | 236 | 105 bw | 238 | 68 bw |
| m32-wide | 32 x 4096 x 2048 | 154 | 46 compute | 310 | 39 bw | 694 | 56 bw (AMX) |
| m64-tall | 64 x 512 x 4096 | 189 | 56 compute | 418 | 47 compute | 971 | 44 bw (AMX) |
| m128-tall | 128 x 512 x 4096 | 225 | 67 compute | 472 | 53 compute | 1456 | 37 bw (AMX) |
| m256-wide | 256 x 4096 x 2048 | 263 | 78 compute | 557 | 62 compute | 2554 | 30 bw (AMX) |
| m257-wide | 257 x 4096 x 2048 | 270 | 81 compute | 607 | 68 compute | 497 | 60 compute |
| m384-tall | 384 x 512 x 4096 | 279 | 83 compute | 627 | 70 compute | 2212 | 27 bw (AMX) |
| thin-n16 | 512 x 16 x 512 | 205 | 120 bw | 300 | 79 bw | 808 | 137 bw (AMX) |
| thin-n48 | 512 x 48 x 512 | 245 | 73 compute | 494 | 55 compute | 1131 | 71 bw (AMX) |
| deep-k | 128 x 32 x 2048 | 245 | 85 bw | 447 | 70 bw | 910 | 91 bw (AMX) |
| ragged | 257 x 575 x 1100 | 264 | 79 compute | 540 | 60 compute | 364 | 44 compute |
| sq192 | 192 x 192 x 192 | 249 | 74 compute | 460 | 51 compute | 1013 | 40 bw (AMX) |
| sq96 | 96 x 96 x 96 | 92 | 27 compute | 177 | 22 bw | 486 | 38 bw (AMX) |
| sq64 | 64 x 64 x 64 | 87 | 35 bw | 164 | 30 bw | 299 | 35 bw (AMX) |
| tiny-odd | 33 x 47 x 51 | 61 | 38 bw | 108 | 30 bw | 90 | 16 bw |

## Where the gaps are

Read from the tables above (Machine C):

1. **The large GEMMs stop at 63 to 80% of the FMA peak, and `linalg` stops
   with them.** 512³ to 2048³ and the 512-row shapes run at 281 to 322
   GFLOPS in f64 and 540 to 681 in f32, and their ratio to `linalg` is 0.97
   to 1.04. On Machine B the old library ran them at 86 to 97% of that
   host's peak, and here it is level with the new one. What holds every
   kernel a quarter under the register-only peak on this host has not been
   measured. A kernel loop over operands that stay in L1 would split it into
   arithmetic and memory traffic.
2. **Prefill, 52% in f64 and 59% in f32.** The B copy runs in series with the
   arithmetic and C is stored once per K panel. On Machine B the copy was
   about 16% of the run. In f64 the old library is 4 to 12% ahead
   (docs/DESIGN.md, known gaps), and MKL read 6 to 9% ahead from another
   process.
3. **17 to 64 rows.** 32 x 4096 x 2048 runs at 46% in f64 and 39% in f32,
   64 x 512 x 4096 at 56% and 47%. The copy of B is spread over few rows,
   and streaming B stops paying at about 32 rows.
4. **Small products.** 64³ to 128³ run at 19 to 35% in f64 and f32. One core
   has a quarter of the all-core peak, and four cores cost a thread wake-up
   of 20 to 300 µs on this host against 6 to 50 µs of work.
5. **Decode is at its roofline** (102 to 163%), because the benchmark loop
   keeps B in L3. Past the roofline the only lever is fewer bytes: bf16
   halves B against f32.
6. **bf16 on the tiles, 16 to 42% of its roofline on the focus shapes.** The
   AMX peak is measured on registers alone, and the kernel loads 1 KB of A
   and B tiles for every `tdpbf16ps`. The large shapes run at 1,700 to 3,400
   GFLOPS, 4 to 8 times `linalg`.
7. **bf16 without AMX.** The fallback computes in f32, so its ceiling is the
   f32 FMA peak, and widening A and B and rounding C cost it a third of the
   f32 rate: 300³ runs at 328 GFLOPS against 486. AVX-512 FP16 or int8
   weights would be different kernels.
8. **Cache sizes are constants** tuned on a 2 MB L2. A machine with a 1 MB L2
   wants shallower panels.
