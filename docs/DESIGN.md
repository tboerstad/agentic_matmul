# Design notes & benchmark rationale

The "why" behind the tuning constants in the `matmul/` package — relocated out of the
source so the kernels read as code. Numbers are peak GFLOPS ratios vs Mojo's
stdlib `linalg.matmul`, measured on the two headline machines:

- **Machine A:** Intel Xeon Skylake 2.80 GHz, 1 MB/core L2
- **Machine B:** Intel Xeon 2.10 GHz, 2 MB/core L2

Both 4 cores, AVX-512, KVM, f64. **Your numbers WILL differ — see `AGENTS.md`.**

See `README.md` for the per-branch dispatch table and the full results.

## `packed_gemm` / `SHARED_A`

By default every worker re-packs the FULL A (all i-panels) per k-panel into its
own buffer: `num_workers` redundant copies. On a wide/tall headline shape A is
small next to the N-sweep, so that redundancy is cheap L3 traffic (measured a
wash; the default keeps it). On a big SQUARE, A is as large as B/C and the 4×
re-pack is a real cost (sq2048: ~134 MB of redundant pack traffic/call).
`SHARED_A` packs A once up front (parallelized over i-panels) into a single
buffer keyed `[i-panel][k][MR]`; it halves the packed-A footprint and removes
the redundant packing. The large-M bands have since moved to pack-B-only (A
read from source); `SHARED_A` remains on the wide-N band for the widened
dtypes (bf16, and f16 without avx512fp16), where the pack also widens A to
f32 once, and on some 16-register routes. See "Wide-N heavy band, second
pass".

## `KU=2` (not 4) on the 6×32 tile

The 6×32 tile holds `MR*NR_VECS = 24` SIMD accumulators, and the comptime
k-unroll keeps `KU*NR_VECS` B-vectors live per step. `KU=2` needs `24 + 8 = 32`
zmm registers — exactly the AVX-512 file — while `KU=4` needs `24 + 16 = 40` and
spills. `KU=2` measured a uniform +2–6% across the heavy-GEMM band, flipping the
Qwen up-proj M≥256, down-proj M=256 and h4k/ffn-up8k M=512 from LOSE to WIN.

## Masked partial-N panel (the old row-by-row tail)

The partial NR-panel and the M-remainder both used to run a row-by-row
`vectorize` tail, sweeping K once per row with only `NR_VECS`-deep ILP — far too
shallow to hide FMA latency. N=11007 (rem=31) ran 0.86 vs linalg while the
multiple-of-NR N=11008 hit parity. Running the full-width register tile
(`masked_microkernel`) and storing only the valid columns keeps any N (odd / not
a multiple of NR) at ~parity, and removed the MR-not-dividing-M tax (e.g. 6×32 at
M=256).

## `_square_ish` TILE_N: the wide-tiles-per-worker cut

The square-ish branch picks between a wide `TILE_N` (8·NELTS, 64) and a fine one
(4·NELTS, 32). The wide tile packs B in fewer, fatter j-tiles (less packed-A
re-reading); the fine tile doubles the j-tile count, which smooths load balance
when each worker owns only a couple of tiles. The cut is the count of wide
j-tiles per worker: take the wide tile only at >= 4 each, else the fine tile.

Measured interleaved A/B (the two tiles plus linalg in one loop, peak/40 ×4) on
the 1 MB/core Skylake:

| Shape | wide tiles/worker | TN32 vs TN64 | tile |
|---|---|---|---|
| sq512 | 2 | TN32 +2–4% (robust) | fine |
| sq1024 | 4 | wash (±2%) | wide |
| sq2048 | 8 | TN64 +1–2% (robust) | wide |

So the >= 4 cut lifts only sq512 (the worst square) onto the fine tile and keeps
the bigger squares, where the wide tile's lower packed-A traffic wins, on wide.
An earlier `>= 2` cut sent sq512 to the wide tile and left that ~2–4% on the
table. Bit-identical either way (same kernel, different TILE_N).

## `nopack_gemm` MR: divide M with no tail

The no-pack small-box kernel splits M into MR-row register-tiled blocks; an M
not divisible by MR leaves a tail block that runs one row at a time (a `1 x NR`
tile), far below the MR-row block's throughput. MR=6 (24 SIMD accumulators, the
deepest ILP that still fits the register file) is best when it divides M
cleanly, but the cache-resident box shapes are mostly multiples of 4 that are
not multiples of 6 (128, 256, 512), so MR=6 leaves a 2-to-4-row tail on each.
MR=4 (16 accumulators, still deep enough to hide FMA latency) divides every
multiple-of-4 box with no tail. The dispatch picks MR=6 when `M % 6 == 0`, else
MR=4.

Measured interleaved peak vs linalg on the 1 MB/core Skylake (the worst small
boxes were the worst shapes in the whole sweep at peak):

| Shape | M%6 | MR=6 | MR=4 | MR |
|---|---|---|---|---|
| sq96 | 0 | 1.13-1.17 | 1.09-1.12 | 6 |
| sq192 | 0 | 1.00 | 0.93-0.94 | 6 |
| sq128 | 2 | 1.00-1.06 | 1.01-1.09 | 4 |
| sq256 | 4 | 0.83-0.89 | 0.89-0.97 | 4 |
| 512x128x512 | 2 | 0.88-0.89 | 0.95-0.97 | 4 |
| 256x128x512 | 4 | 0.95-0.97 | 1.08-1.09 | 4 |
| 512x256x256 | 2 | 0.90-0.91 | 0.91-0.93 | 4 |

(Superseded: the no-pack tail now runs on a tile of the leftover height, so
the route takes MR=6 at every M. See "Small cache-resident boxes" below.)

The `M % 6` rule picks the faster tile in every measured box: MR=6 keeps the
two M%6==0 squares (more ILP, no tail either way), MR=4 lifts the rest by
removing the slow one-row tail. sq256 was the single worst shape in the robust
peak sweep (~0.84); MR=4 brings it to ~0.95. The big-square gap (packed sq512
and up, ~0.93-0.97) is untouched: that residual is algorithmic (it needs
pack/compute overlap or M-blocking), not a tile pick.

## `_box_l2_budget`: the L2/3 no-pack cut

The no-pack route re-reads ALL of B once per MR-row block, so B must stay
L2-resident across the whole M-sweep — which holds only to ~1/3 of L2
(re-measured interleaved A/B vs linalg, Machine B, peak over 50 runs ×3):

| Shape | B size | no-pack | packed | route |
|---|---|---|---|---|
| sq288 | 648 KB | ~0.92–1.00 | ~0.92 | no-pack (admit) |
| sq320 | 800 KB | ~0.64–0.71 | ~0.82–0.86 | PACKED |
| sq352 | 968 KB | ~0.55–0.58 | ~0.77–0.95 | PACKED |
| sq384 | 1.15 MB | ~0.42 | ~0.89–0.92 | PACKED |
| 640×256×512 | 1 MB | 0.47 | 0.86–0.91 | PACKED |
| 512×320×512 | 1.28 MB | 0.46–0.50 | 0.83–0.87 | PACKED |

A previous `(2*L2)/3` ≈ 1.33 MB cut admitted sq320..sq416 + tall boxes to
no-pack, where they were the worst losses in the whole sweep (sq384 0.42); their
earlier no-pack "wins" were on an older Mojo nightly whose linalg was slower and
have since flipped. On the 1 MB Skylake, L2/3 = 341 KB sits below the
compile-time 512 KB tier-1 cut, so that part simply keeps no-pack for B ≤ 512 KB
(sq288/sq320 there already preferred packed).

## Removed: `_square_ish_kc` (the pack-both fallback's L2-adaptive KC)

The square-ish branch once had a *pack-both* fallback for small-N squares (too
few wide j-tiles to fill the cores), and `_square_ish_kc` picked that path's KC
from the detected L2 (KC=1024 from a 1 MB/core L2 up, KC=512 below — a deeper KC
sweeps more of K per C residency, so each L2-resident C micro-tile is loaded and
stored fewer times). That fallback turned out to be the worst code in the suite
on a 2 MB/core part (sq384 0.82, sq300 0.77): its redundant A-pack was pure
overhead. The fallback is now pack-B-only at TileK = min(K, 2048) (see "Small-N
square" above), so the helper and its L2 probe are gone — KC is just the single
C-stored-once panel, the same the wide rungs use.

## `_l2_resident_kc`: a single C-stored-once panel (KC = min(K, 2048))

The large-M **wide-N / tall-K** band (the `_wide_n` / `_tall_k` `m > 192`
branches) takes its KC from `_l2_resident_kc`. This used to size the packed-B tile
(TILE_N x KC) at *half* the per-core L2 (the BLIS rule) — KC=1024 on a 1 MB/core
L2, KC=2048 on a 2 MB/core L2 — and the `_wide_n` `m <= 288` rung was a hardcoded
KC=512. On the current nightly that left the whole band 2-4% behind linalg:

| Shape | M×N×K | old KC | old | KC=2048 |
|---|---|---|---|---|
| up-m256 | 256×11008×2048 | 512 | 0.964 LOSE | 1.001 tie |
| up-m512 | 512×11008×2048 | 1024 | 0.970 LOSE | 0.997 tie |
| odd-N | 512×11007×2048 | 1024 | 0.964 LOSE | 0.996 tie |
| 512×4096×4096 | | 1024 | 0.986 tie | **1.020 WIN** |

(interleaved A/B vs linalg, 8 epochs, peak-of-12, Machine A 1 MB/core L2.)

The fix is the same "C stored once" insight the square-ish branch already uses:
set **KC = min(K, 2048)** — a single k-panel for the benchmark K's (<= 2048), so
each L2-resident C micro-tile is loaded/stored exactly once instead of once per
k-panel. This is also linalg's `calculate_tile_n_k` TileK. The half-L2 KC=1024
swept K in two panels and paid the extra C reload/store per panel; once linalg got
faster across nightlies, that re-traffic was the whole margin. (The README already
noted KC=2048 wins large-M on the 2 MB part for "fewer k-panels, less C re-traffic"
— the same mechanism now reaches the 1 MB part.)

Implemented by sizing the budget from the per-core L2 and **capping at 2048**
(the single-panel depth): 1 MB/core → KC=2048 (was 1024), 2 MB/core → KC=2048
(unchanged, so Machine B is byte-for-byte identical). The `m <= 288` wide rung
folds into the `m > 192` cache-aware branch instead of its hardcoded KC=512.
Bit-identical (`test_dispatch` max_err 0.0). The headline prefill (M=96) is in
the `m <= 192` band (KC=256) and is untouched.

The cap is now **byte-based** (16 KB per packed column), so narrower dtypes
get the same cache footprint the band was tuned at in f64: KC=2048 in f64
(identical values to the old element cap on every branch, by construction)
and KC=4096 in f32. `_prefill_kc` gained the matching 4096 rung. See "Wide-N
heavy band" below for the f32 measurements that motivated it. The L2 term is
sized at **half** the per-core L2 (see "Half-L2 packed-B tile" below): every
f64 pick and every 2 MB/core pick lands on the cap either way, and on the
1 MB/core part the whole-L2 f32 tile it used to allow was a measured 15-17%
cliff.

## Wide-N heavy band: finer TILE_N + byte-based KC cap (the f32 tuning item)

The compute-bound f32 wide-N band (up-proj M >= 256, 512x4096x4096, odd-N) was
the open tuning item: a stable 3-7% loss (up-m512 0.970, M512-g 0.964, oddN
0.961, up-m256 0.945, all interleaved A/B on Machine B, 2 MB/core L2). The
tiles and KC caps were element counts tuned in f64, and f32 paid twice:

1. **Load balance.** The wide TILE_N = 8*NELTS doubles to 128 columns in f32,
   so N=11008 splits into 86 j-tiles, 21.5 per core: a ceildiv(86,4)=22
   makespan where the ideal is 21.5, a ~2-3% straggler tax on every call. The
   f64 sweeps never saw it because 8*NELTS=64 splits the same N into 172
   tiles, 43 per core exactly.
2. **Panel depth.** The KC cap of 2048 *elements* is 16 KB deep per packed
   column in f64 and only 8 KB in f32, so an f32 K=4096 swept in two k-panels
   (and paid the C reload/store per panel) where the byte budget f64 was tuned
   at allows a single C-stored-once panel.

The fix is the same treatment the tall-K heavy band already got: the
`_wide_n m > 192` branch drops to the finer **TILE_N = 4*NELTS** (2x more
j-tiles, tighter makespan, packed-B tile at half the L2 instead of all of it),
and `_l2_resident_kc`'s cap becomes **byte-based** (16 KB per column: KC=2048
f64, KC=4096 f32; the tall-K band passed 8 KB until its second pass retired
the extra cap, see "Tall-K large-M, second pass").
Neither lever alone closes M512-g: KC=4096 at the wide tile is a 2 MB packed-B
tile (the whole L2) and measured *worse* (0.936); at the finer tile it is 1 MB
and wins.

Interleaved A/B vs linalg (6 epochs x peak-of-8, f32, Machine B):

| Shape | M×N×K | old (tn8, cap 2048) | new (tn4, byte cap) |
|---|---|---|---|
| up-m512 | 512×11008×2048 | 0.970 LOSE | 0.999 |
| M512-g | 512×4096×4096 | 0.964 LOSE | 1.001 |
| oddN | 512×11007×2048 | 0.961 | 1.004 |
| up-m256 | 256×11008×2048 | 0.945 LOSE | 0.984 |
| dn-m512 | 512×2048×11008 | 0.958 | 0.977 |

The finer tile was also measured in f64 on the same branch (Machine B): a
tie-or-slight-win (up-m512 1.005 vs 0.996, M512-g 0.997 vs 0.991, up-m256
0.982 vs 0.976), and the f64 KC values are unchanged by construction. Machine
A has not re-measured the finer wide-N tile; the change follows the tall-K
precedent (the same tile narrowing lifted that band on Machine A), and on a
1 MB/core L2 it shrinks the packed-B tile from the whole L2 to half of it. Full bench/focus.mojo (10 epochs, 2-sigma): every f32 wide-N
shape moves to tie (up-m256 1.001, up-m512 1.002, M512-g 0.978, oddN 0.985)
and the f64 set holds (up-m512 1.003, oddN 0.979, M512-g 0.979, all tie).
Bit-identical (`test_dispatch` max_err 0.0). The headline prefill (M=96) is
in the `m <= 192` band and untouched.

## Tall-K large-M: cap KC at 1024, finer TILE_N

The `KC = min(K, 2048)` single-panel pick above is right for **wide-N** (K=2048
*does* fit one panel, so C really is stored once). On **tall K** (down-proj,
K=11008) it backfires, and the down-proj large-M band was the worst residual in the
sweep — `dn-m512` swung as low as 0.708 in a single `bench/sweep.mojo` run and sat at a
noisy 0.90 ± 0.073 mean in `bench/focus.mojo`.

Two things go wrong when KC=2048 meets K=11008:

1. **The "C stored once" benefit is unreachable.** K=11008 needs ⌈11008/2048⌉ = 6
   k-panels no matter what, so C is re-read and re-stored across panels regardless;
   the property that justified KC=2048 on wide-N simply does not hold here.
2. **The M·KC packed-A panel overflows L2.** With M=512, KC=2048 the per-worker
   packed-A panel is 512×2048×8 = 8 MB, far past the 1 MB/core L2. The kernel
   sweeps j-tiles in the inner loop and re-reads that A panel once per j-tile, so an
   8 MB panel re-streams from L3 on every j-tile instead of staying L2-resident.

A smaller KC keeps the A panel closer to L2 and was measured uniformly faster on
tall K, even though it adds k-panels (more C re-traffic) — the A-reuse effect
dominates. The `_tall_k` `m > 256` branch now passes `_l2_resident_kc` an
8 KB per-column cap (KC=1024 in f64, half the default `_wide_n` gets; the cap
argument has since become byte-based, see above), and the whole heavy
band (`m >= 192`) drops to the finer `TILE_N = 4·NELTS` (one NR-panel per j-tile),
which splits N into 2× more j-tiles for a tighter worker makespan and a smaller
packed-B panel. The `192 <= m <= 256` rung keeps KC=512 (it already used a single
L1-resident panel) and only narrows its TILE_N, which retains the K=8192 M≤256 win
while lifting the K=11008 M=256 loss.

Measured interleaved A/B vs linalg, Machine A (1 MB/core L2), down-proj N=2048:

| Shape | M×N×K | old (KC2048, tn8) | new (KC≤1024, tn4) |
|---|---|---|---|
| dn-m256 | 256×2048×11008 | ~0.95 | ~0.97 |
| dn-m384 | 384×2048×11008 | 0.94 | 0.98 |
| dn-m512 | 512×2048×11008 | 0.90 (0.71 tail) | 0.95 |
| ffn-dn8k | 512×2048×8192 | 1.04 | 1.08 |
| dn-k4096 | 512×2048×4096 | 0.97 | 1.01 |

In `bench/focus.mojo` (10 epochs, 2σ) `dn-m512` goes from 0.90 ± 0.073 (a 0.71..0.95
spread that read as a noisy "tie") to **0.956 ± 0.011** (a stable 0.94..0.97 band):
the mean lifts ~5.6% and the catastrophic low-end collapse is gone. Bit-identical
(`test_dispatch` max_err 0.0; KC/TILE_N are codegen-only levers).

A second pass (next section) closed the remaining few percent by dropping the
A-pack from this rung entirely, which also retired the 8 KB KC cap this
section introduced.

## Tall-K large-M, second pass: pack-B-only, KC back to 2048

After the KC-cap fix above, the tall-K `m > 256` band was the last stable
documented f64 loss (`dn-m512` 0.956 ± 0.011). The remaining gap was the
A-pack itself, the same overhead the square-ish branch had already shed: on a
tall K the A matrix is the *dominant* operand (dn-m512's A is 512×11008×8 =
45 MB, past the 33 MB L3), so the SHARED_A pre-pack is a full extra DRAM
sweep (read A, write packed A) before any FLOP runs, and at ~80 ms per call
that sweep is a few percent of the whole GEMM.

The fix routes the rung to the square-ish treatment: **PACK_A=False** (the
micro-kernel reads A from source as strided column broadcasts; the HW
prefetcher handles the MR=6 concurrent row streams) on the same finer
TILE_N=4·NELTS. That also retires the rung's special 8 KB KC cap: the cap
existed to keep the *packed-A* panel near L2, and with no packed panel the
default 16 KB cap (KC=2048 in f64) applies, halving the per-panel C
reload/store traffic. Note the "A panel overflows L2" argument from the first
pass does not return: the unpacked source-A re-read streams from L3 the same
way at either KC, and the deeper panel simply means fewer C round trips.

Interleaved A/B vs linalg (6 epochs × peak-of-8, f64, Machine A), old
(SHARED_A, KC≤1024) → new (pack-B-only, KC≤2048):

| Shape | M×N×K | old | new | new/old |
|---|---|---|---|---|
| dn-m384 | 384×2048×11008 | 0.974 | 1.005 | +3.3% |
| dn-m512 | 512×2048×11008 | 0.968 | 0.995 | +2.8% |
| dn-k4096 | 512×2048×4096 | 0.955 | 0.998 | +4.5% |
| ffn-dn8k | 512×2048×8192 | 1.075 | 1.053 | −2.0% (stays a WIN) |

The same A/B in f32 (old KC=2048 in elements there) is a uniform win with no
give-back: dn-m384 0.974 → 1.016, dn-m512 0.976 → 1.011, ffn-dn8k 0.962 →
1.006, dn-k4096 0.952 → 1.013 (+3.6-6.5%), provided the packed-B tile obeys
the half-L2 rule below.

In full `bench/focus.mojo` (10 epochs, 2σ) `dn-m512` goes **0.956 ± 0.011 LOSE →
1.002 ± 0.006 tie** (dead parity with linalg), and no other f64 shape moves
outside its band. The wide-N band measured a wash under the same treatment
on Machine A (up-m512 0.998×, oddN 0.996×) and kept SHARED_A until a later
box showed a real gap (next section). Bit-identical
(`test_dispatch` max_err 0.0, including tall-K M=257 N=575 K=1100).

## Wide-N heavy band, second pass: pack-B-only

On a 2.30 GHz 4-core AVX-512 Xeon (2 MB/core L2, 504 MB reported L3, KVM)
the f64 wide-N `m > 192` band was the only consistent f64 deficit vs linalg
(M512-g, up-m256, up-m512, oddN at 0.88-0.96 across three 10-epoch runs),
while f32 sat at parity. `cpu_cache` reads this box correctly (L2 2 MB, so
KC=2048 and TILE_N=32 as on Machine B). What the measurements showed:

- KC and TILE_N leave the gap in place. Pack-B-only KC=4096 on M512-g (a single
  1 MB panel) ran 0.969x ± 0.009 vs KC=2048; TILE_N=64 tied TILE_N=32.
- The B pack is 7-13% of a call (single thread: 21 of 288 ms at up-m512, 20
  of 155 ms at up-m256) at the same rate for any TILE_N, and the `SHARED_A`
  pre-pack itself is under 1 ms. Neither explains the gap.
- The micro-kernel is slower on packed A. Compute-only on one core (B
  already packed, paired over 40 reps) took 1.09-1.12x as long on a packed A
  panel as on A read from source at M=512, K=2048 (A is 8 MB and streams
  from L3), and 0.97x at M=48 (A fits L2). The inner loops are the same
  instruction mix (24 FMAs, 4 B loads and 6 broadcasts per K-step), so the
  difference is on the memory side: one contiguous A stream vs MR row
  streams.

So the f64/f32 rung now reads A from source (`SHARED_A=False, PACK_A=False`),
the treatment the square-ish and tall-K heavy bands already use; KC and
TILE_N are unchanged. The widened dtypes keep `SHARED_A`. Paired interleaved
A/B on that box (20 epochs × peak-of-8, new/old per epoch, ± standard
error): f64 M512-g 1.076 ± 0.017, up-m256 1.066 ± 0.013, up-m512 1.082 ±
0.015, oddN 1.078 ± 0.015, which took all four to 1.01-1.04 vs linalg. A
second run, with the box's memory side contended (every shape about 20%
slower), gave 1.042, 1.026, 1.000 and 1.035. f32 (14 epochs) 1.01-1.04, no
loss. Machine A measured this change as a wash (previous section); Machine B
has not re-measured it. Bit-identical (`test_dispatch` max_err 0.0).

## Half-L2 packed-B tile (the f32 KC=4096 cliff)

The first tall-K pack-B-only attempt in f32 regressed 8-14% because
`_l2_resident_kc` sized the packed-B tile (TILE_N × KC) to the *whole*
per-core L2: in f32 the finer tile is 64 columns and the 16 KB cap allows
KC=4096, a 64×4096×4 = 1 MB tile that fills the entire 1 MB L2 and evicts
the A stream and C tiles sweeping through it. The same overflow was latent
in the wide-N SHARED_A band wherever K reaches 4096: an interleaved A/B on
f32 512×4096×4096 measured **0.844 (KC=4096) vs 0.991 (KC=2048)** against
linalg, a 17% cliff, with the K=2048 control shape a dead 0.999 either way.
(The earlier f32 wide-N tuning that picked KC=4096 was measured on Machine
B, where the same 1 MB tile is only *half* the 2 MB L2 and wins; the
byte-based cap carried the byte footprint across machines, but the right
invariant is the *fraction* of L2.)

`_l2_resident_kc` now sizes the L2 term at **half** the per-core L2. Every
f64 pick and every Machine B pick already landed on the 16 KB cap, so those
are unchanged by construction; the only picks that move are the 1 MB/core
f32 K≥4096 ones, off the measured cliff.

## Square-ish: pack-B-only / TileK=K (matching stdlib linalg)

The square-ish branch was the residual loss (sq512 0.80, sq2048 0.93 vs linalg).
emit-asm showed our FMA micro-kernel is byte-identical to linalg's (the same
6x32 / 24-accumulator `vfmadd231pd` nest, no spills), so the gap is entirely in
the orchestration. Reading linalg's open source (`max/kernels/src/linalg/`:
`matmul/cpu/impl.mojo` + `utils.mojo`) pinned down two coupled choices its
`TiledMatmul` makes that ours did not:

1. **It packs only B, never A.** The inner kernel reads A straight from the
   source as strided column broadcasts (the `vbroadcastsd (%r13,%r9)` with the
   `addq %r13` row stride in the asm). On a square A is as large as B, so our
   A-pack was a full M*K copy of pure overhead, and the packed-A buffer competed
   with B and C for L3.
2. **TileK = min(K, 2048)** (`calculate_tile_n_k`, from a 512 KB pack budget /
   kernel_cols=32). For every benchmark square (K <= 2048) that is the *whole* K
   in one panel, so each C micro-tile is swept over all of K and **stored once**,
   versus our KC-panel splitting that re-loaded and re-stored C per panel. TileN
   is then shrunk (128 / 64 / 32 as K = 512 / 1024 / 2048) to keep the packed-B
   tile (TileN x TileK) within the 512 KB budget.

Neither half works alone, which is why the earlier single-lever attempts all
missed (KC sweep = C-once without dropping the A-pack; M-blocking = A-residency
at KC=512; 2D = a tie; each had only one piece). They are also coupled the wrong
way if you keep A-packing: TileK=K with a narrow TileN and a *packed* A explodes
the packed-A re-read (measured 0.43). Dropping the A-pack removes that, because
the unpacked source-A re-read streams from L3 and the HW prefetcher hides it.

Implemented as `PACK_A=False` on `packed_gemm` (skip the A-pack; the micro-kernel
reads A via `load_a_col[MR](a_view.addr(i, pc+step), k)` at row-stride k) at the
narrow TileN = 4*NELTS, KC = min(K, 2048). Interleaved A/B vs the old pack-both
square path: sq512 1.188, sq768 1.141, sq1024 1.118, sq1536 1.117, sq2048 1.065
(all 2-sigma WIN); bit-identical to naive (test_dispatch max_err 0.0). The branch
once stepped TileN by K (128/64/32) to keep the packed-B tile near 512 KB, but the
narrow TileN fits that budget at every K and load-balances better (see "Small-N
square" below), so the rungs collapsed to this one call. The headline
wide/tall/decode shapes never enter square-ish, so they are untouched.

### Small-N square: narrow the TileN so the j-tiles balance the cores

This is the indisputable-win change. The square-ish branch used to step TileN by K
(128 / 64 / 32 as K <= 512 / 1024 / 2048) to keep the packed-B tile near 512 KB.
That was tuned for the big squares (sq512/1024/2048) and quietly mis-served the
small ones. sq384 (K=384) took the K<=1024 rung's TileN=64, which splits N=384
into ceildiv(384,64) = **6 j-tiles across 4 cores** — a [2,2,1,1] distribution
whose makespan is 2 k-sweeps where the ideal is 1.5, so two cores idle through the
last round. Measured that was sq384 0.82, the worst loss in the whole suite (and
sq300 0.77, sq320 0.71 the same way). It looked for a while like a pack-both
fallback bug, but instrumenting the actual route showed sq384 never reached the
fallback at all: rung 2 caught it and handed it the unbalanced TileN=64.

The fix is to stop stepping TileN by K and always use the **narrow TileN = 4*NELTS**
(one NR-panel per j-tile, the finest the N-parallel kernel offers). The makespan of
an N-parallel GEMM is ceildiv(j_tiles, num_workers) k-sweeps, so the finest TileN
maximizes j_tiles and minimizes the rounding waste. sq384 then splits into 12 tiles
(3/core, perfectly balanced). The narrow TileN keeps the packed-B tile within
budget at every K (32 x 2048 x 8 = 512 KB at the KC=2048 cap).

Measured in the full bench/focus.mojo harness (10 epochs, peak-of-12, 2-sigma verdict —
the trustworthy one per AGENTS.md), baseline -> fixed:

| Shape | before | after |
|---|---|---|
| sq384 | 0.828 **LOSE** | 1.007 tie |
| sq512 | 0.962 tie | 0.987 tie |
| sq1024 | 0.974 **LOSE** | 0.983 tie |
| sq2048 | 1.007 tie | 1.008 tie |
| sq256 | 1.007 tie | 1.022 tie |

The worst loss in the suite is gone and nothing in the band regresses (the headline
decode/prefill/box512 wins and the wide/tall shapes are on other code paths and
unmoved). Bit-identical (test_dispatch max_err 0.0); the whole branch collapses
from three K-rungs + a pack-both fallback to one line. Two squares (sq300, sq320)
lift a lot but kept a residual loss: their N gives 10 columns, which 4 cores cannot
split evenly (makespan 3 vs ideal 2.5), a limit no TileN choice removes because the
work unit is a whole column. That residual is fixed next.

### Small-N square residual: 2D parallelism for the uneven column count

The narrow TileN balances the band only when the column count ceildiv(N, NR) is a
multiple of the worker count. sq384 gives 12 columns / 4 cores, sq512/1024/2048 give
16/32/64, all even. sq300 and sq320 give 10 columns: ceildiv(10, 4) = 3 columns on
the busiest core where the balanced ideal is 2.5, a [3, 3, 3, 1] makespan. The
column path parallelizes over N only, so a whole column (every M row of it) belongs
to one core; no TileN choice splits that last round.

`pack_b_only_2d` breaks the column into MR-row blocks, so the unit of work is one
MR x NR C tile and the parallel grid is columns x row_blocks. sq320 becomes 10 x 54
= 540 tiles across 4 cores (135 each, balanced) instead of a 3-column makespan. Each
worker takes a contiguous column-major slice of the grid and packs into a private
[k][NR] buffer the columns its slice touches, reusing it down that column's rows, so
B is still packed about once total (only the columns on a worker boundary get packed
twice) with no global pack barrier and the buffer stays L2-hot. A reads from source
unpacked (PACK_A=False), so there is no packed-A buffer to coordinate across the row
split, and the path is gated to k <= 2048 so each tile is a single C-stored-once
K-panel.

The 2D path costs something real (boundary repacks, more masked tiles), so it is
gated to where it pays: a grid makespan that beats the column makespan by at least
1/8 (ceildiv(columns * row_blocks, workers) vs ceildiv(columns, workers) *
row_blocks). At 10 columns that is a 1/6 cut and the 2D path runs; at 11 columns
only 1/12, and the column path is kept (an interleaved A/B measured 2D a wash-to-
loss there, sq336 0.93). Interleaved A/B vs the column path (12 epochs, peak-of-14):
sq320 1.18, sq300 1.09 (both 2-sigma 2D wins). Full bench/focus.mojo (10 epochs, 2-sigma
verdict), baseline -> fixed:

| Shape | before | after |
|---|---|---|
| sq320 | 0.883 **LOSE** | 1.021 tie (221 -> 261 GFLOPS) |
| sq300 | 1.021 tie | 1.080 **WIN** |

The confident LOSE is gone and nothing else moves (the in-band squares keep the
column path, their column counts being even). Bit-identical (test_dispatch
max_err 0.0).

The same pack-B-only path also took the **big boxes** off the no-pack route. The
small-box branch (`_small_box`, M-parallel no-pack: re-reads all of B per MR-row
block) is right only while B is genuinely small; at the top of its admission
window (B ~ 512 KB) packing B once and reading A unpacked wins, given N splits
into >= num_workers NR-tiles. A pack-B-only/no-pack sweep: sq256 1.14,
512x128x512 1.10, 256x128x512 1.11 (2-sigma WIN at B=512 KB), versus sq192 0.76,
sq128 0.95, sq96 0.82 (no-pack wins below). The cut is B > 384 KB (with the
>= num_workers NR-tile guard); `_small_box` routes those to the same
`_prefill[..., PACK_A=False]` at TileN=4*NELTS, KC=512 (k <= 512 there, so a
single whole-K panel). The small-N squares (sq384/sq300/sq320) take the
square-ish branch's narrow pack-B-only rung (see "Small-N square" above).

## Small-box f32 routing: byte gates vs NR granularity

The small-box admission and route picks are byte-based (`b_bytes = k*n*elem`),
which is right for the L2-residency physics but silently re-routes shapes when
the element type shrinks: an f32 square carries half the bytes of its f64
twin, so squares that in f64 go to `_square_ish` (and its balanced 2D grid)
were landing in `_small_box`'s no-pack / 1D-column routes in f32. Meanwhile
the *granularity* hazards those routes carry scale with `NR = 4*NELTS`, which
**doubles** in f32 (64 lanes). So f32 hit both hazards at once, on shapes the
f64 sweeps never see:

- **sq300 f32** (B = 360 KB, admitted by the 512 KB tier): the no-pack route's
  N-remainder (300 % 64 = 44 columns) runs one row at a time on a single
  accumulator chain, latency-bound at ~1/8 of the register-tile throughput,
  and at 15% of N it dominated the whole GEMM: **0.25 vs linalg** (91 GFLOPS),
  the worst shape in the suite in any dtype.
- **sq320 f32** (B = 400 KB, the pack-B-only branch): ceildiv(320, 64) = 5
  columns across 4 cores on the 1D column path, a [2,1,1,1] makespan:
  **0.73 vs linalg**.

A route A/B (interleaved, peak-of-12, 4 epochs, f32) across the band:

| Shape | B | no-pack | pack-B 1D | pack-B 2D | route |
|---|---|---|---|---|---|
| sq256 | 256 KB | **0.99** | 0.96 | 0.98 | no-pack (keep) |
| sq288 | 324 KB | **0.88** | 0.78 | 0.90 | no-pack (keep) |
| sq300 | 360 KB | 0.25 | 0.85 | **0.95** | 2D |
| sq320 | 400 KB | 1.02 | 0.72 | **1.10** | 2D |
| sq352 | 484 KB | 0.75 | 0.70 | **0.73** | 2D (all ~tie) |
| 512×128×512 | 256 KB | **1.15** | 0.59 | 0.83 | no-pack (keep) |
| 256×128×512 | 256 KB | **1.16** | 0.59 | 1.01 | no-pack (keep) |

Two dispatch changes, both dtype-generic (they fire wherever the arithmetic
says so, it just takes f32's NR=64 to reach them on square-ish shapes):

1. The `_small_box` pack-B-only branch (B > 384 KB) now calls `_square_ish`
   instead of the 1D `_prefill` directly, so its measured makespan gate can
   pick the balanced 2D grid when the column count splits the cores unevenly
   (sq320's 5 columns). For every f64 bench shape the gate resolves to the
   same 1D path and KC rung as before, so f64 routing is unchanged.
2. Shapes whose no-pack N-remainder is at least N/8 (`(n % NR) * 8 >= n`, the
   point where the ~8x-slower row-by-row tail costs more than everything it
   saves) are evicted from no-pack to `_square_ish` too; its masked
   partial-panel microkernel runs the remainder at full register-tile
   throughput. sq288 (remainder 32/288 = 11%) stays no-pack, matching the
   measured wash.

Full `bench/focus.mojo --dtype f32` (10 epochs, 2σ verdict), before → after:

| Shape | before | after |
|---|---|---|
| sq300 | 0.253 ± 0.026 **LOSE** (91 GFLOPS) | 0.934 ± 0.032 (349 GFLOPS, 3.8×) |
| sq320 | 0.728 ± 0.016 **LOSE** (337 GFLOPS) | **1.035 ± 0.014 WIN** (509 GFLOPS) |

Nothing else in the f32 set moves outside its noise band (box512 keeps its
1.07 WIN, sq256 1.05 WIN, the wide-N band's small losses were the separate
f32-tiling item, fixed in "Wide-N heavy band" above), and the f64 set is
unchanged (verified with a full 10-epoch f64 run; `test_dispatch` max_err
0.0). sq300's residual (the 2D grid's masked 44-wide column) is fixed by the
partial-N hot kernel, next section.

## Partial-N panels at full throughput (`partial_n_microkernel`)

`masked_microkernel` handles two leftovers with one loop: M-remainder rows
and partial NR-columns. It is deliberately a cold path (no K-unroll, and the
A gather runs a per-row `mr < rows` guard on every K-step), which is the
right trade for the M-tail: at most MR-1 rows of the whole GEMM. It is the
wrong trade for a partial *column*, because every row block of that column is
masked: an N-not-multiple-of-NR shape runs `ceildiv(m, MR)` masked tiles per
K-panel, and once the remainder column is a real fraction of N the whole GEMM
drops with it.

f32 made this visible. NR doubles to 64 lanes, so sq300 (300 = 4*64 + 44) has
1 of 5 columns masked, 20% of all tiles, and sat at **0.831 +/- 0.006 LOSE**
(interleaved, Machine B) while the remainder-free sq320 ran 1.07 WIN at 44%
more GFLOPS. Tile-shape experiments confirmed the masked column (and nothing
else) was the cliff: a narrower NR=32 grid (12-wide remainder) lifted sq300 to
0.878 while an MR=12/NR=32 tile (same padded-FLOP waste, different shape) sank
to 0.63, so the waste arithmetic could not explain the loss; the per-K-step
masking overhead did.

The fix uses what the pack already guarantees: the packed B panel is
zero-padded to full NR, so when all MR rows are live the K-sweep needs no
masking at all. `partial_n_microkernel` is the same KU-unrolled loop as
`full_microkernel` (same packed/unpacked A addressing), masking only the C
load and store, once per tile instead of once per K-step. `packed_gemm` and
`pack_b_only_2d` route full-rows partial-N tiles there; M-remainder tails
keep the masked kernel (their masked work really is a thin slice).

Full bench/focus.mojo (10 epochs, 2-sigma verdict), before -> after:

| Shape | dtype | before | after |
|---|---|---|---|
| sq300 | f32 | 0.812 +/- 0.043 **LOSE** (395 GFLOPS) | 0.985 +/- 0.049 tie (492 GFLOPS) |
| sq300 | f64 | 0.998 tie (251 GFLOPS) | **1.084 +/- 0.038 WIN** (271 GFLOPS) |
| sq320 | f32 | 1.056 WIN | 1.053 WIN (unchanged, no remainder) |

oddN (remainder 63 of N=11007 in f32, 0.6% of its columns) stays at parity as
before; the kernel matters exactly where the remainder fraction is large.
Bit-identical: same FMA order per element, the zero columns contribute
nothing (`test_dispatch` max_err 0.0 across remainder widths, including the
N=519..575 sweep that exercises every masked-column width on the square-ish
branch).

## Small cache-resident boxes: launcher and leftover tiles

The 0.1-1 ms boxes (sq256..sq512, 512x128x512, sq300, sq320) were split into
launch, pack and compute per worker on the 4-core 2.30 GHz Xeon (timestamps
inside the worker closures). In the best reps a worker computed at the
single-thread rate (f64 ~90 GFLOPS per core, f32 ~170-185), the B pack took
3-8% of a worker's time, and the rest was the launcher: under `parallelize`
the workers started 6-20 us after the call and the caller returned 3-10 us
after the last one finished. Single-thread, the work itself matches MKL's
single-thread dgemm/sgemm within a few % on these shapes, so the gap to MKL
at 4 threads is in launching and joining the workers (MKL keeps its threads
spinning between calls; this package does not spin).

Four changes, all bit-identical:

1. `packed_gemm` launches through `fork_join` (both the worker launch and the
   SHARED_A pre-pack). It was the last driver on `parallelize`.
2. `partial_n_microkernel` runs a tile only as wide as the vectors the live
   columns touch: f64 sq300's 12-wide last column runs 2 of 4 vectors, f32
   sq300's 44-wide one 3 of 4. `pack_b_only_2d` splits its grid by that
   vector work, so the worker owning the narrow column takes more tiles.
3. `masked_microkernel` (the M-remainder tile) runs a tile of exactly the
   leftover height, so a 2-row tail costs 2 rows of FMAs where it cost MR.
4. `nopack_gemm` gives each core ceildiv(M, cores) rows and ends the band on
   a tile of the leftover height, so the small box takes MR=6 at every M
   (the MR=4 fallback of "_nopack_gemm MR" above existed only because the
   tail ran one row at a time). The block helper stays out of line: inlining
   it slowed the ragged-N tail rows of 50x50x50 by about 5%.

Single-core total work (taskset to one CPU, all workers time-sliced, which
isolates the work from the launch), new / old, 10 epochs: f64 sq300 1.046,
sq256 1.015, sq128 1.074, 128x512x256 1.029; f32 sq256 1.088, sq300 1.046,
sq320 1.022; f64 sq384/sq320/box512 and f32 sq512/box512 within 1%.

Paired interleaved A/B on 4 cores vs the previous commit (old/new in one
process, per-epoch peak over 30 reps, mean +/- standard error over 30
epochs; this VM swung 30% in absolute GFLOPS during the session):

| Shape | f64 | f32 |
|---|---|---|
| sq256 | 1.066 +/- 0.023 | 1.053 +/- 0.019 |
| sq384 | 1.075 +/- 0.017 | 0.996 +/- 0.017 |
| 512x128x512 | 1.148 +/- 0.021 | 0.973 +/- 0.024 |
| sq300 | 1.062 +/- 0.026 | 1.070 +/- 0.033 |
| sq320 | 0.998 +/- 0.020 | 0.992 +/- 0.016 |
| sq512 | 1.040 +/- 0.009 | 1.052 +/- 0.014 |

Repeat runs with more reps put f32 512x128x512 at 0.98-1.00 (a tie) and f32
sq320 at 1.00-1.03. The multi-ms shapes (sq1024, sq2048, the up/down
projections, M512-g, oddN, prefill) were ties in both dtypes.

## bf16: keep bf16 storage, compute in f32 (`compute_dtype`)

AVX-512 has no bf16 SIMD FMA and LLVM has nothing to lower one to (the
`avx512_bf16` extension adds only a dot-product instruction, and the Skylake
Machine-A part lacks even that). A `SIMD[bfloat16]` FMA scalarizes into
per-element emulation, so every kernel in the repo ran bf16 at 1-5 GFLOPS,
0.005-0.07x linalg, while linalg itself sat near 200 GFLOPS by computing in
f32. This was SOL.md idea 2: a bug-class loss worth ~60x, fixed by keeping
bf16 storage for A, B and C and running all arithmetic in f32.

Each kernel family widens at the cheapest seam it has:

- **Packed kernels.** The pack stage already touches every element of A and
  B, so `_pack_a_panel` and `_pack_b_slab` cast as they copy and the packed
  panels become f32. The hot K-sweep is then exactly the f32 micro-kernel;
  bf16 appears only at the C boundary, cast once per register-tile load and
  store (a bf16-to-f32 widen is exact, a 16-bit shift; the f32-to-bf16
  narrow is a handful of integer ops, paid once per tile).
- **No-pack kernels** (`nopack_gemm`, `serial_gemm`, and the pack-B-only
  paths' unpacked-A gathers). Widen on load: `load_a_col` and `load_b_row`
  take a cast target, so the B vectors and A broadcast scalars convert in
  registers on the way into the same f32 FMA nest.
- **Decode GEMV.** B still streams in bf16, half the bytes of f32, which is
  the whole point for a bandwidth-bound decode, and widens in registers. The
  accumulator rows move to an f32 staging buffer because accumulating into
  bf16 C directly would round the partial sum to 8 mantissa bits every KU
  steps; each C row is narrowed once when its K-sweep finishes.

Mechanically, `compute_dtype[dtype]()` maps bf16 to f32 and is the identity
for every other dtype. `RegisterTile` is parameterized on the compute dtype
and its C load/store methods are generic over the storage dtype, casting at
the boundary. Every kernel's SIMD geometry (NELTS, and with it NR and
TILE_N) follows the compute dtype, so bf16 inherits f32's tile shapes and
its measured tunables. The byte-based routing gates (`_box_fits_l2`,
`_small_box`, `_l2_resident_kc`) also size in compute-dtype bytes: the
windows were measured where storage and compute match, the packed panels
genuinely occupy f32 bytes in cache, and the no-pack kernels those gates
admit pay a per-load widening tax the windows never priced in. Before that
last piece, bf16 sq320 slid under the storage-byte gate onto the no-pack
path and ran 0.54 vs linalg; routed as f32 (the balanced 2D grid) it is a
1.18 +/- 0.06 WIN over 10 epochs. When storage equals compute every cast
folds away: `test_dispatch` (f64) still reports max_err 0.0 on every
shape.

Numerics: the result differs from a bf16-accumulated one by construction.
The f64-naive-reference check (`tests/test_dtypes.mojo`, which covers every
dispatch route in bf16) measures max_rel about 0.006, which is the single
f32-to-bf16 rounding of C (about 2^-9 relative) on top of f32 accumulation,
against a 0.02 tolerance.

Measured on the Machine-A-class box (2.80 GHz Skylake, 4 cores), bench/focus.mojo
10 epochs, before -> after: decode 2 -> 42 GFLOPS (0.29 -> 3.87 WIN, past
the L3 roofline the harness holds B hot against), prefill 1 -> 216 (0.006 ->
1.22 WIN), up-m512 1 -> 405 (0.005 -> 1.85 WIN), sq2048 1 -> 242 (0.005 ->
1.10 WIN). All 16 shapes land WIN or tie, no losses; the fuller table is in
SOL.md idea 2 (DONE). The f32 ceiling for this part measured ~581 GFLOPS FMA
peak in the same boot, and `bench/focus.mojo` now measures its SOL banner in the
compute dtype so the bf16 %SOL column is a real roofline instead of the
emulated-FMA rate.

## Dead end: x86 M-blocking (GotoBLAS loop 3) for the squares

MC blocking (block M so an MC-tall packed-A block stays L2-resident across a
worker's j-tiles, instead of re-reading the full M x KC panel per j-tile) is the
classic GotoBLAS third loop. Tried on the x86 `packed_gemm` (a comptime-gated BLOCK_M variant that pre-packs
the worker's j-tile B slabs, then sweeps MC-row blocks outside the j-tile loop) it
did not pay. An interleaved A/B blocked-vs-flat (10 epochs, peak-of-12) measured
sq1024 0.973 and sq1536 0.982 (2-sigma LOSE), sq384/sq512/sq768/sq2048 ~1.0 (tie):
a tie-to-slight-loss, never a win. The full M x KC packed-A panel (8 MB on sq2048)
fits the 33 MB L3, and at the ~290 GFLOPS AVX-512 ceiling L3 bandwidth absorbs the
per-j-tile re-read the blocking removes, while pre-packing all the worker's B adds
its own L3 traffic. A separate clean 2D (M-block x N-block) decomposition A/B was
also a dead tie (sq384 1.02, sq2048 0.99). The actual gap was not A-panel reuse
or 2D at all: it was the A-pack overhead + per-panel C reloads, fixed by the
pack-B-only / TileK=K path above (which reads linalg's source rather than guessing
at the structure from the asm).


## AMX bf16: the tdpbf16ps tile kernel (`matmul/amx.mojo`)

SOL.md idea 3. Machine-B-class parts (Granite Rapids) report `amx_tile` +
`amx_bf16`: one `tdpbf16ps` instruction multiplies a 16x32 bf16 tile by a
32x16 bf16 tile (pair-interleaved) into a 16x16 f32 accumulator tile, about
1024 flops/cycle/core against 64 for an AVX-512 f32 FMA. Neither the stdlib
linalg bf16 path (~370 GFLOPS on this part) nor the repo's f32-compute bf16
path (idea 2, ~300-600 GFLOPS) touches the tile units, so the whole ceiling
was unclaimed.

The kernel (`matmul/amx.mojo`) keeps the repo's N-parallel shape: each worker owns a
contiguous range of 32-column j-tiles. Per j-tile it pair-interleaves B into
the VNNI layout (`SIMD.interleave` on two 16-lane bf16 rows emits exactly the
(b[2k][j], b[2k+1][j]) pair row `tdpbf16ps` wants), then sweeps M in 32-row
blocks. Each 32x32 C block is a 2x2 grid of accumulator tiles (tmm0-3) that
stays in TILE REGISTERS across the whole K sweep, so C is written exactly
once and there is no per-K-panel C traffic at all; the K-step loads two A
tiles (straight from the row-major source via `tileloadd`'s strided row
gather, so A is never packed) and two B tiles from the L2-resident packed
panel, then issues four `tdpbf16ps`. The f32 tiles are `tilestored` to a 4 KB
scratch and narrowed to bf16 C once per block.

The tile ops go through `llvm_intrinsic` on LLVM's immediate-tile-register
AMX intrinsics (`llvm.x86.ldtilecfg`, `llvm.x86.tileloadd64`,
`llvm.x86.tdpbf16ps`, `llvm.x86.tilestored64`, `llvm.x86.tilerelease`; the
family clang's `_tile_loadd`-style builtins lower to), with the tile numbers
as comptime parameters so they land as the immediates the intrinsics
require. LLVM's other AMX family (`*.internal`, whose tile values the
register allocator assigns) needs the `x86_amx` IR type, which Mojo cannot
express, so the fixed-register form is the right fit; nothing else in a
worker touches tile state, so fixed tmm numbers are safe. (A first version
used `inlined_assembly` blocks; the intrinsics emit the same instructions at
the same measured throughput, and drop the per-block memory-clobber
barriers.) The whole kernel and its dispatch gate are comptime-gated on
`CompilationTarget.has_intel_amx()`: on a target without the amx-tile
feature the intrinsics are never instantiated (they cannot be
instruction-selected there) and `amx_bf16_usable()` folds to False, so
non-AMX machines compile exactly the old cascade. Using AMX at all also
needs a per-process opt-in from the kernel:
`arch_prctl(ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA)` (one
`external_call["syscall"]`), memoized together with a runtime cpuid re-check
(a binary can run on a different host than it was compiled on) in
`amx_bf16_usable()`. Each worker invocation runs `ldtilecfg` (all 8 tiles 16
rows x 64 bytes, from a 64-byte-aligned config block - ldtilecfg #GPs on an
unaligned one) and `tilerelease` around its j-tile range.

Dispatch gate: bf16 only, above the tiny cutoff, `m % 32 == 0`,
`n % 16 == 0`, `k % 32 == 0` (an n % 32 == 16 trailing panel runs a 2x1 tile
column), and `amx_bf16_usable()`. Everything else - every other dtype, every
non-conforming shape, every non-AMX machine - falls through to the existing
cascade unchanged (`test_dispatch` f64 still max_err 0.0). The gate covers
13 of the 16 bench/focus.mojo shapes, including every headline shape except decode
(M = 1 stays on the GEMV) and the two odd-geometry shapes (oddN, sq300).

Numerics: `tdpbf16ps` accumulates each bf16 pair's f32 products into the f32
tile per pair-step, which is not bit-identical to the AVX-512 path's
sequential f32 FMA over k. `test_dtypes` covers the AMX shapes (plus
the 16-column-tail and single-panel edges) against the naive f64 reference:
max_rel ~0.004, the same single f32-to-bf16 C rounding as the AVX-512 bf16
path, well inside the 0.02 gate.

Measured on the 2.10 GHz Granite Rapids Machine-B-class box (4 cores, 2 MB/core
L2), `bench/focus.mojo --dtype bf16` quick pass, before (f32-compute path) -> after
(AMX):

| Shape | before GFLOPS | after GFLOPS | after/linalg |
|---|---|---|---|
| prefill | ~500 | 1080 | 3.2 |
| sq2048 | ~300 | 2756 | 7.3 |
| sq512 | ~300 | 2431 | 6.5 |
| up-m512 | ~500 | 2052 | 5.7 |
| dn-m512 | ~400 | 2132 | 5.8 |
| M512-g | ~360 | 2123 | 5.9 |

The big squares land at ~28% of the ~9.8 TFLOPS AMX paper peak, inside the
"even 30% is ~3 TFLOPS" band idea 3 predicted (the 10-epoch 2-sigma table
lives in SOL.md idea 3). The wide-N shapes (prefill, up-m256) sit well below
the squares: their per-flop pack/stream traffic is higher, and no AMX-side
tuning (deeper A-tile reuse, pack prefetch) has been tried yet.

### Second pass: any-N gate, and an honest bf16 roofline

Two follow-ups landed after the first pass:

1. **The N-divisibility gate is gone.** The first gate required n % 16 == 0,
   which dropped oddN (512x11007x2048) back to the AVX-512 routes at ~550
   GFLOPS while its N=11008 twin ran ~2000 on the tiles, for one missing
   column. An N remainder is cheap to support exactly, because the kernel
   already owns both sides of the boundary: the VNNI pack (now
   `_pack_vnni_group`, see the third pass below) zero-fills the
   dead columns of a partial trailing panel (the tile FMA runs unmasked and
   the zero columns contribute nothing), and `_amx_store_c_tile` narrows only
   the live columns from the f32 scratch into C. M and K remainders stay
   excluded: those would read past the source A rows (`tileloadd` has no
   masking), so `amx_shape_ok` requires m % 32 == k % 32 == 0 and any n. The
   gate predicate is shared between `matmul_dispatch` and `bench/focus.mojo` so
   the dispatch and the roofline pick can never disagree.

2. **The bf16 %SOL column uses a measured tile-unit ceiling.** The SOL banner
   used to measure only the AVX-512 FMA peak in the compute dtype, so AMX
   shapes read 250-370% of "SOL". `matmul/sol.mojo` now measures the tdpbf16ps peak
   (`amx_bf16_peak_gflops`: four independent tile accumulator chains per
   core, tmm0-3 fed from preloaded tmm4-7, covering the instruction's
   accumulation latency the same way the 16 FMA chains cover the FMA pipes;
   0 when AMX is not usable), `MachineSol` carries it, and `bench/focus.mojo`
   judges a bf16 shape against it exactly when `amx_shape_ok` says the
   dispatch routes it to the tiles.

Honesty note on validation: the session's VM migrated from the Granite
Rapids box to a Skylake-class host (no AMX) between the first pass and this
one, which validated the fallback for real - the repo compiles and runs on
the non-AMX host, `test_dtypes` (including the new partial-N shapes)
passes on the AVX-512 routes, and the bf16 suite still WINs there - but it
means the partial-N tile path and the tdpbf16ps peak have not yet executed
on AMX hardware. The pack/store helpers (the only changed logic; the tile
intrinsics are untouched from the validated first pass) are additionally
checked by a host-side unit test of the VNNI zero-padding and the masked C
narrowing. The first AMX box to run `mojo -I . tests/test_dtypes.mojo` and
`mojo -I . bench/focus.mojo --dtype bf16` confirms both on the tiles; oddN is
expected to move from ~550 GFLOPS to its N=11008 twin's ~2 TFLOPS class.

### Third pass: j-tile groups with a row-outer B pack (1.4-1.7x)

Back on a Granite Rapids box (2.10 GHz, 4 cores, 2 MB/core L2; the second
pass's partial-N path and tdpbf16ps peak both confirmed on the tiles: oddN
runs 1.6 TFLOPS, the measured tile peak is 6.8-10.1 TFLOPS depending on the
boot). The first-pass kernel sat at 11-24% of that peak, with the wide-N
band (prefill 1.08 TFLOPS) far under the squares (2.3-2.4). Two costs
explain the gap, both in the loop structure rather than the tile ops:

1. **The per-j-tile B pack is a strided gather.** A wide B's rows are N x 2
   bytes apart (22 KB for N=11008, more than a 4 KB page), so packing one
   32-column j-tile touched 2048 rows for 64 bytes each: a TLB miss and an
   L3 line fetch per row, for 128 KB of useful data. At M=96 that pack is
   amortized over only three 32-row M blocks, and it dominated prefill.
   (The old pack's prefetch also only ever prefetched even rows, since it
   stepped 16 rows ahead from an even row.)
2. **A is re-streamed per j-tile.** Every j-tile swept the whole A once. For
   the shapes whose A does not fit L2 (sq1024 2 MB, sq2048 8 MB, M512-g
   4 MB, dn-m512 11 MB) that is an L3 read of 2 KB per 64 cycles of tile
   compute per core, about the per-core L3 read bandwidth: the squares were
   L3-bound on A, which is why they stalled at ~24% of the tile peak.

The fix is one restructuring. Each worker walks its j-tile range in
**groups** (`_amx_group_tiles`, since renamed `_amx_geometry`: as many 32-column j-tiles as fit their
packed B in 3/8 of the per-core L2, 6 at K=2048 on a 2 MB L2, 1 at
K=11008). Per group it packs B **row-outer** (`_pack_vnni_group`: one visit
per row pair reads the group's contiguous 6 x 64-byte span, so the TLB miss
and the line fetch are paid once per group), then runs **M blocks outer, the
group's j-tiles inner**, so each 32-row A block is pulled from L3 once per
group and hits L2 for the other five. The tile ops, the 2x2 accumulator
grid, the C-stored-once K sweep and the partial-N handling are unchanged,
and the result is bit-identical to the first-pass kernel (same
accumulation order per C tile).

Interleaved A/B against the first-pass kernel (peak over 10 reps, same
process), group budget swept at 384 KB .. 1.5 MB:

| Shape | ungrouped | 512 KB | **768 KB** | 1 MB | 1.5 MB |
|---|---|---|---|---|---|
| prefill (96x11008x2048) | 1128 | 1.49x | **1.56x** | 1.53x | 1.35x |
| up-m256 | 1850 | 1.39x | **1.42x** | 1.34x | 1.22x |
| up-m512 | 1908 | 1.45x | **1.70x** | 1.68x | 1.41x |
| oddN (512x11007x2048) | 1954 | 1.55x | 1.59x | **1.64x** | 1.39x |
| sq2048 | 2367 | 1.53x | **1.56x** | 1.50x | 1.33x |
| sq1024 | 2536 | 1.20x | **1.20x** | 1.19x | 1.11x |
| M512-g (512x4096x4096) | 1866 | 1.42x | 1.49x | **1.58x** | 1.36x |
| sq512 | 1979 | 1.10x | **1.16x** | 1.14x | 1.12x |
| m32wide (32x11008x2048) | 518 | **1.79x** | 1.71x | 1.52x | 1.44x |
| box512 (512x128x512) | 1663 | 0.90x | 0.90x | 0.99x | 0.98x |

768 KB (3/8 of L2) is best or within noise everywhere: the smaller budgets
give back 5-15% on the large-M band (less A reuse per group), the larger
ones give back 5-20% on the small-M band, where the whole A (384 KB at
prefill) also wants to stay resident next to the group. box512 has 4
j-tiles in total, one per worker, so grouping cannot apply and its 10 µs
runtime swings +/-10% run to run. Splitting the gain: plain grouping with
the old per-panel pack was +22-32% on the large-A shapes and a 4-17% LOSS
on prefill (more L2 pressure, same pack cost); the row-outer pack on top
turned prefill into +48% and added another 10-25% to everything wide.

Two things that did not work, measured in the same harness: software
prefetch of the next K-step's A and B lines into L1 (2 or 4 steps ahead,
32 + 16 prefetches per step) lost 5-25% on every shape, so the hardware
prefetcher already covers the L2-resident streams and the extra
instructions only compete with the tile loads; and group budgets over 1 MB
lose on everything as the group plus A plus the streaming source lines
overflow the 2 MB L2.

The 10-epoch `bench/focus.mojo --dtype bf16` table (2-sigma, mean dispatch
GFLOPS, same boot, before -> after) is in SOL.md idea 3: prefill 1077 ->
1689, up-m512 1712 -> 2867, oddN 1614 -> 2787, sq2048 2347 -> 3342, M512-g
1753 -> 2478, every AMX-routed shape a WIN and none lost outside noise.

### Fourth pass: any M and K, tall-K blocks, a reusable workspace

Measured on a 2.30 GHz AMX box (4 cores, 2 MB/core L2). On this VM
everything outside L2 is slow: a tile stream from "L3" runs at 15% of the
register-only tdpbf16ps rate (L2: 64%, L1: 92%), and the all-core read
bandwidth is ~40 GB/s for L3 and DRAM alike. That makes cache traffic, page
faults and thread wake-ups the costs to hunt, and a phase split of the
kernel (variants that skip the K sweep, the pack, or the C store) confirmed
it. Five changes came out of it, all in `matmul/amx.mojo`:

1. **Any M and K.** The gate used to need m % 32 == k % 32 == 0, so sq300
   or a 1000-cube ran on the AVX-512 f32 route at ~250 GFLOPS next to
   neighbours at 1.5-2.5 TFLOPS. A partial last A block is now copied once
   into a zero-padded 32-row block shared by the workers, the partial last
   K step of each A block is copied into a padded 32x32 block (a 32-lane
   load plus a select, element-wise only for the very last row of A), B
   rows past K pack as zeros, and the C store keeps only the live rows. A
   block with at most 16 live rows skips its lower tiles. The gate is now
   m >= 8 above the tiny cutoff: against the AVX-512 routes the tiles ran
   0.79-0.97x at M = 2..6 and 1.08-2.5x from M = 8 up.
2. **Tall K in 2048-deep blocks.** With one K block the group shrinks as K
   grows (one j-tile at K=11008), so A is re-streamed from L3 per j-tile
   and the pack visits every B row once per j-tile for 64 bytes: on
   dn-m512 the pack was 5.3 ms of 12.9. Past 3 j-tiles per group the K is
   split into 2048-deep blocks, each run over a full 6-tile group and the
   whole M (up to 2048 rows), with the f32 accumulators parked in a scratch
   between K blocks. Running the whole M per K block matters: a 512-row M
   block repacks B four times on a 2048-row shape and is no better than
   the single K block, the 2048-row block wins by 1.3-1.4x.
3. **Reusable workspace** (`matmul/workspace.mojo`). The per-call pack
   buffers (3 MB at K=2048) came back from the allocator as untouched
   pages: ~130 us of page faults per MB, on a GEMM that takes 2.5-5 ms.
   One buffer now lives across calls, guarded by an atomic busy flag with a
   private allocation as the fallback for a concurrent caller. The f64/f32
   packed kernels were tried on the same workspace and measured neutral
   (their GEMMs are 10-100x longer), so they keep their plain allocations.
4. **Pack prefetch over the whole span.** The pack prefetched only the
   first line of the row pair 8 rows ahead, and a group reads 6+ lines per
   row. Prefetching every line of the span 16 rows ahead is +6-30% on
   prefill and +7-10% on up-m512, neutral on the squares.
5. **Serial below m*n*k = 2^23.** One core's tile unit runs ~1 TFLOPS
   here, so sq128 is ~7 us of work against 10-20 us to wake the workers.

Two ideas the earlier passes left open were measured and lose, so they are
closed: **packing A** into contiguous tiles (the copy of A costs more than
the sequential stream returns: 0.77x on sq2048 compute-only, and the
strided `tileloadd` gather from L2 is already within ~10% of a contiguous
L2 stream) and **L1-sized K blocks** (256 deep, one operand L1-resident:
0.68x, because storing and reloading four accumulator tiles every 8 steps
costs more than the residency returns; at 2048 deep the same store/load is
a few percent).

The before/after table (committed kernel and new kernel interleaved in one
process) is in SOL.md idea 3: 1000-cube 8.6x, sq300 3.3x, sq128 2.3x,
dn-m512 1.39x, prefill 1.19x, nothing lost outside noise.

## AMX fp16: the same tile kernel with tdpfp16ps

Granite Rapids adds AMX-FP16: `tdpfp16ps` takes f16 tiles in the same
pair-interleaved layout as `tdpbf16ps` and accumulates in f32 at the same
rate. So f16 reuses `amx_bf16_gemm` unchanged; only the tile FMA
(`_tile_dp[dtype]`) and the machine gate differ. AMX-FP16 is cpuid leaf 7
subleaf 1 EAX bit 21; some hypervisors hide `amx_fp16` from /proc/cpuinfo,
so cpuid is the check (`amx_fp16_usable`). The intrinsic needs the
`amx-fp16` target feature, so on older AMX parts the f16 path compiles out.

The shape gate is stricter than bf16's (`amx_f16_shape_ok`): f16 already
has native AVX-512 FP16 kernels, about twice as fast as the widened bf16
routes, so the tile kernel loses on small work. Same-process A/B against
main on the 4-core 2.30 GHz Granite Rapids VM (new/old, 10 epochs):

| Region | new/old |
|---|---|
| M=8 / M=16 on a 2048-square B | 0.53x / 0.71x (kept on AVX-512) |
| M=48, N=11008, K=256 | 0.77x (kept on AVX-512) |
| K=16 / 32 / 64 on 2048x2048 C | 0.35x / 0.58x / 1.00x (kept) |
| N=64, M>=64 (2 of 4 cores busy) | 0.64-0.72x (kept) |
| M>=64, K>=128, N>=512 or N>=256 with K>=1024, MNK>=2^24 | 1.0-3.6x, no LOSE over 95 shapes |
| sq2048 / up-m512 / dn-m512 / oddN | 2.47x / 2.04x / 2.15x / 1.96x |

Same boot against PyTorch 2.15 (oneDNN `brg_matmul` on `tdpfp16ps`): sq2048
0.99x, up-m512 0.97x, sq1024 0.91x, prefill 0.92x, M512-g and up-m256
0.84-0.85x, dn-m512 1.26x, oddN 1.15x. The small squares (sq256 to sq384,
box512, sq300, sq320) stay on AVX-512 FP16 and trail oneDNN by 1.4-2.2x;
those are the next f16 gap.

(This is the first-pass gate. The second pass below widens it to N >= 128
and MNK >= 2^23, which brings the small squares onto the tile kernel.)

### Second pass: fork_join launch, two workers for small products

The small squares lost to oneDNN because the tile kernel launched its
workers through `parallelize` (5-10 us, as much as the whole sq384 call).
Launching through `fork_join` instead, the kernel called directly against
main's dispatch in one process: sq384 1.52x -> 2.01x, sq320 1.59x -> 2.27x,
sq256 0.86x -> 1.35x, box512 1.16x -> 1.52x, 256x128x256 0.62x -> 1.46x.
Timing the kernel at 1, 2 and 4 workers then showed two workers beating
four by 10-25% from 2^22 to 2^25 (64x512x512: 28 vs 33 us), so products
under 2^25 run on two (`_amx_workers`).

With the cheaper launch the f16 gate widens to M >= 64, K >= 128,
N >= 128 and M*N*K >= 2^23. A re-sweep of 231 shapes put the remaining
losses in the single-core range (0.67-0.81x below 2^23) and at K=64.
Verified on 195 shapes against main, 10 epochs: f16 84 WIN, 0 LOSE,
median 1.49x; bf16 0 LOSE.

### Third pass: a spinning worker pool (`fork_join_spin`)

Back to back on a KVM guest, sq512 bf16 timed anywhere from 77 to 533 us
with identical work. Timestamps inside the kernel showed every worker
starting within 1-2 us, but one worker per call often taking twice as long
as the others on equal work: the call waits for its straggler. A worker
that just woke from idle runs slowly, and oneDNN hides this with OpenMP's
spinning workers. `fork_join_spin` (matmul/fork_join.mojo, since folded into `fork_join`) keeps the AMX
helpers spinning for 0.5 ms after their last item, and the caller claims
items too.

Splitting the work finer (2 or 4 items per thread, claimed dynamically) was
tried on top. It helped the wide-N shapes (up-m256 +15%) and cost the
squares 10-30%, so one item per thread stays.

Measured by alternating separate processes (back-to-back timing as in
bench/competitors.py, the previous kernel and this one interleaved, 4
rounds, median), new/old: sq256 1.43x, box512 1.40x, sq384 1.32x, sq1024
1.31x, sq512 1.27x, sq320 1.19x, sq300 1.16x, the large shapes 1.03-1.08x,
dn-m512 0.99x. Same boot against PyTorch 2.15 / oneDNN bf16: ahead on 14 of
16 focus shapes, sq300 0.96x and prefill 0.99x level.

An in-process A/B (both kernels in one binary, blocks of back-to-back
calls) does not work for this launcher: with two spinning pools in one
process it favored whichever side was labeled new by 1.3-1.9x on identical
code. Judge launcher changes across processes.

The likely cause, found in review: spinning helpers are runtime tasks, so
while they spin they hold the runtime's worker threads, and any other
parallel launch in that 0.5 ms window (a `fork_join`, `parallelize`, the
other pool) queues behind them. With 4 x 20 us items on the 4-core Granite
Rapids VM, a `fork_join` straight after a spin call took 83 us against 28
us once fixed. The fix is a process-wide yield epoch: `release_spin_pools()`
bumps it whenever a helper is live, `fork_join`, the non-AMX parallel
routes of `matmul_dispatch` and every other pool's call invoke it, and idle
helpers of a pool that did not set the latest epoch leave at once. Code
outside this package that starts its own parallel work right after an AMX
matmul should call `release_spin_pools()` first.

### Fourth pass: split M when C rows straddle cache lines

sq300 ran 1.5x slower than sq320 for the same padded tile work. With N
split across workers, the boundary between two workers' columns falls
inside every C row, and when a row is not a whole number of 64-byte lines
(N=300 is 600 bytes) the line across that boundary is written by both
workers in every row. On 4 cores, 320x300x320 took 33-38 us vs 18 us for
320x320x320. `_amx_split_m` gives the workers row blocks instead when the
C rows are misaligned, each worker has at least one A block, and B packs
into a quarter of the L2 (every worker packs all of B in that mode).
Kernel alone: 320x300x320 33 -> 25 us, sq300 45 -> 32 us. With aligned
rows the N split stays ahead (sq320 19 vs 24 us). Alternating processes, 4
rounds: sq300 1.30x, every other focus shape 0.96-1.09x.


### Fifth pass: one spinning pool for every kernel

The spinning launcher became `fork_join` itself, so the packed, no-pack,
GEMV and AMX drivers all share one pool. A helper is compiled for one
closure type, so each job carries a tag for its closure type (the address
of a per-type pool, named by the linkage name of a per-type function), and
a spinning helper that sees a live job of another type leaves at once: its
runtime thread is awake and picks up the new caller's helpers. Calls that
overlap (two user threads) take the plain TaskGroup path.

Alternating separate processes, 4 rounds (bf16 10), against the AMX-only
spin pool: f64 sq128 1.65x, sq300 1.50x, sq320 1.42x, sq256-sq384 and box512
1.20-1.22x; f32 sq128 2.38x, sq300 1.39x, sq256-sq384 and box512 1.23-1.24x;
f16 (AVX-512 FP16 on this host) sq128 1.87x, sq256 1.59x; decode 1.10-1.26x
in bf16/f16; the large shapes 0.98-1.04x in every dtype. Same boot, f32
against MKL and PyTorch: within 0.97-1.12x of the better of the two on every
focus shape but decode (0.90x), and sq128 went from 0.58x to 1.12x.

Merged with the third-pass review (stand-down): `release_spin_pools()` and
the yield epoch now live in the shared pool, and helpers are capped at one
per other core. `matmul_dispatch` no longer calls it, since all its routes
go through `fork_join`, where a job of another closure type already sends
spinners away and one of the same type reuses them; releasing there threw
away that reuse. A helper now takes its epoch when it is spawned, not when
it starts: a helper that started late used to miss the release and spin
the full 0.5 ms (a 4 x 20 us `parallelize` right after a pool call: 553 us
without release, 79 us with it).

Found in that merge: under the JIT (`mojo file.mojo`) any script that
ended within 0.5 ms of a threaded matmul segfaulted at exit,
examples/demo.mojo included. When `main` returns, the driver unmaps the
JIT code while the runtime threads still run it, and a spinning or
not-yet-started helper then jumps into unmapped memory. So under the JIT
`fork_join` always takes the plain path, which waits for its tasks; compiled
binaries (`mojo build`) and shared libraries keep the pool. The launcher
detects the JIT with `dladdr`, which finds no loaded object for JIT memory.
Benchmark the pool with built binaries: `mojo file.mojo` measures the plain
launcher.

### Sixth pass: sticky items

Until now any thread could claim any item, so a given worker index landed on
a different core from one call to the next, and its packed B panel and C slab
sat in another core's L2 (both Fable consults on the f32 sq384 gap named
this). Now the caller takes item 0 first and helper h takes item h first,
both through a per-job claim mask tagged with the job's generation, and then
everyone falls back to the shared counter. Over 6 alternating rounds against
PR 120: f32 sq128/sq256/sq320 1.07-1.08x and decode 1.07x; f64
sq256/sq320 1.07x; bf16 sq384 and sq512 1.11x, box512 1.23x; f16 sq256
1.13x. Every other shape reads 0.96-1.04x. bf16 sq128, which runs
serially, is bimodal on this VM (~670 or ~870 in either build).

Two things measured on the way that did not ship:

* f32 decode trails MKL only when B (90 MB) stays resident in the 260 MB
  L3 between calls, as in the benchmark. Rotating four copies of B so it
  streams from DRAM, as a real model's weights do, we lead or tie: f32
  37-38 vs MKL 34-38 GFLOPS, f64 15 vs 14. Dropping the GEMV's software
  prefetch wins 7-10% hot, but loses 10% (f32) and 24% (bf16) cold, so it
  stays.
* `madvise(MADV_HUGEPAGE)` for Matrix buffers of 4 MB and up: +2-5% on
  the large shapes and +7% on cold f32 decode, but -4% on hot bf16 decode
  over 12 rounds, so it is left out for now.

### Seventh pass: bf16 AMX on every core from 2^22

The two-worker band (2^23 to 2^25) and the serial cut at 2^23 dated from
before the spin pool, when waking four workers cost more than the tile work
of a small shape. With the pool and sticky items, four workers beat two and
serial on every bf16 shape tried from 2^22 up (separate alternating
processes, 4-core Emerald Rapids): over two workers, sq300 1.35x, sq256
1.43x, 64x512x512 1.84x, and 96x384x384 1.59x; over serial, sq160 1.37x,
128x128x256 1.71x, and 32x512x256 2.96x. Serial still wins below 2^22: a
144-cube measured 0.92x with four workers, sq128 0.70x. In the full bench
against PR 121: sq300 1.34x, sq320 1.28x, sq256 1.05x, and every other shape
0.97-1.07x. sq300 had been the largest bf16 loss to MKL (0.86x). f16 keeps
the old rule, because this host has no AMX-FP16 to re-measure it.

In review, 128x128x256 (exactly 2^22) read 0.83x with four workers over 20
rounds on the same host type, against 1.71x here. Those shapes ran serially
before this pass, so the bf16 cut now includes 2^22. A first f16 result from
review turned out to come from a host without AMX-FP16 (so it measured the
AVX-512 FP16 path), and f16 keeps its old rule until an AMX-FP16 host
re-measures it.

### Ragged-N tail on the register tile

A wider sweep against MKL and PyTorch (odd sizes and thin shapes off the
focus set) found the no-pack paths' N remainder (n % NR columns) running one
C row at a time with a single accumulator chain, plus scalar lanes for the
last partial vector. A thin, ragged N spent nearly all its time there: f32
3000x30x3000 ran 13 GFLOPS against MKL's 421. 100-cube and 200-cube f32
(serial and small-box routes) lost 0.35-0.69x to PyTorch for the same
reason. The remainder now runs on the same R-row register tile as the full
columns, loading B through a lane mask, out of line so the full-tile loop
compiles as before. The per-element K order is unchanged, so results are
bit-identical. Sweep numbers (f32 GFLOPS, before -> after): 3000x30x3000
13 -> 276-291, 200-cube 113-134 -> 331-332, 100-cube 78-99 -> 192-277. The
focus shapes read 1.00-1.15x over 16 alternating rounds, on a noisy host.

### bf16 AMX: split M when N is narrow

Same sweep: bf16 4096x64x512 ran 889-1180 GFLOPS against PyTorch's 3191.
With N = 64 the N split hands each of four workers one 16-column j-tile, so
every A tile a worker loads feeds a single tile multiply. Splitting M gives
each worker every j-tile on a quarter of the rows, so it reuses each A
tile across all of them. bf16 now splits M with at least four 32-row blocks
per worker when there are fewer than four j-tiles per worker (any K), or
fewer than eight when M >= 2N and the packed B fits half the L2. Measured
in alternating processes: 4096x64x512 3.0-3.5x (now 3268-3778, ahead of
PyTorch), 2048x32x1024 3.9x, 4096x256x256 2.1x, 2048x64x11008 1.9x,
2048x384x512 1.5x, 1024x320x1024 1.2-1.3x. Squares stayed on the N split
(sq384 0.84x and sq192 0.90x on M) and the focus set read level. f16 keeps
the old rule until an AMX-FP16 host measures it.

## Dead end: the prefill-band C-traffic and pack-overlap ideas (SOL.md idea 4)

Idea 4 proposed taking prefill (96x11008x2048, the m <= 192 wide-N rung:
KC=256, TILE_N=8*NELTS, per-worker A pack) from 76% toward 90% of SOL via (a)
a single C-stored-once k-panel with pack-B-only, like the m > 192 bands, and
(b) pack/compute overlap. Both halves were measured on the Machine-B-class
box (interleaved A/B, 4-6 epochs x peak-of-6, f64, M=96/192/64 all in-band)
and neither pays. Every number below is vs the current rung on the same run.

The C-traffic half (a) is refuted directly:

| Variant | M=96 | M=192 | M=64 |
|---|---|---|---|
| KC=2048 tn4 pack-B-only (the prescription) | 0.83 | 0.93 | 0.81 |
| KC=2048 tn8 pack-B-only | 0.85 | 0.93 | 0.82 |
| KC=2048 tn4 SHARED_A | 0.82 | 0.88 | 0.77 |
| KC=512 tn8 (packed A) | 0.97 | 0.97 | 1.00 |
| KC=128 tn8 | 0.91 | 0.93 | 0.93 |
| TILE_N=4*NELTS at KC=256 | 0.95 | 0.97 | 0.93 |
| TILE_N=16*NELTS at KC=256 | 0.98 | 0.97 | 0.97 |
| pack-B-only at KC=256 | 0.96 | 0.96 | 0.95 |
| j-tile-outer loop order (C tile stays L2-hot), SHARED_A | 0.93 | 0.94 | 0.91 |
| linalg (its own TileK=K design) | 0.80 | 0.89 | 0.80 |

The deep C-stored-once panel that wins at m > 192 loses here because at small
M the panel geometry breaks L2 residency: the per-worker working set that
must stay resident is the packed A panel PLUS the B slab PLUS the C tile, and
at M <= 192 the KC=256 combination (196 KB A panel + 128 KB slab) is the only
one that keeps everything hot. Reading B in place instead of packing
(a `b_k_step` variant of the microkernel) is catastrophic - 0.73 at KC=256,
0.22 at KC=2048 - the strided (row-stride-apart) B loads stall the FMA loop;
packing is what makes the K-sweep contiguous, and it is mandatory.

The overlap half (b) is bounded by a phase-split measurement (DO_PACK /
DO_COMPUTE variants of the same kernel, same run): at M=96 the B pack alone
is 16% of runtime (10% at M=192, 19% at M=64 - the pack cost per B byte is
constant while flops per B byte scale with M, which is exactly the band's
%SOL gradient), compute-only reaches 285 GFLOPS = 92% of the 310 GFLOPS
measured FMA peak, and pack + compute sum to ~95% of the total: the phases
are strictly serialized. The pack itself runs at ~59 GB/s aggregate read
(~15 GB/s/core against the ~27 GB/s/core measured L3 ceiling, i.e. about
what a read+write copy can do per core), so it is at its own throughput
floor: full-row software prefetch in `_pack_b_slab` at 2/4/8/16-row
distances is a wash. Prefetching the NEXT slab in small bursts between
microkernel sweeps (so the later pack would hit L2) LOSES 2-5% at every
prefetch locality (t0/t1/t2) - the burst's fills contend with the sweep's
own L2 traffic, and compute has no memory slack to hide them.

Consequence: with this kernel architecture the prefill band's ceiling is not
the FMA peak but the serialized pack+compute model, 1/(1/1407 + 1/285) ~ 237
GFLOPS at M=96 on the boot measured (pack-only "1407 GFLOPS-equivalent"
time), and the rung was measured at 226-230 = 95-97% OF THAT MODEL. The
~76%-of-SOL standing is structural: closing it needs a second memory agent
per core (SMT or a dedicated pack thread) or a fundamentally different B
handling, not tile tuning. The rung keeps KC=256 / TILE_N=8*NELTS /
per-worker A pack unchanged.

## SOL.md idea 5 note: decode re-measured at the L3 roofline

The decode GEMV was re-measured on the Machine-B-class box (interleaved A/B,
6 epochs x peak-of-10, f64): 25 GFLOPS = ~101 GB/s effective, ~94% of the
same-process measured 108 GB/s L3 read ceiling and above the MKL 24.7 the
idea cited; the 18 GFLOPS / 72 GB/s figure in SOL.md was that boot's, not a
kernel property. The idea's specific suggestions all measured worse or flat:
2 workers 0.50, 3 workers 0.76 (the j-parallelism does NOT self-interfere;
fewer cores just leave read bandwidth idle), KU=16 0.97, doubled prefetch
distance 0.98, KU=4 0.98. The kernel is at the wall this boot; the remaining
open item from idea 5 is the harness-honesty half (a cold-B benchmark
variant), plus fewer-byte formats (f16/bf16/int8 weights).

## 16-register x86 (AVX2), f16 widening without avx512fp16, and GEMV/pack polish

Measured on a 2-core 2.30 GHz Intel Xeon Haswell-EP VM (KVM, 32 KiB L1d,
256 KiB/core L2, 45 MiB shared L3, AVX2 + FMA + F16C, without AVX-512F, AMX,
or AVX512-FP16).

Five changes bring 16-register x86 and F16C targets up to speed. The dispatch
routes (item 4) are gated on `_IS_16_REG`, so the 32-register tile picks stay
as they were. Items 2, 3 and 5 are ungated and reach other targets too; "Reach
beyond 16-register x86" below lists what changes there and how it measured.

1. `matmul/sol.mojo` (`_CHAINS = 10` on 16-register x86): 16 independent
   accumulators plus two loop multipliers exceed 16 YMM registers and spilled
   to the stack, under-reporting AVX2 FMA peaks at 46 GFLOPS (`f64`) and
   92 GFLOPS (`f32`). Using 10 accumulator chains compiles with zero spills
   while saturating dual 5-cycle FMA pipes, raising the measured ceiling to the
   true 73-81 GFLOPS (`f64`) and 145-165 GFLOPS (`f32`).
2. `matmul/microkernel.mojo` (`compute_dtype` for `float16`): LLVM scalarizes
   `float16` FMA on x86 targets lacking `avx512fp16` (~0.23 GFLOPS on AVX2).
   `compute_dtype` now returns `DType.float32` for `DType.float16` when
   `CompilationTarget.is_x86() and not CompilationTarget._has_feature["avx512fp16"]()`,
   preserving native `avx512fp16` arithmetic on Sapphire Rapids and newer parts
   (verified with `--emit=llvm` on `skylake-avx512` and `sapphirerapids`).
   `tests/test_dtypes.mojo` adds 21 `float16` cases covering every dispatch
   route. Against the naive `f64` reference the f32-computed path reads
   `max_rel <= 0.0008`; native `avx512fp16` accumulation rounds the
   running sum at every K-step and reads up to 0.006, inside the 0.01
   tolerance.
3. `matmul/gemv.mojo`: `_decode_fma_chunk` steps `vectorize[VEC_W, unroll_factor=UNROLL]`
   by one 64-byte cache line (`VEC_W = max(LINE_ELEMS, NELTS)`,
   `UNROLL = max(1, (4 * NELTS) // VEC_W)`), issuing one prefetch per cache line
   on narrow types. `decode_gemv` sub-blocks worker column chunks to 16 KiB
   when `chunk * C_ELEM > 24576` so C accumulators stay L1d-hot across K.
4. `matmul/dispatch.mojo` (`_IS_16_REG` dispatch routes): 24-accumulator `6x4`
   tiles emitted 78 stack spills per 48 FMAs on 16-register AVX2. Dispatch now
   selects zero-spill 12-accumulator tiles on `_IS_16_REG` (`_prefill_16` with
   `4 x 3*NELTS` and `KU=4`, `_small_batch` with `MR x 2*NELTS` and `KU=4`,
   `_thin_n` with `6x1` / `6x2`, `pack_b_only_2d` `4x3k4` for `f64` and `6x2k4`
   for `f32` (the wide-N small box keeps `4x3k4` in both, see "Tile checks"
   below), and `SHARED_A=True` for widened small boxes and squares).
   `_box_fits_l2` also checks `_box_l2_budget()` directly on `_IS_16_REG` so
   256 KiB L2 CPUs bypass the fixed 512 KiB gate.
5. `matmul/packed.mojo`: `packed_gemm` (sizing buffers with `kc_eff = min(KC, k)`)
   and `pack_b_only_2d` allocate via reusable `Scratch` workspaces from
   `matmul/workspace.mojo`, and `_pack_a_panel` vectorizes `float16 -> float32`
   conversion in 8-wide chunks so LLVM emits vector `vcvtph2ps` instead of
   scalar conversions (same-process A/B in "Tile checks" below: 1.41x on
   `f16 box512`, 1.10x on `f16 sq512`). The workspace keeps at most 64 MiB
   between calls (`_MAX_KEPT_BYTES`). The largest pack on the benchmark shapes
   is about 23 MB, so they all reuse it; a larger pack (the shared copy of a
   big A) is allocated and freed per call, so one huge GEMM cannot pin its
   scratch for the rest of the process.

Authoritative 10-epoch x peak-of-12 `bench/focus.mojo` standings on the
2-core 2.30 GHz Haswell-EP AVX2 VM (SOL FMA peaks: `f64` 81 GFLOPS,
`f32` 164 GFLOPS, `bf16` 165 GFLOPS, `f16` 164 GFLOPS; all 64 shape-dtype
benchmarks yield **55 WIN, 9 tie, 0 LOSE**):

| Shape | f64 (disp / ratio / %SOL) | f32 (disp / ratio / %SOL) | bf16 (disp / ratio / %SOL) | f16 (disp / ratio / %SOL) |
|---|---|---|---|---|
| decode | 5 / 3.468 WIN / 116% bw | 12 / 3.476 WIN / 117% bw | 26 / 6.060 WIN / 87% bw | 26 / 3.832 WIN / 77% bw |
| prefill | 57 / 1.275 WIN / 70% | 118 / 1.175 WIN / 71% | 109 / 2.531 WIN / 65% | 126 / 1.575 WIN / 77% |
| sq512 | 68 / 1.014 tie / 83% | 144 / 1.010 tie / 87% | 115 / 2.585 WIN / 69% | 133 / 1.496 WIN / 81% |
| sq1024 | 69 / 1.027 WIN / 85% | 142 / 1.009 tie / 86% | 128 / 2.803 WIN / 77% | 136 / 1.523 WIN / 82% |
| sq2048 | 66 / 1.126 WIN / 81% | 142 / 1.030 WIN / 86% | 129 / 2.744 WIN / 78% | 132 / 1.464 WIN / 80% |
| M512-g | 66 / 1.048 WIN / 80% | 138 / 1.043 WIN / 83% | 134 / 2.898 WIN / 81% | 136 / 1.577 WIN / 82% |
| up-m256 | 60 / 1.050 WIN / 74% | 129 / 1.035 WIN / 78% | 127 / 2.759 WIN / 76% | 133 / 1.537 WIN / 81% |
| up-m512 | 66 / 1.045 WIN / 80% | 139 / 1.034 WIN / 84% | 136 / 2.895 WIN / 82% | 139 / 1.579 WIN / 84% |
| dn-m512 | 68 / 1.050 WIN / 83% | 138 / 1.026 WIN / 84% | 133 / 2.802 WIN / 80% | 132 / 1.522 WIN / 80% |
| sq128 | 56 / 1.113 WIN / 68% | 102 / 1.118 WIN / 62% | 48 / 1.686 WIN / 29% | 69 / 1.132 WIN / 42% |
| sq256 | 70 / 1.039 tie / 86% | 143 / 1.043 WIN / 87% | 85 / 2.581 WIN / 51% | 120 / 1.609 WIN / 73% |
| sq384 | 71 / 1.008 tie / 87% | 150 / 1.065 WIN / 91% | 110 / 2.462 WIN / 66% | 129 / 1.424 WIN / 78% |
| box512 | 69 / 0.988 tie / 84% | 139 / 1.015 tie / 84% | 99 / 2.653 WIN / 59% | 117 / 1.522 WIN / 71% |
| oddN | 66 / 1.048 WIN / 80% | 138 / 1.035 WIN / 83% | 135 / 2.887 WIN / 81% | 140 / 1.585 WIN / 85% |
| sq300 | 72 / 1.080 WIN / 89% | 140 / 1.085 WIN / 85% | 94 / 2.815 WIN / 57% | 118 / 1.710 WIN / 72% |
| sq320 | 69 / 1.007 tie / 84% | 143 / 1.095 tie / 87% | 100 / 2.841 WIN / 60% | 127 / 1.694 WIN / 77% |

### Reach beyond 16-register x86

Items 2, 3 and 5 carry no `_IS_16_REG` gate, so they change other targets too:

- The f16 widening (item 2) applies to every x86 target without `avx512fp16`.
  That includes the AVX-512 parts before Sapphire Rapids, where f16 now runs
  the f32 kernels on the 32-register tiles. `tests/test_basic.mojo`,
  `tests/test_dispatch.mojo` and `tests/test_dtypes.mojo` pass on a
  `--target-cpu skylake-avx512` build. Its throughput on those parts is
  unmeasured.
- The GEMV step (item 3) is one cache line of the storage dtype. On AVX-512
  that changes bf16 decode (and f16 decode without FP16) from 16 elements at
  unroll 4 to 32 elements at unroll 2. f64, f32 and native f16 keep their
  step, because a full vector already spans one cache line. On NEON every
  dtype changes (f64 steps 8 elements at unroll 1, where it stepped 2 at
  unroll 4). The 16 KiB sub-blocking applies on every target once a worker's
  C chunk passes 24 KiB.
- The `Scratch` workspace (item 5) serves `packed_gemm` and `pack_b_only_2d`
  on every target.

Same-process A/B of this branch against the previous kernels (`main` before
this work), both compiled into one binary and interleaved, 10 epochs x
peak-of-12, on a 4-core Intel Xeon @ 2.10 GHz KVM guest (AVX-512 with FP16 and
AMX, native build). The ratio is previous time / new time, so above 1.0 the
new kernels are faster. Outputs are bit-identical on all 16 shapes
(max |new - previous| = 0.0):

| Shape | dtype | M x N x K | new / previous | Verdict |
|---|---|---|---|---|
| decode | bf16 | 1 x 11008 x 2048 | 0.981 +/- 0.017 | tie |
| decode, odd N | bf16 | 1 x 11007 x 2048 | 1.005 +/- 0.031 | tie |
| decode, wide | bf16 | 1 x 32768 x 1024 | 1.178 +/- 0.092 | tie |
| decode | f64 | 1 x 11008 x 2048 | 0.992 +/- 0.054 | tie |
| decode | f64 | 1 x 16384 x 2048 | 1.020 +/- 0.021 | tie |
| decode, wide | f64 | 1 x 32768 x 1024 | 1.023 +/- 0.012 | tie |
| decode | f32 | 1 x 11008 x 2048 | 0.982 +/- 0.033 | tie |
| decode, wide | f32 | 1 x 32768 x 1024 | 1.003 +/- 0.022 | tie |
| decode | f16 | 1 x 11008 x 2048 | 0.981 +/- 0.037 | tie |
| small batch | f64 | 4 x 11008 x 2048 | 0.998 +/- 0.018 | tie |
| prefill | f64 | 96 x 11008 x 2048 | 1.015 +/- 0.043 | tie |
| sq512 | f64 | 512 x 512 x 512 | 1.008 +/- 0.025 | tie |
| sq300 | f32 | 300 x 300 x 300 | 1.003 +/- 0.011 | tie |
| up-m512 | f64 | 512 x 11008 x 2048 | 1.017 +/- 0.119 | tie |
| prefill | f16 | 96 x 11008 x 2048 | 0.986 +/- 0.028 | tie |
| sq512 | f16 | 512 x 512 x 512 | 1.014 +/- 0.019 | tie |

All 16 shapes tie at 2 sigma, so the ungated changes cost nothing measurable
on this machine. The wide bf16 decode is the one shape the new GEMV step
visibly moves (1.18 here, and 1.21 +/- 0.05 in an earlier run of the same
A/B). This host has `avx512fp16`, so its f16 rows run native f16 arithmetic
and cover the workspace and GEMV changes only. NEON is unbuilt and
unmeasured.

### Tile checks on an AVX2 build

The standings above cannot exercise every 16-register pick. Two core-scaled
TILE_N rungs need more than 2 cores, and every focus shape has M % 4 == 0, so
the 4-row tile's M tail never runs. These picks were checked with a
same-process A/B (two kernels interleaved, 10 epochs x peak-of-12, ratio mean
+/- stdev, 2-sigma verdict), built with `--target-cpu haswell` and run on a
4-core Intel Xeon @ 2.10 GHz KVM guest (AVX-512 capable, 48 KiB L1d,
2 MiB/core L2, 260 MiB L3). The build uses the same 16 YMM registers as the
Haswell VM. The core count and cache sizes differ, so the verdicts check the
tile logic, and absolute GFLOPS on a Haswell part will differ.

Wide-N small box in f32 (`_wide_n`, K*N <= 2^20). The other 2D-grid routes
pick `6x2` for f32; this one ships `4x3` for f64 and f32 alike:

| Shape (M x N x K) | 6x2 / 4x3 | Verdict for 6x2 |
|---|---|---|
| 64 x 1024 x 512 | 0.938 +/- 0.099 | tie |
| 128 x 1024 x 1024 | 0.923 +/- 0.043 | tie |
| 200 x 700 x 512 | 0.968 +/- 0.060 | tie |
| 96 x 2048 x 512 | 1.004 +/- 0.055 | tie |
| 7 x 2048 x 512 | 0.759 +/- 0.029 | LOSE |

Small box with K > 2048 (`_small_box` on a 2 MiB L2, where the L2/3 budget
admits K up to about 2600 at a narrow N). The shipped 2D grid against the
narrow packed tile these shapes would otherwise take:

| Shape (M x N x K) | dtype | 2D grid / narrow packed | Verdict |
|---|---|---|---|
| 128 x 40 x 2100 | f64 | 1.773 +/- 0.322 | WIN |
| 256 x 36 x 2400 | f64 | 2.421 +/- 0.547 | WIN |
| 128 x 80 x 2100 | f32 | 2.500 +/- 0.081 | WIN |
| 256 x 70 x 2400 | f32 | 2.532 +/- 0.232 | WIN |

So this route calls `pack_b_only_2d` at any K. The budget bounds K*N, which
makes a deep K a narrow N.

Narrow TILE_N rungs for M <= 192, on shapes whose N is short of two wide
j-tiles per core. The shipped narrow rung (`6*NELTS`) against the wide rung
(`12*NELTS` in tall-K, `24*NELTS` in wide-N):

| Route | dtype | Shape (M x N x K) | narrow / wide | Verdict |
|---|---|---|---|---|
| tall-K | f64 | 96 x 300 x 2048 | 1.028 +/- 0.022 | tie |
| tall-K | f64 | 128 x 256 x 4096 | 1.332 +/- 0.024 | WIN |
| tall-K | f64 | 64 x 360 x 1024 | 1.021 +/- 0.029 | tie |
| tall-K | f32 | 96 x 300 x 2048 | 1.013 +/- 0.033 | tie |
| tall-K | f32 | 96 x 512 x 2048 | 1.307 +/- 0.052 | WIN |
| tall-K | f32 | 128 x 700 x 4096 | 1.005 +/- 0.013 | tie |
| tall-K | f16 | 96 x 300 x 2048 | 1.006 +/- 0.016 | tie |
| tall-K | f16 | 96 x 512 x 2048 | 1.274 +/- 0.028 | WIN |
| tall-K | f16 | 128 x 700 x 4096 | 0.987 +/- 0.026 | tie |
| wide-N | f32 | 96 x 1500 x 1500 | 1.011 +/- 0.042 | tie |
| wide-N | f32 | 96 x 1280 x 1024 | 1.154 +/- 0.028 | WIN |
| wide-N | f32 | 192 x 1400 x 1100 | 0.996 +/- 0.031 | tie |

The wide-N narrow rung only runs when N > 1024 (N >= K and K*N > 2^20) is
still short of two wide j-tiles per core. That takes 3 cores in f32, 5 in
bf16/f16 and 6 in f64, so the f64 and widened wide-N narrow rungs are
unmeasured.

M tail of the 4-row tile (wide-N, M <= 192, f64, N = 11008, K = 2048). The
`6x2` tile against the shipped `4x3`, same TILE_N and KC:

| M | 6x2 / 4x3 | Verdict for 6x2 |
|---|---|---|
| 6 | 1.278 +/- 0.049 | WIN |
| 7 | 0.775 +/- 0.012 | LOSE |
| 10 | 0.907 +/- 0.033 | LOSE |
| 96 | 0.938 +/- 0.029 | LOSE |
| 98 | 0.919 +/- 0.028 | LOSE |

`4x3` holds with and without an M tail. M = 6 is the exception: the 6-row
tile fits it exactly, and the 4-row tile runs two of its six rows through the
masked kernel. That row became the M = 6 route below.

#### M = 6 on the 6-row tile

On the 16-register cascade M = 6 now runs on `6 x 2*NELTS` wherever a larger
small M runs on `4x3`. Three picks, each the best or tied-best of the
candidates tried:

- Wide-N small box (K <= 2048, K*N <= 2^20), every dtype: the `_small_batch`
  tile one row further, `packed_gemm` at `6 x 2*NELTS`, KC=256,
  TILE_N=8*NELTS, A packed per worker. It replaces the 2D grid on `4x3`
  (f64/f32) and the TILE_N=2*NELTS packed tile (bf16/f16).
- Wide-N past the small box, f64/f32: `6x2` at the shipped KC=512 and
  TILE_N rungs, A read unpacked. The widened dtypes already ran `6x2` here
  and are unchanged.
- Tall-K, every dtype: `6x2` at the shipped KC=512 and TILE_N rungs, A
  unpacked in f64/f32 and packed per worker when widening.

Same-process A/B of the new dispatch against the previous picks, both in one
binary and interleaved, 10 epochs x peak-of-12, built with
`--target-cpu haswell` and run on a 4-core Intel Xeon @ 2.30 GHz KVM guest
(AVX-512 capable, 48 KiB L1d, 2 MiB/core L2). The ratio is previous time /
new time:

| Route | Shape (M x N x K) | f64 | f32 | bf16 | f16 |
|---|---|---|---|---|---|
| wide-N | 6 x 11008 x 2048 | 1.195 +/- 0.058 WIN | 1.237 +/- 0.054 WIN | unchanged | unchanged |
| wide-N | 6 x 4096 x 4096 | 1.220 +/- 0.069 WIN | 1.243 +/- 0.044 WIN | unchanged | unchanged |
| wide-N | 6 x 1500 x 1500 | 1.215 +/- 0.042 WIN | 1.206 +/- 0.067 WIN | unchanged | unchanged |
| small box | 6 x 1024 x 512 | 1.310 +/- 0.101 WIN | 1.159 +/- 0.078 WIN | 1.155 +/- 0.251 tie | 1.041 +/- 0.196 tie |
| small box | 6 x 2048 x 512 | 1.263 +/- 0.104 WIN | 1.148 +/- 0.179 tie | 1.174 +/- 0.076 WIN | 1.472 +/- 0.271 tie |
| tall-K | 6 x 512 x 2048 | 1.247 +/- 0.109 WIN | 1.171 +/- 0.109 tie | 1.231 +/- 0.092 WIN | 1.215 +/- 0.069 WIN |
| tall-K | 6 x 2048 x 11008 | 1.154 +/- 0.058 WIN | 1.220 +/- 0.035 WIN | 1.302 +/- 0.062 WIN | 1.337 +/- 0.035 WIN |
| tall-K | 6 x 300 x 4096 | 1.185 +/- 0.063 WIN | 1.197 +/- 0.081 WIN | 1.202 +/- 0.051 WIN | 1.264 +/- 0.105 WIN |

No shape loses. 21 of the 26 changed cells are a 2-sigma WIN and the rest
tie with a mean above 1.0.

Candidates that were tried and dropped (f64, ratio against the previous
pick):

- The `_small_batch` tile on every M = 6 shape. It wins the small box
  (1.33-1.37) and the narrow tall-K shapes, and only ties on the headline
  6 x 11008 x 2048 (0.99 and 1.04 in two runs) where `6x2` at the wide
  TILE_N wins 1.2.
- The 2D grid on `6x2`. It ties on the small box and loses the big shapes
  (0.54 on 6 x 11008 x 2048), since a single K panel is too deep there.
- `6x2` with A packed at TILE_N=24*NELTS. It matches the shipped pick on
  wide N and falls to a tie on N of 300-512, where that TILE_N leaves cores
  idle.

M = 12, 18 and 30 stay on `4x3`: `6x2` at the same TILE_N measured
0.965 +/- 0.071 (M=12), 1.116 +/- 0.074 (M=18) and 1.111 +/- 0.119 (M=30) on
N = 11008, K = 2048, all ties. The M = 6 gap comes from the masked tail
being a third of the rows, and that share shrinks as M grows.

These verdicts check the tile logic on a Haswell-targeted build. A real
AVX2 part has different caches and core counts, so its absolute GFLOPS and
the exact ratios will differ.

f16 A-pack (item 5). The whole f16 dispatch with the 8-wide conversion
against the same dispatch with the scalar conversion:

| Shape | 8-wide / scalar | Verdict |
|---|---|---|
| sq128 | 1.245 +/- 0.314 | tie |
| box512 (512 x 128 x 512) | 1.411 +/- 0.066 | WIN |
| sq512 | 1.096 +/- 0.025 | WIN |
| prefill (96 x 11008 x 2048) | 1.018 +/- 0.033 | tie |

## bf16 AMX: thin-M geometry

With M <= 128 the AMX kernel is bound by streaming B, and the default
geometry streams it in narrow strips: at K = 4096 a 2048-deep K block leaves
room for 6 j-tiles in the L2 budget, so the pack reads 384 bytes from each of
2048 B rows per visit. For bf16 with K >= 1024 and N >= 2048, and either
M <= 32 or a B row that is a whole number of 4 KB pages (M <= 128), the
kernel now runs 256-deep K blocks over a group of up to 32 j-tiles (2 KB per
row per visit). The f32 accumulators then round-trip through the scratch
every 8 K steps, which a few A rows can afford. Dispatch A/B against the
previous tip on a 4-core Emerald Rapids (6-14 alternated rounds): 1.27-1.33x
on 8/16/32/64 x 4096 x 4096 (16 rows: 388 -> 503 GFLOPS, torch 519), 1.17x at
M = 96, 1.11x at M = 128, 1.23x on 16x4096x11008, 1.28x on 64x4096x1024.
Left out after measuring: N = 512 (0.88-0.91x, a worker's 4 j-tiles already
fit one default group), M = 33-128 on unaligned rows (0.97x on 64x4000x2048,
0.88x on 128x11008x4096). The focus set is unchanged (0.97-1.09x, noise).

## AMX: one 64-byte C store per row

The AMX kernel narrowed each 16x16 f32 scratch tile into C on its own: 16
stores of 32 bytes, half a cache line each. A full 32-column block now goes
out as one 64-byte store per row (the two side-by-side tiles joined before
the cast). Shallow-K shapes are bound by writing C: 2048x2048x32 1.4-1.6x,
1024x1024x32 1.2x, 4096x4096x128 1.23x, 2048x2048x64 1.28x; the bf16 focus
set 0.98-1.07x (8 alternated rounds). Deferring each block's narrowing by one
j-tile, so the vector loads do not follow the tile stores directly, measured
0.95-1.09x on top and was left out.

## Matrix times vector (N = 1): row dot products

With a single column of B every general kernel wastes most of its width:
the register tiles run 1 live lane in 16 (f32), and AMX pads b to a
16-column panel. `matmul/rowdot.mojo` computes each C element as the dot
product of a contiguous A row with the contiguous b: 8 rows per pass so one
b vector load feeds 8 FMAs, 2 vectors per row per step, f32 accumulation
(f64 for f64), rows split across the cores at about 64K multiply-adds per
worker. Dispatch A/B on a 4-core Emerald Rapids (6 alternated rounds): f32
3-21x (4096x1x4096 15 -> 49 GFLOPS, torch 46), bf16 1.2x on the AMX-sized
4096x1x4096 and 4.5-31x elsewhere. Large shapes sit at the A streaming
bandwidth. Tried: 4 rows x 2 vectors, 8 x 1, 2 x 4; 8 x 2 was best or tied.

The route also covers N = 2 to 4 (B copied into contiguous columns first,
4 rows x 2 vectors at N = 2, 4 x 1 at N = 3 and 4, 128K multiply-adds per
worker at N = 3-4), behind AMX for bf16 and f16. f16 now accumulates these
dot products in f32 on every target, so results are more accurate than the
native-f16 kernels' and not bit-identical to them. K under 32 stays on the
serial kernel (one unrolled step is 32 f32 lanes; 9x1x17 lost 0.63x).

On AVX-512, f32 and f64 take the next section's kernel instead for most of these
shapes (`dot_rows_ok`). This one keeps one column over an A past 3 MB.

## Few columns of f32 (up to 13) and f64 (up to 8): dot products in whole vectors

rowdot.mojo reduces every sum by itself, copies B element by element and keeps
131072 multiply-adds per worker. matmul/dotrows.mojo adds up to 16 sums at a time
with blends and one shuffle per pair, and copies B with shuffles, each worker for
itself on its stack. The other kernels hold C's rows in vectors and leave most
lanes empty with so few columns, so dot products win from a K that grows with
the columns (`dot_rows_ok`). Under FAST f32 takes them up to 8 columns: 2.3x over
the AMX tiles on 70 random shapes.

Granite Rapids VM, separate processes against main in random order, 90 random
shapes per type with M times K from 2^7 to 2^20:

| | f32 | f64 |
|---|---|---|
| 4 cores, in a loop | mean 1.60x | mean 1.46x |
| 4 cores, right after an f32 300^3 | mean 1.49x | mean 1.34x |
| 1 core, in a loop | mean 1.72x | mean 1.41x |

One column gains 1.05-1.2x of this and 2 to 5 the most, up to 2.6x.

One column between 50000 multiply-adds (60000 in f32) and 2^18 shares its rows
out over all cores (`_one_column_split_ok`). A core reads all of A there for one
FMA per vector, mostly from the L2, so counting FMAs alone split too late, and
rowdot.mojo gives each worker at least 131072 multiply-adds. Random shapes on 4
cores against main read:

| | f64 | f32 |
|---|---|---|
| Granite Rapids, in a loop | 1.31x | 1.31x |
| Granite Rapids, right after a large product | 1.24x | 1.15x |
| Emerald Rapids, in a loop | 1.36x | 1.17x |
| Emerald Rapids, right after a large product | 1.09x | 1.03x |

Loops gain from 40000 on, but right after a large product those sizes lose up to
0.7x. With 8-15 rows f32 stays with rowdot.mojo, and so does f64 from 2^17.

Those were up to 8 columns in f32 and 6 in f64. With 9 to 13 columns of f32 and 5
to 8 of f64 the other kernels fill half of their lanes or more, and still lose from
100 rows and K of 80 to 400 on (`_many_columns_ok`). 60 new random shapes there,
in loops: f32 1.29x on one core and 1.31x on 4, f64 1.17x and 1.26x. One call
every 2 ms, with the helpers asleep, reads 1.07x on 4 cores, between 0.7x and 2.5x.
Handing those calls out in 16 pieces read the same as in 4. f32 with 14 columns
gains only on some sizes of A, and under FAST the AMX tiles are up to 1.9x faster
from 9 columns.

### Tall products: a shorter K

Turning B costs the same for any number of rows, so with 32 rows or more (64 in
f64) dot products win from a shorter K (`_tall_ok`): with 3 columns of f32 from 16
or 18 where the limit was 32, with 5 from 25 where it was 48. A K of whole vectors
gains first, since a masked end of a row costs as much as a whole vector. Granite
Rapids, 60 to 70 new random shapes inside these limits against main:

| | f64 | f32 |
|---|---|---|
| 1 core, in a loop | 1.35x | 1.29x |
| 1 core, right after a large product | 1.21x | 1.25x |
| 4 cores, in a loop | 1.26x | 1.30x |
| 4 cores, right after a large product | 1.16x | 1.19x |
| 4 cores, a pause of 2 ms before each call | 1.16x | 1.14x |

### Few rows and a deep K: K split over the cores

With the rows split, each core turns all of B, which with 16 rows by 6 columns on 4
cores is most of its work: f64 16x6x2468 ran at 114 GFLOPS, a third of what the
cores can do. `dot_ksplit_gemm` gives each core a piece of K for all rows. It turns
only that piece, sums into its own copy of C, and the caller adds the copies up.
The number of pieces follows from the core count and the pieces are added in order,
also when one core does them all, so a result never depends on which helpers are awake.

It takes over from about 3200 FMAs in f32 and 5800 in f64, with K at least 60 times
the rows (`_ksplit_fits`). On 4 cores, 60 random shapes per type against main in
separate processes: in a loop 1.57x (f32) and 1.58x (f64) on Granite Rapids, 1.60x and
1.43x on Emerald Rapids. With a pause of 2 ms before each call 1.20x and 1.04x on
Granite Rapids (40 shapes). With C's rows nearly full
vectors (f32 from 9 columns, f64 from 7) the older split of K is ahead on a deep K,
up to 1.4x with 2 to 11 rows, and keeps those.

## Small f32 and f64 products of 2 to 7 rows: columns split

Of the 4-core products of 1 to 3 us, those with few rows and under 120 vectors of
columns often had no split: f64 2x184x353 and 6x112x250 took as long as on one core. With K from 40 the columns are now split while the helpers are up
(`_few_rows_split_try`), from about 7400 vector FMAs with 2 rows to 12000 with 5. Two
or three bands were slower than four.

4-core Emerald Rapids VM, separate processes against main, 60 random shapes per type: in
a loop 1.27x in f64 and 1.2x in f32, right after a large product 1.11x and 1.03x. From
8 rows and with a shorter K the older routes are level in a loop and up to 2x ahead
after a large product. The results have the same bits as on one core.

## f16 and bf16 with few columns: the same, widened on load

An AMX tile or a vector along C's rows is 1/3 full with 5 columns, and the f16
tile kernel first splits all of A into two bf16 halves, which with 5 products per
element of A it hardly earns back (1072x5x937 on one core 350 us, here 98).
matmul/widedots.mojo takes 16 elements of K per step in f16, widened to f32 as A
is loaded, and 32 in bf16 with vdpbf16ps. B is turned into strips of up to 6
columns, already in f32 for f16. The sums stay in f32 until the last K block.

Each thread turns B for itself. With few rows that is most of the work, so up to
about 2 * sqrt(K) rows the threads split K instead, each turns only its own part,
and the caller adds up their sums (28x13x9765 f16: 42 us with the rows split, 24
with K split, 29 before this kernel). Fetching the next tile's rows of A ahead gained up to
1.2x on one core with an A past the L2.

For bf16 the tiles stay ahead except with 2 or 3 columns, a few rows, or a deep K
that no tile route threads. Emerald Rapids, separate processes in turns against
main, 24 to 32 random shapes that take this route, geometric mean of the best times:

| | f16, 4 cores | f16, 1 core | bf16, 4 cores | bf16, 1 core |
|---|---|---|---|---|
| in a loop | 1.75x | 2.00x | 1.32x | 1.73x |
| right after an f32 product | 1.66x | 2.01x | 1.95x | 1.79x |
| 4 ms apart | 1.73x | 2.17x | 1.27x | 1.42x |

Core counts other than 1 and 4, and f16 on parts with AMX-FP16, are unmeasured
and keep the older routes.

## bf16 with 33 to 470 rows, few columns and a deep K: bands of rows

A is most of what such a product reads. The main sweep copies it into aligned
tiles, or crosses it once per K block, and on four cores several of these shapes
ran on one. `bf16_bands_gemm` (matmul/bf16few.mojo) runs the few-row kernel on
bands of up to 48 rows, which loads A from where it lies and packs 32 rows of B
at a time into the L1. Each band packs B anew, so N stays under 48. On four cores
the threads split K, from a K of about 20 times the rows.

Emerald Rapids, separate processes in turns against main, 24 random shapes that
take this route, geometric mean of the best times:

| | 4 cores | 1 core |
|---|---|---|
| in a loop | 1.59x | 1.38x |
| right after an f32 product | 1.83x | 1.47x |
| 4 ms apart | 1.60x | 1.51x |

At N = 32 on four cores a row split writes whole lines of C and stays ahead
(96x32x2048 0.79x).

## bf16 from 49 rows over a small B on four cores: a band of rows each

Between the few-row kernels and the large sweeps four cores helped little: 68x58x2135
took 24 us on four cores and 27 us on one. A K split of it left each thread 24 KB of
sums, and passing those between the cores cost about 8 us, 5 ns for each line read
from another core and 10 ns for each line taken back to write. Splitting the columns
left cores idle, and the row split of bf16rows.mojo copies A and all of B into the L2
first.

`bf16_row_bands_gemm` (matmul/bf16few.mojo) gives each core a quarter of the rows, one
band for the few-row kernel. The tiles take as many rows as the band has, A is read
where it lies, and B is packed 32 rows at a time in the L1. Each core packs all of
B, so it has to be small: up to about 2^17 elements, more for a narrow one. Emerald
Rapids, separate processes in turns against main, new random shapes, geometric mean of
the best times: 1.24-1.33x in a loop (three sets, 134 in all; 1.24x with mostly round
sizes), 1.2-1.4x right after an f32 product (59), level 4 ms
apart (26), an f32 128^3 product right after one of these level (12).
From 96 to 176 rows the bands lose where N ends in a tile more than half full and K
is a multiple of 32 from 96 on (112x158x128 0.55x, 128x127x128 0.63x). The random
sizes had no such shape. The gate leaves them out.

Products with N and K both a multiple of 32 mostly stay with the main sweep, which has
whole tiles there (64x192x256 0.7x), and a very deep K with the K splits. Core counts other than 4 are unmeasured and keep the older routes.

B's K blocks are 24 KB, and 64 KB when A is past 2.5 MB. With the short block a
large A lost up to half its speed right after another call, since every block
starts all of A's row streams again. A software prefetch of A and 4 rows per tile
where 6 fit gave nothing on top. Copies of B in the shared workspace were slower
on small products after a large call (f32 29x7x638 0.5x against 1.05x), since
other cores had written those lines last.

What stays with the older routes:

- Few rows on a deep K, where the K split of rowstream.mojo keeps all cores busy
  (f64 3x3x100000 0.3x here).
- One column over an A past 3 MB. rowdot.mojo reads 8 rows with 2 vectors each,
  and that came from the L3 up to four times as fast as 12 rows with one vector
  (f64 3000x1x480 90 us against 420).
- Products of 30-120 ns with a short K, such as f32 2x3x16, and small products of one
  column whose K is a whole number of steps. The setup costs more there.
- f64 with 5-6 columns when A is past the L2.

## bf16 with 97 to 511 rows and few columns on four cores: every core gets a share

The main sweep shares a product out by columns when N is a multiple of 32, since
its workers then write separate lines of C. At N = 32 that left one core with all
of the work, at N = 64 two cores. From 16 row blocks (481 rows) it split the rows
already, so 520x32x650 (10 us) was twice as fast as 400x32x650 (22 us). Now
`_amx_few_columns_split_m` splits the rows from one row block per worker.

Past K 4000 (3400 from 65 columns) splitting K gains more, because the threads
then share the packing of B as well. `amx_few_rows_ks` held these rows back up to
K 8000 on older timings. Over a packed B that reason is gone and the split lost
on some sizes (484x91x4462 0.72x), so there the older limits stay.

Emerald Rapids, 4 cores, separate processes in turns against main, random shapes,
geometric mean of the best times (half of the shapes in the last two rows):

| | rows split, 26 shapes | K split, 20 shapes |
|---|---|---|
| in a loop | 1.65x | 1.29x |
| right after an f32 product | 1.44x | 1.42x |
| 4 ms apart | 1.07x | 1.04x |

f32 under `Precision.FAST` runs on the same tiles and gains 2.5x from the row
split (16 shapes, in loops). From 2^20 to 2^22 multiply-adds `bf16_four_try`
picks by estimated time, and its estimate for N = 32 past K 416 now counts four
workers (158x32x822 right after an f32 product 1.5x). Parts with AMX-FP16 are
unmeasured. They split the rows at N = 32 only and keep the older K limits.

## f16 on bf16 tiles with partly empty last tiles, four cores

The f16 kernel for bf16 tiles used to refuse most products whose last row or column
of tiles is partly empty, such as 65x1220x140, and slower AVX-512 kernels got them.
From 2^22 multiply-adds on four cores it is mostly still ahead with tiles about half
full (`_part_tiles_ok` in matmul/hilo.mojo has the exceptions, mostly K just past a
tile step). Emerald Rapids, separate processes in turns
against main, new shapes, geometric mean of the best times: 1.37x in a loop (44) and
right after an f32 product (18), level 4 ms apart (14) and over a packed B (22). One
core had 1.07x to gain with losses among it, so it keeps its limits.

## f16 with 49 to 512 rows and a deep K on four cores: K split

The f16 kernel for bf16 tiles (matmul/hilo.mojo) turns every value of A and B into
two bf16 parts first, which costs as much per tile as three to four tile products.
With the rows split over four cores each core did that for all of B. At 2 to 8 row
blocks that was half of the work or more, and four cores ran less than twice as
fast as one. matmul/hiloslices.mojo gives each core a quarter of K, so every value
is turned once, and the cores then add up their f32 sums and round.

The sums are four times C in f32, so K has to be 3 times the rows and 1.5 times
the columns, and 800 or more. Emerald Rapids, 4 cores, separate processes in turns
against main, 22 random shapes, geometric mean of the best times: 1.36x in a loop,
1.45x right after an f32 product, 1.03x 4 ms apart. Over a packed B, where only A
is left to turn, it leads from K 2000 (1.08-1.9x).

## f16 over a wide B on one core: how much of B to turn at a time

The f16 kernel for bf16 tiles turned 512 rows of B by 512 columns at a time, 1 MB
of two-part tiles. With the accumulators and C that crowds a 2 MB L2. At 256 rows
random shapes of 49 to 640 rows read 1.18x on one core and, up to 16 row blocks per
core, 1.05x on four (in one process). More rows want the longer chunks, since the
accumulators go out and back once per chunk.

With 13 to 48 rows the kernel for few rows reads B in strips of 32 to 64 columns.
Once a row of B is longer than a page, every step down a strip is on a new page.
Chunks of 128 rows by 1024 columns read long stretches of each row (17x7058x4087
2.1x). Up to 16 rows, one row block, lose that way while B is small or narrow
(14x500x2000 0.78x, 15x430x3600 0.88x). At N a multiple of 32 the strips stay ahead: each load is one cache line,
where another N makes most of them cross two. So there the few-row kernel now also
takes 37 to 48 rows on one core (1.46-1.76x).

Emerald Rapids, separate processes in turns against main, random shapes in loops,
geometric mean of the best times: one core 1.29x with 12 to 48 rows (28 shapes) and
1.08x with 49 to 640 (22), four cores 1.09x (20 with 53 to 1909 rows).

## f16 with up to 32 columns: split A one step ahead

An f16 product on bf16 tiles splits every value into a hi and a lo part first. With
up to 32 columns the split of A costs more than the products: 107 ns against 80 for
32 rows, 32 columns and 32 of K. The core can do both at once, since 512-bit work and
tile products overlap (a C loop runs 32 vector operations and 4 products in the time
of the longer). hilo.mojo did not get there. It splits the next block of A, 9 steps
of 4 KB, while it reads the current one and B: 108 KB through a 48 KB L1. Those steps
took 240 ns, about 50 more than the sum of the parts.

matmul/hiloring.mojo splits only the next step of K, 4 KB, into a ring of two slots,
and keeps the sums in the tiles over the whole of K. That takes about 195 ns. On one
core it also prefetches the next 32 rows of A into the L2, 1.0-1.2x with an A past the
L2. On several cores each splits its own B: with one shared copy the others fetched
every line from the core that wrote it (82x32x578 41 us against 11). The rows go out
in ranges, since taking every fourth block broke the prefetching at a short K
(3340x32x19 0.55x).

Emerald Rapids, separate processes in turns against main, random shapes, geometric
mean of the best times: one core 1.21x in a loop (50 shapes), 1.23x right after an f32
product and 1.33x 4 ms apart (25); four cores 1.24x (44), 1.20x and 1.02x (22). Best
4091x17x269 2.0x on one core and 2233x15x952 2.8x on four.

On four cores the kernel that splits K (matmul/hiloslices.mojo) takes 65 to 128 rows
by 23 to 32 columns from K 900 (K 2000 up to 24 columns) and 8 times the rows: 1.3x of
the routes before it in a loop and right after an f32 product (75 shapes, separate
processes). The ring takes 129 to 229 rows by 17 to 32 columns up to K 2500 there.

## Up to 4 rows by a few columns: several sums per element

An FMA takes 4 cycles and a core starts two per cycle, so it needs 8 independent
sums to be full. One row of 3 columns is one vector of C, and a loop over K that
adds into one register runs at an eighth of the peak (f64 1x3x2024 5 GFLOPS).
matmul/fewsums.mojo gives each vector of C enough sums to reach 8, which take
turns along K. Leftover steps of K also go to different sums; when they all went
to the first, f32 2x13x35 lost its gain. One element of C is a plain dot product
in whole vectors (1x1x2000 27x). The sums are added up in pairs, 12 cycles for 8
of them against 28 one after the other.

It takes up to 7 vectors of C on 4 rows or fewer. With 8 or more the other kernels
are full. On 4 cores it stops at 2^15 multiply-adds (3 * 2^13 for one row), where
the splits of K and N take over; on one core it goes on to a B of 1 MB (4 MB for one row). Dot products
(`dot_rows_ok`) stay ahead with few columns on a deeper K.

Granite Rapids VM, separate processes against main in random order, 120 random
shapes per cell (60 for the second row):

| | f32 | f64 |
|---|---|---|
| 4 cores, in a loop | mean 1.37x | mean 1.36x |
| 4 cores, right after an f32 300^3 | mean 1.22x | mean 1.22x |
| 1 core, in a loop | mean 1.42x | mean 1.38x |

## Few columns, one core: K in pieces

With 250-420 rows by 15-31 columns and a K near 300 MKL was up to 1.25x ahead on one core.
Our no-pack tiles read all of K for every row block. For 2 vectors of f64 columns that is
38 KB of B, which leaves no room in the L1 for the rows of A. `chunk_sweep_gemm`
(matmul/smalltile.mojo) runs the small tiles with K cut into pieces of at most 200 steps.
Pieces of 100 and 150 were level, and copying B gained only on N just under whole vectors.

Granite Rapids VM, one core, separate processes against main, 60 new random shapes per
dtype in the range of `_chunk_sweep_ok`: 1.08x in f32 and 1.07x in f64 in a loop, 1.05x and
1.04x right after a large product. The group that started this reads 1.16x (f64 420x31x284
1.19x).

A map of one core over rows, columns and K showed a second hole: 7 to 15 rows dropped to
about 60% of their speed at a K just past 512, where `small_sweep_ok` stopped, on 4 cores as
well when the product was too small to split. `deep_sweep_ok` carries the small tiles on from
there, to a K that falls with the columns. Over 60 new shapes per dtype it reads 1.17x in
f64 and 1.14x in f32 on one core, and 1.07x and 1.04x on 4 cores, where most of them are
split anyway.

## One row: along B, 12 rows at a time

One row of f32 or f64 used to run on the 6x2 tile on one core. With one row in A that tile
has 2 sums under way where a core needs 8, and it walks down B, so every step lands on
another line far away. MKL and torch were up to 2x ahead (f32 1x245x1346 25 against 52
GFLOPS). matmul/onerow.mojo goes along 12 rows of B at once and holds one vector of C for
those 12 FMAs. Prototypes with 4, 8 and 16 rows, and tiles of 8, 16 and 24 vectors, were
level or slower on most of 19 shapes. The splits over columns and over K in
matmul/gemv.mojo use the same passes.

A band of a few vectors is too narrow for passes, since each one waits for the C of the
one before. Rows of up to 28 vectors (7 for each of 4 cores) therefore take 4 sums per
element from about 2^15 multiply-adds on several cores. That adds in another order, so the
width of the whole row decides, on one core as well: C has the same bits whether the
helpers were awake or not. On one core alone these tiles are 10-20% behind the passes.

Granite Rapids VM, separate processes against main, 50-60 random shapes per cell, geometric
mean:

| | f32 | f64 |
|---|---|---|
| 1 core, 2^8 to 2^14.5 | 1.21x | 1.19x |
| 1 core, 2^14.5 to 2^21 | 1.22x | 1.23x |
| 4 cores in a loop, 2^14.5 to 2^21 | 1.33x | 1.25x |

A B that comes from the L3 or memory reads level. K of 1 to 3 gains up to 1.7x, but a few
shapes where B and C together just fill the L1 lose (f64 1x3600x1 0.81x, 1x2000x3 0.82x).

## Few rows on one core: B from the L2 with prefetches

With 2 to 12 rows each element of B feeds only a few FMAs. A column tile then goes down
B's rows at a stride the hardware prefetchers don't follow, and the core waits for the
L2 at every step. `few_rows_gemm` (matmul/smalltile.mojo) asks for each row of B 8 steps
ahead (4 in later row blocks). Its tiles are wider the fewer rows there are, from 2 rows
by 8 vectors to 9 by 3, so 16 to 27 sums take turns. On one core it takes f32 and f64
with a B between about 100 KB and 1.25 times the L2 (`_few_rows_ok`). Granite Rapids,
separate processes against main, 60 random shapes inside the limits per number:

| | f64 | f32 |
|---|---|---|
| in a loop, 2-6 rows | 1.24x | 1.21x |
| in a loop, 7-12 rows | 1.07x | 1.14x |
| right after a large product, 2-6 rows | 1.17x | 1.17x |
| after a pause, 2-6 rows | 1.31x | 1.24x |

Right after a large product a few shapes with 2 or 3 rows lose (f64 2x1876x57 0.83x).

## K up to 14: B in registers

With so short a K the time goes into what surrounds the FMAs. The even tiles of
matmul/smalltile.mojo load B again for every block of rows and set up a loop over K
for each. matmul/shortk.mojo loads the K rows of B under a tile once, up to 28
registers, and goes down 32 rows of A at a time, or 12 once its part of C is past the
L1 (f64 20x300x6 1.13x). Longer walks touch a new page of a
wide C with every row, and f64 300x840x2 after a pause ran at half the speed. The tile is 8 vectors wide up to K 3, 4 at
K 7 and 2 at K 14. Sums run along K in order as before.

On 4 cores it runs from 16 rows and up to K 11, split into one band of rows per core;
K 12-14 split better with the older tiles. The caller starts about 0.6 us before the
helpers, so its band is longer by the work it does in that time. This share has a sharp
optimum. If it is too short, the caller is done early and takes a helper's band, whose
rows of C then move between the cores in every call: f64 124x74x4 took 3.1 us that way,
1.1 us with the right share and 1.8 us on one core. If it is too long, the time grows in
step (f64 347x57x2 1.5 us at 1500-1800 units, 2.2 us at 4000). A unit, one vector of C
times K + 6, takes longer once a core's part of C leaves the L1, so the share falls from
4000 units at a C of 75 KB to 1800 at 160 KB.

The split pays from about 1.4 us of work on one core. A sleeping pool is woken on the
second call in a row from about 3 us of work, and below that only in a longer loop.

One core takes it up to a C of 64 MB. It used to stop at 1 MB. Granite Rapids, separate
processes against main, 40-70 random shapes with K of 1-14 and a C of 1-60 MB: f64 1.13x in
a loop, 1.14x right after a large product and 1.22x after a pause, f32 1.15x, 1.17x and
1.17x. Past 64 MB single shapes lost (f32 3929x4746x3 0.83x). From K 10 two groups lost and
stay: two vectors of columns plus up to half of a third, where the half-vector tiles win
(f32 28000x33x12 0.81x), and f64 with up to 32 rows over a wide N (24x8000x14 0.90x).

Kept on the older routes: the few rows that `short_k_ok` leaves out. On 4 cores, products of 2^19 units and more use these bands where N is narrow,
and for an f32 K of 5 to 7 (`_short_k_large_ok`). f32 3000x300x7 ran at 80 GFLOPS, since the
no-pack rule for a shallow K started at 8 and the routes below split C into too few
pieces. That rule now starts at 5. Over 60 new random shapes per dtype in this range the
two changes read, against main, f32 1.31x in a loop, 1.41x right after a large product and
1.25x after a pause, and f64 1.28x, 1.34x and 1.27x. In one process the bands also looked
1.2x ahead on wide N at other K. Separate processes read level or behind there (f64 0.97x),
so those stay out. The bands are static, and with another program on one of the cores they
still read 1.27x (f32) and 1.44x (f64) over 40 of the shapes. On one core the no-pack rule
from K 5 reads 1.02x.

Granite Rapids VM, separate processes against main, 60 random shapes per cell, geometric
mean. In the loops the order of the shapes was shuffled for every process:

| | f32 | f64 |
|---|---|---|
| 4 cores in a loop, 2^4 to 2^12 | 1.31x | 1.30x |
| 4 cores in a loop, 2^12 to 2^16 | 1.22x | 1.19x |
| 4 cores in a loop, 2^16 to 2^21 | 1.15x | 1.18x |
| 4 cores, right after an f32 300^3 | 1.14x | 1.13x |
| 4 cores, 2 ms apart (30 shapes) | 1.12x | 1.07x |
| 1 core in a loop, 2^4 to 2^20 | 1.27x | 1.23x |

A few f64 products of 9-14 wide rows are slower on 4 cores, where the columns are split:
11x971x3 0.87x, 14x700x9 0.91x, 14x1096x7 0.95x. Other head starts for the caller and the
older tiles under the same split did not change that.

Right after a large call, products of 2-6 rows under about 150 ns read up to 45 ns slower
in some builds and level in others. They run the same instructions as before there; what
changes is which of them are still in the L2, and that moves with the layout of the
program.

## Tiny products and the size of the dispatch function

`matmul_dispatch` for f32 and f64 on AVX-512 only holds the routes of the smallest
products and hands the rest to `_cascade`, which is not inlined. The compiler
computes most of a function's size tests at its top, before the first branch.
With the whole cascade in one function every tiny product paid for all of them,
10-20 ns of a 35 ns call. Random shapes against main on the same VM, 200 per cell:
under 2^11 multiply-adds f32 1.33x and f64 1.58x, under 2^16 1.33x and 1.38x.
One core reads the same. A new route for tiny products belongs in the front
function, any other in `_cascade`.

## Thin-N register tiles

`_thin_n` (N <= 8 vectors, M >= 64) ran f32 N = 17-31 as two 6x1 passes
(6 FMA chains each), and every ragged N on a 6x2 tile. Since the masked
N tail sizes its tile to the vectors it needs, a wider tile costs nothing on
the ragged columns, so the 32-register routes now use f32 10x2 (20 chains)
and f32 12x1 below 16 columns, f64 6x4 (6x2 kept at exactly N = 16).
Dispatch A/B on a 4-core Emerald Rapids (8 alternated rounds): f32
3000x30x3000 1.48x (291 -> 431 GFLOPS, MKL 428), 1000x20x1000 1.44x,
3000x12x3000 1.21x; f64 1.1-1.35x; f16 up to 1.5x (64x40x4096); clean N
(4096x16x4096) unchanged. Tried: f32 12x2 spills (0.8x of 6x2); copying the
ragged B columns into a zero-padded buffer to avoid masked loads gained 11%
on 3000x30x3000 but lost up to 0.36x on small shapes (serial copy before the
launch).

## bf16 AMX below the 2^19 cutoff

The serial AMX kernel beats the serial AVX-512 kernel well below the old
MNK >= 2^19 gate once there are 32 rows: 64x64x64 5.3-5.8x (90 -> 480
GFLOPS), 64x48x48 3.3x, 128x128x16 2.3x, 32x32x32 1.8x, 100x20x30 1.9-2.1x
(dispatch A/B, 8 alternated rounds, 4-core Emerald Rapids). `amx_shape_ok`
now also takes M >= 32, K >= 16, MNK >= 2^15. Left out after measuring:
8 and 16 rows (8x64x64 0.7-0.9x, 16x16x16 0.4x), K = 8 (64x64x8 0.95x,
32x200x8 0.78x).

## Near-squares with K a little above N

A shape like 513x515x517 (N > M, K > N) fell through the cascade to the
tall-K tile, which is built for K well past N (down projections). Those
near-squares (N and K each within 9/8 of the dimension before) now take
the square-ish path: f32 513x515x517 1.45x (358 -> 520 GFLOPS), 300x310x320
1.46x, 256x280x300 1.73x, f64 1.2-1.7x; 2000x2100x2200 and 1024x1100x1200
level (6 alternated rounds, 4-core Emerald Rapids). Near-squares with
N >= K keep the wide-N path, which measured slightly ahead there
(400x420x400 0.87-0.90x when moved). bf16 runs on AMX and is unaffected.
16-register (AVX2) targets keep the old routing: there it measured mixed
(300x310x320 1.14x, 256x280x300 0.92x).

Note on PR 130 (small bf16 AMX): the first AMX call in a process pays the
one-time tile permission and setup, about 100-140 us; a small shape can now
be that first call.

## K-split for small M x N with a deep K

`matmul/ksplit.mojo` splits K across the cores: each core runs the no-pack
register tile (6 x 4 vectors) over its K slice into a private partial C
(core 0 straight into C), and the partials are summed into C afterwards.
The M-parallel routes give each core a few rows and stream all of B once per
6-row block, from L3 once B passes the L2. Split by K, each core reads only
its slice of B, which stays in its own L2. Gate (`_ksplit_fits`, f32/f64
on 32-register targets): M, N <= 256, M x N <= 32K, B over 5/8 of the L2
(just past half, f32 256x128x2049 lost 0.87x) and a per-core slice at most
half the L2. At most one worker per 64-deep K slice, so worker 0, which
writes C directly, never has an empty slice. Dispatch A/B on a 4-core Emerald
Rapids (5-8 alternated rounds): f64 64x64x4096 2.3x (110 -> 258 GFLOPS,
MKL 195), 256x64x4096 2.4x, 128x128x4096 1.7-1.8x; f32 32x64x8192 5.3x,
128x128x4096 2.1-2.3x, 100x100x10000 3.6x, 16x16x65536 10x. Shapes outside
the gate measured worse with it: f32 256x256x4096 0.93x, f64 64x64x1024
0.76x, f64 100x100x10000 0.90x.

## bf16 AMX shallow K: L1 scratch and an M split

Two changes for single-K-block AMX shapes, both from a Fable review of the
1024x1024x32 gap (0.81x of torch). With one K block the f32 tiles go to C
right after they are stored, so the scratch block no longer needs a slot
per j-tile: two 4 KB blocks taken in turn stay in L1 (the old layout
spread 32 slots, 128 KB, past the L1; a single block made each j-tile's tile
stores wait on the previous one's narrowing, 4096x48x64 0.85x). And with K <= 64 and M >= N the workers split M, so each
writes whole, contiguous C rows into its own L2 (the N split gave each a
512-byte strip of every 2 KB row). Dispatch A/B on a 4-core Emerald Rapids,
6 alternated rounds: 1024x1024x32 2.4x (517 -> 1223 GFLOPS, torch about
980), 4096x512x32 2.75x, 2048x2048x64 1.54x, 1024x1024x96 1.24x (scratch
only); focus set 0.98-1.13x (sq128 rechecked 1.05x over 16 rounds).

## Mid N (one to three NR panels past the thin-N cut) on the 2D grid

On 32-register targets f32 N = 129-192 and f64 N = 65-192 went to the packed
kernel on the narrow 6 x 2-vector tile, parallel over N only. With a few
j-tiles (f32 N = 129 is 5) the cores starve: f32 1024x129x4096 ran 143
GFLOPS against 521 at N = 128. With M >= 256 and K >= 512 those shapes now
take the pack-B-only 2D grid (K up to 4096; deeper K spills its single
K panel, 256x160x20000 0.72-0.77x), which also splits rows: f32 2.1-2.5x
(1024x129x4096 143 -> 361, 4096x192x4096 2.5x), f64 1.3-3.1x (2048x96x2048
89 -> 273). Measured outside the gate: f64 8192x100x256 0.68x and
200x70x5000 0.65x, so short K and fewer rows keep the packed kernel.

## Three to eight rows: column-parallel no-pack

`_small_batch` (2-5 rows) and the cascade below it (6-8 rows) ran the packed
kernel on 128-wide j-tiles, parallel over N only, so a few hundred columns
left cores idle (f32 7x127x640 ran 45 GFLOPS). `nopack_ncols_gemm` splits
C's columns across the cores in whole vectors and runs the 8 x 3-vector
no-pack tile over them, reading B from source. On 32-register targets it
takes 3-8 rows with B up to 2 MB (4 MB at 3-4 rows). Dispatch A/B, 4-core
Emerald Rapids, 6-8 alternated rounds: f32 1.2-4x (5x192x777 66 -> 250,
3x1000x1000 2.9x), f16 1.2-8x, f64 level to 2.5x. Outside the gate it lost:
2 rows (2x1000x256 0.84x, the MR = 2 packed tile wins), and larger B (f32
8x1024x1024 0.83x, 6x512x2048 0.90x, 8x2048x1024 0.78x).

## 9-63 rows on the thin-N route

Below 64 rows a thin N (up to 8 vectors) fell past `_thin_n` to the
N-parallel packed kernel, which with N <= 128 has one j-tile or so: f32
33x16x1500 ran on one core at 29 GFLOPS. On 32-register targets 9-63 rows
now take `_thin_n` too (M-parallel no-pack) while B is at most 2 MB; past
that every core streams all of B for its few rows and the packed kernel,
which splits B, won (f32 12x128x20000 0.70x, f64 32x64x100000 0.69x). Dispatch A/B, 5 alternated
rounds: f32 1.8-9x (33x16x1500 29 -> 178), f64 level to 5x, f16 2-13x.
Shapes that read 0.81-0.95x (16x128x8192, 63x128x4096, 9x16x2000) take
routes this change does not touch, and an A/A run of one binary against a
copy of itself read 0.97-1.09x on them.

## f32 shallow K on the M-parallel no-pack kernel

With K of 8-128 and B up to 256 KB, writing C dominates and packing B for
the column-parallel kernels does not pay: f32 shapes with M >= 64 there now
take `nopack_gemm[6, 4]` (32-register targets). Dispatch A/B, 10 alternated
rounds: 640x255x8 4.0x (53 -> 210 GFLOPS, torch 157), 300x300x16 3.4x,
2048x255x16 2.9x, 640x640x32 1.27x, 1024x1024x32 1.15x. Left out after
measuring: K = 4 (4096x512x4 0.88x), B past 256 KB (4096x4096x128 0.37x,
each 6-row block re-reads B), and f64 (level).

## f32 small boxes with N a little above M

`_box_fits_l2` takes M-dominant boxes (M >= N) to the M-parallel no-pack
kernel. With N in 129-255 above M and an L2-resident B (<= 512 KB), f32 fell
to the column-parallel kernels, which have 2-4 j-tiles for 4 cores there.
Those shapes (9 <= M < N < 256) now take `nopack_gemm[6, 4]` too: 24x255x512
3.1x, 64x150x512 2.1x, 64x192x192 2.0x, 128x255x512 1.9x (8 alternated
rounds). f64 measured mixed (64x192x192 1.43x, 200x255x127 0.90x) and keeps
its routes.

## Tall K with few rows: 2D grid when N tiles split unevenly

Below M = 192 the tall-K route runs the packed kernel split over N only, in
8*NELTS-wide j-tiles. When the tile count does not share out evenly over
the cores (f32 N = 640 is 5 tiles on 4 cores, N = 384 is 3), the last
round leaves cores idle. f32/f64 on 32-register targets now take
`pack_b_only_2d[6, 4*NELTS]` there, which splits columns x row blocks, when
the tiles would fill less than 90% of the cores' rounds and K <= 3072.
Dispatch A/B, 8 alternated rounds: f32 33x640x2048 1.60x (torch 0.53x ->
0.86x), 64x384x2048 1.57x, 150x256x1024 2.5x, 191x640x2048 1.7x,
129x777x2048 1.27x; f64 1.1-1.65x. Level: N with even tiles (1024, 2200),
K past 3072 (48x777x4096; the 2D grid's single K panel lost 0.57x at
K = 8192), and M = 192.

## 2-4 rows: K split for a big B, column split at 2 rows

With 2-4 rows and B past 4 MB every route streams B from memory. f32/f64 on
32-register targets now run `ksplit_gemm` there (up to a 128 MB B): each
core reads a contiguous quarter of B's rows once and the M x N partials are
small. Dispatch A/B, 8 alternated rounds: f32 2x4096x4096 1.63x (torch
level -> 1.6x ahead), 2x1024x2048 1.82x, 3x1024x2048 1.93x, 4x1024x1100
2.7x; f64 1.3-1.7x. K must give every core a 64-deep slice (f32 3x65536x64 ran 0.27x on one worker). Past 128 MB f64 lost (4x4096x11008 0.69x in the kernel
sweep) and f32 11008x4096 was level, so those keep `_small_batch`.

Two rows with B up to 4 MB also join the column-split no-pack kernel the
3-8 row band uses (f32/f64): f32 2x3000x192 2.35x, 2x512x512 2.0x, f64
1.5-1.7x. When PR 135 set the band the MR = 2 packed tile had won at 2 rows;
since the spin-pool launcher the column split wins there too.

## Threads just under the serial cutoff

Below M*N*K = 2^19 everything ran serially. Since the spin-pool launcher a
fork costs a few microseconds, and from 2^18 (2-3 rows) or 3 * 2^17 (more
rows) four cores win: 2-8 rows with N at least 4 vectors take the
column-split `nopack_ncols_gemm[8, 3]`, 16+ rows the M-split
`nopack_gemm[6, 2]` (f32/f64, 32-register targets). Dispatch A/B, 8
alternated rounds: f32 1.7-2.5x (2x1000x256 70 -> 142 GFLOPS, torch 113;
8x500x128 2.55x), f64 2.0-6x (the serial 6x2 tile is weakest at 2 rows).
Below the cutoffs serial held level or won (f32 4x256x256 0.71x,
2x512x128 0.59x in the kernel sweep); 9-15 rows stay serial (9x200x200
mixed).

These jobs take 10-40 us serially, and a call into a cold pool spends
30-40 us waking threads (f32 20x150x170 after 5 ms idle: 12.8 us serial,
44 us threaded). So the band threads only while `pool_is_warm()` holds: a
pooled call, or a call that asked, within 3/4 of the 0.5 ms spin window.
In a burst the first call runs serially, the second wakes the pool, and the
rest run threaded; calls spaced past the window stay serial. Cold calls
after 5 ms idle now time the same as the serial route; warm the band keeps
f32 1.3-2.0x, f64 2.2-4.8x. Under the JIT the pool is off, so the band is
serial there.

## Decode GEMV: line-aligned worker chunks, threads from 2^18

`decode_gemv` gave each worker ceildiv(N, cores) columns. With N not a
multiple of 4 * a line (N = 700 is 175 columns each) every chunk started
mid-line and ended in a scalar tail run on every K step. Chunks are now
whole 64-byte lines, so only the last worker has a tail. One row also takes
the GEMV from M*N*K = 2^18 (it was serial below 2^19) while the pool is
warm (see "Threads just under the serial cutoff"). Dispatch A/B, 8
alternated rounds: f32 1x700x700 2.2x, 1x300x2000 2.6x, 1x1000x1000 1.5x;
f64 1x1000x500 5.8x, 1x1024x256 3.1x; bf16 1x300x2000 4.3x, 1x1100x1100
2.4x, 1x4100x4096 1.28x. Aligned shapes (1x4096x4096, 1x11008x4096) level.

## Tall K from 192 rows: 2D grid up to N = 1024

From 192 rows the tall-K route ran the packed kernel (pack A, KC blocks).
With K <= 3072, N < 1024 and A within 4 MB (the grid reads A from source
once per column) the 2D grid won even with evenly split tiles. Dispatch
A/B, 8 alternated rounds: f32 255x256x1500 1.37x (torch 0.82x -> ahead),
192x384x1500 1.56x, 280x300x1200 1.53x, 500x777x1500 1.31x,
700x800x1400 1.29x; f64 1.0-1.46x. Level at N ~1000-1024
(256x1024x3072, 900x1000x1100, 1100x1023x1200) and K = 3073.

## No-pack tail: one masked C store per ragged vector

`_masked_tail_tile` wrote the ragged last vector of each C row with a scalar
loop, which compiles to a variable-index extract per element. It now uses
`RegisterTile.store_masked_vec`, one masked vector store (idea from a Fable
consult on the thin-N losses). Dispatch A/B, 6 alternated rounds: f32
4096x13x100 1.28x, 4096x13x300 1.12x, 300x31x31 1.54x, 64x13x64 1.30x;
f16 300x31x31 5.1x, 33x47x51 1.5x. The packed kernels keep the scalar
`store_masked`: switching them read 0.96-0.97x on f32 500^3 and 700^3.

## No-pack full tiles: 4 K-steps per iteration in f32

`_nopack_block`'s full-tile loop now runs 4 K-steps per iteration for f32
tiles of up to 6 rows (Fable consult: the loop was one K-step with per-row
A pointer increments). Dispatch A/B, 6 alternated rounds: f32 3000x64x500
1.11x, 100x255x512 1.06x, 24x255x512 1.06x, others level. Left out after
measuring: the 10x2 tile (spilled, 2048x100x200 0.71x), the masked tail
(0.62-0.72x on 10x2), a runtime K >= 32 gate (cost f64 40% through codegen
alone), f64 (1.02-1.04x) and f16 (read 0.82-0.85x on small shapes).

## f32 thin N of 17-24 columns: a 16 + 8 lane tile

On two-FMA-unit server cores a 16-lane FMA takes the fused port pair while
an 8-lane FMA takes one port, so a 24-wide row costs 1.5 FMA slots per
K-step on one 16-lane plus one 8-lane accumulator, where the 10x2 tile's
two 16-lane vectors (one a quarter empty) cost 2. `nopack_zy_gemm` runs
12-row blocks of that tile (masked 8-lane load and store below 24 columns)
for f32 thin N of 17-24 (a Fable consult idea). Dispatch A/B, 6 alternated
rounds with 10 rows: f32 1.15-1.30x (3000x24x640 321 -> 404, torch 375;
129x24x640 1.30x, 20x24x3000 1.28x, 1000x18x50 1.29x); 12 rows then read
1.02-1.06x over 10.

## Threads under the serial cutoff: 9-15 rows

The sub-2^19 threaded band (see "Threads just under the serial cutoff")
left 9-15 rows serial after the M split measured mixed there. The column
split wins instead: from N = 128, 9-15 rows take `nopack_ncols_gemm` in the
band (warm pool only). Dispatch A/B, 6 alternated rounds: f32 1.22-1.72x
(13x255x127 88 -> 146 GFLOPS, torch 122), f64 1.08-2.05x. Narrower N held
level or lost (f64 12x100x300 0.90x, 15x64x400 0.97x) and stays serial.

## bf16: AMX off for shallow K and 8-row narrow N

An AMX K step is 32 deep and a shorter K pads to it, and the kernel packs
all of B whatever M is. Two bf16 bands lost badly to it (bf16 grid vs
torch: 2048x777x2 0.24x, 8x127x3000 0.47x, 8x640x512 0.71x):
- K < 8, K 8-11 with M * N < 2^19, or K 12-15 with M * N < 2^18: `amx_shape_ok`
  now refuses, and with
  M >= 16 dispatch runs the M-parallel no-pack kernel (6 x 4 vectors,
  widening on load). 2048x777x2 20 -> 158 GFLOPS, 300x3000x4 3.6x,
  640x255x8 2.35x, 4096x512x4 1.27x. Since then K 5 to 7 went back to the
  tiles from 2^22 multiply-adds (2^20 on one core), where the sweep now reads
  1.1-1.6x (`_bf16_shallow_ok`).
- 8 rows with N <= 640 and B within 2 MB: the column-split kernel.
  8x127x3000 2.8x, 8x640x512 2.8x, 8x255x2048 3.2x. Wider N kept AMX
  (8x1024x1024 0.62x, 8x4096x256 0.94x in the kernel sweep).
Dispatch A/B, 6-8 alternated rounds. Shapes left on AMX (2048x777x8,
1000x1000x12, 8x1024x1024) read level against an A/A copy.

## AMX: copy the A tail block in bulk, on its owner

A partial trailing 32-row A block is copied into a zero-padded block so its
tiles load like the others. That copy ran element by element on the caller
before the workers started (32 x K zeroes, then the live rows), which on a
deep thin-N shape cost more than the job: bf16 300x31x4096 ran 524-857
GFLOPS where 320x31x4096 ran 1200. It now copies whole rows with memcpy,
zeroes only the rows the block's tiles load (16 when at most 16 rows live),
and, when the kernel splits M, runs on the worker that owns the last block.
Dispatch A/B, 6 alternated rounds: bf16 300x31x4096 1.36x, 200x24x2048
1.69x, 1000x31x4096 1.12x, 300x64x4096 1.09x; shapes without an M tail
level.

## f64 small wide boxes and 2-row shallow K: column split

An f64 grid against torch (median 0.93x) found two weak bands:
- 9-128 rows with M < N <= 384 and B within 1.25 MB fell to the packed
  column-parallel routes, which have few j-tiles there. They now take the
  column-split no-pack kernel (8 rows x 3 vectors): 64x192x192 1.49x,
  24x100x500 2.2x, 64x150x512 1.7x, 9x384x400 1.56x, 128x255x512 1.18x.
- 2 rows with B past 4 MB but K under 256 (too shallow for the K split)
  ran the MR = 2 packed tile at 40 GFLOPS on 2x3000x192 (torch ~100); the
  column split runs 2x. f32 measured mixed there and keeps its route.
Dispatch A/B, 6-8 alternated rounds; 24x500x256 and 200x255x127 (outside
the gates) level.

## f64 thin N of 9-12 columns: the 8 + 4 lane tile

The 16 + 8 lane f32 tile (`nopack_zy_gemm`) is now width-generic: a full
vector plus a half vector per row. f64 with 8 < N <= 12 takes it at 8 + 4
lanes and 12 rows, where it ran a 6-row tile of two 8-lane vectors, the
second half or more empty. Dispatch A/B, 6 alternated rounds: f64
2000x12x2000 1.75x, 1000x11x1000 1.74x, 777x10x640 1.63x, 3000x9x500 1.51x,
4096x12x300 1.47x, 20x12x5000 1.23x; N = 8 and 13 and squares level. f32
compiles to the same code as before.

## f64 5-8 rows: column split up to a 4 MB B

The 3-8 row column split took B up to 2 MB at 5-8 rows, in bytes, which in
f64 is half the elements f32 gets. f64 now keeps the 4 MB bound there.
Dispatch A/B with an A/A copy, 6 alternated rounds: 8x1000x500 1.86x,
5x1000x500 1.83x, 8x640x512 1.80x, 6x700x700 1.70x; 7x512x1000 (just
under 4 MB) and 6x1000x1000 (past it) level.

## f64 tiny band: cutoffs one power of two lower

f64 does twice the work per element at half the vector lanes, so a job of
a given M*N*K runs about twice as long serially and threads pay off
earlier. The sub-2^19 warm-pool band now starts at 2^17 (2-3 rows) and
3 * 2^16 (more rows) for f64. Dispatch A/B, 6 alternated rounds: f64
31x300x31 1.49x (torch ~85, ours 56 -> 84), 2x512x200 1.85x, 3x300x200
1.76x, 40x80x100 1.67x, 8x128x200 1.65x; 32x64x64 and 100x40x40 (below the
new cutoffs) level. f32 compiles as before.

## Thin N with a big B: 2D grid

`_thin_n` runs M-parallel no-pack tiles that read B from source. From 6
vectors of N with B past half the L2, every core's row blocks re-stream B
from L3. Those shapes (f32/f64, 32-register targets, column panel within
the L2) now take `pack_b_only_2d[6, 4*NELTS]`, which packs B once per
column panel and splits rows and columns. Dispatch A/B, 6 alternated
rounds: f64 3000x64x4096 2.42x, 300x64x4096 2.24x, 640x64x3000 1.69x,
640x64x8000 1.65x, 1000x48x4096 1.46x; f32 300x128x4096 1.77x,
1000x100x3000 1.30x, 640x128x3000 1.12x. Level: B under 1 MB, f64 N = 40,
f32 3000x64x4096 (4 vectors).

Review found the grid starving with few rows (f32 33x96x3000 0.33x) and
small losses just past the gates (f64 640x48x3000 0.84x, f32 200x128x2049
0.85x). The route now needs 256 rows (768 for f32 at 6 vectors of N,
where 300x96x3000 lost 0.80x and 640x96x3000 0.89x), B above 1.125 MB,
and B above 1.25 MB for f64 below 8 vectors. Rechecked vs 153, 8-10
rounds with an A/A copy: f32 300x128x4096 1.86x, 300x128x8192 1.48x,
1000x100x3000 1.36x, 640x128x3000 1.28x; f64 3000x64x4096 2.38x,
300x64x4096 2.20x, 640x64x3000 1.69x, 1000x48x4096 1.48x; the three
flagged shapes and 64-256 rows route as before.

## f32 small-M wide boxes: column split

Past the f32 small wide box (N up to 512, B up to 512 KB, which takes
`nopack_gemm[6,4]`), shapes with 9 to 64 rows, M < N, and B up to 2 MB
went to the packed routes, which pay a B pack for few rows. They now take
the column-split no-pack kernel `nopack_ncols_gemm[8,3]` for N under 512,
or N under 1024 at up to 16 rows. Dispatch A/B, 6 alternated rounds:
16x300x640 1.97x, 9x300x300 2.08x, 32x500x640 1.48x, 16x1000x500 1.42x,
48x300x640 1.29x, 64x500x1000 1.28x, 64x300x200 1.15x. N = 512 and 1024
stay packed (they split into whole 128-wide j-tiles per core: 64x512x1024
and 32x512x512 lost with the column split), as do wider N and more rows
(48x2048x200 0.86x, 100x300x200 0.84x before the gate).

Review found f32 16x512x1000 at 0.78x: N = 512 with B near the 2 MB cap.
N in whole 512-column steps now takes the column split only up to a
1.5 MB B (16x512x1000 back to level; 16x512x768 1.20x and 16x768x600
1.30x kept).

## 5 to 32 rows with a B of 2 to 6 MB: split B over the cores

With 5-32 rows and B between 2 MB and three quarters of the summed L2
(6 MB on a 4-core part with 2 MB L2s), the packed routes streamed B from
L3 for only a few rows and ran at a third to a half of the split
kernels. These shapes now split B over the cores, so each core's share
stays in its L2: K >= 2N takes `ksplit_gemm` (each core sums a K slice
into a private partial C), shallower K takes the column split
`nopack_ncols_gemm[8,3]`. N stops at 640 for 17-32 rows and at 1024 for
9-16 rows (wider lost: f32 32x1000x1500 0.84x, 32x768x2000 0.79x,
16x2000x700 0.80-1.08x), and an N in whole 256-column steps with K < 2N
stays packed (16x1024x1024 0.60x). K needs a 64-deep slice per core.

Dispatch A/B vs 155, 10 alternated rounds with an A/A copy: f32
16x300x4000 2.96x, 6x700x1000 2.15x, 5x1000x1500 2.02x, 8x1000x1000
1.97x, 9x600x1500 1.84x, 8x2000x600 1.83x, 24x500x2000 1.81x, 32x512x2000
1.66x, 16x1000x1200 1.38x, 20x640x1000 1.26x, 32x640x1500 1.20x; f64
5x200x3000 3.34x (torch ~85 GFLOPS, ours 52 -> 172), 6x300x2500 2.39x,
16x200x3000 2.06x, 24x200x3000 1.91x, 6x512x1500 1.84x, 5x500x1200 1.72x,
8x700x1000 1.65x, 16x600x600 1.55x, 8x1500x500 1.49x. Level: f32
12x1500x800, 16x2000x700, 8x4000x700, 12x1024x1100; f64 32x300x2000,
32x640x600.

Review found f64 losing at 17-32 rows with N = 640 (20x640x1000 0.74x,
32x640x800 0.82x): f64 j-tiles are 64 wide, so 640 splits evenly for the
packed kernel. For f64, whole 128-column N with K < 2N stays packed, and
17-32 rows stop at N = 512 (24x600x1000 read 0.83x here). Rechecked vs
155, 10-14 rounds: 20x640x1000 and 32x640x800 level, 16x600x600 1.44x,
24x500x900 1.19x.

## f64 9-32 rows past N = 384: column split

The f64 small wide box (9-128 rows, N up to 384, B up to 1.25 MB) takes
the column split. Up to 32 rows it also wins past N = 384, up to a 2 MB B
(where the few-rows split route takes over). Dispatch A/B vs 156, 10
rounds with an A/A copy: 9x1000x200 1.54x, 9x3000x80 1.46x, 16x1500x100
1.35x, 16x640x400 1.31x, 20x640x409 1.23x, 24x800x200
1.19-1.22x, 24x600x300 1.21x, 20x900x280 1.16x, 32x640x200 1.11x. N in
whole 512-column steps puts B's rows 4 KB apart: walking down a column
chunk of B then keeps hitting the same cache sets, and the column split
lost (32x512x510 0.51x, 16x512x510 0.68x), so those stay packed. 33 rows
and up keep their routes.

## Few rows with B rows 4 KB apart: K split

The 2-8 row column split walks down a column chunk of B. When N times the
element size is a multiple of 4 KB, every row of that chunk lands in the
same few cache sets, and past a few hundred rows of K the chunk falls out
of L2: f64 8x512x510 ran 94 GFLOPS against 199 for 8x500x510. With K >= 500
and B up to 4 MB those shapes now take `ksplit_gemm`, which reads whole
rows of B. Dispatch A/B vs 157, 10 rounds with an A/A copy: f32
2x1024x1000 2.31x, 4x1024x1000 2.33x, 8x1024x1000 2.04x, 3x2048x500
1.58x, 2x1024x500 1.53x, 8x2048x500 1.38x, 8x1024x510 1.35x; f64
2x512x1000 3.36x, 4x512x1000 2.23x, 8x1024x500 1.35x, 8x512x510 1.34x,
5x512x500 1.35x. Shallower K kept enough cached (f64 5x512x300 0.47x and
f32 8x1024x400 0.87x on the K split), f32 N = 512 (2 KB apart) measured
mixed, and past 4 MB f64 was level (6x1024x600).

## Few-rows split, f32: N in 256-column steps

The few-rows split route (5-32 rows, B 2-6 MB) left f32 N in whole
256-column steps on the packed kernel after 16x1024x1024 lost 0.60x on the
column split. That loss came from B rows 4 KB apart (see above), and
N = 768 (3 KB apart) is a column-split win. f32 now keeps such N on the
split route: N in whole 512-column steps (rows 2 KB or 4 KB apart) takes
the K split at any K, other N the column split as before. Dispatch A/B vs
158, 10 rounds with an A/A copy: 12x1024x1024 1.82x, 8x768x1024 1.77x,
12x768x700 1.50x, 12x768x1024 1.46x (0.71x of torch before), 16x768x1024
1.38x, 16x1024x700 1.31x. f64 is unchanged.

Review found f32 12x768x1535 at 0.77x: N = 768 with K just under 2N ran
the column split with too deep a K. For f32 N in 256-column steps the K
split now takes over from K = 5/3 N (12x768x1535 1.60x vs 158, 16x768x1535
1.42x, 12x768x1400 1.42x). Other N keep the 2N cut: moving it to 5/3 N
cost 16x700x1200 0.84x.
## f32 M >= N with B under 512 KB: no-pack M split

PR 138 sent f32 boxes with M < N < 256 and B up to 512 KB to the M-split
no-pack kernel. With M at or above N (N up to 256) B still sits in every
core's L2, and the packed routes those shapes took (`_small_box` /
`_square_ish`) split two to four j-tiles over four cores and packed B.
They now take `nopack_gemm[6,4]` too. Dispatch A/B vs 159, 10 rounds with
an A/A copy: 1000x200x600 1.27x, 500x200x600 1.26x (torch ~510 GFLOPS,
ours 424 -> 532), 200x200x600 1.23x, 800x160x800 1.17x, 1000x256x400
1.12x, 256x256x512 1.10x, 600x256x512 1.09x, 300x256x500 1.08x. Level:
128x200x600, 500x192x700, 2000x200x300, 4000x200x150, 130x140x3000. A
600 KB B lost on this kernel (500x250x600, 600x300x700). Idea from a
Fable consult (it pointed at the j-tile imbalance on 500x200x600).

## f32 few rows, wide N, shallow K: column split

The f32 small-M column split stopped at N 512 (1024 for up to 16 rows).
Up to 32 rows with K at most 256, wider N went to the packed 2D grid,
which packs B for a job of a few tens of microseconds and leaves a
masked tail panel when M is not a multiple of 6. Those shapes now take
the column split too (N in 512-column steps stays packed). Dispatch A/B
vs 160, 14 rounds with an A/A copy: 20x2000x40 1.47x, 24x800x200 1.32x
(0.85x of torch before), 24x1200x256 1.30x, 32x800x256 1.28x,
24x3000x128 1.10x; 30x3000x64 and 32x1500x150 level. Idea from a Fable
consult.

## Thin N, 2.5 vectors: two full and one half-width accumulator per row

`_zy_block` takes NZ full-width vectors per row (default 1). With NZ = 2
it covers f32 N 33-40 (f64 17-20) on 9 rows (27 accumulators), where the
10x2 tile ran the last 8 columns as a second K pass on a quarter-full
masked vector: 30 full FMAs per K step where 2.5 vectors' worth need 25,
plus a second read of A. 9 rows measured ahead of 8 and 6. Dispatch A/B
vs 161, 8 rounds: f32 3000x40x2500 1.43x (359 -> 514 GFLOPS, torch ~415),
3000x36x2000 1.45x, 1000x33x1000 1.49x, 500x40x640 1.52x, 4096x40x300
1.48x, 129x40x640 1.44x; f64 3000x20x2500 1.33x, 3000x18x2000 1.31x,
1000x17x1000 1.34x, 500x20x640 1.35x, 4096x20x300 1.30x. Idea from a
Fable consult.

## Thin N, f32 41-48 columns: 9x3 tile

f32 N 41-48 ran on 10x2 with the third vector as a second pass over A.
`nopack_gemm[9,3]` covers all three vectors in one pass (27 accumulators).
Dispatch A/B vs 162, 8 rounds with an A/A copy: 3000x48x2000 1.22x,
3000x44x2000 1.22x, 1000x41x1000 1.21x, 500x48x640 1.23x, 129x48x640
1.25x, 20x48x3000 1.32x, 4096x45x300 1.19x; N = 40 and 49 unchanged. f64
measured mixed at N 21-24 (9x3 spilled there), and f32 N 49-63 gained
under 10% on a three-plus-half tile, so both keep their routes.

## 2D grid row blocking (shallow K, many rows)

`pack_b_only_2d` used to walk each worker's columns one at a time, down all
the rows. That streams the whole of A through the cache once per column. From
about 2000 rows A no longer stays in L2 between columns, and f32
2500x3000x127 ran 10% slower than 1000x3000x127 (0.89x of torch).

When every column a worker owns fits in 1 MB once packed (half of L2) and
there are more than 8 row blocks, the worker now packs all its columns up
front and sweeps them in groups of 8 row blocks (48 rows). The group's A rows
stay in L1/L2 across the worker's columns. Past that budget (deeper K) the
packed columns themselves would spill, so the old column walk stays.

Groups of 4, 8, 16 and 48 row blocks all gained at K=127; 8 was best. At
K=512-1024 with blocking forced on, the run lost 4-19%, which is what the
1 MB budget excludes.

The blocked grid also beats the packed prefill path on even column splits,
so `_square_ish` and `_wide_n` (m > 192, B over the small-box cut) now take
it whenever it runs row blocked (`_grid_row_blocked`). f32 only; f64 read
level within the host's noise on those new routes. Gate vs main (alternated
built binaries, with an A/A copy), f32: 2500x3000x127 1.13x, 4000x3000x127
1.15x, 3000x3000x200 1.09x, 2000x6000x127 1.08x, 1000x3000x40 1.07x,
8000x1000x128 1.06x, 2048x2048x128 1.05x, 4096x4096x64 1.04x; level on
2048^3, 1000x1024x1024 and 600x640x1600. f64 on routes already on the grid:
2500x3000x127 1.24x, the rest level.

## bf16 AMX: masked pack of a ragged panel, M split with few row blocks

Two fixes for bf16 shapes whose N is not a multiple of 16 or whose M has
fewer 32-row blocks than workers:

- The VNNI pack copied the partial trailing 16-column panel one element
  at a time, once per row pair. With N = 31 and K = 3000 that cost more
  than the tile FMAs (80x31x3000 ran at 40% of N = 32). It now takes two
  masked loads and one interleaved store, like the full panels.
- With fewer 32-row blocks than workers the kernel always split N, and a
  narrow N then had fewer j-tiles than that: 80x32x3000 ran on one
  worker. It now splits M when M has more 32-row blocks than N has
  32-column j-tiles.

Dispatch A/B vs main, 8-14 rounds with an A/A copy: 80x31x3000 2.69x
(237 -> 638 GFLOPS, torch ~470), 96x31x3000 2.45x, 100x31x2000 1.97x,
80x32x3000 1.84-2.0x, 300x31x4096 1.62x, 80x64x3000 1.64x, 90x40x3000
1.39x, 96x16x4096 1.28x, 40x31x8000 1.26x, 500x700x500 1.07x, 700x700x700
1.05x; 4096x33x64, 4096x48x64, 2048x33x128, 1000x1000x31 level.

## f32 many rows, wide N, shallow K: pack all of B, split M

With K at most 128 and B of 256-512 KB (the shallow-K no-pack branch takes
B up to 256 KB), writing C costs about as much as the FMAs, and the
column-major 2D grid steps down C a whole row block per tile.
`pack_b_all_msplit` packs all of B once (the workers share the packing by
column panels), then splits M: each worker walks its row blocks across
every column panel, writing C in long row runs while the packed B stays
in its L2. Gated to f32 with M and N at least 1000. Dispatch A/B vs 163,
10 rounds with an A/A copy: 3000x3000x40 1.22-1.31x, 4000x4000x32
1.28x, 8000x1000x128 1.15x, 3000x1000x100 1.10x, 1000x4000x32 1.08x.
Lost or level, left out: a B past 512 KB (2500x3000x127 0.95x,
500x4000x64 0.85x), N under 1000 (1000x600x128 0.90x). Fable suggested
the loop interchange; its C-prefetch variant on the 2D grid measured
level and was dropped.

Review found 1000x1024x128 (B at the 512 KB cap, 1M C elements) at
0.92-0.95x. With B past 384 KB the route now needs 1.5M C elements
(3 << 19), which keeps 1000x3000x40 (1.10-1.22x) and moves 1000x1024x128
back to its old route; 1000x1600x80 and 1600x1000x120, just past the new
floor, read level.

## f64 square-ish: 2D grid from a 5% column imbalance

`_square_ish` sends a shape to the pack-B-only 2D grid when the column split
leaves cores idle. f32 needs a 12.5% imbalance before the grid wins. f64 wins
from about 5%: f64 700^3 (22 columns of 32 on 4 cores, 8% imbalance) ran at
0.88x of MKL on the packed path. Gate vs main (alternated built binaries, A/A
copy): 700^3 1.07-1.23x, 800^3 1.19-1.23x, 900^3 1.05-1.17x, 1200^3
1.13-1.18x, 1500x800x1200 1.08-1.22x. Even and near-even splits (1000^3,
1500^3, 2048^3) keep the packed path; the grid lost 3-11% there.

## f32 near-squares, N 289 to an 800 KB B: no-pack M split

Mid-size f32 squares took the packed grid or the packed prefill path. On
those, B (under 800 KB) stays in L2 for the whole M sweep, so the no-pack M
split (`nopack_gemm[6, 4]`), which re-reads B per row block and never packs
it, is faster. Gate vs main (alternated built binaries, A/A copy): sq300
1.08x, sq320 1.08x, sq352 1.12x, sq384 1.07-1.09x, sq416 1.17-1.20x, sq448
1.13-1.17x, 500x400x400 1.12x. sq384 was the largest f32 loss vs torch
(0.83x). sq490 and sq500 (B ~1 MB) lost on it, and so did N 450 and up near the 800 KB cut (460x450x450 0.87x in review), so N is capped at 448. M is capped at 5/4 N, because
768x384x384 and 1000x400x400 read level.

## Tall K below 192 rows: packed K split

Below 192 rows the tall-K packed path splits only N, in 8*NELTS-wide j-tiles.
With a handful of tiles the last round is lopsided: f32 N=909 is 8 tiles (the
last 13 columns wide), N=1280 is 10, and N=256 is 2, so half the cores idle.
A balanced column split at vector granularity did not help: the narrow
2-vector panels it leaves run below the full tile's rate (73x909x3793 0.92x).

`packed_ksplit_gemm` splits K instead. Each core packs A and B for its own
64-aligned quarter of K, KC=512 panel by panel, and runs the packed j-tile
sweep over all of C into a private partial (core 0 straight into C). A second
pass sums the partials by row bands. Both passes go through one closure type
with a phase flag, so the spinning helpers stay for the sum. KC 128-256 with
full-width B slabs (a Fable idea) read level or slower than KC=512 with
128-column slabs.

In-process A/B over 485 grid shapes per dtype, median on the routed shapes
1.21x (f32) and 1.13x (f64). Alternated built binaries vs main (A/A copy), 36
random shapes, 8-191 rows, K 1024-9000: f32 up to 1.89x (21x553x4892), 1.82x
(48x595x3709), 1.59x (132x357x6728), with none below 0.97; f64 up to 1.75x
(129x293x6244), with none below the A/A spread. f32 73x909x3793 went from
0.80x of torch to about level. Even wide splits keep the packed path, where
the partial sums cost more than they save: f32 at most 32 rows with N >= 2000
(32x2000x8000 0.92x), f64 at most 16 rows or N >= 1500 (8x512x2048 0.86x,
150x1500x3000 0.92x).

## Tall K from 192 to 300 rows, narrow N: packed K split

From 192 rows the tall-K packed path uses 4*NELTS-wide j-tiles, so N up to
640 gives each core one or two tiles (f32 N=320 is 5 tiles on 4 cores). The
packed K split above shares out evenly here too. Route: 192-300 rows (f32) or
192-256 rows (f64), N <= 640, K >= 3073 (f32) or 3000 (f64). From 256 rows,
N=256 and N=512 stay packed (f32 256x256x6000 0.89x in-process), and so does
N < 320. N <= 192 never reaches `_tall_k` (the `n <= 192` branch takes it). Alternated built binaries vs the previous route (A/A copy), 30
random shapes, 185-310 rows: f32 223x268x3949 1.92x, 216x277x8425 1.76x,
226x307x6296 1.71x, 252x513x9590 1.49x, 214x591x3636 1.38x; f64 223x268x3949
1.55x, 216x277x8425 1.54x, 224x390x3971 1.41x. None below 0.97 (A/A spread
0.96-1.05).

## K split: 257-512 rows, and few rows past three quarters of the L2s

`_ksplit_fits` stopped at 256 rows. Up to 32K C elements (so at most 128
columns from 257 rows), the K split still wins once B is large: f32
372x82x5132 1.56-1.89x, 300x100x5000 2.6x, 500x64x8000 1.7x; f64
372x82x5132 1.8x, 300x100x5000 1.8x, 500x60x6000 1.3x. Smaller B lost (f32
400x64x4000 0.90x at 1 MB, f64 500x60x4000 0.87x at 1.9 MB), so from 257
rows B must pass 3/4 of the L2 (f32) or all of it (f64).

The 5-32 row route stopped at three quarters of the summed L2 (6 MB here).
Past that, with K >= 2N, f32 still gains from the K split: 7x385x5017 2.0x
(it was 0.69x of torch), 5x500x8000 2.0x, 32x256x8000 1.6x, 16x385x5000
1.5x, 24x300x8000 1.4x, 8x700x6000 1.2x, 12x400x8000 1.15x. B is capped at
24 MB up to 16 rows and 12 MB above (20x500x9000 0.67x, 30x400x10000 0.75x,
7x1024x8000 0.73x lost), and with 17+ rows N stops at 320 (20x400x7000 0.70x,
20x400x6000 0.79x in review). f64 lost on this band, so it is f32 only.

### AMX: C writes on a tall M with a shallow K

On large bf16 shapes with a shallow K, oneDNN ran 1.25-1.6x ahead of us
(2425x1170x408 2.5 against 3.95 TFLOPS). Ablations inside the kernel put the
gap in writing C: skipping the narrowing into C made 2425x1170x408 1.45x
faster, and narrowing into an L1 dummy 1.35x. Split by N, each worker stores
32-column strips whose lines sit a C row apart and arrive by RFO from L3,
which no hardware prefetcher follows; on 2425x1170x408 the narrowing took
289 us split by N against 108 us split by M. Three changes:

- `_amx_rows_own_c`: with at least 8 A blocks per worker and all of B packed
  within 5/8 of the L2, the workers split M and each packs the whole B as
  one group, so each owns whole C rows.
- The whole-B pack runs 8 j-tiles at a time, to keep the store streams
  within what the cache follows.
- `_amx_pf_c`: once C is past 1 MB, prefetch for write the lines a block is
  about to store, while its last tile products finish.

bf16 3545x1385x226 1.69x, 1500x1500x200 1.55x, 8192x512x128 1.54x,
5089x2008x137 1.42x, 2425x1170x408 1.31x, 2799x1986x282 1.20x, 832x5028x147
1.22x; 2048^3 and 4096x4096x1024 level; 44 shapes with no loss past noise.
The arithmetic order is unchanged, so results are bit-identical. Ruled out
by measurement: huge pages on C, non-temporal stores, deferred row-wise
narrowing, next-A prefetch, packing A (0.6x), a shared packed B (0.8-0.97x).
Found in a Fable 5.2 consult.

### Few rows over a wide N: prefetching column split

With a few rows each element of B feeds only m FMAs, so these shapes run at
the speed B comes in from L3. The packed kernels copy B into panels first,
and on f32 9x5454x400 that copy (about 80 GB/s) took 100 us of the 174 us
while the FMAs waited. The plain column split (`nopack_ncols_gemm`) skips the
copy but walks B 3-4 cache lines per K step at the stride of a whole B row,
which the hardware prefetchers do not follow. Reading the B bands alone ran
at 105-156 GB/s on four cores, so bandwidth was not the wall.

`prefetch_ncols_gemm` (matmul/kblock.mojo) splits C's columns over the
cores in whole vectors and walks each band K panel (512) by K panel, one
NR-wide column panel at a time, with every row block of C run over that
piece of B before the next. The first row block prefetches the B row 8 K
steps ahead, the later ones 4. Row blocks are made even (R = ceil(m /
ceil(m / 9))) on an R x min(4, 28 / R) vector tile. Results are bit-identical
to the packed kernels' (same K order per element).

Routed for f32 with 2-64 rows and f64 with 2-16 rows, N >= 256 above M,
K >= 32, M*N*K >= 2^22, B up to 64 MB (past about 100 MB the K split won in
review, f32 9x3000x30000 0.81x): f32 9x5454x400 2.1x (230 -> 480 GFLOPS, torch 300),
11x2121x857 2.4x, 15x4784x165 1.85x, 9x1583x3162 1.83x, 8x3050x4267 1.65x,
47x2434x448 1.43x; f64 15x1731x313 2.4x, 5x869x1059 2.6x, 2x3841x4404
2.0x, 13x3713x1495 1.6x; 66 random shapes in the band 0.97-2.6x. f64 from
17 rows lost (36x6986x104 0.66x, 65x4307x213 0.62x), f32 past 64 rows read
mixed, and N in 512-column steps (B rows 2 KB apart) lost (12x512x2000
0.71x, 16x1024x1000 0.78x). Idea and prototype from a Fable 5.2 consult.

### f32 few rows, shallow K, wide N past 2 MB

The f32 column split for up to 32 rows with K <= 256 stopped at a 2 MB B
(3-8 rows: 2 MB, 4 MB at 3-4 rows). Past it the packed routes ran these at
160-280 GFLOPS where torch reaches 400-580. The column split keeps winning
while each core's quarter of B fits half its L2 (4 MB of B), and up to 8 rows
(one row block) to 6 MB: 8x6000x150 1.99x, 6x6898x87 1.90x, 3x8454x165
1.94x, 5x6215x128 1.97x, 24x3000x200 1.23x, 21x6748x92 1.22x, 13x5850x114
1.36x. Past 6 MB at 8 rows it lost (8x9000x200 0.77x in review). N stops
at 9000 (8x9500x200 0.72x, 25x9323x105 0.89x past it), C at 200K elements
near the 4 MB B (31x8990x110 0.95x), and K at 256 (3x3536x437 0.85x).

### f64 few rows, N 64-400, B past 6 MB

The few-row split routes stop at three quarters of the summed L2 (6 MB),
and the f64 few-row packed K split covers 6-16 rows only from N 256 with
K >= 4000. Below that N, or K, f64 with 5-16 rows ran the packed routes at
50-70 GFLOPS (6x322x3760 43 against torch 81). It now splits K: the no-pack
split up to 6 rows (one row block), the packed split from 7. 6x322x3760
1.89x (level with torch), 6x289x3238 2.85x, 5x138x9644 2.41x, 7x286x3355
1.91x, 1.22-2.85x on 28 random shapes. N 64-127 joined after review: 10x127x7000
1.66x, 6x64x13000 4.0x, 15x75x26039 1.90x, 1.35-4.0x on 24 random shapes.

### Narrow N, deep K, B past the K-split cap

`_ksplit_fits` stops at half the L2 per core (4 MB of B here). Past it,
narrow N (48-192) with 33-256 rows fell to `_thin_n` or the n <= 192 packed
tile, which split only rows or a few j-tiles and streamed all of B from L3 per
core: f32 120-170 GFLOPS (35x170x6862 151, torch 355). Splitting K streams B
once. f32 takes the no-pack K split up to three quarters of the summed L2
(and at any B for N 48-63), then the packed K split: 35x170x6862 3.0x,
100x106x12965 3.0x, 197x117x28437 3.2x, 122x71x15729 3.3x, 60x56x40000 2.8x,
1.8-3.4x on 26 random shapes. f64 takes the packed K split with 33-127 rows
(and 17-32 rows past 6 MB): 120x66x11071 2.5x, 82x70x15097 2.5x,
24x150x10000 1.8x, 1.4-2.5x on 22 random shapes. f64 from 128 rows is the
thin-N deep-K route's (and read level here), f32 from 257 rows likewise.

### f32 wide N with 40-192 rows: 2D grid

Below 192 rows `_wide_n` ran the N-parallel packed kernel, which packs A on
every worker and leaves a lopsided last round of 8*NELTS j-tiles (f32
41x1609x1037 ran at 0.56x of torch). With 40-192 rows and K up to 2048 f32
now takes the pack-B-only 2D grid, which splits rows too: 41x1609x1037
1.3-1.8x, 60x1100x1000 1.5x, 175x1061x1048 1.58x, 150x1565x724 1.47x,
139x2098x878 1.29x, 1.0-1.6x on 50 random shapes. Fewer rows read level or
lost (22x915x1599 0.91x), and K past 2048 lost (44x3873x2642 0.91x). B
stops at 16 MB under 128 rows (41x6111x1018 0.94x past it) and at 48 MB from
128 rows (130x9000x2048 0.97x past it).

### f32 tall K: ragged last j-tile counts by its width

Below 192 rows `_tall_k` sends a shape to the 2D grid when its 8*NELTS
j-tiles split unevenly over the cores. It counted whole tiles, so f32 N=416
(4 tiles, the last 32 wide) looked balanced while one core idled most of the
round: 84x416x455 ran at 0.72x of torch. In f32 below K = 1024 the test now
weighs the last tile by its width: 84x416x455 1.34x (level with torch),
158x450x537 1.35x, 181x401x527 1.49x, 60x900x1000 1.24x. From K = 1024 the
packed K split held (65x416x1200 grid 0.90x), and f64 read mixed (84x416x455
0.95x, 38x678x769 1.23x), so both keep the whole-tile count.

### K split: column chunks for slices past the L2

`ksplit_gemm` gives each core a K slice of B and runs every MR-row block of
C over it. When the slice is larger than the L2 and C has more than one row
block, each block fetched the slice from L3 again (f32 10x943x4156: a 3.9 MB
slice per core, read twice, 0.69x of torch). The slice is now walked in
column chunks of at most half the L2, all row blocks per chunk: 10x943x4156
1.29x, 16x943x4156 1.5x, 24x300x8000 1.56x, 12x400x8000 1.25x, 7x385x5017
1.19x. Chunking slices between half and all of the L2 lost on N = 256
(32x256x8000 0.94x), so that range is left as it was.

### f64 shallow K with N above M

With K up to 32 and N above M, f64 used to take the wide-N path, which packs
B for FMAs that cost less than writing C. The M-parallel no-pack kernel
(6 rows x 4 vectors) over an L2-resident B wins there: 732x1869x14 101 -> 176
GFLOPS (torch 173), 900x1700x8 2.1x, 1500x2500x12 1.7x, 2000x3000x16 1.4x,
1000x2000x32 1.16x, 1.1-1.9x on 30 random shapes in the band. Under 480 rows
K from 16 up lost (217x1626x32 0.86x), so there K stops at 14. B stops at
768 KB (400x6000x24 0.89x, 500x8000x32 0.63x), and K past 32 read level or
lost (1000x1869x50 0.91x).

## f64 narrow N: K-panelled no-pack, wider grid bands

Two f64 holes below N = 192 showed up in the second SOL survey (2145x40x4656
at 0.56x of torch):

- N < 64 on the M-parallel no-pack kernel with B past 1 MB: every 6-row block
  streamed all of B, which fell out of L2 next to the streaming A rows (139
  GFLOPS; 600x64x9000 ran 70). `nopack_gemm` takes a `KC` parameter: each
  band sweeps all its row blocks over one 1024-deep panel of B (512 KB at
  N=64) before the next, adding onto C from the second panel on. 3984x44x9645
  2.58x, 2145x40x4656 1.5x.
- N 65-192 on the packed fallback (16-column j-tiles, KC=256): from 100 to 255
  rows it fell to 65-120 GFLOPS once K passed ~700, and from 256 rows once K
  passed 4096. The pack-B-only grid now also takes f64 at 100-255 rows with K
  900-4500, at 64-255 rows with N >= 160 and K <= 4500, and from 256 rows up to
  K = 5120.

Alternated built binaries vs main (A/A copy), 36 random shapes at 64-300 rows,
N 60-192, K 500-5500: 169x124x1270 1.85x, 191x107x930 1.76x, 177x99x976
1.75x, 274x149x4795 1.64x, 218x181x3231 1.59x, 149x175x4257 1.36x; and 36 at
64-4000 rows, N 65-192: 641x87x4468 2.57x, 2328x138x4676 2.30x, 2276x120x4332
2.26x, 2236x122x4588 2.10x, 825x142x4220 2.09x. Nothing below 0.97 on the
route (two flags on the old grid band read 1.00-1.01 on 12 rounds).

## f32 thin N, 49-127 columns: 6x4 tile, grid from 1024 rows

Thin f32 N that is not a multiple of 64 ran the 10x2 no-pack tile, which
sweeps N in 32-column passes. From N = 65 the 6x4 tile (64 columns, 4 B
vectors per 6 A broadcasts) is faster, except at N = 96 (three full 10x2
passes, level). From 1024 rows the pack-B-only grid beats both for N <= 64
and N > 96, from K = 256 (below it the grid lost, 5000x120x64 0.83x).
Alternated built binaries vs main (A/A copy), 32 random shapes,
64-5000 rows, N 40-127, K 128-4000: 85x103x1273 1.19x, 377x104x2361 1.16x,
546x106x2501 1.16x, 1174x104x1260 1.15x, 1692x62x305 1.15x, 456x104x1663
1.14x, 132x110x1202 1.13x; none below 0.96 (N=96 and N<48, both off the
route). f32 1454x91x1224 was 0.83x of torch in the SOL survey.

## f64 6-16 rows, N 256-800, deep K: packed K split

The f64 few-row routes (column split, no-pack K split) ran at 40-100 GFLOPS
on 6-16 rows with N 256-800 and a deep K, where 24 rows already reach 150
(6x519x5912 was 0.79x of torch). The packed K split keeps the full 6-row tile
busy on each core's quarter of K. Route: 6-16 rows, N 256-800, K >= 4000 (K
>= 2500 from N=400). In-process it read level at 24 and 32 rows, lost at
N=1024 and up (8x1024x3000 0.90x), and lost at K=2500 with N=300 (0.74-0.82x).

Alternated built binaries vs main (A/A copy), 30 random shapes, 4-20 rows,
N 200-1000, K 2000-10000: 7x275x7165 1.90x, 16x297x8924 1.83x, 9x320x8005
1.72x, 13x391x6277 1.48x, 9x548x8724 1.35x, 11x591x9843 1.31x, 7x435x7037
1.19x, 14x474x8089 1.12x. Three flags off the route (5x639x8571,
7x950x2659, 20x758x3245) read 0.99-1.02 on 12 rounds.

## Many rows, narrow N, B past the L2: K split

N between 48 and 192 columns takes the M-parallel thin routes, which stream
all of B from L3 once per row block. Once B passes the L2 they slow down as it
grows: f32 432x79xK ran 212 GFLOPS at K=4000 and 109 at K=10000 (torch 428 on
432x79x7239, the largest loss in the SOL survey). Split by K, each core keeps
its quarter of B in its L2. f32 takes the no-pack `ksplit_gemm[6, 4]` from 257
rows with B between the L2 and three quarters of the summed L2s (near the full
sum it lost, 300x192x10900 0.76x). f64 takes the packed K split
from 128 rows, N >= 64, K >= 5000 (at K=4000 it lost, 700x144x4000 0.83x;
N=50 lost too, 300x50x7000 0.81x).

Alternated built binaries vs main (A/A copy), 30 random shapes, 129-3000
rows, N 40-200, K 1500-12000: f32 678x98x10931 3.44x, 757x92x8601 3.00x,
1662x84x8463 2.95x, 972x120x11825 2.92x, 1987x138x8348 2.71x, 753x99x5370
2.56x; f64 1662x84x8463 2.22x, 757x92x8601 2.17x, 1987x138x8348 2.05x,
225x87x11011 1.99x, 1814x107x7637 1.88x, 150x145x5998 1.80x. Nothing on the
route lost; three f32 flags off the route (149x58x8817, 195x53x4687,
150x145x5998) read 1.00-1.02 on 14 rounds.

## Few rows over a B past the L2: read B in row order

With 2 to about 32 rows, each element of B feeds a handful of multiply-adds,
so the call runs at the speed B arrives. The packed and K-split kernels sweep
B in panels a few vectors wide and hundreds of rows deep. Every K step jumps a
whole row ahead, and one core of an Emerald Rapids VM took in 10-15 GB/s that
way.

`row_stream_gemm` (matmul/rowstream.mojo) takes 24 rows of B at a time and
moves along them with a tile of 9 rows x 3 vectors, so the core sees 24
sequential streams and prefetches 384 bytes ahead on each. C is loaded and
stored once per 24 K steps from a block of columns that stays in L2. On several
cores K is split, each core fills a private partial C, and the cores add the
partials up a band of columns each.

The 9 x 3 tile (matmul/walktile.mojo) keeps one moving pointer per three rows
of A. Addressed as row * stride, the same tile spills row addresses.

Emerald Rapids VM, 4 cores, separate processes against main in random order,
random shapes inside the gate:

| cores | shapes per dtype | f32 | f64 |
|---|---|---|---|
| 4 | 21, B of 6-24 MB | 0.96-5.4x, median 1.2x | 1.07-4.5x, median 1.4x |
| 1 | 18, B from 4 MB | 1.01-2.14x | 1.01-1.85x |

The prefetch follows the next K rows once it runs past the end of a row. Before
it did, a narrow N demand-missed the first lines of every group of rows
(18x85x7562 on one core: f64 46 to 54 GFLOPS, f32 96 to 119). With that, smaller
Bs gain too: 1.32x on average in f64 on one core from 1.2 MB of B, and on 4 cores
1.23x in f64 and 1.17x in f32 where K is several times N. A rest of fewer than 12
rows joins the last group. On its own it cost a pass over C for a few K steps
(f64 28x5000x30 on one core 0.94x of the older route, 1.09x joined). With that, one
core also takes N from 4500 at K 8-32 whatever the size of B, 1.1-1.2x on average.

From 33 rows of A on, the wait for B spreads over more work and the passes over C
cost more, so B goes 72 rows at a time (33x722x1907 f64 on one core: 60 GFLOPS with
24, 62 with 72, 55 on the older route; 60x2133x167 55, 65 and 60). That carried the
route to 128 rows. Random shapes, separate processes against main: one core 1.12x
on average in f64 and 1.14x in f32, 4 cores 1.32x and 1.29x where K is at least 7 N.
A narrow N under 64 rows had been the worst case: 33x30x25000 f64 ran 5.4x faster
on 4 cores and f32 33x30x45000 10x. The drop starts where B passes half of the cores' L2s together
(4 MB). From 64 rows the M-parallel kernel for a narrow N wins and keeps those.

Narrow N over a very deep K gained most, since the panels there fell to 10-50
GFLOPS: f32 10x14x525436 8.0x, 18x61x81280 4.5x, f64 23x32x61179 3.3x.

10x2847x2721 went from 31% to 44% of the FMA peak in f32 on 4 cores (20% to
43% on one). Reading B alone, with no arithmetic, takes a large part of the
rest: the kernel is close to the time to stream B plus the time to compute,
and software prefetch did not make the two overlap.

What bounds the gate (`row_stream_ok`): a wide N over a short K spends its time
adding the partials (18x8346x497 0.84x), and past 20 rows the other routes hold
until B is far past the L2 or K is four times N on 4 cores (28x1000x2100 0.93x). Up to a B the
cores' L2s hold together, each core keeps its slice in its own L2 and the
column panels win (4x97x16751 0.75x). A split of N instead of K lost
nearly everywhere: each core then reads short pieces of every row.

### The same for f16 and bf16

matmul/widestream.mojo walks B the same way for the two dtypes that compute in
f32: 24 rows of B side by side, widened as the tile loads them, C in f32 in the L2
until K is done. The kernels before it read B in column strips of up to four vectors
by 256 rows, which one Emerald Rapids core brought in at about 10 GB/s even from
the L2 (2x2556x280: 13 us on four cores, 90 to 150 us on one, now about 50).

Taken from 2 to 12 rows of f16 (20 on four cores over 40 MB of B) and 2 to 6 rows of
bf16, once B is around the size of the L2 of the cores at work (from 0.6 to 3 MB on one,
5 to 10 MB on four; bf16 with 5 or 6 rows 40 MB); `wide_stream_ok` has the limits and
the numbers. Within them 1.3 to 1.45x on average, up to 3.7x.

Two things that mattered:

- Software prefetch near the end of a row has to jump to the first columns of the next
  group of rows. Without that, C under about 1500 columns read 0.7 to 0.9x instead of
  1.1 to 1.5x.
- On four cores a split of K beats a split of the columns (1.5x against 1.0x),
  although the cores have to add up their parts of C afterwards. With a very wide C and a
  short K that turns around (f16 5x100000x32 0.41x of main), so those are out.

Tried and left out: `vdpbf16ps` on pairs of rows of B for bf16. It halves the vectors
to multiply, but each instruction takes longer than an FMA here, and it read 0.65 to
1.0x of the FMA version on 16 shapes.

## Shallow K over a big C: write C in row order

The other f32 and f64 routes finish a column tile over all rows before they
start the next one. On C that is three or four vectors per row, each row on a
page of its own. While C sits in the caches this costs little. When C comes
from memory the prefetchers find no stream in it, and with K under about 100
there is too little arithmetic per element of C to hide the wait. One core ran
332x8180x58 in f64 at 37-41% of the FMA peak that way, and at 78% once C had
settled in the L3, which on this VM took about 20 calls in a row.

`row_order_gemm` (matmul/colblock.mojo) cuts N into blocks of up to 60 vectors,
copies that part of B together (at most 384 KB, so it stays in the L2), and
sweeps each block of 9 rows across the whole column block. C is then written in
runs of up to 3840 bytes. On several cores the tasks are column blocks times
bands of rows, taken from a shared counter, and each core has its own copy of
the block of B.

Emerald Rapids VM, separate processes against main in random order, random
shapes inside the gate, calls in a loop:

| | f64 | f32 |
|---|---|---|
| 1 core | mean 1.68x, best 5.5x, lowest 1.01x | mean 1.24x, best 4.5x, lowest 1.02x |
| 4 cores, 80-300 rows, N from 7500 | median 1.12x, best 1.57x | keeps its route |
| 4 cores, 2500+ rows, N 1400-3500 | median about 1.2x, best 2.7x | keeps its route |

With the caches evicted before each call, one core gained 1.8x in f64 and 1.5x
in f32.

The copy of B is laid out tile by tile, so that a tile reads one run of memory
and not one per row of B: 1.02x in f64 and level in f32 on 60 shapes of the
ranges above.

One core gains long before C leaves the caches. MKL was 1.1-1.3x ahead there for
K of 14-60 once C passed about 1 MB. From 450 rows, 150 columns and 0.7 MB in f64
(650 rows, 240-2000 columns, 1 MB and K up to 66 in f32), and in f64 also from 80 rows
by 2800 columns, the row order is the route now (`_row_order_serial_ok`). Granite
Rapids, separate processes against main, random shapes in and around these limits:

| | f64 | f32 |
|---|---|---|
| in a loop, tall C | mean 1.05x, best 1.24x, lowest 0.95x | mean 1.04x, best 1.16x, lowest 0.95x |
| right after a large product, tall C | mean 1.07x, best 1.22x | mean 1.06x, best 1.27x |
| in a loop, wide C | mean 1.05x, best 1.48x, lowest 0.97x | keeps its route |

What did not work: sweeping B where it lies, without the copy (its rows are a
page apart and it loses on several shapes), a B block of 2 MB (it falls
out of the L2, 1024x1024x256 0.58x), and f32 on 4 cores (0.90-1.03x),
where the four cores already keep up with C.

## Small f32 and f64 products: even tiles, picked per call

The serial 6 x 2-vector kernel and the no-pack splits run one tile shape and
leave a short last row block and a narrow last column tile. 10 rows run as 6 +
4 and the 4-row block does 8 FMAs per K step where 24 fit in flight. matmul/
smalltile.mojo cuts M into even row blocks and N into even column tiles, and
picks the tile from the shape: 14 x 2 for up to two vectors of columns, 6 x 4
for four, for up to 6 or 10-12 rows and for a short K, 9 x 3 for the rest. The
last row block of a tile prefetches the next tile's columns of B while two
tiles' worth fits in 48 KB, worth up to 9% once B is past the L1 (f64
10x269x42). The two tall tiles work because of the pointer-walking tile of matmul/walktile.mojo.
Addressed as row * stride they spill, which is why they lost in earlier trials.

Emerald Rapids VM, separate processes against main in random order, 50 random
shapes of 2^8 to 2^20.5 multiply-adds, plus an A/A copy of main (0.97-1.03):

| | f32 | f64 |
|---|---|---|
| 1 core, in a loop | median 1.12x, best 1.6x | median 1.08x, best 1.5x |
| 4 cores, in a loop | median 1.19x, best 1.6x | median 1.09x, best 1.8x |
| 4 cores, right after an f32 300^3 | median 1.16x | median 1.09x |
| 4 cores, 2 ms idle before each call | median 1.14x | median 1.15x |

Right after a big call the static row split is bimodal: f32 38x29x174 read 0.77x
in one run and 1.12x in the next, its neighbours 0.8-1.56x.

What did not work: sweeping one row block across all of N for a short K (0.8-1.0x
of the column walk except on a 2 MB C), and picking the tile with a cost model.
Its divisions took 60-90 ns of each call, and it chose 14 x 2 on a wide N, where
that tile won by at most 4% and lost up to 18% to 6 x 4.

### Products of 1 to 20 us that stayed on one core

A short K, half a tile of columns and N in one vector ran on one core on every
machine. `_tiny_split` in dispatch.mojo now splits their rows, or the columns of
a wide C, when the pool is up. Granite Rapids VM, 4 cores, separate processes
against main in random order, 25-40 random shapes per cell:

| | f64 | f32 |
|---|---|---|
| in a loop, rows split | mean 1.25x | mean 1.29x |
| in a loop, columns split | mean 1.36x | mean 1.27x |
| right after an f32 300^3 | mean 1.05x | mean 1.20x |
| 2 ms idle before each call | level | level |
| 1 core, N in one vector, in a loop | mean 1.09x | mean 1.09x |

The first try lost up to 3x on one shape in ten, always the same ones. With a K
of 2-7 the split got only 2 or 3 workers, since the share per worker counted
multiply-adds alone. An item without a core of its own goes to whichever helper
is first, so its rows of C moved between cores from call to call. The share now
counts the loads and stores of C as 12 more steps of K, and so does the head
start in rows that the caller gets while the helpers wake up (1.07x). A few
shapes of 1-3 us still lose, f32 357x18x6 0.8x in a loop and f64 11x985x3 0.8x
after a big call.

## Small bf16 products: AMX while the tile unit is awake

Under 2^19 multiply-adds the dispatch used the AMX tiles only from 32 rows, so
24x64x64 ran on AVX-512 and took longer than 32x64x64. In a loop the tiles win
from 9 rows once a product is large enough for its count of tile products
(`amx_small_bf16_ok` in matmul/amx.mojo). Called on its own the same product
loses: the core powers the tile unit down when idle, and the first tile product
then waits 2-5 us.

`amx_awake` decides from the time since the last such call. Within 60 us of the
one before, the third call in a row goes to the tiles. Up to 0.4 ms apart, a
product of 2^17 or more goes at once, since one call earns the wait back.
After a longer pause only products near 2^19 with tiles at least half full do.
Every core powers its own unit, so each keeps its own time and count on its own
cache line.

The two routes add in a different order and `tdpbf16ps` flushes subnormals, so
the same small bf16 product can differ in its last bit from one call to the
next. Larger products already do, when the pool goes from cold to warm.

Emerald Rapids VM, separate processes against main, in a loop: 16x64x64 1.9x,
24x64x64 2.7x, 20x100x100 3.2x, 31x128x64 4.8x, and 60 random shapes of 2^13 to
2^21 multiply-adds 1.39x in the geomean, 0.95x at worst. Right after an f32
300^3 call the 60 read 1.05-1.08x, after a 2 ms sleep 0.97-1.04x (A/A 1.00-1.03).

Two things that did not work: asking the clock on the 32-row shapes that always
ran on the tiles (up to 10% on a 500 ns call), and keeping those off the tiles
after a pause (0.4-0.9x right after an f32 300^3 call).

Since `bf16_pick` (matmul/bf16pick.mojo), products of 4 columns and 4 deep up
(to 2^19 multiply-adds on several cores, 2^20 on one) give `amx_awake` an
estimate of what the tiles save, and after a pause that alone decides: from
0.75 us up to 0.4 ms after the last call (1.2 us on one core), from 3 us later
on. The estimate is a weighted count of tile products, tiles packed and rows of
C, fitted to about 1100 random shapes for each kernel.

The tile unit also dozes within a call. About 500 clock ticks (0.2 us) without
a tile product put it to sleep, and the next product then waits another 570,
whatever loads and stores of tiles ran in between. A copy of A or B is long
enough for that, so `bf16_rows_gemm` sends a spare product every 4 KB it copies
(1.13-1.15x on small shapes; every 1 KB 1.07x). One spare product ahead of the
copy does not help, and neither does it in the few-row and f16 kernels. Loading
a tile config costs about 60 ns, so it is compared first and stays loaded
between small calls on one thread.

## The speed check on fixed shapes, and what it found (December 2026)

Speed PRs were judged on random sizes of the kind each one aimed at. Main then turned
out slower than a version four days older on shapes nobody had timed.
`bench/regress.py` times 262 fixed shapes per dtype against any older version: a grid,
round sizes, edges just off a multiple of the tile, and deep or large ones. The two
builds take turns in processes of their own, a second copy of the old build shows the
noise, and whatever looks slower is timed again in new processes, longer when close.
Against the version of December 24 (94366c1), Emerald Rapids, 4 cores in loops, 104 of
904 pairs of shape and dtype were slower. The causes:

- **f32 with N of 128, 192 or 256** (0.8-0.9x): the copy-as-you-go tiles of
  packtile.mojo. In columns of whole 4-vector tiles `nopack_gemm` never needs the
  narrower tiles that make it slow elsewhere. At N = 256 it leads from 256 rows on, and
  the copying tiles by 5-10% below that. The same rule for f64 lost at N = 256
  (512x256x256 0.82x), so f64 keeps the tiles.
- **Small f16 products with round sizes** (0.4-0.9x): the estimates of f16pick.mojo
  were fitted to kernels taking turns in one process. In loops of their own the tile
  kernels on one thread take 1.4 to 1.8 times as long next to AVX-512. From 2^18
  multiply-adds such a pick now has to win with that factor on. Raising the estimates
  of the tile kernels on four threads too gave 2 to 9 slower shapes, different ones on
  three machines of the same model, because the tile unit's speed differs between
  them, so those stay.
- **bf16 with 65 to 100 columns and a deep K** (0.87-0.92x): comparing the tile config
  before loading it (`_amx_load_config`) changed how the compiler laid out the sweep
  that follows. Moving the stack made no difference, and neither did jumping over the
  new lines in the binary. The large products gain nothing from the comparison, so
  they load the config straight away again. Running the sweep as a function of its own
  was the other way tried: it got half of the loss back on some shapes and cost 1.1x
  on narrow ones.
- **bf16 near 128x127x128** (0.63x): the row bands of bf16few.mojo, see above.

Run on PRs 407 (f32) and 420 (bf16) alone, the check finds both.

A second pass took the rest, and one core for the first time. There 31 of
1064 pairs were slower (bf16 128x32x256 0.69x, the other dtypes 0.91x and better). The
causes:

- **f32 and f64 from 100 rows over a B of 64 KB (f32 more than 64 KB)** (0.83-0.92x, 27 shapes in
  f32): the row bands of `_row_bands_ok`, tuned on Granite Rapids. They read B in place
  for every row block, which on Emerald Rapids costs more than the packing of the
  routes below. f32 keeps them on parts with AMX-FP16, where they are 1.02x ahead,
  and at exactly 64 KB, where the same shape read 0.9x in five runs and 1.1x in two.
  There whole 4-vector tiles of columns leave them from 200 rows (0.8-0.94x of the time).
  At 32 KB the machines disagree: 256x128x64 without the bands is 1.28x on one and 0.95x on
  another that runs these shapes almost twice as fast. Those stay on the bands.
- **bf16 with 17 to 64 columns and K from 192** (0.7-0.9x): the row split copies A,
  the main sweep reads it in place. On whole tiles one thread of the sweep beats four
  of the split from 112 to 192 rows.
- **bf16 with K 10 to 15, 2^19 to 0.85M multiply-adds** (0.4-0.7x): on four threads the
  row split takes 5 us in one run and 15 us in the next. The cause is unknown. AVX-512
  takes 6 us every time.
- **f16 with 1000 rows and more, up to 128 columns and a deep K** (0.88-0.95x): the
  half-size K chunks of `f16_hilo_gemm`. They keep a B of many columns in the L2, and
  a narrow one was never too large for it. The first version took fewer rows
  too and slowed 64x64x512 by 1.5x on 4 cores. One gate run on a noisy machine had
  missed that, so a change needs runs on two machines or more.
- **f32 and f64 just past 2^15 multiply-adds** (32x32x32 0.9x): 60-80 ns of gates in
  `_cascade`. `matmul_dispatch` now picks the small sweep itself up to 2^16.
- **f32 on one core with 64, 128, 192 or 256 columns** (0.93-0.96x, 20 shapes): the
  copying tiles and even sweeps again, against whole 4-vector tiles of `nopack_gemm`
  (`whole_tiles_lead`). The first version also took 128x256x512 (0.87x of main),
  512x64x64 (0.95x) and 32 rows (0.95x), hence its limits. In f64 the same rule reads 0.98x, so f64 stays.
- **f32 and f64 with K 12 to 14 on 4 cores** (f32 0.76-0.97x, 10 of 10 shapes): the
  kernel that keeps B in registers has only two vectors of sums at that K. One core
  keeps its FMAs busy by working on many rows ahead, and the pool's helper on the same
  core probably takes half of the room for that. With the pool out of the way, on one
  core, the kernel leads by 1.05x and stays there (`short_k_ok`). It also stays on
  Granite Rapids, where it leads on 4 cores as well (37x35x14 1.17x), and for one vector
  of columns (228x8x13 1.2x) or up to 16 rows (16x53x14 1.06x). None of the fixed
  shapes had a K under 32, so the check has 36 more.

Left as it is: bf16 on one core with 32 or 64 columns in whole tiles and K 64 to 160.
`bf16_pick` takes the row split, the main sweep reads A in place, and the two change
places with the state of the machine. 128x32x128 runs at 0.77x of December 24 in some
runs, and in others the sweep loses 1.07-1.25x there.

How much of a loss shows depends on the machine and the hour. 256x256x64 took 23 us on
one machine and 15 us on the same one an hour later. The f32 row bands over
whole 4-vector tiles were level in some runs on Emerald Rapids and 0.8-0.9x in others.
f16 64x64x512 got 1.5x slower and passed the check on one noisy machine. A gate needs
runs on two machines of a model, at least.

## Timing the routes at run time (December 2026)

After those fixes 39 of 1208 pairs of shape and dtype on 4 cores were still slower than on
December 24 on both machines timed, most of them small f16 and bf16. Every rule by shape
that was tried for them lost on another machine of the same model. So for these ranges the
library times its routes in the caller's own loop and keeps the fastest
(matmul/trial.mojo):

- f32 and f64 on 4 cores, 2^19 to 2^27 multiply-adds, where the row bands and the copying
  tiles meet the packing routes (`_trial_routes`). They give the same bits.
- f16 on bf16 tiles with K from 32, 2^15 to 2^23, and bf16 on several cores, 2^21 to 2^23
  (`_tile_trial`). These routes round differently, so the last bits of a result can change
  within a loop.

What the timing has to respect, each found by losing without it:

- **Only one thread calling in a loop.** With 4 callers the winner of a loop lost up
  to 2.7x in f16, and with calls 200 us apart 1.2-1.5x. `trial_enter` sees both, and such
  calls take the default route.
- **Time to settle.** A route on 4 cores after one on a single core runs at half speed for
  50-100 us (f16 32x64x128 4.5 us, then 2.4 us). Each turn starts with calls that
  don't count.
- **Two wins in a row.** The first calls of a program can run at half speed (f32 1603x88x116
  118 us, then 58 us).
- **bf16 under 2^21 stays out.** Up to 2^19 it runs on one core, and with the trial it took
  up to 1.7 times as long (32x64x64). Between the two
  more shapes lost than gained (183x110x43 1.2 times as long).
- **The same thread count in a trial and after it.** The main tile sweep picks its own
  from what ran before, so a trial timed it on four threads and the loop ran it on one.

What it gives: small f16 products that took 1.2-1.4 times as long as on December 24 are at
1.02-1.11 (128x64x32, 32x64x128, Emerald Rapids), and bf16 gains up to 1.8x over the fixed
rules (256x64x256, Granite Rapids). A call that asks costs about 50 ns more.

Adding the calls slowed shapes that never use them, by 5-11% (f64 16x53x11 and 128x32x32,
f32 200x53x12). `pack_tile_bands` and `pack_tile_split_gemm` got a second caller, so the
compiler stopped inlining them into `_cascade`. The first is inlined by order now, and a
trial gets to the second through `_cascade`. For the same reason `matmul_dispatch` only tests the size and leaves the other limits to
`_route_trial` and `_tile_trial`.
