# Competitors on Granite Rapids (2026-12-10)

`bench/competitors.py` runs OpenBLAS (NumPy 2.5.5, scipy-openblas 0.3.34), Intel
MKL 2026.2 (cblas via ctypes) and PyTorch 2.15 (oneDNN) on the 16
`bench/focus.mojo` shapes in f64, f32, bf16 and f16. Machine: Xeon @ 2.30 GHz,
CPU model 173 (Granite Rapids), 4 cores, KVM, 8 MB L2 total, 504 MB L3, AMX
with bf16 **and fp16** (`amx_fp16` is hidden from `/proc/cpuinfo` under this
hypervisor, but oneDNN detects it and runs `brg_matmul:avx10_1_512_amx_fp16`).
`sol/run.sh` in the same boot: f64 FMA peak 365-420 GFLOPS, f32 743-817.

Two rounds, each library and dtype in its own process, 4 epochs x peak of 10
reps per round. Cells are the median of the 8 epoch peaks; the run-to-run
stdev on this VM is 5-25%, so differences under ~15% are noise.
`python bench/competitors_summary.py runs.jsonl` prints the full table with
stdevs.

The Mojo toolchain could not be installed in this sandbox (whl.modular.com was
blocked), so the "ours" column is the latest recorded `bench/focus.mojo` mean
for that dtype from docs/SOL.md, from a different boot. Read it as a rough
guide; a confirmed win or loss needs both kernels in the same boot.

| Shape | f64 ours | f64 best competitor | f16 ours | f16 MKL | f16 torch | bf16 ours | bf16 MKL | bf16 torch |
|---|---|---|---|---|---|---|---|---|
| decode | 18-25 | 12 (MKL) | 93 | 18 | 40 | 42 | 66 | 39 |
| prefill | 237 | 234 (MKL, torch) | 850 | 1220 | 1514 | 1426-1689 | 1428 | 1534 |
| sq1024 | 299 | 289 (torch) | 1021 | 1882 | **3628** | 2764 | 2040 | 3395 |
| sq2048 | 302 | 294 (NumPy) | 1014 | 2097 | **3925** | 3342 | 2522 | 3564 |
| M512-g | 268 | 283 (NumPy) | | 1785 | 3179 | 2041-2478 | 1872 | 2887 |
| dn-m512 | 282 | 282 (NumPy) | | 1721 | 2933 | 1914-2308 | 1717 | 2692 |
| sq128 | 157 | 210 (torch) | | 318 | 178 | 698 | 407 | 183 |

Full competitor medians (GFLOPS):

| Shape | f64 NumPy | f64 MKL | f64 torch | f32 NumPy | f32 MKL | f32 torch | bf16 MKL | bf16 torch | f16 MKL | f16 torch |
|---|---|---|---|---|---|---|---|---|---|---|
| decode | 10 | 12 | 11 | 33 | 35 | 34 | 66 | 39 | 18 | 40 |
| prefill | 218 | 234 | 234 | 291 | 476 | 458 | 1428 | 1534 | 1220 | 1514 |
| sq512 | 237 | 273 | 262 | 373 | 633 | 565 | 2008 | 2783 | 2607 | 2642 |
| sq1024 | 281 | 272 | 289 | 538 | 573 | 516 | 2040 | 3395 | 1882 | 3628 |
| sq2048 | 294 | 286 | 288 | 590 | 501 | 572 | 2522 | 3564 | 2097 | 3925 |
| M512-g | 283 | 245 | 245 | 519 | 481 | 547 | 1872 | 2887 | 1785 | 3179 |
| up-m256 | 262 | 245 | 235 | 462 | 458 | 514 | 2678 | 2289 | 1958 | 2623 |
| up-m512 | 282 | 266 | 272 | 538 | 530 | 561 | 1853 | 2461 | 1755 | 2936 |
| dn-m512 | 282 | 248 | 256 | 529 | 452 | 501 | 1717 | 2692 | 1721 | 2933 |
| sq128 | 89 | 178 | 210 | 176 | 278 | 291 | 407 | 183 | 318 | 178 |
| sq256 | 199 | 271 | 279 | 353 | 447 | 483 | 1390 | 1154 | 1351 | 1041 |
| sq384 | 222 | 274 | 297 | 452 | 539 | 501 | 2358 | 2153 | 1785 | 2110 |
| box512 | 215 | 270 | 281 | 500 | 496 | 510 | 1455 | 1709 | 1493 | 1718 |
| oddN | 289 | 273 | 258 | 594 | 562 | 508 | 1846 | 2435 | 1735 | 2693 |
| sq300 | 196 | 300 | 301 | 326 | 465 | 479 | 1452 | 992 | 1334 | 966 |
| sq320 | 207 | 322 | 327 | 416 | 518 | 512 | 1702 | 1540 | 1637 | 1437 |

**Biggest loss: f16 on AMX parts.** Our f16 path runs AVX-512 FP16 FMA at
~1 TFLOPS, while oneDNN puts f16 on the AMX tiles (`tdpfp16ps`) and reaches
3.6-3.9 TFLOPS on the big squares, about 3.5x ahead. The bf16 AMX kernel
(`matmul/amx.mojo`) already has the structure; an fp16 variant needs the
`tdpfp16ps` intrinsic, an `amx_fp16` CPUID check (leaf 7 subleaf 1, EAX bit
21) and the f16 VNNI pair pack. bf16 is the second gap: torch leads our
recorded numbers by 10-30% on sq1024, M512-g and dn-m512. f64 and f32 sit
at parity with the best competitor within this VM's noise, and decode stays
ahead of every competitor in every dtype except bf16 decode vs MKL (66 vs 42,
and our 42 is from a Skylake box).

---

# Full comparison: agentic matmul vs OpenBLAS vs Mojo `linalg`

Measured run of the agentic kernel (`matmul_dispatch`) against the two reference
implementations the project tracks: **OpenBLAS** (via NumPy/SciPy) and the **Mojo
stdlib `linalg.matmul`**. All numbers are float64.

## Test machine

| | |
|---|---|
| CPU | Intel Xeon @ 2.80 GHz, 4 cores (1 thread/core), AVX-512 (`avx512f/dq/cd/bw/vl/vnni`) |
| Mojo | 1.0.0b3.dev2026062606 (MAX 26.5 nightly) |
| NumPy / BLAS | NumPy 2.5.0 → scipy-openblas **0.3.33.112.0** (DYNAMIC_ARCH, Haswell kernel, `OPENBLAS_NUM_THREADS` default) |
| Date | 2026-06-26 (UTC) |

This is the **Xeon Skylake 2.80 GHz (4c)** column from the README, re-measured on
the current toolchain. Numbers differ from the README table (shared-VM turbo/thermal
state and a newer OpenBLAS/Mojo nightly), so treat this as a self-contained run.

Harnesses used:
- `python bench/sota.py` — OpenBLAS via NumPy `matmul` and SciPy `dgemm`.
- `mojo -I . bench/linalg_baseline.mojo` — stdlib `linalg.matmul`, standalone.
- `mojo -I . bench/focus.mojo` — **agentic vs `linalg`, interleaved in one process**,
  10 epochs × peak-of-12, reported as mean ratio ± stdev with a 2σ verdict. This is
  the only trustworthy agentic-vs-`linalg` comparison (same turbo/thermal state per
  rep). Cross-process absolute GFLOPS (the OpenBLAS rows) are inherently noisier.

---

## Headline Qwen shapes (float64), peak GFLOPS

| Kernel | Decode (1×11008×2048) | Prefill (96×11008×2048) |
|---|---|---|
| **Agentic matmul (dispatch)** | **~12.0** | **~209** |
| Mojo `linalg` (stdlib) | 7.0 | 195 |
| NumPy (OpenBLAS, multi-thread) | 12.3 | 178 |
| NumPy (OpenBLAS, 1 thread) | 12.6 | 178 |
| SciPy `dgemm` (OpenBLAS) | 4.8 | 135 |

Derived ratios on the headline shapes:

| | Agentic ÷ `linalg` | Agentic ÷ NumPy(OpenBLAS) |
|---|---|---|
| **Decode** | **2.20× WIN** (interleaved, 2σ) | ~0.98 (parity) |
| **Prefill** | **1.11× WIN** (interleaved, 2σ) | **~1.17×** |

- **Decode (memory-bandwidth bound):** agentic ≈ OpenBLAS (~12 GFLOPS, both bound by
  DRAM bandwidth streaming B once), and both are ~1.75× the stdlib `linalg` GEMV.
  SciPy's `dgemm` path is far slower here (4.8) — its single-token GEMV overhead.
- **Prefill (compute bound):** agentic is fastest — **+17% over OpenBLAS** and
  **+11% over `linalg`** (the latter measured interleaved, 2σ confirmed).

---

## Agentic vs `linalg` — full shape set (interleaved, 2σ verdict)

`mojo -I . bench/focus.mojo`, 10 epochs × peak-of-12. `WIN`/`LOSE` mean the 2σ band
clears 1.0; `tie` means it straddles 1.0 (within run-to-run noise). The numbers
below are **after** the large-M wide-N KC fix described in the next section; the
"was" column is the pre-fix baseline.

| Shape | M×N×K | Agentic GFLOPS | linalg GFLOPS | Ratio (mean ± stdev) | Verdict | was |
|---|---|---|---|---|---|---|
| decode  | 1×11008×2048 | 13 | 6 | 2.250 ± 0.074 | **WIN** | 2.196 WIN |
| prefill | 96×11008×2048 | 211 | 189 | 1.117 ± 0.015 | **WIN** | 1.109 WIN |
| sq512   | 512×512×512 | 272 | 283 | 0.960 ± 0.012 | LOSE | 0.950 LOSE |
| sq1024  | 1024×1024×1024 | 276 | 282 | 0.978 ± 0.007 | LOSE | 0.970 LOSE |
| sq2048  | 2048×2048×2048 | 279 | 279 | 1.002 ± 0.015 | tie | 1.002 tie |
| M512-g  | 512×4096×4096 | 263 | 266 | 0.986 ± 0.016 | tie | 0.972 **LOSE** |
| up-m256 | 256×11008×2048 | 242 | 249 | 0.972 ± 0.090 | tie | 0.963 **LOSE** |
| up-m512 | 512×11008×2048 | 267 | 272 | 0.979 ± 0.047 | tie | 0.979 **LOSE** |
| dn-m512 | 512×2048×11008 | 258 | 272 | 0.947 ± 0.008 | LOSE | 0.947 LOSE |
| sq128   | 128×128×128 | 166 | 168 | 0.985 ± 0.054 | tie | 1.055 tie |
| sq256   | 256×256×256 | 246 | 247 | 0.997 ± 0.020 | tie | 0.969 tie |
| sq384   | 384×384×384 | 186 | 182 | 1.022 ± 0.060 | tie | 1.033 tie |
| box512  | 512×128×512 | 261 | 257 | 1.016 ± 0.039 | tie | 1.025 tie |
| oddN    | 512×11007×2048 | 263 | 265 | 0.991 ± 0.013 | tie | 0.973 **LOSE** |

**Tally (after fix):** 2 WIN · **3 LOSE** · 9 tie — down from **7 LOSE** before. The
KC fix flipped four wide-N large-M shapes (M512-g, up-m256, up-m512, oddN) from a
confident 2–4% LOSE to parity (in isolation they measure 0.997–1.020; the full
14-shape run adds thermal contention and wider variance, hence `tie`). The 3
remaining losses are the heavy squares (sq512/sq1024) and the tall-K down-proj
(dn-m512, K=11008) — the documented algorithmic gap that needs pack/compute
overlap. Small cache-resident boxes (sq128/256/384, box512) are ties within noise.

## Improvement made on this branch: large-M wide-N KC

Investigating the gap, the large-M wide-N/tall-K band (`_wide_n`/`_tall_k`,
`m > 192`) was sweeping K in a half-L2 `KC=1024` panel (and a hardcoded `KC=512`
for `m <= 288`), storing each C micro-tile twice. Switching to a single
*C-stored-once* panel — `KC = min(K, 2048)` in `_l2_resident_kc`, the same TileK
`linalg` uses — lifts the band to parity/WIN. Measured in isolation (interleaved
A/B vs linalg, 8 epochs, peak-of-12):

| Shape | before | after |
|---|---|---|
| up-m256 (256×11008×2048) | 0.964 LOSE | 1.001 tie |
| up-m512 (512×11008×2048) | 0.970 LOSE | 0.997 tie |
| odd-N (512×11007×2048) | 0.964 LOSE | 0.996 tie |
| 512×4096×4096 | 0.986 tie | **1.020 WIN** |

Bit-identical (`test_dispatch` max_err 0.0); the 2 MB-L2 machine is unchanged
(its KC was already 2048); the headline prefill (M=96, KC=256 band) is untouched.
See `DESIGN.md` → *`_l2_resident_kc`*.

### Wider corner/edge sweep (single run — noise-prone, directional only)

`mojo -I . bench/sweep.mojo --iterate`. A single run swings ±5–10% at M ≥ 128, so read
these as directional, not verdicts:

| Shape | Ratio vs linalg | | Shape | Ratio vs linalg |
|---|---|---|---|---|
| M1-gemv (1×4096×4096) | 2.16 WIN | | N4000 (512×4000×2048) | 0.93 |
| M6-batch (6×4096×4096) | 1.37 WIN | | N3072 (512×3072×2048) | 0.96 |
| M512-g (512×4096×4096) | 0.97 | | N-odd (512×11007×2048) | 0.99 |
| sq256 | 1.06 | | K-odd (512×2048×2047) | 0.95 |
| sq512 | 1.06 | | K128 (512×2048×128) | 0.92 |
| sq1024 | 0.96 | | sq128 | 0.98 |
| sq2048 | 1.02 | | box512 (512×128×512) | 0.98 |

Low-M shapes (M=1 GEMV, M=6 batch) win decisively (2.16× / 1.37×). Low-arithmetic-
intensity corners (K=128, odd K) lean to `linalg`, matching its better AVX-512
masked-remainder handling.

---

## OpenBLAS detail (`bench/sota.py`)

float64, warmup 5, 20 iters.

| Shape | Library | Mean (ms) | Min (ms) | GFLOPS (mean) | GFLOPS (peak) |
|---|---|---|---|---|---|
| decode | NumPy OpenBLAS (multi) | 4.27 | 3.67 | 10.6 | 12.3 |
| decode | NumPy OpenBLAS (1 thread) | 3.83 | 3.59 | 11.8 | 12.6 |
| decode | SciPy dgemm | 9.83 | 9.44 | 4.6 | 4.8 |
| prefill | NumPy OpenBLAS (multi) | 25.04 | 24.30 | 172.9 | 178.1 |
| prefill | NumPy OpenBLAS (1 thread) | 26.44 | 24.28 | 163.7 | 178.3 |
| prefill | SciPy dgemm | 35.07 | 32.07 | 123.4 | 135.0 |

Note OpenBLAS prefill is single-thread == multi-thread at peak (178), i.e. it does
not scale past one core on this 96-row shape; the agentic kernel parallelizes over
the four cores and reaches ~209.

---

## Bottom line

- **vs OpenBLAS:** agentic **wins prefill by ~17%** and is **at parity on decode**
  (both bandwidth-bound). It beats SciPy `dgemm` on both shapes by a wide margin.
- **vs `linalg`:** agentic **wins both headline shapes** (decode 2.20×, prefill
  1.11×, 2σ confirmed) and trails by 2–5% on the heavy compute-bound square /
  wide-N band — the known open tuning item.

### Reproduce

```bash
source .venv/bin/activate
python bench/sota.py        # OpenBLAS (NumPy/SciPy)
mojo -I . bench/linalg_baseline.mojo      # linalg standalone
mojo -I . bench/focus.mojo       # agentic vs linalg, 2σ verdict (the trustworthy one)
mojo -I . bench/sweep.mojo --iterate   # wider corner/edge sweep
```
