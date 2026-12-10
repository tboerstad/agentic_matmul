# Competitors on Granite Rapids (2026-12-10)

`bench/competitors.py` runs OpenBLAS (NumPy 2.6.0rc1 with OpenBLAS), Intel MKL
(cblas via ctypes, including `cblas_gemm_bf16bf16f32` and
`cblas_gemm_f16f16f32`) and PyTorch 2.15 (oneDNN) on the 16 `bench/focus.mojo`
shapes in f64, f32, bf16 and f16. Machine: Xeon @ 2.30 GHz, CPU model 173
(Granite Rapids), 4 cores, KVM, 504 MB L3, AMX with bf16 **and fp16**
(`amx_fp16` is hidden from `/proc/cpuinfo` under this hypervisor, but oneDNN
detects it and runs `brg_matmul:avx10_1_512_amx_fp16`).

Everything below comes from **one boot**, run back to back on an otherwise
idle VM. Peaks measured by focus.mojo in that boot: f64 FMA 377 GFLOPS, f32
777, AMX bf16 tile 8278.

- Competitors: two rounds, each library and dtype in its own process at its
  default thread count (4, recorded in the JSONL), 4 epochs x peak of 10 reps
  per round. Cells are the median of the 8 epoch peaks.
- "Ours" is `main` at 091a98d (before the AMX-FP16 path of PR #116):
  `mojo -I . bench/focus.mojo --epochs 4 --dtype T`, the mean of 4 epoch peaks
  of 12 reps.
- Run-to-run stdev on this VM is 5-25% (full table with stdevs at the end of
  this section), so read ratios between 0.85x and 1.15x as noise. Ratios under
  0.85x are in bold.

Ours vs the best competitor per shape (GFLOPS, ratio = ours / best):

| Shape | f64 ours | f64 best | f32 ours | f32 best | bf16 ours | bf16 best | f16 ours | f16 best |
|---|---|---|---|---|---|---|---|---|
| decode | 10 | 12 MKL (**0.82x**) | 33 | 43 MKL (**0.77x**) | 67 | 79 MKL (0.85x) | 56 | 46 torch (1.23x) |
| prefill | 170 | 181 torch (0.94x) | 358 | 368 MKL (0.97x) | 1264 | 1780 torch (**0.71x**) | 680 | 1648 torch (**0.41x**) |
| sq512 | 207 | 222 torch (0.93x) | 427 | 499 MKL (0.86x) | 1836 | 2725 torch (**0.67x**) | 802 | 2310 torch (**0.35x**) |
| sq1024 | 214 | 229 torch (0.93x) | 474 | 487 MKL (0.97x) | 2321 | 3623 torch (**0.64x**) | 821 | 3446 torch (**0.24x**) |
| sq2048 | 229 | 244 torch (0.94x) | 421 | 484 torch (0.87x) | 2986 | 3181 torch (0.94x) | 1016 | 2942 torch (**0.35x**) |
| M512-g | 211 | 214 NumPy (0.99x) | 368 | 445 torch (**0.83x**) | 2190 | 2948 torch (**0.74x**) | 1028 | 2626 torch (**0.39x**) |
| up-m256 | 199 | 216 NumPy (0.92x) | 403 | 464 torch (0.87x) | 1778 | 2378 torch (**0.75x**) | 869 | 2191 torch (**0.40x**) |
| up-m512 | 227 | 227 NumPy (1.00x) | 461 | 477 MKL (0.97x) | 2629 | 2833 torch (0.93x) | 1104 | 2683 torch (**0.41x**) |
| dn-m512 | 246 | 223 NumPy (1.10x) | 469 | 424 torch (1.11x) | 2125 | 2572 torch (**0.83x**) | 767 | 2305 torch (**0.33x**) |
| sq128 | 187 | 164 torch (1.14x) | 316 | 278 MKL (1.14x) | 511 | 404 MKL (1.26x) | 533 | 253 MKL (2.11x) |
| sq256 | 234 | 217 MKL (1.08x) | 417 | 430 MKL (0.97x) | 1085 | 1349 MKL (**0.80x**) | 927 | 1339 MKL (**0.69x**) |
| sq384 | 230 | 223 MKL (1.03x) | 405 | 473 MKL (0.86x) | 1922 | 2270 torch (**0.85x**) | 920 | 1912 MKL (**0.48x**) |
| box512 | 244 | 213 torch (1.14x) | 443 | 463 MKL (0.96x) | 1378 | 2045 MKL (**0.67x**) | 1017 | 1414 MKL (**0.72x**) |
| oddN | 243 | 224 NumPy (1.08x) | 402 | 448 MKL (0.90x) | 2457 | 2569 torch (0.96x) | 820 | 2528 torch (**0.32x**) |
| sq300 | 212 | 209 MKL (1.01x) | 346 | 415 MKL (**0.83x**) | 854 | 1342 MKL (**0.64x**) | 657 | 1298 MKL (**0.51x**) |
| sq320 | 231 | 226 MKL (1.02x) | 356 | 482 MKL (**0.74x**) | 1520 | 1649 MKL (0.92x) | 677 | 1450 MKL (**0.47x**) |

**Biggest loss: f16 on AMX parts.** Our f16 path runs AVX-512 FP16 FMA at
0.7-1.1 TFLOPS, while oneDNN puts f16 on the AMX tiles (`tdpfp16ps`) and
reaches 2.3-3.4 TFLOPS on the large shapes, 2.5-4x ahead. MKL's f16 GEMM also
leads on the small squares (sq256-sq384, sq300, sq320, box512) by 1.4-2x.
PR #116 adds the AMX-FP16 tile path for the large shapes.

**Second: bf16.** torch (oneDNN AMX) leads by 1.2-1.6x on prefill, sq512,
sq1024, M512-g, up-m256 and dn-m512, and MKL leads on box512, sq256 and sq300.
We win only sq128, and sq2048, up-m512, oddN and sq320 sit in the noise band.

**f32** trails MKL/torch by 3-26%. Most shapes sit inside the noise band;
M512-g, sq300, sq320 and decode fall below 0.85x. **f64** is level with the
best competitor everywhere except decode (10 vs MKL 12), and ahead on sq128,
box512 and dn-m512 by 10-14%. Decode is ahead only in f16 (56 vs torch 46 and
MKL 20).

Full competitor table (`python bench/competitors_summary.py runs.jsonl`,
median +/- sample stdev of the 8 epoch peaks):

```
f64                   numpy              mkl            torch
  decode          10 +/-   1        12 +/-   1        12 +/-   1
  prefill        171 +/-  20       157 +/-  22       181 +/-  34
  sq512          190 +/-  24       198 +/-  25       222 +/-  47
  sq1024         211 +/-  27       201 +/-  22       229 +/-  40
  sq2048         237 +/-  33       200 +/-  24       244 +/-  33
  M512-g         214 +/-  24       186 +/-  20       210 +/-  19
  up-m256        216 +/-  15       190 +/-  14       197 +/-  18
  up-m512        227 +/-  31       212 +/-  23       221 +/-  25
  dn-m512        223 +/-  20       197 +/-  11       202 +/-  16
  sq128           97 +/-   7       161 +/-  18       164 +/-  10
  sq256          167 +/-  10       217 +/-  25       208 +/-  23
  sq384          185 +/-  13       223 +/-  10       222 +/-  27
  box512         153 +/-  15       212 +/-   8       213 +/-  17
  oddN           224 +/-  20       217 +/-  21       203 +/-  25
  sq300          165 +/-  14       209 +/-  16       202 +/-  47
  sq320          179 +/-  14       226 +/-  24       202 +/-  49
f32                   numpy              mkl            torch
  decode          42 +/-   9        43 +/-   8        40 +/-   4
  prefill        267 +/-  22       368 +/-  72       363 +/-  64
  sq512          378 +/-  37       499 +/-  97       490 +/-  75
  sq1024         380 +/-  58       487 +/-  90       474 +/-  62
  sq2048         426 +/-  50       478 +/-  64       484 +/-  71
  M512-g         388 +/-  49       424 +/-  27       445 +/-  57
  up-m256        365 +/-  44       395 +/-  51       464 +/-  59
  up-m512        403 +/-  46       477 +/-  56       463 +/-  47
  dn-m512        403 +/-  43       411 +/-  37       424 +/-  50
  sq128          180 +/-  19       278 +/-  35       264 +/-  20
  sq256          307 +/-  26       430 +/-  28       414 +/-  65
  sq384          352 +/-  29       473 +/-  32       466 +/-  81
  box512         356 +/-  24       463 +/-  40       439 +/-  74
  oddN           397 +/-  50       448 +/-  25       437 +/-  45
  sq300          305 +/-  31       415 +/-  34       404 +/-  32
  sq320          346 +/-  40       482 +/-  97       480 +/-  37
bf16                    mkl            torch
  decode          79 +/-   5        44 +/-   7
  prefill       1071 +/- 307      1780 +/- 122
  sq512         2112 +/- 246      2725 +/- 327
  sq1024        1996 +/- 105      3623 +/- 441
  sq2048        2415 +/- 195      3181 +/- 360
  M512-g        1764 +/- 154      2948 +/- 323
  up-m256       1968 +/- 365      2378 +/-  66
  up-m512       1725 +/- 188      2833 +/- 527
  dn-m512       1780 +/- 158      2572 +/- 189
  sq128          404 +/-  67       188 +/-  17
  sq256         1349 +/-  89      1123 +/- 127
  sq384         2253 +/- 107      2270 +/- 188
  box512        2045 +/- 256      1655 +/- 150
  oddN          1570 +/- 174      2569 +/- 251
  sq300         1342 +/- 105       958 +/- 104
  sq320         1649 +/- 141      1484 +/- 164
f16                     mkl            torch
  decode          20 +/-   2        46 +/-   2
  prefill        942 +/- 227      1648 +/- 226
  sq512         1862 +/- 145      2310 +/- 378
  sq1024        1988 +/-  90      3446 +/- 207
  sq2048        2289 +/-  76      2942 +/- 213
  M512-g        1769 +/-  69      2626 +/- 284
  up-m256       2184 +/- 119      2191 +/- 198
  up-m512       1695 +/- 136      2683 +/- 116
  dn-m512       1716 +/- 102      2305 +/- 103
  sq128          253 +/-  17       146 +/-  28
  sq256         1339 +/-  36       902 +/- 141
  sq384         1912 +/-  68      1810 +/- 267
  box512        1414 +/-  95      1354 +/- 213
  oddN          1607 +/- 107      2528 +/- 105
  sq300         1298 +/-  63       812 +/- 136
  sq320         1450 +/- 108      1366 +/- 182
```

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
