# Agent Instructions

## Verify hardware FIRST

Before running any benchmarks or interpreting any results, identify the hardware you are running on.
All performance numbers in this repo are **hardware-specific** — they will vary significantly across
different CPUs, core counts, cache sizes, SIMD widths, and virtualization environments.

Run this immediately:
```bash
lscpu | grep -E "Model name|CPU\(s\)|MHz|cache|Flags"
python -c "import numpy; numpy.show_config()"
```

Check for:
- **CPU model and clock speed** (e.g. Intel Xeon @ 2.80 GHz)
- **Core count** (physical cores available for parallelism)
- **SIMD support** (AVX-512, AVX2, SSE4 — determines FLOPS/cycle)
- **Virtualization** (KVM/container overhead reduces effective throughput)
- **BLAS backend** (OpenBLAS version, MKL, etc.)

The theoretical peak GFLOPS formula is:
```
peak = clock_GHz × doubles_per_SIMD × 2(FMA) × FMA_units × cores
```
For example: 2.8 GHz × 8 (AVX-512) × 2 × 2 (dual FMA) × 4 cores = 358.4 GFLOPS.

That formula uses the base clock and can undershoot badly: under full AVX-512 FMA
load these VMs turbo above base (Machine B's paper peak is 268.8 GFLOPS f64, the
measured peak is ~310). Measure the real ceiling in the same boot with
`bash sol/run.sh` (FMA peak + DRAM/L3/L2 bandwidth) and use it as the
denominator for any efficiency claim. See docs/SOL.md for the full speed-of-light
analysis, per-shape rooflines, and the current % of SOL standings.

**All benchmark numbers in README.md and docs/SOL.md were measured on specific machines
(Machine A: Intel Xeon @ 2.80 GHz Skylake; Machine B: Intel Xeon @ 2.10 GHz
Granite Rapids; both 4 cores, AVX-512, KVM). Your results WILL differ.**

## First-time setup after cloning

1. Run `bash setup.sh` to install dependencies (uv, the pinned Mojo nightly — MAX 27.1 → Mojo 1.4.0, `modular==27.1.0.dev2026121305`). The pin keeps every host on the same compiler, so numbers stay comparable. A toolchain bump is its own task (port + old-vs-new benchmark of `mojo build` binaries on one host); do not mix it into a kernel change.
2. Activate the venv: `source .venv/bin/activate`
3. Verify the setup works: `mojo -I . examples/demo.mojo`

If an existing `.venv` has a stale nightly, the build can fail with errors like
`'def' functions will soon stop implying 'raises'` (an intermediate nightly
promoted that deprecation to an error). Upgrade in place:
`uv pip install --upgrade modular --index https://whl.modular.com/nightly/simple/ --prerelease allow`.
The code targets Mojo 1.4.0 (it was ported from 1.0.0b3 in December 2026).

## Mojo 101

- Import from `std`: `from std.collections import List`
- Use `SIMD[DType.float64, N]` for fixed-size arrays
- Declare functions with `def`, variables with `var`. There is no `fn` keyword — every function, including `@always_inline` helpers and nested closures, is a `def`
- Return owned `List` values with `^` (e.g. `return result^`); without it the compiler rejects the implicit copy
- Use `mut` (not `inout`) for mutable function parameters: `def foo(mut x: List[Float64])`
- Use `comptime if` (not `@parameter if`) for compile-time branching on parameter values
- Inside a struct, reference its parameters with `Self.` prefix: `List[Scalar[Self.dtype]]`, not `List[Scalar[dtype]]`
- Use `vectorize[simd_width](size, closure)` from `std.algorithm.functional` to auto-vectorize loops with automatic remainder handling — no manual SIMD + scalar tail loop needed
- Closures declare an explicit capture list in braces after the parameters — one `mut <name>` or `imm <name>` entry per enclosing variable they touch: `def name[width: Int](i: Int) {mut acc, imm a_val, imm n}:` (`read` was the pre-1.1 spelling and is now an error). The per-variable `mut`/`imm` annotations make each capture's mutability explicit. The same form is used for `vectorize`, `parallelize` and `fork_join` closures
- Kernels launch threads with `fork_join(worker, num_workers)` from `matmul.fork_join` (a spinning helper pool, much cheaper per call). `parallelize(func, num_work_items, num_workers)` now lives in `max.algorithm` (it left `std` in Mojo 1.1) and only `matmul/sol.mojo` uses it. The worker closure uses the same brace capture list: `def worker(i: Int) {mut c_ptr, imm m, imm n, imm k}:`
- Use `Array[T, N]` (prelude; it was `InlineArray` before Mojo 1.1) + `comptime for` to replace hand-numbered variables (e.g. `acc0`–`acc3`). The compiler flattens comptime-indexed `Array` elements into registers, producing identical machine code to manual variables — but the code scales when you change tile sizes like MR/NR/KU
- Declare hoisted closure-capture bindings type-only (`var c_row: type_of(c_ptr)`, `var kc_h: Int`) rather than with a dummy initializer (`var c_row = c_ptr`). The dummy value is always overwritten before the inner closure reads it, and Mojo 1.0.0b1+ flags it as a dead store (`assignment ... was never used`). `type_of(x)` recovers a `Pointer`'s full type including its `origin` parameter

- Raw pointers are `Pointer[T, origin]` (prelude; `UnsafePointer` and `ImmutOrigin` were removed in Mojo 1.3/1.1). Memory access is spelled `unsafe_load[width=W](off)` / `unsafe_store(off, v)`, `unsafe_bitcast[U]()`, `as_imm()`, `unsafe_as_noalias()`, and raw heap memory is `unsafe_alloc[T](n, alignment=64)` (from `std.memory.alloc`) with `unsafe_free()`; copies are `unsafe_memcpy` / `unsafe_memset_zero` from `std.memory`. `ptr + i` and `ptr[i]` still work but are deprecated in favor of `ptr.unsafe_offset(i)` and `ptr[unsafe_offset=i]`, and `ptr - i` / `ptr += i` are gone, so write `ptr + (a - b)` or `ptr.unsafe_offset(-i)`
- `perf_counter_ns()` returns `Int` (it was `UInt`), and a bare list literal `[1, 2]` is an `Array`: annotate `var xs: List[Int] = [...]` when a `List` is needed

## Development

- Mojo source files use the `.mojo` extension
- The Mojo compiler and runtime are installed in `.venv/` via `uv`
- Always activate the venv before running `mojo` commands
- The library lives in the `matmul/` package; benchmarks in `bench/`, tests in
  `tests/`, docs in `docs/`. Run every Mojo script from the repo root with
  `-I .` so the package resolves: `mojo -I . bench/focus.mojo`
- After a kernel change, gate correctness with `mojo -I . tests/test_dispatch.mojo`
  (all f64 dispatch branches and edge cases) and
  `mojo -I . tests/test_dtypes.mojo` (f32/bf16 routes, incl. AMX shapes), and
  `mojo -I . tests/test_hilo.mojo` and `mojo -I . tests/test_hilofew.mojo` for the
  f16 kernels on bf16 AMX tiles (`tests/test_hiloslices.mojo` for the one that
  splits K, `tests/test_hiloring.mojo` for up to 32 columns, `tests/test_f16pick.mojo` for the choice between
  them, `tests/test_trial.mojo` for the choice by timing in a loop, `tests/test_f16rows.mojo` for 2 to 11 rows on AVX-512), and
  `mojo -I . tests/test_bf16rows.mojo` and `mojo -I . tests/test_bf16few.mojo`
  for the bf16 row-split and few-row kernels, and
  `mojo -I . tests/test_rowdot.mojo` and `mojo -I . tests/test_widedots.mojo`
  for few columns, and `mojo -I . tests/test_widestream.mojo` for a few rows of
  f16 or bf16 over a large B

## Judging a perf change (read before you claim a win or a loss)

A single dispatch/linalg ratio is noise. On shared VMs it swings ±5–10% with the
turbo/thermal state a process launches into, and we have repeatedly reported those
swings as real kernel wins or losses (e.g. up-m512 at 0.79 in one launch, 1.04 in
the next, byte-identical code). Do not trust one ratio, and do not compare
absolute GFLOPS across separate process launches.

To decide whether a shape genuinely won or lost, run `mojo -I . bench/focus.mojo`
(no flag). It runs the shape set for 10 independent epochs, each a peak over 12
interleaved A/B reps, and prints the ratio's mean ± stdev with a 2σ verdict:
WIN (mean − 2σ > 1.0), LOSE (mean + 2σ < 1.0), or tie (band straddles 1.0). Only
call a shape a win or loss when its verdict says so; a `tie` is within noise.
`--quick` gives the old single-epoch ratios for a fast edit-loop check, but it is
NOT a basis for judging a change.

**Before merging any speed change, run the speed check against main:**
`python bench/regress.py origin/main` (about 7 minutes per dtype on 4 cores after
the builds, `--dtypes` picks some). It times 262 fixed shapes, most of them ones
the change is not aimed at, and exits with 1 when one got slower. Random sizes
hardly ever hit round ones, and an edit to shared code can slow a kernel that
never runs the new lines. Both let real losses through in December 2026 (PRs 407
and 420). Run it on two machines where you can: one noisy machine let a 1.5x
slowdown through (PR 458). Look into every SLOWER line: fix it, or say in the PR why
the trade is worth it. `--pack` writes a kit for a machine without Mojo. After every
ten or so speed PRs, also compare with a build from some weeks before.

**Judge by % of SOL, not the linalg ratio.** `bench/focus.mojo` now measures this
machine's own ceilings in the same process (all-core FMA peak, L3/DRAM read
bandwidth, L3 size, via `matmul/sol.mojo`, a Mojo port of `sol/`) and prints each shape
as a **%SOL** column: the dispatch GFLOPS as a fraction of that shape's roofline
(min of the FMA peak and bandwidth × arithmetic intensity), with a `compute`/`bw`
bound tag. The linalg ratio keeps pointing at the wrong work, because its
denominator drifts with the nightly and the host: a shape at 0.99 vs linalg can
be at 92% of SOL (at the wall, nothing to win) while a shape that WINS vs linalg
sits at 63% of SOL (the real gap). Use %SOL to pick what to work on and to state
efficiency, and the ratio + 2σ verdict only to gate a regression. A bandwidth-
bound shape reading over 100% of SOL means the harness is holding its operand
cache-hot across reps versus the cold-DRAM roofline (see docs/SOL.md idea 5). The SOL
numbers are re-measured every run, so they transfer across machines and
nightlies; the tables in docs/SOL.md are from specific boots and will not match yours.

## Style preferences

- When providing links to the user, always use raw plain text. Do not wrap them in markdown bold (`**`) or other formatting
- Write code comments and docstrings in plain human language. Avoid contrastive negations (the "not X, but Y" or "X, not Y" shape). Say the thing you mean directly. Avoid em-dashes; use a period, comma, or parentheses instead

## Creating a Pull Request

Use the GitHub REST API with `$GH_TOKEN` (available in the environment) to create PRs directly:

```bash
curl -s -X POST "https://api.github.com/repos/tboerstad/agentic_matmul/pulls" \
  -H "Accept: application/vnd.github+json" \
  -H "Authorization: Bearer $GH_TOKEN" \
  -d '{
  "title": "PR title here",
  "head": "claude/your-branch-name",
  "base": "main",
  "body": "## Summary\n- Description of changes\n\n## Test plan\n- [ ] Testing steps"
}'
```

The response JSON includes `html_url` — provide that link to the user.

For a quick comparison link (no PR creation), use:

```
https://github.com/tboerstad/agentic_matmul/compare/main...claude/your-branch-name
```
