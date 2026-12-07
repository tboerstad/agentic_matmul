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
`mojo -I . bench/focus.mojo --sol` (FMA peak, AMX peak, L3 and DRAM read
bandwidth) and use it as the denominator for any efficiency claim. See
docs/SOL.md for the rooflines and the current % of SOL standings.

**All benchmark numbers in README.md and docs/SOL.md were measured on specific machines
(Machine A: Intel Xeon @ 2.80 GHz Skylake; Machine B: Intel Xeon @ 2.10 GHz
Granite Rapids; Machine C: Intel Xeon @ 2.30 GHz Granite Rapids; all 4 cores,
AVX-512, KVM). Your results WILL differ.**

Thread wake-up cost is part of the hardware too. Machine B wakes the thread
pool in about 7 µs. Machine C halts idle vCPUs and takes 20 to 300 µs, which
makes every parallel product under a few hundred microseconds swing 2x and
more between runs. Time one small shape serial and parallel before trusting
any number for it (docs/DESIGN.md, `SERIAL_BYTES`). The benchmark keeps the
peak of 12 runs, which is the best case of a warm pool. A median over
interleaved runs is the typical case. For a product of a few tens of
microseconds on Machine C the two differ by up to 3x, so look at both before
moving a serial limit.

## First-time setup after cloning

1. Run `bash setup.sh` to install dependencies (uv, the pinned Mojo nightly — MAX 26.5 → Mojo 1.0.0b3). The pin matters: the 26.6 nightlies (Mojo 1.1.0rc0) removed the `read` capture keyword (now `imm`), `ImmutOrigin`, and moved `parallelize`/`alloc`/`memset_zero`, so they do not compile this repo. Porting to 1.1 is its own task; do not mix it into a kernel change.
2. Activate the venv: `source .venv/bin/activate`
3. Verify the setup works: `mojo -I . examples/demo.mojo`

If an existing `.venv` has a stale nightly, the build can fail with errors like
`'def' functions will soon stop implying 'raises'` (an intermediate nightly
promoted that deprecation to an error). Upgrade in place:
`uv pip install --upgrade modular --index https://whl.modular.com/nightly/simple/ --prerelease allow`.
The code targets Mojo 1.0.0b3+.

## Mojo 101

- Import from `std`: `from std.collections import List`
- Use `SIMD[DType.float64, N]` for fixed-size arrays
- Declare functions with `def`, variables with `var`. There is no `fn` keyword — every function, including `@always_inline` helpers and nested closures, is a `def`
- Return owned `List` values with `^` (e.g. `return result^`); without it the compiler rejects the implicit copy
- Use `mut` (not `inout`) for mutable function parameters: `def foo(mut x: List[Float64])`
- Use `comptime if` (not `@parameter if`) for compile-time branching on parameter values
- Inside a struct, reference its parameters with `Self.` prefix: `List[Scalar[Self.dtype]]`, not `List[Scalar[dtype]]`
- Use `vectorize[simd_width](size, closure)` from `std.algorithm.functional` to auto-vectorize loops with automatic remainder handling — no manual SIMD + scalar tail loop needed
- Closures declare an explicit capture list in braces after the parameters — one `mut <name>` or `read <name>` entry per enclosing variable they touch: `def name[width: Int](i: Int) {mut acc, read a_val, read n}:`. The per-variable `mut`/`read` annotations make each capture's mutability explicit. The same form is used for both `vectorize` and `parallelize` closures
- Use `parallelize[func](num_work_items, num_workers)` from `std.algorithm.functional` to distribute work across threads — the worker closure uses the same brace capture list: `def worker(i: Int) {mut c_ptr, read m, read n, read k}:`
- Use `InlineArray[T, N]` (from `std.collections`) + `comptime for` to replace hand-numbered variables (e.g. `acc0`–`acc3`). The compiler flattens comptime-indexed `InlineArray` elements into registers, producing identical machine code to manual variables — but the code scales when you change tile sizes like MR/NR/KU
- Declare hoisted closure-capture bindings type-only (`var c_row: type_of(c_ptr)`, `var kc_h: Int`) rather than with a dummy initializer (`var c_row = c_ptr`). The dummy value is always overwritten before the inner closure reads it, and Mojo 1.0.0b1+ flags it as a dead store (`assignment ... was never used`). `type_of(x)` recovers an `UnsafePointer`'s full type including its `origin` parameter
- `Variant[A, B]` (from `std.utils`) is the discriminated union. Test a case with `p.isa[A]()` and take it with `p[A]`
- `out` is a reserved word, so it cannot name a parameter or variable
- The compiler rejects a call that passes two writable values over the same origin (two `Tile`s into one buffer, for example). Give buffers that come from one allocation separate origin parameters in the callee
- A `comptime if` branch that is not taken is never instantiated, so its two branches may call one generic function with operands of different types
- `mojo build --target-cpu skylake-avx512 -I . file.mojo -o out` builds for a CPU without AMX, and the binary runs on a machine that has it
- `masked_load` and `masked_store` (from `std.sys.intrinsics`) with the mask `iota[DType.int64, width]().lt(SIMD[DType.int64, width](count))` read and write the first `count` lanes of a vector. They handle a ragged matrix edge with no scalar loop
- Keep a function that instantiates many kernels (`comptime for` over tile shapes) out of line with `@no_inline`, and keep the loop over tiles inside it. Inlined into its caller it leaves more live values than registers, and one call per tile costs about 10 ns
- A `for` over a `range` with a runtime step is slow in a hot loop. Use a `while` with an explicit increment
- `alloc[T](n)` (from `std.memory.unsafe_pointer`) returns 64-byte aligned memory. An alloc and free pair costs about 19 ns for a few bytes, 100 ns at 256 KB and 470 ns at 8 MB
- Call `amx_usable()` before any AMX kernel in a process. It asks Linux for the tile state, and a tile instruction without it is an illegal instruction
- A directory named `matmul.<anything>` next to `matmul/` is picked up as the package. Keep scratch copies of the library outside the repo root

## Development

- Mojo source files use the `.mojo` extension
- The Mojo compiler and runtime are installed in `.venv/` via `uv`
- Always activate the venv before running `mojo` commands
- The library lives in the `matmul/` package; benchmarks in `bench/`, tests in
  `tests/`, docs in `docs/`. Run every Mojo script from the repo root with
  `-I .` so the package resolves: `mojo -I . bench/focus.mojo`
- After a kernel change, gate correctness with `mojo -I . tests/test_matmul.mojo`
  (every tile shape under hand-built plans, every regime of `plan`, f64, f32
  and bf16, the AMX shapes) and run `python3 tools/lint.py`
- To test the path a CPU without AMX takes, build the tests for one and run
  them: `mojo build --target-cpu skylake-avx512 -I . tests/test_matmul.mojo -o test_skx && ./test_skx`

## How the code is organized (keep it this way)

The library is one micro-kernel, one loop nest and one routing function
(README.md, docs/DESIGN.md). It replaced a cascade of ten branches over six
kernels, and it stays small only if changes follow the same lines:

- **A new shape regime is a new row in `plan`.** `plan` returns a `Plan`
  (`Variant[Grid, Amx]`), and each case carries every number its kernel needs.
  If the grid cannot run a shape well, first look for a `Grid` value that
  does, then for a number to add to `Grid`. A new kernel is the last resort.
- **`plan` is pure.** No I/O and no hardware probing at call time (a `cpuid`
  costs about 61 µs under KVM).
- **Kernels take `Tile`s and hold no shape heuristics.** Every threshold lives
  in `matmul/plan.mojo` with the measurement behind it in docs/DESIGN.md.
- **One function per job.** `_copy` packs B slabs and converts between
  dtypes. `microkernel[dtype, R, NV]` is every tile size. Before writing a
  second function for a ragged edge or another dtype, make the first one take
  a parameter.
- **`python3 tools/lint.py` must print 0 findings.** It enforces the rules
  that keep generated code ownable: files up to 400 lines, functions up to 80
  lines, nesting up to 5 levels, up to 6 arguments, no decorative comment
  separators, no history narration in comments (git holds the history), no
  TODO stubs, no bare `except:`, no placeholder names, no unused imports, and
  the comment style rules below.

## Judging a perf change (read before you claim a win or a loss)

A single matmul/linalg ratio is noise. On shared VMs it swings ±5–10% with the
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

**Judge by % of SOL, not the linalg ratio.** `bench/focus.mojo` now measures this
machine's own ceilings in the same process (all-core FMA peak, L3/DRAM read
bandwidth, L3 size, via `bench/sol.mojo`) and prints each shape
as a **%SOL** column: the `matmul` GFLOPS as a fraction of that shape's roofline
(min of the FMA peak and bandwidth × arithmetic intensity), with a `compute`/`bw`
bound tag. The linalg ratio keeps pointing at the wrong work, because its
denominator drifts with the nightly and the host: a shape at 0.99 vs linalg can
be at 92% of SOL (at the wall, nothing to win) while a shape that WINS vs linalg
sits at 63% of SOL (the real gap). Use %SOL to pick what to work on and to state
efficiency, and the ratio + 2σ verdict only to gate a regression. A bandwidth-
bound shape reading over 100% of SOL means the harness is holding its operand
cache-hot across reps versus the cold-DRAM roofline (see docs/SOL.md). The SOL
numbers are re-measured every run, so they transfer across machines and
nightlies; the tables in docs/SOL.md are from specific boots and will not match yours.
The ceilings are measured once at the start of the process, so when a whole
%SOL column reads low the machine slowed down mid-run: run it again.

**To compare two kernels directly, run both in one process on the same A and
B, writing the same C.** Interleave the calls and report the median ratio.
With separate copies of the operands, shapes whose B is tens of megabytes
showed differences of up to 1.5x in either direction that were only the two
allocations, and separate C buffers moved small shapes by 10 to 20%.
`bench/focus.mojo --set sweep` covers the corner shapes (few rows, thin and
ragged N, tiny products, the row counts where `plan` changes regime).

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
