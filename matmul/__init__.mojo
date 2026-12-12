"""Optimized CPU matmul kernels in Mojo.

Public API: `matmul_dispatch` (shape-routed C = A * B), the `Matrix` it
operates on, and its `Precision` mode (ACCURATE, the default, or FAST).
Everything else is internal layering:

  * `microkernel.mojo`  the register-tile micro-kernel and operand loaders
  * `packed.mojo`       the packed GEMM drivers (prefill workhorse, 2D grid)
  * `gemv.mojo`         the M = 1 decode GEMV
  * `nopack.mojo`       serial and M-parallel kernels that skip packing
  * `amx.mojo`          the Intel AMX bf16 tile kernel
  * `fork_join.mojo`    the low-overhead launcher every multi-threaded GEMM driver uses
  * `precision.mojo`    the ACCURATE / FAST precision modes
  * `dispatch.mojo`     shape gates, cache heuristics, per-regime tile picks
  * `matrix.mojo` / `tile.mojo`  the data types the kernels speak in
  * `cpu_cache.mojo`    cpuid cache-size detection (memoized)
  * `sol.mojo`          speed-of-light self-measurement for the benchmarks
  * `model.mojo`        the hardware model: machine parameters and time prediction
  * `calibrate.mojo`    measures the model's machine parameters in process
  * `trace.mojo`        records the kernel and geometry dispatch picked
"""

from matmul.dispatch import matmul_dispatch
from matmul.matrix import Matrix
from matmul.precision import Precision
from matmul.tile import Tile
