"""CPU matmul in Mojo: `matmul(c, a, b)` computes C = A * B.

  * `plan.mojo`    `matmul`, and `plan`, the pure function that picks a kernel
  * `grid.mojo`    the AVX-512 kernel: one micro-kernel over a 2D tile grid
  * `amx.mojo`     the Intel AMX kernel for bf16
  * `matrix.mojo`  `Matrix` and `Tile`
"""

from matmul.amx import Amx
from matmul.grid import Grid
from matmul.matrix import Matrix, Tile, compute_dtype
from matmul.plan import matmul, plan, Plan
