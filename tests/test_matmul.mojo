"""Correctness of `matmul` and of the routing in `plan`.

Every product is compared with a naive float64 reference computed from the
same inputs. Run from the repo root: mojo -I . tests/test_matmul.mojo
"""

from matmul import Amx, Grid, Matrix, matmul, plan
from matmul.amx import amx_usable
from matmul.grid import grid_gemm
from std.math import abs
from std.sys import num_physical_cores
from std.testing import assert_almost_equal, assert_equal, assert_true, TestSuite


def filled[dtype: DType](rows: Int, cols: Int, seed: Int) -> Matrix[dtype]:
    """A matrix of values in [-0.5, 1.2) that differ along both axes."""
    var m = Matrix[dtype](rows, cols)
    for i in range(rows):
        for j in range(cols):
            m[i, j] = Scalar[dtype]((i * cols + j * 7 + 3) % seed) * 0.1 - 0.5
    return m^


def tolerance[dtype: DType]() -> Float64:
    """Allowed relative error. bf16 keeps 8 mantissa bits, so its one rounding
    of C is worth about 2^-9."""
    comptime if dtype == DType.float64:
        return 1e-9
    elif dtype == DType.float32:
        return 1e-4
    else:
        return 0.02


def verify[
    dtype: DType
](c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype], what: String) raises:
    """Raise unless C matches the naive float64 A * B."""
    # B is transposed once so each reference dot product walks two rows.
    var bt = Matrix[DType.float64](b.cols, b.rows)
    for p in range(b.rows):
        for j in range(b.cols):
            bt[j, p] = Float64(b[p, j])
    var worst = Float64(0)
    for i in range(a.rows):
        for j in range(b.cols):
            var dot = Float64(0)
            for p in range(a.cols):
                dot += Float64(a[i, p]) * bt[j, p]
            worst = max(worst, abs(Float64(c[i, j]) - dot) / max(abs(dot), 1.0))
    if not worst <= tolerance[dtype]():
        raise Error(
            String(dtype) + " " + String(a.rows) + "x" + String(b.cols) + "x"
            + String(a.cols) + " " + what + ": relative error " + String(worst)
        )


def check[dtype: DType](m: Int, n: Int, k: Int) raises:
    """Check `matmul` on an m x n x k product.

    C starts with stale values that the kernel must overwrite."""
    var a = filled[dtype](m, k, 17)
    var b = filled[dtype](k, n, 13)
    var c = Matrix[dtype](m, n, fill=99)
    matmul(c, a, b)
    verify(c, a, b, "matmul")


def check_all[dtype: DType](shapes: List[Tuple[Int, Int, Int]]) raises:
    for s in shapes:
        check[dtype](s[0], s[1], s[2])


def every_tile_shape[dtype: DType]() raises:
    """Row counts that leave every bottom-block height (1..6) against column
    counts that give every tile width (1..4 vectors, whole and ragged), under
    explicit plans: packed and in place, one worker and several, one K-panel
    and several, slabs of one column and of many, with and without
    read-ahead."""
    var plans = [
        Grid(1, 64, 1, False, False),
        Grid(3, 16, 16, False, True),
        Grid(2, 8, 3, False, False),
        Grid(1, 16, 2, True, False),
        Grid(4, 24, 3, True, False),
        Grid(2, 37, 16, True, False),
    ]
    var ms = [1, 2, 3, 4, 5, 6, 7, 11, 12, 13]
    var ns = [1, 7, 8, 9, 16, 17, 25, 31, 32, 33, 47, 64, 65, 100, 129]
    for m in ms:
        for n in ns:
            var a = filled[dtype](m, 37, 17)
            var b = filled[dtype](37, n, 13)
            for p in plans:
                var c = Matrix[dtype](m, n, fill=99)
                grid_gemm(c.view(), a.view(), b.view(), p)
                verify(c, a, b, "grid kc=" + String(p.kc))


def regimes[dtype: DType]() raises:
    """Shapes through `matmul` that land in every regime of `plan`."""
    # Tiny: one worker, B in place.
    check_all[dtype]([(1, 1, 1), (1, 64, 64), (64, 1, 64), (33, 47, 51), (80, 80, 80)])
    # Stream: up to 16 rows over a B too big to stay cached.
    check_all[dtype](
        [(1, 2048, 512), (1, 999, 777), (4, 2048, 512), (5, 770, 600), (8, 575, 1100)]
    )
    check_all[dtype]([(9, 8200, 300), (13, 2048, 768), (16, 770, 600)])
    # Small M: packed two-column slabs, several K-panels, ragged N and M.
    check_all[dtype](
        [(17, 770, 600), (29, 2048, 768), (96, 2048, 768), (130, 575, 1100), (256, 770, 1100)]
    )
    check_all[dtype]([(17, 8200, 300), (96, 11007, 520)])
    # Large M: deep one-column slabs.
    check_all[dtype](
        [(257, 575, 1100), (300, 1100, 1100), (384, 770, 600), (513, 479, 2100), (512, 1024, 600)]
    )
    # A small B read in place by several workers.
    check_all[dtype](
        [(512, 16, 512), (512, 8, 512), (512, 50, 512), (64, 13, 700), (128, 40, 1024)]
    )
    check_all[dtype]([(256, 128, 512), (300, 100, 300), (96, 96, 512), (192, 192, 192), (300, 300, 300)])


def test_hand_checked() raises:
    var a = Matrix.from_rows([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    var b = Matrix.from_rows([[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]])
    var c = Matrix(2, 2)
    matmul(c, a, b)
    assert_almost_equal(c[0, 0], 58.0)
    assert_almost_equal(c[0, 1], 64.0)
    assert_almost_equal(c[1, 0], 139.0)
    assert_almost_equal(c[1, 1], 154.0)


def test_empty_dimensions() raises:
    """K = 0 is an empty sum, so C is all zeros. M = 0 or N = 0 has no output."""
    var c = Matrix(3, 5, fill=99.0)
    matmul(c, Matrix(3, 0), Matrix(0, 5))
    for i in range(3):
        for j in range(5):
            assert_equal(c[i, j], 0.0)
    var no_rows = Matrix(0, 5)
    matmul(no_rows, Matrix(0, 3), Matrix(3, 5))
    var no_cols = Matrix(3, 0)
    matmul(no_cols, Matrix(3, 5), Matrix(5, 0))


def test_every_tile_shape_f64() raises:
    every_tile_shape[DType.float64]()


def test_every_tile_shape_f32() raises:
    every_tile_shape[DType.float32]()


def test_every_tile_shape_bf16() raises:
    every_tile_shape[DType.bfloat16]()


def test_regimes_f64() raises:
    regimes[DType.float64]()


def test_regimes_f32() raises:
    regimes[DType.float32]()


def test_regimes_bf16() raises:
    regimes[DType.bfloat16]()


def test_amx_shapes() raises:
    """Check bf16 shapes with M and K in multiples of 32.

    They run on the AMX tiles where the machine has them and on the grid
    kernel elsewhere."""
    # One panel, a ragged panel, and a whole tile plus a ragged panel.
    check_all[DType.bfloat16]([(32, 16, 1024), (64, 9, 4096), (32, 31, 1024), (64, 2063, 64)])
    # Group edges: 6 j-tiles per group at K = 2048, 3 at K = 4096.
    check_all[DType.bfloat16]([(96, 2048, 2048), (64, 11007, 2048), (32, 200, 4096)])
    check_all[DType.bfloat16]([(512, 1100, 128), (320, 320, 320)])
    # Small products, which run the tiles on one core, down to one column.
    check_all[DType.bfloat16](
        [(32, 16, 32), (32, 17, 32), (128, 1, 128), (64, 5, 64), (64, 64, 64), (96, 100, 96)]
    )


def test_plan_routes() raises:
    var cores = num_physical_cores()
    var tiny = plan[DType.float64](8, 8, 8)[Grid]
    assert_true(tiny.workers == 1 and tiny.kc == 8 and not tiny.pack_b)
    # Work under SERIAL_BYTES stays on the calling thread. Reading B counts
    # as 6 more rows, so one row goes parallel over a B of 2.4 MB.
    assert_equal(plan[DType.float64](112, 112, 112)[Grid].workers, 1)
    assert_equal(plan[DType.float64](128, 128, 128)[Grid].workers, cores)
    assert_equal(plan[DType.float32](128, 128, 128)[Grid].workers, 1)
    assert_equal(plan[DType.float64](1, 512, 512)[Grid].workers, 1)
    assert_equal(plan[DType.float64](1, 1024, 512)[Grid].workers, cores)
    # One row reads B in place 16 rows at a time, one tile ahead when the
    # kernel widens it. Up to 16 rows read it 32 at a time, one tile ahead.
    var decode = plan[DType.float64](1, 11008, 2048)[Grid]
    assert_true(decode.workers == cores and decode.kc == 16)
    assert_true(not decode.pack_b and not decode.stream)
    assert_true(plan[DType.bfloat16](1, 11008, 2048)[Grid].stream)
    var few = plan[DType.float64](16, 2048, 512)[Grid]
    assert_true(few.kc == 32 and few.stream and not few.pack_b)
    assert_true(plan[DType.float64](17, 2048, 512)[Grid].pack_b)
    var prefill = plan[DType.float64](96, 11008, 2048)[Grid]
    assert_true(prefill.kc == 512 and prefill.slab == 2 and prefill.pack_b)
    var heavy = plan[DType.float32](512, 4096, 4096)[Grid]
    assert_true(heavy.kc == 2048 and heavy.slab == 1 and heavy.pack_b)
    var thin = plan[DType.float64](512, 16, 512)[Grid]
    assert_true(thin.workers == cores and thin.kc == 512 and not thin.pack_b)
    # AMX takes bf16 when M and K are multiples of 32 and the machine has it:
    # on every core for a large product, on one for a small one.
    assert_true(plan[DType.bfloat16](100, 2048, 2048).isa[Grid]())
    assert_true(plan[DType.bfloat16](32, 8, 32).isa[Grid]())
    var large = plan[DType.bfloat16](96, 2048, 2048)
    var small = plan[DType.bfloat16](64, 64, 64)
    assert_equal(large.isa[Amx](), amx_usable())
    assert_equal(small.isa[Amx](), amx_usable())
    if amx_usable():
        assert_true(large[Amx].workers == cores and small[Amx].workers == 1)
    # A small bf16 B is copied, which widens it outside the kernel.
    assert_true(plan[DType.bfloat16](100, 100, 100)[Grid].pack_b)
    assert_true(not plan[DType.float32](100, 100, 100)[Grid].pack_b)
    assert_true(plan[DType.float32](96, 2048, 2048).isa[Grid]())


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
