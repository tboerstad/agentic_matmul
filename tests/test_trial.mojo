"""The run-time choice between two routes (matmul/trial.mojo): it finds the faster
route, keeps the default on a tie and on short bursts, and changes its mind when
the machine does. And the dispatch gives the same bits on either route of f32 and
f64, before, during and after a trial."""
from std.time import perf_counter_ns

from matmul import matmul_dispatch
from matmul.matrix import Matrix
from matmul.trial import trial_begin, trial_end, trial_enter, trial_leave


def _fill[dtype: DType](mut m: Matrix[dtype], seed: Int):
    var s = UInt64(seed * 2654435761 + 12345)
    for i in range(m.rows * m.cols):
        s = s * 6364136223846793005 + 1442695040888963407
        m.data[i] = Scalar[dtype](Float64(Int((s >> 33) % 2001) - 1000) * 0.001)


def _spin(ns: Int):
    var end = perf_counter_ns() + ns
    while perf_counter_ns() < end:
        pass


def _run(tag: Int, calls: Int, default_ns: Int, other_ns: Int) -> Int:
    """Loop over a pretend product; how many calls took the other route."""
    var others = 0
    for _ in range(calls):
        var t = trial_begin(tag, 200, 64, 64, 5, 0, 5_000)
        if t.route == 2:
            others += 1
        _spin(other_ns if t.route == 2 else default_ns)
        trial_end(t)
    return others


def _check(ok: Bool, what: String) raises:
    if not ok:
        raise Error(what)


def _picks() raises:
    _check(_run(3, 8, 4000, 1000) == 0, "a burst of 8 calls leaves the default route")
    # Trials go on during the checks, and half of their 24 calls take each route.
    # 8 calls ahead of the first trial, 24 in it, 50 to the second and 24 in that one.
    _ = _run(3, 150, 4000, 3000)
    _check(_run(3, 200, 4000, 3000) > 160, "the faster route is not taken")
    _ = _run(4, 150, 2000, 4000)
    _check(_run(4, 200, 2000, 4000) < 40, "the slower route is taken")
    _ = _run(5, 150, 3000, 3000)
    _check(_run(5, 200, 3000, 3000) < 40, "a tie leaves the default route")
    # The machine changes: the next trial finds it.
    _ = _run(3, 120000, 3000, 4000)
    _check(_run(3, 200, 3000, 4000) < 40, "the choice never changes")


def _enters() raises:
    """Only a call of a loop from one thread may leave its default route."""
    _spin(12_000_000)
    _check(not trial_enter(), "a call after a pause counts as a loop")
    trial_leave()
    _check(trial_enter(), "a loop is not seen")
    _check(not trial_enter(), "two calls at a time count as a loop")
    trial_leave()
    trial_leave()
    _check(not trial_enter(), "a call right after two at a time counts as a loop")
    trial_leave()


def _same_bits[dtype: DType](m: Int, n: Int, k: Int) raises:
    var a = Matrix[dtype](m, k)
    var b = Matrix[dtype](k, n)
    _fill(a, m + 7 * k)
    _fill(b, n + 3 * k)
    var first = Matrix[dtype](m, n)
    matmul_dispatch[dtype](first, a, b)
    for call in range(200):
        var c = Matrix[dtype](m, n)
        # The check takes longer than the pause that ends a loop.
        for _ in range(4):
            matmul_dispatch[dtype](c, a, b)
        for i in range(m):
            for j in range(n):
                if c[i, j] != first[i, j]:
                    raise Error(
                        String(dtype, " ", m, "x", n, "x", k, " call ", call, " differs at ", i, ",", j)
                    )


def _near[dtype: DType](m: Int, n: Int, k: Int) raises:
    """f16 and bf16 in a loop, whose routes round differently: every element stays
    within what one rounding of sums in f32 allows."""
    var a = Matrix[dtype](m, k)
    var b = Matrix[dtype](k, n)
    _fill(a, m + 7 * k)
    _fill(b, n + 3 * k)
    var exact = Matrix[DType.float64](m, n)
    var size = Matrix[DType.float64](m, n)
    for i in range(m):
        for j in range(n):
            var s = Float64(0)
            var t = Float64(0)
            for x in range(k):
                var p = Float64(a[i, x]) * Float64(b[x, j])
                s += p
                t += abs(p)
            exact[i, j] = s
            size[i, j] = t
    var unit = Float64(0.5**8 if dtype == DType.bfloat16 else 0.5**11)
    for call in range(200):
        var c = Matrix[dtype](m, n, fill=77)
        for _ in range(4):
            matmul_dispatch[dtype](c, a, b)
        for i in range(m):
            for j in range(n):
                var off = abs(Float64(c[i, j]) - exact[i, j])
                if not off <= unit * abs(exact[i, j]) + 1e-5 * size[i, j] + 1e-6:
                    raise Error(
                        String(dtype, " ", m, "x", n, "x", k, " call ", call, " is wrong at ", i, ",", j, ": ", c[i, j], " for ", exact[i, j])
                    )


def main() raises:
    _picks()
    _enters()
    _same_bits[DType.float32](256, 128, 64)
    _same_bits[DType.float32](256, 64, 128)
    _same_bits[DType.float32](129, 131, 127)
    _same_bits[DType.float32](512, 256, 64)
    _same_bits[DType.float64](128, 64, 128)
    _same_bits[DType.float64](512, 64, 64)
    _same_bits[DType.float64](200, 133, 97)
    _same_bits[DType.float32](384, 320, 384)
    _same_bits[DType.float32](256, 256, 256)
    _same_bits[DType.float64](128, 128, 256)
    _same_bits[DType.float64](200, 100, 300)
    _near[DType.bfloat16](64, 128, 128)
    _near[DType.bfloat16](32, 512, 64)
    _near[DType.bfloat16](129, 67, 100)
    _near[DType.bfloat16](17, 100, 90)
    _near[DType.bfloat16](256, 32, 64)
    _near[DType.float16](64, 128, 32)
    _near[DType.float16](64, 64, 64)
    _near[DType.float16](129, 67, 100)
    _near[DType.float16](17, 100, 90)
    _near[DType.float16](32, 256, 128)
    print("All run-time choice checks passed.")
