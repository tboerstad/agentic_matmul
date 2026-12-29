# The timed side of bench/regress.py: one shape, timed in turns.
# Usage: regress_calls M N K, built with -D DTYPE=f64, f32, bf16 or f16 (one
# binary for all four compiles for a quarter of an hour). Prints "ready", then for each line on stdin
# runs the product for about 20 ms and prints the median time of a call in ns.
# It uses nothing but `Matrix` and `matmul_dispatch`, so it builds against
# older versions of the package too.
from matmul import Matrix, matmul_dispatch
from std.sys import argv, get_defined_string
from std.time import perf_counter_ns


def fill[D: DType](mut x: Matrix[D], mut s: UInt64):
    for i in range(x.rows):
        for j in range(x.cols):
            s = s * 6364136223846793005 + 1442695040888963407
            x[i, j] = Scalar[D](Float64(Int((s >> 33) % 2001) - 1000) * 0.001)


def run[D: DType](m: Int, n: Int, k: Int) raises:
    var a = Matrix[D](m, k)
    var b = Matrix[D](k, n)
    var c = Matrix[D](m, n)
    var s = UInt64(12345)
    fill(a, s)
    fill(b, s)
    for _ in range(3):
        matmul_dispatch(c, a, b)
    print("ready", flush=True)
    while True:
        try:
            _ = input()
        except:
            return
        var t = List[Int]()
        var start = perf_counter_ns()
        while perf_counter_ns() - start < 20_000_000 or len(t) < 4:
            var t0 = perf_counter_ns()
            matmul_dispatch(c, a, b)
            t.append(perf_counter_ns() - t0)
        # The first third warms the caches and the thread pool up again.
        var u = List[Int]()
        for i in range(len(t) // 3, len(t)):
            u.append(t[i])
        sort(u)
        print(u[len(u) // 2], flush=True)


def main() raises:
    var a = argv()
    var m = Int(String(a[1]))
    var n = Int(String(a[2]))
    var k = Int(String(a[3]))
    comptime D = get_defined_string["DTYPE"]()
    comptime if D == "f64":
        run[DType.float64](m, n, k)
    elif D == "f32":
        run[DType.float32](m, n, k)
    elif D == "bf16":
        run[DType.bfloat16](m, n, k)
    else:
        run[DType.float16](m, n, k)
