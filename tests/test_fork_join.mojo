# Correctness of the fork-join launcher: every index runs exactly once, over
# many back-to-back calls (helpers reused while spinning), calls spaced past
# the spin window (helpers respawned), calls that alternate closure types and
# release_spin_pools (helpers told to stand down), and items long enough that
# helpers, not just the caller, claim work.
#
# Under the JIT the launcher never uses its pool (see matmul/fork_join.mojo),
# so build this test to exercise the pool:
#   mojo build -I . -o /tmp/test_fork_join tests/test_fork_join.mojo && /tmp/test_fork_join
# Run from the repo root: mojo -I . tests/test_fork_join.mojo (plain path only)
from matmul.fork_join import fork_join, release_spin_pools
from std.atomic import Atomic
from std.time import perf_counter_ns, sleep


def busy(ns: Int):
    var t0 = perf_counter_ns()
    while perf_counter_ns() - t0 < UInt(ns):
        pass


def check_once(n: Int, work_ns: Int, spaced: Bool) raises:
    var hits = List[Int64](length=n, fill=0)
    var p = hits.unsafe_ptr().bitcast[Atomic[DType.int64]]()

    def w(i: Int) {read p, read work_ns}:
        _ = p[i].fetch_add(1)
        if work_ns > 0:
            busy(work_ns)

    fork_join(w, n)
    for i in range(n):
        if hits[i] != 1:
            raise Error("index ran " + String(hits[i]) + " times")
    if spaced:
        sleep(0.001)


def check_two_types(n: Int, work_ns: Int) raises:
    """Two closure types back to back: the helpers of the first must hand
    their threads to the second."""
    var hits = List[Int64](length=n, fill=0)
    var p = hits.unsafe_ptr().bitcast[Atomic[DType.int64]]()
    var sum = List[Int64](length=n, fill=0)
    var q = sum.unsafe_ptr().bitcast[Atomic[DType.int64]]()

    def w1(i: Int) {read p, read work_ns}:
        _ = p[i].fetch_add(1)
        if work_ns > 0:
            busy(work_ns)

    def w2(i: Int) {read q, read p}:
        _ = q[i].fetch_add(p[i].load() * 10)

    fork_join(w1, n)
    fork_join(w2, n)
    for i in range(n):
        if hits[i] != 1 or sum[i] != 10:
            raise Error("two-type run went wrong")


def main() raises:
    for rep in range(5000):
        check_two_types(1 + rep % 7, 0)
    print("two types ok")
    for rep in range(20000):
        check_once(1 + rep % 9, 0, False)
    for rep in range(2000):
        check_once(1 + rep % 9, 5000, False)
    for _ in range(200):
        check_once(4, 2000, True)
    # Around the sticky-claim limit (40 items) and far past it, with work
    # long enough that helpers take their preferred items.
    for rep in range(600):
        for n in [39, 40, 41, 64, 200]:
            check_once(n, 1000 if rep % 2 == 0 else 0, False)
    # Closure types and stand-down requests interleaved: results stay exact.
    for rep in range(3000):
        check_once(4, 3000, False)
        check_two_types(1 + rep % 6, 3000)
        if rep % 7 == 0:
            release_spin_pools()
    print("all passed")
