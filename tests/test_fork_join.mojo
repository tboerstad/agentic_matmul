# Correctness of the fork-join launchers: every index runs exactly once, over
# many back-to-back calls (helpers reused while spinning), calls spaced past
# the spin window (helpers respawned), calls that alternate two pools and
# plain fork_join (helpers told to stand down), and items long enough that
# helpers, not just the caller, claim work.
#
# Run from the repo root: mojo -I . tests/test_fork_join.mojo
from matmul.fork_join import fork_join, fork_join_spin, release_spin_pools
from std.atomic import Atomic
from std.time import perf_counter_ns, sleep


def busy(ns: Int):
    var t0 = perf_counter_ns()
    while perf_counter_ns() - t0 < UInt(ns):
        pass


def check_once[pool: StringLiteral](n: Int, work_ns: Int, spaced: Bool) raises:
    var hits = List[Int64](length=n, fill=0)
    var p = hits.unsafe_ptr().bitcast[Atomic[DType.int64]]()

    def w(i: Int) {read p, read work_ns}:
        _ = p[i].fetch_add(1)
        if work_ns > 0:
            busy(work_ns)

    fork_join_spin[type_of(w), pool](w, n)
    for i in range(n):
        if hits[i] != 1:
            raise Error("index ran " + String(hits[i]) + " times")
    if spaced:
        sleep(0.001)


def check_plain(n: Int) raises:
    var hits = List[Int64](length=n, fill=0)
    var p = hits.unsafe_ptr().bitcast[Atomic[DType.int64]]()

    def w(i: Int) {read p}:
        _ = p[i].fetch_add(1)
        busy(2000)

    fork_join(w, n)
    for i in range(n):
        if hits[i] != 1:
            raise Error("fork_join index ran " + String(hits[i]) + " times")


def main() raises:
    for rep in range(20000):
        check_once["agentic_matmul_test_pool"](1 + rep % 9, 0, False)
    for rep in range(2000):
        check_once["agentic_matmul_test_pool"](1 + rep % 9, 5000, False)
    for _ in range(200):
        check_once["agentic_matmul_test_pool"](4, 2000, True)
    # Two pools and plain fork_join interleaved: each stands the others'
    # helpers down; results must stay exact.
    for rep in range(3000):
        check_once["agentic_matmul_test_pool"](4, 3000, False)
        check_once["agentic_matmul_test_pool_b"](1 + rep % 6, 3000, False)
        if rep % 3 == 0:
            check_plain(4)
        if rep % 7 == 0:
            release_spin_pools()
    print("all passed")
