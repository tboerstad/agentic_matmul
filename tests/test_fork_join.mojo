# Correctness of the fork-join launchers: every index runs exactly once, over
# many back-to-back calls (helpers reused while spinning) and calls spaced
# past the spin window (helpers respawned).
#
# Run from the repo root: mojo -I . tests/test_fork_join.mojo
from matmul.fork_join import fork_join, fork_join_spin
from std.time import sleep


def check_once(n: Int, spaced: Bool) raises:
    var hits = List[Int](length=n, fill=0)
    var p = hits.unsafe_ptr()

    def w(i: Int) {read p}:
        p[i] += 1

    fork_join_spin[type_of(w), "agentic_matmul_test_pool"](w, n)
    for i in range(n):
        if hits[i] != 1:
            raise Error("index ran " + String(hits[i]) + " times")
    if spaced:
        sleep(0.001)


def main() raises:
    for rep in range(20000):
        check_once(1 + rep % 9, False)
    for _ in range(200):
        check_once(4, True)
    print("all passed")
