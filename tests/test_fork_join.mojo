# Correctness of the fork-join launchers: every index runs exactly once, over
# many back-to-back calls (helpers reused while spinning) and calls spaced
# past the spin window (helpers respawned).
#
# Run from the repo root: mojo -I . tests/test_fork_join.mojo
from matmul.fork_join import fork_join
from std.time import sleep


def check_once(n: Int, spaced: Bool) raises:
    var hits = List[Int](length=n, fill=0)
    var p = hits.unsafe_ptr()

    def w(i: Int) {read p}:
        p[i] += 1

    fork_join(w, n)
    for i in range(n):
        if hits[i] != 1:
            raise Error("index ran " + String(hits[i]) + " times")
    if spaced:
        sleep(0.001)


def check_two_types(n: Int) raises:
    """Two closure types back to back: the helpers of the first must hand
    their threads to the second."""
    var hits = List[Int](length=n, fill=0)
    var p = hits.unsafe_ptr()
    var sum = List[Int](length=n, fill=0)
    var q = sum.unsafe_ptr()

    def w1(i: Int) {read p}:
        p[i] += 1

    def w2(i: Int) {read q, read p}:
        q[i] += p[i] * 10

    fork_join(w1, n)
    fork_join(w2, n)
    for i in range(n):
        if hits[i] != 1 or sum[i] != 10:
            raise Error("two-type run went wrong")


def main() raises:
    for rep in range(5000):
        check_two_types(1 + rep % 7)
    print("two types ok")
    for rep in range(20000):
        check_once(1 + rep % 9, False)
    for _ in range(200):
        check_once(4, True)
    print("all passed")
