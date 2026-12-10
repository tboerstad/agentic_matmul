# One cold fork_join call, then main returns at once: the helpers it spawned
# may start after the runtime has shut down. Run through
# tests/test_fork_join_exit.sh, which builds this file (the pool is only used
# in compiled code) and runs it many times; any crash fails.
from matmul.fork_join import fork_join
from std.time import perf_counter_ns


def main():
    var hits = List[Int](length=8, fill=0)
    var p = hits.unsafe_ptr()

    def w(i: Int) {read p}:
        var t0 = perf_counter_ns()
        while perf_counter_ns() - t0 < 20000:
            pass
        p[i] += 1

    fork_join(w, 8)
