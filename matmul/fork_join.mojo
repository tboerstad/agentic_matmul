"""A fork-join launcher for the few-microsecond GEMMs.

`std.algorithm.functional.parallelize` costs about 5-10 us per call on a
4-core 2.30 GHz KVM Xeon: in an sq128 run interleaved with linalg, every
worker (the calling thread included) started its first item about 5.5 us
after the call. A 128-cube GEMM is 13 us of compute per core in f64 and 6 us
in f32, so that launch was 40-55% of the call.

`fork_join` spawns the other workers as runtime tasks and runs worker 0 on
the calling thread straight away, so the caller starts computing at once and
the spawned tasks start about 1 us later in a back-to-back loop. On that box
the sq128 call went from 21 to 15 us in f64 and from 14 to 8.6 us in f32.
`packed_gemm` launches through it too: there `parallelize` also returned 3-10
us after the last worker finished, and the switch measured 4-10% on the
0.1-1 ms boxes (f64 sq384, sq512, 512x128x512) with the multi-ms squares and
wide/tall shapes unchanged.

It has the same contract as `parallelize(func, num_workers, num_workers)`:
`func(i)` runs once for every i in [0, num_workers) and the call returns
when all of them have finished.
"""

from std.runtime.asyncrt import TaskGroup


async def _run_task[FuncType: def(Int) -> None](
    func: UnsafePointer[FuncType, ImmutAnyOrigin], i: Int
):
    """One spawned worker. It reaches the closure through a pointer into the
    caller's frame, which stays alive until `fork_join` has waited on every
    task."""
    func[](i)


def fork_join[FuncType: def(Int) -> None](func: FuncType, num_workers: Int):
    """Run `func(i)` for every i in [0, num_workers): workers 1 and up as
    runtime tasks, worker 0 on the calling thread, then wait for all of them."""
    if num_workers <= 1:
        func(0)
        return
    var func_ptr = UnsafePointer(to=func).as_unsafe_any_origin().as_immutable()
    var tg = TaskGroup()
    for i in range(1, num_workers):
        tg.create_task(_run_task(func_ptr, i))
    func(0)
    tg.wait()
