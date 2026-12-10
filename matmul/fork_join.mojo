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

from std.atomic import Atomic
from std.ffi import _Global, external_call
from std.memory.unsafe_pointer import alloc
from std.runtime.asyncrt import TaskGroup
from std.sys import CompilationTarget, num_physical_cores
from std.sys.intrinsics import llvm_intrinsic
from std.time import perf_counter_ns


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
    release_spin_pools()
    var func_ptr = UnsafePointer(to=func).as_unsafe_any_origin().as_immutable()
    var tg = TaskGroup()
    for i in range(1, num_workers):
        tg.create_task(_run_task(func_ptr, i))
    func(0)
    tg.wait()


# --- A spinning variant for the sub-millisecond tile GEMMs -----------------
#
# The AMX tile kernel finishes a 512-cube in about 70-100 us. Between two such
# calls the runtime's worker threads go idle, and on a KVM guest a worker that
# went idle can start the next call late or run it slowly, so the call waits
# for the slowest worker: back to back, sq512 bf16 timed anywhere from 77 to
# 533 us with byte-identical work. oneDNN avoids this with OpenMP's spinning
# workers (KMP_BLOCKTIME, 200 ms by default).
#
# `fork_join_spin` keeps its helpers alive by spinning for _SPIN_NS (0.5 ms)
# after their last piece of work, so a back-to-back call finds them running.
# Work goes out by index through one atomic claim word, and the caller claims
# indices too: if a helper is late, the caller and the helpers that are
# running do its share, and the call never waits for a thread that has not
# started. A helper that stays idle past _SPIN_NS leaves; the next call
# spawns fresh ones.
#
# Contract, same as `fork_join`: func(i) runs exactly once for every i in
# [0, num_workers), possibly several on one thread, and the call returns when
# all have finished. A pool serves one closure type, named by `name`, and one
# call at a time; a second thread that finds the pool busy falls back to
# `fork_join`.
#
# Spinning helpers are runtime tasks, so while they spin they hold the
# runtime's worker threads: anything else launched in that window (a
# `fork_join`, `parallelize`, the other dtype's pool) would queue behind them
# for up to _SPIN_NS (measured: a 4 x 20 us fork_join took ~535 us straight
# after a spin call vs ~235 us without). To avoid that, a global "yield
# epoch" counts requests to stand down. `release_spin_pools()` bumps it
# whenever a helper is live; `fork_join` and `matmul_dispatch`'s non-AMX
# routes call it, and so does every `fork_join_spin` call (for the other
# pools). Idle helpers whose pool did not make the latest bump leave at once.
# The remaining cost is up to 0.5 ms of spinning on otherwise idle cores
# after an AMX call; code outside this package that launches its own
# parallel work right after an AMX matmul should call `release_spin_pools()`
# first.


comptime _SPIN_NS = 500_000
comptime _IDX_BITS = 20


struct _Epoch(Movable):
    """The process-wide stand-down state. cells[0] is the yield epoch,
    cells[1] the number of live helpers across all pools."""

    var cells: UnsafePointer[Atomic[DType.int64], MutUntrackedOrigin]

    def __init__(out self):
        var c = alloc[Int64](2)
        c[0] = 0
        c[1] = 0
        self.cells = c.bitcast[Atomic[DType.int64]]()


def _make_epoch() -> _Epoch:
    return _Epoch()


comptime _EPOCH = _Global["agentic_matmul_spin_epoch", _make_epoch]


def release_spin_pools():
    """Ask every idle spinning helper (see `fork_join_spin`) to leave now, so
    the runtime's worker threads are free for other parallel work. Cheap
    when no helper is live: one global lookup and one load."""
    try:
        var ep = _EPOCH.get_or_create_ptr()[].cells
        if ep[1].load() > 0:
            _ = ep[0].fetch_add(1)
    except:
        pass


struct _SpinState(Movable):
    """One pool's shared state. cells[0] is the claim word (job generation
    << 40 | item count << 20 | next item), cells[1] the finished item count,
    cells[2] the live helper count, cells[3] the call lock, and cells[4] the
    yield epoch this pool last set (its helpers leave once the global epoch
    moves past it). `arg` points
    at the current call's closure, which lives in the caller's frame and is
    only read by a helper that holds a claimed item of that call."""

    var cells: UnsafePointer[Atomic[DType.int64], MutUntrackedOrigin]
    var argp: UnsafePointer[
        UnsafePointer[UInt8, MutUntrackedOrigin], MutUntrackedOrigin
    ]
    var tg: UnsafePointer[TaskGroup, MutUntrackedOrigin]
    var gen: Int64
    var pooled: Bool

    def __init__(out self):
        var c = alloc[Int64](8, alignment=64)
        for i in range(8):
            c[i] = 0
        self.cells = c.bitcast[Atomic[DType.int64]]()
        # The current call's closure address, in a heap cell that is never
        # freed: helpers get this pointer (and `cells`) as task arguments
        # and never read the _Global storage itself, which the runtime may
        # tear down at exit while a spawned helper has not started yet.
        # On its own cache line: the claim word next to it is spun on.
        self.argp = alloc[UnsafePointer[UInt8, MutUntrackedOrigin]](
            8, alignment=64
        )
        self.argp[] = alloc[UInt8](1)  # a placeholder until the first call
        self.pooled = _in_mapped_object()
        # TaskGroup cannot move, so it is built in place on the heap. It is
        # only waited on once every helper has left, to reap them.
        var t = alloc[TaskGroup](1)
        __get_address_as_uninit_lvalue(t._mlir_value) = TaskGroup()
        self.tg = t
        self.gen = 0


def _in_mapped_object() -> Bool:
    """Whether this module's static data lies in a loaded executable or
    shared library (compiled code) rather than in JIT memory. Under the JIT
    (`mojo file.mojo`) the driver unmaps the compiled code when `main`
    returns while runtime threads may still run it, so a helper spinning
    there, or spawned and not yet started, would crash the process at exit;
    there the pool is not used. `dladdr` finds no loaded object for JIT
    memory."""
    comptime probe = "agentic_matmul_fork_join_probe"
    var info = alloc[Int](4)  # Dl_info: four pointer-sized fields
    var found = external_call["dladdr", Int32](probe.unsafe_ptr(), info)
    info.free()
    return found != 0


def _make_state() -> _SpinState:
    return _SpinState()


comptime _POOLS[name: StringLiteral] = _Global[name, _make_state]


@always_inline
def _pause():
    comptime if CompilationTarget.is_x86():
        llvm_intrinsic["llvm.x86.sse2.pause", NoneType]()


@always_inline
def _try_claim(
    cells: UnsafePointer[Atomic[DType.int64], MutUntrackedOrigin], gen: Int64
) -> Int:
    """Claim the next item of job `gen` (of whatever job is live when `gen`
    is negative). Returns the item index, or -1 when none is left."""
    while True:
        var c = cells[0].load()
        var g = c >> 40
        var n = Int((c >> _IDX_BITS) & ((1 << _IDX_BITS) - 1))
        var i = Int(c & ((1 << _IDX_BITS) - 1))
        if (gen >= 0 and g != gen) or i >= n:
            return -1
        var expected = c
        if cells[0].compare_exchange(expected, c + 1):
            return i


async def _helper[
    FuncType: def(Int) -> None
](
    cells: UnsafePointer[Atomic[DType.int64], MutUntrackedOrigin],
    argp: UnsafePointer[
        UnsafePointer[UInt8, MutUntrackedOrigin], MutUntrackedOrigin
    ],
    ep: UnsafePointer[Atomic[DType.int64], MutUntrackedOrigin],
):
    # Only heap cells that are never freed: see _SpinState.argp.
    var idle_start = perf_counter_ns()
    while True:
        var i = _try_claim(cells, -1)
        if i >= 0:
            argp[].bitcast[FuncType]()[](i)
            _ = cells[1].fetch_add(1)
            idle_start = perf_counter_ns()
            continue
        if (
            perf_counter_ns() - idle_start > _SPIN_NS
            or ep[0].load() > cells[4].load()
        ):
            # Leaving is always safe: the caller claims every item that no
            # helper takes.
            _ = cells[2].fetch_sub(1)
            _ = ep[1].fetch_sub(1)
            return
        _pause()


def fork_join_spin[
    FuncType: def(Int) -> None, name: StringLiteral
](func: FuncType, num_workers: Int):
    """Run `func(i)` for every i in [0, num_workers) on the pool `name` and
    wait for all of them. See the section comment above."""
    if num_workers <= 1:
        func(0)
        return
    if num_workers >= (1 << _IDX_BITS):
        fork_join(func, num_workers)
        return
    var st: UnsafePointer[_SpinState, MutUntrackedOrigin]
    var ep: UnsafePointer[Atomic[DType.int64], MutUntrackedOrigin]
    try:
        st = _POOLS[name].get_or_create_ptr()
        ep = _EPOCH.get_or_create_ptr()[].cells
    except:
        fork_join(func, num_workers)
        return
    if not st[].pooled:
        fork_join(func, num_workers)
        return
    var cells = st[].cells
    var free = Int64(0)
    if not cells[3].compare_exchange(free, 1):
        fork_join(func, num_workers)
        return
    # Stand down the other pools' idle helpers but not this pool's: raise
    # this pool's mark above the epoch before bumping it.
    cells[4].store(ep[0].load() + 1)
    cells[4].store(ep[0].fetch_add(1) + 1)
    st[].gen += 1
    var gen = st[].gen & ((1 << 23) - 1)
    st[].argp[] = UnsafePointer[UInt8, MutUntrackedOrigin](
        unsafe_from_address=Int(UnsafePointer(to=func))
    )
    cells[1].store(0)
    # Publishing the claim word starts the job; `arg` is written before it.
    cells[0].store((gen << 40) | (Int64(num_workers) << _IDX_BITS))
    var live = Int(cells[2].load())
    if live == 0:
        # Every helper has left: reap them, then start a fresh group. A
        # TaskGroup keeps its finished tasks' records until destroyed, so a
        # long-lived one grew ~250 B per respawning call.
        st[].tg[].wait()
        st[].tg.destroy_pointee()
        __get_address_as_uninit_lvalue(st[].tg._mlir_value) = TaskGroup()
    # Never more spinning helpers than the other cores.
    var max_helpers = min(num_workers, num_physical_cores()) - 1
    while live < max_helpers:
        _ = cells[2].fetch_add(1)
        _ = ep[1].fetch_add(1)
        st[].tg[].create_task(
            _helper[FuncType](cells, st[].argp, ep)
        )
        live += 1
    var mine = 0
    while True:
        var i = _try_claim(cells, gen)
        if i < 0:
            break
        func(i)
        mine += 1
    while Int(cells[1].load()) + mine < num_workers:
        _pause()
    cells[3].store(0)
