"""The fork-join launcher every multi-threaded GEMM driver uses.

`fork_join(func, n)` runs `func(i)` once for every i in [0, n) and returns
when all of them have finished, the same contract as
`parallelize(func, n, n)`. Several indices may run on one thread.

History. `parallelize` cost 5-10 us per call on a 4-core KVM Xeon, 40-55% of
an sq128 GEMM, so the first `fork_join` spawned runtime tasks and ran index
0 on the caller (sq128 f64 21 -> 15 us). Then the AMX kernel showed the next
cost: between back-to-back calls the runtime's worker threads go idle, and on
a KVM guest a worker that just went idle starts late or runs slowly, so the
call waits on its slowest worker (sq512 bf16 ranged 77-533 us for identical
work). oneDNN hides that with OpenMP's spinning workers (KMP_BLOCKTIME).

So the launcher is now a small spin-then-sleep pool shared by every kernel:

  * Helpers are runtime tasks that, after their last item, spin for
    _SPIN_NS (0.5 ms) waiting for the next call, then leave. A back-to-back
    call finds them running.
  * Work goes out by index through one atomic claim word. The caller claims
    indices too, so a late helper never holds up a call: the caller and the
    running helpers take its share, and the call never waits for a thread
    that has not started.
  * Items stay on the same thread from call to call: the caller first takes
    item 0 and helper h first takes item h, then everyone claims what is
    left in order. A worker's packed panel and C slab then stay in one
    core's L2 across back-to-back calls, where a free-for-all claim moved
    them between cores (f64/f32 small squares 3-8%, bf16 sq384-box512
    11-23%). Jobs of more than _STICKY_MAX items skip the preference.
  * A helper is compiled for one closure type, so every job carries a tag
    for its closure type. A spinning helper that sees a live job of another
    type leaves at once, freeing its runtime thread (which is awake) for the
    helpers the new caller spawns. Kernels that alternate closure types (the
    pack pass and the GEMM of the shared-A packed path) therefore hand the
    awake threads over instead of queueing behind spinners.
  * One call runs through the pool at a time. A call made while another is
    in flight (two user threads issuing GEMMs) takes the plain path: tasks
    in a TaskGroup, index 0 on the caller. Calling fork_join from inside a
    worker is not supported (it can deadlock once every runtime thread waits
    on a nested group); no kernel does.
  * At most one helper per other core, so the spinners never outnumber the
    cores.

The cost is up to 0.5 ms of spinning on the helper cores after each call.
While they spin, helpers hold runtime worker threads, so parallel work
launched outside this launcher in that window (`parallelize`, or another
library's tasks) would queue behind them: a 4 x 20 us `fork_join` straight
after a spinning pool took 83 us against 28 us with the helpers gone.
`release_spin_pools()` asks every idle helper to leave at once; code that
starts its own parallel work right after a matmul should call it first.
Calls through `fork_join` need no such step: a job of another closure type
already sends the spinners away, and one of the same type reuses them.

Under the JIT (`mojo file.mojo`, `mojo run`) every call takes the plain
path, which waits for all its tasks. When the program's `main` returns, the
driver unmaps the JIT-compiled code while the runtime's threads are still
running, so a helper still spinning in it, or spawned but not yet started,
crashes the process (a segfault at exit for any script that ends within
0.5 ms of a matmul, examples/demo.mojo among them). Code compiled with
`mojo build`, or loaded from a shared library, lives in a mapped file that
stays until the process ends, so it uses the pool. The launcher tells the
two apart with `dladdr`, which finds no loaded object for JIT memory.
"""

from std.atomic import Atomic
from std.ffi import _Global, external_call
from std.memory.unsafe_pointer import alloc
from std.reflection import get_linkage_name
from std.runtime.asyncrt import TaskGroup
from std.sys import CompilationTarget, num_physical_cores
from std.sys.intrinsics import llvm_intrinsic
from std.time import perf_counter_ns


comptime _SPIN_NS = 500_000
comptime _IDX_BITS = 20
comptime _IDX_MASK = (1 << _IDX_BITS) - 1
# The yield epoch's cell of `_Shared`, on its own cache line, away from the
# claim word that every call hammers.
comptime _EPOCH = 8
# The live call's closure address, next to the claim word.
comptime _ARG = 4
# The sticky claim mask (see `_claim_bit`), used for jobs of at most
# _STICKY_MAX items.
comptime _MASK = 5
comptime _STICKY_MAX = 40


# --- The plain launcher (the fallback for overlapping calls) ----------------


async def _run_task[FuncType: def(Int) -> None](
    func: UnsafePointer[FuncType, ImmutAnyOrigin], i: Int
):
    """One spawned worker. It reaches the closure through a pointer into the
    caller's frame, which stays alive until the caller has waited on every
    task."""
    func[](i)


def _fork_join_plain[FuncType: def(Int) -> None](
    func: FuncType, num_workers: Int
):
    """Workers 1 and up as runtime tasks, worker 0 on the calling thread,
    then wait for all of them."""
    # Free the runtime threads idle helpers hold, for the tasks below.
    release_spin_pools()
    var func_ptr = UnsafePointer(to=func).as_unsafe_any_origin().as_immutable()
    var tg = TaskGroup()
    for i in range(1, num_workers):
        tg.create_task(_run_task(func_ptr, i))
    func(0)
    tg.wait()


# --- The shared pool --------------------------------------------------------


struct _Shared(Movable):
    """State every caller and helper shares. cells[0] is the claim word (job
    generation << 40 | item count << 20 | next item), cells[1] the finished
    item count, cells[2] the call lock, cells[3] the closure-type tag of the
    live job, and cells[_ARG] the address of the live call's closure, which
    lives in the caller's frame (a helper reads it only while it holds a
    claimed item of that call, so the frame is alive). On the next cache
    line, cells[_EPOCH] is the yield epoch (bumped by `release_spin_pools`).
    The cells are heap memory that is never freed, so a helper may use them
    after the runtime has gone. `spin_ns` is how long an idle helper waits
    for the next job; it is 0 under the JIT, where the pool is not used (see
    the module docstring)."""

    var cells: UnsafePointer[Atomic[DType.int64], MutUntrackedOrigin]
    var gen: Int64
    var spin_ns: UInt
    # When the last pooled call returned (caller side only; helpers never
    # read it). See `pool_is_warm`.
    var last_end: UInt

    def __init__(out self):
        self.spin_ns = UInt(_SPIN_NS) if _in_mapped_object() else 0
        self.last_end = 0
        var c = alloc[Int64](16, alignment=64)
        for i in range(16):
            c[i] = 0
        self.cells = c.bitcast[Atomic[DType.int64]]()
        self.gen = 0


def _in_mapped_object() -> Bool:
    """Whether this module's static data lies in a loaded executable or
    shared library (compiled code) rather than in JIT memory."""
    var probe = "agentic_matmul_fork_join_probe"
    var info = alloc[Int](4)  # Dl_info: four pointer-sized fields
    var found = external_call["dladdr", Int32](probe.unsafe_ptr(), info)
    info.free()
    return found != 0


def _make_shared() -> _Shared:
    return _Shared()


comptime _SHARED = _Global["agentic_matmul_fork_join_pool", _make_shared]


def pool_is_warm() -> Bool:
    """Whether the pool ran a call, or this was last asked, within 3/4 of
    the helpers' spin window. A call into a cold pool pays 30-40 us to wake
    threads, more than a whole job just under the dispatch's serial cutoff,
    so dispatch threads those shapes only while this holds. Asking counts
    as activity: in a burst of small calls the first runs serially, the
    second wakes the pool once, and the rest find it warm, while calls
    spaced past the window all stay serial. False under the JIT, where the
    pool is off."""
    try:
        var sh = _SHARED.get_or_create_ptr()
        var spin_ns = sh[].spin_ns
        if spin_ns == 0:
            return False
        var now = perf_counter_ns()
        var warm = now - sh[].last_end < (spin_ns * 3) // 4
        sh[].last_end = now
        return warm
    except:
        return False


def release_spin_pools():
    """Ask every idle spinning helper to leave now, so the runtime's worker
    threads are free for parallel work launched outside `fork_join`. Costs
    one global lookup and one atomic add."""
    try:
        _ = _SHARED.get_or_create_ptr()[].cells[_EPOCH].fetch_add(1)
    except:
        pass


struct _TypePool(Movable):
    """Per closure type: the count of its live helpers and the TaskGroup they
    were spawned in (built in place, since a TaskGroup cannot move; it is only
    waited on once every helper has left, to reap them)."""

    var live: UnsafePointer[Atomic[DType.int64], MutUntrackedOrigin]
    var tg: UnsafePointer[TaskGroup, MutUntrackedOrigin]

    def __init__(out self):
        var c = alloc[Int64](1)
        c[0] = 0
        self.live = c.bitcast[Atomic[DType.int64]]()
        var t = alloc[TaskGroup](1)
        __get_address_as_uninit_lvalue(t._mlir_value) = TaskGroup()
        self.tg = t


def _make_type_pool() -> _TypePool:
    return _TypePool()


def _type_tag_fn[FuncType: def(Int) -> None]():
    """Never called: its linkage name is unique per closure type, and names
    the type's pool."""
    pass


comptime _TYPE_POOL[FuncType: def(Int) -> None] = _Global[
    get_linkage_name[_type_tag_fn[FuncType]](), _make_type_pool
]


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
        var n = Int((c >> _IDX_BITS) & _IDX_MASK)
        var i = Int(c & _IDX_MASK)
        if (gen >= 0 and g != gen) or i >= n:
            return -1
        var expected = c
        if cells[0].compare_exchange(expected, c + 1):
            return i


async def _helper[FuncType: def(Int) -> None](
    cells: UnsafePointer[Atomic[DType.int64], MutUntrackedOrigin],
    live: UnsafePointer[Atomic[DType.int64], MutUntrackedOrigin],
    tag: Int64,
    spawn_epoch: Int64,
    spin_ns: UInt,
    slot: Int,
):
    """One spinning helper. It touches only heap memory passed in (never a
    `_Global`): a helper can start after `main` has returned and the
    runtime has freed its globals."""
    var idle_start = perf_counter_ns()
    # The yield epoch at spawn (a helper can start after a release it must
    # still obey). It is never refreshed: any later bump sends the helper
    # away at its next idle moment, including one issued while it worked.
    var epoch = spawn_epoch
    var polls = 0
    var pref_gen = Int64(-1)
    while True:
        var c = cells[0].load()
        var open = Int(c & _IDX_MASK) < Int((c >> _IDX_BITS) & _IDX_MASK)
        if open:
            # Loads are ordered: the tag read here is at least as new as `c`,
            # and the caller writes the tag before it publishes the job.
            if cells[3].load() != tag:
                break  # another closure type's job: hand the thread over
            var g = c >> 40
            var n = Int((c >> _IDX_BITS) & _IDX_MASK)
            var item = -1
            if g != pref_gen:
                # First look at this job: take this helper's own item.
                pref_gen = g
                if n <= _STICKY_MAX and slot < n and _claim_bit(cells, g, slot):
                    item = slot
            if item < 0:
                var expected = c
                if not cells[0].compare_exchange(expected, c + 1):
                    continue
                var i = Int(c & _IDX_MASK)
                if n > _STICKY_MAX or _claim_bit(cells, g, i):
                    item = i
            if item >= 0:
                var arg = Int(cells[_ARG].load())
                UnsafePointer[FuncType, MutUntrackedOrigin](
                    unsafe_from_address=arg
                )[](item)
                _ = cells[1].fetch_add(1)
                idle_start = perf_counter_ns()
                polls = 0
            continue
        if cells[_EPOCH].load() != epoch:
            break
        polls += 1
        if polls & 63 == 0 and perf_counter_ns() - idle_start > spin_ns:
            break
        _pause()
    # Leaving is always safe: the caller claims every item no helper takes.
    _ = live[].fetch_sub(1)


@always_inline
def _claim_bit(
    cells: UnsafePointer[Atomic[DType.int64], MutUntrackedOrigin],
    gen: Int64,
    i: Int,
) -> Bool:
    """Claim item `i` of job `gen` in the sticky mask (job generation << 40 |
    one bit per claimed item). False when the item is taken or the job is
    gone; the generation check keeps a late claim from marking an item of
    the next job."""
    if i >= _STICKY_MAX:
        return False  # past the mask: its bit would land in the generation
    var bit = Int64(1) << Int64(i)
    while True:
        var m = cells[_MASK].load()
        if (m >> 40) != gen or (m & bit) != 0:
            return False
        var expected = m
        if cells[_MASK].compare_exchange(expected, m | bit):
            return True


@always_inline
def _spawn_helpers[FuncType: def(Int) -> None](
    tp: UnsafePointer[_TypePool, MutUntrackedOrigin],
    cells: UnsafePointer[Atomic[DType.int64], MutUntrackedOrigin],
    tag: Int64,
    spin_ns: UInt,
    max_helpers: Int,
):
    """Spawn helpers of this closure type until `max_helpers` are live."""
    var live = Int(tp[].live[].load())
    while live < max_helpers:
        _ = tp[].live[].fetch_add(1)
        # Helper slots 1, 2, ... prefer items 1, 2, ...; the caller takes 0.
        # A respawn takes slot live + 1, which can repeat a live helper's
        # slot after an out-of-order exit; the repeat only loses the
        # preference (one of the two claims fails), never correctness.
        tp[].tg[].create_task(
            _helper[FuncType](
                cells, tp[].live, tag, cells[_EPOCH].load(), spin_ns, live + 1
            )
        )
        live += 1


def fork_join[FuncType: def(Int) -> None](func: FuncType, num_workers: Int):
    """Run `func(i)` for every i in [0, num_workers) and wait for all of
    them. See the module docstring."""
    if num_workers <= 1:
        func(0)
        return
    if num_workers > _IDX_MASK:
        _fork_join_plain(func, num_workers)
        return
    var sh: UnsafePointer[_Shared, MutUntrackedOrigin]
    var tp: UnsafePointer[_TypePool, MutUntrackedOrigin]
    try:
        sh = _SHARED.get_or_create_ptr()
        tp = _TYPE_POOL[FuncType].get_or_create_ptr()
    except:
        _fork_join_plain(func, num_workers)
        return
    var spin_ns = sh[].spin_ns
    if spin_ns == 0:
        _fork_join_plain(func, num_workers)
        return
    var cells = sh[].cells
    var free = Int64(0)
    if not cells[2].compare_exchange(free, 1):
        _fork_join_plain(func, num_workers)
        return
    var tag = Int64(Int(tp))
    # Reap this type's finished helpers before the job starts, so the wait
    # does not hold up a published job.
    if tp[].live[].load() == 0:
        tp[].tg[].wait()
        # A TaskGroup keeps a record of every finished task until it is
        # destroyed (~250 B per respawning call), so start a fresh one.
        tp[].tg.destroy_pointee()
        __get_address_as_uninit_lvalue(tp[].tg._mlir_value) = TaskGroup()
    sh[].gen += 1
    var gen = sh[].gen & ((1 << 23) - 1)
    cells[_ARG].store(Int64(Int(UnsafePointer(to=func))))
    cells[1].store(0)
    cells[3].store(tag)
    cells[_MASK].store(gen << 40)
    # Publishing the claim word starts the job; the closure and the tag come
    # first.
    cells[0].store((gen << 40) | (Int64(num_workers) << _IDX_BITS))
    # Never more spinning helpers than the other cores.
    var max_helpers = min(num_workers, num_physical_cores()) - 1
    _spawn_helpers[FuncType](tp, cells, tag, spin_ns, max_helpers)
    var mine = 0
    var topped_up = False
    var sticky = num_workers <= _STICKY_MAX
    if sticky and _claim_bit(cells, gen, 0):
        func(0)
        mine += 1
    while True:
        var i = _try_claim(cells, gen)
        if i < 0:
            break
        if sticky and not _claim_bit(cells, gen, i):
            continue
        func(i)
        mine += 1
        if not topped_up:
            # A helper that timed out just as the job was published was
            # counted live above but will not run it; replace it, or the
            # caller may run every item alone. Done even when no items
            # remain: the replacement then spins for the next call, which
            # measured 4-16% faster on bf16 sq128-sq320 than topping up only
            # while items remain.
            topped_up = True
            _spawn_helpers[FuncType](tp, cells, tag, spin_ns, max_helpers)
    while Int(cells[1].load()) + mine < num_workers:
        _pause()
    sh[].last_end = perf_counter_ns()
    cells[2].store(0)
