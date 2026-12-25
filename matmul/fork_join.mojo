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
  * One pool of helpers serves every closure type: the caller publishes the
    address of a type-erased trampoline for its closure, and a helper calls
    the live job through it. A job of another closure type (an f32 GEMM
    followed by a bf16 one, or the pack pass and the GEMM of the shared-A
    packed path) so reuses the spinning helpers, each on its own core with
    its caches. When each closure type had its own helpers, every change of
    type sent them away and spawned fresh ones on arbitrary threads: about
    2 of 4 items moved core, and a small bf16 AMX call right after an f32
    300^3 ran about 3x slower than in a loop of its own (Granite Rapids).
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
Calls through `fork_join` need no such step: the spinners take any job.

Under the JIT (`mojo file.mojo`, `mojo run`) every call takes the plain
path, which waits for all its tasks. When the program's `main` returns, the
driver unmaps the JIT-compiled code while the runtime's threads are still
running, so a helper still spinning in it, or spawned but not yet started,
crashes the process (a segfault at exit for any script that ends within
0.5 ms of a matmul, examples/demo.mojo among them). Code compiled with
`mojo build`, or loaded from a shared library, lives in a mapped file that
stays until the process ends, so it uses the pool. The launcher tells the
two apart with `dladdr`, which finds no loaded object for JIT memory.

On a thread without a Mojo runtime every call runs on that thread alone (see
`_has_runtime`).
"""

from matmul.static_slots import (
    SLOT_LAST_END,
    SLOT_POOL,
    SLOT_SHARED,
    SLOT_SPIN,
    SLOT_RUN_LAST,
    SLOT_RUN_START,
    SOLE_ACTIVE,
    SOLE_OVERLAP,
    loop_slots,
    static_slots,
)
from std.atomic import Atomic
from std.bit import count_trailing_zeros
from std.ffi import _Global, external_call
from std.memory.alloc import unsafe_alloc
from std.runtime._asyncrt import TaskGroup
from std.sys import CompilationTarget, num_physical_cores
from std.sys.intrinsics import llvm_intrinsic
from std.time import perf_counter_ns


comptime _SPIN_NS = 500_000
comptime _IDX_BITS = 20
comptime _IDX_MASK = (1 << _IDX_BITS) - 1
# The yield epoch's cell of `_Shared`, on its own cache line, away from the
# claim word that every call hammers.
comptime _EPOCH = 8
# The live call's closure address and the address of its type's trampoline,
# on a line of their own; the finished-item counter and the call lock on two
# more.
comptime _ARG = 16
comptime _TAG = 17
comptime _DONE = 24
comptime _LOCK = 32
# A job of at most _STICKY_MAX items publishes its free items as a bit mask
# in the low 40 bits of the claim word.
comptime _STICKY_MAX = 40
comptime _LOW = (1 << 40) - 1


# --- The plain launcher (the fallback for overlapping calls) ----------------


async def _run_task[FuncType: def(Int) -> None](
    func: Pointer[FuncType, ImmAnyOrigin], i: Int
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
    var func_ptr = Pointer(to=func).as_unsafe_any_origin().as_imm()
    var tg = TaskGroup()
    for i in range(1, num_workers):
        tg.create_task(_run_task(func_ptr, i))
    func(0)
    tg.wait()


@always_inline
def _has_runtime() -> Bool:
    """Whether the calling thread has a Mojo runtime to start tasks in (about
    12 ns). A C or Python program that calls into a shared library built from
    this code has none unless it made one, and starting a task there crashes
    the process, so its calls run on the calling thread."""
    return external_call["KGEN_CompilerRT_AsyncRT_GetCurrentCPUDevice", Int]() != 0


# --- The shared pool --------------------------------------------------------


struct _Shared(Movable):
    """State every caller and helper shares, one cache line per role (see
    the layout note below `_make_shared`): cells[0] the claim word, the only
    line idle helpers poll besides the epoch; cells[_EPOCH] the yield epoch
    (bumped by `release_spin_pools`); cells[_ARG] the address of the live
    call's closure, which lives in the caller's frame (a helper reads it
    only while it holds a claimed item of that call, so the frame is
    alive), and cells[_TAG] the address of the trampoline that calls it;
    cells[_DONE] the finished items, a counter that is never reset;
    cells[_LOCK] the call lock.
    The cells are heap memory that is never freed, so a helper may use them
    after the runtime has gone. `spin_ns` is how long an idle helper waits
    for the next job; it is 0 under the JIT, where the pool is not used (see
    the module docstring)."""

    var cells: Pointer[Atomic[Int64], MutUntrackedOrigin]
    var gen: Int64
    var spin_ns: Int
    # When the last AMX GEMM returned (see `amx_recent`).
    var last_amx: Int

    def __init__(out self):
        self.last_amx = 0
        self.spin_ns = _SPIN_NS if _in_mapped_object() else 0
        var c = unsafe_alloc[Int64](48, alignment=64)
        for i in range(48):
            c[i] = 0
        self.cells = c.unsafe_bitcast[Atomic[Int64]]()
        self.gen = 0


def _in_mapped_object() -> Bool:
    """Whether this module's static data lies in a loaded executable or
    shared library (compiled code) rather than in JIT memory."""
    var probe = "agentic_matmul_fork_join_probe"
    var info = unsafe_alloc[Int](4)  # Dl_info: four pointer-sized fields
    var found = external_call["dladdr", Int32](probe.unsafe_ptr(), info)
    info.unsafe_free()
    return found != 0


def _make_shared() -> _Shared:
    return _Shared()


comptime _SHARED = _Global["agentic_matmul_fork_join_pool", _make_shared]


@always_inline
def _shared() raises -> Pointer[_Shared, MutUntrackedOrigin]:
    """The pool's shared state: the `_Global` above, through the static slot
    that memoizes the lookup (see static_slots.mojo). Caller side only: a
    helper never calls this (see `_helper`)."""
    var addr = static_slots()[SLOT_SHARED]
    if addr != 0:
        return Pointer[_Shared, MutUntrackedOrigin](unsafe_from_address=addr)
    return _shared_slow()


@no_inline
def _shared_slow() raises -> Pointer[_Shared, MutUntrackedOrigin]:
    var sh = _SHARED.get_or_create_ptr()
    static_slots()[SLOT_SHARED] = Int(sh)
    return sh


def pool_is_warm() -> Bool:
    """Whether the pool ran a call, or this was last asked, within 3/4 of
    the helpers' spin window. A call into a cold pool pays 30-40 us to wake
    threads, more than a whole job just under the dispatch's serial cutoff,
    so dispatch threads those shapes only while this holds. Asking counts
    as activity: in a burst of small calls the first runs serially, the
    second wakes the pool once, and the rest find it warm, while calls
    spaced past the window all stay serial. False under the JIT, where the
    pool is off."""
    var slots = static_slots()
    var spin1 = slots[SLOT_SPIN]
    if spin1 == 0:
        spin1 = _spin_slot_slow()
    if spin1 <= 1:
        return False
    var now = perf_counter_ns()
    var warm = now - slots[SLOT_LAST_END] < ((spin1 - 1) * 3) // 4
    slots[SLOT_LAST_END] = now
    return warm


def pool_warm_peek() -> Bool:
    """`pool_is_warm` without counting the question as activity: for a gate
    whose cold fallback asks `pool_is_warm` itself, so that a cold call
    asks once and the fallback still sees the pool cold."""
    var slots = static_slots()
    var spin1 = slots[SLOT_SPIN]
    if spin1 == 0:
        spin1 = _spin_slot_slow()
    if spin1 <= 1:
        return False
    return perf_counter_ns() - slots[SLOT_LAST_END] < ((spin1 - 1) * 3) // 4


def pool_active_within(window_ns: Int) -> Bool:
    """Whether the pool ran a call, or `pool_is_warm` was last asked, within
    `window_ns`: the calls come back to back. Not counted as activity."""
    return pool_warm_peek() and (
        perf_counter_ns() - static_slots()[SLOT_LAST_END] < window_ns
    )


def pool_ready(workers: Int) -> Bool:
    """Whether the helpers of a `workers`-wide call are up and the pool is
    free, so that a call small enough to lose to a wake (30-50 us), or
    to the plain launcher beside another caller, can thread. Unlike
    `pool_is_warm`, which also counts questions as activity, it is never true
    before some other call has started the helpers."""
    var tp_addr = static_slots()[SLOT_POOL]
    if tp_addr == 0:
        return False
    var tp = Pointer[_TypePool, MutUntrackedOrigin](unsafe_from_address=tp_addr)
    if Int(tp[].live[].load()) < workers - 1:
        return False
    try:
        return _shared()[].cells[_LOCK].load() == 0
    except:
        return False


def loop_under_way() -> Bool:
    """Whether calls of a few microseconds have asked this for 0.15 ms with no
    gap over 50 us. Waking the helpers takes 30-50 us, which a loop earns back
    and a burst of a few calls does not (f64 1x250x120, the second call after a
    pause: 3 us on one core, 60 us with a wake)."""
    var slots = static_slots()
    var now = perf_counter_ns()
    var last = slots[SLOT_RUN_LAST]
    slots[SLOT_RUN_LAST] = now
    if now - last > 50_000:
        slots[SLOT_RUN_START] = now
        return False
    return now - slots[SLOT_RUN_START] > 150_000


def pool_free() -> Bool:
    """Whether a call would go through the pool, waking it if it sleeps: no
    other call is in it, it is not off (see the JIT note above), and there is
    a runtime to start the helpers in."""
    if not _has_runtime():
        return False
    try:
        return _shared()[].spin_ns != 0 and _shared()[].cells[_LOCK].load() == 0
    except:
        return False


# How long `sole_begin` remembers that two calls overlapped.
comptime _SOLE_NS = 10_000_000


@always_inline
def _sole_active() -> Pointer[Atomic[Int64], MutUntrackedOrigin]:
    return (loop_slots() + SOLE_ACTIVE).unsafe_bitcast[Atomic[Int64]]()


def sole_begin() -> Bool:
    """Count a call in, and say whether it has the machine to itself: no other
    call is between `sole_begin` and `sole_end`, and none overlapped lately.
    For products of a few microseconds that gain from the pool when one
    thread loops over them. With several such threads the cores are busy
    already, and each call on one core gives more in total (4 threads looping
    over f32 4x45x1000: 200 GFLOPS on one core each, 120 when they take turns
    in the pool). With 0.2 ms of memory a caller that lost its core for a time
    slice made the others pass for gone, and the helpers they woke took the
    cores (0.45x). Calls that move from thread to thread one at a time never
    overlap, so they keep the pool."""
    var slots = loop_slots()
    var now = perf_counter_ns()
    if _sole_active()[].fetch_add(1) > 0:
        slots[SOLE_OVERLAP] = now
        return False
    var last = slots[SOLE_OVERLAP]
    return last == 0 or now - last > _SOLE_NS


def sole_end():
    """Count the call out."""
    _ = _sole_active()[].fetch_sub(1)


@no_inline
def _spin_slot_slow() -> Int:
    """Fill the spin-window slot from the pool's shared state (value + 1)."""
    try:
        var v = _shared()[].spin_ns + 1
        static_slots()[SLOT_SPIN] = v
        return v
    except:
        return 1


def amx_stamp():
    """Record that an AMX GEMM just finished on this process."""
    try:
        _shared()[].last_amx = perf_counter_ns()
    except:
        pass


def amx_recent(window_ns: Int) -> Bool:
    """Whether an AMX GEMM finished within `window_ns`: the cores' AMX units
    are then still powered (a first tile product after ~100 us without AMX
    stalls 1.3-3.5 us per core) and each worker's share is still in its L1."""
    try:
        return perf_counter_ns() - _shared()[].last_amx < window_ns
    except:
        return False


def release_spin_pools():
    """Ask every idle spinning helper to leave now, so the runtime's worker
    threads are free for parallel work launched outside `fork_join`. Costs
    one global lookup and one atomic add."""
    try:
        _ = _shared()[].cells[_EPOCH].fetch_add(1)
    except:
        pass


def _new_task_group() -> TaskGroup:
    return TaskGroup()


struct _TypePool(Movable):
    """The pool: the count of its live helpers and the TaskGroup they
    were spawned in (built in place, since a TaskGroup cannot move; it is only
    waited on once every helper has left, to reap them)."""

    var live: Pointer[Atomic[Int64], MutUntrackedOrigin]
    var tg: Pointer[TaskGroup, MutUntrackedOrigin]

    def __init__(out self):
        var c = unsafe_alloc[Int64](1)
        c[0] = 0
        self.live = c.unsafe_bitcast[Atomic[Int64]]()
        var t = unsafe_alloc[TaskGroup](1)
        t.unsafe_write(init_with=_new_task_group)
        self.tg = t


def _make_type_pool() -> _TypePool:
    return _TypePool()


# One pool of helpers for every closure type: a helper reaches the live
# call's closure through a type-erased trampoline whose address the caller
# publishes in cells[_TAG], so a job of another closure type reuses the
# spinning helpers, each still on its own slot (and so its own core).
comptime _POOL = _Global["agentic_matmul_fork_join_helpers", _make_type_pool]
comptime _Tramp = def(Int, Int) thin -> None


def _tramp[FuncType: def(Int) -> None](arg: Int, item: Int):
    Pointer[FuncType, MutUntrackedOrigin](unsafe_from_address=arg)[](item)


@always_inline
def _pause():
    comptime if CompilationTarget.is_x86():
        llvm_intrinsic["llvm.x86.sse2.pause", NoneType]()


# Layout. One cache line each:
#   cells[0]      claim word, the only word idle helpers poll besides the
#                 epoch. gen << 40 | payload. Even gen: payload is a 40-bit
#                 mask of unclaimed items (jobs of up to 40 items). Odd gen:
#                 payload is count << 20 | next (larger jobs).
#   cells[_EPOCH] yield epoch (polled, rarely written)
#   cells[_ARG], cells[_TAG]  closure address and trampoline address, written (only
#                 when they change) before the claim word is published
#   cells[_DONE]  finished-item counter, never reset
#   cells[_LOCK]  call lock, touched by callers only
#   cells[_HOME]  the caller's core | cores << 16, on the epoch line (polled,
#                 written only when the caller changes core)


comptime _HOME = 9


@always_inline
def _cpu() -> Int:
    """The core this thread runs on (sched_getcpu, ~3 ns)."""
    return Int(external_call["sched_getcpu", Int32]())


@always_inline
def _open(c: Int64) -> Bool:
    if (c >> 40) & 1 == 0:
        return (c & _LOW) != 0
    return Int(c & _IDX_MASK) < Int((c >> _IDX_BITS) & _IDX_MASK)


@always_inline
def _claim2(
    cells: Pointer[Atomic[Int64], MutUntrackedOrigin], gen: Int64, slot: Int
) -> Int:
    """Claim an item of the live job (of job `gen` when gen >= 0): `slot`
    if it is still free, else the lowest free one. -1 when none is left."""
    while True:
        var c = cells[0].load()
        var g = c >> 40
        if (gen >= 0 and g != gen) or not _open(c):
            return -1
        var expected = c
        if g & 1 == 0:
            var low = c & _LOW
            var bit = Int64(1) << Int64(slot)
            if slot < 0 or slot >= _STICKY_MAX or (low & bit) == 0:
                bit = low & (-low)
            if cells[0].compare_exchange(expected, c & ~bit):
                return Int(count_trailing_zeros(Int(bit)))
        else:
            if cells[0].compare_exchange(expected, c + 1):
                return Int(c & _IDX_MASK)


async def _helper(
    cells: Pointer[Atomic[Int64], MutUntrackedOrigin],
    live: Pointer[Atomic[Int64], MutUntrackedOrigin],
    spawn_epoch: Int64,
    spin_ns: Int,
    slot: Int,
):
    """One spinning helper. It touches only heap memory passed in (never a
    `_Global`): a helper can start after `main` has returned and the
    runtime has freed its globals. It first tries its spawn slot's item
    on its first job and the item of its core after that (see below),
    then the lowest free item."""
    var idle_start = perf_counter_ns()
    # The yield epoch at spawn (a helper can start after a release it must
    # still obey). It is never refreshed: any later bump sends the helper
    # away at its next idle moment, including one issued while it worked.
    var epoch = spawn_epoch
    var polls = 0
    var spun = False
    while True:
        var c = cells[0].load()
        if _open(c):
            # Ask for the item of this core, counted from the caller's
            # core: the runtime moves the helper threads between cores (on
            # a 4-core Emerald Rapids up to half of the calls changed the
            # worker-to-core map), and an item keyed by helper found its
            # packed B, C rows and scratch slot in another core's cache.
            # Keyed by core, the same core runs the same item from call to
            # call while the caller stays put (bf16 377x87x72 1.19-1.23x,
            # 653x238x84 1.05-1.11x, 597x450x140 1.06-1.10x, sq384
            # 1.08-1.23x; f32 and f64 grids 1.02x). The caller keeps item 0:
            # handing it the item of its core too made a serial call right
            # after a threaded one find its slot-0 lines on another core
            # (bf16 64x64x256 after 334x384x6690 0.74-0.87x).
            # Only once the helper has run a job and kept spinning: a helper
            # just spawned (a cold pool) starts on whatever core the runtime
            # gives it, so keying by core buys nothing there, and its first
            # job asks for its spawn slot as before (keyed by core from the
            # first job, cold calls read 0.93-0.96x across dtypes).
            var want = slot
            if spun:
                var home = Int(cells[_HOME].load())
                var nc = max(home >> 16, 1)
                want = (_cpu() - (home & 0xFFFF) + nc) % nc
            var item = _claim2(cells, c >> 40, want)
            if item >= 0:
                var arg = Int(cells[_ARG].load())
                var fa = Int(cells[_TAG].load())
                var f = Pointer(to=fa).as_unsafe_any_origin().unsafe_bitcast[_Tramp]()[]
                f(arg, item)
                _ = cells[_DONE].fetch_add(1)
                idle_start = perf_counter_ns()
                polls = 0
                spun = True
            continue
        if cells[_EPOCH].load() != epoch:
            break
        polls += 1
        if polls & 63 == 0:
            # Count the spin window from the end of the last call: while a
            # call still holds the lock (other items running), the idle time
            # is restarted. A helper that timed out mid-call left a pool that
            # `pool_is_warm` still read as warm, so the next small call took
            # a warm route and paid the 30-40 us wake: f16 512x2048x11008 on
            # a static K-panel split ran its shares more than 0.5 ms apart,
            # and a 64^3 call right after it took 40 us against 10.
            var now = perf_counter_ns()
            if cells[_LOCK].load() != 0:
                idle_start = now
            elif now - idle_start > spin_ns:
                break
        _pause()
    # Leaving is always safe: the caller claims every item no helper takes.
    _ = live[].fetch_sub(1)


@always_inline
def _spawn_helpers(
    tp: Pointer[_TypePool, MutUntrackedOrigin],
    cells: Pointer[Atomic[Int64], MutUntrackedOrigin],
    spin_ns: Int,
    max_helpers: Int,
):
    """Spawn helpers until `max_helpers` are live."""
    var live = Int(tp[].live[].load())
    while live < max_helpers:
        _ = tp[].live[].fetch_add(1)
        tp[].tg[].create_task(
            _helper(
                cells, tp[].live, cells[_EPOCH].load(), spin_ns, live + 1
            )
        )
        live += 1


def fork_join[FuncType: def(Int) -> None](func: FuncType, num_workers: Int):
    """Run `func(i)` for every i in [0, num_workers) and wait for all of
    them. See the module docstring."""
    if num_workers <= 1:
        func(0)
        return
    if not _has_runtime():
        for i in range(num_workers):
            func(i)
        return
    if num_workers > _IDX_MASK:
        _fork_join_plain(func, num_workers)
        return
    var sh: Pointer[_Shared, MutUntrackedOrigin]
    var tp: Pointer[_TypePool, MutUntrackedOrigin]
    try:
        sh = _shared()
        var tp_addr = static_slots()[SLOT_POOL]
        if tp_addr != 0:
            tp = Pointer[_TypePool, MutUntrackedOrigin](unsafe_from_address=tp_addr)
        else:
            tp = _POOL.get_or_create_ptr()
            static_slots()[SLOT_POOL] = Int(tp)
    except:
        _fork_join_plain(func, num_workers)
        return
    var spin_ns = sh[].spin_ns
    if spin_ns == 0:
        _fork_join_plain(func, num_workers)
        return
    var cells = sh[].cells
    var free = Int64(0)
    if not cells[_LOCK].compare_exchange(free, 1):
        _fork_join_plain(func, num_workers)
        return
    var tf: _Tramp = _tramp[FuncType]
    var tag = Int64(Pointer(to=tf).as_unsafe_any_origin().unsafe_bitcast[Int]()[])
    if tp[].live[].load() == 0:
        tp[].tg[].wait()
        tp[].tg.unsafe_deinit_pointee()
        tp[].tg.unsafe_write(init_with=_new_task_group)
    sh[].gen += 1
    var masked = num_workers <= _STICKY_MAX
    var gen = ((sh[].gen << 1) | Int64(0 if masked else 1)) & ((1 << 23) - 1)
    # The job's description goes to a line the idle helpers do not poll,
    # and only when it changed (the same kernel called again from the same
    # frame depth leaves both words as they are).
    var arg = Int64(Int(Pointer(to=func)))
    if cells[_ARG].load() != arg:
        cells[_ARG].store(arg)
    if cells[_TAG].load() != tag:
        cells[_TAG].store(tag)
    var home = Int64(_cpu() | (num_physical_cores() << 16))
    if cells[_HOME].load() != home:
        cells[_HOME].store(home)
    var done0 = Int(cells[_DONE].load())
    # One store publishes the job; item 0 is the caller's and is never
    # offered (mask mode).
    if masked:
        cells[0].store((gen << 40) | (((Int64(1) << Int64(num_workers)) - 1) & ~Int64(1)))
    else:
        cells[0].store((gen << 40) | (Int64(num_workers) << _IDX_BITS))
    var max_helpers = min(num_workers, num_physical_cores()) - 1
    _spawn_helpers(tp, cells, spin_ns, max_helpers)
    var mine = 0
    var topped_up = False
    if masked:
        func(0)
        mine += 1
    while True:
        var i = _claim2(cells, gen, -1)
        if i < 0:
            break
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
            _spawn_helpers(tp, cells, spin_ns, max_helpers)
    while Int(cells[_DONE].load()) - done0 + mine < num_workers:
        _pause()
    static_slots()[SLOT_LAST_END] = perf_counter_ns()
    cells[_LOCK].store(0)
