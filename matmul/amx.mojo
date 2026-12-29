"""AMX bf16/f16 GEMM: tdpbf16ps / tdpfp16ps tile microkernel (docs/SOL.md idea 3).

Under Precision.FAST f32 runs here too, on tdpbf16ps: each worker rounds the
32-row A block it is about to sweep from f32 to bf16 into its own zero-padded
block (`_amx_convert_block`), B is rounded as it packs, and the f32
accumulators go to the f32 C unrounded (torch's "medium" f32 precision).

f16 runs the same kernel with tdpfp16ps on parts with AMX-FP16 (same
pair-interleaved B layout, same f32 accumulation), behind a stricter shape
gate (`amx_f16_shape_ok`); docs/DESIGN.md "AMX fp16" has the measurements.

Intel AMX does a 16x32 (bf16) by 32x16 (bf16, pair-interleaved) tile FMA into
a 16x16 f32 accumulator tile in ONE instruction (`tdpbf16ps`), ~1024
flops/cycle/core versus 64 for AVX-512 f32 FMA. The stdlib linalg bf16 path
does not use it, so on an AMX part this kernel raises the bf16 ceiling far
past anything the AVX-512 kernels can reach.

Shape of the kernel:

  * N-parallel like the packed kernels: each worker owns a contiguous range
    of 32-column j-tiles and walks it in GROUPS of j-tiles sized to fit the
    packed B group in about 3/8 of the per-core L2 (`_amx_geometry`).
  * Per group the worker pair-interleaves B into the VNNI layout tdpbf16ps
    needs (packed row k2 holds the (b[2k2][j], b[2k2+1][j]) pairs, 64 bytes
    per row per 16-column panel). The pack is row-outer over the whole
    group: each visit to a B row pair reads the group's contiguous column
    span (group x 64 bytes) in one go, so the TLB miss and the L3 fetch that
    every row of a wide B costs (rows are N x 2 bytes apart, more than a page
    for the wide-N shapes) are paid once per group instead of once per
    j-tile.
  * Then the worker sweeps M in 32-row blocks, and for each block runs every
    j-tile in the group: the 32-row A block is pulled from L3/L2 once per
    group and hits L2 for the rest of the group, instead of being re-streamed
    per j-tile.
  * Each 32x32 C block is a 2x2 grid of accumulator tiles (tmm0-3) that stays
    in tile registers across the K sweep. A is read straight from the
    row-major source by `tileloadd`'s strided row gather (no A pack), B rows
    stream from the L2-resident packed group.
  * Up to K=3072 (on a 2 MB L2) the K sweep is one block and C is written
    exactly once. A taller K is split into 2048-deep K blocks so the group
    keeps its size; the f32 accumulators park in a scratch between K blocks
    (`_amx_geometry` has the measurements).
  * The f32 accumulator tiles are stored to a scratch and narrowed to the
    bf16 C once per block.
  * Edges are zero-padded copies: a partial last A block (m % 32 rows) is
    copied once into a padded 32-row block, the partial last K step (k % 32
    columns) of each A block into a padded 32x32 block, and B rows past K
    and columns past N pack as zeros. The tile FMAs then run unmasked on
    every shape and the C store keeps only the live rows and columns.
  * The pack buffers and scratch come from a reusable workspace
    (`matmul/workspace.mojo`), and a small product (m*n*k < 2^23) runs on
    the calling thread: at tile speeds the page faults of a fresh buffer and
    the wake-up of the workers were both a visible share of the call.

The grouping is the whole difference between the first version (one j-tile
packed and swept at a time) and this one, and it is worth 1.4-1.7x on every
wide-N or large-M shape on the 2.10 GHz Granite Rapids box (docs/DESIGN.md
"AMX bf16", third pass). Software prefetch of the next K-step's A/B lines
into L1 was also tried and lost 5-25% everywhere; the hardware prefetcher
already covers the L2-resident streams.

The tile instructions are LLVM's immediate-tile-register AMX intrinsics
(`llvm.x86.tileloadd64`, `llvm.x86.tdpbf16ps`, ..., the same family clang's
`_tile_loadd`-style intrinsics lower to) through `llvm_intrinsic`, with the
tile numbers as compile-time parameters so they land as the immediates the
intrinsics require. LLVM's other AMX family (`*.internal`, whose values the
register allocator assigns) needs the `x86_amx` IR type, which Mojo cannot
express, so the fixed-register form is the right fit; nothing else in a
worker touches tile state, so fixed tmm numbers are safe. Everything is
comptime-gated on `CompilationTarget.has_intel_amx()`: on a target without
the amx-tile feature none of the intrinsics are instantiated (they would be
rejected at instruction selection), and the dispatch gate folds to False.

Using AMX at all needs a per-process opt-in from the kernel:
`arch_prctl(ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA)` (one
`external_call["syscall"]`), memoized together with the cpuid feature check
in `amx_bf16_usable()`. Each worker invocation sets the tiles up (all 8 tiles
16 rows x 64 bytes, `_amx_load_config`) and frees them (`_amx_release`) around
its j-tile range.

The dispatch gate (`amx_shape_ok_for[dtype]` + `amx_usable[dtype]`, both
checked in dispatch.matmul_dispatch) keeps every other dtype and machine
byte-identical. bf16 runs here with at least 8 rows above the tiny cutoff
(`amx_shape_ok`) on a CPU that reports AMX-TILE + AMX-BF16 and grants the
tile-data xstate. f16 runs here only inside the stricter `amx_f16_shape_ok`
gate, on a CPU that also reports AMX-FP16, with a compile target that has the
amx-fp16 feature; everywhere else f16 keeps its AVX-512 FP16 / f32 routes.

Numerics: tdpbf16ps (bf16) and tdpfp16ps (f16) multiply each element pair,
round the products to f32 and add them into the f32 accumulator per
pair-step, which is not bit-identical to the AVX-512 path's sequential FMA
over k. C is rounded from f32 to the storage dtype once, at the store. tests/test_dtypes.mojo gates the
result against a naive f64 reference at the same tolerance as the f32
compute path.
"""

from matmul.cpu_cache import cpuid, l2_cache_size, physical_cores
from matmul.fork_join import fork_join, pool_is_warm, pool_free, pool_ready, pool_warm_peek, amx_recent, amx_stamp
from matmul.matrix import Matrix
from matmul.tile import Tile
from matmul.static_slots import (
    AMX_SLOT_ASK,
    AMX_SLOT_STREAK,
    LOOP_AMX_END,
    LOOP_CALLER,
    LOOP_COUNT,
    LOOP_LAST,
    LOOP_OTHER,
    LOOP_START,
    SLOT_AMX_BF16,
    SLOT_AMX_FP16,
    amx_core_slots,
    loop_slots,
    static_slots,
)
from matmul.workspace import Scratch
from std.atomic import Atomic
from std.ffi import _Global, c_int, external_call
from std.math import ceildiv
from std.memory import unsafe_memcpy, unsafe_memset_zero, stack_allocation, bitcast
from std.sys import CompilationTarget, num_physical_cores, size_of
from std.sys.intrinsics import (
    _RegisterPackType,
    llvm_intrinsic,
    masked_load,
    masked_store,
    prefetch,
    PrefetchOptions,
)


def _detect_amx_bf16() -> Int:
    """1 when the CPU reports AMX-TILE + AMX-BF16 (cpuid leaf 7 EDX bits 24
    and 22) AND the kernel grants the tile-data xstate
    (arch_prctl(ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA)); else 0. The cpuid
    re-check on top of the comptime target feature guards against running a
    binary on a different host than it was compiled on. The syscall is
    Linux-specific, which is fine: it only runs after both gates pass, and
    AMX parts are Linux servers."""
    comptime if not CompilationTarget.has_intel_amx():
        return 0
    var r = cpuid(7, 0)
    if (r.edx >> 24) & 1 == 0 or (r.edx >> 22) & 1 == 0:
        return 0
    # SYS_arch_prctl = 158, ARCH_REQ_XCOMP_PERM = 0x1023, XTILEDATA = 18.
    var rc = external_call["syscall", Int](Int(158), Int(0x1023), Int(18))
    return 1 if rc == 0 else 0


comptime _AMX_OK = _Global["agentic_matmul_amx_bf16", _detect_amx_bf16]


def _detect_amx_fp16() -> Int:
    """1 when the AMX bf16 kernel is usable and the CPU also reports AMX-FP16
    (cpuid leaf 7 subleaf 1 EAX bit 21, Granite Rapids and later); else 0.
    Linux hides amx_fp16 from /proc/cpuinfo on some kernels, so cpuid is the
    reliable check. The tile-data permission is shared with bf16, so the
    bf16 detection (and its syscall) runs first."""
    comptime if not _HAS_AMX_FP16_TARGET:
        return 0
    if not amx_bf16_usable():
        return 0
    var r = cpuid(7, 1)
    return 1 if (r.eax >> 21) & 1 == 1 else 0


comptime _AMX_FP16_OK = _Global["agentic_matmul_amx_fp16", _detect_amx_fp16]

# tdpfp16ps can only be instruction-selected when the compile target carries
# the amx-fp16 feature (Granite Rapids and later). Without it the f16 tile
# path compiles to nothing and the gate folds to False.
# vcvtne2ps2bf16 (two f32 vectors to one bf16 vector) needs avx512bf16 on
# the compile target; every AMX-BF16 part has it.
comptime _HAS_AVX512_BF16 = CompilationTarget._has_feature["avx512bf16"]()

comptime _HAS_AMX_FP16_TARGET = CompilationTarget.has_intel_amx() and CompilationTarget._has_feature["amx-fp16"]()


def amx_fp16_usable() -> Bool:
    """True when the AMX fp16 tile kernel (tdpfp16ps) can run on this
    machine, memoized like `amx_bf16_usable`."""
    comptime if not _HAS_AMX_FP16_TARGET:
        return False
    var v = static_slots()[SLOT_AMX_FP16]
    if v != 0:
        return v == 2
    return _amx_fp16_usable_slow()


@no_inline
def _amx_fp16_usable_slow() -> Bool:
    try:
        var ok = _AMX_FP16_OK.get_or_create_ptr()[] == 1
        static_slots()[SLOT_AMX_FP16] = 2 if ok else 1
        return ok
    except:
        return False


def amx_usable[dtype: DType]() -> Bool:
    """The machine half of the AMX dispatch gate for a storage dtype: bf16
    needs AMX-BF16, f16 needs AMX-FP16, anything else never runs here."""
    comptime if dtype == DType.bfloat16:
        return amx_bf16_usable()
    elif dtype == DType.float16:
        return amx_fp16_usable()
    else:
        return False


def amx_bf16_usable() -> Bool:
    """True when the AMX bf16 tile kernel can run on this machine, memoized
    (cpuid + one syscall on first call, a load afterwards). Comptime-False
    on targets without the amx-tile feature, so the dispatch branch folds
    away entirely there."""
    comptime if not CompilationTarget.has_intel_amx():
        return False
    var v = static_slots()[SLOT_AMX_BF16]
    if v != 0:
        return v == 2
    return _amx_bf16_usable_slow()


@no_inline
def _amx_bf16_usable_slow() -> Bool:
    try:
        var ok = _AMX_OK.get_or_create_ptr()[] == 1
        static_slots()[SLOT_AMX_BF16] = 2 if ok else 1
        return ok
    except:
        return False


@always_inline
def amx_shape_ok(m: Int, n: Int, k: Int) -> Bool:
    """The shape half of the AMX dispatch gate: above the tiny cutoff and at
    least 8 rows. Any M, N and K work: a partial trailing A block and a
    partial trailing K step load from zero-padded copies, a partial trailing
    16-column panel packs zero-padded, and the C store masks the dead rows
    and columns. The kernel has to pack all of B whatever M is, and a few
    rows cannot pay that back: against the AVX-512 routes it measured
    0.79-0.97x at M = 2..6 on a 2048-square B and 1.08-2.5x from M = 8 up
    (every shape tried), so M < 8 stays on the AVX-512 routes. Shared by
    matmul_dispatch and the benchmark's roofline pick so the two can never
    disagree.

    Below the 2^19 cutoff the serial AMX kernel still wins once M >= 32:
    against the serial AVX-512 kernel on a 4-core Emerald Rapids it measured
    2.0-2.4x on 32x32x32 and 33x33x33, 5.5x on 64x64x64 (90 -> 490 GFLOPS),
    4-5x on 64x16x64 and 64x48x48, 1.67x on 64x64x16. With 8 or 16 rows it
    lost (8x64x64 0.7x, 16x16x16 0.4x, 16x64x64 1.05-1.2x, too close), with
    K = 8 too (64x64x8 0.95x, 32x200x8 0.78x: one zero-padded 32-deep step
    for 8 real ones), and below 2^15 the tile setup does not pay. So shapes
    with M >= 32, K >= 16 and MNK >= 2^15 take AMX too."""
    var mnk = m * n * k
    if m >= 32 and k >= 16 and mnk >= (1 << 15):
        return True
    # A K step is 32 deep and a shorter K pads to it, so below K = 8 the
    # tile unit runs mostly on zeros: the M-parallel no-pack kernel ran
    # 1.3-11x faster (2048x777x2 16 -> 170 GFLOPS, 4096x512x4 1.3x). At
    # K = 8-15 AMX still won on a big C and lost on a small one
    # (640x255x8 0.39x, 2048x777x8 level, 1000x1000x12 1.45x ahead), so
    # there it needs M * N >= 2^19, or 2^18 from K = 12 (48x8000x12 kept
    # AMX 1.1-1.5x ahead, 63x4096x15 lost it 0.55x).
    if k < 8 or (k < 16 and m * n < (1 << (18 if k >= 12 else 19))):
        return False
    # 8 rows with N up to 640 and B within the column-split kernel's 2 MB
    # bound: AMX packs all of B for 8 rows, and the column split ran
    # 2-4x faster (8x640x512 90 -> 359, 8x127x3000 2.0x, 8x255x2048 2.0x).
    # Wider N kept AMX ahead (8x1024x1024 0.62x, 8x4096x256 0.94x).
    if m <= 8 and n <= 640 and k * n * 2 <= (1 << 21):
        return False
    return mnk >= (1 << 19) and m >= _AMX_MIN_M


@always_inline
def amx_f16_shape_ok(m: Int, n: Int, k: Int) -> Bool:
    """The shape half of the AMX dispatch gate for f16, stricter than
    `amx_shape_ok`. f16 competes against the native AVX-512 FP16 kernels,
    which run about twice as fast as the widened bf16 routes, so the tile
    kernel has to amortize more. Measured against those routes in one
    process on a 4-core Granite Rapids (new/old, 10 epochs):

      * small M: 0.53x at M=8 and 0.71x at M=16 on a 2048-square B, ties
        from M=32 to 48 (down to 0.77x at 48x11008x256), and 1.0-1.5x from
        M=64. So M >= 64.
      * shallow K: a K step is 32 deep and the K tail pads to it, so a
        short K wastes the tile unit (0.35x at K=16, 0.58x at K=32 on a
        2048-square C, a tie at K=64, 1.5-1.75x from K=128). So K >= 128.
      * small products: below 2^23 the kernel runs on one core and loses to
        four AVX-512 FP16 cores (0.67-0.81x at 64x128x512, 64x256x256 and
        64x384x256). So M*N*K >= 2^23, the threaded range.
      * thin N: N=64 splits into two j-tiles, so at most two cores work.
        So N >= 128.

    Shapes outside the gate keep the old route, so they are byte-identical
    to before."""
    if m < _AMX_F16_MIN_M or k < _AMX_F16_MIN_K or n < 128:
        return False
    return m * n * k >= (1 << 23)


def amx_shape_ok_for[
    dtype: DType, FAST: Bool = False
](m: Int, n: Int, k: Int) -> Bool:
    """The shape gate for a storage dtype: `amx_shape_ok` for bf16 and for
    f16 under Precision.ACCURATE, `amx_f16_shape_ok` for f16 under FAST.

    Under ACCURATE f16 off the tile unit computes in f32 on the same widened
    kernels as bf16, so it shares bf16's gate. Under FAST it competes with
    the native AVX-512 FP16 kernels (2x the f32 width), and keeps the
    stricter gate measured against them."""
    comptime if dtype == DType.float16 and FAST:
        return amx_f16_shape_ok(m, n, k)
    else:
        return amx_shape_ok(m, n, k)


@always_inline
def amx_small_bf16_ok(m: Int, n: Int, k: Int) -> Bool:
    """bf16 products that `amx_shape_ok` leaves to AVX-512 and an awake tile unit
    runs faster. The time on AVX-512 follows the multiply-adds, the time on
    tiles the count of tile products (16 x 16 x 32, partial ones cost a full
    one) plus a fixed part, and the line below is where the two meet. On 148
    random shapes of 9-31 rows (Emerald Rapids, 4 cores, in a loop) it took
    90, 2.05x faster in the geomean and 0.95x at worst."""
    return (
        m > 8
        and n >= 8
        # 32 rows and more with a K of 8-15 stay where `amx_shape_ok` left them.
        and k >= (8 if m < 32 else 16)
        and m * n * k < (1 << 19)
        and m * n * k
        >= 20000 + 1843 * (ceildiv(m, 16) * ceildiv(n, 16) * ceildiv(k, 32))
    )


# A small product goes to the tiles after this many asks in a row, each within
# `_AMX_AWAKE_TICKS` of the one before. The time stamp counter of the AMX parts
# runs at 2-3 GHz, so these are about 60 us and 0.4 ms.
comptime _AMX_STREAK = 2
comptime _AMX_AWAKE_TICKS = 130_000
comptime _AMX_NAP_TICKS = 850_000


@always_inline
def _ticks_and_core() -> Tuple[Int, Int]:
    """The time stamp counter and an id of the core it was read on, from one
    instruction. The runtime's clock and sched_getcpu go through the kernel's
    shared page, which made a call after a 2 ms sleep about 4% slower. (0, 0)
    off x86."""
    comptime if CompilationTarget.is_x86():
        var r = llvm_intrinsic[
            "llvm.x86.rdtscp", _RegisterPackType[Int64, Int32]
        ]()
        return (Int(r[0]), Int(r[1]))
    return (0, 0)


@no_inline
def amx_awake[RECORD: Bool = True](m: Int, n: Int, k: Int, gain: Int = 0) -> Bool:
    """Whether a bf16 product `amx_small_bf16_ok` lets through should run on the
    tiles, given how long ago the last one asked.

    The core powers its tile unit down when it is idle, and the first tile
    product after that waits 2-5 us, longer than many of these calls take
    on AVX-512. So calls in a loop go to the tiles from the third on, calls
    up to 0.4 ms apart when they are big enough to earn the wait back in one
    call, and calls further apart only near the 2^19 cutoff with tiles at
    least half full. Emerald Rapids, 9-31 rows on tiles against AVX-512: right
    after an f32 300^3 call 1.2-3.7x from 2^17 and down to 0.4x below,
    after a 2 ms sleep 0.97-1.6x from 2^18 and 0.4-1.3x below.

    Each core powers its own unit, so each keeps its own time and count.
    Without RECORD the ask leaves no trace, for a caller that may hand the
    call on to a route that asks again: a second ask within the same call
    would take the first one for a loop.

    A caller that has an estimate of how much sooner the tiles finish once they
    are awake passes it as `gain`, in 1/100 ns: that decides instead of the
    size, by whether it covers the wake-up. After an f32 300^3 call the two
    meet at an estimated 0.75 us on 4 cores (34 random bf16 shapes, 0.48-0.9x
    below, 1.0-4.1x above) and at 1.2 us on one."""
    var here = _ticks_and_core()
    var slots = amx_core_slots(here[1])
    var gap = here[0] - slots[AMX_SLOT_ASK]
    comptime if RECORD:
        slots[AMX_SLOT_ASK] = here[0]
    var streak = slots[AMX_SLOT_STREAK]
    if gap < _AMX_AWAKE_TICKS:
        if streak >= _AMX_STREAK:
            return True
        streak += 1
    else:
        streak = 0
    var mnk = m * n * k
    var big = mnk >= (1 << 17) and (
        gap < _AMX_NAP_TICKS
        or (
            mnk >= (1 << 18)
            and 2 * mnk
            >= 8192 * (ceildiv(m, 16) * ceildiv(n, 16) * ceildiv(k, 32))
        )
    )
    if gain > 0:
        var nap = _AMX_NAP_WAKE_ONE if physical_cores() == 1 else _AMX_NAP_WAKE
        big = gain > (nap if gap < _AMX_NAP_TICKS else _AMX_COLD_WAKE)
    comptime if RECORD:
        slots[AMX_SLOT_STREAK] = _AMX_STREAK if big else streak
    return big


# The `gain` from which waking the tile unit pays, in 1/100 ns: up to 0.4 ms
# after the last ask, and after longer.
comptime _AMX_NAP_WAKE = 75_000
comptime _AMX_NAP_WAKE_ONE = 120_000
comptime _AMX_COLD_WAKE = 300_000


@no_inline
def amx_note_awake():
    """Record that a tile product just ran on this core, for the next
    `amx_awake`."""
    var here = _ticks_and_core()
    var slots = amx_core_slots(here[1])
    slots[AMX_SLOT_ASK] = here[0]
    slots[AMX_SLOT_STREAK] = _AMX_STREAK


# A run of asks this long (about 100 us) and of this many calls has earned the
# 30-50 us that waking the pool costs.
comptime _LOOP_TICKS = 250_000
# The most between two asks of a run, about 30 us: 60 us let a product between
# f32 300^3 calls thread, whose tile units had gone to sleep (128^3 0.72x).
comptime _LOOP_GAP_TICKS = 65_000
comptime _LOOP_CALLS = 16


@no_inline
def amx_loop(workers: Int) -> Bool:
    """Whether a bf16 product of 2^19 to 2^21 multiply-adds, 2-6 us on one
    core, should run on `workers` threads. Yes right after a threaded AMX call
    while the helpers are up. Yes too once such products have come from this
    thread, each within about 30 us of the one before, 16 times over 100 us:
    waking the pool then costs about what the loop has already taken. Waking
    it for the second call of a loop made a burst of three calls about 3x
    slower. No while another thread asks as well: it would share its core
    with a helper. (Callers of other products are not seen, as with every
    call that threads.)

    Ask once per product: an ask counts as a call."""
    var here = _ticks_and_core()
    var now = here[0]
    var slots = loop_slots()
    var last = slots[LOOP_LAST]
    slots[LOOP_LAST] = now
    if now - last > _LOOP_GAP_TICKS:
        slots[LOOP_COUNT] = 0
        slots[LOOP_START] = now
        # A call after a pause leaves here, having touched one cache line.
        if now - slots[LOOP_AMX_END] > _AMX_AWAKE_TICKS:
            return False
    # The address of the thread's errno tells callers apart; the core would
    # not, a caller moves between cores.
    var caller = here[1]
    comptime if CompilationTarget.is_linux():
        # The standard library's signature: two for one symbol do not build.
        caller = Int(external_call["__errno_location", Pointer[c_int, MutUntrackedOrigin]]())
    if slots[LOOP_CALLER] != caller:
        slots[LOOP_CALLER] = caller
        slots[LOOP_OTHER] = last
        slots[LOOP_COUNT] = 0
        slots[LOOP_START] = now
    var count = slots[LOOP_COUNT] + 1
    slots[LOOP_COUNT] = count
    if now - slots[LOOP_OTHER] < _AMX_AWAKE_TICKS:
        return False
    if count > _LOOP_CALLS and now - slots[LOOP_START] > _LOOP_TICKS:
        return pool_free()
    return now - slots[LOOP_AMX_END] < _AMX_AWAKE_TICKS and pool_ready(workers)


def amx_one_caller() -> Bool:
    """Whether no second thread was seen in `amx_loop` lately, for a caller that
    has just asked it."""
    return _ticks_and_core()[0] - loop_slots()[LOOP_OTHER] >= _AMX_AWAKE_TICKS


def amx_threads_done(threads: Int):
    """After an AMX call on `threads` threads, on the caller, for `amx_recent`.
    `amx_loop` only counts calls on several: one thread leaves the tile units
    of the other cores asleep."""
    amx_stamp()
    if threads > 1:
        loop_slots()[LOOP_AMX_END] = _ticks_and_core()[0]


@always_inline
def amx_f32_shape_ok(m: Int, n: Int, k: Int) -> Bool:
    """The shape gate for f32 on the bf16 tile kernel (Precision.FAST only):
    `amx_shape_ok`, the bf16 gate."""
    return amx_shape_ok(m, n, k)


# --- The tile ops, one comptime-numbered intrinsic each ---------------------


@always_inline
def _tile_zero[t: Int]():
    llvm_intrinsic["llvm.x86.tilezero", NoneType](Int8(t))


@always_inline
def _tile_load[
    t: Int, dtype: DType, org: Origin
](p: Pointer[Scalar[dtype], org], stride_bytes: Int):
    """tileloadd tmm{t} <- 16 rows of 64 bytes at `p`, rows `stride_bytes`
    apart."""
    llvm_intrinsic["llvm.x86.tileloadd64", NoneType](
        Int8(t), p, Int64(stride_bytes)
    )


@always_inline
def _tile_load_nt[
    t: Int, dtype: DType, org: Origin
](p: Pointer[Scalar[dtype], org], stride_bytes: Int):
    """tileloaddt1: `_tile_load` with the non-temporal hint. The rows still
    come through the cache hierarchy, but they do not displace what is
    resident in the L1, so the packed B stream leaves the A block there."""
    llvm_intrinsic["llvm.x86.tileloaddt164", NoneType](
        Int8(t), p, Int64(stride_bytes)
    )


@always_inline
def _tile_store_any[
    t: Int, dtype: DType, org: MutOrigin
](p: Pointer[Scalar[dtype], org], stride_bytes: Int):
    llvm_intrinsic["llvm.x86.tilestored64", NoneType](
        Int8(t), p, Int64(stride_bytes)
    )


@always_inline
def _tile_dpbf16ps[dst: Int, src_a: Int, src_b: Int]():
    """tmm{dst} (16x16 f32) += tmm{src_a} (16x32 bf16) * tmm{src_b} (32x16
    bf16, pair-interleaved)."""
    llvm_intrinsic["llvm.x86.tdpbf16ps", NoneType](
        Int8(dst), Int8(src_a), Int8(src_b)
    )


@always_inline
def _tile_dpfp16ps[dst: Int, src_a: Int, src_b: Int]():
    """tmm{dst} (16x16 f32) += tmm{src_a} (16x32 f16) * tmm{src_b} (32x16
    f16, pair-interleaved). Only valid on an amx-fp16 compile target."""
    llvm_intrinsic["llvm.x86.tdpfp16ps", NoneType](
        Int8(dst), Int8(src_a), Int8(src_b)
    )


@always_inline
def _tile_dp[dtype: DType, dst: Int, src_a: Int, src_b: Int]():
    """The tile dot product for the storage dtype: tdpbf16ps for bf16,
    tdpfp16ps for f16. Both take the same pair-interleaved B layout."""
    comptime if dtype == DType.float16:
        # The kernel body is still elaborated on targets without amx-fp16
        # (amx_bf16_gemm_geo returns before reaching it), so only emit the
        # instruction where it can be selected.
        comptime if _HAS_AMX_FP16_TARGET:
            _tile_dpfp16ps[dst, src_a, src_b]()
    else:
        _tile_dpbf16ps[dst, src_a, src_b]()


@always_inline
def _tile_store[
    t: Int, org: MutOrigin
](p: Pointer[Float32, org], stride_bytes: Int):
    llvm_intrinsic["llvm.x86.tilestored64", NoneType](
        Int8(t), p, Int64(stride_bytes)
    )


@always_inline
def _amx_configure(work: Int = 0):
    """Load the palette-1 tile config: all 8 tiles 16 rows x 64 bytes. Run
    once per worker invocation (tile config is per-thread state). The config
    block must be 64-byte aligned (ldtilecfg #GPs otherwise).

    A product of more than `_AMX_KEEP_WORK` multiply-adds passes its `work` and
    loads the config without looking at the current one, since
    `_amx_release` gave that up after the last such product. This also keeps
    the machine code of the bf16 sweep that follows as fast as it was: with the
    comparison alone the compiler laid it out differently, and products with 65
    to 100 columns over a deep K ran at 0.87-0.92x (3106x65x8172, 2048x65x4096,
    3000x100x4096, 4 cores of an Emerald Rapids). Time those after an edit here
    or in `_amx_sweep_worker`."""
    var cfg = stack_allocation[64, UInt8, alignment=64]()
    for i in range(64):
        cfg[i] = 0
    cfg[0] = 1  # palette
    comptime for t in range(8):
        cfg[16 + 2 * t] = 64  # colsb, low byte
        cfg[48 + t] = 16  # rows
    if work > _AMX_KEEP_WORK:
        llvm_intrinsic["llvm.x86.ldtilecfg", NoneType](cfg)
    else:
        _amx_load_config(cfg)


@always_inline
def _amx_load_config(cfg: Pointer[UInt8, _]):
    """Load the 64-byte aligned tile config `cfg`, unless this thread already
    runs with it: reading the config back is almost free, while loading one
    takes about 60 ns, and on a core shared with a busy hardware thread often
    another 0.28 us once operands are copied and four tiles are filled after it
    (Emerald Rapids, a C loop of those steps: 520 against 380 cycles, shared
    1360 against 680). A load would also clear the tiles, so every kernel
    clears or fills a tile before it adds to it."""
    var now = stack_allocation[64, UInt8, alignment=64]()
    llvm_intrinsic["llvm.x86.sttilecfg", NoneType](now)
    var same = now.unsafe_load[width=64]().eq(cfg.unsafe_load[width=64]())
    if not same.reduce_and():
        llvm_intrinsic["llvm.x86.ldtilecfg", NoneType](cfg)


@always_inline
def _amx_release(work: Int = _AMX_KEEP_WORK + 1):
    """Return the tile file to the init state so later thread work carries no
    tile xstate. A product of up to `_AMX_KEEP_WORK` multiply-adds on the
    calling thread passes its `work` and leaves the tiles set up, for the next
    one in a loop."""
    if work > _AMX_KEEP_WORK:
        llvm_intrinsic["llvm.x86.tilerelease", NoneType]()


# How many bytes a kernel may copy between two tile products before it sends one
# more to keep the tile unit awake, see `_amx_stay_awake`.
comptime _AMX_NAP_BYTES = 4096


@always_inline
def _amx_stay_awake[d: Int, a: Int, b: Int]():
    """A tile product whose result nobody reads, into the free tile `d` from the
    tiles `a` and `b`, whatever they hold.

    The core puts its tile unit to sleep after about 0.2 us without a product,
    and the next one then waits about 0.25 us (Emerald Rapids: four products take
    160 cycles up to a pause of 500 cycles, and 730 after a longer one). Copying
    operands for that long is enough. So the kernels send one of these when
    they start, for calls that follow each other closely, and one for each
    `_AMX_NAP_BYTES` they copy: 1.13x for `bf16_rows_gemm` on 70 random shapes of 2^13
    to 2^19 multiply-adds. More of them get in the way of the real products (one for each 1024
    bytes 1.07x)."""
    _tile_dpbf16ps[d, a, b]()


# The most multiply-adds after which a product leaves the tiles set up.
comptime _AMX_KEEP_WORK = 1 << 20

comptime _AMX_KC_TALL = 2048
comptime _AMX_MIN_M = 8
comptime _AMX_F16_MIN_M = 64
comptime _AMX_F16_MIN_K = 128


def _amx_geometry(k: Int) -> Tuple[Int, Int, Int]:
    """Pick (K block depth, j-tiles per group, 32-row A blocks per M block)
    for a K.

    A group's VNNI-packed B is kc x 64 bytes per j-tile and has to stay in
    the L2 while the M sweep re-reads it, so the group is as many j-tiles as
    fit 3/8 of the per-core L2 (768 KB on a 2 MB L2: best or within noise on
    every K <= 2048 shape, 512 KB gives back 5-15% on the large-M band, 1 MB+
    gives back 5-20% on the small-M band).

    While at least 4 j-tiles fit at the full K (K <= 3072 on a 2 MB L2) the
    sweep runs the whole K in one block: the accumulator tiles never leave
    the registers and B is packed once per group. A taller K shrinks the
    group, down to one j-tile, and a small group re-streams all of A from L3
    per group and makes the pack visit each B row once per group for a few
    bytes (dn-m512, K=11008, one j-tile per group: the pack alone was 40% of
    the runtime). Those shapes split K into 2048-deep blocks: each K block
    runs over a full-size group and the whole M (up to 2048 rows), and the
    f32 accumulators are carried between K blocks in a scratch (four tile
    loads and stores per 64 K steps, a few percent). Measured against the
    single K block: 1.4x on dn-m512, 1.3-1.4x on a 2048 x 2048 x 11008, and
    +2-13% at K=4096 (three j-tiles per group).

    Splitting K finer does not pay. An L1-sized K block (256 deep, so one
    operand stays in L1) measured 0.68x the single block on a 2048-cube
    compute-only run: storing and reloading the four accumulator tiles every
    8 steps costs more than the L1 residency returns. Packing A into
    contiguous tiles also lost (0.77x, the extra copy of A is not paid back:
    `tileloadd`'s strided row gather from the L2-resident source is already
    within ~10% of a contiguous L2 stream)."""
    var l2 = l2_cache_size()
    var budget = (3 * l2) // 8 if l2 > 0 else 768 * 1024
    var group = budget // (k * 64)
    if group >= 4:
        return (k, group, 1)
    return (_AMX_KC_TALL, max(1, budget // (_AMX_KC_TALL * 64)), 64)


comptime _AMX_PIECE_STEPS = 16
comptime _AMX_PIECE_MIN_STEPS = 25
comptime _AMX_NT_MIN_STEPS = 9


def _amx_geometry_bf16(m: Int, k: Int, n: Int = 0, one_kb_thin: Bool = False, shallow_nt: Bool = False) -> Tuple[Int, Int, Int, Int, Int]:
    """`_amx_geometry` for bf16 storage, plus the K piece length in 32-deep
    steps (0: no pieces) and whether the packed B loads with `tileloaddt1`
    (1) or `tileloadd` (0). Measured on one 4-core Granite Rapids
    VM (48 KB L1D, 2 MB L2), old and new kernel interleaved in one process.

    What bounds the K sweep is the L1. A 2x2 step loads 2 KB of A and 2 KB
    of B; with both streaming from the L2 it takes 45 ns, with the A block
    resident in the L1 and only B streaming 24-26 ns (microbenchmark, 1.4
    against 2.6 TFLOPS). Plain tile loads of B push the A block out (33 ns
    with a 32 KB A block); `tileloaddt1` for B leaves it in (26 ns, and 27.5
    ns with a 48 KB block). So:

      * From K = 288 (9 steps) a single K block loads the B panels with
        `tileloaddt1`. Against plain loads, 1 core: 1024x1024xK 1.06-1.13x
        at K = 288-352, 1.13x at 384, 1.2-1.3x at 512, 1.27x at 640, 1.19x
        at 768; 300^3 1.14-1.16x. Shallower it lost 3-6% (K = 64, 128, 256:
        the hinted load is a little slower than the plain one and the L1
        already holds the A block), and on the K block path 2-3%
        (1024x1024x4096, 512x512x11008), so both keep plain loads.
      * From K = 769 (25 steps, a 32-row A block past the 48 KB L1) the
        single K block is swept in pieces of at most 16 steps. Each piece
        runs over every j-tile of the group before the next piece; its
        first j-tile stores the A tiles it loaded to a contiguous 32 KB
        block that the other j-tiles read (that also takes the tile rows
        off the 2 KB and 4 KB row strides of K = 1024 and 2048, which alias
        in the L1 sets, and stands in for `pack_a`); the accumulators park
        in the scratch between pieces, one tile load and store each. That
        round trip is why shorter pieces or a lower threshold lose:
        1024x1024xK in pieces against one piece, both with `tileloaddt1`:
        K = 640 1.06 against 1.27x, 768 1.12 against 1.19x, 832 1.12 against
        1.02x, 960 1.15 against 1.0x, 1024 1.18-1.26 against 1.08x. Pieces
        of 22-24 steps lost at 2048^3 (0.8-0.95x of 16).
      * In pieces the group grows from 3/8 to half the L2 (16 j-tiles at
        K = 1024, 8 at 2048) when A does not fit the L2 beside it: every
        group streams all of A from the L3, about 2.5 ns a line on this
        part whatever the access pattern, and B no longer competes for the
        L1 (2048^3 1.10-1.18x against 1.03-1.12x at 6 j-tiles; 1024^3 past
        1.25 MB falls off: 0.86-0.95x). A group that size depends on which
        physical pages the pack buffer got (2048^3 ran 0.96-1.09x from
        process to process on 4 KB pages, 1.11-1.12x on a huge page), so
        the workspace asks for transparent huge pages.

    Tried on top and dropped: copying each piece of A row by row before the
    sweep (a per-piece copy and a whole-block copy both cost more than the
    tile stores of the fused form), and prefetching the next piece of A into
    the L2, in a burst per j-tile or a few lines per K step (0.93-0.95x)."""
    var geo = _amx_geometry(k)
    var steps = ceildiv(k, 32)
    if geo[0] < k:
        # One to four j-tiles: the whole packed B (k x 64 bytes per j-tile)
        # fits the L2 even past K 3072, so from 1024 rows the sweep takes
        # the whole K in one block and keeps the accumulators in the tiles,
        # in place of 2048-deep K blocks and their scratch round trips (bf16
        # only, `one_kb_thin`: f16 is not measured; EMR,
        # 4 cores, bf16: 2048x64x3200 1.42x, 2048x64x4096 1.38x, 4096x60x4096
        # 1.35x, 1024x33x4096 1.32x, 2048x48x8192 1.27x, 3106x64x8172
        # 1.23x, 1024x32x4096 1.21x), and up to 4 j-tiles while they fit
        # (2048x80x4096 1.30x, 2048x100x3500 1.27x, 3106x65x4096 1.24x,
        # 1024x80x4600 1.22x, 4096x96x4096 1.15x, 1024x128x3200 1.14x). At
        # 128-512 rows it read level; past 5/8 of the L2 (3106x65x8172) too.
        var l2t = l2_cache_size()
        var l2t_eff = l2t if l2t > 0 else 2 * 1024 * 1024
        var jt = ceildiv(n, 32)
        if one_kb_thin and m >= 1024 and n > 0 and jt <= 4 and jt * k * 64 <= (5 * l2t_eff) // 8:
            return (k, jt, 64, 0, 0)
        return (geo[0], geo[1], geo[2], 0, 0)
    # Under 192 rows past K 768 the hinted B load lost on 4 cores
    # (128x2048x1024 0.89x, 64x640x3072 0.97x; 128x4096x512 1.03x), and past
    # K 1536 under 2048 rows too (1024x2048x2048 0.95x, 768x2048x2048 0.96x,
    # 384x4096x2048 0.96x).
    # A ragged K (not whole 32-deep steps) past 1536 takes both from 192
    # rows when N > 512: its plain sweep pads the last K step of every A
    # block, and the pieces hide that (4 cores, f16 and bf16: 768x2048x2047
    # 1.3-1.39x, 1024x2048x2049 1.26-1.36x, 384x4096x2047 1.22-1.28x,
    # 2000x1000x1559 1.15-1.18x, 192x600x3000 1.06x, 240x1717x1559
    # 1.03-1.13x). bf16 lost at 16 j-tiles or fewer (256x512x2000 0.91x,
    # 300x300x3000 0.89-0.90x, 600x512x1700 0.97x) and on whole 32-column
    # tiles under 384 rows (256x544x2000 0.92x, 256x1024x1800 0.91x,
    # 256x1056x2000 0.96x).
    var ragged = (
        k % 32 != 0
        and n > 512
        and (n % 32 != 0 or (n >= 1024 and m >= 384))
    )
    # bf16 (`shallow_nt`) takes the hinted B load from 6 K steps on a C of
    # at least 2^19 elements, without the deferred block end (see the
    # dispatch in `_amx_sweep`). 4 cores, separate processes, warm:
    # 1500x1001x227 1.07-1.11x, 2048x2048x256 1.08x, 1024x1024x256
    # 1.03-1.08x, 512x1024x256 1.04-1.06x, 1024x1024x192 1.02-1.04x; cold
    # level. With the deferred block end too it won more warm (512x1024x256
    # 1.14x) but lost cold (1500x1001x227 0.90x, 1024x1024x192 0.94x: that
    # block end drops the C write prefetch). Smaller C read level (384^3 to
    # 653x238 at K 192-256), and 5 steps lost (653x238x84 0.86x, in one
    # process), as did narrow N (4096x48x256 0.86x).
    var nt_min = _AMX_NT_MIN_STEPS
    if shallow_nt and n >= 224 and m * n >= (1 << 19):
        nt_min = 6
    var nt = 1 if (
        steps >= nt_min
        and (m >= 192 or k <= 768)
        and (k <= 1536 or m >= 2048 or ragged)
    ) else 0
    # The pieces need 192 rows, and past K 1536 2048 rows: under that, on 4
    # cores, 96x11008x2048 0.96x, 384x4096x2048 0.89x, 768x2048x2048 0.95x,
    # 1024x2048x2048 0.98x, 128x2048x1024 0.93x, 64x640x3072 0.90-0.97x.
    if steps >= _AMX_PIECE_MIN_STEPS and m >= 192 and (k <= 1536 or m >= 2048 or ragged):
        var l2 = l2_cache_size()
        var l2_eff = l2 if l2 > 0 else 2 * 1024 * 1024
        var group = geo[1]
        # The larger group only pays when A does not fit the L2 next to the
        # group; the pack writes one store stream per panel, and a small M
        # is bound by the pack (77x2000x900 0.92x at 18 j-tiles, 1.08x at 13).
        if m * k * 2 > l2_eff // 2:
            group = max(group, (l2_eff // 2) // (k * 64))
        return (geo[0], group, geo[2], _AMX_PIECE_STEPS, nt)
    return (geo[0], geo[1], geo[2], 0, nt)


comptime _AMX_KFUSE_MAX_STEPS = 20
comptime _AMX_KFUSE_KC = 512
comptime _AMX_KFUSE_GROUP = 16
comptime _AMX_KFUSE_MIN_M = 160
comptime _AMX_KFUSE_MIN_N = 1280
comptime _AMX_KFUSE_MAX_M = 768
comptime _AMX_KFUSE_MIN_K = 3584
comptime _AMX_KC_THIN = 256
comptime _AMX_GROUP_THIN = 32


def _amx_thin_m(m: Int, n: Int, k: Int) -> Bool:
    """Whether a bf16 or f16 shape takes the thin-M geometry: 256-deep K blocks over
    a group of up to 32 j-tiles (512 KB of packed B), the whole M in one M
    block.

    With a few A rows the kernel is bound by streaming B, and the default
    geometry streams it in narrow strips: a 2048-deep K block leaves room
    for 6 j-tiles in the L2 budget, so the pack reads 384 bytes from each of
    2048 B rows per visit. The thin geometry reads 2 KB from each of 256 rows
    instead. That costs a round trip of the f32 accumulators through the
    scratch every 8 K steps, which a few A rows can afford and a tall M
    cannot (see `_amx_geometry`). Measured on a 4-core Emerald Rapids
    (median of 4 alternated runs, against the default geometry):

      * M <= 32, K >= 1024: 1.1-1.33x on N = 2048-6144 (16x4096x4096 388
        -> 503 GFLOPS, torch 519), 1.23x at K = 11008, 1.08x at N = 11008.
        Level at N = 1024 and 0.88-0.91x at N = 512, where a worker has only
        4 j-tiles and the default group already holds them all: so N >= 2048.
      * M = 33-128 gains only when a B row is a whole number of 4 KB pages
        (N = 4096: 1.13-1.28x at M = 64, 1.17-1.23x at M = 96-128), where
        the default pack's rows alias in the cache sets. Elsewhere it lost:
        0.97x on 64x4000x2048, 0.88x on 128x11008x4096.

    f16 on AMX-FP16 takes the same rule (4-core Granite Rapids: 16x4096x4096
    1.48x, 8x4096x4096 1.42x, 64x4096x4096 1.39x, 16x2048x2048 1.29x,
    96x8192x2048 1.20x; 10x2847x2721 and 12x5000x3000 level).
    """
    if k < 1024 or n < 2048 or m > 128:
        return False
    return m <= 32 or (n * 2) % 4096 == 0


@no_inline
def _amx_split_m_short[dtype: DType](m: Int, n: Int, k: Int, workers: Int) -> Bool:
    """Whether a bf16 product (or f32 under Precision.FAST) of 5 to 15 row
    blocks splits M at a short K where `_amx_split_m` keeps to the N split. The
    reason is the one given there for three blocks per worker: with C past about
    180 KB (256 KB from K = 25), four cores that store into the same pages of C
    run at half speed. `dtype` is the storage of the operands.

    Emerald Rapids, 4 cores, separate processes, against the N split: 26 random
    shapes 1.0-1.8x in loops (geometric mean 1.3x), 1.0-2.5x right after an f32
    300^3 call (1.4x), 1.0-2.3x over a prepacked B (1.46x). Out: K = 64
    (256x512x64 0.89x), a wide N over few rows (160x2048x24 0.95x, 160x1408x32
    0.84x), N past 2048 (not measured; every worker packs all of B), and f32 on
    a wide N or past K 32 (134x1376x16 0.76x, 220x960x48 0.77x)."""
    if dtype != DType.bfloat16 and dtype != DType.float32:
        return False
    if workers != 4 or n % 32 != 0 or n > 2048 or m <= 128 or m > 480 or k > 48:
        return False
    if m * n * 2 < ((180 << 10) if k <= 24 else (256 << 10)):
        return False
    if dtype == DType.float32:
        return k <= 32 and n <= 1100
    return n <= (1500 if k <= 24 or m >= 224 else 1100) or m >= 352


@always_inline
def _amx_split_m[dtype: DType](m: Int, n: Int, k: Int, workers: Int) -> Bool:
    """Whether the workers split M instead of N. Splitting N puts the
    boundary between two workers' columns inside a C row, and when a C row is
    not a whole number of cache lines (N * 2 bytes not a multiple of 64) the
    line that straddles that boundary is written by both workers in every
    row: the line ping-pongs between their caches. On a 4-core Emerald
    Rapids that doubled 320x300x320 (18 -> 33-38 us) and made sq300 1.5x
    slower than sq320. Splitting M gives each worker whole rows (a 32-row
    block spans N * 64 bytes, so block boundaries are line-aligned relative to
    C's base, exactly so when C itself is 64-byte aligned), at the price of
    every worker packing all of B. So split M only when C rows are
    misaligned, each worker gets at least one A block, and B is small (packed
    per worker in at most a quarter of the L2): 320x300x320 33 -> 25 us,
    sq300 45 -> 32 us. With aligned rows the N split stays ahead (sq320 19
    vs 24 us).

    bf16 also splits M when N is narrow. Split by N, each worker gets a few
    16-column panels, so every A tile it loads feeds only those few tile
    multiplies and the kernel waits on A loads; split by M, each worker runs
    every panel on its rows and reuses each A tile across all of them.
    Counting 16-column panels per worker, measured in separate alternating
    processes on a 4-core Emerald Rapids against the N split: under 4 per
    worker (N < 256 on 4 cores)
    it wins at any K (4096x64x512 3.5x, 2048x32x1024 3.9x, 2048x128x512
    2.0x, 2048x64x11008 1.9x, 1024x128x8192 1.04x); under 8 per
    worker (N < 512) it wins while the packed B fits half the L2
    (4096x256x256 1.6x, 2048x384x512 1.6x, 4096x480x512 1.2x), and loses
    past it (1024x448x2048, 1.8 MB of B: 0.89x) and on squares, where the
    rows per worker are few (sq384 0.84x), so that tier needs M >= 2N.
    Both tiers need at least four 32-row blocks per worker: with fewer the
    blocks split unevenly (sq192, six blocks on four workers, 0.90x). And
    when the N split already gives every worker a 32-column j-tile, they
    need M >= 768 or K >= 2048: each worker packs all of B on the M split,
    and with 128 rows each and a short K that cost more than the A reuse
    returned (512x128x256 0.83x in review; M = 768 and 1024 at N = 128 won
    1.16x and 1.17-1.28x).
    f16 takes the same rule: on a 4-core Granite Rapids with AMX-FP16 it
    ran 1.18x on 300^3, 1.36x on 1171x634x671, 1.57x on 3106x65x8172, and
    1.5-2.3x on shallow K (1024x1024x32, 4096x512x32, 2048x2048x64)."""
    if ceildiv(m, 32) < workers:
        # Fewer 32-row blocks than workers: the M split leaves some idle, but
        # when N has even fewer 32-column j-tiles the N split leaves more so.
        comptime if dtype == DType.bfloat16 or dtype == DType.float16:
            return ceildiv(m, 32) > ceildiv(n, 32)
        return False
    var l2 = l2_cache_size()
    var l2_eff = l2 if l2 > 0 else 2 * 1024 * 1024
    comptime if dtype == DType.bfloat16 or dtype == DType.float16:
        var panels = ceildiv(n, 16)
        # bf16 with at least three 32-row blocks per worker (four from N =
        # 512), N from 256 and a short K: under the N split each worker
        # writes only N / 4 columns of every C row, so every 4 KB page of C
        # is written by all four cores, and on a 4-core Emerald Rapids those
        # stores often ran about half as fast as the same stores to rows of
        # the worker's own (in one process, narrowing to a private buffer
        # laid out like C: 2.0x; to one buffer shared like C: 1.2x). The M
        # split gives each worker whole rows, at the price of packing all of
        # B. In separate alternating processes against the N split: 448x256x64
        # 1.93x, 448x256x128 1.42x, 640x256x128 1.62x, 640x256x200 1.40x,
        # 448x384x64 1.37x, 640x384x128 1.41x, 640x512x96 1.27x, 640x1024x96
        # 1.27x, 640x2048x64 1.30x. The N split stays ahead from K = 160 at
        # N >= 384 and from K = 256 at N = 256 (448x384x160 0.94x,
        # 448x768x160 0.83x, 448x256x256 0.73x), at N >= 512 with fewer than
        # four blocks per worker (448x512x128 0.96x), with two blocks per
        # worker (256x256x96 0.83x), and past 384 KB of B (384x2048x256
        # 0.88x).
        if (
            dtype == DType.bfloat16
            and ceildiv(m, 32) >= 3 * workers
            and (n < 512 or ceildiv(m, 32) >= 4 * workers)
            and n >= 256
            and (k <= 128 or (n <= 256 and k <= 200))
            and k * n * 2 <= 384 * 1024
        ):
            return True
        # Enough 32-row blocks that their uneven share stays small.
        if ceildiv(m, 32) < 4 * workers:
            if n % 32 == 0 and _amx_few_columns_split_m(ceildiv(m, 32), n // 32, k, workers):
                return True
        # Shallow K: writing C dominates, so give each worker contiguous rows
        # of C, whole lines in its own L2 (1024x1024x32 1.9x over the N
        # split, 4096x512x32 2.4x, 2048x2048x64 1.3x). With N above M the N
        # split held up (512x8192x32 0.90x, 600x2000x48 1.07x split by M).
        elif k <= 64 and m >= n:
            return True
        # With every worker holding a 32-column j-tile under the N split,
        # the M split only pays once each worker has enough rows (or a long
        # K) to amortize packing all of B: 512x128x256 lost (0.83x).
        elif ceildiv(n, 32) >= workers and m < 768 and k < 2048:
            pass
        elif panels < 4 * workers:
            return True
        elif panels < 8 * workers and m >= 2 * n and k * n * 2 <= l2_eff // 2:
            return True
    if (n * 2) % 64 == 0:
        return False
    return k * n * 2 <= l2_eff // 4


def _amx_few_columns_split_m(mblocks: Int, num_j_tiles: Int, k: Int, workers: Int) -> Bool:
    """Whether a product with fewer 32-column j-tiles than workers, and from one
    to four row blocks per worker, splits the rows. The column split leaves
    workers without any columns: at N = 32 one core did all the work, at N = 64
    two of four. N is a multiple of 32 here, since other N have rows of C that
    share cache lines and split the rows already (see `_amx_split_m`).

    Emerald Rapids, 4 cores, against the column split, in turns of 0.13 to 0.2
    s: 32 columns 0.9-4.1x (130x32x900 1.85x, 280x32x1300 1.95x, 430x32x2600
    3.8x), 64 columns 0.95-2.0x (180x64x650 1.43x, 350x64x650 1.68x), 96 columns
    from 9 row blocks 1.0-1.35x. Out: 96 columns over fewer blocks (180x96x1000
    0.80x), and two j-tiles where the two by two split (`_amx_split_2d_test`)
    takes over (180x64x4200 0.68x, 350x64x2200 0.85x). Three j-tiles
    are measured on 4 workers only. Parts with AMX-FP16 are unmeasured, so there
    only N = 32 splits the rows, in place of a single worker."""
    if num_j_tiles == 1:
        return True
    comptime if _HAS_AMX_FP16_TARGET:
        return False
    if num_j_tiles == 2:
        return workers >= 3 and not _amx_split_2d_test(False, workers, mblocks, 2, k)
    return num_j_tiles == 3 and workers == 4 and mblocks >= 9


def _amx_workers[dtype: DType](m: Int, n: Int, k: Int) -> Int:
    """How many threads to run a shape on: all cores, or the calling thread
    alone for a small product.

    History: with the old `parallelize` launch, waking the workers cost
    10-20 us, so serial won below 2^23 (a 128-cube ran 525 vs 262 GFLOPS).
    With the first `fork_join`, two workers beat four from 2^23 to 2^25
    (64x512x512: 28 vs 33 us).

    Since the spin pool and sticky items (PRs 120-121), bf16 measured in
    separate alternating processes on a 4-core Emerald Rapids: four workers
    beat two and serial from just above 2^22 up (sq300 1.35x and sq256 1.43x
    over two, 64x512x512 1.84x, 96x384x384 1.59x; sq160 1.37x over serial),
    while serial still wins below (sq128 1.0 vs 0.70x, 144-cube 1.0 vs
    0.92x). At exactly 2^22 one run had 128x128x256 at 1.71x and another
    at 0.83x of serial, so the bf16 cut includes 2^22 (serial, as before).
    Those numbers are from loops of one shape; right after another AMX call
    with the pool warm, both bf16 and f16 thread from 2^21 (see the body).

    f16 keeps the older rule (serial below 2^23, two workers from 64 rows
    up to 2^25) except that from 2^23 it takes all cores while the pool is
    warm. On a 4-core Granite Rapids with AMX-FP16, four workers won warm
    and right after an f32 300^3 (64x512x512 1.34-1.40x, 300^3 1.23-1.35x,
    256^3 1.11x, 160x320x330 1.13x; from 2^23 to 2^24 warm 1.16-1.51x,
    96x384x384 1.48x, 653x238x84 1.26x, after the f32 call 1.10-1.37x), but
    lost cold (one call per 20 ms: 256^3 0.87x, 200x400x300 0.86x, 300^3
    0.83-0.91x), and from 2^22 to 2^23 lost even warm or mixed
    (0.68-0.89x).
    """
    comptime if dtype == DType.bfloat16:
        if m * n * k <= (1 << 21):
            return 1
        # From 2^21 to 2^22 all cores only right after an AMX call with the
        # pool warm. The first tile product on a core that has run no AMX
        # for ~100 us stalls 1.3-3.5 us, and a threaded call waits for the
        # slowest of the four; the workers' shares are also still in their
        # L1s then (Granite Rapids, 4 cores: warm 300x87x150 1.54x,
        # 64x256x200 2.1x, 128x128x200 1.8x; right after an f32 300^3 level
        # to 1.2x, cold level).
        # From 32 rows: the 8-31 row band asks pool_is_warm() below 2^22
        # itself, and a second ask in the same call would find it warm.
        if m * n * k <= (1 << 22) and not (
            m >= 32 and amx_recent(60_000) and pool_is_warm()
        ):
            return 1
        return num_physical_cores()
    if m * n * k < (1 << 23):
        # Above 2^21 at 32+ rows, all cores right after an AMX call (within
        # 20 us) with the pool warm, as for bf16 (Granite Rapids, 4 cores,
        # warm: 64x256x200 2.1-2.2x, 200x200x150 1.5-1.8x, 96x384x200 1.4x,
        # 300x87x150 1.15-1.4x, 377x87x72 1.3x; after an f32 300^3 and cold
        # level). The 60 us window bf16 takes read 0.88-0.91x on two shapes
        # after the f32 call (noise not ruled out).
        if (
            m * n * k > (1 << 21)
            and m >= 32
            and amx_recent(20_000)
            and pool_is_warm()
        ):
            return num_physical_cores()
        return 1
    if m * n * k < (1 << 25) and m >= 64:
        comptime if dtype == DType.float16:
            # The only pool_is_warm() ask on this path (dispatch asks only
            # below 2^22), so asking here does not warm it for another gate.
            if m * n * k >= (1 << 23) and pool_is_warm():
                return num_physical_cores()
        return min(2, num_physical_cores())
    return num_physical_cores()


@always_inline
def _hilo_part[MODE: Int, W: Int](v: SIMD[DType.float16, W]) -> SIMD[DType.bfloat16, W]:
    """One term of the exact bf16 split of f16 values (see
    `amx_f16_hilo_gemm`): MODE 0 the high part (x truncated to 8 significant
    bits, exact in bf16), 1 the low part x - hi (at most 3 significant bits,
    exact in bf16; 0 for inf/NaN), 2 the high part with inf/NaN as 0. Both
    parts are exact in bf16, so each is the top half of its f32 bits."""
    var x = v.cast[DType.float32]()
    var bits = bitcast[DType.uint32, W](x)
    comptime if MODE == 0:
        return bitcast[DType.bfloat16, W]((bits >> 16).cast[DType.uint16]())
    var fin = (bits & SIMD[DType.uint32, W](0x7F800000)).ne(SIMD[DType.uint32, W](0x7F800000))
    comptime if MODE == 1:
        var h = bitcast[DType.float32, W](bits & SIMD[DType.uint32, W](0xFFFF0000))
        var lb = bitcast[DType.uint32, W](x - h)
        return bitcast[DType.bfloat16, W](fin.select(lb >> 16, SIMD[DType.uint32, W](0)).cast[DType.uint16]())
    return bitcast[DType.bfloat16, W](fin.select(bits >> 16, SIMD[DType.uint32, W](0)).cast[DType.uint16]())


@always_inline
def _cvt_t[dtype: DType, tdt: DType, MODE: Int, W: Int](v: SIMD[dtype, W]) -> SIMD[tdt, W]:
    comptime if MODE < 0:
        return v.cast[tdt]()
    return rebind[SIMD[tdt, W]](_hilo_part[MODE, W](rebind[SIMD[DType.float16, W]](v)))


@always_inline
def _pack_vnni_pair[
    dtype: DType, tdt: DType, b_org: ImmOrigin, bp_org: MutOrigin, ROWS: Int, MODE: Int = -1
](
    r0: Pointer[Scalar[dtype], b_org],
    r1: Pointer[Scalar[dtype], b_org],
    row: Pointer[Scalar[tdt], bp_org],
    tile_elems: Int,
    cols: Int,
):
    """Write one packed row pair of a group: the 16-column panels of B rows
    `r0` and `r1` pair-interleaved into packed row `row` of each panel.
    ROWS says how many of the two source rows exist: 2 is the normal case, 1
    pairs `r0` with zeros (the last row of an odd K), 0 writes a zero row
    (the padding that rounds K up to a whole 32-deep step). B is read in
    its storage dtype and rounded to the tile dtype `tdt` as it packs (f32
    to bf16 under Precision.FAST, a no-op cast otherwise)."""
    var half = tile_elems // 2
    var full_panels = cols // 16
    var tail = cols - 16 * full_panels
    for p in range(full_panels):
        var v0 = SIMD[dtype, 16](0)
        var v1 = SIMD[dtype, 16](0)
        comptime if ROWS >= 1:
            v0 = (r0 + 16 * p).unsafe_load[width=16]()
        comptime if ROWS == 2:
            v1 = (r1 + 16 * p).unsafe_load[width=16]()
        var dst = row + (p // 2) * tile_elems + (p % 2) * half
        dst.unsafe_store(offset=0, val=_cvt_t[dtype, tdt, MODE, 16](v0).interleave(_cvt_t[dtype, tdt, MODE, 16](v1)))
    if tail > 0:
        # The partial panel through masked loads: the scalar copy it used to
        # take ran once per row pair, and with N = 31 at K = 3000 packing B
        # cost more than the tile FMAs (80x31x3000 ran at 40% of N = 32).
        var p = full_panels
        var dst = row + (p // 2) * tile_elems + (p % 2) * half
        var lane = SIMD[DType.int32, 16]()
        comptime for e in range(16):
            lane[e] = Int32(e)
        var mask = lane.lt(SIMD[DType.int32, 16](Int32(tail)))
        var v0 = SIMD[dtype, 16](0)
        var v1 = SIMD[dtype, 16](0)
        comptime if ROWS >= 1:
            v0 = masked_load[16](r0 + 16 * p, mask, SIMD[dtype, 16](0))
        comptime if ROWS == 2:
            v1 = masked_load[16](r1 + 16 * p, mask, SIMD[dtype, 16](0))
        dst.unsafe_store(offset=0, val=_cvt_t[dtype, tdt, MODE, 16](v0).interleave(_cvt_t[dtype, tdt, MODE, 16](v1)))


@no_inline
def _pack_vnni_onepass[
    dtype: DType, tdt: DType, b_org: ImmOrigin, bp_org: MutOrigin
](
    b: Tile[dtype, b_org],
    bp: Pointer[Scalar[tdt], bp_org],
    j_base: Int,
    k0: Int,
    real: Int,
    cols: Int,
    tile_elems: Int,
    warm: Bool,
    light_pf: Bool,
):
    """Pack the `real // 2` row pairs of one group in a single pass: whole
    j-tiles by 64-byte loads and a ragged last j-tile through the 16-column
    helper, with the 16-rows-ahead prefetch unless the B is warm (at most
    1 MB). Used for bf16 when N is ragged or B is past the warm sizes."""
    var half = tile_elems // 2
    var full = cols // 32
    # B rows a whole number of 1 KB apart (N a multiple of 512) prefetch only
    # the first line of each row span: those rows map to few L1/L2 sets,
    # and prefetching the whole span there cost more than it saved.
    # Emerald Rapids, 4 cores, separate processes: 64x2048x2048 1.12x,
    # 256x4096x1024 1.09x, 512x4096x1024 1.08x, 96x4096x4096 1.07x,
    # 256x1024x4096 and 2048^3 1.04x, 512x2048x2048 and 1024^3 1.03x;
    # cold calls level (0.98-1.01x). The caller
    # sets `light_pf` for those and for a warm pool from 32 rows: cold
    # few-row calls (32x2048x2048, 64x2048x2048) lost 3-5% with it, and
    # warm 16x1024x1024 0.92-0.94x (in review).
    var pcols = cols
    if light_pf and (b.stride * size_of[Scalar[dtype]]()) % 1024 == 0:
        pcols = min(cols, 32)
    for k2 in range(real // 2):
        var r0 = b.addr(k0 + 2 * k2, j_base)
        var r1 = b.addr(k0 + 2 * k2 + 1, j_base)
        if not warm:
            for o in range(0, pcols, 32):
                prefetch[PrefetchOptions().for_read().high_locality().to_data_cache()](
                    b.addr(k0 + 2 * k2 + 16, j_base + o)
                )
                prefetch[PrefetchOptions().for_read().high_locality().to_data_cache()](
                    b.addr(k0 + 2 * k2 + 17, j_base + o)
                )
        for t in range(full):
            var v0 = (r0 + 32 * t).unsafe_load[width=32]()
            var v1 = (r1 + 32 * t).unsafe_load[width=32]()
            var iv = v0.cast[tdt]().interleave(v1.cast[tdt]())
            var dst = bp + t * tile_elems + k2 * 32
            dst.unsafe_store(offset=0, val=iv.slice[32, offset=0]())
            (dst + half).unsafe_store(offset=0, val=iv.slice[32, offset=32]())
        if cols > 32 * full:
            _pack_vnni_pair[ROWS=2](
                r0 + 32 * full, r1 + 32 * full,
                bp + full * tile_elems + k2 * 32, tile_elems, cols - 32 * full,
            )


@always_inline
def _pack_vnni_group_hilo[
    dtype: DType, tdt: DType, b_org: ImmOrigin, bp_org: MutOrigin
](
    b: Tile[dtype, b_org],
    bp: Pointer[Scalar[tdt], bp_org],
    j_base: Int,
    n: Int,
    k0: Int,
    kc: Int,
    tile_elems: Int,
    tiles: Int,
):
    """`_pack_vnni_group` over the virtual B of `amx_f16_hilo_gemm`: three
    copies of B stacked along K, each padded to whole 32-deep steps (kp0
    rows), holding hi(B), hi(B) with inf/NaN as 0, and lo(B)."""
    var cols = min(32 * tiles, n - j_base)
    var kb = b.rows
    var kp0 = 32 * ceildiv(kb, 32)
    var pf = (b.stride * size_of[Scalar[dtype]]()) % 1024 != 0
    comptime LINE = 64 // size_of[Scalar[dtype]]()
    if k0 == 0 and kc == 3 * kp0:
        # One K block holds all three copies: read each B row pair once and
        # write its three packed rows.
        var half = tile_elems // 2
        var full = cols // 32
        var o1 = (kp0 // 2) * 32
        for k2 in range(kp0 // 2):
            var q = 2 * k2
            var row = bp + k2 * 32
            if q >= kb:
                _pack_vnni_pair[ROWS=0](b.addr(0, j_base), b.addr(0, j_base), row, tile_elems, cols)
                _pack_vnni_pair[ROWS=0](b.addr(0, j_base), b.addr(0, j_base), row + o1, tile_elems, cols)
                _pack_vnni_pair[ROWS=0](b.addr(0, j_base), b.addr(0, j_base), row + 2 * o1, tile_elems, cols)
                continue
            var r0 = b.addr(q, j_base)
            var r1 = b.addr(min(q + 1, kb - 1), j_base)
            if pf and q + 17 < kb:
                for o in range(0, cols, LINE):
                    prefetch[PrefetchOptions().for_read().high_locality().to_data_cache()](
                        b.addr(q + 16, j_base + o)
                    )
                    prefetch[PrefetchOptions().for_read().high_locality().to_data_cache()](
                        b.addr(q + 17, j_base + o)
                    )
            if q + 1 < kb:
                for t in range(full):
                    var v0 = rebind[SIMD[DType.float16, 32]]((r0 + 32 * t).unsafe_load[width=32]())
                    var v1 = rebind[SIMD[DType.float16, 32]]((r1 + 32 * t).unsafe_load[width=32]())
                    var dst = row + t * tile_elems
                    var i0 = _hilo_part[0, 32](v0).interleave(_hilo_part[0, 32](v1))
                    var i1 = _hilo_part[2, 32](v0).interleave(_hilo_part[2, 32](v1))
                    var i2 = _hilo_part[1, 32](v0).interleave(_hilo_part[1, 32](v1))
                    dst.unsafe_store(offset=0, val=rebind[SIMD[tdt, 32]](i0.slice[32, offset=0]()))
                    (dst + half).unsafe_store(offset=0, val=rebind[SIMD[tdt, 32]](i0.slice[32, offset=32]()))
                    (dst + o1).unsafe_store(offset=0, val=rebind[SIMD[tdt, 32]](i1.slice[32, offset=0]()))
                    (dst + o1 + half).unsafe_store(offset=0, val=rebind[SIMD[tdt, 32]](i1.slice[32, offset=32]()))
                    (dst + 2 * o1).unsafe_store(offset=0, val=rebind[SIMD[tdt, 32]](i2.slice[32, offset=0]()))
                    (dst + 2 * o1 + half).unsafe_store(offset=0, val=rebind[SIMD[tdt, 32]](i2.slice[32, offset=32]()))
                if cols > 32 * full:
                    var rt = row + full * tile_elems
                    _pack_vnni_pair[ROWS=2, MODE=0](r0 + 32 * full, r1 + 32 * full, rt, tile_elems, cols - 32 * full)
                    _pack_vnni_pair[ROWS=2, MODE=2](r0 + 32 * full, r1 + 32 * full, rt + o1, tile_elems, cols - 32 * full)
                    _pack_vnni_pair[ROWS=2, MODE=1](r0 + 32 * full, r1 + 32 * full, rt + 2 * o1, tile_elems, cols - 32 * full)
            else:
                _pack_vnni_pair[ROWS=1, MODE=0](r0, r0, row, tile_elems, cols)
                _pack_vnni_pair[ROWS=1, MODE=2](r0, r0, row + o1, tile_elems, cols)
                _pack_vnni_pair[ROWS=1, MODE=1](r0, r0, row + 2 * o1, tile_elems, cols)
        return
    for k2 in range(kc // 2):
        var kv = k0 + 2 * k2
        var seg = kv // kp0
        var q = kv - seg * kp0
        var row = bp + k2 * 32
        var r0 = b.addr(min(q, kb - 1), j_base)
        var r1 = b.addr(min(q + 1, kb - 1), j_base)
        if seg >= 3 or q >= kb:
            _pack_vnni_pair[ROWS=0](r0, r0, row, tile_elems, cols)
            continue
        if pf and q + 17 < kb:
            for o in range(0, cols, LINE):
                prefetch[PrefetchOptions().for_read().high_locality().to_data_cache()](
                    b.addr(q + 16, j_base + o)
                )
                prefetch[PrefetchOptions().for_read().high_locality().to_data_cache()](
                    b.addr(q + 17, j_base + o)
                )
        if q + 1 < kb:
            if seg == 0:
                _pack_vnni_pair[ROWS=2, MODE=0](r0, r1, row, tile_elems, cols)
            elif seg == 1:
                _pack_vnni_pair[ROWS=2, MODE=2](r0, r1, row, tile_elems, cols)
            else:
                _pack_vnni_pair[ROWS=2, MODE=1](r0, r1, row, tile_elems, cols)
        else:
            if seg == 0:
                _pack_vnni_pair[ROWS=1, MODE=0](r0, r0, row, tile_elems, cols)
            elif seg == 1:
                _pack_vnni_pair[ROWS=1, MODE=2](r0, r0, row, tile_elems, cols)
            else:
                _pack_vnni_pair[ROWS=1, MODE=1](r0, r0, row, tile_elems, cols)


@always_inline
def _pack_vnni_group[
    dtype: DType, tdt: DType, b_org: ImmOrigin, bp_org: MutOrigin
](
    b: Tile[dtype, b_org],
    bp: Pointer[Scalar[tdt], bp_org],
    j_base: Int,
    n: Int,
    k0: Int,
    kc: Int,
    tile_elems: Int,
    tiles: Int,
    few_rows: Bool = False,
    light_pf: Bool = False,
):
    """Pair-interleave the K block k0 .. k0+kc of `tiles` consecutive
    32-column j-tiles of B (columns j_base .. j_base + 32*tiles, clipped to
    n) into the VNNI layout, row-outer: for each row pair (2k2, 2k2+1) walk
    the group's 16-column panels left to right. Packed panel p of the group
    lives at bp + (p//2)*tile_elems + (p%2)*tile_elems/2, and its row k2 (64
    bytes) holds the (b[2k2][j], b[2k2+1][j]) pairs; `interleave` on two
    16-lane rows emits exactly that permutation.

    `kc` is a whole number of 32-deep K steps and may run past the last B
    row (K rounded up to 32): the rows that do not exist pack as zeros, and
    so do the dead columns of a partial trailing panel, so the tile FMA runs
    unmasked and the padding contributes nothing.

    Row-outer matters: each B row is n*2 bytes from the next, more than a
    4 KB page on the wide-N shapes, so a per-panel pack pays a TLB miss and
    an L3 line fetch per row per panel. Visiting each row pair once per group
    reads its contiguous tiles*64-byte span in one pass and amortizes both
    over the group; that alone was +48% on prefill (M=96), where the pack is
    a large share of the runtime."""
    comptime if dtype == DType.float16 and tdt == DType.bfloat16:
        _pack_vnni_group_hilo(b, bp, j_base, n, k0, kc, tile_elems, tiles)
        return
    var cols = min(32 * tiles, n - j_base)
    var real = min(kc, b.rows - k0)  # B rows that exist in this K block
    var k2_done = 0
    # A B of at most 1 MB (warm in L1/L2) on whole 32-column j-tiles packs
    # one 64-byte load per row and j-tile, without the prefetches below.
    # With few rows of A each packed panel serves only a few row blocks,
    # and the pack was 40-50% of the call (64x64x512, 128x128x256).
    # Emerald Rapids, warm: 64x64x512 1.17-1.24x, 32x256x512 1.18-1.57x,
    # 128x128x256 1.07-1.12x, 96x96x96 1.07-1.09x, 192x192x256 1.10x.
    # A ragged N in two passes over the rows, the full j-tiles here and the
    # last one in the 16-column loop, lost (653x238x84 0.90-0.95x); bf16
    # packs it in one pass (see below).
    # Up to 4 MB of B (under 4096 rows) on an N of whole j-tiles, with at
    # most 256 rows of A, in bf16 and on a warm pool (`few_rows`, set by
    # the caller), the prefetches cost more than they save as well: 48x1024x1024 1.11x, 40x1024x2048 1.08x, 256x2048x1024
    # 1.08x (after an f32 call 1.13-1.16x). With more rows a cold call (B
    # from memory) needed them (300x1024x1024 0.95x), and with a ragged N
    # they paid off too (33x722x1907, 128x722x1907 0.95-0.98x).
    # bf16 takes this loop for every B: whole j-tiles by 64-byte loads and a
    # ragged last j-tile through the 16-column helper, in the same pass over
    # the row pair, with the 16-rows-ahead prefetch (see below) unless the B
    # is a warm one as above (a ragged N up to 1 MB counts as warm too). The
    # 16-column loop pays two half-width loads and the panel address
    # arithmetic per packed line. Emerald Rapids, old and new pack in one
    # process: 4 cores 96x11008x2048 1.06x, sq300 1.04x, 653x238x84 1.04x,
    # 128x722x1907 1.03x, 427x148x965 and 202x750x2167 1.02x; 1 core
    # 96x11008x2048 1.03x, the rest level. f16 is not measured and keeps
    # its two loops.
    comptime if dtype == tdt:
        var b_bytes = b.rows * b.stride * size_of[Scalar[dtype]]()
        if cols == 32 * tiles and (
            b_bytes <= (1 << 20)
            or (few_rows and b_bytes <= (4 << 20) and b.rows < 4096 and n % 32 == 0)
        ):
            var half = tile_elems // 2
            for k2 in range(real // 2):
                var r0 = b.addr(k0 + 2 * k2, j_base)
                var r1 = b.addr(k0 + 2 * k2 + 1, j_base)
                for t in range(tiles):
                    var v0 = (r0 + 32 * t).unsafe_load[width=32]()
                    var v1 = (r1 + 32 * t).unsafe_load[width=32]()
                    var iv = v0.cast[tdt]().interleave(v1.cast[tdt]())
                    var dst = bp + t * tile_elems + k2 * 32
                    dst.unsafe_store(offset=0, val=iv.slice[32, offset=0]())
                    (dst + half).unsafe_store(offset=0, val=iv.slice[32, offset=32]())
            k2_done = real // 2
        else:
            comptime if dtype == DType.bfloat16:
                # The one-pass loop lives out of line so the small warm
                # packs above keep their code (cold 128^3 read 0.89-0.92x
                # with both loops in one body).
                _pack_vnni_onepass(
                    b, bp, j_base, k0, real, cols, tile_elems, b_bytes <= (1 << 20),
                    light_pf,
                )
                k2_done = real // 2
    # f16 on B rows a whole number of 1 KB apart packs without the
    # prefetches: those rows map to few L1/L2 sets, and the 16-rows-ahead
    # lines evicted the rows being packed (Granite Rapids, 4 cores:
    # 96x4096x2048 1.08x, 64x2048x2048 1.07x, 512x4096x4096 1.05x,
    # 512x2048x11008 1.04x, 256x512x512 1.03x; other strides untouched).
    # bf16 keeps them: on Emerald Rapids' slow AMX state the skip lost
    # (512x2048x11008 0.88-0.94x).
    var pf = True
    comptime if dtype == DType.float16:
        pf = (b.stride * size_of[Scalar[dtype]]()) % 1024 != 0
    for k2 in range(k2_done, real // 2):
        var r0 = b.addr(k0 + 2 * k2, j_base)
        var r1 = b.addr(k0 + 2 * k2 + 1, j_base)
        # Prefetch the group's whole column span of the row pair 16 rows
        # ahead (one prefetch per 64-byte line). The rows are too far apart
        # for the hardware prefetcher to follow, and fetching only the first
        # line of each row left the rest of the span to demand misses:
        # covering the span is +6-30% on prefill and +7-10% on up-m512.
        comptime LINE = 64 // size_of[Scalar[dtype]]()
        for o in range(0, cols if pf else 0, LINE):
            prefetch[PrefetchOptions().for_read().high_locality().to_data_cache()](
                b.addr(k0 + 2 * k2 + 16, j_base + o)
            )
            prefetch[PrefetchOptions().for_read().high_locality().to_data_cache()](
                b.addr(k0 + 2 * k2 + 17, j_base + o)
            )
        _pack_vnni_pair[ROWS=2](r0, r1, bp + k2 * 32, tile_elems, cols)
    var k2 = real // 2
    if real % 2 == 1:
        var r0 = b.addr(k0 + real - 1, j_base)
        _pack_vnni_pair[ROWS=1](r0, r0, bp + k2 * 32, tile_elems, cols)
        k2 += 1
    while k2 < kc // 2:
        var r0 = b.addr(0, j_base)
        _pack_vnni_pair[ROWS=0](r0, r0, bp + k2 * 32, tile_elems, cols)
        k2 += 1


@always_inline
def _bf16_pair_bcast[
    a_org: ImmOrigin
](a: Tile[DType.bfloat16, a_org], i: Int, kk: Int, two: Bool) -> SIMD[DType.bfloat16, 32]:
    var p = a.addr(i, kk)
    var v = SIMD[DType.bfloat16, 2](p[], p[1] if two else BFloat16(0))
    var w = bitcast[DType.uint32, 1](v)
    return bitcast[DType.bfloat16, 32](SIMD[DType.uint32, 16](w))


@always_inline
def _dp_bf16(
    acc: SIMD[DType.float32, 16], x: SIMD[DType.bfloat16, 32], y: SIMD[DType.bfloat16, 32]
) -> SIMD[DType.float32, 16]:
    return llvm_intrinsic[
        "llvm.x86.avx512bf16.dpbf16ps.512", SIMD[DType.float32, 16]
    ](acc, x, y)


@always_inline
def _pack_tail_chunk[
    NP: Int, NT: Int, b_org: ImmOrigin, bp_org: MutOrigin, a_org: ImmOrigin
](
    b: Tile[DType.bfloat16, b_org],
    bp: Pointer[BFloat16, bp_org],
    j0: Int,
    p0: Int,
    k0: Int,
    real: Int,
    tile_elems: Int,
    ptail: Int,
    a: Tile[DType.bfloat16, a_org],
    i_t: Int,
    acc: Pointer[Float32, MutUntrackedOrigin],
    pf: Bool,
):
    """Pack panels p0 .. p0+NP of the group (panel p0 starts at column j0
    of B) over the K block, and run NT tail rows of A against them with the
    accumulators in registers. ptail > 0: the last panel has ptail columns."""
    var half = tile_elems // 2
    var acc0 = SIMD[DType.float32, 16 * NP](0)
    var acc1 = SIMD[DType.float32, 16 * NP](0)
    var lane = SIMD[DType.int32, 16]()
    comptime for e in range(16):
        lane[e] = Int32(e)
    var mask = lane.lt(SIMD[DType.int32, 16](Int32(ptail if ptail > 0 else 16)))
    var npairs = (real + 1) // 2
    for k2 in range(npairs):
        var kk = k0 + 2 * k2
        var two = 2 * k2 + 1 < real
        var r0 = b.addr(kk, j0)
        var r1 = b.addr(kk + 1, j0) if two else r0
        if pf:
            comptime for o in range(0, NP * 16, 32):
                prefetch[PrefetchOptions().for_read().high_locality().to_data_cache()](
                    b.addr(min(kk + 16, b.rows - 1), j0 + o)
                )
                prefetch[PrefetchOptions().for_read().high_locality().to_data_cache()](
                    b.addr(min(kk + 17, b.rows - 1), j0 + o)
                )
        var a0 = _bf16_pair_bcast(a, i_t, kk, two)
        var a1 = a0
        comptime if NT == 2:
            a1 = _bf16_pair_bcast(a, i_t + 1, kk, two)
        var row = bp + k2 * 32
        comptime for q in range(NP):
            var v0: SIMD[DType.bfloat16, 16]
            var v1 = SIMD[DType.bfloat16, 16](0)
            if q < NP - 1 or ptail == 0:
                v0 = (r0 + 16 * q).unsafe_load[width=16]()
                if two:
                    v1 = (r1 + 16 * q).unsafe_load[width=16]()
            else:
                v0 = masked_load[16](r0 + 16 * q, mask, SIMD[DType.bfloat16, 16](0))
                if two:
                    v1 = masked_load[16](r1 + 16 * q, mask, SIMD[DType.bfloat16, 16](0))
            var iv = v0.interleave(v1)
            var p = p0 + q
            (row + (p // 2) * tile_elems + (p % 2) * half).unsafe_store(offset=0, val=iv)
            acc0 = acc0.insert[offset=16 * q](_dp_bf16(acc0.slice[16, offset=16 * q](), iv, a0))
            comptime if NT == 2:
                acc1 = acc1.insert[offset=16 * q](_dp_bf16(acc1.slice[16, offset=16 * q](), iv, a1))
    comptime for q in range(NP):
        var c0 = acc + (p0 + q) * 16
        c0.unsafe_store(offset=0, val=c0.unsafe_load[width=16]() + acc0.slice[16, offset=16 * q]())
        comptime if NT == 2:
            var c1 = acc + 1024 + (p0 + q) * 16
            c1.unsafe_store(offset=0, val=c1.unsafe_load[width=16]() + acc1.slice[16, offset=16 * q]())


def _pack_vnni_group_tail[
    b_org: ImmOrigin, bp_org: MutOrigin, a_org: ImmOrigin
](
    b: Tile[DType.bfloat16, b_org],
    bp: Pointer[BFloat16, bp_org],
    j_base: Int,
    n: Int,
    k0: Int,
    kc: Int,
    tile_elems: Int,
    tiles: Int,
    a: Tile[DType.bfloat16, a_org],
    i_t: Int,
    ntail: Int,
    acc: Pointer[Float32, MutUntrackedOrigin],
):
    """`_pack_vnni_group` for bf16 that also runs the last `ntail` (1 or 2)
    rows of A, rows i_t.., against the rows it packs (one vdpbf16ps per
    packed 32-lane pair row and A row, accumulated into the f32 rows at
    `acc`, 1024 floats apart per A row), so the tile kernel can skip the
    padded last A block. Panels go 8 at a time (4 j-tiles), so the
    accumulators stay in registers across the K block."""
    var cols = min(32 * tiles, n - j_base)
    var real = min(kc, b.rows - k0)
    var full_panels = cols // 16
    var ptail = cols - 16 * full_panels
    var npan = full_panels + (1 if ptail > 0 else 0)
    var pf = b.rows * b.stride * 2 > (1 << 20)
    var p = 0
    while p < npan:
        var left = npan - p
        var pt = ptail
        var j0 = j_base + 16 * p
        if left >= 8:
            if left > 8:
                pt = 0
            if ntail == 2:
                _pack_tail_chunk[8, 2](b, bp, j0, p, k0, real, tile_elems, pt, a, i_t, acc, pf)
            else:
                _pack_tail_chunk[8, 1](b, bp, j0, p, k0, real, tile_elems, pt, a, i_t, acc, pf)
            p += 8
        elif left >= 4:
            if left > 4:
                pt = 0
            if ntail == 2:
                _pack_tail_chunk[4, 2](b, bp, j0, p, k0, real, tile_elems, pt, a, i_t, acc, pf)
            else:
                _pack_tail_chunk[4, 1](b, bp, j0, p, k0, real, tile_elems, pt, a, i_t, acc, pf)
            p += 4
        elif left >= 2:
            if left > 2:
                pt = 0
            if ntail == 2:
                _pack_tail_chunk[2, 2](b, bp, j0, p, k0, real, tile_elems, pt, a, i_t, acc, pf)
            else:
                _pack_tail_chunk[2, 1](b, bp, j0, p, k0, real, tile_elems, pt, a, i_t, acc, pf)
            p += 2
        else:
            if ntail == 2:
                _pack_tail_chunk[1, 2](b, bp, j0, p, k0, real, tile_elems, pt, a, i_t, acc, pf)
            else:
                _pack_tail_chunk[1, 1](b, bp, j0, p, k0, real, tile_elems, pt, a, i_t, acc, pf)
            p += 1
    var k2 = (real + 1) // 2
    var half = tile_elems // 2
    while k2 < kc // 2:
        var row = bp + k2 * 32
        for q in range(npan):
            (row + (q // 2) * tile_elems + (q % 2) * half).unsafe_store(offset=0, val=SIMD[DType.bfloat16, 32](0))
        k2 += 1


@always_inline
def _amx_store_c_tile[
    dtype: DType, c_org: MutOrigin, s_org: MutOrigin
](
    c: Tile[dtype, c_org],
    scratch: Pointer[Float32, s_org],
    i0: Int,
    j0: Int,
    rows: Int,
    cols: Int,
):
    """Narrow one 16x16 f32 scratch tile into the bf16 C block at (i0, j0),
    keeping only its first `rows` rows and `cols` columns (the rest is the
    zero padding of a partial trailing A block or panel): the single
    f32-to-bf16 rounding of the result."""
    # The C row pointer and stride live in locals: read through `c` inside
    # the loop they were reloaded from memory after every store to C.
    var row = c.addr(i0, j0)
    var step = c.stride
    if cols == 16:
        for r in range(rows):
            var v = (scratch + r * 16).unsafe_load[width=16]()
            row.unsafe_store(offset=0, val=v.cast[dtype]())
            row = row.unsafe_offset(step)
    else:
        # A partial panel of 1 to 15 columns: round the whole 16-lane row
        # and write its live columns with one masked store. The two
        # overlapping short stores this replaced (the second read back from
        # a stack copy of the rounded row) or the element loop under 4
        # columns made bf16 C with N off a multiple of 8 run 1.3-1.45x
        # slower (128x71x32 211 GFLOPS against 309 at N = 72). With the
        # masked store (Emerald Rapids, 4 cores): 128x76x32 1.4x, 128x71x32
        # 1.37x, 128x69x32 1.34x, 133x71x30 1.3x, 377x87x72 1.05-1.09x,
        # 56x126x176 1.08x; after an f32 300^3 call 1.06-1.39x.
        var lane = SIMD[DType.int32, 16]()
        comptime for e in range(16):
            lane[e] = Int32(e)
        var mask = lane.lt(SIMD[DType.int32, 16](Int32(cols)))
        for r in range(rows):
            var v = (scratch + r * 16).unsafe_load[width=16]()
            masked_store[16](v.cast[dtype](), row, mask)
            row = row.unsafe_offset(step)


@always_inline
def _amx_store_c_pair[
    dtype: DType, c_org: MutOrigin, s_org: MutOrigin
](
    c: Tile[dtype, c_org],
    scratch: Pointer[Float32, s_org],
    i0: Int,
    j0: Int,
    rows: Int,
):
    """Narrow two side-by-side 16x16 f32 scratch tiles (the second 256
    floats on) into 32 columns of C: one 64-byte store per row.

    The narrowing is a visible part of a shallow-K call: the tile stores and
    this loop are about as many instructions as two to three K steps, and
    they do not overlap the tile products. So the loop is kept short: the C
    row pointer steps in a local (through `c` it was reloaded and
    re-multiplied after every store), and bf16 rounds both tiles' rows with
    one `vcvtne2ps2bf16` instead of two `vcvtneps2bf16` and an insert
    (1.0 against 1.6 ns per row on an Emerald Rapids core)."""
    var row = c.addr(i0, j0)
    var step = c.stride
    comptime if dtype == DType.bfloat16 and _HAS_AVX512_BF16:
        for r in range(rows):
            var lo = (scratch + r * 16).unsafe_load[width=16]()
            var hi = (scratch + 256 + r * 16).unsafe_load[width=16]()
            # The first operand lands in the upper 16 lanes.
            row.unsafe_store(
                offset=0,
                val=llvm_intrinsic[
                    "llvm.x86.avx512bf16.cvtne2ps2bf16.512",
                    SIMD[DType.bfloat16, 32],
                ](hi, lo).cast[dtype](),
            )
            row = row.unsafe_offset(step)
    else:
        for r in range(rows):
            var lo = (scratch + r * 16).unsafe_load[width=16]()
            var hi = (scratch + 256 + r * 16).unsafe_load[width=16]()
            row.unsafe_store(offset=0, val=lo.join(hi).cast[dtype]())
            row = row.unsafe_offset(step)


@always_inline
def _amx_narrow_rows[
    dtype: DType, c_org: MutOrigin, s_org: MutOrigin
](
    crow: Pointer[Scalar[dtype], c_org],
    c_step: Int,
    scratch: Pointer[Float32, s_org],
    r0: Int,
    r1: Int,
):
    """Narrow rows r0 .. r1 of a 32x32 C block whose four f32 tiles sit in
    `scratch` (upper pair at 0 and 256 floats, lower pair at 512 and 768)
    into the bf16 C rows at `crow` + r * `c_step`: the rows of
    `_amx_store_c_pair`, a few at a time (see the deferred block end in
    `_amx_sweep_worker`). f16 on AMX-FP16 narrows the same rows with one
    rounding f32 -> f16 cast, as `_amx_store_c_pair` does (bit-identical;
    Granite Rapids build, separate processes: warm 768x768x640 1.26x,
    640^3 1.14x, 1024x1024x512 1.09x, 384^3 1.05x; after an f32 call
    0.97-1.23x; cold level)."""
    comptime if dtype == DType.bfloat16 and _HAS_AVX512_BF16:
        for r in range(r0, r1):
            var src = scratch + (r // 16) * 512 + (r % 16) * 16
            var lo = src.unsafe_load[width=16]()
            var hi = (src + 256).unsafe_load[width=16]()
            (crow + r * c_step).unsafe_store(
                offset=0,
                val=llvm_intrinsic[
                    "llvm.x86.avx512bf16.cvtne2ps2bf16.512",
                    SIMD[DType.bfloat16, 32],
                ](hi, lo).cast[dtype](),
            )
    elif dtype == DType.float16:
        for r in range(r0, r1):
            var src = scratch + (r // 16) * 512 + (r % 16) * 16
            var lo = src.unsafe_load[width=16]()
            var hi = (src + 256).unsafe_load[width=16]()
            (crow + r * c_step).unsafe_store(
                offset=0, val=lo.join(hi).cast[dtype]()
            )


@always_inline
def _amx_pf_c[
    dtype: DType, c_org: MutOrigin
](c: Tile[dtype, c_org], i0: Int, j0: Int, rows: Int, cols: Int):
    """Prefetch for write the C lines a 32-column block is about to store:
    the first and the last byte of each row's span (one line when the span
    is line-aligned, two when it straddles)."""
    comptime ESZ = size_of[Scalar[dtype]]()
    for r in range(rows):
        prefetch[PrefetchOptions().for_write().high_locality().to_data_cache()](
            c.addr(i0 + r, j0)
        )
        prefetch[PrefetchOptions().for_write().high_locality().to_data_cache()](
            c.addr(i0 + r, j0 + cols - 1).unsafe_bitcast[UInt8]() + (ESZ - 1)
        )


@always_inline
def _amx_rows_own_c(m: Int, n: Int, k: Int, workers: Int) -> Bool:
    """Whether a bf16 or f16 shape splits the rows with the whole of B as one group
    per worker: at least 8 A blocks per worker, and all of B packed within
    5/8 of the L2 (so one K block). On a tall M with a shallow K, writing C
    is a third of the call, and split by N each worker stores 32-column
    strips whose lines sit a C row apart (2425x1170x408: 289 us of narrowing
    into C split by N, 108 us split by M). Owning whole C rows, each worker
    writes long runs of lines instead."""
    var l2 = l2_cache_size()
    var l2_eff = l2 if l2 > 0 else 2 * 1024 * 1024
    var kp = 32 * ceildiv(k, 32)
    # When a C row is not a whole number of lines, the N split has two
    # workers write the line at each column boundary of every row, so the
    # row split pays from fewer A blocks, as long as a worker has at most 5
    # j-tiles under the N split (Granite Rapids, 4 cores, f16 and bf16:
    # 845x459x1159 1.24-1.29x, 704x634x671 1.4x, 640x333x1000 1.45x,
    # 700x600x900 1.1x). At 5 blocks per worker with packed B past half the
    # L2 it lost (640x633x1024 0.94-0.97x), so that takes 6, and with more
    # j-tiles it lost too (640x1001x500
    # 0.90x, 900x1100x400 0.90-0.93x); whole-line rows lost under 8 blocks
    # (704x512x1024 0.9x, 832x640x640 0.9x).
    var packed = kp * 64 * ceildiv(n, 32)
    var min_blocks = 8 * workers
    if (n * 2) % 64 != 0 and ceildiv(n, 32) <= 5 * workers:
        min_blocks = (5 if packed <= l2_eff // 2 else 6) * workers
    return (
        ceildiv(m, 32) >= min_blocks
        and packed <= (5 * l2_eff) // 8
    )


@always_inline
def _amx_pack_step_ragged[
    dtype: DType, tdt: DType, b_org: ImmOrigin,
](
    b_view: Tile[dtype, b_org],
    lb: Pointer[Scalar[tdt], MutUntrackedOrigin],
    kr0: Int, k: Int, j0: Int, rem: Int,
):
    """Pair-interleave one 32-deep K step (B rows kr0 .. kr0 + 32) of the
    j-tile at column j0 into the two 1 KB panels at `lb`, for a step that
    runs past K or a j-tile of `rem` < 32 columns: masked loads, so nothing
    past the end of a B row is read, and the rows past K and the columns
    past N pack as zeros (as in `_pack_vnni_group`)."""
    var live = min(32, k - kr0)
    var rb = b_view.addr(kr0, j0)
    var lane = SIMD[DType.int32, 16]()
    comptime for e in range(16):
        lane[e] = Int32(e)
    var m0 = lane.lt(SIMD[DType.int32, 16](Int32(min(16, rem))))
    var m1 = lane.lt(SIMD[DType.int32, 16](Int32(rem - 16)))
    var z = SIMD[dtype, 16](0)
    for k2 in range(16):
        var v00 = z
        var v01 = z
        var v10 = z
        var v11 = z
        if 2 * k2 < live:
            var r0 = rb + (2 * k2) * b_view.stride
            v00 = masked_load[16](r0, m0, z)
            if rem > 16:
                v01 = masked_load[16](r0 + 16, m1, z)
        if 2 * k2 + 1 < live:
            var r1 = rb + (2 * k2 + 1) * b_view.stride
            v10 = masked_load[16](r1, m0, z)
            if rem > 16:
                v11 = masked_load[16](r1 + 16, m1, z)
        (lb + k2 * 32).unsafe_store(
            offset=0, val=rebind[SIMD[tdt, 32]](v00.interleave(v10))
        )
        (lb + 512 + k2 * 32).unsafe_store(
            offset=0, val=rebind[SIMD[tdt, 32]](v01.interleave(v11))
        )


@no_inline
def _amx_ring_steps[
    dtype: DType, tdt: DType, adt: DType, b_org: ImmOrigin, a_org: Origin,
    k_org: Origin, d_org: MutOrigin,
](
    b_view: Tile[dtype, b_org],
    ring: Pointer[Scalar[tdt], MutUntrackedOrigin],
    k0: Int, k: Int, j0: Int, steps: Int, src_steps: Int,
    a0: Pointer[Scalar[adt], a_org], a_half: Int, a_stride: Int,
    kt: Pointer[Scalar[tdt], k_org],
    two_tall: Bool, two_wide: Bool,
    ablk: Pointer[Scalar[tdt], d_org],
    rem: Int = 32,
):
    """The K sweep of one whole 32-column j-tile for a worker with a single
    32-row A block: each 32-deep step of B is pair-interleaved into one of
    two 2 KB slots of `ring` (two 16-column panels 1 KB apart) right before
    its tile products, so the packed B lives in the L1 and is never written
    to the L2. Steps below `src_steps` read A from `a0`, the rest from the
    padded K tail `kt`. B rows past `k` pack as zeros, as in
    `_pack_vnni_group`, so the sums are the same. A ragged last j-tile
    (`rem` < 32 columns) packs through masked loads."""
    comptime if dtype == tdt:
        for s in range(steps):
            var lb = ring + (s % 2) * 1024
            var kr0 = k0 + 32 * s
            var live = min(32, k - kr0)
            var rb = b_view.addr(kr0, j0)
            if live == 32 and rem == 32:
                comptime for k2 in range(16):
                    var v0 = (rb + (2 * k2) * b_view.stride).unsafe_load[width=32]()
                    var v1 = (rb + (2 * k2 + 1) * b_view.stride).unsafe_load[width=32]()
                    var iv = v0.interleave(v1)
                    (lb + k2 * 32).unsafe_store(
                        offset=0, val=rebind[SIMD[tdt, 32]](iv.slice[32, offset=0]())
                    )
                    (lb + 512 + k2 * 32).unsafe_store(
                        offset=0, val=rebind[SIMD[tdt, 32]](iv.slice[32, offset=32]())
                    )
            else:
                _amx_pack_step_ragged(b_view, lb, kr0, k, j0, rem)
            if s < src_steps:
                _amx_k_step(
                    (a0 + s * 32).unsafe_bitcast[Scalar[tdt]](), a_half, a_stride,
                    lb, 512, two_tall, two_wide, ablk,
                )
            else:
                _amx_k_step(kt, 512, 64, lb, 512, two_tall, two_wide, ablk)



@always_inline
def _amx_tall_step[
    tdt: DType, o1: Origin, o3: Origin, o4: Origin, //, dtype: DType
](
    at: Pointer[Scalar[tdt], o1], ah: Int, ast: Int,
    a2s: Pointer[Scalar[tdt], o3], a2_stride: Int, lb: Pointer[Scalar[tdt], o4],
):
    """One 32-deep step of `_amx_tall_tile`: the six tile products of the
    two blocks over the ring's two B panels, reloading the A tiles into
    tile 6 as the order needs them."""
    _tile_load[7](lb, 64)
    _tile_load[6](at, ast)
    _tile_dp[dtype, 0, 6, 7]()
    _tile_load[6](at + ah, ast)
    _tile_dp[dtype, 2, 6, 7]()
    _tile_load[6](a2s, a2_stride)
    _tile_dp[dtype, 4, 6, 7]()
    _tile_load[7](lb + 512, 64)
    _tile_dp[dtype, 5, 6, 7]()
    _tile_load[6](at + ah, ast)
    _tile_dp[dtype, 3, 6, 7]()
    _tile_load[6](at, ast)
    _tile_dp[dtype, 1, 6, 7]()

@no_inline
def _amx_tall_tile[
    dtype: DType, tdt: DType, adt: DType, b_org: ImmOrigin, a_org: Origin,
    k_org: Origin, m_org: Origin, c_org: MutOrigin, s_org: MutOrigin,
](
    b_view: Tile[dtype, b_org],
    c_view: Tile[dtype, c_org],
    ring: Pointer[Scalar[tdt], MutUntrackedOrigin],
    k0: Int, k: Int, j0: Int, steps: Int, src_steps: Int,
    a0: Pointer[Scalar[adt], a_org], a_half: Int, a_stride: Int,
    kt: Pointer[Scalar[tdt], k_org],
    a2: Pointer[Scalar[tdt], m_org], a2_stride: Int,
    scg: Pointer[Float32, s_org],
    i0: Int, rows2: Int, rem: Int = 32,
):
    """The K sweep of one whole 32-column j-tile for a worker whose rows are
    one 32-row block and a last block of at most 16 rows (`rows2`, read from
    the zero-padded copy `a2`): each B step is packed once into the L1 ring
    (see `_amx_ring_steps`) and serves both blocks. The 32-row block
    accumulates in tiles 0-3 and the short one in tiles 4-5, with A in tile
    6 and B in tile 7 (`_amx_tall_step`); both are then narrowed into C.
    Each C element sums the same products in the same order as on the
    two-pass path."""
    comptime if dtype == tdt:
        _tile_zero[0]()
        _tile_zero[1]()
        _tile_zero[2]()
        _tile_zero[3]()
        _tile_zero[4]()
        _tile_zero[5]()
        for s in range(steps):
            var lb = ring + (s % 2) * 1024
            var kr0 = k0 + 32 * s
            var live = min(32, k - kr0)
            var rb = b_view.addr(kr0, j0)
            if live == 32 and rem == 32:
                comptime for k2 in range(16):
                    var v0 = (rb + (2 * k2) * b_view.stride).unsafe_load[width=32]()
                    var v1 = (rb + (2 * k2 + 1) * b_view.stride).unsafe_load[width=32]()
                    var iv = v0.interleave(v1)
                    (lb + k2 * 32).unsafe_store(offset=0, val=rebind[SIMD[tdt, 32]](iv.slice[32, offset=0]()))
                    (lb + 512 + k2 * 32).unsafe_store(offset=0, val=rebind[SIMD[tdt, 32]](iv.slice[32, offset=32]()))
            else:
                _amx_pack_step_ragged(b_view, lb, kr0, k, j0, rem)
            if s < src_steps:
                _amx_tall_step[dtype](
                    (a0 + s * 32).unsafe_bitcast[Scalar[tdt]](), a_half,
                    a_stride, a2 + s * 32, a2_stride, lb,
                )
            else:
                _amx_tall_step[dtype](kt, 512, 64, a2 + s * 32, a2_stride, lb)
        _tile_store[0](scg, 64)
        _tile_store[1](scg + 256, 64)
        _tile_store[2](scg + 512, 64)
        _tile_store[3](scg + 768, 64)
        if rem == 32:
            _amx_store_c_pair(c_view, scg, i0, j0, 16)
            _amx_store_c_pair(c_view, scg + 512, i0 + 16, j0, 16)
            _tile_store[4](scg, 64)
            _tile_store[5](scg + 256, 64)
            _amx_store_c_pair(c_view, scg, i0 + 32, j0, rows2)
        else:
            # A ragged j-tile: only its live columns go to C.
            var cols0 = min(16, rem)
            var cols1 = rem - cols0
            _amx_store_c_tile(c_view, scg, i0, j0, 16, cols0)
            _amx_store_c_tile(c_view, scg + 512, i0 + 16, j0, 16, cols0)
            if cols1 > 0:
                _amx_store_c_tile(c_view, scg + 256, i0, j0 + 16, 16, cols1)
                _amx_store_c_tile(c_view, scg + 768, i0 + 16, j0 + 16, 16, cols1)
            _tile_store[4](scg, 64)
            _tile_store[5](scg + 256, 64)
            _amx_store_c_tile(c_view, scg, i0 + 32, j0, rows2, cols0)
            if cols1 > 0:
                _amx_store_c_tile(c_view, scg + 256, i0 + 32, j0 + 16, rows2, cols1)


@always_inline
def _amx_k_step[
    dtype: DType, a_org: Origin, b_org: Origin, d_org: MutOrigin, //,
    NT: Bool = False, FUSE: Bool = False, ANT: Bool = False, BFIRST: Bool = False,
](
    a0: Pointer[Scalar[dtype], a_org],
    a_half: Int,
    a_stride: Int,
    b0: Pointer[Scalar[dtype], b_org],
    b_half: Int,
    two_tall: Bool,
    two_wide: Bool,
    d0: Pointer[Scalar[dtype], d_org],
):
    """One 32-deep K step of a 32x32 C block: load the two 16x32 A tiles
    (rows `a_stride` bytes apart, the lower tile `a_half` elements on) and
    the two packed B panels (`b_half` elements apart), and accumulate the
    2x2 grid of products into tmm0-3. A block with at most 16 live rows or
    columns skips its dead half.

    Both A tiles load before the first B panel. In the A-B-product order
    the Mojo nightlies from mid-October 2026 on (tighter address code in
    the K loop) lost 5-9% on a core whenever the A rows straddle cache
    lines (K % 32 != 0: 845x459x1159, 2163x524x1433 bf16, 1-core GNR); with
    the A loads first that is level or better again, aligned K unchanged.

    NT loads the B panels with `tileloaddt1`. FUSE also stores the two A
    tiles just loaded to `d0` as contiguous tiles (rows 64 bytes apart, the
    lower tile 512 elements on): the first j-tile of a K piece reads A from
    its source and leaves the L1-resident copy that the other j-tiles of the
    group load (`d0` is unused otherwise).

    BFIRST (with NT) issues all four loads ahead of the products, the first
    B panel before the A tiles: the hinted B load comes from the L2 and gets
    the head start, and no load waits behind a product. Each accumulator
    still takes the same products in the same order, so C is unchanged. For
    the single K block swept without pieces (A read at its source stride or
    from the worker's row copy), Emerald Rapids, bf16, in one binary under a
    flag, separate processes: 1 core 512^3 1.05x, 300^3 1.03x; 4 cores
    512^3 1.07-1.09x, 300^3 1.02-1.03x. In the pieces (A from the contiguous
    L1 copy) it lost there (2048^3 0.87-0.90x, 1024^3 0.92-1.0x), but on
    the 4-core Granite Rapids VM it wins (in one binary under a flag, 41
    interleaved rounds, twice, 4 cores, medians: 2048^3 1.035-1.041x, f16
    2048^3 1.033-1.036x, f16 3000x2000x1999 1.043x, 3000x2000x1999 1.025x,
    2048x2048x2047 1.027x, 1024^3 1.021-1.023x, 4096x4096x2048 1.021x;
    1000^3 and f16 1024^3 level), so the pieces' j-tiles that read the
    L1 copy take it (`_amx_k_run_pf` too); the fused first j-tile keeps
    the order above. 1-core microbenchmark, A in the L1, hinted B from a
    1 MB L2-resident panel: 6.66 ns per product in the order above
    against 6.11 B-first (6.10 with B from the L1)."""
    comptime if BFIRST and NT and not FUSE and not ANT:
        _tile_load_nt[6](b0, 64)
        _tile_load[4](a0, a_stride)
        if two_tall:
            _tile_load[5](a0 + a_half, a_stride)
        if two_wide:
            _tile_load_nt[7](b0 + b_half, 64)
        _tile_dp[dtype, 0, 4, 6]()
        if two_tall:
            _tile_dp[dtype, 2, 5, 6]()
        if two_wide:
            _tile_dp[dtype, 1, 4, 7]()
            if two_tall:
                _tile_dp[dtype, 3, 5, 7]()
        return
    comptime if ANT:
        _tile_load_nt[4](a0, a_stride)
    else:
        _tile_load[4](a0, a_stride)
    comptime if FUSE:
        _tile_store_any[4](d0, 64)
    if two_tall:
        comptime if ANT:
            _tile_load_nt[5](a0 + a_half, a_stride)
        else:
            _tile_load[5](a0 + a_half, a_stride)
        comptime if FUSE:
            _tile_store_any[5](d0 + 512, 64)
    comptime if NT:
        _tile_load_nt[6](b0, 64)
    else:
        _tile_load[6](b0, 64)
    _tile_dp[dtype, 0, 4, 6]()
    if two_tall:
        _tile_dp[dtype, 2, 5, 6]()
    if two_wide:
        comptime if NT:
            _tile_load_nt[7](b0 + b_half, 64)
        else:
            _tile_load[7](b0 + b_half, 64)
        _tile_dp[dtype, 1, 4, 7]()
        if two_tall:
            _tile_dp[dtype, 3, 5, 7]()


@always_inline
def _amx_k_step_weave[
    dtype: DType, a_org: Origin, b_org: Origin, s_org: MutOrigin
](
    a0: Pointer[Scalar[dtype], a_org],
    a_half: Int,
    a_stride: Int,
    b0: Pointer[Scalar[dtype], b_org],
    b_half: Int,
    two_tall: Bool,
    two_wide: Bool,
    scratch: Pointer[Float32, s_org],
):
    """The first K step of a C block (the BFIRST order of `_amx_k_step`)
    when tmm0-3 still hold the finished block before it: each accumulator
    is stored to `scratch` (tiles 0, 1, 2, 3 at 0, 256, 512 and 768 floats)
    and zeroed right before its first product of the new block.

    A tile store can read an accumulator only some 50 cycles after its
    last product was issued (a product feeding the next product of the
    same accumulator waits 16), so four stores at the block end hold the
    next block's products back for about 20-25 ns. Here each store waits
    behind the products of the other accumulators instead (1-core
    microbenchmark, L1: block end 24 ns, woven 1-5 ns)."""
    _tile_load_nt[6](b0, 64)
    _tile_load[4](a0, a_stride)
    if two_tall:
        _tile_load[5](a0 + a_half, a_stride)
    if two_wide:
        _tile_load_nt[7](b0 + b_half, 64)
    _tile_store[0](scratch, 64)
    _tile_zero[0]()
    _tile_dp[dtype, 0, 4, 6]()
    _tile_store[2](scratch + 512, 64)
    _tile_zero[2]()
    if two_tall:
        _tile_dp[dtype, 2, 5, 6]()
    _tile_store[1](scratch + 256, 64)
    _tile_zero[1]()
    if two_wide:
        _tile_dp[dtype, 1, 4, 7]()
    _tile_store[3](scratch + 768, 64)
    _tile_zero[3]()
    if two_wide and two_tall:
        _tile_dp[dtype, 3, 5, 7]()


@no_inline
def _amx_k_run_pf[
    dtype: DType, a_org: Origin, b_org: Origin, p_org: Origin
](
    a0: Pointer[Scalar[dtype], a_org],
    b0: Pointer[Scalar[dtype], b_org],
    b_half: Int,
    s_lo: Int,
    s_hi: Int,
    two_wide: Bool,
    nt: Bool,
    pf0: Pointer[Scalar[dtype], p_org],
    pf_l: Int,
    idx0: Int,
    stride_el: Int,
    r2_0: Int,
):
    """`_amx_k_run` for a full-height j-tile that reads the piece's A copy
    (tiles 1024 elements apart at a0), with one prefetch into the L2 after
    each tile product: line `idx0` on of the next piece of A, 32 rows of
    `pf_l` lines at pf0, rows `stride_el` elements apart, row by row."""
    var r = idx0 // pf_l
    var col = idx0 % pf_l
    var live = r < 32
    var row = pf0 + (r if live else 0) * stride_el
    if not live:
        col = 0
    # Second stream (r2_0 < 32): the rows the first leaves uncovered.
    var r2 = r2_0
    var col2 = 0
    var row2 = pf0 + (r2 if r2 < 32 else 0) * stride_el
    for s in range(s_lo, s_hi):
        var pp = row + col * 32
        if r2 < 32:
            var p2 = row2 + col2 * 32
            prefetch[PrefetchOptions().for_read().medium_locality().to_data_cache()](p2)
            prefetch[PrefetchOptions().for_read().medium_locality().to_data_cache()](p2 + 32)
            prefetch[PrefetchOptions().for_read().medium_locality().to_data_cache()](p2 + 64)
            prefetch[PrefetchOptions().for_read().medium_locality().to_data_cache()](p2 + 96)
            col2 += 4
            if col2 >= pf_l:
                col2 = 0
                r2 += 1
                row2 = row2 + stride_el
        var a = a0 + s * 1024
        var b = b0 + s * 512
        # B-first (see `_amx_k_step`): with `nt` every load is issued ahead
        # of the products, the first hinted B panel before the A tiles.
        if nt:
            _tile_load_nt[6](b, 64)
            _tile_load[4](a, 64)
            _tile_load[5](a + 512, 64)
            if two_wide:
                _tile_load_nt[7](b + b_half, 64)
        else:
            _tile_load[4](a, 64)
            _tile_load[5](a + 512, 64)
            _tile_load[6](b, 64)
        _tile_dp[dtype, 0, 4, 6]()
        prefetch[PrefetchOptions().for_read().medium_locality().to_data_cache()](pp)
        _tile_dp[dtype, 2, 5, 6]()
        prefetch[PrefetchOptions().for_read().medium_locality().to_data_cache()](pp + 32)
        if two_wide:
            if not nt:
                _tile_load[7](b + b_half, 64)
            _tile_dp[dtype, 1, 4, 7]()
            prefetch[PrefetchOptions().for_read().medium_locality().to_data_cache()](pp + 64)
            _tile_dp[dtype, 3, 5, 7]()
            prefetch[PrefetchOptions().for_read().medium_locality().to_data_cache()](pp + 96)
        if live:
            col += 4
            if col >= pf_l:
                col = 0
                r += 1
                if r >= 32:
                    live = False
                else:
                    row = row + stride_el


@always_inline
def _amx_k_run[
    dtype: DType, a_org: Origin, b_org: Origin, d_org: MutOrigin
](
    a0: Pointer[Scalar[dtype], a_org],
    a_half: Int,
    a_stride: Int,
    a_step: Int,
    b0: Pointer[Scalar[dtype], b_org],
    b_half: Int,
    s_lo: Int,
    s_hi: Int,
    two_tall: Bool,
    two_wide: Bool,
    nt: Bool,
    fuse: Bool,
    d0: Pointer[Scalar[dtype], d_org],
):
    """K steps s_lo .. s_hi of a 32x32 C block. Step s reads its A tiles at
    a0 + a_step * s and its packed B panels at b0 + 512 s. `nt` loads B
    non-temporally; `fuse` leaves step s's A tiles at d0 + 1024 s (see
    `_amx_k_step`)."""
    if fuse:
        if nt:
            for s in range(s_lo, s_hi):
                _amx_k_step[NT=True, FUSE=True](
                    a0 + s * a_step, a_half, a_stride, b0 + s * 512, b_half,
                    two_tall, two_wide, d0 + s * 1024,
                )
        else:
            for s in range(s_lo, s_hi):
                _amx_k_step[FUSE=True](
                    a0 + s * a_step, a_half, a_stride, b0 + s * 512, b_half,
                    two_tall, two_wide, d0 + s * 1024,
                )
    elif nt:
        for s in range(s_lo, s_hi):
            _amx_k_step[NT=True](
                a0 + s * a_step, a_half, a_stride, b0 + s * 512, b_half,
                two_tall, two_wide, d0,
            )
    else:
        for s in range(s_lo, s_hi):
            _amx_k_step(
                a0 + s * a_step, a_half, a_stride, b0 + s * 512, b_half,
                two_tall, two_wide, d0,
            )


def _amx_pad_a_tail[
    dtype: DType, a_org: ImmOrigin, d_org: MutOrigin
](
    a: Tile[dtype, a_org],
    dst: Pointer[Scalar[dtype], d_org],
    kp: Int,
):
    """Copy the partial trailing A block (the last m % 32 rows) into a
    zero-padded 32 x kp block, kp being K rounded up to 32, so its tiles
    load like any other block's without reading past the end of A."""
    var m = a.rows
    var k = a.cols
    var i0 = m - m % 32
    var live = m - i0
    # Whole rows by memcpy / memset: the element-by-element loop this
    # replaces ran on the caller before the workers started and cost more
    # than the job on deep-K thin-N shapes (bf16 300x31x4096 copied and
    # zeroed 256 KB one element at a time: 524 GFLOPS, 320x31x4096 1203).
    for r in range(live):
        unsafe_memcpy(dest=dst + r * kp, src=a.addr(i0 + r, 0), count=k)
        if kp > k:
            unsafe_memset_zero(dst + r * kp + k, kp - k)
    # A block of at most 16 live rows never loads its lower tile.
    var rows = 16 if live <= 16 else 32
    unsafe_memset_zero(dst + live * kp, (rows - live) * kp)


@always_inline
def _amx_pad_k_tail[
    dtype: DType, a_org: ImmOrigin, d_org: MutOrigin
](
    a: Tile[dtype, a_org],
    dst: Pointer[Scalar[dtype], d_org],
    i0: Int,
):
    """Copy the partial trailing K step (the last k % 32 columns) of the 32
    A rows from i0 into a zero-padded 32x32 block, tile rows 64 bytes apart.
    Each row goes through one masked load, so nothing past its end is read,
    and one whole store: the tile load that follows would wait for element
    stores to reach the L1 (0.5 us in matmul/bf16few.mojo)."""
    var k = a.cols
    var k_rem = k % 32
    var lanes = SIMD[DType.int16, 32](0)
    comptime for i in range(32):
        lanes[i] = Int16(i)
    var live = lanes.lt(SIMD[DType.int16, 32](Int16(k_rem)))
    for r in range(32):
        (dst + r * 32).unsafe_store(
            offset=0,
            val=masked_load[32](a.addr(i0 + r, k - k_rem), live, SIMD[dtype, 32](0)),
        )


@always_inline
def _amx_convert_block[
    dtype: DType, tdt: DType, a_org: ImmOrigin, d_org: MutOrigin
](
    a: Tile[dtype, a_org],
    dst: Pointer[Scalar[tdt], d_org],
    i0: Int,
    k0: Int,
    kc: Int,
):
    """Round the 32-row A block from row i0, K columns k0 .. k0+kc (kc a
    whole number of 32-deep steps), from f32 to the tile dtype into `dst`,
    rows kc elements apart. Rows past A's last and columns past K come out
    zero, so every tile the sweep loads from the block is whole and the
    block needs neither padded A tail."""
    var m = a.rows
    var k = a.cols
    var lane = SIMD[DType.int32, 16]()
    comptime for e in range(16):
        lane[e] = Int32(e)
    comptime if dtype == DType.float16 and tdt == DType.bfloat16:
        # The virtual A of `amx_f16_hilo_gemm`: hi(A), lo(A) and hi(A) with
        # inf/NaN as 0, side by side along K, each padded to kp0 columns.
        var kp0 = 32 * ceildiv(k, 32)
        for r in range(32):
            var d = dst + r * kc
            if i0 + r >= m:
                unsafe_memset_zero(d, kc)
                continue
            for j in range(0, kc, 32):
                var kv = k0 + j
                var seg = kv // kp0
                var q = kv - seg * kp0
                var left = k - q
                var v = SIMD[dtype, 32](0)
                if seg < 3 and left >= 32:
                    v = a.addr(i0 + r, q).unsafe_load[width=32]()
                elif seg < 3 and left > 0:
                    var m_lo = lane.lt(SIMD[DType.int32, 16](Int32(left)))
                    var m_hi = lane.lt(SIMD[DType.int32, 16](Int32(left - 16)))
                    var src = a.addr(i0 + r, q)
                    var lo = masked_load[16](src, m_lo, SIMD[dtype, 16](0))
                    var hi = masked_load[16](src + 16, m_hi, SIMD[dtype, 16](0))
                    v = lo.join(hi)
                var w = rebind[SIMD[DType.float16, 32]](v)
                var o: SIMD[DType.bfloat16, 32]
                if seg == 0:
                    o = _hilo_part[0, 32](w)
                elif seg == 1:
                    o = _hilo_part[1, 32](w)
                else:
                    o = _hilo_part[2, 32](w)
                (d + j).unsafe_store(offset=0, val=rebind[SIMD[tdt, 32]](o))
        return
    for r in range(32):
        var d = dst + r * kc
        if i0 + r >= m:
            unsafe_memset_zero(d, kc)
            continue
        var src = a.addr(i0 + r, k0)
        var left = k - k0  # live columns from k0 on
        var full = min(kc, left - left % 32) if left > 0 else 0
        for j in range(0, full, 32):
            var lo = (src + j).unsafe_load[width=16]()
            var hi = (src + j + 16).unsafe_load[width=16]()
            (d + j).unsafe_store(offset=0, val=lo.join(hi).cast[tdt]())
        if full < kc:
            var rem = left - full  # 0 .. 31 live columns in this step
            var m_lo = lane.lt(SIMD[DType.int32, 16](Int32(rem)))
            var m_hi = lane.lt(SIMD[DType.int32, 16](Int32(rem - 16)))
            var lo = masked_load[16](src + full, m_lo, SIMD[dtype, 16](0))
            var hi = masked_load[16](src + full + 16, m_hi, SIMD[dtype, 16](0))
            (d + full).unsafe_store(offset=0, val=lo.join(hi).cast[tdt]())
            if full + 32 < kc:
                unsafe_memset_zero(d + full + 32, kc - full - 32)


comptime _AMX_PACK_A_MIN_TILES = 8
comptime _AMX_PACK_A_MAX_K = 1024


def _amx_ks_geometry(k: Int, ks: Int) -> Tuple[Int, Int]:
    """The K block depth and the j-tiles per group inside one slice of a
    K split into `ks` slices: the whole slice as one K block (swept in
    pieces), and as many j-tiles of packed B as fit 5/8 of the L2."""
    var l2 = l2_cache_size()
    var l2_eff = l2 if l2 > 0 else 2 * 1024 * 1024
    var kslice = 32 * ceildiv(ceildiv(k, 32), ks)
    return (kslice, max(2, ((5 * l2_eff) // 8) // (kslice * 64)))


def _amx_kfuse_one_core(m: Int, n: Int, k: Int) -> Bool:
    """The bf16 shapes that run in 512-deep K blocks of 16 j-tiles on one
    core, where B is packed in the call: the packed group (512 KB) and the A
    block's copy both stay in the L2, where a whole deep K streams both from
    past it. Emerald Rapids, one-core build, both geometries taking turns in
    one process, 170 random shapes: 1.1-1.4x in this range (128x512x3000
    1.37x, 160x228x4584 1.37x, 334x384x6690 1.27x, 475x345x2643 1.17x,
    1136x357x4118 1.16x, 512x512x2048 1.15x). Out: N under 192 with many rows
    (976x153x2224 0.77x, 1306x178x4289 0.92x, 1200x210x3000 0.95x), K under
    2048 (427x148x965 0.90x, 1024 rows 0.7-0.9x), K up to 3072 at N past 512
    from 192 rows (600x600x2300 0.80x, 1000x700x3000 0.90x; past K 3072
    1.03-1.2x up to 1536x2048x4096) and near 2048 under it (73x1774x2104
    0.91x), and 33-48 rows up to K 3072, which run in one K block of tall
    tiles (47x864x2871 0.65x). On 4 cores it lost (0.64-1.06x)."""
    if m <= 32 or m > 1536 or n < 192 or (n < 224 and m > 768):
        return False
    if k > 3072:
        return True
    return m > 48 and (
        (m >= 192 and k >= 2048 and n <= 512)
        or (m < 192 and k >= 2400 and n <= 1600)
    )


def _amx_kfuse_band(m: Int, n: Int, k: Int) -> Bool:
    """The shapes the deep-K route takes once K runs past one K block (see
    `amx_bf16_gemm`)."""
    return (
        _AMX_KFUSE_MIN_M <= m <= _AMX_KFUSE_MAX_M
        and k >= _AMX_KFUSE_MIN_K
        and n >= _AMX_KFUSE_MIN_N
    )


def _amx_ks_slices[dtype: DType](m: Int, n: Int, k: Int) -> Int:
    """How many K slices a bf16 or f16 shape is split into, one per worker
    (0: no K split). PROTOTYPE gate, measured on a 4-core
    Granite Rapids (48 KB L1D, 2 MB L2), f16 unless noted, against the row
    or column split of the same build:

      * One slice per worker when K is past the single K block (3072 on a
        2 MB L2), where the sweep otherwise runs 2048-deep K blocks without
        pieces: 1.05-1.3x with K a multiple of 32 (2048x1024x4096 1.16x,
        1024x1024x8192 1.1x), 1.2-1.7x with a ragged K (334x384x6690
        1.2-1.5x, 300x300x5000 1.4-1.5x, 1000x700x5000 1.15x). bf16
        1.0-1.4x.
      * Also for a ragged K (not a multiple of 32) from 2560: 1.1-1.4x
        (475x345x2643 1.23x). With whole 32-deep steps K = 2304-3072 was
        level or lost (384x512x2656 0.97x, 1024x512x2560 0.89x).
      * A slice deeper than about 2300 gives the gain back (334x384x12288
        1.0x, 512x512x10000 0.95x, 1024x512x12000 0.82x, 334x384x24000
        0.81x), so K stops where 9 j-tiles of a slice's packed B no longer
        fit 5/8 of the L2.
      * Not taken: two slices, each split by columns between two workers,
        for a ragged K from 1537 to 2559 (`ks_req` = workers / 2 runs it).
        Back to back it read 1.0-1.2x (334x1000x1559 1.23x, 240x1000x1559
        1.18x, 240x1717x1559 0.94-0.99x), but alternated with a small
        shape it was level or lost (334x1000x1559 0.96x, 240x1000x1559
        0.9x). Four slices were level there, and at K <= 1536, where the
        plain sweep already runs in pieces, both lost (334x1000x1500
        0.97x, 1000x1717x1300 0.84x).
      * A small call right after a K split call runs 8-20% slower than
        after the plain sweep of the same shape (300x300x300 after
        2048x1024x4096 0.87x, 256x256x256 after 334x384x6690 0.88x): a
        few microseconds against the tens the K split call saves.
      * N under 224 lost on a tall M (2048x128x4096 0.93x, 2048x192x4096
        0.94-0.97x), and a C past about 2.5 M elements, whose partials are
        four times that in f32, was level or lost (2048x2048x8192 0.95x).
    """
    var workers = _amx_workers[dtype](m, n, k)
    if workers < 2 or workers != num_physical_cores():
        return 0
    if n < 224 or m < 64 or m * n > (5 << 19):
        return 0
    # On Emerald Rapids in its slow AMX state (~1.5 TF) the split lost past
    # about 320 rows or columns and on whole 32-deep K steps (128x512x4096
    # 0.88x, 512x512x4096 0.88x, 334x384x6690 0.91x, 1600x1600x3000 0.91x),
    # and held at 300 rows with a ragged K (300x300x5000 1.07x,
    # 300x224x5000 1.08x), so it is kept to that band.
    # f16 runs on AMX only on Granite Rapids, which has no such slow state,
    # and there the wider band holds (4 cores: 334x384x6690 1.39x,
    # 640x480x3333 1.4x, 475x345x2643 1.38x, 800x800x3500 1.36x,
    # 1000x700x5000 1.32x, 4096x512x5000 1.27x, 2048x1024x4096 1.17x,
    # 1589x1174x5840 1.15x, 1024x1024x8192 1.14x, 512x512x4096 1.1x), except
    # under 128 rows (64x1024x8192 0.91x) and where the deep-K route takes
    # the shape (512x4096x4096 0.95x and 256x2048x8192 0.95x of it). As in
    # the bf16 band, a small call right after runs a few microseconds slower
    # (64x64x256 after 334x384x6690 0.74x, 128x128x512 0.83x, 256^3 0.92x;
    # after 1589x1174x5840 256^3 1.7x, 64x64x256 0.78x) against the 0.1-0.3
    # ms the split saves.
    # bf16 takes the same wider band in Emerald Rapids' fast AMX state
    # (4 cores: 334x384x6690 1.32x, 640x480x3333 1.45x, 800x800x3500 1.35x,
    # 475x345x2643 1.29-1.33x, 4096x512x5000 1.29x, 1000x700x5000 1.25x,
    # 150x512x6000 1.37-1.41x, 1589x1174x5840 1.11x, 2048x1024x4096 1.10x,
    # 256x256x4096 1.10x), except under 256 rows on N from 1024
    # (128x1024x8192 0.85x, 192x1024x8192 and 160x1024x6000 level).
    var narrow = m < 128 or _amx_kfuse_band(m, n, k)
    comptime if dtype == DType.bfloat16:
        narrow = narrow or (m < 256 and n >= 1024)
    if narrow and (m > 320 or n > 320 or k % 32 == 0):
        return 0
    var l2 = l2_cache_size()
    var l2_eff = l2 if l2 > 0 else 2 * 1024 * 1024
    var kslice = 32 * ceildiv(ceildiv(k, 32), workers)
    if kslice * 64 * 9 > (5 * l2_eff) // 8:
        return 0
    if _amx_geometry(k)[0] < k or (k >= 2560 and k % 32 != 0):
        return workers
    return 0


def _amx_tile_dtype[dtype: DType]() -> DType:
    """The dtype the tiles multiply in: bf16 for bf16 and for f32 (the FAST
    precision mode rounds f32 inputs to bf16), f16 for f16."""
    comptime if dtype == DType.float16 and _HAS_AMX_FP16_TARGET:
        return DType.float16
    return DType.bfloat16


@always_inline
def _amx_2d_handover[dtype: DType](mblocks: Int, num_j_tiles: Int, k: Int) -> Bool:
    """Whether a bf16 grid that passes the 2x2 test below runs the balanced
    column split instead (see `_amx_sweep_worker`): 25-50 units (to 90
    below 10 j-tiles), no K pieces (K <= 768 or at most 5 row blocks) and a
    deficit of 2+ j-tiles per round of the column split."""
    comptime if dtype == DType.bfloat16:
        return (
            25 <= mblocks * num_j_tiles <= (50 if num_j_tiles >= 10 else 90)
            and (k <= 768 or mblocks <= 5)
            and 2 * (ceildiv(num_j_tiles, 4) * 4 - num_j_tiles) >= 4
        )
    return False


def _amx_split_2d_test(
    split_m: Bool, num_workers: Int, mblocks: Int, num_j_tiles: Int, k: Int
) -> Bool:
    """The two by two test: the largest share must be at least a tenth
    smaller than under the column split, on a product big enough to pay
    for each worker packing half of B in place of a quarter."""
    if split_m or num_workers != 4 or mblocks < 2 or num_j_tiles < 2:
        return False
    if num_j_tiles > 24:
        return False
    if mblocks * num_j_tiles * k < 48000:
        return False
    var one_d = ceildiv(num_j_tiles, 4) * mblocks
    var two_d = ceildiv(num_j_tiles, 2) * ceildiv(mblocks, 2)
    return two_d * 10 <= one_d * 9


def _amx_split_2d[dtype: DType](
    split_m: Bool, num_workers: Int, mblocks: Int, num_j_tiles: Int, k: Int
) -> Bool:
    """Whether 4 workers split C two by two (row halves times column halves)
    in place of the column split, which leaves some workers a whole j-tile
    more than others when the j-tiles do not divide by 4 (sq320: 10 j-tiles
    go 3/3/2/2): `_amx_split_2d_test`, except the bf16 grids that
    `_amx_2d_handover` gives to the balanced column split. Against two by
    two (Emerald Rapids, 4 cores, separate processes): 160x160x2000
    1.19-1.33x, 128x288x1500 1.17x, 160x320x2000 1.0-1.05x. Two by two
    kept: 192x320x512 0.96x, 640x160x512 0.89x, 640x192x512 0.71x,
    416x320x512 0.88x, 320x320x512 0.97x (in one process), and under 25
    units 128x160x700 0.95x (in review)."""
    return (
        _amx_split_2d_test(split_m, num_workers, mblocks, num_j_tiles, k)
        and not _amx_2d_handover[dtype](mblocks, num_j_tiles, k)
    ) or _amx_exact_2d[dtype](split_m, num_workers, mblocks, num_j_tiles, k)


@no_inline
def _amx_exact_2d[dtype: DType](
    split_m: Bool, num_workers: Int, mblocks: Int, num_j_tiles: Int, k: Int
) -> Bool:
    """Whether a bf16 grid that the column split shares out evenly (4 or 8
    j-tiles on 4 workers) still splits two by two: 15-20 row blocks, K
    256-768. On the column split each worker sweeps every A block for one
    or two j-tiles, so all four read the whole of A and use each A block
    once or twice; two by two each reads half of A and uses each block
    twice as often, for packing half of B in place of a quarter. Per-worker
    timeline (4 cores): 512x256x256 workers 20-25 us on the column split
    against 14.3 us for the same share alone on one core, 16.5 us two by
    two. Emerald Rapids, 4 cores, warm, separate processes, 16-24 rounds:
    640x256x256 1.40-1.54x, 512x256x256 1.29-1.49x, 640x128x400 1.27-1.39x,
    640x128x768 1.35x, 576x256x400 1.29x, 512x128x512 1.11-1.23x,
    512x256x512 1.13-1.15x, 640x128x512 1.12x. Not under 15 row blocks
    (384x128x256 0.92-1.11x, 320x128x512 0.95-1.26x, 256 rows 0.89-1.0x),
    from 704 rows (768x256x512 0.98x), past K 768 (512x128x1024 1.0x), at
    12 j-tiles (448x384x512 0.90-1.0x, 384x384x768 0.95x). f16 on AMX-FP16
    takes it too (Granite Rapids build, separate processes against the
    column split: warm 512x128x512 1.28x, 640x256x256 1.23x, 512x256x256
    1.21x, 576x256x400 1.16x, 400x384x256 1.09x, 512x512x200 1.07x; after
    an f32 call 1.15-1.53x; cold level)."""
    comptime if dtype != DType.bfloat16 and not (dtype == DType.float16 and _HAS_AMX_FP16_TARGET):
        return False
    if split_m or num_workers != 4:
        return False
    # 12 or 16 j-tiles over a shallower K: 12-20 row blocks, K 160-300.
    # Emerald Rapids, 4 cores, warm, separate processes, 14-16 rounds, two
    # host states: 480x384x200 1.52x, 576x512x160 1.20-1.47x, 640x384x256
    # 1.33x, 640x512x300 1.32x, 384x384x256 1.08-1.29x, 448x384x300
    # 1.06-1.26x, 512x512x256 1.0-1.22x, 448x512x256 1.21x, 512x384x300
    # 1.19x, 608x448x224 1.41x, 384x384x192 1.10x. Past K 300 it lost
    # (384x384x384 0.88x, 448x512x384 0.95x, 384x512x512 0.92x), and so did
    # 15 j-tiles (512x480x256 0.93x, 640x480x288 0.82x); from 768 rows level.
    if (num_j_tiles == 12 or num_j_tiles == 16) and 12 <= mblocks <= 20 and 160 <= k <= 300:
        return True
    return (
        (num_j_tiles == 4 or num_j_tiles == 8)
        and 15 <= mblocks <= 20
        and 256 <= k <= 768
    )


def _amx_low_2d[dtype: DType](
    split_m: Bool, num_workers: Int, mblocks: Int, num_j_tiles: Int, k: Int
) -> Bool:
    """Whether a bf16 grid under the two by two floor (`_amx_split_2d_test`
    asks mblocks * j-tiles * K >= 48000) still splits two by two, when the
    caller finds the pool warm: from 8 row blocks, 5-14 j-tiles (to 24 at K
    128 and under). Emerald Rapids, 4 cores, warm, separate processes:
    320x320x64 1.59-1.87x, 416x320x200 1.31x, 320x320x128 1.24x,
    256x576x128 1.18x, 320x320x320 1.04x; 256-512 rows at N 320 otherwise
    level. Ungated, cold calls lost up to 6% (256x320x64 0.94x, 320x448x320
    0.95x, in one process), so a cold pool keeps the column split (cold
    level, 0.98-1.03x). f16 on AMX-FP16 the same (warm 320x320x64 1.22x,
    416x320x200 1.12x, 320x320x128 and 256x576x128 level; cold level)."""
    comptime if dtype != DType.bfloat16 and not (dtype == DType.float16 and _HAS_AMX_FP16_TARGET):
        return False
    if split_m or num_workers != 4 or mblocks < 8:
        return False
    if num_j_tiles < 5 or num_j_tiles > 24 or (num_j_tiles > 14 and k > 128):
        return False
    if mblocks * num_j_tiles * k >= 48000:
        return False
    if _amx_2d_handover[dtype](mblocks, num_j_tiles, k):
        return False
    var one_d = ceildiv(num_j_tiles, 4) * mblocks
    var two_d = ceildiv(num_j_tiles, 2) * ceildiv(mblocks, 2)
    return two_d * 10 <= one_d * 9


def amx_few_rows_ks(m: Int, n: Int, k: Int, packed: Bool = False) -> Int:
    """The K slices for a bf16 shape of 9-31 or 33-63 rows over a deep K
    (or 64-511 rows over a narrow N and a deeper K, see below)
    (`amx_bf16_ksplit_few`), one per core, or 0 when the shape does not
    take that route.

    With so few rows each worker of the row or column split packs and
    sweeps all of K for one 32-row block, and the FMA K split
    (`bf16_ksplit_gemm`) widens every B element for at most 31 products.
    Splitting K over the cores instead gives each worker a quarter of B to
    pack and keeps the products on the tile unit (Emerald Rapids, 4 cores,
    warm, in one process, against main's routes): 18x85x7562 1.75-1.84x,
    20x64x6000 1.9x, 12x64x8000 1.57x, 14x96x4000 1.8x, 31x48x4000 2.5x,
    20x128x4000 3.6x, 16x200x2000 1.4x, 20x1024x2000 1.7x, 9x200x4000 2.3x,
    16x800x4000 1.4x, 31x1024x8000 1.1-1.2x; 2-3x on most of 12-31 rows at
    N 64-300. From K 1500 at N 128-300: 31x128x1500 2.8x, 24x128x1500
    2.9-3.2x, 20x300x1500 1.8-2.1x, 16x200x1500 1.75-1.9x, 12x300x1500
    1.3-1.4x (at N 64-96 it was level or lost: 20x64x1500 0.85-1.07x,
    24x96x1700 0.96-1.24x). Lost: under 2^21 (9x40x2000 0.82x, 13x30x1500
    0.83x; right after an f32 call 10x64x2000 0.92x), K under 2000 at N 512
    (16x512x1500 0.82-0.99x), N 768-1024 at K 2000-3000 (24x800x3000
    0.63-0.70x, 20x960x3000 0.98x), 8 rows and fewer (noisy, 0.6-3x).
    In review (Emerald Rapids, 14 rounds) N past 256 under K 4000 lost too
    (16x512x2000 0.76x, 20x300x1500 0.83x), and so did 31x1024x8000
    (0.93x) and 31x128x1500 (0.92x), and on a shallower K at 9-31 rows
    (12x256x3000 0.68x, 24x128x1500 0.87x, 10x96x2200 0.86x) and 33-63
    rows (36x200x2000 0.73x, 33x300x2000 0.75x, 45x250x2500 0.80x), right
    after an f32 call at N 512 (16x512x4000 0.83x), and in small calls
    right after K 2000 (256^3 after 24x96x2000 0.67x). So up to 31 rows N
    stops at 256 (N 200 and wider from K 4000) and K starts at 3000; from
    33 rows K starts at 4000.

    33-63 rows from K 1500 too, to N 300, where the second A block is a
    ragged one (in one process: 33x64x3000 2.3x, 40x128x4000 2.0x,
    48x200x8000 2.1x, 56x64x2000 2.9x, 63x300x2000 1.9x, 33x300x3000
    1.3x; in separate processes warm 1.29-2.10x, right after an f32 call
    1.17-2.06x, cold 0.94-1.40x). Wider N won warm (48x512x3000 2.0x,
    63x1024x2000 1.34x) but lost right after an f32 call (40x1024x4000
    0.85x, 63x1024x2000 0.88x, 40x722x1907 0.90x) and cold (48x1024x2000
    0.64x, 63x1024x2000 0.80x). Exactly 32 rows lost under K 4000 (0.5-0.9x:
    the single-block ring route holds), and so did 64 rows and more
    (64x64x1500 0.62x, 96x128x1500 0.60x)."""
    var cores = num_physical_cores()
    if m >= 64:
        # A narrow N over a deep K from 64 rows, below the N = 224 where the
        # wide K split (`_amx_ks_slices`) starts (in one process: 64x64x10000
        # 2.8x, 72x128x6000 2.05x, 96x64x6000 1.68x, 127x64x4000 3.05x,
        # 110x200x6000 1.95x, 200x48x8000 1.89x, 300x128x8000 1.76x,
        # 300x200x4000 1.46x). Under K 4000 it was level or lost (64x64x3000
        # 1.02x, 96x128x3000 0.82x), and from 128 rows at K 4000 it needs
        # N 200 (128x128x4000 1.00x, 300x48x4000 0.78x). From 512 rows it
        # won only at N 200 (512x200x4000 1.45x; 512x48x4000 0.83x,
        # 1024x128x4000 0.88x), which is left out.
        # On Emerald Rapids it wins from 128 rows at K 4000 too, and from 65
        # columns at K 3400: 150 random shapes, in turns with the row or column
        # split, 0.97-2.0x (178x74x7968 2.0x, 340x43x7328 1.74x, 203x89x5053
        # 1.64x, 287x31x3944 1.45x, 246x164x4409 1.28x, 219x35x8896 1.10x).
        # Over a packed B (`packed`) the older limits stay, since the split
        # there read 0.72-1.41x (484x91x4462 0.72x, 229x23x7484 0.77x).
        if m >= 512 or n < 16 or n >= 224:
            return 0
        if packed or _HAS_AMX_FP16_TARGET:
            if k < 4000 or (m >= 128 and n < 200 and k < 8000):
                return 0
        elif k < (3400 if m >= 128 and n > 64 else 4000):
            return 0
        if cores < 2 or ceildiv(k, 32) < 11 * cores:
            return 0
        return cores
    if m < 9 or m == 32 or n < 16 or k < 2000 or m * n * k < (1 << 21):
        return 0
    if m > 32:
        if n > 300 or k < 4000:
            return 0
    elif n > 256 or (n >= 200 and k < 4000) or k < 3000:
        return 0
    # Slices at least 11 steps (352) deep: on a many-core part a shallow
    # slice would leave each worker a few K steps for its fork and partials.
    if cores < 2 or ceildiv(k, 32) < 11 * cores:
        return 0
    return cores


def amx_bf16_ksplit_few[
    dtype: DType
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype], ks: Int, pre: Int = 0):
    """C = A * B over `ks` K slices, one per worker, each swept as one K
    block in pieces with hinted B loads (the geometry of the wide K split
    in `amx_bf16_gemm`). `ks` comes from `amx_few_rows_ks`."""
    var kg = _amx_ks_geometry(a.cols, ks)
    amx_bf16_gemm_geo(
        c, a, b, kg[0], kg[1], 1, ks, _AMX_PIECE_STEPS, 1, ks, 0, pre
    )


def _amx_narrow_pieces(m: Int, n: Int, k: Int) -> Int:
    """The K piece length, in 32-deep steps, for a bf16 product with a narrow
    N, a deep K and more than a few rows; 0 for the other shapes.

    All of the packed B stays in the L2 as one group, and K is swept in
    pieces of 8 steps: the 16 KB of A that a piece holds stay in the L1 for
    every j-tile after the first. One K block without pieces, or 2048-deep K
    blocks, read A from the L2 again for each j-tile, and with a B this narrow
    A is most of the traffic. Emerald Rapids, 4 cores, in one process with the
    geometry before it, 60 random shapes: 1.05-1.47x (4161x153x3227 1.47x,
    2606x132x4230 1.39x, 1555x98x5421 1.35x, 3118x56x7250 1.33x, 686x205x1815
    1.17x, 4604x45x850 1.15x), in loops of separate processes 1.10x; on one
    core 1.2x (45 random shapes). Pieces of 6 or 16 steps were 1-7% slower; from
    5 j-tiles 10 steps were 1-4% faster.
    Out: a wider N at these K (549x503x1407 0.86x, 531x303x859 0.95x), K
    under 1500 with more than two j-tiles (level), K past 6000 on one core
    (592x89x7851 and 1188x92x7794 0.96x), N under 36 (4407x33x6495 1.0x) and few rows
    (128x137x8327 0.38x: the K split's shapes)."""
    var jt = ceildiv(n, 32)
    var l2 = l2_cache_size()
    var l2_eff = l2 if l2 > 0 else 2 * 1024 * 1024
    if n > 208:
        # A wider B, past K 1536, where the geometry has no pieces: under 2048
        # rows up to K 2047, and in 2048-deep K blocks past that (from 2048
        # rows it has pieces up to K 3072). At most 7/8 of the L2 holds it.
        # One core, against the geometry before it, 60 random shapes:
        # 1.0-1.46x, most at 1.15-1.4x (956x237x1813 1.42x, 1957x226x2175
        # 1.46x, 2033x246x3889 1.38x, 772x267x3301 1.27x), 0.96-1.0x while
        # another tenant held half of the core. 4 cores to N = 224:
        # 0.95-1.34x (720x213x3193 1.34x, 1292x213x2798 1.26x, 1822x214x1892
        # 1.21x). Out: N over 384 (one core, 912x471x1821 0.63x, 628x397x1735
        # 0.72x, 323x410x1681 0.70x), more than 9 j-tiles past K 2048
        # (1866x313x2400 0.85x, 1756x302x2679 1.11x), 4 cores from 8 j-tiles
        # (1226x245x3070 0.92x, 480x253x2855 0.88x), and fewer rows (one core
        # 460x222x4000 0.75x, 512x214x3905 0.91x; 4 cores 582x209x1766 0.92x,
        # and 400x215x2500 0.96x, where the columns are split).
        var short = k < 2048
        if (
            k <= 1536 or n > 384 or (m >= 2048 and k <= 3072)
            or m < (256 if short else 513)
            or 8 * jt * ceildiv(k, 32) * 2048 > 7 * l2_eff
        ):
            return 0
        if physical_cores() == 1:
            return 10 if short or (m >= 768 and jt <= 9) else 0
        if n > 224 or (short and m < 768):
            return 0
    elif (
        m < 256 or n < 36 or k < 800 or (n > 64 and k < 1536)
        or 4 * jt * ceildiv(k, 32) * 2048 > 3 * l2_eff
    ):
        return 0
    var workers = num_physical_cores()
    if workers == 1:
        return 0 if k > 6000 else (10 if jt >= 5 else 8)
    # At least two row blocks per worker, as on the 4 cores measured: with one,
    # a worker does better with B in the L1 ring.
    var mb = ceildiv(m, 32)
    if mb < 2 * workers:
        return 0
    # And two j-tiles, or there is nothing to keep A for.
    if not _amx_split_m[DType.bfloat16](m, n, k, workers) and not _amx_rows_own_c(m, n, k, workers):
        var parts = 2 if _amx_split_2d[DType.bfloat16](False, workers, mb, jt, k) else workers
        if ceildiv(jt, parts) < 2:
            return 0
    return 10 if jt >= 5 else 8


def amx_bf16_gemm[
    dtype: DType
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype], pre: Int = 0):
    """C = A * B on the AMX tile units (tdpbf16ps for bf16 and f32, tdpfp16ps
    for f16). Caller guarantees (via the dispatch gate) `amx_shape_ok_for
    [dtype](m, n, k)` and `amx_usable[dtype]()`; on a target that cannot emit
    the tile op for `dtype` this is a no-op and C is left unwritten.

    f32 runs here only under Precision.FAST: A and B are rounded to bf16 (A
    in a pre-pass, B as it packs), the products accumulate in f32, and C
    stays f32, like torch.set_float32_matmul_precision("medium")."""
    if _amx_thin_m(a.rows, b.cols, a.cols):
        # f16 loads the packed B with tileloaddt1 unless B rows are a whole
        # number of 4 KB pages apart (Granite Rapids, 4 cores, in one
        # process: 10x2847x2721 1.25x, 16x2847x2721 1.3x, 16x11008x2048
        # 1.3x, 32x2847x2721 1.27x, 8x3000x3000 1.28x, 12x5000x3000 1.19x,
        # 20x6000x2500 1.22x, 16x4000x4000 1.14x; 10x2048x2048 level, and
        # N = 4096 lost: 16x4096x4096 0.83-0.89x, 10x4096x4096 0.87x).
        var nt = 0
        comptime if dtype == DType.float16:
            if (b.cols * 2) % 4096 != 0:
                nt = 1
        amx_bf16_gemm_geo(c, a, b, _AMX_KC_THIN, _AMX_GROUP_THIN, 64, 0, 0, nt, pre=pre)
        return
    # f16 on AMX-FP16 takes the same pieces and hinted B loads (Granite
    # Rapids, 4 cores: 384^3 1.5x, 128x128x512 1.3x, 2048x2048x1024 1.2x,
    # 512^3 1.2x, 1024^3 1.15x, 2163x524x1433 1.16x; K 2048 shapes level).
    comptime if dtype == DType.bfloat16 or dtype == DType.float16:
        var ks = _amx_ks_slices[dtype](a.rows, b.cols, a.cols)
        if ks > 1:
            var kg = _amx_ks_geometry(a.cols, ks)
            amx_bf16_gemm_geo(
                c, a, b, kg[0], kg[1], 1, 0, _AMX_PIECE_STEPS, 1, ks, 0, pre
            )
            return
        var g = _amx_geometry_bf16(
            a.rows, a.cols, b.cols, dtype == DType.bfloat16, dtype == DType.bfloat16
        )
        var piece = g[3]
        comptime if dtype == DType.bfloat16:
            var short = _amx_narrow_pieces(a.rows, b.cols, a.cols)
            if short > 0:
                amx_bf16_gemm_geo(
                    c, a, b, a.cols, ceildiv(b.cols, 32), 64, 0, short, 1, pre=pre
                )
                return
        # Deep K (K blocks), wide N, bf16: K blocks of one L1 piece of A (16
        # steps), 16 j-tiles a group, hinted B loads; the first j-tile of a
        # block leaves its A tiles in the worker's contiguous block, so each
        # worker streams A once instead of once per group (Emerald Rapids, 4
        # cores: 192x1536x5000 1.19x, 256x2048x8192 1.14x, 300x4096x6000
        # 1.11x, 512x2048x11008 1.09x, 512x4096x4096 1.05x; Granite Rapids
        # 512x4096x4096 1.04-1.09x). From 1024 rows the plain K blocks
        # already reuse each packed B group over many A blocks and this lost
        # (f16 on Granite Rapids: 1024x1280x3200 0.95x, 2048x2048x11008
        # 0.93-0.95x), and so did two K blocks (512x1280x3200 0.97x) and N
        # under 1280 (512x768x8192 0.90-0.96x). f16 takes it too (Granite
        # Rapids, 4 cores: 192x1536x5000 1.33x, 160x1280x3584 1.21x,
        # 256x2048x8192 1.15x, 300x4096x6000 1.15x, 512x2048x11008 1.11x,
        # 512x4096x4096 1.1x), with the small calls after it level.
        if g[0] < a.cols and _amx_kfuse_band(a.rows, b.cols, a.cols):
            amx_bf16_gemm_geo(
                c, a, b, _AMX_KFUSE_KC, _AMX_KFUSE_GROUP, 64, 0, 0, 1, pre=pre
            )
            return
        comptime if dtype == DType.bfloat16:
            if (
                pre == 0
                and _amx_kfuse_one_core(a.rows, b.cols, a.cols)
                and physical_cores() == 1
            ):
                amx_bf16_gemm_geo(
                    c, a, b, _AMX_KFUSE_KC, _AMX_KFUSE_GROUP, 64, 0,
                    _AMX_PIECE_STEPS, 1,
                )
                return
        # On one core, up to 48 rows over a K past 3072: all of K in one
        # block, so the L1 ring (`_amx_ring_steps`, `_amx_tall_tile`) serves
        # these shapes too (Emerald Rapids, single-core build, 24 shapes in
        # loops 1.25x: 18x85x7562 1.8x, 32x68x5121 1.64x, 19x1364x8973 1.6x,
        # 48x128x6000 1.23x, 42x1122x7390 level, 38x469x4010 0.91x).
        comptime if dtype == DType.bfloat16:
            if (
                pre == 0
                and a.rows <= 48
                and g[0] < a.cols
                and physical_cores() == 1
            ):
                amx_bf16_gemm_geo(c, a, b, a.cols, 1, 64)
                return
        var nt = g[4]
        # On one core, bf16 at 49-191 rows with N from 256 and K 800-1099
        # runs faster in L1 pieces of A with plain B
        # loads (Emerald Rapids, single-core build, separate processes:
        # 160x512x900 1.27x, 96x512x1023 1.37x, 191x512x1000 1.22x,
        # 128x384x1000 1.20x, 80x300x1000 1.11x, 69x368x1000 1.10x,
        # 72x1024x1050 1.19x, 56x512x800 1.11x). From K
        # 1100 it read level (69x368x1133 1.00x, 96x512x1152 0.93x), and
        # under 800 it lost (72x512x650 0.91x, 72x256x700 0.96x, 96x512x700
        # 0.96x), as did 33-48 rows, where the tall-tile route holds
        # (48x256x800 0.63x, 16x1024x800 0.69x). On 4 cores it was level.
        if (
            dtype == DType.bfloat16
            and piece == 0
            and a.rows > 48
            and a.rows < 192
            and b.cols >= 256
            and a.cols >= 800
            and a.cols < 1100
            and num_physical_cores() == 1
        ):
            piece = _AMX_PIECE_STEPS
            nt = 1
        var group = g[1]
        # Up to 128 rows from K 1024 the call is bound by packing B, and a
        # group of 3/8 of the L2 next to the B columns it is packed from no
        # longer fits the L2, so take half the group (Granite Rapids, 4
        # cores: 33x722x1907 1.12-1.22x, 64x1000x2040 1.2x, 128x1500x1024
        # 1.1x, 100x1717x1559 1.06-1.1x; K 600 level, 160-240 rows mixed).
        if (
            a.rows <= 128
            and a.cols >= 1024
            and g[0] >= a.cols
            and piece == 0
            and group >= 6
        ):
            group = group // 2
        amx_bf16_gemm_geo(c, a, b, g[0], group, g[2], 0, piece, nt, pre=pre)
        return
    var geo = _amx_geometry(a.cols)
    amx_bf16_gemm_geo(c, a, b, geo[0], geo[1], geo[2], pre=pre)

@no_inline
def _amx_chunk[
    dtype: DType
](
    m: Int, n: Int, k: Int, mblocks: Int, num_workers: Int, num_kblocks: Int,
    ks: Int, split_m: Bool, big_b_warm: Bool,
) -> Int:
    """The `chunk` of `amx_bf16_gemm_geo`'s sweep (see there): 1 for claimed
    chunks, 0 for a static split, -1 for a static split whose workers may
    take the L1 ring of `_amx_ring_steps`."""
    var ring_ok = False
    comptime if dtype == DType.bfloat16 or (dtype == DType.float16 and _HAS_AMX_FP16_TARGET):
        ring_ok = num_workers == 1 or k * n * 2 <= (1 << 20) or big_b_warm
    var static_rows = False
    comptime if dtype == DType.bfloat16 or (dtype == DType.float16 and _HAS_AMX_FP16_TARGET):
        static_rows = ring_ok and (
            (mblocks == num_workers and (m % 32 != 0 or n >= 128))
            or (mblocks < num_workers and m % 32 != 0)
        )
    if split_m and num_kblocks == 1 and num_workers > 1 and ks == 0 and not static_rows:
        return 1
    return -1 if ring_ok else 0



def amx_prepacked_tile_elems(kp: Int) -> Int:
    """Elements from one j-tile to the next in a prepacked B (`PackedB`) of
    padded depth `kp`: the tile's two panels of kp / 2 rows x 32 bf16, each
    with the spare 64-byte row of the pack slots, and from 512 rows a pad
    that puts consecutive tiles an odd multiple of 8 KB apart within the
    128 KB that the L2 sets span. A K block shorter than the tile reads one
    chunk of every tile in its group; at a stride that is a whole number of
    128 KB those chunks all fall into the same L2 sets and evict each other
    (512x4096x4096 at 0.60x of the in-call pack), and at an odd multiple of
    8 KB the tiles of a group spread over the sets, and the second panels
    land in between."""
    var te = kp * 32 + 64
    if kp >= 512:
        te += ((8192 + 16384 - (kp * 64) % 16384) % 16384) // 2
    return te


def amx_bf16_gemm_geo[
    dtype: DType
](
    mut c: Matrix[dtype],
    a: Matrix[dtype],
    b: Matrix[dtype],
    kc_req: Int,
    group_req: Int,
    mbb_req: Int,
    workers_req: Int = 0,
    piece_req: Int = 0,
    nt_req: Int = 0,
    ks_req: Int = 0,
    ks_rows: Int = 0,
    pre: Int = 0,
):
    """`pre` is the address of B prepacked by `PackedB` (B is then read only
    for its shape); 0 packs B in the call.

    `ks_req` > 1 splits K into that many slices, one per worker (or per
    `workers / ks_req` workers, which then split the columns, or the rows
    with `ks_rows` = 1); the other geometry arguments then apply within a
    slice. See `_amx_ks_worker`.

    `amx_bf16_gemm` at an explicit geometry (see `_amx_geometry`): K
    blocks of `kc_req` (rounded up to a multiple of 32, at least 32), groups
    of `group_req` j-tiles, M blocks of `mbb_req` 32-row A blocks, on
    `workers_req` threads (0 or less picks the count from the shape). Public
    so a tuning sweep can A/B geometries in one process.

    `piece_req` > 0 sweeps a single K block in pieces of at most that many
    32-deep steps (see `_amx_geometry_bf16`; storage-dtype tiles only), and
    `nt_req` = 1 loads the packed B with `tileloaddt1`. Both default off,
    which is the kernel as it was before them."""
    if pre != 0:
        _amx_bf16_gemm_geo_pre(
            c, a, b, kc_req, group_req, mbb_req, workers_req, piece_req,
            nt_req, ks_req, ks_rows, pre,
        )
        return
    _amx_bf16_gemm_geo_impl[PRE=False](
        c, a, b, kc_req, group_req, mbb_req, workers_req, piece_req, nt_req,
        ks_req, ks_rows, 0,
    )


def f16_hilo_ok(m: Int, n: Int, k: Int) -> Bool:
    """The f16 shapes `amx_f16_hilo_gemm` takes on a host with AMX-BF16 but
    no AMX-FP16 (the dispatch also needs a warm pool under 2^27). Emerald
    Rapids, 4 cores, separate processes against the f16 routes before it:
    1024^3 1.46-1.62x, 2048^3 1.79x, 1155x604x3263 2.3-2.5x, 483x2783x3962
    2.2x, 182x1849x886 2.1-2.2x, 597x450x140 1.35-1.5x, 1151x211x109
    1.4-1.7x, 512x2048x11008 1.43x; after an f32 call 1.09-1.72x. Out:
    under 64 rows, columns or K (K = 16-58 level or lost, 288x1578x69
    0.90x), under 400 rows below 2^27 (256^3 0.62x, 202x467x194 0.76x,
    384^3 after an f32 call 0.80x), N under 240 past K 300 (112x69x5057
    0.58x, 81x189x564 0.64x: the f16 thin-N routes are faster) unless there
    are 600+ rows over 80+ columns (in one process against the f16 route:
    2391x238x1758 1.75x, 800x150x800 1.79x, 4638x168x2716 1.66x, 2000x96x500
    1.58x, 3000x200x5000 1.55x, 1000x80x4000 1.36x, 600x100x1500 1.14x;
    400x200x2000 0.85x, 500x230x400 0.80x, 3000x64x3000 level). From 500
    rows it also wins at N 160-239 from K 680 (24 random shapes, warm
    1.17-1.60x: 587x214x966 1.60x, 509x193x851 1.56x, 590x212x2300 1.18x;
    after an f32 call 1.15-1.58x; small calls right after 0.82-0.87x);
    K 610-660 lost (540x200x640 0.80x, 573x197x650 0.78x). And A past
    2^24 elements (the split copy of A is 6 bytes per element). Cold calls
    under 2^27 lost (597x450x140 0.73x, 1151x211x109 0.81x).

    Under 400 rows and 2^27, from 2^24 with N from 600 and K 512-1024:
    192x768x512 1.50x (after an f32 call 1.67x), 160x600x700 1.50x, 64x768x1024
    1.5-2.0x, 64x1024x512 1.71x, 80x1024x1024 1.43x, 200x600x1000 1.27x,
    128x1024x512 1.21-1.39x. With N under 600 or K past 1024 it lost there
    (128x256x2048 0.74x, 96x512x2048 0.79x, 200x300x800 0.82x).

    Also under 2^27 from 128 rows with N from 450 and K 1200-1600, separate
    processes: 146x544x1536 1.19x, 138x581x1521 1.18x, 174x476x1484 1.16x,
    157x587x1427 1.15x, 134x506x1579 1.14x, 140x485x1370 1.10x (after an f32
    call 1.03-1.23x, cold level). Under K 1200 it read level or lost
    (225x473x1062 0.97x, 350x480x1030 0.99x, 160x497x1162 1.00x), and so did
    N under 450 (220x365x1307 0.90x in one process).

    From 150 rows at N 300-599 and K 600-1400 (under 300 rows or N under
    450): 50 random shapes, warm 1.0-2.0x (221x371x985 2.01x, 214x481x677
    1.65x, 280x500x758 1.52x, 230x328x1085 1.16x), after an f32 call
    1.17-2.0x, cold level; 128^3 right after 0.80-0.82x. 300+ rows at N
    450+ were level.
    """
    return (
        m >= 64 and n >= 64 and k >= 64
        and (
            (m >= 400 and m * n * k >= (1 << 22))
            or m * n * k >= (1 << 27)
            or (n >= 600 and 512 <= k <= 1024 and m * n * k >= (1 << 24))
            or (m >= 128 and n >= 450 and 1200 <= k <= 1600 and m * n * k >= (1 << 24))
            or (m >= 150 and 300 <= n < 600 and 600 <= k <= 1400 and (m < 300 or n < 450) and m * n * k >= (1 << 24))
        )
        and m * k <= (1 << 24)
        and not (n < 240 and k > 300 and (m < (500 if n >= 160 and k >= 680 else 600) or n < 80))
    )


def amx_f16_hilo_gemm(
    mut c: Matrix[DType.float16], a: Matrix[DType.float16], b: Matrix[DType.float16],
    workers: Int = 0,
):
    """f16 C = A * B on bf16 AMX tiles, for a target with AMX-BF16 but no
    AMX-FP16. Every f16 x is hi + lo exactly, hi = x truncated to 8
    significant bits and lo = x - hi (at most 3 significant bits): both are
    exact in bf16. So A*B = Ah*Bh + Al*Bh + Ah*Bl + Al*Bl, and the sweep
    runs one bf16 product over three copies of K, [Ah, Al, Ah] x [Bh; Bh;
    Bl], accumulated in f32; the dropped Al*Bl is under 2^-16 of each
    product, far below the f16 rounding of C. A and B are split as they are
    converted and packed (`_amx_convert_block`, `_pack_vnni_group_hilo`),
    with inf/NaN kept only in the hi*hi term so that inf times a value
    whose low part is 0 stays inf."""
    var g = _amx_geometry(3 * 32 * ceildiv(a.cols, 32))
    amx_bf16_gemm_geo(c, a, b, g[0], g[1], g[2], workers)


@no_inline
def _amx_bf16_gemm_geo_pre[
    dtype: DType
](
    mut c: Matrix[dtype],
    a: Matrix[dtype],
    b: Matrix[dtype],
    kc_req: Int,
    group_req: Int,
    mbb_req: Int,
    workers_req: Int,
    piece_req: Int,
    nt_req: Int,
    ks_req: Int,
    ks_rows: Int,
    pre: Int,
):
    """`amx_bf16_gemm_geo` over a prepacked B. A function of its own, so
    the prepacked sweeps stay out of the plain call's code: with them inline
    in the plain entry, cold plain calls on the few-row and K split routes
    ran 0.90-0.93x (Emerald Rapids, one call per 20 ms)."""
    _amx_bf16_gemm_geo_impl[PRE=True](
        c, a, b, kc_req, group_req, mbb_req, workers_req, piece_req, nt_req,
        ks_req, ks_rows, pre,
    )


def _hilo_split_a[
    dtype: DType, a_org: ImmOrigin, d_org: MutOrigin
](
    a: Tile[dtype, a_org],
    a3: Pointer[BFloat16, d_org],
    k3: Int,
    mrows: Int,
    num_workers: Int,
):
    """Write the virtual A of `amx_f16_hilo_gemm` once per call: rows of k3
    = 3 * kp0 bf16 holding hi(A), lo(A) and hi(A) with inf/NaN as 0, each
    padded with zeros to kp0 columns, and zero rows from A's last to
    `mrows`. The rows are split over the workers."""
    var m = a.rows
    var k = a.cols
    var kp0 = k3 // 3
    var lane = SIMD[DType.int32, 16]()
    comptime for e in range(16):
        lane[e] = Int32(e)

    def part(w: Int) {imm a, imm a3, imm k3, imm mrows, imm num_workers, imm m, imm k, imm kp0, imm lane}:
        var r0 = (w * mrows) // num_workers
        var r1 = ((w + 1) * mrows) // num_workers
        for r in range(r0, r1):
            var d = a3 + r * k3
            if r >= m:
                unsafe_memset_zero(d, k3)
                continue
            var src = a.addr(r, 0)
            for q in range(0, kp0, 32):
                var left = k - q
                var v: SIMD[dtype, 32]
                if left >= 32:
                    v = (src + q).unsafe_load[width=32]()
                else:
                    var m_lo = lane.lt(SIMD[DType.int32, 16](Int32(left)))
                    var m_hi = lane.lt(SIMD[DType.int32, 16](Int32(left - 16)))
                    var lo = masked_load[16](src + q, m_lo, SIMD[dtype, 16](0))
                    var hi = masked_load[16](src + q + 16, m_hi, SIMD[dtype, 16](0))
                    v = lo.join(hi)
                var w = rebind[SIMD[DType.float16, 32]](v)
                (d + q).unsafe_store(offset=0, val=_hilo_part[0, 32](w))
                (d + kp0 + q).unsafe_store(offset=0, val=_hilo_part[1, 32](w))
                (d + 2 * kp0 + q).unsafe_store(offset=0, val=_hilo_part[2, 32](w))

    fork_join(part, num_workers)


@always_inline
def _amx_bf16_gemm_geo_impl[
    dtype: DType, PRE: Bool
](
    mut c: Matrix[dtype],
    a: Matrix[dtype],
    b: Matrix[dtype],
    kc_req: Int,
    group_req: Int,
    mbb_req: Int,
    workers_req: Int,
    piece_req: Int,
    nt_req: Int,
    ks_req: Int,
    ks_rows: Int,
    pre: Int,
):
    """The body of `amx_bf16_gemm_geo`; with PRE, `pre` is the prepacked B."""

    comptime assert (
        dtype == DType.bfloat16 or dtype == DType.float16 or dtype == DType.float32
    ), "AMX kernel is bf16/f16 (and f32 rounded to bf16) only"
    comptime TDT = _amx_tile_dtype[dtype]()
    # On a target without the amx-tile (or, for f16, amx-fp16) feature the
    # intrinsics below cannot be instruction-selected; `amx_usable` is
    # comptime-False there, so this body is unreachable and can compile to
    # nothing.
    comptime if not CompilationTarget.has_intel_amx():
        return

    var c_view = c.noalias_view()
    var a_view = a.noalias_view()
    var b_view = b.noalias_view()
    var m = a_view.rows
    var n = c_view.cols
    var k = a_view.cols
    # f16 on bf16 tiles runs the exact hi/lo split (`amx_f16_hilo_gemm`):
    # three padded copies of K.
    comptime if dtype == DType.float16 and TDT == DType.bfloat16:
        k = 3 * 32 * ceildiv(k, 32)
    comptime if PRE:
        # The prepacked B: per j-tile one VNNI tile over the whole padded K,
        # `cols` elements apart, 16 elements per K row (see `PackedB`).
        var kp_all = 32 * ceildiv(k, 32)
        b_view = Tile(
            Pointer[Scalar[dtype], MutUntrackedOrigin](unsafe_from_address=pre).as_imm()
            .unsafe_origin_cast[origin_of(b.data)](),
            kp_all, amx_prepacked_tile_elems(kp_all), 16,
        )

    var num_j_tiles = ceildiv(n, 32)
    var num_workers = workers_req
    if num_workers <= 0:
        num_workers = _amx_workers[TDT](m, n, k)
    var split_m = num_workers > 1 and (
        _amx_split_m[TDT](m, n, k, num_workers) or _amx_split_m_short[dtype](m, n, k, num_workers)
    )
    # The K split: `ks` slices, each swept by `parts` workers.
    var ks = 0
    comptime if TDT == dtype:
        if (
            ks_req > 1 and num_workers % ks_req == 0 and n >= 16
            and ceildiv(k, 32) >= ks_req
        ):
            ks = ks_req
    var parts = num_workers // ks if ks > 0 else num_workers
    if ks > 0:
        split_m = ks_rows == 1 and parts > 1
    # Tall M, shallow K, all of B packed within 5/8 of the L2: split the rows
    # and let every worker pack the whole B as one group (see
    # `_amx_rows_own_c`).
    var rows_own_c = False
    comptime if TDT == dtype:
        rows_own_c = (
            num_workers > 1 and _amx_rows_own_c(m, n, k, num_workers)
        )
    if ks > 0:
        rows_own_c = False
    if rows_own_c:
        split_m = True
    # Prefetch the C lines of a block for write once C is too big to stay in
    # the L2s between calls.
    var pf_c = m * n * size_of[Scalar[dtype]]() >= (1 << 20)
    # A shallow K leaves no K sweep to hide the C lines' arrival behind, and
    # when a C row is not a whole number of lines every 64-byte row store
    # straddles two of them. From 128 KB of C (past the L1) the prefetch
    # then pays: 653x238x84 1.11-1.24x, 597x450x140 1.05-1.08x, 600x494x120
    # 1.09x, 333x333x130 1.05x on a 4-core Granite Rapids. With whole-line
    # rows it lost (1024x256x64 0.94x, 256x256x96 0.92x), and past K 160 too
    # (sq300 0.95x).
    comptime if dtype == DType.bfloat16 or dtype == DType.float16:
        if (
            k <= 160
            and (n * 2) % 64 != 0
            and m * n * 2 >= (1 << 17)
        ):
            pf_c = True
    var per = num_j_tiles if split_m else ceildiv(num_j_tiles, parts)
    # K rounded up to whole 32-deep steps: the K blocks and the packed B
    # cover the padded depth, and the one partial step (k % 32 columns) reads
    # A from a zero-padded copy.
    var kp = 32 * ceildiv(k, 32)
    # f32 rounds each A block to bf16 as the sweep reaches it, into a
    # per-worker block padded to 32 rows and whole 32-deep K steps, so it
    # needs neither the padded A tail nor the K tail.
    comptime CONVERT_A = TDT != dtype
    var k_rem = 0 if CONVERT_A else k % 32
    # Under the K split the K blocks are per slice: size them for the
    # longest slice.
    var kp_blk = 32 * ceildiv(ceildiv(k, 32), ks) if ks > 0 else kp
    var kc_len = min(32 * max(1, ceildiv(kc_req, 32)), kp_blk)
    var num_kblocks = ceildiv(kp_blk, kc_len)
    # A in 32-row blocks. A partial last block (m % 32 rows) is copied once
    # into a zero-padded block that every worker reads.
    var mblocks = ceildiv(m, 32)
    var m_rem = 0 if CONVERT_A else m % 32
    if ks == 0 and _amx_split_2d[dtype](split_m, num_workers, mblocks, num_j_tiles, k):
        per = ceildiv(num_j_tiles, 2)
    elif ks == 0 and _amx_low_2d[dtype](split_m, num_workers, mblocks, num_j_tiles, k):
        # The only pool_is_warm() ask for these sizes (the dispatch asks
        # only below 2^22, and the B past 1 MB asks below never meet this
        # grid). The workers read the choice back from `per`.
        if pool_is_warm():
            per = ceildiv(num_j_tiles, 2)
    # A tile row is 64 bytes, and when the rows of A do not start on cache
    # lines (K not a multiple of 32, or A itself unaligned) every row of
    # every tile load straddles two lines: a K step took 84 ns at the
    # 249x4791x3185 stride against 46 ns line-aligned, and 38-50 ns against
    # 30-36 ns with the block in the L1 (K = 282 and 408).
    var group = per if rows_own_c else max(1, min(group_req, per))
    # bf16: when the L2 budget splits a worker's j-tiles into two groups
    # and all of them still fit next to A (packed B at most 1 MB, with A at
    # most 2 MB), one group: A streams through the K sweep once in place of
    # twice. Emerald Rapids, 4 cores, separate processes: 240x750x2167
    # 1.14x, 202x700x2500 1.11x, 160x750x2167 1.09x, 202x750x2167 1.05-1.08x,
    # 224x736x2167 1.05x, 202x800x2167 and 256x750x2167 level; cold level.
    # Past the fit it lost (in one process 202x1000x2167 0.93x,
    # 240x1717x1559 0.91x), and under 160 rows too (warm 128x722x1907
    # 0.89-0.94x, in review). f16 on AMX-FP16 takes it too (Granite Rapids
    # build, separate processes: warm 240x750x2167 1.13x, 202x700x2500
    # 1.13x, 202x750x2167 1.10x, 160x750x2167 1.06x; after an f32 call
    # 1.10-1.20x; cold level).
    comptime if dtype == DType.bfloat16 or (dtype == DType.float16 and _HAS_AMX_FP16_TARGET):
        if (
            not rows_own_c and num_kblocks == 1 and group < per and m >= 160
            and ceildiv(per, group) == 2
            and per * kc_len * 64 <= (1 << 20)
            and per * kc_len * 64 + m * k * 2 <= (2 << 20)
        ):
            group = per
    var a_split = False
    comptime if not CONVERT_A:
        a_split = (
            (a_view.stride * size_of[Scalar[dtype]]()) % 32 != 0
            or Int(a_view.ptr) % 64 != 0
        )
    # With at least `_AMX_PACK_A_MIN_TILES` j-tiles in a group, each worker
    # copies the 32-row A block it is about to sweep into line-aligned rows
    # of its own, once per group and K block (the same per-worker block the
    # f32 path rounds into), and the sweep then needs neither padded tail.
    # The copy costs about one to two K steps per K step copied and every
    # j-tile of the group gets it back, so it needs a big group; with fewer
    # j-tiles it lost (0.72-0.91x at 4-6 j-tiles). A block of at most 16
    # rows gave back 5% (16x4096x4001), and past K 1024 the copy read level
    # or lost (256x2000x1100 0.87x in review).
    var pack_a = False
    # The prefetch-free pack past 1 MB of B (see `_pack_vnni_group`) at
    # most 256 rows, bf16 only, and only while the pool is warm: cold, B
    # comes from memory and the prefetches pay off (review, one call per 20
    # ms: 48x1024x1024 0.87-0.94x, 96x1024x1024 0.89-0.95x). The ask comes
    # last, only from 2^23, where no earlier gate of the call has asked.
    # One pool_is_warm() ask for both uses of a warm pool past 1 MB of B:
    # this pack and the L1 ring (see `_amx_chunk`). A second ask in the
    # same call would find the pool warm because of the first.
    var big_b_warm = False
    var few_big = False
    # f16 on AMX-FP16 takes the L1 ring past 1 MB of B too, at most 256
    # rows and only while the pool is warm (a peek: the ask itself counts as
    # activity). Granite Rapids build, 4 cores, separate processes against
    # the f16 routes: warm 32x1536x1536 1.74-2.97x, 31x200x3000 1.50x,
    # 30x700x3000 1.37-1.52x, 20x500x2000 1.48x, 16x1024x1024 1.39x,
    # 48x1024x1024 1.30x; after an f32 call 0.96-1.74x. Asking from any
    # row count with more than one worker, as bf16 does, lost 1024^3
    # (0.89x); the other bf16 uses of a warm big B stay bf16-only.
    comptime if dtype == DType.float16 and _HAS_AMX_FP16_TARGET:
        if k * n * 2 > (1 << 20) and m <= 256 and m * n * k >= (1 << 23):
            big_b_warm = pool_warm_peek()
    comptime if dtype == DType.bfloat16:
        var few_cand = m <= 256 and m * n * k >= (1 << 23)
        if k * n * 2 > (1 << 20) and (few_cand or num_workers > 1):
            big_b_warm = pool_is_warm()
        few_big = few_cand and k * n * 2 > (1 << 20) and big_b_warm
        # The tail-row route (see `_amx_sweep_worker`) also wants a warm
        # pool under 1 MB of B, where nothing above has asked.
        if (
            few_cand and k * n * 2 <= (1 << 20) and m > 32
            and m % 32 >= 1 and m % 32 <= 2 and k >= 768
        ):
            few_big = pool_is_warm()
    comptime if dtype == DType.bfloat16 or dtype == DType.float16:
        pack_a = (
            a_split
            and group >= _AMX_PACK_A_MIN_TILES
            and m > 16
            and k <= _AMX_PACK_A_MAX_K
        )
    # K pieces (single K block, tiles in the storage dtype): `np` pieces of
    # at most `piece_req` steps; the first j-tile of each piece leaves the
    # A tiles it loaded in the worker's contiguous block, which stands in
    # for the line-aligned copy of `pack_a`.
    var np = 1
    comptime if not CONVERT_A:
        # A group of one j-tile has no second j-tile to read the copy
        # (1024x32x1024 0.93x in pieces, 1024x64x1024 1.11x).
        # f16 on a narrow B split by N takes the pieces only when C rows are
        # not whole lines and each worker sweeps at least 4 j-tiles. With
        # whole-line rows and few j-tiles per worker they lost (Granite
        # Rapids, 4 cores: 256x384x1000 0.93x, 1024x640x1100 0.93x,
        # 768x512x1400 0.95x, and 512x200x1500 0.92x at 2 j-tiles each),
        # while ragged rows won (2163x524x1433 1.20x, 845x459x1159 1.13x,
        # 600x600x1500 1.10x, 1024x700x1024 1.07x), and so did the M split
        # (4096x512x1024 1.30x, 1000x300x1300 1.51x) and N past 1024.
        var f16_ok = True
        comptime if TDT == DType.float16:
            f16_ok = ks > 0 or split_m or n > 1024 or (n % 32 != 0 and per >= 4)
        if piece_req > 0 and num_kblocks == 1 and group >= 2 and f16_ok:
            np = ceildiv(kc_len // 32, piece_req)
    var pieces = np > 1
    if pieces:
        pack_a = False
        # Even groups: a ragged last group (1024x4096x1536, 32 j-tiles per
        # worker in groups of 10, 10, 10, 2) ran 0.92x of the old kernel;
        # four groups of 8 are level or better.
        if not rows_own_c:
            group = ceildiv(per, ceildiv(per, group))
    if pack_a:
        m_rem = 0
        k_rem = 0
    # Pack 8 j-tiles (16 panels) at a time when the group is the whole B.
    var pack_sub = 8 if rows_own_c else group
    # With a single K block the accumulators never leave the registers, so
    # the M block only sizes the scratch: keep it at one A block.
    var mbb = max(1, min(mbb_req, mblocks)) if num_kblocks > 1 else 1

    # Per worker: one K block of a group of VNNI-packed j-tiles (each two
    # 16-column panels of kc/2 rows x 32 bf16), the f32 accumulator tiles of
    # one M block x group (a 2x2 grid of 1 KB tiles per 32x32 C block), and a
    # 32x32 block for the padded K tail. Shared: the padded last A block.
    # The scratch comes from the reusable workspace: a fresh allocation this
    # size page-faults on every call.
    # A j-tile's two packed panels, each with one spare 64-byte row behind
    # it. Without the spare row a panel is kc x 32 bytes, a whole number of
    # 4 KB pages whenever kc is a multiple of 128, and then every panel of
    # the group starts at the same offset within a page: the pack writes one
    # row of each panel in turn, 16 or more store streams into one L1 set
    # (12 ways), and a K step's two B tiles share their sets too. The spare
    # row puts panel p at p x (kc / 2 + 1) lines, an odd count, so the
    # panels' rows land in different sets (1-core Emerald Rapids: sq256
    # +8-10%, 69x368x1133 +12%, 332x8180x58 +11%).
    var tile_elems = kc_len * 32 + 64
    # The last 4 KB of each worker's slot hold the ring of `_amx_ring_steps`.
    var bp_per_worker = group * tile_elems + 2048
    # Each worker packs into its own 2 MB slot of the workspace whatever the
    # call needs, so that from call to call a worker writes the lines it
    # wrote last time, which sit in its own L2. With slots sized per call, a
    # call after one with larger slots (a row split packs all of B per
    # worker) had its workers write lines that another core held modified:
    # Granite Rapids, 4 cores, f16 300x1000x288 right after 845x459x1159
    # 0.83-0.93x on the row split, 1.04x with fixed slots; 128x128x512 right
    # after 512x2048x4096 0.85x, 0.98x.
    if num_workers > 1:
        bp_per_worker = max(bp_per_worker, 1 << 20)
    var sc_per_worker = mbb * group * 1024
    # The padded tail of A (its last m % 32 rows): with the M split only the
    # worker of the last block reads it, but off the M split (the N or 2D
    # split) every worker of the last row block does. Padded once on the
    # calling core, each of them then fetched it from that core's cache: on
    # a 4-core Emerald Rapids 69x368x1133 ran 30 us against 21 us for
    # 64x368x1133 and 27 us for 96x368x1133. So off the M split each of
    # those workers pads a copy of its own.
    var tail_own = m_rem > 0 and not split_m and num_workers > 1 and ks == 0
    var mt_elems = 32 * kp if m_rem > 0 else 0
    if tail_own:
        mt_elems *= num_workers
    # K split: a padded A tail per worker, of its own slice, and one f32
    # partial of C per slice, padded to whole 32x32 blocks. The extra 16
    # columns keep the rows of a partial off a common 4 KB offset.
    if ks > 0:
        mt_elems = num_workers * 32 * kp_blk if m_rem > 0 else 0
    var ks_stride = 32 * num_j_tiles
    if (ks_stride * 4) % 4096 == 0:
        ks_stride += 16
    var ks_bytes = ks * 32 * mblocks * ks_stride * 4
    var kfuse = False
    comptime if not CONVERT_A:
        kfuse = (
            num_kblocks > 1
            and nt_req == 1
            and kc_len <= 32 * _AMX_KFUSE_MAX_STEPS
            and group >= 2
        )
    if kfuse:
        pack_sub = min(group, 8)
    var ac_per_worker = 32 * kc_len if (CONVERT_A or pack_a or pieces or kfuse) else 0
    # f16: like the pack slots, each worker's f32 accumulator scratch and A
    # block copy keep their place from call to call (at least 32K elements
    # per worker, with the padded A tail moved behind them, so its size does
    # not shift them). Sized per call, a call after one with smaller slots
    # found its scratch lines last written by another core: on a 4-core
    # Granite Rapids (AMX-FP16) f16 sq256 ran 1.4-1.5x and box512 1.2-1.4x
    # in the 40-shape grid sequence, sq320 1.06-1.1x, the rest level. On an
    # Emerald Rapids bf16 gained nothing and read 0.93-0.96x on sq256, sq320,
    # box512 and 332x8180x58, so bf16 keeps sizing them per call.
    var fixed_sc = False
    comptime if dtype == DType.float16:
        fixed_sc = num_workers > 1
    if fixed_sc:
        sc_per_worker = max(sc_per_worker, 1 << 15)
        ac_per_worker = max(ac_per_worker, 1 << 15)
    # Split by rows with one K block, the workers claim their work in
    # chunks of (A block, j-tile) units through one atomic cursor per worker
    # and group, and take from the other workers' cursors once their own
    # range is done (see `_amx_sweep`). `chunk` is the units per claim, 0
    # or -1 when the split is static (-1: a worker may take the L1 ring).
    var ngroups = ceildiv(per, group)
    var chunk = 0
    # bf16 with as many row blocks as workers, or fewer with a ragged last
    # one, keeps the static split while the pool is warm: each worker then
    # holds at most one block, which takes the L1 ring of `_amx_ring_steps`,
    # and the claims bought nothing back (in one process, static over
    # claimed: 90x64x700 2.6x, 72x64x1000 2.0x, 80x48x2000 1.8x,
    # 120x100x2000 1.7x, 100x200x1000 1.4x, 110x150x600 1.4x, 72x40x3000
    # 1.35x, 128x200x1000 1.14x, 128x48x1000 1.1x; 128x128x512, 128x96x4000,
    # 96x128x512 level). With fewer whole blocks than workers the claims let
    # the idle worker help (96x64x512 0.91-0.93x static), and whole blocks
    # on a narrow N lost cold (128x48x1000 0.92x).
    # The ring reads B in place without prefetches, which a cold call (B
    # coming from memory) pays for: one call per 20 ms read 32x1536x1536
    # 0.79x, 16x1024x1024 0.86-0.93x, 33x1024x1024 0.83x in review. So on
    # more than one worker with a B past 1 MB it runs only while the pool is
    # warm (cold 32x1536x1536 0.94-0.98x then); a smaller B held up cold
    # (72x64x1000 1.07x, 120x100x2000 1.2x). `chunk` = -1 marks a static
    # split that may take it.
    chunk = _amx_chunk[dtype](
        m, n, k, mblocks, num_workers, num_kblocks, ks, split_m, big_b_warm
    )
    # With claimed chunks any worker may take units of the last A block:
    # each pads its own copy when it first does.
    if m_rem > 0 and split_m and chunk > 0:
        tail_own = True
        mt_elems = num_workers * 32 * kp
    var ctr_bytes = 64 * (num_workers * ngroups + 1) if chunk > 0 else 0
    var body_bytes = (
        num_workers * (2 * bp_per_worker + 4 * sc_per_worker + 2 * 1024)
        + 2 * mt_elems
        + 2 * num_workers * ac_per_worker
    )
    body_bytes = (body_bytes + 63) & ~63
    # The partials sit 2 MB past the rest: right behind it, they covered the
    # accumulator scratch of the next small call, whose workers then read
    # lines that the worker of slice 0 wrote (f16 300x1000x288 right after
    # 334x384x6690 0.82-0.85x).
    # The workspace must cover that 2 MB gap as well: sized as body plus
    # partials alone, the partials ran up to 2 MB past its end and wrote
    # over the caller's A or B (Emerald Rapids, bf16 334x384x6690).
    var ks_off = body_bytes + ((2 << 20) if ks > 0 else 0)
    body_bytes = ks_off + ks_bytes
    # The split A of `amx_f16_hilo_gemm`, 2 MB past the rest (as the
    # partials above).
    var a3_off = 0
    comptime if dtype == DType.float16 and TDT == DType.bfloat16:
        a3_off = body_bytes + (2 << 20)
        body_bytes = a3_off + ((32 * mblocks * k * 2 + 63) & ~63)
    # Pieces and hinted-load sweeps take the huge-page workspace; the plain
    # sweep keeps the ordinary one (see `Scratch`). The deep-K route keeps
    # the ordinary one too: on the huge one the next small call found its
    # own buffers cold (Emerald Rapids, bf16 256x256x256 after
    # 512x4096x4096 0.74-0.90x, 192x192x192 after it 0.79-0.91x; on the
    # ordinary one level), while the route itself kept most of its gain.
    # The K split takes the huge one (in the ordinary one 334x384x6690 f16
    # ran 1.13x instead of 1.3x, 4096x512x5000 1.03x instead of 1.25x), with
    # its partials 2 MB past the rest (see above).
    var ks_skip = 0
    var scratch = Scratch(
        ks_skip + body_bytes + ctr_bytes,
        huge=pieces or (nt_req == 1 and num_kblocks == 1) or ks > 0,
    )
    var sbase = scratch.ptr + ks_skip
    var ks_c = (sbase + ks_off).unsafe_bitcast[Float32]()
    var bp_buf = sbase.unsafe_bitcast[Scalar[TDT]]()
    var kt_buf = bp_buf + num_workers * bp_per_worker
    var mt_buf = kt_buf + num_workers * 1024
    var sc_buf = (mt_buf + mt_elems).unsafe_bitcast[Float32]()
    var ac_buf = (sc_buf + num_workers * sc_per_worker).unsafe_bitcast[Scalar[TDT]]()
    if fixed_sc:
        sc_buf = (kt_buf + num_workers * 1024).unsafe_bitcast[Float32]()
        ac_buf = (sc_buf + num_workers * sc_per_worker).unsafe_bitcast[Scalar[TDT]]()
        mt_buf = (ac_buf + num_workers * ac_per_worker).unsafe_bitcast[Scalar[TDT]]()
    # Split by rows, only the worker that owns the last block reads the
    # padded copy, so it pads it itself while the others start; otherwise
    # every worker needs it before its first row block.
    # With claimed chunks any worker may reach the last block first, so the
    # caller pads it.
    var pad_in_worker = (split_m and chunk <= 0) or tail_own
    var ctr = (sbase + ((body_bytes + 63) & ~63)).unsafe_bitcast[Int64]()
    for w in range(num_workers if chunk > 0 else 0):
        for gi in range(ngroups):
            var tiles_gi = min(group, num_j_tiles - gi * group)
            var lo = ((w * mblocks) // num_workers) * tiles_gi
            var hi = (((w + 1) * mblocks) // num_workers) * tiles_gi
            ctr[(w * ngroups + gi) * 8] = Int64((hi << 32) | lo)
    var ctr_a = ctr.unsafe_bitcast[Atomic[Int64]]()
    comptime if dtype == DType.float16 and TDT == DType.bfloat16:
        # The exact f16 split: A split once into a bf16 copy that the sweep
        # reads as a plain bf16 A; B split as it packs.
        var a3 = (sbase + a3_off).unsafe_bitcast[Scalar[TDT]]()
        _hilo_split_a(a_view, a3.unsafe_bitcast[BFloat16](), k, 32 * mblocks, num_workers)
        _amx_sweep[PRE=PRE](
            c_view,
            Tile(a3.as_imm(), m, k, k),
            b_view, a_view, ac_buf, bp_buf, kt_buf, mt_buf, sc_buf,
            pad_in_worker, m, n, k,
            kp, 0, 0, num_j_tiles, per, split_m, num_workers, group,
            mbb, mblocks, kc_len, num_kblocks, tile_elems, bp_per_worker,
            sc_per_worker, pf_c, pack_sub, False, False, ctr_a, ngroups, chunk,
            1, nt_req == 1, 0, 0, ks_c, 0,
        )
    elif CONVERT_A:
        # a_view is never read for tiles here (the blocks come from ac_buf);
        # the bitcast view only gives the sweep its tile-dtype type.
        _amx_sweep[CONVERT_A=True](
            c_view,
            Tile(ac_buf.as_imm(), 0, kc_len, kc_len),
            b_view, a_view, ac_buf, bp_buf, kt_buf, mt_buf, sc_buf,
            pad_in_worker, m, n, k,
            kp, k_rem, m_rem, num_j_tiles, per, split_m, num_workers, group,
            mbb, mblocks, kc_len, num_kblocks, tile_elems, bp_per_worker,
            sc_per_worker, pf_c, pack_sub, False, False, ctr_a, ngroups, chunk,
            1, nt_req == 1, 0, 0, ks_c, 0,
        )
    else:
        # TDT is dtype here; the bitcasts only restate that for the parser.
        var bp_d = bp_buf.unsafe_bitcast[Scalar[dtype]]()
        var kt_d = kt_buf.unsafe_bitcast[Scalar[dtype]]()
        var mt_d = mt_buf.unsafe_bitcast[Scalar[dtype]]()
        if m_rem > 0 and not pad_in_worker and ks == 0:
            _amx_pad_a_tail(a_view, mt_d, kp)
        # Mode 2: K pieces; 1: tileloaddt1 for B over a single K block;
        # 0: the plain sweep.
        var mode = 2 if pieces else (1 if (nt_req == 1 and num_kblocks == 1) else 0)
        if ks > 0:
            # The slices, then the sum of their partials.
            comptime if PRE:
                _amx_sweep[PRE=True](
                    c_view, a_view, b_view, b_view,
                    ac_buf.unsafe_bitcast[Scalar[dtype]](), bp_d, kt_d, mt_d, sc_buf,
                    pad_in_worker, m, n, k, kp, k_rem, m_rem, num_j_tiles, per,
                    split_m, num_workers, group, mbb, mblocks, kc_len, num_kblocks,
                    tile_elems, bp_per_worker, sc_per_worker, pf_c, pack_sub, pack_a, few_big,
                    ctr_a, ngroups, chunk, np, mode == 1 or ((pieces or kfuse) and nt_req == 1),
                    mode + 3, ks, ks_c, ks_stride,
                )
            else:
                _amx_sweep(
                    c_view, a_view, b_view, b_view,
                    ac_buf.unsafe_bitcast[Scalar[dtype]](), bp_d, kt_d, mt_d, sc_buf,
                    pad_in_worker, m, n, k, kp, k_rem, m_rem, num_j_tiles, per,
                    split_m, num_workers, group, mbb, mblocks, kc_len, num_kblocks,
                    tile_elems, bp_per_worker, sc_per_worker, pf_c, pack_sub, pack_a, few_big,
                    ctr_a, ngroups, chunk, np, mode == 1 or ((pieces or kfuse) and nt_req == 1),
                    mode + 3, ks, ks_c, ks_stride,
                )
            _amx_sweep(
                c_view, a_view, b_view, b_view,
                ac_buf.unsafe_bitcast[Scalar[dtype]](), bp_d, kt_d, mt_d, sc_buf,
                pad_in_worker, m, n, k, kp, k_rem, m_rem, num_j_tiles, per,
                split_m, num_workers, group, mbb, mblocks, kc_len, num_kblocks,
                tile_elems, bp_per_worker, sc_per_worker, pf_c, pack_sub, pack_a, few_big,
                ctr_a, ngroups, chunk, np, False, 6, ks, ks_c, ks_stride,
            )
        else:
            comptime if PRE:
                _amx_sweep[PRE=True](
                    c_view, a_view, b_view, b_view,
                    ac_buf.unsafe_bitcast[Scalar[dtype]](), bp_d, kt_d, mt_d, sc_buf,
                    pad_in_worker, m, n, k, kp, k_rem, m_rem, num_j_tiles, per,
                    split_m, num_workers, group, mbb, mblocks, kc_len, num_kblocks,
                    tile_elems, bp_per_worker, sc_per_worker, pf_c, pack_sub, pack_a, few_big,
                    ctr_a, ngroups, chunk, np, mode == 1 or ((pieces or kfuse) and nt_req == 1),
                    mode, 0, ks_c, 0,
                )
            else:
                _amx_sweep(
                    c_view, a_view, b_view, b_view,
                    ac_buf.unsafe_bitcast[Scalar[dtype]](), bp_d, kt_d, mt_d, sc_buf,
                    pad_in_worker, m, n, k, kp, k_rem, m_rem, num_j_tiles, per,
                    split_m, num_workers, group, mbb, mblocks, kc_len, num_kblocks,
                    tile_elems, bp_per_worker, sc_per_worker, pf_c, pack_sub, pack_a, few_big,
                    ctr_a, ngroups, chunk, np, mode == 1 or ((pieces or kfuse) and nt_req == 1),
                    mode, 0, ks_c, 0,
                )
    scratch.release()
    # Only calls past 2^21, the smallest the recency rule threads: the
    # stamp (a global lookup and a clock read) cost tiny serial calls ~10%
    # (133x71x30 0.90x).
    if m * n * k > (1 << 21) or num_workers > 1:
        amx_threads_done(num_workers)


@no_inline
def _amx_sweep_worker_rag[
    dtype: DType,
    tdt: DType,
    c_org: MutOrigin,
    a_org: ImmOrigin,
    b_org: ImmOrigin,
    s_org: ImmOrigin,
    //,
    CONVERT_A: Bool = False,
    NT: Bool = False,
    PIECES: Bool = False,
    KS: Bool = False,
    PRE: Bool = False,
](
    c_view: Tile[dtype, c_org],
    a_view: Tile[tdt, a_org],
    b_view: Tile[dtype, b_org],
    a_src: Tile[dtype, s_org],
    ac_buf: Pointer[Scalar[tdt], MutUntrackedOrigin],
    bp_buf: Pointer[Scalar[tdt], MutUntrackedOrigin],
    kt_buf: Pointer[Scalar[tdt], MutUntrackedOrigin],
    mt_buf: Pointer[Scalar[tdt], MutUntrackedOrigin],
    sc_buf: Pointer[Float32, MutUntrackedOrigin],
    pad_in_worker: Bool,
    m: Int,
    n: Int,
    k: Int,
    kp: Int,
    k_rem: Int,
    m_rem: Int,
    num_j_tiles: Int,
    per: Int,
    split_m: Bool,
    num_workers: Int,
    group: Int,
    mbb: Int,
    mblocks: Int,
    kc_len: Int,
    num_kblocks: Int,
    tile_elems: Int,
    bp_per_worker: Int,
    sc_per_worker: Int,
    pf_c: Bool,
    pack_sub: Int,
    pack_a: Bool,
    few_big: Bool,
    ctr: Pointer[Atomic[Int64], MutUntrackedOrigin],
    ngroups: Int,
    chunk: Int,
    np: Int,
    nt: Bool,
    worker_id: Int,
    slot: Int,
    ks_c: Pointer[Float32, MutUntrackedOrigin],
    ks_stride: Int,
):
    """`_amx_sweep_worker` for a bf16 ragged N over at most two row blocks
    (the ring and tall routes with a ragged last j-tile), out of line so the
    plain worker keeps its code."""
    _amx_sweep_worker[CONVERT_A=CONVERT_A, NT=NT, PIECES=PIECES, KS=KS, PRE=PRE, RAG=True](
        c_view, a_view, b_view, a_src, ac_buf, bp_buf, kt_buf, mt_buf, sc_buf, pad_in_worker, m, n, k, kp, k_rem, m_rem, num_j_tiles, per, split_m, num_workers, group, mbb, mblocks, kc_len, num_kblocks, tile_elems, bp_per_worker, sc_per_worker, pf_c, pack_sub, pack_a, few_big, ctr, ngroups, chunk, np, nt, worker_id, slot, ks_c, ks_stride,
    )


@no_inline
def _amx_sweep_worker_bal[
    dtype: DType,
    tdt: DType,
    c_org: MutOrigin,
    a_org: ImmOrigin,
    b_org: ImmOrigin,
    s_org: ImmOrigin,
    //,
    CONVERT_A: Bool = False,
    NT: Bool = False,
    PIECES: Bool = False,
    KS: Bool = False,
    PRE: Bool = False,
](
    c_view: Tile[dtype, c_org],
    a_view: Tile[tdt, a_org],
    b_view: Tile[dtype, b_org],
    a_src: Tile[dtype, s_org],
    ac_buf: Pointer[Scalar[tdt], MutUntrackedOrigin],
    bp_buf: Pointer[Scalar[tdt], MutUntrackedOrigin],
    kt_buf: Pointer[Scalar[tdt], MutUntrackedOrigin],
    mt_buf: Pointer[Scalar[tdt], MutUntrackedOrigin],
    sc_buf: Pointer[Float32, MutUntrackedOrigin],
    pad_in_worker: Bool,
    m: Int,
    n: Int,
    k: Int,
    kp: Int,
    k_rem: Int,
    m_rem: Int,
    num_j_tiles: Int,
    per: Int,
    split_m: Bool,
    num_workers: Int,
    group: Int,
    mbb: Int,
    mblocks: Int,
    kc_len: Int,
    num_kblocks: Int,
    tile_elems: Int,
    bp_per_worker: Int,
    sc_per_worker: Int,
    pf_c: Bool,
    pack_sub: Int,
    pack_a: Bool,
    few_big: Bool,
    ctr: Pointer[Atomic[Int64], MutUntrackedOrigin],
    ngroups: Int,
    chunk: Int,
    np: Int,
    nt: Bool,
    worker_id: Int,
    slot: Int,
    ks_c: Pointer[Float32, MutUntrackedOrigin],
    ks_stride: Int,
):
    """`_amx_sweep_worker` with the balanced column split, out of line."""
    _amx_sweep_worker[CONVERT_A=CONVERT_A, NT=NT, PIECES=PIECES, KS=KS, PRE=PRE, BAL=True](
        c_view, a_view, b_view, a_src, ac_buf, bp_buf, kt_buf, mt_buf, sc_buf, pad_in_worker, m, n, k, kp, k_rem, m_rem, num_j_tiles, per, split_m, num_workers, group, mbb, mblocks, kc_len, num_kblocks, tile_elems, bp_per_worker, sc_per_worker, pf_c, pack_sub, pack_a, few_big, ctr, ngroups, chunk, np, nt, worker_id, slot, ks_c, ks_stride,
    )


@always_inline
def _amx_sweep_worker[
    dtype: DType,
    tdt: DType,
    c_org: MutOrigin,
    a_org: ImmOrigin,
    b_org: ImmOrigin,
    s_org: ImmOrigin,
    //,
    CONVERT_A: Bool = False,
    NT: Bool = False,
    PIECES: Bool = False,
    KS: Bool = False,
    PRE: Bool = False,
    BAL: Bool = False,
    RAG: Bool = False,
    DFR: Bool = False,
](
    c_view: Tile[dtype, c_org],
    a_view: Tile[tdt, a_org],
    b_view: Tile[dtype, b_org],
    a_src: Tile[dtype, s_org],
    ac_buf: Pointer[Scalar[tdt], MutUntrackedOrigin],
    bp_buf: Pointer[Scalar[tdt], MutUntrackedOrigin],
    kt_buf: Pointer[Scalar[tdt], MutUntrackedOrigin],
    mt_buf: Pointer[Scalar[tdt], MutUntrackedOrigin],
    sc_buf: Pointer[Float32, MutUntrackedOrigin],
    pad_in_worker: Bool,
    m: Int,
    n: Int,
    k: Int,
    kp: Int,
    k_rem: Int,
    m_rem: Int,
    num_j_tiles: Int,
    per: Int,
    split_m: Bool,
    num_workers: Int,
    group: Int,
    mbb: Int,
    mblocks: Int,
    kc_len: Int,
    num_kblocks: Int,
    tile_elems: Int,
    bp_per_worker: Int,
    sc_per_worker: Int,
    pf_c: Bool,
    pack_sub: Int,
    pack_a: Bool,
    few_big: Bool,
    ctr: Pointer[Atomic[Int64], MutUntrackedOrigin],
    ngroups: Int,
    chunk: Int,
    np: Int,
    nt: Bool,
    worker_id: Int,
    slot: Int,
    ks_c: Pointer[Float32, MutUntrackedOrigin],
    ks_stride: Int,
):
    """One worker of `_amx_sweep` (see there), specialized per mode.
    With PRE, `b_view` is B prepacked by `PackedB` (see `te` below).

    `slot` picks the worker's private buffers (the worker id, except under
    the K split, where `worker_id` is the column part and several slices
    share a part id). With KS the finished accumulator tiles are not
    narrowed into C: they are stored as f32 straight into the slice's
    partial at `ks_c`, rows `ks_stride` floats apart (see `_amx_ks_worker`)."""
    comptime DEFER = DFR and NT and (
        (dtype == DType.bfloat16 and _HAS_AVX512_BF16)
        or (dtype == DType.float16 and _HAS_AMX_FP16_TARGET)
    ) and not CONVERT_A and not KS
    # Balanced column ranges: no worker more than one j-tile ahead
    # (513x515x517 split 17 j-tiles 5/5/5/2 before, 4/4/4/5 now).
    var jt0 = 0 if split_m else (worker_id * num_j_tiles) // num_workers
    var jt1 = num_j_tiles if split_m else (
        (worker_id + 1) * num_j_tiles
    ) // num_workers
    # With a ragged last j-tile (N not a multiple of 32) and at most two
    # row blocks (the ring and tall routes below) the spare j-tiles of an
    # uneven split go to the first workers, so the worker that holds
    # the short j-tile is the one with a j-tile fewer (23 j-tiles on 4
    # workers: 6/6/6/5 in place of 5/6/6/6).
    var rag = False
    comptime if RAG and dtype == DType.bfloat16 and tdt == dtype and not CONVERT_A and not PRE:
        rag = n % 32 != 0 and mblocks <= 2
    if rag and not split_m:
        jt0 = ceildiv(worker_id * num_j_tiles, num_workers)
        jt1 = ceildiv((worker_id + 1) * num_j_tiles, num_workers)
    # Balanced row-block ranges: no worker more than one block ahead.
    var mb0 = (worker_id * mblocks) // num_workers if split_m else 0
    var mb1 = ((worker_id + 1) * mblocks) // num_workers if split_m else mblocks
    if not KS and (
        _amx_split_2d[dtype](split_m, num_workers, mblocks, num_j_tiles, k)
        or (
            per == ceildiv(num_j_tiles, 2)
            and _amx_low_2d[dtype](split_m, num_workers, mblocks, num_j_tiles, k)
        )
    ):
        var wr = worker_id // 2
        var wc = worker_id % 2
        jt0 = (wc * num_j_tiles) // 2
        jt1 = ((wc + 1) * num_j_tiles) // 2
        mb0 = (wr * mblocks) // 2
        mb1 = ((wr + 1) * mblocks) // 2
    if jt0 >= num_j_tiles or mb0 >= mblocks:
        return
    # Off the M split every worker that sweeps the last A block pads its
    # own copy of the tail, and with claimed chunks each worker pads its
    # copy when it first takes a unit of that block (see
    # `amx_bf16_gemm_geo`).
    var mtb = mt_buf + (
        slot * 32 * kp if (pad_in_worker and (not split_m or chunk > 0) and not KS) else 0
    )
    if m_rem > 0 and pad_in_worker and mb1 == mblocks and chunk <= 0:
        _amx_pad_a_tail(a_view, mtb, kp)

    var bp = bp_buf + slot * bp_per_worker
    var ring_buf = bp + (bp_per_worker - 2048)
    var kt = kt_buf + slot * 1024
    var sc = sc_buf + slot * sc_per_worker
    var ablk = ac_buf + slot * 32 * kc_len
    var a_stride = a_view.stride * 2  # bytes per A row
    # The pieces sweep (bf16) prefetches the next piece of A into the L2
    # and runs odd pieces' j-tiles backwards (see the pieces loop).
    # Only from 2048 rows or on a ragged K: 1024-row aligned-K shapes lost
    # 2-5% in review (1024^3 0.95x).
    var pfa_env = dtype == DType.bfloat16 and (m >= 2048 or k % 32 != 0)
    var serp_env = pfa_env
    # A prepacked B (`PackedB`) comes as `b_view`: one K block of the whole
    # padded K per j-tile, `b_view.cols` elements apart, 16 elements per K
    # row (so a K offset of k0 rows is k0 * 16 elements on).
    var te = tile_elems
    comptime if PRE:
        te = b_view.cols
    var half = te // 2  # bf16 elements per packed 16-column panel

    _amx_configure(m * n * k)

    var dyn = chunk > 0
    # A worker with a single 32-row A block uses each packed B step once, so
    # packing all of its B into the L2 first only adds a write and a reread
    # of every line: with few rows that pack was 60% of the call (32x722x1907
    # on 4 cores). Such a worker packs each step of a whole j-tile into a
    # 4 KB ring in the L1 right before the step's tile products
    # (`_amx_ring_steps`); a ragged last j-tile still packs the usual way.
    var ring = False
    var tall = False
    comptime if (dtype == DType.bfloat16 or dtype == DType.float16) and tdt == dtype and not CONVERT_A and not NT and not PIECES and not KS:
        # Not on a short K split by columns over C rows that are not whole
        # cache lines (32x300x500: 0.91-0.97x), where the straddled C lines
        # set the pace.
        ring = (
            mb1 - mb0 == 1 and num_kblocks == 1 and chunk < 0 and not pack_a
            and not (num_workers > 1 and (n * 2) % 64 != 0 and k < 768)
        )
        # A worker whose second and last block holds at most 16 rows (33-48
        # rows on the column split) runs both blocks over one ring
        # (`_amx_tall_tile`) instead of two passes over a packed B:
        # 33x722x1907 1.19x, 33x1024x1024 1.5x, 40x722x1907 1.12x.
        tall = (
            mb1 - mb0 == 2 and mb1 == mblocks and m_rem > 0 and m - 32 * (mb1 - 1) <= 16
            and num_kblocks == 1 and chunk < 0 and not pack_a
            and not (num_workers > 1 and (n * 2) % 64 != 0 and k < 768)
        )
    # A last A block of 1-2 rows costs a whole padded 32-row block of tile
    # products. On the column split those rows run instead with vdpbf16ps
    # inside the B pack (`_pack_vnni_group_tail`), and the tile kernel skips
    # the block (Emerald Rapids, 4 cores, bf16 warm, 40 rounds: 33x2048x2048
    # 1.44x, 33x4096x4096 1.33x, 33x2048x1024 1.23x, 66x1024x4096 1.18x,
    # 65x722x1907 1.11x, 97x512x3000 1.10x, 129x700x1500 1.10x). Not at 97+
    # rows with N under 360 (98x300x1500 0.88x), K under 768 (130x2048x512
    # 0.96x), or two blocks under N 2048 with 2 tail rows (level); and with B under 8 MB only
    # while the pool is warm (`few_big`): cold, B comes from memory and the
    # extra pack work showed (65x722x1907, 66x368x1133 0.95x).
    var ntail = 0
    comptime if dtype == DType.bfloat16 and tdt == DType.bfloat16 and not CONVERT_A and not PIECES and not KS and _HAS_AVX512_BF16:
        if not split_m and not dyn and not pack_a and m_rem >= 1 and m_rem <= 2 and group <= 32 and (few_big or k * n * 2 >= (8 << 20)) and ((mblocks >= 3 and k >= 768 and (n >= 360 or mblocks == 3)) or (mblocks == 2 and (n >= 2048 or m_rem == 1))):
            ntail = m_rem
    # On two blocks it also beats the tall ring for a 1-row tail (33 rows:
    # 33x1024x1024 1.31x, 33x1500x1500 1.28x, 33x700x1001 1.26x, 33x512x2048
    # 1.25x, 33x722x1907 1.21x over `_amx_tall_tile`); with 2 rows the two
    # read level, so 34 rows keep the tall ring below N 2048.
    if ntail > 0:
        tall = False
    if ring:
        ntail = 0
    # A prepacked B has no pack for these routes to fuse into.
    comptime if PRE:
        ring = False
        tall = False
        ntail = 0
    # The deferred block end (see the block end below): the C block whose
    # tiles wait in the scratch, the next of its rows to narrow and its row
    # count.
    var pn_row = c_view.addr(0, 0)
    var pn_r = 0
    var pn_n = 0
    var pn_step = c_view.stride
    var tl_row = pn_row
    var tl_n = 0
    var dfr = False
    comptime if DEFER:
        dfr = True
    var tacc = stack_allocation[2048, Float32]()
    # A second pass over the groups picks up what a slow worker has left
    # in the groups this one already finished.
    var passes = 2 if (dyn and ngroups > 1) else 1
    var tail_done = False
    var last_ib = -1
    # Balanced column split, on the grids `_amx_2d_handover` takes from the
    # two by two split: the (j-tile, A block) units are cut in column-major
    # order into one equal run per worker. A worker packs every j-tile it
    # touches and sweeps its A blocks, skipping those of its first j-tile
    # before `bra` and of its last from `brb` on (a neighbour's). Each C
    # element sums the same products in the same order. On plain ragged N
    # splits (288^3, 416^3, 333x288x129) it won 1.10-1.17x on one host and
    # lost 0.89-0.95x on another, so it stays off them.
    var bal = False
    var bja = -1
    var bjb = -1
    var bra = 0
    var brb = 0
    comptime if BAL and dtype == DType.bfloat16 and not KS and not PRE and not CONVERT_A and not PIECES:
        if (
            not split_m and not dyn
            and num_workers > 1 and num_kblocks == 1 and mblocks >= 2
            and not ring and not tall and ntail == 0 and not pack_a
            and num_j_tiles % num_workers != 0 and num_j_tiles >= num_workers
            and 2 * (ceildiv(num_j_tiles, num_workers) * num_workers - num_j_tiles) >= num_workers
            and _amx_split_2d_test(split_m, num_workers, mblocks, num_j_tiles, k)
            and _amx_2d_handover[dtype](mblocks, num_j_tiles, k)
        ):
            var uu = num_j_tiles * mblocks
            var lo = (worker_id * uu) // num_workers
            var hi = ((worker_id + 1) * uu) // num_workers
            bja = lo // mblocks
            bjb = (hi - 1) // mblocks
            bra = lo - bja * mblocks
            brb = hi - bjb * mblocks
            jt0 = bja
            jt1 = bjb + 1
            bal = True
    for _ in range(passes):
        var jg = jt0
        var gi = 0
        while jg < jt1:
            var tiles = min(group, jt1 - jg)
            var packed = False
            var own_done = False
            var first = True
            while True:
                # The next range of units u0 .. u1 of this group's
                # (A block, j-tile) grid: the whole static share once,
                # or the next claimed chunk.
                var u0 = mb0 * tiles
                var u1 = mb1 * tiles
                if dyn:
                    var got = False
                    # Own range first, from its front.
                    while not own_done:
                        var cell = ctr + (worker_id * ngroups + gi) * 8
                        var cur = cell[].load()
                        var lo = Int(cur) & 0xFFFFFFFF
                        var hi = Int(cur) >> 32
                        if lo >= hi:
                            own_done = True
                            break
                        var nlo = min(lo + tiles, hi)
                        if cell[].compare_exchange(cur, Int64((hi << 32) | nlo)):
                            u0 = lo
                            u1 = nlo
                            got = True
                            break
                    # Then the back of the range with the most left, so
                    # the units taken stay one run and meet the owner's
                    # only where the two finish.
                    while not got:
                        var best = -1
                        var best_left = 0
                        for v in range(num_workers):
                            var cv = Int((ctr + (v * ngroups + gi) * 8)[].load())
                            var left = (cv >> 32) - (cv & 0xFFFFFFFF)
                            if left > best_left:
                                best_left = left
                                best = v
                        if best < 0:
                            break
                        var cell = ctr + (best * ngroups + gi) * 8
                        var cur = cell[].load()
                        var lo = Int(cur) & 0xFFFFFFFF
                        var hi = Int(cur) >> 32
                        if lo >= hi:
                            continue
                        var nhi = max(hi - tiles, lo)
                        if cell[].compare_exchange(cur, Int64((nhi << 32) | lo)):
                            u0 = nhi
                            u1 = hi
                            got = True
                    if not got:
                        break
                elif not first:
                    break
                first = False
                var icb1 = ceildiv(u1, tiles)
                for ic in range(u0 // tiles, icb1, mbb):
                    var first_ic = ic == u0 // tiles
                    var ic1 = min(ic + mbb, icb1)
                    for kb in range(num_kblocks):
                        var k0 = kb * kc_len
                        var kc = min(kc_len, kp - k0)
                        # A single K block is packed once per group and reused
                        # by every M block; K blocks are repacked per M block.
                        comptime if PRE:
                            # K block kb of j-tile jt in the prepacked B
                            # (see `te` above).
                            bp = Pointer[Scalar[tdt], MutUntrackedOrigin](
                                unsafe_from_address=Int(b_view.ptr)
                            ) + jg * te + k0 * 16
                        if not PRE and (num_kblocks > 1 or not packed):
                            packed = True
                            # Every packed panel is its own store stream;
                            # `pack_sub` j-tiles at a time keeps the stream
                            # count within what the cache follows.
                            if (ring or tall) and rag:
                                # The ring packs a ragged last j-tile too.
                                pass
                            elif ring or tall:
                                var tl = tiles - 1
                                if (jg + tiles) * 32 > n:
                                    _pack_vnni_group(
                                        b_view, bp + tl * tile_elems, (jg + tl) * 32,
                                        n, k0, kc, tile_elems, 1,
                                    )
                            else:
                                if ntail > 0 and first_ic and kb == 0:
                                    for e in range(0, 2048, 16):
                                        (tacc + e).unsafe_store(offset=0, val=SIMD[DType.float32, 16](0))
                                for t0 in range(0, tiles, pack_sub):
                                    comptime if dtype == DType.bfloat16 and tdt == DType.bfloat16 and not CONVERT_A and not PIECES and not KS and _HAS_AVX512_BF16:
                                        if ntail > 0 and first_ic:
                                            _pack_vnni_group_tail(
                                                rebind[Tile[DType.bfloat16, b_org]](b_view), bp.unsafe_bitcast[BFloat16]() + t0 * tile_elems, (jg + t0) * 32,
                                                n, k0, kc, tile_elems, min(pack_sub, tiles - t0),
                                                rebind[Tile[DType.bfloat16, a_org]](a_view), m - ntail, ntail, tacc + t0 * 32,
                                            )
                                            continue
                                    _pack_vnni_group(
                                        b_view, bp + t0 * tile_elems, (jg + t0) * 32,
                                        n, k0, kc, tile_elems, min(pack_sub, tiles - t0),
                                        few_big, (few_big and m >= 32) or m > 256,
                                    )
                        var last = kb == num_kblocks - 1
                        var steps = kc // 32

                        # A blocks outer, the group's j-tiles inner: the 32-row
                        # A block is fetched once per group and reused from L2
                        # for every j-tile.
                        for ib in range(ic, ic1):
                            var i0 = ib * 32
                            var rows0 = min(16, m - i0)  # 1..16
                            var rows1 = min(16, m - i0 - 16)  # > 0: a lower tile
                            var two_tall = rows1 > 0
                            var padded_block = m_rem > 0 and ib == mblocks - 1
                            if ntail > 0 and padded_block:
                                continue
                            if padded_block and dyn and pad_in_worker and not tail_done:
                                _amx_pad_a_tail(a_view, mtb, kp)
                                tail_done = True
                            # A claimed chunk often continues the A block of
                            # the last one: its copies are still in place.
                            var fresh = not dyn or ib != last_ib
                            last_ib = ib
                            comptime if CONVERT_A:
                                if fresh:
                                    _amx_convert_block(a_src, ablk, i0, k0, kc)
                            else:
                                if pack_a and fresh:
                                    _amx_convert_block(a_view, ablk, i0, k0, kc)
                            # Steps read straight from A; the K tail step (if
                            # this K block holds it) comes from the padded copy.
                            var src_steps = steps
                            if last and k_rem > 0 and not padded_block:
                                src_steps = steps - 1
                                if fresh:
                                    _amx_pad_k_tail(a_view, kt, i0)

                            var g_lo = max(0, u0 - ib * tiles) if dyn else 0
                            var g_hi = min(tiles, u1 - ib * tiles) if dyn else tiles
                            # `np` > 1: the K sweep of this A block runs in
                            # `np` pieces, each over every j-tile before the
                            # next, so the piece of A stays in the L1. The
                            # first j-tile leaves the piece's A tiles at
                            # `ablk` for the others; the accumulators park in
                            # the scratch, one 4 KB block per j-tile.
                            comptime if PIECES:
                                if np > 1:
                                    for pc in range(np):
                                        var s_lo = (pc * steps) // np
                                        var s_hi = ((pc + 1) * steps) // np
                                        var lastp = pc == np - 1
                                        # Step s of the piece's copy sits at
                                        # ablk + 1024 (s - s_lo).
                                        var apc = ablk + (0 - s_lo * 1024)
                                        # Next piece of A: this block's next
                                        # columns, or the next block's first.
                                        # The first j-tile of a piece reads its
                                        # A from the source and was ~1.4 us a
                                        # piece slower than the others with the
                                        # source in the L3; the last j-tiles of
                                        # the piece before prefetch it into the
                                        # L2, one line after each tile product
                                        # (four up front per step, or a cursor
                                        # with a divide per line, cost more than
                                        # they saved). With the serpentine order
                                        # below, 1 core: 2048^3 1.04-1.05x,
                                        # 1024^3 1.01x.
                                        var pfa_on = pfa_env and not padded_block
                                        var pf_base = a_view.addr(i0, 0) + s_hi * 32
                                        var pf_l = ((pc + 2) * steps) // np - s_hi
                                        if lastp:
                                            pf_l = steps // np
                                            if i0 + 64 <= m:
                                                pf_base = a_view.addr(i0 + 32, 0)
                                            else:
                                                pfa_on = False
                                        var pf_need = ceildiv(32 * max(pf_l, 1), 4 * max(s_hi - s_lo, 1))
                                        var pf_g0 = max(g_lo + 1, g_hi - pf_need)
                                        var ng = g_hi - g_lo
                                        var pf_v0 = pf_g0 - g_lo
                                        for gv in range(ng):
                                            # Serpentine: odd pieces sweep the j-tiles
                                            # backwards, so the j-tile at the turn keeps
                                            # its accumulators in the tiles.
                                            var g = g_lo + gv
                                            if serp_env and pc % 2 == 1:
                                                g = g_hi - 1 - gv
                                            var j0 = (jg + g) * 32
                                            var rem = min(32, n - j0)
                                            var cols0 = min(16, rem)  # 1..16
                                            var cols1 = rem - cols0  # > 0: a second panel
                                            var two_wide = cols1 > 0
                                            var bpg = bp + g * te
                                            var scg = sc + g * 1024

                                            if pc == 0:
                                                _tile_zero[0]()
                                                _tile_zero[1]()
                                                _tile_zero[2]()
                                                _tile_zero[3]()
                                            elif serp_env and gv == 0:
                                                pass
                                            else:
                                                _tile_load[0](scg, 64)
                                                _tile_load[1](scg + 256, 64)
                                                _tile_load[2](scg + 512, 64)
                                                _tile_load[3](scg + 768, 64)

                                            # K sweep: 32 bf16 (16 pairs) per step; C tiles
                                            # stay in registers for the whole piece.
                                            var fuse = gv == 0
                                            if not fuse and pfa_on and two_tall and gv >= pf_v0:
                                                _amx_k_run_pf(
                                                    apc, bpg, half, s_lo, s_hi, two_wide, nt,
                                                    pf_base, pf_l, (gv - pf_v0) * (s_hi - s_lo) * 4,
                                                    a_view.stride,
                                                    32,
                                                )
                                            elif not fuse and nt:
                                                for s in range(s_lo, s_hi):
                                                    _amx_k_step[NT=True, BFIRST=True](
                                                        apc + s * 1024, 512, 64, bpg + s * 512,
                                                        half, two_tall, two_wide, ablk,
                                                    )
                                            elif not fuse:
                                                _amx_k_run(
                                                    apc, 512, 64, 1024, bpg, half,
                                                    s_lo, s_hi, two_tall, two_wide, nt,
                                                    False, ablk,
                                                )
                                            elif padded_block:
                                                _amx_k_run(
                                                    mtb, 16 * kp, 2 * kp, 32, bpg,
                                                    half, s_lo, s_hi, two_tall, two_wide,
                                                    nt, True, apc,
                                                )
                                            else:
                                                # Steps read straight from A; the K
                                                # tail step comes from the padded copy.
                                                _amx_k_run(
                                                    a_view.addr(i0, 0),
                                                    16 * a_view.stride, a_stride, 32,
                                                    bpg, half, s_lo, min(s_hi, src_steps),
                                                    two_tall, two_wide, nt, True, apc,
                                                )
                                                if src_steps < s_hi:
                                                    _amx_k_run(
                                                        kt + (0 - src_steps * 32), 512, 64, 32,
                                                        bpg, half, src_steps, steps,
                                                        two_tall, two_wide, nt, True, apc,
                                                    )

                                            # Ask for the C lines this block is about to
                                            # write while the last tile products finish.
                                            if pf_c and lastp:
                                                _amx_pf_c(c_view, i0, j0, min(32, m - i0), rem)
                                            # Park the f32 tiles in the scratch; after the
                                            # last K block narrow them to the bf16 C.
                                            comptime if KS:
                                                if lastp:
                                                    var pc0 = ks_c + i0 * ks_stride + j0
                                                    _tile_store[0](pc0, 4 * ks_stride)
                                                    _tile_store[1](pc0 + 16, 4 * ks_stride)
                                                    _tile_store[2](pc0 + 16 * ks_stride, 4 * ks_stride)
                                                    _tile_store[3](
                                                        pc0 + 16 * ks_stride + 16, 4 * ks_stride
                                                    )
                                                    continue
                                            if serp_env and gv == ng - 1 and not lastp:
                                                continue
                                            # Full j-tile, last piece: narrow the upper
                                            # pair before the lower pair reuses its 2 KB
                                            # (as in the block end below).
                                            if lastp and rem == 32:
                                                _tile_store[0](scg, 64)
                                                _tile_store[1](scg + 256, 64)
                                                _amx_store_c_pair(c_view, scg, i0, j0, rows0)
                                                if two_tall:
                                                    _tile_store[2](scg, 64)
                                                    _tile_store[3](scg + 256, 64)
                                                    _amx_store_c_pair(
                                                        c_view, scg, i0 + 16, j0, rows1
                                                    )
                                                continue
                                            _tile_store[0](scg, 64)
                                            _tile_store[1](scg + 256, 64)
                                            _tile_store[2](scg + 512, 64)
                                            _tile_store[3](scg + 768, 64)
                                            if lastp and rem == 32:
                                                _amx_store_c_pair(c_view, scg, i0, j0, rows0)
                                                _amx_store_c_pair(
                                                    c_view, scg + 512, i0 + 16, j0, rows1
                                                )
                                            elif lastp:
                                                _amx_store_c_tile(
                                                    c_view, scg, i0, j0, rows0, cols0
                                                )
                                                _amx_store_c_tile(
                                                    c_view, scg + 256, i0, j0 + 16, rows0, cols1
                                                )
                                                _amx_store_c_tile(
                                                    c_view, scg + 512, i0 + 16, j0, rows1, cols0
                                                )
                                                _amx_store_c_tile(
                                                    c_view, scg + 768, i0 + 16, j0 + 16, rows1,
                                                    cols1,
                                                )
                                    continue
                            for g in range(g_lo, g_hi):
                                comptime if BAL:
                                    if bal and (
                                        (jg + g == bja and ib < bra) or (jg + g == bjb and ib >= brb)
                                    ):
                                        continue
                                var j0 = (jg + g) * 32
                                var rem = min(32, n - j0)
                                var cols0 = min(16, rem)  # 1..16
                                var cols1 = rem - cols0  # > 0: a second panel
                                var two_wide = cols1 > 0
                                var bpg = bp + g * te
                                # One K block: the tiles go straight to C, so
                                # two 4 KB scratch blocks (L1-resident), taken in
                                # turn, serve every j-tile. A single block made
                                # each j-tile's tile stores wait on the previous
                                # j-tile's narrowing loads (4096x48x64 0.85x,
                                # 4096x33x64 0.93x; two blocks 0.98-1.01x).
                                var scg = sc + (g % 2) * 1024 if num_kblocks == 1 else (
                                    sc + ((ib - ic) * group + g) * 1024
                                )
                                if tall and (rem == 32 or rag):
                                    if ib == mb0:
                                        _amx_tall_tile(
                                            b_view, c_view, ring_buf, k0, k, j0, steps, src_steps,
                                            a_view.addr(i0, k0), 16 * a_view.stride, a_stride,
                                            kt, mtb + k0, 2 * kp, scg, i0, m - i0 - 32, rem,
                                        )
                                    continue

                                # With the block before still in the tiles
                                # (the deferred block end) the first K step
                                # stores and zeroes them.
                                var weave = False
                                comptime if DEFER:
                                    weave = tl_n > 0
                                if weave:
                                    pass
                                elif kb == 0:
                                    _tile_zero[0]()
                                    _tile_zero[1]()
                                    _tile_zero[2]()
                                    _tile_zero[3]()
                                else:
                                    _tile_load[0](scg, 64)
                                    _tile_load[1](scg + 256, 64)
                                    _tile_load[2](scg + 512, 64)
                                    _tile_load[3](scg + 768, 64)

                                # K sweep: 32 bf16 (16 pairs) per step; C tiles
                                # stay in registers for the whole K block.
                                var kf = False
                                comptime if not CONVERT_A:
                                    comptime if not NT:
                                        kf = nt and num_kblocks > 1
                                        if kf:
                                            if g != g_lo:
                                                _amx_k_run(
                                                    ablk, 512, 64, 1024, bpg, half,
                                                    0, steps, two_tall, two_wide, nt,
                                                    False, ablk,
                                                )
                                            elif padded_block:
                                                _amx_k_run(
                                                    mtb + k0, 16 * kp, 2 * kp, 32, bpg,
                                                    half, 0, steps, two_tall, two_wide,
                                                    nt, True, ablk,
                                                )
                                            else:
                                                for s in range(src_steps):
                                                    _amx_k_step[NT=True, FUSE=True, ANT=True](
                                                        a_view.addr(i0, k0 + s * 32),
                                                        16 * a_view.stride, a_stride,
                                                        bpg + s * 512, half,
                                                        two_tall, two_wide, ablk + s * 1024,
                                                    )
                                                if src_steps < steps:
                                                    _amx_k_run(
                                                        kt + (0 - src_steps * 32), 512, 64, 32,
                                                        bpg, half, src_steps, steps,
                                                        two_tall, two_wide, nt, True, ablk,
                                                    )
                                if kf:
                                    pass
                                else:
                                  comptime if NT:
                                      comptime if CONVERT_A:
                                          for s in range(steps):
                                              _amx_k_step[NT=True](
                                                  ablk + s * 32, 16 * kc, 2 * kc,
                                                  bpg + s * 512, half, two_tall, two_wide, ablk,
                                              )
                                      else:
                                          # With DEFER the first step stores the block
                                          # before out of the tiles and each later step
                                          # narrows a few of its rows (see the block end).
                                          var rps = ceildiv(32, max(1, steps - 1))
                                          var s0 = 0
                                          comptime if DEFER:
                                              if weave:
                                                  if pn_r < pn_n:
                                                      _amx_narrow_rows(pn_row, pn_step, sc, pn_r, pn_n)
                                                  if pack_a:
                                                      _amx_k_step_weave(
                                                          ablk, 16 * kc, 2 * kc, bpg, half,
                                                          two_tall, two_wide, sc,
                                                      )
                                                  elif padded_block:
                                                      _amx_k_step_weave(
                                                          mtb + k0, 16 * kp, 2 * kp, bpg, half,
                                                          two_tall, two_wide, sc,
                                                      )
                                                  elif src_steps > 0:
                                                      _amx_k_step_weave(
                                                          a_view.addr(i0, k0), 16 * a_view.stride,
                                                          a_stride, bpg, half, two_tall, two_wide, sc,
                                                      )
                                                  else:
                                                      _amx_k_step_weave(
                                                          kt, 512, 64, bpg, half, two_tall, two_wide, sc,
                                                      )
                                                  pn_row = tl_row
                                                  pn_n = tl_n
                                                  pn_r = 0
                                                  tl_n = 0
                                                  s0 = 1
                                          if pack_a:
                                              for s in range(s0, steps):
                                                  _amx_k_step[NT=True, BFIRST=dtype == DType.bfloat16](
                                                      ablk + s * 32, 16 * kc, 2 * kc,
                                                      bpg + s * 512, half, two_tall, two_wide, ablk,
                                                  )
                                                  comptime if DEFER:
                                                      if pn_r < pn_n:
                                                          var pe = min(pn_n, pn_r + rps)
                                                          _amx_narrow_rows(pn_row, pn_step, sc, pn_r, pe)
                                                          pn_r = pe
                                          elif padded_block:
                                              for s in range(s0, steps):
                                                  _amx_k_step[NT=True, BFIRST=dtype == DType.bfloat16](
                                                      mtb + k0 + s * 32, 16 * kp, 2 * kp,
                                                      bpg + s * 512, half, two_tall, two_wide, ablk,
                                                  )
                                                  comptime if DEFER:
                                                      if pn_r < pn_n:
                                                          var pe = min(pn_n, pn_r + rps)
                                                          _amx_narrow_rows(pn_row, pn_step, sc, pn_r, pe)
                                                          pn_r = pe
                                          else:
                                              for s in range(s0, src_steps):
                                                  _amx_k_step[NT=True, BFIRST=dtype == DType.bfloat16](
                                                      a_view.addr(i0, k0 + s * 32),
                                                      16 * a_view.stride,
                                                      a_stride, bpg + s * 512, half,
                                                      two_tall, two_wide, ablk,
                                                  )
                                                  comptime if DEFER:
                                                      if pn_r < pn_n:
                                                          var pe = min(pn_n, pn_r + rps)
                                                          _amx_narrow_rows(pn_row, pn_step, sc, pn_r, pe)
                                                          pn_r = pe
                                              if src_steps < steps and s0 <= src_steps:
                                                  _amx_k_step[NT=True, BFIRST=dtype == DType.bfloat16](
                                                      kt, 512, 64, bpg + src_steps * 512,
                                                      half, two_tall, two_wide, ablk,
                                                  )
                                                  comptime if DEFER:
                                                      if pn_r < pn_n:
                                                          var pe = min(pn_n, pn_r + rps)
                                                          _amx_narrow_rows(pn_row, pn_step, sc, pn_r, pe)
                                                          pn_r = pe

                                  else:
                                      comptime if CONVERT_A:
                                          for s in range(steps):
                                              _amx_k_step(
                                                  ablk + s * 32, 16 * kc, 2 * kc,
                                                  bpg + s * 512, half, two_tall, two_wide, ablk,
                                              )
                                      else:
                                          if pack_a:
                                              for s in range(steps):
                                                  _amx_k_step(
                                                      ablk + s * 32, 16 * kc, 2 * kc,
                                                      bpg + s * 512, half, two_tall, two_wide, ablk,
                                                  )
                                          elif ring and (rem == 32 or rag) and padded_block:
                                              _amx_ring_steps(
                                                  b_view, ring_buf, k0, k, j0, steps, steps,
                                                  mtb + k0, 16 * kp, 2 * kp,
                                                  kt, two_tall, two_wide, ablk, rem,
                                              )
                                          elif padded_block:
                                              for s in range(steps):
                                                  _amx_k_step(
                                                      mtb + k0 + s * 32, 16 * kp, 2 * kp,
                                                      bpg + s * 512, half, two_tall, two_wide, ablk,
                                                  )
                                          elif ring and (rem == 32 or rag):
                                              _amx_ring_steps(
                                                  b_view, ring_buf, k0, k, j0, steps, src_steps,
                                                  a_view.addr(i0, k0), 16 * a_view.stride, a_stride,
                                                  kt, two_tall, two_wide, ablk, rem,
                                              )
                                          else:
                                              for s in range(src_steps):
                                                  _amx_k_step(
                                                      a_view.addr(i0, k0 + s * 32),
                                                      16 * a_view.stride,
                                                      a_stride, bpg + s * 512, half,
                                                      two_tall, two_wide, ablk,
                                                  )
                                              if src_steps < steps:
                                                  _amx_k_step(
                                                      kt, 512, 64, bpg + src_steps * 512,
                                                      half, two_tall, two_wide, ablk,
                                                  )

                                # Ask for the C lines this block is about to
                                # write while the last tile products finish.
                                if pf_c and last and not (dfr and rem == 32):
                                    _amx_pf_c(c_view, i0, j0, min(32, m - i0), rem)
                                # Park the f32 tiles in the scratch; after the
                                # last K block narrow them to the bf16 C.
                                comptime if KS:
                                    if last:
                                        var pc0 = ks_c + i0 * ks_stride + j0
                                        _tile_store[0](pc0, 4 * ks_stride)
                                        _tile_store[1](pc0 + 16, 4 * ks_stride)
                                        _tile_store[2](pc0 + 16 * ks_stride, 4 * ks_stride)
                                        _tile_store[3](
                                            pc0 + 16 * ks_stride + 16, 4 * ks_stride
                                        )
                                        continue
                                if last:
                                    # The last K block narrows straight out of
                                    # a 2 KB staging block: the upper tile pair
                                    # is stored and narrowed, then the lower
                                    # pair over the same 2 KB, and a single K
                                    # block uses one staging block for every
                                    # j-tile, so the block end dirties 2 KB of
                                    # the L1 instead of two 4 KB blocks taken
                                    # in turn. A partial j-tile keeps the
                                    # store-all-then-narrow order (interleaved
                                    # it lost 2-4% at 4096x48x64) but skips the
                                    # tiles that hold no C (a j-tile of at most
                                    # 16 columns, a block of at most 16 rows).
                                    var stg = sc if num_kblocks == 1 else scg
                                    # The deferred block end (DFR, bf16 single K
                                    # block with hinted B loads): a full j-tile
                                    # leaves its four accumulators in the tiles.
                                    # The next block's first K step stores and
                                    # zeroes each one right before its first
                                    # product (`_amx_k_step_weave`), and its later
                                    # steps narrow the rows into C a few at a
                                    # time. Stored at the block end, the four
                                    # tiles wait about 50 cycles each on their
                                    # last product with the product unit idle,
                                    # and the 32 row stores to C queue behind the
                                    # 64 tile rows in the store buffer while
                                    # their lines come from the L2. C gets the
                                    # same values, only later. No write prefetch
                                    # of C here: with it the gain was gone.
                                    # Emerald Rapids, 1 core, random data, 5
                                    # calm rounds: 512^3 1.06-1.07x, 384^3 1.05x,
                                    # 300^3 1.05x, 512x512x500 1.08x,
                                    # 1024x1024x512 1.05x, 640^3 1.01-1.04x.
                                    # Not past K 704 (768^3 0.98x) nor on A rows
                                    # that straddle lines (512x512x400 0.95x):
                                    # those keep the block end below.
                                    comptime if DEFER:
                                        # Rows of the block before that its
                                        # K steps did not reach.
                                        if pn_r < pn_n:
                                            _amx_narrow_rows(pn_row, pn_step, sc, pn_r, pn_n)
                                            pn_r = pn_n
                                        if dfr and rem == 32:
                                            tl_row = c_view.addr(i0, j0)
                                            tl_n = min(32, m - i0)
                                            continue
                                    if rem == 32:
                                        _tile_store[0](stg, 64)
                                        _tile_store[1](stg + 256, 64)
                                        _amx_store_c_pair(c_view, stg, i0, j0, rows0)
                                        if two_tall:
                                            _tile_store[2](stg, 64)
                                            _tile_store[3](stg + 256, 64)
                                            _amx_store_c_pair(
                                                c_view, stg, i0 + 16, j0, rows1
                                            )
                                        continue
                                    _tile_store[0](stg, 64)
                                    if two_wide:
                                        _tile_store[1](stg + 256, 64)
                                    if two_tall:
                                        _tile_store[2](stg + 512, 64)
                                        if two_wide:
                                            _tile_store[3](stg + 768, 64)
                                    _amx_store_c_tile(c_view, stg, i0, j0, rows0, cols0)
                                    if two_wide:
                                        _amx_store_c_tile(
                                            c_view, stg + 256, i0, j0 + 16, rows0, cols1
                                        )
                                    if two_tall:
                                        _amx_store_c_tile(
                                            c_view, stg + 512, i0 + 16, j0, rows1, cols0
                                        )
                                        if two_wide:
                                            _amx_store_c_tile(
                                                c_view, stg + 768, i0 + 16, j0 + 16,
                                                rows1, cols1,
                                            )
                                    continue
                                _tile_store[0](scg, 64)
                                _tile_store[1](scg + 256, 64)
                                _tile_store[2](scg + 512, 64)
                                _tile_store[3](scg + 768, 64)
                                if last and rem == 32:
                                    _amx_store_c_pair(c_view, scg, i0, j0, rows0)
                                    _amx_store_c_pair(
                                        c_view, scg + 512, i0 + 16, j0, rows1
                                    )
                                elif last:
                                    _amx_store_c_tile(
                                        c_view, scg, i0, j0, rows0, cols0
                                    )
                                    _amx_store_c_tile(
                                        c_view, scg + 256, i0, j0 + 16, rows0, cols1
                                    )
                                    _amx_store_c_tile(
                                        c_view, scg + 512, i0 + 16, j0, rows1, cols0
                                    )
                                    _amx_store_c_tile(
                                        c_view, scg + 768, i0 + 16, j0 + 16, rows1,
                                        cols1,
                                    )
            if ntail > 0:
                var gcols = min(32 * tiles, n - jg * 32)
                for r in range(ntail):
                    var crow = c_view.addr(m - ntail + r, jg * 32)
                    var j = 0
                    while j < gcols:
                        var v = (tacc + r * 1024 + j).unsafe_load[width=16]().cast[dtype]()
                        if j + 16 <= gcols:
                            (crow + j).unsafe_store(offset=0, val=v)
                        else:
                            var lane = SIMD[DType.int32, 16]()
                            comptime for e in range(16):
                                lane[e] = Int32(e)
                            masked_store[16](v, crow + j, lane.lt(SIMD[DType.int32, 16](Int32(gcols - j))))
                        j += 16
            jg += tiles
            gi += 1

    comptime if DEFER:
        if pn_r < pn_n:
            _amx_narrow_rows(pn_row, pn_step, sc, pn_r, pn_n)
        # The last block is still in the tiles.
        if tl_n > 0:
            _tile_store[0](sc, 64)
            _tile_store[1](sc + 256, 64)
            _tile_store[2](sc + 512, 64)
            _tile_store[3](sc + 768, 64)
            _amx_narrow_rows(tl_row, pn_step, sc, 0, tl_n)

    # A K split hands each helper a sweep of its own.
    if num_workers == 1 and not KS:
        _amx_release(m * n * k)
    else:
        _amx_release()



@always_inline
def _amx_ks_reduce[
    dtype: DType, c_org: MutOrigin
](
    c_view: Tile[dtype, c_org],
    ks_c: Pointer[Float32, MutUntrackedOrigin],
    ks_stride: Int,
    ks: Int,
    part_rows: Int,
    m: Int,
    n: Int,
    num_workers: Int,
    worker_id: Int,
):
    """Sum the `ks` f32 partials of the K split over this worker's band of
    C rows and round the sums to the storage dtype. Partial s starts
    `part_rows * ks_stride` floats after partial s - 1. Needs n >= 16: the
    last columns are redone as one overlapping 16-lane vector."""
    var r0 = (worker_id * m) // num_workers
    var r1 = ((worker_id + 1) * m) // num_workers
    var plane = part_rows * ks_stride
    for r in range(r0, r1):
        var src = ks_c + r * ks_stride
        var dst = c_view.addr(r, 0)
        var j = 0
        while j < n:
            if j + 16 > n:
                j = n - 16
            var v = (src + j).unsafe_load[width=16]()
            for s in range(1, ks):
                v += (src + s * plane + j).unsafe_load[width=16]()
            (dst + j).unsafe_store(offset=0, val=v.cast[dtype]())
            j += 16


@always_inline
def _amx_ks_worker[
    dtype: DType,
    tdt: DType,
    c_org: MutOrigin,
    a_org: ImmOrigin,
    b_org: ImmOrigin,
    s_org: ImmOrigin,
    //,
    NT: Bool = False,
    PIECES: Bool = False,
    PRE: Bool = False,
](
    c_view: Tile[dtype, c_org],
    a_view: Tile[tdt, a_org],
    b_view: Tile[dtype, b_org],
    a_src: Tile[dtype, s_org],
    ac_buf: Pointer[Scalar[tdt], MutUntrackedOrigin],
    bp_buf: Pointer[Scalar[tdt], MutUntrackedOrigin],
    kt_buf: Pointer[Scalar[tdt], MutUntrackedOrigin],
    mt_buf: Pointer[Scalar[tdt], MutUntrackedOrigin],
    sc_buf: Pointer[Float32, MutUntrackedOrigin],
    pad_in_worker: Bool,
    m: Int,
    n: Int,
    k: Int,
    kp: Int,
    k_rem: Int,
    m_rem: Int,
    num_j_tiles: Int,
    per: Int,
    split_m: Bool,
    num_workers: Int,
    group: Int,
    mbb: Int,
    mblocks: Int,
    kc_len: Int,
    num_kblocks: Int,
    tile_elems: Int,
    bp_per_worker: Int,
    sc_per_worker: Int,
    pf_c: Bool,
    pack_sub: Int,
    pack_a: Bool,
    few_big: Bool,
    ctr: Pointer[Atomic[Int64], MutUntrackedOrigin],
    ngroups: Int,
    chunk: Int,
    np: Int,
    nt: Bool,
    worker_id: Int,
    ks: Int,
    ks_c: Pointer[Float32, MutUntrackedOrigin],
    ks_stride: Int,
):
    """One worker of the K split. The `num_workers` workers form `ks` K
    slices times `num_workers / ks` parts (column ranges, or row ranges with
    `split_m`). Worker w takes slice w % ks: the 32-deep K steps
    S * s / ks .. S * (s + 1) / ks of the S steps of the padded K. It runs
    the ordinary sweep on that slice of A (columns) and B (rows) with its own
    packed B, and leaves the f32 sums of its part of C in the slice's
    partial; `_amx_ks_reduce` then adds the partials up. Here `kp` is the
    padded depth of the longest slice and `mt_buf` holds one padded A tail
    of that depth per worker."""
    var sl = worker_id % ks
    var part = worker_id // ks
    var steps_all = ceildiv(k, 32)
    var s_lo = (sl * steps_all) // ks
    var s_hi = ((sl + 1) * steps_all) // ks
    var kofs = 32 * s_lo
    var kp_s = 32 * (s_hi - s_lo)
    var cols_s = min(k, 32 * s_hi) - kofs
    var a_sub = Tile(a_view.ptr + kofs, a_view.rows, cols_s, a_view.stride)
    var b_sub = Tile(
        b_view.ptr + kofs * b_view.stride, cols_s, b_view.cols, b_view.stride
    )
    # A prepacked B (`b_view.stride` 16, see `_amx_sweep_worker`) offsets
    # the same way: a slice kofs rows down starts kofs * 16 elements on.
    _amx_sweep_worker[KS=True, NT=NT, PIECES=PIECES, PRE=PRE](
        c_view, a_sub, b_sub, b_sub, ac_buf, bp_buf, kt_buf,
        mt_buf + worker_id * 32 * (32 * ceildiv(steps_all, ks)), sc_buf, True, m, n, cols_s, kp_s,
        k_rem if sl == ks - 1 else 0, m_rem, num_j_tiles, per, split_m,
        num_workers // ks, group, mbb, mblocks, kc_len,
        ceildiv(kp_s, kc_len), tile_elems, bp_per_worker, sc_per_worker,
        False, pack_sub, pack_a, False, ctr, ngroups, 0, np, nt, part, worker_id,
        ks_c + sl * (32 * mblocks * ks_stride), ks_stride,
    )


@no_inline
def _amx_ks_dispatch[
    dtype: DType,
    tdt: DType,
    c_org: MutOrigin,
    a_org: ImmOrigin,
    b_org: ImmOrigin,
    s_org: ImmOrigin,
    //,
    PRE: Bool = False,
](
    c_view: Tile[dtype, c_org],
    a_view: Tile[tdt, a_org],
    b_view: Tile[dtype, b_org],
    a_src: Tile[dtype, s_org],
    ac_buf: Pointer[Scalar[tdt], MutUntrackedOrigin],
    bp_buf: Pointer[Scalar[tdt], MutUntrackedOrigin],
    kt_buf: Pointer[Scalar[tdt], MutUntrackedOrigin],
    mt_buf: Pointer[Scalar[tdt], MutUntrackedOrigin],
    sc_buf: Pointer[Float32, MutUntrackedOrigin],
    pad_in_worker: Bool,
    m: Int,
    n: Int,
    k: Int,
    kp: Int,
    k_rem: Int,
    m_rem: Int,
    num_j_tiles: Int,
    per: Int,
    split_m: Bool,
    num_workers: Int,
    group: Int,
    mbb: Int,
    mblocks: Int,
    kc_len: Int,
    num_kblocks: Int,
    tile_elems: Int,
    bp_per_worker: Int,
    sc_per_worker: Int,
    pf_c: Bool,
    pack_sub: Int,
    pack_a: Bool,
    few_big: Bool,
    ctr: Pointer[Atomic[Int64], MutUntrackedOrigin],
    ngroups: Int,
    chunk: Int,
    np: Int,
    nt: Bool,
    mode: Int,
    ks: Int,
    ks_c: Pointer[Float32, MutUntrackedOrigin],
    ks_stride: Int,
    worker_id: Int,
):
    """One worker of the K split's two parallel passes. Modes 3 to 5 sweep
    one K slice into an f32 partial (plain, hinted B loads, pieces), mode 6
    sums the partials into C. Called from `_amx_sweep`'s closure, so the
    pool sees one closure type for every mode (a second type made the
    helpers respawn whenever a K split call followed a plain one: f16
    300x300x300 0.52x right after 300x300x5000). Not inlined there: with
    these sweep copies in the closure body the plain sweep ran slower (f16
    475x1717x1559 0.92x)."""
    if mode == 6:
        _amx_ks_reduce(
            c_view, ks_c, ks_stride, ks, 32 * mblocks, m, n,
            num_workers, worker_id,
        )
    elif mode == 5:
        _amx_ks_worker[PIECES=True, PRE=PRE](
            c_view, a_view, b_view, a_src, ac_buf, bp_buf, kt_buf, mt_buf, sc_buf, pad_in_worker, m, n, k, kp, k_rem, m_rem, num_j_tiles, per, split_m, num_workers, group, mbb, mblocks, kc_len, num_kblocks, tile_elems, bp_per_worker, sc_per_worker, pf_c, pack_sub, pack_a, few_big, ctr, ngroups, chunk, np, nt, worker_id, ks, ks_c, ks_stride,
        )
    elif mode == 4:
        _amx_ks_worker[NT=True, PRE=PRE](
            c_view, a_view, b_view, a_src, ac_buf, bp_buf, kt_buf, mt_buf, sc_buf, pad_in_worker, m, n, k, kp, k_rem, m_rem, num_j_tiles, per, split_m, num_workers, group, mbb, mblocks, kc_len, num_kblocks, tile_elems, bp_per_worker, sc_per_worker, pf_c, pack_sub, pack_a, few_big, ctr, ngroups, chunk, np, nt, worker_id, ks, ks_c, ks_stride,
        )
    else:
        _amx_ks_worker[PRE=PRE](
            c_view, a_view, b_view, a_src, ac_buf, bp_buf, kt_buf, mt_buf, sc_buf, pad_in_worker, m, n, k, kp, k_rem, m_rem, num_j_tiles, per, split_m, num_workers, group, mbb, mblocks, kc_len, num_kblocks, tile_elems, bp_per_worker, sc_per_worker, pf_c, pack_sub, pack_a, few_big, ctr, ngroups, chunk, np, nt, worker_id, ks, ks_c, ks_stride,
        )


def _amx_sweep[
    dtype: DType,
    tdt: DType,
    c_org: MutOrigin,
    a_org: ImmOrigin,
    b_org: ImmOrigin,
    s_org: ImmOrigin,
    //,
    CONVERT_A: Bool = False,
    PRE: Bool = False,
](
    c_view: Tile[dtype, c_org],
    a_view: Tile[tdt, a_org],
    b_view: Tile[dtype, b_org],
    a_src: Tile[dtype, s_org],
    ac_buf: Pointer[Scalar[tdt], MutUntrackedOrigin],
    bp_buf: Pointer[Scalar[tdt], MutUntrackedOrigin],
    kt_buf: Pointer[Scalar[tdt], MutUntrackedOrigin],
    mt_buf: Pointer[Scalar[tdt], MutUntrackedOrigin],
    sc_buf: Pointer[Float32, MutUntrackedOrigin],
    pad_in_worker: Bool,
    m: Int,
    n: Int,
    k: Int,
    kp: Int,
    k_rem: Int,
    m_rem: Int,
    num_j_tiles: Int,
    per: Int,
    split_m: Bool,
    num_workers: Int,
    group: Int,
    mbb: Int,
    mblocks: Int,
    kc_len: Int,
    num_kblocks: Int,
    tile_elems: Int,
    bp_per_worker: Int,
    sc_per_worker: Int,
    pf_c: Bool,
    pack_sub: Int,
    pack_a: Bool,
    few_big: Bool,
    ctr: Pointer[Atomic[Int64], MutUntrackedOrigin],
    ngroups: Int,
    chunk: Int,
    np: Int,
    nt: Bool,
    mode: Int,
    ks: Int,
    ks_c: Pointer[Float32, MutUntrackedOrigin],
    ks_stride: Int,
):
    """The worker sweep of `amx_bf16_gemm_geo` over its prepared buffers.
    With PRE, `b_view` is B prepacked by `PackedB`. A
    is in the tile dtype (the source, or its padded bf16 copy for f32, whose
    rows are `a_view.stride` elements apart); B and C in the storage dtype.

    With CONVERT_A each worker rounds the A block it is about to sweep from
    `a_src` (f32) into its own 32 x kc block at `ac_buf`, once per group and
    K block, and loads the tiles from there. A shared converted copy made in
    a pass before the sweep cost more than the tiles on the small shapes:
    the second fork_join, and every worker then pulling the other workers'
    rows of the copy across cores (256^3 38 us against bf16's 10 us).

    With `chunk` > 0 (rows split, one K block) the split is dynamic. Each
    group's (A block, j-tile) grid is cut into one contiguous range of units
    per worker, row-major, and `ctr` holds one cell per worker and group (64
    bytes apart) with the range still unclaimed, its end in the high 32 bits
    and its start in the low. A worker claims `chunk` units at a time from
    the front of its own range, and when that is done it claims from the
    back of the range with the most left, so the call no longer waits for the worker with the most blocks
    (sq300: 10 blocks on 4 workers went 2/3/2/3) or for a core that runs
    slow or starts late. Every worker packs the whole group anyway under the
    row split, so any worker can run any unit."""

    def worker(worker_id: Int) {imm c_view, imm a_view, imm b_view, imm bp_buf, imm kt_buf, imm mt_buf, imm sc_buf, imm pad_in_worker, imm m, imm n, imm k, imm kp, imm k_rem, imm m_rem, imm num_j_tiles, imm per, imm split_m, imm num_workers, imm group, imm mbb, imm mblocks, imm kc_len, imm num_kblocks, imm tile_elems, imm bp_per_worker, imm sc_per_worker, imm a_src, imm ac_buf, imm pf_c, imm pack_sub, imm pack_a, imm few_big, imm ctr, imm ngroups, imm chunk, imm np, imm nt, imm mode, imm ks, imm ks_c, imm ks_stride}:
        # One closure type for every mode: the fork_join pool keeps its
        # helpers per closure type, and switching types between calls
        # (a pieces shape, then a plain one) made the next calls respawn
        # them (653x238x84 0.84x right after 256x1024x800).
        comptime if CONVERT_A:
            _amx_sweep_worker[CONVERT_A=True](
                c_view, a_view, b_view, a_src, ac_buf, bp_buf, kt_buf, mt_buf, sc_buf, pad_in_worker, m, n, k, kp, k_rem, m_rem, num_j_tiles, per, split_m, num_workers, group, mbb, mblocks, kc_len, num_kblocks, tile_elems, bp_per_worker, sc_per_worker, pf_c, pack_sub, pack_a, few_big, ctr, ngroups, chunk, np, nt, worker_id, worker_id, ks_c, 0,
            )
        else:
            if mode >= 3:
                _amx_ks_dispatch[PRE=PRE](
                    c_view, a_view, b_view, a_src, ac_buf, bp_buf, kt_buf, mt_buf, sc_buf, pad_in_worker, m, n, k, kp, k_rem, m_rem, num_j_tiles, per, split_m, num_workers, group, mbb, mblocks, kc_len, num_kblocks, tile_elems, bp_per_worker, sc_per_worker, pf_c, pack_sub, pack_a, few_big, ctr, ngroups, chunk, np, nt, mode, ks, ks_c, ks_stride, worker_id,
                )
            elif mode == 2:
                _amx_sweep_worker[PIECES=True, PRE=PRE](
                    c_view, a_view, b_view, a_src, ac_buf, bp_buf, kt_buf, mt_buf, sc_buf, pad_in_worker, m, n, k, kp, k_rem, m_rem, num_j_tiles, per, split_m, num_workers, group, mbb, mblocks, kc_len, num_kblocks, tile_elems, bp_per_worker, sc_per_worker, pf_c, pack_sub, pack_a, few_big, ctr, ngroups, chunk, np, nt, worker_id, worker_id, ks_c, 0,
                )
            elif mode == 1:
                # The deferred block end runs in its own copy of the worker
                # (see the block end in `_amx_sweep_worker`), so the other
                # hinted-B shapes keep their code as it was.
                var dfr = False
                comptime if (dtype == DType.bfloat16 and _HAS_AVX512_BF16) or (dtype == DType.float16 and _HAS_AMX_FP16_TARGET):
                    # Not under 9 K steps (`shallow_nt` in the geometry):
                    # there it lost cold calls (1500x1001x227 0.90x).
                    dfr = kc_len <= 704 and kc_len >= 32 * _AMX_NT_MIN_STEPS and (
                        pack_a
                        or ((a_view.stride * 2) % 64 == 0 and Int(a_view.ptr) % 64 == 0)
                    )
                if dfr:
                    _amx_sweep_worker[NT=True, PRE=PRE, DFR=True](
                        c_view, a_view, b_view, a_src, ac_buf, bp_buf, kt_buf, mt_buf, sc_buf, pad_in_worker, m, n, k, kp, k_rem, m_rem, num_j_tiles, per, split_m, num_workers, group, mbb, mblocks, kc_len, num_kblocks, tile_elems, bp_per_worker, sc_per_worker, pf_c, pack_sub, pack_a, few_big, ctr, ngroups, chunk, np, nt, worker_id, worker_id, ks_c, 0,
                    )
                else:
                    _amx_sweep_worker[NT=True, PRE=PRE](
                        c_view, a_view, b_view, a_src, ac_buf, bp_buf, kt_buf, mt_buf, sc_buf, pad_in_worker, m, n, k, kp, k_rem, m_rem, num_j_tiles, per, split_m, num_workers, group, mbb, mblocks, kc_len, num_kblocks, tile_elems, bp_per_worker, sc_per_worker, pf_c, pack_sub, pack_a, few_big, ctr, ngroups, chunk, np, nt, worker_id, worker_id, ks_c, 0,
                    )
            else:
                # The balanced column split runs in its own copy of the
                # worker, so the plain sweep's code stays as it was (inline,
                # its checks cost plain bf16 calls 5-12% on another host).
                comptime if dtype == DType.bfloat16 and not PRE:
                    if not split_m and num_kblocks == 1 and _amx_split_2d_test(
                        split_m, num_workers, mblocks, num_j_tiles, k
                    ) and _amx_2d_handover[dtype](mblocks, num_j_tiles, k):
                        _amx_sweep_worker_bal[PRE=PRE](
                            c_view, a_view, b_view, a_src, ac_buf, bp_buf, kt_buf, mt_buf, sc_buf, pad_in_worker, m, n, k, kp, k_rem, m_rem, num_j_tiles, per, split_m, num_workers, group, mbb, mblocks, kc_len, num_kblocks, tile_elems, bp_per_worker, sc_per_worker, pf_c, pack_sub, pack_a, few_big, ctr, ngroups, chunk, np, nt, worker_id, worker_id, ks_c, 0,
                        )
                        return
                # A ragged N over at most two row blocks runs its own copy
                # of the worker (see `_amx_sweep_worker_rag`).
                comptime if dtype == DType.bfloat16 and not PRE:
                    if n % 32 != 0 and mblocks <= 2:
                        _amx_sweep_worker_rag[PRE=PRE](
                            c_view, a_view, b_view, a_src, ac_buf, bp_buf, kt_buf, mt_buf, sc_buf, pad_in_worker, m, n, k, kp, k_rem, m_rem, num_j_tiles, per, split_m, num_workers, group, mbb, mblocks, kc_len, num_kblocks, tile_elems, bp_per_worker, sc_per_worker, pf_c, pack_sub, pack_a, few_big, ctr, ngroups, chunk, np, nt, worker_id, worker_id, ks_c, 0,
                        )
                        return
                _amx_sweep_worker[PRE=PRE](
                    c_view, a_view, b_view, a_src, ac_buf, bp_buf, kt_buf, mt_buf, sc_buf, pad_in_worker, m, n, k, kp, k_rem, m_rem, num_j_tiles, per, split_m, num_workers, group, mbb, mblocks, kc_len, num_kblocks, tile_elems, bp_per_worker, sc_per_worker, pf_c, pack_sub, pack_a, few_big, ctr, ngroups, chunk, np, nt, worker_id, worker_id, ks_c, 0,
                )

    fork_join(worker, num_workers)
