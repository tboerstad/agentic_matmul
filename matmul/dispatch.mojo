"""Shape-based kernel dispatch: route each GEMM to its fastest kernel.

`matmul_dispatch` is the package's entry point. It routes a C = A * B to one
of the kernels in `packed.mojo`, `gemv.mojo`, `nopack.mojo`, or `amx.mojo`
based on the shape (and dtype), using the cache-aware heuristics defined
here. Each regime helper below picks the kernel + tile (KC, TILE_N, MR,
SHARED_A) that measured fastest for its shape band; the measurement tables
behind every pick live in README.md and docs/DESIGN.md.
"""

from matmul.amx import (
    _amx_geometry_bf16,
    amx_bf16_gemm_geo,
    amx_awake,
    amx_note_awake,
    _HAS_AMX_FP16_TARGET,
    _HAS_AVX512_BF16,
    amx_bf16_gemm,
    amx_f16_hilo_gemm,
    f16_hilo_ok,
    amx_bf16_ksplit_few,
    amx_bf16_usable,
    amx_few_rows_ks,
    amx_f32_shape_ok,
    amx_shape_ok_for,
    amx_small_bf16_ok,
    amx_usable,
)
from matmul.cpu_cache import l2_cache_size, physical_cores
from matmul.kpack import ksplit_packed_gemm
from matmul.dotrows import dot_ksplit_gemm, dot_ksplit_ok, dot_rows_gemm, dot_rows_ok, dot_rows_work, dot_split_pays
from matmul.fork_join import loop_under_way, pool_free, pool_is_warm, pool_ready, pool_warm_peek, sole_begin, sole_end
from matmul.gemv import decode_gemv, gemv_cols_gemm, gemv_cols_ok
from matmul.bf16few import bf16_bands_try, bf16_few_gemm, bf16_few_try, bf16_row_bands_try
from matmul.f16pick import f16_pick_range, f16_pick_try
from matmul.bf16pick import PICK_AVX, bf16_four_range, bf16_four_try, bf16_pick, bf16_pick_gemm, bf16_pick_range
from matmul.bf16rows import bf16_loop_gemm, bf16_rows_gemm, bf16_rows_ok, bf16_rows_workers, bf16_short_ok, bf16_short_sweep_ok, bf16_small_ok, bf16_sweep_cold_ok
from matmul.f16rows import f16_rows_try
from matmul.hilofew import f16_few_gemm, f16_few_try
from matmul.hiloring import f16_ring_now, f16_ring_run
from matmul.hiloslices import f16_slices_try
from matmul.hilo import f16_hilo_gemm, f16_hilo_gemm_ok, f16_hilo_loop_ok, f16_hilo_small_ok
from matmul.kblock import prefetch_ncols_gemm
from matmul.bfrows import BF16_NCOLS_KMAX, bf16_ksplit_gemm, bf16_ncols_gemm
from matmul.ksplit import ksplit_gemm, widen_ksplit_gemm
from matmul.matrix import Matrix
from matmul.microkernel import compute_dtype
from matmul.nopack import nopack_gemm, nopack_jbe_gemm, nopack_ncols_gemm, nopack_zy_gemm, serial_gemm
from matmul.precision import Precision
from matmul.packed import (
    colband_gemm,
    pack_b_all_msplit,
    pack_b_only_2d,
    packed_gemm,
    packed_ksplit_gemm,
)
from matmul.onerow import one_row_gemm
from matmul.fewsums import few_sums_gemm, few_sums_ok
from matmul.rowdot import ROWDOT_MAX_N, rowdot_gemm
from matmul.colblock import row_order_gemm, row_order_ok
from matmul.packtile import (
    pack_tile_bands,
    pack_tile_gemm,
    pack_tile_ok,
    pack_tile_split_gemm,
    whole_tiles_lead,
)
from matmul.rowstream import (
    row_stream_gemm,
    row_stream_l2_gemm,
    row_stream_l2_ok,
    row_stream_ok,
    row_stream_small_gemm,
    row_stream_small_ok,
)
from matmul.shortk import SHORT_MAX_K, short_k_bands
from matmul.smalltile import _ptr, chunk_sweep_gemm, deep_sweep_ok, few_rows_gemm, row_bands_gemm, small_cols_gemm, small_gemm, small_rows_gemm, small_sweep_ok
from matmul.trial import trial_begin, trial_end, trial_enter, trial_leave
from matmul.widestream import wide_stream_gemm, wide_stream_ok
from matmul.widedots import WIDE_DOT_TRY_N, wide_dots_try
from matmul.widen import widen_acquire, widen_inputs, widen_output, widen_release
from std.math import ceildiv
from std.sys import CompilationTarget, num_physical_cores, simd_width_of, size_of


# 16-register x86 (AVX2/FMA without AVX-512F) spills the 24-accumulator 6x4
# tile, so dispatch selects 12-accumulator tiles (4x3 and 6x2) there.
comptime _IS_16_REG = (
    CompilationTarget.is_x86() and not CompilationTarget.has_avx512f()
)


# ===========================================================================
# The standard packed tile
# ===========================================================================


@always_inline
def _prefill[
    dtype: DType, KC: Int, TILE_N: Int, SHARED_A: Bool = False,
    PACK_A: Bool = True, FAST: Bool = False
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype]):
    """The packed GEMM at its standard 6 x (4*NELTS) register tile (KU=2).
    KC, TILE_N, SHARED_A and PACK_A are the only levers that vary across
    shapes, so naming the rest here keeps each dispatch branch a one-liner."""
    comptime NELTS = simd_width_of[compute_dtype[dtype, FAST]()]()
    # f64 over one K-panel unrolls K by 4: 1.02-1.08x on 1024^3-1500^3 (no
    # spills at 6x4). Over two or more panels it lost (1500x1500x4100 0.88x,
    # a 4096 panel and a 4-deep one), so those keep KU=2.
    comptime if dtype == DType.float64:
        if a.cols <= KC:
            packed_gemm[dtype, 6, 4 * NELTS, KC, 4, TILE_N, SHARED_A, PACK_A, FAST=FAST](c, a, b)
            return
    packed_gemm[dtype, 6, 4 * NELTS, KC, 2, TILE_N, SHARED_A, PACK_A, FAST=FAST](c, a, b)


@always_inline
def _prefill_kc[
    dtype: DType, TILE_N: Int, SHARED_A: Bool = False, PACK_A: Bool = True, FAST: Bool = False
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype], kc: Int):
    """Run `_prefill` at the comptime KC rung nearest the runtime cache-aware
    `kc`. KC must be a compile-time constant for the micro-kernel, so the
    measured rungs {512, 1024, 2048, 4096} are spelled out here, snapping
    down. A `kc` that covers all of K asks for one K-panel, so it snaps up
    to the rung that holds K instead (the kernel runs kc = K at runtime):
    snapped down, K = 1504 ran as two panels and lost 5-7% (f64)."""
    var k = a.cols
    if kc >= k and k <= 4096:
        if k > 2048:
            _prefill[dtype, 4096, TILE_N, SHARED_A, PACK_A, FAST=FAST](c, a, b)
        elif k > 1024:
            _prefill[dtype, 2048, TILE_N, SHARED_A, PACK_A, FAST=FAST](c, a, b)
        elif k > 512:
            _prefill[dtype, 1024, TILE_N, SHARED_A, PACK_A, FAST=FAST](c, a, b)
        else:
            _prefill[dtype, 512, TILE_N, SHARED_A, PACK_A, FAST=FAST](c, a, b)
        return
    if kc >= 4096:
        _prefill[dtype, 4096, TILE_N, SHARED_A, PACK_A, FAST=FAST](c, a, b)
    elif kc >= 2048:
        _prefill[dtype, 2048, TILE_N, SHARED_A, PACK_A, FAST=FAST](c, a, b)
    elif kc >= 1024:
        _prefill[dtype, 1024, TILE_N, SHARED_A, PACK_A, FAST=FAST](c, a, b)
    else:
        _prefill[dtype, 512, TILE_N, SHARED_A, PACK_A, FAST=FAST](c, a, b)


@always_inline
def _prefill_16[
    dtype: DType, KC: Int, TILE_N: Int, SHARED_A: Bool = False,
    PACK_A: Bool = True, MR: Int = 4, FAST: Bool = False
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype]):
    """The packed GEMM at a 16-register AVX2 tile (KU=4). The default is
    4 x (3*NELTS), keeping 12 accumulators and 3 B vectors in 16 YMM
    registers with zero spills. MR=6 selects the 6 x (2*NELTS) tile, also 12
    accumulators, for M = 6: the 4-row tile would run two of the six rows
    through the masked tail kernel."""
    comptime assert MR == 4 or MR == 6, "MR is 4 or 6"
    comptime NELTS = simd_width_of[compute_dtype[dtype, FAST]()]()
    comptime NR = (12 // MR) * NELTS
    packed_gemm[dtype, MR, NR, KC, 4, TILE_N, SHARED_A, PACK_A, FAST=FAST](c, a, b)


@always_inline
def _prefill_kc_16[
    dtype: DType, TILE_N: Int, KC_CAP: Int, SHARED_A: Bool = False,
    PACK_A: Bool = True, FAST: Bool = False
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype]):
    """Run `_prefill_16` at the deepest KC rung in {512, 1024, 2048} that is
    at most min(K, KC_CAP), snapping down like `_prefill_kc`. KC_CAP is a
    compile-time cap (1024 or 2048), so each caller instantiates only the
    rungs it can reach."""
    comptime assert KC_CAP == 1024 or KC_CAP == 2048, "KC_CAP is 1024 or 2048"
    var k = a.cols
    comptime if KC_CAP >= 2048:
        if k >= 2048:
            _prefill_16[dtype, 2048, TILE_N, SHARED_A, PACK_A, FAST=FAST](c, a, b)
            return
    if k >= 1024:
        _prefill_16[dtype, 1024, TILE_N, SHARED_A, PACK_A, FAST=FAST](c, a, b)
    else:
        _prefill_16[dtype, 512, TILE_N, SHARED_A, PACK_A, FAST=FAST](c, a, b)


# ===========================================================================
# Cache-aware tile heuristics
#
# Each picks a KC (K-panel depth) or a routing budget from the detected L2 so
# the working set stays cache-resident across machines. The measurement tables
# behind these numbers live in docs/DESIGN.md.
# ===========================================================================


def _l2_resident_kc[dtype: DType, FAST: Bool = False](tile_n: Int, k: Int) -> Int:
    """Cache-aware KC for the packed GEMM's large-M band: size the packed-B
    tile (TILE_N x KC) to HALF the per-core L2, then cap the panel depth at
    16 KB per packed column (KC=2048 in f64, the depth the band was tuned
    at). The B tile shares L2 with the A panel sweeping through it and the
    C tiles, so a tile sized to the whole L2 evicts its own operands: on the
    1 MB/core machine an f32 K=4096 shape ran 0.84 vs linalg with the
    whole-L2 KC=4096 tile and 0.99 with the half-L2 KC=2048 (the 2 MB/core
    machine's picks all land on the cap and are unchanged). See docs/DESIGN.md
    "_l2_resident_kc".

    The packed tile is sized in COMPUTE-dtype elements: bf16 packs its B
    panels as f32, so its resident tile has f32 bytes even though the source
    matrix is bf16."""
    comptime elem = size_of[Scalar[compute_dtype[dtype, FAST]()]]()
    var cap = 16384 // elem
    var l2 = l2_cache_size()
    if l2 == 0:
        return min(cap, k)
    return min(min(l2 // (2 * tile_n * elem), k), cap)


def _box_l2_budget() -> Int:
    """Upper bound (bytes of B = k*n) for routing an M-dominant box to the
    no-pack `nopack_gemm`. That kernel re-reads all of B once per MR-row
    block, so B must stay L2-resident alongside the A panel, C, and prefetch
    headroom across the whole M-sweep, which holds only while B is ~1/3 of L2.
    Falls back to 512 KB when L2 is undetectable."""
    var l2 = l2_cache_size()
    if l2 == 0:
        return 1 << 19
    return l2 // 3


def _l2_nine_sixteenths() -> Int:
    """9/16 of the L2 in bytes (2 MB assumed when undetectable): the B bound
    of the f32 row-parallel no-pack route at 129-256 columns."""
    var l2 = l2_cache_size()
    if l2 == 0:
        l2 = 2 << 20
    return (9 * l2) // 16


def _box_fits_l2[dtype: DType, FAST: Bool = False](m: Int, n: Int, k: Int) -> Bool:
    """True for a small M-dominant box (m >= 64, m >= n) whose B = k*n stays
    L2-resident, where the no-pack M-parallel kernel beats the packed path.
    Two-tier on 32-register targets: a compile-time 512 KB cut (no cpuid on
    the few-us shapes) then the L2-adaptive B <= L2/3 cut. On 16-register
    x86 parts (whose L2 may be 256 KB), always check the detected L2/3 budget
    so 256-512 KB operands go straight to the packed path. m >= n keeps it
    off every wide headline shape. docs/DESIGN.md "_box_l2_budget".

    Routing bytes use the COMPUTE dtype so bf16 and widened f16 take the same
    route as f32 on every shape."""
    var b_bytes = k * n * size_of[Scalar[compute_dtype[dtype, FAST]()]]()
    comptime if _IS_16_REG:
        return m >= 64 and m >= n and b_bytes <= _box_l2_budget()
    else:
        return (
            m >= 64
            and m >= n
            and (b_bytes <= (1 << 19) or b_bytes <= _box_l2_budget())
        )


def _chunk_sweep_ok[dtype: DType](m: Int, n: Int, k: Int) -> Bool:
    """Whether `chunk_sweep_gemm` beats the other f32 and f64 kernels on one core.
    The no-pack tiles read a tile of B all the way down K for every row block: at a
    K of 300 and 2 vectors in f64 that is 38 KB, which leaves no room in the L1 for
    the rows of A. MKL was up to 1.25x ahead there.

    Granite Rapids VM, one process, 1100 random shapes per dtype, mean 1.06x with
    1-3% of the shapes under 0.93x: up to 1.2-1.3x with 2 vectors of columns. A
    last vector of half its lanes or less loses to the half-vector tiles on 1 to 3
    vectors (f32 0.89x, 0.93x), and an A near the L2 or past it to the kernels that
    read A once (0.8-0.9x).

    `deep_sweep_ok` adds 7 to 15 rows with a K past 512."""
    comptime W = simd_width_of[dtype]()
    comptime ELEM = size_of[Scalar[dtype]]()
    var vecs = ceildiv(n, W)
    if deep_sweep_ok[dtype](m, n, k):
        # The row stream holds what it had (f64 10x45x950 0.90x).
        return not row_stream_l2_ok[dtype](m, n, k)
    if m < 16 or k < 200 or n < 9 or vecs > 7 or whole_tiles_lead[dtype](m, n, k):
        return False
    var l2 = l2_cache_size()
    if m * k * ELEM > l2 * 3 // 4 or n * k * ELEM > l2 // 4:
        return False
    var tail = n - (vecs - 1) * W
    var half = tail <= W // 2
    comptime if dtype == DType.float64:
        return vecs >= 2 and not (half and vecs <= 3)
    if vecs == 4:
        return tail < W or m < 200
    if vecs <= 3:
        return not half
    return vecs <= 6 and tail == W


def _one_core_sweep_ok[dtype: DType](m: Int, n: Int, k: Int) -> Bool:
    """Whether the even tiles of matmul/smalltile.mojo beat the other f32 and
    f64 kernels on one core past 2^20 multiply-adds. Each column tile of B stays
    in the L1 down all the rows, and a prefetch hides the way to the next one.
    Granite Rapids VM, separate processes in turns.

    K of 16 to 64, any N: f64 / f32 18x3012x26 1.15x / 1.20x, 63x4000x28 1.17x /
    1.16x, 108x1500x28 1.04x in both. C is written in short pieces of many rows,
    which loses once C is past the L2, or a smaller share of it on a taller C
    (f64 216x1500x16 0.60x, f32 216x4000x16 0.67x, 105x4952x22 0.86x).

    K to 128 (200 up to 110 rows) and N of 5 vectors to 500 columns: mean 1.05x,
    f32 377x87x72 1.10x, f64 600x109x110 1.10x. The packed kernel wins on a
    deeper K (f64 600x150x180 0.86x) and with A past half the L2 (f64
    1500x109x130 0.93x). In f64 its 4-vector tiles also win past 110 rows where
    they cut N evenly or into a last one of 3 vectors (225x255x123 0.90x,
    418x446x75 0.93x), and always at 10 to 12 vectors."""
    comptime W = simd_width_of[dtype]()
    comptime ELEM = size_of[Scalar[dtype]]()
    if m < 9 or k < 16 or whole_tiles_lead[dtype](m, n, k) or not small_sweep_ok[dtype](m, n, k):
        return False
    var l2 = l2_cache_size()
    var vecs = ceildiv(n, W)
    var even4 = dtype == DType.float64 and vecs >= 10 and (
        vecs == 10 or (vecs + 1) % 4 <= 1
    ) and (m > 110 or vecs <= 12)
    if k <= 64:
        var c_max = l2 if m <= 64 else (l2 * 3 // 4 if m <= 110 else l2 // 2)
        return m * n * ELEM <= c_max and not (even4 and n <= 200)
    return (
        k <= (200 if m <= 110 else 128)
        and vecs > 4
        and n <= 500
        and m * k * ELEM <= l2 // 2
        and not even4
    )


def _one_core_band_ok[dtype: DType](m: Int, n: Int, k: Int) -> Bool:
    """Whether `colband_gemm` with 6 x 4-vector tiles and 512-deep K chunks
    beats the other f32 and f64 kernels on one core. It packs B a tile at a time
    under the first row block's FMAs, so the misses on B overlap the
    arithmetic, and reads A in place. Granite Rapids VM, separate processes in
    turns.

    f64: 40 to 300 rows, N from 300 (600 under 45 rows) and K from 200 read
    1.02-1.2x (69x368x1133 1.05x, 64x500x1000 1.11x, 100x1500x300 1.17x). f32
    gains 1.02-1.2x from 640 columns, or 300 if they fill whole vectors: a
    ragged last panel runs on a copy, which costs most on a narrow N (69x200x500
    0.82x). From 33 rows a wide N and a deep K left the other kernels at half
    speed (33x6000x2048 1.7x). Up to 32 rows the row stream wins, past 300 rows
    the packed kernels are level, and so they are on a B of about 90 MB in f64
    (96x11008x2048 0.94x)."""
    comptime W = simd_width_of[dtype]()
    comptime F64 = dtype == DType.float64
    if m < 33 or m > 300 or k < 200 or n < 300:
        return False
    if n * k * size_of[Scalar[dtype]]() > (24 if F64 else 48) * l2_cache_size():
        return False
    if m < 40:
        return n >= 4000 and k >= 900
    comptime if F64:
        return m >= 45 or n >= 600
    else:
        return n >= 1400 or (m >= 45 and (n >= 640 or n % W == 0))


@always_inline
def _tiny_widened[
    dtype: DType
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype]):
    """An f16 or bf16 product under 2^15 multiply-adds that accumulates in f32,
    on one core. The 12x1 tile alone runs nearly all of them, since each kernel
    more costs its first call an instruction miss: from 5 rows and about 1000
    multiply-adds 1.70x in a loop and 1.32x right after an f32 300^3 call (31
    random f16 shapes, 0.91x at worst). For fewer the converted copy of A costs
    more than it saves."""
    var m = a.rows
    var n = c.cols
    var work = m * n * a.cols
    if m >= 2 and m < 16 and n >= 64 and work >= 8000:
        serial_gemm[dtype, 6, 4, WIDEN=True, WIDEN_B=False](c, a, b)
    elif (m >= 5 and work >= (1000 if n <= 16 else 1500)) or (m >= 3 and n <= 16 and work >= 4096):
        if m >= 16:
            serial_gemm[dtype, 12, 1, WIDEN=True](c, a, b)
        else:
            serial_gemm[dtype, 12, 1, WIDEN=True, WIDEN_B=False](c, a, b)
    else:
        serial_gemm[dtype, 6, 2](c, a, b)


@always_inline
def _tiny_split[
    dtype: DType
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype], mnk: Int) -> Bool:
    """Run a small f32/f64 product that would stay on one core on all of them,
    if its shape gains from that and the pool is up. Returns whether it ran the
    product.
    The test on `mnk` keeps the tiniest products free of a function call."""
    if mnk < (1 << 12):
        return False
    return _tiny_split_try[dtype](c, a, b)


@no_inline
def _few_rows_split_try[
    dtype: DType
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype]) -> Bool:
    """Split the columns of 2 to 7 rows over the cores while the pool is up, or
    return False. Work is counted as in `_tiny_split_try`. Such products of 1 to 3
    us ran on one core. It pays earlier with fewer rows, as each core then reads
    less of A.

    Emerald Rapids, 4 cores, separate processes in loops, random shapes in this
    range: 1.27x in f64 and 1.2x in f32, up to 2.3x. With a K under 40 or 8 rows
    and more the other splits are ahead, most of all right after a large product
    (f64 11x831x7 0.53x)."""
    var m = c.rows
    var k = a.cols
    var vecs = ceildiv(c.cols, simd_width_of[dtype]())
    var cores = physical_cores()
    if m < 2 or m > 7 or vecs < 2 * cores or vecs >= 120 or k < 40 or k > 512 or cores == 1:
        return False
    # Wider f32 products already had a split that is level or ahead (2x966x108
    # 0.86x).
    if dtype == DType.float32 and vecs > 28:
        return False
    # For 4 cores, and the same share per core on more.
    var work = m * vecs * (k + 6) * 4 // max(cores, 4)
    if work < (7400 if m == 2 else 9000 if m <= 4 else 12000):
        return False
    if work > (40000 if m >= 5 and dtype == DType.float64 else 19000):
        return False
    if not (pool_ready(cores) or loop_under_way()):
        return False
    var alone = sole_begin()
    var split = alone and pool_free()
    if split:
        small_cols_gemm(c, a, b, cores)
    sole_end()
    return split


@no_inline
def _tiny_split_try[
    dtype: DType
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype]) -> Bool:
    """See `_tiny_split`. Work is counted in vectors of C times K + 6, the 6
    for the loads and stores of C. Measured on Granite Rapids with 4 cores on
    random products of 2^12.5 to 2^19.5 multiply-adds, against one core.

    Rows are split from 12000 units of work with 16 rows or more, from 16000
    with 12-15 (a band is then 3 rows) and from 8000 with 300 or more, where C
    is long and N is short: 1.25x on average in f64 and 1.29x in f32, up to
    4x. Columns are split when C is wide, 120 vectors or more and at least 8
    per row: 1.36x and 1.27x. Under 12000 units a wide product still gained in
    a loop, but lost up to 20% right after a large one.

    With N in one vector the same sweep also runs when one core has to do: at
    K 2-7 it is 1.5x as fast as the serial kernel that would run otherwise."""
    var m = c.rows
    var k = a.cols
    var vecs = ceildiv(c.cols, simd_width_of[dtype]())
    if 1 <= k <= SHORT_MAX_K and m >= 16 and _short_k_try[dtype](c, a, b):
        return True
    if m < 8 and vecs < 120:
        return _few_rows_split_try[dtype](c, a, b)
    # The floors are for 4 cores: with more, each needs its share of work.
    var work = m * vecs * (k + 6) * 4 // max(physical_cores(), 4)
    if work < 8000:
        return False
    var cols = vecs >= 120 and vecs >= 8 * m
    if cols:
        if work < 12000:
            return False
    elif not (
        m >= 300 or (m >= 16 and work >= 12000) or (m >= 12 and work >= 16000)
    ):
        return False
    var split = False
    # Waking a sleeping pool costs more than the product, except in a loop.
    if physical_cores() > 1 and (
        pool_ready(physical_cores()) or loop_under_way()
    ):
        # Several threads calling at once each keep to their own core.
        var alone = sole_begin()
        split = alone and pool_free()
        if split:
            if cols:
                small_cols_gemm(c, a, b)
            else:
                small_rows_gemm(c, a, b)
        sole_end()
    if not split and vecs == 1:
        small_gemm(c, a, b)
        return True
    return split


@no_inline
def _short_k_large_ok[dtype: DType](n: Int, k: Int, c_bytes: Int) -> Bool:
    """Whether bands of rows with B in registers beat the routes below from 2^19
    units of work on (see `_short_k_try`). Those split a narrow N too coarsely,
    and an f32 K of 5 to 7 fell between two of their rules: 3000x300x7 ran at 80
    GFLOPS on 4 cores where MKL has 400.

    Granite Rapids VM, 4 cores, separate processes, random shapes in a loop. Few
    columns: f32 1.14x over 90 shapes (1.5-1.8x up to 2 vectors), f64 1.1-1.8x up to
    8 vectors and level from there. f32 with K 5 to 7: 1.1-1.9x under 4.5 MB of
    C, up to 384 columns and with a B past what the no-pack rule takes. In between
    that rule is ahead (1182x2242x7 2.35x of the old route against 2.04x here), and
    some shapes of 700 to 1400 columns lost (2414x736x7 0.83x). A C past 57 MB
    is unmeasured."""
    if k < 2 or c_bytes > (60 << 20):
        return False
    comptime W = simd_width_of[dtype]()
    var vecs = ceildiv(n, W)
    # The half-vector tiles have these (f64 28035x17x12 0.56x, f32 31524x35x12
    # 0.86x).
    if vecs == 3 and k >= 10 and 2 * n <= 5 * W:
        return False
    comptime if dtype == DType.float64:
        return vecs <= 8
    if 5 <= k <= 7 and (c_bytes <= (9 << 19) or n * k > 65536):
        return True
    return vecs <= (24 if k < 8 else 16)


def _few_rows_ok[dtype: DType](m: Int, n: Int, k: Int) -> Bool:
    """f32 and f64 with 2 to 12 rows on one core over a B that fits the L2 but
    not the L1: `few_rows_gemm`, which prefetches B (matmul/smalltile.mojo). Each
    element of B feeds only a few FMAs, so the time goes into bringing B in.

    Granite Rapids, separate processes in a loop, random shapes: 1.2x on
    average with 2-6 rows. A smaller B, K under 48 and most B past the L2 came
    out level or behind. From 7 rows only a B of a quarter to 3/4 of the L2 gains
    (f64 1.07x, f32 1.14x), and f64 with 9 or 10 rows is level."""
    comptime W = simd_width_of[dtype]()
    if m > 12 or k < 48 or n <= (W if dtype == DType.float64 or m >= 4 else 2 * W):
        return False
    var b_kb = (n * k * size_of[Scalar[dtype]]()) >> 10
    var l2_kb = (l2_cache_size() if l2_cache_size() > 0 else (2 << 20)) >> 10
    if m <= 6:
        # A deep K with a B near the size of the L2 has faster kernels (f32
        # 6x650x850 0.81x, f64 6x450x568 0.87x).
        comptime if dtype == DType.float64:
            if m == 6 and k > 100 and b_kb > l2_kb * 4 // 5:
                return False
        else:
            if m >= 4 and k > 400 and b_kb > l2_kb * 4 // 5:
                return False
        return (70 if m <= 4 else 150) <= b_kb <= l2_kb + l2_kb // 4
    if dtype == DType.float64 and 9 <= m <= 10:
        return False
    return l2_kb // 4 <= b_kb <= l2_kb * 3 // 4


def _short_k_try[
    dtype: DType
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype]) -> Bool:
    """f32 and f64 with K up to 14 and 16 rows or more, B in registers
    (matmul/shortk.mojo): one core, or a band of rows per core. Returns whether
    it ran the product.

    Work is counted as in `_tiny_split_try`. Granite Rapids, 4 cores, 1400
    random shapes with one core, split rows and split columns timed in turns:
    the bands gain from 9500 units, about 1.4 us on one core: 1.2-1.6x at 12000,
    2x at 2^15 and 3x at 2^16. From 2^19 units `_short_k_large_ok` has the shapes
    that still gain."""
    var m = c.rows
    var k = a.cols
    var cores = physical_cores()
    var work = m * ceildiv(c.cols, simd_width_of[dtype]()) * (k + 6)
    var c_bytes = m * c.cols * size_of[Scalar[dtype]]()
    if cores == 1:
        # Past 64 MB of C it came out mixed (Granite Rapids, f32 3929x4746x3
        # 0.83x, f64 1039x8112x5 0.93x).
        if c_bytes > (64 << 20):
            return False
        if c_bytes > (1 << 20) and k >= 10:
            # Two vectors of columns and up to half of a third: the routes with
            # half-vector tiles win (f64 28000x17x12 0.89x, f32 28000x33x12
            # 0.81x).
            comptime W = simd_width_of[dtype]()
            if 2 * W < c.cols and 2 * c.cols <= 5 * W:
                return False
            # A wide N that goes to matmul/rowstream.mojo (24x8000x14 0.90x).
            if dtype == DType.float64 and k >= 12 and m <= 32 and row_stream_ok[dtype](m, c.cols, k):
                return False
        small_gemm(c, a, b)
        return True
    if work >= (1 << 19):
        if m < 4 * cores or not _short_k_large_ok[dtype](c.cols, k, c_bytes):
            return False
        short_k_bands[dtype](
            _ptr(c), c.cols, _ptr(a), k, _ptr(b), c.cols, m, c.cols, k, cores
        )
        return True
    # K 12-14 split better with the tiles of the older routes (f32 48x301x14
    # 0.9x here).
    if k > 11:
        return False
    # Past the serial cutoff of the cascade, products that don't split here go
    # on to its threaded routes.
    var large = m * c.cols * k >= (1 << 19)
    # The floor is for 4 cores: with more, each needs its share of work.
    if work * 4 >= 9500 * max(cores, 4):
        # From about 25 us on one core a sleeping pool is always worth waking,
        # from 3 us with another call just before, under that only in a loop. A
        # large product doesn't ask, as the question makes the pool look warm to
        # the cascade.
        if (
            work >= (1 << 18)
            or pool_ready(cores)
            or (not large and (pool_is_warm() if work >= 20000 else loop_under_way()))
        ):
            var alone = sole_begin()
            var split = alone and pool_free()
            if split:
                short_k_bands[dtype](
                    _ptr(c), c.cols, _ptr(a), k, _ptr(b), c.cols, m, c.cols, k, cores
                )
            sole_end()
            if split:
                return True
    if large:
        return False
    small_gemm(c, a, b)
    return True


@always_inline
def _tiles_beat_dots[
    dtype: DType, precision: Precision
](m: Int, n: Int, k: Int) -> Bool:
    """Whether an f32 product with over 8 columns goes to the AMX tiles, as
    `on_amx` in `_cascade` says, instead of the dot products."""
    comptime if dtype == DType.float32 and precision == Precision.FAST:
        return (
            n > 8
            and m * n * k >= (1 << 15)
            and amx_f32_shape_ok(m, n, k)
            and amx_bf16_usable()
        )
    return False


@always_inline
def _dots_may_split(work: Int, cores: Int) -> Bool:
    """Whether dot products of this size use all cores now: from 2^17 FMAs
    always, from 2^14 also in a loop of calls that let the helpers fall asleep,
    and below that while the pool is up."""
    if work >= (1 << 17):
        return True
    if work >= (1 << 14):
        return pool_is_warm()
    return pool_ready(cores) or loop_under_way()


@no_inline
def _dot_rows[
    dtype: DType
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype]):
    """`dot_rows_gemm` on one core or, where `dot_split_pays`, on all."""
    var cores = physical_cores()
    var work = dot_rows_work[dtype](a.rows, c.cols, a.cols)
    if cores == 1 or not dot_split_pays[dtype](a.rows, c.cols, a.cols):
        dot_rows_gemm(c, a, b, 1)
    elif work >= (1 << 17):
        dot_rows_gemm(c, a, b, cores)
    else:
        var up = _dots_may_split(work, cores)
        var alone = sole_begin()
        dot_rows_gemm(c, a, b, cores if up and alone and pool_free() else 1)
        sole_end()


@no_inline
def _dot_ksplit[
    dtype: DType
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype]):
    """`dot_ksplit_gemm` with a piece of K per core, also where one core does
    them all, so that the result is the same."""
    var cores = physical_cores()
    var work = dot_rows_work[dtype](a.rows, c.cols, a.cols)
    var up = _dots_may_split(work, cores)
    var alone = sole_begin()
    dot_ksplit_gemm(c, a, b, cores, up and ((alone and pool_free()) or work >= (1 << 17)))
    sole_end()


@always_inline
def _row_bands_ok[dtype: DType](m: Int, n: Int, k: Int) -> Bool:
    """f32 and f64 from 2^19 multiply-adds with K up to 160: a band of rows per
    core, B read in place in tall tiles. The routes below pack B, or read it in
    shorter tiles. Under 2^21 the bands are static (`small_rows_gemm`), and
    from there on a core that is done helps one that is well behind
    (`row_bands_gemm`). With another program on one core, static bands were
    level under 2^21 and read 0.8-0.9x above. Helping moves C and A between
    the cores, which cost more than it gave under 2^21 and at a K under 32
    (f32 314x262x16 0.77x).

    Granite Rapids VM, 4 cores, separate processes, random shapes in a loop:
    f32 1.03-1.06x and f64 1.02-1.10x by size, with single shapes up to 1.8x.
    After a pause the helpers wake one by one, and bands wait for the last of
    them (f32 1229x334x31 0.81x), so the caller asks for helpers that are up.
    More than 4 cores are unmeasured, hence the rows per core.

    What lost and stays out: up to 24 and 33-42 columns in f32 and up to 20 in
    f64, where the half-vector tiles below win (0.93x on average), under 32
    rows in f64 (0.97x), B past 400 KB, or past 200 KB under 32 rows
    in f32 (17x869x98 0.85x). A deeper K gains less, and the routes below cut it,
    so the result would follow from the pool's state. Up to 160 it does not:
    either way each element of C is one chain of FMAs, except for the last one
    or two columns past whole vectors in f64, which some routes below sum in
    vectors. Those stay out as well.

    B past the L1 is read in place for every row block, and from 100 rows the
    routes below lead there (274 shapes per dtype on 4 cores, separate
    processes, bands against those routes). f32 past 64 KB: 0.91x on Emerald
    Rapids (512x256x128 0.83x), 1.02x on Granite Rapids, so parts with
    AMX-FP16 keep the bands. At 64 KB it changes with the machine (128x256x64
    0.9x in five runs, 1.1x in two), so those keep them as well, except whole
    4-vector tiles of columns from 200 rows (1.06-1.25x on two machines). At 32 KB
    such tiles were 1.03-1.28x ahead on one machine and 0.94-1.04x on a faster one.
    f64 from 64 KB on past K 96: 0.92x and 0.96x, and up to 128 KB from K 64 on:
    0.95x and 0.99x (128x256x64 1.07x there), so that is for Emerald Rapids alone
    too."""
    comptime F64 = 1 if dtype == DType.float64 else 0
    var mnk = m * n * k
    if (
        k < (16 if mnk < (1 << 21) else 32) or k > 160
        or mnk < (1 << 19) or mnk > (1 << (24 - F64))
        or physical_cores() == 1
    ):
        return False
    var b_kb = (n * k * size_of[Scalar[dtype]]()) >> 10
    # From 100 rows `_trial_routes` has a loop time both, and this is where it starts.
    comptime if dtype == DType.float32 and not _HAS_AMX_FP16_TARGET:
        if m >= 200 and b_kb >= 64 and (k > 32 or m >= 380) and n % (4 * simd_width_of[dtype]()) == 0:
            return False
    if m >= 100 and b_kb >= 64:
        comptime if dtype == DType.float32:
            # 65 to 96 steps over 256 KB and more were level or ahead.
            if not _HAS_AMX_FP16_TARGET and b_kb > 64 and (b_kb < 256 or k <= 64 or k > 96):
                return False
        else:
            if k > 96 or (not _HAS_AMX_FP16_TARGET and k >= 64 and b_kb <= 128):
                return False
    comptime if dtype == DType.float32:
        return (
            n > 24
            and not (33 <= n <= 42)
            and m >= 4 * physical_cores()
            and b_kb < (200 if m < 32 else 400)
        )
    else:
        return n > 20 and (n % 8 == 0 or n % 8 > 2) and m >= 8 * physical_cores() and b_kb < 400


# Routes of f32 and f64 that a trial tells apart.
comptime _BANDS = 0
"""Rows split, B read in place (`_row_bands_ok`)."""
comptime _TILES = 1
"""Tiles that copy B as they go (`pack_tile_bands`)."""
comptime _REST = 2
"""The routes further down."""
comptime _NO_TILES = 3
"""f16 on AVX-512 (`_tile_trial`)."""


@always_inline
def _trial_routes[dtype: DType](m: Int, n: Int, k: Int) -> Int:
    """The routes of an f32 or f64 product that change places with the machine, as
    bits, or 0 to leave it on the default one. Every route adds up an element of
    C in one chain of FMAs, so they give the same bits, except for one or two
    columns past whole vectors in f64, which stay out. Measured on AVX-512 only."""
    comptime F64 = 1 if dtype == DType.float64 else 0
    if m < 64 or k < 16 or n <= 24 or physical_cores() != 4:
        return 0
    var mnk = m * n * k
    if mnk < (1 << 19) or mnk > (1 << 27):
        return 0
    comptime if dtype == DType.float64:
        if n % 8 == 1 or n % 8 == 2:
            return 0
    var b_kb = (n * k * size_of[Scalar[dtype]]()) >> 10
    var bands = (
        k <= 160 and mnk <= (1 << (24 - F64)) and b_kb >= 24 and b_kb < 400
        and (k >= 32 or mnk < (1 << 21))
    )
    # Whole 4-vector tiles of columns, which `pack_tile_bands` leaves out in f32.
    var whole = (
        m >= 90 and k >= 100 and k <= 700 and n >= 128 and n <= 512 and mnk >= (1 << 20)
        and n % (4 * simd_width_of[dtype]()) == 0
    )
    var tiles = whole or (mnk >= (1 << 20) and pack_tile_bands[dtype](m, n, k) > 0)
    if not (bands or tiles):
        return 0
    return (1 << _REST) | ((1 if bands else 0) << _BANDS) | ((1 if tiles else 0) << _TILES)


@always_inline
def _row_split_ok(m: Int, n: Int, k: Int) -> Bool:
    """f64 with 65 to 300 rows, 65 to 256 columns and a B that every core can
    keep in its L2: split the rows and read B in place (`nopack_gemm`). The
    routes below cut N into 16- or 32-column pieces, too few for the cores, or
    pack B for little reuse. Emerald Rapids VM (2 MB L2), grids of about 2,500
    shapes in one process, then random shapes in separate processes.

    4 cores, B from a third (0.3 past 80 columns) to 5/8 of the L2 with N at
    most M, under 100 rows: 2.0-3.5x (70x68x1380 77 -> 216 GFLOPS, 90x90x1500
    2.4x); a smaller B was level (85x68x1198 0.85-0.99x).

    4 cores, 100-255 rows, 71-192 columns, K under 900 (512 from 160 columns)
    where neither the small box nor the 2D grid applies: 1.47x on average and
    up to 2.2x, since only 16-column pieces are left (140x150x340 1.9x). From
    129 columns this stops at 180 rows with N below M (195x157x850 0.79x).

    Elsewhere from 100 rows on 71-256 columns with B from 0.2 L2: 1.2x on
    average to 200 rows, and to 300 up to 96 columns and half the L2. Level or
    behind, and left out: more rows (368x126x1204 0.80x, 281x79x2063 0.84x),
    65-70 columns, more columns or a larger B (130x330x480 0.79x), and up to
    128 rows with N above M (101x186x729 0.86x, the column split). At 121-128
    columns N makes four even pieces for the cores, and those routes win from a
    B of 0.4 L2 (128x123x1157 0.85-0.93x); under 0.3 L2 they do from 113 columns
    (152x115x479 0.88x). Past 128 columns: C of up to 32K elements with B past
    half the L2 (the K split, 148x205x730 0.86x), 171-190 columns from 0.4 L2
    or, past 150 rows, under 0.3 (178x175x413 0.90x), and more than 180 rows
    (190 past 190 columns). K under 60 was mixed (129x206x57 0.90x).

    More than 4 cores are unmeasured. A core with fewer than two 6-row blocks
    would read all of B for a few rows, hence at least 12 rows per core.

    One core: 65-99 rows with N of 65 to M, the same lower end of B and up to
    half the L2, 1.0-1.4x (99x78x1657 1.30x). Past that it was level (99x65x2254
    0.98x, 90x75x2167 0.87x)."""
    if m < 65 or m > 300 or n < 65 or n > 256:
        return False
    var b_bytes = 8 * k * n
    if b_bytes < (90 << 10):
        return False
    var l2 = l2_cache_size()
    if l2 <= 0 or 8 * b_bytes > 5 * l2:
        return False
    var cores = physical_cores()
    if cores > 1 and m < 12 * cores:
        return False
    if m < 100:
        return (
            n <= m
            and (3 * b_bytes > l2 or (n > 80 and 10 * b_bytes >= 3 * l2))
            and (2 * b_bytes <= l2 or cores > 1)
        )
    if n < 71 or k < 60 or (m <= 128 and n > m) or cores == 1:
        return False
    # Neither the small box nor `f64_grid` takes these: they would land on the
    # packed kernel with 16-column pieces.
    if m < 256 and k < (900 if n < 160 else 512) and n <= 192:
        if n > m or (
            (n <= 128 or m <= 180) and b_bytes > (1 << 19) and 3 * b_bytes > l2
        ):
            return True
    if m > 200 and (n > 96 or 2 * b_bytes > l2):
        return False
    if n > 128:
        if m > (180 if n <= 190 else 190):
            return False
        if 170 < n <= 190 and (
            5 * b_bytes >= 2 * l2 or (m > 150 and 10 * b_bytes < 3 * l2)
        ):
            return False
        if m * n <= 32768 and 2 * b_bytes > l2:
            return False
    elif n > 112 and (
        10 * b_bytes < 3 * l2 or (n > 120 and 5 * b_bytes >= 2 * l2)
    ):
        return False
    return 5 * b_bytes >= l2 or n > m


def _split_b_max() -> Int:
    """Largest B (bytes) that the few-row split routes take: three quarters
    of the L2 summed over the cores, so each core's share stays in its L2
    with room for A and C (6 MB on a 4-core part with 2 MB L2s)."""
    var l2 = l2_cache_size()
    return ((l2 if l2 > 0 else 2 * 1024 * 1024) * num_physical_cores() * 3) // 4


def _ksplit_b_cap() -> Int:
    """Largest B (bytes) that `_ksplit_fits` takes: half the L2 times the
    cores, so each core's K slice fits half its L2 (4 MB on a 4-core part
    with 2 MB L2s)."""
    var l2 = l2_cache_size()
    return ((l2 if l2 > 0 else 2 * 1024 * 1024) // 2) * num_physical_cores()


def _ksplit_fits[dtype: DType](m: Int, n: Int, k: Int) -> Bool:
    """Small M x N (each <= 256, M * N <= 32K) whose B outgrows half the L2
    while a quarter-per-core slice of it still fits: the M-parallel routes stream all
    of B once per MR-row block from L3, `ksplit_gemm` streams each core's
    slice from its own L2. Measured on a 4-core Emerald Rapids (2 MB L2)
    against the routes these shapes took: f64 64x64x4096 107 -> 260 GFLOPS
    (MKL 195), 128x128x4096 1.9x, 64x128x2048 1.8x; f32 32x64x8192 94 ->
    527, 128x128x4096 2.3x, 100x100x10000 3.4x. With B under half the L2
    the M-parallel kernel keeps B in L2 and wins (f32 64x64x4096 0.92x,
    f64 64x64x1024 0.76x); with a slice over half the L2 the slice streams
    too (f64 100x100x10000 0.90x). Past 32K C elements the packed routes
    already run near peak (f32 256x256x4096 0.93x)."""
    if m > 512 or n > 256 or m * n > 32768:
        return False
    var l2 = l2_cache_size()
    var half = (l2 if l2 > 0 else 2 * 1024 * 1024) // 2
    var b_bytes = k * n * size_of[Scalar[dtype]]()
    # 257 to 512 rows (N at most 128 then) need a bigger B before the split
    # pays: f32 372x82x5132 (1.7 MB) 1.7x, 300x100x5000 2.4x, 500x64x8000
    # 1.7x, but 400x64x4000 (1 MB) lost 0.90x and f64 500x60x4000 (1.9 MB)
    # 0.87x. So from 257 rows B must pass 3/4 of the L2 (f32) or all of it
    # (f64).
    if m > 256 and b_bytes <= (2 * half if dtype == DType.float64 else 3 * half // 2):
        return False
    # Just past half the L2 the M-parallel kernel still keeps most of B
    # cached (f32 256x128x2049, B 1.05 MB: 0.87x; f64 64x64x2100: 0.88x),
    # so the split starts at 5/8 of the L2.
    return b_bytes > (5 * half) // 4 and b_bytes <= _ksplit_b_cap()


# ===========================================================================
# Per-regime kernel selection
#
# One helper per dispatch regime: each picks the kernel + tile (KC, TILE_N, MR,
# SHARED_A) that measured fastest for its shape band and forwards to the
# kernel. The full per-branch measurements live in README.md / docs/DESIGN.md.
# ===========================================================================


@always_inline
def _grid_row_blocked[dtype: DType](m: Int, n: Int, k: Int) -> Bool:
    """True when `pack_b_only_2d[dtype, 6, 4 * NELTS, _]` will run row
    blocked: each worker's packed columns (at most its share of the columns
    plus one shared boundary column) fit in 1 MB and there are more than 8
    row blocks. Mirrors the gate inside `pack_b_only_2d`, using the column
    share as an upper bound on the columns a worker touches. f32 only: f64
    read level within this host's noise, and the widened dtypes were not
    measured on this route."""
    comptime if dtype != DType.float32:
        return False
    comptime NR = 4 * simd_width_of[compute_dtype[dtype]()]()
    var cols = ceildiv(ceildiv(n, NR), num_physical_cores()) + 1
    return (
        ceildiv(m, 6) > 8
        and cols * k * NR * size_of[Scalar[compute_dtype[dtype]()]]() <= (1 << 20)
    )


def _small_batch[
    dtype: DType, FAST: Bool = False
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype]):
    """Small-batch decode (2 <= M <= 5): the packed micro-kernel with MR = M,
    so the packed B panel is streamed once and reused across all M rows (a
    per-row GEMV would re-stream B, ~2x slower at M=4). 16-register x86 runs
    it at MR x 2*NELTS with KU=4 (at most 10 accumulators)."""
    comptime NELTS = simd_width_of[compute_dtype[dtype, FAST]()]()
    comptime if _IS_16_REG:
        comptime for MR in range(2, 6):
            if a.rows == MR:
                packed_gemm[dtype, MR, 2 * NELTS, 256, 4, 8 * NELTS, FAST=FAST](c, a, b)
                return
    else:
        comptime for MR in range(2, 6):
            if a.rows == MR:
                packed_gemm[dtype, MR, 4 * NELTS, 256, 2, 8 * NELTS, FAST=FAST](c, a, b)
                return


@always_inline
@always_inline
def _thin_kblock[dtype: DType](k: Int, n: Int) -> Bool:
    """f64 thin N on the M-parallel no-pack kernel with B past 1 MB: run it
    in 1024-deep K panels. Without them every 6-row block streams all of B,
    which falls out of L2 next to the streaming A rows: f64 2145x40x4656
    ran 139 GFLOPS (torch 244) and 600x64x9000 70. With the panels the band
    sweeps all its rows over one 512 KB panel of B at a time: 1.5x and 3.4x
    there (in-process A/B)."""
    comptime if dtype == DType.float64 and not _IS_16_REG:
        return k * n * size_of[Scalar[dtype]]() > (1 << 20)
    return False


def _thin_n[
    dtype: DType, FAST: Bool = False
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype]):
    """Thin-N tall-M (N <= 8*NELTS, M >= 64): parallelize over M-row blocks
    (the packed kernel parallelizes only over N and starves the cores). Reads
    A/B from source; a thin N stays cache-resident, so packing buys nothing.
    16-register x86 keeps to the 6x1 and 6x2 tiles (6x4 is 24 accumulators)."""
    comptime NELTS = simd_width_of[compute_dtype[dtype, FAST]()]()
    var n = c.cols
    comptime if _IS_16_REG:
        if n < 2 * NELTS:
            nopack_gemm[dtype, 6, 1, FAST=FAST](c, a, b)
        else:
            nopack_gemm[dtype, 6, 2, FAST=FAST](c, a, b)
    else:
        comptime if dtype == DType.float32 or dtype == DType.float64:
            # From 6 vectors of N with B past half the L2, each core's 6-row
            # blocks re-stream B from L3: the 2D grid packs B once per
            # column panel and splits rows and columns. f64 640x64x3000
            # 1.45x, 300x64x4096 2.3x, 1000x48x4096 1.7x; f32 300x128x4096
            # 1.75x, 1000x100x3000 1.45x. Narrower N lost (f64 640x40x3000
            # 0.62x), and a column panel must fit the L2. Up to about 200 rows
            # the M-parallel route keeps up or wins (f32 33x96x3000 0.33x and
            # 160x96x3000 0.84x on the grid, f64 200x64x4096 level), so the
            # grid starts at 256 rows; f32 at 6 vectors starts at 768
            # (300x96x3000 0.80x, 640x96x3000 0.89x). B just past 1 MB lost
            # (f32 200x128x2049 0.85x) and so did f64 at 6 vectors with B
            # 1.15 MB (640x48x3000 0.84x). So the bar sits at 1.125 MB, and at
            # 1.25 MB for f64 below 8 vectors (1000x48x4096, B 1.5 MB, still
            # wins 1.35x).
            var size = size_of[Scalar[dtype]]()
            var k = a.cols
            var m = c.rows
            var bar = 9 << 17
            var min_m = 256
            if n < 8 * NELTS:
                comptime if dtype == DType.float64:
                    bar = 5 << 18
                else:
                    min_m = 768
            if (
                m >= min_m
                and n >= 6 * NELTS
                and k * n * size > bar
                and k * 4 * NELTS * size <= (1 << 21)
            ):
                pack_b_only_2d[dtype, 6, 4 * NELTS, 2, FAST=FAST](c, a, b)
                return
        comptime F16W = dtype == DType.float16 and not FAST and NELTS == 16
        if F16W and n <= NELTS:
            # f16 (ACCURATE) up to one vector of N read A and B in place,
            # where each f16 broadcast and B row costs ALU ops on the FMA
            # ports for one FMA: the widened 12x1 tile (A, and a copy of B,
            # widened to f32 per worker) runs 3-4x faster (Emerald Rapids, 4
            # cores, warm: 500x16x100 99 -> 349 GFLOPS, 1024x16x64 4.1x,
            # 3000x13x30 2.8x, 2000x8x200 3.2x, 1000x12x1000 2.9x,
            # 20000x16x500 2.5x; f32 reads 400-480 there). The copies start
            # 2 MB into the workspace: at its front, small calls right after
            # ran 0.5-0.87x (128x128x128 after 1000x12x1000).
            nopack_gemm[dtype, 12, 1, WIDEN=True, SKIP=1 << 19](c, a, b)
        elif F16W and NELTS + NELTS // 2 < n < 2 * NELTS:
            # f16 25-31 columns read A and B in place on 10x2; widened (A
            # per band, B once) the same tile ran 1.3-1.6x faster (Emerald
            # Rapids, 4 cores, in-process: 1500x30x700 1.60x, 1500x26x700
            # 1.51x, 5000x31x200 1.60x, 1325x30x659 1.42x, 300x29x100
            # 1.39x). 32 columns read level at process level (3000x32x2000,
            # 913x32x2703), and 17-24 and 33-48 columns already ran level or
            # ahead on their f16 zy and 6x4 routes.
            nopack_gemm[dtype, 10, 2, WIDEN=True, SKIP=1 << 19](c, a, b)
        elif F16W and 2 * NELTS < n and (
            c.rows * n * a.cols >= (1 << 23) or pool_is_warm()
        ):
            # f16 33-128 columns that reach here (the zy and deep-K rules
            # above take most) read A and B in place on 6x4; widened, the
            # same tile ran 1.1-1.6x faster (Emerald Rapids, 4 cores,
            # in-process: 182x53x158 1.64x, 100x60x300 1.57x, 80x60x900
            # 1.47x, 129x51x203 1.27x, 64x56x500 1.13x). Cold under 8M it
            # lost (64x56x500 0.81x, 70x48x300 0.85x, 80x60x900 0.86x).
            # The copies start 2 MB in: at the front, 128^3 right after
            # 80x60x900 ran 0.59x.
            nopack_gemm[dtype, 6, 4, WIDEN=True, SKIP=1 << 19](c, a, b)
        elif n < NELTS and NELTS == 16:
            # f32 N < 16, one masked vector: 12 rows of chains instead of 6
            # (3000x12x3000 +20-25%, 1000x9x1000 +15%).
            nopack_gemm[dtype, 12, 1, FAST=FAST](c, a, b)
        elif n <= NELTS:
            nopack_gemm[dtype, 6, 1, FAST=FAST](c, a, b)
        elif n % (4 * NELTS) == 0:
            if _thin_kblock[dtype](a.cols, n):
                nopack_gemm[dtype, 6, 4, FAST=FAST, KC=1024](c, a, b)
            else:
                nopack_gemm[dtype, 6, 4, FAST=FAST](c, a, b)
        elif (
            (dtype == DType.float32 or dtype == DType.float64)
            and NELTS >= 8  # AVX-512 widths; NEON's 2-4 lanes untested
            and n <= NELTS + NELTS // 2
        ):
            # 17-24 columns on a 16 + 8 lane tile: an 8-lane FMA takes one
            # FMA port where 10x2's quarter-empty second vector took both
            # (Fable consult). f32 3000x24x640 321 -> 431 GFLOPS (torch
            # 375), 129x24x640 1.3x, 3000x17x640 1.27x; 12 rows measured
            # 2-6% ahead of 10. f64 runs the same tile at 8 + 4 lanes for
            # N 9-12: 2000x12x2000 1.4x, 777x12x640 1.9x, 4096x12x300 1.3x.
            nopack_zy_gemm[dtype, 12](c, a, b)
        elif (
            (dtype == DType.float32 or dtype == DType.float64)
            and NELTS >= 8
            and 2 * NELTS < n <= 2 * NELTS + NELTS // 2
        ):
            # The same idea one vector wider: two full vectors and a half one
            # per row cover 33-40 f32 columns (f64 17-20), where 10x2 ran the
            # last 8 columns as a second K pass on a quarter-full vector
            # (Fable consult). 9 rows (27 accumulators) measured ahead of 8
            # and 6: f32 3000x40x2500 359 -> 514 GFLOPS (torch ~415),
            # 1000x33x1000 1.49x, 500x40x640 1.52x, 4096x40x300 1.48x; f64
            # 3000x20x2500 1.33x, 1000x17x1000 1.34x, 500x20x640 1.35x.
            nopack_zy_gemm[dtype, 9, NZ=2](c, a, b)
        elif (
            dtype == DType.float32
            and NELTS == 16
            and 2 * NELTS + NELTS // 2 < n <= 3 * NELTS
        ):
            # f32 41-48 columns: three vectors on 9 rows (27 accumulators),
            # one pass over A, where 10x2 ran a third vector as a second
            # pass: 3000x48x2000 1.2x, 3000x44x2000 1.24x, 1000x41x1000
            # 1.2x, 500x48x640 1.25x. f64 measured mixed (9x3 spilled at
            # f64 N = 24), and N 49-63 gained under 10% on a 3 + half tile.
            nopack_gemm[dtype, 9, 3, FAST=FAST](c, a, b)
        else:
            # A ragged N runs its last n % NR columns on a masked tile of
            # just the vectors they need, so a wider NR costs nothing there.
            # Measured against 6x2 (f32 6x1 for N < 32, two 6-chain passes):
            # f32 10x2 +15% (3000x30x3000 374 -> 430 GFLOPS, MKL 428), 12x2
            # spills; f64 6x4 +10-20%.
            comptime if NELTS == 8:
                var nvec = ceildiv(n, NELTS)
                if n == 2 * NELTS:
                    nopack_gemm[dtype, 6, 2, FAST=FAST](c, a, b)
                elif (
                    dtype == DType.float64 and nvec == 2 and n % 8 >= 5
                    and not _thin_kblock[dtype](a.cols, n)
                ):
                    # f64 13-15 columns: two vectors on 10 rows of chains
                    # (3000x14x3000 1.1x, 5000x15x500 1.12x; 9-12 columns
                    # lost, 3000x12x3000 0.89-0.98x).
                    nopack_gemm[dtype, 10, 2, FAST=FAST](c, a, b)
                elif (
                    dtype == DType.float64
                    and (
                        (nvec == 3 and (n % 8 == 0 or n % 8 >= 5))
                        or nvec == 5
                        or nvec == 6
                    )
                    and not _thin_kblock[dtype](a.cols, n)
                ):
                    # f64 21-24 and 33-48 columns: 8 rows x 3 vectors, which
                    # the 6x4 tile ran with a masked or half-empty last pass
                    # (3000x24x3000 1.1x, 1500x48x1500 1.08x, 4000x36x1000
                    # 1.06x, 3000x33x3000 1.05x). 17-20 columns lost
                    # (3000x17x3000 0.84-0.93x), and 25-32 columns stay on
                    # 6x4 (8x3 0.94-0.97x there).
                    nopack_gemm[dtype, 8, 3, FAST=FAST](c, a, b)
                elif _thin_kblock[dtype](a.cols, n):
                    nopack_gemm[dtype, 6, 4, FAST=FAST, KC=1024](c, a, b)
                else:
                    nopack_gemm[dtype, 6, 4, FAST=FAST](c, a, b)
            else:
                # f32 past 3 vectors: the 10x2 tile sweeps N in 32-column
                # passes, and the 6x4 tile (64 columns, 4 B vectors per
                # 6 broadcasts) runs faster from N = 65: 128x72x800 1.13x,
                # 700x68x600 1.09x, 1454x79x1224 1.10x, 3363x101x2365 1.13x
                # (in-process A/B). N = 96 (3 full 32-wide passes) and
                # N <= 64 read level on it. From 1024 rows the pack-B-only
                # grid beats both for N <= 64 and N > 96, where its 64-wide
                # panels split N with little waste: 3363x51x1224 1.28x,
                # 1454x101x2365 1.29x, 3363x113x2365 1.35x. Below K = 256
                # the grid's per-panel pack outweighs the sweep (5000x120x64
                # 0.83x in review, 5000x100x16 0.37x), and 6x4 holds there.
                comptime if dtype == DType.float32:
                    var m = c.rows
                    var k = a.cols
                    if (
                        m >= 1024 and n > 48 and (n <= 64 or n > 96)
                        and 256 <= k and k * 4 * NELTS * 4 <= (1 << 21)
                    ):
                        pack_b_only_2d[dtype, 6, 4 * NELTS, 2, FAST=FAST](c, a, b)
                        return
                    if 64 < n and n != 96:
                        # Up to 512 rows over a K of at most 512, on 6
                        # vectors (81-95 columns), the 8x3 tile (24
                        # accumulators, like 6x4) splits N into two whole
                        # 3-vector panels and short M into fewer row blocks:
                        # Emerald Rapids, 4 cores, separate processes:
                        # 377x87x72 1.03-1.06x, 100x90x300 1.015-1.035x,
                        # 90x90x150 1.05x, 90x95x300 1.06x. N = 88 (the last
                        # vector exactly half) lost in review (90x88x200
                        # 0.89-0.90x) and read level here, so it keeps 6x4.
                        # On 8 or 9 vectors it lost warm (56x126x176
                        # 0.87-0.975x, 256x136x256 0.96x), on 7 vectors or a
                        # deeper K too (150x110x120 0.88x, 64x100x1000 0.93x,
                        # 256x100x2000 0.85x).
                        if m <= 512 and k <= 512 and ceildiv(n, NELTS) == 6 and n != 88:
                            nopack_gemm[dtype, 8, 3, FAST=FAST](c, a, b)
                            return
                        nopack_gemm[dtype, 6, 4, FAST=FAST](c, a, b)
                        return
                nopack_gemm[dtype, 10, 2, FAST=FAST](c, a, b)


@always_inline
def _small_box[
    dtype: DType, FAST: Bool = False
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype]):
    """Small M-dominant box whose B is L2-resident (see _box_fits_l2).

    The bigger boxes (B above 384 KB, the top of the admission window) take
    the same pack-B-only path as the squares, via `_square_ish` so its
    makespan gate can also pick the balanced 2D grid when the column count
    splits the cores unevenly (f32 sq320: 5 columns on 4 cores ran 0.72 vs
    linalg on the 1D column path, 1.10 on the 2D grid). Packing B once and
    reading A unpacked beats re-reading all of B per MR-row block, as long as
    N splits into enough NR-tiles to fill the cores.

    Shapes whose N-remainder (n % NR) is at least N/8 go to `_square_ish`
    too. That gate dates from when the no-pack kernel ran its remainder one
    row at a time with a single accumulator chain (f32 sq300: a 44-wide
    remainder of N=300 sank the route to 0.25 vs linalg; the packed 2D grid
    ran it at 0.95). The remainder now runs on a masked register tile
    (`_nopack_block_tail` in nopack.mojo), so the gate may no longer be
    needed; it has not been re-measured.

    The genuinely small clean-N boxes keep the no-pack M-parallel kernel at
    MR=6 (24 accumulators, deepest ILP) for every M: its row-band tail runs
    on a register tile of the leftover height, so an M that 6 does not
    divide no longer needs the 16-accumulator MR=4 tile. docs/DESIGN.md
    "_nopack_gemm MR" and "Small-box f32 routing".

    Everything above is the 32-register routing. On 16-register x86 the whole
    band takes one route: the pack-B-only 2D grid at the 12-accumulator tile
    (4 x 3*NELTS in f64, 6 x 2*NELTS in f32), and for the widened dtypes
    (bf16, f16) the packed kernel with A widened once into a shared pack.
    docs/DESIGN.md "16-register x86 (AVX2)"."""
    comptime NELTS = simd_width_of[compute_dtype[dtype, FAST]()]()
    comptime WIDEN = compute_dtype[dtype, FAST]() != dtype
    comptime if _IS_16_REG:
        comptime if WIDEN:
            # Widening A once into a shared pack avoids repeated per-load conversion.
            packed_gemm[dtype, 6, 2 * NELTS, 512, 4, 2 * NELTS, True, True, FAST=FAST](c, a, b)
        else:
            # The 2D grid runs here at any K. The L2 budget bounds K*N, so a K
            # past 2048 means a narrow N (at most 42 columns in f64 on a 2 MB
            # L2), and on that band the grid measured 1.8-2.5x over the narrow
            # packed tile at K = 2100-2400 (docs/DESIGN.md).
            comptime if NELTS == 4:
                pack_b_only_2d[dtype, 4, 3 * NELTS, 4, FAST=FAST](c, a, b)
            else:
                pack_b_only_2d[dtype, 6, 2 * NELTS, 4, FAST=FAST](c, a, b)
    else:
        var n = c.cols
        var k = a.cols
        # Compute-dtype bytes, like _box_fits_l2, so bf16 routes as f32 here too.
        var b_bytes = k * n * size_of[Scalar[compute_dtype[dtype, FAST]()]]()
        var n_rem = n % (4 * NELTS)
        if b_bytes > (3 << 17) and ceildiv(n, 4 * NELTS) >= num_physical_cores():
            _square_ish[FAST=FAST](c, a, b)
        # f64 sends a ragged N to the grid only past a 384 KB B: under it
        # the grid collapses at a small K (1420x122x10 31 vs 131 GFLOPS)
        # and the no-pack kernel with even 8x3 row blocks and L1 column
        # panels ran ahead (377x87x72 1.3x, 1420x122x10 4.6x, 817x125x30
        # 2.5x; 48 random small shapes 0.98-2.5x). Past ~480 KB of B it lost,
        # and on one core the grid held (980x157x81 0.89x, 377x87x72 0.93x),
        # so the cut needs four cores.
        elif n_rem * 8 >= n and (
            dtype != DType.float64 or b_bytes > (3 << 17) or num_physical_cores() < 4
        ):
            _square_ish[FAST=FAST](c, a, b)
        else:
            # Only the ragged N the grid would have taken goes to the 8x3
            # kernel. Whole or nearly whole column tiles stay on the 6x4
            # kernel, which held there (100x96x500 0.89-0.92x, 128x100x50
            # 0.89-0.93x on the 8x3 kernel).
            comptime if dtype == DType.float64:
                if n_rem * 8 >= n:
                    nopack_jbe_gemm[dtype, 8, 3](c, a, b)
                    return
            nopack_gemm[dtype, 6, 4, FAST=FAST](c, a, b)


@always_inline
def _square_ish[
    dtype: DType, FAST: Bool = False
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype]):
    """Square-ish (192 < N <= M): pack-B-only, TileK = min(K, 2048).

    On a square A is as large as B, so packing A is pure overhead and the
    packed-A buffer competes with B/C in cache: pack ONLY B, imm A unpacked
    (strided column broadcasts), and sweep each C micro-tile over the whole K
    so it is stored once. TILE_N is the narrow 4*NELTS (one NR-panel per
    j-tile), the finest granularity the N-parallel kernel offers, which
    load-balances the band.

    When ceildiv(N, NR) splits unevenly across the workers the last round
    still idles cores; those shapes route to `pack_b_only_2d`, which splits
    each column into MR-row blocks so the 2D tile grid balances. The 2D path
    carries a real cost (boundary columns repacked, more masked tiles), so it
    is gated to a single C-stored-once K-panel (k <= 2048) and a makespan it
    cuts by at least 1/8. docs/DESIGN.md "Square-ish: pack-B-only /
    TileK=K".

    On 16-register x86, N <= 384 with K <= 2048 takes the 2D grid at the
    12-accumulator tile (widened dtypes: the packed 6 x 2*NELTS tile with a
    shared widened A). Larger shapes take the packed 4 x 3*NELTS tile with
    TILE_N = NR and KC = min(K, 1024) snapped to a rung, pack-B-only in
    f64/f32 and shared-A for the widened dtypes."""
    comptime NELTS = simd_width_of[compute_dtype[dtype, FAST]()]()
    comptime WIDEN = compute_dtype[dtype, FAST]() != dtype
    var m = a.rows
    var n = c.cols
    var k = a.cols
    comptime if _IS_16_REG:
        comptime if WIDEN:
            if n <= 384 and k <= 2048:
                packed_gemm[dtype, 6, 2 * NELTS, 512, 4, 2 * NELTS, True, True, FAST=FAST](c, a, b)
            else:
                _prefill_kc_16[dtype, 3 * NELTS, 1024, True, True, FAST=FAST](c, a, b)
        else:
            if n <= 384 and k <= 2048:
                comptime if NELTS == 4:
                    pack_b_only_2d[dtype, 4, 3 * NELTS, 4, FAST=FAST](c, a, b)
                else:
                    pack_b_only_2d[dtype, 6, 2 * NELTS, 4, FAST=FAST](c, a, b)
            else:
                _prefill_kc_16[dtype, 3 * NELTS, 1024, False, False, FAST=FAST](c, a, b)
    else:
        var num_workers = num_physical_cores()
        var num_cols = ceildiv(n, 4 * NELTS)
        var num_i_panels = ceildiv(m, 6)
        var col_makespan = ceildiv(num_cols, num_workers) * num_i_panels
        var grid_makespan = ceildiv(num_cols * num_i_panels, num_workers)
        # f64 takes the grid from a 5% column imbalance (f32 needs 12.5%):
        # the packed path ran f64 700^3 at 0.88x of MKL, and the grid is
        # 1.07-1.22x over it on 700^3 (22 columns of 32 on 4 cores), 800^3,
        # 900^3, 1200^3 and 1500x800x1200. On even splits (1000^3, 2048^3)
        # and near-even ones (1500^3) the packed path stays ahead.
        # The grid also wins on even column splits whenever it runs row
        # blocked (see `pack_b_only_2d`): f32 4000x3000x127 1.15x,
        # 3000x3000x200 1.12x, 2048x2048x128 1.09x over the packed path.
        var slack = 19 if dtype == DType.float64 else 7
        var parts = 20 if dtype == DType.float64 else 8
        if k <= 2048 and (
            grid_makespan * parts <= col_makespan * slack
            or _grid_row_blocked[dtype](m, n, k)
        ):
            pack_b_only_2d[dtype, 6, 4 * NELTS, 2, FAST=FAST](c, a, b)
        else:
            _prefill_kc[dtype, 4 * NELTS, WIDEN, WIDEN, FAST=FAST](c, a, b, min(k, 2048))


@always_inline
def _wide_n[
    dtype: DType, FAST: Bool = False
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype]):
    """Wide-N (N >= K, up-proj-like): the N-balanced 6x32 tile (TILE_N=8*NELTS).
    The older 8x24 tile only for very wide N with tiny M. Small M packs A per
    worker; past the M~192 crossover pack-B-only (SHARED_A for the widened
    dtypes) with a cache-aware KC (L2-resident packed-B tile) on the finer
    TILE_N=4*NELTS, the same heavy-band tile the tall-K branch uses. Once A
    outgrows the L2 and streams from L3, the micro-kernel ran 5-9% slower per
    core on a packed A panel than on A read from source (2.30 GHz Xeon; a
    wash on Machine A). docs/DESIGN.md "Wide-N heavy band, second pass".
    The finer tile gives 2x more j-tiles for a tighter
    worker makespan (f32's doubled NR left N=11008 at 86 wide tiles, 21.5 per
    core, a ~2-3% straggler tax the f64 sweeps never saw) and a packed-B tile
    at half the L2 instead of all of it. docs/DESIGN.md "Wide-N heavy
    band".

    On 16-register x86 the small L3-resident box takes the 2D grid at
    4 x 3*NELTS (widened dtypes: the packed 6 x 2*NELTS tile). M <= 192 takes
    the packed 4x3 tile reading A unpacked (widened: 6x2, A packed per
    worker) at KC=512, on a wide TILE_N when N gives every core at least two
    j-tiles and a narrow one otherwise. M > 192 takes 4x3 with TILE_N = NR
    and KC = min(K, 2048) snapped to a rung. M = 6 fits the 6-row tile
    exactly: its small box takes the `_small_batch` tile one row further
    (6 x 2*NELTS, A packed per worker) and the rest of its f64/f32 band takes
    6x2 where larger M takes 4x3."""
    comptime NELTS = simd_width_of[compute_dtype[dtype, FAST]()]()
    comptime WIDEN = compute_dtype[dtype, FAST]() != dtype
    var m = a.rows
    var n = c.cols
    var k = a.cols
    comptime if _IS_16_REG:
        if k <= 2048 and k * n <= (1 << 20):
            if m == 6:
                # One exact 6-row panel with A packed per worker: 1.33-1.45x
                # over the 2D grid in f64/f32, tie or WIN for bf16/f16.
                # docs/DESIGN.md "M = 6 on the 6-row tile".
                packed_gemm[dtype, 6, 2 * NELTS, 256, 4, 8 * NELTS, FAST=FAST](c, a, b)
                return
            comptime if WIDEN:
                if m >= 192:
                    packed_gemm[dtype, 6, 2 * NELTS, 512, 4, 2 * NELTS, True, True, FAST=FAST](c, a, b)
                else:
                    packed_gemm[dtype, 6, 2 * NELTS, 512, 4, 2 * NELTS, False, True, FAST=FAST](c, a, b)
            else:
                # 4x3 in f64 and f32 alike. The other 2D-grid routes pick 6x2
                # for f32. On this band 4x3 measured at least as fast (tie on
                # four f32 shapes, 1.3x ahead at M=7). docs/DESIGN.md
                # "16-register x86 (AVX2)".
                pack_b_only_2d[dtype, 4, 3 * NELTS, 4, FAST=FAST](c, a, b)
        elif m <= 192:
            # The narrow TILE_N keeps at least two j-tiles per core when N is
            # short of that on the wide one. Reaching the narrow rung needs
            # N > 1024 (N >= K and K*N > 2^20), so it only runs from 3 cores
            # up in f32, 5 in bf16/f16 and 6 in f64. Measured on 4 cores in
            # f32 (tie or WIN vs the wide rung); the f64 and widened rungs
            # are unmeasured. docs/DESIGN.md "16-register x86 (AVX2)".
            comptime if WIDEN:
                if n >= 16 * NELTS * num_physical_cores() * 2:
                    packed_gemm[dtype, 6, 2 * NELTS, 512, 4, 16 * NELTS, FAST=FAST](c, a, b)
                else:
                    packed_gemm[dtype, 6, 2 * NELTS, 512, 4, 4 * NELTS, FAST=FAST](c, a, b)
            else:
                var wide = n >= 24 * NELTS * num_physical_cores() * 2
                if m == 6:
                    # 6x2 at the same TILE_N and KC: about 1.2x over 4x3 with
                    # its 2-row masked tail. docs/DESIGN.md "M = 6 on the
                    # 6-row tile".
                    if wide:
                        _prefill_16[dtype, 512, 24 * NELTS, False, False, 6, FAST=FAST](c, a, b)
                    else:
                        _prefill_16[dtype, 512, 6 * NELTS, False, False, 6, FAST=FAST](c, a, b)
                elif wide:
                    _prefill_16[dtype, 512, 24 * NELTS, False, False, FAST=FAST](c, a, b)
                else:
                    _prefill_16[dtype, 512, 6 * NELTS, False, False, FAST=FAST](c, a, b)
        else:
            _prefill_kc_16[dtype, 3 * NELTS, 2048, WIDEN, WIDEN, FAST=FAST](c, a, b)
    else:
        if n >= 9 * 1024 and m <= 32:
            packed_gemm[dtype, 8, 3 * NELTS, 256, 2, 9 * NELTS, FAST=FAST](c, a, b)
        elif k <= 2048 and k * n <= (1 << 20):
            # Small cache-resident wide box (B = k*n stays in L3, at any M): the
            # packed path packs B per j-tile per worker, and that packing + launch
            # overhead dwarfs the compute when the whole problem is cache-hot. The
            # pack-B-only 2D grid packs B once per worker-column, reads A unpacked,
            # stores C once (k <= 2048 is one K-panel), and balances the column x
            # row-block tile grid across cores. The k*n cut keeps every wide
            # headline shape on the packed prefill path.
            pack_b_only_2d[dtype, 6, 4 * NELTS, 2, FAST=FAST](c, a, b)
        elif k <= 2048 and m > 192 and _grid_row_blocked[dtype](m, n, k):
            # A bigger B still takes the grid when it runs row blocked
            # (shallow K): f32 2000x6000x127 1.18x, 768x4096x200 1.24x,
            # 4096x4096x128 1.14x over the packed path.
            pack_b_only_2d[dtype, 6, 4 * NELTS, 2, FAST=FAST](c, a, b)
        elif WIDEN and dtype == DType.float16 and m >= 550 and 300 <= k < 1000:
            # f16 from 550 rows over K 300-999 (from K 1000 the f16 rule in
            # `matmul_dispatch` sends these to the grid already): the grid
            # (A widened per row group or once, B packed once per column
            # panel) beat the
            # prefill panels below, which widen A into a shared pack and
            # stage C in f32 past one K panel (in-process, Emerald Rapids, 4
            # cores): 864x3210x848 1.25x, 1202x4284x382 1.24x, 726x2125x692
            # 1.20x, 600x10000x800 1.21x, 1500x4000x300 1.18x, 2000x3000x600
            # 1.15x; K 901-999: 600x2000x950 1.28x, 800x5000x980 1.22x,
            # 1500x3000x920 1.24x. Past K 1200 it read level or lost
            # (1200x2000x2048 0.94x), under K 300 level or lost (1118x9887x179 0.95x,
            # 2159x2868x208 1.00x), and under 550 rows level (300x3000x700,
            # 250x2500x1000).
            pack_b_only_2d[dtype, 6, 4 * NELTS, 2, FAST=FAST](c, a, b)
        elif (
            dtype == DType.float32
            and 40 <= m <= 192
            and k <= 2048
            and k * n <= (4 << 20 if m < 128 else 12 << 20)
        ):
            # f32 with 40-192 rows: the N-parallel packed kernel below packs
            # A on every worker and leaves a lopsided last round of j-tiles
            # (41x1609x1037 ran at 0.56x of torch). The 2D grid splits rows
            # too: 41x1609x1037 1.82x, 163x1766x804 1.35x, 157x2698x827
            # 1.26x, 192x3217x639 1.22x, 107x2426x1099 1.13x. Fewer rows
            # read level or lost (23x4646x716 0.98x, 22x915x1599 0.91x), and
            # so did K past 2048, where the grid's single K panel per column
            # grows (44x3873x2642 0.91x, 95x3538x2598 0.94x). Under 128 rows
            # B stops at 16 MB: past it the gains thinned out to level or lost
            # (44x3999x2007 0.89x, 76x6043x1908 0.92x, 41x6111x1018 0.94x);
            # from 128 rows it still won to 48 MB (157x6365x886
            # 1.09x, 148x4760x1588 1.08x, 130x9000x2048 at 73 MB 0.97x).
            pack_b_only_2d[dtype, 6, 4 * NELTS, 2, FAST=FAST](c, a, b)
        elif (
            WIDEN
            and dtype == DType.float16
            and 40 <= m < 150
            and k <= 2048
            and k * n <= (12 << 20)
        ):
            # f16 with 40-149 rows: one K panel on the finer tile with A
            # widened once and shared (as `_tall_k`'s f16 rung), where the
            # per-worker packed A below keeps C in an f32 staging copy over
            # 256-step panels (in-process, Emerald Rapids, 4 cores):
            # 96x4000x800 1.68x, 64x2000x1200 1.46x, 72x5000x700 1.38x,
            # 110x3000x600 1.39x, 140x6000x1200 1.36x, 80x3075x1159 1.33x,
            # 40x3000x1000 1.36x, 44x3873x1900 1.25x, 128x9000x1300 1.25x.
            # Near 192 rows it lost (190x5000x2000 0.83x).
            _prefill_kc[dtype, 4 * NELTS, True, True, FAST=FAST](c, a, b, k)
        elif m <= 192:
            # An A that fits half the L2 is packed once and shared, and the
            # workers take whole j-tiles over every K-panel from their own
            # shares, stealing leftovers (`packed_gemm`): f32 96x11008x2048
            # (the prefill shape) ran its static per-K-panel split at 47% of
            # SOL on this VM's uneven vCPUs.
            # f64 read level to 0.92x (48x6000x2000), so it keeps the split.
            comptime if dtype == DType.float32 and not WIDEN:
                var l2 = l2_cache_size()
                if l2 > 0 and m * k * size_of[Scalar[dtype]]() <= l2 // 2:
                    packed_gemm[dtype, 6, 4 * NELTS, 512, 2, 8 * NELTS, True, True, FAST=FAST](c, a, b)
                    return
            _prefill[dtype, 256, 8 * NELTS, FAST=FAST](c, a, b)
        else:
            # m > 192: a single C-stored-once k-panel (KC = min(K, cap) at the
            # detected L2, see _l2_resident_kc) on the finer heavy-band tile.
            # f64 and f32 pack only B and read A from source, like the square-ish
            # and tall-K heavy bands. The widened dtypes keep the shared A pack,
            # so A is widened to f32 once.
            _prefill_kc[dtype, 4 * NELTS, WIDEN, WIDEN, FAST=FAST](
                c, a, b, _l2_resident_kc[dtype, FAST=FAST](4 * NELTS, k)
            )


@always_inline
def _tall_k[
    dtype: DType, FAST: Bool = False
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype]):
    """Tall-K (N < K, down-proj-like): the 6x(4*NELTS) register tile whose
    masked M-remainder tail beats 8x24 at every M. Small M (< 192) packs A per
    worker on the wider TILE_N=8*NELTS; past the M~192 crossover the heavy
    band switches to the finer TILE_N=4*NELTS (2x more j-tiles, better load
    balance, smaller packed-B panels). The m > 256 rung is pack-B-only: on a
    tall K the A matrix is the dominant operand (dn-m512's A is 45 MB, past
    L3), so packing it is a full extra DRAM sweep, and reading it unpacked
    (strided column broadcasts, the square-ish treatment) frees the KC cap to
    return to the deeper C-stored-once panel. docs/DESIGN.md "Tall-K
    large-M".

    On 16-register x86, M <= 192 takes the packed 4 x 3*NELTS tile at KC=512
    (A read unpacked in f64/f32, packed per worker for the widened dtypes),
    with TILE_N = 12*NELTS when N gives every core at least two j-tiles and
    6*NELTS otherwise (the narrow rung measured tie or WIN vs the wide one on
    4 cores). M = 6 runs the same rungs on the 6 x 2*NELTS tile, which fits
    it with no masked tail. M > 192 takes the same heavy-band pick as
    wide-N."""
    comptime NELTS = simd_width_of[compute_dtype[dtype, FAST]()]()
    comptime WIDEN = compute_dtype[dtype, FAST]() != dtype
    var m = a.rows
    var n = c.cols
    var k = a.cols
    comptime if _IS_16_REG:
        if m <= 192:
            var wide = n >= 12 * NELTS * num_physical_cores() * 2
            if m == 6:
                if wide:
                    _prefill_16[dtype, 512, 12 * NELTS, False, WIDEN, 6, FAST=FAST](c, a, b)
                else:
                    _prefill_16[dtype, 512, 6 * NELTS, False, WIDEN, 6, FAST=FAST](c, a, b)
            elif wide:
                _prefill_16[dtype, 512, 12 * NELTS, False, WIDEN, FAST=FAST](c, a, b)
            else:
                _prefill_16[dtype, 512, 6 * NELTS, False, WIDEN, FAST=FAST](c, a, b)
        else:
            _prefill_kc_16[dtype, 3 * NELTS, 2048, WIDEN, WIDEN, FAST=FAST](c, a, b)
    else:
        comptime if dtype == DType.float32 or dtype == DType.float64:
            # Below M=192 the packed kernel splits only N, in 8*NELTS-wide
            # j-tiles. When those tiles do not share out evenly over the
            # cores (N=640 in f32 is 5 tiles on 4 cores), the last round
            # leaves cores idle. The 2D grid splits columns x row blocks
            # instead: f32 33x640x2048 229 -> 362 GFLOPS, 64x384x2048 1.8x,
            # 170x1100x3001 1.4x. Its single K panel per column is k*4*NELTS
            # elements, so it stays at K <= 3072, past which it lost (f32
            # 20x777x8192 0.57x). With tiles that share out within 90% the
            # packed kernel held level or won (N=1024, 1536, 2200, 3000).
            #
            # From 192 rows the grid won with even tiles too, up to N = 1024
            # and while A stays within 4 MB (it is read from source once
            # per column): f32 255x256x1500 388 -> 549 GFLOPS (torch 480),
            # 280x300x1200 1.8x, 600x640x1600 1.2x, f64 1.1-1.6x. At
            # N >= 1024 it held level (256x1024x3072 0.94x, 900x1000x1100
            # 1.02x), so those keep the packed kernel.
            # 192 to 300 rows on a narrow N split K too: the packed path's
            # 4*NELTS-wide j-tiles give each core one or two (N=320 is 5 of
            # them on 4 cores), and the K split shares out evenly. f32
            # 230x320x6000 1.65x, 256x384x4000 1.48x, 300x640x6000 1.19x; f64 192x320x3000 1.51x, 230x448x6000 1.29x,
            # 256x640x4000 1.13x (in-process A/B). N=256 and N=512 from 256
            # rows stay packed (f32 256x256x6000 0.89x, f64 300x512x4000
            # 0.93x), as do f64 past 256 rows (300x384x6000 0.93x) and K
            # below 3000 (f32 256x384x3000 0.96x).
            comptime big_m = 300 if dtype == DType.float32 else 256
            comptime min_k = 3073 if dtype == DType.float32 else 3000
            if (
                192 <= m <= big_m and n <= 640 and k >= min_k
                and (m < 256 or (n >= 320 and n % 256 != 0))
            ):
                packed_ksplit_gemm[dtype, 6, 4 * NELTS, 512, 2, 8 * NELTS](
                    c, a, b
                )
                return
            if k <= 3072:
                if m < 192:
                    var tiles = ceildiv(n, 8 * NELTS)
                    var cores = num_physical_cores()
                    # A ragged last tile counts by its width: N=416 is 4
                    # tiles in f32, the last 32 wide, so one core idles
                    # most of the round. Below K = 1024 the grid won there
                    # (84x416x455 1.37x, 158x450x537 1.42x, 100x430x845
                    # 1.29x); from 1024 the K split below held (65x416x1200
                    # grid 0.90x). f64 read mixed on this rule (84x416x455
                    # 0.95x, 38x678x769 1.23x) and keeps whole-tile counts.
                    var full = cores * ceildiv(tiles, cores) * 8 * NELTS
                    if 10 * tiles < 9 * cores * ceildiv(tiles, cores) or (
                        dtype == DType.float32 and k < 1024 and 10 * n < 9 * full
                    ):
                        pack_b_only_2d[dtype, 6, 4 * NELTS, 2, FAST=FAST](c, a, b)
                        return
                elif n < 1024 and m * k * size_of[Scalar[dtype]]() <= (1 << 22):
                    pack_b_only_2d[dtype, 6, 4 * NELTS, 2, FAST=FAST](c, a, b)
                    return
            # The rest below 192 rows split K instead: few j-tiles over 4
            # cores leave the last round lopsided (N=909 is 8 tiles, the
            # last 13 wide; N=256 is 2 tiles, so half the cores idle), and
            # split by K every core gets an equal share whatever N is.
            # f32 73x909x3793 1.25x (335 -> 418 GFLOPS, torch 437),
            # 79x1323x3380 1.13x, 100x256x5000 1.8x, 32x909x4000 1.2x;
            # f64 40x320x5000 1.7x, 32x909x2048 1.2x. Median over 239 f32
            # and 252 f64 grid shapes on this route: 1.21x and 1.13x. Few
            # rows on wide N stay packed, where the tiles already share out
            # and the partial sums cost more than they save: f32 32x2000x8000
            # 0.92x, f64 8x512x2048 0.86x, f64 150x1500x3000 0.92x.
            var ksplit: Bool
            comptime if dtype == DType.float32:
                ksplit = 8 <= m < 192 and (m > 32 or n < 2000) and n <= 3072
            else:
                ksplit = 16 < m < 192 and n < 1500
            if ksplit and k >= 1024:
                packed_ksplit_gemm[dtype, 6, 4 * NELTS, 512, 2, 8 * NELTS](
                    c, a, b
                )
                return
        comptime if WIDEN and dtype == DType.float16:
            # f16 under 192 rows: one K panel on the finer tile with A
            # widened to f32 once and shared, where the per-worker packed A
            # of the rungs below ran 0.55-0.9x of it (in-process, Emerald
            # Rapids, 4 cores: 56x700x1500 1.76x, 180x900x1200 1.43x,
            # 130x400x1000 1.33x, 64x2000x3000 1.29x, 150x600x3000 1.15x,
            # 45x900x2000 1.13x). Past K = 3072 over 1000+ columns it read
            # level or lost (80x1000x4000 0.92x, 100x1500x5000 1.02x).
            # From 110 rows over K 2500-4096 the 2D grid (B packed once per
            # column panel, A from its own f32 copy) ran further ahead:
            # warm 150x600x3000 1.21x, 120x600x3000 1.20x, 150x800x2500
            # 1.32x, 110x600x3000 1.16x, 140x400x4000 1.13x, 160x900x3500
            # 1.15x; mixed 1.14-1.32x, cold 1.14-1.26x (Emerald Rapids, 4
            # cores). At K = 2000 it read level (120x700x2000 0.99x,
            # 130x1000x2000 1.03x), and so did fewer rows in-process
            # (100x600x3000 0.96x).
            # 80-149 rows over 301-512 columns at K 4097-5000: the K groups
            # over packed B pieces (B widened as it packs, A per piece)
            # beat one K panel on the shared widened A (in-process, Emerald
            # Rapids, 4 cores): 92x332x4562 1.65x, 90x380x4200 1.54x,
            # 120x450x4500 1.25x, 80x320x6000 1.10x, 110x340x7000 1.06x,
            # 100x400x5000 1.04x; from K 6000 level at process level
            # (80x320x6000, 140x500x8000). 64 rows lost at K 4000
            # (64x400x4000 0.84x), and so did 600 columns at K 3000.
            if 80 <= m < 150 and 300 < n <= 512 and 4096 < k <= 5000:
                ksplit_packed_gemm[dtype, 6, 4, 1, KG=4, FUSE=True](c, a, b, 512)
                return
            if 110 <= m < 192 and 2500 <= k <= 4096:
                pack_b_only_2d[dtype, 6, 4 * NELTS, 2, FAST=FAST](c, a, b)
                return
            if m < 192 and (k <= 3072 or n < 1000):
                _prefill_kc[dtype, 4 * NELTS, True, True, FAST=FAST](c, a, b, k)
                return
            # 257-1024 rows: the same A widened once and shared, over K
            # panels of 2048, where the per-worker packed f16 A below keeps
            # C in an f32 staging copy over L2-sized panels (in-process,
            # Emerald Rapids, 4 cores): 512x2048x11008 1.05-1.2x,
            # 512x4096x6000 1.42x, 400x2000x6000 1.24x, 300x3000x5000 1.22x,
            # 300x1024x8000 1.11x, 768x2048x8192 1.09x; from 1500 rows level
            # (1500x1500x6000, 2048x1024x8192). Down projections from 384
            # rows (N > M, K >= 4N, K >= 4096: dn-m512) read level here
            # (512x2048x11008 1.02x) and are left to the route for them.
            if 256 < m <= 1024 and not (
                m >= 384 and n > m and k >= 4 * n and k >= 4096
            ):
                _prefill_kc[dtype, 4 * NELTS, True, True, FAST=FAST](
                    c, a, b, min(k, 2048)
                )
                return
        if m <= 64:
            _prefill[dtype, 256, 8 * NELTS, FAST=FAST](c, a, b)
        elif m < 192:
            _prefill[dtype, 512, 8 * NELTS, FAST=FAST](c, a, b)
        elif m <= 256:
            # KC=512 single L1-resident k-panel, finer TILE_N.
            _prefill[dtype, 512, 4 * NELTS, True, FAST=FAST](c, a, b)
        else:
            _prefill_kc[dtype, 4 * NELTS, WIDEN, WIDEN, FAST=FAST](
                c, a, b, _l2_resident_kc[dtype, FAST=FAST](4 * NELTS, k)
            )


# ===========================================================================
# Dispatch
# ===========================================================================


def _widen_f16_ok(m: Int, n: Int, k: Int) -> Bool:
    """Whether an f16 shape (ACCURATE, no AMX-FP16) runs through the f32
    cascade on widened copies. It won where the f16 cascade falls to its
    generic packed kernels, N up to M or a K of 4N and more: 2163x524x1433
    1.33x, 2048^3 1.37x, 1589x1174x5840 1.38x, 475x345x2643 1.24x,
    3106x65x8172 1.19x, 512x2048x11008 1.27x, 845x459x1159 1.29x. A wide N
    already runs well in f16 and lost to the copies (96x11008x2048 0.71x,
    128x2000x2000 0.87x, 202x750x2167 0.87x), and so did fewer than 64 rows
    (33x722x1907 0.76x) and shapes under about 2.3e8 multiply-adds, where
    the copies weigh more (300x300x746 0.80x, 64x64x16384 0.81x, 512^3
    0.83x, 200x200x4000 0.96x; from 400x400x1500 and 640^3 it won 1.16x),
    and so did a C under 100K elements over a deep K (256x256x4096 0.94x)."""
    # The f32 copies stay allocated between calls, so they stop at 256 MB
    # (larger shapes keep the f16 cascade).
    return (
        m >= 64
        and (n <= m or k >= 4 * n)
        and m * n * k >= (7 << 25)
        and m * n >= 100000
        and 4 * (m * k + k * n + m * n) <= (256 << 20)
    )


def _widen_ksplit_ok(m: Int, n: Int, k: Int) -> Bool:
    """Whether an f16 shape (ACCURATE, no AMX-FP16) runs the K split that
    widens A per row block (`widen_ksplit_gemm`). Up to N = 320 with K from
    1024 it ran ahead of both the f16 cascade and the widened f32 copies:
    3106x65x8172 1.13x, 1000x64x8000 1.6x, 400x100x8000 1.9x, 200x192x3000
    1.9x, 32x200x6000 2.1x, 300x300x1500 1.4x, 250x320x2000 1.5x,
    3000x16x6000 1.35x. Past 256K elements of C, or 128K under K = 2048,
    the f32 partials weigh more than the split saves (4000x100x3000 0.93x,
    2000x150x2500 0.97x, 2000x128x1024 0.93x, 3000x80x1200 0.93x),
    A B slice past three quarters of the L2 used to stream from L3 for
    every row block; it now runs in K pieces that fit the L2, up to a 64 MB
    f32 B: 3106x65x30000 1.8x, 300x192x10000 1.96x, 3000x80x20000 2.2x,
    64x256x16000 2.6x, 32x320x30000 1.9x, 250x320x8000 1.4x; on one core
    3106x65x8172 2.3x, 400x100x8000 2.2x. Under 32 rows the f16 cascade's
    few-row routes held (16x128x8000 0.90x). From K = 5000 it also ran
    ahead of the widened copies up to N = 640 (in-process, Emerald Rapids:
    334x384x6690 1.08-1.15x, 600x352x7000 1.08-1.22x, 450x400x9000
    1.10x, 256x512x6000 1.0-1.14x, 200x600x8000 1.11x); at K 3000-4500
    it lost (334x384x3000 0.78x)."""
    return (
        m >= 32
        and (n <= 320 or (n <= 640 and k >= 5000))
        and k >= 1024
        and (m * n <= (1 << 17) or (m * n <= (1 << 18) and k >= 2048))
        and k * n * 4 <= (64 << 20)
        and ceildiv(k, 64) >= num_physical_cores()
    )


def _f16_ncols_ok(m: Int, n: Int, k: Int, mnk: Int) -> Bool:
    """Whether a warm f16 shape of the 8-31 row shallow-K band (see the
    caller) runs the column split. On AVX-512 it runs bf16's tiles
    (`bf16_ncols_gemm`, over the storage dtype), which held where the older
    8-row tiles lost: from 2^19 at 12 rows or fewer over 500+ columns, and
    at K = 29-32 up to 24 rows (Granite Rapids, 4 cores, warm / right after
    an f32 300^3 call: 8x700x100 1.9x / 2.11x, 9x700x90 1.77x / 1.72x,
    10x800x80 1.51x / 1.64x, 12x500x100 1.46x / 1.57x, 12x700x64 1.23x /
    1.57x, 18x2000x32 1.27x / 1.37x, 22x1000x30 1.11x / 1.36x, 20x1000x32
    1.1x / 1.49x; 18x3012x26 1.11x, 12x3000x100 1.08x; cold keeps the
    serial route). It lost under 2^20 at 400 columns (10x400x128 0.91x
    warm), past 24 rows at K = 32 (31x4000x32 0.77x), and past 12 rows at
    K over 32, where the AMX tile kernel holds (31x2000x60 0.70x, 24x400x64
    0.77x, 16x256x128 0.93x). Without AVX-512 the 8-row tiles keep the
    narrower band they were measured on.
    """
    comptime if simd_width_of[DType.float32]() == 16:
        return (
            (m <= 12 and (mnk >= (1 << 20) or n >= 500))
            or (k <= 32 and m <= 24)
            or (k <= 28 and mnk >= (1 << 21))
        )
    else:
        return mnk >= (1 << 20) and (
            m <= 12 or (k <= 28 and (m <= 24 or mnk >= (1 << 21)))
        )


def _bf16_fma_rows_ok() -> Bool:
    """Whether the bf16 FMA routes for 8-31 rows (`bf16_ksplit_gemm`,
    `bf16_ncols_gemm`) may run ahead of the AMX tile kernel: only with more
    than one core. On one core the serial tile kernel ran ahead of them
    (Emerald Rapids, single-core build, separate processes: 18x85x7562 1.79x,
    20x64x6000 2.2x, 24x96x2000 4.0x, 31x48x4000 3.0x, 12x64x8000 1.55x,
    18x3012x26 1.07x, 12x5233x19 1.17x, 31x2000x60 2.95x,
    16x2000x100 2.4x, 24x4000x16 1.8x, 8x4096x64 1.33x). The callers keep
    the FMA routes on one core where the tile kernel held or lost: 2-8 rows
    on the K split (4x64x4000 0.72x, 2x64x8000 0.48x, 8x128x4000 0.73x
    through dispatch), under 2^21 on the K split (9x40x4000 0.92x), and 25-31
    rows with K under 16 on the column split. From K = 16 the tile kernel runs
    those rows 1.2-2.7x faster (65 shapes, N 1000-3500, K 16-64, geometric
    mean 1.7x). The core count comes from a static slot: the runtime query
    costs a cold call 2-3 us, which slowed 5-15 us calls (8x4096x64 0.82x cold
    on 4 cores)."""
    return physical_cores() > 1


def _bf16_ksplit_ok(m: Int, n: Int, k: Int) -> Bool:
    """Whether a bf16 shape of 2-31 rows over a deep K and a narrow N runs
    the K split that reads B in place (`bf16_ksplit_gemm`, AVX-512). The
    kernel it replaced on its old band (`widen_ksplit_gemm`: 2 or 9-20
    rows, K from 4000, N to 64, or to 85 from K = 7000) copied each
    worker's B slice to f32 first; reading B in place ran that band 1.1-2x
    (18x85x7562 1.2-1.5x, 18x40x7562 1.5x, 12x64x8000 1.4-2.0x, 9x40x4000
    2.0x, 20x64x6000 1.1-1.6x, 2x64x8000 2.6x) and moved the crossovers
    against the AMX tile kernel and the cascade's 2-7 row routes
    (Emerald Rapids, 4 cores, warm, medians in one process):
      2-8 rows, N to 320, K from 1000: 4x64x4000 2.1x, 6x128x2000 1.3x,
        8x128x4000 1.5x, 8x320x2000 1.2x, 2x128x4000 7x, 6x200x8000 4x
        (8x500x4000 0.94x, 8x1000x1000 0.82x, 8x320x600 0.86x);
      9-14 rows, N to 96 (to 128 up to K = 4000), K from 1000: 10x96x1000
        2.1x, 14x96x4000 1.8x, 14x128x2000 1.8x, 12x85x2000 1.9x
        (14x128x8000 0.92x, 14x200x2000 0.85x, 10x500x1000 0.69x);
      15-24 rows, N to 96, K from 2000: 18x64x2000 1.9x, 20x96x4000 1.6x,
        24x96x2000 1.9x, 24x64x8000 1.7x (20x128x4000 0.95x, 16x200x2000
        0.87x, 24x96x600 0.83x);
      25-31 rows, N to 64, K from 4000: 31x48x4000 1.8-2.1x, 31x24x8000
        2.1x, 28x64x4000 1.2-1.7x (31x64x2000 0.98-1.03x, 28x48x2000 0.82x,
        31x96x4000 0.98x).
    The new bands start at 2^19 multiply-adds; the old band keeps its own
    bounds. The 8-31 row bands were measured against the AMX tile kernel,
    so the caller asks for it there, and under 2^23 for a warm pool as
    well: at one call per 20 ms the split read 0.4x of serial AMX under
    2^22 (13x30x1500, 9x64x1000, 10x96x1000) and 0.9x just above it
    (24x96x2000; 31x64x4000 and 10x96x4400 level, 18x85x7562 1.3x). The
    2-7 row band replaces threaded cascade routes and read level or ahead
    cold (4x64x2100 1.1x, 2x130x2100 1.3x, 6x128x1000 1.2x, 6x17x6000
    0.9x)."""
    # Shape tests first: num_physical_cores() is a runtime query that cost
    # a cold call (one per 20 ms) 2-3 us when it ran ahead of them on every
    # bf16 shape (64x64x64 0.83x, 128x72x32 0.85x).
    if k < 1000 or m >= 32:
        return False
    var ok: Bool
    if (
        ((m == 2 and n >= 32 and (n >= 48 or k * n > 262144)) or 9 <= m <= 20)
        and k >= 4000
        and (n <= 64 or (n <= 85 and k >= 7000))
    ):
        ok = True
    elif m * n * k < (1 << 19):
        ok = False
    elif 2 <= m <= 8:
        ok = n <= 320
    elif m <= 14:
        ok = n <= 96 or (n <= 128 and k <= 4000)
    elif m <= 24:
        ok = n <= 96 and k >= 2000
    else:
        ok = n <= 64 and k >= 4000
    return ok and ceildiv(k, 64) >= num_physical_cores()


def matmul_dispatch[
    dtype: DType = DType.float64, precision: Precision = Precision.ACCURATE
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype]):
    """Compute C = A * B, routed to the kernel + tile that measured fastest
    for the shape. This cascade is the authoritative dispatch map; each
    regime's helper holds the tile picks and the per-branch rationale. Every
    target walks the same cascade of gates. The kernel column is the
    32-register pick (AVX-512, NEON), tuned on a 4-core AVX-512 Xeon in f64:

        bf16 + AMX, small        bf16_pick_gemm  up to 2^20 on one core and 2^19 on
                                               several: the kernel with the shortest
                                               estimated time (matmul/bf16pick.mojo)
        bf16 + AMX, M in 2..48   bf16_few_gemm  few rows, 32 to 64 columns of B at a time
                                               (`bf16_few_try`)
        bf16 + AMX, small B      bf16_row_bands_try  from 49 rows on four cores while the pool is
                                               warm: a band of rows each
        bf16 + AMX, N in 4..48   bf16_bands_try  33 to 470 rows over a deep K, in bands
                                               of up to 48 rows, K split over the cores
        bf16 + AMX, M >= 8       amx_bf16_gemm  tdpbf16ps tile kernel, K from 16, or from
                                               5 with a large C (`amx_shape_ok`,
                                               `bf16_short_sweep_ok`); while the
                                               pool is warm bf16_rows_gemm for N <= 400,
                                               K 48-248 (`bf16_rows_ok`),
                                               loops of products up to 2^21
                                               thread (`bf16_loop_gemm`), and on 4
                                               cores 2^20 to 2^22 do (`bf16_four_try`)
        bf16 + AMX, mid          bf16_rows_gemm  on one thread, K from 8
                                               (`bf16_small_ok`, `bf16_short_ok`)
        f16, M in 2..11          f16_rows_try  AVX-512 with B read in place: K split over
                                               the cores, or the columns
                                               (matmul/f16rows.mojo)
        f16 + AMX-BF16, N to 32  f16_ring_run  many rows, A split one K step ahead of
                                               the tile products (matmul/hiloring.mojo)
        f16, bf16, few columns   wide_dots_try  AVX-512: dot products along A's rows,
                                               rows or K split over the cores
                                               (matmul/widedots.mojo)
        f16 + AMX-BF16, mid      f16_pick_try  2^13 to 2^21 on one core, 2^14 to 2^22
                                               on four while the pool is warm: the
                                               kernel with the shortest estimated
                                               time (matmul/f16pick.mojo)
        f16 + AMX-FP16, M >= 64  amx_bf16_gemm  tdpfp16ps, same kernel (K >= 128,
                                               N >= 128, M*N*K >= 2^23)
        loops on shapes whose    _route_trial, _tile_trial  up to four of these routes
        winner changes with the                timed in the caller's own calls, the
        machine                                fastest one kept (matmul/trial.mojo)
        N in 1..13, K from 11-400 dot_rows_gemm f32/f64 on AVX-512: dot products in
                                               whole vectors (`dot_rows_ok`); with
                                               few rows for their K, K is split
                                               over the cores (`dot_ksplit_ok`)
        M in 1..4, few vectors   few_sums_gemm  f32/f64 on AVX-512, under 2^15 or on one
                                               core: several sums per element
        M == 1, on one core      one_row_gemm   f32/f64 on AVX-512, also under 3 * 2^13:
                                               12 rows of B per pass over C
        K in 1..14, small to mid short_k_sweep  f32/f64 on AVX-512: B in registers
                                               (`_short_k_try` from 16 rows)
        tiny  M*N*K < 2^19       serial_gemm   serial, no threads/packing
        M == 1                   decode_gemv   j-parallel GEMV, streams B once
        M in 2..128, big B       row_stream_gemm  f32/f64 on AVX-512: B read in
                                               row order, K split over the cores
        M in 2..64, narrow N     row_stream_small_gemm  B in the L2, deep K split
                                               over the warm cores
        M in 4..128, B in L2     row_stream_l2_gemm  the same walk on one core
                                               (`row_stream_l2_ok`)
        K in 10..256, big C      row_order_gemm  f32/f64 on AVX-512: C written in
                                               row order, B copied in blocks
        M in 2..5                _small_batch  packed MR=M, reuse B across rows
        thin-N  N<=8*NELTS, M>=64  _thin_n     M-parallel no-pack
        K from 200, few columns  chunk_sweep_gemm  f32/f64 on AVX-512, one core: the
                                               small tiles, K in pieces
                                               (`_chunk_sweep_ok`)
        M in 20..200, one core   pack_tile_gemm  f32/f64 on AVX-512, B in the L2
                                               (`pack_tile_ok`)
        medium boxes, 4 cores    pack_tile_split_gemm  the same with C in one
                                               piece per core (`pack_tile_bands`)
        M in 33..300, one core   colband_gemm  f32/f64 on AVX-512, B near or past
                                               the L2 (`_one_core_band_ok`)
        M in 65..300, N 65..256  nopack_gemm   f64 on AVX-512, B in the L2: rows
                                               split (`_row_split_ok`)
        small box  M>=N, B fits L2 _small_box  no-pack (square-ish machinery
                                               at B>384KB or a >=N/8 remainder)
        narrow-N  N<=192         packed NR=16  too few TILE_N=64 j-tiles
        square-ish  N<=M         _square_ish   pack-B-only 6x32, TileK=K
        wide-N  N>=K             _wide_n       packed 6x32 (pack-B-only 2D for
                                               small L3-resident box)
        tall-K  N<K              _tall_k       packed 6x32, cache-aware KC

    16-register x86 (AVX2 without AVX-512F, `_IS_16_REG`) walks the same
    gates with 12-accumulator tiles, because the 24-accumulator 6x4 tile
    spills there. Tuned on a 2-core AVX2 Xeon:

        M in 2..5       packed MR=M x 2*NELTS, KU=4
        thin-N          no-pack 6x1 / 6x2
        small box       pack-B-only 2D grid, 4x3 (f64) or 6x2 (f32),
                        gated on B <= L2/3 only
        narrow-N        2D grid when K<=2048 and M>=64, else packed 6x2
        square-ish      2D grid when N<=384 and K<=2048, else packed 4x3
        wide-N          2D grid 4x3 for the small L3-resident box, else
                        packed 4x3 (KC=512 to M=192, min(K, 2048) above)
        tall-K          packed 4x3 (KC=512 to M=192, min(K, 2048) above)
        M == 6          wide-N and tall-K swap 4x3 for 6x2 (an exact fit,
                        no masked tail); the small box takes the packed
                        6x2 tile with A packed per worker

    On the packed routes the widened dtypes (bf16, and f16 on x86 without
    avx512fp16) pack A, so it is widened to f32 once. Each 2D-grid pick
    above becomes the packed 6x2 tile for them, and so does the wide-N rung
    to M=192.

    The N<=M and M>=N gates keep square-ish and the no-pack routes off every
    wide headline shape (the LLM up/down projections are N >> M), where those
    kernels are catastrophic. The full rationale + measurements are in
    README.md and docs/DESIGN.md.

    `precision` (see matmul/precision.mojo): ACCURATE, the default, keeps
    f32/f64 in their own dtype and accumulates f16/bf16 in f32. FAST runs f32
    through the bf16 AMX tiles on AMX parts, up to 8 columns excepted, and lets f16 accumulate in f16
    on avx512fp16 targets; everything else is the same in both modes."""
    comptime if (
        (dtype == DType.float32 or dtype == DType.float64)
        and CompilationTarget.has_avx512f()
    ):
        var m = a.rows
        var n = c.cols
        var k = a.cols
        # Up to 13 columns: dot products along A's rows, in whole vectors
        # (matmul/dotrows.mojo). Under FAST f32 the AMX tiles win from 9 columns
        # (3459x12x209 1.8x); up to 8 they read 2.3x slower on 70 random shapes.
        if dot_ksplit_ok[dtype](m, n, k) and not _tiles_beat_dots[dtype, precision](m, n, k):
            _dot_ksplit[dtype](c, a, b)
            return
        if dot_rows_ok[dtype](m, n, k) and not _tiles_beat_dots[dtype, precision](m, n, k):
            _dot_rows[dtype](c, a, b)
            return
        # As in the first rule of `_cascade`.
        if n == 1 and m > 1 and k >= 32:
            rowdot_gemm(c, a, b)
            return
        # Up to 4 rows by a few vectors of columns: several sums per element of C
        # (matmul/fewsums.mojo). Larger ones go on to the splits of K and N,
        # which one core has no use for.
        if few_sums_ok[dtype](m, n, k) and (
            m * n * k < (1 << 15 if m >= 2 else 3 << 13)
            or (
                n * k * size_of[Scalar[dtype]]() <= (1 << 22 if m == 1 else 1 << 20)
                and physical_cores() == 1
            )
        ):
            few_sums_gemm(c, a, b)
            return
        # Straight to a serial kernel. With several cores, one row from 3 * 2^13
        # multiply-adds may be split (matmul/gemv.mojo). Wider f32 shapes that run on AMX tiles under FAST
        # start at 2^15.
        var mnk = m * n * k
        if m == 1 and (mnk < (3 << 13) or physical_cores() == 1):
            one_row_gemm(c, a, b)
            return
        if m >= 2 and mnk < (1 << 15):
            if _tiny_split[dtype](c, a, b, mnk):
                return
            if small_sweep_ok[dtype](m, n, k):
                small_gemm(c, a, b)
            else:
                serial_gemm[dtype, 6, 2](c, a, b)
            return
        # `_cascade` picks the same kernel up to 2^16, but only after the gates of
        # every larger route, 60-80 ns on calls of 0.7 to 1.2 us (f32 32x32x32
        # 1.1x, 64x32x32 1.07x). K under 90 keeps clear of `pack_tile_ok`.
        comptime if dtype == DType.float64 or precision != Precision.FAST:
            comptime W = simd_width_of[dtype]()
            if (
                m >= 13 and n > 13 and k >= 12 and k < 90 and mnk <= (1 << 16)
                and m * ceildiv(n, W) * W * k < (1 << (17 if dtype == DType.float32 else 16))
            ):
                if not _tiny_split[dtype](c, a, b, mnk):
                    small_gemm(c, a, b)
                return
            # Shapes whose fastest route changes with the machine.
            comptime if CompilationTarget.has_avx512f():
                if mnk >= (1 << 19) and _route_trial[dtype, precision](c, a, b):
                    return
    comptime if (
        dtype == DType.bfloat16 or (dtype == DType.float16 and precision != Precision.FAST)
    ) and CompilationTarget.has_avx512f():
        # Up to where the first other route starts: the row dots with 2 to 4
        # columns, `bf16_pick` and `f16_pick`. 25 random shapes under 4096
        # multiply-adds on Emerald Rapids, against `_cascade`: f16 1.43x and
        # bf16 1.33x in loops, 1.55x and 1.54x right after an f32 300^3 call;
        # 20 f16 ones from there to 2^13 1.10x and 1.22x.
        var n = c.cols
        if a.rows * n * a.cols < (4096 if n <= 4 else (6000 if dtype == DType.bfloat16 else 1 << 13)):
            if n == 1 and a.rows > 1 and a.cols >= 32:
                rowdot_gemm(c, a, b)
            else:
                _tiny_widened[dtype](c, a, b)
            return
    comptime if (
        (dtype == DType.bfloat16 or (dtype == DType.float16 and precision != Precision.FAST and not _HAS_AMX_FP16_TARGET))
        and CompilationTarget.has_intel_amx() and CompilationTarget.has_avx512f()
    ):
        # `_tile_trial` holds the other limits. With all of them here bf16 products of
        # 0.5-2 us that no trial takes were 4-9% slower on Granite Rapids (65x65x65).
        if a.rows * c.cols * a.cols >= (_TRIAL_BF16 if dtype == DType.bfloat16 else _TRIAL_F16) and _tile_trial[
            dtype, precision
        ](c, a, b):
            return
    _cascade[dtype, precision](c, a, b)


@no_inline
def _route_trial[
    dtype: DType, precision: Precision
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype]) -> Bool:
    """C = A * B in f32 or f64 for a shape of `_trial_routes`, on the route that is
    the fastest on this machine if the calls are a loop (matmul/trial.mojo).
    False, with nothing done, for every other shape."""
    var m = a.rows
    var n = c.cols
    var k = a.cols
    var routes = _trial_routes[dtype](m, n, k)
    if routes == 0:
        return False
    if not trial_enter() or not (pool_warm_peek() and pool_ready(4)):
        _cascade[dtype, precision](c, a, b)
        trial_leave()
        return True
    # The default is what `_cascade` runs.
    var bands = pack_tile_bands[dtype](m, n, k) if m * n * k >= (1 << 20) else 0
    var default = _BANDS if _row_bands_ok[dtype](m, n, k) else (_TILES if bands > 0 else _REST)
    var t = trial_begin(
        1 if dtype == DType.float32 else 2, m, n, k, routes | (1 << default), default, 30_000
    )
    if t.route == _BANDS:
        if m * n * k < (1 << 21):
            small_rows_gemm(c, a, b)
        else:
            row_bands_gemm(c, a, b)
    else:
        # The tiles too: with a second caller they were no longer inlined in
        # `_cascade`, which slowed small products that never get here (f32 200x53x12
        # 0.93x).
        _cascade[dtype, precision](c, a, b, t.route)
    trial_end(t)
    trial_leave()
    return True


# The fewest multiply-adds of a trial, see `_tile_trial_ok`.
comptime _TRIAL_F16 = 1 << 15
comptime _TRIAL_BF16 = 1 << 21


@always_inline
def _tile_trial_ok[dtype: DType](m: Int, n: Int, k: Int) -> Bool:
    """The f16 and bf16 products on an AMX part whose routes a loop times
    (`_tile_trial`): those of up to a few dozen microseconds, where the speed of
    the tile unit and of the cores next to it decides, and both differ between
    machines. bf16 under 2^21 multiply-adds stays out: up to 2^19 it runs on one
    core, which next to helpers that wait for work looks slower than it is on its own
    (32x64x64 0.58x with a trial), and above that more shapes lost than gained
    (183x110x43 0.84x, 56x126x176 0.92x). In f16 a K under 32 never gained. So does bf16 on one core, where the default
    was level with the version of December 24."""
    if m < 16 or n < 16:
        return False
    var work = m * n * k
    comptime if dtype == DType.float16:
        # Up to 32 columns the default can be the ring kernel, whose gate looks at the
        # calls before. Among other routes it isn't asked for as in a loop of its own:
        # one core 128x32x32 0.83x with a trial, four 64x32x128 0.94x.
        if n <= 32 and (m >= 22 if physical_cores() == 1 else m >= 64 and work >= (1 << 18) and work < (1 << 21)):
            return False
        return k >= 32 and work >= _TRIAL_F16 and work <= (1 << 23)
    return k >= 16 and work >= _TRIAL_BF16 and work <= (1 << 23) and physical_cores() > 1


@no_inline
def _tile_trial[
    dtype: DType, precision: Precision
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype]) -> Bool:
    """C = A * B in f16 or bf16, in a loop on the route that `trial_begin` names
    (matmul/trial.mojo). False, with nothing done, for a shape that
    `_tile_trial_ok` leaves out. Route 0 is what `_cascade` runs, and the others are:

            f16                              bf16
        1   AVX-512                          main tile sweep, all cores
        2   split of rows and columns on     split of rows on tiles, all cores
            tiles, all cores
        3   tiles on one core                few-row kernel on all cores up to 48
                                             rows, else the row split on one

    In f16 a loop wakes the pool, since a small one on one core would never find
    out that all cores are faster. Too small for that, only the routes on one core
    race, in a table entry of their own. The routes round differently, so the last
    bits of a result can change from one call of a loop to another, as they already
    can when the tile unit or the pool wakes up."""
    if not _tile_trial_ok[dtype](a.rows, c.cols, a.cols):
        return False
    comptime F16 = dtype == DType.float16
    var cores = physical_cores()
    var routes = 0
    if trial_enter() and cores <= 4 and amx_bf16_usable():
        if cores == 1:
            routes = 0b1011
        elif pool_warm_peek() and pool_ready(cores):
            routes = 0b1111
        elif F16:
            var work = a.rows * c.cols * a.cols
            if work >= (1 << 17) and loop_under_way() and pool_free():
                routes = 0b1111
            elif work <= (1 << 19):
                routes = 0b1011
                cores = 1
    if routes == 0:
        _cascade[dtype, precision](c, a, b)
        trial_leave()
        return True
    var t = trial_begin(
        (3 if F16 else 4) + (0 if routes == 0b1111 or physical_cores() == 1 else 2),
        a.rows, c.cols, a.cols, routes, 0, 100_000,
    )
    if t.route == 0:
        _cascade[dtype, precision](c, a, b)
    else:
        comptime if dtype == DType.float16:
            var done = False
            if t.route == 3 and a.rows <= 48:
                done = f16_few_gemm(
                    rebind[Matrix[DType.float16]](c),
                    rebind[Matrix[DType.float16]](a),
                    rebind[Matrix[DType.float16]](b),
                    1,
                )
            elif t.route != 1:
                done = f16_hilo_gemm(
                    rebind[Matrix[DType.float16]](c),
                    rebind[Matrix[DType.float16]](a),
                    rebind[Matrix[DType.float16]](b),
                    cores if t.route == 2 else 1,
                )
            if not done:
                # Also with an inf or a NaN.
                _cascade[dtype, precision](c, a, b, _NO_TILES)
        else:
            if t.route == 3 and a.rows <= 48:
                bf16_few_gemm(
                    rebind[Matrix[DType.bfloat16]](c),
                    rebind[Matrix[DType.bfloat16]](a),
                    rebind[Matrix[DType.bfloat16]](b),
                    cores,
                )
            elif t.route != 1:
                bf16_rows_gemm(
                    rebind[Matrix[DType.bfloat16]](c),
                    rebind[Matrix[DType.bfloat16]](a),
                    rebind[Matrix[DType.bfloat16]](b),
                    cores if t.route == 2 else 1,
                )
            elif cores == 1:
                amx_bf16_gemm(c, a, b)
            else:
                # With all threads whatever ran before, or its time in a trial
                # says little about a loop of it.
                var g = _amx_geometry_bf16(a.rows, a.cols, c.cols, True, True)
                amx_bf16_gemm_geo(
                    rebind[Matrix[DType.bfloat16]](c),
                    rebind[Matrix[DType.bfloat16]](a),
                    rebind[Matrix[DType.bfloat16]](b),
                    g[0], g[1], g[2], cores, g[3], 0 if a.rows <= 48 else g[4],
                )
            amx_note_awake()
    trial_end(t)
    trial_leave()
    return True


@no_inline
def _cascade[
    dtype: DType, precision: Precision
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype], forced: Int = -1):
    """The routes of `matmul_dispatch` past the smallest products. A
    function of its own because the compiler moves most of its size tests to
    the top, where they cost every small product 10 ns or more. `forced` is
    `_TILES`, `_REST` or `_NO_TILES` where a trial (matmul/trial.mojo) wants that
    route."""
    # Only f16 has a FAST variant of the cascade's kernels (native f16
    # arithmetic); every other dtype instantiates them once.
    comptime FAST = precision == Precision.FAST and dtype == DType.float16
    comptime NELTS = simd_width_of[compute_dtype[dtype, FAST]()]()
    comptime WIDEN = compute_dtype[dtype, FAST]() != dtype
    var m = a.rows
    var n = c.cols
    var k = a.cols

    # f16 and bf16 with a few rows over a large B, read in the order it is
    # stored (matmul/widestream.mojo). Unmeasured on parts with AMX-FP16.
    comptime if (
        (dtype == DType.float16 or dtype == DType.bfloat16)
        and not FAST and not _IS_16_REG and not _HAS_AMX_FP16_TARGET and simd_width_of[DType.float32]() == 16
    ):
        if m >= 2 and m <= 20 and n * k >= 280_000 and wide_stream_ok[dtype](m, n, k, physical_cores()):
            wide_stream_gemm(c, a, b, physical_cores())
            return

    # bf16 from 49 rows over a small B on four cores: a quarter of the rows each, in
    # bands on AMX tiles (matmul/bf16few.mojo).
    comptime if dtype == DType.bfloat16 and CompilationTarget.has_intel_amx():
        if m >= 49 and m <= 420 and n >= 4 and k >= 16 and n * k <= (1 << 19) and amx_bf16_usable():
            if bf16_row_bands_try(
                rebind[Matrix[DType.bfloat16]](c),
                rebind[Matrix[DType.bfloat16]](a),
                rebind[Matrix[DType.bfloat16]](b),
            ):
                return

    # bf16 with 33 to 470 rows, few columns and a deep K, in bands of rows on AMX
    # tiles (matmul/bf16few.mojo). Ahead of the dot products from 4 columns.
    comptime if dtype == DType.bfloat16 and CompilationTarget.has_intel_amx():
        if m >= 33 and 4 <= n <= 48 and k >= 500 and amx_bf16_usable():
            if bf16_bands_try(
                rebind[Matrix[DType.bfloat16]](c),
                rebind[Matrix[DType.bfloat16]](a),
                rebind[Matrix[DType.bfloat16]](b),
            ):
                return

    # Set when a tile kernel was the pick and had to decline: the others are not asked.
    var tiles_off = dtype == DType.float16 and forced == _NO_TILES
    # Set when the K split of matmul/hiloslices.mojo was asked here and declined, so
    # that an inf or a NaN doesn't make it run twice.
    var slices_asked = False
    # f16 with 10 to 32 columns, A split one K step ahead of the tile products
    # (matmul/hiloring.mojo). Ahead of the dot products from 10 or 11 columns.
    comptime if dtype == DType.float16 and not FAST and not _HAS_AMX_FP16_TARGET and CompilationTarget.has_intel_amx():
        if tiles_off:
            pass
        elif n >= 10 and n <= 32 and m >= 22 and amx_bf16_usable() and f16_ring_now(m, n, k):
            if f16_ring_run(
                rebind[Matrix[DType.float16]](c),
                rebind[Matrix[DType.float16]](a),
                rebind[Matrix[DType.float16]](b),
                physical_cores(),
            ):
                return
            # An inf or a NaN.
            tiles_off = True
        # Too few rows for it on four cores: K split instead (matmul/hiloslices.mojo),
        # ahead of the estimates for small products, which don't know this kernel.
        elif n >= 23 and n <= 32 and m >= 65 and m <= 128 and amx_bf16_usable():
            if f16_slices_try(
                rebind[Matrix[DType.float16]](c),
                rebind[Matrix[DType.float16]](a),
                rebind[Matrix[DType.float16]](b),
            ):
                return
            slices_asked = True

    # f16 and bf16 with few columns: dot products along A's rows in whole
    # vectors (matmul/widedots.mojo). Unmeasured on parts with AMX-FP16.
    comptime if (
        (dtype == DType.float16 and not FAST and not _HAS_AMX_FP16_TARGET)
        or (dtype == DType.bfloat16 and _HAS_AVX512_BF16)
    ) and CompilationTarget.has_avx512f():
        if n <= WIDE_DOT_TRY_N and wide_dots_try[dtype](c, a, b):
            return

    # Matrix times vector: dot products along A's rows (matmul/rowdot.mojo).
    # Ahead of AMX, which pads b to a 16-column panel (4096x1x4096 bf16
    # 1.24x over it). With K under 32 a row is shorter than one unrolled
    # step and runs scalar, and the serial kernel wins (9x1x17 f32 0.63x).
    if n == 1 and m > 1 and k >= 32:
        rowdot_gemm(c, a, b)
        return

    # Two to four columns of f16 or bf16 the same way over a transposed copy
    # of B, from a few thousand multiply-adds: Emerald Rapids, 4 cores, 35
    # random f16 shapes up to 2^17 against the 12x1 tile, 1.0-1.8x up to 2^14
    # and 1.3-4.4x above, right after an f32 300^3 call too. With K under 32
    # that tile stays ahead (974x2x17 0.82x). Larger ones come here further
    # down, and so does bf16 where the AMX tiles go first (392x3x67 0.54x).
    comptime if (dtype == DType.float16 or dtype == DType.bfloat16) and not FAST and CompilationTarget.has_avx512f():
        if (
            2 <= n <= ROWDOT_MAX_N and k >= 32 and m >= (8 if n == 2 else 16)
            and m * n * k >= 4096 and m * n * k < (1 << 17)
            and not (dtype == DType.bfloat16 and amx_usable[dtype]())
        ):
            rowdot_gemm(c, a, b)
            return
        # The tiles are 1 in 5 full at 2 or 3 columns, so with bf16 too the
        # row dots win on several cores while the pool is up, random shapes in
        # this range: 1.0-4x right after an f32 300^3 call (52). In loops the
        # tiles are awake, and only a deep K beats them: 1.2-2.9x with 2
        # columns from K = M (14), 1.3-2x with 3 from K = 4 M (4), but
        # 1260x2x92 0.79x and 235x3x188 0.69x. Into a cold pool the tiles win
        # (500x2x310 every 20 ms 0.36x). One worker gains with 2 columns over
        # a deep K (139x2x936 1.6x) and loses with more rows or a shorter K
        # (265x2x274 0.81x, 704x2x894 0.72x); from 2^18 multiply-adds the row
        # dots would wake a cold pool.
        comptime if dtype == DType.bfloat16:
            var work_r = m * n * k
            if (n == 2 or n == 3) and m >= 48 and k >= 32 and work_r < (3 << 19) and (
                (
                    work_r >= (1 << 17) and physical_cores() > 1 and pool_warm_peek()
                    # A gain of next to nothing: only a loop reads as awake.
                    and (k >= (m if n == 2 else 4 * m) or not amx_awake(m, n, k, 1))
                )
                or (
                    n == 2 and m > 48 and k >= 300
                    and work_r < ((1 << 19) if physical_cores() == 1 else (1 << 18))
                )
            ):
                rowdot_gemm(c, a, b)
                return

    # Small f32 and f64 products on even row blocks and column tiles
    # (matmul/smalltile.mojo). Below about 2^17 multiply-adds (2^16 in f64),
    # counting N in whole vectors, one core runs them. Past that a warm pool
    # splits the rows: from 16 rows up to 2^19, where a cold pool stays on
    # one core, and from 32 rows a little further (3 * 2^18, f64 3 * 2^19).
    # Emerald Rapids, separate processes, random shapes: one core median 1.12x
    # in f32 and 1.08x in f64, 4 cores 1.09-1.19x in a loop, right after an f32
    # 300^3 call and on a cold pool. Bigger products gain from the work
    # stealing below (53x200x95 0.91x after that call), and so does a very
    # narrow N, hence the padded count (279x4x497 0.75x), and a K past 256
    # (f64 120x37x268 0.91x).
    # 17-24 and 33-48 columns in f32 (9-12 and 17-20 in f64) keep their
    # half-vector tiles once threaded (203x44x31 0.83x, 499x39x120 0.86x).
    # Under FAST the f32 shapes that run on AMX tiles stay there.
    comptime if (
        (dtype == DType.float32 or dtype == DType.float64)
        and CompilationTarget.has_avx512f()
    ):
        comptime F64 = 1 if dtype == DType.float64 else 0
        var mnk_s = m * n * k
        var on_amx = False
        comptime if precision == Precision.FAST and dtype == DType.float32:
            on_amx = mnk_s >= (1 << 15) and amx_f32_shape_ok(m, n, k) and amx_bf16_usable()
        # A short K from 2^15 multiply-adds, where the front function stops.
        if not on_amx and 1 <= k <= SHORT_MAX_K and m >= 16 and _short_k_try[dtype](c, a, b):
            return
        # Few rows over a B in the L2, on one core.
        if not on_amx and 2 <= m <= 12 and physical_cores() == 1 and _few_rows_ok[dtype](m, n, k):
            few_rows_gemm[dtype](c, a, b)
            return
        # Few columns and K from 200 on one core: K in pieces
        # (matmul/smalltile.mojo).
        if not on_amx and k >= 200 and physical_cores() == 1 and _chunk_sweep_ok[dtype](m, n, k):
            chunk_sweep_gemm(c, a, b)
            return
        # A B inside the L2 under a few dozen rows, on one core
        # (matmul/packtile.mojo).
        if not on_amx and physical_cores() == 1 and pack_tile_ok[dtype](m, n, k):
            pack_tile_gemm(c, a, b)
            return
        # Medium products while the pool is warm: rows split, B read in place.
        # The first check asks for a recent call, the second for helpers that are
        # up, since a question to `pool_is_warm` counts as a call too.
        if (
            not on_amx
            and forced < 0
            and _row_bands_ok[dtype](m, n, k)
            and pool_warm_peek()
            and pool_ready(physical_cores())
        ):
            if mnk_s < (1 << 21):
                small_rows_gemm(c, a, b)
            else:
                row_bands_gemm(c, a, b)
            return
        # The same tiles with one piece of C per core. Under 2^20 multiply-adds
        # the small kernels below win in a loop (f32 80x72x100 0.90x, 90x80x101
        # 0.89x, f64 60x130x120 0.94x).
        if not on_amx and forced != _REST and mnk_s >= (1 << 20):
            var bands = pack_tile_bands[dtype](m, n, k)
            if forced == _TILES and bands == 0:
                bands = 4
            if bands > 0:
                pack_tile_split_gemm(c, a, b, bands)
                return
        # Medium M on one core, B packed under the first row block's FMAs.
        if (
            not on_amx
            and m >= 33
            and physical_cores() == 1
            and _one_core_band_ok[dtype](m, n, k)
        ):
            colband_gemm[dtype, 6, 4, 4](c, a, b, 512)
            return
        # A narrow N and a deep K under few rows: K split over the cores while
        # the pool is warm and no other thread is in such a call
        # (matmul/rowstream.mojo). Otherwise one core does the same parts, so
        # the result never depends on the timing of the calls.
        if not on_amx and row_stream_small_ok[dtype](m, n, k):
            var warm = pool_is_warm()
            var alone = sole_begin()
            row_stream_small_gemm(c, a, b, alone and warm and pool_free())
            sole_end()
            return
        # One row over a B of a few hundred KB: the columns split
        # (matmul/gemv.mojo) while the helpers are up or in a loop long enough
        # to wake them, and only if no other thread is in such a call.
        if not on_amx and m == 1 and gemv_cols_ok[dtype](n, k):
            if pool_ready(physical_cores()) or loop_under_way():
                var alone = sole_begin()
                var split = alone and pool_free()
                if split:
                    gemv_cols_gemm(c, a, b)
                sole_end()
                if split:
                    return
        # Few rows at 1 to 5 us: the columns split.
        if not on_amx and 2 <= m <= 7 and _few_rows_split_try[dtype](c, a, b):
            return
        # A B in the L2 but past the L1, on one core (matmul/rowstream.mojo).
        if not on_amx and row_stream_l2_ok[dtype](m, n, k):
            row_stream_l2_gemm(c, a, b)
            return
        comptime if dtype == DType.float64:
            if _row_split_ok(m, n, k):
                nopack_gemm[dtype, 6, 4](c, a, b)
                return
        if not on_amx and mnk_s < (3 << 19) and small_sweep_ok[dtype, SPLIT=True](m, n, k):
            var padded = m * ceildiv(n, NELTS) * NELTS * k
            var half_tile = (
                (8 < n <= 12) or (16 < n <= 20) if dtype == DType.float64
                else (16 < n <= 24) or (32 < n <= 48)
            )
            if padded < (1 << (17 - F64)):
                if not _tiny_split[dtype](c, a, b, mnk_s):
                    small_gemm(c, a, b)
                return
            if physical_cores() == 1:
                if mnk_s < (1 << 19) or (not half_tile and mnk_s < (1 << 20)):
                    small_gemm(c, a, b)
                    return
            elif not half_tile and m >= 16 and k >= 8 and padded < (3 << (18 + F64)):
                if mnk_s < (1 << 19):
                    if pool_is_warm():
                        small_rows_gemm(c, a, b)
                    else:
                        small_gemm(c, a, b)
                    return
                if m >= 32 and k <= 256 and pool_warm_peek():
                    small_rows_gemm(c, a, b)
                    return

        # The same sweep past 2^20 multiply-adds on one core.
        if (
            not on_amx
            and physical_cores() == 1
            and _one_core_sweep_ok[dtype](m, n, k)
            and not row_stream_ok[dtype](m, n, k)
        ):
            small_gemm(c, a, b)
            return

        # Shallow K over a C of 4 MB or more: written in row order, so the
        # prefetchers follow it when it comes from memory
        # (matmul/colblock.mojo).
        if not on_amx and row_order_ok[dtype](m, n, k):
            row_order_gemm(c, a, b)
            return

        # Few rows of f32 or f64 over a B past the L2: the call runs at the
        # speed B streams in, and reading B in row order brought it in 1.1-3x
        # faster than the column panels of the routes below
        # (matmul/rowstream.mojo).
        if not on_amx and row_stream_ok[dtype](m, n, k):
            row_stream_gemm(c, a, b)
            return

    # Small bf16 products on an AMX part: an estimate of each kernel's time
    # picks between the tile kernels and the AVX-512 routes below
    # (matmul/bf16pick.mojo). When the tile unit is asleep they have to earn
    # its wake-up back.
    comptime if dtype == DType.bfloat16:
        if bf16_pick_range(m, n, k) and amx_usable[dtype]():
            var picked = bf16_pick(m, n, k)
            var pick = picked[0]
            var awake = pick != PICK_AVX and amx_awake(m, n, k, picked[1])
            # In a loop of them all cores help, also where one core is better
            # off with AVX-512 (230x147x4 2.0x).
            if (awake or pick == PICK_AVX) and m > 48 and bf16_loop_gemm(
                rebind[Matrix[DType.bfloat16]](c),
                rebind[Matrix[DType.bfloat16]](a),
                rebind[Matrix[DType.bfloat16]](b),
            ):
                amx_note_awake()
                return
            if awake:
                bf16_pick_gemm(
                    rebind[Matrix[DType.bfloat16]](c),
                    rebind[Matrix[DType.bfloat16]](a),
                    rebind[Matrix[DType.bfloat16]](b),
                    pick,
                )
                # Not on smaller calls: the clock read costs them up to 10%.
                if m * n * k >= (1 << 19):
                    amx_note_awake()
                return
            tiles_off = True
        elif bf16_four_range(m, n, k) and pool_warm_peek() and amx_usable[dtype]():
            # From 2^20 to 2^22 on four threads, while the pool is up.
            if bf16_four_try(
                rebind[Matrix[DType.bfloat16]](c),
                rebind[Matrix[DType.bfloat16]](a),
                rebind[Matrix[DType.bfloat16]](b),
            ):
                return
    # f16 with 2 to 11 rows, B read in place (matmul/f16rows.mojo). Unmeasured
    # on parts with AMX-FP16.
    comptime if dtype == DType.float16 and not FAST and not _HAS_AMX_FP16_TARGET:
        if f16_rows_try(
            rebind[Matrix[DType.float16]](c),
            rebind[Matrix[DType.float16]](a),
            rebind[Matrix[DType.float16]](b),
        ):
            return
    # The estimate again, for f16 on the bf16 tiles (matmul/f16pick.mojo), while the pool
    # is up. A call into a cold one asks the gates further down.
    comptime if dtype == DType.float16 and not FAST and not _HAS_AMX_FP16_TARGET and CompilationTarget.has_intel_amx():
        if not tiles_off and f16_pick_range(m, n, k) and (physical_cores() == 1 or pool_warm_peek()) and amx_bf16_usable():
            if f16_pick_try(
                rebind[Matrix[DType.float16]](c),
                rebind[Matrix[DType.float16]](a),
                rebind[Matrix[DType.float16]](b),
            ):
                return
            tiles_off = True

    # bf16 with 2 to 48 rows on an AMX part: B goes through the L1, up to 64
    # columns at a time (matmul/bf16few.mojo).
    comptime if dtype == DType.bfloat16:
        if not tiles_off and m <= 48 and m >= 2 and k >= 16 and amx_usable[dtype]():
            if bf16_few_try(
                rebind[Matrix[DType.bfloat16]](c),
                rebind[Matrix[DType.bfloat16]](a),
                rebind[Matrix[DType.bfloat16]](b),
            ):
                return

    # bf16 with under 32 rows and K up to 128 below 2^22, the band where AMX
    # runs on one core: the column split's four cores ran 1.8-3.3x faster
    # (8x4096x64, 12x5233x19, 16x2000x32, 18x3012x26, 24x1000x16,
    # 20x1500x100). Near 32 rows a narrow N kept serial AMX ahead
    # (31x256x128 0.52x, 31x512x128 0.90x, 24x300x128 0.88x), 25-31 rows
    # at K 128 lost even at N 1000 (31x1000x128 0.84x), and so did products
    # under 2^19 (8x300x64 0.89x, 8x300x16 0.47x; the cascade's own warm
    # check owns that range, and asking twice in one call warmed it). Only
    # while the pool is warm: a cold wake cost more than the call
    # (31x1000x128 cold 88 -> 217 us in review, 31x2000x60 0.62x). Without
    # AMX the cascade picks as before.
    # f16 under ACCURATE on AMX-FP16 takes the same split with A and B
    # widened to f32 (Granite Rapids, 4 cores: 12x5233x19 2.7x, 8x4096x64
    # 2.7x, 24x4000x16 2.2x, 12x2000x100 2.1x, 16x8000x30 2.2x, 30x5000x20
    # 1.9x; right after an f32 300^3 call 1.1-2.0x), from 2^20 and only at
    # 12 rows or fewer or K up to 28 (from 2^21 past 24 rows). Under 2^20
    # and at K 32 it lost right after the f32 call (22x1000x30 0.68x,
    # 9x700x90 0.95x, 18x2000x32 0.90x, 31x2000x32 0.86x), and 16-24 rows
    # at K 60-128 lost warm (24x400x64 0.89x, 16x256x128 0.87x).
    # bf16 takes the widened tiles too: A converted to f32 once per worker
    # saves the per-row bf16 broadcast (Emerald Rapids, 4 cores: 31x2000x60
    # 1.21x, 16x2000x100 1.19x, 24x4000x16 1.16-1.21x, 12x5233x19 1.13x,
    # 18x3012x26 1.07-1.10x; right after an f32 300^3 call 1.0-1.6x; cold
    # level).
    # bf16 on AVX-512 runs the band on even row blocks with tiles sized to
    # the block (`bf16_ncols_gemm`; against the 8-row tiles, medians over
    # 3-4 processes: 12x5233x19 1.08-1.12x, 18x3012x26 1.10-1.18x,
    # 12x2000x100 1.17x, 20x1500x100 1.15x, 31x2000x60 1.15x, 8x4096x64
    # 1.10x, 24x1400x16 and 24x4000x16 level). The 25-31 row cut at
    # N = 1000 stays: against serial AMX the new tiles read 0.7-1.3x from
    # process to process below it (28x986x54 1.33, 1.15, 1.29, 0.83, 0.83,
    # 0.88, 1.08x; 28x500x54 0.77-1.15x, 31x700x48 0.80-1.17x).
    # amx_usable comes first so a host without the tile unit never asks
    # pool_is_warm() here.
    comptime if dtype == DType.bfloat16 or (dtype == DType.float16 and not FAST and not _IS_16_REG):
        var mnk_b = m * n * k
        if (
            8 <= m < 32
            and n >= (256 if m <= 16 else (400 if m <= 24 else 1000))
            and k <= (128 if m <= 24 else 64)
            and (1 << 19) <= mnk_b < (1 << 22)
            and (
                dtype == DType.bfloat16
                or _f16_ncols_ok(m, n, k, mnk_b)
            )
            and amx_usable[dtype]()
            and pool_is_warm()
            and (
                dtype != DType.bfloat16
                # Under K = 16 the tile kernel declines, and the cascade reads
                # 0.78-0.90x of this split on one core (28x4000x12, 26x8000x9).
                or (m >= 25 and k < 16 and mnk_b < (1 << 21))
                or _bf16_fma_rows_ok()
            )
        ):
            comptime if simd_width_of[DType.float32]() == 16:
                comptime assert BF16_NCOLS_KMAX >= 128, "the band's K fits bf16_ncols_gemm"
                bf16_ncols_gemm(c, a, b)
            else:
                nopack_ncols_gemm[dtype, 8, 3, WIDEN=True](c, a, b)
            return

    # bf16 / f16 on an AMX part: the tile kernel (docs/SOL.md idea 3),
    # tdpbf16ps for bf16 on any shape above the tiny cutoff with at least 8
    # rows, tdpfp16ps for f16 inside the stricter amx_f16_shape_ok gate on
    # AMX-FP16 parts (partial tiles are zero-padded). Every other dtype,
    # machine, and shape falls through to the cascade unchanged.
    # bf16 with at most 20 rows, a narrow N and a deep K: the tile kernel
    # pads the rows to 32 and packs all of B for so few rows, and the K
    # split that widens A per row block ran ahead: 18x40x7562 1.89x,
    # 20x64x6000 1.5x, 18x16x7562 1.35x, 20x17x8000 1.23x, 18x85x7562
    # 1.1x, and on two rows over the cascade's 2-row route, 2x64x8000 3.3x.
    # From 24 rows, past 64 columns at K under 7000, or under K = 4000 the
    # tile kernel held (24x128x5000 0.96x, 20x90x4096 0.92x, 18x85x2000
    # 0.63x), and so did the cascade at 3-8 rows (4x85x7562 0.72x). Two
    # rows under 48 columns take it only once B passes 512 KB, where the
    # cascade drops to 5 GFLOPS (2x40x7000 9x, 2x36x9000 10x); below that
    # it held (2x32x4000 0.65x, 2x40x6000 0.89x). f16 under ACCURATE takes
    # the same rule ahead of AMX-FP16 (2x64x8000 3.2x, 9x64x4000 1.24x,
    # 20x17x8000 1.12x, 20x64x6000 1.05-1.10x; 18x40x7562 and 10x90x10000
    # level). Without AMX-FP16 the same holds for f16 (Emerald Rapids, 4
    # cores, warm: 2x48x6000 32x, 2x64x8000 9.9x, 18x40x7562 1.95x, 16x40x8000
    # 1.91x, 9x64x4000 1.78x, 20x17x8000 1.58x, 14x80x7500 1.44x, 18x85x7562
    # 1.30x; 10x90x10000 level), where the cascade's few-row routes read B
    # once per row block. A cold pool keeps the cascade's routes.
    # bf16 with 9-31 rows over a deep K on an AMX part: the tile kernel
    # split over K, one slice per core (`amx_few_rows_ks`), ahead of the
    # FMA K split below and the row or column split of the tile kernel.
    # Under 2^23 only on a warm pool: at one call per 20 ms the split lost
    # to the FMA K split there (10x64x2000 0.47x, 24x96x2000 0.86x,
    # 12x17x8000 0.87x) and held from 2^23 (18x85x7562 1.05x, 31x512x3000
    # 1.09x, 31x1024x8000 level). From 64 rows K under 6000 also takes
    # it only warm: cold it lost (300x200x4000 0.87x, 64x48x4000 0.87x,
    # 96x200x4000 0.88x) and from K 6000 it held (64x64x10000 1.42x,
    # 72x128x6000 1.29x, 96x64x6000 1.26x). The routes below ask `pool_is_warm`
    # themselves, and a second ask in the same call would find the pool
    # warm (asking counts as activity), so this one only peeks.
    # f16 on AMX-FP16 takes the same split (Granite Rapids build, 4 cores,
    # separate processes against the f16 routes: warm 64x64x10000 2.1x,
    # 40x300x5000 2.1x, 12x128x6000 1.9x, 96x200x6000 1.8x, 24x256x5000
    # 1.7x, 60x128x6000 1.5x, 18x85x7562 1.4x; after an f32 call 1.4-3.2x;
    # cold 1.0-1.24x; small calls right after it 1.03-1.87x).
    comptime if dtype == DType.bfloat16 or (dtype == DType.float16 and not FAST and _HAS_AMX_FP16_TARGET):
        var ks_few = amx_few_rows_ks(m, n, k)
        if ks_few > 0 and not tiles_off and amx_usable[dtype]() and (
            (m * n * k >= (1 << 23) and (m < 64 or k >= 6000))
            or pool_warm_peek()
        ):
            amx_bf16_ksplit_few(c, a, b, ks_few)
            return
    # bf16 on AVX-512 reads B in place instead of copying each worker's
    # slice to f32, on a wider band (`_bf16_ksplit_ok`).
    comptime if dtype == DType.bfloat16 and not _IS_16_REG and simd_width_of[DType.float32]() == 16:
        if _bf16_ksplit_ok(m, n, k) and (
            m <= 7
            or (
                (m <= 8 or m * n * k < (1 << 21) or not amx_usable[dtype]() or _bf16_fma_rows_ok())
                and (
                    (9 <= m <= 20 and k >= 4000 and (n <= 64 or (n <= 85 and k >= 7000)))
                    or (
                        amx_usable[dtype]()
                        and (m * n * k >= (1 << 23) or pool_is_warm())
                    )
                )
            )
        ):
            bf16_ksplit_gemm(c, a, b)
            return
    comptime if (dtype == DType.bfloat16 or dtype == DType.float16) and not FAST and not _IS_16_REG:
        if (
            ((m == 2 and n >= 32 and (n >= 48 or k * n > 262144)) or 9 <= m <= 20)
            and k >= 4000
            and (n <= 64 or (n <= 85 and k >= 7000))
            and ceildiv(k, 64) >= num_physical_cores()
            # f16 only on a warm pool, with or without AMX-FP16: cold (one
            # call per 20 ms) the split read 0.82-0.92x on 2x64x8000 in
            # review. From 2^19, where no other gate of the same call asks
            # (the cascade asks below it).
            and (
                (
                    dtype == DType.bfloat16
                    and (
                        m == 2 or m * n * k < (1 << 21) or not amx_usable[dtype]()
                        or _bf16_fma_rows_ok()
                    )
                )
                or (
                    dtype == DType.float16
                    and m * n * k >= (1 << 19) and pool_is_warm()
                )
            )
        ):
            # f16 reads B in place too (`bf16_ksplit_gemm` is written over
            # the storage dtype).
            comptime if dtype == DType.float16 and simd_width_of[DType.float32]() == 16:
                bf16_ksplit_gemm(c, a, b)
            else:
                widen_ksplit_gemm[dtype, 6, 4](c, a, b)
            return
    comptime if dtype == DType.bfloat16 or dtype == DType.float16:
        var tiles = not tiles_off and amx_shape_ok_for[dtype, FAST](m, n, k) and amx_usable[dtype]()
        # Under 2^19 bf16 takes the tiles on 9-31 rows too (and on 32 rows just
        # under 2^15) while the tile unit is awake, up to 4.5x faster in a loop.
        comptime if dtype == DType.bfloat16:
            if not tiles and not tiles_off:
                var short = bf16_short_ok(m, n, k)
                var sweep = bf16_short_sweep_ok(m, n, k)
                if sweep and m * n * k >= (1 << 20):
                    tiles = amx_usable[dtype]() and (bf16_sweep_cold_ok(m, n, k) or amx_awake(m, n, k))
                elif short and m * n * k >= (1 << 19) and num_physical_cores() > 1:
                    # AVX-512 threads these, so only a loop on all cores beats it.
                    if amx_usable[dtype]() and bf16_loop_gemm(
                        rebind[Matrix[DType.bfloat16]](c),
                        rebind[Matrix[DType.bfloat16]](a),
                        rebind[Matrix[DType.bfloat16]](b),
                    ):
                        amx_note_awake()
                        return
                elif short or sweep or amx_small_bf16_ok(m, n, k):
                    tiles = amx_usable[dtype]() and amx_awake(m, n, k)
        if tiles:
            comptime if dtype == DType.bfloat16:
                if bf16_loop_gemm(
                    rebind[Matrix[DType.bfloat16]](c),
                    rebind[Matrix[DType.bfloat16]](a),
                    rebind[Matrix[DType.bfloat16]](b),
                ):
                    amx_note_awake()
                    return
                var rows_w = bf16_rows_workers(m, n, k) if bf16_rows_ok(m, n, k) else 0
                if rows_w == 0 and bf16_small_ok(m, n, k):
                    rows_w = 1
                if rows_w > 0:
                    bf16_rows_gemm(
                        rebind[Matrix[DType.bfloat16]](c),
                        rebind[Matrix[DType.bfloat16]](a),
                        rebind[Matrix[DType.bfloat16]](b),
                        rows_w,
                    )
                    if m * n * k >= (1 << 19):
                        amx_note_awake()
                    return
            amx_bf16_gemm(c, a, b)
            comptime if dtype == DType.bfloat16:
                # Not on smaller calls: the clock read costs them up to 10%.
                if m * n * k >= (1 << 19):
                    amx_note_awake()
            return
    # On non-AMX AVX-512, bfloat16 small boxes with f32 B fitting half L2
    # (at most 1 MiB) reuse widened inputs through nopack_gemm, matching the
    # f16 route. From 2^22 MACs: 128x128x128 read 0.84x here.
    comptime if dtype == DType.bfloat16 and not _IS_16_REG:
        var l2_w = l2_cache_size()
        var b_w_cap = min(1 << 20, l2_w // 2) if l2_w > 0 else (1 << 20)
        if (
            not amx_bf16_usable()
            and m * n * k >= (1 << 22)
            and m >= 128
            and n >= 96
            and k * n * 4 <= b_w_cap
        ):
            nopack_gemm[dtype, 6, 4, WIDEN=True](c, a, b)
            return
    # f16 without AMX-FP16 on the bf16 tiles, exactly: each f16 splits into
    # two bf16 parts and the sweep runs three bf16 products over K
    # (`amx_f16_hilo_gemm`).
    comptime if dtype == DType.float16 and not FAST and not _HAS_AMX_FP16_TARGET:
        # Few rows over a B that would not stay in the L2 (matmul/hilofew.mojo).
        if not tiles_off and m >= 8 and m <= 48 and CompilationTarget.has_intel_amx() and amx_bf16_usable() and f16_few_try(
            rebind[Matrix[DType.float16]](c),
            rebind[Matrix[DType.float16]](a),
            rebind[Matrix[DType.float16]](b),
        ):
            return
        # K split over the cores (matmul/hiloslices.mojo).
        if not tiles_off and not slices_asked and m >= 49 and CompilationTarget.has_intel_amx() and amx_bf16_usable() and f16_slices_try(
            rebind[Matrix[DType.float16]](c),
            rebind[Matrix[DType.float16]](a),
            rebind[Matrix[DType.float16]](b),
        ):
            return
        # `f16_hilo_gemm` is a kernel written for the split and takes nearly
        # all of these shapes and many smaller ones. It declines operands
        # with an inf or a NaN, which the sweep below handles. The warm-pool
        # question only peeks: the routes below ask it themselves.
        if (
            not tiles_off
            and CompilationTarget.has_intel_amx()
            and amx_bf16_usable()
            # Two thirds of K: `amx_awake` weighs bf16 products, and f16 calls
            # milliseconds apart only earn the tile unit's wake-up back from
            # about 400,000 multiply-adds (109x71x32, 53x80x69 and 28x216x49
            # 0.76-0.85x at 3 ms). At 0.12 ms and 0.3 ms 12 shapes read 1.35x
            # and 1.25x, none slower.
            # `f16_hilo_loop_ok` asks with an eighth of K, which no call
            # milliseconds after the last one passes.
            and (
                f16_hilo_gemm_ok(m, n, k)
                or (f16_hilo_small_ok(m, n, k) and amx_awake(m, n, 2 * k // 3))
                or (f16_hilo_loop_ok(m, n, k) and amx_awake(m, n, k // 8))
            )
            and (m * n * k >= (1 << 27) or num_physical_cores() == 1 or pool_warm_peek())
            and f16_hilo_gemm(
                rebind[Matrix[DType.float16]](c),
                rebind[Matrix[DType.float16]](a),
                rebind[Matrix[DType.float16]](b),
            )
        ):
            return
        if not tiles_off and f16_hilo_ok(m, n, k) and amx_bf16_usable() and (m * n * k >= (1 << 27) or pool_is_warm()):
            amx_f16_hilo_gemm(rebind[Matrix[DType.float16]](c), rebind[Matrix[DType.float16]](a), rebind[Matrix[DType.float16]](b))
            return
    # f16 under ACCURATE without AMX-FP16 accumulates in f32 either way; the
    # f32 cascade, fed with widened copies of A and B, ran its shapes at
    # 70-85% of the FMA peak where the f16 cascade reached 55%
    # (matmul/widen.mojo).
    # Up to N = 320 over a deep K, a K split that widens A one row block at
    # a time skips the f32 copy of A (`_widen_ksplit_ok`).
    comptime if dtype == DType.float16 and not FAST and not _IS_16_REG:
        # 17-24 and 33-40 columns over K from 1024 on the widened zy tiles
        # (16 + 8 lanes per row, or two vectors and a half one; A widened
        # in K pieces on the stack since `_zy_block_w`), where the K split
        # and the 6x4 tile ran them at 0.6-0.8x of f32 (Emerald Rapids, 4
        # cores, in-process, against the current route): 54x19x7211 1.42x,
        # 64x20x3000 1.45x, 135x24x1244 1.61x, 128x24x1100 1.54x,
        # 32x20x5000 1.44x, 200x20x3000 1.30x, 500x24x2000 1.18x,
        # 600x20x2000 1.12x; 33-40 columns 32x36x3000 1.32x, 100x36x5000
        # 1.32x, 120x40x2000 1.39x; past 600 rows against the 6x4 tile
        # 2007x19x1106 1.15x, 3000x20x1200 1.18x, 5000x17x1100 1.29x,
        # 1200x21x1024 1.21x, 2000x24x3000 1.11x; past 6M elements of A
        # the widened A copy made small calls right after slower
        # (64x64x64 after 10000x20x1024 0.68x). For 33-40 from 150 rows
        # (200x40x2000 0.99x) the routes below held. Cold, 33-40 columns under 8M multiply-adds
        # lost (32x36x3000 0.92x, 64x40x1100 0.97x), and every shape under
        # 2.6M.
        if (
            k >= 1024 and m >= 32 and m * n * k >= (5 << 19)
            and (
                (16 < n <= 24 and m * k <= (6 << 20))
                or (
                    32 < n <= 40 and m < 150
                    and (m * n * k >= (1 << 23) or pool_is_warm())
                )
            )
        ):
            if n <= 24:
                nopack_zy_gemm[dtype, 12, WIDEN=True](c, a, b)
            else:
                nopack_zy_gemm[dtype, 9, NZ=2, WIDEN=True](c, a, b)
            return
        # Up to 128 columns over K from 1024 with an f32 B of up to 1 MB,
        # from 150 rows, the no-pack tiles on A widened per band and a
        # widened copy of B ran ahead of the K split and of the widened
        # copies (Emerald Rapids, 4 cores, in-process): 2000x20x2000 1.72x,
        # 1500x32x3000 1.62x, 3000x24x1024 1.52x, 150x40x1100 1.52x,
        # 900x60x4000 1.46x, 300x96x2500 1.28x, 2366x83x1627 1.26x,
        # 859x73x1849 1.30x; up to 16 columns the 12x1 tile (3000x16x6000
        # 1.7x, 1000x8x8000 2.0x, 500x12x2000 2.7x). Under 150 rows it
        # lost (32x64x4000 0.76x, 60x100x2400 0.82x, 128x32x8000 0.93x).
        # Past those (up to 176 columns or a 1.25 MB B) it held from 300
        # rows, or to K 1600 (process level, warm: 1279x107x2971 1.15x,
        # 262x183x1377 1.17x, 1204x167x1818 1.26x, 2979x164x1773 1.20x,
        # 833x168x1590 2.55x, 1462x175x1506 1.27x, 158x189x1313 1.13x);
        # under 300 rows over a deeper K it lost (153x87x3754 0.91x,
        # 246x163x2186 0.92x), and so did a larger B (2768x134x2845 0.97x);
        # 180-192 columns read level after an f32 call (935x184x1369 0.98x),
        # and a 1-7 column tail past 128 lost (591x130x2022 0.81x).
        if m >= 150 and k >= 1024 and (
            (n <= 128 and k * n * 4 <= (1 << 20))
            or (
                (n <= 128 or 136 <= n <= 176) and k * n * 4 <= (5 << 18)
                and (m >= 300 or k <= 1600)
                # A B past 1 MB, cold, lost (1348x175x1734 0.93x).
                and (k * n * 4 <= (1 << 20) or pool_is_warm())
            )
        ):
            if n <= 16:
                nopack_gemm[dtype, 12, 1, WIDEN=True, SKIP=1 << 19](c, a, b)
            else:
                nopack_gemm[dtype, 6, 4, WIDEN=True](c, a, b)
            return
        # 64-149 rows on the thin-N tiles of `_thin_n` (12x1 up to 16
        # columns, 10x2 at 25-31), where the 6x4 tile lost: against the K
        # split (Emerald Rapids, 4 cores, in-process) 135x31x1244 1.35x,
        # 100x31x1100 1.79x, 135x16x2500 1.54x, 100x16x12000 1.34x,
        # 80x26x3000 1.58x, 140x8x8000 1.30x; a B past 1 MB lost
        # (140x28x16000 0.82x). At process level, right after an
        # f32 call, under 64 rows and a 25-31 column B past 512 KB lost
        # (48x16x3000 0.95x, 56x31x3000 0.98x, 80x31x8000 0.95x), and
        # under 2.6M multiply-adds a cold call did (64x8x1100 0.90x,
        # 66x16x2100 0.96x), and 10x2 cold under 8M (64x28x1500 0.90x,
        # 80x28x1200 0.93x, 100x26x1100 0.93x, 80x31x2000 0.95x).
        if (
            64 <= m < 150 and k >= 1024 and m * n * k >= (5 << 19)
            and (
                (n <= 16 and k * n * 4 <= (1 << 20))
                or (
                    25 <= n <= 31 and k * n * 4 <= (1 << 19)
                    and (m * n * k >= (1 << 23) or pool_is_warm())
                )
            )
        ):
            if n <= 16:
                nopack_gemm[dtype, 12, 1, WIDEN=True, SKIP=1 << 19](c, a, b)
            else:
                nopack_gemm[dtype, 10, 2, WIDEN=True, SKIP=1 << 19](c, a, b)
            return
        if _widen_ksplit_ok(m, n, k):
            widen_ksplit_gemm[dtype, 6, 4](c, a, b)
            return
    comptime if dtype == DType.float16 and not FAST and not _IS_16_REG:
        # Under the widened-copies band's size floor, K 1000-2560 past 300
        # columns: the 2D pack-B-only grid on f16 storage (A widened per
        # row group or once) beat the f16 cascade, whose packed kernels
        # keep C in an f32 staging copy over several K panels (Emerald
        # Rapids, 4 cores, in-process): 400x400x1200 1.28x, 300x400x1500
        # 1.26x, 256x512x1024 1.24x, 160x3000x1500 1.31x, 500x4000x1000
        # 1.19x; K 2049-2560: 202x750x2167 1.22x, 250x1000x2500 1.23x,
        # 300x800x2200 1.23x, 180x2500x2100 1.40x. From K 3000 it read
        # level (300x400x3000, 200x2000x3000, 150x600x4000),
        # and so did 300 columns and fewer at process level (180x300x1100,
        # 250x260x1300); under 150 rows or K 1000 level or lost
        # (128x400x1200 0.98x, 800x400x400 0.93x). From 600 columns it
        # held to K 3300 (373x4801x2657 1.16x, 275x2268x2748 1.24x,
        # 574x963x2802 1.26x, 300x800x3000 1.25x, 800x900x2700 1.23x,
        # 1000x2000x3000 1.20x, 250x1500x3300 1.10x; 400x5000x3500 level).
        if (
            n > 300
            and m >= 150
            and (1000 <= k <= 2560 or (2560 < k <= 3300 and n >= 600))
            and m * k <= (8 << 20)
            and not _widen_f16_ok(m, n, k)
        ):
            pack_b_only_2d[dtype, 6, 4 * NELTS, 2, FAST=FAST](c, a, b)
            return
    comptime if dtype == DType.float16 and not FAST:
        comptime if not _IS_16_REG:
            # Deep K with N wider than M (down-projection shapes, 384+
            # rows): the f16 packed kernel with one shared f32 copy of A,
            # B widened as it packs, in K panels of 2048. The widen route
            # below copies all of B to f32 first, which streams twice the
            # bytes of B through the L3 (Emerald Rapids, 4 cores:
            # 512x2048x11008 1.10x, 384x1536x6144 1.16x, 1024x2048x8192
            # 1.09x). Under 512 rows it lost at K = 4096 (256x1024x4096
            # 0.92x, 384x400x4096 0.77x, 384x1024x4096 0.90x), so those take
            # it only from K = 6000 (384x1024x6144 1.25x).
            if m >= 384 and n > m and k >= 4 * n and k >= 4096 and (m >= 512 or k >= 6000):
                packed_gemm[dtype, 6, 4 * NELTS, 2048, 2, 4 * NELTS, True, True, FAST=FAST](c, a, b)
                return
        if _widen_f16_ok(m, n, k):
            comptime if not _IS_16_REG:
                # Up to K = 2048 (one K panel) the 2D pack-B-only grid on
                # f16 storage, which reads A from its own f32 copy, skips
                # the f32 copies of B and C: 2048x2048x128 1.24x,
                # 3000x2000x100 1.32x, 1171x634x671 1.10x, 845x459x1159
                # 1.09x over the copies (Emerald Rapids, 4 cores). Up to 256
                # columns it lost (5000x128x512 0.88x, 4000x256x1000 0.95x),
                # and its f32 A copy stays within the kept workspace. K up
                # to 4096 still won there (334x384x3000 1.33x, 1000x1000x4096
                # 1.17x, 2048x1024x4096 1.12x, 475x345x2643 1.14x); from
                # about 5000 it read level or lost (334x384x6690 0.81-0.94x,
                # 600x400x8000 0.77x). Past K = 2048 a bigger A copy slowed
                # the small call that follows (128x128x512 after 1000x1000x4096
                # 0.61-0.67x, after 500x500x4096 0.79x), so there A stops at
                # 1.5M elements (6 MB as f32).
                # Under 512 KB of f32 B the no-pack tiles on widened A and
                # B ran ahead of both: 16384x256x64 1.56x, 8192x512x128
                # 1.10x, 4096x1024x128 1.10x, 6000x512x96 1.13x (2048x2048x128,
                # at 1 MB, lost 0.84x).
                # Up to 384 columns that holds to 1 MB of B, where the grid's
                # f32 copy of A weighs most per FMA (3000x300x800 1.07x,
                # 5000x320x500 1.13x, 3000x300x400 1.05x in-process).
                if (
                    n >= 96
                    and k * n * 4 <= ((1 << 20) if n <= 384 else (1 << 19))
                    and m * k <= (8 << 20)
                ):
                    nopack_gemm[dtype, 6, 4, WIDEN=True](c, a, b)
                    return
                if n > 256 and (
                    (k <= 2048 and m * k <= (8 << 20))
                    or (k <= 4096 and m * k <= (3 << 19))
                ):
                    pack_b_only_2d[dtype, 6, 4 * NELTS, 2, FAST=FAST](c, a, b)
                    return
                # Past K = 4096 up to 768 columns, the K groups over packed
                # B pieces that f32 runs here (`ksplit_packed_gemm`), on f16
                # storage: B widens as it packs and each worker widens the A
                # columns of its piece, so the f32 copies go (Emerald Rapids,
                # 4 cores): warm 600x600x10000 1.29x, 334x700x6000 1.15x,
                # the rest level (334x384x6690 1.00x); mixed 1.0-1.23x, cold
                # 1.05-1.17x. 1000 columns lost in-process (200x1000x8000
                # 0.90x).
                if k > 4096 and 129 <= n <= 768 and m <= 2048:
                    ksplit_packed_gemm[dtype, 6, 4, 1, KG=4, FUSE=True](c, a, b, 512)
                    return
            var held = widen_acquire()
            if held:
                var cache = held.value()
                widen_inputs(cache, a, b)
                matmul_dispatch[DType.float32, Precision.ACCURATE](
                    cache[].c, cache[].a, cache[].b
                )
                widen_output(cache, c)
                widen_release(cache)
                return
    # Smaller f16 shapes stay in f16 storage, and the no-pack tiles widen A
    # (and B, for many rows) to f32 per worker first (`WIDEN`): an f16 A
    # broadcast costs two ALU ops on the FMA ports per row and K step.
    # Few rows (8-64) split C's columns: 13x534x2181 2.3x, 29x219x1013 2.1x,
    # 18x516x933 2.0x, 14x145x1434 1.9x, 39x561x2179 1.9x, 63x587x1637
    # 1.6x, 9x842x664 1.6x, 62x364x374 1.5x. A narrower N or a B past 3 MB
    # lost (28x68x1093 0.82x, 26x971x2048 0.86x, 38x964x1820 0.83x), and
    # from 41 rows so did a B past 2 MB (64x1500x1000 0.89x). At 64 rows an
    # N up to 128 stays on the thin-N route (64x128x600 0.90x).
    # From 128 rows with a B whose f32 copy fits 1 MB, each worker widens
    # all of B and splits M: 150x217x865 2.1x, 256^3 1.6x, 597x450x140
    # 1.6x, 427x148x965 1.5x, 224x176x631 1.4x, 300^3 1.4x, 128^3 1.25x,
    # 303x1005x167 1.25x. Larger copies lost (269x251x1519 0.87x, 564x492x994
    # 0.68x), and so did N under 96 (130x93x1420 0.90x).
    comptime if dtype == DType.float16 and not FAST and not _IS_16_REG:
        if m * n * k >= (1 << 19):
            # 17-24 and 33-40 columns on the f32 thin tiles (16 + 8 lanes per
            # row, or two full vectors and a half one) with A and B widened
            # per worker: 500x17x500 1.56x, 1000x24x300 1.41x, 64x40x800
            # 1.43x, 256x18x256 1.31x, 229x24x167 1.25x,
            # 4000x40x300 1.23x, 1000x33x1000 1.22x. Under 64 rows the band
            # per worker is too thin (32x24x700 0.87x, 40x40x500 0.81x,
            # 16x24x1000 0.71x), and so it is for 17-24 columns under 96
            # rows (64x24x342 0.87x, 80x24x342 0.92x) or, for 21-24, under
            # 2^20 multiply-adds (96x24x342 0.93x) unless there are 48 rows
            # per core (Emerald Rapids, 4 cores: 500x22x80 1.33x, 200x21x150
            # 1.12x, 1000x24x40 1.12x, 229x24x167 1.06x), and from K = 1024
            # the K split routes win (128x24x1100 0.86x, 3000x24x5000 0.85x).
            # The row and size floors are per core (measured on 4): on one
            # core the widened tile ran 1.4-1.6x from 24 rows (229x24x167
            # 1.46x, 64x24x342 1.48x, 96x22x300 1.54x, 40x40x500 1.63x).
            var cores = num_physical_cores()
            if (
                simd_width_of[DType.float32]() == 16
                and k < 1024
                and (
                    (16 < n <= 20 and m >= 24 * cores)
                    or (
                        20 < n <= 24 and m >= 24 * cores
                        and (
                            m * n * k >= (1 << 18) * cores
                            # 48 rows per core under the size floor only on
                            # a warm pool: cold (one call per 20 ms) it read
                            # 0.94-0.95x (229x24x167, 200x21x150). From
                            # 2^19, so the tiny band below never asks too.
                            or (m >= 48 * cores and m * n * k >= (1 << 19) and pool_is_warm())
                        )
                    )
                    or (32 < n <= 40 and m >= 16 * cores)
                    # Since the tile widens A in K pieces on the stack, it
                    # wins from 32 rows on a warm pool (Emerald Rapids, 4
                    # cores: 96x22x300 1.65x, 96x24x342 1.66x, 80x24x342
                    # 1.66x, 64x17x500 1.57x, 32x40x800 1.72x, 40x40x500
                    # 1.45x; after an f32 300^3 call 1.3-1.6x; cold level).
                    # Under 2^19 the tiny band below keeps these.
                    or (
                        (16 < n <= 24 or 32 < n <= 40)
                        and m >= 32 and m * n * k >= (1 << 19)
                        and pool_is_warm()
                    )
                )
            ):
                if n <= 24:
                    nopack_zy_gemm[dtype, 12, WIDEN=True](c, a, b)
                else:
                    nopack_zy_gemm[dtype, 9, NZ=2, WIDEN=True](c, a, b)
                return
            # From 25 to 40 rows, wherever the column split below would run
            # over 256+ columns, the prefetching column split (B read in
            # place in f16, prefetched a few K steps ahead) ran ahead of it:
            # warm 33x722x1907 1.18x, 25x600x2500 1.24x, 33x1000x1000 1.21x,
            # 40x700x1500 1.10x, 40x1500x600 1.13x; cold 1.44-1.71x (Emerald
            # Rapids, 4 cores). From 48 rows it read level or lost
            # (48x722x1907 0.97x, 56x700x1500 0.97x, 64x600x2500 cold
            # 0.95x), and under 25 rows mixed (20 rows 0.99-1.13x, 13 rows
            # 0.96-1.11x in-process).
            if (
                25 <= m <= 40
                and n >= 256
                and (n * 2) % 2048 != 0
                and k >= 32
                and m * n * k >= (1 << 22)
                and 4 * k * n * 2
                <= ((3 << 20) if m <= 40 else (2 << 20)) * num_physical_cores()
            ):
                prefetch_ncols_gemm[dtype](c, a, b)
                return
            if (
                8 <= m <= 64
                and n >= (128 if m < 64 else 192)
                # The B caps were measured on 4 cores: they bound each
                # core's share of the columns (3/4 or 1/2 MB), which every
                # row block re-reads. On one core the whole B is that share
                # and streamed from L3 per row block (33x722x1907 ran at
                # 40 GFLOPS); the prefetching column split below won there
                # 2.2-2.9x, 40x700x1500 1.7-2.2x, 24x1000x1000 1.5-1.7x.
                and 4 * k * n * 2
                <= ((3 << 20) if m <= 40 else (2 << 20)) * num_physical_cores()
            ):
                nopack_ncols_gemm[dtype, 8, 3, WIDEN=True](c, a, b)
                return
            var l2_w = l2_cache_size()
            var b_w_cap = min(1 << 20, l2_w // 2) if l2_w > 0 else (1 << 20)
            if m >= 128 and n >= 96 and k * n * 4 <= b_w_cap:
                nopack_gemm[dtype, 6, 4, WIDEN=True](c, a, b)
                return
            # Thin N (32-95 columns) over 200+ rows: the same M split with
            # all of B widened per worker (2000x80x500 1.8x, 3000x40x100
            # 1.8x, 500x48x1000 1.65x, 1000x64x300 1.45x, 200x95x2600 1.34x,
            # 377x87x72 1.3x, 3014x71x423 1.27x, 2955x73x2919 1.16x). Past
            # K = 1200 under 70 columns it read level or lost (627x40x2276
            # 0.95x, 1455x50x2866 0.96x), and so did 24 columns (229x24x167
            # 0.92x).
            if (
                m >= 200 and 32 <= n < 96 and (k <= 1200 or n >= 70)
                and k * n * 4 <= (1 << 20)
            ):
                nopack_gemm[dtype, 6, 4, WIDEN=True](c, a, b)
                return
            # Fewer rows over a narrower N or a smaller B: A widened, B read
            # in f16 (each B element feeds too few rows to pay for its own
            # copy). 10-32 rows at N 64-127 over any K to a 2 MB B:
            # 18x85x7562 1.35x, 30x100x2000 1.33x, 10x90x10000 1.2x,
            # 20x64x3000 1.13x; 33-127 rows to K = 1200 and a 1 MB B:
            # 110x200x300 2.0x, 72x300x700 1.75x, 56x126x176 1.5x,
            # 100x100x1000 1.45x, 69x368x1133 1.4x, 127x400x1000 1.16x. Deeper
            # K lost (75x150x2000 0.90x, 64x96x2000 0.86x, 70x700x1500
            # 0.87x), and so did 8 rows (8x100x1500 0.93x).
            # 60-96 rows over 320-384 columns at K 1100-2048: the column
            # split with each worker's band of B widened once per K panel
            # (B past these bounds re-converts per row block on the tiles
            # below). Emerald Rapids, 4 cores, warm: 65x373x1506 1.48x,
            # 66x372x1790 1.42x, 65x355x1290 1.33x, 85x336x1892 1.25x,
            # 86x340x1442 1.25x, 91x321x1446 1.23x, 95x348x1711 1.18x,
            # 74x342x1891 1.16x, 69x368x1133 1.12x; after an f32 300^3 call
            # 1.07-1.40x. Cold it lost (69x368x1133 0.78x: every worker widens
            # all of A from DRAM), and so did 400+ columns (83x477x1816 0.88x)
            # and fewer rows (50-58 rows level). The band is no longer
            # widened ahead of the tiles: the first row block of each column
            # panel stores the f32 rows it converts and the other blocks
            # read them (`_kb_block_s`), 1.03-1.17x over the widened band
            # (60x384x1100 1.12x, 66x372x1790 1.17x, 65x373x1506 1.13x,
            # 95x348x1711 1.10x, 69x368x1133 1.09-1.13x, 91x321x1446 1.05x,
            # 74x342x1891 1.04x, 85x336x1892 1.03x).
            if (
                60 <= m <= 96 and 320 <= n <= 384 and 1100 <= k <= 2048
                and pool_is_warm()
            ):
                prefetch_ncols_gemm[dtype, 9, 2048](c, a, b)
                return
            if (
                10 <= m <= 32 and 64 <= n < 128 and k * n * 2 <= (2 << 20)
            ) or (
                33 <= m < 128 and n >= 64 and k <= 1200
                and k * n * 2 <= (1 << 20)
            ):
                nopack_gemm[dtype, 6, 4, WIDEN=True, WIDEN_B=False](c, a, b)
                return
            # Up to 48 rows with a B past those bounds, the prefetching
            # column split reads B in place in f16 (A and C's partial sums
            # in f32 scratch): 4x8000x1000 1.9x, 10x2847x2721 1.65x,
            # 9x5454x400 1.6x, 16x2000x3000 1.25x, 20x1500x5000 1.17x,
            # 30x4000x1000 1.09x. 60 rows read level (60x2500x800 0.98x), and
            # K under 32 lost (18x3012x26 0.50x). From 25 rows a B past 4 MB
            # lost in review (30x4000x1000 0.91x, 39x8552x3246 0.85x).
            if (
                2 <= m <= 48
                and (m <= 24 or k * n * 2 <= (4 << 20))
                and m < n
                and n >= 256
                and (n * 2) % 2048 != 0
                and k >= 32
                and m * n * k >= (1 << 22)
                and k * n * 2 <= (1 << 26)
            ):
                prefetch_ncols_gemm[dtype](c, a, b)
                return
    # f32 under Precision.FAST: the same bf16 tile kernel, with A rounded to
    # bf16 in a pre-pass and B as it packs, accumulating in f32 (torch's
    # set_float32_matmul_precision("medium")).
    comptime if precision == Precision.FAST and dtype == DType.float32:
        if amx_f32_shape_ok(m, n, k) and amx_bf16_usable():
            amx_bf16_gemm(c, a, b)
            return

    # f32 with 193-520 columns over a K from 2000: the K split over packed B
    # pieces (`ksplit_packed_gemm`, one K group per core) ran ahead of the
    # packed and grid routes, which reread B unpacked from L3 per row
    # block: 1444x278x5337 1.71x, 334x384x6690 1.47x, 475x345x2643 1.45x,
    # 845x352x5560 1.36x, 463x355x6890 1.35x, 69x368x1133 1.27x,
    # 2224x446x3509 1.25x, 41x232x4543 1.23x; at 64-200 rows to 420 columns
    # from K = 1100 too (175x205x1919 1.54x, 174x197x1599 1.41x,
    # 151x264x1525 1.33x, 69x368x1133 1.09x). Shallower K lost (523x307x1429
    # 0.94x, 236x347x1725 0.93x, 96x283x930 0.92x, 40x300x1500 0.86x), so
    # did a wider N (542x834x3649 0.90x,
    # 259x1000x7039 0.75x) and under 40 rows (24x400x3000 0.84x, 17x505x2965
    # 0.87x, 32x400x3000 0.95x).
    # f32 at 65-128 rows over a mid K: the prefetching column split in one
    # K panel (C stored once) while a core's quarter of B plus all of A stay
    # in its L2. Granite Rapids, 4 cores: 70x368x600 1.55x, 69x368x1133
    # 1.35x, 80x700x1200 1.35x, 110x400x1000 1.32x, 90x900x800 1.13x; one
    # core 1.03-1.29x. It lost under K 560 (0.89-0.98x), past the L2
    # (95x1013x1660 0.83x), at 160+ rows and at N = 256 or 512.
    comptime if dtype == DType.float32 and not _IS_16_REG:
        if (
            (
                (65 <= m <= 96 and 300 <= n <= 1024 and 560 <= k <= 1700)
                or (97 <= m <= 128 and 300 <= n <= 448 and 600 <= k <= 1400)
            )
            and n % 512 != 0
            and k * (n + 4 * m) <= (l2_cache_size() if l2_cache_size() > 0 else (2 << 20))
        ):
            prefetch_ncols_gemm[dtype, 9, 2048](c, a, b)
            return
        if (
            m >= 40 and 193 <= n <= 520
            and (k >= 2000 or (k >= 1100 and 64 <= m <= 200 and n <= 420))
            # Under 64 rows past 420 columns only from K = 4000, and 2000+
            # rows on 256-512 whole-vector columns stay (review, GNR:
            # 40x520x2000 0.90x, 3000x480x2000 0.89x, 2048x256x2048 0.91x).
            and (m >= 64 or n <= 420 or k >= 4000)
            and not (m >= 2000 and n >= 256 and n % 16 == 0)
            # From 400 rows K starts past 2048, where `_square_ish` stops
            # taking the 2D grid (999x300x2000 0.88x, 500x400x2000 0.91x;
            # 700x350x2200 1.27x, 900x300x2400 1.54x).
            and (m < 400 or k > 2048)
            and num_physical_cores() * m * n * 4 <= (256 << 20)
        ):
            # From 300 rows up to K 4000 the 2D grid over packed B (one
            # pack per column panel, no partial sums) ran ahead of the K
            # split on Emerald Rapids, 4 cores, 24 random shapes: 1.03-1.22x
            # (1797x217x2771 1.22x, 1278x283x2374 1.20x, 1362x506x2215 1.17x,
            # 475x345x2643 1.06x), after an f32 300^3 call 0.98-1.21x, cold
            # 0.99-1.26x; 400-800 rows near K 4000 level (662x359x3826
            # 0.97x). At K 6000 and under 300 rows it lost in-process
            # (300x345x6000 0.88x, 200x200x2000 0.78x).
            if m >= 300 and k <= 4000:
                pack_b_only_2d[dtype, 6, 4 * NELTS, 2](c, a, b)
                return
            # K groups on 4-step boundaries and the partial sums added in
            # the same fork: 200x300x1200 1.08x, 475x345x2643 1.05x.
            ksplit_packed_gemm[dtype, 6, 4, 1, KG=4, FUSE=True](c, a, b, 512)
            return

    # Two to four columns: the same row dots over a transposed copy of B.
    # Below 2^17 multiply-adds, K under 32, or too few rows the serial
    # kernel is faster (8x4x4096 0.61x, 100x4x40 0.68x, f64 16x4x4096 0.57x;
    # 16x2x8192 still wins 1.2-2.1x); above, f32 measured 1.3-4.2x. bf16 and
    # f16 reach this only when AMX did not take the shape (on AMX parts the
    # tile kernel won 512x4x512 and 4096x4x4096 by 1.4x).
    if (
        2 <= n <= ROWDOT_MAX_N
        and k >= 32
        and (
            (m >= (16 if n == 2 else 32) and m * n * k >= (1 << 17))
            or (
                dtype == DType.bfloat16 and not FAST and not _IS_16_REG
                and m >= (8 if n == 2 else 16) and m * n * k >= 4096
            )
        )
    ):
        rowdot_gemm(c, a, b)
        return

    # f64 column bands with K chunks and the B pack fused into the first
    # tile of each piece (`colband_gemm`), ahead of the grid, K split and
    # packed routes below. EMR, 4 cores, 2 MB L2, in process against those
    # routes:
    # 40-200 rows, 256-1536 columns, K 128-4000: 69x368x1133 1.19-1.23x
    # (the grid packed each K-deep column in a pass of its own, 13-23% of
    # the call), 128x450x800 1.5-1.7x; random shapes in the band 1.0-1.4x.
    # 201-700 rows, 300-600 columns, K 128-320 while A fits 9/16 of the L2:
    # 597x450x140 1.06-1.08x (the grid's row blocking re-read its packed
    # columns from L2), 482x428x178 1.11-1.15x. A past that bound read
    # level or lost (700x300x320 0.95x), and so did K = 100 (500x400x100
    # 0.94-0.97x). Outside the bands it lost at 225+ rows over K from 500
    # (375x183x2109 0.82x), at 8 rows (8x368x1133 0.85x) and under 3 << 20
    # (60x260x140 0.75x, 50x280x160 0.92x, 64x256x128 0.93x).
    # 16-39 rows win once B passes 6.5 MB, out of the four L2s
    # (33x722x1907 1.20-1.22x, 24x900x1000 1.37x, 16x1536x600 1.37-1.41x,
    # 36x1536x2000 1.22-1.26x, 39x300x3000 1.22-1.28x, 16x256x4000
    # 1.21-1.26x; after an f32 call 1.17-1.34x, cold 1.0-1.22x). Below that
    # the routes further down are faster (16x768x1024 0.73-0.78x,
    # 16x368x1133 0.80x, 24x300x800 0.86-0.90x), and so they are at 16-19
    # rows on N under 1024 and K under 2048 (16x700x1300 0.83-0.88x).
    # Measured on 4 cores and a 2 MB L2 only, so the gate asks for both.
    comptime if dtype == DType.float64 and not _IS_16_REG:
        if (
            (40 <= m <= 200 and 256 <= n <= 1536 and 128 <= k <= 4000 and m * n * k >= (3 << 20))
            or (
                16 <= m < 40 and 256 <= n <= 1536 and k <= 4000
                and k * n * 8 >= (13 << 19) and (m >= 20 or k >= 2048 or n >= 1024)
            )
            or (
                200 < m <= 700 and 300 <= n <= 600 and 128 <= k <= 320
                and m * k * 8 <= _l2_nine_sixteenths()
            )
        ) and num_physical_cores() >= 4 and l2_cache_size() >= (2 << 20):
            colband_gemm[dtype, 6, 4, 2](c, a, b, 512)
            return

    # f64 on a narrow N (48-192 columns) over a deep K from 17 rows: the
    # K groups over packed B pieces with stealing (`ksplit_packed_gemm`)
    # ran ahead of every route here (the no-pack and packed K splits, the
    # no-pack K panels, the thin-N tile): 432x79x6000 1.67x, 89x88x18833
    # 1.58x, 520x169x8244 1.61x, 86x120x18093 1.47x, 69x93x14437 1.34x,
    # 1369x151x12686 1.33x, 3106x65x8172 1.21x. 17-24 rows lost (review,
    # GNR: 17x150x5000 0.86x, 24x100x7000 0.88x). Under
    # K = 4000 the grid routes held (2108x136x3429 0.86x, 39x123x4066 0.92x),
    # and from 768 rows so they did under K = 5000 (2108x136x4100 0.90x,
    # 1200x150x4500 0.82x), and under 33 rows (25x100x4000 0.93x). N = 64,
    # two whole 4-vector tiles on the old routes, lost (17x64x6000 0.65x,
    # 40x64x6000 0.86x).
    comptime if dtype == DType.float64 and not _IS_16_REG:
        # 129-192 columns at 65-255 rows from K 1200 (and 180+ rows at up to
        # 160 columns from K 600 when the columns are not whole 32-column
        # tiles): the K split over packed B with K groups on
        # 4-step boundaries and the partial sums added in the same fork.
        # The grid and packed routes ran 130-300 GFLOPS here; Granite Rapids,
        # 4 cores, 55 random shapes: 1.0-2.0x (240x136x800 2.0x, 180x150x600
        # 1.8x, 110x166x1366 1.47x, 150x185x3900 1.37x, 230x192x2000 1.18x),
        # one core 1.01-1.24x. Under K 1200 at fewer rows or over 160
        # columns it lost in process (80x176x800 0.87x, 100x140x700 0.84x). On
        # whole 32-column tiles under K 800 the grid route held its own
        # (180x160x600 0.93-0.95x, 220x160x600 0.92-0.94x).
        # The same split at 64-199 rows, 193-299 columns, K 700-2048 (under K
        # 1000 only under 160 rows): 100x250x1000 1.4x, 150x220x700 1.43x,
        # 64x250x1000 1.33x, 100x193x700 1.26x, 64x300x2000 1.21x,
        # 128x256x2048 1.13x, 150x288x1000 1.08x. It lost at 256-300 rows and
        # 160-255 rows under K 1000 (300x250x800 0.94x, 255x300x700 0.95x,
        # 160x260x700 0.98x),
        # under 64 rows (33x256x2000 0.96x, 40x193x700 0.96x) and from 300
        # columns (64x384x1500 0.95x, 100x300x1500 0.90x). From 200 rows the
        # grid route held its own (255x288x1000 0.81x, 230x288x1800 0.87x,
        # 200x256x1500 0.92x, 200x200x2000 0.89x, 200x250x1500 0.92x).
        if (
            (
                65 <= m < 256 and 129 <= n <= 192
                and (
                    k >= 1200
                    or (m >= 180 and n <= 160 and k >= 600 and (n % 32 != 0 or k >= 800))
                )
            )
            or (
                64 <= m < 200 and 193 <= n < 300 and 700 <= k <= 2048
                and (k >= 1000 or m < 160)
            )
        ) and ceildiv(k, 64) >= num_physical_cores():
            ksplit_packed_gemm[dtype, 6, 4, 1, KG=4, FUSE=True](c, a, b, 384)
            return
        if (
            m >= 32 and 48 <= n <= 192 and n != 64
            and (k >= 5000 or (k >= 4000 and 33 <= m < 768))
            # 16 partial C's on 4 cores: up to 256 MB of them.
            and 4 * num_physical_cores() * m * n * 8 <= (256 << 20)
            and ceildiv(k, 64) >= num_physical_cores()
        ):
            # From about 200K C elements (16 partial C's of 24 MB and up)
            # at up to 128 columns, one K group per core with 512-row
            # pieces ran ahead (in process, Granite Rapids, 4 cores:
            # 3106x65x8172 1.11-1.16x, 3000x70x8000 1.18x, 4000x80x6000
            # 1.11x, 6000x48x6000 1.12x, 5000x50x5000 1.09x, 3000x96x7000
            # 1.04x, 2048x128x5000 1.03x). Smaller C's and wider N were
            # mixed (1500x70x9000 0.94x, 1200x90x7000 1.15x, 1600x160x6000
            # 0.90x).
            if m * n >= 196608 and n <= 128:
                ksplit_packed_gemm[dtype, 6, 4, 1](c, a, b, 512)
                return
            ksplit_packed_gemm[dtype, 6, 4, 4](c, a, b, 384)
            return

    comptime if dtype == DType.float64 and not _IS_16_REG:
        # f64 6-16 rows, N 256-800, deep K: the few-row routes (column
        # split, no-pack K split) ran at 40-100 GFLOPS here (6x519x5912 was
        # 0.79x of torch), where 24+ rows reach 150. The packed K split
        # packs each core's quarter of B per panel and keeps the full
        # 6-row tile busy: 6x300x4000 1.6x, 10x300x9000 1.75x, 16x300x4000
        # 1.8x, 10x519x9000 1.5x, 6x519x6000 1.35x, 16x800x4000 1.44x
        # (in-process A/B). 24 and 32 rows read level, N=1024 and up lost
        # (8x1024x3000 0.90x), and so did K = 2500 at N = 300 (0.74-0.82x).
        if (
            6 <= m <= 16 and 256 <= n <= 800
            and (k >= 4000 or (k >= 2500 and n >= 400))
        ):
            packed_ksplit_gemm[dtype, 6, 4 * NELTS, 512, 2, 8 * NELTS](c, a, b)
            return

    comptime if dtype == DType.float64 and not _IS_16_REG:
        # f64 mid shapes (192-1536 rows, 193-1000 columns) over K past 2048
        # fell to the packed kernel's column split (`_square_ish` and
        # `_tall_k` past their grid bounds), whose 4*NELTS j-tiles leave the
        # last round lopsided when they do not share out over the cores.
        # Up to K = 4200 the 2D grid holds a K-deep column panel in L2 and
        # splits rows too: 200x392x2643 1.65x, 465x403x2959 1.26x,
        # 1297x275x3181 1.32x, 1479x778x2356 1.23x, 1241x515x4321 1.22x,
        # 477x283x4164 1.20x, 240x700x3500 1.30x (in-process, GNR). On
        # whole rounds of tiles it held level or lost (1536x512x4096 0.92x,
        # 384x384x4500 0.90x, 1291x380x4321 0.99x), and past K = 4200 its
        # panel outgrows the L2 (700x450x4600 0.91x, 599x429x4527 1.00x).
        # Deeper K on N <= 432: K groups over packed B pieces with stealing
        # (`ksplit_packed_gemm`) ran ahead: 399x259x4904 1.38x, 654x278x6221
        # 1.23x, 520x390x7265 1.22x, 454x291x7597 1.21x, 208x300x8413 1.18x,
        # 550x318x13054 1.18x, 700x400x14000 1.26x. Past 720 rows, or N
        # from 440 (192x440x6000 0.82x, 700x450x4600 0.88x, 655x494x6601
        # 0.93x), and on whole rounds of tiles it lost too (600x256x5000
        # 0.95x, 260x366x5823 0.97x, 572x373x8965 0.98x: 12 tiles).
        if (
            192 <= m <= 1536 and 193 <= n <= 1000 and k > 2048
            and ceildiv(n, 4 * NELTS) % num_physical_cores() != 0
        ):
            if k <= 4200:
                pack_b_only_2d[dtype, 6, 4 * NELTS, 2](c, a, b)
                return
            if m <= 720 and n <= 432:
                ksplit_packed_gemm[dtype, 6, 4, 4](c, a, b, 384)
                return

    comptime if (
        dtype == DType.float32 or dtype == DType.float64
    ) and not _IS_16_REG:
        if _ksplit_fits[dtype](m, n, k):
            ksplit_gemm[dtype, 6, 4](c, a, b)
            return
        # Many rows on a narrow N (48-192 columns) with a B past the L2:
        # the M-parallel thin routes stream all of B from L3 once per row
        # block, and slow down as B grows (f32 432x79xK: 212 GFLOPS at
        # K=4000, 109 at 10000). Split by K each core keeps its slice of B
        # in L2. f32 (no-pack split, B 2-6 MB): 432x79x7000 2.9x,
        # 700x144x7000 2.6x, 1400x192x7000 2.1x, 300x144x4000 1.3x, while
        # 432x192x4000 read 0.98x. f64 (packed split, K >= 5000, from 128
        # rows): 432x79x6000 2.1x, 700x144x6000 2.0x, 1400x100x7000 1.8x,
        # 128x192x7000 1.6x; at K=4000 it lost (700x144x4000 0.83x), and so
        # did N=50 (300x50x7000 0.81x).
        var thin_b = k * n * size_of[Scalar[dtype]]()
        comptime if dtype == DType.float32:
            var l2 = l2_cache_size()
            l2 = l2 if l2 > 0 else 2 * 1024 * 1024
            # With K from 6000 it pays from three quarters of the L2: the
            # thin-N tile streams a B that just fits the L2 past A's long
            # rows (3188x69x7333,
            # B 2.0 MB, 1.31x, torch 1.5x ahead before; 1437x53x9715 1.52x,
            # 728x64x8052 1.3x, 1103x67x6602 1.13x). Shallower K at that B
            # lost (3104x119x2768 0.82x, 3603x174x2101 0.72x). Past the
            # summed L2s each core walks its slice in K pieces that fit its
            # L2 (`_ksplit_slice`): 432x79x20000 1.94x, 700x144x12000 2.0x,
            # 300x192x30000 2.25x, 3106x65x30000 1.87x, 1400x192x10000
            # 1.38x, 1000x150x40000 (24 MB) 1.9x; on one core 3106x65x8172
            # 2.3x, 432x79x7239 1.8x.
            if (
                m > 256 and 48 <= n <= 192
                and (l2 < thin_b or (k >= 6000 and 4 * thin_b > 3 * l2))
                and thin_b <= (64 << 20)
                and ceildiv(k, 64) >= num_physical_cores()
            ):
                # From 96 columns, or once a core's slice passes half the L2,
                # K groups over packed B pieces with stealing
                # (`ksplit_packed_gemm`, Fable consult) ran ahead of the
                # split: 600x100x6000 1.25x, 432x79x20000 1.18x,
                # 1000x150x8000 1.11x, 1000x150x40000 1.10-1.13x, 260x180x6000
                # 1.07x. Under 96 columns with a slice in half the L2 it lost
                # (331x74x11157 0.84x, 300x50x9000 0.90-0.96x), and so did
                # N = 65 (0.8-0.9x: the split runs 1-3 columns past a whole
                # vector as dot products). On whole vectors (N = 64, 96, 112,
                # 128) the split's unpadded tile kept up on evenly fast cores
                # (review, GNR: 600x128x6000 0.94x, 2000x112x8000 0.95x), so
                # those stay.
                var tail = n % 16
                var slice_b = thin_b // num_physical_cores()
                if (
                    tail >= 4 and (n >= 96 or 2 * slice_b > l2)
                    # 16 partial C's on 4 cores: up to 256 MB of them.
                    and 4 * num_physical_cores() * m * n * 4 <= (256 << 20)
                ):
                    ksplit_packed_gemm[dtype, 6, 4, 4](c, a, b, 384)
                    return
                ksplit_gemm[dtype, 6, 4](c, a, b)
                return
        else:
            if m >= 128 and 64 <= n <= 192 and k >= 5000:
                # Up to N = 128 and a 6 MB B the no-pack split ran ahead of
                # the packed one (3188x69x7333 1.29x, 1000x64x8000 1.47x,
                # 3000x100x6000 1.2x); wider N or a bigger B lost on it
                # (442x185x5733 0.66x, 2246x71x14508 0.79x).
                #
                # From 96 columns, and past that B from 320 rows, the
                # row-split no-pack kernel over K panels of 512 rows (B's
                # panel stays in L2 while the rows sweep it) ran ahead of
                # both splits: 752x117x6144 1.62x, 309x127x5965 1.54x,
                # 2000x128x5000 1.48x over the no-pack split; 2000x96x10000
                # 1.29x, 3138x66x12564 1.21x, 883x85x17404 1.19x, 700x64x16000
                # 1.34x over the packed one; on one core 1.1-1.38x. Under 96
                # columns with a B in the split's bound it read level
                # (1505x72x5994 1.05x, 300x65x8000 0.9x), and so did 160-241
                # rows past it (201x103x14179 0.93x, 176x128x8517 0.98x).
                if n <= 128 and (
                    (n >= 96 and thin_b <= _split_b_max())
                    or (m >= 320 and thin_b > _split_b_max())
                ):
                    nopack_gemm[dtype, 6, 4, FAST=FAST, KC=512](c, a, b)
                    return
                if n <= 128 and thin_b <= _split_b_max():
                    ksplit_gemm[dtype, 6, 4](c, a, b)
                    return
                comptime NELTS_T = simd_width_of[dtype]()
                packed_ksplit_gemm[dtype, 6, 4 * NELTS_T, 512, 2, 8 * NELTS_T](
                    c, a, b
                )
                return
        # 2-4 rows with a B past the column-parallel no-pack bound (4 MB):
        # every route here streams B from memory, and splitting K gives each
        # core a contiguous quarter of B's rows, imm once, with only a
        # small M x N partial to add up. f32 2x1024x2048 2.3x, 2x4096x4096
        # 1.65x (torch level -> 1.6x ahead), 4x4096x4096 1.8x; f64 1.2-1.7x.
        # Up to a 128 MB B: past it f64 lost (4x4096x11008 0.69x) and f32
        # 11008x4096 was level. K needs a 64-deep slice for every core, or
        # the split runs on 1-2 workers (f32 3x65536x64 0.27x).
        var b_bytes = k * n * size_of[Scalar[dtype]]()
        var c_bytes = m * n * size_of[Scalar[dtype]]()
        var l2_few = l2_cache_size()
        var b_cap = (1 << 28) if c_bytes <= max(1 << 19, l2_few // 2) else (1 << 27)
        if (
            2 <= m <= 4
            and (1 << 22) < b_bytes <= b_cap
            and ceildiv(k, 64) >= num_physical_cores()
        ):
            ksplit_gemm[dtype, 6, 4](c, a, b)
            return
        # Just under the 2^19 serial cutoff the spin-pool launcher is cheap
        # enough that 4 cores beat one. Few rows split C's columns (at least
        # 4 vectors wide, so every core gets one), more rows split M:
        # f32 2x1000x256 69 -> 122 GFLOPS, 3x700x200 2.2x, 8x256x200 1.66x,
        # 20x150x170 1.5-1.9x. Below 2^18 (2-3 rows) and 3 * 2^17 (more
        # rows) serial held level or won (4x256x256 0.71x, 2x512x128 0.59x).
        # Only while the pool is warm: a cold call spends 30-40 us waking
        # helpers, longer than these jobs take serially (f32 20x150x170
        # 12.8 us serial against 44 us cold).
        var mnk = m * n * k
        # f64 does twice the work per element at half the lanes, so its
        # cutoffs sit one power of two lower (f64 31x300x31 1.49x,
        # 2x512x200 1.85x, 40x80x100 1.67x; 32x64x64 and 100x40x40 below
        # them stay serial).
        comptime SH = 1 if dtype == DType.float64 else 0
        if mnk < (1 << 19) and mnk >= (1 << (17 - SH)) and pool_is_warm():
            # 9-15 rows joined later, from N = 128: the column split ran
            # 1.45-1.8x over serial there (f32 13x255x127 1.64x, f64
            # 14x256x128 1.8x). Narrower N held level or lost (f64
            # 12x100x300 0.90x).
            # 2-31 rows from 256 columns and K = 24 split the columns from
            # 2^17 too (Emerald Rapids, 4 cores, warm: f32 24x400x40 2.0x,
            # 8x1000x40 2.2x, 13x777x33 2.0x, 10x300x100 1.9x, 4x256x256
            # 1.56x, 2x512x128 1.57x; after an f32 300^3 call 1.0-1.4x).
            # Right after that call, K = 12 (12x1500x12 0.72x) and 200
            # columns (20x200x60 0.83x) lost.
            if (
                2 <= m <= 31 and n >= 256 and k >= 24 and mnk < (3 << (17 - SH))
            ) or (
                2 <= m <= 15
                and n >= (4 * NELTS if m <= 8 else 128)
                and mnk >= ((1 << (18 - SH)) if m <= 3 else (3 << (17 - SH)))
            ):
                nopack_ncols_gemm[dtype, 8, 3, FAST=FAST](c, a, b)
                return
            # 7-15 rows from 7 vectors of columns that the split above leaves
            # out: f32 7x158x216 and 10x247x144 1.8x, f64 12x124x108 1.7x. f32
            # 12x124x108 lost (0.77x), so it starts at 3 * 2^16 (f64 3 * 2^15).
            comptime if CompilationTarget.has_avx512f() and not WIDEN:
                if (
                    7 <= m < 16 and n >= 7 * NELTS and mnk >= (3 << (16 - SH))
                    and small_sweep_ok[dtype, SPLIT=True](m, n, k)
                ):
                    small_cols_gemm(c, a, b)
                    return
            if m >= 16 and mnk >= (3 << (17 - SH)):
                nopack_gemm[dtype, 6, 2, FAST=FAST](c, a, b)
                return
            # f32 from 32 rows takes the threaded even-block kernel down to
            # 2^18 (one pool, one-store launcher): Emerald Rapids, 4 cores,
            # 200x40x40 2.1x, 50x100x60 1.8x, 100x60x60 1.8x, 80x80x50 1.8x,
            # 133x71x30 1.65x, 32x96x96 1.65x, 64x64x64 1.38x; right after
            # an f32 300^3 call 1.27-1.69x. A cold pool keeps these serial.
            # From 48 rows it runs down to 2^17 when N is not a whole number
            # of vectors, where the serial tile trails (64x40x64 1.31x,
            # 48x100x40 1.3x, 100x40x40 1.26x, 133x71x18 1.27x, 50x50x60
            # 1.23x, 80x50x40 1.2x; after the f32 call 1.0-1.19x). On whole
            # vectors (64x64x32, 100x64x24, 160x32x32) or under 48 rows
            # (32x64x64, 32x32x128) it lost after the f32 call (0.84-0.92x).
            comptime if dtype == DType.float32:
                if (m >= 32 and mnk >= (1 << 18)) or (m >= 48 and n % NELTS != 0 and mnk >= (1 << 17)):
                    nopack_jbe_gemm[dtype, 8, 3](c, a, b)
                    return
            # f64 the same from 2^17: 133x71x18 1.86x, 100x40x40 1.76x,
            # 40x80x50 1.61x, 80x50x40 1.57x, 32x64x64 1.51x, 64x64x32 1.09x;
            # right after an f32 300^3 call 1.29-1.68x. From 48 rows on a
            # ragged N it runs down to 2^16: 64x36x48 1.51x, 100x20x40 1.43x,
            # 100x50x20 1.4x, 80x30x40 1.32x, 133x71x8 1.31x, 50x50x30 1.2x;
            # after the f32 call 1.0-1.37x. Whole vectors (64x64x24,
            # 64x32x48) were level, so they stay serial.
            comptime if dtype == DType.float64:
                if (m >= 32 and mnk >= (1 << 17)) or (m >= 48 and n % NELTS != 0 and mnk >= (1 << 16)):
                    nopack_jbe_gemm[dtype, 8, 3](c, a, b)
                    return

    # f32 from 32 rows over 96+ columns and a short K keeps the even-block
    # tile of the tiny band up to 2^22 while the pool is warm (Emerald
    # Rapids, 4 cores, 80 random shapes): 40x1498x16 2.56x, 46x543x48 1.68x,
    # 42x1321x54 1.46x, 47x731x60 1.45x, 44x641x137 1.39x, 71x294x183
    # 1.27x, 81x370x138 1.26x, 57x394x119 1.25x, 49x132x259 1.19x,
    # 56x126x176 1.14x, 50x100x300 1.15x, the rest level; after an f32 300^3
    # call up to 1.86x; cold level. Narrower N or a deeper K lost (229x24x167
    # 0.84x, 40x205x426 0.91x, 125x32x413 0.93x), and so did 150+ rows under
    # 160 columns from K = 160 (166x128x194 0.96x, 162x119x204 0.97x).
    comptime if dtype == DType.float32:
        var mnk_x = m * n * k
        if (
            m >= 32 and n >= 96 and k <= 320 and (k <= 256 or m >= 48)
            and not (m >= 150 and n < 160 and k >= 160)
            and (1 << 19) <= mnk_x < (1 << 22)
            and pool_is_warm()
        ):
            # N in whole 64-column steps (not 192) fits the 6 x 4-vector
            # tile with no ragged column tile, where the 8 x 3 tile's
            # 48-column steps leave one (Emerald Rapids, 4 cores, warm, 30
            # random band shapes: 128^3 1.03-1.08x, 210x128x130 1.15x,
            # 125x256x126 1.13x, 169x256x34 1.10x, 211x320x50 1.08x; after
            # an f32 300^3 call 1.05-1.16x). Random N lost (48x145x195
            # 0.87x, 52x146x250 0.89x), and N in 192 steps was level.
            if n % 64 == 0 and n % 192 != 0:
                nopack_gemm[dtype, 6, 4](c, a, b)
            else:
                nopack_jbe_gemm[dtype, 8, 3](c, a, b)
            return

    # f16 (ACCURATE) from 32 rows threads the widened M-split tile from 2^18
    # while the pool is warm, as the f32 tiny band above does (Emerald
    # Rapids, 4 cores, no AMX-FP16): 400x10x66 2.8-3.0x, 1000x8x33 2.7-3.0x,
    # 256x16x64 2.6-2.8x, 64x80x100 2.2x, 133x71x30 2.1x, 64x64x64 1.7x,
    # 40x200x33 1.4-1.5x; right after an f32 300^3 call 1.0-1.7x. Cold (one
    # call per 20 ms) it stays serial and reads level; the ask itself costs
    # ~0.4 us there (see static_slots.mojo). From 48 rows on a ragged N it
    # runs down to 2^17, as f32 does: 64x40x64 1.31-1.45x, 48x100x40
    # 1.35x, 80x50x40 1.35x, 100x40x40 1.23-1.33x, 50x50x60 1.3x,
    # 133x71x18 1.25x; after the f32 call 1.02-1.18x. On whole vectors
    # (64x64x32) and under 48 rows (32x64x64) the serial tile is faster.
    comptime if dtype == DType.float16 and not FAST and not _IS_16_REG:
        var mnk_h = m * n * k
        # Up to 16 columns take the one-vector tile on a widened B instead,
        # from the size one core needs about 3 us for (52 random shapes in
        # loops 1.1-2.9x, 902x4x93 4.3x; after an f32 300^3 call 0.9-3.4x).
        # From 2^18 under 48 rows the 6-row tile below splits more evenly
        # (33x12x755 0.8x).
        var narrow = (
            n <= 16 and m >= (24 if mnk_h < (1 << 18) else 48) and m * k >= 9000
            and mnk_h < (1 << 19)
        )
        var wide = (
            (1 << 17) <= mnk_h < (1 << 19)
            and m >= (32 if mnk_h >= (1 << 18) else (48 if n % 16 != 0 else Int.MAX))
        )
        # Asked once for both: a second ask in one call finds the pool warm.
        if (narrow or wide) and pool_is_warm():
            if narrow:
                nopack_gemm[dtype, 12, 1, WIDEN=True](c, a, b)
            else:
                nopack_gemm[dtype, 6, 4, WIDEN=True, WIDEN_B=False](c, a, b)
            return
        # 2-31 rows from 192 columns and K = 24 split C's columns on
        # widened A, as f32 does above (warm: 13x777x33 1.8x, 24x400x40
        # 1.8x, 8x1000x40 1.77x, 31x192x64 1.73x, 4x256x256 1.47x; after an
        # f32 300^3 call 1.0-1.49x, but K = 12 0.88x).
        if (
            (1 << 17) <= mnk_h < (1 << 19)
            and 2 <= m <= 31 and n >= 192 and k >= 24
            and pool_is_warm()
        ):
            nopack_ncols_gemm[dtype, 8, 3, WIDEN=True](c, a, b)
            return

    # One row runs the threaded GEMV from 2^18 while the pool is warm (see
    # the tiny band above): f32 1x512x512 50 -> 82 GFLOPS, 1x700x700 2.3x,
    # f64 1x700x700 5x (the serial 6x2 tile wastes five of its six rows
    # there). Below 2^18 serial held (1x512x256 0.64x).
    if m * n * k < (1 << 19) and not (
        m == 1 and m * n * k >= (1 << 18) and pool_is_warm()
    ):
        # f16 (ACCURATE) widens A, and B from 32 rows, before the serial
        # tile, like the threaded no-pack routes (an f16 A broadcast costs two
        # ALU ops per row and K step), and so does bf16. f16: 64x64x64 1.67x,
        # 80x80x50 1.61x, 50x50x50 1.4x, 100x40x40 1.34x, 133x71x30 1.33x;
        # under 32 rows B stays f16 (16x100x100 1.35x, 10x500x50 1.3x,
        # 8x64x200 1.23x, 12x12x300 1.38x). Under 32K multiply-adds the copy
        # weighs more on the 6x4 tile, most of all right after a bigger call
        # left the caches cold (8x8x8 0.56x, 16x16x16 0.93x, 21x20x20 0.97x,
        # 2x50x50 0.88x), and at 16 columns or fewer (2x2x5000 0.80x,
        # 2x16x5000 0.96x).
        # `_tiny_widened` has those. bf16 gains as much, to 2^19 multiply-adds
        # (34 shapes 1.2-1.8x).
        comptime if (dtype == DType.float16 or dtype == DType.bfloat16) and not FAST and not _IS_16_REG:
            var work = m * n * k
            if work < 32768:
                _tiny_widened[dtype](c, a, b)
            elif n <= 16:
                # One vector of N: the 12x1 tile on widened A, 2-4x the in-place
                # tile, few rows included (Emerald Rapids, warm: 100x16x64
                # 34 -> 127 GFLOPS, 200x10x50 22 -> 66, 20x16x200 3.6x,
                # 6x16x500 3.4x, 2x16x5000 1.5x).
                # From 16 rows the copy of B pays too (1.1-1.18x).
                if m >= 16:
                    serial_gemm[dtype, 12, 1, WIDEN=True](c, a, b)
                else:
                    serial_gemm[dtype, 12, 1, WIDEN=True, WIDEN_B=False](c, a, b)
            elif m >= 32:
                serial_gemm[dtype, 6, 4, WIDEN=True](c, a, b)
            elif m >= 2:
                serial_gemm[dtype, 6, 4, WIDEN=True, WIDEN_B=False](c, a, b)
            else:
                serial_gemm[dtype, 6, 2, FAST=FAST](c, a, b)
        else:
            comptime if (
                (dtype == DType.float32 or dtype == DType.float64)
                and CompilationTarget.has_avx512f()
            ):
                if m == 1:
                    one_row_gemm[SPLIT=True](c, a, b)
                    return
                if _tiny_split[dtype](c, a, b, m * n * k):
                    return
                if small_sweep_ok[dtype](m, n, k):
                    small_gemm(c, a, b)
                    return
            serial_gemm[dtype, 6, 2, FAST=FAST](c, a, b)
    elif m == 1:
        decode_gemv[FAST=FAST](c, a, b)
    elif (
        (dtype == DType.float32 or dtype == DType.float64)
        and not _IS_16_REG
        and 2 <= m <= 8
        and (n * size_of[Scalar[dtype]]()) % 4096 == 0
        and k >= 500
        and k * n * size_of[Scalar[dtype]]() <= (1 << 22)
        and ceildiv(k, 64) >= num_physical_cores()
    ):
        # B rows a whole number of 4 KB pages apart: the column split below
        # walks down a column chunk of B whose lines all fall in a few cache
        # sets, so past a few hundred rows of K the chunk no longer stays in
        # L2 (f64 8x512x510 ran 94 GFLOPS, 8x500x510 199). Splitting K reads
        # whole rows of B instead: f32 2x1024x1000 3x, 4x1024x1000 2.2x,
        # 8x1024x1000 2.2x, 3x2048x500 1.7x, 8x2048x500 1.8x, 8x1024x510
        # 1.4x; f64 4x512x1000 2.3x, 8x1024x500 1.5x, 8x512x510 1.3x.
        # Shallower K kept enough of the chunk cached (f64 5x512x300 0.47x,
        # f32 8x1024x400 0.87x), and past a 4 MB B f64 measured level.
        comptime if dtype == DType.float32 or dtype == DType.float64:
            ksplit_gemm[dtype, 6, 4](c, a, b)
    elif (
        dtype == DType.float32
        and not _IS_16_REG
        and 3 <= m <= 32
        and m < n <= 9000
        and m * n <= 200000
        and k <= 256
        and n % 512 != 0
        and (1 << 21) < k * n * size_of[Scalar[dtype]]() <= (
            _split_b_max() if m <= 8 else _ksplit_b_cap()
        )
    ):
        # f32 few rows, shallow K, wide N past the column split's 2 MB B:
        # the packed routes ran these at 160-280 GFLOPS (torch 400-580),
        # and the column split still won while each core's quarter of B
        # fits half its L2: 24x3000x200 1.25x, 16x4403x194 1.38x,
        # 24x3824x145 1.40x, 14x4078x219 1.26x, 31x4202x141 1.14x. Up to 8
        # rows (one row block) it won to three quarters of the summed L2
        # (6 MB): 7x8725x113 1.89x, 5x8710x170 1.70x, 3x6641x224 1.42x;
        # past it 8x9000x200 lost 0.77x in review. With 9+ rows past 4 MB it lost
        # (24x8903x119 0.90x, 9x5942x247 0.87x), and so did K past 256
        # (3x3536x437 0.85x, 4x4729x479 0.88x). Past N 9000 it turned mixed
        # (8x9500x200 0.72x, 25x9323x105 0.89x, 20x10879x78 0.91x against
        # 8x10998x82 1.35x), so N stops there, and near the 4 MB B a C past
        # 200K elements read level or lost (31x8990x110 0.95x, 24x8903x119
        # 0.90x, 25x9323x105 0.89x).
        nopack_ncols_gemm[dtype, 8, 3, FAST=FAST](c, a, b)
    elif (
        (dtype == DType.float32 or dtype == DType.float64)
        and not _IS_16_REG
        and 2 <= m <= (64 if dtype == DType.float32 else 16)
        and m < n
        and n >= 256
        and n % 512 != 0
        and k >= 32
        and m * n * k >= (1 << 22)
        and k * n * size_of[Scalar[dtype]]() <= (1 << 26)
    ):
        # Few rows over a wide N: each element of B feeds only m FMAs, so
        # the run time is the time to bring B in. The packed kernels copy
        # B into panels first, and that copy left the FMAs idle (f32
        # 9x5454x400: 100 us of packing against 83 us of compute); the
        # plain column split reads B in place but its stride walk defeats
        # the hardware prefetchers. The prefetching column split reads B in
        # place and prefetches each B row a few K steps ahead: f32
        # 9x5454x400 2.1x (230 -> 480 GFLOPS, torch 300), 11x5358x623 1.9x,
        # 21x3890x549 1.3x, 2x4941x431 1.9x, 11x1181x504 2.1x, 25x3999x381
        # 1.5x, 39x2254x1071 1.4x; f64 11x1181x504 1.7x, 13x2176x3463 1.7x.
        # f64 from 17 rows lost (36x6986x104 0.66x, 65x4307x213 0.62x), and
        # so did f32 past 64 rows on some shapes (74x4169x29 0.92x). N in
        # 512-column steps puts B rows 2 KB apart and lost (12x512x2000
        # 0.71x, 16x1024x1000 0.78x). B stops at 64 MB: past about 100 MB
        # the K split route won (f32 9x3000x15000 0.91x, 30x3000x12000
        # 0.81x, f64 9x2000x10000 0.72x in review; 9x3000x11000 still 1.20x,
        # f64 9x2000x6000 1.12x).
        comptime if dtype == DType.float32 or dtype == DType.float64:
            prefetch_ncols_gemm[dtype](c, a, b)
    elif (
        not _IS_16_REG
        and (
            3 <= m <= 8
            or (
                m == 2
                and (dtype == DType.float32 or dtype == DType.float64)
            )
        )
        and (
            k * n * size_of[Scalar[dtype]]()
            <= (1 << (22 if (m <= 4 or dtype == DType.float64) else 21))
            # f64 keeps the 4 MB bound at 5-8 rows too (the same element
            # count as f32's 2 MB): 5x1000x500 1.6x, 8x640x512 1.5x over
            # the packed routes.
            # f64, 2 rows with a bigger B but a K too shallow for the K
            # split (see above): the MR = 2 packed tile ran 2x3000x192 at
            # 40 GFLOPS (torch ~100), the column split 2x faster. f32
            # measured mixed (2x8000x128 0.87x, 2x100000x16 1.7x).
            or (dtype == DType.float64 and m == 2 and k < 256)
        )
    ):
        # 3 to 8 rows with B up to 2 MB (4 MB at 3-4 rows): split C's columns across the cores
        # in whole vectors and run the 8 x 3-vector no-pack tile over them.
        # The packed kernel's 128-wide j-tiles left cores idle (f32
        # 5x192x777 60 -> 232 GFLOPS, 7x127x640 45 -> 196, f16 5x192x777
        # 8.5x, f64 1.4-2.4x). Larger B streams from L3 or DRAM and the
        # packed kernels hold up (f32 8x2048x1024 0.78x, 4x2048x2048 0.93x,
        # 8x1024x1024 0.83x, 6x512x2048 0.90x; 3x1000x1000 still 2.3x).
        # 2 rows joined later in f32/f64, after the spin-pool launcher made
        # the column split cheap: 2x1000x256 2.2x, 2x129x1024 2.7x,
        # 2x3000x192 2.6x over the MR = 2 packed tile.
        nopack_ncols_gemm[dtype, 8, 3, FAST=FAST](c, a, b)
    elif (
        (dtype == DType.float32 or dtype == DType.float64)
        and not _IS_16_REG
        and 5 <= m <= 32
        and n <= (
            4096 if m <= 8 else (
                1024 if m <= 16 else (512 if dtype == DType.float64 else 640)
            )
        )
        and (k >= 2 * n or dtype == DType.float32 or n % 128 != 0)
        and (1 << 21) < k * n * size_of[Scalar[dtype]]() <= _split_b_max()
        and ceildiv(k, 64) >= num_physical_cores()
    ):
        # 5 to 32 rows with B from 2 MB to three quarters of all the L2s:
        # the packed routes below streamed B from L3 for a few rows and ran
        # at a third to a half of what splitting B over the cores gives,
        # since each core's share then fits its own L2. Deep K splits K
        # (each core sums its slice into a private partial C), the rest
        # splits C's columns: f64 6x300x2500 2.5x, 16x200x3000 2.1x,
        # 5x500x1200 1.8x, 16x600x600 1.4x; f32 16x300x4000 2.9x,
        # 6x700x1000 2.2x, 9x600x1500 2.0x, 5x1000x1500 1.95x,
        # 24x500x2000 1.7x. From 17 rows a wide N lost (f32 32x1000x1500
        # 0.84x, 32x768x2000 0.79x, 32x760x2000 0.78x), so N stops at 640
        # there, and at 1024 for 9-16 rows (16x2000x700 0.80-1.08x).
        # f32 B rows a whole 2 KB apart put a column chunk of B in a few
        # cache sets, and the column split lost (16x1024x1024 0.60x); the K
        # split reads whole rows and wins there at any K (12x1024x1024 1.9x,
        # 16x1024x700 1.4x, 24x512x1024 1.5x). Other N in 256-column steps
        # keep the column split (12x768x1024 1.6x over the packed route).
        # For those f32 N the K split takes over from K = 5/3 N (12x768x1535
        # ran 0.77x on the column split, 1.5x on the K split; from 1.25 N it
        # cost 12x768x1024 0.88x). Other N keep the 2N cut (16x700x1200 lost
        # 0.84x on the K split, 6x700x1000 0.80x).
        # f64 j-tiles are half as wide, so there whole 128-column steps stay
        # packed (f64 20x640x1000 0.74x, 32x640x800 0.82x), and f64 with 17-32
        # rows stops at N = 512 (24x600x1000 0.83-1.13x, 24x500x900 1.19x).
        comptime if dtype == DType.float32 or dtype == DType.float64:
            if k >= 2 * n or (
                dtype == DType.float32
                and (n % 512 == 0 or (n % 256 == 0 and 3 * k >= 5 * n))
            ):
                ksplit_gemm[dtype, 6, 4](c, a, b)
                return
        nopack_ncols_gemm[dtype, 8, 3, FAST=FAST](c, a, b)
    elif (
        dtype == DType.float32
        and not _IS_16_REG
        and 5 <= m <= 32
        and k >= 2 * n
        and n <= (4096 if m <= 8 else (1024 if m <= 16 else 320))
        and _split_b_max() < k * n * size_of[Scalar[dtype]]() <= (
            (24 << 20) if m <= 16 else (12 << 20)
        )
        and ceildiv(k, 64) >= num_physical_cores()
    ):
        # The same rows past three quarters of the summed L2, deep K: each
        # core's K slice of B no longer fits its L2, but splitting K still
        # streams B once where the packed routes stream it once per few rows.
        # f32 5x500x8000 2.0x, 7x385x5017 1.8x, 16x385x5000 1.5x, 32x256x8000
        # 1.5x, 6x900x8000 1.3x over the packed route. Past 12 MB with 17+
        # rows it lost (20x500x9000 0.67x, 30x400x10000 0.75x), and past
        # 24 MB with fewer rows too (7x1024x8000 0.73x). With 17+ rows N
        # stops at 320: 20x400x7000 0.70x and 20x400x6000 0.79x, where
        # 24x300x7000 won 1.31x and 32x256x8000 1.64x.
        comptime if dtype == DType.float32:
            ksplit_gemm[dtype, 6, 4](c, a, b)
    elif (
        (dtype == DType.float32 or dtype == DType.float64)
        and not _IS_16_REG
        and (33 <= m <= 256 if dtype == DType.float32 else 17 <= m < 128)
        and (48 if dtype == DType.float32 else 64) <= n <= 192
        and k * n * size_of[Scalar[dtype]]() > (
            _ksplit_b_cap() if m >= 33 else _split_b_max()
        )
    ):
        # Narrow N, deep K, B past the `_ksplit_fits` cap: the narrow-N
        # routes (`_thin_n` and the n <= 192 packed tile) split only rows or
        # a few j-tiles and streamed all of B from L3 per core, 120-170
        # GFLOPS in f32. Splitting K streams B once: f32 35x170x6862 151 ->
        # 440 GFLOPS (torch 355), 35x129x10122 3.3x, 100x106x12965 2.5x
        # (no-pack K split up to three quarters of the summed L2), then the
        # packed K split: 140x132x15845 2.6x, 197x117x28437 2.9x, 69x131x29564
        # 2.5x. f64 120x66x11071 2.6x, 82x70x15097 2.5x, 52x142x19853 2.0x,
        # 99x179x16676 1.5x, and with 17-32 rows past the few-row split
        # routes' 6 MB: 24x150x10000 1.8x, 20x80x20000 1.8x. f64 from 128
        # rows read level (160x80x13248 0.99x, 232x91x14110 0.99x), and so
        # did f32 from N 200. f32 N 48-63 keeps the no-pack K split at any B
        # (60x56x40000 3.4x over its route, the packed split 2.8x); below 48
        # it read level (100x24x60000 0.95x).
        comptime if dtype == DType.float32 or dtype == DType.float64:
            if dtype == DType.float32 and (
                n < 64 or k * n * size_of[Scalar[dtype]]() <= _split_b_max()
            ):
                ksplit_gemm[dtype, 6, 4](c, a, b)
            else:
                packed_ksplit_gemm[dtype, 6, 4 * NELTS, 512, 2, 8 * NELTS](
                    c, a, b
                )
    elif (
        dtype == DType.float64
        and not _IS_16_REG
        and 5 <= m <= 16
        and 64 <= n < 400
        and (n < 256 or k < 4000)
        and k * n * size_of[Scalar[dtype]]() > _split_b_max()
    ):
        # f64 with 5-16 rows past the few-row split routes' 6 MB, on N the
        # few-row packed K split route leaves out (N 64-255, or N under 400
        # with K under 4000): the packed and thin-N routes streamed B from L3
        # for a few rows at 50-70 GFLOPS. Splitting K streams it once: 6x322x3760
        # 43 -> 79 GFLOPS (torch 81), 6x245x3547 2.1x, 12x139x6566 1.9x,
        # 16x299x3514 1.8x, 11x286x2788 1.7x, 12x255x7708 1.4x; N 64-127
        # 10x127x7000 3.0x, 6x64x13000 4.7x, 16x91x16781 1.9x, 12x73x14363
        # 1.8x, 9x114x18428 1.3x. Up to 6
        # rows (one row block) the no-pack split read ahead of the packed
        # one (6x224x7111 1.68x against 1.50x), from 7 rows the packed one
        # (7x244x5788 1.35x against 1.23x).
        comptime if dtype == DType.float64:
            if m <= 6:
                ksplit_gemm[dtype, 6, 4](c, a, b)
            else:
                packed_ksplit_gemm[dtype, 6, 4 * NELTS, 512, 2, 8 * NELTS](
                    c, a, b
                )
    elif m <= 5:
        _small_batch[FAST=FAST](c, a, b)
    elif n <= 8 * NELTS and (
        m >= 64
        or (
            m >= 9
            and not _IS_16_REG
            and k * n * size_of[Scalar[dtype]]() <= (1 << 21)
        )
    ):
        # 9-63 rows used to fall to the N-parallel packed kernel, one j-tile
        # per core at most (f32 33x16x1500 ran on one core, 32 GFLOPS); the
        # M-parallel no-pack kernel spreads the rows instead. Up to a 2 MB
        # B: past it every core streams all of B for its few rows, and the
        # packed kernel, which splits B, won (f32 12x128x20000 0.70x, f64
        # 32x64x100000 0.69x).
        _thin_n[FAST=FAST](c, a, b)
    elif (
        dtype == DType.float32
        and not _IS_16_REG
        and 5 <= k <= 128
        and m >= 64
        and k * n <= 65536
    ):
        # f32 with a shallow K: B is a few KB and writing C dominates, so
        # the M-parallel no-pack kernel (6 x 4 vectors) beats packing B
        # for the column-parallel kernels: 640x255x8 57 -> 200 GFLOPS,
        # 2048x255x16 2.3x, 500x1500x8 1.45x, 640x640x32 1.39x. K of
        # 5 to 7 gains the most, past the shapes of `_short_k_large_ok`: the routes
        # below ran 14437x302x5 at a third of this speed and 1387x3428x7 at
        # 0.6x (Granite Rapids). K = 4
        # lost (4096x512x4 0.88x), and so did a B past 256 KB, which each
        # 6-row block re-reads (4096x4096x128 0.37x, 2048x2048x64 0.95x);
        # f64 measured level, so it keeps its routes.
        nopack_gemm[dtype, 6, 4, FAST=FAST](c, a, b)
    elif (
        dtype == DType.float32
        and not _IS_16_REG
        and 8 <= k <= 128
        and m >= 1000
        and n >= 1000
        and k * n * size_of[Scalar[dtype]]() <= (1 << 19)
        and (m * n >= (3 << 19) or k * n * size_of[Scalar[dtype]]() <= 3 << 17)
    ):
        # Past that B (256-512 KB) with many rows: writing C costs as much
        # as the FMAs at this K, and the column-major 2D grid steps down C a
        # row block per tile. Packing all of B once and splitting M writes
        # C in long row runs: 3000x3000x40 1.2x, 4000x4000x32 1.3x,
        # 8000x1000x128 1.15x, 4000x2000x64 1.1x, 3000x1000x100 1.1x. A B
        # past 512 KB no longer stays in L2 beside A and C (2500x3000x127,
        # B 1.5 MB, 0.95x; 500x4000x64 0.85x), and so did a narrower N,
        # where the routes below already split C well (1000x600x128 0.90x).
        # Near the 512 KB cap it pays from about 1.5M C elements (1000x1024x128
        # 0.92-0.95x in review, 1500x1024x128 level, 1000x3000x40 1.22x).
        pack_b_all_msplit[dtype, 6, 4 * NELTS, 2, FAST=FAST](c, a, b)
    elif (
        dtype == DType.bfloat16
        and not _IS_16_REG
        and k < 16
        and m >= 16
    ):
        # bf16 with K under 16 that the AMX gate turned away (see
        # `amx_shape_ok`): the M-parallel no-pack kernel, widening on load.
        # 640x255x8 70 -> 255 GFLOPS, 640x255x4 4.6x, 300x3000x4 1.7x over
        # the routes below. From 16 rows: with 16-63 rows the routes below
        # ran 0.53x of AMX (63x8000x12), this kernel level with it.
        nopack_gemm[dtype, 6, 4, FAST=FAST](c, a, b)
    elif (
        dtype == DType.float32
        and not _IS_16_REG
        and 9 <= m < n < 256
        and k * n * size_of[Scalar[dtype]]() <= (1 << 19)
    ):
        # A small box with N a little past the thin-N cut but above M (so
        # `_box_fits_l2`'s m >= n leaves it out): the column-parallel kernels
        # have 2-4 j-tiles for 4 cores here, and the M-parallel no-pack
        # kernel over an L2-resident B spreads the rows instead. f32
        # 24x255x512 3.1x, 13x150x512 1.9x, 64x150x512 2.1x, 64x192x192 2x.
        # From N = 512 on the column-parallel kernels have enough j-tiles
        # and won; f64 measured mixed (64x192x192 1.43x, 200x255x127 0.90x)
        # and keeps its routes.
        nopack_gemm[dtype, 6, 4, FAST=FAST](c, a, b)
    elif (
        dtype == DType.float32
        and not _IS_16_REG
        and m >= n
        and n <= 256
        and k * n * size_of[Scalar[dtype]]() <= (1 << 19)
    ):
        # The same kernel with M at or above N: B (at most 512 KB) stays in
        # every core's L2, so splitting M without packing beat the packed
        # routes, which pack B and give the cores two to four j-tiles:
        # 1000x200x600 1.4x, 500x200x600 1.3x (torch ~510 GFLOPS, ours 420
        # -> 550), 200x200x600 1.25x, 800x160x800 1.15x, 1000x256x400 1.1x,
        # 300x256x500 1.08x. Level: 128x200x600, 500x192x700, 2000x200x300.
        # A larger B lost (600x300x700, 500x250x600 at 600 KB).
        nopack_gemm[dtype, 6, 4, FAST=FAST](c, a, b)
    elif (
        dtype == DType.float32
        and not _IS_16_REG
        and 9 <= m <= 64
        and m < n
        and k * n * size_of[Scalar[dtype]]() <= (1 << 21)
        and (
            n < 512
            or (m <= 16 and n < 1024)
            or (m <= 32 and k <= 256 and n % 512 != 0)
        )
        and (n % 512 != 0 or k * n * size_of[Scalar[dtype]]() <= (3 << 19))
    ):
        # Past the box above (N up to 512, B up to 2 MB) the column-split
        # no-pack kernel beat the routes below in f32 too: 16x300x640 2.2x,
        # 32x500x640 1.55x, 48x300x1000 1.39x, 64x500x1000 1.29x, and to
        # N = 1024 at 16 rows (16x1000x500 1.38x). Wider N or more rows
        # lost (48x2048x200 0.86x, 100x300x200 0.84x), and so did N = 512
        # and 1024 themselves, which split into whole 128-wide j-tiles per
        # core for the packed kernel (64x512x1024 0.63x, 32x512x512 0.83x).
        # At 16 rows N = 512 still wins with a small B (16x512x500 1.30x)
        # and lost near the 2 MB cap (16x512x1000 0.78x; 16x768x600 still
        # won 1.35x), so N = 512 stops at a 1.5 MB B. Up to 32 rows with K
        # at most 256 the column split also wins at any wider N (the packed
        # 2D grid packs B for a job of a few tens of us): 24x800x200 1.4x,
        # 20x2000x40 1.45x, 24x1200x256 1.3x. N in 512-column steps stays
        # packed there (4 KB-apart B rows, see the K split notes).
        nopack_ncols_gemm[dtype, 8, 3, FAST=FAST](c, a, b)
    elif (
        dtype == DType.float64
        and not _IS_16_REG
        and 9 <= m < n
        and (
            (m <= 128 and n <= 384 and k * n * 8 <= 1310720)
            or (m <= 32 and k * n * 8 <= (1 << 21) and n % 512 != 0)
        )
    ):
        # The f64 counterpart, on the column-split no-pack kernel (8 rows x
        # 3 vectors per tile), which beat the M split there: 64x192x192 125
        # -> 234 GFLOPS (torch ~200), 24x100x500 1.7x, 64x150x512 1.6x,
        # 9x255x512 1.8x, 32x384x384 1.4x. Past 128 rows, N = 384 or a
        # 1.25 MB B the packed routes held (24x500x256, 200x255x127).
        # Up to 32 rows the column split also won past N = 384, to a 2 MB B
        # (where the few-rows split route takes over): 24x800x200 1.2x,
        # 9x1000x200 1.5x, 16x1500x100 1.25x, 16x640x400 1.35x; 64x800x200
        # level. N in whole 512-column
        # steps puts B's rows 4 KB apart, and the column split's walk down
        # B then lost to cache-set conflicts (32x512x510 0.51x, 16x512x510
        # 0.68x), so those stay packed.
        # From 40 rows over a B within 512 KB the row split with even 8x3
        # blocks and L1 column panels ran ahead of the column split (1.0-1.4x,
        # 115x343x26 2.28x); under ~25 rows it lost (0.6-0.8x), and so did N
        # in whole 96-column steps (0.90-0.96x).
        comptime if dtype == DType.float64:
            if m >= 40 and n <= 384 and k * n * 8 <= (1 << 19) and ceildiv(n, 8) % 12 != 0:
                nopack_jbe_gemm[dtype, 8, 3](c, a, b)
                return
        nopack_ncols_gemm[dtype, 8, 3, FAST=FAST](c, a, b)
    elif (
        dtype == DType.float32
        and not _IS_16_REG
        and 288 < n <= m
        and n <= 448
        and 4 * m <= 5 * n
        and k * n * size_of[Scalar[dtype]]() <= (200 << 12)
    ):
        # f32 near-squares (M up to 5/4 N) from N 289 up to an 800 KB B.
        # The M split re-reads B from L2 once per row block, and at this size
        # that beats packing it: sq384 ran at 0.83x of torch on the packed
        # grid, and this route is 1.07-1.20x faster from sq300 to sq448.
        # sq490 and sq500 lost 6-20% on it, and from N 450 the top of the
        # B budget lost too (460x450x450 0.87x, sq450 0.92-0.97x), so N stops
        # at 448 (sq448 and 560x448x448 still win 1.14x and 1.31x). Taller boxes
        # (768x384x384, 1000x400x400) read level and keep the packed routes.
        nopack_gemm[dtype, 6, 4, FAST=FAST](c, a, b)
    elif (
        dtype == DType.float64
        and not _IS_16_REG
        and 64 <= m < n
        and (k <= 14 or (m >= 480 and k <= 32))
        and k * n * size_of[Scalar[dtype]]() <= (3 << 18)
    ):
        # f64 with K up to 32 and N above M: the wide-N path packs B for
        # FMAs that take less time than writing C, and the M-parallel
        # no-pack kernel over a B of a few hundred KB won: 732x1869x14
        # 101 -> 170 GFLOPS (torch 173), 900x1700x8 2.2x, 1500x2500x12
        # 1.8x, 2000x3000x16 1.35x, 2000x4000x24 1.1x.
        # Under 480 rows K from 16 up lost (217x1626x32 0.86x, 150x1626x28
        # 0.91x) while K up to 14 still won (64x1500x14 1.19x, 300x3000x13
        # 1.15x). Past K = 32 it read level or lost (1000x1869x50 0.91x), and
        # so did a B past 768 KB, which each 6-row block re-reads from L2
        # (400x6000x24 0.89x, 500x8000x32 0.63x). The f32 shallow-K route
        # above covers M >= N too; in f64 that read level (800x800x14).
        nopack_gemm[dtype, 6, 4, FAST=FAST](c, a, b)
    elif (
        # f32 from 256 rows on 129-256 columns with a B of 384 KB to 9/16 of
        # the L2: every core keeps all of B in its L2, and the row-parallel
        # no-pack kernel ran ahead of the 2D grid (Granite Rapids, 4 cores:
        # 427x148x965 1.16x, 300x176x1500 1.41x, 256x224x965 1.40x,
        # 520x129x1500 1.17x, 600x192x965 1.11x, 800x256x965 1.07x). Past
        # that B it collapsed (256x192x2000 0.81x), and 200 rows were mixed.
        dtype == DType.float32
        and not _IS_16_REG
        and m >= 256
        and 129 <= n <= 256
        and (3 << 17) < k * n * 4 <= _l2_nine_sixteenths()
    ):
        nopack_gemm[dtype, 6, 4, FAST=FAST](c, a, b)
    elif _box_fits_l2[dtype, FAST=FAST](m, n, k):
        _small_box[FAST=FAST](c, a, b)
    elif n <= 192:
        comptime if _IS_16_REG:
            comptime if WIDEN:
                if m >= 192:
                    packed_gemm[dtype, 6, 2 * NELTS, 512, 4, 2 * NELTS, True, True, FAST=FAST](c, a, b)
                else:
                    packed_gemm[dtype, 6, 2 * NELTS, 512, 4, 2 * NELTS, FAST=FAST](c, a, b)
            else:
                if k <= 2048 and m >= 64:
                    comptime if NELTS == 4:
                        pack_b_only_2d[dtype, 4, 3 * NELTS, 4, FAST=FAST](c, a, b)
                    else:
                        pack_b_only_2d[dtype, 6, 2 * NELTS, 4, FAST=FAST](c, a, b)
                else:
                    packed_gemm[dtype, 6, 2 * NELTS, 256, 4, 2 * NELTS, FAST=FAST](c, a, b)
        else:
            # Narrow N: the NR=16 / TILE_N=16 tile (KU=4) so a small N still splits
            # into enough j-tiles to fill the cores.
            comptime if dtype == DType.float32 or dtype == DType.float64:
                # With 256+ rows and K >= 512 a few j-tiles cannot fill the
                # cores (f32 N = 129 is 5 of them), and the pack-B-only 2D
                # grid splits the rows too: f32 1024x129x4096 159 -> 371
                # GFLOPS, 256x192x4096 2.0x, 2048x150x2048 2.6x; f64
                # 1000x100x1000 2.7x, 2048x96x2048 2.9x. Shorter K or fewer
                # rows stay (f64 8192x100x256 0.68x, 200x70x5000 0.65x), and
                # so does K past 4096, where the grid's single K panel spills
                # (256x160x20000 0.72-0.77x, f64 300x129x8192 0.87x).
                #
                # f64 takes the grid in three more bands where the packed
                # fallback's 16-column j-tiles share out badly or its K
                # panels thrash: K just past 4096 from 256 rows (1745x70x4184
                # 62 -> 177 GFLOPS, 1745x150x4184 2.4x; at K = 7815 it lost,
                # 0.5-0.6x); 100-255 rows at K 900-4500, where the packed
                # path falls to 65-120 GFLOPS once K passes ~700 (shapes
                # with a B past 1.25 MB and M x N <= 32K took the K split
                # before reaching here): 200x72x1777 2.0x, 140x65x1378 2.0x,
                # 254x88x1131 2.3x, 250x130x1181 2.0x; below K = 900 N=72
                # lost (250x72x711 0.73x), and 64-99 rows held level or lost
                # (64x72x1244 0.66x); and 64-255 rows with N >= 160 at K <= 4500
                # (64x190x3000 1.44x, 180x190x4184 1.43x; N=150 at 64-100
                # rows lost 0.76-0.94x). In-process A/B.
                var f64_grid = False
                comptime if dtype == DType.float64:
                    f64_grid = (
                        (m >= 256 and 4096 < k <= 5120)
                        or (100 <= m < 256 and 900 <= k <= 4500)
                        or (64 <= m < 256 and n >= 160 and 512 <= k <= 4500)
                    )
                # f32 with 129-192 columns from 65 rows, outside the grid's
                # band (under 256 rows, or K under 512 or past 4096): the
                # packed NR=32 fallback ran 180-260 GFLOPS here. From 160
                # columns over K up to 2048 the prefetching column split in
                # one K panel, else the K split over packed B with K groups
                # on 4-step boundaries and the partial sums added in the same
                # fork. Granite Rapids, 4 cores, 65 random shapes on this path:
                # 2.05-3.5x (200x148x2048 3.0x, 128x160x1133 2.4x, 180x190x4184
                # 2.85x, 252x131x5343 3.4x).
                var f32_done = False
                comptime if dtype == DType.float32 and not FAST:
                    if n >= 129 and 65 <= m and (m < 256 or k < 512 or k > 4096):
                        if n >= 160 and k <= 2048 and n % 512 != 0:
                            prefetch_ncols_gemm[dtype, 9, 2048](c, a, b)
                        else:
                            ksplit_packed_gemm[dtype, 6, 4, 1, KG=4, FUSE=True](c, a, b, 512)
                        f32_done = True
                if f32_done:
                    pass
                elif (512 <= k <= 4096 and m >= 256) or f64_grid:
                    pack_b_only_2d[dtype, 6, 4 * NELTS, 2, FAST=FAST](c, a, b)
                else:
                    packed_gemm[dtype, 6, 2 * NELTS, 256, 4, 2 * NELTS, FAST=FAST](c, a, b)
            else:
                packed_gemm[dtype, 6, 2 * NELTS, 256, 4, 2 * NELTS, FAST=FAST](c, a, b)
    elif n <= m or (
        not _IS_16_REG and k > n and 8 * n <= 9 * m and 8 * k <= 9 * n
    ):
        # A near-square with K a little above N used to fall to the tall-K
        # tile, built for K well past N: f32 513x515x517 ran 375 GFLOPS
        # there against 563 on the square-ish path (300x310x320 1.5x,
        # 256x280x300 1.6x, f64 1.2-1.7x). Near-squares with N >= K keep
        # the wide-N path, which measured ahead (400x420x400 0.87-0.90x
        # moved). 32-register targets only: on AVX2 it measured mixed
        # (300x310x320 1.14x, 256x280x300 0.92x).
        _square_ish[FAST=FAST](c, a, b)
    elif n >= k:
        _wide_n[FAST=FAST](c, a, b)
    else:
        _tall_k[FAST=FAST](c, a, b)
