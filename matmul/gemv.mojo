"""The decode GEMV: the M = 1 kernel, parallelized over K rows of B or over
columns of C."""

from matmul.amx import amx_fp16_usable
from matmul.cpu_cache import l3_cache_size
from matmul.matrix import Matrix
from matmul.microkernel import compute_dtype
from std.algorithm.functional import vectorize
from matmul.fork_join import fork_join, pool_is_warm
from matmul.onerow import one_row, one_row_narrow
from matmul.walktile import WalkPtr
from matmul.workspace import Scratch
from std.math import ceildiv
from std.memory import unsafe_memset_zero
from std.memory.alloc import unsafe_alloc
from std.sys import num_physical_cores, simd_width_of, size_of
from std.sys.intrinsics import prefetch, PrefetchOptions


@always_inline
def _walk[dtype: DType](p: Pointer[Scalar[dtype], _]) -> WalkPtr[dtype]:
    return WalkPtr[dtype](unsafe_from_address=Int(p))


@always_inline
def _decode_fma_chunk[
    dtype: DType, cdtype: DType, KU: Int, NELTS: Int, PF: Bool,
    c_origin: MutOrigin, a_origin: ImmOrigin, b_origin: ImmOrigin,
](
    ci: Pointer[Scalar[cdtype], c_origin],
    ai: Pointer[Scalar[dtype], a_origin],
    b_col: Pointer[Scalar[dtype], b_origin],
    p: Int,
    n: Int,
    chunk: Int,
):
    """KU consecutive K-steps of the GEMV, vectorized across the worker's
    column chunk; the tail loop reuses it at KU=1. The accumulator row `ci`
    lives in the compute dtype; A and B load in the storage dtype and widen
    (a no-op when the two match).

    Stepping by one 64-byte cache line of B (at least NELTS) keeps prefetching
    to once per cache line without a branch, avoiding redundant prefetch issue
    on narrow types. PF=False leaves B to the hardware prefetcher, which
    keeps up with whole contiguous B rows. `unroll_factor` holds 4*NELTS accumulators live per step.

    A top-level def so the inner closure can capture `p` and the pointers as
    function-scope bindings (a closure nested inside another closure cannot
    capture for/while-loop-body variables in current Mojo)."""
    comptime LINE_ELEMS = 64 // size_of[Scalar[dtype]]()
    comptime VEC_W = LINE_ELEMS if LINE_ELEMS > NELTS else NELTS
    comptime UNROLL = (4 * NELTS) // VEC_W if (4 * NELTS) // VEC_W > 1 else 1

    def do_fma[width: Int](j: Int) {imm ci, imm ai, imm b_col, imm p, imm n}:
        var acc = ci.unsafe_load[width=width](offset=j)
        comptime for ku in range(KU):
            # Prefetch the same columns of the next KU-block of B rows: the KU
            # streams are n elements apart, too far for the HW prefetcher. May
            # reach past the end of B on the last block; prefetch is
            # architecturally non-faulting, so that is safe. Into L2
            # (prefetcht1): a B past half the L3 streams from L3 or DRAM, and
            # pulling it into L1 read slower (Emerald Rapids, 4 cores, f64
            # 1x11008x2048 1.19-1.25x, 1x6000x4096 1.23x, 1x14336x4096 1.13x,
            # 1x8192x8192 1.18x; f32 1x14336x4096 1.10x; bf16 1x14336x8192
            # 1.05x; level near half the L3, 1x4096x4096 f64 0.96-1.01x).
            # The L3 hint (prefetcht2) lost there (0.74x) and the
            # non-temporal one ran 0.4x.
            comptime if PF:
                prefetch[PrefetchOptions().for_read().medium_locality().to_data_cache()](
                    b_col + (p + ku + KU) * n + j
                )
            var a_broadcast = SIMD[cdtype, width](ai[p + ku].cast[cdtype]())
            var b_vec = (b_col + (p + ku) * n).unsafe_load[width=width, invariant=True](offset=j).cast[cdtype]()
            acc = a_broadcast.fma(b_vec, acc)
        ci.unsafe_store(offset=j, val=acc)
    vectorize[VEC_W, unroll_factor=UNROLL](chunk, do_fma)


@always_inline
def _cast_chunk[
    sdtype: DType, cdtype: DType, NELTS: Int,
    d_org: MutOrigin, s_org: MutOrigin,
](
    dst: Pointer[Scalar[sdtype], d_org],
    src: Pointer[Scalar[cdtype], s_org],
    count: Int,
):
    """Narrow `count` elements from the compute-dtype staging row into the
    storage-dtype C row: the bf16 GEMV's single downconvert per finished row.
    A top-level def for the same closure-capture reason as
    `_decode_fma_chunk`."""
    def conv[width: Int](j: Int) {imm dst, imm src}:
        dst.unsafe_store(offset=j, val=src.unsafe_load[width=width](offset=j).cast[sdtype]())
    vectorize[NELTS](count, conv)


def gemv_cols_gemm[
    dtype: DType
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype]):
    """One row of f32 or f64 with a B of a few hundred KB: the columns split
    into bands of whole vectors, one per core. In a loop each core keeps its
    band of B in its L2. The caller starts first, so its band is longer."""
    comptime W = simd_width_of[dtype]()
    # The caller's head start in vectors x K steps.
    comptime HEAD = 1500
    var c_view = c.noalias_view()
    var a_view = a.noalias_view()
    var b_view = b.noalias_view()
    var n = c_view.cols
    var k = a_view.cols
    var vecs = ceildiv(n, W)
    # At least the share per core that the smallest call here has on 4 cores.
    comptime SHARE = 12288 if dtype == DType.float32 else 6144
    var nw = max(1, min(num_physical_cores(), vecs, n * k // SHARE))
    var extra = min(HEAD * (nw - 1) // (max(k, 1) * nw), vecs // 4)

    def worker(w: Int) {imm c_view, imm a_view, imm b_view, imm n, imm k, imm vecs, imm nw, imm extra}:
        var j0 = 0 if w == 0 else (extra + w * (vecs - extra) // nw) * W
        var j1 = min(n, (extra + (w + 1) * (vecs - extra) // nw) * W)
        if j1 <= j0:
            return
        var ci = c_view.addr(0, j0)
        var ai = a_view.row(0)
        var b0 = b_view.addr(0, j0)
        if one_row_narrow[dtype](n):
            one_row[dtype, True](_walk(ci), _walk(ai), _walk(b0), n, j1 - j0, k)
        else:
            one_row[dtype](_walk(ci), _walk(ai), _walk(b0), n, j1 - j0, k)

    fork_join(worker, nw)


@always_inline
def gemv_cols_ok[dtype: DType](n: Int, k: Int) -> Bool:
    """One row of f32 or f64 below the sizes that `decode_gemv` takes, where a
    warm pool pays: from 1.5 * 2^15 multiply-adds in f32 and half that in f64,
    with 25 columns or more in f64 and 128 in f32 (f32 1x95x628 0.74x). A wide N
    needs more work, since a short K is mostly loads and stores of C (f32
    1x4000x11 0.65x), and under 200 columns a long K goes to the K split (f64
    1x165x1264 0.74x).

    Granite Rapids VM, 4 cores, in a loop: 1.2-2x up to 2^17 multiply-adds and
    1.5-5x from there to 2^18, where one core had read B from its L2 or the L3
    (f64 1x1000x250 16 -> 52-78 GFLOPS)."""
    comptime F64 = 1 if dtype == DType.float64 else 0
    var nk = n * k
    return (
        nk >= (3 << (14 - F64))
        and nk < (1 << 18)
        and n > (24 if dtype == DType.float64 else 127)
        and (n >= 200 or nk < (5 << 15))
        and k >= 8
        and (n <= 2000 or nk >= (3 << (15 - F64)))
        and num_physical_cores() > 1
    )


def _gemv_ksplit[
    dtype: DType, //, KU: Int, FAST: Bool
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype], nw: Int):
    """M = 1 GEMV split over K: each worker streams whole contiguous rows of
    its K range of B into a private compute-dtype partial row of C, then the
    workers sum the partials over disjoint column chunks.

    With the column split, each worker reads a short run of every B row (N/4
    columns, 11 KB for f32 at N = 11008) at a stride of a whole row, and the
    software prefetch for those runs competes with the hardware prefetcher.
    Whole rows give each worker one long sequential stream, which runs about
    1.2x faster from L3 and up to 3x faster when B fits in the L2s. Past L3
    (B from DRAM) the column split with software prefetch is a little faster,
    so the caller only takes this path while B fits in L3. Between half of
    L3 and L3 the K split read 1.03-1.58x on EMR (f64 decode 1x11008x2048
    1.04, 1x16384x1900 1.58; f32 1x16384x3000 1.15)."""
    comptime CDT = compute_dtype[dtype, FAST]()
    comptime NELTS = simd_width_of[CDT]()
    var c_view = c.noalias_view()
    var a_view = a.noalias_view()
    var b_view = b.noalias_view()
    var n = c_view.cols
    var k = a_view.cols
    # Partial rows start on a 64-byte line so no two workers share one.
    var npad = ceildiv(n, 16) * 16
    # Kept workspace, not a fresh allocation: 176 KB (f32) of new pages per
    # call cost a page fault per 4 KB on every decode call.
    var scratch = Scratch(npad * nw * size_of[Scalar[CDT]]())
    var part = scratch.ptr.unsafe_bitcast[Scalar[CDT]]()
    var ai = a_view.row(0)

    def sweep(wid: Int) {imm b_view, mut part, imm ai, imm n, imm k, imm nw, imm npad}:
        var kp = ceildiv(ceildiv(k, nw), KU) * KU
        var p0 = wid * kp
        var p1 = min(p0 + kp, k)
        var ci = part + wid * npad
        comptime if dtype == DType.float32 or dtype == DType.float64:
            one_row[dtype](
                _walk(ci.unsafe_bitcast[Scalar[dtype]]()), _walk(ai + p0), _walk(b_view.addr(p0, 0)), n, n, p1 - p0
            )
            return
        unsafe_memset_zero(ci, npad)
        var b0 = b_view.addr(0, 0)
        var p = p0
        while p + KU <= p1:
            _decode_fma_chunk[dtype=dtype, KU=KU, NELTS=NELTS, PF=False](ci, ai, b0, p, n, n)
            p += KU
        while p < p1:
            _decode_fma_chunk[dtype=dtype, KU=1, NELTS=NELTS, PF=False](ci, ai, b0, p, n, n)
            p += 1

    fork_join(sweep, nw)

    def reduce(wid: Int) {imm c_view, mut part, imm n, imm nw, imm npad}:
        var cp = ceildiv(ceildiv(n, nw), 16) * 16
        var j0 = wid * cp
        var j1 = min(j0 + cp, n)
        if j1 <= j0:
            return
        var out = c_view.addr(0, 0)

        def add[width: Int](j: Int) {mut part, imm out, imm j0, imm nw, imm npad}:
            var s = part.unsafe_load[width=width](offset=j0 + j)
            for w in range(1, nw):
                s += part.unsafe_load[width=width](offset=w * npad + j0 + j)
            out.unsafe_store(offset=j0 + j, val=s.cast[dtype]())
        vectorize[NELTS](j1 - j0, add)

    fork_join(reduce, nw)
    scratch.release()


def decode_gemv[
    dtype: DType, //, KU: Int = 8, FAST: Bool = False
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype]):
    """J-parallel GEMV optimized for decode (small M, large K x N).

    Each worker owns a disjoint column chunk of C and sweeps all K rows in
    L1d-resident sub-blocks (16 KiB when the worker chunk exceeds 24 KiB) so
    C stays L1-hot across K and B streams past once with no reduction.

    When the compute dtype differs from storage (bf16, or f16 without native
    avx512fp16), the accumulator rows live in a compute-dtype staging buffer:
    accumulating straight into a narrow C would round the partial sum every KU
    steps. B still streams at storage width (half the bytes of f32) and
    widens in registers; each C row is narrowed once when its K-sweep
    finishes."""
    comptime assert KU > 0, "KU must be positive"
    comptime assert dtype.is_floating_point(), "GEMV requires floating-point dtype"
    comptime CDT = compute_dtype[dtype, FAST]()
    comptime NELTS = simd_width_of[CDT]()
    comptime C_ELEM = size_of[Scalar[CDT]]()

    var c_view = c.noalias_view()
    var a_view = a.noalias_view()
    var b_view = b.noalias_view()
    var m = a_view.rows
    var n = c_view.cols
    var k = a_view.cols
    var nw = num_physical_cores()

    # Whole-row K split while B fits in L3 (see _gemv_ksplit), with
    # at least one KU block of rows per worker. Narrow 16-bit B (N = 256)
    # stays on the column split: each worker's columns already sit in its L2
    # there, and the second fork and the reduce cost more than the K split
    # saves. Only while the pool is warm: a call that follows a 20 ms pause
    # (cold) lost 0.85-0.94x on the K split (decode f32 0.87, bf16 0.85).
    # Under 2^19 the dispatcher only sends one row here once it has seen a
    # warm pool, so it is not asked again.
    comptime if dtype == DType.float32 or dtype == DType.float64:
        # A wide N with a B of a few MB: one fork and no partial rows
        # (Granite Rapids VM, 4 cores, f64 1x8000x46 2.6x, f32 1x4000x92
        # 1.6x; level or behind the K split past 2^19).
        if m == 1 and n >= 2000 and n * k < (3 << 17):
            gemv_cols_gemm(c, a, b)
            return
    var l3 = l3_cache_size()
    # Granite Rapids (AMX-FP16 builds): the cpuid L3 is the whole socket's
    # (528 MB on the 4-core GNR VM), but a 4-core guest keeps only about
    # 64 MB of B resident, and past that B streams at DRAM speed (~40 GB/s).
    # From 64 to 160 MB of 32/64-bit B the column split with software
    # prefetch ran 1.05-1.28x the K split (f32 decode 1x11008x2048, 90 MB,
    # 1.17-1.25; f64 1x4096x4096 1.11); from 192 MB on the K split's long
    # sequential streams were level or ahead again (f64 1x16384x1900 0.87 on
    # the column split). Rows under 32 KB leave each core's columns too
    # short to stream and stay on the K split (f32 1x1500x17000 1.5x,
    # 1x768x34000 1.2-1.7x, f64 1x3000x4500 1.19x). 16-bit B kept the K
    # split (column split 0.75-1.0).
    var col_split_band = False
    comptime if size_of[Scalar[dtype]]() >= 4:
        var b_bytes = k * n * size_of[Scalar[dtype]]()
        col_split_band = (
            b_bytes > (64 << 20) and b_bytes <= (160 << 20)
            and n * size_of[Scalar[dtype]]() >= 32768
            and amx_fp16_usable()
        )
    if (
        m == 1
        and nw > 1
        and k >= KU * nw
        and n >= (512 if size_of[Scalar[dtype]]() < 4 else 128)
        and l3 > 0
        and k * n * size_of[Scalar[dtype]]() <= l3
        and not col_split_band
        and (k * n < (1 << 19) or pool_is_warm())
    ):
        _gemv_ksplit[KU=KU, FAST=FAST](c, a, b, nw)
        return

    # min size-1 alloc when storage == compute (C accumulated in place).
    var stage_len = 1
    comptime if CDT != dtype:
        stage_len = m * n
    var c_stage = unsafe_alloc[Scalar[CDT]](stage_len)

    comptime if CDT != dtype:
        unsafe_memset_zero(c_stage, m * n)
    else:
        unsafe_memset_zero(c_view.ptr, m * n)

    def worker(wid: Int) {imm c_view, imm a_view, imm b_view, mut c_stage, imm m, imm n, imm k, imm nw}:
        # Whole 64-byte lines of B per worker: with N not a multiple of the
        # worker count (N = 700 on 4 cores is 175 columns each) every chunk
        # started mid-line and ended in a scalar tail run on each K step.
        comptime LINE = 64 // size_of[Scalar[dtype]]()
        var cols_per = ceildiv(ceildiv(n, nw), LINE) * LINE
        var j0 = wid * cols_per
        var j1 = min(j0 + cols_per, n)
        var chunk = j1 - j0
        if chunk <= 0:
            return

        var blk = (16384 // C_ELEM) if (chunk * C_ELEM > 24576) else chunk
        var k_main = (k // KU) * KU

        for i in range(m):
            var ai = a_view.row(i)
            var jb = j0
            while jb < j1:
                var sub = min(blk, j1 - jb)
                var b_col = b_view.addr(0, jb)
                var p = 0

                comptime if CDT != dtype:
                    var ci = c_stage + i * n + jb
                    while p < k_main:
                        _decode_fma_chunk[dtype=dtype, KU=KU, NELTS=NELTS, PF=True](ci, ai, b_col, p, n, sub)
                        p += KU
                    while p < k:
                        _decode_fma_chunk[dtype=dtype, KU=1, NELTS=NELTS, PF=True](ci, ai, b_col, p, n, sub)
                        p += 1
                    _cast_chunk[dtype, CDT, NELTS](c_view.addr(i, jb), ci, sub)
                else:
                    var ci = c_view.addr(i, jb)
                    while p < k_main:
                        _decode_fma_chunk[dtype=dtype, KU=KU, NELTS=NELTS, PF=True](ci, ai, b_col, p, n, sub)
                        p += KU
                    while p < k:
                        _decode_fma_chunk[dtype=dtype, KU=1, NELTS=NELTS, PF=True](ci, ai, b_col, p, n, sub)
                        p += 1
                jb += sub

    fork_join(worker, nw)
    c_stage.unsafe_free()
