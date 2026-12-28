"""Few rows of A over a large B, for f16 and bf16 (AVX-512).

The walk of matmul/rowstream.mojo for the two dtypes that compute in f32. With
few rows each element of B feeds only that many multiply-adds, so the call runs
at the speed B arrives, and B arrives fastest in the order it is stored: the
kernels before this one read it in column strips a few vectors wide and
hundreds of rows deep.

B is taken 24 rows at a time and widened as the tile loads it, A 24 columns at
a time into a buffer in the L1. C stays in f32 in a block of columns that fits
the L2 until all of K is in. One core does the columns block by block. On several
K is split: each core adds up its own C, and the cores then sum those, a band of
columns each.
"""

from matmul.cpu_cache import physical_cores
from matmul.fork_join import fork_join
from matmul.matrix import Matrix
from matmul.workspace import Scratch
from std.math import ceildiv
from std.memory import stack_allocation
from std.sys.intrinsics import (
    PrefetchOptions,
    masked_load,
    masked_store,
    prefetch,
)

comptime _F32 = DType.float32
comptime _Vec = SIMD[_F32, 16]
comptime _Out = Pointer[Float32, MutUntrackedOrigin]
comptime _In[dtype: DType] = Pointer[Scalar[dtype], ImmUntrackedOrigin]

# Rows of one tile, and rows of B read side by side. 48 were level or slower on
# 120 of 135 random shapes.
comptime _MR = 9
comptime _KC = 24
# How many elements ahead B is fetched, and the bytes of C per block of columns.
comptime _AHEAD = 256
comptime _C_BLOCK_BYTES = 262144


@always_inline
def _mask(count: Int) -> SIMD[DType.bool, 16]:
    var lane = SIMD[DType.int32, 16]()
    comptime for e in range(16):
        lane[e] = Int32(e)
    return lane.lt(SIMD[DType.int32, 16](Int32(count)))


@no_inline
def _tile[
    dtype: DType, R: Int, V: Int, MASK: Bool, ACC: Bool, PREFETCH: Bool
](c: _Out, ldc: Int, a: _Out, b: _In[dtype], ldb: Int, k: Int, tail: Int, ahead: Int):
    """R rows by V vectors of C over `k` rows of B. `a` holds the R elements of A
    for one row of B after the other. Under MASK the last vector of B has `tail`
    columns; C has room for whole vectors."""
    var mask = _mask(tail)
    var acc = Array[_Vec, R * V](fill=_Vec(0))
    comptime if ACC:
        comptime for r in range(R):
            comptime for v in range(V):
                acc[r * V + v] = (c + (r * ldc + v * 16)).unsafe_load[width=16]()
    var ap = a
    var bp = b
    for _ in range(k):
        var bv = Array[_Vec, V](uninitialized=True)
        comptime for v in range(V):
            comptime if MASK and v == V - 1:
                bv[v] = masked_load[16](bp + v * 16, mask, SIMD[dtype, 16](0)).cast[_F32]()
            else:
                bv[v] = (bp + v * 16).unsafe_load[width=16]().cast[_F32]()
            comptime if PREFETCH and v % 2 == 0:
                prefetch[PrefetchOptions().for_read().high_locality().to_data_cache()](bp + v * 16 + ahead)
        comptime for r in range(R):
            var x = _Vec((ap + r)[unsafe_offset=0])
            comptime for v in range(V):
                acc[r * V + v] = x.fma(bv[v], acc[r * V + v])
        ap = ap + R
        bp = bp + ldb
    comptime for r in range(R):
        comptime for v in range(V):
            (c + (r * ldc + v * 16)).unsafe_store(acc[r * V + v])


@no_inline
def _strip[
    dtype: DType, R: Int, ACC: Bool, PREFETCH: Bool
](c: _Out, ldc: Int, a: _Out, b: _In[dtype], ldb: Int, n: Int, k: Int, ahead: Int):
    """R rows of C over `n` columns."""
    # Near the end of the columns the lines ahead are the first ones of the next
    # group of rows.
    var wrap = ahead + k * ldb - n
    # 31 registers for C, B and one element of A.
    comptime V = min(8, 31 // (R + 1))
    var j = 0
    while j + V * 16 <= n:
        _tile[dtype, R, V, False, ACC, PREFETCH](c + j, ldc, a, b + j, ldb, k, 16, ahead if j + ahead < n else wrap)
        j += V * 16
    if j == n:
        return
    var vecs = ceildiv(n - j, 16)
    var tail = n - j - (vecs - 1) * 16
    comptime for v in range(1, V + 1):
        if vecs == v:
            _tile[dtype, R, v, True, ACC, PREFETCH](c + j, ldc, a, b + j, ldb, k, tail, wrap)


def _slice[
    dtype: DType
](
    c: _Out, ldc: Int, a: _In[dtype], lda: Int, b: _In[dtype], ldb: Int,
    m: Int, n: Int, k: Int,
):
    """C = A * B in f32 for one core."""
    var blocks = ceildiv(m, _MR)
    var ap = _Out(unsafe_from_address=Int(stack_allocation[_MR * (_KC + _KC // 2), Float32, alignment=64]()))
    var p0 = 0
    while p0 < k:
        # A short rest joins the last group.
        var kc = _KC if k - p0 >= _KC + _KC // 2 else k - p0
        for x in range(blocks):
            var i = x * m // blocks
            var rows = (x + 1) * m // blocks - i
            for r in range(rows):
                var s = a + ((i + r) * lda + p0)
                for p in range(kc):
                    (ap + (p * rows + r))[unsafe_offset=0] = (s + p)[unsafe_offset=0].cast[_F32]()
            comptime for r in range(1, _MR + 1):
                if rows == r:
                    # The first block brings B in, so it alone fetches ahead.
                    if x == 0:
                        if p0 == 0:
                            _strip[dtype, r, False, True](c + i * ldc, ldc, ap, b + p0 * ldb, ldb, n, kc, _AHEAD)
                        else:
                            _strip[dtype, r, True, True](c + i * ldc, ldc, ap, b + p0 * ldb, ldb, n, kc, _AHEAD)
                    elif p0 == 0:
                        _strip[dtype, r, False, False](c + i * ldc, ldc, ap, b + p0 * ldb, ldb, n, kc, 0)
                    else:
                        _strip[dtype, r, True, False](c + i * ldc, ldc, ap, b + p0 * ldb, ldb, n, kc, 0)
        p0 += kc


@always_inline
def _narrow[dtype: DType](c: Pointer[Scalar[dtype], MutUntrackedOrigin], s: _Out, n: Int):
    var j = 0
    while j + 16 <= n:
        (c + j).unsafe_store((s + j).unsafe_load[width=16]().cast[dtype]())
        j += 16
    if j < n:
        masked_store[16]((s + j).unsafe_load[width=16]().cast[dtype](), c + j, _mask(n - j))


def wide_stream_gemm[
    dtype: DType
](
    mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype], workers: Int
):
    """C = A * B with K split over up to `workers` threads. K is at least 1."""
    var m = a.rows
    var n = c.cols
    var k = a.cols
    var ap = _In[dtype](unsafe_from_address=Int(a.data.unsafe_ptr()))
    var bp = _In[dtype](unsafe_from_address=Int(b.data.unsafe_ptr()))
    var cp = Pointer[Scalar[dtype], MutUntrackedOrigin](unsafe_from_address=Int(c.data.unsafe_ptr()))
    if m == 0 or n == 0:
        return
    var vecs = ceildiv(n, 16)
    # Columns of C per block, in whole tiles.
    var step = min(vecs * 16, max(128, _C_BLOCK_BYTES // (4 * m) // 128 * 128))
    var units = ceildiv(k, 8)
    var nw = max(1, min(workers, units))
    if nw == 1:
        # A gap between the rows keeps them off the same L1 sets.
        var ldc = step + 16
        var scratch = Scratch(m * ldc * 4)
        var sp = scratch.ptr.unsafe_bitcast[Float32]()
        for j in range(0, n, step):
            var w = min(step, n - j)
            _slice[dtype](sp, ldc, ap, k, bp + j, n, m, w, k)
            for i in range(m):
                _narrow[dtype](cp + (i * n + j), sp + i * ldc, w)
        scratch.release()
        return

    var ldp = vecs * 16 + 16
    # A page and a line between the parts keep them off the same L1 sets.
    var per = m * ldp + 1024 + 16
    var scratch = Scratch(nw * per * 4)
    var sp = scratch.ptr.unsafe_bitcast[Float32]()

    def part(w: Int) {imm}:
        var k0 = w * units // nw * 8
        var k1 = min(k, (w + 1) * units // nw * 8)
        for j in range(0, n, step):
            _slice[dtype](
                sp + (w * per + j), ldp, ap + k0, k, bp + (k0 * n + j), n,
                m, min(step, n - j), k1 - k0,
            )

    fork_join(part, nw)
    # One core adds up a small C faster than a second fork can start.
    var adders = nw if nw * m * vecs >= 1024 else 1

    def add(w: Int) {imm}:
        var j0 = w * vecs // adders * 16
        var j1 = min(n, (w + 1) * vecs // adders * 16)
        for i in range(m):
            var at = sp + i * ldp
            for j in range(j0, j1, 16):
                var x = (at + j).unsafe_load[width=16]()
                for q in range(1, nw):
                    x += (at + (q * per + j)).unsafe_load[width=16]()
                if j + 16 <= n:
                    (cp + (i * n + j)).unsafe_store(x.cast[dtype]())
                else:
                    masked_store[16](x.cast[dtype](), cp + (i * n + j), _mask(n - j))

    if adders == 1:
        add(0)
    else:
        fork_join(add, adders)
    scratch.release()


def wide_stream_ok[dtype: DType](m: Int, n: Int, k: Int, cores: Int) -> Bool:
    """The shapes for this kernel on one core and on four; other counts are
    unmeasured. Emerald Rapids, 110 random shapes of 2 to 12 rows and 135 of up
    to 40, in turns with the routes before it, set the limits. On 104 new shapes
    inside them, separate processes, loops: f16 1.45x on one core (8x11026x1879
    3.7x) and 1.42x on four, bf16 1.30x and 1.31x. About the same right after an
    f32 product and with calls 4 ms apart (78 shapes).

    Out: a smaller B, most of which stays in the L2 (of all four cores), where the
    other kernels read it as fast (3x145x504 0.9x), and narrow C, whose rows are over
    before the prefetchers follow them (12x192x11706 0.76x). bf16 with more rows
    is ahead on tiles (9x5551x252 0.86x), on four cores already 5 rows over a B
    under 40 MB (5x3904x4320 0.9x). On four cores a wide C over a short K, whose
    parts cost more to add up than the split of K saves (f16 5x100000x32 0.41x,
    8x33000x112 0.73x, 9x15000x250 0.90x, bf16 3x8000x420 0.79x)."""
    # B in KB.
    var kb = n * k >> 9
    if m < 2 or m > 20 or n < 128 or kb < 560:
        return False
    comptime if dtype == DType.float16:
        if cores == 1:
            if m <= 5 and n >= 1500:
                return True
            if m <= 4:
                return kb >= 1100
            return m <= 12 and kb >= 1430 and n >= (240 if m < 10 else 700)
        if cores != 4 or n > (64 if m <= 3 else (32 if m <= 5 else 20)) * k:
            return False
        if m <= 5:
            return kb >= 5000
        if m <= 12:
            return kb >= (7000 if m < 10 else 10000)
        return kb >= 40000 and n >= 2400
    else:
        if cores == 1:
            if m == 2 and n >= 1000:
                return kb >= 1430
            if m <= 3:
                return kb >= 3000
            if m == 4:
                return kb >= 2900 and n >= 700
            return kb >= (2900 if m == 5 else 5600) and m <= 6 and n >= 1500
        if cores != 4 or n > (32 if m == 2 else (16 if m == 3 else 12)) * k:
            return False
        if m <= 4:
            # The smallest B that pays also depends on N (3x1000x3600 1.5x, 3x600x6000
            # 0.87x, 3x2500x1400 0.92x, 4x3000x1100 0.73x).
            if n >= 800 and n < 1300:
                return kb >= 6500
            return n >= (128 if m == 2 else 500) and kb >= (7500 if m == 2 else (9000 if m == 3 else 12000))
        return kb >= 40000 and m <= 6 and n >= 800
