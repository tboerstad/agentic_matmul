"""Shallow K over a big C (f32 and f64, AVX-512): C written in row order.

The other routes walk each column tile down all the rows, so the core visits C
three or four vectors per row, on a new page every time. That is fine while C
sits in the caches. Coming from memory, the hardware prefetchers see no stream
in it, and each page costs a TLB miss for a few lines.

Here N is cut into blocks of columns. The block's part of B is copied tile by
tile so that it fits in the L2, and every row block of 9 sweeps across the whole
column block before the next one starts. The core then writes nine long runs,
which the prefetchers follow. The copy is read once per 9 rows
of A and pays for itself from a few dozen rows.

The tiles are the pointer-walking ones of walktile.mojo.
"""

from matmul.cpu_cache import l2_cache_size, physical_cores
from matmul.fork_join import fork_join
from matmul.matrix import Matrix
from matmul.walktile import WalkPtr, walk_block
from matmul.workspace import Scratch
from std.atomic import Atomic
from std.math import ceildiv
from std.sys import num_physical_cores, simd_width_of, size_of


comptime _MR = 9
comptime _NV = 3
# Rows a task has at least, so that copying B stays a small part of it.
comptime _TASK_ROWS = 48


def _row_order_serial_ok[dtype: DType](m: Int, n: Int, k: Int) -> Bool:
    """What one core takes besides the older ranges: a tall C from about half the
    L2 (0.7 MB, 1 MB in f32), and in f64 also a wide one from 80 rows. The
    column routes come back to every row of C once per tile. Granite Rapids,
    separate processes in a loop, 190 random shapes per type around these limits:
    1.02-1.19x in f64 and 1.05-1.19x in f32 with 150-1000 columns, lowest reading
    0.95x. Fewer rows, and f32 with K past 66 (48 from 1600 columns) or more than
    2000 columns, came out level or behind (897x3434x30 0.96x). Emerald Rapids is
    unmeasured."""
    var c_bytes = m * n * size_of[Scalar[dtype]]()
    comptime if dtype == DType.float64:
        return (m >= 450 and n >= 150 and 12 <= k <= 240 and c_bytes >= (700 << 10)) or (
            m >= 80 and n >= 2800 and 12 <= k <= 130
        )
    else:
        return (
            m >= 650 and 240 <= n <= 2000 and 14 <= k <= (66 if n <= 1600 else 48)
            and c_bytes >= (1 << 20)
        )


def row_order_ok[dtype: DType](m: Int, n: Int, k: Int) -> Bool:
    """The f32 and f64 shapes `row_order_gemm` takes: a C of at least 4 MB, 40 or
    more rows and K of 10-256, and on one core `_row_order_serial_ok`.

    A C that no cache holds from call to call, on a Granite Rapids VM, separate
    processes in a loop, random shapes: 4 cores with a C of 90-260 MB, f64 with
    K of 14-100 1.30x on average and f32 with K of 16-50 1.26x (5000x5000x20
    f64 2.0x, 4771x2741x28 on one core 2.6x). One core with a C of 12-200 MB,
    f64 with K of 10-120 1.10x, f32 with K of 10-30 1.05x. On 4 cores f32 with
    K past 60 lost (5112x7064x78 0.61x), and so did many shapes with a C under
    64 MB (1500x8000x24 0.90x, 6000x2000x16 0.85x).

    The other ranges are older. They were measured with shorter runs, on an
    Emerald Rapids VM (4 cores, 2 MB of L2 each) against the other routes in one
    process, on about 200 random shapes, each with the caches evicted before
    every call and in a plain loop (time of the other route over this one,
    evicted / loop).

    One core, geomean over fresh shapes inside the gate: f64 1.82x / 1.25x,
    f32 1.47x / 1.07x, lowest reading 0.98x. Narrower N gives the prefetchers
    short runs and came out level or behind (f64 1662x600x30 0.94x / 0.97x, 1.07x
    on Granite Rapids with B copied tile by tile,
    f32 897x3434x30 0.97x / 0.95x), except for a tall f64 C.

    Up to 4 cores, f64 with K up to 80 gains in two bands (separate processes,
    in a loop): a wide N over at most 300 rows, 0.96-1.57x with a median of
    1.12x, and a tall C with N of 1400-3500, 1.0-2.7x (4530x2551x21 2.66x,
    5739x2620x42 1.85x). What bounds them: a tall C with a narrow N or a short
    K broke even (6264x1317x35 0.92-0.95x, 3824x1459x32 0.9-1.1x), K past
    100 came out level or behind on a wide N (266x10757x117 0.88-0.96x), a wide
    C under 8 MB stays in the caches from call to call (57x11103x143
    0.89-0.93x), and the middle shapes lose (1000x3000x58 0.93x, 207x6728x46
    0.90x). f32 kept the other routes, 0.90-1.03x on a wide N and 0.88-0.93x
    on a tall C (3888x3462x23). More than 4 cores are unmeasured and keep the
    other routes too."""
    if physical_cores() == 1 and _row_order_serial_ok[dtype](m, n, k):
        return True
    if m < 40 or k < 10 or k > 256 or m * n * size_of[Scalar[dtype]]() < (4 << 20):
        return False
    var c_mb = (m * n * size_of[Scalar[dtype]]()) >> 20
    var cores = physical_cores()
    if cores == 1:
        comptime if dtype == DType.float64:
            if c_mb >= 12 and n >= 600 and k <= 120:
                return True
            return k >= 20 and (
                n >= (6000 if k < 32 else 1500)
                or (m >= 3000 and n >= 600 and k >= 40)
            )
        else:
            if c_mb >= 12 and n >= 1000 and k <= 30:
                return True
            return k >= 20 and (
                n >= 8000 or (n >= 4096 and k >= 32) or (n >= 3400 and k >= 64)
            )
    # A C that no cache holds from one call to the next.
    if (
        cores <= 4
        and c_mb >= 90
        and n >= 1000
        and 14 <= k <= (100 if dtype == DType.float64 else 50)
    ):
        return True
    comptime if dtype == DType.float64:
        var c_bytes = m * n * size_of[Scalar[dtype]]()
        return cores <= 4 and 20 <= k <= 80 and (
            (n >= 7500 and m <= 300 and k >= 45 and c_bytes >= (8 << 20))
            or (m >= 2500 and (2000 if k < 40 else 1400) <= n <= 3500)
        )
    else:
        return False


@always_inline
def _block_cols[dtype: DType](k: Int) -> Int:
    """Columns in one block, whole tiles: as many as fit 3/16 of the L2 with K
    rows, which leaves room for A. The prefetchers start anew on every page, so
    a run of 480 columns, one page of f64, hardly got them going (Granite
    Rapids, 5000x5000x20 f64 on one core: 41 GFLOPS, 60 on runs of 2,400).
    Half the L2 lost up to 10% from K = 40 (f64 100x9000x60 0.90x)."""
    comptime TILE = _NV * simd_width_of[dtype]()
    var l2 = l2_cache_size()
    if l2 <= 0:
        l2 = 2 << 20
    var fit = (l2 * 3 // 16) // (k * size_of[Scalar[dtype]]() * TILE)
    return max(2, fit) * TILE


@always_inline
def _copy_tiles[
    dtype: DType
](dst: WalkPtr[dtype], src: WalkPtr[dtype], lds: Int, rows: Int, cols: Int):
    """Copies a block of B tile by tile, the rows of one tile right after each
    other, so that a tile reads one run of memory and not one per row."""
    comptime W = simd_width_of[dtype]()
    comptime TILE = _NV * W
    var d = dst
    var j = 0
    while j + TILE <= cols:
        var s = src + j
        for _ in range(rows):
            comptime for v in range(_NV):
                (d + v * W).unsafe_store((s + v * W).unsafe_load[width=W]())
            d = d + TILE
            s = s + lds
        j += TILE
    if j < cols:
        var s = src + j
        for _ in range(rows):
            for x in range(cols - j):
                d[unsafe_offset=x] = s[unsafe_offset=x]
            d = d + TILE
            s = s + lds


@no_inline
def _sweep_rows[
    dtype: DType
](
    c: WalkPtr[dtype], ldc: Int,
    a: WalkPtr[dtype], lda: Int,
    b: WalkPtr[dtype],
    m: Int, cols: Int, k: Int,
):
    """C = A * B on one block of columns, row block by row block."""
    comptime W = simd_width_of[dtype]()
    comptime TILE = _NV * W
    var blocks = ceildiv(m, _MR)
    var base = m // blocks
    var extra = m - base * blocks
    var i = 0
    for x in range(blocks):
        var rows = base + (1 if x < extra else 0)
        var ct = c + i * ldc
        var at = a + i * lda
        var j = 0
        while j + TILE <= cols:
            walk_block[dtype, _MR, _NV](
                ct + j, ldc, at, lda, b + j * k, TILE, k, rows, W
            )
            j += TILE
        if j < cols:
            var vecs = ceildiv(cols - j, W)
            comptime for v in range(1, _NV + 1):
                if vecs == v:
                    walk_block[dtype, _MR, v](
                        ct + j, ldc, at, lda, b + j * k, TILE, k, rows,
                        cols - j - (v - 1) * W,
                    )
        i += rows


def row_order_gemm[
    dtype: DType
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype]):
    """C = A * B, C written in row order (see the module docstring)."""
    comptime ELEM = size_of[Scalar[dtype]]()
    var cp = WalkPtr[dtype](unsafe_from_address=Int(c.data.unsafe_ptr()))
    var ap = WalkPtr[dtype](unsafe_from_address=Int(a.data.unsafe_ptr()))
    var bp = WalkPtr[dtype](unsafe_from_address=Int(b.data.unsafe_ptr()))
    var m = a.rows
    var n = c.cols
    var k = a.cols
    var nb = _block_cols[dtype](k)
    var cores = num_physical_cores()
    if cores > 1 and m <= 300:
        # Few rows give few bands, and this C is small enough for the caches to
        # hold much of it: narrow blocks were 1.06x faster and leave more tasks
        # (Granite Rapids, f64 95x11100x45 to 290x8000x47).
        nb = min(nb, 60 * simd_width_of[dtype]())
    var col_blocks = ceildiv(n, nb)
    # One task is a band of rows on one column block. About four tasks a core
    # leave room for a core that runs slow, and bands start on whole rows.
    var bands = 1
    if cores > 1:
        bands = max(1, min(m // _TASK_ROWS, ceildiv(4 * cores, col_blocks)))
    var tasks = col_blocks * bands
    var nw = min(cores, tasks)
    var per = ceildiv(nb * k * ELEM + 4096 + 256, 128) * 128
    var scratch = Scratch(128 + nw * per)
    var next = scratch.ptr.unsafe_bitcast[Int64]()
    next[0] = 0
    var next_a = next.unsafe_bitcast[Atomic[Int64]]()
    var copies = scratch.ptr + 128

    def work(wid: Int) {imm cp, imm ap, imm bp, imm copies, imm next_a, imm m, imm n, imm k, imm nb, imm bands, imm tasks, imm per}:
        var copy = (copies + wid * per).unsafe_bitcast[Scalar[dtype]]()
        var held = -1
        while True:
            var t = Int(next_a[].fetch_add(1))
            if t >= tasks:
                break
            var block = t // bands
            var band = t - block * bands
            var j0 = block * nb
            var cols = min(nb, n - j0)
            if block != held:
                _copy_tiles[dtype](copy, bp + j0, n, k, cols)
                held = block
            var i0 = band * m // bands
            var i1 = (band + 1) * m // bands
            _sweep_rows[dtype](
                cp + (i0 * n + j0), n, ap + i0 * k, k, copy, i1 - i0, cols, k
            )

    if nw == 1:
        work(0)
    else:
        fork_join(work, nw)
    scratch.release()
