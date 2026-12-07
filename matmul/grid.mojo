"""The GEMM kernel: one register-tile micro-kernel run over a 2D grid of C tiles.

C is cut into MR-row blocks and columns of up to MAX_NV SIMD vectors. The
columns are balanced: N is cut into SIMD vectors and those are dealt evenly to
the fewest columns that hold them, so every tile carries the same work to
within one vector. Each worker owns a contiguous run of that grid in
column-major order, so any shape splits evenly across the cores: a wide C
splits by columns, a thin one by rows.

The K dimension is cut into panels of `kc` steps. Inside a panel a worker
takes its columns a slab at a time: up to `slab` columns that it owns over the
same rows. It reads the slab's part of B where it is, or copies it into a
dense buffer of its own, and one call then runs the micro-kernel on every tile
of the slab.

The `Grid` plan carries the numbers that differ between shapes. A deep panel
with a one-column slab is the classic packed GEMM, a shallow panel read in
place is a streaming GEMV, and both are the same loop. A B streamed past a
few rows of C is read one tile ahead in each row, which measured up to twice
as fast as leaving 32 open rows to the hardware prefetchers.

The arithmetic runs in the compute dtype. bf16 is stored narrower than it is
computed, so each worker widens the rows of A it reads into a buffer of its
own and accumulates C wide, rounding every slab once when it is complete.
"""

from matmul.matrix import Tile, compute_dtype
from std.algorithm.functional import parallelize
from std.collections import InlineArray
from std.math import ceildiv, iota
from std.memory.unsafe_pointer import alloc
from std.sys import simd_width_of, size_of
from std.sys.intrinsics import masked_load, masked_store, prefetch, PrefetchOptions

# The register tile is up to MR rows by MAX_NV SIMD vectors. 6 x 4 is 24
# accumulators, and the K-sweep keeps 8 B vectors live beside them, which
# fills the 32 AVX-512 registers exactly.
comptime MR = 6
comptime MAX_NV = 4


@fieldwise_init
struct Grid(ImplicitlyCopyable, Movable):
    """How to run the grid kernel on one shape."""

    var workers: Int
    var kc: Int  # K-panel depth, in K-steps
    var slab: Int  # columns swept by one call, and copied together
    var pack_b: Bool  # copy B into dense slabs (False reads B in place)
    var stream: Bool  # read each row of B one tile ahead of its use


@fieldwise_init
struct Columns(ImplicitlyCopyable, Movable):
    """The balanced split of N's SIMD vectors into columns. Every column is
    `base` vectors wide and the first `wider` of them carry one more."""

    var base: Int
    var wider: Int

    @always_inline
    def first(self, col: Int) -> Int:
        """The first vector of column `col`."""
        return col * self.base + min(col, self.wider)


@always_inline
def _first[width: Int](count: Int) -> SIMD[DType.bool, width]:
    """A mask over the first `count` of `width` lanes: every lane when `count`
    is `width` or more. A masked load or store touches only those lanes, so a
    ragged matrix edge needs no scalar loop."""
    return iota[DType.int64, width]().lt(SIMD[DType.int64, width](count))


struct RegisterTile[dtype: DType, R: Int, NV: Int, NELTS: Int](Copyable):
    """An R x (NV * NELTS) block of C held in SIMD registers."""

    var acc: InlineArray[SIMD[Self.dtype, Self.NELTS], Self.R * Self.NV]

    @always_inline
    def __init__(out self):
        self.acc = InlineArray[SIMD[Self.dtype, Self.NELTS], Self.R * Self.NV](
            fill=SIMD[Self.dtype, Self.NELTS](0)
        )

    @always_inline
    def update[
        bdtype: DType, a_org: Origin, b_org: Origin
    ](
        mut self,
        a: Tile[Self.dtype, a_org],
        b: Tile[bdtype, b_org],
        p: Int,
        ahead: Bool,
    ):
        """One K-step: tile += A[:, p] (x) B[p, :]. `ahead` also fetches the
        same row of the next tile, one cache line at a time."""
        comptime LINE = 64 // size_of[Scalar[bdtype]]()
        var b_row = b.row(p)
        if ahead:
            comptime for i in range((Self.NV * Self.NELTS + LINE - 1) // LINE):
                prefetch[PrefetchOptions().for_read().high_locality().to_data_cache()](
                    b_row + Self.NV * Self.NELTS + i * LINE
                )
        var bv = InlineArray[SIMD[Self.dtype, Self.NELTS], Self.NV](
            uninitialized=True
        )
        comptime for nv in range(Self.NV):
            bv[nv] = b_row.load[width=Self.NELTS](offset=nv * Self.NELTS).cast[
                Self.dtype
            ]()
        comptime for r in range(Self.R):
            var av = SIMD[Self.dtype, Self.NELTS](a.row(r)[p])
            comptime for nv in range(Self.NV):
                self.acc[r * Self.NV + nv] = av.fma(
                    bv[nv], self.acc[r * Self.NV + nv]
                )

    @always_inline
    def load[org: MutOrigin](mut self, c: Tile[Self.dtype, org]):
        """Read the C block. Lanes past `c.cols` (the matrix edge) stay zero."""
        comptime for r in range(Self.R):
            comptime for nv in range(Self.NV):
                self.acc[r * Self.NV + nv] = masked_load[Self.NELTS](
                    c.row(r) + nv * Self.NELTS,
                    _first[Self.NELTS](c.cols - nv * Self.NELTS),
                    SIMD[Self.dtype, Self.NELTS](0),
                )

    @always_inline
    def store[org: MutOrigin](self, c: Tile[Self.dtype, org]):
        """Write the tile back to the C block, up to `c.cols`."""
        comptime for r in range(Self.R):
            comptime for nv in range(Self.NV):
                masked_store[Self.NELTS](
                    self.acc[r * Self.NV + nv],
                    c.row(r) + nv * Self.NELTS,
                    _first[Self.NELTS](c.cols - nv * Self.NELTS),
                )


def microkernel[
    dtype: DType, R: Int, NV: Int, bdtype: DType,
    c_org: MutOrigin, a_org: Origin, b_org: Origin,
](
    c: Tile[dtype, c_org],
    a: Tile[dtype, a_org],
    b: Tile[bdtype, b_org],
    accumulate: Bool,
    ahead: Bool,
):
    """C[R x cols] (+)= A[R x kc] * B[kc x cols], held in registers for the
    whole K-sweep and stored once. `c`, `a` and `b` start at the tile's
    corner. `b` is kc rows deep and must be readable NV vectors wide. `ahead`
    asks for the read-ahead a streamed B needs."""
    comptime NELTS = simd_width_of[dtype]()
    comptime KU = 8 // NV
    comptime for r in range(R):
        prefetch[PrefetchOptions().for_write().high_locality().to_data_cache()](
            c.row(r)
        )
    var tile = RegisterTile[dtype, R, NV, NELTS]()
    if accumulate:
        tile.load(c)
    var p = 0
    while p + KU <= b.rows:
        comptime for ku in range(KU):
            tile.update(a, b, p + ku, ahead)
        p += KU
    while p < b.rows:
        tile.update(a, b, p, ahead)
        p += 1
    tile.store(c)


@no_inline
def _sweep[
    dtype: DType, bdtype: DType, c_org: MutOrigin, a_org: Origin, b_org: Origin
](
    c: Tile[dtype, c_org],
    a: Tile[dtype, a_org],
    b: Tile[bdtype, b_org],
    accumulate: Bool,
    plan: Grid,
):
    """Run the micro-kernel over one slab: the block of C that the columns of
    `b` produce. `c` reaches from the block's corner to the right matrix edge
    and `a` starts on the same row. The slab is cut into tiles of MAX_NV
    vectors by MR rows. A narrower slab ends in a narrower tile, and the last
    `c.rows % MR` rows run a shorter one.

    The loop over tiles stays inside this one out-of-line function. A product
    with a single row has thousands of tiles of a few nanoseconds each, so a
    call per tile costs as much as the arithmetic. Inlined into the loop nest
    instead, the 24 kernels leave it with more live values than registers."""
    comptime NELTS = simd_width_of[dtype]()
    var whole = c.rows - c.rows % MR
    var j = 0
    while j < b.cols:
        var width = min(MAX_NV * NELTS, b.cols - j)
        comptime for NV in range(1, MAX_NV + 1):
            if width == NV * NELTS:
                for i in range(0, whole, MR):
                    microkernel[dtype, MR, NV](
                        c.sub(i, j), a.sub(i, 0), b.sub(0, j), accumulate, plan.stream
                    )
                comptime for R in range(1, MR):
                    if c.rows - whole == R:
                        microkernel[dtype, R, NV](
                            c.sub(whole, j), a.sub(whole, 0), b.sub(0, j), accumulate, plan.stream
                        )
        j += width


@always_inline
def _copy[
    dtype: DType, sdtype: DType, s_org: Origin, d_org: MutOrigin
](src: Tile[sdtype, s_org], dst: Tile[dtype, d_org]):
    """Copy the top-left `dst.rows` x `src.cols` of `src` into `dst`, cast to
    its dtype. `dst` may be wider by less than one SIMD vector, and that
    padding is zeroed. This packs B slabs and converts between a storage
    dtype and its compute dtype."""
    comptime NELTS = simd_width_of[dtype]()
    var wide = src.cols - src.cols % (MAX_NV * NELTS)
    var whole = src.cols - src.cols % NELTS
    for r in range(dst.rows):
        var row = src.row(r)
        var out = dst.row(r)
        prefetch[PrefetchOptions().for_read().high_locality().to_data_cache()](
            src.row(r + 8)
        )
        for j in range(0, wide, MAX_NV * NELTS):
            comptime for nv in range(MAX_NV):
                out.store(
                    offset=j + nv * NELTS,
                    val=row.load[width=NELTS](offset=j + nv * NELTS).cast[dtype](),
                )
        for j in range(wide, whole, NELTS):
            out.store(offset=j, val=row.load[width=NELTS](offset=j).cast[dtype]())
        var tail = masked_load[NELTS](
            row + whole, _first[NELTS](src.cols - whole), SIMD[sdtype, NELTS](0)
        )
        masked_store[NELTS](
            tail.cast[dtype](), out + whole, _first[NELTS](dst.cols - whole)
        )


@fieldwise_init
struct Wide[dtype: DType, c_org: MutOrigin, a_org: Origin](Copyable):
    """The compute-dtype copies one slab of C runs on when the storage dtype
    is narrower (bf16): its part of the wide C and its rows of the worker's
    widened A."""

    var c: UnsafePointer[Scalar[Self.dtype], Self.c_org]
    var a: UnsafePointer[Scalar[Self.dtype], Self.a_org]


@always_inline
def _slab[
    dtype: DType, sdtype: DType, bdtype: DType,
    c_org: MutOrigin, a_org: Origin, b_org: Origin,
    cw_org: MutOrigin, aw_org: Origin,
](
    c: Tile[sdtype, c_org],
    a: Tile[sdtype, a_org],
    b: Tile[bdtype, b_org],
    accumulate: Bool,
    plan: Grid,
    wide: Wide[dtype, cw_org, aw_org],
):
    """One slab of C against one K panel of B. `c` holds the slab's rows and
    `a` starts on the first of them. Both reach to their right matrix edge, so
    the last panel is the one as deep as `a` is wide.

    A storage dtype narrower than the compute dtype runs on its `wide`
    copies, and the wide C is rounded into `c` once, after the last panel."""
    comptime if sdtype == dtype:
        _sweep(c, a, b, accumulate, plan)
    else:
        var acc = Tile(wide.c, c.rows, c.cols, c.stride)
        _sweep(acc, Tile(wide.a, c.rows, b.rows, b.rows), b, accumulate, plan)
        if a.cols == b.rows:
            acc.cols = min(acc.cols, b.cols)
            var done = c.sub(0, 0)
            done.cols = acc.cols
            _copy(acc, done)


def grid_gemm[
    sdtype: DType, c_org: MutOrigin, a_org: Origin, b_org: Origin
](
    c: Tile[sdtype, c_org],
    a: Tile[sdtype, a_org],
    b: Tile[sdtype, b_org],
    plan: Grid,
):
    """C = A * B over the tile grid."""
    comptime dtype = compute_dtype[sdtype]()
    comptime NELTS = simd_width_of[dtype]()
    var blocks = ceildiv(c.rows, MR)
    var nvecs = ceildiv(c.cols, NELTS)
    var ncols = ceildiv(nvecs, MAX_NV)
    var cols = Columns(nvecs // max(ncols, 1), nvecs % max(ncols, 1))
    # The columns that end inside C: all of them, or all but a ragged last one.
    var whole_cols = ncols - (nvecs - c.cols // NELTS)
    var tiles = blocks * ncols
    var slab = min(plan.slab, ncols)
    # Each worker owns one slab of packed B. A storage dtype narrower than the
    # compute dtype adds a slab of widened A per worker and one wide C.
    var b_len = slab * MAX_NV * NELTS * plan.kc
    var a_len = c.rows * plan.kc if sdtype != dtype else 0
    var c_len = c.rows * c.stride if sdtype != dtype else 0
    var slab_len = b_len + a_len
    var slabs = alloc[Scalar[dtype]](plan.workers * slab_len + c_len)

    def worker(w: Int) {read c, read a, read b, read plan, mut slabs, read blocks, read cols, read whole_cols, read tiles, read slab, read b_len, read slab_len}:
        var t0 = w * tiles // plan.workers
        var t1 = (w + 1) * tiles // plan.workers
        var g_end = ceildiv(t1, blocks)
        var full_end = min(t1 // blocks, whole_cols)
        var b_slab = slabs + w * slab_len
        var a_slab = b_slab + b_len
        var c_wide = slabs + plan.workers * slab_len
        # The rows of A this worker reads. A run that stays inside one column
        # reads that column's share of the rows, a longer run reads them all.
        var one_column = t1 - t0 <= blocks - t0 % blocks
        var lo = t0 % blocks * MR if one_column else 0
        var hi = min((t0 % blocks + t1 - t0) * MR, c.rows) if one_column else c.rows
        for pc in range(0, a.cols, plan.kc):
            var kc = min(plan.kc, a.cols - pc)
            comptime if sdtype != dtype:
                var a_src = a.sub(lo, pc)
                a_src.cols = kc
                _copy(a_src, Tile(a_slab, hi - lo, kc, kc))
            var g1 = t0 // blocks
            while g1 < g_end:
                # One slab: the rows of column g0 that fall in the worker's
                # run, and the whole columns after it that share those rows.
                var g0 = g1
                var i0 = max(t0 - g0 * blocks, 0) * MR
                var i1 = min(min(t1 - g0 * blocks, blocks) * MR, c.rows)
                g1 = g0 + 1
                if i0 == 0:
                    g1 = max(g1, min(g0 + slab, full_end))
                var first = cols.first(g0) * NELTS
                var span = cols.first(g1) * NELTS - first
                var c_part = c.sub(i0, first)
                c_part.rows = i1 - i0
                var wide = Wide(c_wide + i0 * c.stride + first, a_slab + (i0 - lo) * kc)
                # A slab that ends inside B can be read where it is. A ragged
                # right edge always goes through the zero-padded copy.
                if not plan.pack_b and first + span <= c.cols:
                    var b_part = Tile(b.row(pc) + first, kc, span, b.stride)
                    _slab(c_part, a.sub(i0, pc), b_part, pc > 0, plan, wide)
                else:
                    var src = b.sub(pc, first)
                    src.cols = min(src.cols, span)
                    _copy(src, Tile(b_slab, kc, span, span))
                    _slab(c_part, a.sub(i0, pc), Tile(b_slab, kc, span, span), pc > 0, plan, wide)

    # One worker runs on the calling thread and skips the thread pool round trip.
    if plan.workers == 1:
        worker(0)
    else:
        parallelize(worker, plan.workers, plan.workers)
    slabs.free()
