"""The GEMM kernel: one register-tile micro-kernel run over a 2D grid of C tiles.

C is cut into MR-row blocks and columns of up to MAX_NV SIMD vectors. The
columns are balanced: N is cut into SIMD vectors and those are dealt evenly to
the fewest columns that hold them, so every tile carries the same work to
within one vector. Each worker owns a contiguous run of that grid in
column-major order, so any shape splits evenly across the cores: a wide C
splits by columns, a thin one by rows.
The K dimension is cut into panels of `kc` steps. Inside a panel a worker
either reads B where it is or copies the columns it is about to sweep into a
dense private slab, then runs the micro-kernel on every tile of those columns.

The `Grid` plan carries the numbers that differ between shapes. A deep panel
with a one-column slab is the classic packed GEMM, a shallow panel read in
place is a streaming GEMV, and both are the same loop.

The arithmetic runs in the compute dtype. bf16 is stored narrower than it is
computed, so each worker widens the rows of A it reads into a slab of its own
and accumulates C wide, rounding every column once when it is complete.
"""

from matmul.matrix import Tile, compute_dtype
from std.algorithm.functional import parallelize
from std.collections import InlineArray
from std.math import ceildiv
from std.memory.unsafe_pointer import alloc
from std.sys import simd_width_of
from std.sys.intrinsics import prefetch, PrefetchOptions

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
    var slab: Int  # columns of B copied and swept together
    var pack_b: Bool  # copy B into dense slabs (False reads B in place)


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
    ](mut self, a: Tile[Self.dtype, a_org], b: Tile[bdtype, b_org], p: Int):
        """One K-step: tile += A[:, p] (x) B[p, :]."""
        var b_row = b.row(p)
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
            var row = c.row(r)
            comptime for nv in range(Self.NV):
                var j = nv * Self.NELTS
                if j + Self.NELTS <= c.cols:
                    self.acc[r * Self.NV + nv] = row.load[width=Self.NELTS](
                        offset=j
                    )
                else:
                    for e in range(j, c.cols):
                        self.acc[r * Self.NV + nv][e - j] = row[e]

    @always_inline
    def store[org: MutOrigin](self, c: Tile[Self.dtype, org]):
        """Write the tile back to the C block, up to `c.cols`."""
        comptime for r in range(Self.R):
            var row = c.row(r)
            comptime for nv in range(Self.NV):
                var j = nv * Self.NELTS
                if j + Self.NELTS <= c.cols:
                    row.store(offset=j, val=self.acc[r * Self.NV + nv])
                else:
                    for e in range(j, c.cols):
                        row[e] = self.acc[r * Self.NV + nv][e - j]


def microkernel[
    dtype: DType, R: Int, NV: Int, bdtype: DType,
    c_org: MutOrigin, a_org: Origin, b_org: Origin,
](
    c: Tile[dtype, c_org],
    a: Tile[dtype, a_org],
    b: Tile[bdtype, b_org],
    accumulate: Bool,
):
    """C[R x cols] (+)= A[R x kc] * B[kc x cols], held in registers for the
    whole K-sweep and stored once. `c` and `a` start at the tile's corner; `b`
    is exactly kc rows by NV vectors and must be readable that wide."""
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
            tile.update(a, b, p + ku)
        p += KU
    while p < b.rows:
        tile.update(a, b, p)
        p += 1
    tile.store(c)


@always_inline
def _sweep[
    dtype: DType, bdtype: DType, c_org: MutOrigin, a_org: Origin, b_org: Origin
](
    c: Tile[dtype, c_org],
    a: Tile[dtype, a_org],
    b: Tile[bdtype, b_org],
    accumulate: Bool,
):
    """Run the micro-kernel down one column of C, MR rows at a time. `c`
    reaches from its corner to the right matrix edge and `a` starts on the
    same row. The last `c.rows % MR` rows run a shorter tile."""
    comptime NELTS = simd_width_of[dtype]()
    var whole = c.rows - c.rows % MR
    comptime for NV in range(1, MAX_NV + 1):
        if b.cols == NV * NELTS:
            for i in range(0, whole, MR):
                microkernel[dtype, MR, NV](c.sub(i, 0), a.sub(i, 0), b, accumulate)
            comptime for R in range(1, MR):
                if c.rows - whole == R:
                    microkernel[dtype, R, NV](
                        c.sub(whole, 0), a.sub(whole, 0), b, accumulate
                    )


@always_inline
def _copy[
    dtype: DType, sdtype: DType, s_org: Origin, d_org: MutOrigin
](src: Tile[sdtype, s_org], dst: Tile[dtype, d_org]):
    """Copy the top-left `dst.rows` x `src.cols` of `src` into `dst`, cast to
    its dtype and zero-padded on the right. This packs B slabs and converts
    between a storage dtype and its compute dtype."""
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
        for j in range(whole, src.cols):
            out[j] = row[j].cast[dtype]()
        for j in range(src.cols, dst.cols):
            out[j] = 0


@always_inline
def _column[
    dtype: DType, sdtype: DType, bdtype: DType,
    c_org: MutOrigin, a_org: Origin, b_org: Origin,
    cw_org: MutOrigin, aw_org: Origin,
](
    c: Tile[sdtype, c_org],
    a: Tile[sdtype, a_org],
    b: Tile[bdtype, b_org],
    accumulate: Bool,
    c_wide: UnsafePointer[Scalar[dtype], cw_org],
    a_wide: UnsafePointer[Scalar[dtype], aw_org],
):
    """One column of C against one K panel of B. `c` holds the column's rows
    and `a` starts on the first of them. Both reach to their right matrix
    edge, so the last panel is the one as deep as `a` is wide.

    A storage dtype narrower than the compute dtype (bf16) runs on wide
    copies: the worker's widened rows of A at `a_wide`, and the wide C at
    `c_wide`, which is rounded into `c` once, after the last panel."""
    comptime if sdtype == dtype:
        _sweep(c, a, b, accumulate)
    else:
        var acc = Tile(c_wide, c.rows, c.cols, c.stride)
        _sweep(acc, Tile(a_wide, c.rows, b.rows, b.rows), b, accumulate)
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
    var tiles = blocks * ncols
    var slab = min(plan.slab, ncols)
    # Each worker owns one slab of packed B. A storage dtype narrower than the
    # compute dtype adds a slab of widened A per worker and one wide C.
    var b_len = slab * MAX_NV * NELTS * plan.kc
    var a_len = c.rows * plan.kc if sdtype != dtype else 0
    var c_len = c.rows * c.stride if sdtype != dtype else 0
    var slab_len = b_len + a_len
    var slabs = alloc[Scalar[dtype]](plan.workers * slab_len + c_len)

    def worker(w: Int) {read c, read a, read b, read plan, mut slabs, read blocks, read nvecs, read ncols, read tiles, read slab, read b_len, read slab_len}:
        var t0 = w * tiles // plan.workers
        var t1 = (w + 1) * tiles // plan.workers
        var b_slab = slabs + w * slab_len
        var a_slab = b_slab + b_len
        var c_wide = slabs + plan.workers * slab_len
        # The rows of A this worker reads. A run that stays inside one column
        # reads that column's share of the rows, a longer run reads them all.
        var lo = 0
        var hi = c.rows
        if t1 - t0 <= blocks - t0 % blocks:
            lo = t0 % blocks * MR
            hi = min((t0 % blocks + t1 - t0) * MR, c.rows)
        for pc in range(0, a.cols, plan.kc):
            var kc = min(plan.kc, a.cols - pc)
            comptime if sdtype != dtype:
                var a_src = a.sub(lo, pc)
                a_src.cols = kc
                _copy(a_src, Tile(a_slab, hi - lo, kc, kc))
            for g0 in range(t0 // blocks, ceildiv(t1, blocks), slab):
                # One slab: columns g0..g1, which start at vector `first` of B.
                var g1 = min(g0 + slab, ceildiv(t1, blocks))
                var first = g0 * nvecs // ncols
                var span = (g1 * nvecs // ncols - first) * NELTS
                # A slab that ends inside B can be read where it is. A ragged
                # right edge always goes through the zero-padded copy.
                var in_place = not plan.pack_b and first * NELTS + span <= c.cols
                if not in_place:
                    var src = b.sub(pc, first * NELTS)
                    src.cols = min(src.cols, span)
                    _copy(src, Tile(b_slab, kc, span, span))
                for col in range(g0, g1):
                    var v0 = col * nvecs // ncols
                    var width = ((col + 1) * nvecs // ncols - v0) * NELTS
                    # The rows of this column that fall in the worker's run,
                    # and where they sit in the wide copies.
                    var i0 = max(t0 - col * blocks, 0) * MR
                    var i1 = min(min(t1 - col * blocks, blocks) * MR, c.rows)
                    var c_part = c.sub(i0, v0 * NELTS)
                    c_part.rows = i1 - i0
                    var c_acc = c_wide + i0 * c.stride + v0 * NELTS
                    var a_rows = a_slab + (i0 - lo) * kc
                    if in_place:
                        var b_col = Tile(b.row(pc) + v0 * NELTS, kc, width, b.stride)
                        _column(c_part, a.sub(i0, pc), b_col, pc > 0, c_acc, a_rows)
                    else:
                        var b_col = Tile(b_slab + (v0 - first) * NELTS, kc, width, span)
                        _column(c_part, a.sub(i0, pc), b_col, pc > 0, c_acc, a_rows)

    # One worker runs on the calling thread and skips the thread pool round trip.
    if plan.workers == 1:
        worker(0)
    else:
        parallelize(worker, plan.workers, plan.workers)
    slabs.free()
