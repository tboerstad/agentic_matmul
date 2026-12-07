"""The GEMM kernel: one register-tile micro-kernel run over a 2D grid of C tiles.

C is cut into MR-row blocks and columns of up to MAX_NV SIMD vectors. Each
worker owns a contiguous run of that grid in column-major order, so any shape
splits evenly across the cores: a wide C splits by columns, a thin one by rows.
The K dimension is cut into panels of `kc` steps. Inside a panel a worker
either reads B where it is or copies the columns it is about to sweep into a
dense private slab, then runs the micro-kernel on every tile of those columns.

The `Grid` plan carries the four numbers that differ between shapes. A deep
panel with a one-column slab is the classic packed GEMM, a shallow panel read
in place is a streaming GEMV, and both are the same loop.
"""

from matmul.matrix import Matrix, Tile, compute_dtype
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
    var slab: Int  # columns packed together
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
    ip0: Int,
    ip1: Int,
    accumulate: Bool,
):
    """Run the micro-kernel down row blocks ip0..ip1 of one column. `c` is the
    column from its top to the right matrix edge and `a` is the K-panel of A.
    The block that holds the last `c.rows % MR` rows runs a shorter tile."""
    comptime NELTS = simd_width_of[dtype]()
    var whole = min(ip1, c.rows // MR)
    comptime for NV in range(1, MAX_NV + 1):
        if b.cols == NV * NELTS:
            for ip in range(ip0, whole):
                microkernel[dtype, MR, NV](
                    c.sub(ip * MR, 0), a.sub(ip * MR, 0), b, accumulate
                )
            comptime for R in range(1, MR):
                if ip1 > whole and c.rows % MR == R:
                    microkernel[dtype, R, NV](
                        c.sub(whole * MR, 0), a.sub(whole * MR, 0), b, accumulate
                    )


@always_inline
def _pack_b[
    dtype: DType, bdtype: DType, b_org: Origin, p_org: MutOrigin
](b: Tile[bdtype, b_org], dst: Tile[dtype, p_org]):
    """Copy the top-left `dst.rows` x `b.cols` of `b` into the dense `dst`,
    widened to the compute dtype and zero-padded on the right."""
    comptime NELTS = simd_width_of[dtype]()
    var wide = b.cols - b.cols % (MAX_NV * NELTS)
    var whole = b.cols - b.cols % NELTS
    for p in range(dst.rows):
        var src = b.row(p)
        var out = dst.row(p)
        prefetch[PrefetchOptions().for_read().high_locality().to_data_cache()](
            b.row(p + 8)
        )
        for j in range(0, wide, MAX_NV * NELTS):
            comptime for nv in range(MAX_NV):
                out.store(
                    offset=j + nv * NELTS,
                    val=src.load[width=NELTS](offset=j + nv * NELTS).cast[dtype](),
                )
        for j in range(wide, whole, NELTS):
            out.store(offset=j, val=src.load[width=NELTS](offset=j).cast[dtype]())
        for j in range(whole, b.cols):
            out[j] = src[j].cast[dtype]()
        for j in range(b.cols, dst.cols):
            out[j] = 0


def _grid[
    dtype: DType, bdtype: DType, c_org: MutOrigin, a_org: Origin, b_org: Origin
](
    c: Tile[dtype, c_org],
    a: Tile[dtype, a_org],
    b: Tile[bdtype, b_org],
    plan: Grid,
):
    """C = A * B over the tile grid. C and A are in the compute dtype."""
    comptime NELTS = simd_width_of[dtype]()
    var n = c.cols
    var k = a.cols
    var blocks = ceildiv(c.rows, MR)
    # Columns are balanced: N is cut into `nvecs` SIMD vectors and those are
    # dealt evenly to the fewest columns that hold them, so every tile carries
    # the same work to within one vector.
    var nvecs = ceildiv(n, NELTS)
    var ncols = ceildiv(nvecs, MAX_NV)
    var tiles = blocks * ncols
    var slab = min(plan.slab, ncols)
    var b_len = slab * MAX_NV * NELTS * plan.kc
    var b_buf = alloc[Scalar[dtype]](plan.workers * b_len)

    def worker(w: Int) {read c, read a, read b, read plan, mut b_buf, read n, read k, read blocks, read nvecs, read ncols, read tiles, read slab, read b_len}:
        var t0 = w * tiles // plan.workers
        var t1 = (w + 1) * tiles // plan.workers
        var col_end = ceildiv(t1, blocks)
        for pc in range(0, k, plan.kc):
            var kc = min(plan.kc, k - pc)
            var a_panel = a.sub(0, pc)
            # The packed slab holds vectors packed_v0..packed_v1 of this panel.
            var packed_v0 = 0
            var packed_v1 = 0
            for col in range(t0 // blocks, col_end):
                var v0 = col * nvecs // ncols
                var v1 = (col + 1) * nvecs // ncols
                var width = (v1 - v0) * NELTS
                var c_col = c.sub(0, v0 * NELTS)
                var ip0 = max(t0 - col * blocks, 0)
                var ip1 = min(t1 - col * blocks, blocks)
                # A column that ends inside B can be read where it is. A
                # ragged right edge always goes through the zero-padded pack.
                if not plan.pack_b and v1 * NELTS <= n:
                    _sweep(
                        c_col,
                        a_panel,
                        Tile(b.row(pc) + v0 * NELTS, kc, width, b.stride),
                        ip0,
                        ip1,
                        pc > 0,
                    )
                else:
                    if v0 >= packed_v1:
                        packed_v0 = v0
                        packed_v1 = min(col + slab, col_end) * nvecs // ncols
                        var src = b.sub(pc, v0 * NELTS)
                        src.cols = min(n, packed_v1 * NELTS) - v0 * NELTS
                        _pack_b(
                            src,
                            Tile(
                                b_buf + w * b_len,
                                kc,
                                (packed_v1 - v0) * NELTS,
                                (packed_v1 - v0) * NELTS,
                            ),
                        )
                    _sweep(
                        c_col,
                        a_panel,
                        Tile(
                            b_buf + w * b_len + (v0 - packed_v0) * NELTS,
                            kc,
                            width,
                            (packed_v1 - packed_v0) * NELTS,
                        ),
                        ip0,
                        ip1,
                        pc > 0,
                    )

    parallelize(worker, plan.workers, plan.workers)
    b_buf.free()


def grid_gemm[
    dtype: DType
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype], plan: Grid):
    """C = A * B. A storage dtype narrower than its compute dtype (bf16) has A
    widened once up front and C accumulated wide and rounded once at the end,
    so the kernel only ever widens B."""
    comptime CDT = compute_dtype[dtype]()
    comptime if dtype == CDT:
        _grid(c.view(), a.view(), b.view(), plan)
    else:
        var a_len = a.rows * a.cols
        var c_len = c.rows * c.cols
        var a_wide = alloc[Scalar[CDT]](a_len)
        var c_wide = alloc[Scalar[CDT]](c_len)
        var a_src = a.data.unsafe_ptr()
        for i in range(a_len):
            a_wide[i] = a_src[i].cast[CDT]()
        _grid(
            Tile(c_wide, c.rows, c.cols, c.cols),
            Tile(a_wide, a.rows, a.cols, a.cols),
            b.view(),
            plan,
        )
        var c_dst = c.data.unsafe_ptr()
        for i in range(c_len):
            c_dst[i] = c_wide[i].cast[dtype]()
        a_wide.free()
        c_wide.free()
