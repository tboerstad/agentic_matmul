"""The Intel AMX kernel for bf16.

`tdpbf16ps` multiplies a 16x32 bf16 tile by a 32x16 one into a 16x16 f32 tile
in one instruction, about 16 times the flops per cycle of an AVX-512 f32 FMA.

Each worker owns a run of 32-column j-tiles and walks it in groups. Per group
it interleaves B into the pair layout the instruction reads, sized to stay in
L2. Then every 32-row block of A runs each j-tile of the group against a 2x2
grid of accumulator tiles that stay in registers for the whole K sweep, so C
is written once, rounded from f32 to bf16.

A is read where it is, 16 rows by 32 columns per tile load, so M and K must be
multiples of 32. Any N works: a ragged right edge packs zero-padded and its C
store is clipped.
"""

from matmul.matrix import Matrix, Tile
from std.algorithm.functional import parallelize
from std.ffi import external_call
from std.math import ceildiv
from std.memory import stack_allocation
from std.memory.unsafe_pointer import alloc
from std.sys import CompilationTarget
from std.sys.intrinsics import llvm_intrinsic, prefetch, PrefetchOptions


@fieldwise_init
struct Amx(ImplicitlyCopyable, Movable):
    """How to run the AMX kernel on one shape."""

    var workers: Int
    var group: Int  # 32-column j-tiles packed and swept together


def amx_usable() -> Bool:
    """True when this process may use the tile registers. Linux grants them
    per process on request (arch_prctl ARCH_REQ_XCOMP_PERM for XTILEDATA), and
    the request fails on a CPU or kernel without AMX. Asking again changes
    nothing, so the answer needs no cache."""
    comptime if CompilationTarget.has_intel_amx():
        return external_call["syscall", Int](Int(158), Int(0x1023), Int(18)) == 0
    else:
        return False


@always_inline
def tile_zero[t: Int]():
    llvm_intrinsic["llvm.x86.tilezero", NoneType](Int8(t))


@always_inline
def tile_load[
    t: Int, dtype: DType, org: Origin
](p: UnsafePointer[Scalar[dtype], org], stride_bytes: Int):
    """Load tmm{t} with 16 rows of 64 bytes from `p`, `stride_bytes` apart."""
    llvm_intrinsic["llvm.x86.tileloadd64", NoneType](
        Int8(t), p, Int64(stride_bytes)
    )


@always_inline
def tile_store[t: Int, org: MutOrigin](p: UnsafePointer[Float32, org]):
    """Store tmm{t} as 16 dense rows of 16 f32 at `p`."""
    llvm_intrinsic["llvm.x86.tilestored64", NoneType](Int8(t), p, Int64(64))


@always_inline
def tile_dpbf16ps[dst: Int, a: Int, b: Int]():
    """Add the 16x32 bf16 tmm{a} times the 32x16 paired bf16 tmm{b} into the
    16x16 f32 tmm{dst}."""
    llvm_intrinsic["llvm.x86.tdpbf16ps", NoneType](Int8(dst), Int8(a), Int8(b))


@always_inline
def tile_release():
    """Return the tile registers to their initial state."""
    llvm_intrinsic["llvm.x86.tilerelease", NoneType]()


@always_inline
def tile_configure():
    """Set all 8 tiles to 16 rows of 64 bytes.

    Tile configuration is per-thread state, so every worker runs this before
    its first tile op."""
    var cfg = stack_allocation[64, UInt8, alignment=64]()
    for i in range(64):
        cfg[i] = 0
    cfg[0] = 1  # palette 1
    comptime for t in range(8):
        cfg[16 + 2 * t] = 64  # bytes per row
        cfg[48 + t] = 16  # rows
    llvm_intrinsic["llvm.x86.ldtilecfg", NoneType](cfg)


@always_inline
def _pack_pairs[
    dtype: DType, b_org: Origin, p_org: MutOrigin
](b: Tile[dtype, b_org], dst: UnsafePointer[Scalar[dtype], p_org]):
    """Interleave the K x `b.cols` block at `b`'s corner for tdpbf16ps. Its
    16-column panel q becomes K/2 rows of 64 bytes at dst + q * K * 16, and
    row r of a panel holds the pairs (b[2r][j], b[2r+1][j]). Each pair of B
    rows is visited once for the whole block: on a wide B the rows are a page
    or more apart, and one visit per group amortizes that jump. A ragged last
    panel is zero-padded."""
    var panel_len = b.rows * 16
    var whole = b.cols // 16
    var tail = b.cols % 16
    for r in range(b.rows // 2):
        var r0 = b.row(2 * r)
        var r1 = b.row(2 * r + 1)
        prefetch[PrefetchOptions().for_read().high_locality().to_data_cache()](
            b.row(2 * r + 8)
        )
        prefetch[PrefetchOptions().for_read().high_locality().to_data_cache()](
            b.row(2 * r + 9)
        )
        for q in range(whole):
            var lo = r0.load[width=16](offset=16 * q)
            var hi = r1.load[width=16](offset=16 * q)
            (dst + q * panel_len + r * 32).store(lo.interleave(hi))
        if tail > 0:
            var out = dst + whole * panel_len + r * 32
            for j in range(16):
                out[2 * j] = r0[16 * whole + j] if j < tail else 0
                out[2 * j + 1] = r1[16 * whole + j] if j < tail else 0


@always_inline
def _store_c[
    t: Int, dtype: DType, c_org: MutOrigin, s_org: MutOrigin
](c: Tile[dtype, c_org], scratch: UnsafePointer[Float32, s_org]):
    """Round accumulator tile `t` into the 16 x min(16, c.cols) block at `c`'s
    corner. This is the result's only rounding to bf16."""
    tile_store[t](scratch)
    for r in range(16):
        var v = (scratch + r * 16).load[width=16]().cast[dtype]()
        if c.cols >= 16:
            c.row(r).store(v)
        else:
            for j in range(c.cols):
                c.row(r)[j] = v[j]


def amx_gemm[
    dtype: DType
](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype], plan: Amx):
    """C = A * B on the tile registers. Needs bf16, `amx_usable()`, and M and
    K in multiples of 32."""
    comptime assert dtype == DType.bfloat16, "the AMX kernel is bf16 only"
    # Off an AMX target the tile intrinsics cannot be compiled, and `plan`
    # never picks this kernel there.
    comptime if not CompilationTarget.has_intel_amx():
        return
    var cv = c.view()
    var av = a.view()
    var bv = b.view()
    var m = av.rows
    var n = bv.cols
    var k = av.cols
    var j_tiles = ceildiv(n, 32)
    var tile_len = k * 32  # packed elements per j-tile: two 16-column panels
    var b_len = plan.group * tile_len
    var b_buf = alloc[Scalar[dtype]](plan.workers * b_len)

    def worker(w: Int) {read cv, read av, read bv, read plan, mut b_buf, read m, read n, read k, read j_tiles, read tile_len, read b_len}:
        var bp = b_buf + w * b_len
        var scratch = stack_allocation[256, Float32, alignment=64]()
        var jt_end = (w + 1) * j_tiles // plan.workers
        tile_configure()
        for g0 in range(w * j_tiles // plan.workers, jt_end, plan.group):
            var g1 = min(g0 + plan.group, jt_end)
            var group_b = bv.sub(0, g0 * 32)
            group_b.cols = min(n, g1 * 32) - g0 * 32
            _pack_pairs(group_b, bp)
            # Row blocks outside, the group's j-tiles inside: a 32-row block
            # of A comes into L2 once and serves every j-tile of the group.
            for i0 in range(0, m, 32):
                for jt in range(g0, g1):
                    var c_block = cv.sub(i0, jt * 32)
                    var two_panels = c_block.cols > 16
                    var b0 = bp + (jt - g0) * tile_len
                    comptime for t in range(4):
                        tile_zero[t]()
                    for p in range(0, k, 32):
                        tile_load[4](av.row(i0) + p, av.stride * 2)
                        tile_load[5](av.row(i0 + 16) + p, av.stride * 2)
                        tile_load[6](b0 + p * 16, 64)
                        tile_dpbf16ps[0, 4, 6]()
                        tile_dpbf16ps[2, 5, 6]()
                        if two_panels:
                            tile_load[7](b0 + (k + p) * 16, 64)
                            tile_dpbf16ps[1, 4, 7]()
                            tile_dpbf16ps[3, 5, 7]()
                    _store_c[0](c_block, scratch)
                    _store_c[2](c_block.sub(16, 0), scratch)
                    if two_panels:
                        _store_c[1](c_block.sub(0, 16), scratch)
                        _store_c[3](c_block.sub(16, 16), scratch)
        tile_release()

    parallelize(worker, plan.workers, plan.workers)
    b_buf.free()
