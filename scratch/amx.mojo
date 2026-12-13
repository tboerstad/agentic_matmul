"""AMX bf16 GEMM on a 2D tile grid, written from a solver schedule.

Schedule shape this implements:

    engine=amx  tile=32x(2 tiles)  order=grid2d_rowblock
    par=(pm=1, pn, 2d=True)  packA=none  packB=per_worker_group

The register tile is 32 rows by 32 columns of C: four 16x16 f32 accumulator
tiles (tmm0-3), two A tiles (tmm4-5, 16 rows x 32 bf16 each) and two B tiles
(tmm6-7, 16 k-pairs x 16 columns each). One K step covers 32 values of k and
is four tile loads and four tdpbf16ps.

C is cut into a grid of 32x32 tiles, numbered column by column. Each of the
`pn` workers owns a contiguous run of tile numbers. Inside a worker the loops
are, outermost first:

    group of `nc` columns     (nc / 32 column panels)
      K block of `kc`           (pack B[kc x nc] into the worker's group slab)
        row block of 32 rows      (the A rows, read in place)
          column panel in group     (one 32x32 tile of C)
            K steps                   (the tile loop)

Packed B: tdpbf16ps wants B as k-pairs, so one tile row holds
(B[k, j], B[k + 1, j]) for 16 columns j. A group slab holds, per column panel
and K step, two such 16-row tiles, zero-padded past K and past N.

A is read in place: a tile row is 32 consecutive bf16 of one matrix row, and
the tile load strides by the matrix row. Short row blocks and the last K step
of a K that is not a multiple of 32 go through a small zero-padded copy.

Prefetch A ahead (`ahead_a`, the schedule's sw_prefetch_a): a tile load reads
sixteen separate rows and waits for each, so rows that come from L3 or DRAM
stall the K loop. With `ahead_a` the tiles of one row block also request the
32 rows of the next row block, spread over the column panels of the group,
so those rows are in L2 when their tile loads run.

C is bf16, the accumulators are f32. With a single K block the tiles are
rounded to bf16 once and written to C. With more K blocks the f32 partials
wait in a padded f32 plane between blocks.
"""

from matmul.matrix import Matrix
from scratch.workspace import Workspace
from std.algorithm.functional import parallelize
from std.ffi import external_call
from std.memory import stack_allocation
from std.sys import CompilationTarget
from std.sys.intrinsics import PrefetchOptions, llvm_intrinsic, prefetch


@always_inline
def _tzero[t: Int]():
    llvm_intrinsic["llvm.x86.tilezero", NoneType](Int8(t))


@always_inline
def _tload[t: Int, T: AnyType, org: Origin](p: UnsafePointer[T, org], stride_bytes: Int):
    """tmm{t} = 16 rows of 64 bytes starting at `p`, `stride_bytes` apart."""
    llvm_intrinsic["llvm.x86.tileloadd64", NoneType](Int8(t), p, Int64(stride_bytes))


@always_inline
def _tstore[t: Int, T: AnyType, org: MutOrigin](p: UnsafePointer[T, org], stride_bytes: Int):
    llvm_intrinsic["llvm.x86.tilestored64", NoneType](Int8(t), p, Int64(stride_bytes))


@always_inline
def _tdp[dst: Int, ta: Int, tb: Int]():
    """tmm{dst}[i][j] += sum over l of the bf16 pair products of
    tmm{ta}[i][2l, 2l+1] and tmm{tb}[l][2j, 2j+1]."""
    llvm_intrinsic["llvm.x86.tdpbf16ps", NoneType](Int8(dst), Int8(ta), Int8(tb))


@always_inline
def _tconfig():
    """Palette 1, all eight tiles 16 rows x 64 bytes. Tile state belongs to
    the thread, so every worker loads it."""
    var cfg = stack_allocation[64, UInt8, alignment=64]()
    for i in range(64):
        cfg[i] = 0
    cfg[0] = 1
    comptime for t in range(8):
        cfg[16 + 2 * t] = 64
        cfg[48 + t] = 16
    llvm_intrinsic["llvm.x86.ldtilecfg", NoneType](cfg)


@always_inline
def _trelease():
    llvm_intrinsic["llvm.x86.tilerelease", NoneType]()


def amx_tiles_granted() -> Bool:
    """Ask Linux for the AMX tile data state (arch_prctl ARCH_REQ_XCOMP_PERM
    for XFEATURE_XTILEDATA). True when the process may run tile code."""
    comptime if not CompilationTarget.has_intel_amx():
        return False
    return external_call["syscall", Int](Int(158), Int(0x1023), Int(18)) == 0


def amx_gemm(
    mut c: Matrix[DType.bfloat16],
    a: Matrix[DType.bfloat16],
    b: Matrix[DType.bfloat16],
    kc: Int,
    nc: Int,
    pn: Int,
    ahead_a: Bool,
    mut ws: Workspace,
) raises:
    comptime if not CompilationTarget.has_intel_amx():
        raise Error("this build target has no AMX")
    if not amx_tiles_granted():
        raise Error("the OS did not grant AMX tile state")

    var m = a.rows
    var k = a.cols
    var n = b.cols
    if m == 0 or n == 0:
        return

    var num_mp = (m + 31) // 32  # row blocks
    var num_cp = (n + 31) // 32  # column panels
    var total = num_mp * num_cp
    var nw = min(pn, total)
    var grp = max(1, nc // 32)  # column panels per B group
    var kc_eff = max(32, min((kc + 31) // 32 * 32, (k + 31) // 32 * 32))
    var steps_max = kc_eff // 32
    var staged = k > kc_eff

    # Scratch layout: [f32 stage plane, padded to whole tiles][B group slabs].
    var m_pad = num_mp * 32
    var n_pad = num_cp * 32
    var stage_bytes = 0
    if staged:
        stage_bytes = m_pad * n_pad * 4
    var slab_bytes = grp * steps_max * 2 * 1024
    var scratch = ws.reserve(stage_bytes + nw * slab_bytes + 64)
    var stage = scratch.bitcast[Float32]()
    var slabs = scratch + stage_bytes

    var c_ptr = c.data.unsafe_ptr()
    var a_ptr = a.data.unsafe_ptr()
    var b_ptr = b.data.unsafe_ptr().bitcast[UInt16]()

    def worker(wid: Int) {mut c_ptr, mut stage, mut slabs, read a_ptr, read b_ptr, read m, read n, read k, read num_mp, read num_cp, read total, read nw, read grp, read kc_eff, read staged, read n_pad, read slab_bytes, read ahead_a}:
        var t_lo = wid * total // nw
        var t_hi = (wid + 1) * total // nw
        if t_lo >= t_hi:
            return
        var cp_lo = t_lo // num_mp
        var cp_hi = (t_hi - 1) // num_mp + 1
        var slab = slabs + wid * slab_bytes
        var apad = stack_allocation[32 * 32, BFloat16, alignment=64]()
        var ctmp = stack_allocation[4 * 16 * 16, Float32, alignment=64]()
        _tconfig()

        var g0 = cp_lo
        while g0 < cp_hi:
            var g1 = min(cp_hi, g0 + grp)
            var pc = 0
            while pc < k:
                var kcur = min(kc_eff, k - pc)
                var nsteps = (kcur + 31) // 32
                var last_block = pc + kcur >= k

                # Pack B[pc : pc + kcur, group columns] as k-pair tiles.
                # Two rows of B are read left to right and zipped: widening
                # each bf16 to 32 bits and shifting the odd row up by 16
                # gives exactly the (even, odd) pair layout in memory.
                for s in range(nsteps):
                    for l in range(16):
                        var k_even = pc + 32 * s + 2 * l
                        var k_odd = k_even + 1
                        for cp in range(g0, g1):
                            comptime for t in range(2):
                                var col = cp * 32 + 16 * t
                                var dst = (
                                    slab + ((((cp - g0) * nsteps + s) * 2 + t) * 1024 + l * 64)
                                ).bitcast[UInt32]()
                                if col + 16 <= n and k_odd < pc + kcur:
                                    var even = (b_ptr + (k_even * n + col)).load[width=16]().cast[DType.uint32]()
                                    var odd = (b_ptr + (k_odd * n + col)).load[width=16]().cast[DType.uint32]()
                                    dst.store(even | (odd << 16))
                                else:
                                    for j in range(16):
                                        var e = UInt32(0)
                                        var o = UInt32(0)
                                        if col + j < n:
                                            if k_even < pc + kcur:
                                                e = UInt32(b_ptr[k_even * n + col + j])
                                            if k_odd < pc + kcur:
                                                o = UInt32(b_ptr[k_odd * n + col + j])
                                        dst[j] = e | (o << 16)

                # Sweep the row blocks past the packed group.
                for rp in range(num_mp):
                    var ir = rp * 32
                    var rows = min(32, m - ir)
                    for cp in range(g0, g1):
                        var idx = cp * num_mp + rp
                        if idx < t_lo or idx >= t_hi:
                            continue
                        var jc = cp * 32
                        var cols = min(32, n - jc)
                        var bpan = slab + (cp - g0) * nsteps * 2048
                        var st = stage + (ir * n_pad + jc)

                        if pc == 0:
                            _tzero[0]()
                            _tzero[1]()
                            _tzero[2]()
                            _tzero[3]()
                        else:
                            _tload[0](st, n_pad * 4)
                            _tload[1](st + 16, n_pad * 4)
                            _tload[2](st + 16 * n_pad, n_pad * 4)
                            _tload[3](st + (16 * n_pad + 16), n_pad * 4)

                        var arow = a_ptr + (ir * k + pc)
                        # Steps whose 32 rows x 32 k all lie inside A load in
                        # place.
                        var direct_steps = 0
                        if rows == 32:
                            direct_steps = kcur // 32
                        # Rows of the next row block this tile requests
                        # while it runs (see the module docstring).
                        var pf_r0 = 0
                        var pf_r1 = 0
                        if ahead_a and ir + 64 <= m:
                            var np = g1 - g0
                            pf_r0 = (cp - g0) * 32 // np
                            pf_r1 = (cp - g0 + 1) * 32 // np
                        for s in range(direct_steps):
                            for r in range(pf_r0, pf_r1):
                                prefetch[PrefetchOptions().for_read().medium_locality().to_data_cache()](
                                    arow + ((32 + r) * k + 32 * s)
                                )
                            _tload[4](arow + 32 * s, k * 2)
                            _tload[5](arow + (16 * k + 32 * s), k * 2)
                            _tload[6](bpan + s * 2048, 64)
                            _tload[7](bpan + (s * 2048 + 1024), 64)
                            _tdp[0, 4, 6]()
                            _tdp[1, 4, 7]()
                            _tdp[2, 5, 6]()
                            _tdp[3, 5, 7]()
                        for s in range(direct_steps, nsteps):
                            # Edge step: copy the valid part of A into a
                            # zeroed 32 x 32 block and load from there.
                            for i in range(32 * 32):
                                apad[i] = 0
                            var kk = min(32, kcur - 32 * s)
                            for r in range(rows):
                                for p in range(kk):
                                    apad[r * 32 + p] = arow[r * k + 32 * s + p]
                            _tload[4](apad, 64)
                            _tload[5](apad + 16 * 32, 64)
                            _tload[6](bpan + s * 2048, 64)
                            _tload[7](bpan + (s * 2048 + 1024), 64)
                            _tdp[0, 4, 6]()
                            _tdp[1, 4, 7]()
                            _tdp[2, 5, 6]()
                            _tdp[3, 5, 7]()

                        if not last_block:
                            _tstore[0](st, n_pad * 4)
                            _tstore[1](st + 16, n_pad * 4)
                            _tstore[2](st + 16 * n_pad, n_pad * 4)
                            _tstore[3](st + (16 * n_pad + 16), n_pad * 4)
                        else:
                            # Round the four f32 tiles to bf16 and write C.
                            # All four tiles are stored before any of them is
                            # read back: a vector load right behind the tile
                            # store that wrote its bytes waits for that store
                            # to reach the cache.
                            comptime for t in range(4):
                                _tstore[t](ctmp + t * 256, 64)
                            comptime for t in range(4):
                                var r0 = 16 * (t // 2)
                                var c0 = 16 * (t % 2)
                                if rows > r0 and cols > c0:
                                    var rv = min(16, rows - r0)
                                    var cv = min(16, cols - c0)
                                    var dst = c_ptr + ((ir + r0) * n + jc + c0)
                                    for r in range(rv):
                                        var x = (ctmp + (t * 256 + r * 16)).load[width=16]().cast[DType.bfloat16]()
                                        if cv == 16:
                                            (dst + r * n).store(x)
                                        else:
                                            for j in range(cv):
                                                dst[r * n + j] = x[j]
                pc += kc_eff
            g0 = g1
        _trelease()

    if k == 0:
        for i in range(m * n):
            c_ptr[i] = 0
        return
    if nw == 1:
        worker(0)
    else:
        parallelize(worker, nw, nw)
