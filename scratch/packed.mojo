"""N-split GEMM over packed B panels, written from a solver schedule.

Schedule shape this implements:

    order=nc_kc_mc  par=(pm=1, pn, pk=1)  packB=per_worker_panel
    packA=shared (PACK_A = True) or packA=none (PACK_A = False)

The columns of C are cut into chunks of `nc`, and each of the `pn` workers
owns a contiguous run of chunks. Inside a worker the loops are, outermost
first:

    N chunk of `nc` columns
      K block of `kc`           (pack B[kc x nc] into the worker's panels)
        MR rows over all of M     (one A panel)
          NR columns in the chunk   (one packed B panel, NR = NV * W)
            K run                     (the tile_mul loop)

Packed B: one panel per NR columns, kc rows of NR contiguous values, short
panels zero-padded on the right. The kc x nc slab stays in the worker's L2
while every A panel sweeps past it.

Packed A (shared): the whole of A is packed once, in parallel, before the
column split. Each K block holds one panel per MR rows, and a panel stores
the MR values of each k together. All workers read the same copy.
"""

from matmul.matrix import Matrix
from scratch.tile import tile_mul, tile_rows
from scratch.workspace import Workspace
from std.algorithm.functional import parallelize
from std.sys import simd_width_of, size_of


def packed_gemm[
    dtype: DType, MR: Int, NV: Int, KU: Int, PACK_A: Bool
](
    mut c: Matrix[dtype],
    a: Matrix[dtype],
    b: Matrix[dtype],
    kc: Int,
    nc: Int,
    pn: Int,
    mut ws: Workspace,
):
    comptime W = simd_width_of[dtype]()
    comptime NR = NV * W
    comptime ES = size_of[Scalar[dtype]]()
    var m = a.rows
    var k = a.cols
    var n = b.cols
    if m == 0 or n == 0:
        return

    var c_ptr = c.data.unsafe_ptr()
    var a_ptr = a.data.unsafe_ptr()
    var b_ptr = b.data.unsafe_ptr()

    var n_mp = (m + MR - 1) // MR  # A panels
    var jt = (n + nc - 1) // nc  # N chunks
    var nw = min(pn, jt)
    var pan_per_chunk = (min(nc, n) + NR - 1) // NR
    var kc_eff = min(kc, max(k, 1))

    # Scratch layout: [packed A][worker 0 B slab][worker 1 B slab]...
    var ap_elems = 0
    comptime if PACK_A:
        ap_elems = n_mp * MR * k
    # Round each region to whole cache lines so the slabs start aligned.
    ap_elems = (ap_elems * ES + 63) // 64 * 64 // ES
    var slab_elems = (kc_eff * pan_per_chunk * NR * ES + 63) // 64 * 64 // ES
    var scratch = ws.reserve(
        (ap_elems + nw * slab_elems) * ES + 64
    ).bitcast[Scalar[dtype]]()
    var ap_base = scratch
    var bp_base = scratch + ap_elems

    comptime if PACK_A:
        # Pack A once, shared by all workers. Block pc, panel ip sits at
        # pc * n_mp * MR + ip * kcur * MR, and holds A[ip*MR + r, pc + p] at
        # p * MR + r.
        def pack_a(wid: Int) {mut ap_base, read a_ptr, read m, read k, read kc, read n_mp, read nw}:
            var ip0 = wid * n_mp // nw
            var ip1 = (wid + 1) * n_mp // nw
            var pc = 0
            while pc < k:
                var kcur = min(kc, k - pc)
                for ip in range(ip0, ip1):
                    var dst = ap_base + (pc * n_mp * MR + ip * kcur * MR)
                    var rows = min(MR, m - ip * MR)
                    var src = a_ptr + (ip * MR * k + pc)
                    if rows == MR:
                        for p in range(kcur):
                            comptime for r in range(MR):
                                dst[p * MR + r] = src[r * k + p]
                    else:
                        for p in range(kcur):
                            for r in range(MR):
                                if r < rows:
                                    dst[p * MR + r] = src[r * k + p]
                                else:
                                    dst[p * MR + r] = 0
                pc += kc

        if nw == 1:
            pack_a(0)
        else:
            parallelize(pack_a, nw, nw)

    def worker(wid: Int) {mut c_ptr, mut bp_base, read ap_base, read a_ptr, read b_ptr, read m, read n, read k, read kc, read nc, read jt, read nw, read n_mp, read slab_elems}:
        var bp = bp_base + wid * slab_elems
        var jt0 = wid * jt // nw
        var jt1 = (wid + 1) * jt // nw
        for t in range(jt0, jt1):
            var jc = t * nc
            var ncur = min(nc, n - jc)
            var npan = (ncur + NR - 1) // NR
            var pc = 0
            var first = True
            # A k == 0 problem still has to define C: one pass with kcur = 0.
            while pc < k or first:
                var kcur = min(kc, k - pc)

                # Pack B[pc : pc + kcur, jc : jc + ncur]. Rows are read in
                # order, each row cut across the chunk's panels.
                for p in range(kcur):
                    var src = b_ptr + ((pc + p) * n + jc)
                    for jp in range(npan):
                        var dst = bp + (jp * kcur * NR + p * NR)
                        var cols = min(NR, ncur - jp * NR)
                        if cols == NR:
                            comptime for v in range(NV):
                                (dst + v * W).store(
                                    (src + (jp * NR + v * W)).load[width=W]()
                                )
                        else:
                            for j in range(NR):
                                if j < cols:
                                    dst[j] = src[jp * NR + j]
                                else:
                                    dst[j] = 0

                # Sweep every A panel past the packed slab.
                var acc = not first
                var ir = 0
                while ir < m:
                    var rows = min(MR, m - ir)
                    for jp in range(npan):
                        var cols = min(NR, ncur - jp * NR)
                        var dst = c_ptr + (ir * n + jc + jp * NR)
                        var bpan = bp + jp * kcur * NR
                        comptime if PACK_A:
                            var apan = ap_base + (
                                pc * n_mp * MR + (ir // MR) * kcur * MR
                            )
                            if rows == MR:
                                tile_mul[dtype, MR, NV, KU](
                                    dst, n, apan, 1, MR, bpan, NR, kcur, cols, acc
                                )
                            else:
                                tile_rows[dtype, MR, NV, KU](
                                    rows, dst, n, apan, 1, MR, bpan, NR, kcur, cols, acc
                                )
                        else:
                            var arow = a_ptr + (ir * k + pc)
                            if rows == MR:
                                tile_mul[dtype, MR, NV, KU](
                                    dst, n, arow, k, 1, bpan, NR, kcur, cols, acc
                                )
                            else:
                                tile_rows[dtype, MR, NV, KU](
                                    rows, dst, n, arow, k, 1, bpan, NR, kcur, cols, acc
                                )
                    ir += MR
                pc += kc
                first = False

    if nw == 1:
        worker(0)
    else:
        parallelize(worker, nw, nw)
