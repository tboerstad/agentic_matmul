"""K-split GEMM over unpacked operands, written from a solver schedule.

Schedule shape this implements:

    order=kc_mc_nc  par=(pm=1, pn=1, pk)  packA=none  packB=none

The K range is cut into `pk` slices, one per worker. Each worker computes the
full M x N partial product of its slice: worker 0 into C itself, the others
into a private M x N scratch plane. A second parallel pass adds the planes
into C.

Inside a worker the loops are, outermost first:

    K block of `kc`          (later blocks add to the partial)
      N chunk of `nc` columns  (the kc x nc piece of B the M sweep reuses)
        MR rows                  (register tile rows)
          NR columns in the chunk  (register tile columns, NR = NV * W)
            K run                    (the tile_mul loop)

A and B are read in place with their matrix strides.

Prefetch ahead (BPF > 0, the schedule's sw_prefetch_b): every full tile also
requests each B row BPF cache lines past the tile, so a row stream is already
on its next page when the loads cross the boundary.
"""

from matmul.matrix import Matrix
from scratch.tile import tile_edge, tile_mul, tile_mul_ahead
from scratch.workspace import Workspace
from std.algorithm.functional import parallelize
from std.sys import simd_width_of, size_of


def ksplit_gemm[
    dtype: DType, MR: Int, NV: Int, KU: Int, BPF: Int
](
    mut c: Matrix[dtype],
    a: Matrix[dtype],
    b: Matrix[dtype],
    kc: Int,
    nc: Int,
    pk: Int,
    mut ws: Workspace,
):
    comptime W = simd_width_of[dtype]()
    comptime NR = NV * W
    var m = a.rows
    var k = a.cols
    var n = b.cols
    if m == 0 or n == 0:
        return
    var mn = m * n

    # Slice K in whole cache lines of an operand row, the same rule the cost
    # model uses for the busiest worker's share.
    var step = 64 // size_of[Scalar[dtype]]()
    var ks = ((k + step - 1) // step + pk - 1) // pk * step
    if ks < 1:
        ks = 1
    var nact = (k + ks - 1) // ks
    if nact < 1:
        nact = 1

    var c_ptr = c.data.unsafe_ptr()
    var a_ptr = a.data.unsafe_ptr()
    var b_ptr = b.data.unsafe_ptr()
    var s_ptr = ws.reserve(
        (nact - 1) * mn * size_of[Scalar[dtype]]() + 64
    ).bitcast[Scalar[dtype]]()

    def partial(wid: Int) {mut c_ptr, mut s_ptr, read a_ptr, read b_ptr, read m, read n, read k, read mn, read ks, read kc, read nc}:
        var k0 = min(k, wid * ks)
        var k1 = min(k, k0 + ks)
        var pc = k0
        # An empty K (k == 0) still has to define C: one pass with kcur = 0
        # writes zeros.
        var first = True
        while pc < k1 or first:
            var kcur = min(kc, k1 - pc)
            var acc = not first
            var jc = 0
            while jc < n:
                var jend = min(n, jc + nc)
                var ir = 0
                while ir < m:
                    var rows = min(MR, m - ir)
                    var jr = jc
                    while jr < jend:
                        var cols = min(NR, jend - jr)
                        var ap = a_ptr + (ir * k + pc)
                        var bp = b_ptr + (pc * n + jr)
                        if wid == 0:
                            var dst = c_ptr + (ir * n + jr)
                            if rows == MR and cols == NR:
                                comptime if BPF > 0:
                                    tile_mul_ahead[dtype, MR, NV, KU, BPF](
                                        dst, n, ap, k, 1, bp, n, kcur, NR, acc
                                    )
                                else:
                                    tile_mul[dtype, MR, NV, KU](
                                        dst, n, ap, k, 1, bp, n, kcur, NR, acc
                                    )
                            else:
                                tile_edge[dtype, MR, NV, KU](
                                    rows, cols, dst, n, ap, k, bp, n, kcur, acc, jr
                                )
                        else:
                            var dst = s_ptr + ((wid - 1) * mn + ir * n + jr)
                            if rows == MR and cols == NR:
                                comptime if BPF > 0:
                                    tile_mul_ahead[dtype, MR, NV, KU, BPF](
                                        dst, n, ap, k, 1, bp, n, kcur, NR, acc
                                    )
                                else:
                                    tile_mul[dtype, MR, NV, KU](
                                        dst, n, ap, k, 1, bp, n, kcur, NR, acc
                                    )
                            else:
                                tile_edge[dtype, MR, NV, KU](
                                    rows, cols, dst, n, ap, k, bp, n, kcur, acc, jr
                                )
                        jr += NR
                    ir += MR
                jc += nc
            pc += kc
            first = False

    def reduce(wid: Int) {mut c_ptr, read s_ptr, read mn, read nact}:
        # Each worker folds the scratch planes into its own stretch of C.
        var lo = (wid * mn // nact) // W * W
        var hi = ((wid + 1) * mn // nact) // W * W
        if wid == nact - 1:
            hi = mn
        var i = lo
        while i + W <= hi:
            var x = (c_ptr + i).load[width=W]()
            for p in range(nact - 1):
                x += (s_ptr + (p * mn + i)).load[width=W]()
            (c_ptr + i).store(x)
            i += W
        while i < hi:
            var x = c_ptr[i]
            for p in range(nact - 1):
                x += s_ptr[p * mn + i]
            c_ptr[i] = x
            i += 1

    if nact == 1:
        partial(0)
    else:
        parallelize(partial, nact, nact)
        parallelize(reduce, nact, nact)
