"""The SIMD register tile for the scratch kernels.

One function, `tile_mul`, computes an MR x (NV vectors) block of C over a run
of K and writes it out. MR, NV and KU are the solver's register tile
(`mr`, `nr_full_vecs`) and unroll factor (`ku`). Every C element of the block
lives in a vector register for the whole K run, so the K loop is NV loads of
B, MR broadcasts of A and MR * NV FMAs per step.

The operands are addressed through strides so the same loop serves both
layouts the schedules ask for:

  unpacked A   a[r * a_rs + p * a_ks] with a_rs = K (the matrix row stride)
               and a_ks = 1
  packed A     a_rs = 1 and a_ks = MR (the MR values of one k sit together)
  unpacked B   b_ks = N (one matrix row per k step)
  packed B     b_ks = NR (one NR-wide panel row per k step)
"""

from std.collections import InlineArray
from std.sys import simd_width_of


@always_inline
def tile_mul[
    dtype: DType, MR: Int, NV: Int, KU: Int, co: MutOrigin, ao: Origin, bo: Origin
](
    c: UnsafePointer[Scalar[dtype], co],
    c_rs: Int,
    a: UnsafePointer[Scalar[dtype], ao],
    a_rs: Int,
    a_ks: Int,
    b: UnsafePointer[Scalar[dtype], bo],
    b_ks: Int,
    kc: Int,
    cols: Int,
    accumulate: Bool,
):
    """C[MR x cols] = (or +=) A[MR x kc] * B[kc x cols].

    `cols` may be less than NV * W only when B is a zero-padded packed panel.
    The loop always reads NV full vectors of B per step, so a caller with an
    unpacked B must pass a whole number of vectors (see `tile_edge`)."""
    comptime W = simd_width_of[dtype]()
    # A one-row tile has only NV FMAs per k step, so a single accumulator set
    # would wait on FMA latency. It keeps KU sets, one per unrolled step, and
    # adds them at the end. This is the register count the solver's
    # feasibility check charges a one-row tile (ku * nv accumulators).
    comptime SETS = KU if MR == 1 else 1
    var acc = InlineArray[SIMD[dtype, W], MR * NV * SETS](uninitialized=True)
    comptime for i in range(MR * NV * SETS):
        acc[i] = SIMD[dtype, W](0)

    var bv = InlineArray[SIMD[dtype, W], NV](uninitialized=True)
    var p = 0
    # The K loop, unrolled KU times.
    while p + KU <= kc:
        comptime for u in range(KU):
            var bk = b + (p + u) * b_ks
            var ak = a + (p + u) * a_ks
            comptime for v in range(NV):
                bv[v] = (bk + v * W).load[width=W]()
            comptime for r in range(MR):
                var av = SIMD[dtype, W](ak[r * a_rs])
                comptime for v in range(NV):
                    comptime SLOT = (u % SETS) * NV + r * NV + v
                    acc[SLOT] = av.fma(bv[v], acc[SLOT])
        p += KU
    while p < kc:
        var bk = b + p * b_ks
        var ak = a + p * a_ks
        comptime for v in range(NV):
            bv[v] = (bk + v * W).load[width=W]()
        comptime for r in range(MR):
            var av = SIMD[dtype, W](ak[r * a_rs])
            comptime for v in range(NV):
                acc[r * NV + v] = av.fma(bv[v], acc[r * NV + v])
        p += 1
    comptime for u in range(1, SETS):
        comptime for v in range(NV):
            acc[v] += acc[u * NV + v]

    # Write the block out. The first K block of a C tile overwrites, later
    # blocks add to what is there.
    if cols == NV * W:
        if accumulate:
            comptime for r in range(MR):
                comptime for v in range(NV):
                    var dst = c + (r * c_rs + v * W)
                    dst.store(acc[r * NV + v] + dst.load[width=W]())
        else:
            comptime for r in range(MR):
                comptime for v in range(NV):
                    (c + (r * c_rs + v * W)).store(acc[r * NV + v])
    else:
        # Ragged right edge: whole vectors first, then single lanes.
        comptime for r in range(MR):
            comptime for v in range(NV):
                var dst = c + (r * c_rs + v * W)
                if cols >= (v + 1) * W:
                    if accumulate:
                        dst.store(acc[r * NV + v] + dst.load[width=W]())
                    else:
                        dst.store(acc[r * NV + v])
                elif cols > v * W:
                    for l in range(cols - v * W):
                        if accumulate:
                            dst[l] = dst[l] + acc[r * NV + v][l]
                        else:
                            dst[l] = acc[r * NV + v][l]


def tile_rows[
    dtype: DType, MR: Int, NV: Int, KU: Int, co: MutOrigin, ao: Origin, bo: Origin
](
    rows: Int,
    c: UnsafePointer[Scalar[dtype], co],
    c_rs: Int,
    a: UnsafePointer[Scalar[dtype], ao],
    a_rs: Int,
    a_ks: Int,
    b: UnsafePointer[Scalar[dtype], bo],
    b_ks: Int,
    kc: Int,
    cols: Int,
    accumulate: Bool,
):
    """The bottom edge of C: `rows` < MR rows left. Runs the tile built for
    exactly that many rows, so no A row past the matrix is read."""
    comptime for r in range(1, MR):
        if rows == r:
            tile_mul[dtype, r, NV, KU](
                c, c_rs, a, a_rs, a_ks, b, b_ks, kc, cols, accumulate
            )


def tile_edge[
    dtype: DType, MR: Int, NV: Int, KU: Int, co: MutOrigin, ao: Origin, bo: Origin
](
    rows: Int,
    cols: Int,
    c: UnsafePointer[Scalar[dtype], co],
    c_rs: Int,
    a: UnsafePointer[Scalar[dtype], ao],
    a_rs: Int,
    b: UnsafePointer[Scalar[dtype], bo],
    b_ks: Int,
    kc: Int,
    accumulate: Bool,
    left: Int,
):
    """An edge block over unpacked A and unpacked B: `rows` <= MR and
    `cols` <= NV * W, at least one of them short. `left` is the number of
    matrix columns to the left of the block.

    The whole vectors of the block go through the tile built for exactly
    rows x (cols // W). The last few columns are computed as one more full
    vector that starts W columns before the right edge of the matrix, into a
    small buffer, and only its new lanes are written to C. This is the
    full-width tail the cost model charges. A matrix narrower than one vector
    has no room for that and takes a scalar loop. Nothing outside either
    matrix is read."""
    comptime W = simd_width_of[dtype]()
    var nvf = cols // W
    comptime for r in range(1, MR + 1):
        comptime for v in range(1, NV + 1):
            if rows == r and nvf == v:
                tile_mul[dtype, r, v, KU](
                    c, c_rs, a, a_rs, 1, b, b_ks, kc, v * W, accumulate
                )
    var rem = cols - nvf * W
    if rem == 0:
        return
    if left + cols >= W:
        var shift = W - rem
        var tmp = InlineArray[Scalar[dtype], MR * W](fill=0)
        var tp = tmp.unsafe_ptr()
        var bs = b + (nvf * W - shift)
        comptime for r in range(1, MR + 1):
            if rows == r:
                tile_mul[dtype, r, 1, KU](
                    tp, W, a, a_rs, 1, bs, b_ks, kc, W, False
                )
        for i in range(rows):
            for l in range(rem):
                var idx = i * c_rs + nvf * W + l
                if accumulate:
                    c[idx] = c[idx] + tp[i * W + shift + l]
                else:
                    c[idx] = tp[i * W + shift + l]
        return
    for j in range(nvf * W, cols):
        for i in range(rows):
            var s = Scalar[dtype](0)
            for p in range(kc):
                s += a[i * a_rs + p] * b[p * b_ks + j]
            if accumulate:
                c[i * c_rs + j] = c[i * c_rs + j] + s
            else:
                c[i * c_rs + j] = s
