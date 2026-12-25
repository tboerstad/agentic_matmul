# Correctness check for matmul_dispatch (float64) against a naive reference.
#
# Exercises every dispatch branch and the packed micro-kernel's edge cases
# (full MR panels, NR remainders, and M tails) across both projection
# orientations. Run from the repo root: mojo -I . tests/test_dispatch.mojo
from matmul import Matrix, matmul_dispatch
from matmul.ksplit import ksplit_gemm
from matmul.kpack import ksplit_packed_gemm
from std.math import abs
from std.utils.numerics import isnan


def fill(mut m: Matrix, seed: Int):
    for i in range(m.rows):
        for j in range(m.cols):
            m[i, j] = Scalar[m.dtype]((i * m.cols + j * 7 + 3) % seed) * 0.1 - 0.5


def naive[dtype: DType, //](mut c: Matrix[dtype], a: Matrix[dtype], b: Matrix[dtype]):
    for i in range(a.rows):
        for j in range(c.cols):
            var dot = Scalar[dtype](0)
            for p in range(a.cols):
                dot += a[i, p] * b[p, j]
            c[i, j] = dot


def check(m: Int, n: Int, k: Int) raises:
    var a = Matrix(m, k)
    var b = Matrix(k, n)
    var c = Matrix(m, n)
    var c_ref = Matrix(m, n)
    fill(a, 17)
    fill(b, 13)
    matmul_dispatch(c, a, b)
    naive(c_ref, a, b)
    var max_err = Float64(0)
    for i in range(m):
        for j in range(n):
            var e = abs(c[i, j] - c_ref[i, j])
            # `e > max_err` alone skips a NaN error, so a NaN output would
            # pass. Once max_err is NaN no compare replaces it, so it sticks.
            if isnan(e) or e > max_err:
                max_err = e
    var ok = max_err < 1e-7
    print("  M=", m, "N=", n, "K=", k, "| max_err=", max_err,
          "|", "OK" if ok else "FAIL")
    if not ok:
        raise Error("mismatch")


def check_kpack(m: Int, n: Int, k: Int, kc: Int) raises:
    """`ksplit_packed_gemm` called directly, C full of junk first, and run
    twice: every part of C is overwritten and both runs agree bit for bit."""
    var a = Matrix(m, k)
    var b = Matrix(k, n)
    var c = Matrix(m, n)
    var c2 = Matrix(m, n)
    var c_ref = Matrix(m, n)
    fill(a, 17)
    fill(b, 13)
    for i in range(m):
        for j in range(n):
            c[i, j] = 1e30
    ksplit_packed_gemm[DType.float64, 6, 4, 4](c, a, b, kc)
    ksplit_packed_gemm[DType.float64, 6, 4, 4](c2, a, b, kc)
    naive(c_ref, a, b)
    var max_err = Float64(0)
    var same = True
    for i in range(m):
        for j in range(n):
            var e = abs(c[i, j] - c_ref[i, j])
            if isnan(e) or e > max_err:  # NaN-aware, see `check`
                max_err = e
            if c[i, j] != c2[i, j]:
                same = False
    var ok = max_err < 1e-7 and same
    print("  kpack M=", m, "N=", n, "K=", k, "| max_err=", max_err,
          "| repeat identical", same, "|", "OK" if ok else "FAIL")
    if not ok:
        raise Error("mismatch")


def check_ksplit(m: Int, n: Int, k: Int) raises:
    """`ksplit_gemm` called directly, with C full of junk first: every part
    of C must be overwritten, whatever K and the core count."""
    var a = Matrix(m, k)
    var b = Matrix(k, n)
    var c = Matrix(m, n)
    var c_ref = Matrix(m, n)
    fill(a, 17)
    fill(b, 13)
    for i in range(m):
        for j in range(n):
            c[i, j] = 1e30
    ksplit_gemm[DType.float64, 6, 4](c, a, b)
    naive(c_ref, a, b)
    var max_err = Float64(0)
    for i in range(m):
        for j in range(n):
            var e = abs(c[i, j] - c_ref[i, j])
            if isnan(e) or e > max_err:  # NaN-aware, see `check`
                max_err = e
    var ok = max_err < 1e-7
    print("  ksplit M=", m, "N=", n, "K=", k, "| max_err=", max_err,
          "|", "OK" if ok else "FAIL")
    if not ok:
        raise Error("mismatch")


def main() raises:
    print("=== correctness: dispatch vs naive ===")
    # K-split called directly over small K (fewer 64-deep slices than cores).
    for kk in [1, 63, 64, 65, 100, 192, 257]:
        check_ksplit(10, 10, kk)
    check_ksplit(5, 5, 65)
    check_ksplit(6, 8, 64)
    check_ksplit(10, 943, 4156)  # slice past the L2: column chunks, ragged last chunk
    check_ksplit(13, 1001, 3001)  # same, row tail block
    check_ksplit(13, 33, 40000)  # slice past the L2 on few columns: K pieces, tail column
    check_ksplit(13, 40, 40000)  # K pieces, whole vectors
    check_kpack(37, 74, 3001, 384)  # row tail, ragged last vector, 3+2 panels
    check_kpack(30, 72, 5000, 128)  # many pieces per group
    check_kpack(7, 9, 200, 384)  # fewer K steps than groups, one panel
    # Exercise full MR panels, NR remainders, and M tails for both orientations.
    # M>256 hits the new wide-N 6x32 branch; 257/300 also stress its M-tail.
    var ms = [2, 3, 4, 5, 6, 7, 13, 64, 65, 70, 96, 128, 130, 256, 257, 300, 384, 512]
    for i in range(len(ms)):
        check(ms[i], 2048, 768)   # wide-N (N>K), incl. new M>256 6x32 branch
    for i in range(len(ms)):
        check(ms[i], 770, 512)    # wide-N, N not a multiple of TILE_N (remainder)
    # M>256 wide-N with K>1024 exercises the KC=1024 branch's multi-k-panel
    # accumulation (2 panels: 1024 + partial) + N remainder + M tail together.
    check(300, 1, 7)      # N = 1 row-dot, row tail, K below one vector
    check(1000, 1, 1033)  # N = 1 row-dot, threaded, K tail
    check(13, 1, 4100)    # N = 1 row-dot, single worker
    check(1001, 2, 333)   # N = 2 row-dot, row and K tails
    check(37, 4, 5000)    # N = 4 row-dot
    check(500, 3, 129)    # N = 3 row-dot
    check(513, 515, 517)  # near-square, K > N > M: square-ish route
    check(732, 1869, 14)  # f64 shallow K, N > M: M-parallel no-pack, ragged N
    check(481, 1627, 31)  # same route at its K and row edges
    check(67, 1501, 3)    # same route, few rows, K below the unroll
    check(64, 64, 4096)   # K-split
    check(1000, 100, 1000)  # mid N on the 2D pack-B-only grid
    check(5, 193, 777)      # few rows, column-parallel no-pack
    check(8, 640, 513)      # few rows, column-parallel, K tail
    check(33, 16, 1500)     # 9-63 rows, M-parallel no-pack
    check(20, 40, 3001)     # 9-63 rows, ragged N, K tail
    check(301, 150, 517)    # mid N 2D grid, M/N/K tails
    check(37, 50, 3001)   # K-split, M/N/K tails
    check(300, 1100, 1100)
    check(384, 1100, 1100)
    # Small-N branch (N <= 192 -> narrow NR=16/TILE_N=16 tile). Cover N values
    # both divisible and not divisible by 16 (NR remainder) across the M tail.
    for i in range(len(ms)):
        check(ms[i], 64, 256)     # N=64, multiple of 16
    for i in range(len(ms)):
        check(ms[i], 96, 512)     # N=96, multiple of 16
    for i in range(len(ms)):
        check(ms[i], 100, 300)    # N=100, NOT a multiple of 16 (NR remainder)
    # Thin-N, tall-M branch (N <= 64, M >= 64 -> M-parallel _nopack_gemm). Cover
    # the NR_VECS=1 path (N < 2*NELTS), N at/over a multiple of 16, an N that is
    # NOT a multiple of NR (masked N-remainder tile), and M values that exercise
    # the MR=6 M-tail block, all across a K big enough to clear the wMNK cutoff.
    for i in range(len(ms)):
        check(ms[i], 16, 512)     # N=16, exactly one NR=16 panel
    for i in range(len(ms)):
        check(ms[i], 8, 512)      # N=8 < 2*NELTS -> NR_VECS=1 (NR=8) panel
    for i in range(len(ms)):
        check(ms[i], 50, 512)     # N=50, NOT a multiple of 16 (NR remainder)
    check(64, 13, 700)            # M tail (64%6) + N remainder + NR_VECS=1
    check(128, 40, 1024)          # N=40 (2 panels + 8-col remainder)
    # Row split over a B in the L2 (`_row_split_ok`): M, N and K tails, both
    # sides of the lower B limit, and N above M.
    check(70, 68, 1380)
    check(83, 81, 1021)
    check(99, 65, 1501)
    check(101, 71, 903)
    check(129, 131, 97)
    check(149, 203, 167)
    check(200, 256, 301)
    check(299, 96, 700)
    check(141, 124, 871)
    check(253, 101, 893)
    # Square-ish branch (N > 192 AND N <= M -> 6x32 TILE_N=32 KC=512 tile).
    # Cover square M=N=K, a narrow-N-tall-M corner, an N that is NOT a multiple
    # of TILE_N=32 (N-remainder), and M values (257/300/513) that hit the MR=6
    # M-tail, all with K big enough to span multiple KC=512 k-panels.
    check(256, 256, 256)
    check(512, 512, 512)
    check(512, 256, 512)
    # Large boxes (B ~ 512 KB) now take the pack-B-only path off the box branch:
    # narrow-N (N=128, no partial panel) and a tall box, both with M-tails.
    check(512, 128, 512)          # box512: pack-B-only, M tail (512%6=2)
    check(256, 128, 512)          # tall box: pack-B-only
    check(300, 256, 256)          # M tail (300%6) + square-ish
    # Small-N square-ish: the narrow-TileN pack-B-only fallback (n // 32 tiles).
    check(384, 384, 384)          # sq384: 12 balanced tiles, KC=512 single panel
    check(300, 300, 300)          # M tail (300%6) + N tail (300%32) on the fallback
    check(320, 320, 320)          # sq320: N tail (320%32==0, 10 tiles)
    check(257, 256, 1100)         # M tail + 3 k-panels (512+512+76)
    check(512, 200, 768)          # N=200, NOT a multiple of 32 (N remainder)
    check(513, 224, 600)          # M tail + N=224 + multi-k-panel
    # SHARED_A large-M gate (m>=192 packs A once) on the wide-N (N>K) and tall-K
    # (N<K) branches. Cover the gate boundary (191 off / 192 on) and large M on
    # both orientations, with K spanning multiple k-panels so the shared single
    # pack-of-A's [i-panel][k][MR] layout + pc offset is exercised across panels.
    check(191, 2048, 1100)        # wide-N, just BELOW gate (per-worker pack)
    check(192, 2048, 1100)        # wide-N, AT gate (SHARED_A on)
    check(256, 2048, 1100)        # wide-N, SHARED_A, multi-k-panel + M tail
    check(512, 4096, 2048)        # wide-N, SHARED_A, cache-aware big-KC panel
    check(191, 512, 2048)         # tall-K (N<K), just BELOW gate
    check(192, 512, 2048)         # tall-K, AT gate (SHARED_A on)
    check(257, 512, 2048)         # tall-K, SHARED_A, M tail + multi-k-panel
    check(512, 512, 2048)         # square-ish (N <= M), deep K
    # Tall-K with a small M and an N short of two j-tiles per core: the
    # 16-register cascade's narrow TILE_N rung (reached from 3 cores in f64).
    check(96, 300, 2048)
    check(97, 301, 2050)          # same, with M/N tails and a K-panel tail
    # M = 6 on the 16-register cascade: the 6-row tile on the wide-N small
    # box, the wide-N and tall-K small-M rungs (wide and narrow TILE_N), with
    # N tails and K-panel tails.
    check(6, 1024, 512)           # wide-N small box
    check(6, 1027, 300)           # same, N tail + K-panel tail
    check(6, 4096, 2048)          # wide-N, wide TILE_N rung
    check(6, 1101, 1100)          # wide-N, N tail + K-panel tail
    check(6, 512, 2048)           # tall-K
    check(6, 301, 2050)           # tall-K, narrow TILE_N, N and K tails
    # Tiny total work (wMNK < 2^19) -> the serial _serial_gemm fast path.
    # Cover its edges: 1xK/Mx1/1x1 degenerate dims, N below NR (=16) so only
    # the N-remainder tail runs, N straddling NR, and fully odd dims that hit
    # the M-remainder, full-panel, and N-tail paths at once.
    check(1, 1, 1)
    check(1, 64, 64)
    check(64, 1, 64)
    check(8, 8, 8)
    check(7, 13, 11)
    check(17, 23, 13)
    check(33, 47, 51)
    check(50, 50, 50)
    check(80, 80, 80)
    # Column-tile sweep on one core past 2^20 multiply-adds
    # (`_one_core_sweep_ok`): short K at any N, narrow N with a deeper K, and
    # the f64 column counts that stay on the packed kernel.
    check(18, 3012, 26)
    check(63, 3999, 21)
    check(109, 1501, 16)
    check(377, 87, 72)
    check(601, 109, 110)
    check(100, 499, 200)
    check(250, 85, 110)
    # Copy-as-you-go tiles on one core (`pack_tile_ok`).
    check(32, 384, 384)
    check(27, 421, 170)
    check(103, 135, 412)
    check(45, 60, 600)
    check(33, 722, 1907)          # B past the L2, fetched one tile ahead
    check(29, 251, 1301)
    # The same tiles split over 4 cores (`pack_tile_bands`): one, two and four
    # bands of rows.
    check(22, 542, 738)
    check(35, 501, 1203)          # K past 1000, fetched ahead
    check(50, 201, 160)
    check(111, 501, 333)
    check(201, 203, 199)
    # Column bands on one core (`_one_core_band_ok`): B near and past the L2,
    # K in one chunk and several, N and M tails.
    check(69, 368, 1133)
    check(45, 300, 200)
    check(41, 1403, 513)
    check(97, 701, 1601)
    check(299, 643, 259)
    check(35, 4001, 901)
    # Masked-N partial-panel microkernel (last j-tile of an N-not-a-multiple-of-NR
    # shape). With TILE_N=64, NR=32 the last tile's remainder panel is (N mod 64)
    # wide if that is <= 32, else (N mod 64) - 32. These N sweep the remainder
    # width across every store mask case: a sub-NELTS straddling lane (scalar
    # tail, w=7), exact full lanes (w=8/24), and the worst case w=31 (three full
    # NELTS lanes + a 7-wide scalar tail). Both full-M (300%6==0) and M-tail
    # (257%6==5, exercising the partial panel's own M-remainder block).
    # Wide-N branch (N >= K):
    check(300, 519, 512)          # rem panel = 7  (one straddling lane)
    check(300, 520, 512)          # rem panel = 8  (one full lane)
    check(300, 536, 512)          # rem panel = 24 (three full lanes)
    check(300, 551, 512)          # 2 panels; rem = 7
    check(300, 575, 512)          # 2 panels; rem = 31 (full lanes + scalar tail)
    check(257, 575, 512)          # + M-tail through the partial panel
    check(96, 575, 512)           # small-M (no SHARED_A) partial panel
    check(257, 575, 1100)         # + multi-k-panel accumulation into the panel
    # Square-ish branch (N <= M, N > 192), N not a multiple of NR=32:
    check(512, 479, 512)          # rem = 31, square-ish path
    check(513, 479, 600)          # + M-tail + multi-k-panel, square-ish
    print("all passed")
