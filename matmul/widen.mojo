"""f16 through the f32 kernels: widen A and B once, multiply in f32, narrow C.

Without AMX-FP16, f16 under ACCURATE accumulates in f32 anyway, but the f16
cascade reaches only the generic packed routes (most tuned f32 routes are
gated on the dtype) and widens inside the pack, so it ran at 55% of the f32
FMA peak where the f32 cascade on the same shapes runs at 70-85%. Copying A
and B to f32 costs a few percent of the multiply on the shapes it takes.

The f32 copies live in matrices kept across calls (a fresh multi-megabyte
allocation page-faults on every call, ~130 us per MB). One caller at a time
owns them, tracked by an atomic busy flag; a call that finds them taken
returns False and the caller runs the f16 cascade instead.
"""

from matmul.fork_join import fork_join
from matmul.matrix import Matrix
from matmul.static_slots import SLOT_WIDEN, static_slots
from matmul.tile import Tile
from std.atomic import Atomic
from std.collections import Optional
from std.ffi import _Global
from std.math import ceildiv
from std.memory.alloc import unsafe_alloc
from std.sys import num_physical_cores, simd_width_of


struct _WidenCache(Movable):
    var busy: Pointer[Atomic[Int64], MutUntrackedOrigin]
    var a: Matrix[DType.float32]
    var b: Matrix[DType.float32]
    var c: Matrix[DType.float32]

    def __init__(out self):
        var cell = unsafe_alloc[Int64](1)
        cell[0] = 0
        self.busy = cell.unsafe_bitcast[Atomic[Int64]]()
        self.a = Matrix[DType.float32](0, 0)
        self.b = Matrix[DType.float32](0, 0)
        self.c = Matrix[DType.float32](0, 0)


def _make_widen_cache() -> _WidenCache:
    return _WidenCache()


comptime _WIDEN_CACHE = _Global["agentic_matmul_widen_cache", _make_widen_cache]


def _fit(mut m: Matrix[DType.float32], rows: Int, cols: Int):
    """Shape `m` as rows x cols, growing its buffer only when it is short
    (the pages of a kept buffer stay mapped)."""
    var need = rows * cols
    if len(m.data) < need:
        m.data.resize(need, Float32(0))
    m.rows = rows
    m.cols = cols


def _convert[
    src_dt: DType, dst_dt: DType, s_org: Origin, d_org: MutOrigin
](src: Tile[src_dt, s_org], dst: Tile[dst_dt, d_org]):
    """dst = src cast elementwise, both contiguous row-major, split over the
    cores in cache-line-sized chunks."""
    comptime W = 16
    var total = src.rows * src.cols
    var s0 = src.addr(0, 0)
    var d0 = dst.addr(0, 0)
    var chunks = ceildiv(total, W * 64)
    # About 256 KB of f32 per worker before another core joins.
    var nw = max(1, min(num_physical_cores(), total // 65536, chunks))

    def worker(wid: Int) {imm s0, imm d0, imm total, imm chunks, imm nw}:
        var lo = ((wid * chunks) // nw) * W * 64
        var hi = min(total, (((wid + 1) * chunks) // nw) * W * 64)
        var i = lo
        while i + W <= hi:
            (d0 + i).unsafe_store((s0 + i).unsafe_load[width=W]().cast[dst_dt]())
            i += W
        while i < hi:
            d0[i] = s0[i].cast[dst_dt]()
            i += 1

    if nw == 1:
        worker(0)
    else:
        fork_join(worker, nw)


def widen_acquire() -> Optional[Pointer[_WidenCache, MutUntrackedOrigin]]:
    """The kept f32 matrices, now owned by this call, or a null pointer
    (None) when another call holds them. Hand them back with `widen_release`."""
    try:
        var addr = static_slots()[SLOT_WIDEN]
        var cache: Pointer[_WidenCache, MutUntrackedOrigin]
        if addr != 0:
            cache = Pointer[_WidenCache, MutUntrackedOrigin](unsafe_from_address=addr)
        else:
            cache = _WIDEN_CACHE.get_or_create_ptr()
            static_slots()[SLOT_WIDEN] = Int(cache)
        var expected = Int64(0)
        if cache[].busy[].compare_exchange(expected, 1):
            return cache
    except:
        pass
    return None


def widen_release(cache: Pointer[_WidenCache, MutUntrackedOrigin]):
    cache[].busy[].store(0)


def widen_inputs[
    dt: DType
](
    cache: Pointer[_WidenCache, MutUntrackedOrigin],
    a: Matrix[dt],
    b: Matrix[dt],
):
    """Shape the kept matrices for A (m x k), B (k x n) and C (m x n) and
    copy A and B into them as f32."""
    var m = a.rows
    var k = a.cols
    var n = b.cols
    _fit(cache[].a, m, k)
    _fit(cache[].b, k, n)
    _fit(cache[].c, m, n)
    _convert(a.noalias_view(), cache[].a.noalias_view())
    _convert(b.noalias_view(), cache[].b.noalias_view())


def widen_output[
    dt: DType
](cache: Pointer[_WidenCache, MutUntrackedOrigin], mut c: Matrix[dt]):
    """Narrow the kept f32 C into `c`."""
    _convert(cache[].c.noalias_view(), c.noalias_view())
