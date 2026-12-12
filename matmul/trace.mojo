"""Route trace: which parallel driver ran the last GEMM, and at what geometry.

The performance model (`model.mojo`) predicts a GEMM's time from the kernel
family and its blocking parameters. Dispatch picks those per shape, dtype and
machine, so each modeled driver writes its choice here on entry and the model
harness reads it back after one call. The record is eight integer stores
into a process-global cell, taken once per GEMM call next to a thread launch
that costs microseconds.

Drivers that do not record (the serial paths, K-split, thin-N variants, the
row-dot and widening kernels) leave the cell at `ROUTE_OTHER` after a
`clear_route()`, which the model reports as an unmodeled route.
"""

from std.ffi import _Global
from std.memory.unsafe_pointer import alloc

comptime ROUTE_OTHER = 0
comptime ROUTE_PACKED = 1  # packed_gemm: N-parallel j-tiles
comptime ROUTE_GRID = 2  # pack_b_only_2d: balanced column x row-block grid
comptime ROUTE_NOPACK = 3  # nopack_gemm: M-parallel, B read from source
comptime ROUTE_GEMV = 4  # decode_gemv: M = 1, B streamed once
comptime ROUTE_AMX = 5  # amx_bf16_gemm: tile kernel

comptime _SLOTS = 8


struct Route(Copyable, Movable):
    """One GEMM's kernel choice. `lanes` and `ebytes` describe the compute
    dtype (elements per vector, bytes per element), `sbytes` the storage
    dtype. `pack_a` is 0 for source A, 1 for a per-worker pack, 2 for one
    shared pack. Unused fields are 0."""

    var family: Int
    var mr: Int
    var nv: Int
    var lanes: Int
    var ebytes: Int
    var sbytes: Int
    var kc: Int
    var tile_n: Int
    var pack_a: Int

    def __init__(out self):
        self.family = ROUTE_OTHER
        self.mr = 0
        self.nv = 0
        self.lanes = 0
        self.ebytes = 0
        self.sbytes = 0
        self.kc = 0
        self.tile_n = 0
        self.pack_a = 0

    def name(self) -> String:
        if self.family == ROUTE_PACKED:
            if self.pack_a == 0:
                return "pack-B"
            return "packAB" if self.pack_a == 1 else "packAB-shared"
        if self.family == ROUTE_GRID:
            return "grid2d"
        if self.family == ROUTE_NOPACK:
            return "nopack"
        if self.family == ROUTE_GEMV:
            return "gemv"
        if self.family == ROUTE_AMX:
            return "amx"
        return "other"


struct _RouteCell(Movable):
    var slots: UnsafePointer[Int, MutUntrackedOrigin]

    def __init__(out self):
        self.slots = alloc[Int](_SLOTS + 1)
        for i in range(_SLOTS + 1):
            self.slots[i] = 0


def _make_route_cell() -> _RouteCell:
    return _RouteCell()


comptime _ROUTE = _Global["agentic_matmul_route", _make_route_cell]


def record_route(
    family: Int, mr: Int, nv: Int, lanes: Int, ebytes: Int, sbytes: Int,
    kc: Int, tile_n: Int, pack_a: Int,
):
    """Called by a parallel driver on entry."""
    try:
        var s = _ROUTE.get_or_create_ptr()[].slots
        s[0] = family
        s[1] = mr
        s[2] = nv
        s[3] = lanes
        s[4] = ebytes
        s[5] = sbytes
        s[6] = kc
        s[7] = tile_n
        s[8] = pack_a
    except:
        pass


def clear_route():
    record_route(ROUTE_OTHER, 0, 0, 0, 0, 0, 0, 0, 0)


def last_route() -> Route:
    var r = Route()
    try:
        var s = _ROUTE.get_or_create_ptr()[].slots
        r.family = s[0]
        r.mr = s[1]
        r.nv = s[2]
        r.lanes = s[3]
        r.ebytes = s[4]
        r.sbytes = s[5]
        r.kc = s[6]
        r.tile_n = s[7]
        r.pack_a = s[8]
    except:
        pass
    return r^
