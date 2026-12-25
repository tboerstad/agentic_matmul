"""A reusable scratch buffer for the kernels' pack workspaces.

A fresh multi-megabyte allocation is handed out as untouched pages, so every
call that allocates its pack buffers pays a page fault per 4 KB on first
write (measured ~130 us per MB, which is a fifth of a 5 ms AMX GEMM). The
workspace keeps one buffer alive across calls and grows it on demand, so the
faults are paid once per process.

One caller at a time owns the buffer, tracked by an atomic busy flag. A call
that finds it taken (a concurrent GEMM on another thread) gets a private
allocation for that call, so correctness never depends on the cache.

The kept buffer serves requests up to `_MAX_KEPT_BYTES`. A larger request
(the full packed copy of a big A under SHARED_A, for example) also gets a
private allocation that `release()` frees, so one huge GEMM cannot pin its
pack buffers for the rest of the process.
"""

from matmul.static_slots import SLOT_WORKSPACE, SLOT_WORKSPACE_HUGE, static_slots
from std.atomic import Atomic
from std.ffi import _Global, external_call
from std.memory.alloc import unsafe_alloc


# The largest request the kept buffer serves, and so the most scratch the
# process holds between calls (plus the 1 MB rounding). The largest pack on
# the benchmark shapes is about 23 MB (the widened shared A of a 512 x 11008
# f16/bf16 operand), so every measured shape reuses the buffer. A GEMM that
# needs more than this allocates and frees per call, as the packed kernels
# did before they used the workspace.
comptime _MAX_KEPT_BYTES = 64 << 20


struct _Workspace(Movable):
    var busy: Pointer[Atomic[Int64], MutUntrackedOrigin]
    var ptr: Pointer[UInt8, MutUntrackedOrigin]
    var cap: Int

    def __init__(out self):
        # Atomic is not movable, so the flag lives in its own heap cell (an
        # Atomic is layout-identical to its integer, and zero means free).
        var cell = unsafe_alloc[Int64](1)
        cell[0] = 0
        self.busy = cell.unsafe_bitcast[Atomic[Int64]]()
        self.ptr = unsafe_alloc[UInt8](64, alignment=64)
        self.cap = 64


def _make_workspace() -> _Workspace:
    return _Workspace()


comptime _WORKSPACE = _Global["agentic_matmul_workspace", _make_workspace]
# A second kept buffer, on transparent huge pages from 4 MB, for the AMX
# sweeps that hold a packed B group of up to half the L2 (`Scratch(bytes,
# huge=True)`). It is kept apart so every other call keeps the ordinary
# buffer as it was before: with one shared buffer, small plain AMX calls right
# after a pieces call landed on the regrown huge-page buffer and read
# 0.83-0.92x (review, GNR).
comptime _WORKSPACE_HUGE = _Global["agentic_matmul_workspace_huge", _make_workspace]


@always_inline
def _workspace(huge: Bool) raises -> Pointer[_Workspace, MutUntrackedOrigin]:
    """The kept buffer's state: its `_Global`, through the static slot that
    memoizes the lookup (see static_slots.mojo)."""
    var slot = SLOT_WORKSPACE_HUGE if huge else SLOT_WORKSPACE
    var addr = static_slots()[slot]
    if addr != 0:
        return Pointer[_Workspace, MutUntrackedOrigin](unsafe_from_address=addr)
    return _workspace_slow(huge)


@no_inline
def _workspace_slow(huge: Bool) raises -> Pointer[_Workspace, MutUntrackedOrigin]:
    var ws = (
        _WORKSPACE_HUGE.get_or_create_ptr() if huge
        else _WORKSPACE.get_or_create_ptr()
    )
    static_slots()[SLOT_WORKSPACE_HUGE if huge else SLOT_WORKSPACE] = Int(ws)
    return ws


# The address in a `Scratch` of 0 bytes.
comptime _NO_BYTES = 64


struct Scratch:
    """A 64-byte-aligned scratch region for the duration of one GEMM call.
    `release()` hands it back (or frees it when it was a private allocation:
    the workspace was busy, or the request was above `_MAX_KEPT_BYTES`).
    With 0 bytes it takes nothing, and `ptr` must not be read."""

    var ptr: Pointer[UInt8, MutUntrackedOrigin]
    var shared: Bool

    var huge: Bool

    def __init__(out self, bytes: Int, huge: Bool = False):
        self.shared = False
        self.huge = huge
        if bytes == 0:
            self.ptr = Pointer[UInt8, MutUntrackedOrigin](unsafe_from_address=_NO_BYTES)
            return
        if bytes <= _MAX_KEPT_BYTES:
            try:
                var ws = _workspace(huge)
                var expected = Int64(0)
                if ws[].busy[].compare_exchange(expected, 1):
                    if ws[].cap < bytes:
                        ws[].ptr.unsafe_free()
                        # Round up so near-equal sizes share one buffer.
                        var cap = (bytes + (1 << 20)) & ~((1 << 20) - 1)
                        # The huge-page buffer from 4 MB: a packed bf16 B
                        # group held in the L2 then sits on physically
                        # contiguous memory, so its lines spread evenly over
                        # the L2 sets whatever 4 KB pages the process was
                        # given (2048^3 bf16 ran 0.96-1.09x of main from
                        # process to process on 4 KB pages, 1.11-1.12x on a
                        # huge page).
                        if huge and cap >= (4 << 20):
                            cap = (cap + (2 << 20) - 1) & ~((2 << 20) - 1)
                            ws[].ptr = unsafe_alloc[UInt8](cap, alignment=2 << 20)
                            _ = external_call["madvise", Int32](
                                ws[].ptr, cap, Int32(14)
                            )
                        else:
                            ws[].ptr = unsafe_alloc[UInt8](cap, alignment=64)
                        ws[].cap = cap
                    self.ptr = ws[].ptr
                    self.shared = True
                    return
            except:
                pass
        self.ptr = unsafe_alloc[UInt8](bytes, alignment=64)

    def release(self):
        if Int(self.ptr) == _NO_BYTES:
            return
        if self.shared:
            try:
                _workspace(self.huge)[].busy[].store(0)
            except:
                pass
        else:
            self.ptr.unsafe_free()
