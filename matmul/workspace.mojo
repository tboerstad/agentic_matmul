"""A reusable scratch buffer for the kernels' pack workspaces.

A fresh multi-megabyte allocation is handed out as untouched pages, so every
call that allocates its pack buffers pays a page fault per 4 KB on first
write (measured ~130 us per MB, which is a fifth of a 5 ms AMX GEMM). The
workspace keeps one buffer alive across calls and grows it on demand, so the
faults are paid once per process.

One caller at a time owns the buffer, tracked by an atomic busy flag. A call
that finds it taken (a concurrent GEMM on another thread) gets a private
allocation for that call, so correctness never depends on the cache.
"""

from std.atomic import Atomic
from std.ffi import _Global
from std.memory.unsafe_pointer import alloc


struct _Workspace(Movable):
    var busy: UnsafePointer[Atomic[DType.int64], MutUntrackedOrigin]
    var ptr: UnsafePointer[UInt8, MutUntrackedOrigin]
    var cap: Int

    def __init__(out self):
        # Atomic is not movable, so the flag lives in its own heap cell (an
        # Atomic is layout-identical to its integer, and zero means free).
        var cell = alloc[Int64](1)
        cell[0] = 0
        self.busy = cell.bitcast[Atomic[DType.int64]]()
        self.ptr = alloc[UInt8](64, alignment=64)
        self.cap = 64


def _make_workspace() -> _Workspace:
    return _Workspace()


comptime _WORKSPACE = _Global["agentic_matmul_workspace", _make_workspace]


struct Scratch:
    """A 64-byte-aligned scratch region for the duration of one GEMM call.
    `release()` hands it back (or frees it when it was a private fallback)."""

    var ptr: UnsafePointer[UInt8, MutUntrackedOrigin]
    var shared: Bool

    def __init__(out self, bytes: Int):
        self.shared = False
        try:
            var ws = _WORKSPACE.get_or_create_ptr()
            var expected = Int64(0)
            if ws[].busy[].compare_exchange(expected, 1):
                if ws[].cap < bytes:
                    ws[].ptr.free()
                    # Round up so near-equal sizes share one buffer.
                    var cap = (bytes + (1 << 20)) & ~((1 << 20) - 1)
                    ws[].ptr = alloc[UInt8](cap, alignment=64)
                    ws[].cap = cap
                self.ptr = ws[].ptr
                self.shared = True
                return
        except:
            pass
        self.ptr = alloc[UInt8](bytes, alignment=64)

    def release(self):
        if self.shared:
            try:
                _WORKSPACE.get_or_create_ptr()[].busy[].store(0)
            except:
                pass
        else:
            self.ptr.free()
