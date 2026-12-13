"""Caller-owned scratch buffer reused across generated kernel calls."""

from std.memory.unsafe_pointer import alloc


struct Workspace(Movable):
    """Reusable 64-byte-aligned scratch buffer with eager page pre-touch."""

    var ptr: UnsafePointer[UInt8, MutUntrackedOrigin]
    var cap: Int

    def __init__(out self):
        self.ptr = alloc[UInt8](64, alignment=64)
        self.cap = 64

    def __del__(deinit self):
        self.ptr.free()

    def reserve(mut self, bytes: Int) -> UnsafePointer[UInt8, MutUntrackedOrigin]:
        """Return a 64-byte-aligned pointer to at least `bytes` bytes."""
        if self.cap < bytes:
            self.ptr.free()
            var cap = (bytes + (1 << 20)) & ~((1 << 20) - 1)
            self.ptr = alloc[UInt8](cap, alignment=64)
            var i = 0
            while i < cap:
                self.ptr[i] = 0
                i += 4096
            self.cap = cap
        return self.ptr
