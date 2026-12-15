"""Caller-owned scratch buffer reused across generated kernel calls."""

from std.memory.alloc import unsafe_alloc


struct Workspace(Movable):
    """Reusable 64-byte-aligned scratch buffer with eager page pre-touch."""

    var ptr: Pointer[UInt8, MutUntrackedOrigin]
    var cap: Int

    def __init__(out self):
        self.ptr = unsafe_alloc[UInt8](64, alignment=64)
        self.cap = 64

    def __deinit__(deinit self):
        self.ptr.unsafe_free()

    def reserve(mut self, bytes: Int) -> Pointer[UInt8, MutUntrackedOrigin]:
        """Return a 64-byte-aligned pointer to at least `bytes` bytes."""
        if self.cap < bytes:
            self.ptr.unsafe_free()
            var cap = (bytes + (1 << 20) - 1) & ~((1 << 20) - 1)
            self.ptr = unsafe_alloc[UInt8](cap, alignment=64)
            var i = 0
            while i < cap:
                self.ptr[unsafe_offset=i] = 0
                i += 4096
            self.cap = cap
        return self.ptr
