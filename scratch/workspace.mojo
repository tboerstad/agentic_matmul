"""A caller-owned scratch buffer for the scratch kernels.

The pack panels and the K-split partial products need megabytes of scratch.
A fresh allocation of that size arrives as untouched pages, and the first
write to each page takes a fault, which would be charged to every call. The
caller keeps one `Workspace` per kernel and passes it in, so the buffer is
allocated once and reused. It only ever grows.
"""

from std.memory.unsafe_pointer import alloc


struct Workspace(Movable):
    var ptr: UnsafePointer[UInt8, MutUntrackedOrigin]
    var cap: Int

    def __init__(out self):
        self.ptr = alloc[UInt8](64, alignment=64)
        self.cap = 64

    def __del__(deinit self):
        self.ptr.free()

    def reserve(mut self, bytes: Int) -> UnsafePointer[UInt8, MutUntrackedOrigin]:
        """A 64-byte-aligned region of at least `bytes` bytes. Its contents
        are whatever the previous call left there."""
        if self.cap < bytes:
            self.ptr.free()
            var cap = (bytes + (1 << 20)) & ~((1 << 20) - 1)
            self.ptr = alloc[UInt8](cap, alignment=64)
            # Touch every page now so the first kernel call does not pay the
            # page faults.
            var i = 0
            while i < cap:
                self.ptr[i] = 0
                i += 4096
            self.cap = cap
        return self.ptr
