"""Query the per-core L2 cache size for matmul cache blocking.

Matmul performance is dominated by how well the working set fits in cache, so
the blocking parameters (KC and the no-pack routing budget) are functions of
the host CPU's L2 size. Rather than hard-coding that number, this module reads
it from the hardware via the x86 `cpuid` instruction: Intel enumerates the
cache hierarchy through the deterministic cache parameters leaf (EAX = 4), and
AMD mirrors the identical encoding at leaf 0x8000001D.

    from matmul.cpu_cache import l2_cache_size

    var l2 = l2_cache_size()   # bytes, or 0 if undetectable

Cache geometry is fixed for the life of the process, so the probe runs at most
once: the first call walks `cpuid` and memoizes the result in a process-global
(`_Global`, thread-safe, lazily initialized). This matters because the matmul
dispatcher queries the L2 size on each call, and a live `cpuid` on every
matmul would sink the tiny shapes.
"""

from matmul.static_slots import SLOT_CORES, SLOT_L2, SLOT_L3, static_slots
from std.ffi import _Global
from std.sys import CompilationTarget, num_physical_cores
from std.sys import inlined_assembly


struct CpuidResult(TrivialRegisterPassable):
    """The four 32-bit registers returned by a `cpuid` call."""

    var eax: UInt32
    var ebx: UInt32
    var ecx: UInt32
    var edx: UInt32


def cpuid(leaf: UInt32, subleaf: UInt32 = 0) -> CpuidResult:
    """Execute the x86 `cpuid` instruction with `leaf` in EAX and `subleaf` in
    ECX. Only valid on x86 hosts, so guard callers with
    `CompilationTarget.is_x86()`."""
    return inlined_assembly[
        "cpuid",
        CpuidResult,
        constraints="={eax},={ebx},={ecx},={edx},{eax},{ecx}",
        has_side_effect=True,
    ](leaf, subleaf)


def _is_amd() -> Bool:
    """Return True if the vendor string from leaf 0 is "AuthenticAMD"."""
    var r = cpuid(0)
    # Vendor string is EBX, EDX, ECX (12 ASCII bytes). "AuthenticAMD" packs to
    # EBX=0x68747541 ('htuA'), EDX=0x69746E65 ('itne'), ECX=0x444D4163 ('DMAc').
    return r.ebx == 0x68747541 and r.edx == 0x69746E65 and r.ecx == 0x444D4163


def _detect_cache_size(want_level: Int) -> Int:
    """Walk the `cpuid` cache-parameter leaf and return the data/unified cache
    size in bytes at `want_level` (2 for L2, 3 for L3), or 0 when it can't be
    determined (non-x86 hosts, or an unsupported leaf)."""
    comptime if not CompilationTarget.is_x86():
        return 0

    var leaf = UInt32(0x8000001D) if _is_amd() else UInt32(4)

    # Walk sub-leaves until cpuid reports a null cache type (no more caches).
    var idx = 0
    while idx < 64:
        var r = cpuid(leaf, UInt32(idx))
        var ctype = Int(r.eax & 0x1F)
        if ctype == 0:  # null: end of the cache list
            break

        var level = Int((r.eax >> 5) & 0x7)
        # Cache type 1 is data, 3 is unified; skip instruction caches.
        if level == want_level and (ctype == 1 or ctype == 3):
            var line_size = Int((r.ebx & 0xFFF) + 1)
            var partitions = Int(((r.ebx >> 12) & 0x3FF) + 1)
            var ways = Int(((r.ebx >> 22) & 0x3FF) + 1)
            var sets = Int(r.ecx) + 1
            return ways * partitions * line_size * sets
        idx += 1

    return 0


def _detect_l2_size() -> Int:
    """The per-core L2 data/unified cache size in bytes, or 0 if undetectable."""
    return _detect_cache_size(2)


def _detect_l3_size() -> Int:
    """The L3 data/unified cache size in bytes, or 0 if undetectable. On Intel
    the L3 is shared, so `cpuid` reports the whole cache; on AMD leaf 0x8000001D
    reports the per-CCX slice."""
    return _detect_cache_size(3)


# Process-global, thread-safe, lazily initialized: the first read runs the
# `cpuid` walk, every later read returns the memoized value.
comptime _L2_SIZE = _Global["agentic_matmul_l2_size", _detect_l2_size]
comptime _L3_SIZE = _Global["agentic_matmul_l3_size", _detect_l3_size]


@always_inline
def l2_cache_size() -> Int:
    """Per-core L2 cache size in bytes, memoized; 0 if undetectable. One
    load of a static word after the first call (see static_slots.mojo)."""
    var v = static_slots()[SLOT_L2]
    if v != 0:
        return v - 1
    return _l2_cache_size_slow()


@no_inline
def _l2_cache_size_slow() -> Int:
    try:
        var v = _L2_SIZE.get_or_create_ptr()[]
        static_slots()[SLOT_L2] = v + 1
        return v
    except:
        # Detection itself never raises; this only guards the global accessor.
        return 0


@always_inline
def l3_cache_size() -> Int:
    """L3 cache size in bytes, memoized; 0 if undetectable."""
    var v = static_slots()[SLOT_L3]
    if v != 0:
        return v - 1
    return _l3_cache_size_slow()


@no_inline
def _l3_cache_size_slow() -> Int:
    try:
        var v = _L3_SIZE.get_or_create_ptr()[]
        static_slots()[SLOT_L3] = v + 1
        return v
    except:
        return 0


@always_inline
def physical_cores() -> Int:
    """`num_physical_cores()` from a static slot: the runtime query costs a
    cold call 2-3 us."""
    var v = static_slots()[SLOT_CORES]
    return v - 1 if v != 0 else _cores_slow()


@no_inline
def _cores_slow() -> Int:
    var cores = num_physical_cores()
    static_slots()[SLOT_CORES] = cores + 1
    return cores
