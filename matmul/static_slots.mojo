"""A few words of static storage, for memoizing process state.

Mojo has no module-level variables, so the library keeps its process state
in `_Global` values (the runtime's registry of named globals). A lookup
there is a call through three shared libraries that hashes the name and
compares strings: about 10 ns back to back, but 2-4 us for the first one
after the thread has slept (20 ms idle; Emerald Rapids KVM guest), when
none of that code and data is in the core's caches and TLBs. A small GEMM
did two to four lookups, so a cold 16 us call spent a fifth of its time
there.

`static_slots()` is the address of 16 zero-initialized words in this
binary's own .bss (`pop.global_alloc`, the MLIR op behind a C `static`):
reading one is a direct call and a load, all within this binary. Each module keeps in its slot
what the lookup returned, the pointer to its `_Global` value or a detected
number, so the registry stays the owner and the single source of truth
(lazy creation, one value per process even when two shared libraries carry
this code), and only the first use per slot pays for the lookup.

A slot is written with one plain word store of a value that never changes
afterwards, so threads racing on the first use store the same word and a
reader sees either 0 (and looks the value up itself) or the final value.
The exceptions are `SLOT_LAST_END`, `SLOT_AMX_ASK`, `SLOT_AMX_STREAK` and
`SLOT_AMX_CORE`, which callers overwrite; a lost or stale write there only makes one guess wrong
about whether the pool or the tile unit is warm.

The slots must not be read after the runtime has destroyed its globals
(the end of `main`); nothing in the library runs then except the pool's
helpers, which use only heap memory handed to them (see fork_join.mojo).
"""

# First cache line: what a small call reads.
# Pointers to `_Global` values (0 until first use).
comptime SLOT_SHARED = 0
comptime SLOT_POOL = 1
comptime SLOT_WIDEN = 2
# Detected numbers, stored as value + 1 (0 until first use).
comptime SLOT_L2 = 3
comptime SLOT_AMX_BF16 = 4
comptime SLOT_AMX_FP16 = 5
# The pool's spin window + 1, and when the last pooled call returned or
# `pool_is_warm` was last asked (see fork_join.mojo). Kept here rather than
# in the pool's shared state so a cold ask touches this one line.
comptime SLOT_SPIN = 6
comptime SLOT_LAST_END = 7
# Second cache line.
comptime SLOT_WORKSPACE = 8
comptime SLOT_WORKSPACE_HUGE = 9
comptime SLOT_L3 = 10
# The number of physical cores + 1 (see dispatch.mojo).
comptime SLOT_CORES = 11
# When a small bf16 product last asked whether the tile unit is awake, how many
# asks in a row came close together, and the core of the last one + 1 (see
# `amx_awake` in amx.mojo).
comptime SLOT_AMX_ASK = 12
comptime SLOT_AMX_STREAK = 13
comptime SLOT_AMX_CORE = 14


@no_inline
def static_slots() -> Pointer[Int, MutUntrackedOrigin]:
    """The address of the 16 static words (two cache lines). Not inlined:
    every copy of the op below would get a global of its own (the compiler
    emits one per use, renamed `..._0`, `..._1`, ...), so this function is
    the op's only use and callers pay a direct call to a two-instruction
    function."""
    var raw = __mlir_op.`pop.global_alloc`[
        name="agentic_matmul_static_slots".value,
        count=__mlir_attr.`16:index`,
        alignment=__mlir_attr.`64:index`,
        _type=__mlir_type.`!kgen.pointer<index>`,
    ]()
    return Pointer[Int, MutUntrackedOrigin](
        unsafe_from_address=Int(mlir_value=__mlir_op.`pop.pointer_to_index`(raw))
    )
