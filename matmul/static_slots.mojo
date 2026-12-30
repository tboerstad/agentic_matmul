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
The exceptions are timestamps that callers overwrite, `SLOT_LAST_END` and
`SLOT_RUN_*`; a lost or stale write there only makes one warm-pool guess wrong.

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
# `loop_under_way` in fork_join.mojo: its last ask, and when the unbroken run
# of asks began. Timestamps that callers overwrite, like `SLOT_LAST_END`.
comptime SLOT_RUN_LAST = 12
comptime SLOT_RUN_START = 13

# `amx_core_slots`: when a small bf16 product last asked on this core whether
# the tile unit is awake, and how many asks in a row came close together.
comptime AMX_SLOT_ASK = 0
comptime AMX_SLOT_STREAK = 1
comptime _AMX_CORES = 256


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


@no_inline
def amx_core_slots(core: Int) -> Pointer[Int, MutUntrackedOrigin]:
    """The cache line of zero-initialized words that belongs to `core`, for
    `amx_awake` in amx.mojo. One line per core, because callers write it on
    every ask. Core numbers 256 apart share one, which only makes a guess
    about the tile unit wrong. Not inlined, for the reason `static_slots`
    gives."""
    comptime assert _AMX_CORES == 256, "the count below is 8 words per core"
    var raw = __mlir_op.`pop.global_alloc`[
        name="agentic_matmul_amx_core_slots".value,
        count=__mlir_attr.`2048:index`,
        alignment=__mlir_attr.`64:index`,
        _type=__mlir_type.`!kgen.pointer<index>`,
    ]()
    return Pointer[Int, MutUntrackedOrigin](
        unsafe_from_address=Int(mlir_value=__mlir_op.`pop.pointer_to_index`(raw))
        + (core % _AMX_CORES) * 64
    )


# `loop_slots`: the bf16 products too small to wake the pool for one call
# (see `amx_loop` in amx.mojo). The thread of the last ask, its time, when the
# unbroken run of asks of that thread began and how many there were, when a
# different thread last asked, and when a threaded AMX call last returned.
comptime LOOP_CALLER = 0
comptime LOOP_LAST = 1
comptime LOOP_START = 2
comptime LOOP_COUNT = 3
comptime LOOP_OTHER = 4
comptime LOOP_AMX_END = 5
# `sole_begin` in fork_join.mojo: how many of its calls are running, and when
# two last overlapped. Unrelated to the bf16 words above.
comptime SOLE_ACTIVE = 6
comptime SOLE_OVERLAP = 7


@no_inline
def loop_slots() -> Pointer[Int, MutUntrackedOrigin]:
    """The cache line of zero-initialized words above. Several calling
    threads race on it with plain stores, which only makes a guess about the
    pool wrong. Not inlined, for the reason `static_slots` gives."""
    var raw = __mlir_op.`pop.global_alloc`[
        name="agentic_matmul_loop_slots".value,
        count=__mlir_attr.`8:index`,
        alignment=__mlir_attr.`64:index`,
        _type=__mlir_type.`!kgen.pointer<index>`,
    ]()
    return Pointer[Int, MutUntrackedOrigin](
        unsafe_from_address=Int(mlir_value=__mlir_op.`pop.pointer_to_index`(raw))
    )


@no_inline
def trial_slots(entry: Int) -> Pointer[Int, MutUntrackedOrigin]:
    """The 64 zero-initialized words of one entry of the table in trial.mojo, 64
    entries in all and one more, number 64, for `trial_enter`. Not inlined, for
    the reason `static_slots` gives."""
    var raw = __mlir_op.`pop.global_alloc`[
        name="agentic_matmul_trial_slots".value,
        count=__mlir_attr.`4160:index`,
        alignment=__mlir_attr.`64:index`,
        _type=__mlir_type.`!kgen.pointer<index>`,
    ]()
    return Pointer[Int, MutUntrackedOrigin](
        unsafe_from_address=Int(mlir_value=__mlir_op.`pop.pointer_to_index`(raw))
        + entry * 512
    )
