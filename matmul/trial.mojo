"""Two or three kernels for one shape, timed in the caller's own calls.

For some shapes the fastest route changes with the machine, and on one machine
with the hour (docs/DESIGN.md, "Timing the routes at run time"). No rule on M, N
and K gets those right. Here the first calls of a shape in a loop take turns
between the routes and the medians decide. A route has to win two trials in
a row to take over, since the first calls of a program can run at half speed
(f32 1603x88x116 118 us, then 58 us). Then the choice stands for a while, at
most `_HOLD` calls of that shape, before the routes meet again.

The choice holds for the loop it was timed in. Calls with pauses find sleeping
cores, and calls from several threads find busy ones: there the winner of a loop
lost up to 2.7x (f16 32x64x128 from 4 threads). So a caller asks `trial_enter`
first, and without its yes runs the default route.

Then it asks `trial_begin` which route to run, runs it, and hands the ticket to
`trial_end`, and in any case ends with `trial_leave`. A shape that is called a
few times stays on its default route.

The state is a table of static words, one entry per hash of dtype and shape. Two
shapes with the same hash start each other's trial over, and threads that race on
an entry can spoil a trial. Both only cost speed.
"""
from std.bit import pop_count
from std.atomic import Atomic
from std.time import perf_counter_ns

from matmul.amx import _ticks_and_core
from matmul.static_slots import trial_slots

# Turns of `_TURN` calls, the first of them repeated for `settle` ns and not
# counted: it finds the caches as the other route left them. A route on all cores
# after one on a single core needs 50 us and more until the others are up and at full
# speed (f16 32x64x128 4.5 us, then 2.4 us), and a tile kernel on one core needs some
# dozen calls (bf16 32x512x64 4.8 us, then 3.9 us).
comptime _TURN = 4
comptime _ROUNDS = 3
comptime _SAMPLES = (_TURN - 1) * _ROUNDS
# Calls the default route gets before a trial starts, so that a short burst never
# leaves it.
comptime _LEAD = 8
# Calls between two trials: `_PAUSE` before a second one that has to confirm the
# first, and otherwise 200, four times as many after every trial up to `_HOLD`.
comptime _PAUSE = 50
comptime _HOLD = 51_200
# The route in place stays unless another one takes under 95% of its time.
comptime _MARGIN = 95
comptime MAX_ROUTES = 4

# Words of an entry. A key is never 0, which marks an entry never used.
comptime _KEY = 0
comptime _COUNT = 1
comptime _PLACE = 2
# How many trials there were, and the route that won the last one without taking
# over, + 1.
comptime _TRIALS = 4
comptime _RIVAL = 5
# The routes still in the race, as bits. From the third trial on one that took over
# 1.5 times as long as the winner sits out, until only one is left: then the
# next trial comes after `_HOLD` calls and has all of them again.
comptime _LIVE = 6
# When the turn under way began, 0 between turns.
comptime _SINCE = 7
comptime _FIRST = 8

comptime _Words = Pointer[Int, MutUntrackedOrigin]


@fieldwise_init
struct TrialTicket(ImplicitlyCopyable, Movable):
    """What `trial_begin` said."""

    var route: Int
    """The number of the route to run."""
    var sample: Int
    """The address of the word this call's time goes to, 0 for none."""
    var entry: Int
    """The address of the entry when this call ends a trial, 0 otherwise."""
    var routes: Int
    var start: Int


# Words of entry 64: how many calls are between `trial_enter` and `trial_leave`,
# when two last were, and when the last one left, in ticks of the time stamp counter
# (2-3 GHz on the AVX-512 parts that use this).
comptime _ACTIVE = 0
comptime _OVERLAP = 1
comptime _LEFT = 8
comptime _ALONE_TICKS = 25_000_000
comptime _GAP_TICKS = 60_000


@no_inline
def trial_enter() -> Bool:
    """Whether this call is one of a loop from a single thread: the last call that
    had a choice of routes ended less than about 25 us ago, and none
    overlapped with another in the last 10 ms. `trial_leave` has to follow."""
    var s = trial_slots(64)
    var now = _ticks_and_core()[0]
    if s.unsafe_bitcast[Atomic[Int64]]()[].fetch_add(1) > 0:
        s[_OVERLAP] = now
        return False
    return now - s[_LEFT] < _GAP_TICKS and now - s[_OVERLAP] > _ALONE_TICKS


@no_inline
def trial_leave():
    """The call that asked `trial_enter` is done."""
    var s = trial_slots(64)
    s[_LEFT] = _ticks_and_core()[0]
    _ = s.unsafe_bitcast[Atomic[Int64]]()[].fetch_sub(1)


@no_inline
def trial_begin(tag: Int, m: Int, n: Int, k: Int, routes: Int, default: Int, settle: Int) -> TrialTicket:
    """Which route this call of the shape runs, out of those whose bit is set in
    `routes` (numbers 0 to 3, `default` among them). `tag` (1 to 7) tells apart
    dtypes and sets of routes. M, N and K are under 2^20."""
    var key = (((tag << 20 | m) << 20) | n) << 20 | k
    var h = (key ^ (key >> 29)) * 0x1E3779B97F4A7C15
    var e = trial_slots((h >> 40) & 63)
    if e[_KEY] != key:
        e[_KEY] = key
        e[_COUNT] = -_LEAD
        e[_SINCE] = 0
        e[_LIVE] = routes
        e[_PLACE] = default
        e[_TRIALS] = 0
        e[_RIVAL] = 0
        return TrialTicket(default, 0, 0, 0, 0)
    var count = e[_COUNT]
    var place = e[_PLACE]
    # Below 0 the calls until the next trial.
    if count < 0:
        e[_COUNT] = count + 1
        return TrialTicket(place, 0, 0, 0, 0)
    var live = e[_LIVE] & routes | (1 << place)
    var calls = pop_count(live) * _TURN * _ROUNDS
    if count >= calls:
        # Another thread took the last call of the trial.
        e[_COUNT] = -_PAUSE
        return TrialTicket(place, 0, 0, 0, 0)
    var turn = count // _TURN
    var step = count % _TURN
    var sides = calls // (_TURN * _ROUNDS)
    var left = turn % sides
    var route = 0
    while True:
        if (live >> route) & 1 == 1:
            if left == 0:
                break
            left -= 1
        route += 1
    var now = Int(perf_counter_ns())
    if step == 0:
        var since = e[_SINCE]
        if since == 0:
            e[_SINCE] = now
        if since == 0 or now - since < settle:
            return TrialTicket(route, 0, 0, 0, 0)
        e[_SINCE] = 0
        step = 1
        count += 1
    e[_COUNT] = count + 1
    var at = _FIRST + route * _SAMPLES + (turn // sides) * (_TURN - 1) + (step - 1)
    var last = Int(e) if count == calls - 1 else 0
    return TrialTicket(route, Int(e + at), last, live, now)


@always_inline
def trial_end(t: TrialTicket):
    """The call that `trial_begin` gave this ticket is done."""
    if t.sample != 0:
        _note(t)


def _median(p: _Words) -> Int:
    for i in range(1, _SAMPLES):
        var v = p[i]
        var j = i
        while j > 0 and p[j - 1] > v:
            p[j] = p[j - 1]
            j -= 1
        p[j] = v
    return p[_SAMPLES // 2]


@no_inline
def _note(t: TrialTicket):
    _Words(unsafe_from_address=t.sample)[0] = Int(perf_counter_ns()) - t.start
    if t.entry == 0:
        return
    var e = _Words(unsafe_from_address=t.entry)
    var place = e[_PLACE]
    var least = 0
    var best = place
    for r in range(MAX_ROUTES):
        if (t.routes >> r) & 1 == 1:
            var time = 100 * _median(e + (_FIRST + r * _SAMPLES))
            if r == place:
                time = _MARGIN * time // 100
            if least == 0 or time < least:
                least = time
                best = r
    var trials = e[_TRIALS]
    e[_TRIALS] = trials + 1
    var wait = min(200 << min(2 * trials, 10), _HOLD)
    if best == place:
        e[_RIVAL] = 0
    elif e[_RIVAL] == best + 1:
        e[_RIVAL] = 0
        e[_PLACE] = best
    else:
        e[_RIVAL] = best + 1
        wait = _PAUSE
    if trials >= 2:
        var live = 0
        for r in range(MAX_ROUTES):
            # The median is in the middle of the sorted samples.
            if (t.routes >> r) & 1 == 1 and 200 * e[_FIRST + r * _SAMPLES + _SAMPLES // 2] <= 3 * least:
                live |= 1 << r
        if pop_count(live) < 2:
            live = (1 << MAX_ROUTES) - 1
            wait = _HOLD
        e[_LIVE] = live
    e[_COUNT] = -wait
