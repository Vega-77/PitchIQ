"""Worker scheduling that follows free memory (PIQ_MAP_DYNAMIC, see docs/full-pipeline.md).

The top-down map is 15-16 independent windows a half. `wholemap` used to fix its process
count once, from the RAM free at its start, so a half mapped on 1 or 2 processes for its
whole length however much memory freed up later. `Scheduler` keeps a list of workers and
looks at the machine's free *commit* (what Windows will still promise: the limit minus what
is charged, the number that ran this PC out of memory before; not free RAM) every step:

* a worker is started only when free commit, less what the ball step may still grow into
  (`reserve_gb`: the whole ball peak less what it holds, or, when its stage is known and as
  assumed, only what that stage and the next 30 min can hold: `BallModel`) and what the workers
  started in the last `ramp_s` have not yet claimed, covers one more worker plus `margin_gb`;
* a worker that has finished a window is retired, not given the next one, when free commit
  is under `low_gb` (the workers left finish what they hold; one is always kept);
* a worker that dies (killed, out of memory, a MemoryError in its window) puts its window back
  and starts nothing for `cooldown_s`; a window that kills `max_tries` workers stops the run;
* the first worker may start with less room after `first_wait_s`, once, and only with
  `force_margin_gb` to spare; with less it keeps waiting and says so every `note_every_s`;
* one pool takes the windows of every half, in order.

Nothing here touches the numbers: a window is the same function of the same inputs whichever
worker runs it, so the output is byte-identical to a fixed pool (checked by
tests/test_mapsched.py and the wbt1 comparison in docs/full-pipeline.md).

The scheduler knows nothing of processes: `spawn()` gives a worker with the attributes `task`
(the window it holds, or None) and `started_at`, and the methods `start_task(task)`, `poll()`
(None while the window runs, else ('ok', value), ('error', text) or ('dead', None)), `alive()`
and `stop()`; tests drive it with fakes and a fake memory reading.
"""

from __future__ import annotations

import collections
import ctypes
import sys
import time
from dataclasses import dataclass


def free_commit_gb() -> float:
    """GB of commit still available system-wide (Windows `FreeVirtualMemory`, GlobalMemoryStatusEx's
    ullAvailPageFile). Elsewhere RAM and swap free, which is what the same promise comes to."""
    if sys.platform == 'win32':

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ('dwLength', ctypes.c_ulong),
                ('dwMemoryLoad', ctypes.c_ulong),
                ('ullTotalPhys', ctypes.c_ulonglong),
                ('ullAvailPhys', ctypes.c_ulonglong),
                ('ullTotalPageFile', ctypes.c_ulonglong),
                ('ullAvailPageFile', ctypes.c_ulonglong),
                ('ullTotalVirtual', ctypes.c_ulonglong),
                ('ullAvailVirtual', ctypes.c_ulonglong),
                ('sullAvailExtendedVirtual', ctypes.c_ulonglong),
            ]

        st = MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(st)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            raise OSError('GlobalMemoryStatusEx failed')
        return st.ullAvailPageFile / 2**30
    import psutil

    return (psutil.virtual_memory().available + psutil.swap_memory().free) / 2**30


@dataclass
class Policy:
    each_gb: float = 2.3  # commit one more worker adds: 1.8-2.3 GB measured (wbt, wbr 2026-11)
    margin_gb: float = 4.0  # commit left free after a start: the rest of the PC
    # Under this free (after the reserve) idle workers are retired. 4, not 2 (replay, 2026-12-22): when a
    # ball stage jumps by 5 GB the room falls by 5 at once, so a pool that kept 2 sat near 2 GB at the bottom.
    low_gb: float = 4.0
    max_workers: int = 8
    ramp_s: float = 90.0  # a new worker's commit is counted in full for this long
    cooldown_s: float = 300.0  # after a death: no growth, then back to max_workers
    max_tries: int = 3  # worker deaths one window may cause before the run stops
    first_wait_s: float = 1800.0  # how long the first worker waits for room before it goes anyway
    # The least room that first worker needs even then: what it adds (each_gb) plus 1 GB. Less
    # would leave the PC at zero commit (3 GB free less 2.3 leaves 0.7), and the next allocation
    # anywhere, the game's included, fails. With less room it keeps waiting, and says so.
    force_margin_gb: float = 1.0
    note_every_s: float = 600.0  # how often a pool with no worker says it is still waiting


class SchedulerError(RuntimeError):
    pass


def wait_for_room(
    need_gb: float,
    least_gb: float,
    free_gb=free_commit_gb,
    reserve_gb=lambda: 0.0,
    wait_s: float = 1800.0,
    note=print,
    note_every_s: float = 600.0,
    sleep=time.sleep,
    clock=time.monotonic,
    poll_s: float = 5.0,
) -> float:
    """Block until free commit less the ball's reserve is `need_gb`; after `wait_s` until it is
    `least_gb` (the same rule as the pool's first worker). It never gives up and never raises:
    a PC that stays full is waited out, and the wait is said every `note_every_s`. Seconds waited."""
    t0 = last = clock()
    while True:
        room = free_gb() - reserve_gb()
        now = clock()
        if room >= need_gb or (now - t0 >= wait_s and room >= least_gb):
            return now - t0
        if now - last >= note_every_s:
            last = now
            note(
                f'map sched: waiting for {need_gb:.1f} GB of room ({least_gb:.1f} GB after '
                f'{wait_s / 60:.0f} min), {room:.1f} GB now'
            )
        sleep(poll_s)


# ---- the ball step: which stage it is in, and how much commit it may still grow into ----------------------

BALL_MARK = 'pitchiq.balltrack.ball17'


@dataclass(frozen=True)
class Stage:
    name: str
    hold_gb: (
        float | None
    )  # the most commit its processes hold in this stage; None = the whole ball peak
    typical_s: float  # how long it took on wbt (169 800 frames both halves, PC idle)


# The ball step's stages, in the order ball17 runs them (docs/full-pipeline.md says how each is told apart).
# MEASURED on wbt: the whole step's peak commit (12.5 GB wbt, 11.8 wbr, run.log; the step's `peak_gb`), which
# stage it falls in (bridges + 3D side by side: the only one with two heavy children), and the stage seconds
# marked [M] (ball17/wbt/log.txt). MEASURED on eb, 2026-12-22 (`ball17 eb eb1,eb2 --clicked-gaps`, traced every
# 10 s, the tree's `vms` = private commit, 6 flight_scan workers): cache peak 2.7, tcache 3.0, fits 8.57 (median
# 7.9), bridges 8.05 and bridges+3d 8.9, but those two for ~20 s (2 samples) because --clicked-gaps skips most
# gaps, 3D 1.5 (6 workers; a normal run has 16). Holds are set above the measured peak where the measure was
# too low (fits 7.5 -> 9.5, bridges 5.5 -> 9.0: the dangerous direction) and left where it was only too high
# (cache, tcache, 3d: held at 6.0/6.0/9.0, only the speed of the map pool is lost). The 3D 1.5 GB is believed
# right for 6 workers (psutil children, not detached; 7 small numpy processes at 1 BLAS thread), and the
# ~1 GB free commit seen then came from other jobs (+15 GB of their commit at 04:39), yet it was not proven, so
# 3d stays at 9.0. ESTIMATED: bridges' length (E: bridges at 256 px = wbt's 384 px time x 0.486, SPEED.md; not
# measured at all gaps), the 3d length (wbt, 16 workers; eb took ~1700 s at 6), and bridges+3d's hold, which is
# the whole peak. BallModel treats a stage that holds more than its row says as "the table is wrong" and falls
# back to the whole peak (see BallModel.reserve).
BALL_STAGES = (
    Stage('cache', 6.0, 201),  # hold A (eb M 2.7), length M
    Stage('tcache', 6.0, 246),  # hold A (eb M 3.0), length M
    Stage('fits', 9.5, 2290),  # hold M eb 8.57 + margin (ResNet fits, torch + CUDA), length M
    Stage('bridges', 9.0, 1981),  # hold M eb 8.05 (20 s only) + margin (TAPNext), length E
    Stage('bridges+3d', None, 1001),  # hold M (the overall peak), length M (3D of half 1)
    Stage('3d', 9.0, 822),  # hold A (eb M 1.5 at 6 workers), length M wbt (3D of half 2)
)
BALL_REF_FRAMES = 169_802  # wbt1 82 651 + wbt2 87 151: the frames BALL_STAGES' seconds belong to


def _names(cmd) -> set[str]:
    return {t.replace('\\', '/').rsplit('/', 1)[-1].strip('"\'') for t in cmd}


def classify_stage(cmds) -> str | None:
    """The ball step's stage from the command lines of its whole process tree (one list of arguments
    per process), or None when they say none of them: its own process alone (between two stages), or a
    command line this does not know. `cache.py`/`tcache.py` are the crop caches; `hko.py`, `ball17 _fit`
    and `replay.py` are a round's mining, fits and replay; `ball17 _bridge` the TAPNext bridges; and
    `mk3d` the 3D chain (which runs beside the next half's bridges)."""
    names = set()
    for c in cmds:
        names |= _names(c or ())
    bridge, d3 = '_bridge' in names, any(n.endswith('mk3d') for n in names)
    if bridge and d3:
        return 'bridges+3d'
    if bridge:
        return 'bridges'
    if d3:
        return '3d'
    if '_fit' in names or 'hko.py' in names or 'replay.py' in names:
        return 'fits'
    if 'tcache.py' in names:
        return 'tcache'
    if 'cache.py' in names:
        return 'cache'
    return None


def ball_state(ram: bool = False) -> tuple[bool, float, str | None]:
    """(whether the ball step is running, GB of commit its processes hold, its stage or None). Its steps
    start children whose own command line names ball17 as well (`ball17 _fit`, `ball17 _bridge`), and
    those are also the children of the process that started them: each process is counted once.
    With `ram` the GB held is the resident memory (working set), not the commit."""
    import psutil

    held: dict[int, int] = {}
    cmds: list = []
    found = False
    for p in psutil.process_iter(['cmdline']):
        try:
            if BALL_MARK not in ' '.join(p.info['cmdline'] or ()):
                continue
            found = True
            tree = (p, *p.children(recursive=True))
        except psutil.Error:
            continue
        for q in tree:
            if q.pid in held:
                continue
            try:
                mi = q.memory_info()
                held[q.pid] = mi.rss if ram else mi.vms
                cmds.append((q.info if hasattr(q, 'info') else {'cmdline': q.cmdline()})['cmdline'])
            except psutil.Error:  # it ended between the listing and the reading
                held.pop(q.pid, None)
                continue
    return found, sum(held.values()) / 2**30, (classify_stage(cmds) if found else None)


class BallModel:
    """What the ball step may still grow into, from its stage (replaces one fixed peak).

    `reserve(now, used, stage)`: the most commit the ball can hold within `lookahead_s` (its stage's
    hold, and those of the stages that can start within that time), plus `slack_gb`, less what it holds
    now. A stage can start no sooner than the current one has run `min_frac` of its typical time
    (the time since it was seen to begin, when it was; else it may end at once) and then each next one
    its own `min_frac` x typical x `scale` (the half's frames over BALL_REF_FRAMES). Only lower bounds on
    time are used, so a stage that starts early or a half that runs long cannot make the reserve small.

    The whole peak less what is held (the old rule) is what it returns when
    - the stage is not known (`stage` None or not in the table), or
    - the ball holds more than the table says its stage holds (`over` x hold + `over_gb`): the table is
      then wrong, and stays distrusted for the rest of the run (`note` says so once).
    It is never more than that whole-peak reserve."""

    def __init__(
        self,
        peak_gb: float,
        stages=BALL_STAGES,
        lookahead_s: float = 1800.0,
        min_frac: float = 0.6,
        scale: float = 1.0,
        slack_gb: float = 1.0,
        over: float = 1.10,
        over_gb: float = 0.5,
        note=print,
    ):
        self.peak, self.stages = peak_gb, tuple(stages)
        self.by_name = {s.name: i for i, s in enumerate(self.stages)}
        self.look, self.min_frac, self.scale = lookahead_s, min_frac, max(scale, 0.0)
        self.slack, self.over, self.over_gb, self.note = slack_gb, over, over_gb, note
        self.stage: str | None = None  # the last stage seen
        self.since: float | None = None  # when it was first seen, if its start was seen
        self.distrusted = False

    def hold(self, i: int) -> float:
        h = self.stages[i].hold_gb
        return self.peak if h is None else min(h, self.peak)

    def min_s(self, i: int) -> float:
        return self.min_frac * self.stages[i].typical_s * self.scale

    def peak_ahead(self, i: int, now: float) -> float:
        peak = self.hold(i)
        t = 0.0 if self.since is None else max(0.0, self.min_s(i) - (now - self.since))
        for j in range(i + 1, len(self.stages)):
            if t >= self.look:
                break
            peak = max(peak, self.hold(j))
            t += self.min_s(j)
        return peak

    def reserve(self, now: float, used: float, stage: str | None) -> float:
        full = max(0.0, self.peak - used)
        i = self.by_name.get(stage)
        if self.distrusted or i is None:
            return full
        if stage != self.stage:
            self.since = now if self.stage is not None else None
            self.stage = stage
        if used > self.hold(i) * self.over + self.over_gb:
            self.distrusted = True
            self.note(
                f'map sched: the ball step holds {used:.1f} GB in stage {stage}, more than the '
                f'{self.hold(i):.1f} GB assumed: keeping its whole {self.peak:.1f} GB peak from now on'
            )
            return full
        return min(full, max(0.0, self.peak_ahead(i, now) + self.slack - used))


# ---- the memory trace -------------------------------------------------------------------------------------

TRACE_HEADER = (
    'time,free_commit_gb,free_ram_gb,ball_running,ball_stage,ball_commit_gb,map_workers,reserve_gb'
)


def free_ram_gb() -> float:
    import psutil

    return psutil.virtual_memory().available / 2**30


def trace_row(workers=None, reserve=None, state=None, free=None, ram=None) -> str:
    """One line of the memory trace: time, free commit, free RAM, whether the ball step runs, its stage and
    commit, the map workers now (blank when no pool is looking) and the ball reserve last used (blank too)."""
    running, used, stage = (state or ball_state)()
    free, ram = free or free_commit_gb, ram or free_ram_gb
    w = '' if workers is None else str(workers())
    r = reserve() if reserve else None
    return ','.join(
        (
            time.strftime('%Y-%m-%d %H:%M:%S'),
            f'{free():.2f}',
            f'{ram():.2f}',
            str(int(running)),
            stage or '',
            f'{used:.2f}' if running else '',
            w,
            '' if r is None else f'{r:.2f}',
        )
    )


def trace_loop(path, stop, every_s: float = 30.0, **kw) -> None:
    """Append a trace_row to `path` every `every_s` seconds until `stop` (a threading.Event) is set. The
    header is written when the file is new. Never raises: a failed reading skips that line."""
    import os

    try:
        new = not os.path.exists(path) or os.path.getsize(path) == 0
    except OSError:
        new = True
    while True:
        try:
            line = trace_row(**kw)
            with open(path, 'a', encoding='utf-8') as f:
                if new:
                    f.write(TRACE_HEADER + '\n')
                    new = False
                f.write(line + '\n')
        except Exception:  # the trace is a look at the run, never a way to stop it
            pass
        if stop.wait(every_s):
            return


class Scheduler:
    def __init__(
        self,
        tasks,
        spawn,
        free_gb=free_commit_gb,
        reserve_gb=lambda: 0.0,
        policy: Policy | None = None,
        clock=time.monotonic,
        log=print,
        on_result=None,
        note=None,
    ):
        self.pending = collections.deque(tasks)
        self.total = len(self.pending)
        self.spawn, self.free_gb, self.reserve_gb = spawn, free_gb, reserve_gb
        self.p = policy or Policy()
        self.clock, self.log, self.on_result = clock, log, on_result
        self.note = note or log  # where "still waiting for room" goes (the run log, when given)
        self.last_note = clock()
        self.workers: list = []
        self.results: dict = {}
        self.tries: dict = collections.Counter()
        self.cap = self.p.max_workers
        self.cooldown_until = -1.0
        self.t0 = clock()
        self.deaths = 0
        self.peak_workers = 0
        self.min_free = float('inf')
        self.started = 0
        self.retired = 0

    # -- one look at the machine -------------------------------------------------------------

    def room(self, now: float) -> float:
        """Free commit that one more worker could use: what is free, less the ball's reserve
        and the commit of workers still starting up."""
        ramping = sum(self.p.each_gb for w in self.workers if now - w.started_at < self.p.ramp_s)
        return self.free_gb() - self.reserve_gb() - ramping

    def done(self) -> bool:
        return len(self.results) == self.total

    def step(self) -> bool:
        """Collect, retire or hand out work, maybe start one worker. True once every window is in."""
        now = self.clock()
        self._collect(now)
        if self.done():
            self._stop_all()
            return True
        free = self.free_gb()
        self.min_free = min(self.min_free, free)
        room = self.room(now)
        self._hand_out(room)
        self._grow(now, room)
        self.peak_workers = max(self.peak_workers, len(self.workers))
        return False

    def _collect(self, now: float) -> None:
        for w in list(self.workers):
            if w.task is None:
                if not w.alive():
                    self.workers.remove(w)
                continue
            r = w.poll()
            if r is None:
                continue
            kind, val = r
            task, w.task = w.task, None
            if kind == 'ok':
                self.results[task] = val
                if self.on_result:
                    self.on_result(task, val)
            elif kind == 'error':
                self._stop_all()
                raise SchedulerError(f'window {task} failed:\n{val}')
            else:  # the worker died holding the window
                self.workers.remove(w)
                w.stop()
                self.deaths += 1
                self.tries[task] += 1
                if self.tries[task] >= self.p.max_tries:
                    self._stop_all()
                    raise SchedulerError(f'window {task} killed {self.tries[task]} workers')
                self.pending.appendleft(task)
                self.cap = max(1, len(self.workers))
                self.cooldown_until = now + self.p.cooldown_s
                self.log(
                    f'map sched: a worker died on {task}; its window goes back, '
                    f'at most {self.cap} workers for {self.p.cooldown_s:.0f} s'
                )

    def _hand_out(self, room: float) -> None:
        for w in [w for w in self.workers if w.task is None]:
            if not self.pending:
                self.workers.remove(w)  # nothing left for it: its memory goes back
                w.stop()
            elif room < self.p.low_gb and len(self.workers) > 1:
                self.workers.remove(w)
                w.stop()
                self.retired += 1
                self.log(f'map sched: memory is short ({room:.1f} GB): worker retired')
            else:
                w.task = self.pending.popleft()
                w.start_task(w.task)

    def _grow(self, now: float, room: float) -> None:
        if not self.pending:
            return
        if now >= self.cooldown_until:
            self.cap = self.p.max_workers
        if len(self.workers) >= min(self.cap, self.p.max_workers):
            return
        if now < self.cooldown_until:  # after a death nothing starts, a first worker included
            return
        need = self.p.each_gb + self.p.margin_gb
        fits = room >= need
        # The pool's first worker may not wait for ever: after first_wait_s it goes with less
        # (as the old fixed pool did), but never with less than force_margin_gb to spare, and at
        # most once: `started` counts it, so a later death does not bring this rule back.
        least = self.p.each_gb + self.p.force_margin_gb
        forced = (
            not fits
            and self.started == 0
            and now - self.t0 >= self.p.first_wait_s
            and room >= least
        )
        if not (fits or forced):
            self._say_waiting(now, room, need, least)
            return
        w = self.spawn()
        w.started_at = now
        w.task = self.pending.popleft()
        w.start_task(w.task)
        self.workers.append(w)
        self.started += 1
        self.last_note = now
        why = '' if fits else ' (little room, waited long enough)'
        self.log(f'map sched: worker {len(self.workers)} started, {room:.1f} GB of room{why}')

    def _say_waiting(self, now: float, room: float, need: float, least: float) -> None:
        """A pool with no worker running that cannot start one says so every note_every_s."""
        if self.workers or now - self.last_note < self.p.note_every_s:
            return
        self.last_note = now
        first = (
            f', or {least:.1f} GB once {self.p.first_wait_s / 60:.0f} min have passed'
            if self.started == 0
            else ''
        )
        self.note(
            f'map sched: no map process is running and {room:.1f} GB of room is too little '
            f'(it needs {need:.1f} GB{first}); {len(self.pending)} windows wait'
        )

    def _stop_all(self) -> None:
        for w in self.workers:
            w.stop()
        self.workers = []

    def run(self, sleep=time.sleep, tick_s: float = 3.0) -> dict:
        try:
            while not self.step():
                sleep(tick_s)
        except BaseException:
            self._stop_all()
            raise
        self.log(
            f'map sched: {self.total} windows, up to {self.peak_workers} workers, {self.started} '
            f'started, {self.retired} retired, {self.deaths} died, least free commit '
            f'{self.min_free:.1f} GB'
        )
        return self.results
