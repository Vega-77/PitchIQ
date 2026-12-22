"""Worker scheduling that follows free memory (PIQ_MAP_DYNAMIC, see docs/full-pipeline.md).

The top-down map is 15-16 independent windows a half. `wholemap` used to fix its process
count once, from the RAM free at its start, so a half mapped on 1 or 2 processes for its
whole length however much memory freed up later. `Scheduler` keeps a list of workers and
looks at the machine's free *commit* (what Windows will still promise: the limit minus what
is charged, the number that ran this PC out of memory before; not free RAM) every step:

* a worker is started only when free commit, less what the ball step may still grow into
  (`reserve_gb`) and what the workers started in the last `ramp_s` have not yet claimed,
  covers one more worker plus `margin_gb`;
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
    low_gb: float = 2.0  # under this free (after the reserve) idle workers are retired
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
