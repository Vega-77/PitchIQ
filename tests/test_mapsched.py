"""pitchiq/mapsched.py: map workers that follow free commit, run on fakes and a fake clock.

Also the map file's atomic write and resume, and the switch (PIQ_MAP_DYNAMIC) that stays off."""

import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pitchiq import mapsched
from pitchiq.balltrack import ball17
from pitchiq.cli import preflight
from pitchiq.cli import process_match as pm
from pitchiq.mapsched import Policy, Scheduler, SchedulerError

POLICY = Policy(each_gb=2.0, margin_gb=4.0, low_gb=2.0, max_workers=4, ramp_s=10, cooldown_s=60)


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class FakeWorker:
    """Holds a window for `length` seconds of the fake clock; `die_on` windows kill it."""

    def __init__(self, clock, length, die_on, born):
        self.clock, self.length, self.die_on = clock, length, die_on
        self.task, self.started_at, self.began, self.stopped = None, 0.0, None, False
        born.append(self)

    def start_task(self, task):
        self.began = self.clock()

    def poll(self):
        if self.task in self.die_on and self.die_on[self.task] > 0:
            self.die_on[self.task] -= 1
            return ('dead', None)
        if self.clock() - self.began >= self.length:
            return ('ok', ('result', self.task))
        return None

    def alive(self):
        return not self.stopped

    def stop(self):
        self.stopped = True


def make(tasks, mem, reserve=lambda: 0.0, length=10.0, die_on=None, policy=POLICY, on_result=None):
    """A scheduler on a fake clock. `mem(t)` is the free commit with no worker running; each
    worker takes EACH GB of it, as a real one does."""
    clock, born, log, held = Clock(), [], [], []
    s = Scheduler(
        tasks,
        lambda: FakeWorker(clock, length, die_on or {}, born),
        free_gb=lambda: mem(clock.t) - EACH * len(held[0].workers),
        reserve_gb=reserve,
        policy=policy,
        clock=clock,
        log=log.append,
        on_result=on_result,
    )
    held.append(s)
    return s, clock, born, log


EACH = POLICY.each_gb


def drive(s, clock, seconds, tick=1.0, check=None):
    """Step the scheduler every `tick` fake seconds until done; `check` sees each step."""
    for _ in range(int(seconds / tick)):
        clock.t += tick
        done = s.step()
        if check:
            check(s)
        if done:
            return True
    return False


TASKS = [('t1', i, i + 1) for i in range(12)]
MANY = [('t1', i, i + 1) for i in range(60)]


def test_it_grows_as_memory_frees_up():
    free = lambda t: 7.0 if t < 30 else 40.0  # noqa: E731 - room for 1 worker, then for all
    s, clock, born, _ = make(TASKS, free, length=40.0)
    seen = []
    assert drive(s, clock, 600, check=lambda s: seen.append(len(s.workers)))
    assert max(seen[:25]) == 1 and seen[24] == 1  # one while memory is short
    assert max(seen) == POLICY.max_workers  # all it may have once it is free
    assert len(s.results) == len(TASKS)


def test_it_counts_the_workers_still_starting_before_the_next_start():
    # room for 4 workers of 2 GB with the 4 GB margin left: 12 GB. A fresh worker's 2 GB are not in
    # the reading yet, so at most one more may start per ramp, and never past what fits
    s, clock, _, _ = make(TASKS, lambda t: 12.0, length=1000.0)
    for _ in range(60):
        clock.t += 1
        s.step()
    assert len(s.workers) == 4


def test_it_never_starts_a_worker_the_memory_cannot_hold():
    mem = lambda t: 8.0 + 6.0 * (t % 40 > 20)  # noqa: E731 - swings between 8 and 14 GB free
    s, clock, born, _ = make(MANY, mem, length=25.0)
    room_at_start = []
    orig = s.spawn

    def spawn():
        room_at_start.append(s.room(clock()))
        return orig()

    s.spawn = spawn
    most = []
    assert drive(s, clock, 3000, check=lambda s: most.append(len(s.workers)))
    assert room_at_start and all(x >= POLICY.each_gb + POLICY.margin_gb for x in room_at_start)
    assert max(most) <= POLICY.max_workers


def test_the_balls_reserve_counts_and_lifting_it_lets_the_pool_grow():
    reserve = [12.0]
    s, clock, born, _ = make(TASKS, lambda t: 24.0, reserve=lambda: reserve[0], length=1000.0)
    for _ in range(60):
        clock.t += 1
        s.step()
    # 24 - 12 = 12 GB of room: (12 - 4) / 2 = 4 workers would fit... with the reserve held
    # at 18 only one does
    assert len(s.workers) == 4
    reserve[0] = 19.0  # the ball's reserve grows (its 3D stage): no new start
    n = len(s.workers)
    for _ in range(30):
        clock.t += 1
        s.step()
    assert len(s.workers) <= n
    reserve[0] = 0.0  # the ball step ended
    for _ in range(30):
        clock.t += 1
        s.step()
    assert len(s.workers) == POLICY.max_workers


def test_the_reserve_keeps_the_pool_small_while_the_ball_runs():
    s, clock, born, _ = make(TASKS, lambda t: 24.0, reserve=lambda: 15.0, length=1000.0)
    for _ in range(60):
        clock.t += 1
        s.step()
    assert len(s.workers) == 2  # (24 - 15 - 4) / 2 = 2.5


def test_it_shrinks_when_memory_gets_short():
    level = [60.0]
    s, clock, born, log = make(MANY, lambda t: level[0], length=5.0)
    for _ in range(30):
        clock.t += 1
        s.step()
    assert len(s.workers) == POLICY.max_workers
    level[0] = 5.0  # the game starts
    for _ in range(40):
        clock.t += 1
        s.step()
    assert len(s.workers) == 1  # the finished workers were let go, one is kept
    assert s.retired >= POLICY.max_workers - 1
    assert any('memory is short' in line for line in log)
    level[0] = 60.0
    assert drive(s, clock, 600)
    assert len(s.results) == len(MANY)  # and it still finishes


def test_it_lets_the_last_workers_go_when_no_window_is_left():
    s, clock, born, _ = make(TASKS[:2], lambda t: 60.0, length=3.0)
    assert drive(s, clock, 60)
    assert all(w.stopped for w in born)


def test_it_survives_a_worker_dying():
    die = {TASKS[3]: 1}  # the worker holding this window dies once
    s, clock, born, log = make(TASKS, lambda t: 60.0, die_on=die)
    assert drive(s, clock, 600)
    assert set(s.results) == set(TASKS)  # every window came in, the one that died too
    assert s.deaths == 1 and any('died' in line for line in log)
    assert s.tries[TASKS[3]] == 1


def test_a_death_holds_the_pool_for_a_while():
    die = {TASKS[0]: 1}
    s, clock, born, _ = make(TASKS, lambda t: 60.0, die_on=die, length=30.0)
    clock.t = 1
    for _ in range(12):  # grow to 4 workers
        clock.t += 1
        s.step()
        if s.deaths:
            break
    assert s.deaths == 1
    alive = len(s.workers)
    assert s.cap == max(1, alive)
    for _ in range(5):  # inside the cooldown it does not grow
        clock.t += 1
        s.step()
        assert len(s.workers) <= max(alive, 1) + 0
    clock.t += POLICY.cooldown_s
    for _ in range(5):
        clock.t += 1
        s.step()
    assert len(s.workers) >= alive  # and then it may


def test_a_window_that_keeps_killing_workers_stops_the_run():
    s, clock, born, _ = make(TASKS, lambda t: 60.0, die_on={TASKS[0]: 99})
    with pytest.raises(SchedulerError, match='killed 3 workers'):
        drive(s, clock, 600)
    assert all(w.stopped for w in born)  # nothing is left running


def test_a_bug_in_a_window_is_said_not_retried():
    s, clock, born, _ = make(TASKS, lambda t: 60.0)
    clock.t = 1
    s.step()
    born[0].poll = lambda: ('error', 'Traceback: boom')
    clock.t = 2
    with pytest.raises(SchedulerError, match='boom'):
        s.step()
    assert all(w.stopped for w in born)


def test_the_first_worker_waits_for_room_then_goes_as_the_fixed_pool_did():
    s, clock, born, _ = make(TASKS[:2], lambda t: 4.0)  # under 6 (a worker and 4 left over)
    for _ in range(100):
        clock.t += 1
        s.step()
    assert not born  # it waits
    clock.t = POLICY.first_wait_s
    s.step()
    assert len(born) == 1  # but a run is not left stuck for ever (it leaves 2 GB, over 1)


def test_a_stopped_run_resumes_from_the_windows_it_finished(tmp_path):
    """on_result is where wholemap keeps what is done: a run stopped halfway leaves those, and
    the next run is given only the rest."""
    done = {}
    s, clock, born, _ = make(TASKS, lambda t: 60.0, on_result=lambda t, v: done.update({t: v}))
    with pytest.raises(KeyboardInterrupt):
        for _ in range(100):
            clock.t += 1
            s.step()
            if len(done) >= 5:
                raise KeyboardInterrupt
    assert 5 <= len(done) < len(TASKS)
    first = dict(done)
    rest = [t for t in TASKS if t not in done]
    s2, clock2, born2, _ = make(rest, lambda t: 60.0, on_result=lambda t, v: done.update({t: v}))
    assert drive(s2, clock2, 300)
    assert set(done) == set(TASKS) and all(done[t] == v for t, v in first.items())
    assert len(born2) >= 1 and sum(1 for _ in s2.results) == len(rest)


def test_free_commit_is_a_number_of_gigabytes():
    g = mapsched.free_commit_gb()
    assert 0 < g < 4096


def test_the_ball_reserve_reads_the_balls_processes(monkeypatch):
    from pitchiq.experiments import wholemap

    def nothing_running():  # not the PC's real processes: a live ball job would show up in them
        return False, 0.0

    r = wholemap.ball_reserve(12.5, time.monotonic(), wait_s=180, read=nothing_running)
    assert r() == 12.5  # not seen yet: the whole peak, for a while
    gone = wholemap.ball_reserve(12.5, time.monotonic() - 1000, read=nothing_running)
    assert gone() == 0.0  # never seen and long past the wait: nothing
    none = wholemap.ball_reserve(0.0, 0.0, read=nothing_running)
    assert none() == 0.0  # no ball step, no reserve


# -- the switches ---------------------------------------------------------------------------


def test_the_switches_are_off_unless_set(monkeypatch):
    assert pm.MAP_DYNAMIC is False
    assert not hasattr(pm, 'EARLY_HANDOFF')  # taken out: the passes hand over as they always did


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setattr(pm, 'DATA', tmp_path)
    monkeypatch.setattr(pm, 'MAPS', tmp_path / 'map')
    monkeypatch.setattr(pm, 'DETS', tmp_path / 'dets')
    (tmp_path / 'map').mkdir()
    (tmp_path / 'dets').mkdir()
    for t in ('zz1', 'zz2'):
        (tmp_path / 'dets' / f'{t}_feat.npz').write_bytes(b'')
    a = SimpleNamespace(game='zz', plan=False, final=False, video=tmp_path / 'v.mp4', lines='white')
    r = pm.Run(a)
    r.logs.mkdir(parents=True)
    r.tell = lambda *a, **k: None
    r.balled = set()
    monkeypatch.setattr(ball17, 'version', lambda t: ball17.VER if t in r.balled else 'hyb90')
    monkeypatch.setattr(preflight, 'map_procs', lambda *a, **k: (2, 'made-up memory'))
    return r


def fake(r):
    seen = []

    def launch(name, args):
        seen.append((name, args))
        with open(r.logs / f'{name}.log', 'a', encoding='utf-8') as f:
            f.write('a fake step\n')
        if name.startswith('map_'):
            for t in [a for a in args if str(a) in r.tags]:
                (pm.MAPS / f'{t}.npz').write_bytes(b'')
        if name.startswith('ball17_'):
            time.sleep(0.05)
            r.balled.update(r.tags)
        return 0

    r.launch = launch
    return seen


def test_with_the_switch_on_both_halves_go_to_one_pool_that_keeps_the_balls_peak(run, monkeypatch):
    monkeypatch.setattr(pm, 'MAP_DYNAMIC', True)
    seen = fake(run)
    pm.step_ball_and_maps(run)
    maps = [(n, a) for n, a in seen if n.startswith('map_')]
    assert len(maps) == 1 and maps[0][0] == 'map_zz1'
    args = list(maps[0][1])
    assert args[1:3] == ['zz1', 'zz2'] and '--dynamic' in args
    assert args[args.index('--ball-reserve-gb') + 1] == pm.BALL_PEAK_GB
    assert all((pm.MAPS / f'{t}.npz').exists() for t in run.tags)


def test_with_the_ball_done_the_pool_keeps_nothing(run, monkeypatch):
    monkeypatch.setattr(pm, 'MAP_DYNAMIC', True)
    run.balled.update(run.tags)
    seen = fake(run)
    pm.step_ball_and_maps(run)
    args = list(seen[0][1])
    assert args[args.index('--ball-reserve-gb') + 1] == 0.0


def test_with_the_switch_on_a_half_already_mapped_is_left_out(run, monkeypatch):
    monkeypatch.setattr(pm, 'MAP_DYNAMIC', True)
    (pm.MAPS / 'zz1.npz').write_bytes(b'')
    seen = fake(run)
    pm.step_ball_and_maps(run)
    args = list(next(a for n, a in seen if n.startswith('map_')))
    assert 'zz1' not in args and 'zz2' in args


# -- the 90 s allowance for workers that have just started -------------------------------------


def make_lagging(tasks, total_gb, length=1000.0, policy=POLICY):
    """Free commit as Windows shows it: a worker's memory is in the reading only once it has run
    for `ramp_s` (before that it is still growing into what it will hold)."""
    clock, born, log, held = Clock(), [], [], []
    s = Scheduler(
        tasks,
        lambda: FakeWorker(clock, length, {}, born),
        free_gb=lambda: (
            total_gb
            - EACH * sum(1 for w in held[0].workers if clock.t - w.started_at >= policy.ramp_s)
        ),
        policy=policy,
        clock=clock,
        log=log.append,
    )
    held.append(s)
    return s, clock, born, log


def test_workers_that_have_just_started_are_counted_in_full_for_the_ramp():
    # 7 GB free fits one worker (2 + 4 left over = 6), not two: 7 - 2 = 5. A new worker's 2 GB
    # are not in the reading for 10 s, so without the allowance three more start in that time
    s, clock, born, _ = make_lagging(TASKS, 7.0)
    for _ in range(60):
        clock.t += 1
        s.step()
    assert len(born) == 1


# -- the ball's reserve, once the ball step is seen -----------------------------------------------


def test_the_reserve_is_the_peak_less_what_the_ball_holds_and_zero_once_it_is_gone():
    from pitchiq.experiments import wholemap

    clock, state = Clock(), [(False, 0.0)]
    r = wholemap.ball_reserve(12.5, 0.0, wait_s=180, every_s=10, read=lambda: state[0], clock=clock)
    assert r() == 12.5  # not seen yet: the whole peak
    clock.t = 20
    state[0] = (True, 4.0)
    assert r() == pytest.approx(8.5)  # seen holding 4 GB: it may still grow by 8.5
    clock.t = 25
    state[0] = (True, 9.0)
    assert r() == pytest.approx(8.5)  # read at most every 10 s
    clock.t = 40
    assert r() == pytest.approx(3.5)
    clock.t = 60
    state[0] = (True, 20.0)
    assert r() == 0.0  # past the peak: nothing left to keep, never negative
    clock.t = 80
    state[0] = (False, 0.0)
    assert r() == 0.0  # seen, and gone: the step ended, nothing is kept (not the peak again)


def test_a_ball_that_never_shows_up_is_waited_for_only_so_long():
    from pitchiq.experiments import wholemap

    clock = Clock()
    r = wholemap.ball_reserve(
        12.5, 0.0, wait_s=180, every_s=10, read=lambda: (False, 0.0), clock=clock
    )
    clock.t = 100
    assert r() == 12.5
    clock.t = 200
    assert r() == 0.0


class FakeProc:
    def __init__(self, pid, cmdline, vms_gb, children=()):
        self.pid, self.info, self.vms, self._children = pid, {'cmdline': cmdline}, vms_gb, children

    def children(self, recursive=False):
        return list(self._children)

    def memory_info(self):
        return SimpleNamespace(vms=int(self.vms * 2**30))


def test_the_balls_children_that_name_ball17_too_are_counted_once(monkeypatch):
    """`ball17 _fit` is a child of ball17 and its command line names ball17 as well."""
    import psutil

    from pitchiq.experiments import wholemap

    fit = FakeProc(12, ['python', '-m', 'pitchiq.balltrack.ball17', '_fit'], 3.0)
    worker = FakeProc(13, ['python', '-c', 'multiprocessing.spawn'], 1.0)
    ball = FakeProc(11, ['python', '-m', 'pitchiq.balltrack.ball17', 'zz'], 2.0, [fit, worker])
    other = FakeProc(99, ['python', 'notepad'], 50.0)
    monkeypatch.setattr(psutil, 'process_iter', lambda attrs=None: [other, ball, fit])
    found, used = wholemap.ball_tree_gb()
    assert found and used == pytest.approx(6.0)  # 2 + 3 + 1, not 11 or 14
    monkeypatch.setattr(psutil, 'process_iter', lambda attrs=None: [other])
    assert wholemap.ball_tree_gb() == (False, 0.0)


# -- a sole worker dying; the first worker after a long wait ------------------------------------


def test_the_only_worker_dying_holds_the_pool_for_the_cooldown():
    die = {TASKS[0]: 1}
    s, clock, born, log = make(
        TASKS, lambda t: 60.0, die_on=die, length=30.0, policy=replace(POLICY, max_workers=1)
    )
    while not s.deaths:
        clock.t += 1
        s.step()
    assert not s.workers
    died_at, n = clock.t, len(born)
    for _ in range(int(POLICY.cooldown_s) - 2):  # the whole pause: nothing starts
        clock.t += 1
        s.step()
    assert len(born) == n and clock.t < died_at + POLICY.cooldown_s
    assert drive(s, clock, 900)  # and then the window is done
    assert set(s.results) == set(TASKS)


def test_a_window_that_kills_the_only_worker_does_not_burn_its_tries_at_once():
    s, clock, born, _ = make(
        TASKS, lambda t: 60.0, die_on={TASKS[0]: 99}, policy=replace(POLICY, max_workers=1)
    )
    with pytest.raises(SchedulerError, match='killed 3 workers'):
        drive(s, clock, 5000)
    assert clock.t >= 2 * POLICY.cooldown_s  # two pauses came between the three deaths


def test_after_a_long_wait_the_first_worker_starts_once_and_needs_some_room():
    mem = lambda t: 3.5  # noqa: E731 - under 6 (2 + 4) but over 3 (2 + 1)
    s, clock, born, log = make(
        TASKS[:3], mem, length=30.0, die_on={TASKS[0]: 99}, policy=replace(POLICY, max_workers=1)
    )
    clock.t = POLICY.first_wait_s - 1
    s.step()
    assert not born
    clock.t = POLICY.first_wait_s
    s.step()
    assert len(born) == 1  # the one forced start
    for _ in range(3000):  # it dies, again and again: no second forced start, no pile of tries
        clock.t += 3
        try:
            s.step()
        except SchedulerError:
            break
    assert len(born) <= 3
    forced = [line for line in log if 'little room' in line]
    assert len(forced) == 1


def test_with_too_little_room_for_ever_the_pool_waits_and_says_so():
    notes = []
    s, clock, born, log = make(TASKS[:2], lambda t: 2.5)  # a worker adds 2: 0.5 left
    s.note = notes.append
    for _ in range(int(3 * 3600 / 3)):  # three hours
        clock.t += 3
        s.step()  # never raises
    assert not born and len(s.pending) == 2
    assert 15 <= len(notes) <= 20  # one every 10 min
    assert 'no map process' in notes[0] and '2.5 GB' in notes[0]


def test_wait_for_room_waits_then_goes_and_gives_in_a_little_after_the_long_wait():
    clock, slept, said = Clock(), [], []

    def sleep(s):
        slept.append(s)
        clock.t += s

    free = lambda: 5.0 if clock.t < 20 else 9.5  # noqa: E731
    waited = mapsched.wait_for_room(
        9.0, 6.0, free, lambda: 0.0, 1800.0, said.append, sleep=sleep, clock=clock
    )
    assert 20 <= waited < 30 and slept
    clock.t = 0
    waited = mapsched.wait_for_room(
        9.0, 6.0, lambda: 6.5, lambda: 0.0, 1800.0, said.append, sleep=sleep, clock=clock
    )
    assert waited >= 1800  # 6.5 GB is under 9 until the long wait is over, then over 6
    assert said  # and it said so while it waited
    clock.t = 0
    waited = mapsched.wait_for_room(
        9.0, 6.0, lambda: 20.0, lambda: 12.0, 1800.0, said.append, sleep=sleep, clock=clock
    )
    assert waited >= 1800  # the ball's reserve counts: 20 - 12 = 8, over 6 only after the wait


# -- the map file: whole or not there, and a finished half is not redone -----------------------------


def parts_for(spans):
    out = lambda n: dict(  # noqa: E731
        f=np.arange(n, dtype=np.int32), trk=np.zeros(n, np.int32), x=np.zeros(n, np.float32),
        y=np.zeros(n, np.float32), seen=np.ones(n, bool), alpha=np.ones(n, np.float16),
        team=np.zeros(n, np.int8), role=np.zeros(n, np.int8), slot=np.zeros(n, np.int16),
    )  # fmt: skip
    kit = np.full((2, 3), 50.0)
    return [
        (a, b, out(3), kit, np.array([40.0, 60.0]), np.array([5, 5]), (0.0, 0.0)) for a, b in spans
    ]


SPANS = [(0, 200), (200, 400), (400, 600)]


@pytest.fixture
def wm(monkeypatch):
    from pitchiq.experiments import wholemap

    monkeypatch.setattr(wholemap, '_pitch_size', lambda tag: (105.0, 68.0))
    return wholemap


def test_the_map_is_written_to_a_temporary_name_and_renamed(wm, tmp_path):
    path = wm._write(
        'zz1', parts_for(SPANS), 0, 600, 30.0, 0, 600, time.time(), tmp_path, atomic=True
    )
    assert path == tmp_path / 'zz1.npz' and wm._complete(path, SPANS)
    assert [p.name for p in tmp_path.iterdir()] == ['zz1.npz']  # no .part left behind


def test_a_write_that_fails_leaves_no_map_and_leaves_a_finished_one_alone(
    wm, tmp_path, monkeypatch
):
    def cut_off(path, *a, **k):
        Path(path).write_bytes(b'PK\x03\x04 half a file')
        raise OSError('disk full')

    monkeypatch.setattr(wm, '_save', cut_off)
    with pytest.raises(OSError):
        wm._write('zz1', parts_for(SPANS), 0, 600, 30.0, 0, 600, time.time(), tmp_path, atomic=True)
    assert list(tmp_path.iterdir()) == []  # nothing a later run could take for a map
    monkeypatch.undo()
    monkeypatch.setattr(wm, '_pitch_size', lambda tag: (105.0, 68.0))
    good = wm._write(
        'zz1', parts_for(SPANS), 0, 600, 30.0, 0, 600, time.time(), tmp_path, atomic=True
    )
    before = good.read_bytes()
    monkeypatch.setattr(wm, '_save', cut_off)
    with pytest.raises(OSError):
        wm._write('zz1', parts_for(SPANS), 0, 600, 30.0, 0, 600, time.time(), tmp_path, atomic=True)
    assert good.read_bytes() == before  # the finished file is still whole


def test_a_cut_off_or_other_file_is_not_a_finished_map(wm, tmp_path):
    good = wm._write(
        'zz1', parts_for(SPANS), 0, 600, 30.0, 0, 600, time.time(), tmp_path, atomic=True
    )
    assert wm._complete(good, SPANS)
    assert not wm._complete(good, SPANS[:2])  # made from other windows
    assert not wm._complete(tmp_path / 'none.npz', SPANS)
    cut = tmp_path / 'cut.npz'
    cut.write_bytes(good.read_bytes()[:-200])
    assert not wm._complete(cut, SPANS)
    empty = tmp_path / 'empty.npz'
    empty.write_bytes(b'')
    assert not wm._complete(empty, SPANS)


class InProcessWorker:
    """Stands in for a map process: the window's result at once, and a note of the window."""

    ran: list = []

    def __init__(self, ctx=None):
        self.task, self.started_at, self.res = None, 0.0, None

    def start_task(self, task):
        InProcessWorker.ran.append(task)
        tag, lo, hi = task
        self.res = ('ok', parts_for([(lo, hi)])[0])

    def poll(self):
        return self.res

    def alive(self):
        return True

    def stop(self):
        pass


@pytest.fixture
def dyn(wm, monkeypatch, tmp_path):
    from pitchiq.balltrack import camera
    from pitchiq.experiments import player_lab

    events = []
    monkeypatch.setattr(wm, '_W', {})
    monkeypatch.setattr(wm, 'video_of', lambda tag: None)
    monkeypatch.setattr(wm, '_plan', lambda tag, win_s, lo, hi: (0, 600, 30.0, 0, 600, SPANS))
    monkeypatch.setattr(wm, '_ProcWorker', InProcessWorker)
    monkeypatch.setattr(wm, '_cache_needed', lambda tag: True)
    monkeypatch.setattr(camera, 'ensure', lambda tag: events.append(('camera', tag)))
    monkeypatch.setattr(
        player_lab, 'feature_cache', lambda tag: events.append(('cache', tag)) or tmp_path
    )
    InProcessWorker.ran = []

    class Fast(mapsched.Scheduler):  # no 3 s pause between looks at the fake workers
        def run(self, sleep=lambda s: None, tick_s=0.0):
            return super().run(sleep, tick_s)

    monkeypatch.setattr(mapsched, 'Scheduler', Fast)

    def go(tags=('zz1', 'zz2'), **kw):
        return wm.run_dynamic(list(tags), procs=2, free_gb=lambda: 60.0, out=tmp_path, **kw)

    return go, events, tmp_path


def test_a_run_that_stopped_resumes_with_the_halves_that_are_not_finished(dyn):
    go, events, out = dyn
    paths = go()
    assert set(paths) == {'zz1', 'zz2'} and len(InProcessWorker.ran) == 6
    InProcessWorker.ran = []
    go()  # nothing left to do: no window runs
    assert InProcessWorker.ran == []
    (out / 'zz2.npz').write_bytes((out / 'zz2.npz').read_bytes()[:-300])  # killed during the write
    before = (out / 'zz1.npz').read_bytes()
    go()
    assert {t[0] for t in InProcessWorker.ran} == {'zz2'} and len(InProcessWorker.ran) == 3
    assert (out / 'zz1.npz').read_bytes() == before  # the finished half was not written again
    assert all(p.name in ('zz1.npz', 'zz2.npz') for p in out.iterdir())


def test_a_half_whose_cache_is_current_does_not_wait(dyn, wm, monkeypatch):
    from pitchiq import mapsched as ms

    go, events, out = dyn
    monkeypatch.setattr(ms, 'wait_for_room', lambda *a, **k: events.append(('wait',)))
    monkeypatch.setattr(wm, '_cache_needed', lambda tag: False)
    go()
    assert ('wait',) not in events


# -- a MemoryError in a worker is a death, not an error ------------------------------------------


class FakeConn:
    def __init__(self, tasks):
        self.tasks, self.sent = list(tasks), []

    def recv(self):
        return self.tasks.pop(0)

    def send(self, m):
        self.sent.append(m)


class Died(BaseException):
    pass


def test_a_worker_out_of_memory_dies_so_its_window_goes_back(wm, monkeypatch):
    codes = []
    monkeypatch.setattr(wm, '_W', {})

    def fake_exit(code):
        codes.append(code)
        raise Died

    monkeypatch.setattr(wm.os, '_exit', fake_exit)
    monkeypatch.setattr(wm, '_init', lambda tag: wm._W.update(tag=tag))
    monkeypatch.setattr(wm, '_one', lambda span: (_ for _ in ()).throw(MemoryError('no commit')))
    conn = FakeConn([('zz1', 0, 200), None])
    with pytest.raises(Died):
        wm._serve(conn)
    assert codes == [1] and conn.sent == []  # no ('error'): the pipe just ends


def test_a_bug_in_a_window_is_still_sent_as_an_error(wm, monkeypatch):
    monkeypatch.setattr(wm, '_W', {})
    monkeypatch.setattr(wm, '_init', lambda tag: wm._W.update(tag=tag))
    monkeypatch.setattr(wm, '_one', lambda span: 1 / 0)
    conn = FakeConn([('zz1', 0, 200), None])
    wm._serve(conn)
    assert conn.sent[0][0] == 'error' and 'ZeroDivisionError' in conn.sent[0][1]


# -- the ball step's stage, and a reserve that follows it (2026-12-22) ---------------------------------


def cmd(*words):
    return list(words)


def test_the_stage_is_told_from_the_command_lines_of_the_balls_tree():
    py = ['python', '-m']
    st = mapsched.classify_stage
    assert (
        st([py + ['pitchiq.balltrack.ball17', 'wbt', 'wbt1,wbt2']]) is None
    )  # its own process alone
    assert (
        st(
            [
                py + ['pitchiq.balltrack.ball17', 'wbt'],
                ['python', '-W', 'ignore', 'cache.py', 'wbt1'],
            ]
        )
        == 'cache'
    )
    assert st([['python', 'C:\\x\\selftrain\\tcache.py', 'wbt1']]) == 'tcache'  # not 'cache'
    for fits in (py + ['pitchiq.balltrack.ball17', '_fit', 'wbt'], ['python', 'hko.py', 'mine'],
                 ['python', 'D:/b/ballpush/replay.py', 'x']):  # fmt: skip
        assert st([fits]) == 'fits'
    bridge = py + ['pitchiq.balltrack.ball17', '_bridge', 'wbt1', 'spec']
    d3 = py + ['pitchiq.balltrack.evaluation.mk3d', 'v17', 'wbt1']
    assert st([bridge]) == 'bridges'
    assert st([d3]) == '3d'
    assert st([bridge, d3]) == 'bridges+3d'  # the two heavy ones side by side
    assert (
        st([['python', '-c', 'multiprocessing.spawn']]) is None
    )  # a command line it does not know
    assert st([]) is None


class NoInfoProc:
    """A child as psutil gives it from children(): no `.info`, its command line asked for."""

    def __init__(self, pid, cmdline, vms_gb):
        self.pid, self._cmd, self.vms = pid, cmdline, vms_gb

    def children(self, recursive=False):
        return []

    def cmdline(self):
        return self._cmd

    def memory_info(self):
        return SimpleNamespace(vms=int(self.vms * 2**30))


def test_the_ball_state_has_the_stage_of_its_whole_tree(monkeypatch):
    import psutil

    bridge = FakeProc(12, ['python', '-m', 'pitchiq.balltrack.ball17', '_bridge', 'wbt1'], 3.0)
    mk3d = NoInfoProc(13, ['python', '-m', 'pitchiq.balltrack.evaluation.mk3d', 'v17', 'wbt1'], 5.0)
    ball = FakeProc(11, ['python', '-m', 'pitchiq.balltrack.ball17', 'wbt'], 2.0, [bridge, mk3d])
    monkeypatch.setattr(psutil, 'process_iter', lambda attrs=None: [ball, bridge])
    found, gb, stage = mapsched.ball_state()
    assert found and gb == pytest.approx(10.0) and stage == 'bridges+3d'
    monkeypatch.setattr(psutil, 'process_iter', lambda attrs=None: [FakeProc(1, ['notepad'], 9.0)])
    assert mapsched.ball_state() == (False, 0.0, None)


def model(**kw):
    return mapsched.BallModel(12.5, note=lambda s: None, **kw)


def test_in_an_early_stage_the_reserve_is_what_the_next_half_hour_can_hold_less_what_is_held():
    m = model()
    # cache: tcache, fits (9.5) and bridges (9.0) can start within 30 min, the 12.5 GB stage cannot
    assert m.reserve(0.0, 3.0, 'cache') == pytest.approx(9.5 + 1.0 - 3.0)
    assert m.reserve(10.0, 20.0, 'cache') == 0.0  # holding more than that: nothing left to keep


def test_the_reserve_rises_to_the_whole_peak_before_the_big_stage_can_start():
    # fits lasts 0.6 x 2290 = 1374 s at least and bridges 1189 s: the 12.5 GB stage is out of reach of
    # 30 min until fits has run 1374 + 1189 - 1800 = 763 s
    m2 = model()
    m2.reserve(0.0, 1.0, 'cache')
    m2.reserve(5.0, 7.0, 'fits')  # seen to begin at 5
    assert m2.reserve(100.0, 7.0, 'fits') == pytest.approx(
        10.5 - 7.0
    )  # 1.5 GB: nothing bigger in reach
    assert m2.reserve(900.0, 7.0, 'fits') == pytest.approx(
        12.5 - 7.0
    )  # now the 12.5 GB stage is in reach


def test_a_stage_whose_start_was_not_seen_may_end_at_once_so_the_next_ones_count():
    m = model()
    # first sight is already in fits: it may be about to end, bridges and then bridges+3d follow
    assert m.reserve(0.0, 7.0, 'fits') == pytest.approx(12.5 - 7.0)
    # the same for a stage whose start was seen, 10 s in: the time left is long, nothing big is in reach
    s = model()
    s.reserve(0.0, 1.0, 'cache')
    assert s.reserve(10.0, 7.0, 'fits') < 12.5 - 7.0


def test_a_shorter_game_makes_the_stages_shorter_and_the_reserve_larger():
    m = model(
        scale=0.4
    )  # a 40 % game: bridges+3d can start within 30 min even from the cache stage
    assert m.reserve(0.0, 3.0, 'cache') == pytest.approx(12.5 - 3.0)


def test_when_the_stage_is_not_known_the_whole_peak_less_what_is_held_is_kept():
    m = model()
    assert m.reserve(0.0, 3.0, None) == pytest.approx(9.5)
    assert m.reserve(0.0, 3.0, 'warming up') == pytest.approx(9.5)


def test_a_ball_that_holds_more_than_its_stage_should_makes_the_whole_peak_the_reserve_from_then_on():
    notes = []
    m = mapsched.BallModel(12.5, note=notes.append)
    assert m.reserve(0.0, 6.0, 'cache') < 12.5 - 6.0  # 6 GB in cache: as assumed
    # fits is assumed 9.5 GB; 11.5 GB is over the 10 % + 0.5 GB allowance
    assert m.reserve(1.0, 11.5, 'fits') == pytest.approx(12.5 - 11.5)
    assert len(notes) == 1 and 'whole' in notes[0]
    assert m.reserve(2.0, 1.0, 'cache') == pytest.approx(11.5)  # stays distrusted
    assert len(notes) == 1  # said once


def test_the_reserve_is_never_more_than_the_whole_peak_less_what_is_held():
    m = mapsched.BallModel(5.0, note=lambda s: None)  # a configured peak under the table's holds
    assert m.reserve(0.0, 1.0, 'fits') == pytest.approx(4.0)
    assert m.reserve(0.0, 6.0, 'fits') == 0.0


def test_the_balls_reserve_uses_the_model_only_when_it_is_given_one_and_the_stage_is_read():
    from pitchiq.experiments import wholemap

    clock, state = Clock(), [(True, 3.0, 'cache')]
    r = wholemap.ball_reserve(12.5, 0.0, read=lambda: state[0], clock=clock, model=model())
    assert r() == pytest.approx(7.5) and r.last() == pytest.approx(7.5)
    state[0] = (True, 3.0)  # a reader that gives no stage: the whole peak
    clock.t = 20
    assert r() == pytest.approx(9.5)
    old = wholemap.ball_reserve(12.5, 0.0, read=lambda: (True, 3.0, 'cache'), clock=Clock())
    assert old() == pytest.approx(9.5)  # no model: the old rule, whatever the stage
    gone = Clock()
    g = wholemap.ball_reserve(12.5, 0.0, read=lambda: (False, 0.0, None), clock=gone, model=model())
    gone.t = 500
    assert g() == 0.0  # not there long past the wait: nothing, stage or not


def test_the_default_pool_retires_idle_workers_under_4_gb():
    assert Policy().low_gb == 4.0


# -- the memory trace -----------------------------------------------------------------------------------


def test_a_trace_row_has_free_commit_ram_the_stage_and_its_commit_the_workers_and_the_reserve():
    row = mapsched.trace_row(
        workers=lambda: 3, reserve=lambda: 5.5, state=lambda: (True, 6.25, 'fits'),
        free=lambda: 11.5, ram=lambda: 7.75,
    )  # fmt: skip
    cols = row.split(',')
    assert len(cols) == len(mapsched.TRACE_HEADER.split(','))
    assert cols[1:] == ['11.50', '7.75', '1', 'fits', '6.25', '3', '5.50']
    idle = mapsched.trace_row(state=lambda: (False, 0.0, None), free=lambda: 20.0, ram=lambda: 9.0)
    assert idle.split(',')[1:] == ['20.00', '9.00', '0', '', '', '', '']  # no ball, no pool: blanks


def test_the_trace_loop_writes_a_header_and_a_row_each_time_and_stops_when_told(tmp_path):
    import threading

    path, stop, n = tmp_path / 'memtrace.csv', threading.Event(), [0]

    def state():
        n[0] += 1
        if n[0] == 2:
            raise RuntimeError('a reading failed')  # skipped, never raised
        if n[0] == 4:
            stop.set()
        return True, 1.0, 'cache'

    th = threading.Thread(
        target=mapsched.trace_loop, args=(path, stop, 0.01),
        kwargs=dict(state=state, free=lambda: 9.0, ram=lambda: 5.0), daemon=True,
    )  # fmt: skip
    th.start()
    th.join(10)
    assert not th.is_alive()
    lines = path.read_text().splitlines()
    assert lines[0] == mapsched.TRACE_HEADER and len(lines) == 4  # header + 3 good rows, 1 skipped
    again = threading.Event()
    again.set()
    mapsched.trace_loop(
        path, again, 0.01, state=lambda: (False, 0.0, None), free=lambda: 1.0, ram=lambda: 1.0
    )
    assert (
        path.read_text().splitlines().count(mapsched.TRACE_HEADER) == 1
    )  # appended, no second header


# -- the feature copy built in pieces -----------------------------------------------------------------


@pytest.fixture
def feats(monkeypatch, tmp_path):
    from pitchiq.experiments import player_lab

    arr = np.random.default_rng(1).normal(size=(500, 64)).astype(np.float16)
    paths = {'feat': tmp_path / 'zz1_feat.npz'}
    np.savez_compressed(paths['feat'], feat=arr)
    monkeypatch.setattr(player_lab, '_paths', lambda tag: paths)
    return arr, paths['feat'], player_lab.feature_map_path('zz1')


def test_the_feature_copy_built_in_pieces_holds_the_same_array_as_the_old_build(feats, wm):
    arr, npz, raw = feats
    assert wm.build_feature_cache('zz1', piece=1000) == raw  # many small pieces
    got = np.load(raw, mmap_mode='r')
    assert got.dtype == np.float16 and np.array_equal(got, arr)
    old = raw.with_name('old.npy')
    np.save(old, np.load(npz)['feat'])  # what player_lab.feature_cache writes
    assert raw.read_bytes() == old.read_bytes()
    assert not raw.with_name(raw.stem + '.part.npy').exists()


def test_a_current_feature_copy_is_left_alone_and_a_half_without_features_has_none(feats, wm):
    arr, npz, raw = feats
    raw.write_bytes(b'already here')
    import os

    os.utime(raw, (npz.stat().st_mtime + 5,) * 2)
    assert wm.build_feature_cache('zz1') == raw and raw.read_bytes() == b'already here'
    npz.unlink()
    raw.unlink()
    assert wm.build_feature_cache('zz1') is None


def test_a_stop_while_the_copy_is_written_leaves_no_copy_to_be_mistaken_for_one(
    feats, wm, monkeypatch
):
    arr, npz, raw = feats

    def die(src, dst, n):
        dst.write(b'\x93NUMPY half')
        raise KeyboardInterrupt

    monkeypatch.setattr(wm.shutil, 'copyfileobj', die)
    with pytest.raises(KeyboardInterrupt):
        wm.build_feature_cache('zz1')
    assert list(raw.parent.glob('*.npy')) == [] and not raw.exists()


def test_a_copy_that_comes_out_short_is_not_kept(feats, wm, monkeypatch):
    arr, npz, raw = feats
    monkeypatch.setattr(wm.shutil, 'copyfileobj', lambda s, d, n: d.write(b'short'))
    with pytest.raises(OSError):
        wm.build_feature_cache('zz1')
    assert list(raw.parent.glob('*.npy')) == []


def test_a_features_file_without_the_member_is_left_to_the_old_build(feats, wm):
    arr, npz, raw = feats
    np.savez_compressed(npz, other=arr)
    assert wm.build_feature_cache('zz1') is None and not raw.exists()


def test_the_wait_before_a_copy_is_the_small_build_not_the_whole_array(wm):
    assert wm.cache_wait(Policy()) == (0.5 + 4.0, 0.5 + 1.0)
    assert wm.STREAM_CACHE_GB < 1.0 < wm.FEATURE_CACHE_GB


# -- a finished map older than what it was made from; a worker that died idle -----------------------------


def test_a_map_older_than_its_detections_features_or_camera_is_not_a_finished_one(wm, tmp_path):
    import os

    good = wm._write(
        'zz1', parts_for(SPANS), 0, 600, 30.0, 0, 600, time.time(), tmp_path, atomic=True
    )
    t = good.stat().st_mtime
    older, newer = tmp_path / 'dets.npz', tmp_path / 'cam.npz'
    older.write_bytes(b'x')
    newer.write_bytes(b'x')
    os.utime(older, (t - 100,) * 2)
    os.utime(newer, (t + 100,) * 2)
    assert wm._complete(good, SPANS, [older])
    assert not wm._complete(good, SPANS, [older, newer])  # one input rewritten since
    assert wm._complete(good, SPANS)  # no inputs named: as before


def test_a_pool_remaps_a_half_whose_inputs_are_newer_than_its_map(dyn, wm, monkeypatch):
    import os

    go, events, out = dyn
    go()
    InProcessWorker.ran = []
    dets = out / 'zz1_dets.npz'
    dets.write_bytes(b'x')
    monkeypatch.setattr(wm, '_inputs', lambda tag: [dets] if tag == 'zz1' else [])
    os.utime(dets, (time.time() + 60,) * 2)  # the detections were rewritten after the map
    go()
    assert {t[0] for t in InProcessWorker.ran} == {'zz1'}  # zz1 again, zz2 left alone


def test_a_worker_that_died_while_idle_is_a_death_not_a_crash_of_the_pool(wm):
    class Gone:
        def send(self, m):
            raise BrokenPipeError('the pipe is closed')

    w = object.__new__(wm._ProcWorker)
    w.conn, w.broken = Gone(), False
    w.start_task(('zz1', 0, 200))  # does not raise
    assert w.poll() == ('dead', None)
    s, clock, born, log = make([('zz1', 0, 200)], lambda t: 60.0)
    clock.t = 1
    s.step()
    born[0].poll = lambda: ('dead', None)
    clock.t = 2
    s.step()
    assert (
        s.deaths == 1 and 'died' in log[-1]
    )  # the scheduler's own handling of the 'dead' it gives


# -- run_dynamic with the stage model and the trace ----------------------------------------------------


def test_the_pool_waits_for_the_small_copy_build_then_builds_it_in_pieces(dyn, wm, monkeypatch):
    from pitchiq import mapsched as ms

    go, events, out = dyn
    monkeypatch.setattr(
        ms, 'wait_for_room', lambda need, least, *a, **k: events.append(('wait', need, least))
    )
    monkeypatch.setattr(
        wm, 'build_feature_cache', lambda tag: events.append(('pieces', tag)) or tag
    )
    go()
    kinds = [e[0] for e in events if e[0] != 'camera']
    assert kinds == ['wait', 'pieces', 'cache', 'wait', 'pieces', 'cache']
    assert events[[e[0] for e in events].index('wait')][1:] == (4.5, 1.5)


def test_a_copy_that_cannot_be_built_in_pieces_waits_for_the_whole_array_and_builds_it_the_old_way(
    dyn, wm, monkeypatch
):
    from pitchiq import mapsched as ms

    go, events, out = dyn
    monkeypatch.setattr(
        ms, 'wait_for_room', lambda need, least, *a, **k: events.append(('wait', need, least))
    )
    monkeypatch.setattr(wm, 'build_feature_cache', lambda tag: None)
    go(('zz1',))
    waits = [e[1:] for e in events if e[0] == 'wait']
    assert waits == [(4.5, 1.5), (9.0, 6.0)] and ('cache', 'zz1') in events


def test_the_pools_reserve_follows_the_balls_stage_it_reads(dyn, wm, monkeypatch):
    from pitchiq import mapsched as ms

    go, events, out = dyn
    seen = []
    monkeypatch.setattr(ms, 'ball_state', lambda: (True, 3.0, 'cache'))
    monkeypatch.setattr(wm, '_cache_needed', lambda tag: False)
    monkeypatch.setattr(  # a game as long as wbt: the stage seconds count in full
        wm, '_plan', lambda tag, win_s, lo, hi: (0, 169802, 30.0, 0, 169802, SPANS)
    )

    class Spy(ms.Scheduler):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            seen.append(self.reserve_gb)

    monkeypatch.setattr(ms, 'Scheduler', Spy)
    go(('zz1',), ball_peak_gb=12.5)
    assert seen[0]() == pytest.approx(9.5 + 1.0 - 3.0)  # cache stage: less than the whole 9.5


def test_with_a_run_log_the_pool_writes_a_memory_trace_beside_it_and_without_none(
    dyn, wm, monkeypatch, tmp_path
):
    from pitchiq import mapsched as ms

    go, events, out = dyn
    monkeypatch.setattr(ms, 'ball_state', lambda: (True, 4.0, 'fits'))
    monkeypatch.setattr(wm, '_cache_needed', lambda tag: False)
    log = tmp_path / 'logs' / 'run.log'
    log.parent.mkdir()
    go(('zz1',), run_log=log)
    rows = (log.parent / 'memtrace.csv').read_text().splitlines()
    assert rows[0] == ms.TRACE_HEADER and rows[1].split(',')[3:5] == ['1', 'fits']
    InProcessWorker.ran = []
    (out / 'zz1.npz').unlink()
    go(('zz1',))  # no run log: no trace
    assert not any(p.name == 'memtrace.csv' for p in out.iterdir())


def test_the_stage_seconds_are_scaled_by_the_frames_of_the_game_being_mapped(dyn, wm, monkeypatch):
    from pitchiq import mapsched as ms

    go, events, out = dyn
    seen = []
    monkeypatch.setattr(ms, 'ball_state', lambda: (True, 3.0, 'cache'))
    monkeypatch.setattr(wm, '_cache_needed', lambda tag: False)
    # a game 40 % as long as wbt: bridges+3d can start within 30 min even from the cache stage
    frames = int(0.4 * ms.BALL_REF_FRAMES)
    monkeypatch.setattr(wm, '_plan', lambda tag, win_s, lo, hi: (0, frames, 30.0, 0, frames, SPANS))

    class Spy(ms.Scheduler):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            seen.append(self.reserve_gb)

    monkeypatch.setattr(ms, 'Scheduler', Spy)
    go(('zz1',), ball_peak_gb=12.5)
    assert seen[0]() == pytest.approx(12.5 - 3.0)
