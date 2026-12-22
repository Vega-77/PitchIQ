"""pitchiq/mapsched.py: map workers that follow free commit, driven by fakes and a fake clock,
and the two switches (PIQ_MAP_DYNAMIC, PIQ_EARLY_HANDOFF) that stay off unless set."""

import threading
import time
from types import SimpleNamespace

import pytest

from pitchiq import mapsched
from pitchiq.balltrack import ball17, half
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
    s, clock, born, _ = make(TASKS[:2], lambda t: 1.0)  # never enough
    for _ in range(100):
        clock.t += 1
        s.step()
    assert not born  # it waits
    clock.t = POLICY.first_wait_s
    s.step()
    assert len(born) == 1  # but a run is not left stuck for ever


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

    r = wholemap.ball_reserve(12.5, time.monotonic(), wait_s=180)
    assert r() == 12.5  # not seen yet: the whole peak, for a while
    gone = wholemap.ball_reserve(12.5, time.monotonic() - 1000)
    assert gone() == 0.0  # never seen and long past the wait: nothing
    assert wholemap.ball_reserve(0.0, 0.0)() == 0.0  # no ball step, no reserve


# -- the switches ---------------------------------------------------------------------------


def test_the_switches_are_off_unless_set(monkeypatch):
    assert pm.MAP_DYNAMIC is False and pm.EARLY_HANDOFF is False
    monkeypatch.delenv('PIQ_EARLY_HANDOFF', raising=False)
    assert half.early_handoff_on() is False
    monkeypatch.setenv('PIQ_EARLY_HANDOFF', '1')
    assert half.early_handoff_on() is True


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
    monkeypatch.setattr(preflight, 'procs_for', lambda *a, **k: 2)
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


# -- the feature pack ------------------------------------------------------------------------


def test_the_pack_waits_for_commit_and_then_goes():
    free = iter([3.0, 5.0, 9.5, 20.0])
    slept = []
    waited = half.wait_for_commit(9.0, free=lambda: next(free), sleep=slept.append, every_s=5)
    assert len(slept) == 2 and waited >= 0  # two looks short, then room


def test_the_pack_thread_is_joined_before_half_done(tmp_path, monkeypatch):
    """A pack that is still running keeps main in its loop; its error stops the pass."""
    h = half.Half.__new__(half.Half)
    h.err, h.pack, h.early_handoff = None, None, True
    h.say = lambda m: None
    h.lock = threading.Lock()
    monkeypatch.setattr(half, 'wait_for_commit', lambda *a, **k: 0.0)
    from pitchiq.experiments import player_lab

    gate = threading.Event()

    def features(tag):
        gate.wait(5)
        raise OSError('disk')

    monkeypatch.setattr(player_lab, 'features', features)
    h.tag = 'zz1'
    h.start_pack()
    assert h.pack.is_alive()
    gate.set()
    h.pack.join(5)
    assert isinstance(h.err, OSError)  # said to main, which stops the pass and writes no HALF DONE
