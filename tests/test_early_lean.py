"""The lean start (on unless PIQ_EARLY_LEAN=0): the first half's pass may start beside the panoramas in less memory.

It starts with fewer detector processes and no classifier until the panoramas are made. On
by default; switched off it starts exactly what it did before there was one."""

import os
import threading
import time
from concurrent.futures import Future
from types import SimpleNamespace

import pytest

from pitchiq.balltrack import config, detect_candidates, half
from pitchiq.cli import preflight
from pitchiq.cli import process_match as pm
from pitchiq.experiments import pincal

from test_half_lanes import finish, lanes

FRAMES = [(0, 99), (100, 199)]


@pytest.mark.parametrize(
    'free, counts',
    [(29.4, (12, 12)), (25.0, (9, 12)), (23.0, (7, 10)), (22.3, (6, 9)), (21.2, (5, 8))],
)
def test_the_counts_follow_free_commit(free, counts):
    assert preflight.early_lean(12, lambda: free)[0] == counts


@pytest.mark.parametrize('tenths', range(212, 296))
def test_every_allowed_start_leaves_two_gb_by_calculation(tenths):
    # eb1's measured sizes: a 19.8 GB pass at 12 processes of 0.91 GB, a 2.1 GB classifier,
    # a 7 GB panorama, then the 2.2 GB pin calibration
    free = tenths / 10
    now, after = preflight.early_lean(12, lambda: free)[0]
    assert free - (19.8 - (12 - now) * 0.91 - 2.1) - 7.0 >= 2.0
    assert free - (19.8 - (12 - after) * 0.91) - 2.2 >= 2.0


def test_fewer_processes_asked_for_stay_the_most():
    assert preflight.early_lean(6, lambda: 29.0)[0] == (6, 6)


def test_too_little_commit_or_none_readable_means_no_lean_pass():
    counts, why = preflight.early_lean(12, lambda: 21.1)
    assert counts is None and '21.1 GB of commit free' in why and '21.2 GB needed' in why
    assert preflight.early_lean(12, lambda: None)[0] is None


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setattr(pm, 'DATA', tmp_path)
    monkeypatch.setattr(pm, 'TRACK', tmp_path / 'track')
    monkeypatch.setattr(pm, 'passed', lambda t: False)
    monkeypatch.setattr(pm, 'start_second', lambda r, frames: None)
    monkeypatch.setattr(pincal, 'prepped', lambda t: False)
    monkeypatch.setattr(config, 'HALF_WORKERS', 12)
    monkeypatch.delenv('PIQ_EARLY_LEAN', raising=False)
    a = SimpleNamespace(game='zz', plan=False, video=tmp_path / 'v', lines='white', no_early=False)
    r = pm.Run(a)
    r.logs.mkdir(parents=True)
    r.starts = []

    def start(name, args, low=False, why=''):
        r.starts.append(tuple(args))
        return SimpleNamespace(name=name, proc=SimpleNamespace(poll=lambda: None, pid=0))

    r.start = start
    return r


def commit(monkeypatch, gb):
    monkeypatch.setattr(preflight, 'free_commit_gb', lambda: gb)


def said(r):
    log = r.out / 'run.log'
    return log.read_text(encoding='utf-8') if log.exists() else ''


@pytest.mark.parametrize('value', ['0', '', 'no'])  # as PIQ_FAST_CORES: only '1' and unset are on
def test_switched_off_a_pass_with_no_room_waits(run, monkeypatch, value):
    commit(monkeypatch, 25.0)
    monkeypatch.setenv('PIQ_EARLY_LEAN', value)
    pm.start_early(run, FRAMES)
    assert run.starts == [] and not run.lean
    assert 'it runs in its usual place: 25.0 GB of commit free, 29.5 GB needed' in said(run)


@pytest.mark.parametrize('value', [None, '1'])
def test_on_it_starts_lean(run, monkeypatch, value):
    commit(monkeypatch, 25.0)
    if value:
        monkeypatch.setenv('PIQ_EARLY_LEAN', value)
    pm.panos_file(run).touch()  # an older run's
    pm.start_early(run, FRAMES)
    ship = run.out / 'ship_zz1'
    assert run.starts == [
        ('pitchiq.balltrack.half', 'zz1', 0, 99, '--after', ship)
        + ('--lean', 9, '--workers', 12, '--full', pm.panos_file(run))
    ]
    assert run.lean and not pm.panos_file(run).exists()
    assert '9 detector processes and no classifier' in said(run)


@pytest.mark.parametrize('free', [29.5, 40.0])
def test_with_room_for_a_whole_pass_it_is_not_lean(run, monkeypatch, free):
    commit(monkeypatch, free)
    pm.start_early(run, FRAMES)
    assert run.starts == [('pitchiq.balltrack.half', 'zz1', 0, 99, '--after', run.out / 'ship_zz1')]
    assert not run.lean
    assert f'started early and whole, beside the panoramas: {free:.1f} GB' in said(run)


@pytest.mark.parametrize('free', [25.0, 40.0])
def test_no_early_switches_the_early_start_off_altogether(run, monkeypatch, free):
    commit(monkeypatch, free)
    run.a.no_early = True
    pm.start_early(run, FRAMES)
    assert run.starts == [] and not run.lean and run.early_watch is None
    assert 'not started early (--no-early)' in said(run)


@pytest.mark.parametrize('free', [21.0, 23.0, 25.0])
def test_a_resume_with_the_panoramas_made_goes_as_without_the_switch(run, monkeypatch, free):
    commit(monkeypatch, free)
    monkeypatch.setattr(pincal, 'prepped', lambda t: True)
    log = pm.TRACK / 'half' / 'zz1' / 'log.txt'  # the first half has started already
    log.parent.mkdir(parents=True)
    log.write_text('[  1.0 min] players  0..99 detected', encoding='utf-8')
    monkeypatch.setenv('PIQ_EARLY_LEAN', '0')
    pm.start_early(run, FRAMES)
    off, run.starts = run.starts, []
    monkeypatch.delenv('PIQ_EARLY_LEAN')
    pm.start_early(run, FRAMES)
    assert run.starts == off and not run.lean


def test_on_with_too_little_it_waits_and_says_so_once(run, monkeypatch):
    commit(monkeypatch, 21.1)
    pm.start_early(run, FRAMES)
    assert run.starts == []
    assert said(run).count('pass zz1:') == 1 and '21.2 GB needed' in said(run)


def test_on_with_the_panoramas_made_there_is_no_lean_start(run, monkeypatch):
    commit(monkeypatch, 21.0)  # 22.5 is what a whole pass without a panorama asks
    monkeypatch.setattr(pincal, 'prepped', lambda t: True)
    pm.start_early(run, FRAMES)
    assert run.starts == [] and '22.5 GB needed' in said(run)


@pytest.mark.parametrize('lean', [True, False])
def test_the_pins_step_says_when_the_panoramas_are_made(run, monkeypatch, lean):
    made = []

    def py(name, *args, **kw):
        assert not pm.panos_file(run).exists()  # not before the last panorama
        made.append(name)

    def stop(*a):
        raise pm.Stop('far enough')

    def start_early(r, halves):
        r.lean = lean

    run.py = py
    run.a.pins_from, run.a.team, run.a.match, run.a.no_publish = 'aa', None, None, True
    monkeypatch.setattr(pm, 'start_early', start_early)
    monkeypatch.setattr(pm, 'pins_from_game', lambda r, t: None)
    monkeypatch.setattr(pm, 'offer', lambda r, db, t: None)
    monkeypatch.setattr(pm, 'transfer', stop)
    with pytest.raises(pm.Stop):
        pm.step_pins(run, FRAMES)
    assert made == ['pano_zz1', 'pano_zz2']
    assert pm.panos_file(run).exists() is lean


# ---------------------------------------------------------------- the pass


def test_a_lean_pass_holds_the_classifier_until_the_panoramas_are_made(tmp_path, monkeypatch):
    h, log, _, threads = lanes(tmp_path, monkeypatch, after=str(tmp_path / 'ship'))
    h.lean, h.full, h.grown = 3, str(tmp_path / 'panos'), False
    monkeypatch.setattr(preflight, 'free_commit_gb', lambda: 40.0)
    for t in threads:
        t.daemon = True
        t.start()
    deadline = time.time() + 30
    while sum(n == 'build' for n, _ in log) < 4 and time.time() < deadline:
        time.sleep(0.02)
    time.sleep(0.2)
    assert not any(n == 'classify' for n, _ in log)
    (tmp_path / 'panos').touch()
    while sum(n == 'classify' for n, _ in log) < 4 and time.time() < deadline:
        time.sleep(0.02)
    assert sum(n == 'classify' for n, _ in log) == 4
    (tmp_path / 'ship').touch()
    finish(h, threads)


def test_only_a_lean_pass_tells_the_detector(tmp_path, monkeypatch):
    monkeypatch.setattr(half, 'S2', str(tmp_path))
    plain = half.Half('t', 0, 8999, 12, 300)
    assert plain.detector_env() is plain.env and plain.full_size()
    lean = half.Half('t', 0, 8999, 12, 300, after='ship', lean=4, full='panos')
    env = lean.detector_env()
    assert env['DRUN_LEAN'] == '4' and env['DRUN_FULL'] == os.pathsep.join(['panos', 'ship'])
    assert not lean.full_size()


@pytest.mark.parametrize(
    'free, pinned, starts',
    [(6.6, False, False), (6.7, False, True), (4.4, True, False), (4.5, True, True)],
)
def test_the_classifier_waits_for_memory(tmp_path, monkeypatch, free, pinned, starts):
    monkeypatch.setattr(half, 'S2', str(tmp_path))
    monkeypatch.setattr(preflight, 'free_commit_gb', lambda: free)
    ship = tmp_path / 'ship'
    h = half.Half('t', 0, 8999, 12, 300, after=str(ship), lean=4, full=str(tmp_path / 'panos'))
    h.say = lambda msg: None
    h.detector_p = SimpleNamespace(poll=lambda: None)
    (ship if pinned else tmp_path / 'panos').touch()
    assert h.full_size() is starts
    h.detector_p = SimpleNamespace(poll=lambda: 0)  # ended: nothing more will be given back
    assert h.full_size()


# ---------------------------------------------------------------- the detector


class Pool:
    """A process pool that finishes a task shortly after it is given, and counts them."""

    def __init__(self, made, n):
        self.n, self.given = n, 0
        made.append(self)

    def submit(self, fn, arg):
        self.given += 1
        done = Future()
        threading.Timer(0.05, done.set_result, (arg,)).start()
        return done

    def shutdown(self, **kw):
        pass


def fake_results(made, tasks, procs, flag):
    return detect_candidates.detector_results(
        range(tasks),
        procs,
        {},
        2,
        [str(flag)],
        pool=lambda n: Pool(made, n),
        room=lambda missing: missing,
        poll_s=0.01,
    )


def test_a_lean_detector_runs_every_task_and_goes_up_when_told(tmp_path):
    made, got, flag = [], [], tmp_path / 'panos'
    for r in fake_results(made, 20, 5, flag):
        got.append(r)
        if len(got) == 4:
            assert [p.n for p in made] == [2]
            flag.touch()
    assert sorted(got) == list(range(20))
    assert [p.n for p in made] == [2, 3] and made[1].given > 0


def test_no_process_is_added_for_tasks_that_are_not_there(tmp_path):
    made, flag = [], tmp_path / 'panos'
    flag.touch()
    assert sorted(fake_results(made, 3, 12, flag)) == [0, 1, 2]
    assert [p.n for p in made] == [2, 1]


def test_it_adds_only_what_there_is_commit_for():
    assert detect_candidates.grow_by(9, lambda: 40.0) == 9
    # 9.5 free - 2.5 kept - 2.0 classifier - 2.2 pin calibration = 2.8 GB: three of 0.9
    assert detect_candidates.grow_by(9, lambda: 9.5) == 3
    assert detect_candidates.grow_by(9, lambda: 7.0) == 0
    assert detect_candidates.grow_by(9, lambda: None) == 9
