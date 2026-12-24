"""process_match runs both maps beside the ball step (step_ball_and_maps), with fake steps."""

import os
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from pitchiq.balltrack import ball17
from pitchiq.cli import preflight
from pitchiq.cli import process_match as pm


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
    r.told = []
    r.tell = lambda what, text, priority='default': r.told.append(what)
    r.reserves = []

    def map_procs(want, each_gb, reserve_gb, extra_commit_reserve_gb=0.0, **k):
        r.reserves.append((reserve_gb, extra_commit_reserve_gb))
        return 2, 'made-up memory'

    monkeypatch.setattr(preflight, 'map_procs', map_procs)
    # the ball's tree holds nothing yet: the maps keep its whole measured peak free
    monkeypatch.setattr(preflight, 'ball_left', lambda fb, read=None: (6.6, 12.5))
    r.balled = set()
    monkeypatch.setattr(ball17, 'version', lambda t: ball17.VER if t in r.balled else 'hyb90')
    return r


def fake_steps(r, ball_rc=0, map_rc=0, ball_waits_for_map=True, map_s=0.05):
    """Each fake step records (name, beside?) and makes its output; the ball waits until a map
    has started, which only happens if the two run at once."""
    started = threading.Event()
    seen = []

    def launch(name, args):
        seen.append((name, getattr(r.beside, 'on', False)))
        with open(r.logs / f'{name}.log', 'a', encoding='utf-8') as f:
            f.write('a fake step\n')
        if name.startswith('map_'):
            started.set()
            time.sleep(map_s)
            if not map_rc:
                (pm.MAPS / f'{name[4:]}.npz').write_bytes(b'')
            return map_rc
        if name.startswith('ball17_'):
            if ball_waits_for_map:
                assert started.wait(5), 'no map started while the ball ran'
            if not ball_rc:
                r.balled.update(r.tags)
            return ball_rc
        return 0

    r.launch = launch
    return seen


def test_the_maps_run_beside_the_ball_and_leave_it_the_bar(run):
    seen = fake_steps(run)
    pm.step_ball_and_maps(run)
    assert set(seen) == {('ball17_zz', False), ('map_zz1', True), ('map_zz2', True)}
    assert [n for n, _ in seen if n.startswith('map_')] == ['map_zz1', 'map_zz2']
    # the first map keeps free what the ball may ask for; the second too, unless the ball is done
    assert run.reserves[0] == (3.0 + 6.6, 12.5)
    assert run.reserves[1] in [(3.0 + 6.6, 12.5), (3.0, 0.0)]
    assert all((pm.MAPS / f'{t}.npz').exists() for t in run.tags)


def test_with_the_ball_done_the_maps_run_alone_with_all_the_memory(run):
    run.balled.update(run.tags)
    seen = fake_steps(run, ball_waits_for_map=False)
    pm.step_ball_and_maps(run)
    assert seen == [('map_zz1', False), ('map_zz2', False)]  # they keep the bar themselves
    assert run.reserves == [(3.0, 0.0)] * 2


def test_a_failed_map_is_told_at_once_and_stops_the_run_after_the_ball(run):
    seen = fake_steps(run, map_rc=1)
    with pytest.raises(pm.Stop, match='map_zz1 failed twice'):
        pm.step_ball_and_maps(run)
    assert ('ball17_zz', False) in seen and run.balled == set(run.tags)  # the ball finished
    assert run.told == ['map stopped']


def test_a_failed_ball_waits_for_the_maps_before_it_stops_the_run(run):
    fake_steps(run, ball_rc=1)
    with pytest.raises(pm.Stop, match='ball17_zz failed twice'):
        pm.step_ball_and_maps(run)
    assert all((pm.MAPS / f'{t}.npz').exists() for t in run.tags)  # no map left running


def test_a_map_that_outlasts_the_ball_takes_the_bar(run, monkeypatch):
    monkeypatch.setattr(pm, 'TICK_S', 0.01)
    bar = []
    run.progress = SimpleNamespace(
        begin=lambda k: bar.append(k), at=lambda f: bar.append('at'), step_t0=time.time(),
        expected=lambda k: 60.0,
    )  # fmt: skip
    fake_steps(run, map_s=0.3)  # the ball ends as soon as the first map starts
    pm.step_ball_and_maps(run)
    assert [k for k in bar if k != 'at'] == ['map_h1', 'map_h2']
    assert bar.count('at') >= 4  # and moves while each one runs


def test_a_ball_out_of_memory_beside_the_maps_tries_again_after_them(run):
    events = []
    started = threading.Event()

    def launch(name, args):
        with open(run.logs / f'{name}.log', 'a', encoding='utf-8') as f:
            f.write('a fake step\n')
        if name.startswith('map_'):
            started.set()
            time.sleep(0.2)
            (pm.MAPS / f'{name[4:]}.npz').write_bytes(b'')
            events.append(name)
            return 0
        started.wait(5)
        events.append(name)
        if events.count(name) == 1:  # the first try runs out of memory
            with open(run.logs / f'{name}.log', 'a', encoding='utf-8') as f:
                f.write('RuntimeError: DefaultCPUAllocator: not enough memory\n')
            return 1
        run.balled.update(run.tags)
        return 0

    run.launch = launch
    pm.step_ball_and_maps(run)
    assert events == ['ball17_zz', 'map_zz1', 'map_zz2', 'ball17_zz']


def test_missing_features_are_made_first_alone(run):
    (pm.DETS / 'zz2_feat.npz').unlink()
    seen = fake_steps(run)
    pm.step_ball_and_maps(run)
    assert seen[0] == ('features_zz2', False)


def test_a_held_out_half_without_final_stops_before_anything_runs(run, monkeypatch):
    monkeypatch.setattr(pm, 'HELD_OUT', {'zz2'})
    seen = fake_steps(run)
    with pytest.raises(pm.Stop, match='held out'):
        pm.step_ball_and_maps(run)
    assert seen == []


def test_the_plan_says_what_runs_beside_what(run, capsys):
    run.a.plan = True
    (pm.MAPS / 'zz1.npz').write_bytes(b'')
    pm.step_ball_and_maps(run)
    out = capsys.readouterr().out
    assert 'ball zz: to do' in out and 'map zz1: done' in out
    assert 'map zz2: to do (15-30 min, beside the ball)' in out


def test_memory_of_a_process_tree():
    use, commit = pm.memory_gb(os.getpid())
    assert use > 0.01 and commit >= 0
    assert pm.memory_gb(2**31 - 1) == (0.0, 0.0)  # gone (or never there)


def test_started_peak_counts_a_child_process(monkeypatch):
    # a child holds ~200 MB for a few seconds: the step's peak must include it
    code = (
        "import time; b = bytearray(200 * 2**20); b[::4096] = b'x' * len(b[::4096]); time.sleep(4)"
    )
    parent = "import subprocess, sys, time; subprocess.run([sys.executable, '-c', sys.argv[1]])"
    monkeypatch.setattr(pm, 'FAST', False)
    monkeypatch.setattr(pm, 'PEAK_S', 0.2)
    proc = subprocess.Popen([sys.executable, '-c', parent, code])
    s = pm.Started('t', proc)
    proc.wait()
    s.sampler.join()
    assert s.peak[0] >= 0.2, s.peak  # GB in use: the child's 200 MB is in the tree's figure


def test_peak_measuring_failure_does_not_stop_the_step(monkeypatch):
    monkeypatch.setattr(pm, 'FAST', False)
    monkeypatch.setattr(pm, 'PEAK_S', 0.05)

    def boom(pid):
        raise RuntimeError('no')

    monkeypatch.setattr(pm, 'memory_gb', boom)
    proc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(0.5)'])
    s = pm.Started('t', proc)
    assert proc.wait() == 0
    s.sampler.join()
    assert s.peak == (0.0, 0.0)


def _flights(run, monkeypatch, air, errs):
    """The ball step's 3D output for both halves: `air` of 10,000 ball frames in the air."""
    import numpy as np

    monkeypatch.setattr(pm, 'TRACK', run.out / 'track')
    run.balled = {'zz1', 'zz2'}
    d = pm.TRACK / f'h3d_{ball17.VER}'
    d.mkdir(parents=True)
    for t in ('zz1', 'zz2'):
        chains = np.array([dict(err=e) for e in errs], dtype=object)
        np.save(d / f'{t}_chains2.npy', chains, allow_pickle=True)
        np.savez(d / f'{t}_ball3d2.npz', state=np.array(['air'] * air + ['ground'] * (10000 - air)))


def test_the_flight_check_passes_a_half_with_flights(run, monkeypatch, capsys):
    _flights(run, monkeypatch, 1500, [1.8, 2.1])
    pm.flight_check(run)
    assert 'flight check zz1: ok' in capsys.readouterr().out


def test_a_half_with_no_flights_stops_the_run(run, monkeypatch):
    _flights(run, monkeypatch, 0, [12.0, 14.0])
    run.a.trust_cal = False
    with pytest.raises(pm.Stop, match='0.0% of the ball in the air, flights fit to 13.0 px'):
        pm.flight_check(run)


def test_trust_cal_carries_on_past_the_flight_check(run, monkeypatch, capsys):
    _flights(run, monkeypatch, 0, [12.0, 14.0])
    run.a.trust_cal = True
    pm.flight_check(run)
    assert 'carrying on (--trust-cal)' in capsys.readouterr().out
