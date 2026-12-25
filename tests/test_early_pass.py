"""process_match starts the passes while the coach pins (session step 3.12): the first half's
pass after the panoramas, its shipped chain held for the camera (half.py --after); the second
half's pass once the first has done everything else; each followed by step_pass."""

import subprocess
import threading
import time
from types import SimpleNamespace

import pytest

from pitchiq.cli import preflight
from pitchiq.cli import process_match as pm
from pitchiq.experiments import pincal

FRAMES = [(0, 99), (100, 199)]


class Proc:
    """A pass's process as start_second, go and stop_early see it: running while rc is None."""

    def __init__(self, rc=None, pid=0):
        self.rc, self.pid = rc, pid

    def poll(self):
        return self.rc


def started(name, rc=None, pid=0):
    return SimpleNamespace(name=name, proc=Proc(rc, pid))


@pytest.fixture
def done(monkeypatch):
    """The halves whose pass has finished (process_match.passed)."""
    halves = set()
    monkeypatch.setattr(pm, 'passed', lambda t: t in halves)
    return halves


@pytest.fixture
def run(tmp_path, monkeypatch, done):
    monkeypatch.setattr(pm, 'DATA', tmp_path)
    monkeypatch.setattr(pm, 'TRACK', tmp_path / 'track')
    monkeypatch.setattr(pm, 'load_halves', lambda: {'zz': None})
    monkeypatch.setattr(pm, 'half_frames', lambda g: FRAMES)
    # plenty of memory and no panorama yet, unless a test says otherwise
    monkeypatch.setattr(preflight, 'free_commit_gb', lambda: 40.0)
    monkeypatch.setattr(pincal, 'prepped', lambda t: False)
    a = SimpleNamespace(
        game='zz', plan=False, video=tmp_path / 'v.mp4', lines='white', no_early=False
    )
    r = pm.Run(a)
    r.logs.mkdir(parents=True)
    # a module for the real processes below: sleeps, or starts a child that sleeps
    (tmp_path / 'zzsleep.py').write_text(
        'import subprocess, sys, time\n'
        'from pathlib import Path\n'
        "if sys.argv[1] == 'child':\n"
        "    c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        '    Path(sys.argv[2]).write_text(str(c.pid))\n'
        '    c.wait()\n'
        'else:\n'
        '    time.sleep(float(sys.argv[1]))\n'
        '    sys.exit(int(sys.argv[2]))\n'
    )
    r.env['PYTHONPATH'] = str(tmp_path)
    return r


def fake_start(r):
    starts = []

    def start(name, args, low=False, why=''):
        starts.append((name, tuple(args), low))
        return started(name)

    r.start = start
    return starts


def kill(s):
    subprocess.run(['taskkill', '/T', '/F', '/PID', str(s.proc.pid)], capture_output=True)
    s.proc.wait(10)


def run_log(r):
    return (r.out / 'run.log').read_text(encoding='utf-8')


# ---------------------------------------------------------------- start, follow, priority


def test_start_returns_at_once_and_follow_waits_for_the_exit_code(run):
    s = run.start('sleep_zz', ('zzsleep', '2', '3'))
    assert s.proc.poll() is None  # still asleep: start did not wait
    assert run.follow(s) == 3
    assert 'end sleep_zz  rc 3' in run_log(run)


def test_a_low_step_and_its_children_run_below_normal_until_lifted(run, tmp_path):
    psutil = pytest.importorskip('psutil')
    if not hasattr(psutil, 'BELOW_NORMAL_PRIORITY_CLASS'):
        pytest.skip('Windows priority classes')
    flag = tmp_path / 'child.pid'
    s = run.start('sleep_zz', ('zzsleep', 'child', flag), low=True)
    try:
        deadline = time.time() + 30
        while not (flag.exists() and flag.read_text()) and time.time() < deadline:
            time.sleep(0.05)
        parent, child = psutil.Process(s.proc.pid), psutil.Process(int(flag.read_text()))
        assert parent.nice() == child.nice() == psutil.BELOW_NORMAL_PRIORITY_CLASS
        pm.normal_priority(s.proc.pid)
        assert parent.nice() == child.nice() == psutil.NORMAL_PRIORITY_CLASS
    finally:
        kill(s)


def test_stop_early_kills_a_running_pass_and_starts_no_more(run):
    s = run.start('pass_zz1', ('zzsleep', '60', '0'))
    run.early['zz1'] = s
    pm.stop_early(run)
    assert s.proc.wait(10) != 0  # killed, not asleep for a minute
    assert run.early == {} and run.stopping
    assert 'stopping pass_zz1' in run_log(run)
    pm.early_pass(run, 'zz2', FRAMES[1])  # the early thread, too late
    assert run.early == {}


# ---------------------------------------------------------------- starting early


def test_start_early_clears_old_go_files_and_starts_the_first_half_low(run, monkeypatch):
    starts = fake_start(run)
    monkeypatch.setattr(pm, 'start_second', lambda r, frames: None)
    for t in run.tags:  # an older run's
        pm.ship_file(run, t).touch()
        (pm.TRACK / 'half' / t).mkdir(parents=True)
        (pm.TRACK / 'half' / t / 'early.done').touch()
    pm.start_early(run, FRAMES)
    run.early_watch.join(5)
    ship = run.out / 'ship_zz1'
    assert starts == [('pass_zz1', ('pitchiq.balltrack.half', 'zz1', 0, 99, '--after', ship), True)]
    assert not list(run.out.glob('ship_*'))
    assert not list(pm.TRACK.glob('half/*/early.done'))


@pytest.mark.parametrize('why', ['--no-early', 'first half passed'])
def test_no_early_start_when_asked_or_already_passed(run, done, why):
    starts = fake_start(run)
    if why == '--no-early':
        run.a.no_early = True
    else:
        done.add('zz1')
    pm.start_early(run, FRAMES)
    assert starts == [] and run.early_watch is None


def test_the_second_pass_starts_once_the_first_has_done_all_but_ship(run, monkeypatch):
    monkeypatch.setattr(pm, 'EARLY_POLL_S', 0.01)
    starts = fake_start(run)
    run.early['zz1'] = started('pass_zz1')
    th = threading.Thread(target=pm.start_second, args=(run, FRAMES[1]), daemon=True)
    th.start()
    time.sleep(0.2)
    assert starts == [] and th.is_alive()  # the first is still detecting
    mark = pm.TRACK / 'half' / 'zz1' / 'early.done'
    mark.parent.mkdir(parents=True)
    mark.touch()
    th.join(5)
    assert not th.is_alive()
    ship = run.out / 'ship_zz2'
    want = ('pitchiq.balltrack.half', 'zz2', 100, 199, '--after', ship)
    assert starts == [('pass_zz2', want, True)] and 'zz2' in run.early


@pytest.mark.parametrize('why', ['first ended', 'second passed'])
def test_no_second_pass_when_the_first_ended_or_the_second_is_done(run, done, monkeypatch, why):
    monkeypatch.setattr(pm, 'EARLY_POLL_S', 0.01)
    starts = fake_start(run)
    run.early['zz1'] = started('pass_zz1', rc=0 if why == 'first ended' else None)
    if why == 'second passed':
        done.add('zz2')
        mark = pm.TRACK / 'half' / 'zz1' / 'early.done'
        mark.parent.mkdir(parents=True)
        mark.touch()
    pm.start_second(run, FRAMES[1])
    assert starts == []


def test_a_pass_started_after_its_go_file_runs_at_normal_priority(run):
    starts = fake_start(run)
    pm.ship_file(run, 'zz2').touch()
    pm.early_pass(run, 'zz2', FRAMES[1])
    assert starts[0][2] is False


# ---------------------------------------------------------------- free commit


@pytest.mark.parametrize(
    'free, panos_done, starts_early',
    [
        (30, False, True),
        (29, False, False),
        (12, False, False),
        (8, False, False),
        (4, False, False),
        (30, True, True),
        (23, True, True),
        (22, True, False),
        (8, True, False),
        (4, True, False),
        (None, False, True),  # free commit cannot be read: as before
    ],
)
def test_the_first_pass_starts_early_only_with_commit_for_both(
    run, monkeypatch, free, panos_done, starts_early
):
    monkeypatch.setenv('PIQ_EARLY_LEAN', '0')  # the whole pass's rule; lean: test_early_lean
    starts = fake_start(run)
    monkeypatch.setattr(pm, 'start_second', lambda r, frames: None)
    monkeypatch.setattr(preflight, 'free_commit_gb', lambda: free)
    monkeypatch.setattr(pincal, 'prepped', lambda t: panos_done)
    pm.start_early(run, FRAMES)
    assert [s[0] for s in starts] == (['pass_zz1'] if starts_early else [])
    assert (run.early_watch is not None) == starts_early


def test_a_pass_not_started_early_says_so_with_the_figures(run, monkeypatch):
    monkeypatch.setenv('PIQ_EARLY_LEAN', '0')  # the whole pass's figures
    fake_start(run)
    monkeypatch.setattr(preflight, 'free_commit_gb', lambda: 20.0)
    pm.start_early(run, FRAMES)
    assert (
        'pass zz1: not started early, it runs in its usual place: 20.0 GB of commit free, '
        '29.5 GB needed (20.0 pass + 7.0 panorama + 2.5 kept free)'
    ) in run_log(run)


@pytest.mark.parametrize('free, starts_early', [(30, True), (23, True), (22, False), (4, False)])
def test_the_second_pass_asks_for_commit_too(run, monkeypatch, free, starts_early):
    monkeypatch.setattr(pm, 'EARLY_POLL_S', 0.01)
    starts = fake_start(run)
    monkeypatch.setattr(preflight, 'free_commit_gb', lambda: free)
    monkeypatch.setattr(pincal, 'prepped', lambda t: True)
    run.early['zz1'] = started('pass_zz1')
    mark = pm.TRACK / 'half' / 'zz1' / 'early.done'
    mark.parent.mkdir(parents=True)
    mark.touch()
    pm.start_second(run, FRAMES[1])
    assert [s[0] for s in starts] == (['pass_zz2'] if starts_early else [])


def test_a_pass_not_started_early_runs_in_its_usual_place(run, done, monkeypatch):
    monkeypatch.setattr(preflight, 'free_commit_gb', lambda: 8.0)
    pm.start_early(run, FRAMES)
    tries = []

    def launch(name, args):
        tries.append((name, tuple(args)))
        done.add(name[-3:])
        return 0

    run.launch = launch
    pm.step_pass(run)
    assert tries == [  # as with --no-early: in turn, no --after; 8 GB free is short
        ('pass_zz1', ('pitchiq.balltrack.half', 'zz1', 0, 99, '--workers', 5)),
        ('pass_zz2', ('pitchiq.balltrack.half', 'zz2', 100, 199, '--workers', 5)),
    ]
    assert 'pass zz1: 5 detector processes, not 12: 8.0 GB of commit free' in run_log(run)


@pytest.mark.parametrize('left', ['room', 'only the shipped chain'])
def test_a_pass_with_room_or_only_its_chain_left_is_launched_as_before(
    run, done, monkeypatch, left
):
    if left != 'room':
        monkeypatch.setattr(preflight, 'free_commit_gb', lambda: 8.0)
        for t in run.tags:
            (pm.TRACK / 'half' / t).mkdir(parents=True)
            (pm.TRACK / 'half' / t / 'early.done').touch()
    tries = []

    def launch(name, args):
        tries.append(tuple(args))
        done.add(name[-3:])
        return 0

    run.launch = launch
    pm.step_pass(run)
    assert [a[-1] for a in tries] == [99, 199]
    log = run.out / 'run.log'
    assert not log.exists() or 'detector processes, not' not in run_log(run)


# ---------------------------------------------------------------- go files


def test_the_camera_step_lets_the_first_half_ship_once_the_camera_is_accepted(run, monkeypatch):
    monkeypatch.setattr(pm, 'registered', lambda t: True)
    monkeypatch.setattr(pm, 'health', lambda r, t: None)
    monkeypatch.setattr(pm, 'venue', lambda r: None)
    pm.step_camera(run)
    assert pm.ship_file(run, 'zz1').exists() and not pm.ship_file(run, 'zz2').exists()


def test_go_lifts_a_running_early_pass_only(run, monkeypatch):
    lifted = []
    monkeypatch.setattr(pm, 'normal_priority', lifted.append)
    run.early['zz1'] = started('pass_zz1', pid=11)
    run.early['zz2'] = started('pass_zz2', rc=1, pid=22)
    pm.go(run, 'zz1')
    pm.go(run, 'zz2')
    assert lifted == [11]
    assert pm.ship_file(run, 'zz1').exists() and pm.ship_file(run, 'zz2').exists()


def test_go_writes_nothing_in_plan(run):
    run.a.plan = True
    pm.go(run, 'zz1')
    assert not pm.ship_file(run, 'zz1').exists()


# ---------------------------------------------------------------- step_pass


def test_step_pass_follows_both_early_passes_and_ships_the_second_after_the_first(
    run, done, monkeypatch
):
    lifted = []
    monkeypatch.setattr(pm, 'normal_priority', lifted.append)
    run.early = {'zz1': started('pass_zz1', pid=11), 'zz2': started('pass_zz2', pid=22)}
    seen = []

    def follow(s):
        seen.append((s.name, pm.ship_file(run, 'zz2').exists(), list(lifted)))
        done.add(s.name[-3:])
        return 0

    run.follow = follow
    run.launch = lambda name, args: pytest.fail(f'{name} started again')
    pm.step_pass(run)
    # the second's shipped chain is held until the first's pass is over, then lifted
    assert seen == [('pass_zz1', False, []), ('pass_zz2', True, [22])]
    assert run.early == {}


def test_a_half_not_started_early_is_passed_as_before(run, done):
    run.early['zz1'] = started('pass_zz1')
    tries = []

    def follow(s):
        done.add('zz1')
        return 0

    def launch(name, args):
        tries.append((name, tuple(args)))
        done.add('zz2')
        return 0

    run.follow, run.launch = follow, launch
    pm.step_pass(run)
    assert tries == [('pass_zz2', ('pitchiq.balltrack.half', 'zz2', 100, 199))]
    assert pm.ship_file(run, 'zz2').exists()  # harmless: that pass has no --after


@pytest.mark.parametrize('rc', [1, 0])  # 0: it said nothing wrong but has no HALF DONE
def test_an_early_pass_that_fails_is_tried_once_more_without_after(run, done, rc):
    run.early['zz1'] = started('pass_zz1')
    done.add('zz2')
    (run.logs / 'pass_zz1.log').write_text('Traceback: boom\n', encoding='utf-8')
    tries = []

    def launch(name, args):
        tries.append((name, tuple(args)))
        done.add('zz1')
        return 0

    run.follow, run.launch = (lambda s: rc), launch
    pm.step_pass(run)
    assert tries == [('pass_zz1', ('pitchiq.balltrack.half', 'zz1', 0, 99))]
    assert 'pass_zz1 failed (rc 1)' in run_log(run)


def test_a_run_that_stops_stops_its_early_passes(run, monkeypatch):
    stopped = []
    monkeypatch.setattr(pm, 'stop_early', stopped.append)

    def check_video(path):
        raise pm.Stop('no video')

    monkeypatch.setattr(pm, 'check_video', check_video)
    run.tell = lambda *a, **k: None
    assert pm.run_steps(run) == 1
    assert stopped == [run]


# ---------------------------------------------------------------- where it starts


@pytest.fixture
def pins_step(run, tmp_path, monkeypatch):
    """step_pins with every step it runs recorded, and the pins fitting at once."""
    import sys

    from pitchiq.experiments import pincal

    seen = []
    monkeypatch.setattr(pincal, 'prepped', lambda t: False)
    monkeypatch.setattr(pincal, 'here', lambda t: tmp_path / 'pincal' / t)
    monkeypatch.setitem(
        sys.modules, 'pitchiq.publish_to_firestore', SimpleNamespace(_client=lambda: 'db')
    )
    monkeypatch.setattr(pm, 'start_early', lambda r, halves: seen.append('early'))
    monkeypatch.setattr(pm, 'offer', lambda r, db, t: seen.append(f'offer {t}'))
    monkeypatch.setattr(pm, 'transfer', lambda r, a, b: {'ok': True})
    monkeypatch.setattr(pm, 'pins_fit', lambda r, db, moved: True)
    monkeypatch.setattr(pm, 'registered', lambda t: True)
    run.py = lambda name, *args, **kw: seen.append(name)
    run.a.__dict__.update(pins_from=None, team='t', match='m', no_wait=False, no_publish=False)
    return seen


def test_the_first_pass_starts_beside_the_panoramas(run, pins_step):
    pm.step_pins(run, FRAMES)
    assert pins_step[:3] == ['early', 'pano_zz1', 'offer zz1']


@pytest.mark.parametrize('how', ['no site', 'no wait'])
def test_no_early_pass_when_the_run_will_stop_for_pins(run, pins_step, how):
    if how == 'no site':
        run.a.team = None
    else:
        run.a.no_wait = True
    pm.step_pins(run, FRAMES)
    assert 'early' not in pins_step


def test_pins_already_in_start_it_even_without_the_site(run, pins_step, tmp_path):
    run.a.team = None
    (tmp_path / 'pincal' / 'zz1').mkdir(parents=True)
    (tmp_path / 'pincal' / 'zz1' / 'pins.json').write_text('[]')
    pm.step_pins(run, FRAMES)
    assert pins_step[0] == 'early'


def _pins_on_pc(tmp_path, *tags):
    for t in tags:
        (tmp_path / 'pincal' / t).mkdir(parents=True)
        (tmp_path / 'pincal' / t / 'pins.json').write_text('[]')


def _client_calls(monkeypatch):
    import sys

    calls = []
    monkeypatch.setitem(
        sys.modules,
        'pitchiq.publish_to_firestore',
        SimpleNamespace(_client=lambda: calls.append(1) or 'db'),
    )
    return calls


def test_no_publish_with_every_pin_on_this_pc_makes_no_site_client(
    run, pins_step, tmp_path, monkeypatch
):
    calls = _client_calls(monkeypatch)
    _pins_on_pc(tmp_path, 'zz1', 'zz2')
    run.a.no_publish = True
    pm.step_pins(run, FRAMES)
    assert calls == []


def test_no_publish_without_saved_pins_says_what_it_still_sends(
    run, pins_step, tmp_path, monkeypatch, capsys
):
    calls = _client_calls(monkeypatch)
    run.a.no_publish = True
    pm.step_pins(run, FRAMES)
    assert calls == [1]
    assert 'cvPano' in capsys.readouterr().out


def test_a_publishing_run_asks_the_site_even_with_pins_saved(run, pins_step, tmp_path, monkeypatch):
    calls = _client_calls(monkeypatch)
    _pins_on_pc(tmp_path, 'zz1', 'zz2')
    run.a.no_publish = False
    pm.step_pins(run, FRAMES)
    assert calls == [1]


# ---------------------------------------------------------------- room before a retry


def failed_first_half(run, done, monkeypatch, free, second_running=True):
    """step_pass with zz1's early pass failed (its shipped chain all it had left), beside zz2's,
    on a clock that moves only when the run sleeps. Returns what happened, in order."""
    now = [0.0]
    seen = []
    monkeypatch.setattr(time, 'monotonic', lambda: now[0])
    monkeypatch.setattr(time, 'sleep', lambda s: now.__setitem__(0, now[0] + s))
    monkeypatch.setattr(preflight, 'free_commit_gb', lambda: free(now[0]))
    monkeypatch.setattr(pm, 'normal_priority', lambda pid: None)
    mark = pm.TRACK / 'half' / 'zz1'
    mark.mkdir(parents=True)
    (mark / 'log.txt').touch()
    (mark / 'early.done').touch()
    (run.logs / 'pass_zz1.log').write_text('Traceback: boom\n', encoding='utf-8')
    run.early['zz1'] = started('pass_zz1')
    run.early['zz2'] = started('pass_zz2', rc=None if second_running else 0)

    def follow(s):
        done.add(s.name[-3:])
        if s.name == 'pass_zz1':
            done.discard('zz1')
            return 1
        return 0

    def launch(name, args):
        seen.append((name, now[0]))
        done.add(name[-3:])
        return 0

    run.follow, run.launch = follow, launch
    pm.step_pass(run)
    return seen


def test_a_retry_beside_another_pass_waits_for_room(run, done, monkeypatch):
    seen = failed_first_half(run, done, monkeypatch, lambda t: 4.0 if t < 90 else 30.0)
    assert seen == [('pass_zz1', 90.0)]
    log = run_log(run)
    assert 'pass zz1: waiting for 11.5 GB of free commit to start its second try' in log
    assert 'pass zz1: room came after 1.5 min (30.0 GB free)' in log


def test_a_retry_without_room_goes_on_after_the_longest_wait(run, done, monkeypatch):
    seen = failed_first_half(run, done, monkeypatch, lambda t: 4.0)
    assert seen == [('pass_zz1', preflight.PASS_WAIT_S)]
    assert 'WARNING pass zz1: starting its second try after 15 min with 4.0 GB' in run_log(run)


@pytest.mark.parametrize('why', ['room enough', 'nothing beside'])
def test_a_retry_waits_for_nothing_otherwise(run, done, monkeypatch, why):
    free = 30.0 if why == 'room enough' else 4.0
    seen = failed_first_half(run, done, monkeypatch, lambda t: free, why == 'room enough')
    assert seen == [('pass_zz1', 0.0)]
    assert 'waiting for' not in run_log(run)


# ---------------------------------------------------------------- the first half's shipped chain


def shipping(run, monkeypatch, free, second):
    """step_camera accepting the camera with zz1's early pass running and zz2's as `second`
    (None: not started), on a clock that moves only when the run sleeps. Returns the time at
    which zz1's go file was written."""
    now = [0.0]
    went = []
    monkeypatch.setattr(time, 'monotonic', lambda: now[0])
    monkeypatch.setattr(time, 'sleep', lambda s: now.__setitem__(0, now[0] + s))
    monkeypatch.setattr(preflight, 'free_commit_gb', lambda: free(now[0]))
    monkeypatch.setattr(pm, 'registered', lambda t: True)
    monkeypatch.setattr(pm, 'health', lambda r, t: None)
    monkeypatch.setattr(pm, 'venue', lambda r: None)
    monkeypatch.setattr(pm, 'go', lambda r, t: went.append((t, now[0])))
    run.early['zz1'] = started('pass_zz1')
    if second is not None:
        run.early['zz2'] = second
    pm.step_camera(run)
    return went


def test_the_first_shipped_chain_waits_for_room_beside_the_second_pass(run, monkeypatch):
    went = shipping(run, monkeypatch, lambda t: 4.0 if t < 60 else 30.0, started('pass_zz2'))
    assert went == [('zz1', 60.0)]
    assert 'pass zz1: waiting for 7.0 GB of free commit to start its shipped chain' in run_log(run)


def test_the_first_shipped_chain_goes_on_after_the_longest_wait(run, monkeypatch):
    went = shipping(run, monkeypatch, lambda t: 4.0, started('pass_zz2'))
    assert went == [('zz1', preflight.PASS_WAIT_S)]
    assert 'WARNING pass zz1: starting its shipped chain after 15 min' in run_log(run)


@pytest.mark.parametrize('second', [None, 'ended'])
def test_the_first_shipped_chain_waits_for_nothing_with_nothing_beside(run, monkeypatch, second):
    other = started('pass_zz2', rc=0) if second else None
    assert shipping(run, monkeypatch, lambda t: 4.0, other) == [('zz1', 0.0)]
    assert 'waiting for' not in run_log(run)


@pytest.mark.parametrize(
    'free, shipped, starts_early',
    [(25, False, True), (25, True, False), (30, True, True)],
)
def test_the_second_pass_counts_a_shipped_chain_that_is_running(
    run, monkeypatch, free, shipped, starts_early
):
    monkeypatch.setattr(pm, 'EARLY_POLL_S', 0.01)
    starts = fake_start(run)
    monkeypatch.setattr(preflight, 'free_commit_gb', lambda: free)
    monkeypatch.setattr(pincal, 'prepped', lambda t: True)
    run.early['zz1'] = started('pass_zz1')
    mark = pm.TRACK / 'half' / 'zz1' / 'early.done'
    mark.parent.mkdir(parents=True)
    mark.touch()
    if shipped:
        run.out.mkdir(parents=True, exist_ok=True)
        pm.ship_file(run, 'zz1').touch()
    pm.start_second(run, FRAMES[1])
    assert [s[0] for s in starts] == (['pass_zz2'] if starts_early else [])
    if not starts_early:
        assert '(20.0 pass + 4.5 shipped chain + 2.5 kept free)' in run_log(run)
