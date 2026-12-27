"""A worker that dies or cannot start ends the step with one line instead of a wait for ever."""

import multiprocessing.process
import os
import re
import subprocess
import sys
import time

import psutil
import pytest

from pitchiq.balltrack import detect_candidates, half, watched
from pitchiq.cli import process_match

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def die(x):
    if x == 'die':
        os._exit(1)  # as a killed worker: no result and no exception
    time.sleep(0.05)
    return x


def cannot_start():
    raise MemoryError


class Server:
    def is_alive(self):
        return False


def results(todo, **kw):
    kw.setdefault('fn', die)
    return list(detect_candidates.detector_results(todo, 2, kw.pop('pool_args', {}), **kw))


_before = set()  # the children this test began with, left by others


@pytest.fixture(autouse=True)
def children_before():
    _before.clear()
    _before.update(psutil.Process().children())


def left():
    """The living children this test started. On Linux, Python keeps one helper of its own for
    the rest of the run (multiprocessing's resource tracker), and an ended child stays listed
    until it is waited for."""
    out = []
    for p in set(psutil.Process().children()) - _before:
        try:
            if p.status() != psutil.STATUS_ZOMBIE and 'resource_tracker' not in ' '.join(
                p.cmdline()
            ):
                out.append(p)
        except psutil.NoSuchProcess:
            pass
    return out


def no_child_left():
    deadline = time.time() + 20
    while left() and time.time() < deadline:
        time.sleep(0.1)
    return not left()


def test_every_task_is_done_once():
    assert sorted(results([1, 2, 3, 4, 5])) == [1, 2, 3, 4, 5]
    assert no_child_left()


def test_a_dead_worker_ends_the_detector():
    with pytest.raises(watched.WorkerDied, match='died or could not start'):
        results([1, 2, 'die', 3, 4])
    assert no_child_left()


def test_an_added_pool_that_cannot_start_ends_the_detector(tmp_path):
    flag = tmp_path / 'panos'
    flag.touch()

    def pool(n, **kw):  # the second pool is the added one
        made.append(n)
        return watched.new(n, initializer=cannot_start if len(made) > 1 else None)

    made = []
    with pytest.raises(watched.WorkerDied):
        results(list(range(400)), lean=1, full_files=[str(flag)], room=lambda m: m, pool=pool)
    assert len(made) == 2 and no_child_left()


def test_a_dead_matcher_server_ends_the_detector():
    with pytest.raises(watched.WorkerDied, match='shared matcher'):
        results([1, 2, 3], server=Server())
    assert no_child_left()


def test_the_other_steps_end_too():
    assert watched.pmap(die, [1, 2, 3], 2) == [1, 2, 3]
    with pytest.raises(SystemExit, match='STOPPED: a worker process died'):
        watched.pmap(die, [1, 'die', 2], 2)
    assert no_child_left()


def test_workers_leave_when_their_parent_is_killed(tmp_path):
    # without this, a detector that is killed leaves workers holding memory the retry needs
    code = (
        'import os, time\n'
        'from pitchiq.balltrack import watched\n'
        'if __name__ == "__main__":\n'
        '    pool = watched.new(1)\n'
        '    print(pool.submit(os.getpid).result(), flush=True)\n'
        '    pool.submit(time.sleep, 600)\n'
        '    time.sleep(600)\n'
    )
    (tmp_path / 'parent.py').write_text(code, encoding='utf-8')
    parent = subprocess.Popen(
        [sys.executable, str(tmp_path / 'parent.py')],
        env=dict(os.environ, PYTHONPATH=REPO),
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        worker = psutil.Process(int(parent.stdout.readline()))
        psutil.Process(parent.pid)
        kids = psutil.Process(parent.pid).children(recursive=True)
    finally:
        for p in [psutil.Process(parent.pid)]:
            p.kill()  # only it, not its children
    gone_or_killed(worker, kids)


def gone_or_killed(child, kids):
    """Fail unless `child` ends by itself; leave nothing running either way."""
    try:
        child.wait(30)
    except psutil.TimeoutExpired:
        pass
    left = child.is_running()
    for k in [child, *kids]:  # kids: a venv's launcher process, if it outlived the kill
        if k.is_running():
            k.kill()
    assert not left


def test_the_shared_matcher_leaves_when_its_parent_is_killed(tmp_path):
    pytest.importorskip('torch')  # the server imports it
    code = (
        'import time\n'
        'from pitchiq.balltrack import shared_matcher\n'
        'if __name__ == "__main__":\n'
        '    server, req, args = shared_matcher.start(1)\n'
        '    print(server.pid, flush=True)\n'
        '    time.sleep(600)\n'
    )
    (tmp_path / 'parent.py').write_text(code, encoding='utf-8')
    parent = subprocess.Popen(
        [sys.executable, str(tmp_path / 'parent.py')],
        env=dict(os.environ, PYTHONPATH=REPO),
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        server = psutil.Process(int(parent.stdout.readline()))
        time.sleep(10)  # past its imports: waiting for work
        kids = psutil.Process(parent.pid).children(recursive=True)
        assert server.is_running()
    finally:
        psutil.Process(parent.pid).kill()  # only it, not its children
    gone_or_killed(server, kids)


def test_the_pass_log_gets_the_detector_s_line(tmp_path):
    log = tmp_path / 'drun.log'
    log.write_text('DETECTOR STOPPED: an older run\n', encoding='utf-8')
    start = log.stat().st_size
    assert half.detector_said(str(log), start) == ''
    with open(log, 'a', encoding='utf-8') as f:
        f.write('  chunk done\nDETECTOR STOPPED: a worker process died\n')
    assert half.detector_said(str(log), start) == ': DETECTOR STOPPED: a worker process died'


def test_the_detector_says_so_in_one_line_and_exits_with_an_error(tmp_path, monkeypatch, capsys):
    def lost(*a, **kw):
        raise watched.WorkerDied(watched.DIED)
        yield

    monkeypatch.setattr(detect_candidates, 'S2', str(tmp_path))
    monkeypatch.setattr(detect_candidates, 'SHARED', False)
    monkeypatch.setattr(detect_candidates, 'detector_results', lost)
    monkeypatch.setattr(sys, 'argv', ['detect_candidates', '0', '99', '2', 't'])
    with pytest.raises(SystemExit) as e:
        detect_candidates.main()
    assert e.value.code == 1
    assert 'DETECTOR STOPPED: a worker process died or could not start' in capsys.readouterr().out


# ---- every step's own pool (2026-12-24): each is run in a program of its own with a worker that
# dies or cannot start, under a time limit, since before the watch these waited for ever


def ends_stopped(tmp_path, body):
    """Run `body` as a program; it must end by itself, with the one line, leaving no process."""
    code = 'import os, sys, types\nimport test_watched as t\n' + body
    (tmp_path / 'step.py').write_text(
        "if __name__ == '__main__':\n" + ''.join('    %s\n' % x for x in code.splitlines()),
        encoding='utf-8',
    )
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([REPO, os.path.join(REPO, 'tests')]))
    with open(tmp_path / 'out.txt', 'w', encoding='utf-8') as out:
        step = subprocess.Popen(
            [sys.executable, str(tmp_path / 'step.py')], env=env, stdout=out, stderr=out
        )
        try:
            rc = step.wait(60)
        except subprocess.TimeoutExpired:
            kids = psutil.Process(step.pid).children(recursive=True)
            step.kill()
            for p in kids:
                if p.is_running():
                    p.kill()
            pytest.fail('still waiting after 60 s')
    said = (tmp_path / 'out.txt').read_text(encoding='utf-8')
    assert rc != 0 and 'STOPPED: a worker process died or could not start' in said, said
    assert no_child_left()


def one(x):
    return x


def nothing(*a):
    pass


def link_die(job):
    die(job[2])


def big_die(x):
    die(x[0])
    return x[1]


STEPS = {
    'gather and match': (
        'from pitchiq.experiments import autocal_run as AR\n'
        "list(AR._pool_map(t.die, [1, 'die', 2], 2))"
    ),
    'focal search': (
        'from pitchiq import autocal\n'
        'from pitchiq.experiments import autocal_run as AR\n'
        'autocal.focal_pool_init = t.cannot_start\n'
        "AR.prep({'frames': [0, 1], 'links': []}, print, workers=2)"
    ),
    'pin calibration': (
        'from pitchiq.experiments import pincal\n'
        "pincal.pool_map(t.die, [1, 'die', 2], 'no video', 'no folder')"
    ),
    'map': (
        'from pitchiq.balltrack import camera\n'
        'from pitchiq.experiments import player_lab, wholemap\n'
        'camera.ensure = wholemap.video_of = t.nothing\n'
        'player_lab.feature_cache = t.one\n'
        "wholemap._plan = lambda *a: (0, 9, 30.0, 0, 9, ['die', 'die'])\n"
        'wholemap._init, wholemap._one = t.nothing, t.die\n'
        "wholemap.run('t', procs=2)"
    ),
    'linker': (
        'import numpy as np\n'
        'from pitchiq.experiments import spotlab\n'
        "spotlab._subset = lambda *a: 'die'\n"
        'spotlab._link_init, spotlab._link_one = t.nothing, t.link_die\n'
        'det = types.SimpleNamespace(frame=np.zeros(1))\n'
        "list(spotlab.linked('t', det, None, [(0, 1), (1, 2)], procs=2))"
    ),
    'unordered': (
        'from pitchiq.balltrack import watched\n'
        'with watched.Pool(2) as pool:\n'
        "    list(pool.imap_unordered(t.die, [1, 'die', 2]))"
    ),
    'cannot start': (
        'from pitchiq.balltrack import watched\n'
        'with watched.Pool(2, t.cannot_start) as pool:\n'
        '    pool.map(t.one, range(50))'
    ),
    # tasks far larger than a pipe's buffer, still queued when the workers are lost
    'large tasks': (
        'from pitchiq.balltrack import watched\n'
        'with watched.Pool(2) as pool:\n'
        "    pool.map(t.big_die, [('die', bytes(4_000_000))] * 12)"
    ),
}


@pytest.mark.parametrize('step', STEPS)
def test_a_lost_worker_ends_every_step(tmp_path, step):
    ends_stopped(tmp_path, STEPS[step])


def test_a_healthy_pool_gives_what_multiprocessing_gave(monkeypatch):
    monkeypatch.setenv('PIQ_T', 'mine')
    with watched.Pool(2, env={'PIQ_T': 'theirs'}) as pool:
        assert pool.map(os.getenv, ['PIQ_T'] * 3, chunksize=1) == ['theirs'] * 3
        assert os.environ['PIQ_T'] == 'mine'
        assert list(pool.imap(die, list(range(9)))) == list(range(9))
        assert sorted(pool.imap_unordered(die, range(9))) == list(range(9))
    with watched.Pool(2) as pool:
        with pytest.raises(TypeError):  # a task's own error comes through, as before
            pool.map(len, [1])
    assert no_child_left()


def test_no_step_of_a_run_is_left_on_multiprocessing_pool():
    lab = os.path.join('experiments', 'clicker', 'build.py')  # a finished lab's page builder
    found = []
    for folder, _, names in os.walk(os.path.join(REPO, 'pitchiq')):
        for name in names:
            path = os.path.join(folder, name)
            if not name.endswith('.py') or path.endswith(lab) or name == 'watched.py':
                continue
            tracked = subprocess.run(
                ['git', 'ls-files', '--error-unmatch', path], cwd=REPO, capture_output=True
            )
            if tracked.returncode:
                continue
            text = open(path, encoding='utf-8').read()
            if re.search(r'\bPool\(', text.replace('watched.Pool(', '')):
                found.append(os.path.relpath(path, REPO))
    assert not found


@pytest.mark.parametrize('error', [OSError('the paging file is too small'), MemoryError()])
@pytest.mark.parametrize('after', [0, 1])  # the first worker or a later one
def test_a_worker_that_cannot_be_started_gives_the_line(monkeypatch, capsys, error, after):
    start, started = multiprocessing.process.BaseProcess.start, []

    def refuse(process):
        if len(started) == after:
            raise error
        started.append(process)
        start(process)

    monkeypatch.setattr(multiprocessing.process.BaseProcess, 'start', refuse)
    with pytest.raises(SystemExit, match='STOPPED: a worker process died or could not start') as e:
        watched.pmap(die, [1, 2, 3], 2)
    assert e.value.__cause__ is error
    assert type(error).__name__ in capsys.readouterr().err
    assert no_child_left()


def test_a_pool_that_cannot_be_made_gives_the_line(monkeypatch, capsys):
    def refuse(*a, **kw):
        raise OSError('the paging file is too small')

    monkeypatch.setattr(watched, 'ProcessPoolExecutor', refuse)
    with pytest.raises(SystemExit, match='STOPPED: a worker process died or could not start'):
        watched.Pool(2)
    assert 'the paging file is too small' in capsys.readouterr().err


# ---- the detector, when its pass is killed alone


def test_the_detector_ends_when_its_pass_is_killed(tmp_path):
    code = (
        'import subprocess, sys, time\n'
        'from pitchiq.balltrack import half\n'
        'if __name__ == "__main__":\n'
        '    detector = (\n'
        "        'import sys, time\\n'\n"
        "        'from pitchiq.balltrack import detect_candidates as d\\n'\n"
        '        \'d.chunk_edges = lambda *a: print("in", flush=True) or time.sleep(600)\\n\'\n'
        '        \'sys.argv = ["d", "0", "9"]\\n\'\n'
        "        'd.main()\\n'\n"
        '    )\n'
        '    half.S2 = sys.argv[1]  # its log goes there, not into the repo\n'
        '    h = half.Half("t", 0, 8999, 2, 300)\n'
        '    p = subprocess.Popen([sys.executable, "-c", detector], env=h.detector_env(),\n'
        '                         stdout=subprocess.PIPE, text=True)\n'
        '    assert p.stdout.readline().strip() == "in"\n'
        '    print(p.pid, flush=True)\n'
        '    time.sleep(600)\n'
    )
    (tmp_path / 'parent.py').write_text(code, encoding='utf-8')
    parent = subprocess.Popen(
        [sys.executable, str(tmp_path / 'parent.py'), str(tmp_path)],
        env=dict(os.environ, PYTHONPATH=REPO, PIQ_DATA=str(tmp_path)),
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        detector = psutil.Process(int(parent.stdout.readline()))
        kids = psutil.Process(parent.pid).children(recursive=True)
        real = detector.children() or [detector]  # past a venv's launcher process
    finally:
        # the pass alone (its launcher ends with it), not the detector
        for p in [*psutil.Process(parent.pid).children(), psutil.Process(parent.pid)]:
            if p.pid != detector.pid:
                p.kill()
        parent.wait(30)  # Linux lists an ended process until its starter has done this
    gone_or_killed(real[0], kids)
    assert (tmp_path / 'half' / 't' / 'log.txt').exists()  # not in the repo's folder


class CameraRun:
    def __init__(self, tmp_path, ends):
        self.logs, self.ends, self.said = tmp_path, list(ends), []

    def py(self, name, *args, check):
        rc, line = self.ends.pop(0)
        (self.logs / f'{name}.log').write_text(line + '\n', encoding='utf-8')
        return rc

    def say(self, msg):
        self.said.append(msg)


def test_a_lost_worker_does_not_move_the_camera_to_another_stretch(tmp_path):
    lost = (1, 'STOPPED: %s; the next try redoes this step' % watched.DIED)
    for ends, rc in ([[(0, 'ok')], 0], [[(1, 'no halfway line')], 1], [[lost, (0, 'ok')], 0]):
        r = CameraRun(tmp_path, ends)
        assert process_match.camera_try(r, 'camera_t') == rc and not r.ends
    with pytest.raises(process_match.Stop, match='twice'):
        process_match.camera_try(CameraRun(tmp_path, [lost, lost]), 'camera_t')
