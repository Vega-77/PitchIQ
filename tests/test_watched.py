"""A worker that dies or cannot start ends the step with one line instead of a wait for ever."""

import os
import subprocess
import sys
import time

import psutil
import pytest

from pitchiq.balltrack import detect_candidates, half, watched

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


def no_child_left():
    deadline = time.time() + 20
    while psutil.Process().children() and time.time() < deadline:
        time.sleep(0.1)
    return not psutil.Process().children()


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
