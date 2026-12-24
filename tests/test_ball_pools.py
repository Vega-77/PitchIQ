"""The ball step's pools take as many processes as the commit free when they start allows
(preflight.pool_procs, 2026-12-23), checked with made-up memory figures."""

import pytest

from pitchiq.balltrack import ball17
from pitchiq.cli import preflight


def _n(commit, want=16, each=0.15, base=0.3, beside=0.0, keep=preflight.POOL_KEEP_GB):
    return preflight.pool_procs(
        want, each, base_gb=base, beside_gb=beside, keep_gb=keep, free_commit=lambda: commit
    )


def test_with_room_it_is_what_it_always_was():
    for commit in (12.0, 40.0, 400.0):
        n, why = _n(commit)
        assert n == 16 and 'kept' not in why
    assert _n(40.0, want=6)[0] == 6  # an explicit setting is the most, never more


def test_it_follows_free_commit_at_12_8_and_5_gb_beside_a_bridge():
    # 0.3 GB parent + 0.15 GB each + 8.0 GB for the bridges beside + 1.5 GB kept
    got = {c: _n(c, beside=ball17.BRIDGE_BESIDE_GB)[0] for c in (16, 12, 8, 5)}
    assert got == {16: 16, 12: 14, 8: 1, 5: 1}
    n, why = _n(12.0, beside=ball17.BRIDGE_BESIDE_GB)
    assert (
        '12.0 GB commit free' in why
        and '1.5 GB kept' in why
        and '8.0 GB for the step beside' in why
    )


def test_it_follows_free_commit_with_nothing_beside():
    assert {c: _n(c)[0] for c in (12, 8, 5, 2.5)} == {12: 16, 8: 16, 5: 16, 2.5: 4}


def test_never_under_one_process_and_never_under_1_5_gb_kept():
    assert _n(0.0)[0] == 1 and _n(-3.0)[0] == 1
    # a smaller reserve than 1.5 GB is raised to it: with 3.0 GB free, (3.0 - 0.3 - 1.5) / 0.15 = 8
    assert _n(3.0, keep=0.2)[0] == 8
    assert _n(3.0, keep=0.2)[1].startswith('3.0 GB commit free, 1.5 GB kept')


def test_an_unreadable_commit_is_no_commit_rule():
    n, why = preflight.pool_procs(6, 0.15, free_commit=lambda: None)
    assert n == 6 and 'not readable' in why


def test_the_pool_line_says_how_many_and_why(monkeypatch, capsys):
    monkeypatch.setattr(preflight, 'free_commit_gb', lambda: 4.0)
    monkeypatch.setenv('ST_PROCS', '6')
    assert preflight.pool_for('cache', 'ST_PROCS', 6, 0.9) == 2  # (4.0 - 1.5) // 0.9
    out = capsys.readouterr().out
    assert out.startswith('cache: 2 processes (at most 6): 4.0 GB commit free, 1.5 GB kept')
    monkeypatch.setenv('ST_PROCS', '1')
    assert preflight.pool_for('cache', 'ST_PROCS', 6, 0.9) == 1  # the setting is an upper limit


@pytest.fixture
def game(tmp_path):
    return ball17.Game('zz', ['zz1', 'zz2'], str(tmp_path), work=str(tmp_path / 'w'))


def test_3d_workers_of_the_first_half_keep_room_for_the_bridges_beside(game, monkeypatch):
    monkeypatch.delenv('FS_WORKERS', raising=False)
    monkeypatch.setattr(
        ball17, 'FS_WANT', 16
    )  # 6 unless process_match took the efficiency mode off
    monkeypatch.setattr(preflight, 'free_commit_gb', lambda: 12.0)
    assert game.scan_workers('zz1') == 14  # the bridges of zz2 run beside it
    assert game.scan_workers('zz2') == 16  # nothing beside the last half's 3D
    log = open(game.W + '/log.txt').read()
    assert '3D zz1: 14 flight-search processes (at most 16): 12.0 GB commit free' in log
    assert '3D zz2: 16 flight-search processes (at most 16): 12.0 GB commit free' in log


def test_3d_workers_with_plenty_or_with_an_explicit_setting(game, monkeypatch):
    monkeypatch.setattr(preflight, 'free_commit_gb', lambda: 30.0)
    monkeypatch.setenv('FS_WORKERS', '16')
    assert game.scan_workers('zz1') == 16
    monkeypatch.setenv('FS_WORKERS', '4')
    assert game.scan_workers('zz1') == 4
    monkeypatch.setattr(preflight, 'free_commit_gb', lambda: 3.0)
    assert game.scan_workers('zz1') == 1  # never under 1


def test_children_of_the_ball_step_get_one_blas_thread_unless_set_by_hand(game, monkeypatch):
    monkeypatch.delenv('OPENBLAS_NUM_THREADS', raising=False)
    assert game.env()['OPENBLAS_NUM_THREADS'] == '1'
    monkeypatch.setenv('OPENBLAS_NUM_THREADS', '4')
    assert game.env()['OPENBLAS_NUM_THREADS'] == '4'


# ---- overlap or wait (2026-12-23): the 3D of the first half beside the second half's bridges, or after them


def test_the_overlap_limit_comes_from_the_times_not_a_guess():
    # speed-up of the flight search measured at 1 / 4 / 16 processes: 1.0 / 4.1 / 9.8
    assert ball17.speedup(1) == pytest.approx(1.0)
    assert ball17.speedup(4) == pytest.approx(315 / 76)
    assert ball17.speedup(16) == pytest.approx(315 / 32)
    assert ball17.OVERLAP_MIN_PROCS == 8
    # a longer 3D (relative to the bridges) wants more processes, a shorter one fewer
    assert ball17.overlap_min_procs(16, ratio=0.25) < ball17.OVERLAP_MIN_PROCS
    assert ball17.overlap_min_procs(16, ratio=2.0) > ball17.OVERLAP_MIN_PROCS
    # never more than the setting, never under 1
    assert 1 <= ball17.overlap_min_procs(6) <= 6 and ball17.overlap_min_procs(1) == 1
    # at the limit overlapping beats waiting with the worst real ratio, one process under it does not
    r, n = ball17.WORST_3D_TO_BRIDGES * ball17.speedup(16), ball17.OVERLAP_MIN_PROCS
    assert r / ball17.speedup(n) <= 1 + r / ball17.speedup(16)
    assert r / ball17.speedup(n - 1) > ball17.OVERLAP_MARGIN * (1 + r / ball17.speedup(16))


@pytest.fixture
def steps(game, monkeypatch):
    """The ball step with fake steps: records what ran, in order, and with how much beside it."""
    import threading

    monkeypatch.delenv('FS_WORKERS', raising=False)
    monkeypatch.setattr(ball17, 'FS_WANT', 16)
    for name in ('caches', 'round', 'replay', 'merge'):
        monkeypatch.setattr(game, name, lambda *a: None)
    ev, bridge_end = [], threading.Event()
    game.ev, game.bridge_end, game.fail = ev, bridge_end, None

    def bridges(t):
        ev.append('bridges %s start' % t)
        if t == 'zz2' and game.fail:
            raise SystemExit('BALL17 FAILED bridges_zz2')
        if t == 'zz2' and game.overlapping:
            assert game.threed_started.wait(10), 'overlap: 3D never started beside the bridges'
        ev.append('bridges %s end' % t)

    def three_d(t, beside=None):
        ev.append('3d %s start beside=%s' % (t, beside))
        game.threed_started.set()
        ev.append('3d %s end' % t)

    game.threed_started = threading.Event()
    game.overlapping = False
    monkeypatch.setattr(game, 'bridges', bridges)
    monkeypatch.setattr(game, 'bridges_done', lambda t: False)
    monkeypatch.setattr(game, 'three_d', three_d)
    return game


@pytest.mark.parametrize(
    'commit,overlaps',
    [(40.0, True), (12.0, True), (11.1, True), (10.8, False), (8.0, False), (3.0, False)],
)
def test_overlap_or_wait_by_the_commit_free_at_the_decision(steps, monkeypatch, commit, overlaps):
    monkeypatch.setattr(preflight, 'free_commit_gb', lambda: commit)
    assert steps.overlap('zz1', 'zz2') is overlaps
    log = open(steps.W + '/log.txt').read()
    assert ('overlaps the bridges of zz2' if overlaps else 'waits for the bridges of zz2') in log
    assert 'GB commit free' in log


def test_it_overlaps_when_commit_allows_and_never_waits_forever(steps, monkeypatch):
    monkeypatch.setattr(preflight, 'free_commit_gb', lambda: 12.0)
    steps.overlapping = True  # the fake bridges of zz2 only end once the 3D of zz1 has started
    steps.go()
    assert steps.ev.index('3d zz1 start beside=None') < steps.ev.index('bridges zz2 end')
    assert steps.ev[-1].startswith('3d zz2') or '3d zz2 end' in steps.ev


def test_it_waits_when_commit_is_short_and_then_has_nothing_beside(steps, monkeypatch):
    monkeypatch.setattr(preflight, 'free_commit_gb', lambda: 5.0)
    steps.go()
    ev = steps.ev
    assert ev.index('bridges zz2 end') < ev.index('3d zz1 start beside=0.0')
    assert ev.index('3d zz1 end') < ev.index('3d zz2 start beside=None')  # one half's 3D at a time
    assert 'BALL17 DONE zz' in open(steps.W + '/log.txt').read()


def test_a_failed_bridge_still_lets_the_waiting_3d_run_and_is_reported(steps, monkeypatch):
    monkeypatch.setattr(preflight, 'free_commit_gb', lambda: 5.0)
    steps.fail = True
    with pytest.raises(SystemExit, match='bridges_zz2'):
        steps.go()
    import threading

    for th in threading.enumerate():
        if th is not threading.main_thread():
            th.join(10)
    assert '3d zz1 end' in steps.ev and not any(e.startswith('3d zz2') for e in steps.ev)


def test_with_the_bridges_already_done_nothing_waits(steps, monkeypatch):
    monkeypatch.setattr(preflight, 'free_commit_gb', lambda: 3.0)
    monkeypatch.setattr(steps, 'bridges_done', lambda t: True)
    assert (
        steps.overlap('zz1', 'zz2') is True
    )  # a resumed run: nothing to overlap, nothing to wait for
    assert steps.overlap('zz2', None) is True
    assert steps.scan_workers('zz1', 0.0) == 8  # (3.0 - 0.3 - 1.5) / 0.15
