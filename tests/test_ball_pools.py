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
    # 0.3 GB parent + 0.15 GB each + 4.5 GB for the bridges beside + 1.5 GB kept
    got = {c: _n(c, beside=ball17.BRIDGE_BESIDE_GB)[0] for c in (12, 8, 5)}
    assert got == {12: 16, 8: 11, 5: 1}
    n, why = _n(8.0, beside=ball17.BRIDGE_BESIDE_GB)
    assert (
        '8.0 GB commit free' in why and '1.5 GB kept' in why and '4.5 GB for the step beside' in why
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
    monkeypatch.setattr(preflight, 'free_commit_gb', lambda: 8.0)
    assert game.scan_workers('zz1') == 11  # the bridges of zz2 run beside it
    assert game.scan_workers('zz2') == 16  # nothing beside the last half's 3D
    log = open(game.W + '/log.txt').read()
    assert '3D zz1: 11 flight-search processes (at most 16): 8.0 GB commit free' in log
    assert '3D zz2: 16 flight-search processes (at most 16): 8.0 GB commit free' in log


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
