"""process_match retries a failed step once, with fewer processes when it ran out of memory."""

from types import SimpleNamespace

import pytest

from pitchiq.cli import preflight
from pitchiq.cli import process_match as pm


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setattr(pm, 'DATA', tmp_path)
    a = SimpleNamespace(game='zz', plan=False, video=tmp_path / 'v.mp4', lines='white')
    r = pm.Run(a)
    r.logs.mkdir(parents=True)
    return r


def fake_launch(r, results, log_text):
    """Each try returns the next exit code and appends its text to the step's log."""
    tries = []

    def launch(name, args):
        tries.append(tuple(args))
        with open(r.logs / f'{name}.log', 'a', encoding='utf-8') as f:
            f.write(log_text[len(tries) - 1] + '\n')
        return results[len(tries) - 1]

    r.launch = launch
    return tries


def test_a_map_out_of_memory_tries_again_with_half_the_processes(run):
    tries = fake_launch(
        run,
        [1, 0],
        ['numpy._core._exceptions._ArrayMemoryError: Unable to allocate 4.7 GiB', 'done'],
    )
    args = ('pitchiq.experiments.wholemap', 'zz1', '--procs', 8)
    assert run.py('map_zz1', *args, fewer=pm.fewer_map) == 0
    assert tries == [args, ('pitchiq.experiments.wholemap', 'zz1', '--procs', 4)]
    assert 'out of memory' in (run.out / 'run.log').read_text(encoding='utf-8')


def test_any_other_failure_tries_the_same_command_again(run):
    tries = fake_launch(run, [1, 0], ['KeyError: 7', 'done'])
    args = ('pitchiq.experiments.wholemap', 'zz1', '--procs', 8)
    assert run.py('map_zz1', *args, fewer=pm.fewer_map) == 0
    assert tries == [args, args]


def test_a_step_that_fails_twice_stops_the_run_with_its_log(run):
    fake_launch(run, [1, 3], ['first', 'Traceback: the second try'])
    with pytest.raises(pm.Stop, match='failed twice') as e:
        run.py('stats_zz1', 'pitchiq.experiments.cached_report', 'zz1')
    assert 'the second try' in str(e.value)


def test_a_names_refusal_stops_the_run_at_once_with_its_own_card_message(run):
    tries = fake_launch(run, [pm.NAMES_REFUSED_RC, 0], ['refused: a coach has named players'])
    with pytest.raises(pm.Stop, match='refused') as e:
        run.py(
            'publish',
            'pitchiq',
            'publish_report',
            no_retry={pm.NAMES_REFUSED_RC: pm.NAMES_REFUSED},
        )
    assert len(tries) == 1 and 'a coach has named players' in str(e.value)
    assert e.value.coach == pm.NAMES_REFUSED != pm.FAILED_TWICE
    assert 'nothing was published or changed' in e.value.coach


def test_every_other_publish_failure_is_still_tried_twice(run):
    tries = fake_launch(run, [1, 1], ['first', 'second'])
    with pytest.raises(pm.Stop, match='failed twice') as e:
        run.py('publish', 'pitchiq', 'publish_report', no_retry={pm.NAMES_REFUSED_RC: 'x'})
    assert len(tries) == 2 and e.value.coach == pm.FAILED_TWICE


def test_publish_report_exits_with_the_names_code_only_for_a_names_refusal(tmp_path, monkeypatch):
    import json

    from pitchiq import publish_to_firestore as pub
    from pitchiq.cli import publish_report

    f = tmp_path / 'r.json'
    f.write_text(json.dumps({}), encoding='utf-8')
    for err, rc in ((pub.NamesRefused('x'), pub.NAMES_REFUSED_RC), (pub.PublishError('y'), 1)):

        def refuse(*a, _err=err, **k):
            raise _err

        monkeypatch.setattr(publish_report, 'publish', refuse)
        assert publish_report.main([str(f), '--team', 'T', '--match', 'M']) == rc


def test_a_step_run_without_check_is_not_retried(run):
    tries = fake_launch(run, [2], ['no transfer'])
    assert run.py('transfer_zz2', 'pitchiq.experiments.pincal', check=False) == 2
    assert len(tries) == 1


def test_a_pass_out_of_memory_runs_fewer_detectors_and_one_lane():
    from pitchiq.balltrack import config

    a = pm.fewer_pass(('pitchiq.balltrack.half', 'zz1', 0, 9))
    assert a == [
        'pitchiq.balltrack.half',
        'zz1',
        0,
        9,
        '--workers',
        config.HALF_WORKERS // 2,
        '--lanes',
        1,
    ]


@pytest.mark.parametrize('first, again', [(5, 5), (6, 6), (11, 6)])
def test_a_short_pass_never_retries_with_more_detectors_than_it_had(first, again, monkeypatch):
    from pitchiq.balltrack import config

    monkeypatch.setattr(config, 'HALF_WORKERS', 12)
    a = pm.fewer_pass(('pitchiq.balltrack.half', 'zz1', 0, 9, '--workers', first))
    # argparse takes the last of a repeated option
    assert a[-4:] == ['--workers', again, '--lanes', 1]


def test_out_of_memory_is_read_from_the_log():
    assert preflight.out_of_memory('OSError: [WinError 1455] The paging file is too small')
    assert preflight.out_of_memory('torch.OutOfMemoryError: CUDA out of memory.')
    assert not preflight.out_of_memory('ValueError: no frames')


# ---- the number of map processes follows free RAM and free commit (2026-12-23) ----


def _procs(ram, commit, want=8, ball=0.0, parent=preflight.MAP_PARENT_GB):
    return preflight.map_procs(
        want,
        3.0,
        3.0 + ball,
        ball,
        free_ram=lambda: ram,
        free_commit=lambda: commit,
        parent_gb=parent,
    )


def test_map_procs_plenty_of_memory_is_what_it_was():
    for ram, n in ((19.0, 5), (60.0, 8), (2.0, 1)):
        assert _procs(ram, 80.0)[0] == n  # (ram - 3) // 3, at most 8, at least 1
    n, why = _procs(60.0, 80.0)
    assert n == 8 and 'limited' not in why


def test_the_estimate_covers_every_measured_tree():
    # (workers, measured private GB of the whole map tree): wbr, wbt, ww1, ww2, ww
    measured = [(3, 8.8), (2, 6.5), (2, 6.1), (1, 4.3), (2, 3.9), (2, 4.3), (3, 6.88)]
    for n, gb in measured:
        assert preflight.map_need_gb(n) - preflight.MAP_KEEP_GB >= gb - 1e-9, (n, gb)
        # and with that much free (plus the kept GB) the rule starts at least that many
        assert _procs(60.0, preflight.map_need_gb(n))[0] >= n


def test_map_procs_follows_free_commit_with_a_big_and_a_small_parent():
    big = {c: _procs(60.0, c)[0] for c in (8, 7, 5, 3)}
    small = {c: _procs(60.0, c, parent=0.3)[0] for c in (8, 7, 5, 3)}
    assert big == {8: 2, 7: 1, 5: 1, 3: 1}  # (c - 2 - 1) // 2.3, never under 1
    assert small == {8: 2, 7: 2, 5: 1, 3: 1}  # (c - 0.3 - 1) // 2.3
    n, why = _procs(14.0, 5.0)
    assert n == 1 and 'limited by commit' in why


def test_map_procs_low_ram_still_limits():
    n, why = _procs(8.0, 80.0)
    assert n == 1 and 'limited by RAM' in why  # (8 - 3) // 3
    assert _procs(2.0, 80.0)[0] == 1


def test_map_procs_ball_reserve_counts_against_commit():
    assert _procs(60.0, 20.0)[0] == 7  # (20 - 3) // 2.3
    assert _procs(60.0, 20.0, ball=6.0)[0] == 4  # (20 - 9) // 2.3


def test_pim_map_procs_is_an_upper_limit_for_ram_and_commit():
    assert _procs(60.0, 80.0, want=3)[0] == 3
    assert _procs(60.0, 8.0, want=6)[0] == 2  # commit still limits under the setting
    assert _procs(8.0, 80.0, want=6)[0] == 1  # and so does RAM


def test_map_procs_without_a_commit_reading_is_ram_only(monkeypatch):
    n, why = preflight.map_procs(8, 3.0, 3.0, free_ram=lambda: 19.0, free_commit=lambda: None)
    assert n == 5 and 'not readable' in why  # (19 - 3) // 3
    monkeypatch.setattr('sys.platform', 'linux')
    assert preflight.free_commit_gb() is None


def test_map_procs_a_failed_reading_is_none(monkeypatch):
    from pitchiq import mapsched

    def boom():
        raise OSError('GlobalMemoryStatusEx failed')

    monkeypatch.setattr(mapsched, 'free_commit_gb', boom)
    monkeypatch.setattr('sys.platform', 'win32')
    assert preflight.free_commit_gb() is None


class _Clock:
    def __init__(self):
        self.t = 0.0

    def sleep(self, s):
        self.t += s

    def __call__(self):
        return self.t


def test_the_map_waits_for_room_then_goes_on():
    clock, said = _Clock(), []
    free = lambda: 2.0 if clock.t < 120 else 9.0  # noqa: E731
    ok = preflight.wait_for_map_room(
        said.append, 300.0, free_commit=free, sleep=clock.sleep, clock=clock
    )
    assert ok and clock.t == 120.0  # checked every 30 s
    assert 'waiting for 4.5 GB' in said[0] and 'every 30 s' in said[0] and 'up to 5 min' in said[0]
    assert 'room came' in said[-1]


def test_the_map_waits_at_most_5_minutes_before_the_first_start_then_warns():
    clock, said = _Clock(), []
    ok = preflight.wait_for_map_room(
        said.append, preflight.MAP_FIRST_WAIT_S, free_commit=lambda: 1.0,
        sleep=clock.sleep, clock=clock,
    )  # fmt: skip
    assert not ok and clock.t == 300.0
    assert said[-1].startswith('WARNING map: starting 1 process after 5 min')


def test_the_map_waits_up_to_15_minutes_before_a_retry():
    clock, said = _Clock(), []
    ok = preflight.wait_for_map_room(
        said.append, preflight.MAP_RETRY_WAIT_S, free_commit=lambda: 1.0,
        sleep=clock.sleep, clock=clock,
    )  # fmt: skip
    assert not ok and clock.t == 900.0
    assert said[-1].startswith('WARNING map: starting 1 process after 15 min')


def test_no_wait_when_there_is_room_or_no_reading():
    clock = _Clock()
    for reading in (4.5, 9.0, None):  # 4.5 GB covers the largest measured 1-worker map (4.3)
        said = []
        assert preflight.wait_for_map_room(
            said.append, 300.0, free_commit=lambda r=reading: r, sleep=clock.sleep, clock=clock
        )
        assert not said and clock.t == 0.0


def test_the_ball_reserve_is_its_peak_less_what_it_holds_now():
    held = {True: 4.0, False: 5.3}  # (RAM, commit) its tree holds
    read = lambda ram: (True, held[ram])  # noqa: E731
    ram, commit = preflight.ball_left(6.0, read=read)
    assert (round(ram, 1), round(commit, 1)) == (2.6, 7.2)  # 6.6 - 4.0, 12.5 - 5.3
    held = {True: 9.0, False: 14.0}  # more than the peak: never under 0
    assert preflight.ball_left(6.0, read=read) == (0.0, 0.0)
    # not there yet (or gone): it holds nothing, so the whole measured peak
    assert preflight.ball_left(6.0, read=lambda ram: (False, 0.0)) == (6.6, 12.5)


def test_an_unreadable_ball_keeps_the_old_reserve():
    def boom(ram):
        raise OSError('access denied')

    assert preflight.ball_left(6.0, read=boom) == (6.0, 6.0)


def _case(ram, commit, ball_held=None):
    """What map_one decides for free RAM / free commit and the ball's tree: (workers, waits)."""
    if ball_held is None:
        left = (0.0, 0.0)
    else:
        left = preflight.ball_left(6.0, read=lambda r: (ball_held[r] > 0, ball_held[r]))
    n, _ = preflight.map_procs(
        8, 3.0, 3.0 + left[0], left[1], free_ram=lambda: ram, free_commit=lambda: commit
    )
    return n, commit < preflight.MAP_WAIT_FREE_GB


def test_the_rule_on_the_real_games():
    # eb1, just before the ball starts (run.log: 15 GB RAM free; guard file: ~3.0 GB commit free)
    assert _case(15.0, 3.0, {True: 0.0, False: 0.0}) == (1, True)  # waits up to 5 min, then goes
    # eb2, 33 min into the ball step (11 GB RAM free; guard file: 5.2 GB commit free, the ball's
    # tree 5.3 GB of commit; its RAM, 4.0 GB, is assumed): the old rule waited 15 min for 11.3
    assert _case(11.0, 5.2, {True: 4.0, False: 5.3}) == (1, False)
    # ww, no ball step, 7 GB of commit free
    assert _case(20.0, 7.0) == (1, False)
    # plenty of memory
    assert _case(32.0, 30.0) == (8, False)


def test_map_one_waits_before_one_process_and_before_a_retry_at_one(monkeypatch, tmp_path):
    monkeypatch.setenv('PIQ_MAP_PROCS', '6')
    monkeypatch.setattr(pm, 'MAP_PROCS', 6)
    monkeypatch.setattr(pm, 'DETS', tmp_path)
    monkeypatch.setattr(preflight, 'map_procs', lambda *a, **k: (1, 'made-up memory'))
    waits = []
    monkeypatch.setattr(
        preflight, 'wait_for_map_room', lambda say, wait_s, **k: waits.append(wait_s)
    )
    said, ran = [], []

    def py(name, mod, *a, fewer=None, wait=None):
        ran.append(a)
        wait(('zz1', '--procs', 1))  # the retry at 1 process
        wait(('zz1', '--procs', 3))  # a retry with more does not wait

    r = SimpleNamespace(say=said.append, py=py)
    pm.map_one(r, 'zz1', False)
    assert ran == [('zz1', '--procs', 1)] and waits == [300.0, 900.0]  # first start, retry
    assert 'PIQ_MAP_PROCS=6 is the most' in said[0]
