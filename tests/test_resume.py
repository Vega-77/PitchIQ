"""`pitchiq/cli/resume.py`: a run a reboot cut off is started again at logon."""

from __future__ import annotations

import json

import pytest

from pitchiq.cli import process_match as pm
from pitchiq.cli import resume


@pytest.fixture
def data(tmp_path, monkeypatch):
    monkeypatch.setattr(resume, 'DATA', tmp_path)
    monkeypatch.setattr(pm, 'DATA', tmp_path)
    # these tests are not about the player joiner, and no machine need have its model
    monkeypatch.setenv('PIQ_LOOK_JOIN', '0')
    return tmp_path


def cut_off(data, game, created, resumes=0):
    run = data / 'stats' / game / 'run'
    run.mkdir(parents=True)
    info = dict(argv=['v.mp4', '--game', game], cwd=str(data), env={}, pid=2**22 + 1,
                created=created, started='then', resumes=resumes)  # fmt: skip
    (run / resume.MARK).write_text(json.dumps(info))
    return run


def test_the_mark_keeps_the_command_and_only_the_pipeline_settings(data, monkeypatch):
    monkeypatch.setenv('PIQ_MAP_PROCS', '6')
    monkeypatch.setenv('PITCHIQ_SA_KEY', 'C:/elsewhere/key.json')
    monkeypatch.setenv('SOME_TOKEN', 'not kept')
    out = data / 'stats' / 'me' / 'run'
    resume.mark(out, ['v.mp4', '--game', 'me'])
    info = json.loads((out / resume.MARK).read_text())
    assert info['argv'] == ['v.mp4', '--game', 'me'] and info['resumes'] == 0
    assert info['env']['PIQ_MAP_PROCS'] == '6' and 'SOME_TOKEN' not in info['env']
    assert resume.alive(info)  # this test's own process
    resume.clear(out)
    assert not (out / resume.MARK).exists()


def test_the_newest_cut_off_run_is_started_again(data, monkeypatch):
    started = []
    monkeypatch.setattr(resume, 'launch', lambda path, info: started.append(info['argv'][2]) or 7)
    cut_off(data, 'old', created=1.0)
    new = cut_off(data, 'new', created=2.0)
    assert resume.resume() == 0
    assert started == ['new']
    assert 'started it again as PID 7' in (new / 'run.log').read_text()


def test_a_run_cut_off_too_often_is_left_for_a_person(data, monkeypatch):
    monkeypatch.setattr(resume, 'launch', lambda path, info: pytest.fail('relaunched'))
    run = cut_off(data, 'me', created=1.0, resumes=resume.MAX_RESUMES)
    resume.resume()
    assert not (run / resume.MARK).exists()
    assert 'NOT RESUMED' in (run / 'run.log').read_text()


def test_a_run_that_stops_on_its_own_clears_its_mark(data, tmp_path, monkeypatch):
    def refuse(path):
        assert (data / 'stats' / 'me' / 'run' / resume.MARK).exists()  # marked while it runs
        raise pm.Stop('no video')

    monkeypatch.setattr(pm, 'check_video', refuse)
    rc = pm.main([str(tmp_path / 'v.mp4'), '--game', 'me', '--ours', 'darker', '--no-publish'])
    assert rc == 1
    assert not (data / 'stats' / 'me' / 'run' / resume.MARK).exists()


@pytest.fixture
def checks(data, tmp_path, monkeypatch):
    """check_inputs on a new game whose preflight answers come from `answers` in turn."""
    from types import SimpleNamespace

    from pitchiq.cli import preflight

    answers = []
    monkeypatch.setattr(preflight, 'problems', lambda need: answers.pop(0) if answers else [])
    naps = []
    monkeypatch.setattr(pm.time, 'sleep', naps.append)
    a = SimpleNamespace(game='zz', plan=False, video=tmp_path / 'v.mp4', lines='white',
                        pins_from=None, trust_halves=False)  # fmt: skip
    return SimpleNamespace(run=pm.Run(a), answers=answers, naps=naps)


def test_a_resumed_run_waits_for_the_pc_to_settle_before_its_checks(checks, monkeypatch):
    monkeypatch.setenv('PIQ_RESUMED', '1')
    checks.answers += [['only 9 GB of memory is free'], ['only 11 GB of memory is free'], []]
    pm.check_inputs(checks.run)  # no Stop
    assert checks.naps == [pm.RESUME_POLL_S] * 2
    assert 'waiting up to 30 min' in (checks.run.out / 'run.log').read_text()


def test_a_resumed_run_stops_when_the_pc_never_settles(checks, monkeypatch):
    monkeypatch.setenv('PIQ_RESUMED', '1')
    monkeypatch.setattr(pm, 'RESUME_WAIT_S', 0)
    checks.answers += [['only 9 GB of memory is free']] * 2
    with pytest.raises(pm.Stop, match='only 9 GB'):
        pm.check_inputs(checks.run)


def test_a_run_started_by_hand_stops_at_once(checks, monkeypatch):
    monkeypatch.delenv('PIQ_RESUMED', raising=False)
    checks.answers += [['only 9 GB of memory is free']]
    with pytest.raises(pm.Stop, match='only 9 GB'):
        pm.check_inputs(checks.run)
    assert checks.naps == []


SIX = ('PIQ_BALL_VER', 'PIQ_GIANT', 'PIQ_KEEP', 'PIQ_TRUNC', 'PIQ_HOMOG', 'PIQ_P2D')


def test_the_stats_key_ignores_all_six_switches(monkeypatch, tmp_path):
    # they reach no step that compares a key (switch_problems says which step each reaches),
    # so a finished half keeps the key it was saved with whatever they are set to
    for k in SIX:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv('PIQ_RUN_RATE', '0')  # the key from before the seen pair
    plain = pm.stats_key('darker', 'left', None)
    for k, v in zip(SIX, ('hyb90', '50000', '63', '40', str(tmp_path), 'hyb90')):
        monkeypatch.setenv(k, v)
    assert pm.stats_key('darker', 'left', None) == plain
    assert plain == dict(
        ours='darker', attacks_first='left', tag_log=None, tag_log_mtime=None,
        source='table', pictures=True,
    )  # fmt: skip


@pytest.mark.parametrize(
    'env, found',
    [
        ({}, False),
        ({'PIQ_KEEP': '40'}, False),
        ({'PIQ_KEEP': '63'}, True),
        ({'PIQ_TRUNC': '20'}, True),
    ],
)
def test_keep_and_trunc_on_a_finished_pass_are_said_before_anything_long(
    checks, monkeypatch, env, found
):
    for k in SIX:
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(pm, 'passed', lambda tag: True)
    assert bool(pm.switch_problems(checks.run)) is found
    monkeypatch.setattr(pm, 'passed', lambda tag: False)
    assert pm.switch_problems(checks.run) == []  # nothing finished: the switch is simply used


def test_keep_on_a_finished_pass_stops_the_run(checks, monkeypatch):
    monkeypatch.setenv('PIQ_KEEP', '63')
    monkeypatch.setattr(pm, 'passed', lambda tag: True)
    with pytest.raises(pm.Stop, match='PIQ_KEEP=63 is set'):
        pm.check_inputs(checks.run)


@pytest.mark.parametrize('passed', [False, True])
def test_the_checks_ask_about_commit_only_while_a_pass_is_to_run(checks, monkeypatch, passed):
    from pitchiq.cli import preflight

    needs = []
    monkeypatch.setattr(preflight, 'problems', lambda need: needs.append(need) or [])
    monkeypatch.setattr(pm, 'passed', lambda t: passed)
    pm.check_inputs(checks.run)
    assert needs[0]['commit'] is (not passed)


@pytest.mark.parametrize('page, stops', [('grows', False), ('fixed', True)])
def test_short_commit_warns_and_goes_on_unless_the_page_file_cannot_grow(
    data, tmp_path, monkeypatch, page, stops
):
    from types import SimpleNamespace

    from pitchiq.cli import preflight

    monkeypatch.setattr(pm, 'passed', lambda t: False)
    monkeypatch.setattr(pm, 'TRACK', tmp_path / 'track')
    monkeypatch.setattr(preflight, 'free_commit_gb', lambda: 12.0)
    monkeypatch.setattr(preflight, 'page_file', lambda: page)
    for name in ('missing_inputs', 'other_runs', 'gpu_problems', 'memory_problems'):
        monkeypatch.setattr(preflight, name, lambda *a: [])
    monkeypatch.setattr(preflight, 'disk_problems', lambda need_gb: [])
    a = SimpleNamespace(game='zz', plan=False, video=tmp_path / 'v.mp4', lines='white',
                        pins_from=None, trust_halves=False)  # fmt: skip
    r = pm.Run(a)
    if stops:
        with pytest.raises(pm.Stop, match='cannot grow'):
            pm.check_inputs(r)
    else:
        pm.check_inputs(r)
        said = (r.out / 'run.log').read_text()
        assert 'WARNING checks: This PC is short of memory' in said
        # the closing line does not call the memory fine right after that
        assert 'memory, GPU' not in said
        assert (
            'checks: inputs, disk, GPU and halves are fine; memory is short (see the warning above)'
            in said
        )
