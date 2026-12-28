"""The player joiner is on in every normal match run; PIQ_LOOK_JOIN=0 switches it off."""

from __future__ import annotations

import json
import types
from pathlib import Path

import pytest

from pitchiq import map_table
from pitchiq.cli import process_match as pm
from pitchiq.cli import resume

NAMED = {'teams/T/matches/M/cvMapping/players': {'byCluster': {'3': 'p1'}}}
IDENTITY = 'teams/T/matches/M/cvStats/identity'


@pytest.fixture(autouse=True)
def nothing_set(monkeypatch):
    for k in (
        'PIQ_LOOK_JOIN',
        'PIQ_LOOK_MODEL',
        'PIQ_MAP_PIECES',
        'PIQ_RESUMED',
        'PIQ_MAP_REL_ALIGN',
    ):
        monkeypatch.delenv(k, raising=False)
    for k in ('PIQ_BALL_FAST', 'PIQ_CAM_LINK', 'PIQ_RUN_RATE'):
        monkeypatch.setenv(k, 'x')  # so that monkeypatch removes what main() sets
        monkeypatch.delenv(k)


@pytest.fixture
def data(tmp_path, monkeypatch):
    monkeypatch.setattr(resume, 'DATA', tmp_path)
    monkeypatch.setattr(pm, 'DATA', tmp_path)
    monkeypatch.setattr(resume, 'keep_awake', lambda: None)
    return tmp_path


def run_args(**kw):
    a = dict(game='tt', video=Path('v.mp4'), lines='x', plan=False, team='T', match='M',
             no_publish=False, final=False)  # fmt: skip
    a.update(kw)
    return types.SimpleNamespace(**a)


class Site:
    def __init__(self, docs, path=(), fail=False):
        self.docs, self.path, self.fail = docs, list(path), fail

    def collection(self, name):
        return Site(self.docs, [*self.path, name], self.fail)

    document = collection

    def get(self):
        if self.fail:
            raise ConnectionError('offline')
        data = self.docs.get('/'.join(self.path))
        return types.SimpleNamespace(exists=data is not None, to_dict=lambda: data)


def test_on_unless_zero(monkeypatch):
    assert map_table.look_join_on()
    for v in ('1', '', 'yes'):
        monkeypatch.setenv('PIQ_LOOK_JOIN', v)
        assert map_table.look_join_on()
    monkeypatch.setenv('PIQ_LOOK_JOIN', '0')
    assert not map_table.look_join_on()


def test_every_step_process_gets_the_parents_answer(data, monkeypatch):
    env = pm.Run(run_args()).env
    assert env['PIQ_LOOK_JOIN'] == '1' and env['PIQ_MAP_PIECES'] == '1'
    assert pm.step_people in pm.step_functions()
    monkeypatch.setenv('PIQ_LOOK_JOIN', '0')
    env = pm.Run(run_args()).env
    assert env['PIQ_LOOK_JOIN'] == '0' and 'PIQ_MAP_PIECES' not in env
    assert pm.step_people not in pm.step_functions()


def test_a_missing_model_is_said_at_the_start_with_the_way_round(tmp_path, monkeypatch):
    monkeypatch.setenv('PIQ_LOOK_MODEL', str(tmp_path / 'nope.pt'))
    found = pm.people_problems(types.SimpleNamespace(tags=(), a=run_args(plan=True)))
    assert 'nope.pt is not a file' in found[0] and 'PIQ_LOOK_JOIN=0' in found[0]


def test_one_half_by_hand_without_a_cut_map_says_how_to_go_on(monkeypatch, tmp_path):
    monkeypatch.setattr(map_table, 'PEOPLE_MAPS', tmp_path)
    with pytest.raises(SystemExit, match='PIQ_LOOK_JOIN=0') as e:
        map_table.stats_map_path('tt1')
    assert 'people step tt1' in str(e.value)
    # a reader that follows a report made without the joiner is not moved by the switch
    assert map_table.stats_map_path('tt1', tmp_path, False) == tmp_path / 'tt1.npz'


def names_run(docs, fail=False):
    said = []
    r = types.SimpleNamespace(db=Site(docs, fail=fail), a=run_args(), say=said.append)
    return r, said


def test_names_saved_without_the_joiner_stop_the_run_and_say_how_to_go_on():
    r, _ = names_run(NAMED)
    with pytest.raises(pm.Stop, match='now on by default') as e:
        pm.check_names(r)
    assert 'PIQ_LOOK_JOIN=0' in str(e.value) and '1 figure(s) named' in str(e.value)


def test_names_saved_on_a_report_the_joiner_made_are_kept():
    r, said = names_run({**NAMED, IDENTITY: {'identity_mode': 'people'}})
    pm.check_names(r)
    assert said == []


def test_names_that_cannot_be_read_are_a_warning_at_the_start():
    r, said = names_run({}, fail=True)
    pm.check_names(r)
    assert len(said) == 1 and 'could not be checked now' in said[0]


def run_main(data, monkeypatch):
    seen = {}

    def steps(r):
        seen['env'] = r.env
        seen['mark'] = json.loads((r.out / resume.MARK).read_text())
        return 0

    monkeypatch.setattr(pm, 'run_steps', steps)
    assert pm.main(['v.mp4', '--game', 'xx', '--ours', 'darker', '--no-publish']) == 0
    return seen


def test_the_mark_of_a_new_run_keeps_the_answer(data, monkeypatch):
    assert run_main(data, monkeypatch)['mark']['env']['PIQ_LOOK_JOIN'] == '1'


def test_a_run_marked_before_the_default_changed_is_resumed_without_the_joiner(data, monkeypatch):
    monkeypatch.setenv('PIQ_RESUMED', '1')  # its mark set no PIQ_LOOK_JOIN
    monkeypatch.setenv('PIQ_LOOK_JOIN', 'x')  # so that monkeypatch removes what main() sets
    monkeypatch.delenv('PIQ_LOOK_JOIN')
    seen = run_main(data, monkeypatch)
    assert seen['env']['PIQ_LOOK_JOIN'] == '0' and seen['mark']['env']['PIQ_LOOK_JOIN'] == '0'


def test_a_resumed_run_begun_with_the_joiner_keeps_it(data, monkeypatch):
    monkeypatch.setenv('PIQ_RESUMED', '1')
    monkeypatch.setenv('PIQ_LOOK_JOIN', '1')
    assert run_main(data, monkeypatch)['env']['PIQ_LOOK_JOIN'] == '1'


@pytest.mark.parametrize('mode, people', [({}, False), ({'identity_mode': 'people'}, True)])
def test_the_viewer_reads_the_map_the_report_was_made_from(mode, people, tmp_path, monkeypatch):
    from pitchiq.cli import viewer_export

    asked = []

    def inputs(game, run_dir, p):
        asked.append(p)
        raise SystemExit('enough')

    monkeypatch.setattr(viewer_export, 'inputs', inputs)
    rep = tmp_path / 'r.json'
    rep.write_text(json.dumps({'events': [], **mode}))
    with pytest.raises(SystemExit, match='enough'):
        viewer_export.main(
            ['xy', '--ours', 'lighter', '--report', str(rep), '--out', str(tmp_path)]
        )
    assert asked == [people]


def test_the_night_team_rule_is_kept_by_the_mark_and_off_for_an_older_run(data, monkeypatch):
    assert run_main(data, monkeypatch)['mark']['env']['PIQ_MAP_REL_ALIGN'] == 'auto'
    monkeypatch.setenv('PIQ_RESUMED', '1')  # a mark from before the rule was automatic
    monkeypatch.setenv('PIQ_LOOK_JOIN', '1')
    monkeypatch.setenv('PIQ_MAP_REL_ALIGN', 'x')  # so that monkeypatch removes what main() sets
    monkeypatch.delenv('PIQ_MAP_REL_ALIGN')
    seen = run_main(data, monkeypatch)
    assert seen['env']['PIQ_MAP_REL_ALIGN'] == '0'
    assert seen['mark']['env']['PIQ_MAP_REL_ALIGN'] == '0'


@pytest.mark.parametrize('name', ['PIQ_CAM_LINK', 'PIQ_RUN_RATE'])
def test_the_camera_and_rate_switches_are_marked_and_off_for_an_older_run(data, monkeypatch, name):
    seen = run_main(data, monkeypatch)
    assert seen['env'][name] == '1' and seen['mark']['env'][name] == '1'
    monkeypatch.setenv('PIQ_RESUMED', '1')  # a mark from before the switch was on by default
    seen = run_main(data, monkeypatch)
    assert seen['env'][name] == '0' and seen['mark']['env'][name] == '0'
