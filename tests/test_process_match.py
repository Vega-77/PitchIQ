"""`python -m pitchiq process_match`: the pieces that run before anything long does."""

from __future__ import annotations

import argparse
import json

import pytest

from pitchiq.cli import process_match as pm
from pitchiq.experiments import cached_report, wholemap

HALVES = (
    '{\r\n'
    '  "_note": "test",\r\n'
    '  "wb": {"video": "Woodbridge - Tactical.mp4",\r\n'
    '         "H1_heldout": ["12:50", "55:15", 23100, 99450],\r\n'
    '         "approx": "kept as it was"}\r\n'
    '}\r\n'
)


@pytest.fixture
def halves(tmp_path, monkeypatch):
    path = tmp_path / 'halves.json'
    path.write_bytes(HALVES.encode())
    for module in (pm, cached_report, wholemap):
        monkeypatch.setattr(module, 'HALVES', path)
    monkeypatch.setattr(pm, 'DOWNLOADS', tmp_path / 'Downloads')
    monkeypatch.setattr(cached_report, 'DOWNLOADS', tmp_path / 'Downloads')
    return path


def test_a_new_game_is_appended_and_the_old_text_kept(halves, tmp_path):
    video = tmp_path / 'elsewhere' / 'Home v Metuchen - Tactical.mp4'
    pm.add_game('me', video, [(778.0, 3315.0), (3965.0, 6660.0)], 'given')
    raw = halves.read_bytes().decode()
    assert raw.startswith(HALVES[: HALVES.index('}\r\n}')])  # the old entries, byte for byte
    assert '\n' not in raw.replace('\r\n', '')  # still CRLF throughout
    entry = json.loads(raw)['me']
    assert entry['video'] == video.name  # the overlay lookup matches on the bare name
    assert entry['H1'] == ['12:58', '55:15', 23340, 99450]
    assert entry['H2'] == ['66:05', '111:00', 118950, 199800]
    assert pm.half_frames('me') == [(23340, 99450), (118950, 199800)]


def test_the_other_steps_find_a_video_outside_downloads(halves, tmp_path):
    video = tmp_path / 'elsewhere' / 'match.mp4'
    pm.add_game('me', video, [(60.0, 120.0), (180.0, 240.0)], 'given')
    assert cached_report._half('me2') == (video.resolve(), 5400, 7200)
    assert wholemap.video_of('me1') == video.resolve().as_posix()


def test_a_video_in_downloads_keeps_its_bare_name(halves, tmp_path):
    video = tmp_path / 'Downloads' / 'match.mp4'
    video.parent.mkdir()
    pm.add_game('me', video, [(60.0, 120.0), (180.0, 240.0)], 'given')
    assert 'path' not in json.loads(halves.read_text())['me']
    assert cached_report._half('me1')[0] == tmp_path / 'Downloads' / 'match.mp4'


def test_clock_and_span():
    assert pm.clock('12:58') == 778
    assert pm.clock('1:05:30') == 3930
    assert pm.span('12:58-55:15') == (778, 3315)
    with pytest.raises(argparse.ArgumentTypeError):
        pm.span('55:15-12:58')


@pytest.mark.parametrize('bad', ['wb1', 'W', 'scrim', 'a', 'x-y'])
def test_a_game_code_with_digits_or_symbols_is_refused(bad):
    with pytest.raises(argparse.ArgumentTypeError):
        pm.game_code(bad)


def test_the_parser_wants_both_halves_or_neither():
    with pytest.raises(SystemExit):
        pm.main(['v.mp4', '--game', 'me', '--ours', 'lighter', '--h1', '1:00-2:00'])


@pytest.mark.parametrize('extra', [['--pins-from', 'me'], ['--pins-from', 'wb', '--no-pins']])
def test_pins_from_takes_another_game_and_not_with_no_pins(extra):
    with pytest.raises(SystemExit):
        pm.main(['v.mp4', '--game', 'me', '--ours', 'lighter', *extra])


# -- the stats step's resume key --------------------------------------------------------------

OLD_KEY = {
    'ours': 'lighter',
    'attacks_first': 'left',
    'tag_log': None,
    'tag_log_mtime': None,
    'source': 'table',
    'pictures': True,
}


@pytest.fixture(autouse=True)
def run_rate_off(monkeypatch):
    """The keys below are the ones from before the seen pair was on by default."""
    monkeypatch.setenv('PIQ_RUN_RATE', '0')


def test_the_stats_key_with_the_veto_off_is_the_key_it_always_was(monkeypatch):
    """Every finished game's pipe_<half>.key.json holds this: any change recounts them all."""
    for value in (None, '0', 'yes'):
        if value is None:
            monkeypatch.delenv('PIQ_TEAM_VETO', raising=False)
        else:
            monkeypatch.setenv('PIQ_TEAM_VETO', value)
        key = pm.stats_key('lighter', 'left', None)
        assert key == OLD_KEY and list(key) == list(OLD_KEY)
        assert json.dumps(key) == json.dumps(OLD_KEY)


def test_the_stats_key_with_the_veto_on_says_so(monkeypatch):
    monkeypatch.setenv('PIQ_TEAM_VETO', '1')
    key = pm.stats_key('lighter', 'left', None)
    assert key != OLD_KEY and {**OLD_KEY, 'team_veto': 30} == key


def test_a_half_done_with_the_veto_off_is_counted_again_with_it_on_and_back(monkeypatch, tmp_path):
    monkeypatch.setenv('PIQ_LOOK_JOIN', '0')  # no people step here
    counted = []

    class FakeRun:
        a = argparse.Namespace(plan=False, tag_log=None, ours='lighter')
        tags = ['wbx1']
        out = tmp_path

        def say(self, text):
            pass

        def py(self, name, module, *args):
            counted.append(name)
            args[args.index('--out') + 1].write_text('{}')

    monkeypatch.setattr(pm, 'attacks_first', lambda r: 'left')
    for value, expected in (
        ('0', 1),  # first time
        ('0', 1),  # again, nothing changed
        ('1', 2),  # switched on
        ('1', 2),
        ('0', 3),  # switched off again
        ('0', 3),
    ):
        monkeypatch.setenv('PIQ_TEAM_VETO', value)
        pm.step_stats(FakeRun())
        assert len(counted) == expected, value
    kfile = tmp_path / 'pipe_wbx1.key.json'
    assert json.loads(kfile.read_text()) == OLD_KEY  # as an old game's file reads


def test_the_stats_key_has_the_full_window_switch_only_while_it_is_on(monkeypatch):
    monkeypatch.delenv('PIQ_TEAM_VETO', raising=False)
    for value in (None, '0', 'yes'):
        if value is None:
            monkeypatch.delenv('PIQ_TOP_FULL_WINDOW', raising=False)
        else:
            monkeypatch.setenv('PIQ_TOP_FULL_WINDOW', value)
        key = pm.stats_key('lighter', 'left', None)
        assert json.dumps(key) == json.dumps(OLD_KEY)
    monkeypatch.setenv('PIQ_TOP_FULL_WINDOW', '1')
    key = pm.stats_key('lighter', 'left', None)
    assert key == {**OLD_KEY, 'top_full_window': True}
    assert key != OLD_KEY


def test_the_stats_key_has_the_run_rate_switch_only_while_it_is_on(monkeypatch):
    monkeypatch.delenv('PIQ_TEAM_VETO', raising=False)
    monkeypatch.delenv('PIQ_TOP_FULL_WINDOW', raising=False)
    monkeypatch.setenv('PIQ_RUN_RATE', '0')
    assert json.dumps(pm.stats_key('lighter', 'left', None)) == json.dumps(OLD_KEY)
    for value in (None, '', '1'):  # on unless the switch is 0
        if value is None:
            monkeypatch.delenv('PIQ_RUN_RATE')
        else:
            monkeypatch.setenv('PIQ_RUN_RATE', value)
        assert pm.stats_key('lighter', 'left', None) == {**OLD_KEY, 'run_rate': True}


def _a_map(path, swapped: int, windows: int = 15):
    """A map holding only kits: team 0 is the lighter in every window once swaps are undone."""
    import numpy as np

    base = np.array([[200.0, 128.0, 128.0], [60.0, 128.0, 140.0]])
    swap = np.arange(windows) < swapped
    kit = np.stack([base[::-1] if s else base for s in swap])
    np.savez(path, kit_lab=kit, swap=swap)


def test_only_a_half_whose_team_a_changed_with_the_kit_rule_is_counted_again(monkeypatch, tmp_path):
    """Halves finished before ec67a3f: eb2 and ww2 (most windows swapped) are made again, once;
    every other half keeps the key it has and is not."""
    monkeypatch.delenv('PIQ_TEAM_VETO', raising=False)
    monkeypatch.setenv('PIQ_LOOK_JOIN', '0')  # no people step here
    monkeypatch.delenv('PIQ_TOP_FULL_WINDOW', raising=False)
    maps = tmp_path / 'maps'
    maps.mkdir()
    monkeypatch.setattr(pm, 'MAPS', maps)
    _a_map(maps / 'xx1.npz', swapped=2)  # a few windows swapped: the median is the same either way
    _a_map(maps / 'xx2.npz', swapped=12)  # most swapped: the old median named the other team
    assert not pm.team_a_rule_changed(maps / 'xx1.npz')
    assert pm.team_a_rule_changed(maps / 'xx2.npz')
    assert not pm.team_a_rule_changed(maps / 'missing.npz')  # no map: left alone
    out = tmp_path / 'out'
    out.mkdir()
    for t in ('xx1', 'xx2'):  # finished before the fix: the key every old game has
        (out / f'pipe_{t}.json').write_text('{}')
        (out / f'pipe_{t}.key.json').write_text(json.dumps(OLD_KEY))
    counted = []

    class FakeRun:
        a = argparse.Namespace(plan=False, tag_log=None, ours='lighter')
        tags = ['xx1', 'xx2']

        def say(self, text):
            pass

        def py(self, name, module, *args):
            counted.append(name)
            args[args.index('--out') + 1].write_text('{}')

    FakeRun.out = out
    monkeypatch.setattr(pm, 'attacks_first', lambda r: 'left')
    pm.step_stats(FakeRun())
    assert counted == ['stats_xx2']
    assert json.loads((out / 'pipe_xx1.key.json').read_text()) == OLD_KEY  # untouched
    assert json.loads((out / 'pipe_xx2.key.json').read_text()) == {**OLD_KEY, 'team_kit': 'swapped'}
    pm.step_stats(FakeRun())
    assert counted == ['stats_xx2']  # and not again


def test_crossed_teams_stop_the_run_with_a_card_and_the_override_reaches_the_merge():
    # The merge's refusal is a code a retry cannot change, so the run stops at once with a card.
    assert pm.CROSSED_TEAMS_RC == cached_report.CROSSED_TEAMS_RC
    args = pm.build_parser().parse_args(['wb', '--stop-crossed-teams', '--no-publish'])
    assert args.stop_crossed_teams is True
    assert pm.build_parser().parse_args(['wb']).stop_crossed_teams is False


@pytest.mark.parametrize('stop', [False, True])
def test_the_stop_switch_reaches_the_merge_only_when_asked(tmp_path, stop):
    calls = []

    class Done(Exception):
        pass

    class FakeRun:
        out = tmp_path
        g = 'xx'
        tags = ['xx1', 'xx2']
        a = argparse.Namespace(no_publish=True, plan=False, stop_crossed_teams=stop)

        def py(self, name, *args, **kwargs):
            calls.append((name, args, kwargs))
            raise Done

    with pytest.raises(Done):
        pm.step_publish(FakeRun())
    ((name, args, kwargs),) = calls
    assert name == 'merge'
    assert ('--stop-crossed-teams' in args) is stop
    # Whatever the switch, a refusal is final: the run stops with the coach's card at once.
    assert kwargs['no_retry'] == {pm.CROSSED_TEAMS_RC: pm.TEAMS_CROSSED}
