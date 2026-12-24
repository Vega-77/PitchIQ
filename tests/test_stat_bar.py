"""The bar for showing a stat (session step 4.6, docs/stat-bar.md).

Each stat's bar is the most it can be on any match; the match's gates, from the self-checks
and the report's coverage, can only take it down."""

from __future__ import annotations

from pitchiq import stat_bar as sb


def side(seen=0.87, tried=300, unknown=100, ppda=9.0):
    return dict(field_position=dict(seen_share=seen), passes_attempted=tried,
                passes_unknown=unknown, ppda=ppda)  # fmt: skip


def report(a=None, b=None):
    return dict(teams=dict(team_a=a or side(), team_b=b or side()))


def check(key, ok, text='some text'):
    return dict(key=key, ok=ok, text=text)


ALL_OK = [check(k, True) for k in ('goals', 'halves', 'possession', 'air', 'camera')]


def states(bar, keys):
    return [bar['stats'][k]['state'] for k in keys]


def test_the_23_picked_are_all_barred_and_every_hidden_one_says_why():
    assert len(sb.PICKED) == 23 and len(set(sb.PICKED)) == 23
    assert set(sb.PICKED) <= set(sb.BARS)
    bar = sb.stat_bar(report(), ALL_OK)
    assert set(bar['stats']) == set(sb.BARS)
    for key, entry in bar['stats'].items():
        assert entry['state'] in (sb.SHOWN, sb.FLOOR, sb.HIDDEN)
        if entry['state'] != sb.SHOWN:
            assert entry['text'], key


def test_on_a_clean_match_only_the_checked_stats_show():
    bar = sb.stat_bar(report(), ALL_OK)
    assert sb.shown(bar) == ['shape', 'team_position', 'player_position', 'running']
    assert bar['stats']['shot_map']['state'] == sb.FLOOR
    assert bar['stats']['goals'] == {'state': sb.SHOWN, 'text': ''}
    assert bar['label'] is None


def test_a_flag_hides_what_stands_on_it():
    goals = [c for c in ALL_OK if c['key'] != 'goals'] + [
        check('goals', False, 'found 3-2 goals, but the coach’s log says 2-2')
    ]
    bar = sb.stat_bar(report(), goals)
    assert states(bar, ['goals', 'shot_map']) == [sb.HIDDEN] * 2
    assert bar['stats']['goals']['text'] == 'Found 3-2 goals, but the coach’s log says 2-2.'
    assert sb.shown(bar) == ['shape', 'team_position', 'player_position', 'running']

    camera = [c for c in ALL_OK if c['key'] != 'camera'] + [check('camera', False, 'one is off')]
    bar = sb.stat_bar(report(), camera)
    assert sb.shown(bar) == []
    assert states(bar, ['goals']) == [sb.SHOWN]  # kick-offs are not placed by the camera
    assert 'camera check failed' in bar['stats']['shape']['text']


def test_no_logged_score_is_said_beside_the_goals():
    no_score = [c for c in ALL_OK if c['key'] != 'goals'] + [check('goals', None)]
    entry = sb.stat_bar(report(), no_score)['stats']['goals']
    assert entry['state'] == sb.SHOWN and entry['text'].startswith('Not checked')
    assert sb.stat_bar(report(), [])['stats']['goals']['text'].startswith('Not checked')


def test_odd_halves_or_air_put_a_label_on_the_match_not_a_hide():
    odd = [c for c in ALL_OK if c['key'] != 'halves'] + [
        check('halves', False, 'the second half is unlike the first: ball seen 0.48x')
    ]
    bar = sb.stat_bar(report(), odd)
    assert 'ball seen 0.48x' in bar['label']
    assert sb.shown(bar) == ['shape', 'team_position', 'player_position', 'running']


def test_shape_needs_the_players_seen_70_percent_of_the_time_on_both_sides():
    bar = sb.stat_bar(report(b=side(seen=0.62)), ALL_OK)
    assert states(bar, ['shape', 'team_position', 'player_position']) == [sb.HIDDEN] * 3
    assert '62%' in bar['stats']['shape']['text']
    assert bar['stats']['running']['state'] == sb.SHOWN
    # Not measured is not a pass.
    bar = sb.stat_bar(report(a=dict(side(), field_position=None)), ALL_OK)
    assert bar['stats']['shape']['state'] == sb.HIDDEN


def test_the_gates_that_wait_behind_a_bar_still_work(monkeypatch):
    # Passes and PPDA are hidden by their bar today; once checked, these gates take over.
    monkeypatch.setitem(sb.BARS, 'pass_accuracy', sb.Bar(sb.SHOWN, family='passes'))
    monkeypatch.setitem(sb.BARS, 'ppda', sb.Bar(sb.SHOWN, placed=True))
    bar = sb.stat_bar(report(), ALL_OK)
    assert states(bar, ['pass_accuracy', 'ppda']) == [sb.SHOWN] * 2
    bar = sb.stat_bar(report(a=side(unknown=180), b=side(ppda=1.95)), ALL_OK)
    assert states(bar, ['pass_accuracy', 'ppda']) == [sb.HIDDEN] * 2
    assert 'Over half' in bar['stats']['pass_accuracy']['text']
    assert 'PPDA of 1.9' in bar['stats']['ppda']['text']


def test_a_stat_hidden_by_its_bar_keeps_the_bars_reason_while_the_run_passes_its_check():
    bar = sb.stat_bar(report(), ALL_OK)
    assert bar['stats']['possession'] == {'state': sb.HIDDEN, 'text': sb.POSSESSION}
    assert bar['stats']['touches']['text'] == sb.UNCHECKED
    assert bar['stats']['passes']['text'] == sb.UNCHECKED


def test_a_failed_possession_check_is_the_reason_where_possession_is_missing():
    lost = '594 spells, 4.5 s each on average: under 5 s, the ball is lost too often to follow'
    spells = [c for c in ALL_OK if c['key'] != 'possession'] + [check('possession', False, lost)]
    bar = sb.stat_bar(report(), spells)
    said = bar['stats']['possession']
    assert said['state'] == sb.HIDDEN
    assert said['text'] == (
        'The video lost sight of the ball too often: possession came out as 594 separate pieces, '
        'too many to be real.'
    )
    assert 'spell' not in said['text'] and 'run' not in said['text'].split()
    # Everything that stands on possession says the same, once, and nothing else changes.
    for key in ('possessions', 'touches', 'territory'):
        assert bar['stats'][key] == said, key
    assert bar['stats']['passes']['text'] == sb.UNCHECKED
    assert bar['stats']['pass_accuracy']['text'] == sb.PASSES
    before = sb.stat_bar(report(), ALL_OK)
    assert {k: v['state'] for k, v in bar['stats'].items()} == {
        k: v['state'] for k, v in before['stats'].items()
    }
    # A check that did not run (None) says nothing: the bar's own reason stands.
    unknown = [c for c in ALL_OK if c['key'] != 'possession'] + [check('possession', None)]
    assert sb.stat_bar(report(), unknown)['stats']['possession']['text'] == sb.POSSESSION


def test_every_possession_failure_reads_plainly():
    def reason(text):
        checks = [c for c in ALL_OK if c['key'] != 'possession'] + [
            check('possession', False, text)
        ]
        return sb.stat_bar(report(), checks)['stats']['touches']['text']

    assert reason(
        '12 spells, 61.0 s each on average: over 40 s, a holder was kept through stoppages'
    ) == (
        'The video kept a player on the ball through stoppages: possession came out as only '
        '12 separate pieces for the time the ball was seen, too few to be real.'
    )
    assert reason(
        '1 spells, 3.0 s each on average: under 5 s, the ball is lost too often to follow'
    ) == ('The video lost sight of the ball too often: possession came out as 1 separate piece.')
    assert reason('no possession spells at all') == 'The video found no possession at all.'
    assert reason('something new: spells of a kind nobody wrote yet') == (
        'The check on possession failed for this video.'
    )


def _site(path):
    from pathlib import Path

    return (Path(__file__).parent.parent / path).read_text(encoding='utf-8')


def test_the_site_and_the_pipeline_null_the_same_player_fields():
    import re

    js = _site('shared/report-bar.js')
    block = js[js.index('const PLAYER_FIELDS') :]
    block = block[: block.index('});')]
    site = dict(re.findall(r"(cv\w+): '(\w+)'", block))
    assert site == {'cv' + k: v for k, v in sb.PLAYER_FIELDS.items()}
    assert set(site.values()) <= set(sb.BARS)


def test_every_key_the_pages_ask_about_is_a_stat_the_bar_knows():
    import re

    asked = set()
    for path in ('shared/report-press.js', 'coach/match-play.js', 'coach/match-shots.js',
                 'halftime/halftime.js'):  # fmt: skip
        text = _site(path)
        calls = re.findall(r'(?:isHidden|hideIfBarred|statState|barred|shown)\(([^)]*)\)', text)
        asked |= set(re.findall(r"'([a-z_]+)'", ' '.join(calls)))
    half = _site('halftime/halftime.js')
    asked |= set(re.findall(r": '([a-z_]+)'", half[half.index('const barOf') :][:600]))
    teams = _site('shared/report-teams.js')
    labels = teams[teams.index('const BAR_OF_TYPE') : teams.index('function withBar')]
    rows = set(re.findall(r": '([a-z_]+)'", labels))
    assert rows <= set(sb.BARS), rows - set(sb.BARS)
    assert asked <= set(sb.BARS), asked - set(sb.BARS)
    # Every stat the bar holds is drawn under it somewhere; the goals wait for a page
    # that draws the video's own score.
    drawn = rows | asked | set(sb.PLAYER_FIELDS.values())
    assert set(sb.BARS) - drawn <= {'goals'}, set(sb.BARS) - drawn
