"""Two halves joined into one report: which way each team was attacking, half by half.

The teams change ends at half time. A team's one `attacking_end` is therefore null over
the two halves (`pitchiq/map_stats.py` does the same), and what says which way a heat map
or a pass was going is stamped on each track and event from its own half's report.
"""

import json

import pytest

from pitchiq.experiments.cached_report import (
    CROSSED_KIT_MARGIN,
    CROSSED_TEAMS_RC,
    LEANING_KIT_MARGIN,
    CrossedTeams,
    build_parser,
    kit_crossing,
    merge,
    run_merge,
)


def a_half(source, a_end, b_end, window):
    team = lambda end: {'attacking_end': end, 'passes_attempted': 1}  # noqa: E731
    return {
        'source': source,
        'window': {'start_s': window[0], 'end_s': window[1]},
        'duration_s': float(window[1] - window[0]),
        'teams': {'team_a': team(a_end), 'team_b': team(b_end)},
        'tracks': [
            {'cluster_id': 0, 'team': 'team_a', 'track_ids': [0]},
            {'cluster_id': 1, 'team': 'team_b', 'track_ids': [1]},
            {'cluster_id': 2, 'team': 'unknown', 'track_ids': [2]},
        ],
        'clusters': [
            {'cluster_id': 0, 'track_ids': [0]},
            {'cluster_id': 1, 'track_ids': [1]},
            {'cluster_id': 2, 'track_ids': [2]},
        ],
        'events': [
            {'event_id': 'a', 'type': 'pass', 'team': 'team_a', 'track_id': 0},
            {'event_id': 'b', 'type': 'pass', 'team': 'team_b', 'track_id': 1},
            {'event_id': 'u', 'type': 'pass', 'team': 'unknown', 'track_id': 2},
        ],
        'warnings': [],
        'trustworthy': True,
    }


def two_halves():
    return [
        a_half('first.mp4', 'left', 'right', (0, 2700)),
        a_half('second.mp4', 'right', 'left', (2700, 5400)),
    ]


def test_a_team_has_no_one_end_over_two_halves():
    merged = merge(two_halves())
    assert merged['teams']['team_a']['attacking_end'] is None
    assert merged['teams']['team_b']['attacking_end'] is None


def test_each_track_says_which_way_its_half_went():
    merged = merge(two_halves())
    ends = {t['cluster_id']: t['attacking_end'] for t in merged['tracks']}
    # The second half's clusters are moved clear of the first's (ids 3, 4, 5).
    assert ends == {0: 'left', 1: 'right', 2: None, 3: 'right', 4: 'left', 5: None}


def test_each_event_says_which_way_its_half_went():
    merged = merge(two_halves())
    ends = [(e['event_id'], e['attacking_end']) for e in merged['events']]
    assert ends == [
        ('a', 'left'),
        ('b', 'right'),
        ('u', None),
        ('a', 'right'),
        ('b', 'left'),
        ('u', None),
    ]


def test_a_half_that_did_not_know_stamps_nothing_rather_than_a_guess():
    first, second = two_halves()
    second['teams']['team_a']['attacking_end'] = None
    merged = merge([first, second])
    assert [e['attacking_end'] for e in merged['events']][3] is None


def test_a_match_counted_two_ways_loses_the_pair_but_keeps_the_entries_seen_time():
    first, second = two_halves()
    for t in first['tracks']:  # only the first half was placed by the linked camera
        t.update(seen_distance_m=90.0, seen_s=60.0)
    for c in first['clusters'] + second['clusters']:
        c['seen_s'] = 240.0
    merged = merge([first, second])
    assert not any('seen_s' in t or 'seen_distance_m' in t for t in merged['tracks'])
    assert [c['seen_s'] for c in merged['clusters']] == [240.0] * 6


def test_the_shape_is_graded_by_the_worse_half_and_xg_is_left_alone():
    first, second = two_halves()
    first['calibration_error_m'], second['calibration_error_m'] = 0.13, 0.41
    merged = merge([first, second])
    assert merged['shape_calibration_error_m'] == 0.41
    # `calibration_error_m` is what gates xG; a number nobody measured over the match
    # does not take its place.
    assert merged['calibration_error_m'] is None


def test_a_half_with_no_fit_makes_the_shapes_fit_unknown_not_the_other_halfs():
    first, second = two_halves()
    first['calibration_error_m'], second['calibration_error_m'] = 0.13, None
    assert merge([first, second])['shape_calibration_error_m'] is None
    first['calibration_error_m'] = None
    assert merge([first, second])['shape_calibration_error_m'] is None


def with_possession(half, a_s, b_s):
    for team, held in (('team_a', a_s), ('team_b', b_s)):
        side = half['teams'][team]
        live = a_s + b_s
        side['possession_s'] = held
        side['possession_pct'] = held / live if live else None


def test_match_possession_is_seconds_over_seconds_not_a_mean_of_shares():
    """A short half with a big share must not count as much as a long one: 90 of 100 s in a
    half of 100 s and 10 of 1000 s in a half of 1000 s is 100 of 1100 s, not 50%."""
    first, second = two_halves()
    with_possession(first, 90.0, 10.0)
    with_possession(second, 10.0, 990.0)
    merged = merge([first, second])['teams']
    assert merged['team_a']['possession_pct'] == round(100 / 1100, 4)
    assert merged['team_b']['possession_pct'] == round(1000 / 1100, 4)
    assert merged['team_a']['possession_s'] == 100.0
    # The old reading, a mean of 0.9 and 0.01 weighted by the halves' equal length: ~0.455.


def test_a_half_with_no_ball_to_follow_makes_the_match_figure_unknown():
    """One half's share is not the match's. 60% of one half and nothing known of the other
    says nothing about the match, so it is a dash, not 60%."""
    first, second = two_halves()
    with_possession(first, 60.0, 40.0)
    with_possession(second, 0.0, 0.0)
    merged = merge([first, second])['teams']
    assert merged['team_a']['possession_pct'] is None
    assert merged['team_a']['possession_s'] is None
    assert merged['team_b']['possession_pct'] is None


def with_pressing(half, allowed, actions, segments=None):
    for side in half['teams'].values():
        side['ppda_allowed'], side['ppda_actions'] = allowed, actions
        side['pressing_segments'] = segments


def test_a_half_under_thirty_minutes_still_counts_towards_the_match_ppda():
    """`pressing_segments` is null for a half too short to hold two 15-minute blocks, so a
    PPDA summed from the blocks dropped it. Whole-half counts do not."""
    first, second = two_halves()
    with_pressing(first, 60, 10)
    with_pressing(second, 40, 10)
    assert merge([first, second])['teams']['team_a']['ppda'] == 5.0
    merged = merge([first, second])['teams']['team_a']
    assert (merged['ppda_allowed'], merged['ppda_actions']) == (100, 20)


def test_the_five_action_minimum_still_holds_over_the_match():
    first, second = two_halves()
    with_pressing(first, 60, 2)
    with_pressing(second, 40, 2)
    assert merge([first, second])['teams']['team_a']['ppda'] is None


def test_a_half_with_no_counts_makes_the_match_ppda_unknown():
    first, second = two_halves()
    with_pressing(first, 60, 10)
    with_pressing(second, None, None)
    merged = merge([first, second])['teams']['team_a']
    assert merged['ppda'] is None and merged['ppda_allowed'] is None


def test_halves_from_before_the_counts_are_summed_from_their_blocks():
    first, second = two_halves()
    block = [{'allowed': 30, 'actions': 3}, {'allowed': 30, 'actions': 3}]
    for half in (first, second):
        for side in half['teams'].values():
            side['pressing_segments'] = block
    assert merge([first, second])['teams']['team_a']['ppda'] == 10.0


def test_halves_from_before_the_seconds_were_carried_are_put_together_by_length():
    first, second = two_halves()
    first['teams']['team_a']['possession_pct'] = 0.6
    second['teams']['team_a']['possession_pct'] = 0.4
    merged = merge([first, second])['teams']['team_a']
    assert merged['possession_pct'] == 0.5 and merged['possession_s'] is None
    second['teams']['team_a']['possession_pct'] = None
    assert merge([first, second])['teams']['team_a']['possession_pct'] is None


def test_halves_that_agree_keep_the_one_end():
    """Only ever a single half's report run through the merge: two real halves do not."""
    one = [a_half('first.mp4', 'left', 'right', (0, 2700))]
    merged = merge(one)
    assert merged['teams']['team_a']['attacking_end'] == 'left'
    assert merged['teams']['team_b']['attacking_end'] == 'right'


def with_territory(half, team, shares, seconds):
    third = dict(zip(('defensive', 'middle', 'attacking'), shares))
    half['teams'][team]['territory'] = {**third, 'seconds': seconds}


def test_match_territory_is_weighted_by_the_seconds_it_is_measured_over():
    """10 s of a half's ball at 90% in the final third and 500 s of the other's at 50%: the
    weights were possession share times the half's length (2480 against 1452) and gave 0.75,
    where 259 of the 510 s measured were in the final third, 0.51."""
    first, second = two_halves()
    first['duration_s'], second['duration_s'] = 2755.0, 2905.0
    first['teams']['team_a']['possession_pct'] = 0.9
    second['teams']['team_a']['possession_pct'] = 0.5
    with_territory(first, 'team_a', (0.0, 0.1, 0.9), 10.0)
    with_territory(second, 'team_a', (0.25, 0.25, 0.5), 500.0)
    merged = merge([first, second])['teams']['team_a']['territory']
    assert merged['attacking'] == round((9.0 + 250.0) / 510.0, 4)
    assert merged['defensive'] == round(125.0 / 510.0, 4)
    assert merged['seconds'] == 510.0


def test_a_half_without_territory_seconds_makes_the_match_territory_unknown():
    first, second = two_halves()
    first['teams']['team_a']['possession_pct'] = second['teams']['team_a']['possession_pct'] = 0.5
    with_territory(first, 'team_a', (0.2, 0.5, 0.3), 100.0)
    assert merge([first, second])['teams']['team_a']['territory'] is None
    second['teams']['team_a']['territory'] = {'defensive': 0.2, 'middle': 0.5, 'attacking': 0.3}
    assert merge([first, second])['teams']['team_a']['territory'] is None


def test_halves_from_before_the_territory_seconds_are_put_together_as_they_were():
    first, second = two_halves()
    for half, pct, shares in ((first, 0.6, (0.2, 0.4, 0.4)), (second, 0.4, (0.4, 0.4, 0.2))):
        half['teams']['team_a']['possession_pct'] = pct
        half['teams']['team_a']['territory'] = dict(
            zip(('defensive', 'middle', 'attacking'), shares)
        )
    merged = merge([first, second])['teams']['team_a']['territory']
    assert merged['attacking'] == round((0.4 * 0.6 + 0.2 * 0.4) / 1.0, 4)
    assert merged['seconds'] == 0.0


def test_a_merged_report_says_where_each_half_sits_in_the_video():
    merged = merge(
        [
            a_half('first.mp4', 'left', 'right', (630, 3330)),
            a_half('second.mp4', 'right', 'left', (4230, 6985)),
        ]
    )
    assert merged['halves'] == [{'start_s': 630, 'end_s': 3330}, {'start_s': 4230, 'end_s': 6985}]
    # The window still spans both, and a half with no window says nothing rather than a guess.
    assert merged['window'] == {'start_s': 630, 'end_s': 6985}
    odd = a_half('second.mp4', 'right', 'left', (4230, 6985))
    odd['window'] = {'start_s': None, 'end_s': None}
    assert 'halves' not in merge([a_half('first.mp4', 'left', 'right', (0, 10)), odd])


def test_the_published_summary_carries_the_halves_only_when_there_are_some():
    from pitchiq.publish_to_firestore import summary_payload

    merged = merge(two_halves())
    assert summary_payload(merged)['halves'] == merged['halves']
    assert 'halves' not in summary_payload(two_halves()[0])


# --------------------------------------------- halves that disagree about which team is ours

# Each half's two kits (team_a = ours, team_b), OpenCV Lab, from the development halves' maps
# (the lighter kit first, as `--ours lighter` makes it). Day kits are far apart; night kits are not.
EB = {
    1: ([132.0, 126.0, 128.0], [32.0, 125.0, 133.0]),
    2: ([122.0, 126.0, 128.0], [31.0, 125.0, 133.0]),
}
WW = {
    1: ([173.5, 128.0, 130.0], [61.5, 126.0, 136.0]),
    2: ([195.0, 127.0, 130.0], [67.0, 126.0, 137.0]),
}
NIGHT = ([65.0, 124.0, 130.0], [46.0, 127.0, 133.0])  # pi2: kits 19 apart


def coloured(kits, source):
    half = a_half(source, 'left', 'right', (0, 2700))
    half['clusters'] = [
        {'cluster_id': i, 'track_ids': [i], 'team': team, 'colour': colour}
        for i, (team, colour) in enumerate(
            zip(('team_a', 'team_b', 'team_a', 'team_b'), [*kits, *kits])
        )
    ]
    return half


def test_halves_with_the_same_team_ours_join(capsys):
    for kits in (EB, WW):
        merged = merge([coloured(kits[1], 'first.mp4'), coloured(kits[2], 'second.mp4')])
        assert len(merged['clusters']) == 8
    assert capsys.readouterr().err == ''


def test_halves_that_clearly_disagree_join_with_a_loud_warning(capsys):
    for kits in (EB, WW):
        first, second = coloured(kits[1], 'first.mp4'), coloured(kits[2][::-1], 'second.mp4')
        assert kit_crossing(first, second) > CROSSED_KIT_MARGIN
        merged = merge([first, second])
        assert len(merged['clusters']) == 8
        err = capsys.readouterr().err
        assert err.startswith('WARNING: second.mp4: the shirts we call ours here look like')
        assert 'counts the OTHER team for our players' in err and 'Check --ours' in err


def test_the_stop_is_opt_in(monkeypatch):
    first, second = coloured(EB[1], 'first.mp4'), coloured(EB[2][::-1], 'second.mp4')
    with pytest.raises(CrossedTeams, match='Stopped because --stop-crossed-teams was given'):
        merge([first, second], stop_crossed_teams=True)
    monkeypatch.setenv('PIQ_STOP_CROSSED_TEAMS', '1')
    with pytest.raises(CrossedTeams, match='Stopped because PIQ_STOP_CROSSED_TEAMS=1 was given'):
        merge([first, second])
    monkeypatch.setenv('PIQ_STOP_CROSSED_TEAMS', '0')
    assert len(merge([first, second])['clusters']) == 8


def test_night_kits_too_alike_to_tell_carry_on_with_a_warning(capsys):
    first, second = coloured(NIGHT, 'first.mp4'), coloured(NIGHT[::-1], 'second.mp4')
    gap = kit_crossing(first, second)
    assert LEANING_KIT_MARGIN < gap < CROSSED_KIT_MARGIN
    assert len(merge([first, second])['clusters']) == 8
    assert 'may call different teams ours' in capsys.readouterr().err


def test_halves_with_no_kit_colours_are_not_stopped(capsys):
    assert len(merge(two_halves())['clusters']) == 6
    assert 'no kit colour' in capsys.readouterr().err


def test_the_margin_sits_between_the_night_and_the_day_swaps():
    # Swapped day kits read +80..+112 and agreeing ones -100..-112; night kits (19-27 apart) +19..+27.
    gaps = [kit_crossing(coloured(k[1], 'a'), coloured(k[2][::-1], 'b')) for k in (EB, WW)]
    assert all(g > 75 for g in gaps)
    assert all(kit_crossing(coloured(k[1], 'a'), coloured(k[2], 'b')) < -90 for k in (EB, WW))
    assert 19 < kit_crossing(coloured(NIGHT, 'a'), coloured(NIGHT[::-1], 'b')) < 20


def test_merge_exits_with_the_crossed_code_only_when_asked(tmp_path, capsys):
    paths = []
    for name, half in (
        ('a', coloured(EB[1], 'first.mp4')),
        ('b', coloured(EB[2][::-1], 'second.mp4')),
    ):
        paths.append(tmp_path / f'{name}.json')
        paths[-1].write_text(json.dumps(half))
    out = tmp_path / 'out.json'
    plain = build_parser().parse_args(['merge', *map(str, paths), '--out', str(out)])
    assert run_merge(plain) == 0 and out.exists()
    out.unlink()
    asked = build_parser().parse_args(
        ['merge', *map(str, paths), '--out', str(out), '--stop-crossed-teams']
    )
    assert run_merge(asked) == CROSSED_TEAMS_RC
    assert not out.exists()
    assert 'Check --ours' in capsys.readouterr().err
