"""Two halves joined into one report: which way each team was attacking, half by half.

The teams change ends at half time. A team's one `attacking_end` is therefore null over
the two halves (`pitchiq/map_stats.py` does the same), and what says which way a heat map
or a pass was going is stamped on each track and event from its own half's report.
"""

from pitchiq.experiments.cached_report import merge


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


def test_a_half_with_no_possession_figure_does_not_pull_the_match_down():
    """Possession is a share of live time. A half nobody held the ball in has none to give,
    so the match figure is the other half's, not a mean with a 0%."""
    first, second = two_halves()
    first['teams']['team_a']['possession_pct'] = 0.6
    second['teams']['team_a']['possession_pct'] = None
    assert merge([first, second])['teams']['team_a']['possession_pct'] == 0.6


def test_halves_that_agree_keep_the_one_end():
    """Only ever a single half's report run through the merge: two real halves do not."""
    one = [a_half('first.mp4', 'left', 'right', (0, 2700))]
    merged = merge(one)
    assert merged['teams']['team_a']['attacking_end'] == 'left'
    assert merged['teams']['team_b']['attacking_end'] == 'right'
