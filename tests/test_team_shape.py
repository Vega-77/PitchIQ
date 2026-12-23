"""A figure's usual place in its team (`pitchiq/team_shape.py`): the place maths, a change of
ends, too little time, and a report that is unchanged unless `PIQ_TEAM_SHAPE=1` asks.

Run:  .venv/Scripts/python.exe -m pytest tests/test_team_shape.py -q
"""

import json

import numpy as np
import pytest

from pitchiq import map_stats as M
from pitchiq import team_shape as T
from pitchiq.cli import map_report as cli

FPS = 30.0
L, W = 105.0, 68.0
# Ten outfielders of team 0 attacking right: (x, y) on the pitch, a back four to a striker.
SPOTS = [
    (22.0, 12.0),
    (20.0, 28.0),
    (20.0, 40.0),
    (22.0, 56.0),
    (45.0, 18.0),
    (47.0, 34.0),
    (45.0, 50.0),
    (62.0, 24.0),
    (66.0, 44.0),
    (64.0, 34.0),
]


def _offsets(spots):
    """The expected (depth, width) of each spot against the mean of the others."""
    xs = np.array([s[0] for s in spots])
    ys = np.array([s[1] for s in spots])
    n = len(spots)
    return (xs - (xs.sum() - xs) / (n - 1)), (ys - (ys.sum() - ys) / (n - 1))


def table(minutes=6.0, spots=SPOTS, ours_defends_left=True, keepers=True, extra=()):
    """Team 0 on `spots` (tracks 0..), team 1 mirrored (tracks 100..), a keeper each.

    `ours_defends_left` False turns the whole pitch, so team 0 attacks left.
    `extra` is more rows (f is filled in) as (trk, x, y, team, role)."""
    n = int(minutes * 60 * FPS)
    f = np.repeat(np.arange(n), 1)
    cols = {k: [] for k in ('f', 'trk', 'x', 'y', 'team', 'role')}

    def add(trk, x, y, team, role):
        if not ours_defends_left:
            x, y = L - x, W - y
        cols['f'].append(f)
        cols['trk'].append(np.full(n, trk))
        cols['x'].append(np.full(n, x, float))
        cols['y'].append(np.full(n, y, float))
        cols['team'].append(np.full(n, team))
        cols['role'].append(np.full(n, role))

    for k, (x, y) in enumerate(spots):
        add(k, x, y, 0, M.OUTFIELD)
        add(100 + k, L - x, W - y, 1, M.OUTFIELD)
    if keepers:
        add(50, 3.0, 34.0, 0, M.KEEPER)
        add(150, L - 3.0, 34.0, 1, M.KEEPER)
    for trk, x, y, team, role in extra:
        add(trk, x, y, team, role)
    out = {k: np.concatenate(v) for k, v in cols.items()}
    order = np.argsort(out['f'], kind='stable')
    out = {k: v[order] for k, v in out.items()}
    return M.MapTable(
        f=out['f'],
        trk=out['trk'],
        x=out['x'],
        y=out['y'],
        seen=np.ones(len(order), bool),
        alpha=np.ones(len(order)),
        team=out['team'],
        role=out['role'],
        fps=FPS,
        length_m=L,
        width_m=W,
    )


def figures(n=10):
    """Each track its own figure, cluster id = track number."""
    return [{'cluster_id': k, 'track_ids': [k * 3]} for k in range(n)]


def by_cluster(half):
    return {r['cluster_id']: r for r in half['figures']}


class TestPlace:
    def test_depth_and_width_are_the_offset_from_the_other_team_mates(self):
        half = T.half_places(table(), figures(), 0, half=1)
        want_d, want_w = _offsets(SPOTS)
        got = by_cluster(half)
        assert len(got) == 10 and half['direction_known'] and half['attacking_end'] == 'right'
        for k in range(10):
            assert got[k]['depth_m'] == pytest.approx(want_d[k], abs=0.06)
            assert got[k]['width_m'] == pytest.approx(want_w[k], abs=0.06)
            assert got[k]['minutes'] == pytest.approx(6.0, abs=0.05)

    def test_band_words_name_a_line_only_when_clear_of_the_cuts(self):
        assert [T.band_of(d) for d in (-9.0, -5.6, -4.0, -2.4, 0.0, 2.4, 4.0, 5.6, 9.0)] == [
            'back',
            'back',
            None,
            'middle',
            'middle',
            'middle',
            None,
            'front',
            'front',
        ]
        got = by_cluster(T.half_places(table(), figures(), 0, half=1))
        assert got[0]['band'] == 'back' and got[9]['band'] == 'front'

    def test_a_change_of_ends_gives_the_same_places(self):
        a = T.half_places(table(), figures(), 0, half=1)
        b = T.half_places(table(ours_defends_left=False), figures(), 0, half=2)
        assert a['attacking_end'] == 'right' and b['attacking_end'] == 'left'
        ga, gb = by_cluster(a), by_cluster(b)
        for k in ga:
            assert gb[k]['depth_m'] == pytest.approx(ga[k]['depth_m'], abs=0.06)
            assert gb[k]['width_m'] == pytest.approx(ga[k]['width_m'], abs=0.06)

    def test_the_second_half_carries_its_cluster_shift_and_the_published_names(self):
        half = T.half_places(
            table(), figures(), 0, half=2, cluster_shift=40, named={40, 41, 42, 99}
        )
        assert sorted(by_cluster(half)) == [40, 41, 42]
        assert half['half'] == 2 and half['cluster_ids'] == [40, 41, 42]

    def test_two_tracks_of_one_figure_count_once(self):
        # figure 0 is split: its track 0 for the first three minutes, track 1000 for the rest
        t = table(extra=())
        gone = (t.trk == 0) & (t.f >= 3 * 60 * FPS)
        t.trk[gone] = 1000
        figs = figures()
        figs[0] = {'cluster_id': 0, 'track_ids': [0, 3000]}
        got = by_cluster(T.half_places(t, figs, 0, half=1))
        assert got[0]['minutes'] == pytest.approx(6.0, abs=0.05)
        assert got[0]['depth_m'] == pytest.approx(_offsets(SPOTS)[0][0], abs=0.06)

    def test_a_second_ring_on_a_player_is_not_another_team_mate(self):
        # a ring 0.8 m from track 4 (a double): the others' centre must stay as without it
        extra = [(77, SPOTS[4][0] + 0.8, SPOTS[4][1], 0, M.OUTFIELD)]
        figs = figures() + [{'cluster_id': 77, 'track_ids': [77 * 3]}]
        got = by_cluster(T.half_places(table(extra=extra), figs, 0, half=1))
        want_d, _ = _offsets(SPOTS)
        for k in (0, 1, 2, 3, 5, 6, 7, 8, 9):
            assert got[k]['depth_m'] == pytest.approx(
                want_d[k], abs=0.15
            )  # not the 0.5 m a tenth mate adds

    def test_the_keeper_is_never_in_a_centre_and_gets_no_place(self):
        figs = figures() + [{'cluster_id': 50, 'track_ids': [150]}]
        got = by_cluster(T.half_places(table(), figs, 0, half=1))
        assert 50 not in got
        want_d, _ = _offsets(SPOTS)
        assert got[0]['depth_m'] == pytest.approx(want_d[0], abs=0.06)


class TestLeftOut:
    def test_under_five_usable_minutes_is_not_listed(self):
        half = T.half_places(table(minutes=4.5), figures(), 0, half=1)
        assert half['figures'] == [] and half['direction_known']
        assert half['cluster_ids'] == list(range(10))  # still known to be in this half

    def test_exactly_enough_minutes_is_listed(self):
        assert len(T.half_places(table(minutes=5.2), figures(), 0, half=1)['figures']) == 10

    def test_five_others_are_needed_in_view(self):
        # six outfielders: each has five others only while all six are seen
        six = SPOTS[:6]
        t = table(spots=six)
        assert len(T.half_places(t, figures(6), 0, half=1)['figures']) == 6
        seen_five = SPOTS[:5]
        assert T.half_places(table(spots=seen_five), figures(5), 0, half=1)['figures'] == []

    def test_no_attack_direction_leaves_every_figure_out(self):
        t = table(keepers=False)
        assert T.direction_known(t) is False
        half = T.half_places(t, figures(), 0, half=1)
        assert half['direction_known'] is False and half['attacking_end'] is None
        assert half['figures'] == []

    def test_window_means_can_give_the_direction(self):
        t = table(keepers=False)
        t.side_x = np.array([[20.0, 80.0]] * 8 + [[20.0, 80.0], [80.0, 20.0]])
        assert T.direction_known(t) is True
        t.side_x = np.array([[20.0, 80.0], [80.0, 20.0]] * 5)
        assert T.direction_known(t) is False

    def test_a_window_whose_team_split_failed_gives_no_places(self):
        grey = [(200 + k, 50.0 + k, 30.0, 2, M.OUTFIELD) for k in range(3)]  # 3 grey dots a frame
        t = table(extra=grey)
        t.windows = np.array([[0, int(t.f.max()) + 1]])
        assert not M.split_checks(t)[0]['ok']
        assert T.half_places(t, figures(), 0, half=1)['figures'] == []
        t.windows = None
        assert len(T.half_places(t, figures(), 0, half=1)['figures']) == 10

    def test_the_block_holds_plain_json_and_its_settings(self):
        block = T.match_block([T.half_places(table(), figures(), 0, half=1)])
        text = json.dumps(block, allow_nan=False)
        assert len(text) < 3000
        assert block['min_minutes'] == 5.0 and block['min_others'] == 5


def _save(path, t):
    kit = np.zeros((1, 2, 3))
    kit[0, 1, 0] = 200.0
    kit[0, 0, 0] = 60.0
    np.savez(
        path,
        **{k: getattr(t, k) for k in ('f', 'trk', 'x', 'y', 'seen', 'alpha', 'team', 'role')},
        fps=FPS,
        length_m=L,
        width_m=W,
        win_lo=np.array([0]),
        win_hi=np.array([int(t.f.max()) + 1]),
        kit_lab=kit,
        swap=np.array([False]),
    )


def _run(tmp_path, monkeypatch, switch):
    h1 = tmp_path / 'half.npz'
    _save(h1, table())
    rep = tmp_path / 'pipe_half.json'
    rep.write_text(json.dumps({'clusters': figures(), 'tracks': [], 'events': []}), 'utf-8')
    into = tmp_path / 'pipe.json'
    into.write_text(
        json.dumps(
            {
                'teams': {'team_a': {}, 'team_b': {}},
                'clusters': [{'cluster_id': k} for k in range(10)],
            }
        ),
        'utf-8',
    )
    if switch is None:
        monkeypatch.delenv('PIQ_TEAM_SHAPE', raising=False)
    else:
        monkeypatch.setenv('PIQ_TEAM_SHAPE', switch)
    out = tmp_path / f'report_{switch}.json'
    argv = [str(h1), '--ours', '0', '--period', '2', '--into', str(into)]
    assert cli.main([*argv, '--halves', str(rep), '--out', str(out)]) == 0
    return out.read_bytes()


class TestTheSwitch:
    def test_off_the_report_is_the_same_bytes_with_or_without_the_variable(
        self, tmp_path, monkeypatch
    ):
        unset = _run(tmp_path, monkeypatch, None)
        zero = _run(tmp_path, monkeypatch, '0')
        assert unset == zero and b'team_shape' not in unset

    def test_on_adds_one_block_to_our_team_and_changes_nothing_else(self, tmp_path, monkeypatch):
        off = json.loads(_run(tmp_path, monkeypatch, None))
        on = json.loads(_run(tmp_path, monkeypatch, '1'))
        shape = on['teams']['team_a'].pop('team_shape')
        assert on == off
        assert 'team_shape' not in on['teams']['team_b']
        assert [h['half'] for h in shape['halves']] == [2]  # --period names the half
        assert len(shape['halves'][0]['figures']) == 10

    def test_on_without_the_half_reports_says_so_and_writes_none(
        self, tmp_path, monkeypatch, capsys
    ):
        h1 = tmp_path / 'half.npz'
        _save(h1, table())
        monkeypatch.setenv('PIQ_TEAM_SHAPE', '1')
        out = tmp_path / 'r.json'
        assert cli.main([str(h1), '--ours', '0', '--period', '1', '--out', str(out)]) == 0
        assert 'needs --halves' in capsys.readouterr().err
        assert b'team_shape' not in out.read_bytes()
