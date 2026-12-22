"""The people step connected to the stats and the report (PIQ_LOOK_JOIN, off by default).

CUTSTATS section 6's nine rules each have a test here (or in test_people.py for the functions that
were already there); the switch-off tests say what must stay exactly as it was. No video, no GPU, no
network: the site is a stand-in that records what is asked of it.
"""

import types
from pathlib import Path

import numpy as np
import pytest

from pitchiq import map_table, people
from pitchiq.cli import process_match as pm
from pitchiq.frame_table import FrameRecord, FrameTable
from pitchiq.identity import (
    PlayerCluster,
    clusters_from_entries,
    merge_tracks,
)
from pitchiq.map_table import HalfTable
from pitchiq.metrics import PositionSeries, clean_track, track_movement
from pitchiq.teams import TEAM_A, TEAM_B

FPS = 30.0


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for k in ('PIQ_LOOK_JOIN', 'PIQ_LOOK_MODEL', 'PIQ_TEAM_VETO', 'PIQ_MAP_PIECES'):
        monkeypatch.delenv(k, raising=False)


def run_args(**kw):
    a = dict(
        game='tt',
        video=Path('v.mp4'),
        lines='x',
        plan=False,
        team='T',
        match='M',
        no_publish=False,
        final=False,
    )
    a.update(kw)
    return types.SimpleNamespace(**a)


class FakeSite:
    """A Firestore stand-in that only answers `.get()` and records every call made on it."""

    def __init__(self, docs):
        self.docs, self.calls, self.path = docs, [], []

    def collection(self, name):
        self.calls.append(('collection', name))
        n = FakeSite(self.docs)
        n.calls, n.path = self.calls, [*self.path, name]
        return n

    def document(self, name):
        self.calls.append(('document', name))
        n = FakeSite(self.docs)
        n.calls, n.path = self.calls, [*self.path, name]
        return n

    def get(self):
        self.calls.append(('get', '/'.join(self.path)))
        data = self.docs.get('/'.join(self.path))
        return types.SimpleNamespace(exists=data is not None, to_dict=lambda: data)


# ------------------------------------------------------------------ the switch off is HEAD


class TestSwitchOff:
    def test_the_switch_is_off_unless_it_is_one(self, monkeypatch):
        assert not map_table.look_join_on()
        for v in ('0', '', 'yes', 'true'):
            monkeypatch.setenv('PIQ_LOOK_JOIN', v)
            assert not map_table.look_join_on()
        monkeypatch.setenv('PIQ_LOOK_JOIN', '1')
        assert map_table.look_join_on()

    def test_the_steps_are_heads_six(self):
        assert pm.step_functions() == (
            pm.step_halves,
            pm.step_camera,
            pm.step_pass,
            pm.step_ball_and_maps,
            pm.step_stats,
            pm.step_publish,
        )
        assert pm.STEPS == ('halves', 'camera', 'pass', 'ball beside map', 'stats', 'publish')

    def test_the_stats_key_is_heads(self, tmp_path):
        key = pm.stats_key('lighter', 'left', None)
        assert key == dict(
            ours='lighter',
            attacks_first='left',
            tag_log=None,
            tag_log_mtime=None,
            source='table',
            pictures=True,
        )
        assert list(key) == [
            'ours',
            'attacks_first',
            'tag_log',
            'tag_log_mtime',
            'source',
            'pictures',
        ]
        r = types.SimpleNamespace(tags=('tt1', 'tt2'), out=tmp_path)
        assert pm.look_join_key(r) == {}  # so `stats_key(..., **{})` is the call HEAD makes

    def test_the_maps_do_not_save_pieces_unasked(self):
        assert 'PIQ_MAP_PIECES' not in pm.Run(run_args()).env

    def test_the_stats_read_the_map_the_run_always_read(self, tmp_path):
        assert map_table.stats_map_path('tt1') == map_table.MAPS / 'tt1.npz'
        assert map_table.stats_map_path('tt1', tmp_path) == tmp_path / 'tt1.npz'

    def test_the_names_check_does_nothing(self):
        site = FakeSite({'teams/T/matches/M/cvMapping/players': {'byCluster': {'3': 'p'}}})
        r = types.SimpleNamespace(db=site, a=run_args())
        pm.check_names(r)
        assert site.calls == []

    def test_no_model_is_asked_for(self):
        assert pm.people_problems(types.SimpleNamespace(a=run_args())) == []

    def test_identify_calls_merge_tracks_exactly_as_before(self, monkeypatch):
        from pitchiq import pipeline

        seen = []
        real = merge_tracks
        monkeypatch.setattr(
            pipeline, 'merge_tracks', lambda *a, **k: (seen.append((a, k)), real(*a, **k))[1]
        )
        monkeypatch.setattr(
            pipeline,
            'clusters_from_entries',
            lambda *a, **k: pytest.fail('the people entries are for the switch on'),
        )
        tab = FrameTable(fps=FPS, frame_width=0, frame_height=0, records=[])
        report = types.SimpleNamespace(timings=None, clusters=None)
        from pitchiq.run_timing import Timings

        report.timings = Timings()
        pipeline._identify(report, tab, {}, None)
        ((args, kw),) = seen
        assert args == (tab, {}) and kw == dict(is_player=None, confident_sightings=None)

    def test_a_cluster_has_no_seen_time_and_prints_as_before(self):
        c = PlayerCluster(cluster_id=1, first_seen_s=10.0, last_seen_s=70.0, sightings=5)
        assert c.seen_s is None and c.minutes_tracked == 1.0
        assert 'seen_s' not in c.to_json() and 'span_s' not in c.to_json()

    def test_a_track_stats_row_has_no_flag_key(self):
        from pitchiq.report_export import TrackStats

        assert 'top_speed_flag' not in TrackStats(cluster_id=1, team='a').to_json()

    def test_a_map_without_entries_loads_with_none(self, tmp_path):
        assert load_half(tmp_path, cut=False).entries is None


# ------------------------------------------------------------------ the switch on


class TestSwitchOn:
    @pytest.fixture(autouse=True)
    def _on(self, monkeypatch):
        monkeypatch.setenv('PIQ_LOOK_JOIN', '1')

    def test_the_people_step_follows_the_maps(self):
        steps = pm.step_functions()
        assert steps[3] is pm.step_ball_and_maps and steps[4] is pm.step_people
        assert steps[5] is pm.step_stats and len(steps) == 7
        assert pm.STEPS_PEOPLE[4] == 'people'

    def test_the_maps_save_their_pieces_without_a_second_setting(self):
        assert pm.Run(run_args()).env['PIQ_MAP_PIECES'] == '1'

    def test_the_stats_key_follows_the_people_key(self):
        assert pm.stats_key('lighter', 'left', None, look_join='abc')['look_join'] == 'abc'
        assert 'look_join' not in pm.stats_key('lighter', 'left', None)

    def test_old_stats_are_never_reused_under_the_new_setting(self, tmp_path):
        r = types.SimpleNamespace(tags=('tt1', 'tt2'), out=tmp_path)
        with pytest.raises(pm.Stop, match='people step has not finished'):
            pm.look_join_key(r)
        for t in r.tags:
            (tmp_path / f'people_{t}.key.json').write_text('{"a": 1}')
        key = pm.look_join_key(r)
        assert len(key['look_join']) == 64
        (tmp_path / 'people_tt2.key.json').write_text('{"a": 2}')
        assert pm.look_join_key(r) != key
        base = pm.stats_key('lighter', 'left', None)
        assert (
            pm.stats_key('lighter', 'left', None, **key) != base
        )  # HEAD's saved key is not this key

    def test_the_cut_map_is_required_by_the_stats(self, tmp_path, monkeypatch):
        monkeypatch.setattr(map_table, 'PEOPLE_MAPS', tmp_path)
        with pytest.raises(SystemExit, match='people'):
            map_table.stats_map_path('tt1')
        (tmp_path / 'tt1.npz').write_bytes(b'x')
        assert map_table.stats_map_path('tt1') == tmp_path / 'tt1.npz'

    def test_identify_uses_the_entries_not_merge_tracks(self, monkeypatch):
        from pitchiq import pipeline
        from pitchiq.run_timing import Timings

        monkeypatch.setattr(
            pipeline, 'merge_tracks', lambda *a, **k: pytest.fail('the entries replace it')
        )
        tab = frames_table({1: ((0, 30), 5.0, 5.0)})
        report = types.SimpleNamespace(timings=Timings(), clusters=None)
        entries = dict(entry_of_tid={1: 7}, weak=set(), base_of_tid={})
        pipeline._identify(report, tab, {}, None, entries)
        assert [c.track_ids for c in report.clusters] == [{1}]


# ------------------------------------------------------------------ the model and the names


class TestModel:
    def test_the_default_is_own1_in_the_data_folder(self):
        assert people.model_path() == people.DEFAULT_MODEL
        assert people.DEFAULT_MODEL.parts[-2:] == ('models', 'own1.pt')
        assert people.DEFAULT_MODEL.parent.parent.name == 'PitchIQ-data'

    def test_the_setting_overrides_it(self, monkeypatch, tmp_path):
        monkeypatch.setenv('PIQ_LOOK_MODEL', str(tmp_path / 'm.pt'))
        assert people.model_path() == tmp_path / 'm.pt'

    def test_a_missing_model_is_one_clear_error_before_anything_runs(self, monkeypatch, tmp_path):
        monkeypatch.setenv('PIQ_LOOK_JOIN', '1')
        monkeypatch.setenv('PIQ_LOOK_MODEL', str(tmp_path / 'nope.pt'))
        why = people.model_problem()
        assert 'nope.pt' in why and 'Nothing was started' in why and 'PIQ_LOOK_MODEL' in why
        r = types.SimpleNamespace(a=run_args(), tags=('tt1', 'tt2'))
        assert pm.people_problems(r) == [why]
        with pytest.raises(pm.Stop, match='before anything long'):
            pm.check_inputs(types.SimpleNamespace(a=run_args(), g='tt', tags=('tt1', 'tt2')))

    def test_a_model_that_is_there_is_not_a_problem(self, monkeypatch, tmp_path):
        (tmp_path / 'm.pt').write_bytes(b'w')
        assert people.model_problem(tmp_path / 'm.pt') is None

    def test_the_step_stops_without_building_when_the_model_is_missing(self, tmp_path):
        with pytest.raises(SystemExit, match='not a file'):
            people.build_entries('tt1', tmp_path, tmp_path, model=tmp_path / 'nope.pt')

    def test_no_file_is_copied_or_made_for_it(self, monkeypatch, tmp_path):
        monkeypatch.setenv('PIQ_LOOK_MODEL', str(tmp_path / 'nope.pt'))
        people.model_problem()
        assert list(tmp_path.iterdir()) == []


class TestNames:
    def test_a_match_nobody_named_is_fine(self):
        assert pm.names_on_site(FakeSite({}), 'T', 'M') == []

    def test_named_figures_stop_the_run_before_it_publishes(self, monkeypatch):
        monkeypatch.setenv('PIQ_LOOK_JOIN', '1')
        site = FakeSite(
            {'teams/T/matches/M/cvMapping/players': {'byCluster': {'3': 'p1', '9': 'p2'}}}
        )
        r = types.SimpleNamespace(db=site, a=run_args())
        with pytest.raises(pm.Stop) as e:
            pm.check_names(r)
        text = str(e.value)
        assert '2 figure(s) named' in text and 'Nothing was published or changed' in text
        assert 'PIQ_LOOK_JOIN' in text and e.value.coach

    def test_a_coachs_event_review_counts_too(self, monkeypatch):
        monkeypatch.setenv('PIQ_LOOK_JOIN', '1')
        site = FakeSite({'teams/T/matches/M/cvReview/decisions': {'byEvent': {'e1': 'right'}}})
        with pytest.raises(pm.Stop, match='event verdict'):
            pm.check_names(types.SimpleNamespace(db=site, a=run_args()))

    def test_only_reads_are_made_on_the_site(self, monkeypatch):
        monkeypatch.setenv('PIQ_LOOK_JOIN', '1')
        site = FakeSite({'teams/T/matches/M/cvMapping/players': {'byCluster': {'3': 'p1'}}})
        with pytest.raises(pm.Stop):
            pm.check_names(types.SimpleNamespace(db=site, a=run_args()))
        assert {c[0] for c in site.calls} <= {'collection', 'document', 'get'}
        assert [c[1] for c in site.calls if c[0] == 'get'] == [
            'teams/T/matches/M/cvMapping/players',
            'teams/T/matches/M/cvReview/decisions',
        ]

    def test_no_site_no_check(self, monkeypatch):
        monkeypatch.setenv('PIQ_LOOK_JOIN', '1')
        pm.check_names(types.SimpleNamespace(db=None, a=run_args()))
        pm.check_names(types.SimpleNamespace(db=FakeSite({}), a=run_args(plan=True)))

    def test_publish_checks_again_and_publishes_nothing(self, monkeypatch, tmp_path):
        monkeypatch.setenv('PIQ_LOOK_JOIN', '1')
        site = FakeSite({'teams/T/matches/M/cvMapping/players': {'byCluster': {'3': 'p1'}}})
        ran = []
        r = types.SimpleNamespace(
            db=site,
            a=run_args(),
            g='tt',
            tags=('tt1', 'tt2'),
            out=tmp_path,
            py=lambda *a, **k: ran.append(a),
        )
        with pytest.raises(pm.Stop, match='already worked on it'):
            pm.step_publish(r)
        assert ran == []  # not even the merge: the published report is left alone


# ------------------------------------------------------------------ rule 3 and 4: refusals


def stretch(tid, f0, n, x0, y0, dx=0.0):
    f = np.arange(f0, f0 + n)
    return np.full(n, tid), f, x0 + dx * np.arange(n), np.full(n, float(y0))


def cat(*parts):
    return [np.concatenate(c) for c in zip(*parts)]


class TestRefusals:
    def test_two_pieces_sharing_frames_20_m_apart_are_two_entries(self):  # rule 3
        tid, f, x, y = cat(stretch(1, 0, 300, 10, 10), stretch(2, 270, 300, 30, 10))
        ent, info = people.refuse_conflicts(tid, f, x, y, np.full(len(tid), 5), FPS)
        assert len(set(ent[tid == 1])) == 1 and len(set(ent[tid == 2])) == 1
        assert ent[tid == 1][0] == 5  # the longer-held first stays (here: equal, the earlier)
        assert ent[tid == 2][0] >= people.ENTRY_REFUSED
        assert info['refused_frames'] == 1 and info['refused_speed'] == 0

    def test_the_longest_stretch_keeps_the_entry(self):
        tid, f, x, y = cat(stretch(1, 0, 100, 10, 10), stretch(2, 50, 500, 40, 10))
        ent, _ = people.refuse_conflicts(tid, f, x, y, np.full(len(tid), 5), FPS)
        assert ent[tid == 2][0] == 5 and ent[tid == 1][0] >= people.ENTRY_REFUSED

    def test_a_frame_is_never_in_two_pieces_of_one_entry(self):
        tid, f, x, y = cat(
            stretch(1, 0, 90, 10, 10), stretch(2, 60, 90, 11, 10), stretch(3, 200, 90, 12, 10)
        )
        ent, _ = people.refuse_conflicts(tid, f, x, y, np.full(len(tid), 5), FPS)
        kept = f[ent == 5]
        assert len(kept) == len(np.unique(kept))
        assert (ent[tid == 3] == 5).all()  # a clear join with the first still goes in

    def test_a_join_nobody_could_run_is_refused(self):  # rule 4, the eb1 case 330333 -> 330336
        tid, f, x, y = cat(stretch(1, 0, 60, 0, 10), stretch(2, 62, 60, 50, 10))  # 50 m in 2 frames
        ent, info = people.refuse_conflicts(tid, f, x, y, np.full(len(tid), 5), FPS)
        assert info['refused_speed'] == 1 and ent[tid == 2][0] >= people.ENTRY_REFUSED

    def test_5_m_in_a_tenth_of_a_second_is_refused_and_5_m_in_2_s_is_not(self):
        a = stretch(1, 0, 60, 0, 10)
        near = cat(a, stretch(2, 63, 60, 5.0 + 0.0, 10))  # last x 0, first 5: 5 m in 4 frames
        ent, _ = people.refuse_conflicts(*near, np.full(len(near[0]), 5), FPS)
        assert ent[near[0] == 2][0] >= people.ENTRY_REFUSED
        slow = cat(a, stretch(2, 120, 60, 5.0, 10))  # 5 m in ~2 s
        ent, _ = people.refuse_conflicts(*slow, np.full(len(slow[0]), 5), FPS)
        assert (ent == 5).all()

    def test_the_limit_is_twelve_metres_a_second_less_a_metre(self):
        a = stretch(1, 0, 30, 0, 10)  # ends at x = 0, frame 29
        for dist, expect_ok in ((12.9, True), (13.1, False)):
            tid, f, x, y = cat(a, stretch(2, 59, 30, dist, 10))  # 1 s gap
            ent, _ = people.refuse_conflicts(tid, f, x, y, np.full(len(tid), 5), FPS)
            assert (ent == 5).all() == expect_ok, dist

    def test_a_single_stretch_entry_is_never_tested(self):
        tid, f, x, y = stretch(1, 0, 60, 0, 10)
        ent, info = people.refuse_conflicts(tid, f, x, y, np.full(60, 5), FPS)
        assert (ent == 5).all() and info['refused_frames'] == info['refused_speed'] == 0

    def test_different_entries_never_touch_each_other(self):
        tid, f, x, y = cat(stretch(1, 0, 60, 0, 10), stretch(2, 0, 60, 50, 10))
        e = np.r_[np.full(60, 5), np.full(60, 6)]
        ent, _ = people.refuse_conflicts(tid, f, x, y, e, FPS)
        assert np.array_equal(ent, e)

    def test_input_order_does_not_matter(self):
        tid, f, x, y = cat(
            stretch(1, 0, 300, 10, 10), stretch(2, 270, 300, 30, 10), stretch(3, 900, 30, 12, 10)
        )
        e = np.full(len(tid), 5)
        a, _ = people.refuse_conflicts(tid, f, x, y, e, FPS)
        p = np.random.default_rng(1).permutation(len(tid))
        b, _ = people.refuse_conflicts(tid[p], f[p], x[p], y[p], e[p], FPS)
        assert np.array_equal(a[p], b)


# ------------------------------------------------------------------ cuts, rules 1, 6, 7


class TestCuts:
    def test_a_track_never_cut_keeps_its_id(self):
        tid, f, x, y = stretch(7 * 3 + 1, 0, 60, 0, 0)
        ent = np.full(60, 4)
        piece = people.piece_index(tid, f, ent)
        assert (piece == 0).all()
        new_trk, new_tid = people.cut_tids(tid // 3, tid % 3, piece)
        assert (new_tid == tid).all() and (new_trk == 7).all()

    def test_a_cut_piece_keeps_the_team_of_the_table(self):  # rule 6
        tid, f, x, y = cat(stretch(7 * 3 + 1, 0, 60, 0, 0), stretch(7 * 3 + 1, 60, 60, 1, 0))
        ent = np.r_[np.full(60, 4), np.full(60, 9)]
        piece = people.piece_index(tid, f, ent)
        new_trk, new_tid = people.cut_tids(tid // 3, tid % 3, piece)
        assert (new_tid % 3 == 1).all()
        assert set(new_trk) == {7, 8}
        assert len(set(new_tid)) == 2

    def test_pieces_of_one_track_and_two_teams_get_distinct_ids(self):
        tid = np.r_[
            np.full(60, 7 * 3), np.full(60, 7 * 3 + 2), np.full(60, 7 * 3), np.full(60, 7 * 3 + 2)
        ]
        f = np.r_[np.arange(0, 60), np.arange(60, 120), np.arange(120, 180), np.arange(180, 240)]
        ent = np.r_[np.full(60, 4), np.full(60, 4), np.full(60, 9), np.full(60, 9)]
        piece = people.piece_index(tid, f, ent)
        _, new_tid = people.cut_tids(tid // 3, tid % 3, piece)
        assert len(set(new_tid)) == 4 and set(new_tid % 3) == {0, 2}

    def test_cut_numbers_stay_small_however_many_pieces_a_track_has(self):
        # 12 pieces of a track with a large number, and a map whose largest track is 140,224: the
        # old `trk + 1_000_000 * j` ids passed 18 million (float32's last exact whole number
        # is 16,777,216) and 47 of them rounded on a full half
        piece = np.arange(12)
        new_trk, new_tid = people.cut_tids(np.full(12, 140_224), np.full(12, 1), piece, 140_225)
        assert new_trk[0] == 140_224 and new_trk[1:].tolist() == list(range(140_225, 140_236))
        assert new_tid.max() < 2**24 and (new_tid == new_trk * 3 + 1).all()
        assert (new_tid.astype(np.float32).astype(np.int64) == new_tid).all()

    def test_cut_numbers_that_float32_could_not_hold_are_refused_not_rounded(self):
        # a map whose own tracks are already near the limit: the new numbers would pass it
        piece = np.array([0, 1])
        with pytest.raises(ValueError, match='cannot be held exactly'):
            people.cut_tids([1, 1], [0, 0], piece, first_free=5_592_407)
        with pytest.raises(ValueError, match='not above track'):
            people.cut_tids([1, 9], [0, 0], piece, first_free=9)

    def test_a_cut_map_of_the_old_layout_is_refused(self, tmp_path):
        load_half(tmp_path)  # a good one reads
        with np.load(tmp_path / 'tt1.npz') as z:
            old = {k: z[k] for k in z.files if k != 'entry_base_tid'}
        np.savez(tmp_path / 'tt1.npz', **old)
        with pytest.raises(ValueError, match='older layout'):
            HalfTable.load('tt1', tmp_path / 'tt1.npz', track=tmp_path)

    def test_a_big_track_cut_twelve_times_gets_exact_numbers_through_the_whole_step(self):
        # full-half scale: track 140,224 cut into 12 pieces, the map's other tracks below it
        trk = 140_224
        parts = [stretch(trk * 3, 120 * k, 120, 0.001 * k, 0) for k in range(12)]
        tid, f, x, y = cat(*parts)
        label = np.repeat(np.arange(12), 120)
        out = people.make_entries(
            tid, f, x, y, tid // 3, tid % 3, np.full(len(f), -1), label, FPS, first_free=trk + 1
        )
        assert len(out['entry_of_tid']) == 12
        assert out['new_tid'].max() < 2**24 and out['new_tid'].max() == (trk + 11) * 3
        assert set(out['base_of_tid'].values()) == {trk * 3}
        assert (out['new_tid'].astype(np.float32).astype(np.int64) == out['new_tid']).all()

    def test_two_pieces_never_share_a_number(self):
        trk = np.array([5, 5, 6, 6, 5, 6])
        team = np.array([0, 0, 0, 0, 1, 1])
        piece = np.array([1, 2, 1, 2, 1, 1])
        new_trk, new_tid = people.cut_tids(trk, team, piece, 100)
        keys = {(a, b, c) for a, b, c in zip(trk, team, piece)}
        assert len(set(new_tid.tolist())) == len(keys) == 6
        assert not set(new_trk[piece > 0]) & {5, 6}  # nothing lands on a live track

    def test_make_entries_cuts_where_the_person_changes(self):
        tid, f, x, y = cat(stretch(7 * 3, 0, 120, 0, 0), stretch(7 * 3, 120, 120, 0.1, 0))
        label = np.r_[np.full(120, 1), np.full(120, 2)]
        out = people.make_entries(tid, f, x, y, tid // 3, tid % 3, np.full(240, -1), label, FPS)
        assert out['info']['cuts'] == 1 and out['info']['pieces'] == 2
        assert sorted(out['entry_of_tid'].values()) == [1, 2] and out['weak'] == []

    def test_no_line_across_a_join_and_the_distance_falls_by_exactly_the_line(
        self,
    ):  # rules 1 and 7
        # two pieces of one map track 60 m apart with a 30 s gap: one runnable line of 60 m
        t1, t2 = np.arange(0, 20, 1 / FPS), np.arange(50, 70, 1 / FPS)
        p1 = np.c_[10 + 0.5 * t1, np.full(len(t1), 10.0)]
        p2 = np.c_[p1[-1, 0] + 60 + 0.5 * (t2 - 50), np.full(len(t2), 10.0)]
        pieces = [PositionSeries(1, t1, p1), PositionSeries(2, t2, p2)]
        mv = [track_movement(clean_track(s), noise_m=None, smooth=False)[0] for s in pieces]
        joined = PositionSeries(1, np.r_[t1, t2], np.r_[p1, p2])
        whole = track_movement(clean_track(joined), noise_m=None, smooth=False)[0]
        assert whole.distance_m == pytest.approx(
            mv[0].distance_m + mv[1].distance_m + 60.0, abs=0.6
        )
        from pitchiq import pipeline

        report = types.SimpleNamespace(
            players=[
                types.SimpleNamespace(track_id=s.track_id * 3, movement=m)
                for s, m in zip(pieces, mv)
            ],
            warnings=[],
        )
        series = {s.track_id * 3: s for s in pieces}
        pipeline._distance_parity(report, series, {6: 3})
        # the whole half is these two pieces, so the fall is the line over the uncut total
        cut_total = mv[0].distance_m + mv[1].distance_m
        assert cut_total == pytest.approx(20.0, abs=0.5)
        # 60 m of the 80 m the uncut track would show is gone: 75%, over the 25% the cuts may take
        assert report.warnings and '75%' in report.warnings[0]

    def test_a_normal_cut_is_only_printed(self, capsys):
        from pitchiq import pipeline

        t1, t2 = np.arange(0, 200, 1 / FPS), np.arange(200 + 2, 400, 1 / FPS)
        p1 = np.c_[10 + 0.5 * t1, np.full(len(t1), 10.0)]
        p2 = np.c_[p1[-1, 0] + 1 + 0.5 * (t2 - 202), np.full(len(t2), 10.0)]
        pieces = [PositionSeries(1, t1, p1), PositionSeries(2, t2, p2)]
        mv = [track_movement(clean_track(s), noise_m=None, smooth=False)[0] for s in pieces]
        report = types.SimpleNamespace(
            players=[
                types.SimpleNamespace(track_id=s.track_id * 3, movement=m)
                for s, m in zip(pieces, mv)
            ],
            warnings=[],
        )
        pipeline._distance_parity(report, {s.track_id * 3: s for s in pieces}, {6: 3})
        assert report.warnings == [] and 'distance parity' in capsys.readouterr().out


# ------------------------------------------------------------------ rules 2, 5, 8: the entry in the report


def frames_table(spec, teams=None):
    """spec: {tid: ((frame0, n), x, y)} one dot a frame -> FrameTable of boxes."""
    by_frame: dict[int, list] = {}
    for tid, ((f0, n), x, y) in spec.items():
        for k in range(n):
            by_frame.setdefault(f0 + k, []).append([tid, x - 0.3, y - 1.8, x + 0.3, y, 1.0])
    recs = [
        FrameRecord(
            frame_index=f, timestamp_s=f / FPS, players=np.array(rows, np.float32).reshape(-1, 6)
        )
        for f, rows in sorted(by_frame.items())
    ]
    t = FrameTable(fps=FPS, frame_width=0, frame_height=0, records=recs, team_by_track=teams or {})
    t.presmoothed = True
    return t


class TestEntriesInTheReport:
    def test_minutes_tracked_is_seen_time_not_the_span(self):  # rule 2
        # 10 s seen, spread over 30 min: 10 pieces of 1 s, three minutes apart
        spec = {t: ((t * 5400, 30), 10.0, 10.0) for t in range(10)}
        tab = frames_table(spec)
        (c,) = clusters_from_entries(tab, {}, {t: 5 for t in spec}, min_sightings=5)
        assert c.seen_s == pytest.approx(10.0) and c.minutes_tracked == pytest.approx(10 / 60)
        assert c.span_s > 1500 and c.to_json()['span_s'] > 1500 and c.to_json()['seen_s'] == 10.0
        assert c.to_json()['minutes_tracked'] == 0.17

    def test_the_publish_filter_and_the_floor_read_the_seen_minutes(self):  # rule 2
        spec = {t: ((t * 5400, 30), 10.0, 10.0) for t in range(10)}
        (c,) = clusters_from_entries(frames_table(spec), {}, {t: 5 for t in spec}, min_sightings=5)
        from pitchiq.experiments.cached_report import merge

        row = {
            'cluster_id': 0,
            'track_ids': sorted(c.track_ids),
            'minutes_tracked': c.to_json()['minutes_tracked'],
        }
        assert row['minutes_tracked'] < 1.0  # what `merge(..., min_minutes=1)` keeps rows by
        assert (
            merge
        )  # the filter itself is `t['minutes_tracked'] >= min_minutes` (cached_report.merge)

    def test_a_cluster_without_seen_time_is_still_the_span(self):
        c = PlayerCluster(cluster_id=0, first_seen_s=0.0, last_seen_s=1800.0, sightings=300)
        assert c.minutes_tracked == 30.0

    def test_team_follows_the_table_and_ids_follow_sightings(self):
        spec = {3: ((0, 100), 5.0, 5.0), 6: ((200, 300), 6.0, 6.0), 7: ((600, 50), 7.0, 7.0)}
        tab = frames_table(spec, {3: TEAM_A, 6: TEAM_B, 7: TEAM_B})
        cl = clusters_from_entries(tab, {}, {3: 11, 6: 12, 7: 12}, min_sightings=20)
        assert [c.cluster_id for c in cl] == [0, 1]
        assert cl[0].track_ids == {6, 7} and cl[0].team == TEAM_B and cl[0].sightings == 350
        assert cl[1].track_ids == {3} and cl[1].team == TEAM_A

    def test_short_entries_and_non_players_are_dropped_as_today(self):
        tab = frames_table(
            {3: ((0, 100), 5.0, 5.0), 6: ((0, 10), 6.0, 6.0), 9: ((0, 100), 8.0, 8.0)}
        )
        cl = clusters_from_entries(
            tab, {}, {3: 1, 6: 2, 9: 3}, is_player=lambda t: t != 9, min_sightings=20
        )
        assert [c.track_ids for c in cl] == [{3}]

    def test_a_residual_entry_is_a_player_row_only_when_seen_a_minute(self):  # rule 8
        tab = frames_table({3: ((0, 600), 5.0, 5.0), 6: ((0, 3000), 6.0, 6.0)})
        cl = clusters_from_entries(
            tab, {}, {3: 20_000_001, 6: 20_000_002}, weak_entries={20_000_001, 20_000_002}
        )
        assert [c.track_ids for c in cl] == [{6}]  # 20 s dropped, 100 s kept
        both = clusters_from_entries(tab, {}, {3: 1, 6: 20_000_002}, weak_entries={20_000_002})
        assert len(both) == 2  # a joiner person is listed from 20 sightings

    def test_a_track_not_in_the_entries_is_not_a_player_row(self):
        tab = frames_table({3: ((0, 100), 5.0, 5.0), 4: ((0, 100), 9.0, 9.0)})
        assert [c.track_ids for c in clusters_from_entries(tab, {}, {3: 1})] == [{3}]

    def test_a_short_piece_gives_no_top_speed_and_the_entry_ignores_it(self):  # rule 5
        from pitchiq.events import EventLog
        from pitchiq.report_export import track_stats

        def mv(top, secs, dist=10.0):
            return types.SimpleNamespace(
                movement=types.SimpleNamespace(
                    distance_m=dist,
                    top_speed_kmh=top,
                    sprint_count=0,
                    sprint_distance_m=0.0,
                    accelerations=None,
                    top_acceleration_ms2=None,
                    position_noise_m=None,
                    minutes_tracked=secs / 60,
                ),
                heatmap=None,
                minutes_tracked=secs / 60,
            )

        def row(seen_s, pieces):
            c = PlayerCluster(cluster_id=0, track_ids=set(pieces), sightings=1, seen_s=seen_s)
            return track_stats([c], EventLog(), pieces, calibrated=True)[0]

        short = row(60.0, {1: mv(39.9, 0.23)})
        assert short.top_speed_kmh is None and short.distance_m == 10.0 and not short.top_speed_flag
        mixed = row(60.0, {1: mv(39.9, 0.23), 2: mv(24.0, 4.0)})
        assert mixed.top_speed_kmh == 24.0 and mixed.distance_m == 20.0
        flagged = row(60.0, {1: mv(40.0, 3.0)})
        assert flagged.top_speed_kmh is None and flagged.top_speed_flag
        assert (
            flagged.to_json()['top_speed_flag'] is True
            and flagged.to_json()['top_speed_kmh'] is None
        )
        today = PlayerCluster(cluster_id=0, track_ids={1}, sightings=1)
        old = track_stats([today], EventLog(), {1: mv(39.9, 0.23)}, calibrated=True)[0]
        assert old.top_speed_kmh == 39.9 and not old.top_speed_flag  # today's rows are unchanged

    def test_the_cut_pieces_keep_each_trackss_team_in_the_table(
        self,
    ):  # rule 6, through HalfTable.teams
        tab = frames_table({3 * 3 + 0: ((0, 100), 5.0, 5.0), 3 * 3 + 2: ((100, 50), 5.0, 5.0)})
        cut = frames_table(
            {
                (3 + 1000) * 3 + 0: ((0, 100), 5.0, 5.0),
                (3 + 2000) * 3 + 2: ((100, 50), 5.0, 5.0),
            }
        )
        half = types.SimpleNamespace(kit_lab=np.array([[50.0, 5, 5], [60.0, 20, 20]]))
        a = HalfTable.teams(half, tab)[0]
        b = HalfTable.teams(half, cut)[0]
        assert [a[t] for t in sorted(a)] == [b[t] for t in sorted(b)]


# ------------------------------------------------------------------ the cut map


def load_half(tmp, cut=True):
    """A tiny map + ball on disk, read by `HalfTable.load`."""
    n = 6
    arrays = dict(
        f=np.arange(n, dtype=np.int32),
        trk=np.array([1, 1, 1, 1 + 1_000_000, 1 + 1_000_000, 1 + 1_000_000], np.int32),
        x=np.arange(n, dtype=np.float32),
        y=np.zeros(n, np.float32),
        seen=np.ones(n, bool),
        alpha=np.ones(n, np.float32),
        team=np.zeros(n, np.int8),
        role=np.zeros(n, np.int8),
        slot=np.zeros(n, np.int8),
        fps=np.float64(30.0),
        length_m=np.float64(105.0),
        width_m=np.float64(68.0),
    )
    if cut:
        arrays.update(
            entry_tid=np.array([3, 3 + 3_000_000], np.int64),
            entry_id=np.array([5, 20_000_001], np.int64),
            entry_weak_ids=np.array([20_000_001], np.int64),
            entry_base_tid=np.array([3, 3], np.int64),
        )
    mp = tmp / 'tt1.npz'
    np.savez(mp, **arrays)
    d = tmp / 'h3d_v17'
    d.mkdir(exist_ok=True)
    e = tmp / 'evaluation' / 'p2d' / 'v17'
    e.mkdir(parents=True, exist_ok=True)
    np.savez(
        d / 'tt1_ball3dd.npz',
        abs=np.arange(6),
        x=np.zeros(6),
        y=np.zeros(6),
        state=np.array(['x'] * 6),
    )
    np.savez(e / 'tt1.npz', abs=np.arange(6), src=np.zeros(6, np.int8))
    return HalfTable.load('tt1', mp, track=tmp)


class TestCutMap:
    def test_the_entries_come_back_with_the_map(self, tmp_path):
        h = load_half(tmp_path)
        assert h.entries == dict(
            entry_of_tid={3: 5, 3_000_003: 20_000_001},
            weak={20_000_001},
            base_of_tid={3: 3, 3_000_003: 3},
        )
        assert h.first(0.1).entries == h.entries  # a window of the table keeps them

    def test_make_entries_on_a_map_and_back(self):
        tid, f, x, y = cat(stretch(7 * 3, 0, 120, 0, 0), stretch(7 * 3, 120, 120, 0.1, 0))
        label = np.r_[np.full(120, 1), np.full(120, 2)]
        out = people.make_entries(tid, f, x, y, tid // 3, tid % 3, np.full(240, -1), label, FPS)
        tids = out['new_tid']
        assert len(set(tids[:120])) == 1 and len(set(tids[120:])) == 1
        assert [out['entry_of_tid'][int(t)] for t in (tids[0], tids[-1])] == [1, 2]
        assert (out['new_trk'][:120] == 7).all() and (out['new_trk'][120:] == 8).all()


# ------------------------------------------------------------------ stamps and resume


class TestStamps:
    def test_any_setting_changes_the_stamp(self, monkeypatch):
        base = people.entries_stamp('m', 'l', 's')
        assert people.entries_stamp('m', 'l', 's') == base
        monkeypatch.setenv('PIQ_TEAM_VETO', '1')
        assert people.entries_stamp('m', 'l', 's') != base
        monkeypatch.delenv('PIQ_TEAM_VETO')
        monkeypatch.setattr(people, 'MAX_JOIN_SPEED_MS', 11.0)
        assert people.entries_stamp('m', 'l', 's') != base
        monkeypatch.undo()
        monkeypatch.setattr(people, 'ENTRIES_VERSION', 3)
        assert people.entries_stamp('m', 'l', 's') != base
        assert (
            people.entries_stamp('m2', 'l', 's') != base
            and people.entries_stamp('m', 'l', 's2') != base
        )

    def test_the_step_key_follows_the_files_and_the_model(self, tmp_path):
        (tmp_path / 'tt1.npz').write_bytes(b'a')
        model = tmp_path / 'm.pt'
        model.write_bytes(b'w1')
        k1 = people.step_key('tt1', model, tmp_path)
        assert people.step_key('tt1', model, tmp_path) == k1
        model.write_bytes(b'w2')
        assert people.step_key('tt1', model, tmp_path) != k1
        assert people.run_key({'tt1': k1}) == people.run_key({'tt1': k1})
        assert people.run_key({'tt1': k1}) != people.run_key(
            {'tt1': people.step_key('tt1', model, tmp_path)}
        )

    def test_the_step_is_skipped_only_while_its_key_holds(self, tmp_path, monkeypatch):
        monkeypatch.setattr(people, 'derived_map', lambda t: tmp_path / f'{t}.npz')
        r = types.SimpleNamespace(out=tmp_path)
        (tmp_path / 'tt1.npz').write_bytes(b'x')
        (tmp_path / 'people_tt1.key.json').write_text('{"a": 1}')
        assert pm.people_done(r, 'tt1', {'a': 1}) and not pm.people_done(r, 'tt1', {'a': 2})
        (tmp_path / 'tt1.npz').unlink()
        assert not pm.people_done(r, 'tt1', {'a': 1})


# ------------------------------------------------------------------ failure stops, never falls back


class TestFailuresStop:
    @pytest.fixture(autouse=True)
    def _on(self, monkeypatch):
        monkeypatch.setenv('PIQ_LOOK_JOIN', '1')

    def test_a_map_without_the_exact_link_stops_the_step_with_the_command(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setattr(pm, 'MAPS', tmp_path)
        (tmp_path / 'tt1.npz').write_bytes(b'x')
        (tmp_path / 'm.pt').write_bytes(b'w')
        monkeypatch.setenv('PIQ_LOOK_MODEL', str(tmp_path / 'm.pt'))
        r = types.SimpleNamespace(
            a=run_args(), tags=('tt1', 'tt2'), out=tmp_path, db=None, say=lambda *a: None, g='tt'
        )
        with pytest.raises(
            pm.Stop, match='PIQ_MAP_PIECES=1 python -m pitchiq.experiments.wholemap tt1'
        ):
            pm.step_people(r)

    def test_a_look_step_that_fails_stops_the_run(self, tmp_path, monkeypatch):
        monkeypatch.setattr(pm, 'MAPS', tmp_path)
        (tmp_path / 'm.pt').write_bytes(b'w')
        monkeypatch.setenv('PIQ_LOOK_MODEL', str(tmp_path / 'm.pt'))
        from pitchiq.experiments import fragpieces

        monkeypatch.setattr(
            fragpieces, 'dot_pieces', lambda p, inputs=(): ('ok', np.zeros(0, np.int32))
        )
        monkeypatch.setattr(people, 'step_key', lambda t, m: {'k': 1})
        r = types.SimpleNamespace(
            a=run_args(), tags=('tt1', 'tt2'), out=tmp_path, db=None, say=lambda *a: None, g='tt'
        )

        def fail(name, *a, **k):
            raise pm.Stop(f'{name} failed twice (rc 1)')

        r.py = fail
        with pytest.raises(pm.Stop, match='people_tt1 failed twice'):
            pm.step_people(r)
        assert not (tmp_path / 'people_tt1.key.json').exists()  # nothing says it finished

    def test_the_stats_without_a_cut_map_stop(self, tmp_path, monkeypatch):
        monkeypatch.setattr(map_table, 'PEOPLE_MAPS', tmp_path)
        with pytest.raises(SystemExit, match='is missing'):
            map_table.stats_map_path('tt1')

    def test_a_held_out_half_needs_final(self, tmp_path, monkeypatch):
        monkeypatch.setattr(pm, 'MAPS', tmp_path)
        (tmp_path / 'm.pt').write_bytes(b'w')
        monkeypatch.setenv('PIQ_LOOK_MODEL', str(tmp_path / 'm.pt'))
        r = types.SimpleNamespace(
            a=run_args(), tags=('nb2', 'pi1'), out=tmp_path, db=None, say=lambda *a: None, g='nb'
        )
        with pytest.raises(pm.Stop, match='held out'):
            pm.step_people(r)

    def test_the_plan_says_what_would_run_and_runs_nothing(self, tmp_path):
        said = []
        r = types.SimpleNamespace(a=run_args(plan=True), tags=('tt1', 'tt2'), say=said.append)
        pm.step_people(r)
        assert len(said) == 2 and all(s.startswith('people tt') for s in said)


# ------------------------------------------------------------------ the whole step on a made-up half


class TestBuildEntries:
    def _half(self, tmp_path, monkeypatch):
        from test_people import made_up_half

        monkeypatch.setattr(people, 'PEOPLE_MAPS', tmp_path / 'cut')
        map_dir, frags, look, rows = made_up_half(tmp_path)
        return map_dir, look, rows

    def test_a_half_end_to_end(self, tmp_path, monkeypatch):
        import hashlib

        map_dir, look, rows = self._half(tmp_path, monkeypatch)
        src = (map_dir / 'zz9.npz').read_bytes()
        state, out = people.build_entries('zz9', map_dir, tmp_path / 'w', look=look)
        assert state == 'done' and out == tmp_path / 'cut' / 'zz9.npz'
        assert (
            hashlib.sha256((map_dir / 'zz9.npz').read_bytes()).digest()
            == hashlib.sha256(src).digest()
        )
        with np.load(out) as z:
            a, b = rows['split']
            et = dict(zip(z['entry_tid'].tolist(), z['entry_id'].tolist()))
            assert 'piece_stride' not in z.files and len(z['entry_base_tid']) == len(et)
            tid = z['trk'].astype(np.int64) * 3 + z['team']
            assert (
                et[int(tid[z['trk'] == a][0])] == et[int(tid[z['trk'] == b][0])]
            )  # the split player: one entry
            assert set(np.unique(tid).tolist()) == set(et)  # every dot's track has an entry
            assert str(z['stamp']) and 'entries_info' in z.files
            assert (z['f'] == np.load(map_dir / 'zz9.npz')['f']).all()
        assert (tmp_path / 'w' / 'entries_zz9.json').exists()
        assert not list((tmp_path / 'cut').glob('*.part.npz'))

    def test_the_same_inputs_are_kept_and_a_new_setting_redoes_it(self, tmp_path, monkeypatch):
        map_dir, look, _ = self._half(tmp_path, monkeypatch)
        assert people.build_entries('zz9', map_dir, tmp_path / 'w', look=look)[0] == 'done'
        assert people.build_entries('zz9', map_dir, tmp_path / 'w', look=look)[0] == 'ok'
        monkeypatch.setattr(people, 'MAX_JOIN_SPEED_MS', 11.0)
        assert people.build_entries('zz9', map_dir, tmp_path / 'w', look=look)[0] == 'done'
        monkeypatch.setenv('PIQ_TEAM_VETO', '1')
        assert people.build_entries('zz9', map_dir, tmp_path / 'w', look=look)[0] == 'done'

    def test_a_map_without_the_exact_link_stops_and_makes_no_cut_map(self, tmp_path, monkeypatch):
        from pitchiq.experiments import fragpieces

        map_dir, look, _ = self._half(tmp_path, monkeypatch)
        pp = fragpieces.pieces_path(map_dir / 'zz9.npz')
        with np.load(pp) as z:
            keep = {k: z[k] for k in z.files if k != fragpieces.DOT_KEY}
        np.savez(pp, **keep)
        with pytest.raises(SystemExit, match='exact dot'):
            people.build_entries('zz9', map_dir, tmp_path / 'w', look=look)
        assert not (tmp_path / 'cut').exists()

    def test_the_cli_step_runs(self, tmp_path, monkeypatch, capsys):
        map_dir, look, _ = self._half(tmp_path, monkeypatch)
        rc = people.main(
            [
                'step',
                'zz9',
                '--map-dir',
                str(map_dir),
                '--work',
                str(tmp_path / 'w'),
                '--look',
                str(look),
            ]
        )
        assert rc == 0 and 'people step done' in capsys.readouterr().out


# ------------------------------------------------------------------ the review's five fixes (PEOPLE.md)


class TestReviewFixes:
    def _half(self, tmp_path, monkeypatch):
        from test_people import made_up_half

        monkeypatch.setattr(people, 'PEOPLE_MAPS', tmp_path / 'cut')
        return made_up_half(tmp_path)

    # 1. a look file is checked against the pieces
    def test_a_look_file_of_another_build_is_refused(self, tmp_path, monkeypatch):
        map_dir, frags, look, _ = self._half(tmp_path, monkeypatch)
        with np.load(look) as z:
            k = {a: z[a] for a in z.files}
        k['frag'] = k['frag'][:-4]  # no row for pieces the joiner needs
        bad = people.atomic_savez(tmp_path / 'bad.npz', **k)
        with pytest.raises(SystemExit, match='does not fit'):
            people.build_half('zz9', map_dir, tmp_path / 'w', look=bad)
        k['frag'] = k['frag'] + 1000  # rows outside the pieces
        bad2 = people.atomic_savez(tmp_path / 'bad2.npz', **k)
        with pytest.raises(SystemExit, match='outside'):
            people.build_half('zz9', map_dir, tmp_path / 'w', look=bad2)

    def test_a_stamped_look_file_must_carry_these_pieces_stamp(self, tmp_path, monkeypatch):
        map_dir, frags, look, _ = self._half(tmp_path, monkeypatch)
        with np.load(look) as z:
            k = {a: z[a] for a in z.files}
        k['frags_stamp'] = np.array('someone elses')
        bad = people.atomic_savez(tmp_path / 'bad.npz', **k)
        with pytest.raises(SystemExit, match='another build'):
            people.build_half('zz9', map_dir, tmp_path / 'w', look=bad)
        k['frags_stamp'] = np.array(people.frags_stamp(frags))
        good = people.atomic_savez(tmp_path / 'good.npz', **k)
        assert people.build_half('zz9', map_dir, tmp_path / 'w', look=good)[0] == 'done'

    # 2. the pieces' bytes and the joiner's seed are in the stamp
    def test_the_stamp_follows_the_pieces_and_the_joiner(self, monkeypatch):
        base = people.result_stamp('m', 'l', 's', people.settings_of(), 'p1')
        assert people.result_stamp('m', 'l', 's', people.settings_of(), 'p2') != base
        monkeypatch.setattr(people, 'JOINER_SEED', 1)
        assert people.result_stamp('m', 'l', 's', people.settings_of(), 'p1') != base
        monkeypatch.undo()
        monkeypatch.setattr(people, 'JOINER_VERSION', 2)
        assert people.result_stamp('m', 'l', 's', people.settings_of(), 'p1') != base

    def test_other_pieces_or_dot_ids_make_the_result_stale(self, tmp_path, monkeypatch):
        map_dir, frags, look, _ = self._half(tmp_path, monkeypatch)
        a = people.pieces_stamp(frags, np.arange(5))
        assert people.pieces_stamp(frags, np.arange(5)) == a
        assert people.pieces_stamp(frags, np.arange(5)[::-1]) != a
        f2 = dict(frags, s_f=frags['s_f'] + 1)
        assert people.pieces_stamp(f2, np.arange(5)) != a
        w = tmp_path / 'w'
        assert people.build_half('zz9', map_dir, w, look=look)[0] == 'done'
        with np.load(w / 'people_zz9.npz') as z:
            assert str(z['pieces_stamp']) == people.pieces_stamp(
                people.load_pieces(map_dir / 'zz9.npz'), z['dot_piece']
            )

    # 3. R-g's fill-in shares no frame with its entry, and fill-ins do not overlap each other
    def test_a_fill_in_sharing_one_frame_with_its_person_is_refused(self):
        tid = np.r_[np.full(120, 3), np.full(60, 6)]
        f = np.r_[
            np.arange(0, 120), np.arange(119, 179)
        ]  # the fill-in starts on the person's last frame
        label = np.r_[np.full(120, 1), np.full(60, -1)]
        cl = np.full(180, 5)
        ent, info = people.entries_rg(tid, f, cl, label, FPS)
        assert (ent[tid == 6] >= people.ENTRY_RESIDUAL).all() and info['fill_kept'] == 1
        f2 = np.r_[np.arange(0, 120), np.arange(120, 180)]  # touching, not sharing: joins
        ent, info = people.entries_rg(tid, f2, cl, label, FPS)
        assert (ent == 1).all() and info['fill_joined'] == 1

    def test_two_fill_ins_do_not_overlap_each_other(self):
        tid = np.r_[np.full(120, 3), np.full(60, 6), np.full(60, 9)]
        f = np.r_[
            np.arange(0, 120), np.arange(200, 260), np.arange(230, 290)
        ]  # 30 frames shared by the two
        label = np.r_[np.full(120, 1), np.full(120, -1)]
        ent, info = people.entries_rg(tid, f, np.full(240, 5), label, FPS)
        assert info['fill_joined'] == 1 and info['fill_kept'] == 1
        kept = f[ent == 1]
        assert len(kept) == len(np.unique(kept))

    # 4. an empty half, and two dots on one track and frame
    def test_an_empty_half_makes_an_empty_look_file_without_video_or_gpu(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setattr(
            people.ownreid, 'crops', lambda *a, **k: pytest.fail('no video for an empty half')
        )
        model = tmp_path / 'm.pt'
        model.write_bytes(b'w')
        frags = dict(
            n_seen=np.zeros(0, np.int64),
            fps=30.0,
            pid=np.zeros(0, np.int64),
            win=np.zeros(0, np.int64),
        )
        out = people.make_look('zz9', frags, tmp_path / 'w', model)
        with np.load(out) as z:
            assert z['emb'].shape == (0, people.idlink.REID_DIM) and len(z['frag']) == 0

    def test_two_dots_on_one_track_and_frame_give_the_same_labels_either_way_round(self):
        tid = np.r_[np.full(100, 3), np.full(100, 3)]
        f = np.r_[np.arange(100), np.arange(100)]
        person = np.r_[np.full(100, 1), np.full(100, 2)]
        a = people.cut_labels(tid, f, person, FPS)
        p = np.arange(200)[::-1]
        b = people.cut_labels(tid[p], f[p], person[p], FPS)
        assert np.array_equal(a[p], b)

    # 5. wbt2 is held out for the by-hand command only
    def test_wbt2_needs_final_on_the_command_line(self, tmp_path):
        with pytest.raises(SystemExit, match='held out'):
            people.main(['half', 'wbt2', '--map-dir', str(tmp_path), '--work', str(tmp_path)])

    def test_the_step_a_normal_run_of_that_game_calls_is_not_blocked(self, tmp_path):
        with pytest.raises(SystemExit) as e:  # stopped later, by the missing map, not by the guard
            people.main(
                ['step', 'wbt2', '--map-dir', str(tmp_path), '--work', str(tmp_path), '--look', 'x']
            )
        assert 'held out' not in str(e.value)
