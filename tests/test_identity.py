"""Merging track fragments back into players.

The one hard rule is that two tracks seen in the same frame are two people, and
most of this file exists to make sure no amount of matching colour or
convenient timing can override it. A wrong merge attributes one player's work
to another and there is no way to undo it downstream; a missed merge leaves two
clusters that the coach maps to the same player, which still sums correctly.
So the tests lean hard on the refusals.

Run:  .venv/Scripts/python.exe -m pytest tests/test_identity.py -q
"""

from __future__ import annotations

import numpy as np
import pytest

from pitchiq.frame_table import FrameRecord, FrameTable
from pitchiq.identity import (
    CONFIDENT_SIGHTINGS,
    MAX_BRIDGE_S,
    cluster_of_track,
    fragmentation,
    merge_tracks,
    team_veto_sightings,
    track_spans,
)
from pitchiq.teams import TEAM_A, TEAM_B, UNKNOWN

FPS = 30.0
SCALE = 60.0  # player height in pixels


def box(track_id, x, y):
    return [track_id, x - 10, y - SCALE, x + 10, y, 0.9]


def table(frames, teams=None):
    """frames: {frame_index: [(track_id, x, y), ...]}."""
    records = []
    for index in sorted(frames):
        rows = [box(t, x, y) for t, x, y in frames[index]]
        records.append(
            FrameRecord(
                frame_index=index,
                timestamp_s=index / FPS,
                players=np.array(rows, dtype=np.float32).reshape(-1, 6),
            )
        )
    return FrameTable(
        fps=FPS,
        frame_width=1280,
        frame_height=720,
        records=records,
        team_by_track=teams or {},
    )


def run_of(track_id, start, count, x0=500.0, y=400.0, step=1.0):
    """One track visible for `count` consecutive frames."""
    return {start + i: [(track_id, x0 + i * step, y)] for i in range(count)}


def combine(*parts):
    merged: dict[int, list] = {}
    for part in parts:
        for index, entries in part.items():
            merged.setdefault(index, []).extend(entries)
    return merged


class TestSpans:
    def test_a_span_records_where_a_track_started_and_ended(self):
        spans = track_spans(table(run_of(1, 0, 10, x0=100.0, step=10.0)))
        span = spans[1]
        assert span.first_xy[0] == pytest.approx(100.0)
        assert span.last_xy[0] == pytest.approx(190.0)
        assert span.sightings == 10

    def test_overlap_is_frame_exact(self):
        """Not interval-based.

        Two tracks whose time ranges overlap but which never share a frame can
        still be one player seen either side of an occlusion. Only actually
        appearing together proves two people.
        """
        spans = track_spans(
            table(
                combine(
                    run_of(1, 0, 10),
                    run_of(2, 5, 10, y=200.0),
                )
            )
        )
        assert spans[1].overlaps(spans[2])

        apart = track_spans(
            table(
                combine(
                    run_of(1, 0, 10),
                    run_of(2, 20, 10),
                )
            )
        )
        assert not apart[1].overlaps(apart[2])


class TestRefusals:
    def test_tracks_seen_together_never_merge(self):
        """The one certainty available, and it must beat every other signal.

        These two are the same colour, the same size, and adjacent — everything
        short of the frame evidence says one player.
        """
        frames = {i: [(1, 500.0, 400.0), (2, 520.0, 400.0)] for i in range(40)}
        clusters = merge_tracks(table(frames))
        assert len(clusters) == 2

    def test_a_long_absence_is_not_bridged(self):
        """Twenty seconds later at the same spot might be the same person.

        Might is not enough: a wrong merge cannot be undone downstream, whereas
        two clusters mapped to one player still sum correctly.
        """
        gap_frames = int((MAX_BRIDGE_S + 3) * FPS)
        clusters = merge_tracks(
            table(
                combine(
                    run_of(1, 0, 30),
                    run_of(2, 30 + gap_frames, 30),
                )
            )
        )
        assert len(clusters) == 2

    def test_a_reappearance_far_away_is_not_bridged(self):
        """Nobody crosses forty metres in a tenth of a second."""
        clusters = merge_tracks(
            table(
                combine(
                    run_of(1, 0, 30, x0=100.0),
                    run_of(2, 33, 30, x0=1200.0),
                )
            )
        )
        assert len(clusters) == 2

    def test_a_different_shirt_is_not_bridged(self):
        colours = {
            1: [np.array([50.0, 60.0, 10.0])],
            2: [np.array([50.0, -60.0, 10.0])],
        }
        clusters = merge_tracks(table(combine(run_of(1, 0, 30), run_of(2, 33, 30))), colours)
        assert len(clusters) == 2

    def test_a_cluster_never_absorbs_a_track_that_overlaps_any_member(self):
        """Chained merges have to check the whole cluster, not just the pair.

        Track 3 does not overlap track 2, but it does overlap track 1, and 1 and
        2 have already been merged. Comparing only the adjacent pair would let 3
        join anyway and put one player in two places at once.
        """
        frames = combine(
            run_of(1, 0, 20),  # frames 0-19
            run_of(2, 22, 20, x0=520.0),  # frames 22-41, bridges from 1
            {i: [(3, 540.0, 400.0)] for i in range(10, 20)},  # overlaps 1
        )
        clusters = merge_tracks(table(frames), min_sightings=5)
        index = cluster_of_track(clusters)
        assert index[1] == index[2]
        assert index[3] != index[1]


class TestMerging:
    def test_a_brief_occlusion_is_bridged(self):
        """The case the whole module exists for.

        A player walks behind an opponent for a few frames and comes back with
        a new id, a couple of metres from where they vanished.
        """
        clusters = merge_tracks(
            table(
                combine(
                    run_of(1, 0, 30, x0=500.0),
                    run_of(2, 36, 30, x0=560.0),
                )
            )
        )
        assert len(clusters) == 1
        assert clusters[0].track_ids == {1, 2}

    def test_three_fragments_chain_into_one_cluster(self):
        """Union-find, not pairwise: a chain must collapse, not leave pairs."""
        clusters = merge_tracks(
            table(
                combine(
                    run_of(1, 0, 20, x0=500.0),
                    run_of(2, 24, 20, x0=540.0),
                    run_of(3, 48, 20, x0=580.0),
                )
            ),
            min_sightings=5,
        )
        assert len(clusters) == 1
        assert clusters[0].track_ids == {1, 2, 3}

    def test_matching_colour_permits_a_bridge(self):
        colours = {
            1: [np.array([50.0, 20.0, 10.0])],
            2: [np.array([52.0, 22.0, 12.0])],
        }
        clusters = merge_tracks(
            table(combine(run_of(1, 0, 30), run_of(2, 36, 30, x0=560.0))), colours
        )
        assert len(clusters) == 1

    def test_team_is_decided_by_majority_across_fragments(self):
        """One fragment mislabelled by a bad colour sample must not win."""
        frames = combine(
            run_of(1, 0, 20, x0=500.0),
            run_of(2, 24, 20, x0=540.0),
            run_of(3, 48, 20, x0=580.0),
        )
        teams = {1: TEAM_A, 2: TEAM_A, 3: TEAM_B}
        clusters = merge_tracks(table(frames, teams), min_sightings=5)
        assert clusters[0].team == TEAM_A

    def test_a_tied_vote_goes_to_the_fragment_seen_longer_whatever_the_order(self):
        """Two fragments, one of each team: the cluster's team used to be whichever team name
        a set happened to hand out first, which changes from one process to the next."""
        frames = combine(run_of(1, 0, 30, x0=500.0), run_of(2, 36, 20, x0=560.0))
        for longer, shorter in ((TEAM_A, TEAM_B), (TEAM_B, TEAM_A)):
            clusters = merge_tracks(table(frames, {1: longer, 2: shorter}), min_sightings=5)
            assert len(clusters) == 1 and clusters[0].team == longer

    def test_a_vote_tied_in_fragments_and_sightings_is_unknown(self):
        frames = combine(run_of(1, 0, 30, x0=500.0), run_of(2, 36, 30, x0=560.0))
        clusters = merge_tracks(table(frames, {1: TEAM_A, 2: TEAM_B}), min_sightings=5)
        assert len(clusters) == 1 and clusters[0].team == UNKNOWN

    def chained_cluster(self, teams_and_lengths):
        """One cluster of fragments end to end on the spot, each (team, frames) long."""
        parts, teams, start = [], {}, 0
        for track_id, (team, count) in enumerate(teams_and_lengths, start=1):
            parts.append(run_of(track_id, start, count, step=0.0))
            teams[track_id] = team
            start += count + 4
        clusters = merge_tracks(table(combine(*parts), teams), min_sightings=5)
        assert len(clusters) == 1
        return clusters[0]

    def test_a_team_with_nearly_all_the_sightings_beats_more_fragments(self):
        """Two one-second scraps of team B beside 100 frames of team A: the scraps are two
        votes only because the tracker cut them up, and a minute of one kit is not outvoted
        by a second of the other. It was, before: the cluster went to the team with fewer
        sightings (nine Woodbridge clusters, wbt1 and wbt2)."""
        for long_team, scraps in ((TEAM_A, TEAM_B), (TEAM_B, TEAM_A)):
            cluster = self.chained_cluster([(long_team, 100), (scraps, 10), (scraps, 10)])
            assert cluster.team == long_team

    def test_fragments_and_sightings_that_disagree_without_a_clear_share_are_unknown(self):
        """60 frames of one kit against two fragments of the other: 30 each is 50% either way,
        25 each is 55%. The evidence is mixed, and no team is a better answer than a wrong one."""
        for long_team, scraps in ((TEAM_A, TEAM_B), (TEAM_B, TEAM_A)):
            for scrap in (30, 25):
                cluster = self.chained_cluster([(long_team, 60), (scraps, scrap), (scraps, scrap)])
                assert cluster.team == UNKNOWN

    def test_the_clear_share_is_where_the_unknown_turns_into_a_team(self):
        just_under = self.chained_cluster([(TEAM_A, 74), (TEAM_B, 13), (TEAM_B, 13)])
        at_it = self.chained_cluster([(TEAM_A, 75), (TEAM_B, 12), (TEAM_B, 13)])
        assert just_under.team == UNKNOWN  # 74 of 100
        assert at_it.team == TEAM_A  # 75 of 100

    def test_a_cluster_with_no_known_team_stays_unknown(self):
        clusters = merge_tracks(table(run_of(1, 0, 30)))
        assert clusters[0].team == UNKNOWN


def largest_hole_s(cluster, spans) -> float:
    """The longest stretch inside a cluster's own span where it was not on screen."""
    windows = sorted((spans[t].first_s, spans[t].last_s) for t in cluster.track_ids)
    hole = 0.0
    reach = windows[0][1]
    for first_s, last_s in windows[1:]:
        hole = max(hole, first_s - reach)
        reach = max(reach, last_s)
    return hole


class TestSolidInterval:
    """A cluster's interval has no hole in it longer than `MAX_BRIDGE_S`.

    This is asserted here because something in the *other* language leans on
    it. `sameFigureCandidates` in shared/report.js offers the coach the other
    figures that might be the same person, and the one thing it rules out with
    certainty is a figure that was on screen at the same time. The browser only
    has `first_seen_s` and `last_seen_s` — the frame sets never leave Python —
    so it has to make that call from intervals, which is normally far too weak
    a thing to reason from: two intervals can overlap while sharing no frame.

    They cannot here, and this is why. Every merge joins a pair with a gap
    between 0 and `MAX_BRIDGE_S`, and a cluster is connected through such
    pairs, so its interval is solid to within that bridge. An overlap wider
    than one bridge therefore really is two people.

    If a future merge rule ever bridges a longer absence, this fails — and the
    browser's exclusion has to be loosened with it, or it will start hiding the
    right answer.
    """

    def test_a_bridged_occlusion_leaves_no_hole_wider_than_the_bridge(self):
        frames = combine(
            run_of(1, 0, 30, x0=500.0),
            run_of(2, 36, 30, x0=560.0),
        )
        spans = track_spans(table(frames))
        clusters = merge_tracks(table(frames))
        assert len(clusters) == 1
        assert largest_hole_s(clusters[0], spans) <= MAX_BRIDGE_S

    def test_a_chain_of_fragments_stays_solid_end_to_end(self):
        """Three hops could in principle accumulate; they must not."""
        frames = combine(
            run_of(1, 0, 20, x0=500.0),
            run_of(2, 24, 20, x0=540.0),
            run_of(3, 48, 20, x0=580.0),
        )
        spans = track_spans(table(frames))
        clusters = merge_tracks(table(frames), min_sightings=5)
        assert clusters[0].track_ids == {1, 2, 3}
        assert largest_hole_s(clusters[0], spans) <= MAX_BRIDGE_S

    def test_it_holds_across_a_crowd_of_overlapping_fragments(self):
        """Twelve fragments of four players, interleaved, some sharing frames.

        The shapes above are the ones the merger was designed for. This one is
        deliberately messier, because the invariant has to survive the case
        where union-find is choosing between several plausible continuations.
        """
        rng = np.random.default_rng(7)
        parts = []
        track_id = 0
        for lane in range(4):
            start = 0
            for _ in range(3):
                track_id += 1
                length = int(rng.integers(20, 40))
                parts.append(
                    run_of(
                        track_id,
                        start,
                        length,
                        x0=200.0 + lane * 150.0,
                        y=400.0,
                    )
                )
                start += length + int(rng.integers(0, 90))
        frames = combine(*parts)
        spans = track_spans(table(frames))
        clusters = merge_tracks(table(frames), min_sightings=5)

        assert clusters, 'the fixture should produce clusters to check'
        for cluster in clusters:
            assert largest_hole_s(cluster, spans) <= MAX_BRIDGE_S


class TestOutput:
    def test_tiny_clusters_are_dropped_as_noise(self):
        clusters = merge_tracks(table(run_of(1, 0, 3)), min_sightings=20)
        assert clusters == []

    def test_clusters_are_ordered_by_how_much_was_seen(self):
        """The coach confirms these by hand, so the biggest go first."""
        clusters = merge_tracks(
            table(
                combine(
                    run_of(1, 0, 60, y=100.0),
                    run_of(2, 0, 25, y=500.0),
                )
            ),
            min_sightings=5,
        )
        assert clusters[0].sightings > clusters[1].sightings
        assert [c.cluster_id for c in clusters] == [0, 1]

    def test_minutes_come_from_the_span_not_the_frame_count(self):
        clusters = merge_tracks(table(run_of(1, 0, 60)))
        assert clusters[0].minutes_tracked == pytest.approx(59 / FPS / 60)

    def test_fragmentation_reports_tracks_per_player(self):
        """The number that says how far to trust anything per-player."""
        clusters = merge_tracks(
            table(
                combine(
                    run_of(1, 0, 20, x0=500.0),
                    run_of(2, 24, 20, x0=540.0),
                )
            ),
            min_sightings=5,
        )
        assert fragmentation(clusters) == pytest.approx(2.0)

    def test_no_clusters_gives_zero_fragmentation_not_a_crash(self):
        assert fragmentation([]) == 0.0

    def test_json_is_all_primitives(self):
        import json

        clusters = merge_tracks(table(run_of(1, 0, 30)))
        data = json.loads(json.dumps(clusters[0].to_json()))
        assert data['track_ids'] == [1]

    def test_an_empty_table_is_not_an_error(self):
        assert merge_tracks(FrameTable(fps=FPS, frame_width=1, frame_height=1)) == []


class TestTeamVeto:
    """`merge_tracks(confident_sightings=30)`: no join of two clusters that each have a confident
    team when the teams differ, judged on whole clusters (PIQ_TEAM_VETO=1 turns it on)."""

    C = CONFIDENT_SIGHTINGS

    def bridge_frames(self):
        """Track 1 (40 frames), a 10-frame track 2 after it, track 3 (40 frames) after that.
        1 and 3 are more than two seconds apart, so only track 2 can link them."""
        return combine(
            run_of(1, 0, 40, step=0.0),
            run_of(2, 45, 10, step=0.0),
            run_of(3, 100, 40, step=0.0),
        )

    def ids(self, clusters):
        return sorted(sorted(c.track_ids) for c in clusters)

    def test_without_the_veto_a_short_unknown_track_bridges_two_teams(self):
        teams = {1: TEAM_A, 3: TEAM_B}
        clusters = merge_tracks(table(self.bridge_frames(), teams), min_sightings=5)
        assert self.ids(clusters) == [[1, 2, 3]]

    def test_the_bridge_through_an_unknown_track_is_refused(self):
        """The link 2 -> 3 is an unknown track against a team B one, so only the whole cluster
        {1, 2} (team A through track 1) can refuse it."""
        teams = {1: TEAM_A, 3: TEAM_B}
        clusters = merge_tracks(
            table(self.bridge_frames(), teams), min_sightings=5, confident_sightings=self.C
        )
        assert self.ids(clusters) == [[1, 2], [3]]
        assert {c.team for c in clusters} == {TEAM_A, TEAM_B}

    def test_a_direct_join_of_confident_opposite_teams_is_refused(self):
        frames = combine(run_of(1, 0, 40, step=0.0), run_of(2, 45, 40, step=0.0))
        teams = {1: TEAM_A, 2: TEAM_B}
        merged = merge_tracks(table(frames, teams), min_sightings=5)
        refused = merge_tracks(table(frames, teams), min_sightings=5, confident_sightings=self.C)
        assert len(merged) == 1 and len(refused) == 2

    def test_two_confident_tracks_of_the_same_team_still_join(self):
        frames = combine(run_of(1, 0, 40, step=0.0), run_of(2, 45, 40, step=0.0))
        clusters = merge_tracks(
            table(frames, {1: TEAM_A, 2: TEAM_A}), min_sightings=5, confident_sightings=self.C
        )
        assert self.ids(clusters) == [[1, 2]] and clusters[0].team == TEAM_A

    def test_a_brief_wrong_label_does_not_split_a_player(self):
        """Ten frames of the other team in the middle of one player: under a second, so not
        confident, so neither a veto nor a vote."""
        frames = combine(
            run_of(1, 0, 60, step=0.0),
            run_of(2, 65, self.C - 1, step=0.0),
            run_of(3, 110, 60, step=0.0),
        )
        teams = {1: TEAM_A, 2: TEAM_B, 3: TEAM_A}
        clusters = merge_tracks(table(frames, teams), min_sightings=5, confident_sightings=self.C)
        assert self.ids(clusters) == [[1, 2, 3]] and clusters[0].team == TEAM_A

    def test_the_brief_wrong_label_is_not_the_cluster_team_either(self):
        """A cluster of one short wrong-team track and one confident track takes the confident
        track's team even when the short ones outnumber it, as fragments."""
        parts = [run_of(1, 0, 40, step=0.0)]
        teams = {1: TEAM_A}
        for track_id in (2, 3, 4):
            parts.append(run_of(track_id, 45 * (track_id - 1), 5, step=0.0))
            teams[track_id] = TEAM_B
        clusters = merge_tracks(
            table(combine(*parts), teams), min_sightings=5, confident_sightings=self.C
        )
        assert len(clusters) == 1 and clusters[0].team == TEAM_A

    def test_unknown_tracks_join_each_other_and_stay_unknown(self):
        frames = combine(run_of(1, 0, 40, step=0.0), run_of(2, 45, 40, step=0.0))
        for veto in (None, self.C):
            clusters = merge_tracks(table(frames), min_sightings=5, confident_sightings=veto)
            assert self.ids(clusters) == [[1, 2]] and clusters[0].team == UNKNOWN

    def test_a_clusters_confident_counts_are_added_when_clusters_join(self):
        """Track 1 has no team and starts first, so it is the root when track 2 (one team's)
        joins it. Track 3 (the other team's) then meets the cluster {1, 2}, whose confident
        team is track 2's only if track 2's sightings were carried over to it. Both teams, as
        the two teams have a count each."""
        frames = combine(
            run_of(1, 0, 10, step=0.0),
            run_of(2, 15, 40, step=0.0),
            run_of(3, 100, 40, step=0.0),
        )
        for first, second in ((TEAM_A, TEAM_B), (TEAM_B, TEAM_A)):
            clusters = merge_tracks(
                table(frames, {2: first, 3: second}),
                min_sightings=5,
                confident_sightings=self.C,
            )
            assert self.ids(clusters) == [[1, 2], [3]]
            assert {c.team for c in clusters} == {TEAM_A, TEAM_B}

    def test_a_long_track_of_no_known_team_is_not_counted_as_either_team(self):
        """It joins a confident track of either team, whichever comes first."""
        for team in (TEAM_A, TEAM_B):
            for unknown_first in (True, False):
                a, b = (1, 2) if unknown_first else (2, 1)
                frames = combine(run_of(a, 0, 40, step=0.0), run_of(b, 45, 40, step=0.0))
                teams = {2 if unknown_first else 1: team}
                clusters = merge_tracks(
                    table(frames, teams), min_sightings=5, confident_sightings=self.C
                )
                assert self.ids(clusters) == [[1, 2]] and clusters[0].team == team

    def test_a_track_of_exactly_the_confident_sightings_is_confident(self):
        """30 sightings is confident (the veto refuses), 29 is not (they join). Both sides,
        so the line is the same for the earlier and the later track."""
        teams = {1: TEAM_A, 2: TEAM_B}
        for count, joined in ((self.C, False), (self.C - 1, True)):
            frames = combine(run_of(1, 0, count, step=0.0), run_of(2, 45, count, step=0.0))
            clusters = merge_tracks(
                table(frames, teams), min_sightings=5, confident_sightings=self.C
            )
            assert (len(clusters) == 1) is joined, count

    def test_a_goalkeeper_joins_its_own_team_as_before(self):
        """A keeper is a team-labelled track like any other: the same clusters either way."""
        frames = combine(
            run_of(1, 0, 40, step=0.0),
            run_of(2, 45, 40, step=0.0),
            run_of(3, 0, 80, x0=900.0, step=0.0),
        )
        teams = {1: TEAM_B, 2: TEAM_B, 3: TEAM_A}
        off = merge_tracks(table(frames, teams), min_sightings=5)
        on = merge_tracks(table(frames, teams), min_sightings=5, confident_sightings=self.C)
        assert [(c.track_ids, c.team) for c in off] == [(c.track_ids, c.team) for c in on]

    def test_a_referee_dropped_by_is_player_is_still_dropped(self):
        frames = combine(run_of(1, 0, 40, step=0.0), run_of(2, 45, 40, step=0.0))
        teams = {1: TEAM_A, 2: UNKNOWN}
        for veto in (None, self.C):
            clusters = merge_tracks(
                table(frames, teams),
                min_sightings=5,
                is_player=lambda track_id: track_id != 2,
                confident_sightings=veto,
            )
            assert self.ids(clusters) == [[1]]

    def test_off_is_the_behaviour_before_it_existed(self, monkeypatch):
        monkeypatch.delenv('PIQ_TEAM_VETO', raising=False)
        assert team_veto_sightings() is None
        teams = {1: TEAM_A, 3: TEAM_B}
        plain = merge_tracks(table(self.bridge_frames(), teams), min_sightings=5)
        explicit = merge_tracks(
            table(self.bridge_frames(), teams), min_sightings=5, confident_sightings=None
        )
        assert [(c.track_ids, c.team, c.sightings) for c in plain] == [
            (c.track_ids, c.team, c.sightings) for c in explicit
        ]
        monkeypatch.setenv('PIQ_TEAM_VETO', '0')
        assert team_veto_sightings() is None

    def test_the_switch_turns_it_on_only_when_it_is_one(self, monkeypatch):
        monkeypatch.setenv('PIQ_TEAM_VETO', '1')
        assert team_veto_sightings() == CONFIDENT_SIGHTINGS
        monkeypatch.setenv('PIQ_TEAM_VETO', 'yes')
        assert team_veto_sightings() is None

    def test_both_callers_reach_it_through_identify(self, monkeypatch):
        """`analyse_match` and `analyse_table` both end in `_count`, which calls `_identify`."""
        from pitchiq.pipeline import MatchReport, _identify
        from pitchiq.run_timing import Timings

        teams = {1: TEAM_A, 3: TEAM_B}
        for value, expected in (('0', 1), ('1', 2)):
            monkeypatch.setenv('PIQ_TEAM_VETO', value)
            report = MatchReport(source='t', duration_s=0.0, processing_s=0.0)
            report.timings = Timings()
            _identify(report, table(self.bridge_frames(), teams), {}, None)
            assert len(report.clusters) == expected
