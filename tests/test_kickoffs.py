"""Kick-offs, and the goals read from them, on hand-written frames.

A frame here is one second: `find_kickoffs` looks once a second. The fixture's camera is
an identity, so a pixel is a metre and every position below is on the pitch. The tests
that matter most are the refusals: a ball crossing the spot in play, a pre-match ball with
one team still off, and a kick-off nobody stands over are not kick-offs, because each
would be a goal that never happened.

Run:  .venv/Scripts/python.exe -m pytest tests/test_kickoffs.py -q
"""

from __future__ import annotations

import numpy as np

from pitchiq.calibration import Calibration
from pitchiq.events import GOAL, SAVED, SHOT, EventLog, Shot
from pitchiq.frame_table import FrameRecord, FrameTable
from pitchiq.kickoffs import (
    OWN_KICKOFF_LATEST_S,
    PERIOD_START_S,
    Goal,
    Kickoff,
    find_kickoffs,
    goals_from_kickoffs,
    link_goals,
)
from pitchiq.pitch import Pitch
from pitchiq.teams import TEAM_A, TEAM_B

PITCH = Pitch()
L, W = PITCH.length_m, PITCH.width_m
SPOT = (L / 2, W / 2)
# Team A's dots are tracks 1-5 on the left, team B's 11-15 on the right; track 15 is the
# kicker, half a metre from the spot on his own side.
LEFT = [(L / 2 - d, W / 2 + s) for d, s in ((10, -15), (12, 0), (10, 15), (30, -10), (30, 10))]
RIGHT = [(L / 2 + d, W / 2 + s) for d, s in ((10, -15), (12, 0), (10, 15), (30, -10))]
KICKER = (L / 2 + 0.5, W / 2)
TEAMS = {**{k: TEAM_A for k in range(1, 6)}, **{k: TEAM_B for k in range(11, 16)}}


def rows(points):
    """Player rows (track, x1, y1, x2, y2, conf) with the feet at each (track, x, y)."""
    return [[k, x - 0.3, y - 1.8, x + 0.3, y, 1.0] for k, (x, y) in points]


def lined_up(kicker=KICKER, left=LEFT, right=RIGHT):
    return list(zip(range(1, 6), left)) + list(zip(range(11, 15), right)) + [(15, kicker)]


def second(t, ball, players):
    return FrameRecord(
        frame_index=int(t),
        timestamp_s=float(t),
        players=np.array(rows(players), dtype=np.float32).reshape(-1, 6),
        ball_xy=ball,
        ball_observed=ball is not None,
    )


def table(seconds, calibrated=True):
    """A one-frame-a-second table from [(t, ball, players)]."""
    return FrameTable(
        fps=1.0,
        frame_width=0,
        frame_height=0,
        records=[second(*s) for s in seconds],
        team_by_track=dict(TEAMS),
        calibration=Calibration(np.eye(3), PITCH, image_size=(1920, 1080)) if calibrated else None,
    )


def parked(start, n, players=None, ball=SPOT):
    return [(start + k, ball, players if players is not None else lined_up()) for k in range(n)]


class TestFindKickoffs:
    def test_a_ball_parked_on_the_spot_with_both_teams_back_is_a_kickoff(self):
        found = find_kickoffs(table(parked(100, 5)), PITCH)
        assert len(found) == 1
        assert found[0].timestamp_s == 101  # the first second whose speed is known
        assert found[0].end_s == 104
        assert found[0].kicking_team == TEAM_B

    def test_a_ball_crossing_the_spot_in_play_is_not(self):
        seconds = [(100 + k, (L / 2 - 6 + 4 * k, W / 2), lined_up()) for k in range(4)]
        assert find_kickoffs(table(seconds), PITCH) == []

    def test_a_single_second_on_the_spot_is_not(self):
        seconds = (
            [(100, (40.0, 30.0), lined_up())] + parked(101, 1) + [(102, (60.0, 40.0), lined_up())]
        )
        assert find_kickoffs(table(seconds), PITCH) == []

    def test_a_pre_match_ball_with_one_team_still_off_is_not(self):
        """Woodbridge, 12:13: the ball on the spot, one team lined up, the other not out."""
        players = list(zip(range(1, 6), LEFT)) + [(15, KICKER)]
        assert find_kickoffs(table(parked(100, 10, players)), PITCH) == []

    def test_nobody_standing_over_the_ball_is_not(self):
        """A ball on the centre spot nobody is near is as likely a ring on the paint."""
        players = lined_up(kicker=(L / 2 + 8.0, W / 2))
        assert find_kickoffs(table(parked(100, 10, players)), PITCH) == []

    def test_teams_mixed_across_halfway_are_not(self):
        mixed = LEFT[:2] + RIGHT[:3]
        players = (
            list(zip(range(1, 6), mixed))
            + list(zip(range(11, 15), LEFT[2:] + RIGHT[3:]))
            + [(15, KICKER)]
        )
        assert find_kickoffs(table(parked(100, 10, players)), PITCH) == []

    def test_finds_close_together_are_one_kickoff(self):
        seconds = parked(100, 4) + [(104, (70.0, 30.0), lined_up())] + parked(120, 4)
        found = find_kickoffs(table(seconds), PITCH)
        assert [(k.timestamp_s, k.end_s) for k in found] == [(101, 123)]

    def test_finds_far_apart_are_two(self):
        seconds = parked(100, 4) + [(104, (70.0, 30.0), lined_up())] + parked(300, 4)
        assert len(find_kickoffs(table(seconds), PITCH)) == 2

    def test_the_team_nearest_the_ball_kicks_off(self):
        flipped = (
            list(zip(range(1, 5), LEFT[:4]))
            + [(5, (L / 2 - 0.5, W / 2))]
            + list(zip(range(11, 15), RIGHT))
            + [(15, (L / 2 + 30, W / 2))]
        )
        assert find_kickoffs(table(parked(100, 5, flipped)), PITCH)[0].kicking_team == TEAM_A

    def test_without_a_calibration_there_is_no_answer(self):
        assert find_kickoffs(table(parked(100, 5), calibrated=False), PITCH) is None


class TestGoalsFromKickoffs:
    def test_the_half_starts_with_a_kickoff_and_every_later_one_is_a_goal(self):
        kickoffs = [
            Kickoff(60.0, 70.0, TEAM_B),
            Kickoff(900.0, 910.0, TEAM_B),
            Kickoff(1500.0, 1505.0, TEAM_A),
        ]
        goals, warnings = goals_from_kickoffs(kickoffs, half_start_s=0.0)
        assert [(g.team, g.kickoff_s) for g in goals] == [(TEAM_A, 900.0), (TEAM_B, 1500.0)]
        assert warnings == []

    def test_an_unfound_half_kickoff_leaves_every_find_a_goal_without_a_warning(self):
        """The usual case, and a warning would make every report untrustworthy."""
        goals, warnings = goals_from_kickoffs(
            [Kickoff(PERIOD_START_S + 100, PERIOD_START_S + 110, TEAM_A)], half_start_s=0.0
        )
        assert [g.team for g in goals] == [TEAM_B]
        assert warnings == []

    def test_a_goal_early_in_a_half_whose_kickoff_was_missed_is_missed_not_invented(self):
        goals, _ = goals_from_kickoffs([Kickoff(200.0, 205.0, TEAM_A)], half_start_s=0.0)
        assert goals == []

    def test_a_dropped_kickoff_too_late_to_be_the_halfs_own_is_said_aloud(self):
        """A restart after a goal in the first minutes looks like the half's own. The goal
        count stays as it was, but a half's own has never been found this late, so the
        report says one goal may be missing instead of dropping it with no word."""
        goals, warnings = goals_from_kickoffs([Kickoff(200.0, 205.0, TEAM_A)], half_start_s=0.0)
        assert goals == []
        assert len(warnings) == 1
        assert '3:20' in warnings[0] and 'not counted' in warnings[0]

    def test_the_halfs_own_kickoff_where_one_has_been_found_is_dropped_quietly(self):
        """Woodbridge's found ones are 8 s and 139 s into the half: no warning for them,
        or every report would be untrustworthy (`trustworthy` is `not warnings`)."""
        # 170 s: a half placed the full 2.6 min (156 s) early, its own kick-off a few seconds on.
        for into in (8.0, 139.0, 170.0, OWN_KICKOFF_LATEST_S):
            goals, warnings = goals_from_kickoffs(
                [Kickoff(1000.0 + into, 1005.0 + into, TEAM_B)], half_start_s=1000.0
            )
            assert goals == [] and warnings == [], into

    def test_the_window_is_not_shortened(self):
        """Kick-offs just inside it are still taken for the half's own, so the count of goals
        is what it was."""
        goals, _ = goals_from_kickoffs(
            [Kickoff(PERIOD_START_S - 1, PERIOD_START_S + 4, TEAM_A)], half_start_s=0.0
        )
        assert goals == []

    def test_a_kickoff_nobody_can_be_named_for_is_not_a_goal(self):
        goals, warnings = goals_from_kickoffs(
            [Kickoff(10.0, 20.0, TEAM_A), Kickoff(900.0, 905.0, None)], half_start_s=0.0
        )
        assert goals == []
        assert len(warnings) == 1


def shot(event_id, t, team, outcome=SAVED):
    return Shot(
        event_id=event_id,
        type=SHOT,
        timestamp_s=t,
        frame_index=int(t * 30),
        team=team,
        track_id=7,
        start_xy_px=(0.0, 0.0),
        start_m=(95.0, 34.0),
        outcome=outcome,
        on_target=outcome == SAVED,
    )


class TestLinkGoals:
    KICKOFFS = [Kickoff(10.0, 20.0, TEAM_B), Kickoff(900.0, 910.0, TEAM_B)]

    def test_the_scorers_last_shot_before_the_kickoff_is_the_goal(self):
        log = EventLog(events=[shot('s1', 860.0, TEAM_A), shot('s2', 875.0, TEAM_A)])
        goals, out = link_goals([Goal(TEAM_A, 900.0)], self.KICKOFFS, log)
        assert goals[0].shot_event_id == 's2'
        assert goals[0].timestamp_s == 875.0
        assert [(s.event_id, s.outcome, s.on_target) for s in out.shots()] == [
            ('s1', SAVED, True),
            ('s2', GOAL, True),
        ]

    def test_the_other_teams_shot_is_not_the_goal(self):
        log = EventLog(events=[shot('s1', 875.0, TEAM_B)])
        goals, out = link_goals([Goal(TEAM_A, 900.0)], self.KICKOFFS, log)
        assert goals[0].shot_event_id is None
        assert out.shots()[0].outcome == SAVED

    def test_a_shot_long_before_the_kickoff_is_not_the_goal(self):
        log = EventLog(events=[shot('s1', 700.0, TEAM_A)])
        goals, _ = link_goals([Goal(TEAM_A, 900.0)], self.KICKOFFS, log)
        assert goals[0].shot_event_id is None

    def test_a_shot_before_the_previous_kickoff_is_not_the_goal(self):
        kickoffs = [Kickoff(860.0, 870.0, TEAM_A), Kickoff(900.0, 910.0, TEAM_B)]
        log = EventLog(events=[shot('s1', 855.0, TEAM_A)])
        goals, _ = link_goals([Goal(TEAM_A, 900.0)], kickoffs, log)
        assert goals[0].shot_event_id is None

    def test_a_goal_with_no_shot_found_still_counts(self):
        goals, out = link_goals([Goal(TEAM_A, 900.0)], self.KICKOFFS, EventLog())
        assert goals == [Goal(TEAM_A, 900.0)]
        assert out.shots() == []
