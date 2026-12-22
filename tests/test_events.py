"""Event derivation, on hand-written touch sequences.

No video, no detector, no tracker — a touch sequence is just a list, so the
whole taxonomy can be exercised by writing one down. That is the point of
splitting touches from events: the half that guesses is isolated from the half
that reasons, and this file tests the half that reasons.

The tests that matter most are the ones asserting a *refusal*: no direction
without a calibration, no completed pass across a span where the ball was never
seen, no shot without knowing which goal is which. Those are the places where
the easy implementation quietly produces a plausible wrong number.

Run:  .venv/Scripts/python.exe -m pytest tests/test_events.py -q
"""

from __future__ import annotations

import numpy as np
import pytest

from pitchiq.calibration import Calibration
from pitchiq.events import (
    EventThresholds,
    BLOCKED,
    CARRY,
    COMPLETED,
    DUEL,
    INCOMPLETE,
    INTERCEPTION,
    PASS,
    RECOVERY,
    SAVED,
    TACKLE,
    UNKNOWN_OUTCOME,
    DefensiveAction,
    EventLog,
    Pass,
    derive_events,
    known_rate,
    ppda,
    pressing_segments,
    turnovers_by_third,
)
from pitchiq.frame_table import FrameRecord, FrameTable
from pitchiq.phases import DeadSpan, PhaseTable
from pitchiq.pitch import MatchOrientation, Pitch
from pitchiq.teams import TEAM_A, TEAM_B
from pitchiq.touches import Touch, TouchConfidence, TouchSequence

FPS = 30.0
PITCH = Pitch()
L, W = PITCH.length_m, PITCH.width_m
MID_Y = W / 2

# Fixture scale, kept physically coherent: 20 pixels to the metre, and a player
# 1.8m tall is therefore 36 pixels. Speeds below are in player heights per
# second, so an incoherent pair here would make every threshold in pitchiq/events.py
# mean something different in the tests than it does in a match.
PX_PER_M = 20.0
SCALE = 36.0


def touch(t, track, team, xy_px=None, m=None, confidence=1.0, speed_after=0.0):
    if xy_px is None:
        # Touches with no stated position are laid out along the pitch at a
        # steady 120px a second — three and a bit player heights, so a pair a
        # second apart is a body-length pass. Parking every unpositioned touch
        # on the same point instead would make each of these fixtures a sequence
        # of balls that never moved, which pitchiq/events.py is right to refuse to
        # call passes.
        xy_px = (100.0 + t * 120.0, MID_Y * PX_PER_M)
    return Touch(
        frame_index=int(t * FPS),
        timestamp_s=t,
        track_id=track,
        team=team,
        ball_xy=xy_px,
        ball_m=m,
        scale_px=SCALE,
        distance_ph=0.5,
        speed_before_ph_s=0.0,
        speed_after_ph_s=speed_after,
        turn_deg=45.0,
        observed=True,
        components=TouchConfidence(confidence, confidence, confidence, confidence),
    )


def identity_calibration(scale=10.0):
    """A calibration where one metre is `scale` pixels and the axes line up.

    Built from a homography directly rather than by fitting points, because
    these tests are about events, not about calibration — that is what
    tests/test_calibration.py is for.
    """
    homography = np.array(
        [
            [1 / scale, 0.0, 0.0],
            [0.0, 1 / scale, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return Calibration(homography, PITCH, image_size=(1920, 1080))


def table_for(touches, calibration=None, teams=None, extra_players=None):
    """A FrameTable covering the frames a touch sequence refers to."""
    records = []
    frames = {t.frame_index for t in touches}
    for index in sorted(frames or {0}):
        rows = []
        for t in touches:
            if t.frame_index == index:
                x, y = t.ball_xy
                rows.append([t.track_id, x - 10, y - SCALE, x + 10, y, 0.9])
        rows.extend(extra_players or [])
        records.append(
            FrameRecord(
                frame_index=index,
                timestamp_s=index / FPS,
                players=np.array(rows, dtype=np.float32).reshape(-1, 6),
            )
        )
    return FrameTable(
        fps=FPS,
        frame_width=1920,
        frame_height=1080,
        records=records,
        team_by_track=teams or {},
        calibration=calibration,
    )


def derive(touches, gaps=(), **kwargs):
    sequence = TouchSequence(touches=list(touches), gaps=list(gaps))
    table = kwargs.pop('table', None) or table_for(touches, kwargs.pop('calibration', None))
    return derive_events(sequence, table, pitch=PITCH, **kwargs)


class TestPasses:
    def test_same_team_different_players_is_a_completed_pass(self):
        log = derive([touch(0.0, 1, TEAM_A), touch(1.0, 2, TEAM_A)])
        passes = log.passes()
        assert len(passes) == 1
        assert passes[0].outcome == COMPLETED
        assert passes[0].receiver_track_id == 2

    def test_a_ball_reaching_an_opponent_is_incomplete(self):
        log = derive([touch(0.0, 1, TEAM_A), touch(0.5, 9, TEAM_B)])
        assert log.passes()[0].outcome == INCOMPLETE

    def test_an_incomplete_pass_has_no_receiver(self):
        """A receiver is a teammate. Naming the opponent would read as an assist."""
        log = derive([touch(0.0, 1, TEAM_A), touch(0.5, 9, TEAM_B)])
        assert log.passes()[0].receiver_track_id is None

    def test_the_same_player_twice_is_a_carry_not_a_pass(self):
        log = derive(
            [
                touch(0.0, 1, TEAM_A, m=(30.0, MID_Y)),
                touch(1.0, 1, TEAM_A, m=(36.0, MID_Y)),
            ]
        )
        assert log.passes() == []
        assert len(log.by_type(CARRY)) == 1
        assert log.by_type(CARRY)[0].touches == 2

    def test_a_run_under_five_metres_is_not_a_carry(self):
        """The owner's D3: a carry moves the ball 5 m or more (StatsBomb's floor).

        The touches are still touches; only the carry is not claimed.
        """
        log = derive(
            [
                touch(0.0, 1, TEAM_A, m=(30.0, MID_Y)),
                touch(1.0, 1, TEAM_A, m=(34.0, MID_Y)),
            ]
        )
        assert log.passes() == []
        assert log.by_type(CARRY) == []

    def test_a_run_with_no_metres_is_not_a_carry(self):
        """Without a calibration nothing says how far the ball went."""
        log = derive([touch(0.0, 1, TEAM_A), touch(1.0, 1, TEAM_A)])
        assert log.by_type(CARRY) == []

    def test_length_is_none_without_a_calibration(self):
        """Not zero. A zero-length pass is a measurement; this is an absence."""
        log = derive([touch(0.0, 1, TEAM_A), touch(1.0, 2, TEAM_A)])
        assert log.passes()[0].length_m is None
        assert log.passes()[0].length_bucket is None


class TestGaps:
    """The guard against inventing football that was never seen."""

    def test_a_pass_across_an_unseen_span_is_not_a_completion(self):
        """A to C looks like a completed pass. It may have been A to B to C.

        Reporting it as completed would inflate pass accuracy by exactly the
        share of the match the detector missed, which on this footage is large.
        """
        log = derive(
            [touch(0.0, 1, TEAM_A), touch(2.0, 2, TEAM_A)],
            gaps=[(0.5, 1.5)],
        )
        assert log.passes()[0].outcome == UNKNOWN_OUTCOME
        assert log.passes()[0].crossed_gap is True

    def test_a_gapped_pass_is_marked_less_confident(self):
        clean = derive([touch(0.0, 1, TEAM_A), touch(2.0, 2, TEAM_A)])
        gapped = derive([touch(0.0, 1, TEAM_A), touch(2.0, 2, TEAM_A)], gaps=[(0.5, 1.5)])
        assert gapped.passes()[0].confidence < clean.passes()[0].confidence

    def test_a_gap_elsewhere_does_not_taint_a_clean_pass(self):
        log = derive(
            [touch(0.0, 1, TEAM_A), touch(0.4, 2, TEAM_A)],
            gaps=[(5.0, 6.0)],
        )
        assert log.passes()[0].outcome == COMPLETED


    def test_a_run_of_touches_is_not_a_carry_across_an_unseen_span(self):
        """Two touches by one player, 90 s apart, the ball unseen in between and 10 m apart,
        used to be a 10 m carry. Nobody saw him keep it."""
        log = derive(
            [
                touch(0.0, 1, TEAM_A, m=(30.0, MID_Y)),
                touch(90.0, 1, TEAM_A, m=(40.0, MID_Y)),
            ],
            gaps=[(10.0, 80.0)],
        )
        assert log.by_type(CARRY) == []
        # Nor a pass: it is one player, and the touches are still touches.
        assert log.passes() == []
        assert len(log.touches.touches) == 2

    def test_a_carry_ends_where_the_ball_goes_unseen_and_the_run_before_it_stays(self):
        """Three touches by one player with the gap after the second: the first two are a
        carry of their own (6 m), the third touch begins nothing."""
        log = derive(
            [
                touch(0.0, 1, TEAM_A, m=(30.0, MID_Y)),
                touch(1.0, 1, TEAM_A, m=(36.0, MID_Y)),
                touch(60.0, 1, TEAM_A, m=(70.0, MID_Y)),
            ],
            gaps=[(10.0, 50.0)],
        )
        carries = log.by_type(CARRY)
        assert [(c.touches, round(c.distance_m)) for c in carries] == [(2, 6)]

    def test_a_gap_elsewhere_does_not_end_a_carry(self):
        log = derive(
            [
                touch(0.0, 1, TEAM_A, m=(30.0, MID_Y)),
                touch(1.0, 1, TEAM_A, m=(36.0, MID_Y)),
            ],
            gaps=[(5.0, 6.0)],
        )
        assert len(log.by_type(CARRY)) == 1


class TestDefensiveActions:
    def test_taking_the_ball_off_a_player_in_control_is_a_tackle(self):
        """Controlled before, controlled after — somebody took it off them."""
        log = derive(
            [
                touch(0.0, 1, TEAM_A, xy_px=(100.0, 400.0)),
                touch(0.4, 1, TEAM_A, xy_px=(110.0, 400.0)),  # carrying, slow
                touch(0.7, 9, TEAM_B, xy_px=(118.0, 400.0)),  # dispossessed
            ]
        )
        assert [e.type for e in log.by_type(TACKLE)] == [TACKLE]

    def test_reading_a_ball_in_flight_is_an_interception(self):
        """Fast between two different players — a pass was cut out.

        Fast, but not impossible. Two hundred pixels is five and a half player
        heights, so eight tenths of a second puts the ball at seven heights a
        second: over the four that separate a ball in flight from one being
        carried, under the twelve past which it stops being a ball at all. The
        spacing also puts the two claims further apart in time than
        `SAME_TRANSFER_S`, so the interception is judged on its own rather than
        folded into the pass before it.
        """
        log = derive(
            [
                touch(0.0, 1, TEAM_A, xy_px=(100.0, 400.0)),
                touch(0.8, 2, TEAM_A, xy_px=(300.0, 400.0)),
                touch(1.6, 9, TEAM_B, xy_px=(500.0, 400.0)),
            ]
        )
        assert log.by_type(INTERCEPTION)

    def test_a_ball_left_alone_is_recovered_not_won(self):
        log = derive(
            [
                touch(0.0, 1, TEAM_A, xy_px=(100.0, 400.0)),
                touch(3.0, 9, TEAM_B, xy_px=(300.0, 400.0)),
            ]
        )
        assert log.by_type(RECOVERY)

    def test_two_opponents_on_the_same_ball_is_a_duel(self):
        """Same place, a fraction of a second apart — contested, not exchanged.

        Ground duels only: telling an aerial duel apart needs the ball's
        height, so calling these plain "duels" would silently exclude every
        header from a number people expect to include them.
        """
        log = derive(
            [
                touch(0.0, 1, TEAM_A, xy_px=(500.0, 400.0)),
                touch(0.3, 9, TEAM_B, xy_px=(510.0, 400.0)),
            ]
        )
        assert log.by_type(DUEL)

    def test_the_defensive_action_belongs_to_the_team_that_won_it(self):
        log = derive([touch(0.0, 1, TEAM_A), touch(0.5, 9, TEAM_B)])
        action = log.by_type(TACKLE, INTERCEPTION, RECOVERY, DUEL)[0]
        assert action.team == TEAM_B
        assert action.opponent_track_id == 1


class TestUncalibrated:
    """Without metres, positional questions are unanswerable, not approximate."""

    def test_direction_is_none_rather_than_guessed(self):
        """There is no honest pixel fallback.

        On a panning camera the image x-axis is not the pitch x-axis, and the
        relationship changes every frame.
        """
        log = derive([touch(0.0, 1, TEAM_A), touch(1.0, 2, TEAM_A)])
        assert log.passes()[0].direction is None

    def test_no_positional_tags_are_produced(self):
        log = derive([touch(0.0, 1, TEAM_A), touch(1.0, 2, TEAM_A)])
        assert log.passes()[0].tags == ()

    def test_no_shots_are_detected(self):
        """Without knowing where the goal is, a shot and a long pass are one thing."""
        log = derive([touch(0.0, 1, TEAM_A), touch(0.3, 2, TEAM_A)])
        assert log.shots() == []

    def test_passes_still_work(self):
        """The pixels-only column is the point: this ships with no footage."""
        log = derive([touch(0.0, 1, TEAM_A), touch(1.0, 2, TEAM_A)])
        assert log.passes()[0].outcome == COMPLETED


class TestCalibrated:
    """Metres unlock the geography. Positions below are chosen in metres and
    converted to the pixels the fixture calibration expects.

    Three seconds between the two touches rather than the one it used to be.
    The distances are the point of these tests -- a switch has to be wide
    enough to be a switch -- and a fifty-five metre ball arriving a second
    after it left is a hundred and ninety-eight kilometres an hour, which
    `MAX_PASS_SPEED_PH_S` exists to refuse. Stretching the clock leaves every
    distance and every expected tag exactly as it was, and makes the ball a
    ball.
    """

    SCALE_PX_PER_M = PX_PER_M

    def px(self, x_m, y_m):
        return (x_m * self.SCALE_PX_PER_M, y_m * self.SCALE_PX_PER_M)

    def at(self, t, track, team, x_m, y_m, **kwargs):
        return touch(t, track, team, xy_px=self.px(x_m, y_m), m=(x_m, y_m), **kwargs)

    def derive(self, touches, **kwargs):
        calibration = identity_calibration(self.SCALE_PX_PER_M)
        table = table_for(touches, calibration=calibration, teams=kwargs.pop('teams', None))
        return derive_events(
            TouchSequence(touches=list(touches)),
            table,
            pitch=PITCH,
            orientation=MatchOrientation(home_attacks_first_half='right'),
            period='first_half',
            side_of_team={TEAM_A: 'us', TEAM_B: 'them'},
            **kwargs,
        )

    def test_a_forward_pass_is_forward(self):
        log = self.derive(
            [
                self.at(0.0, 1, TEAM_A, 20.0, MID_Y),
                self.at(3.0, 2, TEAM_A, 60.0, MID_Y),
            ]
        )
        assert log.passes()[0].direction == 'forward'

    def test_a_backward_pass_is_backward(self):
        log = self.derive(
            [
                self.at(0.0, 1, TEAM_A, 60.0, MID_Y),
                self.at(3.0, 2, TEAM_A, 20.0, MID_Y),
            ]
        )
        assert log.passes()[0].direction == 'backward'

    def test_a_square_ball_is_sideways(self):
        log = self.derive(
            [
                self.at(0.0, 1, TEAM_A, 50.0, 10.0),
                self.at(3.0, 2, TEAM_A, 52.0, 55.0),
            ]
        )
        assert log.passes()[0].direction == 'sideways'

    def test_length_buckets(self):
        short = self.derive(
            [
                self.at(0.0, 1, TEAM_A, 50.0, MID_Y),
                self.at(3.0, 2, TEAM_A, 58.0, MID_Y),
            ]
        )
        long_ball = self.derive(
            [
                self.at(0.0, 1, TEAM_A, 20.0, MID_Y),
                self.at(3.0, 2, TEAM_A, 75.0, MID_Y),
            ]
        )
        assert short.passes()[0].length_bucket == 'short'
        assert long_ball.passes()[0].length_bucket == 'long'

    def test_a_long_forward_ball_is_tagged_progressive(self):
        """From 65 m out to 30 m out: far more than a quarter closer (Opta, D4)."""
        log = self.derive(
            [
                self.at(0.0, 1, TEAM_A, 40.0, MID_Y),
                self.at(3.0, 2, TEAM_A, 75.0, MID_Y),
            ]
        )
        assert 'progressive' in log.passes()[0].tags

    def test_an_incomplete_ball_is_not_progressive(self):
        """Opta counts completed passes only; the cross tag is the exception."""
        log = self.derive(
            [
                self.at(0.0, 1, TEAM_A, 40.0, MID_Y),
                self.at(3.0, 9, TEAM_B, 75.0, MID_Y),
            ]
        )
        [the_pass] = log.passes()
        assert the_pass.outcome == INCOMPLETE
        assert 'progressive' not in the_pass.tags
        assert 'final_third_entry' not in the_pass.tags

    def test_a_long_ball_from_the_defensive_third_is_not_progressive(self):
        """Opta's progressive pass starts in the attacking two thirds."""
        log = self.derive(
            [
                self.at(0.0, 1, TEAM_A, 10.0, MID_Y),
                self.at(3.0, 2, TEAM_A, 45.0, MID_Y),
            ]
        )
        assert 'progressive' not in log.passes()[0].tags

    def test_entering_the_final_third_is_tagged_once(self):
        log = self.derive(
            [
                self.at(0.0, 1, TEAM_A, 60.0, MID_Y),
                self.at(3.0, 2, TEAM_A, 80.0, MID_Y),
            ]
        )
        assert 'final_third_entry' in log.passes()[0].tags

    def test_a_ball_already_in_the_final_third_is_not_an_entry(self):
        log = self.derive(
            [
                self.at(0.0, 1, TEAM_A, 75.0, MID_Y),
                self.at(3.0, 2, TEAM_A, 85.0, MID_Y),
            ]
        )
        assert 'final_third_entry' not in log.passes()[0].tags

    def test_a_wide_ball_into_the_box_is_tagged_a_cross(self):
        log = self.derive(
            [
                self.at(0.0, 1, TEAM_A, 95.0, 3.0),
                self.at(3.0, 2, TEAM_A, 100.0, MID_Y),
            ]
        )
        assert 'cross' in log.passes()[0].tags

    def test_a_wide_ball_is_tagged_a_switch(self):
        log = self.derive(
            [
                self.at(0.0, 1, TEAM_A, 50.0, 5.0),
                self.at(3.0, 2, TEAM_A, 55.0, 60.0),
            ]
        )
        assert 'switch' in log.passes()[0].tags


class TestShots(TestCalibrated):
    def strike(self, x_m=95.0, y_m=MID_Y, then=None, speed_after=20.0, to=None):
        """A hard touch near goal, followed by the ball crossing the line.

        `speed_after` is what makes it a shot rather than a roll — the ball's
        speed leaving the foot, in player heights per second. Twenty is a
        firmly struck ball: 1.8m per player height, so about 36 m/s. `to` is
        where the ball is last seen, (x, y) in metres; by default a metre past
        the line, in line with the touch.
        """
        touches = [self.at(0.0, 7, TEAM_A, x_m, y_m, speed_after=speed_after)]
        touches.extend(then or [])
        calibration = identity_calibration(self.SCALE_PX_PER_M)
        table = table_for(touches, calibration=calibration)

        # The ball travels on past the touch to `to`, over the goal line by default.
        to_x, to_y = to or (L + 1.0, y_m)
        for step in range(1, 20):
            t = step / FPS
            share = min(step / 12.0, 1.0)
            table.records.append(
                FrameRecord(
                    frame_index=int(t * FPS) + 1,
                    timestamp_s=t,
                    players=np.empty((0, 6), dtype=np.float32),
                    ball_xy=self.px(x_m + (to_x - x_m) * share, y_m + (to_y - y_m) * share),
                    ball_observed=True,
                )
            )
        table.records.sort(key=lambda r: r.frame_index)
        table._index = None
        return touches, table

    def run(self, touches, table, **kwargs):
        return derive_events(
            TouchSequence(touches=list(touches)),
            table,
            pitch=PITCH,
            orientation=MatchOrientation(home_attacks_first_half='right'),
            period='first_half',
            side_of_team={TEAM_A: 'us', TEAM_B: 'them'},
            **kwargs,
        )

    def test_a_ball_struck_through_the_mouth_is_a_shot(self):
        touches, table = self.strike()
        shots = self.run(touches, table).shots()
        assert len(shots) == 1
        assert shots[0].track_id == 7

    def test_an_untouched_shot_is_not_a_goal_by_itself(self):
        """The ball is lost near the line far more often than it goes in; the kick-off after a
        goal is what says it went in (`kickoffs.link_goals`)."""
        touches, table = self.strike()
        shot = self.run(touches, table).shots()[0]
        assert (shot.outcome, shot.on_target) == (UNKNOWN_OUTCOME, False)

    def test_the_keeper_getting_to_it_is_a_save_on_target(self):
        touches, table = self.strike(then=[self.at(0.3, 30, TEAM_B, L - 1.0, MID_Y)])
        shot = self.run(touches, table, keeper_tracks={30}).shots()[0]
        assert (shot.outcome, shot.on_target) == (SAVED, True)

    def test_a_defender_close_to_the_shooter_blocks_it_off_target(self):
        touches, table = self.strike(then=[self.at(0.2, 20, TEAM_B, 97.0, MID_Y)])
        shot = self.run(touches, table).shots()[0]
        assert (shot.outcome, shot.on_target) == (BLOCKED, False)

    def test_a_defender_far_away_did_not_block_it(self):
        touches, table = self.strike(then=[self.at(0.5, 20, TEAM_B, 60.0, MID_Y)])
        shot = self.run(touches, table).shots()[0]
        assert (shot.outcome, shot.on_target) == (UNKNOWN_OUTCOME, False)

    def test_a_ball_last_seen_just_short_of_the_line_heading_in_is_a_shot(self):
        """Woodbridge 106:13: the scoring strike was last seen 1.6 m short of the line."""
        touches, table = self.strike(to=(L - 2.0, MID_Y + 1.0))
        assert len(self.run(touches, table).shots()) == 1

    def test_a_ball_last_seen_short_of_the_line_heading_wide_is_not(self):
        touches, table = self.strike(to=(L - 2.0, MID_Y + 15.0))
        assert self.run(touches, table).shots() == []

    def test_a_ball_stopping_well_short_of_the_line_is_not(self):
        touches, table = self.strike(to=(L - 6.0, MID_Y))
        assert self.run(touches, table).shots() == []

    def test_a_ball_struck_from_beyond_35_m_is_a_long_ball(self):
        """co2 104:48: a ball from 39 m rolled to the keeper."""
        touches, table = self.strike(x_m=L - 38.0)
        assert self.run(touches, table).shots() == []

    def test_a_ball_struck_from_30_m_is_still_a_shot(self):
        touches, table = self.strike(x_m=L - 30.0)
        assert len(self.run(touches, table).shots()) == 1

    def test_a_ball_struck_at_three_player_heights_a_second_counts(self):
        touches, table = self.strike(speed_after=3.5)
        assert len(self.run(touches, table).shots()) == 1

    def test_a_touch_rolled_towards_goal_is_not_a_shot(self):
        """Woodbridge 67:33: a dribble touch at 1.4 player heights a second."""
        touches, table = self.strike(speed_after=1.4)
        assert self.run(touches, table).shots() == []

    def test_one_strike_read_as_two_teammates_is_one_shot(self):
        """Woodbridge 71:52: the scorer's track split at the kick, and both pieces "shot"."""
        second = self.at(0.3, 8, TEAM_A, 96.0, MID_Y, speed_after=20.0)
        touches, table = self.strike(then=[second])
        shots = self.run(touches, table).shots()
        assert [s.track_id for s in shots] == [8]

    def test_distance_and_angle_are_measured_from_the_attacked_goal(self):
        touches, table = self.strike(x_m=L - 20.0)
        shot = self.run(touches, table).shots()[0]
        assert shot.distance_to_goal_m == pytest.approx(20.0)
        assert shot.angle_to_goal_rad > 0

    def test_a_header_is_always_recorded_as_a_foot_shot(self):
        """One camera cannot see the ball's height.

        Kept as an explicit field rather than left out, so the bias it puts on
        xG is visible in the output instead of only in a docstring.
        """
        touches, table = self.strike()
        assert self.run(touches, table).shots()[0].is_header is False

    def test_a_shot_in_the_box_is_tagged(self):
        touches, table = self.strike(x_m=98.0)
        assert 'in_box' in self.run(touches, table).shots()[0].tags


class TestKnownRate:
    """The one pass-accuracy rule (the owner's D1), shared by every rate."""

    def test_unseen_results_are_left_out(self):
        assert known_rate(3, 5, 1) == pytest.approx(0.75)

    def test_with_none_unseen_it_is_the_plain_rate(self):
        assert known_rate(3, 4, 0) == pytest.approx(0.75)

    def test_exactly_half_unseen_still_gets_a_rate(self):
        assert known_rate(1, 4, 2) == pytest.approx(0.5)

    def test_over_half_unseen_has_no_rate(self):
        """A rate from the few results seen would speak for passes nobody saw."""
        assert known_rate(1, 4, 3) is None

    def test_nothing_attempted_has_no_rate(self):
        assert known_rate(0, 0, 0) is None

    def test_all_unseen_has_no_rate(self):
        assert known_rate(0, 2, 2) is None


class TestPpda:
    def test_it_is_none_without_a_direction_of_play(self):
        log = derive([touch(0.0, 1, TEAM_A), touch(1.0, 2, TEAM_A)])
        assert ppda(log, PITCH, TEAM_A, None) is None

    def test_no_defensive_actions_gives_none_rather_than_infinity(self):
        """Dividing by zero actions is not "pressed infinitely badly"."""
        log = derive([touch(0.0, 1, TEAM_B), touch(1.0, 2, TEAM_B)])
        assert ppda(log, PITCH, TEAM_A, 'right') is None


# Team B attacks right, so it builds up from the left. The zone team A presses
# in is everything outside team A's own defensive third: x = 70 and below.
IN_ZONE = (30.0, MID_Y)
OUT_OF_ZONE = (90.0, MID_Y)


def a_pass(t, at=IN_ZONE, team=TEAM_B, outcome=COMPLETED, in_play=True):
    return Pass(
        event_id=f'p{t}',
        type=PASS,
        timestamp_s=t,
        frame_index=int(t * FPS),
        team=team,
        track_id=1,
        start_xy_px=(0.0, 0.0),
        start_m=at,
        outcome=outcome,
        in_play=in_play,
    )


def an_action(t, at=IN_ZONE, team=TEAM_A, kind=TACKLE, in_play=True):
    return DefensiveAction(
        event_id=f'a{t}',
        type=kind,
        timestamp_s=t,
        frame_index=int(t * FPS),
        team=team,
        track_id=2,
        start_xy_px=(0.0, 0.0),
        start_m=at,
        in_play=in_play,
    )


class TestPressingSegments:
    """The trend, on hand-written events rather than derived ones.

    Placing an event at a chosen second and a chosen metre is the whole point
    here, and deriving one from touches gives control over neither.
    """

    def segments(self, events, start_s=0.0, end_s=1800.0, segment_s=900.0):
        return pressing_segments(
            EventLog(events=events),
            PITCH,
            TEAM_A,
            'right',
            start_s,
            end_s,
            segment_s,
        )

    def test_a_window_too_short_for_two_blocks_has_no_trend(self):
        """One number redrawn as one bar is not a trend."""
        assert self.segments([a_pass(10.0)], end_s=600.0) is None

    def test_it_is_none_without_a_direction_of_play(self):
        assert (
            pressing_segments(
                EventLog(events=[a_pass(10.0)]),
                PITCH,
                TEAM_A,
                None,
                0.0,
                1800.0,
            )
            is None
        )

    def test_each_event_lands_in_exactly_one_block(self):
        """Boundaries are half-open, or an event on one is counted twice."""
        segments = self.segments([a_pass(899.9), a_pass(900.0), a_pass(900.1)])
        assert [s['allowed'] for s in segments] == [1, 2]

    def test_the_blocks_sum_to_the_whole_match_figure(self):
        events = [a_pass(t) for t in (100.0, 500.0, 1000.0, 1500.0)]
        events += [an_action(t) for t in (200.0, 1100.0)]
        segments = self.segments(events)
        log = EventLog(events=events)
        assert sum(s['allowed'] for s in segments) == 4
        assert sum(s['actions'] for s in segments) == 2
        assert ppda(log, PITCH, TEAM_A, 'right') == pytest.approx(2.0)

    def test_a_thin_block_keeps_its_counts_and_loses_its_ratio(self):
        """Two challenges is a number about two moments, not about a spell."""
        events = [a_pass(t) for t in (100.0, 200.0, 300.0)]
        events += [an_action(t) for t in (150.0, 250.0)]
        first = self.segments(events)[0]
        assert (first['allowed'], first['actions']) == (3, 2)
        assert first['ppda'] is None

    def test_a_block_that_clears_the_floor_gets_its_ratio(self):
        events = [a_pass(float(i)) for i in range(10)]
        events += [an_action(float(100 + i)) for i in range(5)]
        first = self.segments(events)[0]
        assert first['actions'] == 5
        assert first['ppda'] == pytest.approx(2.0)

    def test_a_spell_with_no_challenge_at_all_still_reports_the_passes(self):
        """The strongest possible non-press is the one with no ratio.

        Reporting it as a gap would delete the finding; reporting it as zero
        would invert it.
        """
        first = self.segments([a_pass(float(i)) for i in range(20)])[0]
        assert first['allowed'] == 20
        assert first['actions'] == 0
        assert first['ppda'] is None

    def test_a_recovery_is_not_a_defensive_action(self):
        """The owner's D7: tackles, interceptions and duels; a loose ball is not a press."""
        events = [a_pass(float(i)) for i in range(10)]
        events += [an_action(float(100 + i)) for i in range(4)]
        events += [an_action(float(110 + i), kind=RECOVERY) for i in range(4)]
        events += [an_action(float(120 + i), kind=DUEL) for i in range(1)]
        first = self.segments(events)[0]
        assert first['actions'] == 5

    def test_the_zone_and_the_restarts_are_the_same_ones_ppda_uses(self):
        events = [
            a_pass(10.0),
            a_pass(20.0, at=OUT_OF_ZONE),
            a_pass(30.0, in_play=False),
        ]
        events += [
            an_action(40.0),
            an_action(50.0, at=OUT_OF_ZONE),
            an_action(60.0, team=TEAM_B),
        ]
        first = self.segments(events)[0]
        assert (first['allowed'], first['actions']) == (1, 1)

    def test_a_short_last_block_is_folded_into_the_one_before_it(self):
        """Three minutes beside fifteen is two bars the eye wrongly compares."""
        segments = self.segments([], end_s=2000.0)
        assert len(segments) == 2
        assert segments[-1]['start_s'] == 900.0
        assert segments[-1]['end_s'] == 2000.0

    def test_the_blocks_tile_the_window_with_no_gap(self):
        segments = self.segments([], end_s=2700.0)
        assert segments[0]['start_s'] == 0.0
        assert segments[-1]['end_s'] == 2700.0
        for earlier, later in zip(segments, segments[1:]):
            assert earlier['end_s'] == later['start_s']


class TestInPlay:
    """A restart is still a real event; it is just not open play."""

    def phases(self, start_s, end_s):
        return PhaseTable(
            spans=[
                DeadSpan(start_s, end_s, 'out_of_bounds', 'throw_in'),
            ]
        )

    def test_events_during_a_stoppage_are_flagged_not_dropped(self):
        # Positioned by hand rather than left to the default layout. Two
        # hundred pixels a step is five and a half player heights, which puts
        # the two touches of the first pair far enough apart for
        # `_one_claim_per_transfer` to read them as separate transfers, and
        # slow enough for the speed cap to believe them. The default layout,
        # at 120px a second, clears the cap but not the transfer radius.
        touches = [
            touch(0.0, 1, TEAM_A, xy_px=(100.0, 400.0)),
            touch(0.5, 2, TEAM_A, xy_px=(300.0, 400.0)),
            touch(4.0, 3, TEAM_A, xy_px=(700.0, 400.0)),
            touch(4.5, 4, TEAM_A, xy_px=(900.0, 400.0)),
        ]
        log = derive(touches, phases=self.phases(3.5, 5.0))

        # Four touches by four players is three links: 1->2, 2->3, 3->4.
        assert len(log.passes()) == 3, 'the throw-in is still a pass'
        by_time = {round(p.timestamp_s, 1): p.in_play for p in log.passes()}
        assert by_time[0.0] is True
        assert by_time[0.5] is True
        assert by_time[4.0] is False

    def test_everything_is_in_play_without_a_log(self):
        """True means nobody told us, not that we checked."""
        log = derive([touch(0.0, 1, TEAM_A), touch(0.5, 2, TEAM_A)])
        assert all(e.in_play for e in log)

    def test_the_flag_reaches_the_json(self):
        log = derive([touch(0.0, 1, TEAM_A), touch(0.5, 2, TEAM_A)], phases=self.phases(0.0, 5.0))
        assert log.to_json()['events'][0]['in_play'] is False


class TestSerialisation:
    def test_events_round_trip_through_json(self):
        import json

        log = derive(
            [
                touch(0.0, 1, TEAM_A),
                touch(0.5, 2, TEAM_A),
                touch(1.2, 9, TEAM_B),
            ]
        )
        text = json.dumps(log.to_json())
        assert json.loads(text)['events']

    def test_every_leaf_is_a_json_primitive(self):
        """numpy scalars are not JSON-serialisable and surface as a 500.

        They arrive easily here: every position starts life in a numpy array.
        """
        log = derive([touch(0.0, 1, TEAM_A), touch(0.5, 2, TEAM_A)])

        def walk(value):
            if isinstance(value, dict):
                for item in value.values():
                    walk(item)
            elif isinstance(value, list):
                for item in value:
                    walk(item)
            else:
                assert isinstance(value, (int, float, str, bool, type(None))), value
                assert not isinstance(value, np.generic), value

        walk(log.to_json())

    def test_pass_type_is_named_in_the_output(self):
        log = derive([touch(0.0, 1, TEAM_A), touch(0.5, 2, TEAM_A)])
        assert log.to_json()['events'][0]['type'] == PASS


class TestTurnoversByThird(TestCalibrated):
    """Where the ball was given away, which possession could never say.

    `PossessionSummary` counts turnovers and a spell is `(team, start_s,
    end_s)` — no position anywhere in it. The catalog asks for giveaways in
    your own defensive third by name, so the count comes off the event log.
    """

    def giveaway(self, x_m):
        """A pass from x_m that an opponent receives — a loss of the ball."""
        return [
            self.at(0.0, 1, TEAM_A, x_m, MID_Y),
            self.at(1.0, 30, TEAM_B, x_m + 6.0, MID_Y),
        ]

    def counts(self, touches, team=TEAM_A, end='right'):
        return turnovers_by_third(self.derive(touches), PITCH, team, end)

    def test_a_giveaway_in_your_own_third_is_counted_there(self):
        assert self.counts(self.giveaway(12.0))['defensive'] == 1

    def test_a_giveaway_in_their_third_is_counted_there(self):
        assert self.counts(self.giveaway(90.0))['attacking'] == 1

    def test_it_is_located_where_the_pass_started(self):
        """Where the player was when they made the decision, not where the ball
        ended up. A hopeful ball out of your own box that lands in midfield was
        a bad decision taken in a dangerous place."""
        touches = [
            self.at(0.0, 1, TEAM_A, 12.0, MID_Y),
            self.at(1.4, 30, TEAM_B, 32.0, MID_Y),
        ]
        assert self.counts(touches)['defensive'] == 1
        assert self.counts(touches)['middle'] == 0

    def test_a_completed_pass_is_not_a_giveaway(self):
        touches = [
            self.at(0.0, 1, TEAM_A, 12.0, MID_Y),
            self.at(1.0, 2, TEAM_A, 30.0, MID_Y),
        ]
        assert sum(self.counts(touches).values()) == 0

    def test_the_other_team_giving_it_away_is_not_yours(self):
        assert sum(self.counts(self.giveaway(12.0), team=TEAM_B).values()) == 0

    def test_the_thirds_are_named_from_this_team_own_direction(self):
        """The same spot is a defensive giveaway for one side and an attacking
        one for the other, and both are the sentence that side's coach wants."""
        touches = [
            self.at(0.0, 1, TEAM_A, 12.0, MID_Y),
            self.at(1.0, 30, TEAM_B, 18.0, MID_Y),
        ]
        assert self.counts(touches, end='right')['defensive'] == 1
        assert self.counts(touches, end='left')['attacking'] == 1

    def test_no_direction_means_no_answer_rather_than_zeroes(self):
        assert self.counts(self.giveaway(12.0), end=None) is None

    def test_an_empty_log_gives_three_zeroes_not_nothing(self):
        """A team that lost the ball nowhere did play; zero is a measurement
        here, unlike the unknown-direction case above."""
        assert turnovers_by_third(derive([]), PITCH, TEAM_A, 'right') == {
            'defensive': 0,
            'middle': 0,
            'attacking': 0,
        }


class TestMinimumPassLength:
    """Two touches a hand's breadth apart are not an exchange.

    Nothing in the geometry stops a pair of touch detections at almost the same
    point from being written up as a completed pass, and on real footage that is
    most of what gets written: one player seen twice, or two detections of one
    scramble. The floor asks the ball to have actually gone somewhere first.
    """

    def _pair(self, end_px):
        """A pass of `end_px` pixels, given long enough to be possible.

        The longest pair here is four hundred pixels, eleven player heights;
        over the half second this used to allow that is a ball at eighty
        metres a second, which `MAX_PASS_SPEED_PH_S` refuses and is right to
        refuse. The length assertions below are about distance, so lengthening
        the flight costs them nothing.
        """
        return [
            touch(0.0, 1, TEAM_A, xy_px=(0.0, 0.0)),
            touch(1.2, 2, TEAM_A, xy_px=(end_px, 0.0)),
        ]

    def test_a_pass_that_went_nowhere_is_dropped(self):
        # Ten pixels against a 36-pixel player is under a third of a body.
        assert (
            derive(self._pair(10.0), thresholds=EventThresholds(min_pass_length_ph=1.0)).passes()
            == []
        )

    def test_a_pass_that_travelled_survives(self):
        log = derive(self._pair(400.0), thresholds=EventThresholds(min_pass_length_ph=1.0))
        assert len(log.passes()) == 1
        assert log.passes()[0].outcome == COMPLETED

    def test_the_floor_drops_the_pass_but_keeps_the_turnover(self):
        """The ball went nowhere, but it did change shirts.

        The floor exists to catch one player arriving as two tracks, and that
        mistake lands both detections on the same shirt. A pair that crosses
        kits at close range is a contest — which is what a tackle is.
        """
        pair = [
            touch(0.0, 1, TEAM_A, xy_px=(0.0, 0.0)),
            touch(0.5, 9, TEAM_B, xy_px=(10.0, 0.0)),
        ]
        log = derive(pair, thresholds=EventThresholds(min_pass_length_ph=1.0))
        assert log.passes() == []
        assert log.by_type(TACKLE, INTERCEPTION, RECOVERY, DUEL)

    def test_a_short_pair_in_one_kit_is_dropped_whole(self):
        """Same shirt, no distance: the pair is the noise the floor is for."""
        log = derive(self._pair(10.0), thresholds=EventThresholds(min_pass_length_ph=1.0))
        assert log.events == []

    def test_the_floor_is_on_by_default(self):
        assert derive(self._pair(10.0)).passes() == []
        assert (
            len(
                derive(
                    self._pair(10.0), thresholds=EventThresholds(min_pass_length_ph=0.0)
                ).passes()
            )
            == 1
        )

    def test_length_ph_is_still_reported(self):
        log = derive(self._pair(360.0), thresholds=EventThresholds(min_pass_length_ph=1.0))
        assert log.passes()[0].length_ph == pytest.approx(10.0)


class TestWhoCountsAsOnePlayer:
    """The tracker's ids are not people, and passes are counted between people.

    A player dribbling gets a fresh track id every time somebody crosses in
    front of them. Read literally that is a ball changing hands, and on real
    footage it is the single largest source of invented passes: one run down
    the wing arrives as a chain of strangers exchanging the ball without it
    going anywhere. `pitchiq/identity.py` has already worked out which fragments are
    one person by the time events are derived, so these tests pin the promise
    that the answer is used.
    """

    def _dribble(self):
        """One player, three touches, three track ids — the churn case.

        In metres, because a carry is measured (5 m or more, the owner's D3).
        """
        return [
            touch(0.0, 1, TEAM_A, m=(30.0, MID_Y)),
            touch(1.0, 2, TEAM_A, m=(34.0, MID_Y)),
            touch(2.0, 3, TEAM_A, m=(38.0, MID_Y)),
        ]

    def test_churned_ids_read_as_passes_without_the_index(self):
        """The old behaviour, written down so the fix has something to beat."""
        assert len(derive(self._dribble()).passes()) == 2

    def test_one_cluster_means_one_player_carrying(self):
        log = derive(self._dribble(), identity={1: 7, 2: 7, 3: 7})
        assert log.passes() == []
        carries = log.by_type(CARRY)
        assert len(carries) == 1
        assert carries[0].touches == 3

    def test_different_clusters_still_pass_to_each_other(self):
        """The index must not swallow the passes that really happened."""
        log = derive(self._dribble(), identity={1: 7, 2: 8, 3: 7})
        assert len(log.passes()) == 2

    def test_tracks_the_index_never_saw_are_not_merged(self):
        """Two unknowns are two strangers, not one person.

        `dict.get` answers None for both, and treating that as a match would
        silently fuse every track identity dropped — which is the failure that
        loses real passes rather than the one that invents them.
        """
        log = derive(self._dribble(), identity={2: 7})
        assert len(log.passes()) == 2

    def test_an_empty_index_is_the_old_behaviour(self):
        """A run with no identity stage still derives events, unchanged."""
        assert len(derive(self._dribble(), identity={}).passes()) == 2


class TestABallThatCouldNotHaveTravelled:
    """Two touches too far apart, too quickly, are not the ends of one kick.

    The detector loses the ball and finds something else — a boot, a line
    marking, a white shirt in the crowd — and the two ends of that mistake
    arrive as consecutive touches most of the frame apart. Read literally that
    is a pass at forty metres a second, faster than any ball ever struck. The
    cap is in player heights a second rather than pixels, so it means the same
    thing whether the camera is on the halfway line or behind the goal.
    """

    def _pair(self, end_px, dt):
        return [
            touch(0.0, 1, TEAM_A, xy_px=(0.0, 0.0)),
            touch(dt, 2, TEAM_A, xy_px=(end_px, 0.0)),
        ]

    def test_a_pair_the_ball_could_have_made_survives(self):
        # 300px in a second is eight and a third player heights a second, or
        # about fifteen metres a second: a firm pass, and nothing more.
        assert len(derive(self._pair(300.0, 1.0)).passes()) == 1

    def test_an_impossible_pair_is_dropped(self):
        # The same 300px, covered in a twentieth of the time.
        assert derive(self._pair(300.0, 0.05)).passes() == []

    def test_the_defensive_action_goes_with_the_pass(self):
        """A pair across kits normally leaves an interception behind it.

        Not here. The objection is not that the pass was a poor one, it is that
        the two touches are not about the same ball — and if they are not, then
        nobody intercepted anything either. Dropping the pass and keeping the
        turnover would turn every detector slip into a phantom tackle, which is
        the more expensive half of the mistake.
        """
        log = derive(
            [
                touch(0.0, 1, TEAM_A, xy_px=(0.0, 0.0)),
                touch(0.05, 9, TEAM_B, xy_px=(300.0, 0.0)),
            ]
        )
        assert log.events == []

    def test_zero_turns_the_cap_off(self):
        assert (
            len(
                derive(
                    self._pair(300.0, 0.05), thresholds=EventThresholds(max_pass_speed_ph_s=0.0)
                ).passes()
            )
            == 1
        )


class TestOneClaimPerTransfer:
    """One kick, claimed once.

    A single contact in traffic is detected several times over: the ball is
    seen, then filled in, then seen again, and the nearest player differs each
    time. Every one of those detections pairs with its neighbour and claims a
    pass, so one transfer arrives as a little burst of them — on the footage
    this was tuned against, bursts inside a fifth of a second moving the ball
    less than two player heights.

    Identity cannot help here, which is why this is a separate rule rather than
    more work for `pitchiq/identity.py`. The fragments of one contact are exactly
    the ones the clusterer also splits, so they sit in different clusters and
    asking who they are returns different answers. Time and place need no such
    answer.
    """

    def _burst(self, first_conf=0.3):
        """Three touches down one line, close enough to be one contact.

        A hundred pixels a step is two and three quarter player heights: over
        the length floor, under the transfer radius, and spread over three
        tenths of a second, so each pair on its own is a believable little
        pass. Only their nearness to each other says otherwise.
        """
        return [
            touch(0.0, 1, TEAM_A, xy_px=(0.0, 0.0), confidence=first_conf),
            touch(0.3, 2, TEAM_A, xy_px=(100.0, 0.0)),
            touch(0.6, 3, TEAM_A, xy_px=(200.0, 0.0)),
        ]

    def test_a_burst_collapses_to_one_claim(self):
        assert len(derive(self._burst()).passes()) == 1

    def test_the_survivor_is_the_surest_claim_not_the_first(self):
        """Same rule `pitchiq/touches.py` uses a layer down, for the same reason.

        Within a burst, the detection the ball was actually seen on is the one
        worth keeping, and confidence is what carries that. Here the first
        touch is the weak one, so the claim starting from the second survives.
        """
        kept = derive(self._burst()).passes()[0]
        assert kept.timestamp_s == pytest.approx(0.3)

    def test_claims_far_enough_apart_are_both_kept(self):
        """The rule must not swallow a genuine exchange of passes."""
        touches = [
            touch(0.0, 1, TEAM_A, xy_px=(0.0, 0.0)),
            touch(0.8, 2, TEAM_A, xy_px=(250.0, 0.0)),
            touch(1.6, 3, TEAM_A, xy_px=(500.0, 0.0)),
        ]
        assert len(derive(touches).passes()) == 2

    def test_zero_turns_the_collapse_off(self):
        assert (
            len(derive(self._burst(), thresholds=EventThresholds(same_transfer_s=0.0)).passes())
            == 2
        )
        assert (
            len(derive(self._burst(), thresholds=EventThresholds(same_transfer_ph=0.0)).passes())
            == 2
        )

    def test_a_rapid_one_two_is_merged_and_that_is_a_known_cost(self):
        """Two real passes, lost to the rule that removes the invented ones.

        A wall pass played and returned inside three tenths of a second, over
        ground a player could cover, is not distinguishable here from one
        contact detected twice. At this spacing the band between "too close
        together to be separate" and "too fast to be a ball at all" is only
        about five player heights wide, and a genuine one-two fits inside it.

        On the footage the two rules were tuned against the trade was worth
        taking: the collapse removed five invented passes and cost none of the
        eight a human marked up, the closest pair of which were nine tenths of
        a second apart. This test is here so the cost stays visible if that
        ever stops being true.
        """
        one_two = [
            touch(0.0, 7, TEAM_A, xy_px=(0.0, 0.0)),
            touch(0.3, 8, TEAM_A, xy_px=(100.0, 0.0)),
            touch(0.6, 7, TEAM_A, xy_px=(10.0, 0.0)),
        ]
        assert len(derive(one_two).passes()) == 1
