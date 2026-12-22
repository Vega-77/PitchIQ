"""Team identification and possession.

Both work in pixel space, so unlike the movement metrics they can run on the
footage available today. The tests build synthetic shirts and synthetic
possession so the right answer is known by construction — on real video nobody
can say what the true possession split was to the second.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from pitchiq.phases import DeadSpan, PhaseTable
from pitchiq.possession import (
    FrameState,
    frame_holder,
    median_player_height,
    summarise_possession,
)
from pitchiq.teams import (
    TEAM_A,
    TEAM_B,
    UNKNOWN,
    assign_teams,
    kit_sample,
    separation,
    shirt_colour,
    surround_lightness,
    torso_patch,
)

FPS = 25.0


# ---------------------------------------------------------------------------
# Synthetic players
# ---------------------------------------------------------------------------


def player_frame(colours, box_h=120, box_w=44, gap=90, grass=(60, 110, 55)):
    """An image of players in the given BGR shirt colours, standing on grass.

    Each figure has a dark head, a coloured shirt and pale shorts, so a naive
    average over the whole box lands somewhere between all three — which is
    exactly why the code samples only the torso band.
    """
    width = gap * len(colours) + 80
    frame = np.full((300, width, 3), grass, dtype=np.uint8)
    boxes = []

    for i, colour in enumerate(colours):
        x1 = 40 + i * gap
        y1 = 90
        x2, y2 = x1 + box_w, y1 + box_h

        head_h = int(box_h * 0.2)
        torso_bottom = y1 + int(box_h * 0.58)

        frame[y1 : y1 + head_h, x1:x2] = (45, 45, 45)
        frame[y1 + head_h : torso_bottom, x1:x2] = colour
        frame[torso_bottom:y2, x1:x2] = (225, 225, 225)

        boxes.append((i, (x1, y1, x2, y2)))

    return frame, boxes


RED = (40, 40, 200)
YELLOW = (40, 210, 230)
GREEN_KEEPER = (60, 200, 90)

# The fixture that broke the chroma-only split: both kits are achromatic, so a
# and b carry no information about which is which, and only lightness does.
DARK_KIT = (35, 35, 35)
WHITE_KIT = (235, 235, 235)


class TestTorsoSampling:
    def test_crops_inside_the_box(self):
        frame, boxes = player_frame([RED])
        patch = torso_patch(frame, boxes[0][1])

        assert patch is not None
        assert patch.size > 0

    def test_ignores_head_shorts_and_grass(self):
        """A whole-box average would be badly contaminated; the torso median
        should land on the shirt itself."""
        frame, boxes = player_frame([RED])
        patch = torso_patch(frame, boxes[0][1])

        median = np.median(patch.reshape(-1, 3), axis=0)
        assert median == pytest.approx(np.array(RED), abs=12)

    def test_rejects_a_box_too_small_to_read(self):
        frame, _ = player_frame([RED])
        assert torso_patch(frame, (10, 10, 12, 13)) is None


class TestTeamAssignment:
    def build(self, colours, repeats=6):
        samples = {}
        for _ in range(repeats):
            frame, boxes = player_frame(colours)
            for track_id, xyxy in boxes:
                colour = shirt_colour(frame, xyxy)
                if colour is not None:
                    samples.setdefault(track_id, []).append(colour)
        return samples

    def test_splits_two_clearly_different_kits(self):
        samples = self.build([RED, RED, RED, YELLOW, YELLOW, YELLOW])
        assignment = assign_teams(samples)

        teams = [assignment.team_of(i) for i in range(6)]
        assert len(set(teams[:3])) == 1, 'the three red shirts should agree'
        assert len(set(teams[3:])) == 1, 'the three yellow shirts should agree'
        assert teams[0] != teams[3], 'the two kits should not share a team'

    def test_reports_confidence(self):
        samples = self.build([RED, RED, YELLOW, YELLOW])
        assignment = assign_teams(samples)

        assert all(assignment.confidence[i] > 0.3 for i in range(4))

    def test_flags_an_odd_kit_as_unknown(self):
        # A keeper in a third colour should not be forced into either team.
        samples = self.build([RED, RED, RED, YELLOW, YELLOW, YELLOW, GREEN_KEEPER])
        assignment = assign_teams(samples, outlier_ratio=0.35)

        assert assignment.team_of(6) == UNKNOWN

    def test_needs_at_least_two_tracks(self):
        assert assign_teams({}).by_track == {}
        assert assign_teams({1: [np.array([50.0, 10.0, 10.0])]}).by_track == {}

    def test_separation_is_large_for_distinct_kits(self):
        wide = assign_teams(self.build([RED, RED, YELLOW, YELLOW]))
        assert separation(wide) > 25

    def test_separation_is_small_for_similar_kits(self):
        """Two near-identical kits should be reported as barely separated, so a
        caller can distrust the team stats rather than believe them."""
        near = assign_teams(
            self.build([(40, 40, 200), (40, 40, 200), (55, 55, 195), (55, 55, 195)])
        )
        assert separation(near) < 12

    def test_swap_exchanges_the_labels(self):
        assignment = assign_teams(self.build([RED, RED, YELLOW, YELLOW]))
        before = assignment.team_of(0)
        assignment.swap()

        assert assignment.team_of(0) != before

    def test_a_single_bad_frame_does_not_flip_a_track(self):
        # Five good red samples and one yellow-looking outlier.
        samples = self.build([RED, RED, YELLOW, YELLOW])
        samples[0].append(np.array([200.0, 120.0, 190.0]))

        assignment = assign_teams(samples)
        assert assignment.team_of(0) == assignment.team_of(1)


class TestSurroundLightness:
    """The grass reference, which is what makes lightness usable at all."""

    def test_reads_the_turf_and_not_the_shirt(self):
        frame, boxes = player_frame([WHITE_KIT])
        grass_l = surround_lightness(frame, boxes[0][1])

        # Grass at (60, 110, 55) is L 106 in Lab; the shirt is 237. Landing on
        # the grass is the entire point, so the tolerance is tight.
        assert grass_l == pytest.approx(106, abs=6)

    def test_a_neighbour_does_not_contaminate_it(self):
        """The strips are a fraction of the box width for this reason: at the
        default spacing they must stay on grass rather than reach the next
        player, whose shirt would be read as the ground."""
        frame, boxes = player_frame([WHITE_KIT, DARK_KIT, WHITE_KIT])
        middle = surround_lightness(frame, boxes[1][1])

        assert middle == pytest.approx(106, abs=8)

    def test_none_when_there_is_no_turf_either_side(self):
        frame, _ = player_frame([RED])
        h, w = frame.shape[:2]
        assert surround_lightness(frame, (0, 90, w, 210)) is None

    def test_none_for_a_box_too_small_to_read(self):
        frame, _ = player_frame([RED])
        assert surround_lightness(frame, (10, 10, 12, 13)) is None


class TestKitAxis:
    """Which feature the split is made on, and why it is not a fixed choice."""

    def build(self, colours, repeats=6, grass=(60, 110, 55), shade=1.0):
        samples = {}
        for _ in range(repeats):
            frame, boxes = player_frame(colours, grass=grass)
            if shade != 1.0:
                frame = (frame.astype(np.float32) * shade).astype(np.uint8)
            for track_id, xyxy in boxes:
                sample = kit_sample(frame, xyxy)
                if sample is not None:
                    samples.setdefault(track_id, []).append(sample)
        return samples

    def test_chroma_still_wins_where_chroma_works(self):
        """The regression that matters most. Red against yellow is what this
        module was built for, and the new axis must not take that fixture."""
        assignment = assign_teams(self.build([RED, RED, YELLOW, YELLOW]))

        assert assignment.axis == 'chroma'
        assert assignment.team_of(0) == assignment.team_of(1)
        assert assignment.team_of(0) != assignment.team_of(2)

    def test_three_number_samples_leave_the_axis_at_chroma(self):
        """Callers that never collected a grass reference are unaffected."""
        samples = {}
        frame, boxes = player_frame([RED, RED, YELLOW, YELLOW])
        for track_id, xyxy in boxes:
            samples[track_id] = [shirt_colour(frame, xyxy)]

        assert assign_teams(samples).axis == 'chroma'

    def test_a_dark_kit_and_a_white_one_are_told_apart(self):
        """Chroma cannot do this: both kits sit on neutral (128, 128), so the
        a and b channels hold nothing at all to split on."""
        assignment = assign_teams(self.build([DARK_KIT, DARK_KIT, WHITE_KIT, WHITE_KIT]))

        assert assignment.axis == 'grass-relative lightness'
        assert assignment.team_of(0) == assignment.team_of(1)
        assert assignment.team_of(2) == assignment.team_of(3)
        assert assignment.team_of(0) != assignment.team_of(2)

    def test_the_same_kit_survives_shade(self):
        """The claim the grass reference exists to make. Two dark shirts in
        shadow and two in sun are one team, because the turf beside each one
        darkened with it — where raw lightness would split sun from shade."""
        lit = self.build([DARK_KIT, WHITE_KIT])
        shaded = self.build([DARK_KIT, WHITE_KIT], shade=0.45)
        samples = {0: lit[0], 1: lit[1], 2: shaded[0], 3: shaded[1]}

        assignment = assign_teams(samples)

        assert assignment.team_of(0) == assignment.team_of(2), 'dark kit, two lights'
        assert assignment.team_of(1) == assignment.team_of(3), 'white kit, two lights'
        assert assignment.team_of(0) != assignment.team_of(1)

    def test_a_sunlit_tail_does_not_hand_the_shaded_white_shirts_to_black(self):
        """A sunny minute: the white kit is a few long tracks in shade and many
        short ones in sun. Unweighted, the sunlit scraps pull the white centre so
        far that the shaded whites fall on the black side; told how long each
        track is, the split sees it is lopsided and refits on the frames."""

        def sample(rel, lightness):
            return [np.array([lightness, 128.0, 128.0, rel])]

        samples, frames = {}, {}
        dark = range(0, 10)
        shaded = range(10, 16)
        sunlit = range(16, 40)
        for t, rel in zip(dark, np.linspace(-75, -45, 10)):
            samples[t], frames[t] = sample(rel, 40), 300
        for t, rel in zip(shaded, np.linspace(-20, 5, 6)):
            samples[t], frames[t] = sample(rel, 150), 300
        for t, rel in zip(sunlit, np.linspace(0, 90, 24)):
            samples[t], frames[t] = sample(rel, 240), 20

        before = assign_teams(samples)
        assert before.team_of(15) == before.team_of(0), 'the fixture should fail unweighted'

        after = assign_teams(samples, weights=frames)
        black = after.team_of(0)
        assert all(after.team_of(t) == black for t in dark)
        assert all(after.team_of(t) not in (black, UNKNOWN) for t in shaded)
        assert after.team_of(16) == after.team_of(15)

    def test_a_balanced_split_ignores_the_weights(self):
        """The dev window splits 45/55 by frames; weights must not touch it."""
        samples = self.build([DARK_KIT] * 5 + [WHITE_KIT] * 5)
        frames = {t: 100.0 + 10 * t for t in samples}

        plain = assign_teams(samples)
        weighted = assign_teams(samples, weights=frames)

        assert all(plain.team_of(t) == weighted.team_of(t) for t in samples)

    def test_the_axis_is_dropped_when_too_few_tracks_carry_it(self):
        """A quarter of the pitch missing is too much: centres fitted on what
        is left are not the pitch, so the axis is not offered at all."""
        samples = self.build([RED, RED, YELLOW, YELLOW])
        for sample in samples[0]:
            sample[3] = np.nan

        assert assign_teams(samples).axis == 'chroma'

    def test_one_track_without_a_reading_does_not_veto_the_axis(self):
        """The rule that cost the fix its first run on real footage. Across
        hundreds of tracks some detection is always at the frame edge with no
        turf beside it, so demanding every track carry the axis meant never
        using it. That track goes UNKNOWN; the rest are still split."""
        colours = [DARK_KIT] * 10 + [WHITE_KIT] * 10
        samples = self.build(colours, repeats=2)
        for sample in samples[0]:
            sample[3] = np.nan

        assignment = assign_teams(samples)

        assert assignment.axis == 'grass-relative lightness'
        assert assignment.team_of(0) == UNKNOWN
        assert assignment.team_of(1) != UNKNOWN
        assert assignment.team_of(1) != assignment.team_of(11)

    def test_a_single_missing_reading_does_not_cost_the_track_its_axis(self):
        """One detection at the frame edge is not the whole track."""
        samples = self.build([DARK_KIT, DARK_KIT, WHITE_KIT, WHITE_KIT])
        samples[0][0][3] = np.nan

        assert assign_teams(samples).axis == 'grass-relative lightness'

    def test_a_tight_clump_does_not_take_the_split_from_the_pitch(self):
        """The failure that survived the first fix, in miniature.

        On the real footage chroma scored 2.19 against grass-relative
        lightness's 1.87 -- and won with 81 tracks against 608, a tight knot of
        orange from the turf's line paint. The higher score was measuring how
        neatly it had cut a corner off, not how well it had divided a pitch.
        Two teams are two halves, so a candidate that leaves one side barely
        populated does not get the split however tight that side is.
        """
        assignment = assign_teams(self.build([DARK_KIT] * 9 + [WHITE_KIT] * 9 + [YELLOW] * 2))

        assert assignment.axis == 'grass-relative lightness'

    def test_a_lopsided_split_still_wins_if_it_is_the_only_one(self):
        """The gate ranks candidates; it does not veto the last one standing.
        Ten in one kit and one keeper is a real thing to see on a pitch, and
        answering UNKNOWN for all eleven would be worse than answering.
        """
        assignment = assign_teams(self.build([RED] * 10 + [GREEN_KEEPER]))

        assert assignment.team_of(0) == assignment.team_of(9)
        assert assignment.team_of(10) != assignment.team_of(0)

    def test_score_separates_a_real_split_from_a_split_grey_cloud(self):
        """The number `separation` alone could not give. Two kits that differ
        only in noise must score low even though their centres are some
        distance apart, because the clusters are as wide as the gap."""
        real = assign_teams(self.build([RED, RED, YELLOW, YELLOW]))
        near = assign_teams(
            self.build([(40, 40, 200), (40, 40, 200), (55, 55, 195), (55, 55, 195)])
        )

        assert real.score > near.score

    def test_separation_reports_the_axis_it_split_on(self):
        assignment = assign_teams(self.build([DARK_KIT, DARK_KIT, WHITE_KIT, WHITE_KIT]))

        # Chroma between two neutral kits is nothing; the axis that did the
        # work is worth a hundred and more.
        assert separation(assignment) > 100

    def test_swap_does_not_disturb_the_axis(self):
        assignment = assign_teams(self.build([DARK_KIT, DARK_KIT, WHITE_KIT, WHITE_KIT]))
        axis, score, gap = assignment.axis, assignment.score, assignment.gap
        assignment.swap()

        assert (assignment.axis, assignment.score, assignment.gap) == (axis, score, gap)


class TestTrainingBibs:
    """A team in navy bibs over white shirts, against a black kit.

    On lightness alone a bib sits between the kits and mostly lands with black:
    on the dev clips bib tracks read -62..-33 against the grass, the black kit
    -97..-39. Its tint says otherwise -- the black kit reads b* about +7 under a
    grass cast, white shirts and navy bibs about -2 -- and the refit reads both.

    The fixture is the real thing: every track's median kit sample from the two
    labelled clips, with its length in frames and what the labels say it is,
    unlabelled tracks (a coach, the bench, the crowd's edge) included.
    """

    DATA = json.loads((Path(__file__).parent / 'data' / 'training_bibs.json').read_text())

    @staticmethod
    def shares(rows, assignment):
        """Frame-weighted share of each kind on its own team's side."""
        black = max(
            (TEAM_A, TEAM_B),
            key=lambda t: sum(
                r[4] for i, r in enumerate(rows) if r[5] == 'a' and assignment.team_of(i) == t
            ),
        )
        white = TEAM_B if black == TEAM_A else TEAM_A
        out = {}
        for kind, want in (('a', black), ('w', white), ('bib', white)):
            total = sum(r[4] for r in rows if r[5] == kind)
            out[kind] = (
                sum(
                    r[4]
                    for i, r in enumerate(rows)
                    if r[5] == kind and assignment.team_of(i) == want
                )
                / total
            )
        return out

    def split(self, tag):
        rows = self.DATA[tag]
        samples = {
            i: [np.array([np.nan if v is None else v for v in r[:4]])] for i, r in enumerate(rows)
        }
        return rows, assign_teams(samples, weights={i: r[4] for i, r in enumerate(rows)})

    @pytest.mark.parametrize('tag', ['fm01', 'fr00'])
    def test_lightness_alone_hands_most_bibs_to_black(self, tag, monkeypatch):
        """The fixture fails without the tint, or the next test proves nothing.
        Lightness split by tracks, that is: split by frames it already hands fr00's
        bibs to white (0.84), though fm01 stays near a coin toss (0.60)."""
        from pitchiq import teams

        monkeypatch.setattr(teams, '_discriminant_refit', lambda *a: None)
        monkeypatch.setattr(
            teams, '_weighted_two_means', lambda samples, weights: teams._kmeans_two(samples)
        )
        rows, assignment = self.split(tag)
        assert self.shares(rows, assignment)['bib'] < 0.5

    @pytest.mark.parametrize('tag, bibs', [('fm01', 0.7), ('fr00', 0.75)])
    def test_bibs_go_with_their_team_and_nobody_else_moves(self, tag, bibs, monkeypatch):
        rows, assignment = self.split(tag)
        after = self.shares(rows, assignment)
        from pitchiq import teams

        monkeypatch.setattr(teams, '_discriminant_refit', lambda *a: None)
        before = self.shares(*self.split(tag))

        assert assignment.projection is not None
        assert after['bib'] >= bibs
        assert after['a'] >= before['a'] - 0.01
        assert after['w'] >= before['w'] - 0.01

    def test_lean_agrees_with_the_split(self):
        rows, assignment = self.split('fr00')
        for i, r in enumerate(rows):
            team = assignment.team_of(i)
            if r[5] == 'bib' and team != UNKNOWN:
                lean = assignment.lean(np.array([[np.nan if v is None else v for v in r[:4]]]))[0]
                assert (lean > 0) == (team == TEAM_B)

    def test_without_a_tint_difference_the_split_is_lightness(self):
        """Two plain kits whose tints differ by a unit of noise: the refit has
        nothing to add, and lightness keeps the split."""
        samples, frames = {}, {}
        for t, rel in enumerate(list(np.linspace(-97, -50, 8)) + list(np.linspace(10, 110, 8))):
            samples[t] = [np.array([100.0 + rel, 128.0, 128.0 + (t % 3) - 1, rel])]
            frames[t] = 300.0
        assignment = assign_teams(samples, weights=frames)

        assert assignment.axis == 'grass-relative lightness'
        assert len({assignment.team_of(t) for t in range(8)}) == 1
        assert len({assignment.team_of(t) for t in range(8, 16)} - {UNKNOWN}) == 1
        assert assignment.team_of(0) != assignment.team_of(8)
        if assignment.projection is not None:
            assert abs(assignment.projection[2]) < 1.0  # tint never outweighs lightness


# ---------------------------------------------------------------------------
# Possession
# ---------------------------------------------------------------------------


def boxes_at(positions, height=100, width=40):
    """Detection boxes standing at the given ground points."""
    out = []
    for track_id, (x, y) in positions.items():
        out.append((track_id, (x - width / 2, y - height, x + width / 2, y)))
    return out


class TestFrameHolder:
    def test_picks_the_nearest_player(self):
        boxes = boxes_at({1: (100, 400), 2: (300, 400)})
        holder, team, distance = frame_holder((110, 400), boxes, lambda t: TEAM_A)

        assert holder == 1
        assert distance == pytest.approx(10, abs=1)

    def test_nobody_has_a_ball_that_is_far_away(self):
        boxes = boxes_at({1: (100, 400)})
        holder, team, _ = frame_holder((900, 400), boxes, lambda t: TEAM_A)

        assert holder is None
        assert team == UNKNOWN

    def test_radius_scales_with_zoom(self):
        """A fixed pixel gap must mean different things at different zooms.

        At 1.0 player-heights the radius is 60px for a 60px player and 200px
        for a 200px one, so 150px sits either side of the line — which is the
        whole point of scaling by player height instead of using a constant.
        """
        ball = (100 + 150, 400)

        zoomed_out = boxes_at({1: (100, 400)}, height=60)
        zoomed_in = boxes_at({1: (100, 400)}, height=200)

        out_holder, _, _ = frame_holder(ball, zoomed_out, lambda t: TEAM_A)
        in_holder, _, _ = frame_holder(ball, zoomed_in, lambda t: TEAM_A)

        assert out_holder is None, '150px is far when players are 60px tall'
        assert in_holder == 1, '150px is close when players are 200px tall'

    def test_handles_a_missing_ball(self):
        holder, team, _ = frame_holder(None, boxes_at({1: (100, 400)}), lambda t: TEAM_A)
        assert holder is None

    def test_handles_no_players(self):
        holder, team, _ = frame_holder((100, 400), [], lambda t: TEAM_A)
        assert holder is None

    def test_median_height_ignores_junk(self):
        boxes = [(1, (0, 0, 10, 100)), (2, (0, 0, 10, 110)), (3, (0, 0, 10, 0))]
        assert median_player_height(boxes) == pytest.approx(105, abs=1)


class TestClearHolderMargin:
    """Nearest-by-a-hair is a coin toss, and coin tosses follow the headcount."""

    KITS = {1: TEAM_A, 2: TEAM_B}

    def test_two_opponents_equally_close_is_nobody_s_ball(self):
        boxes = boxes_at({1: (100, 400), 2: (120, 400)})

        holder, team, _ = frame_holder(
            (110, 400),
            boxes,
            self.KITS.get,
            margin_player_heights=0.5,
        )

        assert holder is None
        assert team == UNKNOWN

    def test_a_player_plainly_closer_still_gets_the_credit(self):
        boxes = boxes_at({1: (100, 400), 2: (250, 400)})

        holder, team, _ = frame_holder(
            (105, 400),
            boxes,
            self.KITS.get,
            margin_player_heights=0.5,
        )

        assert holder == 1
        assert team == TEAM_A

    def test_teammates_crowding_the_ball_are_not_competition(self):
        """Two of ours over the ball says nothing about who has possession."""
        boxes = boxes_at({1: (100, 400), 2: (115, 400)})

        holder, team, _ = frame_holder(
            (105, 400),
            boxes,
            lambda t: TEAM_A,
            margin_player_heights=1.0,
        )

        assert holder == 1
        assert team == TEAM_A

    def test_the_margin_is_on_by_default(self):
        """The old behaviour is still reachable, and is no longer the default."""
        boxes = boxes_at({1: (100, 400), 2: (120, 400)})

        holder, team, _ = frame_holder((110, 400), boxes, self.KITS.get)
        assert holder is None
        assert team == UNKNOWN

        holder, team, _ = frame_holder(
            (110, 400),
            boxes,
            self.KITS.get,
            margin_player_heights=0.0,
        )
        assert holder == 1
        assert team == TEAM_A


class TestLocalScale:
    def test_a_figure_near_the_camera_widens_the_radius_for_everyone(self):
        """One large figure elsewhere in frame should not decide what counts as
        close to a ball at the far end of the pitch."""
        boxes = boxes_at({1: (100, 400), 2: (160, 400)}, height=60)
        boxes += boxes_at({3: (2000, 900), 4: (2100, 900)}, height=600)
        ball = (400, 400)

        holder, _, _ = frame_holder(ball, boxes, lambda t: TEAM_A)
        assert holder == 2, 'the frame median was set by the near-camera pair'

        holder, _, _ = frame_holder(
            ball,
            boxes,
            lambda t: TEAM_A,
            scale_players=3,
        )
        assert holder is None, '240px is far when the players there are 60px tall'


class TestExcludingNonPlayers:
    """A referee trailing play is regularly the closest figure to the ball."""

    def test_the_nearest_figure_can_be_ignored(self):
        boxes = boxes_at({1: (105, 400), 2: (140, 400)})

        holder, _, _ = frame_holder((100, 400), boxes, lambda t: TEAM_A)
        assert holder == 1, 'nearest wins when everybody counts'

        holder, _, _ = frame_holder(
            (100, 400),
            boxes,
            lambda t: TEAM_A,
            is_player=lambda t: t != 1,
        )
        assert holder == 2, 'and the next nearest wins when they do not'

    def test_non_players_do_not_set_the_scale(self):
        """The radius is measured in player heights, so a row of small figures
        on a distant touchline quietly shrinks it for everyone."""
        boxes = boxes_at({1: (100, 400)}, height=200)
        boxes += boxes_at({2: (900, 100), 3: (950, 100)}, height=20)
        ball = (100 + 150, 400)

        holder, _, _ = frame_holder(ball, boxes, lambda t: TEAM_A)
        assert holder is None, 'the tiny figures dragged the median down'

        holder, _, _ = frame_holder(
            ball,
            boxes,
            lambda t: TEAM_A,
            is_player=lambda t: t == 1,
        )
        assert holder == 1

    def test_excluding_everybody_is_not_a_crash(self):
        holder, team, _ = frame_holder(
            (100, 400),
            boxes_at({1: (100, 400)}),
            lambda t: TEAM_A,
            is_player=lambda t: False,
        )
        assert holder is None
        assert team == UNKNOWN


def states(sequence, fps=FPS, ball_seen=True):
    """Build per-frame states from a list of team labels."""
    return [
        FrameState(
            timestamp_s=i / fps, holder_track=None, team=team, distance_px=0.0, ball_seen=ball_seen
        )
        for i, team in enumerate(sequence)
    ]


class TestSummary:
    def test_splits_time_between_the_teams(self):
        # 4 seconds A, then 2 seconds B.
        sequence = [TEAM_A] * int(4 * FPS) + [TEAM_B] * int(2 * FPS)
        summary = summarise_possession(states(sequence))

        assert summary.share(TEAM_A) == pytest.approx(2 / 3, abs=0.05)
        assert summary.share(TEAM_B) == pytest.approx(1 / 3, abs=0.05)

    def test_a_run_nobody_held_the_ball_in_has_no_share_not_nought(self):
        """0.0 for both would print as 0% / 0%, and the merge would weight that into the
        match; with no live time there is nothing to share."""
        summary = summarise_possession(states([UNKNOWN] * int(4 * FPS)))
        assert summary.live_s == 0
        assert summary.share(TEAM_A) is None
        assert summary.share(TEAM_B) is None
        assert summary.summary_line() == 'no possession established'

    def test_counts_turnovers(self):
        sequence = [TEAM_A] * int(2 * FPS) + [TEAM_B] * int(2 * FPS) + [TEAM_A] * int(2 * FPS)
        assert summarise_possession(states(sequence)).turnovers == 2

    def test_ignores_flicker(self):
        """Two opponents contesting the ball swap nearest-player constantly;
        counting that raw would report several turnovers a second."""
        sequence = []
        for i in range(int(6 * FPS)):
            sequence.append(TEAM_A if (i // 2) % 2 == 0 else TEAM_B)

        summary = summarise_possession(states(sequence))
        assert summary.turnovers == 0, 'rapid alternation is not a turnover'

    def test_a_brief_touch_does_not_break_a_spell(self):
        # A long A spell with a three-frame B deflection in the middle.
        sequence = [TEAM_A] * int(3 * FPS) + [TEAM_B] * 3 + [TEAM_A] * int(3 * FPS)
        summary = summarise_possession(states(sequence))

        assert summary.turnovers == 0
        assert summary.share(TEAM_A) > 0.95


class TestDeadBall:
    """A player standing over the ball waiting to take a throw-in is a very
    clear holder, and every possession figure counted him as one."""

    def phases(self, start_s, end_s):
        return PhaseTable(spans=[DeadSpan(start_s, end_s, 'out_of_bounds', 'throw_in')])

    def test_stoppages_leave_the_possession_split(self):
        # 4s of A, then 4s where A is standing over the ball out of play.
        sequence = [TEAM_A] * int(8 * FPS)

        without = summarise_possession(states(sequence))
        with_log = summarise_possession(states(sequence), phases=self.phases(4.0, 8.0))

        assert without.dead_ball_s == 0.0
        assert with_log.dead_ball_s == pytest.approx(4.0, abs=0.2)
        assert with_log.live_s == pytest.approx(without.live_s - 4.0, abs=0.2)

    def test_the_split_itself_is_unchanged_when_both_teams_lose_the_same_time(self):
        sequence = [TEAM_A] * int(4 * FPS) + [TEAM_B] * int(4 * FPS)
        summary = summarise_possession(states(sequence), phases=self.phases(3.5, 4.5))

        assert summary.share(TEAM_A) == pytest.approx(0.5, abs=0.05)

    def test_a_dead_stretch_does_not_count_as_a_turnover(self):
        sequence = [TEAM_A] * int(3 * FPS) + [TEAM_A] * int(2 * FPS) + [TEAM_B] * int(3 * FPS)
        summary = summarise_possession(states(sequence), phases=self.phases(3.0, 5.0))

        assert summary.turnovers == 1, 'A to B, through a stoppage'

    def test_no_log_means_no_dead_time_recorded(self):
        """Zero because nobody told us, which the report has to say elsewhere."""
        summary = summarise_possession(states([TEAM_A] * int(4 * FPS)))
        assert summary.dead_ball_s == 0.0

    def test_dead_time_is_not_eroded_by_the_smoothing(self):
        """The log is a fact, not a noisy per-frame estimate.

        Labels go on after the mode filter, so the whole span survives. Applied
        before it, a busy passage either side votes the edges away and a
        two-second stoppage arrives as a second and a half.
        """
        sequence = [TEAM_A] * int(8 * FPS)
        summary = summarise_possession(states(sequence), phases=self.phases(3.0, 5.0))

        assert summary.dead_ball_s == pytest.approx(2.0, abs=0.15)


class TestBallMissing:
    """`no_ball_s` used to be span minus the other two, which the spells tile
    completely — so it was identically zero and looked fine forever."""

    def test_counts_the_time_with_no_ball_in_frame(self):
        seen = states([UNKNOWN] * int(2 * FPS))
        unseen = states([UNKNOWN] * int(2 * FPS), ball_seen=False)
        for i, state in enumerate(unseen):
            unseen[i] = FrameState(
                timestamp_s=2.0 + i / FPS,
                holder_track=None,
                team=UNKNOWN,
                distance_px=None,
                ball_seen=False,
            )

        summary = summarise_possession(seen + unseen)
        assert summary.no_ball_s == pytest.approx(2.0, abs=0.15)

    def test_is_zero_when_the_ball_was_always_there(self):
        assert summarise_possession(states([TEAM_A] * int(4 * FPS))).no_ball_s == 0.0

    def test_is_a_slice_of_contested_not_a_bucket_beside_it(self):
        """Documented as a diagnostic. If it ever starts double-counting, the
        three numbers stop summing to the window and nobody notices."""
        unseen = [
            FrameState(
                timestamp_s=i / FPS,
                holder_track=None,
                team=UNKNOWN,
                distance_px=None,
                ball_seen=False,
            )
            for i in range(int(3 * FPS))
        ]
        summary = summarise_possession(unseen)

        assert summary.no_ball_s > 0
        assert summary.contested_s >= summary.no_ball_s

    def test_a_real_change_still_registers(self):
        sequence = [TEAM_A] * int(3 * FPS) + [TEAM_B] * int(3 * FPS)
        assert summarise_possession(states(sequence)).turnovers == 1

    def test_contested_time_is_excluded_from_the_share(self):
        sequence = [TEAM_A] * int(3 * FPS) + [UNKNOWN] * int(3 * FPS) + [TEAM_B] * int(3 * FPS)
        summary = summarise_possession(states(sequence))

        assert summary.contested_s == pytest.approx(3, abs=0.3)
        # Shares are of contested-free time, so an even split stays even.
        assert summary.share(TEAM_A) == pytest.approx(0.5, abs=0.05)

    def test_empty_input(self):
        assert summarise_possession([]).live_s == 0
        assert summarise_possession(states([TEAM_A])).live_s == 0

    def test_summary_line_reads_sensibly(self):
        sequence = [TEAM_A] * int(6 * FPS) + [TEAM_B] * int(2 * FPS)
        line = summarise_possession(states(sequence)).summary_line('SB', 'Linden')

        assert 'SB 75%' in line
        assert 'Linden 25%' in line
