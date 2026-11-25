"""Where on the pitch something happened.

Pure geometry over `Pitch`, in metres: thirds, channels and the zone grid,
penalty and goal areas, distance and angle to goal, the ball crossing the goal
line or leaving play, and progressive passes, switches and crosses.
`attacking_end` (or `end`, or `defending_end`) is a required argument throughout
and never defaulted, because getting the end wrong does not raise: it silently
turns a defensive clearance into a final-third entry.

Needs a calibration upstream. Offside is deliberately absent: it needs every
defender's exact position at the moment of release, and neither is available;
it stays human-tagged.

Design notes, measurements and history: `docs/design/zones.md`.
"""

from __future__ import annotations

import math

# The marking constants are deliberately not imported here. Every box question
# below asks the `Pitch` it was handed instead, so a field whose penalty area
# was measured at 15m gets its zones drawn on the paint that is actually there
# rather than on the paint the Laws would have preferred.
from .pitch import Pitch

DEFENSIVE_THIRD = 'defensive'
MIDDLE_THIRD = 'middle'
ATTACKING_THIRD = 'attacking'

# A progressive pass, as Opta defines it (the owner's D2): played in the attacking two
# thirds, it ends at least this much closer to the centre of the goal than it started.
# One published rule, so a coach can set our number beside a broadcast graphic. It
# replaced banded 30/15/10 m gains on 24 Nov 2026.
PROGRESSIVE_CLOSER_SHARE = 0.25

# A switch of play: a ball moved across at least this share of the pitch's width
# (StatsBomb; the owner's D9). Our pitches are 55-68 m wide, so a fixed 40 m was
# 59-73% of them.
SWITCH_WIDTH_SHARE = 0.5

# How many defenders make a defensive line. Four matches the usual back four; a
# side playing three at the back will read a metre or two deeper than it is.
DEFENSIVE_LINE_PLAYERS = 4


def _check_end(end: str) -> str:
    if end not in ('left', 'right'):
        raise ValueError(f"end must be 'left' or 'right', got {end!r}")
    return end


# ---------------------------------------------------------------- thirds


def third_boundaries(pitch: Pitch) -> tuple[float, float]:
    """The two x values dividing the pitch into thirds."""
    return (pitch.length_m / 3.0, pitch.length_m * 2.0 / 3.0)


def third(pitch: Pitch, x_m: float, attacking_end: str) -> str:
    """Which third of the pitch, named from the attacking team's point of view.

    A point exactly on a boundary resolves to the further-forward third, so the
    three bands partition the pitch rather than overlapping at their edges.
    """
    _check_end(attacking_end)
    first, second = third_boundaries(pitch)

    # Measure along the direction of attack, so the naming is the same whichever
    # goal the team is playing towards.
    forward = x_m if attacking_end == 'right' else pitch.length_m - x_m

    if forward >= second:
        return ATTACKING_THIRD
    if forward >= first:
        return MIDDLE_THIRD
    return DEFENSIVE_THIRD


def in_final_third(pitch: Pitch, x_m: float, attacking_end: str) -> bool:
    """True if `x_m` is in the third nearest the goal being attacked."""
    return third(pitch, x_m, attacking_end) == ATTACKING_THIRD


# ---------------------------------------------------------------- boxes


def _box(
    pitch: Pitch, end: str, length_m: float, width_m: float
) -> tuple[float, float, float, float]:
    """The rectangle of a goal-end box, as (x_min, x_max, y_min, y_max)."""
    _check_end(end)
    centre_y = pitch.width_m / 2
    half = width_m / 2
    if end == 'left':
        return (0.0, length_m, centre_y - half, centre_y + half)
    return (pitch.length_m - length_m, pitch.length_m, centre_y - half, centre_y + half)


def in_penalty_area(pitch: Pitch, x_m: float, y_m: float, end: str) -> bool:
    """Inside the 18-yard box at the given end. The lines are part of the box."""
    x0, x1, y0, y1 = _box(pitch, end, pitch.penalty_area_length_m, pitch.penalty_area_width_m)
    return x0 <= x_m <= x1 and y0 <= y_m <= y1


def goal_area(pitch: Pitch, end: str) -> tuple[float, float, float, float]:
    """The six-yard box as (x_min, x_max, y_min, y_max).

    Public because a caller can want the region itself and not only a
    membership test — `pitchiq/coverage.py` samples it to ask whether the camera had
    the goalmouth in frame at all.
    """
    return _box(pitch, end, pitch.goal_area_length_m, pitch.goal_area_width_m)


def in_goal_area(pitch: Pitch, x_m: float, y_m: float, end: str) -> bool:
    """Inside the six-yard box at the given end."""
    x0, x1, y0, y1 = goal_area(pitch, end)
    return x0 <= x_m <= x1 and y0 <= y_m <= y1


def in_wide_channel(pitch: Pitch, y_m: float) -> bool:
    """Outside the width of the penalty area — where crosses come from."""
    half = pitch.penalty_area_width_m / 2
    centre_y = pitch.width_m / 2
    return y_m < centre_y - half or y_m > centre_y + half


def channel(pitch: Pitch, y_m: float, channels: int = 5) -> int:
    """Which lateral channel, 0 at y=0. Clamped, so an off-pitch ball still lands."""
    if channels < 1:
        raise ValueError('channels must be at least 1')
    index = int(y_m / pitch.width_m * channels)
    return max(0, min(channels - 1, index))


def zone_grid(
    pitch: Pitch, x_m: float, y_m: float, cols: int = 6, rows: int = 5
) -> tuple[int, int]:
    """Grid cell for heatmap-style aggregation. Not direction-aware by design.

    Zones here are absolute positions on the pitch, not positions relative to
    an attack, because a grid is normally drawn once for a whole match and the
    ends swap at halftime. Mirror at display time if you want attack-relative.
    """
    col = max(0, min(cols - 1, int(x_m / pitch.length_m * cols)))
    row = max(0, min(rows - 1, int(y_m / pitch.width_m * rows)))
    return (col, row)


# ---------------------------------------------------------------- the goal


def distance_to_goal(pitch: Pitch, x_m: float, y_m: float, end: str) -> float:
    """Straight-line metres to the centre of the goal at `end`."""
    gx, gy = pitch.goal_centre(_check_end(end))
    return math.dist((x_m, y_m), (gx, gy))


def angle_to_goal(pitch: Pitch, x_m: float, y_m: float, end: str) -> float:
    """The angle the goal mouth subtends from a point, in radians.

    This is the "how much goal can they see" term, and it is what separates a
    tight angle from a central chance at the same distance. Zero on the goal
    line outside the posts, where the mouth is edge-on.
    """
    left, right = pitch.goal_posts(_check_end(end))
    a = (left[0] - x_m, left[1] - y_m)
    b = (right[0] - x_m, right[1] - y_m)

    mag = math.hypot(*a) * math.hypot(*b)
    if mag == 0:
        return 0.0

    cosine = (a[0] * b[0] + a[1] * b[1]) / mag
    return math.acos(max(-1.0, min(1.0, cosine)))


def crosses_goal_line(
    pitch: Pitch,
    start_m: tuple[float, float],
    end_m: tuple[float, float],
    end: str,
) -> tuple[bool, float | None]:
    """Does the segment reach the goal line at `end`, and at what y?

    Returns (crossed, y_at_line). A segment running parallel to the goal line
    never crosses it, and one that stops short does not either — both are the
    difference between a shot that went in and a shot that was cleared.
    """
    _check_end(end)
    line_x = 0.0 if end == 'left' else pitch.length_m

    x0, y0 = start_m
    x1, y1 = end_m
    if x1 == x0:
        return (False, None)

    t = (line_x - x0) / (x1 - x0)
    if not 0.0 <= t <= 1.0:
        return (False, None)

    return (True, y0 + t * (y1 - y0))


def enters_goal_mouth(
    pitch: Pitch,
    start_m: tuple[float, float],
    end_m: tuple[float, float],
    end: str,
) -> bool:
    """Whether the segment crosses the goal line between the posts.

    Height is not modelled, because a single fixed camera cannot recover it.
    A shot sailing over the bar and one hitting the top corner trace the same
    path on the ground plane, so this over-counts on-target shots. Said out
    loud here because the number it feeds — save percentage — is one people
    read closely.
    """
    crossed, y = crosses_goal_line(pitch, start_m, end_m, end)
    if not crossed or y is None:
        return False

    centre_y = pitch.width_m / 2
    half = pitch.goal_width_m / 2
    return centre_y - half <= y <= centre_y + half


# A ball last seen this close to the goal line, on a path into the mouth, reached it.
GOAL_MOUTH_REACH_M = 3.0


def reaches_goal_mouth(
    pitch: Pitch,
    start_m: tuple[float, float],
    end_m: tuple[float, float],
    end: str,
    reach_m: float = GOAL_MOUTH_REACH_M,
) -> bool:
    """Whether the segment crosses the goal line between the posts, or stops within
    `reach_m` of the line on a path that would.

    One fixed camera loses the ball most often in exactly that last stride. The keeper,
    the posts, the net and the players in the six-yard box are what hide it, so a save or a
    goal tends to be last seen just short of the line. Woodbridge's goals had the ball
    placed in only 9-26% of the 45 s around them, and one scoring strike was last seen
    1.6 m short. The path so far, carried on to the line, is where the ball was going.
    Height is no more modelled here than in `enters_goal_mouth`.
    """
    if enters_goal_mouth(pitch, start_m, end_m, end):
        return True
    _check_end(end)
    line_x = 0.0 if end == 'left' else pitch.length_m
    x0, y0 = start_m
    x1, y1 = end_m
    if abs(x1 - line_x) > reach_m or x1 == x0:
        return False
    if (x1 - x0) * (line_x - x0) <= 0:
        return False  # heading away from this line
    y = y0 + (line_x - x0) / (x1 - x0) * (y1 - y0)
    half = pitch.goal_width_m / 2
    return pitch.width_m / 2 - half <= y <= pitch.width_m / 2 + half


def leaves_play(
    pitch: Pitch, start_m: tuple[float, float], end_m: tuple[float, float]
) -> str | None:
    """'touchline', 'byline', or None — which boundary the segment exits by.

    Only the endpoint is tested. A ball that leaves and returns within one
    segment is a ball we sampled too coarsely, not a ball that stayed in.
    """
    x, y = end_m
    if y < 0 or y > pitch.width_m:
        return 'touchline'
    if x < 0 or x > pitch.length_m:
        return 'byline'
    return None


# ---------------------------------------------------------------- progress


def progressive_distance(
    pitch: Pitch,
    start_m: tuple[float, float],
    end_m: tuple[float, float],
    attacking_end: str,
) -> float:
    """Metres of ground gained towards the goal being attacked.

    Negative for a backward pass, which is the useful sign convention: summing
    it over a team gives net territorial gain rather than total distance.
    """
    _check_end(attacking_end)
    gained = end_m[0] - start_m[0]
    return gained if attacking_end == 'right' else -gained


def is_progressive(
    pitch: Pitch,
    start_m: tuple[float, float],
    end_m: tuple[float, float],
    attacking_end: str,
) -> bool:
    """Whether a pass is progressive as Opta defines it.

    Played from outside the passer's own defensive third, it ends at least
    PROGRESSIVE_CLOSER_SHARE closer to the centre of the goal being attacked. The
    share, not a fixed gain, is what makes 20 metres out of your own box routine and
    20 metres from the edge of theirs a chance. Whether it was completed is the
    caller's question (`events._tags`).
    """
    _check_end(attacking_end)
    # Distance from own goal line, measured along the direction of attack.
    start_forward = start_m[0] if attacking_end == 'right' else pitch.length_m - start_m[0]
    if start_forward < pitch.length_m / 3:
        return False
    before = distance_to_goal(pitch, start_m[0], start_m[1], attacking_end)
    after = distance_to_goal(pitch, end_m[0], end_m[1], attacking_end)
    return after <= before * (1 - PROGRESSIVE_CLOSER_SHARE)


def is_switch(pitch: Pitch, start_m: tuple[float, float], end_m: tuple[float, float]) -> bool:
    """A ball moved across at least half the pitch's width. Direction-agnostic by nature."""
    return abs(end_m[1] - start_m[1]) >= pitch.width_m * SWITCH_WIDTH_SHARE


def is_cross(
    pitch: Pitch,
    start_m: tuple[float, float],
    end_m: tuple[float, float],
    attacking_end: str,
) -> bool:
    """From a wide area of the attacking third, into the penalty area.

    Not "any ball into the box": a square pass from the penalty spot to the
    six-yard line is not a cross, and requiring a wide origin is what excludes
    it. Whether the ball was in the air — the thing a human uses to judge this
    instantly — is not recoverable, so some low balls across the face will
    count that a human would call a pass.
    """
    _check_end(attacking_end)
    return (
        in_final_third(pitch, start_m[0], attacking_end)
        and in_wide_channel(pitch, start_m[1])
        and in_penalty_area(pitch, end_m[0], end_m[1], attacking_end)
    )


# ---------------------------------------------------------------- shape


def defensive_line_m(
    positions_m,
    defending_end: str,
    pitch: Pitch,
    players: int = DEFENSIVE_LINE_PLAYERS,
) -> float | None:
    """How high a team's back line is, as metres from its own goal line.

    Takes the mean of the `players` deepest outfielders. Deepest rather than
    all, because a lone striker pressing high would otherwise drag the "line"
    up the pitch; and a mean over several rather than the single deepest,
    because one recovering full-back should not define the shape.

    Exclude the keeper before calling — a keeper on the line pulls the mean
    down by several metres and does not move with the defence.
    """
    _check_end(defending_end)
    points = list(positions_m)
    if not points:
        return None

    def depth(point) -> float:
        """Distance from the goal being defended."""
        x = point[0]
        return x if defending_end == 'left' else pitch.length_m - x

    deepest = sorted(depth(p) for p in points)[: max(1, players)]
    return sum(deepest) / len(deepest)


def in_shot_cone_m(
    pitch: Pitch, point_m: tuple[float, float], shooter_m: tuple[float, float], end: str
) -> bool:
    """Whether a player stands between the shooter and the goal mouth.

    The triangle shooter-post-post, tested by sign of cross product. This is
    the metres-space twin of xg_model.in_shot_cone_sb, which works in StatsBomb
    coordinates because that is what the model wants; keeping both means events
    can count defenders before anything has been converted.
    """
    left, right = pitch.goal_posts(_check_end(end))

    def side(a, b, p) -> float:
        return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])

    d1 = side(shooter_m, left, point_m)
    d2 = side(left, right, point_m)
    d3 = side(right, shooter_m, point_m)

    has_negative = d1 < 0 or d2 < 0 or d3 < 0
    has_positive = d1 > 0 or d2 > 0 or d3 > 0
    return not (has_negative and has_positive)
