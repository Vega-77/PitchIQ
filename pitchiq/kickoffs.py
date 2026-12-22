"""Kick-offs, and the goals they give away.

A kick-off is the one restart the laws put in a single place: the ball on the centre mark
and every player in their own half (Law 8). It starts each half and follows every goal,
and the team kicking off is the one that conceded. So a kick-off in the middle of a half
is a goal by the other team, even when the ball was never seen going in, which on one
fixed camera is most goals: Woodbridge's five had the ball placed for 9-26% of the 45 s
around each, and the shot rule found none of them (session step 4.4).

Found once a second on the stats' frames (`find_kickoffs`). The ball lies within
PARKED_RADIUS_M of the centre spot and moved under PARKED_SPEED_M_S since the second
before, both teams stand in their own halves (`_own_halves`), and this lasts PARKED_MIN_S
or more, with a player within KICKER_M of the ball at some second of it. Finds within
MERGE_S of each other are one kick-off, and the team nearest the ball in most of its
seconds is the one kicking off.

`goals_from_kickoffs` takes the half's own kick-off to be the first one, when it is within
PERIOD_START_S of the half's first frame (`experiments/halves.py` puts a half's start
within 2.6 min of the whistle on 7 known games), and warns when that one is later than
OWN_KICKOFF_LATEST_S, since a half's own has not been found later and a restart after an
early goal looks the same. Every other kick-off is a goal for the team that did not kick
it. `link_goals` then names the shot each goal came from, when
the shot rule found one: the scorers' last shot within GOAL_LOOKBACK_S before the
kick-off, and after the one before. That shot's outcome becomes a goal.

What it cannot do: a goal with no kick-off after it (the last minute of a half) is not
seen, nor is one whose kick-off had the ball unplaced on the spot; both are missed, never
guessed. A goal in a half's first PERIOD_START_S whose half kick-off went unfound is taken
for that kick-off, and missed the same way. On Woodbridge, the only game with the shipped
ball, three runs (wb, wbr, wbt) each find all five goals with the right scorers and
nothing else. The half's own kick-off is found only in wbr's two halves: in the other
runs the half's frames start at or after it, or the ball was not placed on the spot.
Before the player minimum, a pre-match ball on the spot with one team out (12:13) read
as a kick-off.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from .events import GOAL, SHOT, EventLog
from .frame_table import FrameTable
from .pitch import Pitch
from .teams import TEAM_A, TEAM_B

# The ball sits on the centre mark: this near it, in metres (the mark is a point; the
# ball's place on one camera is good to a metre or so at halfway).
PARKED_RADIUS_M = 1.5
# And still: under this many metres from one second to the next.
PARKED_SPEED_M_S = 1.0
# For at least this many seconds in a row. A ball crossing the spot in play passes it in
# well under one.
PARKED_MIN_S = 2
# Someone stands over the ball to kick it, within this many metres at some second.
KICKER_M = 3.0
# Each team needs at least this many players placed to say which half it stands in.
MIN_PLAYERS = 3
# Own halves: one team has at least LINED_UP_SHARE of its players on one side of halfway
# while the other has at most HALF_BACK_SHARE there. Not all of them: the map's dots
# drift, and the team kicking off has two players at the ball, on the line.
LINED_UP_SHARE = 0.85
HALF_BACK_SHARE = 0.5
# Finds closer than this are one kick-off: a ball nudged and set down again.
MERGE_S = 60.0
# The half's own kick-off is the first one within this of the half's first frame.
PERIOD_START_S = 300.0
# A half's own kick-off has never been found later than this after its first frame: the
# half's start is placed within 2.6 min (156 s) of the whistle (`experiments/halves.py`,
# 7 games), so a genuine own kick-off found a few seconds after that is still genuine, and
# Woodbridge's found ones are 8 s and 139 s in (wbr, wbt). The earliest goal on Woodbridge
# is 356 s into its half (wb2), so no restart there lands this early. A kick-off found
# between this and PERIOD_START_S is still taken for the half's own, so the goal count does
# not move, but it may have followed a goal, and `goals_from_kickoffs` says so.
OWN_KICKOFF_LATEST_S = 180.0
# How long before its kick-off a goal's shot can be. Woodbridge's kick-offs came 16-33 s
# after the scoreboard changed.
GOAL_LOOKBACK_S = 60.0


@dataclass(frozen=True)
class Kickoff:
    """One kick-off: when the ball first sat on the spot, until when, and who kicked it."""

    timestamp_s: float
    end_s: float
    kicking_team: str | None  # None when the nearest team was a tie

    def to_json(self) -> dict:
        """This kick-off as a JSON-ready dict, video seconds."""
        return {
            'timestamp_s': round(self.timestamp_s, 2),
            'end_s': round(self.end_s, 2),
            'kicking_team': self.kicking_team,
        }


@dataclass(frozen=True)
class Goal:
    """A goal, known from the kick-off after it; the shot it came from when one was found."""

    team: str
    kickoff_s: float
    shot_event_id: str | None = None
    timestamp_s: float | None = None  # the shot's time; None when no shot was found

    def to_json(self) -> dict:
        """This goal as a JSON-ready dict, video seconds."""
        return {
            'team': self.team,
            'kickoff_s': round(self.kickoff_s, 2),
            'shot_event_id': self.shot_event_id,
            'timestamp_s': None if self.timestamp_s is None else round(self.timestamp_s, 2),
        }


@dataclass
class _Second:
    timestamp_s: float
    parked: bool
    own_halves: bool
    nearest_team: str | None
    nearest_m: float | None


def find_kickoffs(table: FrameTable, pitch: Pitch) -> list[Kickoff] | None:
    """Every kick-off in the table, in time order; None without a calibration."""
    if table.calibration is None or not table.records:
        return None
    step = max(1, round(table.fps))
    spot = (pitch.length_m / 2, pitch.width_m / 2)
    seconds: list[_Second] = []
    previous = None
    for record in table.records[::step]:
        ball = table.to_pitch(record.ball_xy) if record.ball_xy is not None else None
        sides: dict[str, list[bool]] = {TEAM_A: [], TEAM_B: []}
        nearest_team, nearest_m = None, None
        for row in record.players:
            team = table.team_of(int(row[0]))
            if team not in sides:
                continue
            foot = table.to_pitch(((float(row[1]) + float(row[3])) / 2, float(row[4])))
            if foot is None:
                continue
            sides[team].append(foot[0] < spot[0])
            if ball is not None:
                gap = math.dist(foot, ball)
                if nearest_m is None or gap < nearest_m:
                    nearest_team, nearest_m = team, gap
        parked = (
            ball is not None
            and previous is not None
            and math.dist(ball, spot) <= PARKED_RADIUS_M
            and math.dist(ball, previous) < PARKED_SPEED_M_S
        )
        seconds.append(
            _Second(record.timestamp_s, parked, _own_halves(sides), nearest_team, nearest_m)
        )
        previous = ball
    return _merge(_runs(seconds))


def _own_halves(sides: dict[str, list[bool]]) -> bool:
    """Whether each team stands in its own half: one lined up, the other at least half back."""
    a, b = sides[TEAM_A], sides[TEAM_B]
    if len(a) < MIN_PLAYERS or len(b) < MIN_PLAYERS:
        return False
    left_a, left_b = sum(a) / len(a), sum(b) / len(b)
    for one, other in ((left_a, left_b), (left_b, left_a)):
        if one >= LINED_UP_SHARE and other <= HALF_BACK_SHARE:
            return True
        if one <= 1 - LINED_UP_SHARE and other >= 1 - HALF_BACK_SHARE:
            return True
    return False


def _runs(seconds: list[_Second]) -> list[list[_Second]]:
    """Stretches of PARKED_MIN_S+ seconds in a row with the ball parked and teams in their halves,
    and a player at the ball at some second."""
    out, run = [], []
    for second in seconds + [None]:
        if second is not None and second.parked and second.own_halves:
            run.append(second)
            continue
        if len(run) >= PARKED_MIN_S and any(
            s.nearest_m is not None and s.nearest_m <= KICKER_M for s in run
        ):
            out.append(run)
        run = []
    return out


def _merge(runs: list[list[_Second]]) -> list[Kickoff]:
    groups: list[list[_Second]] = []
    for run in runs:
        if groups and run[0].timestamp_s - groups[-1][-1].timestamp_s <= MERGE_S:
            groups[-1].extend(run)
        else:
            groups.append(list(run))
    kickoffs = []
    for group in groups:
        votes = [s.nearest_team for s in group if s.nearest_team is not None]
        a, b = votes.count(TEAM_A), votes.count(TEAM_B)
        kicking = TEAM_A if a > b else TEAM_B if b > a else None
        kickoffs.append(Kickoff(group[0].timestamp_s, group[-1].timestamp_s, kicking))
    return kickoffs


def goals_from_kickoffs(
    kickoffs: list[Kickoff], half_start_s: float
) -> tuple[list[Goal], list[str]]:
    """The goals the kick-offs give, with a warning for a goal they leave out.

    An unfound half kick-off is not a warning. It is the usual case (two of Woodbridge's
    three runs, in both halves: the half's frames can start after its kick-off, or the ball
    is not placed while the teams line up), the goals were right in all of them, and
    `trustworthy` is `not warnings`.
    """
    warnings = []
    later = list(kickoffs)
    if later and later[0].timestamp_s - half_start_s <= PERIOD_START_S:
        first, later = later[0], later[1:]
        into = first.timestamp_s - half_start_s
        if into > OWN_KICKOFF_LATEST_S:
            # Dropped as the half's own, as before. But a half's own has not been found
            # this late, so it may be the restart after a goal, which is then not counted.
            warnings.append(
                f'The kick-off at {_clock(first.timestamp_s)}, {into:.0f} s into the half, was '
                "taken for the half's own, but a half's own has not been found this late. If a "
                'goal came before it, that goal is not counted.'
            )
    goals = []
    for kickoff in later:
        if kickoff.kicking_team is None:
            warnings.append(
                f'A kick-off at {_clock(kickoff.timestamp_s)} follows a goal, but who kicked '
                'it off is a tie, so the goal is not counted.'
            )
            continue
        scorer = TEAM_B if kickoff.kicking_team == TEAM_A else TEAM_A
        goals.append(Goal(team=scorer, kickoff_s=kickoff.timestamp_s))
    return goals, warnings


def link_goals(
    goals: list[Goal], kickoffs: list[Kickoff], log: EventLog
) -> tuple[list[Goal], EventLog]:
    """Each goal's shot, when the shot rule found one, and that shot marked a goal."""
    ends = sorted(k.end_s for k in kickoffs)
    linked, scored = [], {}
    for goal in goals:
        before = [e for e in ends if e < goal.kickoff_s]
        floor = max([goal.kickoff_s - GOAL_LOOKBACK_S] + before[-1:])
        shots = [
            s
            for s in log.shots(goal.team)
            if floor < s.timestamp_s < goal.kickoff_s and s.event_id not in scored
        ]
        if not shots:
            linked.append(goal)
            continue
        shot = shots[-1]
        scored[shot.event_id] = replace(shot, outcome=GOAL, on_target=True)
        linked.append(replace(goal, shot_event_id=shot.event_id, timestamp_s=shot.timestamp_s))
    if not scored:
        return linked, log
    events = [scored.get(e.event_id, e) if e.type == SHOT else e for e in log.events]
    return linked, replace(log, events=events)


def _clock(seconds: float) -> str:
    return f'{int(seconds // 60)}:{int(seconds % 60):02d}'
