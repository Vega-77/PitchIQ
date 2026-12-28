"""The whole pipeline in one place: video in, match report out.

`analyse_match(video, calibration_path=...)` (or `panned=` a `PannedCamera`)
runs detection and tracking, the ball, teams, participants, phases, possession,
identity, touches, events and xG, and returns a `MatchReport` with a
`PlayerReport` per track cluster. Each component is tested on its own and the
joins against synthetic data; it also runs end to end on real panning matches.

Status: the ball tracker, registration, roles and team split have been checked
against people who watched the footage; possession has not (one 12 s window),
the fixed-camera path has never met a real match, and at night the ball is
mostly lost. So ball-dependent numbers (possession, events, xG) are not ready to
show a coach as fact.

    from pitchiq.pipeline import analyse_match
    report = analyse_match('match.mp4', calibration_path='home.calib.json')

Design notes, measurements and history: `docs/design/pipeline.md`.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np

from .ball import BallCandidate, BallTrajectory, build_trajectory
from .ball_visibility import (
    ACCOUNTED,
    DEAD,
    UNEXPLAINED,
    Blindness,
    blindness,
    blindness_warnings,
)
from .calibration import Calibration
from .camera import CameraMotion, camera_warnings, detect_camera_shift
from .coverage import PitchCoverage, coverage_warnings, pitch_coverage
from .events import EventLog, attach_xg, attacking_end_for, derive_events
from .frame_table import FrameTable, TrackedFramePass, attach_trajectory
from .video_io import effective_fps, stride_for_fps, video_info
from .identity import (
    PlayerCluster,
    cluster_of_track,
    clusters_from_entries,
    merge_tracks,
    team_veto_sightings,
)
from .keeper import KeeperAssignment, identify_keepers, keeper_reports
from .kickoffs import find_kickoffs, goals_from_kickoffs, link_goals
from .touches import TouchSequence, segment_touches
from .metrics import (
    MovementStats,
    PositionSeries,
    DEFAULT_SMOOTH_S,
    heatmap,
    clean_track,
    phantom_m_per_minute,
    position_noise_m,
    sampling_warnings,
    ShapeDrift,
    shape_drift,
    track_movement,
    team_shape,
)
from .participants import ParticipantReport, classify_participants
from .phases import (
    FIRST_HALF,
    SECOND_HALF,
    PeriodTable,
    PhaseTable,
    VideoClock,
    periods_from_log,
    phases_from_log,
)
from .pitch import MatchOrientation, Pitch
from .possession_sequences import PhaseOfPlay, Sequence, phase_of_play, sequences
from .possession import (
    FrameState,
    PossessionSummary,
    build_states,
    prepare_states,
    summarise_possession,
)
from .reconcile import Reconciliation, reconcile, warnings_for
from .teams import TEAM_A, TEAM_B, assign_teams, separation
from .territory import TerritorySplit, territory
from .run_timing import FIXED, SUPERLINEAR, Timings
from .player_thumbnails import attach_thumbs, fit_budget
from .xg_bridge import xg_for_shots

# Tracks shorter than this are noise — a detection that flickered for a fraction
# of a second rather than a player who was there.
MIN_TRACK_FRAMES = 10

# Below this the possession split is drawn from too little play to mean
# anything; see pitchiq/experiments/possession_report.py for how this was measured.
MIN_CLEAR_HOLDER_SHARE = 0.25

# Kits closer than this in chroma cannot be told apart reliably.
MIN_KIT_SEPARATION = 25.0

# How many figures may be excluded as non-players before it stops being a
# touchline and starts being a symptom. Two benches, a referee team and a couple
# of photographers is comfortably under this.
MAX_QUIET_EXCLUSIONS = 12


@dataclass
class PlayerReport:
    """One tracked player. Identity is a track id, not a name.

    Mapping a track to a real player is a human job (the review tool), and at
    the fragmentation currently measured a single player spans several tracks —
    so these are fragments of players until a reviewer merges them.

    `movement` is None without a calibration, because distance and speed are
    metres and there are none. Team and minutes survive, since both are readable
    from pixels alone.
    """

    track_id: int
    team: str
    movement: MovementStats | None = None
    heatmap: np.ndarray | None = None
    minutes_tracked: float = 0.0


@dataclass
class MatchReport:
    """Everything one run found, ready for `report_export` to turn into the report JSON."""

    source: str
    duration_s: float
    processing_s: float

    players: list[PlayerReport] = field(default_factory=list)
    possession: PossessionSummary | None = None
    # Keyed by team. A single shape over every track on the pitch is not any
    # team's shape — it is the bounding box of the match, and it was reported as
    # Team A's until this became a dict.
    shape: dict[str, dict[str, float]] = field(default_factory=dict)
    # Whether that shape held. Keyed by team, and absent for a team whose window
    # was too short to have an early and a late half worth comparing.
    shape_drift: dict[str, ShapeDrift] = field(default_factory=dict)
    ball: BallTrajectory | None = None

    touches: TouchSequence | None = None
    events: EventLog | None = None
    clusters: list[PlayerCluster] = field(default_factory=list)
    keepers: KeeperAssignment | None = None
    keeper_stats: list = field(default_factory=list)
    # The kick-offs found on the frames and the goals they give (`kickoffs.py`): None, not
    # empty, without a calibration, because the centre spot is a place on the pitch.
    kickoffs: list | None = None
    goals: list | None = None
    participants: ParticipantReport | None = None
    # Where each team had the ball, not just how much. None without a
    # calibration: on a panning camera a third of the frame is not a third of
    # the pitch.
    territory: TerritorySplit | None = None
    # The pitch these metres are measured on, and which goal each team was
    # attacking. Carried because report_json needs both to name a third or to
    # work out a pressing zone, and had neither — which is why `ppda` was null
    # in every report ever produced, regardless of the footage.
    pitch: Pitch | None = None
    attacking_ends: dict[str, str | None] = field(default_factory=dict)
    # None means no tagged log was supplied — not that there were no stoppages.
    phases: PhaseTable | None = None
    # Every stretch with no ball located, sorted into stoppages, stretches the
    # log explains, and stretches nothing does. `possession.no_ball_s` is the
    # total of these; this is what that total was made of, and only the last
    # part of it is a defect.
    blindness: Blindness | None = None
    # Which half this run covers, and where that answer came from. Published
    # because the answer flips the whole pitch and nothing on screen has ever
    # said which way it was decided.
    period: str = 'first_half'
    period_source: str = 'default'
    periods: PeriodTable | None = None
    # Where the tagged log and this run tell different stories. None for the
    # same reason: with nothing to compare against there is no comparison, which
    # is not the same as the two records having agreed.
    reconciliation: Reconciliation | None = None
    # Possessions, and what each team did with them. None rather than empty
    # without a calibration: a run that could not name a third did not watch a
    # team that never got out of its own.
    #
    # Not to be confused with `phases` above, which is the dead-ball span table.
    # That one is about the clock; this one is about the football.
    possessions: list[Sequence] | None = None
    phase_of_play: dict[str, PhaseOfPlay] = field(default_factory=dict)

    # What the footage runs at, and what this run actually looked at. Two
    # numbers rather than a stride, because a stride is a ratio to a rate
    # nobody wrote down — and because every rule about sampling, including the
    # floor the smoothing window sets, is expressed in hertz.
    source_fps: float = 0.0
    sample_fps: float = 0.0

    kit_separation: float = 0.0
    clear_holder_share: float = 0.0
    calibration_error_m: float | None = None
    # How long each track was smoothed over, keyed by track id. Not one number
    # for the run: the window is chosen from each track's own wobble, so a
    # clean track and a jittery one are deliberately smoothed differently.
    # Empty when nothing was measured in metres at all.
    smoothing_s: dict[int, float] = field(default_factory=dict)

    # Whether anything here is expressed in metres. Distance, speed, shape and
    # heatmaps all need a homography; without one the tracks still exist and
    # still have teams, they just cannot be measured. Saying which of the two
    # situations produced a missing number is the whole point of this flag —
    # "0 metres covered" and "we could not measure metres" look identical
    # otherwise.
    movement_available: bool = False

    # The prepared per-frame possession states (possession.FrameState), for the match
    # viewer's who-has-the-ball (`viewer_data.save_holds`). Not in the report JSON.
    frame_states: list | None = None

    warnings: list[str] = field(default_factory=list)

    # Where the seconds went, and whether they would have fitted inside a live
    # half. `processing_s` above is this object's total; what it could never say
    # is which stage to shorten, or how late the half-time report would be.
    timings: Timings | None = None

    # Whether the camera held still. None when nothing looked. The homography is
    # fitted once from one frame, so a camera that moved mid-match invalidates
    # every metre after it — and until this existed, nothing said so.
    camera: CameraMotion | None = None

    # How much of the pitch was inside the frame. None without a calibration —
    # the question is only answerable once pixels map to metres — and the
    # companion to `camera` above: that one asks whether the homography still
    # holds, this one asks how much of the pitch it ever covered.
    coverage: PitchCoverage | None = None

    @property
    def _ball_frames(self) -> int:
        return max(1, int(self.duration_s * 30))

    @property
    def ball_seen_share(self) -> float:
        """Frames where the ball was actually detected.

        Distinct from `BallTrajectory.coverage`, which counts interpolated
        points too. Only this number says how much of the match was watched;
        the other says how much of it has a position attached, which is not the
        same claim.
        """
        if not self.ball:
            return 0.0
        return self.ball.observed_count / self._ball_frames

    @property
    def ball_filled_share(self) -> float:
        """Frames whose ball position was drawn in between two sightings."""
        if not self.ball:
            return 0.0
        return self.ball.interpolated_count / self._ball_frames

    @property
    def is_trustworthy(self) -> bool:
        return not self.warnings

    def to_json(self, window: dict | None = None, include_touches: bool = False) -> dict:
        """The whole report as JSON-safe data. See pitchiq/report_export.py."""
        from .report_export import build_report_json

        return build_report_json(self, window=window, include_touches=include_touches)

    def summary(self) -> str:
        """A few lines for a console summarising the run."""
        lines = [
            f'{self.source}  {self.duration_s:.0f}s',
            f'  players tracked   {len(self.players)}',
            # Seen and filled-in are reported separately. Interpolated points
            # are a straight line drawn between two sightings, and a single
            # "coverage 98%" that silently included them read as though the
            # ball had been watched all match.
            f'  ball              {self.ball_seen_share:.0%} seen, '
            f'{self.ball_filled_share:.0%} filled in'
            if self.ball
            else '  ball              n/a',
        ]
        if not self.movement_available:
            lines.append('  movement          not measured (needs a calibration)')
        if self.touches is not None:
            lines.append(f'  touches           {_touch_line(self.touches)}')
        if self.events is not None:
            lines.append(f'  events            {_event_line(self.events)}')
        if self.clusters:
            lines.append(
                f'  players merged    {len(self.clusters)} from '
                f'{sum(len(c.track_ids) for c in self.clusters)} tracks'
            )
        # Only when it is not simply every frame. A line saying "30fps of a
        # 30fps clip" is noise; a line saying 15 of 60 is the single most
        # important fact about how the figures below were produced.
        if self.sample_fps and self.source_fps > self.sample_fps + 0.01:
            lines.append(
                f'  sampled           {self.sample_fps:.1f} of '
                f'{self.source_fps:.1f} frames a second'
            )

        if self.possession:
            lines.append(f'  possession        {self.possession.summary_line()}')

        # What the run never saw, and how much of that was football. The total
        # has been printable since possession existed and was never worth much
        # on its own: a well-tagged half full of throw-ins looks worse than an
        # untagged one, which is backwards.
        if self.blindness and self.blindness.spells:
            lines.append(f'  unseen            {_blind_line(self.blindness)}')
        for team, shape in sorted(self.shape.items()):
            if not shape:
                continue
            lines.append(
                f'  shape {team:<12}{shape["width_m"]:.0f}m wide, '
                f'{shape["depth_m"]:.0f}m deep, '
                f'{shape["compactness_m"]:.0f}m compactness'
            )
        if self.calibration_error_m is not None:
            lines.append(f'  calibration       {self.calibration_error_m:.2f}m error')

        # How much the tracked position wobbles, and what that costs. Printed
        # here rather than left to the JSON because it is the number every
        # figure in metres above rests on, and the one nobody has ever seen —
        # the phantom rate is measured in tests/test_bursts.py.
        noise = _median_noise_m(self)
        if noise is not None:
            window_s = _typical_smoothing_s(self)
            phantom = phantom_m_per_minute(noise, window_s)
            lines.append(
                f'  position wobble   {noise:.3f}m — smoothed over {window_s:.1f}s, '
                f'which still credits a motionless player with '
                f'{phantom:.0f}m a minute'
            )
        hardest = _hardest_burst(self)
        if hardest is not None:
            lines.append(f'  hardest burst     {hardest:.1f} m/s2 over 1s')

        if self.warnings:
            lines.append('')
            lines.append('  NOT TRUSTWORTHY:')
            lines.extend(f'    - {w}' for w in self.warnings)

        return '\n'.join(lines)


def _typical_smoothing_s(report) -> float:
    """The window most of this run's tracks were smoothed over.

    The mode rather than a mean, because the windows come from a handful of
    bands and averaging them would report a window nothing was actually
    smoothed at.
    """
    chosen = list(report.smoothing_s.values())
    if not chosen:
        return DEFAULT_SMOOTH_S
    return max(set(chosen), key=chosen.count)


def _median_noise_m(report) -> float | None:
    """The typical wobble across this run's tracks. Median, not mean: one
    fragment that caught a reflection should not speak for the run."""
    measured = sorted(
        p.movement.position_noise_m
        for p in report.players
        if p.movement is not None and p.movement.position_noise_m is not None
    )
    if not measured:
        return None
    mid = len(measured) // 2
    if len(measured) % 2:
        return measured[mid]
    return (measured[mid - 1] + measured[mid]) / 2.0


def _hardest_burst(report) -> float | None:
    """The hardest acceleration anyone managed, or None if none was measurable."""
    measured = [
        p.movement.top_acceleration_ms2
        for p in report.players
        if p.movement is not None and p.movement.top_acceleration_ms2 is not None
    ]
    return max(measured) if measured else None


def _touch_line(touches: TouchSequence) -> str:
    """One log line on the touches: how many, their confidence, and the unseen spans."""
    if not touches.touches:
        return '0 found'
    return (
        f'{len(touches.touches)}, confidence p50 '
        f'{touches.confidence_percentile(50):.2f} '
        f'p10 {touches.confidence_percentile(10):.2f}, '
        f'{len(touches.gaps)} unseen spans'
    )


def _blind_line(seen: Blindness) -> str:
    """The unseen total, then what it was made of and the worst single piece."""
    total = f'{seen.total_s:.0f}s with no ball'
    if not seen.checked:
        return f'{total} — no tagged log, so none of it is accounted for'

    parts = (
        f'{seen.seconds(DEAD):.0f}s dead, '
        f'{seen.seconds(ACCOUNTED):.0f}s explained, '
        f'{seen.seconds(UNEXPLAINED):.0f}s not'
    )
    worst = seen.longest()
    at = f'; worst {worst.duration_s:.0f}s from {worst.start_s:.0f}s' if worst else ''
    return f'{total} — {parts}{at}'


def _event_line(events: EventLog) -> str:
    """One log line on the events: passes, shots, defensive actions and carries."""
    if not len(events):
        return '0 derived'
    from .events import CARRY, DUEL, INTERCEPTION, RECOVERY, TACKLE

    passes = events.passes()
    completed = sum(1 for p in passes if p.outcome == 'completed')
    unknown = sum(1 for p in passes if p.outcome == 'unknown')
    return (
        f'{len(passes)} passes ({completed} completed, {unknown} unseen), '
        f'{len(events.shots())} shots, '
        f'{len(events.by_type(TACKLE, INTERCEPTION, RECOVERY, DUEL))} defensive, '
        f'{len(events.by_type(CARRY))} carries'
    )


@dataclass(frozen=True)
class AnalysisOptions:
    """How the detector and tracker run: settings, not facts about the match.

    `sample_fps` is the speed lever, in hertz because that is the only unit any
    of this is true in. Given, it replaces `stride` with the stride that comes
    nearest on this source, and the rate that really ran is the one the report
    publishes. The defaults are the ones every published number came from; why
    the default is every frame is in docs/design/pipeline.md.
    """

    conf: float = 0.25
    ball_conf: float = 0.08
    imgsz: int = 1280
    device: str | int | None = 0
    tracker: str = 'botsort.yaml'
    stride: int = 1
    sample_fps: float | None = None


@dataclass(frozen=True)
class MatchContext:
    """What is known about the match from outside the footage.

    Every piece is optional; each one missing costs the figures that need it,
    and the report's warnings say which. `tag_log` is the hand-tagged match log
    as `shared/db.js::listLog` returns it, and is what tells the pipeline when
    the ball was out of play. `video_offset_s` relates the log's clock to the
    video's, and is the number the coach types in beside the video link; the
    tablet's clock stops for the interval and the footage does not, so
    `second_half_video_s`, where the restart sits in this file, is what makes a
    second-half timestamp land where it happened. See `phases.VideoClock`.
    """

    orientation: MatchOrientation | None = None
    period: str | None = None
    side_of_team: dict[str, str] | None = None
    tag_log: list[dict] | None = None
    video_offset_s: float = 0.0
    second_half_video_s: float | None = None
    # 'lighter' or 'darker': which shirts are the coach's side. When given, the
    # team split is labelled so that side is TEAM_A, and `side_of_team` defaults
    # to TEAM_A 'us'. That is the convention `report_export.attach_map` needs,
    # since the map's report block keys our side as team_a.
    ours_kit: str | None = None


def analyse_match(
    video_path: str | Path,
    calibration_path: str | Path | None = None,
    *,
    start_s: float = 0.0,
    end_s: float | None = None,
    options: AnalysisOptions | None = None,
    context: MatchContext | None = None,
    panned=None,
    detector=None,
    tracker_factory=None,
) -> MatchReport:
    """Run the full pipeline over a video.

    Without a calibration this still returns possession, the team split and the
    tracks themselves, which need only pixels. With one it adds everything
    expressed in metres.

    `start_s` and `end_s` bound the window analysed. `options` is how to run the
    detector (`AnalysisOptions`) and `context` what is known about the match
    from outside the footage (`MatchContext`); without its `tag_log`, every
    stoppage counts as possession for whoever was standing over the ball.

    `detector` and `tracker_factory` are handed straight to `TrackedFramePass`,
    so a test can run the whole assembly without ultralytics or a GPU.
    `panned` is a `pitchiq.panning_camera.PannedCamera`, for footage from a
    camera that follows the play. It replaces `calibration_path`: every box is
    moved into one reference view before anything is measured, and the ball
    comes from the tracker in `pitchiq/balltrack` instead of this pass's own
    detections.

    The stages below run in order, each reading what the ones before it put on
    the report. Speed, fragmentation and sampling-rate measurements are in
    docs/design/pipeline.md.
    """
    video_path = Path(video_path)
    started = time.perf_counter()
    options = options or AnalysisOptions()
    context = context or MatchContext()

    if panned is not None and calibration_path:
        raise ValueError('a panned camera brings its own calibration; pass one or the other')
    calibration = (
        panned.calibration
        if panned is not None
        else Calibration.load(calibration_path)
        if calibration_path
        else None
    )
    pitch = calibration.pitch if calibration else Pitch()
    context = replace(context, orientation=context.orientation or MatchOrientation())

    report = MatchReport(source=video_path.name, duration_s=0.0, processing_s=0.0)
    timings = Timings()
    report.timings = timings

    table, colour_samples, ball_candidates = _detect_and_track(
        report, video_path, start_s, end_s, options, detector, tracker_factory
    )
    table.calibration = calibration
    if panned is not None:
        _hold_still(report, table, panned)
    _follow_the_ball(report, table, ball_candidates, panned)
    _check_the_view(report, table, calibration, per_frame=panned is not None)
    _split_teams(report, table, colour_samples, context.ours_kit)
    if context.ours_kit and context.side_of_team is None:
        context = replace(context, side_of_team={TEAM_A: 'us', TEAM_B: 'them'})
    is_player = _find_participants(report, table)

    _count(report, table, calibration, pitch, context, colour_samples, is_player, start_s, end_s)

    report.processing_s = timings.total_s = time.perf_counter() - started
    return report


def analyse_table(half, *, context: MatchContext | None = None, seen_only: bool = True):
    """The same report from a half's players-and-ball table (`pitchiq/map_table.py`), with no
    video read.

    The map has already found, linked, placed and split the players, and the v17 ball is
    already in metres, so the first half of `analyse_match` is not run: no decode, no
    detector, no BoT-SORT, no colour sampling or second team split, no participants guessed
    from movement, and no camera-motion or coverage check (those are about one fixed
    homography, and every frame here has its own). Teams, roles and kit colours come from
    the map (`HalfTable.teams`, `HalfTable.participants`). Everything from the clock on is
    `_count`, the code `analyse_match` runs, on frames in pitch metres where a player height
    is `map_table.PLAYER_HEIGHT_M`.

    `half` is a `map_table.HalfTable`; `seen_only` as in `HalfTable.frame_table`.
    """
    started = time.perf_counter()
    context = context or MatchContext()
    context = replace(context, orientation=context.orientation or MatchOrientation())
    report = MatchReport(source=half.tag, duration_s=0.0, processing_s=0.0)
    timings = Timings()
    report.timings = timings
    with timings.stage('frames from the table'):
        table = half.frame_table(seen_only=seen_only)
    calibration = table.calibration
    report.source_fps = report.sample_fps = half.fps
    report.duration_s = len(table.records) / half.fps
    report.ball = half.trajectory(table)
    table.team_by_track, colour_samples, report.kit_separation = half.teams(table, context.ours_kit)
    if context.ours_kit and context.side_of_team is None:
        context = replace(context, side_of_team={TEAM_A: 'us', TEAM_B: 'them'})
    report.participants = half.participants(table)
    start_s = table.records[0].timestamp_s
    end_s = table.records[-1].timestamp_s + 1.0 / half.fps
    # The people step's entries (PIQ_LOOK_JOIN, `pitchiq/people.py`), when the half's map is
    # the one it cut; otherwise nothing is passed and `_count` is called exactly as before.
    extra = {} if getattr(half, 'entries', None) is None else {'entries': half.entries}
    _count(
        report,
        table,
        calibration,
        calibration.pitch,
        context,
        colour_samples,
        report.participants.is_player,
        start_s,
        end_s,
        map_keepers=half.keepers,  # the map's keeper role, not `keeper.identify_keepers`' rule
        seen_pair=half.seen_pair,
        **extra,
    )
    report.processing_s = timings.total_s = time.perf_counter() - started
    return report


def _count(
    report: MatchReport,
    table: FrameTable,
    calibration: Calibration | None,
    pitch: Pitch,
    context: MatchContext,
    colour_samples: dict[int, list[np.ndarray]],
    is_player,
    start_s: float,
    end_s: float | None,
    entries: dict | None = None,
    map_keepers=None,
    seen_pair: bool = False,
) -> None:
    """Every count from tracked, team-split frames with the ball on them: the second half
    of `analyse_match`, and all of `analyse_table` after its frames. `entries`: the people
    step's (`HalfTable.entries`), which `_identify` uses in place of `merge_tracks`.
    `map_keepers`: `HalfTable.keepers`, for frames that came from a map. `seen_pair`:
    `HalfTable.seen_pair`; without it no player keeps seen metres and seconds."""
    clock = _clocks_and_phases(report, context)
    context = replace(context, period=_resolve_period(report, context.period, start_s, end_s))

    states = _possession(report, table, calibration, is_player, context, clock)
    report.frame_states = states
    attacking_ends = {
        team: attacking_end_for(context.orientation, context.side_of_team, context.period, team)
        for team in (TEAM_A, TEAM_B)
    }
    report.attacking_ends = attacking_ends
    report.pitch = pitch if calibration is not None else None
    if calibration is not None and any(attacking_ends.values()):
        report.territory = territory(states, pitch, attacking_ends)

    if entries is None:
        _identify(report, table, colour_samples, is_player)
    else:
        _identify(report, table, colour_samples, is_player, entries)
    defending_ends = _defending_ends(context.orientation, context.side_of_team, context.period)
    _touches_and_events(
        report, table, pitch, context, defending_ends, is_player, start_s, map_keepers=map_keepers
    )
    # Gated on a calibration for the same reason shots themselves are: without
    # one there is no `start_m`, and a shot with no position on the pitch has
    # nothing to be expected about.
    if calibration is not None and report.events is not None:
        _expected_goals(report, table, calibration, context)
        _phase_of_play(report, pitch, attacking_ends)
    if context.tag_log:
        _reconcile(report, calibration, context.tag_log, clock)
    if report.touches is not None and not report.touches.touches:
        report.warnings.append(_no_touches_reason(report))

    # The tracks exist either way; they came out of the pass above. What a
    # calibration adds is the ability to measure them.
    sightings = _sightings_by_track(table, is_player=is_player)
    if calibration is None:
        _list_unmeasured_players(report, table, sightings)
    else:
        series_by_track = _measure_players(report, table, calibration, sightings)
        if not seen_pair:  # positions not known to be the linked camera's
            for p in report.players:
                if p.movement is not None:
                    p.movement.seen_distance_m = p.movement.seen_s = None
        if entries is not None:
            _distance_parity(report, series_by_track, entries.get('base_of_tid'))
            _listing_split(report, sightings, entries, float(table.fps))
        _team_shapes(report, table, series_by_track, defending_ends, pitch)
        _warn_on_impossible_shape(report, pitch)
    _warn_on_fragmentation(report)


def _detect_and_track(
    report: MatchReport,
    video_path: Path,
    start_s: float,
    end_s: float | None,
    options: AnalysisOptions,
    detector,
    tracker_factory,
) -> tuple[FrameTable, dict[int, list[np.ndarray]], dict[int, list[BallCandidate]]]:
    """One streamed pass: detect, track, sample colours.

    Nothing here keeps a frame beyond the batch it arrived in. An earlier
    version read the whole window into a list first, which is 2.8 MB per 720p
    frame — about 5 GB a minute, and roughly 227 GB for a 45-minute half. It
    could analyse a clip and could never analyse a match.

    The constraint that shapes the loop inside TrackedFramePass: shirt colour
    needs pixels, so it has to be sampled there rather than in a later pass
    over the detections. What survives a batch is a few numbers per detection,
    not the image.
    """
    info = video_info(video_path)
    fps = info.fps or 30.0

    # The rate asked for, turned into the stride that can actually be run, then
    # back into the rate that will actually happen. A 30fps clip asked for 12
    # gets 15, and 15 is what the report says — quoting the request would
    # describe a run nobody did.
    stride = options.stride
    if options.sample_fps:
        stride = stride_for_fps(fps, options.sample_fps)
    stride = max(1, stride)
    report.source_fps = fps
    report.sample_fps = effective_fps(fps, stride)

    report.warnings.extend(sampling_warnings(report.sample_fps))

    # Timed apart from the pass it belongs to, and marked fixed, because it is
    # the difference between a machine that can do this live and one that
    # cannot. Loading YOLO took **13 of the first 21 seconds** the first time
    # this was measured end to end, on six seconds of footage. Folded into the
    # total it reads as 3.5x real time; it is the same thirteen seconds on a
    # forty-five minute half, where it reads as nothing. Counting it as work
    # that scales would condemn a machine that comfortably keeps up.
    with report.timings.stage('load the detector', scaling=FIXED):
        single_pass = TrackedFramePass(
            conf=options.conf,
            ball_conf=options.ball_conf,
            imgsz=options.imgsz,
            device=options.device,
            tracker=options.tracker,
            detector=detector,
            tracker_factory=tracker_factory,
        )
    with report.timings.stage('detect, track and sample colour'):
        table, colour_samples, ball_candidates = single_pass.run(
            video_path,
            fps=fps,
            frame_width=info.width,
            frame_height=info.height,
            batches=_stream_batches(video_path, fps, start_s, end_s),
            stride=stride,
        )

    if not table.records:
        raise ValueError('no frames read from video')

    report.duration_s = len(table.records) * stride / fps
    return table, colour_samples, ball_candidates


def _hold_still(report: MatchReport, table: FrameTable, panned) -> None:
    """A panning camera, held still.

    Before the ball and before the camera check, because both read pixel
    positions, and after this every pixel is in the one reference view.
    """
    unregistered = panned.stabilise(table)
    if unregistered:
        report.warnings.append(
            f'{unregistered} frames had players but no pitch registration, '
            'and their players were left out'
        )


def _follow_the_ball(
    report: MatchReport,
    table: FrameTable,
    ball_candidates: dict[int, list[BallCandidate]],
    panned,
) -> None:
    """The ball, from the panned camera's tracker or from this pass's detections."""
    with report.timings.stage('ball'):
        report.ball = (
            panned.trajectory(table)
            if panned is not None
            else build_trajectory(ball_candidates, table.frame_width)
        )
        attach_trajectory(table, report.ball)


def _check_the_view(
    report: MatchReport,
    table: FrameTable,
    calibration: Calibration | None,
    per_frame: bool = False,
) -> None:
    """Did the camera hold still, and how much of the pitch was in it?

    Before anything is measured in metres, because these decide whether those
    metres mean anything. The camera check is cheap: it walks the frames once
    and takes a median per sample. Coverage is pure geometry over the
    homography, so it costs nothing and needs no frames; the two are the two
    questions about the same fitted transform.
    """
    with report.timings.stage('camera'):
        report.camera = detect_camera_shift(table)
    report.warnings.extend(camera_warnings(report.camera, calibration is not None, per_frame))

    if calibration is not None:
        report.coverage = pitch_coverage(calibration)
        report.warnings.extend(coverage_warnings(report.coverage))


def _split_teams(
    report: MatchReport,
    table: FrameTable,
    colour_samples: dict[int, list[np.ndarray]],
    ours_kit: str | None = None,
) -> None:
    """Teams, keyed on real track ids.

    That is the whole point of the single pass: a team is a property of a
    player over time, and the previous arrangement could only ever answer it
    per detection.

    With `ours_kit` ('lighter' or 'darker'), the labels are swapped if needed so
    that the coach's side is TEAM_A. Lightness is the first value of each team's
    kit centre (Lab L).
    """
    assignment = assign_teams(colour_samples)
    if ours_kit is not None:
        if ours_kit not in ('lighter', 'darker'):
            raise ValueError(f"ours_kit must be 'lighter' or 'darker', got {ours_kit!r}")
        centres = assignment.centres
        if TEAM_A in centres and TEAM_B in centres:
            a_lighter = float(centres[TEAM_A][0]) >= float(centres[TEAM_B][0])
            if a_lighter != (ours_kit == 'lighter'):
                assignment.swap()
    table.team_by_track = assignment.by_track
    report.kit_separation = separation(assignment)

    if report.kit_separation < MIN_KIT_SEPARATION:
        report.warnings.append(
            f'the two kits are only {report.kit_separation:.0f} apart in colour, '
            'too close to separate reliably'
        )


def _find_participants(report: MatchReport, table: FrameTable) -> Callable[[int], bool]:
    """Who is actually playing; returns the `is_player` test every count uses.

    Before any statistic is taken. The detector returns people, and a touchline
    is full of people who are not in the match; every count after this is
    measured over whoever survives it.
    """
    report.participants = classify_participants(table)

    # Not a warning at any number above zero. Leaving a substitute out is the
    # module working, and `trustworthy` is `not warnings` — so saying so every
    # time would mean no report with a bench in shot could ever be trusted. It
    # only becomes a warning when the count stops looking like a touchline and
    # starts looking like the classifier eating the match.
    if len(report.participants.excluded) > MAX_QUIET_EXCLUSIONS:
        report.warnings.append(
            f'{len(report.participants.excluded)} tracked figures were left out '
            'as not playing, which is more than a touchline — check '
            'participants before trusting any count here'
        )
    return report.participants.is_player


def _clocks_and_phases(report: MatchReport, context: MatchContext) -> VideoClock:
    """The tagged log onto video time: the clock, in play or not, and the halves.

    The clock is built once, here, and everything that touches a tagged
    timestamp goes through it. The second half of the anchor comes out of the
    log itself — the clock reading the break froze at is where the second-half
    span starts — so only the video position has to be supplied. Phases are put
    onto video time once, here, rather than converting every timestamp that
    later meets them.
    """
    tag_log = context.tag_log
    tagged_periods = periods_from_log(tag_log) if tag_log else PeriodTable()
    clock = VideoClock.from_periods(
        tagged_periods,
        context.video_offset_s,
        context.second_half_video_s,
    )
    has_second_half = any(s.period == SECOND_HALF for s in tagged_periods.spans)
    if has_second_half and not clock.knows_break:
        report.warnings.append(
            'the log has a second half but nothing says where it kicks off in '
            'this video, so every second-half timestamp is placed as if the '
            'match never stopped for the interval'
        )

    report.phases = phases_from_log(tag_log).on_video(clock) if tag_log else None
    if report.phases is None:
        report.warnings.append(
            'no tagged log supplied, so stoppages count as possession — a '
            'throw-in reads as the taker holding the ball'
        )
    elif report.phases.timed_out:
        report.warnings.append(
            f'{report.phases.timed_out} stoppages in the log never had a '
            'restart tagged, and were capped rather than measured'
        )

    report.periods = tagged_periods.on_video(clock) if tag_log else None
    return clock


def _possession(
    report: MatchReport,
    table: FrameTable,
    calibration: Calibration | None,
    is_player,
    context: MatchContext,
    clock: VideoClock,
) -> list[FrameState]:
    """Possession, what was missed, and how often a holder was clear.

    Returns the prepared per-frame states, which territory is then taken from.
    """
    ball_by_frame = {r.frame_index: r.ball_xy for r in table.records if r.ball_xy is not None}
    # Ball positions in metres, when there is a homography to make them. This is
    # what lets territory be taken from the same per-frame answers possession
    # came from, rather than reconstructed next to them and left to drift.
    ball_m_by_frame = {}
    if calibration is not None:
        ball_m_by_frame = {index: calibration.to_pitch(*xy) for index, xy in ball_by_frame.items()}

    with report.timings.stage('possession'):
        states = build_states(
            [r.frame_index for r in table.records],
            ball_by_frame,
            {r.frame_index: r.boxes() for r in table.records},
            table.team_of,
            {r.frame_index: r.timestamp_s for r in table.records},
            is_player=is_player,
            ball_m_by_frame=ball_m_by_frame,
        )

        # Prepared once and shared. Smoothing and dead-ball marking are what turn
        # noisy per-frame guesses into the labels the possession split is built
        # from, and territory has to agree with that split rather than describe a
        # slightly different match.
        states = prepare_states(states, phases=report.phases)
        report.possession = summarise_possession(states, smooth_window=0)

    # What was missed, and whether that was anyone's fault. From the same
    # prepared states, so the split is a split of the very `no_ball_s` reported
    # beside it rather than a second count of the same thing arrived at
    # separately.
    report.blindness = blindness(
        states,
        phases=report.phases,
        tag_log=context.tag_log,
        clock=clock,
    )
    report.warnings.extend(blindness_warnings(report.blindness))

    clear = sum(1 for s in states if s.team in (TEAM_A, TEAM_B))
    report.clear_holder_share = clear / len(states) if states else 0.0

    if report.clear_holder_share < MIN_CLEAR_HOLDER_SHARE:
        report.warnings.append(
            f'a ball holder was identifiable in only {report.clear_holder_share:.0%} of frames'
        )
    return states


def _identify(
    report: MatchReport,
    table: FrameTable,
    colour_samples: dict[int, list[np.ndarray]],
    is_player,
    entries: dict | None = None,
) -> None:
    """Fragments back into people, so per-player figures have somebody to belong to.

    This does not name anyone — that stays a human job — but it turns a hundred
    tracks into a list short enough for a coach to work through.
    """
    # Timed as non-linear, and that is not a formality. `merge_tracks` is a
    # quadratic pass over the tracks, and the number of tracks grows with the
    # footage — so its cost grows faster than the clip it was measured on, and
    # any projection from a clip to a half is a floor rather than an estimate.
    with report.timings.stage('identity', scaling=SUPERLINEAR):
        if entries is not None:  # PIQ_LOOK_JOIN: the people step already made the entries
            report.clusters = clusters_from_entries(
                table,
                colour_samples,
                entries['entry_of_tid'],
                is_player=is_player,
                weak_entries=entries['weak'],
            )
        else:
            report.clusters = merge_tracks(
                table,
                colour_samples,
                is_player=is_player,
                confident_sightings=team_veto_sightings(),  # PIQ_TEAM_VETO=1; off unless set
            )

    # Each figure gets the best picture the pass cut of any fragment it was
    # built from. The budget runs after, not before: which cluster deserves the
    # bytes is only answerable once the fragments have been joined, since a
    # person split five ways is one row in the picker and not five.
    #
    # Deliberately not warned about when the budget bites. `trustworthy` is
    # `not warnings` (pitchiq/report_export.py), and a run whose briefest figures went
    # without a picture is not a run whose numbers are worse — it is the same
    # run with a smaller convenience. The picker says which rows have no
    # thumbnail, which is both the only place it matters and the only place
    # anyone can act on it.
    with report.timings.stage('thumbnails'):
        attach_thumbs(report.clusters, table.thumb_by_track)
        fit_budget(report.clusters)


def _touches_and_events(
    report: MatchReport,
    table: FrameTable,
    pitch: Pitch,
    context: MatchContext,
    defending_ends: dict[str, str],
    is_player,
    start_s: float = 0.0,
    map_keepers=None,
) -> None:
    """Keepers, touches, and everything built on them, and the goals from the kick-offs.

    `start_s` is where the half starts in the video, which is how the half's own kick-off
    is told from the ones after goals.
    """
    if map_keepers is None:
        report.keepers = identify_keepers(table, defending_ends)
    else:
        report.keepers = identify_keepers(table, manual=map_keepers(table, defending_ends))
        # Not 'manual': no person named them, and the page's note saying so has to stay.
        report.keepers.method = 'colour+position' if defending_ends else 'unavailable'

    with report.timings.stage('touches and events'):
        report.touches = segment_touches(table, is_player=is_player)
        report.events = derive_events(
            report.touches,
            table,
            pitch=pitch,
            orientation=context.orientation,
            period=context.period,
            side_of_team=context.side_of_team,
            keeper_tracks=report.keepers.all_tracks(),
            phases=report.phases,
            # Who counts as the same player. Identity ran above, so the
            # fragments are already grouped; handing the index over is what
            # stops a dribble reading as a chain of passes between strangers.
            identity=cluster_of_track(report.clusters),
        )
        # The goals: the shot rule rarely sees one go in, the kick-off after it always
        # happens. Each goal's shot, when one was found, has its outcome set to a goal.
        report.kickoffs = find_kickoffs(table, pitch)
        if report.kickoffs is not None:
            goals, notes = goals_from_kickoffs(report.kickoffs, start_s)
            report.goals, report.events = link_goals(goals, report.kickoffs, report.events)
            report.warnings.extend(notes)
    if defending_ends and report.keepers.all_tracks():
        report.keeper_stats = keeper_reports(
            report.events, report.keepers, pitch, defending_ends, goals=report.goals
        )


def _expected_goals(
    report: MatchReport,
    table: FrameTable,
    calibration: Calibration,
    context: MatchContext,
) -> None:
    """xG on every shot in the event log.

    Runs before `to_json` because the per-team and per-cluster xG totals are
    summed out of the event log at serialisation time. Attach first and both
    totals come out right with nothing else to change.
    """
    with report.timings.stage('expected goals'):
        xg_by_event, xg_warnings = xg_for_shots(
            report.events,
            table,
            calibration,
            context.orientation,
            context.period,
            context.side_of_team,
            report.keepers,
        )
        attach_xg(report.events, xg_by_event)
    report.warnings.extend(xg_warnings)


def _phase_of_play(report: MatchReport, pitch: Pitch, attacking_ends: dict[str, str]) -> None:
    """Possessions, rolled up per team into a phase-of-play funnel.

    Split into possessions once rather than each team re-splitting the same
    log: the boundaries are a property of the match, not of whoever is asking,
    and two teams disagreeing about where one possession ended would be a
    contradiction rather than a difference of view.
    """
    report.possessions = sequences(report.events, pitch, attacking_ends)
    for team in (TEAM_A, TEAM_B):
        funnel = phase_of_play(
            report.possessions,
            report.events,
            pitch,
            team,
            attacking_ends.get(team),
        )
        if funnel is not None:
            report.phase_of_play[team] = funnel


def _reconcile(
    report: MatchReport,
    calibration: Calibration | None,
    tag_log: list[dict],
    clock: VideoClock,
) -> None:
    """The two records, side by side.

    The goals are checked whatever else happened; the ball leaving play needs a
    calibration, because without one there is no boundary to cross. A disputed
    goal becomes a warning, and `trustworthy` is `not warnings`, so a run where
    the two records disagree about a goal correctly stops presenting itself as
    reliable.
    """
    report.reconciliation = reconcile(
        report.events,
        tag_log,
        trajectory=report.ball,
        calibration=calibration,
        clock=clock,
        goals=report.goals,
    )
    report.warnings.extend(warnings_for(report.reconciliation))


def _list_unmeasured_players(
    report: MatchReport,
    table: FrameTable,
    sightings: dict[int, tuple[np.ndarray, np.ndarray]],
) -> None:
    """Without a calibration: every track, with only how long it was seen."""
    report.warnings.append('no calibration supplied, so distance, speed and shape are unavailable')
    for track_id, (times, _) in sorted(sightings.items()):
        report.players.append(
            PlayerReport(
                track_id=track_id,
                team=table.team_of(track_id),
                minutes_tracked=(times[-1] - times[0]) / 60.0,
            )
        )


def _measure_players(
    report: MatchReport,
    table: FrameTable,
    calibration: Calibration,
    sightings: dict[int, tuple[np.ndarray, np.ndarray]],
) -> dict[int, PositionSeries]:
    """Movement and heatmap for every track; returns each track's smoothed path."""
    pitch = calibration.pitch
    error = calibration.holdout_error() or calibration.error()
    report.calibration_error_m = error.mean_m
    report.movement_available = True
    if not error.is_usable:
        report.warnings.append(
            f'calibration error is {error.summary()}, too high to trust positions'
        )

    series_by_track: dict[int, PositionSeries] = {}
    # Timed with a plain pair rather than the `with` block used elsewhere: the
    # loop is forty lines and wrapping it would reindent all of them to say the
    # same thing.
    movement_started = time.perf_counter()
    for track_id, (times, ground) in sorted(sightings.items()):
        if len(times) < 3:
            continue
        series = PositionSeries(
            track_id=track_id,
            timestamps_s=times,
            positions_m=calibration.to_pitch_many(ground),
        )
        # Measured before smoothing, because smoothing is exactly what it
        # detects the absence of. It is also the first number this pipeline has
        # ever produced about how good its own tracking is. Not on positions
        # smoothed upstream: there it reads a millimetre whatever the tracking
        # did, because the smoothing is exactly what it measures the absence of.
        noise_m = None if table.presmoothed else position_noise_m(series)

        # Broken at every gap and jump first, so nothing is smoothed across
        # either; then each piece smoothed once. The window follows the noise.
        # A fixed nine frames was right for a clean track and credited a
        # jittery one with 29 metres a minute it never ran; see SMOOTH_BANDS
        # for the fit. Choosing per track rather than per run matters because
        # the noise is per track — a player at the far touchline is projected
        # through a stretch of the homography that a player in the centre
        # circle never touches.
        stats, smoothed, window_s = track_movement(
            clean_track(series), noise_m=noise_m, smooth=not table.presmoothed
        )
        series_by_track[track_id] = smoothed
        if window_s is not None:
            report.smoothing_s[track_id] = window_s
        report.players.append(
            PlayerReport(
                track_id=track_id,
                team=table.team_of(track_id),
                movement=stats,
                heatmap=heatmap(smoothed, pitch.length_m, pitch.width_m),
                minutes_tracked=stats.minutes_tracked,
            )
        )

    report.timings.add('movement', time.perf_counter() - movement_started)
    return series_by_track


def _team_shapes(
    report: MatchReport,
    table: FrameTable,
    series_by_track: dict[int, PositionSeries],
    defending_ends: dict[str, str],
    pitch: Pitch,
) -> None:
    """Each team's shape, and how it drifted, from that team's own tracks.

    Measuring it over everyone on the pitch produces the bounding box of the
    match — two banks of players plus the referee — which is not a formation
    and cannot be compacted.

    The line height needs two things width and depth do not: the goal this
    team is defending, which only a human saying which cluster is which side
    can supply, and the keepers, who are dropped. `assign_teams` puts a keeper
    in UNKNOWN whenever his kit matches neither outfield kit, so on most
    footage he is not in `own` to begin with — but "most" is not "all", and a
    keeper in a strip close to his own outfield kit would otherwise sit among
    the deepest players at every instant and pull the line several metres back.
    """
    keeper_tracks = report.keepers.all_tracks()
    for team in (TEAM_A, TEAM_B):
        own = {
            track_id: series
            for track_id, series in series_by_track.items()
            if table.team_of(track_id) == team
        }
        end = defending_ends.get(team)
        report.shape[team] = team_shape(own, end, pitch, keeper_tracks) if own else {}
        # How it differed late in the window against early. None on a short
        # clip, where there is nothing either side of the split to average.
        drift = (
            shape_drift(own, defending_end=end, pitch=pitch, keeper_tracks=keeper_tracks)
            if own
            else None
        )
        if drift is not None:
            report.shape_drift[team] = drift


def _warn_on_impossible_shape(report: MatchReport, pitch: Pitch) -> None:
    """A team cannot be wider than the pitch or deeper than it is long.

    If it comes out that way the homography is wrong, or the camera moved after
    it was fitted — either way the metres are fiction, and saying so beats
    printing "126m deep" on a 105m pitch with a straight face.
    """
    for team, shape in report.shape.items():
        if not shape:
            continue
        impossible = [
            f'{shape["width_m"]:.0f}m wide on a {pitch.width_m:.0f}m pitch'
            if shape['width_m'] > pitch.width_m * 1.1
            else '',
            f'{shape["depth_m"]:.0f}m deep on a {pitch.length_m:.0f}m pitch'
            if shape['depth_m'] > pitch.length_m * 1.1
            else '',
        ]
        impossible = [x for x in impossible if x]
        if impossible:
            report.warnings.append(
                f'{team} shape is physically impossible ('
                + '; '.join(impossible)
                + ') — the calibration does not match this footage'
            )


def _resolve_period(
    report: MatchReport,
    given: str | None,
    start_s: float | None,
    end_s: float | None,
) -> str:
    """Which half this window is, and how much the answer can be trusted.

    The tagged log wins over the flag, which is the whole point. The flag is a
    default somebody has to remember to change; the log is a record of what
    somebody actually watched. Getting this wrong flips the pitch for every
    positional figure in the report and produces output that looks exactly as
    plausible as correct output, so the cheapest source is the wrong one to
    trust.

    Sets `report.period_source` to `'log'`, `'flag'` or `'default'` so a reader
    can see which of those happened rather than having to know the precedence.
    """
    begin = float(start_s or 0.0)
    finish = float(end_s) if end_s is not None else begin + float(report.duration_s or 0.0)
    covered = report.periods.covering(begin, finish) if report.periods else []

    if len(covered) > 1:
        # Nothing can be right for the whole of this. `dominant` is the least
        # wrong single answer and the warning says the rest out loud, because
        # the part on the other side of the break is mirrored and there is no
        # way to see that in the output.
        chosen = report.periods.dominant(begin, finish) or covered[0]
        report.period, report.period_source = chosen, 'log'
        report.warnings.append(
            'this window runs through the break — the tagged log has '
            f'{" and ".join(covered)} in it. Everything positional is drawn as '
            f'{chosen.replace("_", " ")}, so the other half of it is mirrored: '
            'process each half separately'
        )
        return chosen

    if len(covered) == 1:
        report.period, report.period_source = covered[0], 'log'
        if given and given != covered[0]:
            report.warnings.append(
                f'--period said {given} and the tagged log says {covered[0]}; '
                'the log wins, but one of the two is wrong and it is worth '
                'knowing which'
            )
        return covered[0]

    if report.periods:
        # A log with halves in it, none of which the window touches. The video
        # offset is the likeliest culprit, and it is the same number the dead
        # spans are shifted by — so this is quietly wrong for those too.
        report.warnings.append(
            'the tagged log has kickoffs in it but none of them lands inside '
            'the processed window — check the video offset, which also decides '
            'where the stoppages sit'
        )

    report.period = given or FIRST_HALF
    report.period_source = 'flag' if given else 'default'
    return report.period


def _defending_ends(
    orientation: MatchOrientation,
    side_of_team: dict[str, str] | None,
    period: str,
) -> dict[str, str]:
    """Which goal each colour cluster is protecting this period.

    Empty unless somebody has said which cluster is which side. Vision can tell
    two kits apart; it has no way to know which one is the home team, and
    without that there is no way to know which goal anyone is defending.
    """
    if not side_of_team:
        return {}
    return {
        team: orientation.defending_end(side, period)
        for team, side in side_of_team.items()
        if side in ('us', 'them')
    }


def _no_touches_reason(report: MatchReport) -> str:
    """Say *why* nothing was found, rather than assuming.

    An earlier version of this warning asserted the ball had been detected in a
    minority of frames — which was sometimes flatly contradicted by the ball
    figure printed two lines above it. There are two quite different failures
    here and they need different fixes: not seeing the ball is a detector
    problem, and seeing something that is never near a player means those
    detections are not the ball at all.
    """
    tail = ' Every event count below is therefore zero.'

    if report.ball_seen_share < 0.5:
        return (
            f'no touches found — the ball was only detected in '
            f'{report.ball_seen_share:.0%} of frames, so there was little to '
            f'work from.{tail}'
        )
    if report.clear_holder_share < MIN_CLEAR_HOLDER_SHARE:
        return (
            f'no touches found — the ball was detected in '
            f'{report.ball_seen_share:.0%} of frames, but almost never near a '
            'player, which usually means those detections are something else.' + tail
        )
    return (
        'no touches found despite usable ball and player coverage — worth '
        'checking against the video before trusting the thresholds.' + tail
    )


# PIQ_LOOK_JOIN: cutting a track into one piece per person drops the straight line `clean_track`
# drew across the gap where the cut falls (CUTSTATS: -12.7% of all distance over six halves,
# -11% to -16% a half). A fall of more than this share of the half's distance is not that.
PARITY_WARN_SHARE = 0.25


def _distance_parity(
    report: MatchReport, series_by_track: dict[int, PositionSeries], base_of_tid: dict | None
) -> None:
    """The people step's distance next to what the uncut tracks would have measured.

    Each cut piece is a track of its own, so no line is drawn across a cut. The same pieces put
    back in one track per map track (`base_of_tid`: each piece's uncut stats id) and cleaned again
    give
    what the half would have shown without the cut; the difference is printed, and a fall of
    more than `PARITY_WARN_SHARE` of the half's distance is a warning (the cuts took more than
    gaps)."""
    if not base_of_tid:
        return
    by_base: dict[int, list[int]] = {}
    for tid in series_by_track:
        by_base.setdefault(base_of_tid.get(tid, tid), []).append(tid)
    distance = {p.track_id: p.movement.distance_m for p in report.players if p.movement}
    total = sum(distance.values())
    cut_m = joined_m = 0.0
    n_cut = 0
    for base, tids in by_base.items():
        if len(tids) < 2:
            continue
        n_cut += 1
        t = np.concatenate([series_by_track[i].timestamps_s for i in tids])
        p = np.concatenate([series_by_track[i].positions_m for i in tids])
        order = np.argsort(t, kind='stable')
        joined = PositionSeries(base, t[order], p[order])
        stats, _, _ = track_movement(clean_track(joined), noise_m=None, smooth=False)
        cut_m += sum(distance.get(i, 0.0) for i in tids)
        joined_m += stats.distance_m
    uncut = total - cut_m + max(joined_m, cut_m)
    change = total / uncut - 1.0 if uncut > 0 else 0.0
    print(
        f'distance parity: {total:.0f} m over the cut pieces, {uncut:.0f} m had the tracks not '
        f'been cut ({change:+.1%}; the lines across {n_cut} cut tracks)',
        flush=True,
    )
    if change < -PARITY_WARN_SHARE:
        report.warnings.append(
            f"the people step cut tracks that took {-change:.0%} of the half's distance "
            f'(expected about 13%): check the cuts before trusting per-player distance'
        )


# PIQ_LOOK_JOIN: an entry is a row a coach is shown once it has been seen this long (the run's
# `--min-minutes 1`; residual and un-personed entries have the same floor already).
LISTED_MIN_SEEN_S = 60.0


def _listing_split(
    report: MatchReport,
    sightings: dict,
    entries: dict,
    fps: float,
    min_seen_s: float = LISTED_MIN_SEEN_S,
) -> None:
    """Print the half's seen minutes and distance in the entries a coach is shown, and in the ones
    left out (entries seen under a minute, and pieces that belong to no entry). Prints only: no
    figure in the report changes. `_distance_parity` compares pieces with the same pieces joined;
    this is the distance that sits on rows nobody lists, which a player's row total misses."""
    distance = {p.track_id: p.movement.distance_m for p in report.players if p.movement}
    entry_of = entries['entry_of_tid']
    seen: dict[int | None, float] = {}
    metres: dict[int | None, float] = {}
    for tid, (stamps, _) in sightings.items():
        key = entry_of.get(tid)
        seen[key] = seen.get(key, 0.0) + len(stamps) / fps
        metres[key] = metres.get(key, 0.0) + distance.get(tid, 0.0)
    shown = [k for k in seen if k is not None and seen[k] >= min_seen_s]
    kept = set(shown)
    left = [k for k in seen if k not in kept]
    s_min = sum(seen[k] for k in shown) / 60.0
    l_min = sum(seen[k] for k in left) / 60.0
    s_m = sum(metres[k] for k in shown)
    l_m = sum(metres[k] for k in left)
    share = l_m / (s_m + l_m) if s_m + l_m > 0 else 0.0
    print(
        f'listing: {len(shown)} entries shown ({s_min:.0f} min seen, {s_m / 1000:.1f} km); '
        f'{len(left)} left out ({l_min:.0f} min seen, {l_m / 1000:.1f} km, {share:.0%} of '
        "the half's distance): a player's row total misses what sits in the ones left out",
        flush=True,
    )


def _warn_on_fragmentation(report: MatchReport) -> None:
    """Say so when there are far more tracks than there were players.

    A match has about 22 people on the pitch. Many more tracks than that means
    one player is being counted as several, and every per-track figure in the
    report is a fragment of a player rather than a player.
    """
    if len(report.players) > 40:
        report.warnings.append(
            f'{len(report.players)} tracks for a match with ~22 players — '
            'per-player figures are fragments, not totals'
        )


def _sightings_by_track(
    table: FrameTable,
    is_player=None,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Group the frame table into per-track (timestamps, ground points).

    Ground points rather than box centres: a homography maps the plane the
    players stand on, so projecting the middle of a body puts them several
    metres up-pitch of where they are.

    Anyone `is_player` rejects is dropped here, which is upstream of both the
    per-player reports and the clustering — so a substitute never becomes a
    figure a coach is asked to put a name to.
    """
    times: dict[int, list[float]] = {}
    points: dict[int, list[tuple[float, float]]] = {}

    for record in table.records:
        for box in record.player_boxes():
            if is_player is not None and not is_player(box.track_id):
                continue
            times.setdefault(box.track_id, []).append(record.timestamp_s)
            points.setdefault(box.track_id, []).append(box.ground_point)

    return {
        track_id: (
            np.array(stamps, dtype=np.float64),
            np.array(points[track_id], dtype=np.float64),
        )
        for track_id, stamps in times.items()
        if len(stamps) >= MIN_TRACK_FRAMES
    }


# Frames per decode batch. Sized so the model gets enough work to keep the GPU
# busy while the memory held at any moment stays a fixed cost — 16 720p frames
# is about 45 MB, whatever the length of the match.
BATCH_FRAMES = 16


def _stream_batches(
    video_path: Path,
    fps: float,
    start_s: float,
    end_s: float | None,
) -> Iterator[tuple[int, list[np.ndarray]]]:
    """Yield (absolute_frame_index, frames), letting each batch go out of scope.

    Indices are absolute frame numbers in the source video, not offsets into the
    window, because seeking does not land where you ask. cv2's
    CAP_PROP_POS_FRAMES seek goes to the nearest keyframe — asking for frame 30
    of a compressed clip can land on 26 — so a caller that assumed the first
    frame sat exactly at start_s would date every event a fraction of a second
    wrong. That matters here: this output has to line up with a hand-tagged
    match log. Reporting the true frame number lets the caller compute honest
    timestamps.

    Reads sequentially rather than seeking per frame: consecutive reads are what
    a decoder is fast at, and every frame in the window is wanted anyway.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f'Could not open video: {video_path}')

    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(start_s * fps))
        # Where the seek actually landed, which is not necessarily where it was
        # sent. Everything downstream is dated from this.
        index = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        last_wanted = int((end_s * fps)) if end_s is not None else None

        batch: list[np.ndarray] = []
        batch_start = index
        while last_wanted is None or index < last_wanted:
            ok, frame = cap.read()
            if not ok:
                break
            batch.append(frame)
            index += 1
            if len(batch) == BATCH_FRAMES:
                yield batch_start, batch
                batch = []
                batch_start = index
        if batch:
            yield batch_start, batch
    finally:
        cap.release()
