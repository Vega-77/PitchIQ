"""Turn tracked positions into the numbers a coach cannot get by watching.

Everything here operates in pitch metres, so it depends on a calibration. The
headline outputs — distance covered, top speed, sprint count — are what the
roadmap promises the halftime report, and they are also the easiest numbers in
the whole project to get quietly, badly wrong.

The trap is jitter. A detection box wobbles a few pixels frame to frame even
when the player is standing still, and every wobble looks like movement. At
30fps a 0.2m wobble accumulates 6m/s of phantom speed and kilometres of
phantom distance over a match. Smoothing is therefore not a polish step, it is
load-bearing: without it these figures are not merely imprecise, they are
fiction. `smooth_positions` and the speed ceiling below exist for that reason.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from .pitch import Pitch
from .zones import defensive_line_m

# Nobody outruns this. Anything above it is a tracking error — usually an
# identity switch teleporting a track across the pitch — not a fast player.
# Usain Bolt peaked around 12.4 m/s; a very quick footballer tops out near 10.
MAX_PLAUSIBLE_SPEED_MS = 12.0

# The conventional sprint threshold in football analytics, ~25.2 km/h.
SPRINT_THRESHOLD_MS = 7.0

# A sprint has to last a moment to count; a single frame over the line is noise.
MIN_SPRINT_DURATION_S = 0.5

# Top speed is the fastest a player covered ground over this long, not the
# fastest single step. One step at 30fps is a few centimetres, and its speed is
# the tracker's wobble as much as the player: on Woodbridge (session step 3.7)
# every player seen five minutes or more topped out at 40-43 km/h, just under
# the ceiling above, all of it one-frame steps beside a gap or a jump.
TOP_SPEED_WINDOW_S = 1.0


def top_full_window_on() -> bool:
    """PIQ_TOP_FULL_WINDOW=1: top speed comes only from clean pieces of a full window or more.

    Off by default. A piece shorter than TOP_SPEED_WINDOW_S is otherwise measured over its own
    length, and those fragments (a jittery stretch cut at the 12 m/s ceiling) are 63 of the 74
    top speeds above 36 km/h on the six development halves (s4-3 topspeed SPEED.md, F1)."""
    return os.environ.get('PIQ_TOP_FULL_WINDOW', '0') == '1'


# Two samples further apart than this many of the track's usual intervals are
# a gap: the player was not seen in between. `clean_track` breaks the track
# there, so nothing is smoothed across it.
GAP_INTERVALS = 1.5

# ---------------------------------------------------------------- bursts
#
# A burst is a speed gain across a span, never a second derivative: a
# frame-to-frame acceleration is all noise. Why: docs/design/metrics.md, "Bursts".

# How long a burst is measured over.
ACCEL_WINDOW_S = 1.0

# Sustained across that span to count. Elite footballers reach 6-8 m/s² for a
# fraction of a second; held for a full second, 2 m/s² is already a hard
# acceleration — it is 2 m/s of extra pace, walk to jog to run.
MIN_ACCEL_MS2 = 2.0

# Burst speeds get a one-second smoothing of their own, longer than distance's.
# The measurements: docs/design/metrics.md, "Burst smoothing window".
ACCEL_SMOOTH_S = 1.0

# Above this much positional noise, the burst count is refused rather than
# reported. Measured per track, from the track itself — see `position_noise_m`.
MAX_ACCEL_NOISE_M = 0.30

# ------------------------------------------------- how long to smooth for
#
# The distance window follows each track's measured wobble: SMOOTH_BANDS maps
# noise in metres to a window in seconds, fitted on synthetic ground truth. The
# trade (phantom distance against cut corners) and the tables:
# docs/design/metrics.md, "How long to smooth for".
SMOOTH_BANDS = ((0.075, 0.5), (0.15, 0.7), (float('inf'), 1.0))

# When nothing measured the noise — a track too short to take a second
# difference of — the middle band. Guessing low invents distance and guessing
# high erases it, and the middle is wrong by less than either.
DEFAULT_SMOOTH_S = 0.7

# The fewest samples a smoothing window may contain and still be an average.
# Why three: docs/design/metrics.md, "Samples per window".
MIN_SAMPLES_IN_WINDOW = 3


def min_sample_hz(bands=SMOOTH_BANDS) -> float:
    """The slowest frame rate every smoothing band still survives.

    Set by the narrowest band, because that is the strictest requirement and
    which band a track lands in is not known until its wobble is measured. At
    the current fit that is 0.5s, so three samples means six a second.

    This is the floor on *sampling*, and it is a fact about the smoothing
    rather than about football — which is why it lives here beside the bands
    rather than in the sampler.
    """
    narrowest = min(seconds for _, seconds in bands)
    return MIN_SAMPLES_IN_WINDOW / narrowest if narrowest > 0 else 0.0


def sampling_warnings(sample_fps: float | None) -> list[str]:
    """Whether a run read too few frames a second for the window to work.

    Worded around the figure that actually breaks. Distance and speed are still
    about right below the floor — measured at −1.3% and −3.2% at one frame a
    second — and saying "the numbers are wrong" would send a reader to doubt
    the wrong ones. What goes is the burst count, in both directions: four a
    minute invented at two frames a second and seven a minute missed at one.
    """
    floor = min_sample_hz()
    if not sample_fps or sample_fps <= 0 or sample_fps >= floor:
        return []
    return [
        f'analysed at {sample_fps:.1f} frames a second, below the {floor:.0f} '
        f'the smoothing window needs — distance and speed are still about '
        f'right, but the burst count is reporting wobble rather than football'
    ]


@dataclass
class PositionSeries:
    """One track's path across the pitch, in metres."""

    track_id: int
    timestamps_s: np.ndarray
    positions_m: np.ndarray  # (N, 2)

    def __len__(self) -> int:
        return len(self.timestamps_s)


@dataclass
class MovementStats:
    """One player's distance, speeds, sprints and accelerations, from the smoothed path."""

    track_id: int
    distance_m: float = 0.0
    top_speed_ms: float = 0.0
    sprint_count: int = 0
    sprint_distance_m: float = 0.0
    # None, not zero, when the track is shorter than one burst window: a
    # player watched for half a second did not fail to accelerate.
    accelerations: int | None = None
    top_acceleration_ms2: float | None = None
    # How much the raw position wobbled. None when nobody measured it.
    position_noise_m: float | None = None
    minutes_tracked: float = 0.0
    # False only under PIQ_TOP_FULL_WINDOW=1 when no clean piece was a full window long: there
    # is then no top speed to show (`top_speed_ms` stays 0.0 and means nothing).
    top_speed_seen: bool = True
    # Spikes dropped, jumps broken at and steps over the ceiling left out. A
    # high count means the tracking struggled. `track_movement` sums it over a
    # track's pieces and the tests pin that jumps are dropped; no report shows it.
    discarded_frames: int = 0
    # None with PIQ_RUN_RATE=0, else: metres over the steps where the player was seen, the
    # path averaged over RUN_RATE_WINDOW_S, and the seconds those pieces cover. No line
    # across a gap. Metres a minute is made from this pair; `distance_m` is not.
    seen_distance_m: float | None = None
    seen_s: float | None = None

    @property
    def top_speed_kmh(self) -> float:
        return self.top_speed_ms * 3.6


def smoothing_window_s(noise_m: float | None) -> float:
    """How long to smooth a track whose wobble has been measured.

    See SMOOTH_BANDS above for the measurement this is read off. The window is
    in seconds rather than frames because it is a claim about the player — how
    long a real movement takes — and not about the camera. Written as a frame
    count, as it was, the same code smooths for half as long again the moment
    anyone subsamples the video to save compute, and every distance figure
    moves without a line changing.
    """
    if noise_m is None or not np.isfinite(noise_m) or noise_m < 0:
        return DEFAULT_SMOOTH_S
    for ceiling, window_s in SMOOTH_BANDS:
        if noise_m < ceiling:
            return window_s
    return SMOOTH_BANDS[-1][1]


def phantom_m_per_minute(noise_m: float | None, window_s: float, fps: float = 30.0) -> float | None:
    """Metres a minute a motionless player is credited with, at this smoothing.

    Exact rather than fitted: smoothing white noise of size σ over W frames
    leaves neighbouring samples correlated (W-1)/W, so the step between two of
    them has size σ√2/W per axis and its 2D magnitude averages σ√π/W. Sixty
    seconds of those steps is the figure below, and it matches the measured
    tables to three figures.

    This exists because the browser used to hold the same number as a constant,
    which was true only while the window was one. The window now follows the
    noise, so the rate is no longer proportional to the noise, and the only
    place that knows both is here.
    """
    if noise_m is None or noise_m <= 0 or window_s <= 0 or fps <= 0:
        return None
    frames = max(1.0, round(window_s * fps))
    return float(60.0 * fps * noise_m * np.sqrt(np.pi) / frames)


def smooth_positions(series: PositionSeries, window: int = 5) -> PositionSeries:
    """Moving-average smoothing over the position series.

    A plain centred moving average, deliberately: a Kalman filter would model
    velocity more gracefully, but it needs tuning that cannot be validated
    without ground-truth tracks, and an untuned filter can lag hard during
    direction changes — exactly the moments that matter. This is honest about
    being crude and has no hidden parameters to get wrong.

    The ends are extended by reflecting the path through its own endpoint, not
    by repeating that endpoint. Repeating it pins the last position and drags
    the average toward it, which shortens every track by a fixed amount at each
    end — 1.29m at a one-second window, paid once per fragment, and the tracker
    hands over 3.4 fragments per player. Reflecting oddly extends the straight
    line the player was on instead, which costs exactly nothing on a straight
    run at any window, even one as long as a third of the track. The price is a
    little extra noise at the very ends, measured at 0.14m per fragment against
    the 1.29m of real path it stops throwing away.
    """
    n = len(series)
    if n < 3 or window < 2:
        return series

    window = min(window, n if n % 2 else n - 1)
    if window % 2 == 0:
        window -= 1
    if window < 3:
        return series

    pad = window // 2
    padded = np.pad(
        series.positions_m,
        ((pad, pad), (0, 0)),
        mode='reflect',
        reflect_type='odd',
    )
    kernel = np.ones(window) / window

    smoothed = np.column_stack(
        [
            np.convolve(padded[:, 0], kernel, mode='valid'),
            np.convolve(padded[:, 1], kernel, mode='valid'),
        ]
    )

    return PositionSeries(series.track_id, series.timestamps_s, smoothed)


def position_noise_m(series: PositionSeries) -> float | None:
    """How much the tracked position wobbles frame to frame, in metres.

    Nothing in this project has ever measured this, and almost every figure the
    pipeline produces depends on it — see the tables above, and the phantom
    distance a still player accumulates.

    Estimated from the **second** difference of position, which is what
    separates a wobble from a movement: a real trajectory is smooth, so its
    second difference is the acceleration times dt² — about 0.01 m for a hard
    acceleration at 30fps — while white noise of size σ produces second
    differences of σ√6. Taking a median rather than a mean is what makes it
    survive the real accelerations mixed in: they are the minority of frames,
    and a median ignores a minority.

    For noise of size σ, median|Δ²x| = 0.6745·σ·√6 = 1.652σ. Recovered within
    1.5% at every level from 0.02 m to 0.20 m on synthetic tracks.

    **Must be given the raw series, before smoothing.** A moving average
    correlates neighbouring samples, which is precisely what this measures the
    absence of; run on a smoothed series it reports a fraction of the truth.
    """
    if len(series) < 3:
        return None

    second = np.diff(series.positions_m, n=2, axis=0)
    if not len(second):
        return None

    # Per axis and combined, because the homography stretches the two
    # differently — a metre across the pitch is not a metre up it, at the far
    # touchline especially.
    per_axis = [float(np.median(np.abs(second[:, axis])) / 1.652) for axis in (0, 1)]
    return float(np.hypot(*per_axis) / np.sqrt(2))


def smooth_for_noise(series: PositionSeries, noise_m: float | None) -> tuple[PositionSeries, float]:
    """Smooth a track over the window its own measured wobble calls for.

    Returns the smoothed series and the window actually used, in seconds. The
    caller wants both — the window is a fact about how the figures were made
    and belongs in the report beside them, not only in this module's head.

    One function rather than a band lookup plus a frame conversion plus a call,
    because those three have to agree and there is no reason for anywhere else
    to hold two thirds of that.
    """
    window_s = smoothing_window_s(noise_m)
    return smooth_positions(series, _window_for(series, window_s)), window_s


RUN_RATE_WINDOW_S = 0.7
RUN_RATE_ENV = 'PIQ_RUN_RATE'
RUN_RATE_DEFAULT = '1'


def run_rate_on(env=None) -> bool:
    """Each player also gets seen metres and seen seconds. On by default; PIQ_RUN_RATE=0
    switches it off. A report keeps them only for a half placed by the linked camera
    (`balltrack.camera.seen_pair`)."""
    return ((os.environ if env is None else env).get(RUN_RATE_ENV) or RUN_RATE_DEFAULT) == '1'


def seen_movement(pieces: list[PositionSeries], max_speed_ms: float) -> tuple[float, float]:
    """(metres, seconds) over the pieces' own steps: nothing is drawn from one piece to the
    next. Steps over `max_speed_ms` add no metres."""
    metres = seconds = 0.0
    for piece in pieces:
        if len(piece) < 2:
            continue
        path = smooth_positions(piece, _window_for(piece, RUN_RATE_WINDOW_S))
        step = np.hypot(*np.diff(path.positions_m, axis=0).T)
        dt = np.diff(path.timestamps_s)
        metres += float(step[(dt > 0) & (step <= max_speed_ms * dt)].sum())
        seconds += float(path.timestamps_s[-1] - path.timestamps_s[0])
    return metres, seconds


def _window_for(series: PositionSeries, seconds: float) -> int:
    """A smoothing window in frames, from one in seconds."""
    if len(series) < 2:
        return 0
    dt = float(np.median(np.diff(series.timestamps_s)))
    if dt <= 0:
        return 0
    return int(round(seconds / dt))


@dataclass
class CleanTrack:
    """One track cut into the stretches that are each one continuous movement.

    `pieces` have no gap and no jump inside them, and no spikes. `crossed_m` is
    the straight line across each gap between pieces that a player could have
    run: they were somewhere along the way, so the line is the least they
    covered. A jump is not crossed — it is an identity switch or a glitch, and
    its length is nobody's running.
    """

    track_id: int
    pieces: list[PositionSeries]
    start_s: float = 0.0
    end_s: float = 0.0
    crossed_m: float = 0.0
    spikes: int = 0
    jumps: int = 0
    gaps: int = 0


def clean_track(series: PositionSeries, max_speed_ms: float = MAX_PLAUSIBLE_SPEED_MS) -> CleanTrack:
    """Remove spikes, then break the track at every gap and every jump.

    - A **spike** is one sample out of reach of both neighbours (each step to it
      faster than anyone runs) whose neighbours are within reach of each other:
      the track went somewhere and came straight back. The sample is dropped.
    - A **jump** is a step faster than `max_speed_ms` that stays. The track is
      broken there and the step counts for nothing.
    - A **gap** is two samples more than GAP_INTERVALS usual intervals apart.
      The track is broken there too, crossed in a straight line if that line is
      runnable, else counted as a jump.

    Why break rather than drop the step and carry on, as `movement_stats` does:
    whatever smooths the track next averages across the break. Averaged across
    a gap, the metres covered while unseen land on the few seen frames either
    side, those steps go over the ceiling, and they are thrown away as jumps.
    On Woodbridge that lost a quarter of every distance (session step 3.7).
    """
    t, P = series.timestamps_s, series.positions_m
    n = len(series)
    if n < 2:
        span = (float(t[0]), float(t[0])) if n else (0.0, 0.0)
        return CleanTrack(series.track_id, [series] if n else [], *span)
    start_s, end_s = float(t[0]), float(t[-1])

    dt = np.diff(t)
    # Gaps are judged on the track as it came, so the step left where a spike
    # was dropped (two intervals long) is not mistaken for one.
    gap = dt > GAP_INTERVALS * float(np.median(dt))
    step = np.linalg.norm(np.diff(P, axis=0), axis=1)
    fast = step > max_speed_ms * np.maximum(dt, 1e-9)
    spikes = 0
    if n >= 3:
        across = np.linalg.norm(P[2:] - P[:-2], axis=1)
        reach = across <= max_speed_ms * (t[2:] - t[:-2])
        spike = np.r_[False, fast[:-1] & fast[1:] & reach, False]
        # A run of spikes that touch is not a spike, it is a stretch somewhere
        # else; each would be judged against a neighbour that is itself out.
        spike[1:-1] &= ~(spike[:-2] | spike[2:])
        spikes = int(spike.sum())
        if spikes:
            kept = np.flatnonzero(~spike)
            gaps_before = np.r_[0, np.cumsum(gap)]
            gap = gaps_before[kept[1:]] - gaps_before[kept[:-1]] > 0
            t, P = t[kept], P[kept]
            dt = np.diff(t)
            step = np.linalg.norm(np.diff(P, axis=0), axis=1)
            fast = step > max_speed_ms * np.maximum(dt, 1e-9)

    breaks = np.flatnonzero(gap | fast)
    edges = np.r_[0, breaks + 1, len(t)]
    pieces = [
        PositionSeries(series.track_id, t[a:b], P[a:b]) for a, b in zip(edges[:-1], edges[1:])
    ]
    crossed = gap & ~fast
    return CleanTrack(
        series.track_id,
        pieces,
        start_s,
        end_s,
        crossed_m=float(step[crossed].sum()),
        spikes=spikes,
        jumps=int(fast.sum()),
        gaps=int(crossed.sum()),
    )


def track_movement(
    track: CleanTrack,
    noise_m: float | None = None,
    smooth: bool = True,
    max_speed_ms: float = MAX_PLAUSIBLE_SPEED_MS,
) -> tuple[MovementStats, PositionSeries, float | None]:
    """Movement for a cleaned track: each piece smoothed (once) on its own and measured.

    `smooth=False` is for positions something upstream already smoothed — the
    top-down map's RTS smoother (`topdown.smooth`) — so they are not smoothed a
    second time. Returns the stats, the pieces joined back into one path for
    the heatmap and the team shapes, and the window used (None when not
    smoothed here).
    """
    window_s = smoothing_window_s(noise_m) if smooth else None
    pieces = [smooth_for_noise(p, noise_m)[0] if smooth else p for p in track.pieces]
    stats = MovementStats(track_id=track.track_id, position_noise_m=noise_m)
    stats.minutes_tracked = float((track.end_s - track.start_s) / 60.0)
    stats.distance_m = track.crossed_m
    stats.discarded_frames = track.spikes + track.jumps
    bursts, hardest = [], []
    full_only = top_full_window_on()
    if full_only:
        stats.top_speed_seen = False
    for piece in pieces:
        if len(piece) < 2:
            continue
        one = movement_stats(piece, max_speed_ms=max_speed_ms, noise_m=noise_m)
        stats.distance_m += one.distance_m
        if not full_only:
            stats.top_speed_ms = max(stats.top_speed_ms, one.top_speed_ms)
        elif piece.timestamps_s[-1] - piece.timestamps_s[0] >= TOP_SPEED_WINDOW_S - 1e-9:
            stats.top_speed_ms = max(stats.top_speed_ms, one.top_speed_ms)
            stats.top_speed_seen = True
        stats.sprint_count += one.sprint_count
        stats.sprint_distance_m += one.sprint_distance_m
        stats.discarded_frames += one.discarded_frames
        if one.accelerations is not None:
            bursts.append(one.accelerations)
        if one.top_acceleration_ms2 is not None:
            hardest.append(one.top_acceleration_ms2)
    if run_rate_on():
        # From the pieces as they came in, so the figure is smoothed by its own window only.
        stats.seen_distance_m, stats.seen_s = seen_movement(track.pieces, max_speed_ms)
    if bursts:
        stats.accelerations = int(sum(bursts))
    if hardest:
        stats.top_acceleration_ms2 = float(max(hardest))
    if pieces:
        joined = PositionSeries(
            track.track_id,
            np.concatenate([p.timestamps_s for p in pieces]),
            np.concatenate([p.positions_m for p in pieces]),
        )
    else:
        joined = PositionSeries(track.track_id, np.zeros(0), np.zeros((0, 2)))
    return stats, joined, window_s


def _top_speed(series: PositionSeries, max_speed_ms: float) -> float:
    """The fastest ground covered over TOP_SPEED_WINDOW_S, as a speed.

    Net displacement across the window, so a wobble inside it cancels rather
    than adds. A track shorter than the window is measured across its whole
    length. Windows over `max_speed_ms` are left out, as steps are.
    """
    t, P = series.timestamps_s, series.positions_m
    if len(t) < 2:
        return 0.0
    ends = np.searchsorted(t, t + TOP_SPEED_WINDOW_S - 1e-9, side='left')
    ok = ends < len(t)
    if not np.any(ok):
        starts, ends = np.array([0]), np.array([len(t) - 1])
    else:
        starts, ends = np.flatnonzero(ok), ends[ok]
    span = t[ends] - t[starts]
    good = span > 1e-6
    if not np.any(good):
        return 0.0
    speed = np.linalg.norm(P[ends[good]] - P[starts[good]], axis=1) / span[good]
    speed = speed[speed <= max_speed_ms]
    return float(speed.max()) if len(speed) else 0.0


def movement_stats(
    series: PositionSeries,
    max_speed_ms: float = MAX_PLAUSIBLE_SPEED_MS,
    sprint_threshold_ms: float = SPRINT_THRESHOLD_MS,
    accel_window_s: float = ACCEL_WINDOW_S,
    min_accel_ms2: float = MIN_ACCEL_MS2,
    noise_m: float | None = None,
) -> MovementStats:
    """Distance, speed and sprints from a smoothed series, one continuous stretch of it.

    A whole track goes through `clean_track` and `track_movement` instead, which
    break it at gaps and jumps before anything is smoothed or measured.

    `noise_m` is `position_noise_m` measured on the **raw** series, before this
    one was smoothed. Given it, the burst count is refused above
    MAX_ACCEL_NOISE_M rather than reported as a number nobody could act on.
    Left out, the bursts are reported and the caller has said, in effect, that
    it does not know how noisy its input was.
    """
    stats = MovementStats(track_id=series.track_id)
    if len(series) < 2:
        return stats

    deltas = np.diff(series.positions_m, axis=0)
    steps_m = np.linalg.norm(deltas, axis=1)
    dt = np.diff(series.timestamps_s)

    valid = dt > 1e-6
    speeds = np.zeros_like(steps_m)
    speeds[valid] = steps_m[valid] / dt[valid]

    # Drop implausible jumps rather than letting one identity switch dominate
    # the total. Counted and reported, because a high count means the tracking
    # is struggling and the whole figure deserves suspicion.
    plausible = speeds <= max_speed_ms
    stats.discarded_frames = int(np.sum(~plausible))

    if not np.any(plausible):
        return stats

    good_steps = steps_m[plausible]
    good_speeds = speeds[plausible]
    good_dt = dt[plausible]

    stats.distance_m = float(np.sum(good_steps))
    stats.top_speed_ms = _top_speed(series, max_speed_ms)
    stats.minutes_tracked = float((series.timestamps_s[-1] - series.timestamps_s[0]) / 60.0)

    sprints, sprint_distance = _find_sprints(good_speeds, good_dt, good_steps, sprint_threshold_ms)
    stats.sprint_count = sprints
    stats.sprint_distance_m = sprint_distance

    stats.position_noise_m = noise_m
    if noise_m is not None and noise_m > MAX_ACCEL_NOISE_M:
        # Left as None. A burst count from a track this noisy is a count of the
        # noise, and it would sit on a player's card looking exactly like a
        # count of their runs.
        return stats

    # Bursts get their own, much longer smoothing than distance did, for the
    # reasons measured at the top of this module. Applied on top of whatever
    # the caller already did, which only ever helps.
    eased = smooth_positions(series, _window_for(series, ACCEL_SMOOTH_S))
    burst_speeds, burst_times = _speed_series(eased, max_speed_ms)
    bursts, hardest = _find_bursts(
        burst_times,
        burst_speeds,
        accel_window_s,
        min_accel_ms2,
    )
    stats.accelerations = bursts
    stats.top_acceleration_ms2 = hardest

    return stats


def _speed_series(
    series: PositionSeries,
    max_speed_ms: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Speeds and the moments they belong to.

    At the midpoint of each step, not at either end: a speed measured between
    two frames happened between them, and pinning it to one of them shifts
    every burst half a frame in that direction.
    """
    steps = np.linalg.norm(np.diff(series.positions_m, axis=0), axis=1)
    dt = np.diff(series.timestamps_s)
    mids = (series.timestamps_s[:-1] + series.timestamps_s[1:]) / 2.0

    valid = dt > 1e-6
    speeds = np.zeros_like(steps)
    speeds[valid] = steps[valid] / dt[valid]

    keep = valid & (speeds <= max_speed_ms)
    return speeds[keep], mids[keep]


def _find_bursts(
    times_s: np.ndarray,
    speeds: np.ndarray,
    window_s: float,
    min_accel_ms2: float,
) -> tuple[int | None, float | None]:
    """Count the hard accelerations, and find the hardest.

    A burst is a speed gain sustained across `window_s`, not an instantaneous
    second derivative — see the note at the top of this module for why that
    distinction is the whole design.

    Counted **without overlap**: one acceleration is one acceleration, and a
    window sliding through it frame by frame would report thirty. Once a burst
    is taken the search resumes at the end of it, so a long continuous
    acceleration counts once per window it fills, which is the honest reading —
    two seconds of hard running is two seconds of hard running.

    Returns (None, None) when the track never spans a whole window. That is
    different from a player who was watched and did not accelerate.
    """
    n = len(times_s)
    if n < 2 or times_s[-1] - times_s[0] < window_s:
        return None, None

    # Every window at once. searchsorted rather than a scan because a 45-minute
    # track at 30fps is eighty thousand samples and this runs per player.
    ends = np.searchsorted(times_s, times_s + window_s, side='left')
    usable = ends < n
    if not np.any(usable):
        return None, None

    starts = np.flatnonzero(usable)
    ends = ends[usable]
    accel = (speeds[ends] - speeds[starts]) / (times_s[ends] - times_s[starts])

    # The hardest is taken over every window, including the ones the count
    # below steps over. A maximum that depended on where the counting happened
    # to land would not be a maximum.
    hardest = float(np.max(accel))

    # Counted **without overlap**: one acceleration is one acceleration, and a
    # window sliding through it frame by frame would report thirty. A long
    # continuous burst counts once per window it fills, which is the honest
    # reading — two seconds of hard running is two seconds of hard running.
    count = 0
    i = 0
    at = {int(start): k for k, start in enumerate(starts)}
    while i in at:
        k = at[i]
        if accel[k] >= min_accel_ms2:
            count += 1
            i = int(ends[k])
        else:
            i += 1

    return count, hardest


def _find_sprints(
    speeds: np.ndarray, dt: np.ndarray, steps_m: np.ndarray, threshold_ms: float
) -> tuple[int, float]:
    """Count runs above the threshold that last long enough to be real."""
    above = speeds >= threshold_ms
    count = 0
    distance = 0.0

    run_duration = 0.0
    run_distance = 0.0

    for is_fast, step_dt, step_m in zip(above, dt, steps_m):
        if is_fast:
            run_duration += float(step_dt)
            run_distance += float(step_m)
            continue

        if run_duration >= MIN_SPRINT_DURATION_S:
            count += 1
            distance += run_distance
        run_duration = 0.0
        run_distance = 0.0

    if run_duration >= MIN_SPRINT_DURATION_S:
        count += 1
        distance += run_distance

    return count, distance


def heatmap(
    series: PositionSeries,
    pitch_length_m: float,
    pitch_width_m: float,
    bins: tuple[int, int] = (12, 8),
) -> np.ndarray:
    """Occupancy grid over the pitch, normalised to sum to 1."""
    if len(series) == 0:
        return np.zeros(bins)

    grid, _, _ = np.histogram2d(
        series.positions_m[:, 0],
        series.positions_m[:, 1],
        bins=bins,
        range=[[0, pitch_length_m], [0, pitch_width_m]],
    )
    total = grid.sum()
    return grid / total if total else grid


EMPTY_SHAPE = {'width_m': 0.0, 'depth_m': 0.0, 'compactness_m': 0.0}

# Fewest instants either side of the split before a drift figure is offered. A
# comparison drawn from three snapshots is describing a moment, not a trend.
MIN_DRIFT_SAMPLES = 20

# How much a shape figure has to move before it is worth a sentence. Metres,
# and a guess like every other threshold in this package — set here because
# three metres is about a player's worth of spacing, and anything smaller is
# inside the noise a jittering detection box produces anyway.
MIN_DRIFT_M = 3.0

# The share of tracked outfielders that counts as the back line, and the fewest
# an instant needs before a line height is worth reporting at all. A share, not
# a count of four: docs/design/metrics.md, "Back-line share".
LINE_SHARE = 0.35
MIN_LINE_OUTFIELDERS = 6


def line_players(tracked: int) -> int:
    """How many of `tracked` outfielders make up the back line.

    A share rather than a count, with a floor of two, because one player is a
    position and not a line. The floor is clamped by what is actually there:
    asking for two out of one is how a "line" gets averaged from a player who
    was never in it.
    """
    return min(tracked, max(2, int(round(LINE_SHARE * tracked))))


def _line_at(points, defending_end: str | None, pitch: Pitch | None) -> float | None:
    """One instant's line height, or None when it cannot honestly be given.

    Three separate ways of not knowing, all of which report absence rather than
    a number: no calibration means no metres, no `side_of_team` means nobody has
    said which goal this team defends, and too few tracked outfielders means the
    deepest of them are not the back line, they are everyone who happened to be
    on screen.
    """
    if defending_end is None or pitch is None:
        return None
    if len(points) < MIN_LINE_OUTFIELDERS:
        return None
    return defensive_line_m(points, defending_end, pitch, players=line_players(len(points)))


def shape_samples(
    series_by_track: dict[int, PositionSeries],
    defending_end: str | None = None,
    pitch: Pitch | None = None,
    keeper_tracks: set[int] | None = None,
) -> tuple[list[float], list[float], list[float], list[float], list[float]]:
    """Per-instant width, depth, spread and line height, with their times.

    Split out of `team_shape` because averaging is only one of the questions
    worth asking of these. The other is whether they moved, which needs the
    samples rather than the mean, and recomputing them separately would let the
    two answers drift apart over time.

    Returns `(times, widths, depths, spreads, lines)`, all the same length,
    covering only the instants where at least three players were on screen — two
    players have a width but not a shape.

    `lines` is the odd one out and holds None wherever that instant could not
    support a line height, because it asks more of the data than the other three
    do: it needs a calibration, it needs somebody to have said which goal this
    team defends, and it needs enough tracked outfielders that the deepest of
    them really are the back line. The keepers are excluded by track id — a
    keeper stands behind the defence at every instant, so he would land in the
    deepest few every single time and pull the mean down by several metres.
    """
    if not series_by_track:
        return [], [], [], [], []

    keepers = keeper_tracks or set()

    # Snap to a common time base so players are compared at the same instants.
    times = sorted({round(t, 1) for s in series_by_track.values() for t in s.timestamps_s})

    kept, widths, depths, spreads, lines = [], [], [], [], []

    for t in times:
        points, outfield = [], []
        for track_id, series in series_by_track.items():
            idx = np.searchsorted(series.timestamps_s, t)
            # A track that has not started yet is not on the pitch. searchsorted
            # puts any earlier instant at index 0, which used to stand every
            # future fragment at its first position: on real panned footage,
            # 66 "players" a team at once and a team 86 m wide on a 71 m pitch.
            # The 0.05 s is the rounding of `times` to a tenth.
            if 0 <= idx < len(series) and series.timestamps_s[0] <= t + 0.05:
                point = series.positions_m[idx]
                points.append(point)
                if track_id not in keepers:
                    outfield.append(point)

        if len(points) < 3:
            continue

        arr = np.array(points)
        kept.append(t)
        lines.append(_line_at(outfield, defending_end, pitch))
        depths.append(float(np.ptp(arr[:, 0])))  # ndarray.ptp() went away in NumPy 2
        widths.append(float(np.ptp(arr[:, 1])))
        centroid = arr.mean(axis=0)
        spreads.append(float(np.mean(np.linalg.norm(arr - centroid, axis=1))))

    return kept, widths, depths, spreads, lines


def team_shape(
    series_by_track: dict[int, PositionSeries],
    defending_end: str | None = None,
    pitch: Pitch | None = None,
    keeper_tracks: set[int] | None = None,
) -> dict[str, float]:
    """Width, depth, compactness and line height averaged over time.

    Compactness is the mean distance from each player to the team's centroid.
    For whether it *changed* — the roadmap's "did the shape stretch in the last
    fifteen minutes" question, which is the sort of thing a coach genuinely
    cannot eyeball — see `shape_drift`.

    `line_m` is how far the back line sat from its own goal line, and it is
    absent rather than zero when the run could not support one. Two honest
    limits on it, both of which belong next to the number wherever it is shown.
    It averages over every instant of the window, where "defensive line height"
    conventionally means out of possession — a team that spends the half camped
    in the opposition box will read as a high line because it was, not because
    it defended that way. And it is measured off tracked outfielders, so it
    inherits whatever the tracker missed; see `LINE_SHARE` for the size of that
    and what is done about it.
    """
    _, widths, depths, spreads, lines = shape_samples(
        series_by_track, defending_end, pitch, keeper_tracks
    )
    if not widths:
        return dict(EMPTY_SHAPE)

    shape = {
        'width_m': float(np.mean(widths)),
        'depth_m': float(np.mean(depths)),
        'compactness_m': float(np.mean(spreads)),
    }

    measured = [v for v in lines if v is not None]
    if measured:
        shape['line_m'] = float(np.mean(measured))
    return shape


@dataclass
class ShapeDrift:
    """The same figures, early in the window and late in it.

    Three of them always, and `line_m` when the window could support it at both
    ends. `change` returns None rather than zero for a key that is missing on
    either side, so a caller cannot mistake "not measured" for "did not move".
    """

    early: dict[str, float]
    late: dict[str, float]
    split_s: float

    def change(self, key: str) -> float | None:
        """Late minus early, in metres. Positive means it grew."""
        if key not in self.early or key not in self.late:
            return None
        return self.late[key] - self.early[key]

    def to_json(self) -> dict:
        """Early, late and the change between them, as a JSON-ready dict in metres."""
        return {
            'early': {k: round(v, 1) for k, v in self.early.items()},
            'late': {k: round(v, 1) for k, v in self.late.items()},
            'split_s': round(float(self.split_s), 1),
            'change': {
                k: round(self.change(k), 1) for k in self.early if self.change(k) is not None
            },
        }


def shape_drift(
    series_by_track: dict[int, PositionSeries],
    split_s: float | None = None,
    min_samples: int = MIN_DRIFT_SAMPLES,
    defending_end: str | None = None,
    pitch: Pitch | None = None,
    keeper_tracks: set[int] | None = None,
) -> ShapeDrift | None:
    """How the shape differed late in the window compared with early.

    Two averages either side of a split rather than a fitted trend, because two
    averages are a thing a coach can be told — "you were four metres wider in
    the last twenty minutes" — and a gradient in metres per second is not.

    `split_s` defaults to the midpoint of the observed window. Returns None,
    never a zero drift, when either side has too few instants to average: a
    comparison drawn from three snapshots describes a moment, not a trend, and
    reporting it as "no change" would be a claim nobody measured.

    `line_m` is held to the same bar separately, because it is missing at more
    instants than the other three: a half whose second period lost a few tracks
    can have plenty of width samples late and too few line samples, and in that
    case the width drift is still worth reporting while the line drift is not.
    """
    times, widths, depths, spreads, lines = shape_samples(
        series_by_track, defending_end, pitch, keeper_tracks
    )
    if not times:
        return None

    if split_s is None:
        split_s = (times[0] + times[-1]) / 2

    early_idx = [i for i, t in enumerate(times) if t < split_s]
    late_idx = [i for i, t in enumerate(times) if t >= split_s]

    if len(early_idx) < min_samples or len(late_idx) < min_samples:
        return None

    def mean_of(values, indices) -> float:
        return float(np.mean([values[i] for i in indices]))

    def side(indices) -> dict[str, float]:
        return {
            'width_m': mean_of(widths, indices),
            'depth_m': mean_of(depths, indices),
            'compactness_m': mean_of(spreads, indices),
        }

    early, late = side(early_idx), side(late_idx)

    early_lines = [i for i in early_idx if lines[i] is not None]
    late_lines = [i for i in late_idx if lines[i] is not None]
    if len(early_lines) >= min_samples and len(late_lines) >= min_samples:
        early['line_m'] = mean_of(lines, early_lines)
        late['line_m'] = mean_of(lines, late_lines)

    return ShapeDrift(early=early, late=late, split_s=float(split_s))


# What each figure growing actually means on a pitch, in a coach's words.
DRIFT_TEXT = {
    'width_m': ('spread {n:.0f}m wider', 'squeezed {n:.0f}m narrower'),
    'depth_m': ('stretched {n:.0f}m longer front to back', 'compressed {n:.0f}m front to back'),
    'compactness_m': ('drifted {n:.0f}m further apart', 'tightened up by {n:.0f}m'),
    # Higher means further from the goal being defended, so a positive change
    # is a line that pushed up. Said as what the defence did rather than as a
    # number going up, because "line height rose 6m" reads as a good thing and
    # this figure has no good direction: pushing up wins the ball higher and
    # leaves more grass behind it.
    'line_m': (
        'pushed the back line {n:.0f}m higher up the pitch',
        'dropped the back line {n:.0f}m deeper',
    ),
}


def drift_notes(drift: ShapeDrift | None, min_change_m: float = MIN_DRIFT_M) -> list[str]:
    """Plain sentences for whichever figures actually moved.

    Empty when nothing moved much, which should be the common case. A flag that
    fires every match is not a flag, and the catalog asks for plain-language
    flags precisely so that the ones that appear are worth reading.

    Deliberately not coloured good or bad. A side that tightened up was
    well-drilled or was pinned in its own half, and this number cannot tell the
    difference — the same reason `shared/report-teams.js` leaves the compactness
    row untoned (`better: null`).
    """
    if drift is None:
        return []

    notes = []
    for key, (grew, shrank) in DRIFT_TEXT.items():
        change = drift.change(key)
        if change is None or abs(change) < min_change_m:
            continue
        template = grew if change > 0 else shrank
        notes.append(template.format(n=abs(change)))
    return notes
