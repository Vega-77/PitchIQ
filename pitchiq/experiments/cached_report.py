"""A match report for one half, from its players-and-ball table; and two halves joined.

    python -m pitchiq.experiments.cached_report half wb1 --ours lighter --attacks-first left --out pipe_wb1.json
    python -m pitchiq.experiments.cached_report half wb1 ... --seconds 60      (a short test window)
    python -m pitchiq.experiments.cached_report half wb1 ... --tag-log pitchiq-log-....json
    python -m pitchiq.experiments.cached_report half wb1 ... --video           (the old path, to compare)
    python -m pitchiq.experiments.cached_report merge pipe_wb1.json pipe_wb2.json --out pipe_wb.json

`half` reads the half's table (`pitchiq/map_table.py`: the top-down map's players and the
v17 ball, both in pitch metres) and counts on it with `pipeline.analyse_table`, in about two
minutes a half with no video read. The map has already found, linked, placed and split the
players, so nothing is detected, tracked or split by team a second time; what it needs is
`stats/map/<tag>.npz` (wholemap) and the v17 ball (ball17). The players' pictures for the
coach's who's-who come from a short read of chosen frames after the counts
(`pitchiq/table_pictures.py`, about 20 s; `--no-pictures` skips it).

`--video` is the path the table replaced, kept to set the two side by side while goal 4
checks the counts (about 35 min a half). `analyse_match` runs YOLO itself, at about half real
time: an hour and a half a half. The player lab has already run the same model (YOLOv8n at
1280, people down to conf 0.05) over every frame of each half it touched, into
`plab/out/<tag>_dets.npz`. `CachedDetector` hands those rows back in place of the model, so
the rest of the pipeline (BoT-SORT, kit colours, the ball from `PannedCamera.from_tracker`,
possession, events, the identity merge) runs unchanged on the decoded frames. The cached rows
were made at conf 0.05 and the pass asks for 0.08 (`AnalysisOptions.ball_conf`), so the rows
below that are dropped. The cache is indexed by absolute frame and the detector is handed
frames only, so the window has to start exactly where the seek lands: `--video` checks the
seek first and refuses if it would land anywhere else.

`merge` joins two halves into the one report the site keeps per match. Counts
are summed, accuracy is recomputed from the sums, possession and territory are
weighted by each half's length, and track, cluster and event lists are
concatenated with the second half's ids moved clear of the first's. The same
person in both halves is two clusters: nothing here can join them.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import cv2
import numpy as np

from pitchiq.cli.event_report import load_tag_log, load_video_timing
from pitchiq.detector import CLASS_PERSON
from pitchiq.events import MIN_PRESSING_ACTIONS, known_rate
from pitchiq.experiments.player_lab import _paths
from pitchiq.map_table import HalfTable, look_join_on, stats_map_path
from pitchiq.metrics import top_full_window_on
from pitchiq.panning_camera import PannedCamera
from pitchiq.pipeline import AnalysisOptions, MatchContext, analyse_match, analyse_table
from pitchiq.pitch import MatchOrientation
from pitchiq.report_export import IDENTITY_MODE_FIELD, MODE_PEOPLE, identity_mode_of
from pitchiq import table_pictures, viewer_data

REPO = Path(__file__).resolve().parents[2]
HALVES = REPO / 'pitchiq' / 'balltrack' / 'halves.json'
DOWNLOADS = Path(os.environ.get('PIQ_DOWNLOADS', Path.home() / 'Downloads'))  # as process_match


class CachedDetector:
    """`detect_batch_raw` from `plab/out/<tag>_dets.npz` instead of the model."""

    def __init__(self, tag: str, first_frame: int, min_conf: float = 0.08):
        z = np.load(_paths(tag)['dets'])
        self.lo, self.n = int(z['lo']), int(z['n'])
        self.shape = (int(z['h']), int(z['w']))
        frame, box, conf = z['frame'], z['box'].astype(np.float32), z['conf'].astype(np.float32)
        keep = conf >= min_conf
        frame, box, conf = frame[keep], box[keep], conf[keep]
        order = np.argsort(frame, kind='stable')
        self.frame, self.box, self.conf = frame[order], box[order], conf[order]
        self.next = int(first_frame)
        if not self.lo <= self.next < self.lo + self.n:
            raise ValueError(
                f'{tag}: frame {first_frame} is outside the cache {self.lo}..{self.lo + self.n - 1}'
            )

    def rows(self, f: int) -> np.ndarray:
        a, b = np.searchsorted(self.frame, [f, f + 1])
        out = np.zeros((b - a, 6), np.float32)
        out[:, :4], out[:, 4], out[:, 5] = self.box[a:b], self.conf[a:b], CLASS_PERSON
        return out

    def detect_batch_raw(self, frames):
        from ultralytics.engine.results import Boxes

        out = []
        for _ in frames:
            if self.next >= self.lo + self.n:
                raise RuntimeError(f'frame {self.next} is past the end of the cache')
            out.append(Boxes(self.rows(self.next), self.shape))
            self.next += 1
        return out


def holds_path(report: Path) -> Path:
    """Where a half's who-had-the-ball goes: beside its report (pipe_<tag>.holds.npz)."""
    return report.with_suffix('.holds.npz')


def _half(tag: str) -> tuple[Path, int, int]:
    """The video and the half's first and last frame, from halves.json."""
    game, h = tag[:-1], int(tag[-1])
    entry = json.loads(HALVES.read_text(encoding='utf-8'))[game]
    span = next(v for k, v in entry.items() if k.startswith(f'H{h}'))
    video = Path(entry['path']) if entry.get('path') else DOWNLOADS / entry['video']
    return video, int(span[2]), int(span[3])


def _context(args) -> MatchContext:
    """Which end we attack, which kit is ours and the coach's tags, for either path."""
    timing = load_video_timing(args.tag_log)
    return MatchContext(
        orientation=MatchOrientation(home_attacks_first_half=args.attacks_first),
        period='first_half' if args.tag.endswith('1') else 'second_half',
        ours_kit=args.ours,
        tag_log=load_tag_log(args.tag_log),
        video_offset_s=timing.get('videoOffsetS', 0.0),
        second_half_video_s=timing.get('secondHalfVideoS'),
    )


def run_half(args) -> int:
    if args.video:
        return run_half_video(args)
    half = (
        HalfTable.load(args.tag, stats_map_path(args.tag))
        if look_join_on()
        else HalfTable.load(args.tag)
    )
    if args.seconds:
        half = half.first(args.seconds)
    frames = half.frames
    start_s, end_s = frames[0] / half.fps, (frames[-1] + 1) / half.fps
    t0 = time.time()
    report = analyse_table(half, context=_context(args))
    if not args.no_pictures:
        video = _half(args.tag)[0]
        if video.exists():
            try:
                with report.timings.stage('pictures'):
                    said = table_pictures.attach(report, half, video)
                print(
                    f'pictures: {said["pictured"]} of the {said["asked"]} figures seen longest, '
                    f'{said["kept"]} kept in the budget, {said["frames"]} frames read in '
                    f'{said["choose_s"] + said["read_s"]:.0f} s'
                )
            except Exception:  # the pictures never cost the stats (a half's run is hours)
                traceback.print_exc()
                for c in report.clusters:  # none half-attached: all or nothing
                    c.thumb = c.thumb_height_px = None
                print('pictures: FAILED (above); the report goes on without them')
        else:  # a convenience, like the budget: the counts go on without it
            print(f'pictures: none, {video} is not there')
    data = report.to_json(window={'start_s': round(start_s, 3), 'end_s': round(end_s, 3)})
    data['source'] = args.tag
    if (
        getattr(half, 'entries', None) is not None
    ):  # PIQ_LOOK_JOIN: its clusters are the people step's entries
        data[IDENTITY_MODE_FIELD] = MODE_PEOPLE
    if top_full_window_on():  # PIQ_TOP_FULL_WINDOW=1 only: tops come from 1-s windows alone
        data['top_full_window'] = True
    args.out.write_text(json.dumps(data), encoding='utf-8')
    if getattr(report, 'frame_states', None) is not None:  # who had the ball, for the viewer
        viewer_data.save_holds(report.frame_states, half.fps, holds_path(args.out))
    print(report.summary())
    print(
        f'{len(frames)} frames from the table in {time.time() - t0:.0f} s; '
        f'attacking ends {report.attacking_ends}'
    )
    return 0


def run_half_video(args) -> int:
    """The old path: the video decoded again, the cached detections tracked and split again."""
    video, lo, hi = _half(args.tag)
    if args.seconds:
        hi = min(hi, lo + int(args.seconds * 30) - 1)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    # The pipeline seeks to int(start_s * fps); half a frame in keeps float
    # rounding from landing it one early.
    start_s, end_s = (lo + 0.5) / fps, (hi + 1.5) / fps
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(start_s * fps))
    landed = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
    cap.release()
    if landed != lo:
        print(f'seek to {lo} lands on {landed}; the cache would be out of step', file=sys.stderr)
        return 2

    detector = CachedDetector(args.tag, lo)
    context = _context(args)
    t0 = time.time()
    report = analyse_match(
        video,
        panned=PannedCamera.from_tracker(args.tag),
        start_s=start_s,
        end_s=end_s,
        options=AnalysisOptions(),
        context=context,
        detector=detector,
    )
    if detector.next != hi + 1:
        print(f'detector stopped at {detector.next}, expected {hi + 1}', file=sys.stderr)
        return 1
    data = report.to_json(window={'start_s': round(start_s, 3), 'end_s': round(end_s, 3)})
    data['source'] = args.tag
    args.out.write_text(json.dumps(data), encoding='utf-8')
    print(report.summary())
    print(
        f'{hi - lo + 1} frames in {time.time() - t0:.0f} s; attacking ends {report.attacking_ends}'
    )
    return 0


# ---------------------------------------------------------------- merging

COUNTS = (
    'touches', 'passes_attempted', 'passes_completed', 'passes_unknown', 'progressive_passes',
    'final_third_entries', 'box_entries', 'switches', 'crosses', 'carries', 'shots',
    'shots_on_target', 'goals', 'goals_shot_unseen', 'xg', 'tackles', 'interceptions',
    'recoveries', 'duels',
)  # fmt: skip
QUALITY_COUNTS = (
    'tracks', 'clusters', 'touches', 'unseen_spans', 'excluded_tracks', 'flagged_officials', 'no_ball_s',
)  # fmt: skip


def _add(a, b):
    """Sum two JSON values of the same shape; None only when both are."""
    if a is None:
        return b
    if b is None:
        return a
    if isinstance(a, dict) and isinstance(b, dict):
        return {k: _add(a.get(k), b.get(k)) for k in {**a, **b}}
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return round(a + b, 4)
    return a


def _wmean(values, weights):
    """Weighted mean of numbers or nested dicts of numbers, over the halves that have one."""
    pairs = [(v, w) for v, w in zip(values, weights) if v is not None and w]
    if not pairs:
        return None
    if all(isinstance(v, dict) for v, _ in pairs):
        keys = {k for v, _ in pairs for k in v}
        return {k: _wmean([v.get(k) for v, _ in pairs], [w for _, w in pairs]) for k in keys}
    if all(isinstance(v, (int, float)) for v, _ in pairs):
        total = sum(w for _, w in pairs)
        return round(sum(v * w for v, w in pairs) / total, 4)
    return pairs[0][0]


def _possession(halves: list[dict], team: str, durations: list[float]):
    """The match's (share, seconds held) for `team`: seconds held over seconds held by either
    team, across the halves. Both null when any half had no share (no ball to follow in it): the
    match's share is not the other half's alone. A half report from before `possession_s` has
    only its share, so those are put together by length as they always were."""
    sides = [h['teams'][team] for h in halves]
    if any(s.get('possession_pct') is None for s in sides):
        return None, None
    if not any(s.get('possession_s') is not None for s in sides):
        return _wmean([s.get('possession_pct') for s in sides], durations), None
    if any(s.get('possession_s') is None for s in sides):
        return None, None
    held = sum(s['possession_s'] for s in sides)
    live = sum(
        (side or {}).get('possession_s') or 0.0 for h in halves for side in h['teams'].values()
    )
    if live <= 0:
        return None, None
    return round(held / live, 4), round(held, 1)


def _territory(sides: list[dict], durations: list[float]):
    """The match's territory for one team: each half's thirds weighted by the seconds they are
    shares of (the half's own `territory['seconds']`, the possession seconds with the ball
    placed), so the match share is third seconds over seconds. A half with no seconds (no
    territory at all, or none counted) makes the match figure unknown, not the other half's
    alone. Half reports from before the seconds were carried are put together as they always
    were, by possession share times length."""
    halves = [s.get('territory') for s in sides]
    if not any((h or {}).get('seconds') is not None for h in halves):
        possessed = [(s.get('possession_pct') or 0) * d for s, d in zip(sides, durations)]
        merged = _wmean(halves, possessed)
        if merged is not None:
            merged['seconds'] = round(sum((h or {}).get('seconds') or 0 for h in halves), 1)
        return merged
    if any((h or {}).get('seconds') is None for h in halves):
        return None
    shares = [{k: v for k, v in h.items() if k != 'seconds'} for h in halves]
    merged = _wmean(shares, [h['seconds'] for h in halves])
    if merged is not None:
        merged['seconds'] = round(sum(h['seconds'] for h in halves), 1)
    return merged


def _ppda(halves: list[dict], team: str):
    """Opponent passes allowed per defensive action over the halves, from each half's own counts.

    A half's counts are its whole half's (`ppda_allowed`, `ppda_actions`), so a half shorter
    than the 30 minutes `pressing_segments` needs still counts. A half with none (no pitch, no
    known direction) makes the match figure unknown. A half report from before the counts has
    only its blocks, which are summed as they always were."""
    sides = [h['teams'][team] for h in halves]
    if any('ppda_allowed' in s for s in sides):
        if any(s.get('ppda_allowed') is None or s.get('ppda_actions') is None for s in sides):
            return None
        allowed = sum(s['ppda_allowed'] for s in sides)
        actions = sum(s['ppda_actions'] for s in sides)
        return round(allowed / actions, 2) if actions >= MIN_PRESSING_ACTIONS else None
    allowed = actions = 0
    for s in sides:
        for seg in s.get('pressing_segments') or []:
            allowed += seg.get('allowed') or 0
            actions += seg.get('actions') or 0
    return round(allowed / actions, 2) if actions >= MIN_PRESSING_ACTIONS else None


def _ppda_counts(sides: list[dict]):
    """The match's (allowed, actions): summed, or both null when a half has none."""
    if any(s.get('ppda_allowed') is None or s.get('ppda_actions') is None for s in sides):
        return None, None
    return sum(s['ppda_allowed'] for s in sides), sum(s['ppda_actions'] for s in sides)


def id_shifts(halves: list[dict]) -> list[tuple[int, int]]:
    """What `merge` adds to each half's cluster ids and track ids: (cluster, track).

    Each half after the first moves clear of every id before it. `map_report` uses the same
    shifts to name the published clusters in its per-position figures."""
    out, shift_c, shift_t = [], 0, 0
    for h in halves:
        out.append((shift_c, shift_t))
        ids_c = [c['cluster_id'] for c in h.get('clusters') or []]
        ids_t = [i for c in h.get('clusters') or [] for i in c.get('track_ids') or []]
        shift_c += (max(ids_c) + 1) if ids_c else 0
        shift_t += (max(ids_t) + 1) if ids_t else 0
    return out


# Which team is ours in a half is the coach's `--ours lighter|darker`, a pick by kit lightness
# within that half; in changing light the lighter kit can be the other team's, and then a half's
# `team_a` is the opponent. Nothing else in a report says so, and the merge would add the
# opponent's second half to our players. `kit_crossing` compares the halves' team colours (each
# cluster's `colour` is its team's kit, OpenCV Lab) and reports how much closer each half-2 team
# is to the *other* half-1 team than to its own: negative when labels agree, up to the kits'
# distance apart when they are crossed. Margins measured on development halves only (eb1/eb2,
# ww1/ww2 real pairs; nb1, co2, pi2, wh2, wb1 by swapping their own labels), kit maps' team
# colours alone: day kits are 80-130 apart (a crossed pick reads +80..+112, an agreeing one
# -100..-112), night kits 19-27 apart (+19..+27 crossed). A stop needs more than 40, so a real
# swap of day kits is caught, and night kits (too alike to tell) only warn; a warning from 10.
CROSSED_KIT_MARGIN = 40.0
LEANING_KIT_MARGIN = 10.0
CROSSED_TEAMS_RC = 3  # exit code of `merge` when it stopped for crossed teams


class CrossedTeams(ValueError):
    """The halves disagree about which team is ours."""


def team_kits(half: dict):
    """(team_a colour, team_b colour) of one half's report: the median `colour` of each team's
    clusters, Lab. None when either team has no cluster with a colour."""
    kits = []
    for team in ('team_a', 'team_b'):
        colours = [
            c['colour']
            for c in half.get('clusters') or []
            if c.get('team') == team and c.get('colour') and len(c['colour']) == 3
        ]
        if not colours:
            return None
        kits.append(np.median(np.asarray(colours, np.float64), axis=0))
    return kits[0], kits[1]


def kit_crossing(first: dict, second: dict) -> float | None:
    """How far `second`'s team labels look crossed against `first`'s, in Lab units, or None when
    a half has no team colours. The smaller of: second's team_a nearer first's team_b than first's
    team_a, and second's team_b nearer first's team_a than first's team_b (both must hold)."""
    a, b = team_kits(first) or (None, None)
    c, d = team_kits(second) or (None, None)
    if a is None or c is None:
        return None

    def dist(x, y):
        return float(np.linalg.norm(x - y))

    return min(dist(c, a) - dist(c, b), dist(d, b) - dist(d, a))


def stop_crossed_teams_on() -> bool:
    """PIQ_STOP_CROSSED_TEAMS=1 only: `merge` stops for crossed teams (off by default)."""
    return os.environ.get('PIQ_STOP_CROSSED_TEAMS') == '1'


def check_team_labels(halves: list[dict], stop: str | None = None) -> None:
    """Warn (stderr) when a later half's teams look crossed against the one before, or lean that
    way, or cannot be checked. A run must finish by itself, so by default nothing stops; with
    `stop` (the name of the option that asked: --stop-crossed-teams or PIQ_STOP_CROSSED_TEAMS=1) a clear crossing raises
    CrossedTeams instead."""
    for i in range(1, len(halves)):
        gap = kit_crossing(halves[i - 1], halves[i])
        name = halves[i].get('source', f'half {i + 1}')
        if gap is None:
            print(
                f'warning: {name}: a team has no kit colour, so it was not checked that this half '
                'calls the same team ours as the half before',
                file=sys.stderr,
            )
        elif gap >= CROSSED_KIT_MARGIN:
            text = (
                f"{name}: the shirts we call ours here look like the other team's from the half "
                f'before (colour gap {gap:.0f}). If so, this half counts the OTHER team for our '
                "players: the opponent's second-half figures and distances would be added to "
                'our players. Check --ours (lighter or darker) picked the same shirts in both '
                'halves: the lighter kit can change with the light.'
            )
            if stop:
                raise CrossedTeams(text + f' (Stopped because {stop} was given.)')
            print(f'WARNING: {text} The halves were joined anyway.', file=sys.stderr)
        elif gap > LEANING_KIT_MARGIN:
            print(
                f'warning: {name}: the two halves may call different teams ours (colour gap '
                f'{gap:.0f}, too small to be sure: kits that alike are hard to tell apart). '
                'Check --ours picked the same shirts in both halves.',
                file=sys.stderr,
            )


def one_way_of_counting(halves: list[dict], tracks: list[dict]) -> None:
    """Drop the seen pair (metres a minute) from the merged `tracks` unless every half with
    tracks has it: a half without it was not placed by the linked camera, and a match's players
    are not counted two ways. Only the tracks hold the pair: a cluster's own `seen_s` is the
    seen time of its people entry (`identity.PlayerCluster`), which the coach's pages need."""
    has = [any(t.get('seen_s') is not None for t in h['tracks']) for h in halves if h.get('tracks')]
    if any(has) and not all(has):
        for t in tracks:
            t.pop('seen_distance_m', None)
            t.pop('seen_s', None)
        print('metres a minute: counted the old way for the whole match, one half has no seen pair')


def merge(
    halves: list[dict], min_minutes: float = 0.0, stop_crossed_teams: bool | None = None
) -> dict:
    """One report for the match from its halves' reports, first half first.

    The halves must be the same kind of figure (`identity_mode`): a half of the people step's
    entries and a half of today's clusters have ids that mean different people, so they are not
    put together. Nor are halves with and without PIQ_TOP_FULL_WINDOW=1 (a report with no
    `top_full_window` mark counts as off). A crossing of the teams only warns, unless
    `stop_crossed_teams` (default: PIQ_STOP_CROSSED_TEAMS=1) says to stop (`check_team_labels`)."""
    modes = {identity_mode_of(h) for h in halves}
    if len(modes) > 1:
        raise ValueError(
            f'the halves are not the same kind of figure ({sorted(modes)}): made with the player '
            'joiner and with PIQ_LOOK_JOIN=0; make every half the same way'
        )
    tops = {bool(h.get('top_full_window')) for h in halves}
    if len(tops) > 1:
        raise ValueError(
            'the halves were not made with the same top-speed rule: one with and one without '
            'PIQ_TOP_FULL_WINDOW=1; make every half the same way'
        )
    check_team_labels(
        halves,
        '--stop-crossed-teams'
        if stop_crossed_teams
        else (
            'PIQ_STOP_CROSSED_TEAMS=1'
            if stop_crossed_teams is None and stop_crossed_teams_on()
            else None
        ),
    )
    durations = [h.get('duration_s') or 0.0 for h in halves]
    out = dict(halves[0])
    out['source'] = '+'.join(h['source'] for h in halves)
    out['window'] = {
        'start_s': halves[0]['window'].get('start_s'),
        'end_s': halves[-1]['window'].get('end_s'),
    }
    out['duration_s'] = round(sum(durations), 1)
    # Where each half sits in the video, in the clock every figure's first_seen_s/last_seen_s
    # uses, so a page can tell which half a figure is in without a kick-off anyone saved. Four
    # numbers for two halves; the window above spans both and the break between them.
    spans = [h.get('window') or {} for h in halves]
    if all(
        isinstance(w.get('start_s'), (int, float)) and isinstance(w.get('end_s'), (int, float))
        for w in spans
    ):
        out['halves'] = [{'start_s': w['start_s'], 'end_s': w['end_s']} for w in spans]
    out['processing_s'] = round(sum(h.get('processing_s') or 0.0 for h in halves), 1)
    out['timing'] = None
    out['period'] = None
    out['period_source'] = None
    out['calibration_error_m'] = None
    # What the shape figures are graded by (`shapeConfidence`): the worse half's fit, since the
    # figures are both halves' positions through their own calibrations. Null when either half
    # has none -- unknown, not the other half's. `calibration_error_m` stays null: it gates xG
    # (`xgTrust`), and a number nobody measured over the match must not move that.
    errors = [h.get('calibration_error_m') for h in halves]
    out['shape_calibration_error_m'] = (
        round(max(errors), 3) if all(e is not None for e in errors) else None
    )
    # Shares and rates weighted by length; counts summed.
    quality = _wmean([h.get('quality') for h in halves], durations) or {}
    for key in QUALITY_COUNTS:
        quality[key] = None
        for h in halves:
            quality[key] = _add(quality[key], (h.get('quality') or {}).get(key))
    quality['blind'] = None
    out['quality'] = quality
    out['warnings'] = [f'{h["source"]}: {w}' for h in halves for w in h.get('warnings') or []]
    out['trustworthy'] = all(h.get('trustworthy') for h in halves)

    teams = {}
    for team in halves[0]['teams']:
        sides = [h['teams'][team] for h in halves]
        t = dict(sides[0])
        for key in COUNTS:
            t[key] = None
            for s in sides:
                t[key] = _add(t[key], s.get(key))
        for key in (
            'passes_by_length',
            'passes_by_direction',
            'phase_of_play',
            'turnovers_by_third',
        ):
            t[key] = None
            for s in sides:
                t[key] = _add(t[key], s.get(key))
        rate = known_rate(
            t.get('passes_completed') or 0,
            t.get('passes_attempted') or 0,
            t.get('passes_unknown') or 0,
        )
        t['pass_accuracy'] = round(rate, 3) if rate is not None else None
        t['possession_pct'], t['possession_s'] = _possession(halves, team, durations)
        t['territory'] = _territory(sides, durations)
        t['pressing_segments'] = [
            seg for s in sides for seg in s.get('pressing_segments') or []
        ] or None
        t['ppda'] = _ppda(halves, team)
        t['ppda_allowed'], t['ppda_actions'] = _ppda_counts(sides)
        t['shot_map'] = [m for s in sides for m in s.get('shot_map') or []] or None
        t['shape_drift'] = None
        # One value over two halves only when the halves agree. They change ends at half
        # time, so in a real match this is null, and what says which way each half went is
        # stamped on the tracks and events below.
        ends = {s.get('attacking_end') for s in sides}
        t['attacking_end'] = ends.pop() if len(ends) == 1 else None
        teams[team] = t
    out['teams'] = teams

    # Second half's ids moved clear of the first's, so nothing in the two collides.
    tracks, clusters, keepers, participants, events = [], [], [], [], []
    for h, (shift_c, shift_t) in zip(halves, id_shifts(halves)):

        def tr(ids, s=shift_t):
            return [i + s for i in ids]

        # The end each team attacked in this half. A track's heat map and an event's
        # position are in the pitch's own frame, so this is what turns them to one
        # direction when halves are put together. Null when the half did not know.
        ends_of = {team: (side or {}).get('attacking_end') for team, side in h['teams'].items()}

        for c in h.get('clusters') or []:
            clusters.append(
                {
                    **c,
                    'cluster_id': c['cluster_id'] + shift_c,
                    'track_ids': tr(c.get('track_ids') or []),
                }
            )
        for t in h.get('tracks') or []:
            tracks.append(
                {
                    **t,
                    'cluster_id': t['cluster_id'] + shift_c,
                    'track_ids': tr(t.get('track_ids') or []),
                    'attacking_end': ends_of.get(t.get('team')),
                }
            )
        for k in h.get('keepers') or []:
            keepers.append({**k, 'track_ids': tr(k.get('track_ids') or [])})
        for p in h.get('participants') or []:
            p = dict(p)
            if isinstance(p.get('track_id'), int):
                p['track_id'] += shift_t
            participants.append(p)
        for e in h.get('events') or []:
            e = dict(e)
            e['attacking_end'] = ends_of.get(e.get('team'))
            for key in ('track_id', 'receiver_track_id', 'opponent_track_id'):
                if isinstance(e.get(key), int):
                    e[key] += shift_t
            events.append(e)
    one_way_of_counting(halves, tracks)
    if min_minutes:
        # A whole match is thousands of fragments; the site's identity document
        # holds about a thousand. The short ones go: no person is a 20 s track.
        keep = {t['cluster_id'] for t in tracks if (t.get('minutes_tracked') or 0) >= min_minutes}
        out['warnings'].append(
            f'per-player rows: {len(keep)} of {len(tracks)} track clusters kept, the ones '
            f'tracked for {min_minutes:g} min or more; team figures count every one'
        )
        tracks = [t for t in tracks if t['cluster_id'] in keep]
        clusters = [c for c in clusters if c['cluster_id'] in keep]
    out.update(
        tracks=tracks, clusters=clusters, keepers=keepers, participants=participants, events=events
    )
    # On the video's clock, like the events, so the halves' lists simply follow each other.
    for key in ('goals', 'kickoffs'):
        lists = [h.get(key) for h in halves]
        out[key] = None if all(v is None for v in lists) else [x for v in lists for x in v or []]
    out['reconciliation'] = None
    return out


def run_merge(args) -> int:
    halves = [json.loads(p.read_text(encoding='utf-8')) for p in args.reports]
    try:
        report = merge(halves, args.min_minutes, args.stop_crossed_teams or None)
    except CrossedTeams as e:
        print(f'stopped: {e}', file=sys.stderr)
        return CROSSED_TEAMS_RC
    args.out.write_text(json.dumps(report), encoding='utf-8')
    print(f'wrote {args.out}')
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='python -m pitchiq.experiments.cached_report', description=__doc__.split('\n')[0]
    )
    sub = parser.add_subparsers(dest='cmd', required=True)
    h = sub.add_parser('half', help='one half, from its players-and-ball table')
    h.add_argument('tag')
    h.add_argument('--ours', required=True, choices=('lighter', 'darker'))
    h.add_argument(
        '--attacks-first',
        required=True,
        choices=('left', 'right'),
        help="the end our side attacks in the first half (map_stats' attacking_end)",
    )
    h.add_argument('--seconds', type=float, help='only the first N seconds, for a test')
    h.add_argument(
        '--tag-log', help="the coach page's log download (it carries the video sync too)"
    )
    h.add_argument(
        '--video',
        action='store_true',
        help='the old path: decode the video and track the cached detections again (to compare)',
    )
    h.add_argument(
        '--no-pictures',
        action='store_true',
        help="skip the players' pictures (a short read of chosen frames, about 20 s)",
    )
    h.add_argument('--out', type=Path, required=True)
    m = sub.add_parser('merge', help="join two halves' reports into one")
    m.add_argument('reports', type=Path, nargs='+')
    m.add_argument('--out', type=Path, required=True)
    m.add_argument(
        '--min-minutes',
        type=float,
        default=0.0,
        help='drop per-player rows tracked for less than this (1 fits the site)',
    )
    m.add_argument(
        '--stop-crossed-teams',
        action='store_true',
        help='stop (exit code 3) instead of warning when the halves clearly disagree about which '
        'team is ours (same as PIQ_STOP_CROSSED_TEAMS=1)',
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return run_half(args) if args.cmd == 'half' else run_merge(args)


if __name__ == '__main__':
    raise SystemExit(main())
