"""From a match video to statistics on the website, in one command.

    python -m pitchiq process_match <video> --game xx --ours lighter --team T --match M
    python -m pitchiq process_match <video> --game xx --ours darker --h1 12:58-55:15 --h2 66:05-111:00 --lines white --team T --match M
    python -m pitchiq process_match <video> --game xx --ours lighter --plan
    python -m pitchiq process_match --list-matches
    python -m pitchiq process_match --requests

It runs the same steps that made the published Woodbridge report, one after
another, each skipped when its output is already on disk. A crash or a
reboot costs only the step that was running: run the same command again. A
step's own output goes to `PitchIQ-data/stats/<game>/run/logs/<step>.log`;
this command prints when each one starts and ends.

  1. halves     where each half starts and ends in the video (`--h1/--h2`, or
                `experiments/halves.py`'s guess, to the minute), written into
                `pitchiq/balltrack/halves.json` as game <xx>
  2. camera     the coach's pitch pins (`experiments/pincal.py`): each half
                stitched into one colour panorama of the camera's view, the
                first half's put on the match as soon as it exists; the coach
                pins it on the site (the match page links to the calibrate
                page) and the run waits for the pins (`--no-wait` stops
                instead). If the camera stayed put between the halves the
                pins carry to the second half; if not, it is put up too. A pin
                the others disagree with is named on the pin page and the run
                waits for new ones. Then both halves are calibrated from the
                pins together, and `experiments/cal_health.py` checks each; the
                run stops if a half looks wrong (`--trust-cal` carries on).
                Without --team/--match, pin `pano_rgb.jpg` on the calibrate
                page by hand and save `pins.json` beside it. `--pins-from wb`
                carries an earlier game's pins at the same field instead (the
                camera must have stood in the same place). `--no-pins` uses
                the pin-free calibration (`experiments/autocal_run.py`) instead
  3. pass       the ball and the players over each half (`balltrack/half.py`).
                The first half's starts with the camera step, beside the
                panoramas and while the coach pins, at a low priority; only its
                shipped chain (the one stage that reads the camera) waits for the
                calibration. Once it has done everything else, the second half's
                starts too, its shipped chain after the first half's pass.
                Where memory is short for a whole pass beside the panoramas,
                the first starts lean (fewer processes until they are made);
                `PIQ_EARLY_LEAN=0` switches that off.
                `--no-early` passes each half after the calibration instead, as
                before 2026-11-23
  4. ball, map  at the same time: the look #17 ball over both halves
                (`balltrack/ball17.py`, 2.5-4 h, mostly the GPU) and, beside it,
                the top-down map of each half (`experiments/wholemap.py`, the
                CPU), which needs the pass's players and camera but not the ball.
                Then the 3D ball checks the camera (`checks.flight_flags`): a half
                with almost no ball in the air, or flights that miss, stops the run
                (`--trust-cal` carries on)
  5. people    who is who on each map (`pitchiq/people.py`): the look model joins the
                tracks into one entry per person. `PIQ_LOOK_JOIN=0` switches it off
  6. stats     the pipeline report of each half from its map and ball, in
                pitch metres, with no video read (`experiments/cached_report.py
                half`, `map_table.py`) but for the players' pictures, cut from
                a few hundred chosen frames (`table_pictures.py`, about 20 s)
  7. publish    both halves joined, the map's figures put in, and the report
                written to the match on the site (`cached_report merge`,
                `map_report --into`, `publish_report`); then the match viewer's
                map and moments (`viewer_export`, `publish_viewer`), which only
                cost the coach the viewer if they fail

A coach asks for a match on the site (the match page's "Video processing"
card, which also says which shirts are ours); `--requests` lists those, each
with the command to run once the video is downloaded. With --team/--match the
run keeps that card's progress bar up to date (`pitchiq/run_progress.py`):
the step, how far it is, the time left, a call to pin the pitch, and done.

Which kit is ours (`--ours`) the video cannot say: the coach's request says it,
or the command line. The end we attack in the first half comes from the map
(where each team's keeper and players stand) unless `--attacks-first` says it;
the run stops if the two halves' maps do not show the teams changing ends.

About 4 to 8 hours a game on this PC, plus however long the coach takes to
pin beyond what the passes do meanwhile; each step's time is in
`shared/run-steps.json`, which the coach page's estimate reads too.
Woodbridge's measured steps (2026-11-19) add up to about 8 h 40 min in this
order, against 10 h 52 min before the maps ran beside the ball and the stats
came from the table. Beyond that and the passes starting while the coach
pins, the steps run one at a time. The timing run of 2026-11-23 (game wbt), with the first
pass beside the panoramas, 60-frame bridges and fast cores, took 6 h 00.

Publishing needs PITCHIQ_SA_KEY (the service account key, kept outside the
repo) and the team and match ids; `--list-matches` prints them. Both are
checked before anything long starts, with the video, every model and cache,
the disk, memory and GPU, and that no other run is going (`preflight.py`). `--tag-log` takes the coach page's log
download for this match and reruns only the stats and the publish.

Before publishing, the finished report is checked against itself (`pitchiq/run_checks.py`):
the goals found against the score the coach logged (or `--score`), the two halves alike,
possession spells of a believable length and the ball's share in the air. A flag stops
nothing: it goes to run.log, notify.log and the top of the report's warnings, which the
coach's match page shows.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
from datetime import date
from pathlib import Path

from pitchiq import fast_cores
from pitchiq.balltrack import ball_fast, camera
from pitchiq.map_table import look_join_on, stats_map_path
from pitchiq.metrics import RUN_RATE_ENV, run_rate_on, top_full_window_on
from pitchiq.people import SWITCH
from pitchiq.publish_to_firestore import (
    MATCH_DELETED_RC,
    NAMES_REFUSED_RC,
    NO_REPORT_MARK,
    UNREAD_MARK,
)
from pitchiq.run_progress import (
    MatchDeleted,
    Progress,
    match_gone,
    pass_fraction,
    read_requests,
    step_of,
)

REPO = Path(__file__).resolve().parents[2]
DATA = REPO.parent / 'PitchIQ-data'
TRACK = REPO / 'pitchiq' / 'balltrack'
HALVES = TRACK / 'halves.json'
HOMOG = TRACK / 'pitch_registration'
H3D = TRACK / 'h3d_hyb90'
DETS = TRACK / 'plab' / 'out'
MAPS = DATA / 'stats' / 'map'
AUTOCAL = DATA / 'autocal'
DOWNLOADS = Path(os.environ.get('PIQ_DOWNLOADS', Path.home() / 'Downloads'))
REL_SWITCH = 'PIQ_MAP_REL_ALIGN'  # as experiments/wholemap.py
HELD_OUT = {'nb2', 'pi1', 'wh1', 'co1', 'wb2'}  # as experiments/wholemap.py

FPS = 30.0
SIZE = (1920, 1080)
CAMERA_FRAMES = 1800  # a minute of the first half for the camera alone
CAMERA_TRIES = (0.25, 0.5, 0.75, 0.1, 0.9)  # where in the half to try that minute
MIN_MINUTES = 1.0  # per-player rows shorter than this are left out (Firestore's 1 MB a document)
# At most this many map processes (PIQ_MAP_PROCS is an upper limit, not an order), fewer when
# free RAM or free commit is short (see map_one, preflight.map_procs).
# 8 ran this 32 GB PC out of memory on wb1 (2026-11-19) while each held its own copy of the
# half's player features; they now share one memory-mapped copy (player_lab.feature_cache).
MAP_PROCS = int(os.environ.get('PIQ_MAP_PROCS', '8'))
MAP_GB = 3.0  # RAM each map process is assumed to need (the commit rule is preflight.MAP_WORKER_GB)
# What the maps keep free (RAM and commit each) for the ball step running beside them when its own
# use cannot be read. Normally preflight.ball_left takes its measured peak less what it holds now.
BALL_GB = float(os.environ.get('PIQ_BALL_GB', '6'))
# PIQ_MAP_DYNAMIC=1: both halves' windows in one pool of map processes that follows free commit
# (pitchiq/mapsched.py), the ball step's reserve lifted when it ends; BALL_PEAK_GB is that step's
# peak commit (12.5 GB on Woodbridge, run.log), of which the pool keeps free what it has not yet
# grown into. Off: map_one, as before.
MAP_DYNAMIC = os.environ.get('PIQ_MAP_DYNAMIC', '0') == '1'
BALL_PEAK_GB = float(os.environ.get('PIQ_BALL_PEAK_GB', '12.5'))
SITE = os.environ.get('PIQ_SITE', 'https://vega-77.github.io/PitchIQ/')
PIN_POLL_S = 60  # how often the run looks for the coach's pins
PIN_REMIND_S = 1800  # and how often it says it is still waiting
TICK_S = 30  # how often a running step's progress is looked at
PEAK_S = 2  # how often its process tree's memory is sampled (a spike shorter than this is missed)
FAST_S = 2  # how often a step's new processes leave efficiency mode (FAST)
# a run's processes leave Windows' efficiency mode (pitchiq.fast_cores) unless PIQ_FAST_CORES=0
FAST = fast_cores.wanted('1')
EARLY_POLL_S = 30  # how often the first half's early pass is looked at (start_second)
STEPS = ('halves', 'camera', 'pass', 'ball beside map', 'stats', 'publish')
STEPS_PEOPLE = (
    'halves',
    'camera',
    'pass',
    'ball beside map',
    'people',
    'stats',
    'publish',
)  # with the joiner on (the default)
NOTE_CHARS = 1500  # of a phone note (ntfy takes 4 KB; the full text is in run.log)
RESUME_WAIT_S = 1800  # a run restarted after a reboot waits this long for the checks to pass
RESUME_POLL_S = 120


class Stop(Exception):
    """A step failed or a check refused: the message says what to do next.

    `coach` is the same news in plain words for the coach's Video processing card (the
    message itself names files and flags); left out, the card says only which step
    stopped."""

    def __init__(self, text: str, coach: str = ''):
        super().__init__(text)
        self.coach = coach


FAILED_TWICE = 'A step failed twice on the processing computer.'
MATCH_DELETED = (
    'the match was deleted on the site, so nothing more is sent to it. The results on this PC '
    'are kept.'
)
NAMES_REFUSED = (
    'A coach has already named players on this match, and this report would put those names '
    'on the wrong players, so nothing was published or changed. To go on, ask whoever runs the '
    'video processing to make the same kind of report as before and publish that. Or, if you '
    'would rather name the players again, set every figure on the match back to "Not matched", '
    'undo any review answers, and ask them to publish again.'
)
# `cached_report merge` found the second half's teams crossed against the first's (its exit code
# is `cached_report.CROSSED_TEAMS_RC`, the same number, kept here so this file stays light).
CROSSED_TEAMS_RC = 3
TEAMS_CROSSED = (
    'The two halves seem to disagree about which team is ours (the shirts picked as ours in one half '
    'look like the other team in the other), so the match was not joined and nothing was published '
    '(this run was set to stop for that). Whoever runs the video processing should check --ours '
    'picks the same shirts in both halves.'
)
# The site has no published report to show which numbering the names belong to: unknown, not wrong.
NAMES_COULD = (
    'A coach has already named players on this match, and this report could put those names '
    'on the wrong players, so nothing was published or changed.'
)
# The coach's names could not be read, so they could not be checked.
NAMES_UNREAD = (
    'The names a coach may have saved on this match could not be checked (the site could not '
    'be read), so nothing was published or changed.'
)


def names_card(log_tail: str) -> str:
    """The card for a publish that refused over names: 'could' when the site has no published
    report (nothing says what the names belong to), 'would' when it has the other kind."""
    return NAMES_COULD if NO_REPORT_MARK in log_tail else NAMES_REFUSED


def unread_card(log_tail: str) -> str | None:
    """The card for a publish that failed twice: that the names could not be checked, when the
    log says that was why; else None (the usual 'a step failed twice')."""
    return NAMES_UNREAD if UNREAD_MARK in log_tail else None


# ---------------------------------------------------------------- small pieces


def clock(text: str) -> float:
    """'12:58', '1:05:30' or '778' -> seconds."""
    parts = [float(p) for p in text.strip().split(':')]
    s = 0.0
    for p in parts:
        s = 60 * s + p
    return s


def mmss(seconds: float) -> str:
    seconds = int(round(seconds))
    return f'{seconds // 60}:{seconds % 60:02d}'


def span(text: str) -> tuple[float, float]:
    """'12:58-55:15' -> (778.0, 3315.0)."""
    m = re.fullmatch(r'\s*([\d:.]+)\s*-\s*([\d:.]+)\s*', text)
    if not m:
        raise argparse.ArgumentTypeError(f'{text!r}: expected start-end, like 12:58-55:15')
    a, b = clock(m.group(1)), clock(m.group(2))
    if b <= a:
        raise argparse.ArgumentTypeError(f'{text!r}: the end is not after the start')
    return a, b


def game_code(text: str) -> str:
    if not re.fullmatch(r'[a-z]{2,8}', text) or text == 'scrim':
        raise argparse.ArgumentTypeError(
            f'{text!r}: 2-8 lowercase letters, no digits (the halves become {text}1 and {text}2)'
        )
    return text


def memory_gb(pid: int) -> tuple[float, float]:
    """(in use, committed) GB of a process and everything it started; (0, 0) once it is gone.
    Committed is what counts against Windows' commit limit (the pagefile's error 1455)."""
    import psutil

    try:
        p = psutil.Process(pid)
        procs = [p, *p.children(recursive=True)]
    except psutil.Error:
        return 0.0, 0.0
    use = commit = 0
    for q in procs:
        try:
            m = q.memory_info()
        except psutil.Error:  # it ended between the listing and the look
            continue
        use += m.rss
        commit += getattr(m, 'private', 0)  # Windows only
    return use / 2**30, commit / 2**30


def now() -> str:
    return time.strftime('%H:%M')


class Started:
    """A step's process from its start (Run.start) on, with the peak memory of its whole
    process tree (children too) sampled every PEAK_S until it ends, whether or not anything
    waits for it yet. A sampled peak, so a spike shorter than PEAK_S is missed. With
    FAST (the default) the same thread also takes each new process in the tree out of
    Windows' efficiency mode within FAST_S (pitchiq.fast_cores)."""

    def __init__(self, name: str, proc: subprocess.Popen):
        self.name, self.proc, self.t0 = name, proc, time.time()
        self.peak = (0.0, 0.0)
        self.fast: set = set()  # (pid, start time) of the processes fast_cores switched
        self.sampler = threading.Thread(target=self._sample, name=f'peak {name}', daemon=True)
        self.sampler.start()

    def _sample(self) -> None:
        last = last_fast = 0.0
        while True:
            if FAST and time.time() - last_fast >= FAST_S:
                last_fast = time.time()
                fast_cores.tree(self.proc.pid, self.fast)
            try:
                self.proc.wait(timeout=min(PEAK_S, FAST_S) if FAST else PEAK_S)
                return
            except subprocess.TimeoutExpired:
                if time.time() - last >= PEAK_S:
                    last = time.time()
                    try:  # measuring must never stop a run
                        self.peak = tuple(map(max, self.peak, memory_gb(self.proc.pid)))
                    except Exception:
                        pass


def normal_priority(pid: int) -> None:
    """A process and everything it started back to normal priority (Run.start's `low`: a
    child takes a below-normal parent's priority, so later children are normal too)."""
    import psutil

    try:
        p = psutil.Process(pid)
        procs = [p, *p.children(recursive=True)]
    except psutil.Error:
        return
    for q in procs:
        try:
            q.nice(getattr(psutil, 'NORMAL_PRIORITY_CLASS', 0))
        except psutil.Error:  # it ended between the listing and the change
            pass


def last_try(log: Path) -> list[str]:
    """The lines of a step's log written by its latest try: after the last '=== ' header
    (`Run.start` opens the log for appending, so earlier tries are above it)."""
    lines = log.read_text(encoding='utf-8', errors='replace').splitlines()
    heads = [i for i, line in enumerate(lines) if line.startswith('=== ')]
    return lines[heads[-1] + 1 :] if heads else lines


class Run:
    """One game's run: where its files go and how its steps are launched."""

    def __init__(self, a):
        self.a = a
        self.g = a.game
        self.tags = (f'{self.g}1', f'{self.g}2')
        self.out = DATA / 'stats' / self.g / 'run'
        self.logs = self.out / 'logs'
        self.env = dict(
            os.environ,
            PIQ_VIDEO=str(a.video),
            PIQ_LINES=a.lines,
            PIQ_GIANT='50000',  # the look #17 ball's finder rule (balltrack/blob_candidates.py), in the pass
            PIQ_FAST_CORES='1' if FAST else '0',  # the steps know whether Started switches them
            PYTHONPATH=str(REPO),
            PYTHONIOENCODING='utf8',
            # ultralytics looks up two internet addresses (one.one.one.one, dns.google) when it is
            # imported, to learn whether it is online (for update checks and its own usage
            # reports); every weights file here is read from disk, so it never needs the answer
            YOLO_OFFLINE='1',
        )
        # every step gets the parent's answer; with the joiner on the maps save their pieces
        self.env[SWITCH] = '1' if look_join_on() else '0'
        self.env[ball_fast.ENV] = '1' if ball_fast.on() else '0'  # ball17's shortcuts
        self.env[camera.LINK_ENV] = '1' if camera.link_on() else '0'
        self.env[RUN_RATE_ENV] = '1' if run_rate_on() else '0'
        if look_join_on():
            self.env['PIQ_MAP_PIECES'] = '1'
        self.progress = Progress(None, None, None)  # main() points it at the match
        self.video_s = None  # the video's length in seconds, from check_video
        self.db = None  # the site's Firestore client, from check_site
        # set in a thread whose steps run beside another (the maps beside the ball): they
        # leave the coach's progress bar to the one in front
        self.beside = threading.local()
        # the passes started while the coach pins (start_early), by half, until step_pass
        # follows them; the lock keeps them and `stopping` in step with the early thread
        self.early: dict[str, Started] = {}
        self.early_lock = threading.Lock()
        self.early_watch: threading.Thread | None = None
        self.lean = False  # the first half's early pass started lean (PIQ_EARLY_LEAN)
        self.stopping = False

    def say(self, text: str) -> None:
        line = f'{now()}  {text}'
        print(line, flush=True)
        if not self.a.plan:
            self.logs.mkdir(parents=True, exist_ok=True)
            with open(self.out / 'run.log', 'a', encoding='utf-8') as f:
                f.write(f'{date.today()} {line}\n')

    def tell(self, what: str, text: str, priority: str = 'default') -> None:
        """A note to whoever runs this PC: in run/notify.log, and on their phone once
        `python -m pitchiq notify --setup` has been run. Nothing in --plan."""
        if self.a.plan:
            return
        from pitchiq.cli import notify

        notify.send(self.out, f'PitchIQ {self.g}: {what}', text[:NOTE_CHARS], priority)

    def py(
        self,
        name: str,
        *args,
        check=True,
        fewer=None,
        first=None,
        no_retry=None,
        card=None,
        wait=None,
    ) -> int:
        """Run `python -m <module> args` from the repo root, its output to logs/<name>.log.
        While it runs, the coach page's progress bar is kept up to date.

        With `check`, a step that fails is tried once more before the run stops; when its
        log says it ran out of memory, the second try runs `fewer(args)` (fewer processes).
        Steps resume from what they finished, so a retry redoes only the unfinished part.
        `first` is the exit code of a first try that already ran (a pass started early).
        `no_retry` is {exit code: text for the coach's card}: a step that ends with one of those
        has refused for a reason a second try cannot change, so the run stops at once (the text may
        be a function of the log's end, for a card that depends on why it refused).
        `wait(again)` runs just before the second try (a map waits for free commit).
        `card` is a function of the log's end for a step that failed twice: its text, or None for
        the usual 'failed twice'.
        """
        from pitchiq.cli import preflight

        rc = self.launch(name, args) if first is None else first
        if rc and check:
            log = self.logs / f'{name}.log'
            tail = '\n'.join(last_try(log)[-60:])
            if no_retry and rc in no_retry:
                raise Stop(
                    f'{name} refused (rc {rc}), so it was not tried again. The end of {log}:\n  '
                    + '\n  '.join(tail.splitlines()[-15:]),
                    coach=no_retry[rc](tail) if callable(no_retry[rc]) else no_retry[rc],
                )
            oom = preflight.out_of_memory(tail)
            again = tuple(fewer(args)) if oom and fewer else args
            how = f' with {" ".join(map(str, again[1:]))}' if again != args else ''
            self.say(f'{name} failed (rc {rc}{", out of memory" if oom else ""}): once more{how}')
            if wait:
                wait(again)
            rc = self.launch(name, again)
            if rc:
                tail = last_try(log)[-15:]
                raise Stop(
                    f'{name} failed twice (rc {rc}). The end of {log}:\n  ' + '\n  '.join(tail),
                    coach=(card('\n'.join(tail)) if card else None) or FAILED_TWICE,
                )
        return rc

    def launch(self, name: str, args) -> int:
        """One try of a step (see py); its exit code."""
        return self.follow(self.start(name, args))

    def start(self, name: str, args, low: bool = False, why: str = '') -> Started:
        """Start one try of a step and return at once; `follow` waits for it. `low` runs it
        and everything it starts below normal priority (normal_priority lifts it)."""
        cmd = [sys.executable, '-W', 'ignore', '-m', *map(str, args)]
        log = self.logs / f'{name}.log'
        self.say(f'start {name}{why}  (log: {log})')
        flags = getattr(subprocess, 'BELOW_NORMAL_PRIORITY_CLASS', 0) if low else 0
        with open(log, 'a', encoding='utf-8') as f:
            f.write(f'\n=== {time.ctime()}  {" ".join(cmd)}\n')
            f.flush()
            proc = subprocess.Popen(
                cmd, cwd=REPO, env=self.env, stdout=f, stderr=subprocess.STDOUT, creationflags=flags
            )
        return Started(name, proc)

    def follow(self, s: Started) -> int:
        """Wait for a started step, keeping the coach's progress bar; its exit code."""
        key = None if getattr(self.beside, 'on', False) else step_of(s.name)
        if key:
            self.progress.begin(key)
        while True:
            try:
                rc = s.proc.wait(timeout=TICK_S)
                break
            except subprocess.TimeoutExpired:
                if key:
                    self.tick(s.name, key)
        s.sampler.join()
        took = (time.time() - s.t0) / 60
        peak = s.peak
        held = (
            f', sampled peak of the whole tree {peak[0]:.1f} GB in use, {peak[1]:.1f} GB committed'
            if peak[0]
            else ''
        )
        self.say(f'end {s.name}  rc {rc}  ({took:.0f} min{held})')
        return rc

    def tick(self, name: str, key: str) -> None:
        """How far the running step is: the pass from its log, the rest from the clock."""
        p = self.progress
        f = None
        if key.startswith('pass_'):
            f = pass_fraction(TRACK / 'half' / name.split('_', 1)[1] / 'log.txt')
        if f is None:
            f = min(0.95, (time.time() - p.step_t0) / p.expected(key))
        p.at(f)


# ---------------------------------------------------------------- 0. checks before anything long


def check_video(path: Path) -> float:
    """The video opens, has the size and rate everything was tuned on, and decodes to its
    end (a cut-short download fails here, not hours in). Its length in seconds."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise Stop(f'cannot open {path}')
    fps = cap.get(cv2.CAP_PROP_FPS)
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if abs(fps - FPS) > 0.1 or size != SIZE:
        cap.release()
        raise Stop(
            f'{path.name} is {size[0]}x{size[1]} at {fps:.2f} fps. Everything here was built '
            f'and tuned on {SIZE[0]}x{SIZE[1]} at 30 fps (the Veo "Tactical" export).',
            coach='The video is not the Veo “Tactical” export (1080p, 30 fps) processing needs.',
        )
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, n - 60))
    ok = cap.read()[0]
    cap.release()
    if not ok:
        raise Stop(
            f'{path.name} says it has {n} frames but its last two seconds do not decode: '
            'the download may be cut short. Download it again.',
            coach='The video file looks cut short: it needs downloading again.',
        )
    return n / FPS


def check_inputs(r: Run) -> None:
    """Everything the steps still to run will read, plus the disk, memory, GPU and no
    other run beside this one (`preflight.py`), and existing halves that look wrong."""
    from pitchiq.balltrack import ball17
    from pitchiq.cli import preflight

    passes = all(passed(t) for t in r.tags)
    balls = passes and all(ball17.version(t) == ball17.VER for t in r.tags)
    maps = all((MAPS / f'{t}.npz').exists() for t in r.tags)
    need = dict(
        disk_gb=preflight.DISK_GB_LATE if passes else preflight.DISK_GB,
        ram=not maps,
        commit=not passes,
        pass_left=[preflight.pass_need_gb(TRACK / 'half' / t) for t in r.tags if not passed(t)],
        gpu=not balls,
    )
    people_found = people_problems(r)
    if people_found and not r.a.plan:  # before anything long: no look model, no run
        raise Stop(
            'before anything long:\n  - ' + '\n  - '.join(people_found),
            coach='The processing computer is not set up for the player-identity step; '
            'nothing long had started.',
        )
    found = preflight.problems(need)
    if found and os.environ.get('PIQ_RESUMED') and not r.a.plan:
        # Started again after a restart (resume.py) with nobody there to start it once more:
        # the desktop may still be taking memory or the GPU as it comes up, so wait for it.
        r.say(f'checks: not ready ({found[0]}); waiting up to {RESUME_WAIT_S // 60} min')
        until = time.time() + RESUME_WAIT_S
        while found and time.time() < until:
            time.sleep(RESUME_POLL_S)
            found = preflight.problems(need)
    found += pins_from_problems(r)
    found += people_found
    found += switch_problems(r)
    found += ball_fast_problems(r)
    short = preflight.commit_warnings(left=need['pass_left']) if need['commit'] else []
    for line in short:
        r.say(f'WARNING checks: {line}')
    H = load_halves()
    if r.g in H and H[r.g].get('video') == r.a.video.name and not r.a.trust_halves:
        spans = [(lo / FPS, hi / FPS) for lo, hi in half_frames(r.g)]
        found += [
            f'halves.json, game {r.g}: {p}. Fix the entry by hand, or pass --trust-halves'
            for p in preflight.halves_problems(spans, r.video_s)
        ]
    if not found:
        r.say(
            'checks: inputs, disk, GPU and halves are fine; memory is short (see the warning above)'
            if short
            else 'checks: inputs, disk, memory, GPU and halves are fine'
        )
        return
    text = '\n  - '.join(found)
    if r.a.plan:
        r.say(f'checks: these would stop the run:\n  - {text}')
        return
    raise Stop(
        f'before anything long:\n  - {text}',
        coach='The processing computer is not ready (space, memory or another run); '
        'nothing long had started.',
    )


DEFAULT_KEEP = 40  # candidate_features.KEEP with PIQ_KEEP unset: candidates kept a frame


def pass_switches() -> dict:
    """PIQ_KEEP and PIQ_TRUNC as the pass sees them now (-1 for a PIQ_KEEP that is no number)."""
    try:
        keep = int(os.environ.get('PIQ_KEEP') or DEFAULT_KEEP)
    except ValueError:
        keep = -1
    return {'PIQ_KEEP': keep, 'PIQ_TRUNC': os.environ.get('PIQ_TRUNC') or ''}


DEFAULT_SWITCHES = {'PIQ_KEEP': DEFAULT_KEEP, 'PIQ_TRUNC': ''}


def pass_stamp_file(tag: str) -> Path:
    return TRACK / 'half' / tag / 'switches.json'


def pass_made_with(tag: str) -> dict:
    """PIQ_KEEP and PIQ_TRUNC the half's pass was run with (`stamp_pass`); a pass with nothing
    saved counts as made with the defaults."""
    try:
        saved = json.loads(pass_stamp_file(tag).read_text(encoding='utf-8'))
        return {k: saved.get(k, v) for k, v in DEFAULT_SWITCHES.items()}
    except (OSError, ValueError, AttributeError):
        return dict(DEFAULT_SWITCHES)


def stamp_pass(tag: str) -> None:
    """Save beside the pass, as it starts, the PIQ_KEEP and PIQ_TRUNC it runs with, so a run that
    finds it finished can tell its own setting from another (`switch_problems`). Only when they
    are not the defaults: with both unset no file is made (nothing saved counts as the defaults).
    Once the pass has begun (its log.txt exists) what it began with stands: a second try or a
    resume changes nothing, and a pass begun before any stamp counts as made with the defaults."""
    f = pass_stamp_file(tag)
    if (f.parent / 'log.txt').exists():
        return
    now = pass_switches()
    if now == DEFAULT_SWITCHES:
        f.unlink(missing_ok=True)  # a stamp of an attempt that never began
        return
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(now), encoding='utf-8')


def switch_problems(r: Run) -> list[str]:
    """PIQ_KEEP (other than the 40 it is anyway) or PIQ_TRUNC set while a pass or the ball is
    already finished: those two change the detector's candidate files, which the pass and ball
    steps skip by file existence, so a pass finished with another setting would be reused as if
    this one were not there. Said before anything long. A pass finished with the same setting (it
    saved it when it started: `stamp_pass`) is fine, so a run can be resumed as it began; one with
    nothing saved counts as made with the defaults. Nothing with both unset (the default: no key,
    stamp or file of any run changes).

    The other four in the list that was missing from the resume keys reach no step that compares
    a key: PIQ_GIANT is set to 50000 for every step by `Run.env`; PIQ_BALL_VER, PIQ_HOMOG and
    PIQ_P2D make the ball step's shipped files absent (it runs again, then stops), and the stats
    read the v17 ball by name (`HalfTable.load`)."""
    now = pass_switches()
    set_ = [f'PIQ_KEEP={now["PIQ_KEEP"]}'] if now['PIQ_KEEP'] != DEFAULT_KEEP else []
    if now['PIQ_TRUNC']:
        set_.append(f'PIQ_TRUNC={now["PIQ_TRUNC"]}')
    if not set_ or not any(passed(t) and pass_made_with(t) != now for t in r.tags):
        return []
    return [
        f'{" and ".join(set_)} is set, but game {r.g} already has a finished pass and those '
        'settings change the candidates it made, which are not made again; the old result '
        'would be used as if the setting were not there. Unset it to carry on as before, or '
        f"move the game's pass and ball files aside ({TRACK / 'half'}) to make them again"
    ]


def ball_fast_problems(r: Run) -> list[str]:
    """PIQ_BALL_FAST changed since the game's ball step was begun and before it finished: ball17
    would stop (`mode_problem`), hours into the run. A finished ball is kept as it was made."""
    from pitchiq.balltrack import ball17

    if ball_done(r):
        return []
    why = ball17.mode_problem(r.g, r.tags, ball_fast.on(r.env))
    return [why] if why else []


def people_problems(r: Run) -> list[str]:
    """With the joiner on: the look model is there (`PIQ_LOOK_MODEL`, default
    PitchIQ-data/models/own1.pt), and every map that will be reused (`step_ball_and_maps` skips
    a half whose map exists) carries its pieces: a map made without PIQ_MAP_PIECES=1 is found
    here, not after the ball step (hours). A map still to be made gets the pieces from the run's
    own env. Nothing with the switch off."""
    if not look_join_on():
        return []
    from pitchiq import people
    from pitchiq.experiments import fragpieces

    found = []
    why = people.model_problem()
    if why:
        found.append(why)
    for t in r.tags:
        mp = MAPS / f'{t}.npz'
        if not mp.exists():
            continue
        state, why = fragpieces.dot_pieces(mp)
        if state != 'ok':
            found.append(
                f'people {t}: the finished map {mp.name} has no exact dot -> piece link '
                f'({state}: {why}). The run would reuse it and find this only after the ball '
                f'step. Make the pieces by hand: PIQ_MAP_PIECES=1 python -m '
                f'pitchiq.experiments.wholemap {t} --dynamic --procs N (docs/full-pipeline.md, '
                f'step 4; if {t}_feat.npz is gone make it first: python -m '
                f'pitchiq.experiments.player_lab features --tag {t}), or move the map aside to '
                f'have it made again. To finish this game without the joiner, set {SWITCH}=0.'
            )
    return found


def names_on_site(db, team: str, match: str) -> list[str]:
    """What a coach has already decided on this match that the people step would put on the wrong
    figures: each line says what and how many. Read-only; `db` is the site's Firestore client.

    `cvMapping/players.byCluster` (cluster id -> player) is keyed by report cluster id, and
    `cvReview/decisions` (verdicts on events, with the players and tracks they name) by the
    events a report found; a report made with PIQ_LOOK_JOIN=1 has other clusters and other
    events. (No shirt label typed on a cluster is stored anywhere else in the code: the roster's
    jersey numbers belong to players, not to clusters.)"""
    base = db.collection('teams').document(team).collection('matches').document(match)
    found = []
    snap = base.collection('cvMapping').document('players').get()
    named = ((snap.to_dict() or {}).get('byCluster') or {}) if snap.exists else {}
    if named:
        found.append(f'{len(named)} figure(s) named in cvMapping/players')
    snap = base.collection('cvReview').document('decisions').get()
    review = (snap.to_dict() or {}) if snap.exists else {}
    if review.get('byEvent') or review.get('missed'):
        found.append(
            f'{len(review.get("byEvent") or {})} event verdict(s) and '
            f'{len(review.get("missed") or [])} missed event(s) in cvReview/decisions'
        )
    return found


def check_names(r: Run) -> None:
    """With the joiner on and a site: stop, before anything is published, when a coach has
    already named figures or reviewed events on this match and the published report was not
    made with the joiner (or there is none). The joiner's entries are not the old clusters, so
    every saved name would sit on another player. Names on a report the joiner made are kept:
    it is the publish's own rule (`check_names_match_mode`). Nothing is changed on the site. A
    site that cannot be read now is a warning: the check right before publishing remains."""
    if not look_join_on() or r.db is None or r.a.plan or r.a.no_publish:
        return
    from pitchiq.publish_to_firestore import NamesRefused, check_names_match_mode
    from pitchiq.report_export import MODE_PEOPLE

    match = r.db.collection('teams').document(r.a.team).collection('matches').document(r.a.match)
    try:
        check_names_match_mode(match, MODE_PEOPLE)
    except NamesRefused:
        found = names_on_site(r.db, r.a.team, r.a.match)
        raise Stop(
            f'the player joiner, now on by default, would change which figure is which on match '
            f'{r.a.match}, and a coach has already worked on it ({"; ".join(found)}) without '
            'it. Nothing was published or changed. To go on with the old kind of report (the '
            f'names stay right), set {SWITCH}=0 (PowerShell: $env:{SWITCH} = "0") and run the '
            'same command again. Or, if the coach agrees to name the new figures again, clear '
            'those on the site first.',
            coach='This match was named by a coach already; the new player-identity step '
            'would put those names on the wrong players, so nothing was published.',
        ) from None
    except Exception as e:  # the publish still protects the names; the hours of work go on
        r.say(
            f'WARNING: the names a coach saved could not be checked now ({e}); carrying on, the '
            'check right before publishing will look again'
        )


def check_names_early(r: Run) -> None:
    """A run that is going to publish: ask the site, at the start, the question the publish asks
    right before it writes (`check_names_match_mode`), so a refusal comes before about nine hours
    of work and not after. With the joiner on `check_names` asks instead.

    Read-only; says nothing when the match has no names. A site that cannot be read now is a
    warning only: the check right before publishing still protects the names. Nothing at all with
    --no-publish or --plan (no site is touched)."""
    if look_join_on() or r.db is None or r.a.plan or r.a.no_publish:
        return
    from pitchiq.publish_to_firestore import NamesRefused, check_names_match_mode
    from pitchiq.report_export import MODE_CLUSTERS

    match = r.db.collection('teams').document(r.a.team).collection('matches').document(r.a.match)
    try:
        check_names_match_mode(match, MODE_CLUSTERS)
    except NamesRefused as e:
        raise Stop(
            f'before anything long: {e}',
            coach=NAMES_COULD if NO_REPORT_MARK in str(e) else NAMES_REFUSED,
        ) from None
    except Exception as e:  # the later check still protects the names; a 9-hour run goes on
        r.say(
            f'WARNING: the names a coach saved could not be checked now ({e}); carrying on, the '
            'check right before publishing will look again'
        )


def pins_from_problems(r: Run) -> list[str]:
    """--pins-from: the earlier game's first half has the pins and the panorama they are
    carried from (its second half's are needed only if this camera moved, and checked then)."""
    if not r.a.pins_from or all(registered(t) for t in r.tags):
        return []
    from pitchiq.experiments import pincal as PC

    src = f'{r.a.pins_from}1'
    d = PC.here(src)
    if PC.prepped(src) and (d / 'pins.json').exists() and (d / 'keys').is_dir():
        return []
    return [f'--pins-from {r.a.pins_from}: {d} has no pins.json, panorama or keyframes']


def check_site(a):
    """The key and the match exist, read-only, so a 10-hour run cannot fail at its last step.
    The Firestore client, or None without a site; `--ours` from the coach's request when
    it was left out."""
    if a.plan:
        return None
    if not (a.team and a.match):
        if a.no_publish:
            return None  # no site at all: the pins come from a file (see offer)
        raise Stop(
            'publishing needs --team and --match (--list-matches prints them), or pass --no-publish'
        )
    from pitchiq.publish_to_firestore import PublishError, _client

    try:
        db = _client()
    except PublishError as e:
        raise Stop(str(e)) from None
    m = db.collection('teams').document(a.team).collection('matches').document(a.match).get()
    if not m.exists:
        raise Stop(f'no match {a.match} under team {a.team} (--list-matches prints them)')
    d = m.to_dict() or {}
    print(f'publishing to: {d.get("opponentName") or "?"} on {d.get("date") or "?"}', flush=True)
    if not a.ours:
        req = m.reference.collection('cvRun').document('request').get()
        a.ours = (req.to_dict() or {}).get('ours') if req.exists else None
        if not a.ours:
            raise Stop('--ours is needed: the coach has not asked for this match on the site')
        print(f"ours: {a.ours} (from the coach's request)", flush=True)
    return db


def list_requests() -> int:
    """The matches coaches have asked to have processed, with the command for each."""
    from pitchiq.publish_to_firestore import PublishError, _client

    try:
        db = _client()
    except PublishError as e:
        print(e, file=sys.stderr)
        return 1
    reqs = read_requests(db)
    if not reqs:
        print('no coach is waiting for a match to be processed')
    taken = set(load_halves())
    for q in reqs:
        print(f'{q["date"]}  v {q["opponent"]}  ({q["state"]})')
        print(f'  video: {q["video"] or "(no link on the match yet)"}')
        code = suggest_code(q['opponent'], taken)
        taken.add(code)
        print(
            f'  python -m pitchiq process_match <downloaded video> --game {code} '
            f'--team {q["team"]} --match {q["match"]}'
        )
    return 0


def suggest_code(opponent: str, taken: set[str]) -> str:
    """A free game code from the opponent's name: 'Woodbridge' -> 'wo', then 'woo'..."""
    letters = re.sub(r'[^a-z]', '', opponent.lower()) or 'game'
    for n in range(2, 9):
        code = (letters + 'zzzzzzzz')[:n]
        if code not in taken and code != 'scrim':
            return code
    return next(f'g{c}' for c in 'abcdefghijklmnopqrstuvwxyz' if f'g{c}' not in taken)


def list_matches() -> int:
    from pitchiq.publish_to_firestore import PublishError, _client

    try:
        db = _client()
    except PublishError as e:
        print(e, file=sys.stderr)
        return 1
    for t in db.collection('teams').stream():
        print(f'team {t.id}  {(t.to_dict() or {}).get("name", "")}')
        for m in t.reference.collection('matches').stream():
            d = m.to_dict() or {}
            print(
                f'  match {m.id}  {d.get("date", "?")}  v {d.get("opponentName", "?")}  {d.get("status", "")}'
            )
    return 0


# ---------------------------------------------------------------- 1. halves


def load_halves() -> dict:
    return json.loads(HALVES.read_text(encoding='utf-8'))


def half_frames(game: str) -> list[tuple[int, int]]:
    entry = load_halves()[game]
    return [
        tuple(int(x) for x in next(v for k, v in entry.items() if k.startswith(f'H{h}'))[2:4])
        for h in (1, 2)
    ]


def add_game(game: str, video: Path, halves: list[tuple[float, float]], how: str) -> None:
    """Append the game to halves.json as text, so the hand-kept layout (and CRLF) stays."""
    entry = {'video': video.name}
    if video.resolve().parent != DOWNLOADS.resolve():
        entry['path'] = video.resolve().as_posix()
    for h, (s, e) in enumerate(halves, 1):
        entry[f'H{h}'] = [mmss(s), mmss(e), int(round(s * FPS)), int(round(e * FPS))]
    entry['approx'] = f'Added by process_match {date.today()}: {how}.'
    raw = HALVES.read_bytes().decode('utf-8')
    nl = '\r\n' if '\r\n' in raw else '\n'
    body = raw.rstrip()
    if not body.endswith('}'):
        raise Stop(f'{HALVES} does not end in }}: fix it by hand')
    lines = [f'"{k}": {json.dumps(v, ensure_ascii=False)}' for k, v in entry.items()]
    text = f'{{{lines[0]},' + nl + ''.join(f'         {s},{nl}' for s in lines[1:-1])
    text += f'         {lines[-1]}}}'
    new = body[:-1].rstrip() + ',' + nl + f'  "{game}": ' + text + nl + '}' + nl
    json.loads(new)  # never leave a broken file behind
    HALVES.write_bytes(new.encode('utf-8'))


def step_halves(r: Run) -> None:
    a, H = r.a, load_halves()
    if r.g in H:
        if H[r.g].get('video') != a.video.name:
            raise Stop(
                f'game {r.g} is already {H[r.g].get("video")!r} in halves.json: pick another --game'
            )
        (l1, h1), (l2, h2) = half_frames(r.g)
        r.say(
            f'halves: from halves.json, H1 {mmss(l1 / FPS)}-{mmss(h1 / FPS)}, H2 {mmss(l2 / FPS)}-{mmss(h2 / FPS)}'
        )
        return
    if a.plan:
        r.say('halves: to do (' + ('--h1/--h2' if a.h1 else "halves.py's activity fit") + ')')
        return
    if a.h1 and a.h2:
        halves, how = [a.h1, a.h2], 'halves given on the command line'
    else:
        r.py('halves', 'pitchiq.experiments.halves', r.g)
        import numpy as np

        os.environ['PIQ_VIDEO'] = str(a.video)
        from pitchiq.experiments import halves as finder

        z = np.load(DETS / f'{r.g}_halves.npz')
        halves, info = finder.fit(z)
        plot = finder.plot(r.g, z, halves)
        bad = finder.problems(halves, info)
        if bad:
            raise Stop(
                'the halves finder is not sure: ' + '; '.join(bad) + f'. Look at {plot}, '
                'then give --h1 and --h2 (video clock, m:ss-m:ss)',
                coach='Processing could not tell where the halves start and end; whoever runs '
                'it gives the times by hand.',
            )
        import cv2

        cap = cv2.VideoCapture(str(a.video))
        last = (
            cap.get(cv2.CAP_PROP_FRAME_COUNT) - 2
        ) / FPS  # a fit can end one sample past the video
        cap.release()
        halves = [(float(s), min(float(e), last)) for s, e in halves[:2]]
        how = (
            "halves.py's activity fit, within about a minute (2.6 min at worst on 7 known "
            f'games); the plot is {plot}'
        )
    add_game(r.g, a.video, halves, how)
    r.say(
        f'halves: H1 {mmss(halves[0][0])}-{mmss(halves[0][1])}, H2 {mmss(halves[1][0])}-{mmss(halves[1][1])} ({how})'
    )


# ---------------------------------------------------------------- 2. camera


def registered(tag: str) -> bool:
    return (HOMOG / f'{tag}_reg.npz').exists() and (HOMOG / f'{tag}_venue.npz').exists()


def step_camera(r: Run) -> None:
    halves = half_frames(r.g) if r.g in load_halves() else None
    todo = [t for t in r.tags if not registered(t)]
    if not todo:
        r.say('camera: both halves already calibrated')
    elif r.a.no_pins:
        step_camera_auto(r, halves, todo)
    else:
        step_pins(r, halves)
    if r.a.plan and todo:
        return
    for t in r.tags:
        health(r, t)
    venue(r)
    room_for_chain(r)
    go(r, r.tags[0])  # the camera is accepted: the first half's shipped chain may start


def step_camera_auto(r: Run, halves, todo) -> None:
    """--no-pins: the pin-free calibration (autocal), for a field it can read alone."""
    if r.a.plan:
        r.say(f'camera (no pins): to do for {", ".join(todo)} (about 1 h a half)')
        return
    cam = camera_minute(r, halves[0])
    for t, (lo, hi) in zip(r.tags, halves):
        if t in todo:
            r.py(
                f'camera_{t}', 'pitchiq.experiments.autocal_run', t, lo, hi,
                '--lines', r.a.lines, '--camera', cam,
            )  # fmt: skip
            if not registered(t):
                raise Stop(f'autocal finished but wrote no {t}_reg.npz / {t}_venue.npz')


# The coach's pins (experiments/pincal.py and the calibrate page). Each half gets
# autocal's gather, a loop closure and a colour panorama (about 25 min). The first
# half's panorama goes on the match as soon as it exists, so the coach can pin while
# the second half is prepared. If the tripod stayed put, the first half's pins carry
# over and the coach pins once; otherwise the second half needs its own.


# What --no-publish with --team and --match still does at the site (the run needs the pins).
NO_PUBLISH_PINS = (
    '--no-publish still touches the site for the pins: it sends the pitch panoramas to the '
    "match (cvPano) and reads the coach's saved pins (cvPins); it publishes no report. "
    'Pins already saved on this PC keep that from happening.'
)


def pins_saved(tag: str) -> bool:
    """The pins for this half are already on this PC (nothing to send or fetch for it)."""
    from pitchiq.experiments import pincal as PC

    path = PC.here(tag) / 'pins.json'
    return path.exists() and (registered(tag) or not carried_over(json.loads(path.read_text())))


def carried_over(doc) -> bool:
    """Whether a pins file was carried over by a run, not set by a person. Marked `carried`;
    files from before the mark name the half they came from in `from` (one word, a tag)."""
    if not isinstance(doc, dict):
        return False
    return bool(doc.get('carried')) or re.fullmatch(r'\w+', str(doc.get('from', ''))) is not None


def pin_url(r: Run, tag: str) -> str:
    return f'{SITE}calibrate/?team={r.a.team}&match={r.a.match}&half=h{tag[-1]}'


def others_of(r: Run, tag: str, moved: bool) -> list[str]:
    return [] if moved else [t for t in r.tags if t != tag]


def step_pins(r: Run, halves) -> None:
    from pitchiq.experiments import pincal as PC

    h1, h2 = r.tags
    src = r.a.pins_from
    if r.a.plan:
        for t in r.tags:
            if (PC.here(t) / 'pins.json').exists():
                what = 'pins in, calibration to do (5 min)'
            else:
                pano = 'panorama ready' if PC.prepped(t) else 'panorama to do (about 25 min)'
                if t == h2:
                    who = f"{h1}'s pins carried over if the camera stayed put, else " + (
                        f"{src}2's" if src else 'the coach pins it'
                    )
                elif src:
                    who = f"{src}1's pins carried over (--pins-from)"
                else:
                    who = 'the coach pins it'
                what = f'{pano}, then {who}'
            r.say(f'camera {t}: {what}')
        if not r.a.no_early:
            r.say(f'pass {h1}: starts beside the panoramas and runs while the coach pins')
        return
    db = None
    if r.a.team and r.a.match and not (r.a.no_publish and all(pins_saved(t) for t in r.tags)):
        from pitchiq.publish_to_firestore import _client

        db = _client()
    if r.a.no_publish and db is not None:
        r.say(NO_PUBLISH_PINS)
    if (db is not None and not r.a.no_wait) or src or (PC.here(h1) / 'pins.json').exists():
        start_early(r, halves)  # not when the run will stop for pins
    for t, (lo, hi) in zip(r.tags, halves):
        if not PC.prepped(t):
            r.py(f'pano_{t}', 'pitchiq.experiments.pincal', 'prep', t, lo, hi, '--lines', r.a.lines)
        if t == h1:
            if src:
                pins_from_game(r, h1)
            offer(r, db, h1)
    if r.lean:
        panos_file(r).touch()  # the panoramas' commit is free: the early pass goes up
    t = transfer(r, h1, h2)
    moved = not t['ok']
    if moved or needs_zoom_pins(t, h2):
        why = (
            'it moved between the halves'
            if moved
            else f'the zoom of {h2} could not be measured ({t.get("zoom_why", "")})'
        )
        r.say(f'camera: {why}, so {h2} needs pins of its own')
        drop_carried(h1, h2)
        if src:
            pins_from_game(r, h2)
        offer(r, db, h2)
    else:
        r.say(f"camera: it stayed put, so {h1}'s pins will carry to {h2}, unless it has its own")

    while not pins_fit(r, db, moved):
        pass  # the pins were turned down and the coach told why: wait for new ones
    if db is not None:
        for t in r.tags:
            if (PC.here(t) / 'pins_rejected.json').exists():
                PC.mark_problem(db, r.a.team, r.a.match, int(t[-1]), '')
    for t in r.tags:
        if not registered(t):
            other = others_of(r, t, moved)
            args = ['--with', *other] if other else []
            r.py(f'pincal_{t}', 'pitchiq.experiments.pincal', 'cal', t, *args, '--install')
            if not registered(t):
                raise Stop(f'pincal finished but installed no {t}_reg.npz / {t}_venue.npz')


def transfer(r: Run, src: str, dst: str) -> dict:
    """Whether `src`'s camera stood where `dst`'s did, and the turn between them
    (`pincal transfer`, kept as dst's transfer_from_<src>.json). It exits 1 when the camera
    moved, so its exit code says nothing; a run that wrote no answer stops."""
    from pitchiq.experiments import pincal as PC

    path = PC.here(dst) / f'transfer_from_{src}.json'
    if path.exists() and not keeps_pins(dst):
        old = json.loads(path.read_text())
        if old.get('ok') and 'zoom' not in old:
            path.unlink()  # written before the zoom was measured, and pins are still to carry
    if not path.exists():
        r.py(f'transfer_{dst}', 'pitchiq.experiments.pincal', 'transfer', src, dst, check=False)
    if not path.exists():
        raise Stop(
            f'comparing the cameras of {src} and {dst} failed (logs/transfer_{dst}.log)',
            coach='A step failed on the processing computer.',
        )
    return json.loads(path.read_text())


def pins_from_game(r: Run, tag: str) -> None:
    """--pins-from: an earlier game's pins for the same half, carried onto this one when
    its camera stood in the same place (the check that carries a first half's pins to the
    second, `pincal transfer`). Nobody is asked to pin, so pins that cannot carry stop the
    run, and so do carried pins that were turned down (see reject)."""
    from pitchiq.experiments import pincal as PC

    if (PC.here(tag) / 'pins.json').exists():
        return
    src = f'{r.a.pins_from}{tag[-1]}'
    rejected = PC.here(tag) / 'pins_rejected.json'
    if rejected.exists() and json.loads(rejected.read_text()).get('from') == src:
        why = json.loads(rejected.read_text()).get('why', '')
        raise Stop(
            f'the pins carried from {src} did not fit {tag} ({why}). '
            'Leave out --pins-from and pin the field.'
        )
    t = transfer(r, src, tag)
    if not t['ok']:
        raise Stop(
            f"--pins-from {r.a.pins_from}: {src}'s camera stood somewhere else ({t.get('why')}), "
            f'so its pins cannot carry to {tag}. Leave out --pins-from and pin the field.'
        )
    if not t.get('zoom'):
        raise Stop(
            f"--pins-from {r.a.pins_from}: {tag}'s zoom against {src}'s could not be measured "
            f'({t.get("zoom_why", "")}), so its pins cannot carry. Leave out --pins-from and pin '
            'the field.'
        )
    got = PC.carry_pins(src, tag)
    (PC.here(tag) / 'pins.json').write_text(json.dumps(got, indent=1))
    r.say(f'camera {tag}: {len(got["pins"])} pins carried from {src} (--pins-from)')


def offer(r: Run, db, tag: str) -> None:
    """Put a half's panorama on the match (once) for the coach to pin."""
    from pitchiq.experiments import pincal as PC

    if (PC.here(tag) / 'pins.json').exists():
        return
    if db is None:
        r.say(
            f'camera {tag}: pin {PC.here(tag) / "pano_rgb.jpg"} on the calibrate page '
            f'(the panorama of a panning camera) and save its pins.json beside it'
        )
        return
    sent = r.out / f'pano_sent_{tag}.json'
    if not sent.exists():
        try:
            PC.upload_pano(db, r.a.team, r.a.match, int(tag[-1]), tag)
        except MatchDeleted:
            raise Stop(MATCH_DELETED) from None
        sent.write_text(json.dumps({'at': time.ctime()}))
    r.say(f'camera {tag}: the panorama is on the match; the coach pins it at {pin_url(r, tag)}')


def wait_for_pins(r: Run, db, tag: str) -> None:
    """Until pins.json exists: fetched from the match, or saved there by hand."""
    from pitchiq.experiments import pincal as PC

    path = PC.here(tag) / 'pins.json'
    rejected = PC.here(tag) / 'pins_rejected.json'
    told = 0.0
    while not path.exists():
        got = PC.read_pins(db, r.a.team, r.a.match, int(tag[-1])) if db is not None else None
        if got and rejected.exists() and json.loads(rejected.read_text()).get('at') == got['at']:
            got = None  # the pins already turned down: wait for the coach to save new ones
        if got:
            path.write_text(json.dumps(got, indent=1))
            r.say(f'camera {tag}: {len(got["pins"])} pins from the match (saved {got["at"]})')
            return
        if db is not None and match_gone(db, r.a.team, r.a.match):  # nobody is left to pin it
            raise Stop(MATCH_DELETED)
        if r.a.no_wait or db is None:
            where = pin_url(r, tag) if db is not None else str(path)
            raise Stop(f'{tag} has no pins yet ({where}). Run the same command once they are in.')
        why = ''
        if rejected.exists():
            why = json.loads(rejected.read_text()).get('why', '')
        r.progress.waiting_for_pins([f'h{tag[-1]}'], why)
        if not told:  # once a wait: the coach's card says the rest
            bad = f' (the last pins did not fit: {why})' if why else ''
            r.tell('waiting for pins', f'{tag} waits for the coach to pin {pin_url(r, tag)}{bad}')
        if time.time() - told > PIN_REMIND_S:
            r.say(f'camera {tag}: waiting for the coach to pin {pin_url(r, tag)}')
            told = time.time()
        time.sleep(PIN_POLL_S)


def keeps_pins(tag: str) -> bool:
    """Already calibrated from pins that are still here: nothing is carried onto it again."""
    from pitchiq.experiments import pincal as PC

    return registered(tag) and (PC.here(tag) / 'pins.json').exists()


def needs_zoom_pins(t: dict, h2: str) -> bool:
    """The camera stayed put, but the second half's zoom could not be told, so the first
    half's pins cannot be carried to it (not asked of a half already calibrated)."""
    return bool(t['ok']) and not t.get('zoom') and not keeps_pins(h2)


def drop_carried(h1: str, h2: str) -> None:
    """Remove second-half pins that were only carried from the first."""
    from pitchiq.experiments import pincal as PC

    path = PC.here(h2) / 'pins.json'
    if path.exists() and json.loads(path.read_text()).get('from') == h1:
        path.unlink()


def page_pins(r: Run, db, tag: str) -> None:
    """Pins the coach saved on the match for a half that is still to calibrate, taken where
    this PC has none of a person's: they win over carried ones."""
    from pitchiq.experiments import pincal as PC

    path = PC.here(tag) / 'pins.json'
    if db is None or registered(tag):
        return
    if path.exists() and not carried_over(json.loads(path.read_text())):
        return
    got = PC.read_pins(db, r.a.team, r.a.match, int(tag[-1]))
    if not got or not got['pins']:
        return
    rejected = PC.here(tag) / 'pins_rejected.json'
    if rejected.exists() and json.loads(rejected.read_text()).get('at') == got['at']:
        return
    path.write_text(json.dumps(got, indent=1))
    r.say(f'camera {tag}: {len(got["pins"])} pins from the match (saved {got["at"]})')


def own_pins(r: Run) -> bool:
    """Whether the second half has pins of its own, which always win over carried ones:
    set by a person (on this PC or, through page_pins, on the match), or turned down before
    (then new ones are waited for, not replaced by carried ones)."""
    from pitchiq.experiments import pincal as PC

    h2 = r.tags[1]
    path = PC.here(h2) / 'pins.json'
    if path.exists() and not carried_over(json.loads(path.read_text())):
        return True
    return (PC.here(h2) / 'pins_rejected.json').exists()


def pins_fit(r: Run, db, moved: bool) -> bool:
    """Wait for the pins each half needs, carry the first half's over to a second half that
    has none of its own if the camera stayed put, and check every pin against the rest
    (seconds, before the 5-minute calibration). False when a set was turned down: it is set
    aside and the pin page names the pin, and the caller waits for new ones."""
    from pitchiq.experiments import pincal as PC

    h1, h2 = r.tags
    own = [h1, h2] if moved else [h1]
    if not moved:
        if needs_zoom_pins(transfer(r, h1, h2), h2):
            drop_carried(h1, h2)
            own.append(h2)
    for t in r.tags:
        page_pins(r, db, t)
    for t in own:
        wait_for_pins(r, db, t)
    if h2 not in own:
        if own_pins(r):
            own.append(h2)
            if (PC.here(h2) / 'pins.json').exists():
                r.say(f"camera {h2}: it has pins of its own, used instead of {h1}'s")
            else:
                wait_for_pins(r, db, h2)
        elif not keeps_pins(h2):
            carried = PC.carry_pins(h1, h2)
            (PC.here(h2) / 'pins.json').write_text(json.dumps(carried, indent=1))
            r.say(
                f"camera {h2}: {h1}'s pins carried over, zoom x {transfer(r, h1, h2)['zoom']:.4f}"
            )
    # the second half's own pins first: a mis-click there must not be laid on the first's
    for t in [h2, h1] if h2 in own and not moved else r.tags:
        try:
            fit = PC.fit_pins(t, others_of(r, t, moved), log=lambda s: None)
        except PC.BadPins as e:
            if h2 in own and not moved:
                # a bad pin of either half bends the joint fit: compare the two
                bad = PC.blame(h1, h2) or {t: str(e)}
            else:
                bad = {t if t in own else h1: str(e)}  # carried pins are the first half's
            first, *rest = bad.items()
            reject(r, db, *first, dict(rest))
            return False
        worst = max(fit['worst'].items(), key=lambda kv: kv[1], default=('none', 0.0))
        r.say(
            f'camera {t}: {len(fit["names"])} pins; the worst, left out, is '
            f'{worst[1]:.0f} px off ({worst[0]})'
        )
    return True


def reject(r: Run, db, tag: str, why: str, also: dict[str, str] | None = None) -> None:
    """Pins the solve cannot trust: set aside and the coach told why, for `tag` and any
    other half in `also` ({tag: why}). Stops the run when nobody is there to fix them
    (--no-wait, or no site), and when they were carried from another game (--pins-from):
    the coach never placed them."""
    from pitchiq.experiments import pincal as PC

    bad = {tag: why, **(also or {})}
    carried_in = []
    for t, text in bad.items():
        path = PC.here(t) / 'pins_rejected.json'
        (PC.here(t) / 'pins.json').replace(path)
        got = json.loads(path.read_text())
        path.write_text(json.dumps(got | {'why': text}, indent=1))
        if carried_over(got):
            carried_in.append((t, text))
    for t in r.tags:
        carried = PC.here(t) / 'pins.json'
        if carried.exists() and json.loads(carried.read_text()).get('from') in bad:
            carried.unlink()
    for t, text in bad.items():
        r.say(f'camera {t}: the pins do not fit ({text}); set aside as pins_rejected.json')
    if r.a.pins_from and carried_in:
        t, text = carried_in[0]
        raise Stop(
            f'the pins carried from {r.a.pins_from} do not fit {t}: {text}. '
            'Leave out --pins-from and pin the field.'
        )
    if db is not None:
        for t, text in bad.items():
            if t == r.tags[1]:
                offer(r, db, t)  # pinned from a file, it may have no panorama on the match yet
            PC.mark_problem(db, r.a.team, r.a.match, int(t[-1]), text)
    if db is None or r.a.no_wait:
        where = ', '.join(pin_url(r, t) if db is not None else str(PC.here(t)) for t in bad)
        texts = '; '.join(dict.fromkeys(bad.values()))
        raise Stop(
            f'the pins for {" and ".join(bad)} do not fit: {texts} ({where}). '
            'Run the same command once they are saved again.'
        )


def camera_try(r: Run, name: str, *args) -> int:
    """One stretch's calibration, its exit code. A lost worker is not the stretch's fault, so the
    same stretch is run once more (it keeps its finished stages) before the run stops."""
    from pitchiq.balltrack import watched

    for again in (False, True):
        rc = r.py(name, *args, check=False)
        if not rc or watched.DIED not in '\n'.join(last_try(r.logs / f'{name}.log')[-60:]):
            return rc
        if not again:
            r.say(f'{name}: a worker process was lost; the same stretch once more')
    raise Stop(f'{name} lost a worker process twice (logs/{name}.log)', coach=FAILED_TWICE)


def camera_minute(r: Run, h1: tuple[int, int]) -> str:
    """Calibrate one minute of the first half alone; the halves then share its camera."""
    lo, hi = h1
    for k, at in enumerate(CAMERA_TRIES, 1):
        tag = f'{r.g}cam{k}'
        if (AUTOCAL / tag / 'full.pkl').exists():
            return tag
        a = lo + int((hi - lo - CAMERA_FRAMES) * at)
        rc = camera_try(
            r, f'camera_{tag}', 'pitchiq.experiments.autocal_run', tag, a, a + CAMERA_FRAMES,
            '--lines', r.a.lines, '--homog', r.out / 'camera',
        )  # fmt: skip
        if rc == 0 and (AUTOCAL / tag / 'full.pkl').exists():
            r.say(
                f'camera: calibrated on {mmss(a / FPS)}-{mmss((a + CAMERA_FRAMES) / FPS)} ({tag})'
            )
            return tag
    raise Stop(
        f'the pin-free calibration found no pitch in {len(CAMERA_TRIES)} stretches of the first half '
        f'(logs/camera_{r.g}cam*.log). Wrong --lines colour? Otherwise this field needs pins: '
        'run without --no-pins and the coach pins it on the site.'
    )


def health(r: Run, tag: str) -> None:
    """The calibration's own check: far/near player size and height over the half."""
    path = r.out / f'cal_health_{tag}.json'
    if r.a.plan:
        r.say(f'camera check {tag}: ' + ('done' if path.exists() else 'to do'))
        return
    if not path.exists():
        r.py(f'cal_health_{tag}', 'pitchiq.experiments.cal_health', tag, '--json', path)
    from pitchiq.checks import cal_flags

    total = json.loads(path.read_text(encoding='utf-8'))['total']
    flags = cal_flags(total) if total else ['no frames read']
    if not flags:
        r.say(f'camera check {tag}: ok')
    elif r.a.trust_cal:
        r.say(f'camera check {tag}: {", ".join(flags)}; carrying on (--trust-cal)')
    else:
        raise Stop(
            f'the calibration of {tag} looks wrong: {", ".join(flags)} ({path}). Every position '
            'after this would be off. Pin the field, or pass --trust-cal to carry on anyway.',
            coach='The camera’s view of the pitch did not line up, so every position would be off.',
        )


def venue_docs(r: Run) -> list[dict]:
    """The halves' comparisons with earlier games (venue_<tag>.json), as written."""
    paths = [r.out / f'venue_{t}.json' for t in r.tags]
    return [json.loads(p.read_text(encoding='utf-8')) for p in paths if p.exists()]


def venue(r: Run) -> None:
    """Where the camera stood against earlier games filmed from the same spot
    (`experiments/venue_check.py`, about 10 s a game on disk). Its flag joins the
    self-checks at the end; nothing stops here, and a comparison that fails is skipped."""
    from pitchiq import run_checks

    done = (r.out / f'venue_{r.tags[0]}.json').exists()
    if r.a.plan:
        r.say('camera against earlier games: ' + ('done' if done else 'to do (a minute)'))
        return
    if not done:
        r.py(f'venue_{r.g}', 'pitchiq.experiments.venue_check', 'check', *r.tags,
             '--out', r.out, check=False)  # fmt: skip
    c = run_checks.camera(venue_docs(r))
    r.say(f'camera against earlier games: {c.text}')
    p = run_checks.paint(paint_errors(r.tags))
    if p.ok is False:
        r.say(f'WARNING: {p.text}')


def paint_errors(tags: list[str]) -> dict[str, float | None]:
    """Each half's paint p90 in metres, from its installed venue file."""
    import numpy as np

    out = {}
    for t in tags:
        path = HOMOG / f'{t}_venue.npz'
        out[t] = float(np.load(path)['err_p90']) if path.exists() else None
    return out


# ---------------------------------------------------------------- 3. pass, 4. map


def passed(tag: str) -> bool:
    """The half's pass finished: HALF DONE, its players and its camera file. A half passed
    before 2026-11-21 may have only the Hybrid 90 folder's copy of the camera; the map makes
    the file from it (`balltrack/camera.py`)."""
    log = TRACK / 'half' / tag / 'log.txt'
    done = log.exists() and 'HALF DONE' in log.read_text(encoding='utf-8', errors='replace')
    cam = (HOMOG / f'{tag}_camera.npz').exists() or (H3D / f'{tag}_smooth2.npz').exists()
    return done and cam and (DETS / f'{tag}_dets.npz').exists()


def camera_kind_problem(r: Run, t: str) -> str:
    """A line to say when half t, passed before, would not be placed as PIQ_CAM_LINK now asks
    (the run keeps the camera file and the map it finds); '' when there is nothing to say."""
    import numpy as np

    path, mapped = HOMOG / f'{t}_camera.npz', MAPS / f'{t}.npz'
    if not path.exists():
        return ''
    with np.load(path) as z:
        linked = 'linked' in z.files
    if linked != camera.link_on(r.env):
        return (
            f'WARNING: {t} keeps the {"linked" if linked else "averaged"} camera of an earlier '
            'pass, not what PIQ_CAM_LINK now asks (linked unless it is 0): to change it, '
            'stitch the half again (half.py --stitch-only), then delete its map and stats'
        )
    if linked and mapped.exists() and mapped.stat().st_mtime < path.stat().st_mtime:
        return f'WARNING: {t}: the map is older than the linked camera: delete it and its stats'
    return ''


def ball_kind_problem(t: str) -> str:
    """A line to say when half t's ground ball and its players were placed by different cameras
    (one linked, one averaged: PIQ_CAM_LINK); '' when they match or either file is missing."""
    import numpy as np

    from pitchiq.balltrack import ball17

    paths = (
        HOMOG / f'{t}_camera.npz',
        HOMOG.parent / f'h3d_{ball17.version(t)}' / f'{t}_smooth2.npz',
    )
    if not all(p.exists() for p in paths):
        return ''
    kinds = []
    for p in paths:
        with np.load(p) as z:
            kinds.append('linked' if 'linked' in z.files else 'averaged')
    if kinds[0] == kinds[1]:
        return ''
    return (
        f'WARNING: {t}: the players are placed by the {kinds[0]} camera and the ground ball by the '
        f'{kinds[1]} one: ball-to-player figures mix the two (PIQ_CAM_LINK, docs/full-pipeline.md)'
    )


def room_for_retry(r: Run, t: str) -> None:
    """Before half t's failed pass is tried again beside another pass: wait for the commit it
    still needs, at most preflight.PASS_WAIT_S, as a map's retry does."""
    from pitchiq.cli import preflight

    with r.early_lock:
        beside = any(u != t and s.proc.poll() is None for u, s in r.early.items())
    if not beside:
        return
    left = preflight.pass_need_gb(TRACK / 'half' / t)
    need = (preflight.PASS_COMMIT_GB if left is None else left) + preflight.START_KEEP_GB
    preflight.wait_for_room(r.say, preflight.PASS_WAIT_S, need, f'pass {t}', 'its second try')


def short_pass(r: Run, t: str) -> tuple:
    """The arguments that give half t's pass, run in its usual place, fewer detector processes
    when commit is short (preflight.pass_workers), with one line saying so; () when it is
    not, and when all the pass has left is its shipped chain."""
    from pitchiq.balltrack import config
    from pitchiq.cli import preflight

    if (TRACK / 'half' / t / 'early.done').exists():
        return ()
    n, why = preflight.pass_workers(config.HALF_WORKERS)
    if why is None:
        return ()
    r.say(f'pass {t}: {why}')
    return ('--workers', n)


def step_pass(r: Run) -> None:
    """Each half's pass: followed if it started early (start_early), else run now. An early
    pass that failed is retried like any step (it resumes from its marks)."""
    h1, h2 = r.tags
    for t, (lo, hi) in zip(r.tags, half_frames(r.g) if r.g in load_halves() else [(0, 0)] * 2):
        with r.early_lock:
            early = r.early.pop(t, None)
        if early is None and passed(t):
            r.say(f'pass {t}: done')
            if why := camera_kind_problem(r, t):
                r.say(why)
        elif r.a.plan:
            r.say(f'pass {t}: to do (1.5-2 h)')
        else:
            rc = None
            if early is not None:
                rc = r.follow(early)
                if rc == 0 and not passed(t):
                    rc = 1  # it said nothing wrong but did not finish: try again
            if rc != 0:  # not started early, or failed
                stamp_pass(t)
                short = short_pass(r, t) if early is None else ()
                r.py(
                    f'pass_{t}', 'pitchiq.balltrack.half', t, lo, hi, *short,
                    fewer=fewer_pass, first=rc,
                    wait=lambda again, t=t: room_for_retry(r, t),
                )  # fmt: skip
            if not passed(t):
                raise Stop(
                    f'the pass of {t} ended without HALF DONE ({TRACK / "half" / t / "log.txt"})'
                )
        if t == h1:
            if r.early_watch is not None:
                r.early_watch.join()  # it starts the second pass only while the first runs
            go(r, h2)  # the first half's pass is over: the second's shipped chain may start


# The passes start before the camera is calibrated (session steps 3.12 and 3.11). Only a
# pass's shipped chain reads the camera, so the first half's pass starts with the camera
# step, beside the panoramas, when there is free commit for both (early_room; the sizes are
# preflight.PASS_COMMIT_GB, PANO_COMMIT_GB, CHAIN_COMMIT_GB and START_KEEP_GB), and runs while
# the coach pins, below
# normal priority so that the panoramas and the calibration keep the processor. It does not
# start when the run will stop for pins, which would end it. Its shipped chain waits for
# run/ship_<h1>, which the camera step writes once the camera is accepted. When it has done
# everything else (half/<h1>/early.done), the second half's pass starts too, if there is
# commit for it; its shipped chain waits for run/ship_<h2>, written when the first half's
# pass ends, since two halves' shipped chains at once ran Windows out of commit. step_pass
# then follows each. A pass runs below normal until its own ship file is written.


def ship_file(r: Run, t: str) -> Path:
    """Half t's shipped chain may start once this file exists (half.py --after)."""
    return r.out / f'ship_{t}'


def start_early(r: Run, halves) -> None:
    """The first half's pass, started while the coach pins; the second's follows it."""
    h1 = r.tags[0]
    if passed(h1):
        return
    if r.a.no_early:
        r.say(f'pass {h1}: not started early (--no-early), it runs in its usual place')
        return
    lean = None
    if os.environ.get('PIQ_EARLY_LEAN', '1') == '1':  # on unless switched off
        room, lean = early_room_lean(r, h1)
        if not room:
            return
    elif not early_room(r, h1):
        return
    for t in r.tags:
        ship_file(r, t).unlink(missing_ok=True)  # only this run's camera and passes say go
        (TRACK / 'half' / t / 'early.done').unlink(missing_ok=True)  # nor an older pass
    panos_file(r).unlink(missing_ok=True)
    r.lean = lean is not None
    early_pass(r, h1, halves[0], lean)
    r.early_watch = threading.Thread(
        target=start_second, args=(r, halves[1]), name='early', daemon=True
    )
    r.early_watch.start()


def panos_file(r: Run) -> Path:
    """A lean early pass goes up to its full size once this file exists (half.py --full)."""
    return r.out / 'panos_done'


def early_room_lean(r: Run, t: str) -> tuple[bool, tuple[int, int] | None]:
    """early_room with the lean start on (unless PIQ_EARLY_LEAN=0): (whether half t's pass may start early, the two
    detector counts of a lean one or None for a whole one). Lean only where a whole one has
    no room and a panorama is still to be made; one line says which of the three it is."""
    from pitchiq.balltrack import config
    from pitchiq.cli import preflight
    from pitchiq.experiments import pincal as PC

    pano = any(not PC.prepped(u) for u in r.tags)
    ok, why = preflight.early_pass_room(pano)
    if ok:
        beside = 'beside the panoramas' if pano else 'the panoramas being made already'
        r.say(f'pass {t}: started early and whole, {beside}: {why}')
        return True, None
    lean, more = preflight.early_lean(config.HALF_WORKERS) if pano else (None, why)
    if lean is None:
        r.say(f'pass {t}: not started early, it runs in its usual place: {more}')
        return False, None
    r.say(
        f'pass {t}: started early and lean, as a whole one has no room beside a panorama: '
        f'{lean[0]} detector processes and no classifier until the panoramas are made, then '
        f'{lean[1]} processes: {more}'
    )
    return True, lean


def early_room(r: Run, t: str, chain: bool = False) -> bool:
    """Whether half t's pass may start early: there is commit for it, for a panorama if one
    is still to be made, and for the first half's shipped chain if it has started (`chain`;
    preflight.early_pass_room). If not, it says so, and the pass runs after
    the camera as with --no-early."""
    from pitchiq.cli import preflight
    from pitchiq.experiments import pincal as PC

    ok, why = preflight.early_pass_room(any(not PC.prepped(u) for u in r.tags), chain=chain)
    if not ok:
        r.say(f'pass {t}: not started early, it runs in its usual place: {why}')
    return ok


def early_pass(r: Run, t: str, frames, lean: tuple[int, int] | None = None) -> None:
    lo, hi = frames
    with r.early_lock:
        if r.stopping:
            return
        stamp_pass(t)
        ship = ship_file(r, t)
        low = not ship.exists()
        why = f' early, its shipped chain after {ship.name}' + (', low priority' if low else '')
        args = ('pitchiq.balltrack.half', t, lo, hi, '--after', ship)
        if lean:
            args += ('--lean', lean[0], '--workers', lean[1], '--full', panos_file(r))
        r.early[t] = r.start(f'pass_{t}', args, low=low, why=why)


def start_second(r: Run, frames) -> None:
    """The second half's pass, once the first's has done all it can before the camera: the
    detectors and the players are then free. Nothing if the first ended before that."""
    h1, h2 = r.tags
    first = r.early.get(h1)
    if first is None:
        return
    done = TRACK / 'half' / h1 / 'early.done'
    while first.proc.poll() is None and not done.exists():
        time.sleep(EARLY_POLL_S)
    if first.proc.poll() is not None or passed(h2):
        return
    if early_room(r, h2, chain=ship_file(r, h1).exists()):
        early_pass(r, h2, frames)


def room_for_chain(r: Run) -> None:
    """Before the first half's shipped chain may start beside the second half's early pass
    (pins that came after the first had done everything else): wait for its commit, at most
    preflight.PASS_WAIT_S. Panoramas are all made by then."""
    from pitchiq.cli import preflight

    if r.a.plan:
        return
    with r.early_lock:
        passes = [r.early.get(t) for t in r.tags]
    if not all(s is not None and s.proc.poll() is None for s in passes):
        return
    need = preflight.CHAIN_COMMIT_GB + preflight.START_KEEP_GB
    preflight.wait_for_room(
        r.say, preflight.PASS_WAIT_S, need, f'pass {r.tags[0]}', 'its shipped chain'
    )


def go(r: Run, t: str) -> None:
    """Half t's shipped chain may start: its file for the pass to see, and its pass, if it
    started early, back to normal priority."""
    if r.a.plan:
        return
    ship_file(r, t).touch()
    with r.early_lock:
        s = r.early.get(t)
    if s is not None and s.proc.poll() is None:
        normal_priority(s.proc.pid)


def stop_early(r: Run) -> None:
    """Never leave an early pass running behind a stopped run: it would go on alone, and
    the next run would refuse to start beside it (preflight). It resumes from its marks."""
    from pitchiq.balltrack.half import kill_tree

    with r.early_lock:
        r.stopping = True
        left = [s for s in r.early.values() if s.proc.poll() is None]
        r.early.clear()
    for s in left:
        r.say(f'stopping {s.name}: the next run resumes it from what it finished')
        kill_tree(s.proc.pid)


def ball_done(r: Run) -> bool:
    from pitchiq.balltrack import ball17

    return all(ball17.version(t) == ball17.VER for t in r.tags)


def flight_check(r: Run) -> None:
    """The 3D ball's own check of the camera (`checks.flight_flags`): a half where next to
    no ball fits as a flight, or the chains miss, was seen through a camera solved at the
    wrong height, or with flight units that do not match it (Woodbridge and
    Wardlaw-Hartridge before 2026-11-22). The stats would put every kick on the grass.
    `--trust-cal` carries on."""
    import numpy as np

    from pitchiq.balltrack import ball17
    from pitchiq.checks import flight_flags

    for t in r.tags:
        d = TRACK / f'h3d_{ball17.version(t)}'
        chains, ball = d / f'{t}_chains2.npy', d / f'{t}_ball3d2.npz'
        if not (chains.exists() and ball.exists()):
            if r.a.plan:
                r.say(f'flight check {t}: to do')
            continue
        flags = flight_flags(np.load(chains, allow_pickle=True), np.load(ball)['state'])
        if not flags:
            r.say(f'flight check {t}: ok')
        elif r.a.trust_cal or r.a.plan:
            why = ' (--trust-cal)' if r.a.trust_cal else ''
            r.say(f'flight check {t}: {", ".join(flags)}; carrying on{why}')
        else:
            raise Stop(
                f'the 3D ball of {t} says its camera is wrong: {", ".join(flags)} ({chains}). '
                'Every kick would be put on the grass. Check the camera height and pins, '
                'or pass --trust-cal to carry on anyway.',
                coach='The ball’s flights did not fit this camera, so the stats would treat '
                'every kick as a ground ball.',
            )


def step_ball_and_maps(r: Run) -> None:
    """The ball step and both halves' maps at the same time.

    The ball (the look #17 ball over both halves at once, self-trained on this game's own
    tracks) needs both passes. The maps need only each pass's players and camera, not the
    ball, so they run beside it. The ball is the long one, 2.5-4 h and mostly the GPU, and it
    keeps the coach's progress bar; the maps (15-40 min a half, the CPU) leave free what it
    may still ask for and are done long before its 3D stage, the part that needs the most memory.
    A map that fails is said at once; the run stops when the ball has finished (its work is
    kept either way, and a rerun skips it).
    """
    todo = [t for t in r.tags if not (MAPS / f'{t}.npz').exists()]
    ball = not ball_done(r)
    if r.a.plan:
        work = 'to do (about 2.5-4 h: 35 min of training, TAPNext bridges, 3D per half)'
        r.say(f'ball {r.g}: ' + (work if ball else 'done'))
        for t in r.tags:
            if why := ball_kind_problem(t):
                r.say(why)
        beside = ', beside the ball' if ball else ''
        for t in r.tags:
            r.say(f'map {t}: ' + (f'to do (15-30 min{beside})' if t in todo else 'done'))
        flight_check(r)
        return
    for t in todo:
        if t in HELD_OUT and not r.a.final:
            raise Stop(f'{t} is held out: its map is made once, with --final')
    # The features need the GPU and a video read, so they go first, alone. The pass makes
    # them; only a half passed before 2026-11-21 lacks them (deleted that day).
    for t in todo:
        if not (DETS / f'{t}_feat.npz').exists():  # the map links worse without
            r.py(f'features_{t}', 'pitchiq.experiments.player_lab', 'features', '--tag', t)
    failed: list[BaseException] = []
    mapping = [None]  # the half the maps are on

    def maps():
        r.beside.on = ball
        try:
            if MAP_DYNAMIC and todo:
                mapping[0] = todo[0]
                map_all(r, todo, BALL_PEAK_GB if ball else 0.0)
                return
            for t in todo:
                mapping[0] = t
                map_one(r, t, ball and not ball_done(r))  # a ball that finished holds nothing
        except BaseException as e:  # Stop, or a bug: raised in the main thread after the ball
            failed.append(e)
            if ball:
                why = 'The ball step goes on; the run stops when it ends.'
                r.say(f'map stopped: {e}. {why}')
                r.tell('map stopped', f'{e}\n\n{why}', 'high')

    for t in r.tags:
        if t not in todo:
            r.say(f'map {t}: done')

    def after_maps(args):
        """A ball that ran out of memory beside the maps tries again once they are done."""
        if side.is_alive():
            r.say(f'ball {r.g}: out of memory beside the maps; trying again once they finish')
            side.join()
        return args

    side = threading.Thread(target=maps, name='maps', daemon=True)
    side.start()
    follow = False  # whether the coach's bar follows the maps once the ball is done
    try:
        if ball:
            tags = ','.join(r.tags)
            r.py(f'ball17_{r.g}', 'pitchiq.balltrack.ball17', r.g, tags, fewer=after_maps)
            follow = True
        else:
            r.say(f'ball {r.g}: done')
    finally:
        # never leave a map running behind a stopped run: its processes would go on alone
        shown = None
        while side.is_alive():
            key = step_of(f'map_{mapping[0]}') if follow and mapping[0] else None
            if key and key != shown:  # the bar moves on from the ball to the map
                r.progress.begin(key)
                shown = key
            elif key:
                r.tick(f'map_{mapping[0]}', key)
            side.join(timeout=TICK_S)
    if ball:
        from pitchiq.balltrack import ball17

        missing = [t for t in r.tags if ball17.version(t) != ball17.VER]
        if missing:
            log = DATA / 'ball17' / r.g / 'log.txt'
            raise Stop(f'the ball step left no v17 ball for {", ".join(missing)} ({log})')
    if failed:
        raise failed[0]
    for t in r.tags:
        if why := ball_kind_problem(t):
            r.say(why)
    flight_check(r)


def map_one(r: Run, t: str, ball: bool) -> None:
    """One half's map, with as many processes as the memory free now allows after what the ball step
    running beside it (`ball`) may still ask for: its measured peak less what it holds now
    (preflight.ball_left; BALL_GB each of RAM and commit when its use cannot be read)."""
    from pitchiq.cli import preflight

    extra = ['--final'] if t in HELD_OUT else []
    ram_left, commit_left = preflight.ball_left(BALL_GB) if ball else (0.0, 0.0)
    n, why = preflight.map_procs(MAP_PROCS, MAP_GB, 3.0 + ram_left, commit_left)
    if 'PIQ_MAP_PROCS' in os.environ:
        why += f' (PIQ_MAP_PROCS={MAP_PROCS} is the most)'
    kept = (
        f', {ram_left:.1f} GB of RAM and {commit_left:.1f} GB of commit kept for the ball'
        if ball
        else ''
    )
    r.say(f'map {t}: {n} processes (at most {MAP_PROCS}): {why}{kept}')
    if n == 1:  # little room: wait up to 5 min if free commit is under 4.5 GB, then go on
        preflight.wait_for_map_room(r.say, preflight.MAP_FIRST_WAIT_S)

    def room_for_retry(again):  # a retry at 1 process after the map died waits up to 15 min
        if int(again[again.index('--procs') + 1]) == 1:
            preflight.wait_for_map_room(r.say, preflight.MAP_RETRY_WAIT_S)

    r.py(f'map_{t}', 'pitchiq.experiments.wholemap', t, '--procs', n, *extra, fewer=fewer_map,
        wait=room_for_retry)  # fmt: skip
    (DETS / f'{t}_feat.npy').unlink(missing_ok=True)  # the map's unpacked copy (5 GB)


def map_all(r: Run, todo: list[str], ball_peak_gb: float) -> None:
    """The maps of every half still to do, in one pool whose size follows free commit
    (PIQ_MAP_DYNAMIC; `wholemap --dynamic`). It keeps `ball_peak_gb` less what the ball step
    holds free while that step runs, and nothing once it has ended."""
    extra = ['--final'] if any(t in HELD_OUT for t in todo) else []
    r.say(f'map {" ".join(todo)}: one pool of up to {MAP_PROCS} processes that follows free commit')
    r.py(
        f'map_{todo[0]}', 'pitchiq.experiments.wholemap', *todo, '--dynamic', '--procs', MAP_PROCS,
        '--ball-reserve-gb', ball_peak_gb, '--run-log', r.out / 'run.log', *extra, fewer=fewer_map,
    )  # fmt: skip
    for t in todo:
        (DETS / f'{t}_feat.npy').unlink(missing_ok=True)  # the map's unpacked copy (5 GB)


def fewer_map(args):
    """A map that ran out of memory tries again with half the processes."""
    a = list(args)
    i = a.index('--procs') + 1
    a[i] = max(1, int(a[i]) // 2)
    return a


def fewer_pass(args):
    """A pass that ran out of memory tries again with half the detector processes and one
    ball lane, and never with more processes than it started with (short_pass may have given
    it fewer than half already). It resumes from the chunks it finished."""
    from pitchiq.balltrack import config

    had = [int(n) for a, n in zip(args, args[1:]) if a == '--workers']
    return [*args, '--workers', max(1, min([config.HALF_WORKERS // 2, *had])), '--lanes', 1]


# ---------------------------------------------------------------- 5. stats


def attacks_first(r: Run) -> str:
    """The end ours attack in the first half, from where each team stands on the map."""
    if r.a.attacks_first:
        return r.a.attacks_first
    from pitchiq.map_stats import MapTable, defends_left, lighter_team

    ends = []
    for t in r.tags:
        path = MAPS / f'{t}.npz'
        light = lighter_team(path)
        ours = light if r.a.ours == 'lighter' else 1 - light
        ends.append('right' if defends_left(MapTable.load(path))[ours] else 'left')
    if ends[0] == ends[1]:
        raise Stop(
            f'the maps put ours attacking {ends[0]} in both halves, so which team is which is in '
            'doubt. Check --ours, and give --attacks-first left|right (the end ours attack first).'
        )
    r.say(f'attacking: ours attack {ends[0]} in the first half (from the map)')
    return ends[0]


def stats_key(ours: str, side: str, tag_log: Path | None, look_join: str | None = None) -> dict:
    """What a finished half's stats were made from: a different key, and the half is counted again.

    `source`: a report from the old video path (no `source` in its key) is counted again, and
    `pictures`: one from the table made before the players' pictures were cut is made again.
    `team_veto` is there only while PIQ_TEAM_VETO=1, so a half finished with the switch off
    keeps the key it always had, and turning the switch on (or off again) counts it again.
    `look_join` (with the joiner only; the hash of the halves' people-step keys) does the same:
    stats made with other entries, other settings or another model are made again.
    `top_full_window` (PIQ_TOP_FULL_WINDOW=1 only) likewise: a half's top speeds were made from
    full-second windows only."""
    from pitchiq.identity import team_veto_sightings

    key = dict(ours=ours, attacks_first=side, tag_log=str(tag_log) if tag_log else None,
               tag_log_mtime=tag_log.stat().st_mtime if tag_log else None, source='table',
               pictures=True)  # fmt: skip
    if veto := team_veto_sightings():
        key['team_veto'] = veto
    if look_join:
        key['look_join'] = look_join
    if top_full_window_on():  # PIQ_TOP_FULL_WINDOW=1 only: finished games keep the key they had
        key['top_full_window'] = True
    return key


def team_a_rule_changed(path: Path) -> bool:
    """Whether a half's team_a differs between the rule before ec67a3f (the median of the windows'
    raw kits) and the one now (`map_table.half_kit_lab`: each window's kit after its swap), read
    from the saved map alone: the two name opposite shirts as the lighter team. Only eb2 and ww2 of
    the games so far. False when the map is missing, has no kits, or cannot be read: such a half
    is left as it was."""
    import numpy as np

    from pitchiq.map_table import half_kit_lab

    try:
        with np.load(path) as z:
            if 'kit_lab' not in z.files:
                return False
            old = np.median(z['kit_lab'], axis=0)
            new = half_kit_lab(z)
        return int(np.argmax(old[:, 0])) != int(np.argmax(new[:, 0]))
    except (OSError, ValueError, KeyError):
        return False


def half_stats_key(key: dict, path: Path) -> dict:
    """`stats_key` for one half: a half whose team_a changed with ec67a3f carries `team_kit`, so
    stats finished before it (no such field) are counted again, and once only. Every other half
    keeps the key it had.

    `run_rate` only for a half that would get the seen pair (`camera.seen_pair`: a linked
    camera and a map made from it). A finished half on the averaged camera keeps its key, so
    starting it again counts nothing anew; once stitched linked and mapped again it is counted
    again."""
    if team_a_rule_changed(path):
        key = {**key, 'team_kit': 'swapped'}
    if camera.seen_pair(HOMOG / f'{path.stem}_camera.npz', path):
        key = {**key, 'run_rate': True}
    return key


def look_join_key(r: Run) -> dict:
    """`stats_key`'s extra argument: nothing with the joiner off, else the hash of both halves'
    people-step keys as the step recorded them."""
    if not look_join_on():
        return {}
    from pitchiq import people

    keys = {}
    for t in r.tags:
        f = r.out / f'people_{t}.key.json'
        if not f.exists():
            raise Stop(f'the people step has not finished for {t}: {f} is missing')
        keys[t] = json.loads(f.read_text())
    return {'look_join': people.run_key(keys)}


def people_done(r: Run, t: str, key: dict) -> bool:
    f = r.out / f'people_{t}.key.json'
    return f.exists() and json.loads(f.read_text()) == key and people_map(t).exists()


def people_map(t: str) -> Path:
    from pitchiq import people

    return people.derived_map(t)


def step_people(r: Run) -> None:
    """With the joiner on, after the maps and before the stats: the look file, the joined persons,
    the cut tracks and the entries (`pitchiq/people.py`), one process a half, CPU but for the look
    embedding (GPU, under a minute). Resumes: a half whose key is unchanged is skipped. Any failure
    stops the run; nothing falls back to today's clusters."""
    from pitchiq import people
    from pitchiq.experiments import fragpieces

    if r.a.plan:
        for t in r.tags:
            r.say(
                f'people {t}: '
                + (
                    'done'
                    if people_map(t).exists()
                    else 'to do (about 4-6 min, GPU for under a minute)'
                )
            )
        return
    check_names(r)
    model = people.model_path()
    if why := people.model_problem(model):
        raise Stop(why)
    for t in r.tags:
        if t in HELD_OUT and not r.a.final:
            raise Stop(f'{t} is held out: its people are made once, with --final')
        mp = MAPS / f'{t}.npz'
        state, why = fragpieces.dot_pieces(mp)
        if state != 'ok':
            raise Stop(
                f'people {t}: the map has no exact dot -> piece link ({state}: {why}). Make the '
                f'pieces for the mapped half: PIQ_MAP_PIECES=1 python -m pitchiq.experiments.wholemap '
                f'{t} --dynamic --procs N (docs/full-pipeline.md, step 4), then run again, or '
                f'set {SWITCH}=0 to go on without the joiner.'
            )
        key = people.step_key(t, model)
        if people_done(r, t, key):
            r.say(f'people {t}: done')
            continue
        args = ['pitchiq.people', 'step', t, '--model', model]
        if t in HELD_OUT:
            args.append('--final')
        r.py(f'people_{t}', *args)
        (r.out / f'people_{t}.key.json').write_text(json.dumps(people.step_key(t, model)))


def step_functions() -> tuple:
    """The run's steps in order, with the people step after the maps unless PIQ_LOOK_JOIN=0."""
    if look_join_on():
        return (
            step_halves,
            step_camera,
            step_pass,
            step_ball_and_maps,
            step_people,
            step_stats,
            step_publish,
        )
    return (step_halves, step_camera, step_pass, step_ball_and_maps, step_stats, step_publish)


def step_stats(r: Run) -> None:
    if r.a.plan:
        if all((MAPS / f'{t}.npz').exists() for t in r.tags):
            attacks_first(r)  # read-only: shows what the stats would be told
        for t in r.tags:
            r.say(
                f'stats {t}: '
                + ('done' if (r.out / f'pipe_{t}.json').exists() else 'to do (a few minutes)')
            )
        return
    side = attacks_first(r)
    tag_log = Path(r.a.tag_log).resolve() if r.a.tag_log else None
    key = stats_key(r.a.ours, side, tag_log, **look_join_key(r))
    for t in r.tags:
        out, kfile = r.out / f'pipe_{t}.json', r.out / f'pipe_{t}.key.json'
        half_key = half_stats_key(key, MAPS / f'{t}.npz')
        if out.exists() and kfile.exists() and json.loads(kfile.read_text()) == half_key:
            r.say(f'stats {t}: done')
            continue
        if run_rate_on() and not half_key.get('run_rate'):
            r.say(f'stats {t}: metres a minute the old way, no linked camera under this map')
        args = ['half', t, '--ours', r.a.ours, '--attacks-first', side, '--out', out]
        if tag_log:
            args += ['--tag-log', tag_log]
        r.py(f'stats_{t}', 'pitchiq.experiments.cached_report', *args)
        kfile.write_text(json.dumps(half_key))


# ---------------------------------------------------------------- 6. publish


def step_publish(r: Run) -> None:
    pipe, full = r.out / f'pipe_{r.g}.json', r.out / f'{r.g}_report.json'
    if not r.a.no_publish:
        check_names(r)  # joiner only: a coach may have named figures since the run began
    if r.a.plan:
        if r.a.no_publish:
            r.say('publish: --no-publish, the report file only')
        elif r.a.team and r.a.match:
            r.say(f'publish: to team {r.a.team}, match {r.a.match} (checked when the run starts)')
        else:
            r.say('publish: needs --team and --match (--list-matches), or --no-publish')
        return
    halves = [r.out / f'pipe_{t}.json' for t in r.tags]
    r.py(
        'merge',
        'pitchiq.experiments.cached_report',
        'merge',
        *halves,
        '--out',
        pipe,
        '--min-minutes',
        MIN_MINUTES,
        *(['--stop-crossed-teams'] if r.a.stop_crossed_teams else []),
        no_retry={CROSSED_TEAMS_RC: TEAMS_CROSSED},
    )
    maps = [stats_map_path(t, MAPS) for t in r.tags]
    r.py(
        'map_report',
        'pitchiq',
        'map_report',
        *maps,
        '--ours',
        r.a.ours,
        '--into',
        pipe,
        '--halves',
        *halves,
        '--out',
        full,
    )
    self_check(r, full)
    if r.a.no_publish:
        r.say(f'report written, not published: {full}')
        return
    r.py(
        'publish',
        'pitchiq',
        'publish_report',
        full,
        '--team',
        r.a.team,
        '--match',
        r.a.match,
        no_retry={NAMES_REFUSED_RC: names_card, MATCH_DELETED_RC: MATCH_DELETED},
        card=unread_card,
    )
    r.say(f'published {full.name} to match {r.a.match}')
    publish_viewer(r, full)


def publish_viewer(r: Run, full: Path) -> None:
    """The match viewer's map and moments (viewer_export, then publish_viewer), after the stats.

    Never stops the run and is never tried twice: the stats are already on the site, and a
    viewer that fails costs the coach the viewer and nothing else. It says so in run.log and
    notify.log, with the log to read.
    """
    view = r.out / 'view'
    for name, args in (
        (
            'viewer',
            (
                'pitchiq',
                'viewer_export',
                r.g,
                '--ours',
                r.a.ours,
                '--report',
                full,
                '--run-dir',
                r.out,
                '--out',
                view,
            ),
        ),
        (
            'publish_viewer',
            ('pitchiq', 'publish_viewer', view, '--team', r.a.team, '--match', r.a.match),
        ),
    ):
        rc = r.py(name, *args, check=False)
        if rc == MATCH_DELETED_RC:
            raise Stop(MATCH_DELETED)
        if rc:
            text = (
                f'{name} failed; the stats are published without the match viewer. '
                f'See {r.logs / (name + ".log")}'
            )
            r.say(text)
            r.tell('no match viewer', text)
            return
    r.say(f'match viewer published to match {r.a.match}')


def final_score(text: str) -> tuple[int, int]:
    m = re.fullmatch(r'\s*(\d+)\s*[-:]\s*(\d+)\s*', text)
    if not m:
        raise argparse.ArgumentTypeError(f'{text!r} is not a score like 2-3 (ours-theirs)')
    return int(m.group(1)), int(m.group(2))


def score_of(r: Run) -> tuple[tuple[int, int] | None, str]:
    """The final score for the goals check and where it came from: `--score`, else the goals
    in the coach's log (the --tag-log file, else the match's log on the site)."""
    from pitchiq import run_checks
    from pitchiq.cli.event_report import load_tag_log

    if r.a.score:
        return r.a.score, 'the final score given'
    if r.a.tag_log:
        return run_checks.logged_score(load_tag_log(r.a.tag_log)), 'the coach’s log'
    if r.db is None:
        return None, ''
    try:
        match = r.db.collection('teams').document(r.a.team).collection('matches')
        entries = [d.to_dict() for d in match.document(r.a.match).collection('log').stream()]
    except Exception as e:  # a check is never worth a finished run
        r.say(f'self-check: the match log could not be read ({e})')
        return None, ''
    return run_checks.logged_score(entries), 'the coach’s log'


def self_check(r: Run, full: Path) -> None:
    """The finished report checked against itself (run_checks); each flag goes to run.log,
    notify.log and the top of the report's warnings, and each stat's state on this match
    (stat_bar) goes into the report. Nothing stops."""
    import numpy as np

    from pitchiq import run_checks, stat_bar
    from pitchiq.balltrack import ball17

    report = json.loads(full.read_text(encoding='utf-8'))
    halves = [json.loads((r.out / f'pipe_{t}.json').read_text(encoding='utf-8')) for t in r.tags]
    air = {}
    for t in r.tags:
        path = TRACK / f'h3d_{ball17.version(t)}' / f'{t}_ball3d2.npz'
        air[t] = run_checks.air_share(np.load(path)['state']) if path.exists() else None
    score, source = score_of(r)
    checks = run_checks.self_checks(
        report, halves, score, air, source, venue_docs(r), paint_errors(r.tags)
    )
    flags = run_checks.flags(checks)
    report['self_checks'] = run_checks.as_json(checks)
    report['warnings'] = flags + [w for w in report.get('warnings') or [] if w not in flags]
    report['trustworthy'] = bool(report.get('trustworthy')) and not flags
    # What each stat may show on this match (session step 4.6, docs/stat-bar.md).
    report['stat_bar'] = stat_bar.stat_bar(report, report['self_checks'])
    full.write_text(json.dumps(report, indent=1), encoding='utf-8')
    for c in checks:
        verdict = {True: 'ok', False: 'FLAG', None: 'not checked'}[c.ok]
        r.say(f'self-check {c.key}: {verdict}: {c.text}')
    shown = stat_bar.shown(report['stat_bar'])
    each = [k for k in shown if k in stat_bar.PER_PLAYER]
    r.say(
        f'stat bar: {len(shown)} of {len(stat_bar.PICKED)} picked stats shown ({", ".join(shown)})'
        + (f'; {", ".join(each)} only for players tracked 70% of their minutes' if each else '')
    )
    if flags:
        r.tell('self-checks', '\n'.join(flags))


def footage_note(r: Run) -> None:
    """What the coach page's footage form wants, for tagging this video later."""
    if r.g not in load_halves():
        return
    (l1, _), (l2, _) = half_frames(r.g)
    print(
        f'For tagging this video on the live tagger: the halves in halves.json start at '
        f'{mmss(l1 / FPS)} and {mmss(l2 / FPS)}. The footage form wants the kick-offs, which '
        'can be a few seconds later (a guessed half starts on the minute).'
    )


# ---------------------------------------------------------------- command line


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog='python -m pitchiq process_match', description=__doc__.split('\n')[0]
    )
    p.add_argument(
        'video', type=Path, nargs='?', help='the match video (Veo Tactical, 1920x1080, 30 fps)'
    )
    p.add_argument(
        '--game',
        type=game_code,
        help='short code for this game, e.g. ma; its halves are ma1 and ma2',
    )
    p.add_argument(
        '--ours', choices=('lighter', 'darker'), help="which shirts are the coach's side"
    )
    p.add_argument('--team', help='team document id (see --list-matches)')
    p.add_argument('--match', help='match document id (see --list-matches)')
    p.add_argument(
        '--h1', type=span, help='first half on the video clock, e.g. 12:58-55:15 (default: guessed)'
    )
    p.add_argument('--h2', type=span, help='second half on the video clock, e.g. 66:05-111:00')
    p.add_argument(
        '--lines',
        choices=('gold', 'white'),
        default='gold',
        help='paint colour of the pitch lines (default gold, the home field)',
    )
    p.add_argument(
        '--attacks-first',
        choices=('left', 'right'),
        help='the end ours attack in the first half (default: from the map)',
    )
    p.add_argument(
        '--tag-log',
        help="the coach page's log download for this match: reruns stats and publish with it",
    )
    p.add_argument(
        '--score',
        type=final_score,
        help="the final score, ours-theirs (e.g. 2-3), for the goals check when the coach's "
        'log has none',
    )
    p.add_argument(
        '--stop-crossed-teams',
        action='store_true',
        help='stop at the merge when the halves clearly disagree about which team is ours '
        '(--ours picked the other team in one half). Off by default: it only warns, so a run '
        'finishes by itself. Same as PIQ_STOP_CROSSED_TEAMS=1',
    )
    p.add_argument(
        '--no-publish',
        action='store_true',
        help='write the report file but not to the site. With --team and --match it still reads '
        "the match and the coach's request, sends the pitch panorama (cvPano) and reads the "
        "coach's pins (cvPins) unless the pins are already saved on this PC",
    )
    p.add_argument(
        '--plan', action='store_true', help='say what is done and what would run; run nothing'
    )
    p.add_argument(
        '--trust-cal',
        action='store_true',
        help='carry on when the calibration or flight check fails',
    )
    p.add_argument(
        '--trust-halves',
        action='store_true',
        help="carry on when the halves' lengths or the break look wrong",
    )
    p.add_argument(
        '--no-wait', action='store_true', help='stop, rather than wait, while pins are missing'
    )
    p.add_argument(
        '--no-early',
        action='store_true',
        help='pass each half only after the calibration, not while the coach pins',
    )
    p.add_argument(
        '--no-pins',
        action='store_true',
        help='calibrate without pins (autocal: only for a field it can read alone)',
    )
    p.add_argument(
        '--pins-from',
        type=game_code,
        metavar='GAME',
        help="carry an earlier game's pins instead of asking the coach (the same field, the "
        'camera in the same place: checked, and the run stops if not)',
    )
    p.add_argument(
        '--final', action='store_true', help='allow the map of a held out half (scored once)'
    )
    p.add_argument(
        '--list-matches',
        action='store_true',
        help='print team and match ids from the site, and stop',
    )
    p.add_argument(
        '--requests',
        action='store_true',
        help='print the matches coaches have asked to have processed, and stop',
    )
    return p  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    p = build_parser()
    a = p.parse_args(argv)
    if a.list_matches:
        return list_matches()
    if a.requests:
        return list_requests()
    if not (a.video and a.game):
        p.error('a video and --game are needed')
    if not a.ours and not (a.team and a.match and not a.plan):
        p.error("--ours is needed (it comes from the coach's request with --team and --match)")
    if bool(a.h1) != bool(a.h2):
        p.error('give both --h1 and --h2, or neither')
    if a.pins_from and (a.no_pins or a.pins_from == a.game):
        p.error('--pins-from takes an earlier game, and not with --no-pins')
    a.video = a.video.resolve()
    if os.environ.get('PIQ_RESUMED') and SWITCH not in os.environ:
        # marked by a run that began while the joiner was off by default: finish it that way
        os.environ[SWITCH] = '0'
    if os.environ.get('PIQ_RESUMED') and REL_SWITCH not in os.environ:
        # likewise the night team-name rule: its maps were made without it
        os.environ[REL_SWITCH] = '0'
    if os.environ.get('PIQ_RESUMED') and ball_fast.ENV not in os.environ:
        # likewise the ball shortcuts
        os.environ[ball_fast.ENV] = '0'
    for name in (camera.LINK_ENV, RUN_RATE_ENV):
        # likewise the linked camera and the seen pair: both halves the way the run began
        if os.environ.get('PIQ_RESUMED') and name not in os.environ:
            os.environ[name] = '0'
    r = Run(a)
    if a.plan:
        return run_steps(r)
    from pitchiq.cli import resume

    # a reboot kills the run but leaves this mark, and the logon task (resume.py) starts it again
    argv = sys.argv[1:] if argv is None else argv
    settings = {SWITCH: r.env[SWITCH], REL_SWITCH: os.environ.get(REL_SWITCH, 'auto')}
    for name in (ball_fast.ENV, camera.LINK_ENV, RUN_RATE_ENV):
        settings[name] = r.env[name]
    resume.mark(r.out, argv, settings=settings)
    resume.keep_awake()
    if os.environ.get('PIQ_RESUMED'):
        r.say(
            f'resumed after a restart (time {os.environ["PIQ_RESUMED"]}): finished steps are skipped'
        )
    try:
        return run_steps(r)
    finally:
        resume.clear(r.out)


ANOTHER_RUN = 'another pipeline process is running'  # preflight's words for a run already going


def bind_card_for_early_stop(r: Run, stop: Stop) -> None:
    """Point the coach's progress card at the match when a check stopped the run before
    `check_site` did (the video, the inputs, the disk and memory, the look model): without it
    `r.progress.stopped` writes nowhere and the coach's card keeps its old state, even "done".

    Nothing is read or written with --no-publish (that flag means no site is touched). The card is
    only written when it is certain that no other run is going: a stop before the other-run check
    (the video, the look model) says nothing about one, and its 'stopped' would replace the live
    run's card. So the other runs are looked for here, and if they cannot be, nothing is written.
    Nothing is written for a match that does not exist. Anything that goes wrong is said in the
    log and leaves the card alone."""
    a = r.a
    team, match = getattr(a, 'team', None), getattr(a, 'match', None)
    if getattr(r.progress, 'ref', 0) is not None or not (team and match) or a.plan:
        return  # already bound, or no site to tell
    if a.no_publish:
        return  # no site is read or written
    if ANOTHER_RUN in str(stop):
        return
    try:
        from pitchiq.cli import preflight

        going = preflight.other_runs()
    except Exception as e:  # cannot tell whether a run is going: write nothing
        r.say(
            f'the coach page was not told why the run stopped: other runs unknown ({type(e).__name__}: {e})'
        )
        return
    if going:
        return  # that run's card is the live one
    try:
        from pitchiq.publish_to_firestore import _client

        db = _client()
        if (
            not db.collection('teams')
            .document(team)
            .collection('matches')
            .document(match)
            .get()
            .exists
        ):
            return
        r.progress = Progress(db, team, match)
    except Exception as e:  # the stop itself is what matters; the card is a courtesy
        r.say(f'the coach page could not be told why the run stopped: {type(e).__name__}: {e}')


def run_steps(r: Run) -> int:
    """The checks, then every step; 1 when one stopped."""
    a = r.a
    try:
        r.video_s = check_video(a.video)
        check_inputs(r)
        db = r.db = check_site(a)
        if db is not None and not a.no_publish:  # --no-publish: the coach's card is not touched
            r.progress = Progress(db, a.team, a.match)
        r.say(
            f'{"plan for" if a.plan else "processing"} {a.video.name} as {r.g} (ours: {a.ours}, lines: {a.lines})'
        )
        state = f'on ({SWITCH}=0 switches it off)' if look_join_on() else f'off ({SWITCH}=0)'
        r.say(f'player joiner: {state}')
        check_names(r)  # joiner only: before any long work
        check_names_early(r)  # the other runs that publish: the same question, asked now
        for step in step_functions():
            step(r)
    except Stop as e:
        r.say(f'STOPPED: {e}')
        bind_card_for_early_stop(r, e)
        r.progress.stopped(e.coach)
        r.tell('stopped', f'{e}\n\nRun the same command again once it is fixed.', 'high')
        print('Run the same command again once that is fixed: finished steps are skipped.')
        return 1
    except KeyboardInterrupt:  # someone pressed Ctrl+C: they know
        r.say('STOPPED: interrupted')
        r.progress.stopped('')
        return 1
    except Exception as e:  # a bug, not a check: say so, then show the traceback
        r.say(f'STOPPED: process_match itself failed: {type(e).__name__}: {e}')
        r.progress.stopped('')
        r.tell('crashed', f'process_match failed: {type(e).__name__}: {e}. See run.log.', 'high')
        raise
    finally:
        stop_early(r)
    footage_note(r)
    if not a.plan:
        r.progress.finished()
        where = 'kept here (--no-publish)' if a.no_publish else 'on the site'
        r.tell('done', f'{a.video.name}: every step finished; the stats are {where}.', 'low')
    r.say('plan only: nothing was run' if a.plan else 'ALL DONE')
    return 0


if __name__ == '__main__':
    sys.exit(main())
