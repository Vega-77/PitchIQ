"""What `process_match` checks in its first seconds, before anything long starts.

A missing model, a full disk or a second run beside this one used to show up hours
in: the ball step reads its fit data about 6 hours into a new game. Each check here
returns the problems it finds as sentences that say what to fix. `process_match`
stops on any of them; with `--plan` it only lists them.

    from pitchiq.cli import preflight
    preflight.problems(video, halves, need)   # [] when the run can start
"""

from __future__ import annotations

import argparse
import math
import os
import shutil
import subprocess
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DATA = REPO.parent / 'PitchIQ-data'
TRACK = REPO / 'pitchiq' / 'balltrack'
FIT = DATA / 'pipeline' / 'ballfit'

# A game keeps about 16 GB (14 GB of it player features, stored uncompressed), the map step unpacks one half's
# features (about 5 GB, removed after), and Windows wants about 10 GB of room for the
# pagefile: the silent crashes of October were a full disk. The features step also holds one half's
# raw features (7-9 GB, a file-backed copy it zips and then deletes) beside its pieces (the same size
# again, stored too) and the file being written.
DISK_GB = 45
DISK_GB_LATE = 5  # once both passes are done: maps, stats and the report
RAM_GB = 12  # free at the start (this 32 GB PC shows about 19 with the desktop open)
GPU_MB = 3000  # in use already (the desktop alone uses about 1.2 GB of the 8 GB card)

# Minutes. High-school halves are 40 minutes plus stoppage: the games here ran
# 41.7-49.8, with breaks of 7.8-11.2. A finder guess outside these is wrong.
HALF_MIN = (35.0, 55.0)
BREAK_MIN = (4.0, 25.0)

# (file, what it is, the step that reads it)
INPUTS = [
    (REPO / 'pitchiq' / 'weights' / 'yolov8n.pt', 'the person detector', 'halves, pass'),
    (TRACK / 'rank7.model.json', 'the ball candidate ranker', 'pass'),
    (TRACK / 'rank7.model.json.affine.json', "the ranker's score scale", 'pass'),
    (TRACK / 'still4.npz', "the ranker's ball-size table", 'pass'),
    (TRACK / 'cls_C.pt', 'the ball crop classifier', 'pass'),
    (
        TRACK / 'tapnext_bridge' / 'tapnextpp_512.ckpt',
        'TAPNext++, the ball gap filler',
        'pass, ball',
    ),
    (TRACK / 'pitch_registration' / 'vpitch.npz', 'the default pitch template', 'pass'),
    (TRACK / 'pitch_registration' / 'vtop.npz', 'the default pitch template', 'pass'),
    (TRACK / 'crop_labels' / 'crops.jsonl', 'the hand ball labels', 'ball'),
    (FIT / 'devpass' / 'MANIFEST.json', "the ball fit's frozen dev pieces", 'ball'),
    (FIT / 'labels' / 'oof_k3.npz', "the ball fit's dev labels", 'ball'),
    (FIT / 'models' / 'resnet18-f37072fd.pth', "the ball fit's starting weights", 'ball'),
    (FIT / 'halfvideo.json', "the ball fit's video list", 'ball'),
    (FIT / 'ckLlabels.json', "the ball fit's click labels", 'ball'),
    (FIT / 'clicks' / 'items_all.json', "the ball fit's click answers", 'ball'),
    (REPO / 'pitchiq' / 'xg_model8.onnx', 'the xG model', 'stats'),
    (REPO / 'shared' / 'run-steps.json', "the steps' expected minutes", 'progress'),
]
FOLDERS = [  # each must hold files
    (FIT / 'cache', "the ball fit's crop cache", 'ball'),
    (FIT / 'tcache', "the ball fit's neighbour-frame cache", 'ball'),
    (FIT / 'crops', "the ball fit's labelled crops", 'ball'),
    (FIT / 'oof_cls', "the ball fit's dev scores", 'ball'),
    (FIT / 'devpass', "the ball fit's frozen dev pieces", 'ball'),
]
# a process whose command line holds one of these is a pipeline run
RUN_MODULES = (
    'process_match',
    'balltrack.half',
    'ball17',
    'detect_candidates',
    'tn_engine',
    'wholemap',
    'cached_report',
    'player_lab',
    'evaluation.mk3d',
)


def missing_inputs() -> list[str]:
    """The fixed inputs that are not on disk."""
    out = [
        f'{what} ({step}) is missing: {path}'
        for path, what, step in INPUTS
        if not path.is_file() or path.stat().st_size == 0
    ]
    out += [
        f'{what} ({step}) is missing or empty: {path}'
        for path, what, step in FOLDERS
        if not path.is_dir() or not any(path.iterdir())
    ]
    from pitchiq.extras import MissingExtra, check

    try:
        check('balltrack')
    except MissingExtra as e:
        out.append(str(e).replace('\n', ' '))
    return out


def disk_problems(need_gb: float, where: Path = REPO) -> list[str]:
    free = shutil.disk_usage(where).free / 2**30
    if free >= need_gb:
        return []
    return [
        f'{where.anchor or where} has {free:.0f} GB free and this run needs about {need_gb:.0f} GB '
        '(its files plus room for the pagefile). Free some space, then run again.'
    ]


def _top_memory(n: int = 4, held: str = 'rss') -> str:
    """The programs holding the most memory: in use (`held` 'rss') or committed ('private')."""
    import psutil

    use: dict[str, float] = {}
    for p in psutil.process_iter(['name', 'memory_info']):
        mi = p.info.get('memory_info')
        if mi:
            gb = getattr(mi, held, mi.rss) / 2**30
            use[p.info['name']] = use.get(p.info['name'], 0.0) + gb
    top = sorted(use.items(), key=lambda kv: -kv[1])[:n]
    return ', '.join(f'{name} {gb:.1f} GB' for name, gb in top)


def memory_problems(need_gb: float = RAM_GB) -> list[str]:
    import psutil

    free = psutil.virtual_memory().available / 2**30
    if free >= need_gb:
        return []
    return [
        f'only {free:.0f} GB of memory is free and the run needs about {need_gb:.0f} GB to start. '
        f'Close what is using it (the most now: {_top_memory()}), then run again.'
    ]


def free_gb() -> float:
    import psutil

    return psutil.virtual_memory().available / 2**30


def free_commit_gb() -> float | None:
    """GB of commit (RAM + page file) still free, on Windows; None elsewhere or when it cannot
    be read, which callers treat as 'no commit rule' (what they did before)."""
    import sys

    if sys.platform != 'win32':
        return None
    try:
        from pitchiq import mapsched

        return float(mapsched.free_commit_gb())
    except Exception:
        return None


# Every size the start of a run asks free commit for, one constant each (GB). Measured 2026-12-24
# on a whole match (eb, PitchIQ-data/s4-3/timing24/r2, run from 05:10 with --no-early): the
# "sampled peak of the whole tree" lines of stats/eb/run/run.log, and the private bytes of each
# process every 10 s in logs/procs.csv.
# A whole pass: run.log 19.8 (pass_eb1) and 19.9 GB (pass_eb2); procs.csv 19.7 and 20.0. It is
# also what an early pass holds beside a panorama: without its shipped chain it peaked at the
# same 19.7 and 20.0 (near minutes 30 and 34), held 16.8 from its first minute, and from about
# minute 6 to the early 30s went up to about 19 off and on (19 itself first at about minute 9;
# 12 detector workers are 13 GB of it). The two panoramas take 18 and 17 min. So the two peaks
# can meet, and one figure serves the warning before the start and the early start.
PASS_COMMIT_GB = 20.0
# A panorama: run.log 6.6 (pano_eb1) and 6.8 GB (pano_eb2), 6.8 on wbt (stats/wbt/run/run.log).
PANO_COMMIT_GB = 7.0
# A pass's shipped chain, its two lanes (half.LANES) each in a flight search: procs.csv 4.1
# (eb1) and 4.25 GB (eb2, 07:18).
CHAIN_COMMIT_GB = 4.5
# The same chain when it is all a resumed pass has left (early.done), so its pass process is not
# yet there: the whole tree once the detectors were done, procs.csv 8.7 (eb1, 06:29:58: the main
# process 4.6 + the pools 4.1) and 8.85 GB (eb2, 07:18:22). Not measured on a resumed pass, which
# may hold less.
CHAIN_LEFT_COMMIT_GB = 9.0
# The longest a pass's second try, or the first half's shipped chain, waits for that room before
# it goes on anyway (a run nobody watches must not hang): as a map's retry waits.
PASS_WAIT_S = 900.0
# Kept free for the rest of the PC. In that run, with nobody at the PC, free commit plus what the
# run's processes held fell by up to 1.8 GB within a minute and 2.5 GB within an hour
# (logs/samples.csv, the whole run, 05:10 to 09:44), more than the 1.5 GB the ball step's pools
# keep (POOL_KEEP_GB, unchanged); OneDrive has also grown by several GB within an hour. Too little
# costs a crash, too much only time. (The two stopped attempts that morning, timing24/logs, went
# down to 0.8 GB free.)
START_KEEP_GB = 2.5
# The lean early pass (on unless PIQ_EARLY_LEAN=0): while the panoramas are made it runs
# fewer detector processes and holds its classifier back; it goes up when they are done. From the
# same run's procs.csv: PASS_COMMIT_GB was measured with PASS_WORKERS detector processes, each
# held a median of 0.91 GB, and the classifier (score_candidates) 2.1 GB.
PASS_WORKERS = 12
WORKER_COMMIT_GB = 0.9
CLASSIFY_COMMIT_GB = 2.0
PINCAL_COMMIT_GB = 2.2  # the pin calibration, which starts as the pass goes up (procs.csv)
# Under this many the pass waits as it would without the switch: beside the panoramas fewer
# save less than the 15 min that make it worth having (a model from the eb1 rates, not measured).
LEAN_MIN_WORKERS = 5


# A pass run in its usual place (not early) takes its PASS_WORKERS detector processes at once,
# and the classifier and the shipped chain join them later. From the free commit as it was
# launched to the lowest during it (logs/samples.csv, only the run itself up at the launch):
# 19.2 and 19.9 GB (eb, timing24/r2), 20.0 (ww2, timing24/ww), 21.26 (ww2, timing25: 21.77 free
# at the launch, 0.51 at the lowest; 1.5 GB of it was other programs growing). The worst of
# these plus PASS_KEEP_GB is 22.6: under PASS_ROOM_GB the pass starts with fewer detector
# processes, WORKER_COMMIT_GB less for each. On a repeat of 25 Dec that is 11 processes, about
# 1.4 GB left at the lowest and at most about 4 min more for that pass (an estimate, not
# measured). The 24 Dec run launched its ww2 pass with 23.6.
PASS_KEEP_GB = 1.3
PASS_ROOM_GB = 22.6


def pass_workers(full: int, free_commit=None) -> tuple[int, str | None]:
    """(detector processes, why) for a pass in its usual place on the commit free now: `full`
    and no line when there is room or no reading; else fewer, never under LEAN_MIN_WORKERS
    (or `full`, if that is fewer). The output does not depend on the number: the detector's
    anchors are worked out one by one, wherever its processes' stretches are cut."""
    commit = free_commit() if free_commit else free_commit_gb()
    if commit is None:
        return full, None
    room = PASS_ROOM_GB - max(0, PASS_WORKERS - full) * WORKER_COMMIT_GB
    fewer = math.ceil((room - commit - 1e-6) / WORKER_COMMIT_GB)
    if fewer <= 0:
        return full, None
    n = max(min(full, LEAN_MIN_WORKERS), min(full, PASS_WORKERS) - fewer)
    if n >= full:
        return full, None
    why = (
        f'{n} detector processes, not {full}: {commit:.1f} GB of commit free, {room:.1f} GB '
        f'wanted so that about {PASS_KEEP_GB:.1f} GB stays free'
    )
    return n, why


def early_lean(full: int, free_commit=None) -> tuple[tuple[int, int] | None, str]:
    """((detector processes beside the panoramas, detector processes after them), why) for a
    lean early pass on the commit free now, at most `full` each; (None, why) when there is not
    room for LEAN_MIN_WORKERS beside a panorama, or free commit cannot be read. The first
    count leaves room for the panorama and START_KEEP_GB; the second for the whole pass, the
    pin calibration and START_KEEP_GB, since the panorama's commit is given back by then."""
    commit = free_commit() if free_commit else free_commit_gb()
    if commit is None:
        return None, 'free commit not readable'

    def most(spare: float) -> int:  # spare: commit over (or, negative, under) a full pass's
        fewer = max(0, math.ceil((-spare - 1e-6) / WORKER_COMMIT_GB))
        return min(full, PASS_WORKERS - fewer)

    whole = PASS_COMMIT_GB + START_KEEP_GB
    now = most(commit - (whole - CLASSIFY_COMMIT_GB + PANO_COMMIT_GB))
    least = min(full, LEAN_MIN_WORKERS)
    need = whole - CLASSIFY_COMMIT_GB + PANO_COMMIT_GB - (PASS_WORKERS - least) * WORKER_COMMIT_GB
    if now < least:
        return None, (
            f'{commit:.1f} GB of commit free, {need:.1f} GB needed even with {least} detector '
            'processes beside a panorama'
        )
    after = max(now, most(commit - whole - PINCAL_COMMIT_GB))
    return (now, after), f'{commit:.1f} GB of commit free'


def early_pass_room(pano: bool, free_commit=None, chain: bool = False) -> tuple[bool, str]:
    """(whether a pass may start early, the figures) for the commit free now: room for the pass,
    for a panorama beside it (`pano`: one is still to be made), for the other half's shipped
    chain beside it (`chain`: it has started) and START_KEEP_GB for the rest of
    the PC. With no reading of free commit it may, as before."""
    commit = free_commit() if free_commit else free_commit_gb()
    if commit is None:
        return True, 'free commit not readable'
    need = PASS_COMMIT_GB + (PANO_COMMIT_GB if pano else 0.0) + START_KEEP_GB
    need += CHAIN_COMMIT_GB if chain else 0.0
    parts = f'{PASS_COMMIT_GB:.1f} pass'
    if pano:
        parts += f' + {PANO_COMMIT_GB:.1f} panorama'
    if chain:
        parts += f' + {CHAIN_COMMIT_GB:.1f} shipped chain'
    why = f'{commit:.1f} GB of commit free, {need:.1f} GB needed ({parts} + {START_KEEP_GB:.1f} kept free)'
    return commit >= need, why


def _paging_files() -> list[str]:
    import winreg

    where = r'SYSTEM\CurrentControlSet\Control\Session Manager\Memory Management'
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, where) as key:  # read only
        return list(winreg.QueryValueEx(key, 'PagingFiles')[0])


def page_file(read=None) -> str | None:
    r"""Whether the commit limit can grow, from the page file setting (read, never changed):
    'grows' (Windows manages it, '?:\pagefile.sys' or sizes 0 0, or it is given a range),
    'fixed' (every page file has one size), 'none' (there is none), None if it cannot be read."""
    try:
        entries = [e.split() for e in (read or _paging_files)() if e.strip()]
        sizes = [(int(e[-2]), int(e[-1])) if len(e) > 2 else (0, 0) for e in entries]
    except Exception:
        return None
    if not sizes:
        return 'none'
    return 'grows' if any(hi > lo or hi == 0 for lo, hi in sizes) else 'fixed'


def pass_need_gb(half_dir: Path) -> float | None:
    """The commit an unfinished pass still needs, from what it left in half/<tag>/: the whole
    pass if it never began (no log.txt), the shipped chain if everything else is done
    (early.done), None if it was cut off somewhere in between and it cannot be told."""
    if not (half_dir / 'log.txt').exists():
        return PASS_COMMIT_GB
    return CHAIN_LEFT_COMMIT_GB if (half_dir / 'early.done').exists() else None


def _commit_short(left, free_commit) -> tuple[float, float, str] | None:
    """(commit free, commit needed, what needs it) when too little is free for a pass still to
    run; `left` is pass_need_gb of each (None: a whole pass, by default). The need is the
    largest that is known; the whole pass's where none is."""
    commit = free_commit() if free_commit else free_commit_gb()
    left = [PASS_COMMIT_GB] if left is None else left
    known = [gb for gb in left if gb is not None]
    most = max(known + ([PASS_COMMIT_GB] if None in left else []), default=0.0)
    if commit is None or not left or commit >= most + START_KEEP_GB:
        return None
    what = 'a pass needs' if most == PASS_COMMIT_GB else 'what is left of the pass needs'
    return commit, most + START_KEEP_GB, what


def commit_problems(free_commit=None, left=None) -> list[str]:
    """Too little free commit for a pass still to run, with a page file that cannot grow (fixed
    or none): the only case that refuses a run. Asked only while a pass is still to run; the
    later steps size their own processes to the commit free, and a run has gone through them
    from 4.4 GB (2026-12-23). `left`: see _commit_short."""
    known = None if left is None else [gb for gb in left if gb is not None]
    short = _commit_short(known, free_commit)
    if short is None:
        return []
    page = page_file()
    if page not in ('fixed', 'none'):
        return []
    commit, need, what = short
    why = 'there is no page file' if page == 'none' else 'the page file has a fixed size'
    return [
        f'only {commit:.1f} GB of commit (memory plus page file) is free and {what} about '
        f'{need:.1f} GB; {why}, so the limit cannot grow. Close programs or restart the PC, '
        f'then run again (the most now: {_top_memory(held="private")}).'
    ]


def commit_warnings(free_commit=None, left=None) -> list[str]:
    """The line a run says, and goes on, when commit is short for a pass still to run and
    commit_problems does not refuse it: Windows can grow the page file, its setting cannot be
    read, or what is left of an unfinished pass cannot be told."""
    short = _commit_short(left, free_commit)
    if short is None or commit_problems(free_commit, left):
        return []
    commit, need, what = short
    page = page_file()
    if left and None in left and PASS_COMMIT_GB not in left:
        why, what = 'how much the unfinished pass still needs cannot be told', 'at most it needs'
    elif page == 'grows':
        why = 'Windows manages the page file and can grow it'
    else:
        why = 'the page file setting could not be read'
    return [  # plain words for whoever reads the log first, the figures after them
        'This PC is short of memory for the run. The run goes on; closing other programs or '
        f'restarting the PC would help. (Only {commit:.1f} GB of commit, memory plus page file, '
        f'is free and {what} about {need:.1f} GB; {why}.)'
    ]


# Commit of a map step's whole process tree = the parent + one share per worker. Measured private
# bytes of the tree (run.log, PitchIQ-data/s4-3/fullmatch/RESULT.md): wbr 3 workers 8.8 GB, 2 workers
# 6.5; wbt 2 workers 6.1, 1 worker 4.3; ww1/ww2 2 workers 3.9/4.3; ww 3 workers 6.88. That is
# 1.8-2.3 GB a worker and a parent of 0.3 GB (ww) to 2.5 (wb). The parent holds every window's
# result and the imports, so it grows with the half, and nothing cheap read before the start
# (file sizes, row counts) was found to predict it: 2 GB is used.
MAP_WORKER_GB = 2.3
MAP_PARENT_GB = 2.0
MAP_KEEP_GB = 1.0  # commit left free for the rest of the PC
# A map waits only when free commit is under MAP_WAIT_FREE_GB: the measured peaks of 1-worker maps were
# 2.2 and 2.8 GB committed (eb1, eb2: PitchIQ-data/s4-3/fullmatch2 run.log) and 4.3 GB (wbt), so 4.5 GB
# covers the largest. Before the first start it waits at most 5 min (a ball step of hours gives no
# commit back); before a retry after the map died, at most 15 min. The ball's reserve does not count.
MAP_WAIT_FREE_GB = 4.5
MAP_FIRST_WAIT_S = 300.0
MAP_RETRY_WAIT_S = 900.0
# What the ball step (pitchiq.balltrack.ball17, both halves at once) peaked at, sampled over its
# whole process tree: RAM in use 6.3 (wbr), 6.6 (wbt), 6.5 GB (eb); commit 11.8, 12.5, 10.6 GB (the
# "end ball17" lines of run.log). The largest of each is used. The maps leave free only what it may
# still ask for: this peak less what its tree holds now (`ball_left`).
BALL_RAM_PEAK_GB = 6.6
BALL_COMMIT_PEAK_GB = 12.5
MAP_POLL_S = 30.0


def map_need_gb(n: int, extra_gb: float = 0.0, parent_gb: float = MAP_PARENT_GB) -> float:
    """Free commit `n` map workers need: the parent, n shares, the kept GB, `extra_gb` beside."""
    return parent_gb + MAP_WORKER_GB * n + MAP_KEEP_GB + extra_gb


def map_procs(
    want: int,
    each_ram_gb: float,
    ram_reserve_gb: float,
    extra_commit_reserve_gb: float = 0.0,
    free_ram=None,
    free_commit=None,
    parent_gb: float = MAP_PARENT_GB,
) -> tuple[int, str]:
    """(how many map processes, why) for the memory free now: the fewer of what free RAM allows
    (free RAM less `ram_reserve_gb`, `each_ram_gb` a process) and the most workers n with map_need_gb(n) <= free commit; at most
    `want` (PIQ_MAP_PROCS), never under 1. With no reading of free commit only RAM counts."""
    ram = free_ram() if free_ram else free_gb()
    by_ram = max(1, min(want, int((ram - ram_reserve_gb) // each_ram_gb)))
    commit = free_commit() if free_commit else free_commit_gb()
    if commit is None:
        return by_ram, f'{ram:.0f} GB RAM free (free commit not readable)'
    spare = commit - map_need_gb(0, extra_commit_reserve_gb, parent_gb)
    by_commit = max(1, min(want, int((spare + 1e-6) // MAP_WORKER_GB)))
    n = min(by_ram, by_commit)
    limit = 'commit' if by_commit < by_ram else 'RAM'
    why = f'{ram:.0f} GB RAM and {commit:.0f} GB commit free'
    if n < want:
        why += f', limited by {limit}'
    return n, why


# The ball step's own pools (the crop caches, the replays, the flight search of the 3D chain) take the
# number of processes the commit free when they start allows. A pool process holds its own
# interpreter, numpy, scipy and cv2: measured 2026-12-23 on eb (PitchIQ-data/s4-3/balltest, private
# bytes of the process tree, BLAS on one thread), see POOL_EACH_GB. The most that may be left over is
# never under POOL_KEEP_GB, and a pool never has fewer than one process.
POOL_KEEP_GB = 1.5
# Private bytes a process of each pool holds (BLAS on one thread, the ball step's setting).
POOL_EACH_GB = {'cache': 1.0, 'tcache': 1.0, 'mine': 0.8, 'replay': 0.8}


def pool_procs(
    want: int,
    each_gb: float,
    base_gb: float = 0.0,
    beside_gb: float = 0.0,
    keep_gb: float = POOL_KEEP_GB,
    free_commit=None,
) -> tuple[int, str]:
    """(how many pool processes, why) for the commit free now: the most n, at most `want` and at
    least 1, with base_gb + n * each_gb + beside_gb + keep_gb <= free commit. `base_gb` is what the
    pool's own parent adds, `beside_gb` what a step running beside it may still ask for, `keep_gb`
    (never under POOL_KEEP_GB) what stays free for the rest of the PC. With room for `want` it is
    `want`, as it always was; with no reading of free commit too. The work is cut into the same
    pieces whatever n is, so the output does not depend on it."""
    keep_gb = max(keep_gb, POOL_KEEP_GB)
    commit = free_commit() if free_commit else free_commit_gb()
    if commit is None:
        return want, 'free commit not readable'
    spare = commit - base_gb - beside_gb - keep_gb
    room = max(1, int((spare + 1e-6) // each_gb))
    n = max(1, min(want, room))
    why = f'{commit:.1f} GB commit free'
    if n < want:
        why += f', {keep_gb:.1f} GB kept free'
        if beside_gb:
            why += f' and {beside_gb:.1f} GB for the step beside it'
        why += f', {each_gb:.2f} GB each'
    return n, why


def pool_for(label: str, env_name: str, default: int, each_gb: float, **kw) -> int:
    """The process count of one of the ball step's pools: `env_name` (default `default`) is the most,
    pool_procs the rest. Says how many and why on the step's own log, in one line."""
    want = int(os.environ.get(env_name, default))
    n, why = pool_procs(want, each_gb, **kw)
    print(f'{label}: {n} processes (at most {want}): {why}', flush=True)
    return n


def ball_left(fallback_gb: float, read=None) -> tuple[float, float]:
    """(RAM GB, commit GB) the ball step may still ask for: its measured peak (BALL_RAM_PEAK_GB,
    BALL_COMMIT_PEAK_GB) less what its process tree holds now, never under 0. Its whole peak while
    its process is not (yet) there. When its use cannot be read, `fallback_gb` for both (the old
    fixed reserve). `read(ram)` gives (found, GB held), for tests."""
    from pitchiq import mapsched

    try:
        if read is None:

            def read(ram):
                found, gb, _ = mapsched.ball_state(ram=ram)
                return found, gb

        _, ram_held = read(True)
        _, commit_held = read(False)
    except Exception:
        return fallback_gb, fallback_gb
    return max(0.0, BALL_RAM_PEAK_GB - ram_held), max(0.0, BALL_COMMIT_PEAK_GB - commit_held)


def wait_for_room(
    say,
    wait_s: float,
    need_gb: float,
    label: str,
    what: str,
    free_commit=None,
    sleep=None,
    clock=None,
    poll_s: float = MAP_POLL_S,
) -> bool:
    """Before `what` starts: wait, checking every `poll_s`, until free commit is at least
    `need_gb`, at most `wait_s`, then say so and go on. True if the room came. An unreadable free
    commit means no wait. `label` heads each line it says."""
    import time

    sleep, clock = sleep or time.sleep, clock or time.monotonic
    read = free_commit or free_commit_gb
    free = read()
    if free is None or free >= need_gb:
        return True
    say(
        f'{label}: waiting for {need_gb:.1f} GB of free commit to start {what}, {free:.1f} GB now '
        f'(checking every {poll_s:.0f} s, up to {wait_s / 60:.0f} min)'
    )
    t0 = clock()
    while clock() - t0 < wait_s:
        sleep(poll_s)
        free = read()
        if free is None or free >= need_gb:
            say(f'{label}: room came after {(clock() - t0) / 60:.1f} min ({free:.1f} GB free)')
            return True
    say(
        f'WARNING {label}: starting {what} after {wait_s / 60:.0f} min with {free:.1f} GB of free '
        f'commit, {need_gb:.1f} GB wanted: it may run out of memory'
    )
    return False


def wait_for_map_room(
    say, wait_s: float, n: int = 1, need_gb: float = MAP_WAIT_FREE_GB, **kw
) -> bool:
    """wait_for_room before `n` map workers start. The ball's reserve is not part of it (see
    MAP_WAIT_FREE_GB)."""
    what = f'{n} process{"" if n == 1 else "es"}'
    return wait_for_room(say, wait_s, need_gb, 'map', what, **kw)


# The ends of a log that mean a step ran out of memory, not that it is wrong.
OUT_OF_MEMORY = (
    'MemoryError',
    'Unable to allocate',
    'paging file is too small',  # Windows' commit limit (error 1455)
    'CUDA out of memory',
    'OutOfMemoryError',
    'DefaultCPUAllocator: not enough memory',
)


def out_of_memory(log_tail: str) -> bool:
    return any(s in log_tail for s in OUT_OF_MEMORY)


def gpu_problems(max_used_mb: float = GPU_MB) -> list[str]:
    try:
        out = subprocess.run(
            ['nvidia-smi', '--query-gpu=memory.used,memory.total', '--format=csv,noheader,nounits'],
            capture_output=True,
            text=True,
            timeout=20,
        ).stdout
        used, total = (float(x) for x in out.strip().splitlines()[0].split(','))
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return ['no NVIDIA GPU answered (nvidia-smi): the pass and the ball step need it']
    if used > max_used_mb:
        return [
            f'the GPU already has {used:.0f} of {total:.0f} MB in use. Close what is using it '
            '(a game, a video, another run), then run again.'
        ]
    import torch

    if not torch.cuda.is_available():
        return ['torch sees no CUDA GPU: the pass and the ball step need it']
    return []


def _is_run(cmdline: list[str]) -> bool:
    return any(m in arg for arg in cmdline for m in RUN_MODULES) and any(
        'python' in arg.lower() for arg in cmdline[:1]
    )


def other_runs() -> list[str]:
    """Pipeline processes other than this one and its parents: two runs at once page the
    machine to a crawl and can write the same files."""
    import psutil

    me = psutil.Process()
    mine = {me.pid} | {p.pid for p in me.parents()} | {p.pid for p in me.children(recursive=True)}
    runs = {}
    for p in psutil.process_iter(['pid', 'ppid', 'cmdline', 'create_time']):
        cmd = p.info.get('cmdline') or []
        if p.info['pid'] not in mine and _is_run(cmd):
            runs[p.info['pid']] = p.info
    out = []
    for pid, info in runs.items():
        if info['ppid'] in runs:  # the venv's python.exe is a launcher: name the run once
            continue
        cmd = info['cmdline']
        since = time.strftime('%d %b %H:%M', time.localtime(info['create_time']))
        shown = ' '.join(Path(cmd[0]).name if i == 0 else a for i, a in enumerate(cmd))[:120]
        out.append(
            f'another pipeline process is running: PID {pid}, since {since} ({shown}). '
            'Let it finish or stop it, then run again.'
        )
    return out


def halves_problems(halves: list[tuple[float, float]], video_s: float | None = None) -> list[str]:
    """What is implausible about two halves given in seconds on the video clock."""
    out = []
    if len(halves) < 2:
        return [f'{len(halves)} half found; a game has two']
    (s1, e1), (s2, e2) = halves[:2]
    for n, (s, e) in enumerate(halves[:2], 1):
        m = (e - s) / 60
        if not HALF_MIN[0] <= m <= HALF_MIN[1]:
            out.append(
                f'half {n} is {m:.0f} min long; a half runs {HALF_MIN[0]:.0f}-{HALF_MIN[1]:.0f} min'
            )
    gap = (s2 - e1) / 60
    if not BREAK_MIN[0] <= gap <= BREAK_MIN[1]:
        out.append(
            f'the break between the halves is {gap:.0f} min; '
            f'it runs {BREAK_MIN[0]:.0f}-{BREAK_MIN[1]:.0f} min'
        )
    if video_s is not None and e2 > video_s + 1:
        out.append(f'half 2 ends at {e2 / 60:.1f} min but the video is {video_s / 60:.1f} min long')
    return out


def problems(need: dict) -> list[str]:
    """Every check the run's remaining steps need. `need` says which: `disk_gb`, and
    whether `ram`, `commit` and `gpu` are needed (False once the steps using them are done);
    with `commit`, `pass_left` is pass_need_gb of each unfinished pass."""
    out = missing_inputs() + other_runs() + disk_problems(need['disk_gb'])
    if need.get('ram'):
        out += memory_problems()
    if need.get('commit'):
        out += commit_problems(left=need.get('pass_left'))
    if need.get('gpu'):
        out += gpu_problems()
    return out


def build_parser() -> argparse.ArgumentParser:
    return argparse.ArgumentParser(
        prog='python -m pitchiq preflight',
        description='Check this PC can start a pipeline run: inputs, disk, memory, GPU, '
        'and no other run going.',
    )


def main(argv: list[str] | None = None) -> int:
    build_parser().parse_args(argv)
    found = problems(dict(disk_gb=DISK_GB, ram=True, commit=True, gpu=True))
    warned = commit_warnings()
    for line in warned:
        print(f'WARNING: {line}')
    passed = 'no check stops a run (see the warning above)' if warned else 'all checks pass'
    print('\n'.join(found) or passed)
    return 1 if found else 0


if __name__ == '__main__':
    raise SystemExit(main())
