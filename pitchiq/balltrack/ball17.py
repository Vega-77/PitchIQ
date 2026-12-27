"""The look #17 ball (ball push, 2026-11-17), shipped since 2026-11-18; one game at a time.

    PIQ_VIDEO=<video> python -m pitchiq.balltrack.ball17 <game> <tag>[,<tag>...]  [--clicked-gaps] [--no-3d]

Runs after `half.py` has passed every half of the game (with PIQ_GIANT=50000, the pale-surface finder
rule, in its detection; process_match sets it).  half.py's pieces <tag>_qNNN.npz, its cls_C scores
<tag>_qNNNcls.npz (the base scores here) and its shipped 3D pitch_registration/<tag>_ball3dd.npz (the
bridges' air mask) are the inputs.  Measured on the five held-out halves: 133 right / 12 wrong / 121 missed
of the Ball Clicker answers against 62 / 10 / 192 for the ball it replaces (PitchIQ-data/HANDOFF-2026-11-16-ball.md).

  1 crop caches        the game's candidates as 40 px crops + 4 neighbour frames (selftrain cache.py, tcache.py)
  2 three rounds       each round mines the game's own confident tracks under the previous round's scores
                       (round 1: cls_C), fits a ResNet-18 crop classifier on them plus the dev rows (two seeds,
                       0 and 10; selftrain held.fit, ~5 min each), averages the two and maps the raw scores onto
                       cls_C's with the look's own label-free affine for that round (ROUND_CAL)
  3 two runs           round-1 scores (A) and round-3 scores (B), each: tracker skip:2+enter:1+kin:4, lost-ball
                       gate bar 1.0 on its own scores, TAPNext bridges over every gap up to 60 frames
                       (MAXGAP; 180 until 2026-11-23, so older games' outputs were bridged up to 180) in a
                       256 px window (TNS; 384 until 2026-11-24, tapnext_bridge/__init__.py)
  4 merge              a frame keeps a ring where either run rings; where both ring > 15 px apart, none
  5 3D                 the shipped 3D chain (evaluation.mk3d) on the merged picks, one half at a time

The shortcuts (ball_fast.py; on by default since 2026-12-27, PIQ_BALL_FAST=0 switches them off) drop round 2,
fit 8 epochs with the card settings and draw slow 1-2 frame gaps as straight lines.  A game's ball step is finished the way it was begun (mode_problem).

Outputs (version VER):
  evaluation/p2d/v17/<tag>.npz      abs, x, y, src (0 where there is no ring), ring
  h3d_v17/<tag>_ball3dd.npz, _smooth2.npz
  PitchIQ-data/ball17/<game>/       working files and log.txt; every stage is skipped when its output exists.
The fit's shared inputs (dev crop caches, pseudo-labels, click answers, crop sets, ResNet-18 weights, and a frozen
copy of the dev halves' pass pieces in devpass/) are in PitchIQ-data/pipeline/ballfit; its README says what each is
and how to rebuild the caches.  The fit never reads the live dev pieces here, which a pipeline run on a dev game
rewrites.
--clicked-gaps bridges only the gaps that hold a Ball Clicker answer (the look's own scoring shortcut, minutes
instead of hours); --no-3d stops after the merge; --work <dir> keeps everything (merged picks too) there and
--bt <dir> reads pieces from another folder.  For checking against the look only.

Readers (match_video, panning_camera, process_match) call version(tag) and lost(tag, ...): v17 where its files
exist, else Hybrid 90.  The v17 rings already hold their own lost-ball gate, so lost() is empty for them; the
old gate reads cls_C and would blank stretches the new classifier is sure of.
"""

import argparse
import contextlib
import glob
import hashlib
import json
import os
import pickle
import shutil
import subprocess
import sys
import time

import numpy as np

from pitchiq import fast_cores
from pitchiq.balltrack import ball_fast

S2 = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(S2))
DATA = os.path.join(os.path.dirname(REPO), 'PitchIQ-data')
BP = os.path.join(REPO, 'pitchiq', 'experiments', 'ballpush')
SELF = os.path.join(BP, 'selftrain')
DEVPASS = os.path.join(
    DATA, 'pipeline', 'ballfit', 'devpass'
)  # the dev halves' pieces the fit's rows were cut from
HOM = os.path.join(S2, 'pitch_registration')
PY = sys.executable

VER = 'v17'
TRACKER = 'skip:2+enter:1+kin:4'
LOST_P = 1.0  # lost-ball gate bar on the run's own scores (shipped ballgate: 1.5 on cls_C)
# TAPNext bridges, frames. 180 until 2026-11-23; session step 3.13 measured 60 against it on eight games' Ball
# Clicker answers (541 right / 13 wrong): 5 fewer right, 1 fewer wrong, wbr's events 1028 of 1040 kept, team
# stats within 1, for ~77 min less a game. The owner chose 60.
MAXGAP = 60
MERGE_TOL = 15.0  # px
SEEDS = (0, 10)
# round -> (a, b): raw ResNet score -> cls_C scale, fitted label-free in the look (frame-top quantiles, the five
# held-out halves pooled).  Fixed here: one label-free fit per half was worse on dev (idea c24).
ROUND_CAL = {
    1: (0.5030845279852327, -1.27646924842615),  # hkr3a+hkr3b (held.py finish)
    2: (0.4439377037884541, -1.691359287226853),  # hko2 (giant/hko_hko2_cal.json)
    3: (0.4473842576118006, -1.582752357765509),  # hko3 (giant/hko_hko3_cal.json)
}
# PIQ_BALL_FAST: the same affine refitted for the 8-epoch fits (PitchIQ-data/s4-3/balllabel/cal_ep8.json).
FAST_CAL = {
    1: (0.6328501124086522, -1.4319971109179557),
    3: (0.563317107894921, -1.5507052924615938),
}
FAST_EPOCHS = 8
MODE_FILE = 'ball_fast.json'  # in the work folder, only for a ball step begun with PIQ_BALL_FAST=1
FIT_ARGS = dict(
    w=0.5,
    epochs=12,
    dev_pseudo='oof_k3',
    arch='resnet18',
    conv_lr=0.3,
    wide=0,
    rank=0.0,
    kmax=24,
    gbatch=16,
)
HGAMES = [
    'nb',
    'pi',
    'wh',
    'co',
    'wb',
]  # held.HGAMES: a game's seed is its index there + the offset (else 0)
# 3D: one half at a time (commit limit). 6 scan workers, or 16 when process_match takes them out of
# efficiency mode (pitchiq.fast_cores): on the efficiency cores alone 16 were slower than 6.
FS_WANT = 16 if fast_cores.ON else 6
FS_ENV = dict(OPENBLAS_NUM_THREADS='1')
# Commit the 3D chain asks for (private bytes of its process tree, measured on eb1 2026-12-23, BLAS on one
# thread, PitchIQ-data/s4-3/balltest): 2.6 GB with 16 flight-search workers = 0.15 GB each + 0.3 GB for
# mk3d and the search's parent. The other half's TAPNext bridges run beside it (7.8-7.9 GB of private
# bytes for the whole of 15 minutes on eb2, 2026-12-24; 8.05 GB traced in a clicked-gaps eb run; the frames read ahead add 0.4 GB, 2026-12-25), so a 3D that
# starts before them keeps 8.4 GB free.
FS_WORKER_GB = 0.15
FS_BASE_GB = 0.3
BRIDGE_BESIDE_GB = 8.4
# Overlap or wait (2026-12-23). One half's 3D can run beside the next half's bridges (overlap) or after
# them (wait). The bridges take B, the 3D T(n) with n processes; overlapped the pair takes max(B, T(n)) (the
# bridges are the longer: 3D / bridges = 0.25 to 0.9 in the logs of 8 real halves), waiting B + T(want).
# So overlap wins whenever T(n) < B + T(want), not by a little: the 3D is then hidden in the bridges. T(n)
# comes from the measured speed-up of the flight search (eb1, 300 starts, 1 / 4 / 16 processes: 315 / 76 /
# 32 s), by log-log interpolation; the worst real ratio T(16) / B is 0.92 (co1: 2189 s 3D, 2380 s bridges).
# With a 20 % margin that makes 7 processes of 16 the least worth overlapping (OVERLAP_MIN_PROCS); with
# fewer, wait: the commit is then short, and one process would take 3 hours where waiting costs the 3D's
# 20 minutes once. The bridges' own slowdown beside a 3D (0 to 19 % in the logs) is inside the margin.
SPEEDUP_POINTS = ((1, 1.0), (4, 315 / 76), (16, 315 / 32))
WORST_3D_TO_BRIDGES = 2189 / 2380
OVERLAP_MARGIN = 0.8


def speedup(n):
    """How many times faster the flight search is with n processes than with 1 (measured at 1, 4, 16;
    log-log between them, the last slope beyond 16)."""
    import math

    pts = SPEEDUP_POINTS
    n = max(1.0, float(n))
    a, b = pts[-2], pts[-1]
    for lo, hi in zip(pts, pts[1:]):
        if n <= hi[0]:
            a, b = lo, hi
            break
    k = math.log(b[1] / a[1]) / math.log(b[0] / a[0])
    return a[1] * (n / a[0]) ** k


def overlap_min_procs(want, ratio=WORST_3D_TO_BRIDGES, margin=OVERLAP_MARGIN):
    """The fewest flight-search processes (1..want) for which a 3D beside the next half's bridges still
    beats waiting for them and then running with `want`: T(n) <= margin * (B + T(want)), with T(16) =
    ratio * B and T(n) = T(16) * speedup(16) / speedup(n)."""
    t16 = ratio * speedup(16)  # T(n) = t16 / speedup(n), in units of B
    limit = margin * (1.0 + t16 / speedup(want))
    for n in range(1, int(want) + 1):
        if t16 / speedup(n) <= limit:
            return n
    return int(want)


OVERLAP_MIN_PROCS = overlap_min_procs(16)
# One BLAS thread in every child. A child of this step that imports numpy and scipy takes about 0.75 GB
# of commit for each 14 OpenBLAS threads it is given (1.5 GB at the 28 threads of this PC) and 0.05 GB with
# one; torch, cv2 and the pools below hold nothing that needs more. A setting made by hand stays.
ONE_BLAS = dict(OPENBLAS_NUM_THREADS='1')


# ---- readers --------------------------------------------------------------------------------------------------


def version(tag):
    """'v17' when this half has the new ball, else 'hyb90'."""
    forced = os.environ.get('PIQ_BALL_VER')  # e.g. hyb90: the ball it replaced, for a before/after
    if forced:
        return forced
    ok = all(
        os.path.exists(p)
        for p in (
            os.path.join(S2, 'evaluation', 'p2d', VER, '%s.npz' % tag),
            os.path.join(S2, 'h3d_' + VER, '%s_ball3dd.npz' % tag),
            os.path.join(S2, 'h3d_' + VER, '%s_smooth2.npz' % tag),
        )
    )
    return VER if ok else 'hyb90'


def lost(tag, abs0, picks, ver=None):
    """ballgate.lost for Hybrid 90; nothing for v17 (its rings carry their own gate)."""
    from . import ballgate

    if (ver or version(tag)) == VER:
        return np.zeros(len(picks['src']), bool)
    return ballgate.lost(tag, abs0, ballgate.scored(picks))


# ---- PIQ_BALL_FAST --------------------------------------------------------------------------------------------


def rounds(fast):
    return (1, 3) if fast else (1, 2, 3)


def round_cal(r, fast):
    return (FAST_CAL if fast else ROUND_CAL)[r]


def fit_args(fast):
    return dict(FIT_ARGS, epochs=FAST_EPOCHS, card=True) if fast else FIT_ARGS


def mode_problem(game, tags, fast, work=None):
    """Why this game's ball step cannot go on with PIQ_BALL_FAST as it is now, or None.  What a step made one
    way (round scores, fits, tracks, bridges, merged picks, 3D) is never reused the other way; the crop caches
    are the same both ways.  A work folder with no MODE_FILE was begun without the switch."""
    W = work or os.path.join(DATA, 'ball17', game)
    try:
        with open(os.path.join(W, MODE_FILE), encoding='utf-8') as fh:
            was = bool(json.load(fh)[ball_fast.ENV])
    except FileNotFoundError:
        was = False
    if was == fast:
        return None
    pats = [os.path.join(W, n) for n in ('r[123]', 'runs/r*', 'replay_r*', 'export_r*', 'tn')]
    p2d = os.path.join(work, 'p2d') if work else os.path.join(S2, 'evaluation', 'p2d', VER)
    pats += [os.path.join(p2d, t + '.npz') for t in tags]
    if not work:
        d = os.path.join(S2, 'h3d_' + VER)
        pats += [os.path.join(d, t + n) for t in tags for n in ('_ball3dd.npz', '_smooth2.npz')]
    made = sorted(p for pat in pats for p in glob.glob(pat))
    if not made:
        return None
    return (
        "%s=%d, but game %s's ball step was begun with %s=%d (%s and %d more are there). Set it back "
        "to carry on, or move the ball step's files aside (all of %s but cache and tcache, and the "
        "game's %s files in evaluation/p2d and h3d_%s) to make them again"
        % (ball_fast.ENV, fast, game, ball_fast.ENV, was, made[0], len(made) - 1, W, VER, VER)
    )


# ---- the step -------------------------------------------------------------------------------------------------


class Game:
    def __init__(self, game, tags, bt, clicked_gaps=False, work=None):
        self.game, self.tags, self.bt = game, tags, bt
        self.W = work or os.path.join(DATA, 'ball17', game)
        # a check run (--work) keeps its merged picks in its own folder, away from the shipped ones
        self.p2d = os.path.join(work, 'p2d') if work else os.path.join(S2, 'evaluation', 'p2d', VER)
        self.clicked = clicked_gaps
        self.work = work
        self.fast = ball_fast.on()
        os.makedirs(self.W, exist_ok=True)
        self.logf = open(os.path.join(self.W, 'log.txt'), 'a', encoding='utf-8')

    def say(self, s):
        line = '%s  %s' % (time.strftime('%Y-%m-%d %H:%M:%S'), s)
        print(line, flush=True)
        self.logf.write(line + '\n')
        self.logf.flush()

    def env(self, own_bt=True, **kw):
        """The parent's environment without the ball push's knobs, plus kw.  own_bt=False: the fit, whose dev rows
        are read from the frozen dev pieces (DEVPASS); it gets this game's pieces' folder as an argument."""
        knobs = (
            'ST_',
            'BP_',
            'RP_',
            'TN_',
            'MAXGAP',
            'ALLGAPS',
            'RC',
            'BPNAME',
            'EXPORT',
            'ENDP',
            'PARTIAL',
            'BACK',
        )
        e = {k: v for k, v in os.environ.items() if not k.startswith(knobs)}
        e.update(PYTHONPATH=REPO, BP_HELD=','.join(self.tags), PYTHONIOENCODING='utf-8')
        e[ball_fast.ENV] = '1' if self.fast else '0'
        for k, v in ONE_BLAS.items():
            e.setdefault(k, v)
        if not own_bt:
            assert os.path.isdir(DEVPASS), (
                'the fit needs the frozen dev pieces in %s (see its README)' % DEVPASS
            )
            e['BP_BT'] = DEVPASS
        elif os.path.normcase(os.path.abspath(self.bt)) != os.path.normcase(S2):
            e['BP_BT'] = self.bt
        e.update({k: str(v) for k, v in kw.items()})
        return e

    def run(self, what, args, cwd, env):
        t = time.time()
        with open(os.path.join(self.W, '%s.log' % what), 'a', encoding='utf-8') as log:
            r = subprocess.run(
                [PY, '-W', 'ignore'] + args, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT
            )
        if r.returncode:
            raise SystemExit(
                'BALL17 FAILED %s (rc %d): see %s'
                % (what, r.returncode, os.path.join(self.W, what + '.log'))
            )
        self.say('%-14s %.0f s' % (what, time.time() - t))

    def pieces(self):
        return [
            os.path.basename(p)[:-4]
            for t in self.tags
            for p in sorted(glob.glob(os.path.join(self.bt, '%s_q[0-9][0-9][0-9].npz' % t)))
        ]

    def st_env(self, oof):
        return self.env(ST_HELD=1, ST_OUT=self.W, ST_OOF=oof)

    # 1
    def caches(self):
        pts = self.pieces()
        assert pts, 'no pieces for %s in %s' % (self.tags, self.bt)
        miss = [pt for pt in pts if not os.path.exists(os.path.join(self.bt, '%scls.npz' % pt))]
        assert not miss, 'pieces without cls_C scores: %s' % miss[:3]
        if not all(os.path.exists(os.path.join(self.W, 'cache', pt + '.npz')) for pt in pts):
            self.run('cache', ['cache.py'] + self.tags, SELF, self.st_env(self.bt))
        if not all(os.path.exists(os.path.join(self.W, 'tcache', pt + '.npy')) for pt in pts):
            self.run('tcache', ['tcache.py'] + self.tags, SELF, self.st_env(self.bt))

    # 2
    def scores_dir(self, r):
        return self.bt if r == 0 else os.path.join(self.W, 'r%d' % r)

    def keep_mode(self):
        """Stops a step begun the other way; marks one begun with PIQ_BALL_FAST=1."""
        why = mode_problem(self.game, self.tags, self.fast, self.work)
        if why:
            raise SystemExit('BALL17 STOPPED: ' + why)
        p = os.path.join(self.W, MODE_FILE)
        if self.fast:
            with open(p, 'w', encoding='utf-8') as fh:
                json.dump({ball_fast.ENV: 1}, fh)
            self.say(
                '%s=1: rounds %s, %d epochs, straight lines'
                % (ball_fast.ENV, rounds(True), FAST_EPOCHS)
            )
        elif os.path.exists(p):  # nothing was made with it
            os.remove(p)

    def mined_from(self, r):
        """The round whose scores round r mines the game's own tracks under (0: cls_C)."""
        return ([0] + [k for k in rounds(self.fast) if k < r])[-1]

    def round(self, r):
        out = self.scores_dir(r)
        done = os.path.join(out, '.done')
        if os.path.exists(done):
            return
        self.run(
            'mine_r%d' % r,
            ['hko.py', 'mine', ','.join(self.tags)],
            SELF,
            self.st_env(self.scores_dir(self.mined_from(r))),
        )
        todo = [
            s
            for s in SEEDS
            if not all(
                os.path.exists(os.path.join(self.W, 'runs', 'r%ds%d' % (r, s), 'raw', pt + '.npy'))
                for pt in self.pieces()
            )
        ]
        if todo:
            self.run(
                'fit_r%d' % r,
                [
                    '-m',
                    'pitchiq.balltrack.ball17',
                    '_fit',
                    self.game,
                    ','.join(self.tags),
                    self.bt,
                    self.W,
                    ','.join('r%ds%d' % (r, s) for s in todo),
                    ','.join(map(str, todo)),
                ],
                REPO,
                self.env(own_bt=False),
            )
        self.finish(r)
        open(done, 'w').close()

    def finish(self, r):
        sys.path.insert(0, SELF)
        os.environ.setdefault('PYTHONIOENCODING', 'utf-8')
        aa, bb = round_cal(r, self.fast)
        out = self.scores_dir(r)
        os.makedirs(out, exist_ok=True)
        for pt in self.pieces():
            z = np.load(os.path.join(self.W, 'cache', pt + '.npz'))
            cf, cj = z['f'].astype(np.int64), z['j'].astype(np.int64)
            raw = np.mean(
                [
                    np.load(os.path.join(self.W, 'runs', 'r%ds%d' % (r, s), 'raw', pt + '.npy'))
                    for s in SEEDS
                ],
                0,
            )
            b = np.load(os.path.join(self.bt, '%scls.npz' % pt))
            f, j, p = b['f'].astype(np.int64), b['j'].astype(np.int64), b['p'].astype(np.float32)
            o = np.lexsort((j, f))
            f, j, p = f[o], j[o], p[o].copy()
            i = np.searchsorted(f * 1024 + j, cf * 1024 + cj)
            assert (f[i] == cf).all() and (j[i] == cj).all(), pt
            p[i] = aa * raw + bb
            np.savez(
                os.path.join(out, '%scls.npz' % pt), f=f.astype(np.int32), j=j.astype(np.int16), p=p
            )
        self.say('round %d scores -> %s (a %.4f b %.4f)' % (r, out, aa, bb))

    def drop_fit_rows(self, must=True):
        """Remove the shared rows the fits keep between rounds (~2.3 GB).  Also at the start of a run, so
        a file left by a stopped one, perhaps cut from other inputs, is never read: there a file that
        cannot be removed stops the run (`must`).  After the rounds it is only said."""
        for p in glob.glob(os.path.join(self.W, FIT_ROWS % '*') + '*'):
            try:
                os.remove(p)
            except FileNotFoundError:
                pass
            except OSError as e:
                if must:
                    raise
                self.say('shared rows file not removed: %s' % e)

    # 3
    RUNS = (1, 3)  # run A: round-1 scores, run B: round-3 scores

    def tn_env(self, r, tags):
        name = 'r%d' % r
        tn = dict(
            TN_SET='held',
            TN_TAGS=','.join(tags),
            RC=os.path.join(self.W, 'replay_' + name, 'replay_cache'),
            BPNAME=name,
            MAXGAP=MAXGAP,
            RP_LOSTP=LOST_P,
            TN_ROOT=os.path.join(self.W, 'tn'),
        )
        if not self.clicked:
            tn['ALLGAPS'] = 1
        return tn

    def tn_run(self, r):
        return 'b17_%s_r%d' % (self.game, r)

    def export(self, r):
        return os.path.join(self.W, 'export_r%d' % r)

    def replay(self, r):
        name = 'r%d' % r
        rp = os.path.join(self.W, 'replay_' + name)
        nm = TRACKER.replace(':', '_')
        if not all(
            os.path.exists(os.path.join(rp, 'replay_cache', '%s_%s_%s.npz' % (name, nm, t)))
            for t in self.tags
        ):
            self.run(
                'replay_' + name,
                [os.path.join(BP, 'replay.py'), self.scores_dir(r), TRACKER],
                REPO,
                self.env(RP_TAGS=','.join(self.tags), RP_OUT=rp, RP_LOSTP=LOST_P),
            )

    def bridges(self, t):
        """Both runs' TAPNext tracks for half t in one pass (_bridge), then each run's score -> export_r<k>/t.npz."""
        if self.bridges_done(t):
            return
        spec = ','.join('%s=%s' % (self.tn_run(r), self.tn_env(r, [t])['RC']) for r in self.RUNS)
        self.run(
            'bridges_' + t,
            ['-m', 'pitchiq.balltrack.ball17', '_bridge', t, spec],
            REPO,
            self.env(**self.tn_env(self.RUNS[0], [t])),
        )
        for r in self.RUNS:
            self.run(
                'score_r%d_%s' % (r, t),
                [os.path.join(BP, 'tnclick.py'), 'score', self.tn_run(r), TRACKER],
                REPO,
                self.env(EXPORT=self.export(r), **self.tn_env(r, [t])),
            )

    # 4
    def merge(self, t):
        sys.path.insert(0, BP)
        import mergerings

        od = self.p2d
        os.makedirs(od, exist_ok=True)
        a, b = (os.path.join(self.export(r), t + '.npz') for r in self.RUNS)
        m = mergerings.merge(np.load(a), np.load(b), 'drop', MERGE_TOL)
        st = m.pop('stats')
        ring = m['ring']
        np.savez(
            os.path.join(od, t + '.npz'),
            abs=m['abs'].astype(np.int64),
            x=m['x'].astype(np.float64),
            y=m['y'].astype(np.float64),
            src=np.where(ring, m['src'], 0).astype(np.int8),
            ring=ring,
        )
        self.say(
            '%s merged: rings A %d B %d both %d apart %d -> %d of %d frames'
            % (t, st['a'], st['b'], st['both'], st['apart'], st['out'], len(ring))
        )

    # 5
    def three_d(self, t, beside=None):
        from .evaluation import mk3d

        d = mk3d.setup(VER)
        if os.path.exists(os.path.join(d, '%s_smooth2.npz' % t)):
            return
        for kind in ('reg', 'venue'):
            p = os.path.join(HOM, '%s_%s.npz' % (t, kind))
            if os.path.exists(p):
                shutil.copy2(p, d)
        # a ok registration past the pan's last frame (nb2 has one) breaks ball_on_pitch: drop it, in the copy
        rp, pp = os.path.join(d, '%s_reg.npz' % t), os.path.join(S2, '%span.npz' % t)
        if os.path.exists(rp) and os.path.exists(pp):
            r, pn = dict(np.load(rp)), np.load(pp)
            bad = r['ok'] & ((r['abs'] < int(pn['lo'])) | (r['abs'] > int(pn['hi'])))
            if bad.any():
                r['ok'] = r['ok'] & ~bad
                np.savez(rp, **r)
                self.say('%s: dropped %d registrations outside the pan' % (t, bad.sum()))
        self.run(
            '3d_' + t,
            ['-m', 'pitchiq.balltrack.evaluation.mk3d', VER, t],
            REPO,
            self.env(FS_WORKERS=self.scan_workers(t, beside), **FS_ENV),
        )

    def scan_workers(self, t, beside=None):
        """How many flight-search (and roll-speed) processes half t's 3D chain starts: FS_WORKERS (or 16, 6
        in efficiency mode) at most, fewer when the commit free now less `beside` (what the other half's
        bridges may still ask for, BRIDGE_BESIDE_GB; 0 when nothing runs beside the 3D) is short. One line
        says why. The scan is cut into 32 pieces whatever the count, so its output does not depend on it."""
        from pitchiq.cli import preflight

        if beside is None:
            beside = BRIDGE_BESIDE_GB if t != self.tags[-1] else 0.0
        want = int(os.environ.get('FS_WORKERS', FS_WANT))
        n, why = preflight.pool_procs(want, FS_WORKER_GB, base_gb=FS_BASE_GB, beside_gb=beside)
        self.say('3D %s: %d flight-search processes (at most %d): %s' % (t, n, want, why))
        return n

    def overlap(self, t, nxt):
        """Whether half t's 3D starts now, beside the bridges of half nxt (True), or waits for them
        (False). It overlaps with nothing to overlap (no next half, or its bridges are done), or when the
        commit free now (read here, at the moment of the decision) leaves room for overlap_min_procs
        flight-search processes beside the bridges; else it waits, because the 3D would then take far
        longer than the wait. One line says which and why."""
        from pitchiq.cli import preflight

        if nxt is None or self.bridges_done(nxt):
            self.say('3D %s: starts now, no bridges to wait for or run beside' % t)
            return True
        want = int(os.environ.get('FS_WORKERS', FS_WANT))
        need = min(overlap_min_procs(want), want)
        n, why = preflight.pool_procs(
            want, FS_WORKER_GB, base_gb=FS_BASE_GB, beside_gb=BRIDGE_BESIDE_GB
        )
        if n >= need:
            self.say(
                '3D %s: overlaps the bridges of %s: room for %d processes (>= %d): %s'
                % (t, nxt, n, need, why)
            )
            return True
        self.say(
            '3D %s: waits for the bridges of %s: room for %d processes beside them (< %d, slower than waiting): %s'
            % (t, nxt, n, need, why)
        )
        return False

    def bridges_done(self, t):
        return all(os.path.exists(os.path.join(self.export(r), t + '.npz')) for r in self.RUNS)

    def go(self, three_d=True):
        """One half's 3D (CPU) runs while the next half's bridges (GPU) run; 3D halves stay one at a time."""
        import threading

        self.say(
            'START %s %s (pieces from %s)%s'
            % (
                self.game,
                ','.join(self.tags),
                self.bt,
                ' clicked gaps only' if self.clicked else '',
            )
        )
        self.keep_mode()
        self.caches()
        self.drop_fit_rows()
        try:
            for r in rounds(self.fast):
                self.round(r)
        finally:  # no later run reads them: it drops them before its rounds
            self.drop_fit_rows(must=False)
        for r in self.RUNS:
            self.replay(r)
        prev, err = None, []

        def run3d(t, beside=None):
            try:
                self.three_d(t, beside)
            except BaseException as e:  # SystemExit from self.run
                err.append(e)

        def start3d(t, beside=None):
            nonlocal prev
            if prev:
                prev.join()
            prev = threading.Thread(target=run3d, args=(t, beside))
            prev.start()

        waiting = None  # a half whose 3D waits for the next half's bridges
        for i, t in enumerate(self.tags):
            fail = None
            try:
                self.bridges(t)
                self.merge(t)
            except BaseException as e:  # SystemExit from self.run: the waiting 3D still runs
                fail = e
            if waiting and three_d:
                start3d(waiting, 0.0)  # the bridges are over: nothing beside it
                waiting = None
            if fail:
                raise fail  # as before; a running 3D thread is waited for at exit
            if three_d:
                nxt = self.tags[i + 1] if i + 1 < len(self.tags) else None
                if self.overlap(t, nxt):
                    start3d(t)
                else:
                    waiting = t
        if prev:
            prev.join()
        if err:
            raise err[0]
        self.say('BALL17 DONE %s' % self.game)


FAR = 1e6  # px: the frames a cut backward track never ran (NaN would pass the `>` tests)


def _track(step, length, forwards=(), agr=0.0):
    """(xy [length x 2], steps run) of one TAPNext track; step(s) is its position s frames in.

    forwards: for a backward track, the forward track of every gap that uses it (each as long as its gap
    plus both ends).  A gap is rejected for good at the first inner frame where the two are more than agr
    px apart, so the track stops once every gap using it is rejected or has all its frames; the frames not
    run are FAR, which fails the landing and the agreement test.  A gap that is accepted has all its
    frames, bit for bit.  Without forwards the track runs its whole length.
    """
    live = list(forwards)
    xy = None
    for s in range(length):
        p = step(s)
        if xy is None:
            xy = np.full((length, 2), FAR, p.dtype)
        xy[s] = p
        if forwards:
            # f[len(f) - 1 - s] is the forward track's place in this frame; the two ends are not inner
            live = [
                f
                for f in live
                if s < len(f) - 1 and not (s and np.hypot(*(p - f[len(f) - 1 - s])) > agr)
            ]
            if not live:
                return xy, s + 1
    return xy, length


def _bridge(tag, spec):
    """tnclick.py run for several runs of one half at once, each track computed once.

    TAPNext steps one frame at a time, so a track is fixed by its first frame and seed: two runs' gaps that start
    (forward) or end (backward) on the same frame at the same pick share their track, and a shorter gap's track is
    the start of a longer one's (checked bit for bit, 2026-11-18).  So each (frame, seed) is tracked once, as far as
    the longest gap needs it, and every run gets what tnclick.py run would have saved: per gap the forward
    track, then the backward one only when the forward lands within ANC px of the far pick.  A backward track
    stops as soon as every gap using it is rejected (_track), so a rejected gap's saved one may end in FAR; the
    accepted ones and tnclick.py score's rings are the same (its count of rejections by cause may shift from
    'agree' to 'land').  With PARTIAL set, which reads rejected tracks, they run to the end.
    spec: run=replay_cache_dir,...  (env as for tnclick.py run: TN_SET, TN_TAGS, MAXGAP, ALLGAPS, TN_ROOT).
    A second thread decodes the next tracks' frames while the card works (read_ahead.py, ~0.4 GB);
    PIQ_BRIDGE_READ_AHEAD=0 turns that off.  The frames and the network's calls are the same.
    """
    import cv2
    import torch

    sys.path.insert(0, BP)
    import tnclick as T

    sys.path.insert(0, os.path.join(T.MAIN, 'tapnext_bridge', 'tapnet'))
    from tapnet.tapnextpp.votsp2026.model import TAPNextPP

    from pitchiq import extras

    extras.tapnext_missing = lambda: []
    from pitchiq.balltrack.read_ahead import read_ahead
    from pitchiq.balltrack.tapnext_bridge import tn_engine as E

    jobs = []
    for item in spec.split(','):
        run, rc = item.split('=', 1)
        op = os.path.join(T.outdir(run, TRACKER), '%s.npy' % tag)
        if os.path.exists(op):
            continue
        T.RC = rc
        D, _ = T.load(run, TRACKER)
        z, want = D[tag]
        g = sorted(T.gaps(z, want, tag)[0])
        if ball_fast.on():  # these get a straight line (tnclick.py score): no track asked for
            g = [(i, j) for i, j in g if not ball_fast.slow(i, j, z['x'], z['y'])]
        jobs.append((op, int(z['lo']), z['x'], z['y'], g))
    if not jobs:
        return
    net = TAPNextPP.from_checkpoint(
        os.path.join(T.MAIN, 'tapnext_bridge', 'tapnextpp_512.ckpt'),
        device='cuda',
        input_resolution=E.S,
    )._model
    cap = cv2.VideoCapture(T.VID[tag][0])
    ahead = os.environ.get('PIQ_BRIDGE_READ_AHEAD', '1') != '0'

    def read(a, b):
        return E.read_range(cap, a, b, set(range(a, b + 1)))

    n_run = 0

    def track(first, last, seed, fr, forwards):
        nonlocal n_run
        order = range(first, last + 1) if last >= first else range(first, last - 1, -1)
        G = E.Group(net, [seed])
        with torch.amp.autocast('cuda', dtype=torch.float16):
            xy, steps = _track(lambda s: G.step([fr[order[s]]])[0][0], len(order), forwards, T.AGR)
        n_run += steps
        return xy

    def longest(need, users=None):
        """{(frame, x, y): furthest frame} -> {key: track}; users: {key: forward tracks} (_track)."""
        todo = sorted(need.items())
        spans = [(min(k[0], v), max(k[0], v)) for k, v in todo]
        out = {}
        with contextlib.closing(read_ahead(spans, read, on=ahead)) as frames:
            for (k, v), fr in zip(todo, frames):
                out[k] = track(k[0], v, (k[1], k[2]), fr, users[k] if users else ())
        return out

    fneed, n_all = {}, 0
    for _, lo, X, Y, g in jobs:
        for i, j in g:
            k = (lo + i, X[i], Y[i])
            fneed[k] = max(fneed.get(k, lo + j), lo + j)
            n_all += j - i + 1
    t0 = time.time()
    F = longest(fneed)
    bneed, users = {}, {}
    for _, lo, X, Y, g in jobs:
        for i, j in g:
            f = F[(lo + i, X[i], Y[i])][: j - i + 1]
            if np.hypot(*(f[-1] - (X[j], Y[j]))) <= T.ANC:
                k = (lo + j, X[j], Y[j])
                bneed[k] = min(bneed.get(k, lo + i), lo + i)
                users.setdefault(k, []).append(f)
                n_all += j - i + 1
    Bk = longest(bneed, None if T.PARTIAL else users)
    for op, lo, X, Y, g in jobs:
        res = []
        for i, j in g:
            a, b = lo + i, lo + j
            f = F[(a, X[i], Y[i])][: j - i + 1]
            res.append((a, b, 1, f))
            if np.hypot(*(f[-1] - (X[j], Y[j]))) <= T.ANC:
                res.append((a, b, -1, Bk[(b, X[j], Y[j])][: j - i + 1]))
        os.makedirs(os.path.dirname(op), exist_ok=True)
        np.save(op, np.array(res, dtype=object), allow_pickle=True)
    print(
        '%s: %d runs, %d track-frames instead of %d (%.0f%% saved), %.0f s'
        % (tag, len(jobs), n_run, n_all, 100 * (1 - n_run / max(1, n_all)), time.time() - t0),
        flush=True,
    )
    print('BRIDGE DONE', flush=True)


FIT_ROWS = 'fit_rows_%s.pkl'  # in the game's work folder, only while go() runs the rounds


def _saved(load, path):
    """load, its result kept in a file for the next process: read back when the file is there, one file
    per set of arguments (`path` with their hash).  A write that fails (disk full) is reported and the run
    goes on without the file."""
    stem, ext = os.path.splitext(path)

    def read(*args):
        path = '%s_%s%s' % (stem, hashlib.md5(repr(args).encode()).hexdigest()[:8], ext)
        if os.path.exists(path):
            with open(path, 'rb') as fh:
                return pickle.load(fh)
        out = load(*args)
        try:
            with open(path + '.tmp', 'wb') as fh:
                pickle.dump(out, fh, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(path + '.tmp', path)
        except OSError as e:
            print('shared rows not kept for the next round: %s' % e, flush=True)
            if os.path.exists(path + '.tmp'):
                os.remove(path + '.tmp')
        return out

    return read


def _fit(game, tags, bt, W, runs, seeds):
    """Seeds of one round: held.fit for this game with W as its folder (run with no ST_/BP_ env).  runs and seeds
    are comma lists.  The shared dev rows are read once for all of them and kept in W (_saved) for the next
    rounds' fits (same arrays, so the same models; reading them draws no random numbers)."""
    import functools

    sys.path.insert(0, SELF)
    import held

    for mod, fn in ((held.T1, 'base_data'), (held.T2, 'click_rows'), (held.T2, 'pseudo_rows')):
        load = _saved(getattr(mod, fn), os.path.join(W, FIT_ROWS % fn))
        setattr(mod, fn, functools.lru_cache(maxsize=None)(load))
    held.HO = W
    held.hpieces = lambda g: [
        os.path.basename(p)[:-4]
        for t in tags.split(',')
        for p in sorted(glob.glob(os.path.join(bt, '%s_q[0-9][0-9][0-9].npz' % t)))
    ]
    if game not in held.HGAMES:
        held.HGAMES = [game]
    kw = fit_args(ball_fast.on())
    for run, seed in zip(runs.split(','), seeds.split(',')):
        held.fit(argparse.Namespace(cmd='fit', run=run, games=game, seed_offset=int(seed), **kw))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == '_fit':
        _fit(*argv[1:])
        return 0
    if argv and argv[0] == '_bridge':
        _bridge(*argv[1:])
        return 0
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('game')
    ap.add_argument('tags')
    ap.add_argument(
        '--bt', default=S2, help='folder of the pieces and cls_C scores (default: this folder)'
    )
    ap.add_argument('--clicked-gaps', action='store_true')
    ap.add_argument('--no-3d', action='store_true')
    ap.add_argument(
        '--work', help='a check run: working files and merged picks here, nothing shipped'
    )
    a = ap.parse_args(argv)
    if a.work and not a.no_3d:
        ap.error('--work is for check runs: give --no-3d too')
    Game(a.game, a.tags.split(','), a.bt, a.clicked_gaps, a.work).go(not a.no_3d)
    return 0


if __name__ == '__main__':
    sys.exit(main())
