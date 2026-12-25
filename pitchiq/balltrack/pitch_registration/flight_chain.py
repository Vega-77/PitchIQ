"""Flights v3, set without the Air Lab labels (they are test only):

gates   the pre-label limits (fit error 3 px, apex 0.08 CH, roll 2.5x / 4 px)
        on the drag model's trimmed error
1 hops  a flight whose arc rises less than RISE_MIN px in the image is a
        ground hop: the flat reading is already right to within its height
2 ends  every node (take-off, hand-over, landing) is ON THE GROUND unless
        lifting it pays for itself (BIC) and shows RISE_MIN px of height
3 bounce at a ground node between two flights the horizontal velocity may
        lose some speed but not turn or speed up much
4 cap   horizontal speed above VMAX is penalised

  python -m pitchiq.balltrack.pitch_registration.flight_chain [tag] [processes]
  -> <tag>_chains2.npy, <tag>_ball3d2.npz

The chains are fitted independently: each reads only its own flights and the half's
track, which no fit changes, and within a chain the fits of one greedy round read only
the round's starting nodes. So the fits can be spread over processes with the same
output, and are when `processes` is over 1 and the free commit allows it (fit_all).
"""

import concurrent.futures as futures
import os
import sys
import traceback
import types
from concurrent.futures.process import BrokenProcessPool

import numpy as np
from scipy.optimize import least_squares

from . import flight_model
from . import drag_flight
from . import drag_roll
from .. import watched

tag = sys.argv[1] if len(sys.argv) > 1 else 'vid1'
HERE = flight_model.HERE
SIG = flight_model.SIG  # tracker noise, px
RISE_MIN = 3 * SIG  # px: visible height an arc must show
GATE = dict(
    err=3.0, apex=0.08, roll_ratio=2.5, roll_min=4.0
)  # apex in scrimmage CH (0.41 m), rescaled per camera
BOUNCE_KEEP = (0.5, 1.1)  # outgoing / incoming horizontal speed at a bounce
BOUNCE_TURN = np.radians(30)
EXT = 1.5
LOST = 6  # frames unseen beyond an end: the ball is lost there
# Commit per fitting process (numpy and scipy on one BLAS thread, and the half's track) and
# what the pool adds to its parent, GB. See preflight.pool_procs.
WORKER_GB = 0.15
BASE_GB = 0.3
ONE_BLAS = dict(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')


# Gravity is read as flight_model.G at each use, never copied here: Track() sets it per
# camera (flight_model.set_camera) after this module is imported. A copy taken at import
# kept the scrimmage camera's gravity for every game. That was right by chance for the
# 5 m day cameras, but 2-2.3x too strong for the 11-12 m press-box cameras at Woodbridge
# and Wardlaw-Hartridge, whose flights then could not fit (2026-11-22).


def apex_gate():
    """The pre-label apex gate, 0.41 m, in the current camera's heights (CH).

    One CH is 9.15 / R_CH metres, so 0.41 m is 0.41 * R_CH / 9.15 CH, which is
    GATE['apex'] * R_CH / R_CH0. (The gate was once scaled by R_CH0 / R_CH, the
    inverse: 2.2 m on the Woodbridge camera.)
    """
    return GATE['apex'] * flight_model.R_CH / flight_model.R_CH0


def E(k, s):
    """Integral of exp(-k s) from 0 to s: how far a drag-slowed speed carries in time s."""
    return (1 - np.exp(-k * s)) / k


def seg_pos(P0, P1, T, k, s):
    """Position at time s in a segment from node P0 to node P1 (u, v, z) taking T."""
    k = max(k, 1e-4)
    f = E(k, s) / E(k, T)
    vz = (P1[2] - P0[2] + flight_model.G * T / k) / E(k, T) - flight_model.G / k
    z = P0[2] + (vz + flight_model.G / k) * E(k, s) - flight_model.G * s / k
    # filled by column, not np.c_ (several times slower, and called about 3M times a half)
    out = np.empty((len(z), 3))
    out[:, 0] = P0[0] + (P1[0] - P0[0]) * f
    out[:, 1] = P0[1] + (P1[1] - P0[1]) * f
    out[:, 2] = z
    return out


def seg_vel(P0, P1, T, k, s):
    """Velocity (u, v, z per s) at time s in the segment from node P0 to node P1 taking T."""
    k = max(k, 1e-4)
    e = np.exp(-k * s)
    vz = (P1[2] - P0[2] + flight_model.G * T / k) / E(k, T) - flight_model.G / k
    Ek = E(k, T)
    return np.array(
        [
            (P1[0] - P0[0]) / Ek * e,
            (P1[1] - P0[1]) / Ek * e,
            (vz + flight_model.G / k) * e - flight_model.G / k,
        ]
    )


def unpack(x, m):
    """Split a chain's parameter vector for m flights into nodes ((m + 1) x 3: u, v, z),
    node times ts (m + 1, frames) and drag constants ks (m).
    """
    nodes = x[: 3 * (m + 1)].reshape(m + 1, 3)
    ts = x[3 * (m + 1) : 4 * (m + 1)]
    ks = x[4 * (m + 1) :]
    return nodes, ts, ks


def chain_eval(tr, x, m, frames):
    """Positions at track frames; node times ts are in track frames.  Before the
    first node / after the last the ball rolls on at the end speed."""
    nodes, ts, ks = unpack(x, m)
    out = np.zeros((len(frames), 3))
    tf = np.asarray(frames, float)
    for j in range(m):
        T = max((ts[j + 1] - ts[j]) / flight_model.FPS, 1e-3)
        sel = (tf >= ts[j]) & (tf <= ts[j + 1])
        if sel.any():
            out[sel] = seg_pos(
                nodes[j], nodes[j + 1], T, ks[j], (tf[sel] - ts[j]) / flight_model.FPS
            )
    T0 = max((ts[1] - ts[0]) / flight_model.FPS, 1e-3)
    Tm = max((ts[m] - ts[m - 1]) / flight_model.FPS, 1e-3)
    b = tf < ts[0]
    if b.any():
        v = seg_vel(nodes[0], nodes[1], T0, ks[0], 0.0)
        out[b] = np.c_[
            nodes[0, 0] + v[0] * (tf[b] - ts[0]) / flight_model.FPS,
            nodes[0, 1] + v[1] * (tf[b] - ts[0]) / flight_model.FPS,
            np.full(b.sum(), nodes[0, 2]),
        ]
    b = tf > ts[m]
    if b.any():
        v = seg_vel(nodes[m - 1], nodes[m], Tm, ks[m - 1], Tm)
        out[b] = np.c_[
            nodes[m, 0] + v[0] * (tf[b] - ts[m]) / flight_model.FPS,
            nodes[m, 1] + v[1] * (tf[b] - ts[m]) / flight_model.FPS,
            np.full(b.sum(), nodes[m, 2]),
        ]
    return out


def ground_hit(P, v, direction):
    """Run the (drag-free, short) arc from P with velocity v to z = 0,
    backwards (direction -1) or forwards (+1).  Returns (time s >= 0, uv)."""
    z, vz = P[2], v[2] * direction
    # z + vz s - G s^2 / 2 = 0 (backwards: velocity reversed, gravity same sign)
    s = (vz + np.sqrt(max(vz * vz + 2 * flight_model.G * z, 0))) / flight_model.G
    s = min(s, EXT)
    return s, P[:2] + v[:2] * direction * s


def is_air(arc_e, roll_e):
    """The arc must beat a slowing roll by 2.5x AND by 2 sigma (pre-label gate)."""
    return roll_e >= max(GATE['roll_ratio'] * arc_e, arc_e + 2 * SIG)


def sb_per_ch(tr):
    """SB units per camera height near the pitch centre (for the speed cap)."""
    c = np.linalg.solve(tr.A, [60, 40, 1])
    c = c[:2] / c[2]
    d = tr.to_sb(np.array([c, c + [0.01, 0]]))
    return np.linalg.norm(d[1] - d[0]) / 0.01


def passes_gates(S, C):
    """Which scan rows (of S, columns C) pass the pre-label limits on error, apex and roll."""
    e = S[:, C['d_trim']]
    return (
        (e <= GATE['err'])
        & (S[:, C['d_apex']] >= apex_gate())
        & (S[:, C['r_trim']] >= np.maximum(GATE['roll_ratio'] * e, GATE['roll_min']))
    )


def select_flights(S, C, onpitch):
    """Scan rows (of S, columns C) that pass the pre-label gates, then the heaviest set of
    them that do not overlap in time (weight: tracked frames less half the trimmed error).
    Returns their row indices in time order.
    """
    e = S[:, C['d_trim']]
    idx = np.where(passes_gates(S, C) & onpitch)[0]
    a = S[idx, C['a']]
    b = S[idx, C['b']]
    w = S[idx, C['n']] - 0.5 * e[idx]
    o = np.argsort(b)
    idx, a, b, w = idx[o], a[o], b[o], w[o]
    p = np.searchsorted(b, a, side='right')
    best = np.zeros(len(idx) + 1)
    for j in range(len(idx)):
        best[j + 1] = max(best[j], best[p[j]] + w[j])
    ch = []
    j = len(idx)
    while j > 0:
        if best[j] == best[j - 1]:
            j -= 1
        else:
            ch.append(idx[j - 1])
            j = p[j - 1]
    return ch[::-1]


def on_pitch(tr, S, C, TH):
    """Which scan rows take off and land on (or within 10 SB units of) the pitch. Only rows
    that can pass the other gates are worked out, the rest read False: select_flights
    drops them whatever they read here, and most rows of a half are such rows.
    """
    onp = np.zeros(len(S), bool)
    idx = np.where(passes_gates(S, C))[0]
    if not len(idx):
        return onp
    ends = []
    for at in (lambda th: th[4], lambda th: th[4] + th[5]):
        P = np.array([drag_flight.drag(TH[i], np.array([at(TH[i])]))[0, :2] for i in idx])
        sb = tr.to_sb(P)
        ends.append((sb[:, 0] > -10) & (sb[:, 0] < 130) & (sb[:, 1] > -10) & (sb[:, 1] < 90))
    onp[idx] = ends[0] & ends[1]
    return onp


def bend_px(tr, P, frame):
    """How far the image path bends off the straight line between its ends
    (camera held at one frame): a rolling ball's path is straight, so this is
    the visible height of the arc, however far along the ray it sits."""
    fr = int(np.clip(round(frame), 0, len(tr.abs) - 1))
    q = tr.project(np.full(len(P), fr), P)
    d = q[-1] - q[0]
    L = np.hypot(*d)
    if L < 1e-6:
        return float(np.max(np.hypot(*(q - q[0]).T)))
    return float(np.max(np.abs(d[0] * (q[:, 1] - q[0, 1]) - d[1] * (q[:, 0] - q[0, 0])) / L))


def rise_px(tr, P0, P1, T, k, t0):
    """Visible height (px) of the segment P0 -> P1 taking T, seen from its middle frame."""
    s = np.linspace(0, T, 21)
    return bend_px(tr, seg_pos(P0, P1, T, k, s), t0 + T * flight_model.FPS / 2)


class Chain:
    def __init__(self, tr, flights, vmax):
        """A chain of touching flights to fit as one path of nodes joined by drag segments.

        Sets the observed frames (idx, obs), which end nodes may be open (the ball is lost past
        them), the bounds and start of each node time, and the start nodes and drag constants
        taken from the single-flight fits.  vmax is (speed cap in SB units/s, SB per CH unit).
        """
        self.tr, self.fl, self.m = tr, flights, len(flights)
        self.vmax = vmax
        lo, hi = flights[0]['a'], flights[-1]['b']
        idx = np.arange(lo, hi + 1)
        self.idx = idx[tr.has[idx]]
        self.obs = tr.px[self.idx]
        m = self.m
        th0, th1 = flights[0]['th'], flights[-1]['th']
        t_init = (
            [flights[0]['a'] + th0[4] * flight_model.FPS]
            + [f['b'] for f in flights[:-1]]
            + [flights[-1]['a'] + (th1[4] + th1[5]) * flight_model.FPS]
        )
        # 2: an end may leave the seen stretch (and the ground) only where the ball is lost
        n = len(tr.abs)
        lost0 = not tr.has[max(0, lo - LOST) : lo].any()
        lost1 = not tr.has[hi + 1 : min(n, hi + 1 + LOST)].any()
        self.open = np.r_[lost0, np.ones(m - 1, bool), lost1]
        self.t_lo = np.r_[
            lo - (EXT * flight_model.FPS if lost0 else 2),
            [t - 6 for t in t_init[1:-1]],
            flights[-1]['a'] + 3,
        ]
        self.t_hi = np.r_[
            flights[0]['b'] - 3,
            [t + 6 for t in t_init[1:-1]],
            hi + (EXT * flight_model.FPS if lost1 else 2),
        ]
        self.t_init = np.clip(t_init, self.t_lo + 0.5, self.t_hi - 0.5)

        def at(f, t):
            return drag_flight.drag(f['th'], np.array([(t - f['a']) / flight_model.FPS]))[0]

        n0 = np.array(
            [at(flights[0], self.t_init[0])]
            + [
                0.5 * (at(flights[j], self.t_init[j + 1]) + at(flights[j + 1], self.t_init[j + 1]))
                for j in range(m - 1)
            ]
            + [at(flights[-1], self.t_init[-1])]
        )
        self.n_init = n0
        self.k_init = np.array([f['th'][6] for f in flights])

    def residuals(self, x, free):
        """Pixel residuals of the chain (in SIG units) plus the penalties: node times at least
        3 frames apart, the speed cap, and at each ground node not in `free` the bounce limits
        (BOUNCE_KEEP speed ratio, BOUNCE_TURN turn).
        """
        tr, m = self.tr, self.m
        r = ((tr.project(self.idx, chain_eval(tr, x, m, self.idx)) - self.obs) / SIG).ravel()
        nodes, ts, ks = unpack(x, m)
        extra = [10 * np.maximum(0, 3 - np.diff(ts))]
        vs = []
        for j in range(m):
            T = max((ts[j + 1] - ts[j]) / flight_model.FPS, 1e-3)
            v0 = seg_vel(nodes[j], nodes[j + 1], T, ks[j], 0.0)
            v1 = seg_vel(nodes[j], nodes[j + 1], T, ks[j], T)
            vs.append((v0, v1))
            sp = np.hypot(*v0[:2]) * self.vmax[1]  # SB units / s
            extra.append([np.maximum(0, sp - self.vmax[0]) / 2.0])
        for j in range(1, m):  # 3: bounces keep their line
            if free[j]:
                continue
            vin, vout = vs[j - 1][1][:2], vs[j][0][:2]
            si, so = np.hypot(*vin), np.hypot(*vout)
            if si < 1e-6:
                continue
            ratio = so / si
            ang = np.arccos(np.clip(vin.dot(vout) / max(si * so, 1e-9), -1, 1))
            extra.append(
                [
                    5 * max(0, ratio - BOUNCE_KEEP[1]),
                    5 * max(0, BOUNCE_KEEP[0] - ratio),
                    5 * max(0, ang - BOUNCE_TURN),
                ]
            )
        return np.concatenate((r, np.concatenate([np.ravel(e) for e in extra])))

    def fit(self, free):
        """Least-squares fit of the chain with the nodes in `free` allowed off the ground (z up
        to 3 CH) and the others held on it, from three starting heights; the best result or
        None.
        """
        m = self.m
        zhi = np.where(free, 3.0, 1e-9)
        lo = np.r_[
            np.ravel(np.c_[np.full(m + 1, -np.inf), np.full(m + 1, -np.inf), np.zeros(m + 1)]),
            self.t_lo,
            np.zeros(m),
        ]
        hi = np.r_[
            np.ravel(np.c_[np.full(m + 1, np.inf), np.full(m + 1, np.inf), zhi]),
            self.t_hi,
            np.full(m, 1.5),
        ]
        best = None
        starts = [0.0, 0.15, 0.4]
        tried = []
        for dz in starts:
            nn = self.n_init.copy()
            for q in range(m + 1):
                z = min(zhi[q] * 0.5, nn[q, 2] + dz) if free[q] else 0.0
                w = 1 - nn[q, 2]
                if w > 0:  # slide along the ray to height z
                    nn[q, :2] *= (1 - z) / w
                nn[q, 2] = z
            x0 = np.clip(
                np.r_[np.ravel(nn), self.t_init, self.k_init],
                lo + 1e-12,
                np.maximum(hi - 1e-12, lo + 2e-12),
            )
            # with every node on the ground the three starts are one start: fitting it again
            # gives the same result, which could never replace itself as the best
            if any(np.array_equal(x0, x) for x in tried):
                continue
            tried.append(x0)
            try:
                s = least_squares(
                    lambda x: self.residuals(x, free),
                    x0,
                    bounds=(lo, hi),
                    loss='soft_l1',
                    f_scale=2.0,
                    max_nfev=80 * len(x0),
                )
            except MemoryError:
                raise  # dropping this start would change the result without a word
            except Exception:
                continue
            if best is None or s.cost < best.cost:
                best = s
        return best

    def rises(self, x):
        """Each segment's visible height (px) for parameters x."""
        nodes, ts, ks = unpack(x, self.m)
        return [
            rise_px(
                self.tr,
                nodes[j],
                nodes[j + 1],
                (ts[j + 1] - ts[j]) / flight_model.FPS,
                ks[j],
                ts[j],
            )
            for j in range(self.m)
        ]


def fit_chain(tr, flights, vmax, fits=None):
    """Greedy: all nodes on the ground; lift one node at a time while BIC improves
    and the lifted node shows RISE_MIN px of height. `fits(sets of free nodes)` gives
    Chain.fit of each, in order (default: here, one after the other).
    """
    c = Chain(tr, flights, vmax)
    fits = fits or (lambda frees: [c.fit(f) for f in frees])
    free = np.zeros(c.m + 1, bool)
    best = fits([free])[0]
    n = 2 * len(c.idx)
    while True:
        cand = None
        nodes = np.where(~free & c.open)[0]
        lifted = [free | (np.arange(c.m + 1) == q) for q in nodes]
        for q, s in zip(nodes, fits(lifted)):
            if s is None:
                continue
            gain = 2 * (best.cost - s.cost)  # soft_l1 "chi-square" drop
            r = c.rises(s.x)
            lift = min(r[j] for j in (q - 1, q) if 0 <= j < c.m)
            if gain > np.log(n) and lift >= RISE_MIN and (cand is None or s.cost < cand[1].cost):
                cand = (q, s)
        if cand is None:
            break
        free[cand[0]] = True
        best = cand[1]
    return c, best, free


_WORK = {}  # in a fitting process: the track, the chains and the speed cap (_load)


def _load(tr, chains, vmax, r_ch):
    """A fitting process's start: the camera's units, which Track() set in the parent."""
    flight_model.set_camera(r_ch)
    _WORK.update(tr=tr, chains=chains, vmax=vmax)


def _fit(i, free):
    """Chain.fit of chain i with the nodes in `free` off the ground, in a fitting process."""
    s = Chain(_WORK['tr'], _WORK['chains'][i], _WORK['vmax']).fit(free)
    return None if s is None else types.SimpleNamespace(x=s.x, cost=s.cost)


def processes(want, free_commit=None):
    """How many fitting processes to start: `want` at most, fewer when the commit free is
    short, 1 (no pool) when there is not room for two. One line says why.
    """
    if want <= 1:
        return 1
    from pitchiq.cli import preflight

    n, why = preflight.pool_procs(want, WORKER_GB, base_gb=BASE_GB, free_commit=free_commit)
    print('flight chain: %d processes (at most %d): %s' % (n, want, why), flush=True)
    return n


def fit_all(tr, chains, vmax, procs):
    """fit_chain of each of `chains`, in their order, on up to `procs` processes.

    Out of memory on several processes: the pool is ended and everything is fitted again in
    this one. Out of memory in one process is raised, and the step fails.
    """
    if procs > 1 and chains:
        try:
            return _fit_on(tr, chains, vmax, procs)
        except MemoryError:
            traceback.print_exc()
            print(
                'flight chain: out of memory on %d processes, once more on one' % procs, flush=True
            )
    return [fit_chain(tr, cf, vmax) for cf in chains]


def _fit_on(tr, chains, vmax, procs):
    """fit_all on a pool of `procs` processes.

    The greedy search of a chain runs in a thread here and sends each fit of a round to the
    pool; the chains with most frames and flights start first, as the longest one bounds
    the whole. The first error ends the pool and is raised: a lost worker as
    watched.WorkerDied's line, never a wait.
    """
    order = sorted(
        range(len(chains)),
        key=lambda i: -(len(chains[i]) ** 2) * (chains[i][-1]['b'] - chains[i][0]['a']),
    )
    out = [None] * len(chains)
    died = 'STOPPED: %s; the next try redoes this step' % watched.DIED
    old = {k: os.environ.get(k) for k in ONE_BLAS}
    os.environ.update(ONE_BLAS)  # read by the processes as they load numpy and scipy
    pool = threads = None
    try:
        pool = watched.new(procs, _load, (tr, chains, vmax, flight_model.R_CH), 'spawn')
        threads = futures.ThreadPoolExecutor(procs)

        def one(i):
            def fits(frees):
                return [t.result() for t in [pool.submit(_fit, i, f) for f in frees]]

            return fit_chain(tr, chains[i], vmax, fits)

        tasks = {threads.submit(one, i): i for i in order}
        for t in futures.as_completed(tasks):
            out[tasks[t]] = t.result()
    except BrokenProcessPool:
        raise SystemExit(died) from None
    finally:
        if threads is not None:
            threads.shutdown(wait=False, cancel_futures=True)
        if pool is not None:
            watched.end(pool)  # busy or not: a thread still waiting on it gets an error
        if threads is not None:
            threads.shutdown(wait=True)
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return out


def main():
    """Pick the flights from <tag>_scan2.npz, keep those the slowing-roll test calls air, chain
    the ones that touch, and fit each chain, lifting a node only when it pays.

    Writes <tag>_chains2.npy (one dict per chain) and <tag>_ball3d2.npz (abs, x, y in
    StatsBomb, z in CH, state per frame).
    """
    tr = flight_model.Track(tag)
    flight_model.ground_all(tr)
    n = len(tr.abs)
    Z = np.load(os.path.join(HERE, '%s_scan2.npz' % tag))
    S, C = Z['S'], {c: i for i, c in enumerate(Z['cols'].tolist())}
    S = S[np.isfinite(S[:, C['d_rms']])]
    TH = S[:, [C[c] for c in 'u0 v0 vu vv tau Tf k'.split()]]
    rows = select_flights(S, C, on_pitch(tr, S, C, TH))
    fl = [
        dict(a=int(S[r, C['a']]), b=int(S[r, C['b']]), th=TH[r], err=S[r, C['d_trim']])
        for r in rows
    ]
    print('pre-label gates: %d flights' % len(fl))
    # 1: single-flight rise test before chaining
    keep = []
    for f in fl:
        f['roll'] = drag_roll.droll(tr, f['a'], f['b'])[0]
        if is_air(f['err'], f['roll']):
            keep.append(f)
    print('after the slowing-roll test: %d flights' % len(keep))
    fl = keep
    vmax = (40.0, sb_per_ch(tr))  # 40 SB units/s: a very hard kick
    chains = [[fl[0]]] if fl else []
    for f in fl[1:]:
        if f['a'] <= chains[-1][-1]['b'] + 1:
            chains[-1].append(f)
        else:
            chains.append([f])
    out = []
    want = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    fitted = fit_all(tr, chains, vmax, processes(min(want, len(chains))))
    for cf, (c, s, free) in zip(chains, fitted):
        x = s.x
        nodes, ts, ks = unpack(x, c.m)
        e = np.hypot(*(tr.project(c.idx, chain_eval(tr, x, c.m, c.idx)) - c.obs).T)
        ends = []
        if free[0] and nodes[0, 2] > 0.02:
            v = seg_vel(nodes[0], nodes[1], (ts[1] - ts[0]) / flight_model.FPS, ks[0], 0.0)
            s_, uv = ground_hit(nodes[0], v, -1)
            ends.append(('take-off', ts[0] - s_ * flight_model.FPS, tr.to_sb(uv[None])[0]))
        if free[-1] and nodes[-1, 2] > 0.02:
            Tm = (ts[-1] - ts[-2]) / flight_model.FPS
            v = seg_vel(nodes[-2], nodes[-1], Tm, ks[-1], Tm)
            s_, uv = ground_hit(nodes[-1], v, +1)
            ends.append(('landing', ts[-1] + s_ * flight_model.FPS, tr.to_sb(uv[None])[0]))
        seg_air = []
        for j in range(c.m):
            a_, b_ = int(np.ceil(ts[j])), int(np.floor(ts[j + 1]))
            ii = np.arange(max(a_, 0), min(b_, n - 1) + 1)
            ii = ii[tr.has[ii]]
            if len(ii) < 4:
                seg_air.append(bool(free[j] or free[j + 1]))
                continue  # unseen: trust the chain
            ea = drag_roll.trim(
                np.hypot(*(tr.project(ii, chain_eval(tr, x, c.m, ii)) - tr.px[ii]).T)
            )
            seg_air.append(is_air(ea, drag_roll.droll(tr, a_, b_)[0]))
        out.append(
            dict(
                x=x,
                m=c.m,
                free=free,
                seg_air=seg_air,
                err=float(np.sqrt(np.mean(np.sort(e**2)[: max(3, int(0.8 * len(e)))]))),
                ends=ends,
                rises=c.rises(x),
                flights=[(f['a'], f['b']) for f in cf],
                old=[f['th'] for f in cf],
            )
        )
        sb = tr.to_sb(nodes[:, :2])
        print(
            '%5d  %d flights  err %4.1f  air %s  nodes %s'
            % (
                tr.abs[cf[0]['a']],
                c.m,
                out[-1]['err'],
                ''.join('A' if q else 'g' for q in seg_air),
                '  '.join(
                    '(%.0f,%.0f%s)'
                    % (p[0], p[1], ' h%.2f' % (z / flight_model.R_CH) if fr_ else '')
                    for p, z, fr_ in zip(sb, nodes[:, 2], free)
                ),
            )
        )
    np.save(
        os.path.join(HERE, '%s_chains2.npy' % tag), np.array(out, dtype=object), allow_pickle=True
    )
    # per-frame state and position
    state = np.where(tr.has, 'ground', 'none').astype('<U8')
    xyz = np.full((n, 3), np.nan)
    g = np.array([tr.ground(i) if tr.has[i] else [np.nan, np.nan] for i in range(n)])
    xyz[:, :2] = np.where(np.isfinite(g), g, np.nan)
    xyz[tr.has, 2] = 0
    for c in out:
        nodes, ts, ks = unpack(c['x'], c['m'])
        for j in range(c['m']):
            if not c['seg_air'][j]:
                continue
            fr = np.arange(max(0, int(np.ceil(ts[j]))), min(n, int(np.floor(ts[j + 1])) + 1))
            xyz[fr] = chain_eval(tr, c['x'], c['m'], fr)
            state[fr] = 'air'
        for w, t, _ in c['ends']:  # inferred parts
            if not c['seg_air'][0 if w == 'take-off' else -1]:
                continue
            rng = (
                np.arange(max(0, int(np.ceil(t))), min(n, int(np.ceil(ts[0]))))
                if w == 'take-off'
                else np.arange(max(0, int(np.floor(ts[-1])) + 1), min(n, int(np.floor(t)) + 1))
            )
            state[rng] = 'air'
    sbx = np.full((n, 2), np.nan)
    m_ = np.isfinite(xyz[:, 0])
    sbx[m_] = tr.to_sb(xyz[m_, :2])
    np.savez(
        os.path.join(HERE, '%s_ball3d2.npz' % tag),
        abs=tr.abs,
        x=sbx[:, 0],
        y=sbx[:, 1],
        z=xyz[:, 2],
        state=state,
    )
    print(
        'chains %d, flights %d, lifted nodes %d of %d, air frames %d'
        % (
            len(out),
            sum(c['m'] for c in out),
            sum(c['free'].sum() for c in out),
            sum(c['m'] + 1 for c in out),
            (state == 'air').sum(),
        )
    )


if __name__ == '__main__':
    main()
