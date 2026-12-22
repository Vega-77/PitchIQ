"""Whole-half joining by location (step 4.3, the owner's rule of 2026-12-21). Opt-in; nothing
in a run uses it.

    python -m pitchiq.experiments.idloc <tag> [--model own1] [--final]
        the own-look joiner with location filling in after; writes people_loc_<tag>.npz

    Q = Loc(idlink.Half(tag, reid_file=...)); P = pairs(Q)
    stretch, _ = rounds(Q, P, look='reid')     # location with number and look checks
    person = Q.H.group(start=stretch, ...)     # location first, the joiner after
    person, _ = fill(Q, person, stretch)       # or: the joiner first, location after

Verdict on wb1 (PitchIQ-data/s4-3/ownreid/RESULT.md): location is right when a break is under
2 s, and its clear joins are very clean, but too few to hold a player over a half. At 2-10 s
with a teammate within 3 m it finds the right piece 26% of the time, and past 10 s 28-37%.
Starting the joiner from location made it worse; `fill` after the joiner is safe but small.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from pitchiq.experiments import idlink as L

TAU = 1.0  # carried speed (relative to the team) dies out with this time constant (s)
PULL_S = 15.0  # past this gap the recent place in the shape says more than the last place
NEAR_M = 15.0  # teammates' moves count less with distance


class Loc:
    """Where each piece of a half is at any moment, and where a player who went out of sight
    should be: last place, last speed dying out, and how the visible teammates moved."""

    def __init__(self, H: L.Half):
        self.H, F = H, H.F
        self.fps, self.off = H.fps, F['off']
        self.f = F['s_f']
        self.xy = np.stack([F['s_x'], F['s_y']], 1).astype(np.float64)
        self.first, self.last, self.team = F['first'], F['last'], F['team']
        self.role = F['role']
        self.C, self.sign = L.team_shape(H.tag, F)
        self.mates = {}
        for t in (0, 1):
            k = H.ids[(self.team[H.ids] == t) & (self.role[H.ids] == 0)]
            self.mates[t] = k[np.argsort(self.first[k])]

    def at(self, i, t):
        """Piece i's place at frame t (held at its ends)."""
        s = slice(self.off[i], self.off[i + 1])
        f = self.f[s]
        return np.array([np.interp(t, f, self.xy[s, k]) for k in (0, 1)])

    def alive(self, team, t, skip=()):
        k = self.mates[team]
        k = k[(self.first[k] <= t) & (self.last[k] >= t)]
        return k[~np.isin(k, skip)]

    def shift(self, team, t0, t1, p, skip=()):
        """How far the team moved between two frames, near place p: teammates in view across
        both frames, weighted by nearness; the visible team's centre when under 3 are."""
        k = self.alive(team, t0, skip)
        k = k[self.last[k] >= t1]
        if len(k) >= 3:
            a = np.array([self.at(i, t0) for i in k])
            b = np.array([self.at(i, t1) for i in k])
            w = np.exp(-np.linalg.norm(a - p, axis=1) / NEAR_M)
            return ((b - a) * w[:, None]).sum(0) / w.sum(), len(k)
        n = len(self.C) - 1
        d = self.C[min(t1, n), team] - self.C[min(t0, n), team]
        return (d if np.isfinite(d).all() else np.zeros(2)), len(k)

    def guess(self, i, t1, place=None):
        """Where the player of piece i should be at frame t1, after the piece ended: last place,
        moved as the teammates around them moved, plus their own speed dying out. Over long gaps
        it leans to `place`, their recent place relative to the team's centre, facing the attack (as Half.place)."""
        t0, tm = int(self.last[i]), int(self.team[i])
        g = max(t1 - t0, 0) / self.fps
        a = self.at(i, t0)
        s, _ = self.shift(tm, t0, t1, a, (i,))
        b = max(int(self.first[i]), t0 - int(self.fps))
        u = np.zeros(2)
        if t0 - b >= 0.3 * self.fps:
            vt, _ = self.shift(tm, b, t0, a, (i,))
            u = (a - self.at(i, b) - vt) / ((t0 - b) / self.fps)
        p = a + s + u * TAU * (1 - np.exp(-g / TAU))
        c = self.C[min(t1, len(self.C) - 1), tm]
        if place is not None and np.isfinite(place).all() and np.isfinite(c).all():
            w = g**2 / (g**2 + PULL_S**2)
            p = (1 - w) * p + w * (c + self.sign[tm] * place)
        return p


def miss_scale(g):
    """Usual miss (m) of `Loc.guess` after g seconds (median, cuts inside long pieces)."""
    return np.interp(g, [0, 0.3, 1, 2, 5, 10, 20, 40], [0.4, 0.5, 1.1, 2.0, 3.8, 5.5, 7.5, 9.5])


def pairs(Q, max_s=30.0, overlap=10, pull=True):
    """Every (piece that ended, piece that started) pair of one team within `max_s`, with the
    gap and how far the start is from where the ended piece's player should be."""
    out = []
    for tm in (0, 1):
        k = Q.mates[tm]
        fs = Q.first[k]
        for a in k:
            t0 = int(Q.last[a])
            lo, hi = np.searchsorted(fs, [t0 - overlap, t0 + int(max_s * Q.fps) + 1])
            for b in k[lo:hi]:
                if b == a or Q.last[b] <= t0:
                    continue
                t1 = int(Q.first[b])
                t = max(t1, t0)
                p = Q.guess(a, t, Q.H.place[a] if pull else None)
                out.append((a, b, (t - t0) / Q.fps, np.linalg.norm(Q.at(b, t) - p)))
    P = np.array(out)
    return P[:, 0].astype(int), P[:, 1].astype(int), P[:, 2], P[:, 3]


def cuts(H, share, overlap=10, min_s=2.0):
    """Per team, the look distance that `share` of certain strangers (pieces on screen
    together) come closer than, for the detector look and the re-ID fingerprint."""
    F, out = H.F, {}
    for name, V in (('feat', F['feat']), ('reid', H.reid)):
        for t in (0, 1):
            g = [i for i in H.ids if F['team'][i] == t and F['role'][i] == 0]
            g = [i for i in g if F['n_seen'][i] >= min_s * H.fps and np.isfinite(V[i]).all()]
            if len(g) < 20:
                continue
            E = V[g] / np.linalg.norm(V[g], axis=1, keepdims=True)
            a, b = F['first'][g], F['last'][g]
            both = np.minimum(b[:, None], b[None]) - np.maximum(a[:, None], a[None]) > overlap
            out[name, t] = float(np.quantile((1 - E @ E.T)[np.triu(both, 1)], share))
    return out


def location_cost(g, miss):
    """-log likelihood of a miss after g seconds: heavy-tailed (2-D Student, 3 d.o.f., which
    fits both the median and the 90% miss) and, before that, short breaks likelier than long."""
    s = miss_scale(g) / 1.33
    return 2.5 * np.log1p(miss**2 / (3 * s**2)) + 2 * np.log(s) + np.log(2 * np.pi) + np.log1p(g)


def chains(
    Q,
    P,
    join_s=5.0,
    clear=3.0,
    open_cost=7.0,
    look=None,
    share=0.05,
    settle=None,
    num_veto=(0.5, 1.0),
    span_s=20.0,
):
    """Join by location. All of a team's open ends are matched to all its starts together, one
    start per end, at the least total `location_cost`; leaving one open costs `open_cost`. A
    match is kept when its gap is at most `join_s` and it is clear: without it, the best the
    whole team can do nearby (`span_s`) is worse by at least `clear` (3 = 20 to 1).

    Checks: `look` ('feat' or 'reid') blocks a join whose looks are further apart than the
    `share` cut of certain strangers; `num_veto` blocks two confident different numbers.
    `settle`: a match less clear than `clear` but at least this clear is kept when the look
    passes it and fails every other choice of either side. Returns group per piece (-1 none),
    the joins as (end, start, clearness), and counts of what was turned down."""
    from scipy.optimize import linear_sum_assignment

    H, F = Q.H, Q.H.F
    a, b, g, miss = P
    n = len(F['win'])
    cost = location_cost(g, miss) - open_cost
    V = {'feat': F['feat'], 'reid': H.reid}.get(look)
    cut = cuts(H, share) if look else {}

    def gap(x, y):
        d = 1 - V[x] @ V[y] / (np.linalg.norm(V[x]) * np.linalg.norm(V[y]))
        return d / cut[look, int(F['team'][x])]

    def solve(es, c):
        ra, ia = np.unique(a[es], return_inverse=True)
        rb, ib = np.unique(b[es], return_inverse=True)
        M = np.zeros((len(ra), len(rb)))
        M[ia, ib] = c
        r, k = linear_sum_assignment(M)
        return M, r, k, ia, ib

    ok = np.flatnonzero(cost < 0)
    ok = ok[np.argsort(Q.last[a[ok]], kind='stable')]
    match = []
    w = span_s * Q.fps
    for tm in (0, 1):
        et = ok[F['team'][a[ok]] == tm]
        when = Q.last[a[et]]
        M, r, k, ia, ib = solve(et, cost[et])
        pick = np.full(len(M), -1)
        pick[r] = k
        for e in et[pick[ia] == ib]:
            t = Q.last[a[e]]
            lo, hi = np.searchsorted(when, [t - w, t + w + 1])
            es = et[lo:hi]
            M0, r0, k0, _, _ = solve(es, cost[es])
            c = np.where(es == e, 0.0, cost[es])
            M1, r1, k1, _, _ = solve(es, c)
            match.append((int(e), float(M1[r1, k1].sum() - M0[r0, k0].sum())))
    by_a, by_b = {}, {}
    for e in ok:
        by_a.setdefault(a[e], []).append(e)
        by_b.setdefault(b[e], []).append(e)
    joins, why = [], {'gap': 0, 'unclear': 0, 'number': 0, 'look': 0, 'settled': 0}
    for e, m in sorted(match, key=lambda q: -q[1]):
        x, y = int(a[e]), int(b[e])
        if g[e] > join_s:
            why['gap'] += 1
            continue
        d = gap(x, y) if look else np.nan
        if m < clear:
            if settle is None or m < settle or not d <= 1:
                why['unclear'] += 1
                continue
            others = [o for o in by_a[x] + by_b[y] if o != e and cost[o] < cost[e] + clear]
            if not all(gap(int(a[o]), int(b[o])) > 1 for o in others):
                why['unclear'] += 1
                continue
            why['settled'] += 1
        if look and np.isfinite(d) and d > 1:
            why['look'] += 1
            continue
        joins.append((x, y, m))
    # surest first; a chain never holds two confident numbers
    head = np.arange(n)
    num = {i: v for i, v in H.numP.items()}

    def top(i):
        if i not in num or num[i][1] < num_veto[1]:
            return None
        p = L._belief_pooled(dict(num=num[i][0], nw=num[i][1]))
        return int(p.argmax()) if p.max() >= num_veto[0] else None

    def root(i):
        while head[i] != i:
            i = head[i]
        return i

    kept = []
    for x, y, m in joins:
        i, j = root(x), root(y)
        if num_veto:
            u, v = top(i), top(j)
            if u is not None and v is not None and u != v:
                why['number'] += 1
                continue
        head[j] = i
        kept.append((x, y, m))
        if j in num:
            q = num.get(i, (0.0, 0.0))
            num[i] = (q[0] + num[j][0], q[1] + num[j][1])
    r = np.array([root(i) for i in range(n)])
    size = np.bincount(r, minlength=n)
    return np.where(size[r] > 1, r, -1), kept, why


def rounds(
    Q,
    P,
    gaps=(2.0, 10.0, 60.0, 180.0),
    clear=2.0,
    open_cost=8.0,
    look=None,
    number=True,
    share=0.1,
    look_w=1.0,
    recent_s=300.0,
    span_s=30.0,
):
    """Whole-team matching in rounds of growing gap. Round one is `chains` (location only up to
    `gaps[0]`); after it every chain is one player's stretch, and the open ends and starts of
    all stretches of a team are matched together again, up to the next gap. Evidence for a pair:
      place   the moment's location cost while the gap is short, and past ~10 s the player's
              place in the shape over the last (next) `recent_s` against their teammates' spread;
      look    how much likelier the look distance is for one player than for two teammates;
      number  the shirt-number likelihood ratio.
    Look and number scales need no names: same = the clear location joins of round one,
    different = teammates on screen together. The look also blocks past the `share` cut."""
    H, F, fps = Q.H, Q.H.F, Q.fps
    n = len(F['win'])
    st, kept, _ = chains(Q, P, gaps[0], clear, open_cost, look=look, share=share)
    V = {'feat': F['feat'], 'reid': H.reid}.get(look)
    cut = cuts(H, share) if look else {}
    stats = [len(kept)]
    seen = F['n_seen'].astype(np.float64)
    big = seen >= 5 * fps
    outfield = np.zeros(n, bool)
    outfield[np.concatenate([Q.mates[0], Q.mates[1]])] = True

    def fit(same, diff):
        """Log ratio of two normals fitted to log distances, kept within +-4."""
        a, b = np.log(np.maximum(same, 1e-4)), np.log(np.maximum(diff, 1e-4))
        ma, sa, mb, sb = a.mean(), a.std(), b.mean(), b.std()

        def llr(d):
            d = np.log(np.maximum(d, 1e-4))
            v = -((d - ma) ** 2) / (2 * sa**2) + (d - mb) ** 2 / (2 * sb**2) + np.log(sb / sa)
            return np.clip(
                np.where(d < ma, np.maximum(v, 0), np.where(d > mb, np.minimum(v, 0), v)), -4, 4
            )

        return llr

    def ldist(x, y):
        return 1 - x @ y / (np.linalg.norm(x) * np.linalg.norm(y))

    pos = [(x, y) for x, y, _ in kept if big[x] and big[y]]
    neg = []
    for t in (0, 1):
        k = Q.mates[t][big[Q.mates[t]]]
        for i in k:
            m = k[(Q.first[k] > Q.first[i]) & (Q.first[k] < Q.last[i] - 2 * fps)]
            neg += [(int(i), int(j)) for j in m]
    pl = H.place
    place_llr = fit(
        np.array([np.linalg.norm(pl[x] - pl[y]) for x, y in pos if np.isfinite(pl[[x, y]]).all()]),
        np.array([np.linalg.norm(pl[x] - pl[y]) for x, y in neg if np.isfinite(pl[[x, y]]).all()]),
    )
    look_llr = None
    if look:
        ok = np.isfinite(V).all(1)
        look_llr = fit(
            np.array([ldist(V[x], V[y]) for x, y in pos if ok[x] and ok[y]]),
            np.array([ldist(V[x], V[y]) for x, y in neg if ok[x] and ok[y]]),
        )

    def solve(M):
        from scipy.optimize import linear_sum_assignment

        r, k = linear_sum_assignment(M)
        return r, k, M[r, k].sum()

    for gmax in gaps[1:]:
        head = {}
        for i in np.flatnonzero(outfield):
            head.setdefault(int(st[i]) if st[i] >= 0 else -1 - int(i), []).append(int(i))
        units = []
        for u, m in head.items():
            m = sorted(m, key=lambda i: F['first'][i])
            if seen[m].sum() < 2 * fps:
                continue
            units.append(m)
        joined = 0
        for tm in (0, 1):
            U = [m for m in units if F['team'][m[0]] == tm]
            first = np.array([F['first'][m[0]] for m in U])
            last = np.array([max(F['last'][m]) for m in U])
            tail, headp, vs, nums = [], [], [], []
            for m, a, b in zip(U, first, last):
                m = np.array(m)
                g = m[np.isfinite(pl[m]).all(1)]
                e = g[F['last'][g] >= b - recent_s * fps]
                s = g[F['first'][g] <= a + recent_s * fps]
                tail.append(np.average(pl[e], 0, seen[e]) if len(e) else np.full(2, np.nan))
                headp.append(np.average(pl[s], 0, seen[s]) if len(s) else np.full(2, np.nan))
                if look:
                    g = m[np.isfinite(V[m]).all(1)]
                    vs.append((V[g] * seen[g, None]).sum(0) if len(g) else None)
                q = [H.numP[i] for i in m if i in H.numP]
                q = dict(num=sum(x[0] for x in q), nw=sum(x[1] for x in q)) if q else None
                nums.append(L._belief_pooled(q) if q else None)
            ends, starts, cost = [], [], []
            for x in range(len(U)):
                e = U[x][int(np.argmax(F['last'][U[x]]))]
                for y in np.flatnonzero((first >= last[x] - 10) & (first <= last[x] + gmax * fps)):
                    if y == x or last[y] <= last[x]:
                        continue
                    t = max(int(first[y]), int(last[x]))
                    g = (t - last[x]) / fps
                    c = 0.0
                    if g <= 30:
                        miss = np.linalg.norm(Q.at(U[y][0], t) - Q.guess(e, t, tail[x]))
                        c = float(location_cost(g, miss)) - open_cost
                    if g > 10 and np.isfinite(tail[x]).all() and np.isfinite(headp[y]).all():
                        w = min((g - 10) / 20, 1.0)
                        p = -float(place_llr(np.linalg.norm(tail[x] - headp[y]))) - 1.0
                        c = (1 - w) * c + w * p
                    if look and vs[x] is not None and vs[y] is not None:
                        d = ldist(vs[x], vs[y])
                        if d > cut[look, tm]:
                            continue
                        c -= look_w * float(look_llr(d))
                    if number and nums[x] is not None and nums[y] is not None:
                        p, q = nums[x], nums[y]
                        if min(p.max(), q.max()) >= 0.5 and p.argmax() != q.argmax():
                            continue
                        c -= float(np.clip(np.log(100 * (p @ q)), -3, 3))
                    if c < 0:
                        ends.append(x)
                        starts.append(y)
                        cost.append(c)
            if not cost:
                continue
            ends, starts, cost = np.array(ends), np.array(starts), np.array(cost)
            M = np.zeros((len(U), len(U)))
            M[ends, starts] = cost
            r, k, _ = solve(M)
            for x, y in zip(r, k):
                if M[x, y] >= 0:
                    continue
                w = (span_s + gmax) * fps
                near = np.abs(last[ends] - last[x]) <= w
                ra, ia = np.unique(ends[near], return_inverse=True)
                rb, ib = np.unique(starts[near], return_inverse=True)
                S = np.zeros((len(ra), len(rb)))
                S[ia, ib] = cost[near]
                base = solve(S)[2]
                S[np.searchsorted(ra, x), np.searchsorted(rb, y)] = 0.0
                if solve(S)[2] - base < clear:
                    continue
                a, b = U[x][0], U[y][0]
                ia_, ib_ = (int(st[a]) if st[a] >= 0 else a), (int(st[b]) if st[b] >= 0 else b)
                st[[a, b]] = ia_
                st[st == ib_] = ia_
                joined += 1
        stats.append(joined)
    return st, stats


def fill(Q, person, stretch, merge=True, overlap=10, num_veto=(0.5, 1.0)):
    """Location after the joiner: along each stretch (`chains` / `rounds`), a piece in no person
    takes its neighbour's, and with `merge` two people that meet become one, unless they are
    ever in view together or hold two confident different numbers."""
    F, H = Q.H.F, Q.H
    person = person.copy()
    nxt = int(person.max()) + 1

    def clash(p, q):
        a, b = np.flatnonzero(person == p), np.flatnonzero(person == q)
        lo = np.maximum(F['first'][a][:, None], F['first'][b][None])
        if (np.minimum(F['last'][a][:, None], F['last'][b][None]) - lo > overlap).any():
            return True
        top = []
        for m in (a, b):
            v = [H.numP[i] for i in m if i in H.numP]
            w = sum(x[1] for x in v)
            if w < num_veto[1]:
                return False
            p_ = L._belief_pooled(dict(num=sum(x[0] for x in v), nw=w))
            top.append(p_.argmax() if p_.max() >= num_veto[0] else -1)
        return -1 not in top and top[0] != top[1]

    n = {'added': 0, 'merged': 0, 'blocked': 0}
    for s in np.unique(stretch[stretch >= 0]):
        m = np.flatnonzero(stretch == s)
        m = m[np.argsort(F['first'][m], kind='stable')]
        for i in m[person[m] < 0]:
            person[i] = nxt
            nxt += 1
        for x, y in zip(m, m[1:]):
            p, q = person[x], person[y]
            if p == q:
                continue
            small = min((person == p).sum(), (person == q).sum()) == 1
            if (not small and not merge) or clash(p, q):
                n['blocked'] += 1
                continue
            person[person == q] = p
            n['added' if small else 'merged'] += 1
    return person, n


def join(tag, model='own1', final=False):
    """The best version on wb1: look, place and number join, then location fills in."""
    from pitchiq.experiments.ownreid import OUT

    L._guard(tag, final)
    H = L.Half(tag, reid_file=OUT / f'reid_{tag}_{model}.npz')
    Q = Loc(H)
    stretch, _ = rounds(Q, pairs(Q), gaps=(2.0, 10.0), clear=3.0)
    cues = ('feat', 'place', 'num', 'last', 'reid')
    person = H.group(cues=cues, w_reid=1.0, reid_cut=0.1, num_veto=(0.5, 1.0))
    person, n = fill(Q, person, stretch, merge=False)
    L.score(H, person, 'own look, then location')
    out = OUT / f'people_loc_{tag}.npz'
    np.savez_compressed(out, person=person, win=H.F['win'], pid=H.F['pid'])
    print(f'{n} -> {out}')
    return person


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog='python -m pitchiq.experiments.idloc', description=__doc__.split('\n\n')[0]
    )
    ap.add_argument('tag', help='the half, such as wb1')
    ap.add_argument('--model', default='own1', help='the own look model (ownreid.py)')
    ap.add_argument('--final', action='store_true', help='allow a held-out half, once')
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    join(a.tag, a.model, a.final)
    return 0


if __name__ == '__main__':
    sys.exit(main())
