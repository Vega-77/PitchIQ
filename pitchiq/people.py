"""The people step: who each map dot is, from the look-led joiner.

process_match runs it on every match unless PIQ_LOOK_JOIN=0 (`map_table.look_join_on`). A half's map has tracks (`trk`), each a chain of the linker's
identities, and the stats sum per cluster of tracks. LOOK (`idlink.Half.group` with the re-ID look,
no shirt numbers) joins the linker's pieces into persons; a track can hold two persons, so the
track is cut where the person changes, and rule R-g (NEXT.md) then gives each stretch of track one
entry id. The four stages:

    make_look      the half's look file: crops of every piece, then one embedding each  (needs the
                   video and a GPU; the model path is a setting; only imported lazily, never run here)
    join_persons   LOOK at strictness 1.25 on the pieces and the look file: one person per piece.
                   No shirt number is read anywhere (asserted, see `join_persons`)
    dot_persons / cut_labels / entries_rg
                   plain arrays in, plain arrays out: the person of each map dot through the exact
                   dot -> piece link (`fragpieces.dot_pieces`), the cuts, and rule R-g
    build_half     all of it for one half, written whole-or-not-at-all with a stamp, so a result made
                   for another map, look file, model or setting is never taken for this one

    python -m pitchiq.people half <tag> [--model PATH | --look PATH] [--final] [--force]
    python -m pitchiq.people step <tag> [--model PATH | --look PATH] [--final] [--force]

`step` is the connected part (process_match's people step): `half`, then today's
clusters (for rule R-g's fill-in), the refusals (a frame in two places, a join nobody could have
run), the cuts, and the cut map `stats/map_people/<tag>.npz` with its entries; see `build_entries`.

Torch is imported only inside `make_look`. A half's map must have been made with PIQ_MAP_PIECES=1
(its pieces file carries the dot -> piece ids); an older map is refused, not guessed at.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from pitchiq._util import check_float32_ids
from pitchiq.experiments import fragpieces, idlink, ownreid
from pitchiq.map_table import PEOPLE_MAPS

COMMAND_LINE_HELD_OUT = {'wbt2'}  # held out for `python -m pitchiq.people half`, not for the step
PEOPLE_VERSION = 1  # of the result's layout and rules; part of the stamp

# The joiner: LOOK (the own re-ID look + detector look + place + last seen), no number cue and no
# number veto, strictness 1.25. PLAN2 section 3 / joinnonum run_nonum.py `LOOK@1.25`.
JOINER_SEED = 0  # idlink.Half.group's random pairs for the look and place scales (default_rng(0))
JOINER_VERSION = 1  # bump when idlink.Half / group change what they return for the same input
JOIN = {
    'thr': 1.25,
    'cues': ('feat', 'reid', 'place', 'last'),
    'w_reid': 1.0,
    'reid_cut': 0.1,
    'num_veto': None,
    'min_s': 5.0,
}
MIN_RUN_S = 2.0  # a person that holds a stretch of track for less than this is not a change (identity.MAX_BRIDGE_S)
BLINK_S = 1.0  # a dot with no person takes the nearest dot's person on its track within this (the map's blink_s)
RULE = 'R-g'
SWITCH = 'PIQ_LOOK_JOIN'  # =0 switches the step off (`map_table.look_join_on` decides)
MODEL_ENV = 'PIQ_LOOK_MODEL'  # the look model's weights; DEFAULT_MODEL when unset
DEFAULT_MODEL = idlink.DATA / 'models' / 'own1.pt'  # not in git (98.6 MB), not copied by any run
ENTRIES_VERSION = 2  # of the entries' layout and rules (refusals, cuts); part of the entries stamp
MAX_JOIN_SPEED_MS = (
    12.0  # a join must be runnable: metres a second (metrics.MAX_PLAUSIBLE_SPEED_MS)
)
JOIN_SLACK_M = 1.0  # ... less this much, for position noise (CUTSTATS 3: cut steps are 0.13 m)
WEAK_MIN_SEEN_S = 60.0  # a residual or un-personed entry is a player row only if seen this long
TEAMS_PER_TRACK = 3  # stats track id = trk * 3 + team (map_table.TEAMS_PER_TRACK)

NO_PERSON = -1
BASE = 10_000_000
ENTRY_CLUSTER = BASE  # + cluster id: a cluster none of whose stretches has a person stays one entry
ENTRY_RESIDUAL = (
    2 * BASE
)  # + cluster id: its unplaced stretches when it holds 2+ persons (or the fill-in is refused)
ENTRY_TRACK = 3 * BASE  # + track id: a stretch with no person and in no cluster
FILL_SHARED_FRAMES = 1  # a fill-in stretch sharing this many frames with its person's is refused
ENTRY_REFUSED = (
    4 * BASE
)  # + stretch number: a stretch its entry refused (shared frame, unrunnable join)
PLAYER_ROLES = 1  # dots of role 0 (player) and 1 (keeper)


# ------------------------------------------------------------------ pure functions


def track_ids(trk, team) -> np.ndarray:
    """The stats' track id of each dot: map track and team together (`HalfTable.track_ids`)."""
    return np.asarray(trk, np.int64) * TEAMS_PER_TRACK + np.asarray(team, np.int64)


def dot_persons(dot_piece, piece_person) -> np.ndarray:
    """The person of each map dot, through the exact link.

    `dot_piece`: per dot, the row of its piece (`fragpieces.dot_pieces`; -1 = none). `piece_person`:
    per piece, the joiner's person (-1 = not placed: seen under 5 s). Returns int64 per dot.

    A dot with no piece (a guess dot, a person seen on under 3 frames, a fade-out ghost) has no
    person here (-1), and so has a dot whose piece was not placed. Such dots are not dropped:
    `cut_labels` lends them the person of the nearest dot of the same track within `BLINK_S`, and
    what is still left follows the cluster fill-in of `entries_rg`. Position is never used."""
    dp = np.asarray(dot_piece, np.int64)
    pp = np.asarray(piece_person, np.int64)
    if len(dp) and (dp.min() < -1 or dp.max() >= len(pp)):
        raise ValueError(f'a dot piece id is outside the {len(pp)} pieces')
    out = np.full(len(dp), NO_PERSON, np.int64)
    has = dp >= 0
    out[has] = pp[dp[has]]
    return out


def _sorted(tid, f):
    """Order of the dots by track, then frame (stable)."""
    return np.lexsort((np.asarray(f), np.asarray(tid)))


def cut_labels(tid, f, person, fps, min_run_s=MIN_RUN_S, blink_s=BLINK_S) -> np.ndarray:
    """Where the person changes along a track, cut it: the label of each dot (-1 none), input order.

    On each track (dots in frame order), the dots that have a person form runs of one person. A run
    that lasts under `min_run_s` (first to last dot, inclusive) is not a change and is forgotten
    (`min_run_s` 0 or None keeps every run, which cuts at every change). A dot then takes the person
    of the nearest remaining placed dot of its track (by frame) when that is within `blink_s`, so a
    dot with no person of its own (no piece, unplaced piece, forgotten run) inside or beside a run
    stays with it; beyond `blink_s` of any placed dot it has no person (-1). The cuts are the
    places where the label of neighbouring dots on one track differs."""
    tid, f = np.asarray(tid, np.int64), np.asarray(f, np.int64)
    person = np.asarray(person, np.int64)
    o = np.lexsort((person, f, tid))  # two dots on one (track, frame): the person breaks the tie
    t, ff, p = tid[o], f[o], person[o]
    n = len(t)
    lab = np.full(n, NO_PERSON, np.int64)
    lim = blink_s * fps
    starts = np.flatnonzero(np.r_[True, t[1:] != t[:-1]]) if n else np.zeros(0, int)
    for a, b in zip(starts, np.r_[starts[1:], n]):
        pt = p[a:b]
        k = np.flatnonzero(pt >= 0)
        if not len(k):
            continue
        pk = pt[k]
        fr = ff[a:b]
        if min_run_s:
            ch = np.flatnonzero(np.diff(pk) != 0) + 1
            st = np.r_[0, ch]
            en = np.r_[ch, len(k)] - 1
            ext = (fr[k[en]] - fr[k[st]] + 1) / fps
            keep = np.zeros(len(k), bool)
            for s0, e0, x in zip(st, en, ext):
                if x >= min_run_s:
                    keep[s0 : e0 + 1] = True
            k, pk = k[keep], pk[keep]
            if not len(k):
                continue
        fk = fr[k]
        j = np.searchsorted(fk, fr)
        lo = np.clip(j - 1, 0, len(k) - 1)
        hi = np.clip(j, 0, len(k) - 1)
        dl = np.abs(fr - fk[lo])
        dr = np.abs(fk[hi] - fr)
        use = np.where(dl <= dr, lo, hi)
        dist = np.minimum(dl, dr)
        lab[a:b] = np.where(dist <= lim, pk[use], NO_PERSON)
    out = np.empty(n, np.int64)
    out[o] = lab
    return out


def entries_rg(tid, f, cluster, label, fps) -> tuple[np.ndarray, dict]:
    """Rule R-g on stretches: one entry id per stretch of track (a stretch = a maximal run of one
    label on one track); returns (entry per dot in input order, info).

    `tid`, `f`: per dot, its stats track and frame; `cluster`: per dot, today's 2 s cluster
    (`identity.merge_tracks`; -1 none); `label`: per dot, `cut_labels` (-1 none); `fps`.

    1. A stretch with a person is in that person's entry (the id is the person, < `BASE`). Persons
       are never merged with each other.
    2. A stretch with no person (so: dots with no piece that no person lent a label to, and every
       stretch the joiner left out) is looked up in its cluster C:
         - no cluster: its own entry `ENTRY_TRACK + tid`;
         - C has no stretch with a person: one entry `ENTRY_CLUSTER + C`, as today;
         - C has stretches of exactly one person P: the stretch joins P if it has P's team (the
           majority of tid % 3 over P's seconds) and shares fewer than 3 frames with P's stretches
           (the guard of R-g); otherwise it goes to `ENTRY_RESIDUAL + C`;
         - C has stretches of two or more persons: `ENTRY_RESIDUAL + C`.
    So every dot gets an entry, and a dot with no piece never makes a person.

    info: `stretch` (per dot, input order, numbered in track/frame order), and per stretch
    `stretch_entry`, `stretch_label`, `stretch_tid`, `stretch_dots`, plus `fill_joined`,
    `fill_kept` (stretches the guard let in / kept out)."""
    tid, f = np.asarray(tid, np.int64), np.asarray(f, np.int64)
    cl, lab = np.asarray(cluster, np.int64), np.asarray(label, np.int64)
    if len(lab) and lab.max() >= BASE:
        raise ValueError('a person id must be below BASE')
    if len(tid) and (tid.max() >= BASE or cl.max() >= BASE):
        raise ValueError(
            'a stats track id or a cluster id is not below BASE: entry ids would overlap'
        )
    o = _sorted(tid, f)
    t, ff, c, lb = tid[o], f[o], cl[o], lab[o]
    n = len(t)
    newp = np.ones(n, bool)
    newp[1:] = (t[1:] != t[:-1]) | (lb[1:] != lb[:-1])
    pid = np.cumsum(newp) - 1
    ps = np.flatnonzero(newp)
    pe = np.append(ps[1:], n)
    plab, ptid, pcl = lb[ps], t[ps], c[ps]
    psec = (pe - ps) / fps
    persons: dict[int, list[int]] = {}
    for i in np.flatnonzero(plab >= 0):
        persons.setdefault(int(plab[i]), []).append(int(i))
    pteam, pframes = {}, {}
    for q, v in persons.items():
        w: dict[int, float] = {}
        for i in v:
            k = int(ptid[i] % TEAMS_PER_TRACK)
            w[k] = w.get(k, 0.0) + psec[i]
        pteam[q] = max(w.items(), key=lambda kv: kv[1])[
            0
        ]  # first of equals, as Counter.most_common
        pframes[q] = np.unique(np.concatenate([ff[ps[i] : pe[i]] for i in v]))
    cper: dict[int, set[int]] = {}
    for i in np.flatnonzero((plab >= 0) & (pcl >= 0)):
        cper.setdefault(int(pcl[i]), set()).add(int(plab[i]))
    pent = np.zeros(len(ps), np.int64)
    joined = kept = 0
    for i in range(len(ps)):
        if plab[i] >= 0:
            pent[i] = plab[i]
            continue
        cc = int(pcl[i])
        if cc < 0:
            pent[i] = ENTRY_TRACK + int(ptid[i])
            continue
        P = cper.get(cc, set())
        if len(P) == 1:
            q = next(iter(P))
            fr = ff[ps[i] : pe[i]]
            bad = (ptid[i] % TEAMS_PER_TRACK) != pteam[q] or (
                len(np.intersect1d(fr, pframes[q], assume_unique=True)) >= FILL_SHARED_FRAMES
            )
            if bad:
                pent[i] = ENTRY_RESIDUAL + cc
                kept += 1
            else:
                pent[i] = q
                joined += 1
                pframes[q] = np.union1d(
                    pframes[q], fr
                )  # the next fill-in must not overlap this one
        elif len(P) == 0:
            pent[i] = ENTRY_CLUSTER + cc
        else:
            pent[i] = ENTRY_RESIDUAL + cc
    ent = np.empty(n, np.int64)
    ent[o] = pent[pid]
    st = np.empty(n, np.int64)
    st[o] = pid
    info = dict(
        stretch=st,
        stretch_entry=pent,
        stretch_label=plab,
        stretch_tid=ptid,
        stretch_dots=pe - ps,
        fill_joined=joined,
        fill_kept=kept,
    )
    return ent, info


def count_cuts(tid, f, entry) -> int:
    """How many times the entry changes between neighbouring dots of one track (the cuts)."""
    tid, f, entry = np.asarray(tid), np.asarray(f), np.asarray(entry)
    o = _sorted(tid, f)
    t, e = tid[o], entry[o]
    return int(((t[1:] == t[:-1]) & (e[1:] != e[:-1])).sum())


def refuse_conflicts(
    tid, f, x, y, entry, fps, max_speed=MAX_JOIN_SPEED_MS, slack=JOIN_SLACK_M
) -> tuple[np.ndarray, dict]:
    """Rules 3 and 4 of CUTSTATS section 6: one entry is never in two places, and a join must be runnable.

    `tid`, `f`, `x`, `y`: per dot, its stats track, frame and place in metres; `entry`: per dot,
    `entries_rg`'s. The stretches of one entry (a stretch = a run of one entry on one track) are
    taken longest first. A stretch joins the entry only if (3) it shares no frame with what the
    entry already holds, and (4) wherever the entry's dots, in time order, pass from one stretch to
    another, the distance less `slack` could be run at `max_speed` in the time between them. A
    stretch that fails either goes to an entry of its own (`ENTRY_REFUSED` + its number): it is
    kept, never dropped. An entry with one stretch is never tested.

    Returns (entry per dot, input order, info: `refused_frames` / `refused_speed` stretches and
    their seconds, `stretch_entry`)."""
    tid, f = np.asarray(tid, np.int64), np.asarray(f, np.int64)
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    entry = np.asarray(entry, np.int64)
    o = _sorted(tid, f)
    t, ff, xx, yy, e = tid[o], f[o], x[o], y[o], entry[o]
    n = len(t)
    newp = np.ones(n, bool)
    newp[1:] = (t[1:] != t[:-1]) | (e[1:] != e[:-1])
    ss = np.flatnonzero(newp)
    se = np.append(ss[1:], n)
    if len(ss) >= BASE:
        raise ValueError('as many stretches as BASE: refused-stretch entry ids would overlap')
    sent = e[ss].copy()
    info = dict(refused_frames=0, refused_speed=0, refused_frames_s=0.0, refused_speed_s=0.0)
    by_entry: dict[int, list[int]] = {}
    for s, en in enumerate(sent.tolist()):
        by_entry.setdefault(en, []).append(s)
    for en, group in by_entry.items():
        if len(group) < 2:
            continue
        group.sort(key=lambda s: (-(se[s] - ss[s]), ff[ss[s]]))
        a, b = ss[group[0]], se[group[0]]
        af, ax, ay, ap = ff[a:b], xx[a:b], yy[a:b], np.zeros(b - a, np.int64)
        for k, s in enumerate(group[1:], 1):
            a, b = ss[s], se[s]
            fs = ff[a:b]
            pos = np.minimum(np.searchsorted(af, fs), len(af) - 1)
            if (af[pos] == fs).any():
                why = 'frames'
            else:
                cf = np.concatenate([af, fs])
                order = np.argsort(cf, kind='stable')
                cx = np.concatenate([ax, xx[a:b]])[order]
                cy = np.concatenate([ay, yy[a:b]])[order]
                cp = np.concatenate([ap, np.full(b - a, k, np.int64)])[order]
                cf = cf[order]
                sw = np.flatnonzero(cp[1:] != cp[:-1])
                dist = np.hypot(cx[sw + 1] - cx[sw], cy[sw + 1] - cy[sw])
                gap = (cf[sw + 1] - cf[sw]) / fps
                if (dist - slack > max_speed * gap).any():
                    why = 'speed'
                else:
                    af, ax, ay, ap = cf, cx, cy, cp
                    continue
            sent[s] = ENTRY_REFUSED + s
            info[f'refused_{why}'] += 1
            info[f'refused_{why}_s'] += (b - a) / fps
    pent = np.repeat(sent, se - ss)
    out = np.empty(n, np.int64)
    out[o] = pent
    info['stretch_entry'] = sent
    return out, info


def piece_index(tid, f, entry) -> np.ndarray:
    """The cut piece of each dot (input order): 0 for the first stretch of its stats track, then one
    more for every change of entry along the track. A track never cut stays all 0."""
    tid, f, entry = np.asarray(tid, np.int64), np.asarray(f, np.int64), np.asarray(entry, np.int64)
    o = _sorted(tid, f)
    t, e = tid[o], entry[o]
    n = len(t)
    new = np.zeros(n, np.int64)
    new[1:] = (t[1:] == t[:-1]) & (e[1:] != e[:-1])
    c = np.cumsum(new)
    start = np.flatnonzero(np.r_[True, t[1:] != t[:-1]]) if n else np.zeros(0, int)
    base = np.repeat(c[start], np.diff(np.r_[start, n])) if n else c
    out = np.empty(n, np.int64)
    out[o] = c - base
    return out


def cut_tids(trk, team, piece, first_free=None) -> tuple[np.ndarray, np.ndarray]:
    """(new map track, new stats track) of each dot: piece 0 of a track keeps its id, and each
    later piece (a (track, piece) pair, taken in that order) takes the next unused number from
    `first_free` up, so the numbers stay as small as the half has tracks and pieces.

    `first_free` is above every track id of the whole map (default: above the largest `trk`).
    The team is untouched, so `tid % 3` (and so the table's team of the piece) never changes.
    Stops with `ValueError` when two pieces would share a number, or a stats number would pass
    what the frame rows hold exactly (`FLOAT32_EXACT_MAX`)."""
    trk, team, piece = (np.asarray(a, np.int64) for a in (trk, team, piece))
    if not len(trk):
        return trk.copy(), trk * TEAMS_PER_TRACK + team
    if piece.min() < 0:
        raise ValueError('a piece number is negative')
    top = int(trk.max())
    first_free = top + 1 if first_free is None else int(first_free)
    if first_free <= top:
        raise ValueError(f'new track numbers start at {first_free}, not above track {top}')
    new = trk.copy()
    later = piece > 0
    if later.any():
        pairs = np.stack([trk[later], piece[later]], axis=1)
        _, inverse = np.unique(pairs, axis=0, return_inverse=True)
        new[later] = first_free + inverse.reshape(-1)
    new_tid = new * TEAMS_PER_TRACK + team
    check_float32_ids(new_tid, "a cut piece's stats track id")
    triples = np.unique(np.stack([trk, team, piece], axis=1), axis=0)
    if len(triples) != len(np.unique(new_tid)):
        raise ValueError('two different (track, team, piece) would get the same stats track id')
    return new, new_tid


def make_entries(tid, f, x, y, trk, team, cluster, label, fps, first_free=None) -> dict:
    """Everything the people step does to a half's seen player dots, as arrays (input order).

    `tid` (= `track_ids(trk, team)`), `f`, `x`, `y`, `trk`, `team`, per dot; `cluster`: today's 2 s
    cluster (-1 none); `label`: `cut_labels`. Rule R-g (`entries_rg`), then the refusals
    (`refuse_conflicts`), then the cuts: a track becomes one piece per run of one entry (`cut_tids`
    numbers them from `first_free`). Returns `entry`, `piece`, `new_trk`, `new_tid` per dot,
    `entry_of_tid` ({new tid: entry}), `base_of_tid` ({new tid: the tid before the cut}), `weak` (the
    entries that are not a joiner person: listed as players only when seen `WEAK_MIN_SEEN_S`), and
    `info` (fill-in and refusal counts, cuts)."""
    ent0, info0 = entries_rg(tid, f, cluster, label, fps)
    ent, info1 = refuse_conflicts(tid, f, x, y, ent0, fps)
    piece = piece_index(tid, f, ent)
    new_trk, new_tid = cut_tids(trk, team, piece, first_free)
    uniq, first, inverse = np.unique(new_tid, return_index=True, return_inverse=True)
    inverse = inverse.reshape(-1)
    if (ent != ent[first][inverse]).any():
        raise ValueError('a cut piece holds more than one entry: two pieces share a number')
    entry_of_tid = dict(zip(uniq.tolist(), ent[first].tolist()))
    base_of_tid = dict(zip(uniq.tolist(), np.asarray(tid, np.int64)[first].tolist()))
    weak = sorted({e for e in entry_of_tid.values() if e >= BASE})
    info = dict(
        fill_joined=info0['fill_joined'],
        fill_kept=info0['fill_kept'],
        refused_frames=info1['refused_frames'],
        refused_speed=info1['refused_speed'],
        refused_frames_s=info1['refused_frames_s'],
        refused_speed_s=info1['refused_speed_s'],
        cuts=count_cuts(tid, f, ent),
        cuts_before_refusals=count_cuts(tid, f, ent0),
        entries=len(set(entry_of_tid.values())),
        pieces=len(entry_of_tid),
    )
    return dict(
        entry=ent,
        entry_before_refusals=ent0,
        piece=piece,
        new_trk=new_trk,
        new_tid=new_tid,
        entry_of_tid=entry_of_tid,
        base_of_tid=base_of_tid,
        weak=weak,
        info=info,
    )


# ------------------------------------------------------------------ stamps and files


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def frags_stamp(frags) -> str:
    """What names a half's pieces for the look: the arrays the crops and the embedding use."""
    h = hashlib.sha256()
    for k in ('win', 'pid', 'first', 'last', 'n_seen', 'off', 's_f', 's_box'):
        if k in frags:
            a = np.ascontiguousarray(np.asarray(frags[k]))
            h.update(f'{k}|{a.dtype}|{a.shape}|'.encode())
            h.update(a.tobytes())
    return h.hexdigest()


def settings_of(join=None) -> dict:
    """Everything that decides the result besides the three inputs, as plain data (it is hashed)."""
    j = dict(JOIN if join is None else join)
    j['cues'] = list(j['cues'])
    return dict(
        join=j,
        min_run_s=MIN_RUN_S,
        blink_s=BLINK_S,
        rule=RULE,
        numbers='none',
        version=PEOPLE_VERSION,
        joiner_seed=JOINER_SEED,
        joiner_version=JOINER_VERSION,
        fill_shared_frames=FILL_SHARED_FRAMES,
    )


def pieces_stamp(frags, dot_ids) -> str:
    """The pieces' own bytes (`frags_stamp`) and the dot -> piece ids: a half linked again with the
    same map arrays but other pieces or other ids is another input."""
    h = hashlib.sha256(frags_stamp(frags).encode())
    a = np.ascontiguousarray(np.asarray(dot_ids, np.int32))
    h.update(a.tobytes())
    return h.hexdigest()


def result_stamp(
    map_stamp: str, look_sha: str, model_sha: str, settings: dict, pieces: str = ''
) -> str:
    """The result's name: the map's stamp (`fragpieces.map_stamp`), the look file's hash, the model's
    hash, the pieces' (`pieces_stamp`) and the settings. Any one changing makes an older result stale."""
    body = dict(map=map_stamp, look=look_sha, model=model_sha, settings=settings, pieces=pieces)
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=list).encode()).hexdigest()


def atomic_savez(path, compress=False, **arrays) -> Path:
    """Whole or not at all: written to `<name>.part.npz` and renamed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + '.part.npz')
    try:
        (np.savez_compressed if compress else np.savez)(tmp, **arrays)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return path


def read_result(path, stamp: str) -> tuple[str, dict | str]:
    """('ok', arrays) when the file is there and carries `stamp`; else (state, why), never raises:
    'absent', 'stale' (another map, look, model or setting made it), 'bad' (does not open)."""
    path = Path(path)
    if not path.exists():
        return 'absent', f'{path} does not exist'
    try:
        with np.load(path) as z:
            have = str(z['stamp']) if 'stamp' in z.files else None
            arrays = {k: z[k] for k in z.files}
    except Exception as e:
        return 'bad', f'{path} does not open ({type(e).__name__}: {e})'
    if have != stamp:
        return 'stale', f'{path} was made for another map, look file, model or setting'
    return 'ok', arrays


# ------------------------------------------------------------------ the look step


@contextlib.contextmanager
def _patched(mod, **kw):
    """Set module attributes for the length of a call, then put them back."""
    old = {k: getattr(mod, k) for k in kw}
    for k, v in kw.items():
        setattr(mod, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(mod, k, v)


def look_path(work, tag, model) -> Path:
    return Path(work) / f'reid_{tag}_{Path(model).stem}.npz'


def _look_matches(path, fstamp, model_sha) -> bool:
    if not Path(path).exists():
        return False
    try:
        with np.load(path) as z:
            return (
                'frags_stamp' in z.files
                and str(z['frags_stamp']) == fstamp
                and str(z['model_sha256']) == model_sha
            )
    except Exception:
        return False


def make_look(tag, frags, work, model, final=False, min_s=None) -> Path:
    """The half's look file `<work>/reid_<tag>_<model name>.npz` (`frag`, `emb`, plus the stamps),
    reused when its stamps match these pieces and this model's bytes.

    Crops: `ownreid.crops` reads the video once, straight through, into `<work>` (reused when its
    sidecar stamp matches). Embedding: `ownreid`'s ResNet-50 with the weights at `model`, on the
    GPU (`ownreid._embed` uses CUDA). NOT run in BUILD2: no video, no GPU. Torch is imported here
    and nowhere else in this module."""
    idlink._guard(tag, final)
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    min_s = JOIN['min_s'] if min_s is None else min_s
    fstamp, msha = frags_stamp(frags), file_sha256(model)
    out = look_path(work, tag, model)
    if _look_matches(out, fstamp, msha):
        return out
    want = np.flatnonzero(frags['n_seen'] >= min_s * frags['fps'])
    if not len(want):  # no piece long enough (an empty half): nothing to look at, no video, no GPU
        return atomic_savez(
            out,
            frag=np.zeros(0, np.int64),
            emb=np.zeros((0, idlink.REID_DIM), np.float32),
            weights=Path(model).stem,
            frags_stamp=np.array(fstamp),
            model_sha256=np.array(msha),
        )
    side = work / f'crops_{tag}.stamp'
    have = (
        (work / f'crops_{tag}.npz').exists()
        and (work / f'crops_{tag}.bin').exists()
        and side.exists()
        and side.read_text() == fstamp
    )
    with _patched(ownreid, OUT=work, load_frags=lambda t: dict(frags)):
        if not have:
            ownreid.crops(tag, final)
            side.write_text(fstamp)
        import torch  # only here

        m = ownreid.net()
        m.load_state_dict(torch.load(model, map_location='cpu', weights_only=True))
        m = m.eval().cuda()
        C = ownreid.Crops(tag, groups=False)
        ids = np.array(
            [i for i in np.flatnonzero(frags['n_seen'] >= min_s * frags['fps']) if int(i) in C.of]
        )
        emb, _, _ = ownreid._embed(m, C, ids)
    return atomic_savez(
        out,
        frag=ids,
        emb=emb.astype(np.float32),
        weights=Path(model).stem,
        frags_stamp=np.array(fstamp),
        model_sha256=np.array(msha),
    )


# ------------------------------------------------------------------ the join step


def load_pieces(map_path, inputs=()) -> dict:
    """The half's pieces from the map's own pieces file (stamp-checked), as `frags_<tag>.npz`."""
    state, why = fragpieces.check(map_path, inputs)
    if state != 'ok':
        raise SystemExit(f'{map_path}: {state}: {why}')
    with np.load(fragpieces.pieces_path(map_path)) as z:
        return {k: z[k] for k in z.files if k not in fragpieces.NOT_FRAGS}


def join_persons(tag, frags, map_dir, look_file, work, join=None) -> np.ndarray:
    """LOOK at strictness 1.25 on the pieces `frags` and the look file: the person of each piece
    (-1: not placed, under 5 s), int32.

    No shirt number reaches the joiner: it is given an empty numbers file, the cues have no 'num',
    `num_veto` is None, and `idlink.Half.numP` must come out empty and no file named numbers_* may
    have been opened while it was built (AssertionError otherwise). `map_dir` holds `<tag>.npz`
    (the team shapes); `work` stands in for `idlink.OUT`, so nothing in the data folder's idlink
    is read or written. CPU only, one process."""
    kw = dict(JOIN if join is None else join)
    if 'num' in kw['cues'] or kw['num_veto'] is not None:
        raise ValueError('the people step joins without numbers: no num cue, no num veto')
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    empty = work / f'nonumbers_{tag}.npz'
    atomic_savez(
        empty,
        frag=np.zeros(0, int),
        frame=np.zeros(0, int),
        h=np.zeros(0),
        leg=np.zeros(0),
        dist=np.zeros((0, 3, 11), np.float32),
    )
    opened: list[str] = []
    real_load = np.load

    def spy(f, *a, **k):  # also: an NpzFile re-reads an array at every access and Half loops
        opened.append(str(f))
        z = real_load(f, *a, **k)
        return {kk: z[kk] for kk in z.files} if hasattr(z, 'files') else z

    thr = kw.pop('thr')
    min_s = kw.pop('min_s')
    np.load = spy
    try:
        with _patched(idlink, load_frags=lambda t: dict(frags), MAP=Path(map_dir), OUT=work):
            H = idlink.Half(tag, numbers_file=empty, reid_file=look_file)
    finally:
        np.load = real_load
    assert H.numP == {}, 'a number belief reached the joiner'
    assert not any(Path(p).name.startswith('numbers_') for p in opened), opened
    return np.asarray(H.group(thr=thr, min_s=min_s, **kw), np.int32)


# ------------------------------------------------------------------ one half


def build_half(tag, map_dir=None, work=None, model=None, look=None, final=False, force=False):
    """The people of one half, written to `<work>/people_<tag>.npz`; returns (state, path).

    Needs the map `<map_dir>/<tag>.npz` made with PIQ_MAP_PIECES=1 (pieces + dot ids). `look`: an
    existing look file to use as is; else `model` makes (or reuses) one (`make_look`). The file
    holds `person` (per piece), `dot_piece`, `dot_person` and `dot_label` (per map dot; -1 for
    dots that are not seen player dots) and `stamp`; a file with this run's stamp is kept
    ('ok', not redone) unless `force`. R-g needs today's clusters, which the connecting step has:
    it calls `entries_rg` with `dot_label`."""
    idlink._guard(tag, final)
    map_dir = Path(map_dir or idlink.MAP)
    work = Path(work or idlink.DATA / 'stats' / 'people' / tag)
    map_path = map_dir / f'{tag}.npz'
    state, ids = fragpieces.dot_pieces(map_path)
    if state != 'ok':
        raise SystemExit(f'{tag}: the exact dot -> piece link is not there: {state}: {ids}')
    with np.load(map_path) as m:
        mstamp = fragpieces.map_stamp(m)
        d = {k: m[k] for k in ('f', 'trk', 'team', 'role', 'seen')}
        fps = float(m['fps'])
    frags = load_pieces(map_path)
    if look is None:
        if model is None:
            raise SystemExit('give --look (an existing look file) or --model (the weights)')
        look = look_path(work, tag, model)
        if not _look_matches(look, frags_stamp(frags), file_sha256(model)):
            look = make_look(tag, frags, work, model, final)
    why = look_problem(look, frags)
    if why:
        raise SystemExit(f'{tag}: the look file does not fit these pieces: {why}')
    msha = file_sha256(model) if model else _recorded_model(look)
    pstamp = pieces_stamp(frags, ids)
    stamp = result_stamp(mstamp, file_sha256(look), msha, settings_of(), pstamp)
    out = work / f'people_{tag}.npz'
    if not force and read_result(out, stamp)[0] == 'ok':
        return 'ok', out
    t0 = time.time()
    person = join_persons(tag, frags, map_dir, look, work)
    dperson = dot_persons(ids, person)
    use = (d['seen'].astype(bool)) & (d['role'] <= PLAYER_ROLES)
    label = np.full(len(d['f']), NO_PERSON, np.int64)
    label[use] = cut_labels(
        track_ids(d['trk'][use], d['team'][use]), d['f'][use], dperson[use], fps
    )
    atomic_savez(
        out,
        person=person,
        dot_piece=ids,
        dot_person=dperson,
        dot_label=label,
        pieces_stamp=np.array(pstamp),
        stamp=np.array(stamp),
        people_version=PEOPLE_VERSION,
        settings=np.array(json.dumps(settings_of(), sort_keys=True)),
    )
    print(
        f'{tag}: {int((person >= 0).sum())} pieces placed in {time.time() - t0:.0f} s -> {out}',
        flush=True,
    )
    return 'done', out


def look_problem(look, frags, min_s=None) -> str | None:
    """Why a look file (`--look`) cannot belong to these pieces, or None. The joiner finds a piece's
    look by its index, so a file from another build would be read without complaint. A file with a
    `frags_stamp` must carry this half's; an older one without it (no stamp to compare) must at
    least name only rows that exist and every piece the joiner will ask for (seen `min_s`)."""
    min_s = JOIN['min_s'] if min_s is None else min_s
    with np.load(look) as z:
        have = str(z['frags_stamp']) if 'frags_stamp' in z.files else None
        rows = np.asarray(z['frag'], np.int64) if 'frag' in z.files else None
    if rows is None:
        return 'it has no `frag` rows'
    if have is not None:
        if have != frags_stamp(frags):
            return 'its pieces stamp is another build of the pieces'
        return None
    n = len(frags['pid'])
    if len(rows) and (rows.min() < 0 or rows.max() >= n):
        return f'it names pieces outside the {n} there are (another half or build)'
    need = np.flatnonzero(frags['n_seen'] >= min_s * float(frags['fps']))
    if not np.isin(need, rows).all():
        return 'it has no row for some piece the joiner needs (another build of the pieces)'
    return None


def _recorded_model(look) -> str:
    """The model hash a look file recorded, 'unknown' for one made before the people step."""
    with np.load(look) as z:
        return str(z['model_sha256']) if 'model_sha256' in z.files else 'unknown'


# ------------------------------------------------------------------ the connected step (PIQ_LOOK_JOIN)


def model_path() -> Path:
    """The look model's weights: $PIQ_LOOK_MODEL, else `DEFAULT_MODEL` (PitchIQ-data/models/own1.pt)."""
    return Path(os.environ.get(MODEL_ENV) or DEFAULT_MODEL)


def model_problem(path=None) -> str | None:
    """Why the look model cannot be used, in words for whoever starts the run; None when it can."""
    p = Path(path) if path else model_path()
    if not p.is_file():
        return (
            f'the player joiner (on by default) needs the look model, and {p} is not a file. '
            f'Put the weights (own1.pt) at {DEFAULT_MODEL}, or set {MODEL_ENV} to their path, '
            f'or run without the joiner: set {SWITCH}=0. Nothing was started.'
        )
    return None


def entries_settings() -> dict:
    """What decides the entries besides the three inputs of `settings_of`, as plain data."""
    from pitchiq.identity import team_veto_sightings

    return dict(
        entries_version=ENTRIES_VERSION,
        max_join_speed_ms=MAX_JOIN_SPEED_MS,
        join_slack_m=JOIN_SLACK_M,
        weak_min_seen_s=WEAK_MIN_SEEN_S,
        team_veto=team_veto_sightings(),
        **settings_of(),
    )


def entries_stamp(map_stamp: str, look_sha: str, model_sha: str, pieces: str = '') -> str:
    """The cut map's name: `result_stamp` over the entries' settings (so any rule change, a
    different team veto, map, look file or model makes an older cut map stale)."""
    return result_stamp(map_stamp, look_sha, model_sha, entries_settings(), pieces)


def derived_map(tag: str) -> Path:
    return PEOPLE_MAPS / f'{tag}.npz'


def step_key(tag: str, model=None, map_dir=None) -> dict:
    """What the people step for a half was made from, cheaply (file sizes and times, the model's
    hash, the settings), as plain JSON data: the run skips the step while it is unchanged, and the
    stats' key follows it so stats made under another one are never taken for these."""
    map_dir = Path(map_dir or idlink.MAP)
    mp = map_dir / f'{tag}.npz'
    pp = fragpieces.pieces_path(mp)
    st = lambda p: [p.stat().st_size, p.stat().st_mtime_ns] if p.exists() else None  # noqa: E731
    return dict(
        map=st(mp),
        pieces=st(pp),
        model=file_sha256(model or model_path()),
        settings=json.loads(json.dumps(entries_settings(), default=list)),
        cut_map=st(derived_map(tag)),
    )


def run_key(keys: dict) -> str:
    """One hash of the halves' step keys, for the stats key (`look_join`)."""
    return hashlib.sha256(json.dumps(keys, sort_keys=True).encode()).hexdigest()


def _today_clusters(tag, arrays, seen_player):
    """Today's 2 s clusters (`identity.merge_tracks`) of the half's map `arrays`, as the stats
    would make them: the cluster of each map dot (-1 none), only for `seen_player` dots. Built on a
    `HalfTable` with no ball and a stub calibration: the clusters read neither."""
    from types import SimpleNamespace

    from pitchiq.identity import cluster_of_track, merge_tracks, team_veto_sightings
    from pitchiq.map_table import PLAYER_COLS, HalfTable, half_kit_lab

    kit = half_kit_lab(arrays)
    half = HalfTable(
        tag,
        float(arrays['fps']),
        float(arrays['length_m']),
        float(arrays['width_m']),
        {k: arrays[k] for k in PLAYER_COLS},
        0,
        np.zeros(0),
        np.zeros(0),
        np.zeros(0, np.int8),
        kit,
    )
    table = half.frame_table(seen_only=True, calibration=SimpleNamespace())
    table.team_by_track, colours, _ = half.teams(table, None)
    is_player = half.participants(table).is_player
    clusters = merge_tracks(
        table, colours, is_player=is_player, confident_sightings=team_veto_sightings()
    )
    of = cluster_of_track(clusters)
    tids = half.track_ids()
    out = np.full(len(tids), -1, np.int64)
    out[seen_player] = [of.get(int(t), -1) for t in tids[seen_player]]
    return out


def build_entries(tag, map_dir=None, work=None, model=None, look=None, final=False, force=False):
    """The people step of one half: persons -> cuts -> entries -> the cut map. Returns (state, path).

    Writes `PEOPLE_MAPS/<tag>.npz`: the half's map with `trk` renumbered by the cuts (`cut_tids`;
    a map track's first piece keeps its id) and the entries (`entry_tid`, `entry_id`,
    `entry_weak_ids`, `entry_base_tid`, which `HalfTable.load` reads). `stats/map/<tag>.npz` is
    never touched. Whole or not at all; a file with this run's stamp is kept unless `force`.
    A map without the exact dot -> piece link, a missing model or look file and a failing look
    step stop it with a message (`SystemExit`): nothing falls back to today's clusters."""
    idlink._guard(tag, final)
    map_dir = Path(map_dir or idlink.MAP)
    work = Path(work or idlink.DATA / 'stats' / 'people' / tag)
    model = Path(model) if model else None
    if look is None:
        model = model or model_path()
        if why := model_problem(model):
            raise SystemExit(why)
    map_path = map_dir / f'{tag}.npz'
    state, path = build_half(tag, map_dir, work, model, look, final=final, force=force)
    with np.load(map_path) as m:
        mstamp = fragpieces.map_stamp(m)
    look_file = Path(look) if look else look_path(work, tag, model)
    msha = file_sha256(model) if model else _recorded_model(look_file)
    with np.load(path) as pz:
        pstamp = str(pz['pieces_stamp'])
    stamp = entries_stamp(mstamp, file_sha256(look_file), msha, pstamp)
    out = derived_map(tag)
    if not force and out.exists():
        try:
            with np.load(out) as z:
                if 'stamp' in z.files and str(z['stamp']) == stamp:
                    return 'ok', out
        except Exception:
            pass  # a bad file is made again
    t0 = time.time()
    with np.load(map_path) as m:
        arrays = {k: m[k] for k in m.files}
    with np.load(path) as pz:
        label = pz['dot_label']
    seen_player = arrays['seen'].astype(bool) & (arrays['role'] <= PLAYER_ROLES)
    cluster = _today_clusters(tag, arrays, seen_player)
    u = np.flatnonzero(seen_player)
    fps = float(arrays['fps'])
    tid = track_ids(arrays['trk'][u], arrays['team'][u])
    ent = make_entries(
        tid,
        arrays['f'][u],
        arrays['x'][u],
        arrays['y'][u],
        arrays['trk'][u],
        arrays['team'][u],
        cluster[u],
        label[u],
        fps,
        first_free=int(arrays['trk'].max()) + 1,
    )
    trk = arrays['trk'].copy()
    if len(u) and ent['new_trk'].max() > np.iinfo(trk.dtype).max:
        raise ValueError(f"a cut track number does not fit the map's {trk.dtype} track column")
    trk[u] = ent['new_trk'].astype(trk.dtype)
    arrays['trk'] = trk
    et = np.array(sorted(ent['entry_of_tid']), np.int64)
    arrays.update(
        entry_tid=et,
        entry_id=np.array([ent['entry_of_tid'][int(k)] for k in et], np.int64),
        entry_weak_ids=np.array(ent['weak'], np.int64),
        entry_base_tid=np.array([ent['base_of_tid'][int(k)] for k in et], np.int64),
        stamp=np.array(stamp),
        source_map_stamp=np.array(mstamp),
        entries_info=np.array(json.dumps(ent['info'], sort_keys=True)),
    )
    atomic_savez(out, compress=True, **arrays)
    (work / f'entries_{tag}.json').write_text(
        json.dumps(dict(stamp=stamp, info=ent['info']), sort_keys=True, indent=1), encoding='utf-8'
    )
    print(
        f'{tag}: {ent["info"]["entries"]} entries from {ent["info"]["pieces"]} pieces, '
        f'{ent["info"]["cuts"]} cuts, refused {ent["info"]["refused_frames"]} (frames) + '
        f'{ent["info"]["refused_speed"]} (speed) in {time.time() - t0:.0f} s -> {out}',
        flush=True,
    )
    return 'done', out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog='python -m pitchiq.people', description=__doc__.split('\n')[0])
    sub = p.add_subparsers(dest='cmd', required=True)
    h = sub.add_parser('half', help="a half's people: look, join, dot persons, cuts")
    h.add_argument('tag')
    h.add_argument('--model', help="the look model's weights (.pt); makes or reuses the look file")
    h.add_argument('--look', help='an existing look file (reid_<tag>_<name>.npz) to use as is')
    h.add_argument('--map-dir', help='folder of <tag>.npz (default stats/map)')
    h.add_argument('--work', help='folder for crops, look file and the result')
    h.add_argument('--final', action='store_true', help='allow a held-out half')
    h.add_argument('--force', action='store_true', help='redo a result whose stamp matches')
    s = sub.add_parser('step', help='the connected step: persons, entries, cut map')
    s.add_argument('tag')
    s.add_argument('--model', help=f'the look model (default ${MODEL_ENV} or {DEFAULT_MODEL})')
    s.add_argument('--look', help='an existing look file to use as is')
    s.add_argument('--map-dir', help='folder of <tag>.npz (default stats/map)')
    s.add_argument('--work', help='folder for crops, look file and the result')
    s.add_argument('--final', action='store_true', help='allow a held-out half')
    s.add_argument('--force', action='store_true', help='redo a result whose stamp matches')
    return p


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    if a.cmd == 'step':
        state, path = build_entries(
            a.tag, a.map_dir, a.work, a.model, a.look, final=a.final, force=a.force
        )
        print(f'{a.tag}: people step {state}: {path}', flush=True)
        return 0
    if a.tag in COMMAND_LINE_HELD_OUT and not a.final:
        # `half` is the by-hand tool that can open a half's results; wbt2 is held out for it.
        # `step` (which process_match runs for a normal run of that game) is not guarded here.
        raise SystemExit(f'{a.tag} is held out: pass --final to make its people by hand')
    state, path = build_half(
        a.tag, a.map_dir, a.work, a.model, a.look, final=a.final, force=a.force
    )
    print(f'{a.tag}: people {state}: {path}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
