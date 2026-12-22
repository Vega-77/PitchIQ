"""The people step, first part: who each map dot is, from the look-led joiner (BUILD2, 2026-12-22).

Nothing calls this module yet. A half's map has tracks (`trk`), each a chain of the linker's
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

from pitchiq.experiments import fragpieces, idlink, ownreid

PEOPLE_VERSION = 1  # of the result's layout and rules; part of the stamp

# The joiner: LOOK (the own re-ID look + detector look + place + last seen), no number cue and no
# number veto, strictness 1.25. PLAN2 section 3 / joinnonum run_nonum.py `LOOK@1.25`.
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
TEAMS_PER_TRACK = 3  # stats track id = trk * 3 + team (map_table.TEAMS_PER_TRACK)

NO_PERSON = -1
BASE = 10_000_000
ENTRY_CLUSTER = BASE  # + cluster id: a cluster none of whose stretches has a person stays one entry
ENTRY_RESIDUAL = (
    2 * BASE
)  # + cluster id: its unplaced stretches when it holds 2+ persons (or the fill-in is refused)
ENTRY_TRACK = 3 * BASE  # + track id: a stretch with no person and in no cluster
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
    o = _sorted(tid, f)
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
                len(np.intersect1d(fr, pframes[q], assume_unique=True)) >= 3
            )
            if bad:
                pent[i] = ENTRY_RESIDUAL + cc
                kept += 1
            else:
                pent[i] = q
                joined += 1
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
    )


def result_stamp(map_stamp: str, look_sha: str, model_sha: str, settings: dict) -> str:
    """The result's name: the map's stamp (`fragpieces.map_stamp`), the look file's hash, the model's
    hash and the settings. Any one changing makes an older result stale."""
    body = dict(map=map_stamp, look=look_sha, model=model_sha, settings=settings)
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=list).encode()).hexdigest()


def atomic_savez(path, **arrays) -> Path:
    """Whole or not at all: written to `<name>.part.npz` and renamed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + '.part.npz')
    try:
        np.savez(tmp, **arrays)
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
    msha = file_sha256(model) if model else _recorded_model(look)
    stamp = result_stamp(mstamp, file_sha256(look), msha, settings_of())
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
        stamp=np.array(stamp),
        people_version=PEOPLE_VERSION,
        settings=np.array(json.dumps(settings_of(), sort_keys=True)),
    )
    print(
        f'{tag}: {int((person >= 0).sum())} pieces placed in {time.time() - t0:.0f} s -> {out}',
        flush=True,
    )
    return 'done', out


def _recorded_model(look) -> str:
    """The model hash a look file recorded, 'unknown' for one made before the people step."""
    with np.load(look) as z:
        return str(z['model_sha256']) if 'model_sha256' in z.files else 'unknown'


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
    return p


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    state, path = build_half(
        a.tag, a.map_dir, a.work, a.model, a.look, final=a.final, force=a.force
    )
    print(f'{a.tag}: people {state}: {path}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
