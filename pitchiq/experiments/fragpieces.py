"""The linker's pieces of one half, for the joiner (`idlink frags`), made once.

`idlink frags` needs, for every window of the half, the pieces the linker (`player_lab.run_variant
('A+B+C')`) cut each person into: the fragment's look, its box and pitch position ten times a
second, and the join that started each piece. The map links the same windows with the same call
and then throws that away. With PIQ_MAP_PIECES=1 `wholemap` calls `window_pieces` on each window's
result as soon as it has it, and writes the half's arrays beside its map as `<map name>_frags.npz`,
tied to the map by a stamp (`map_stamp`: a hash of the map's own arrays). `idlink frags` uses that
file when the stamp matches the map it reads, and links the half again, as it always did, when
there is no such file. The re-link path calls the same two functions, so the two files are made by
one piece of code.

A window's pieces are plain arrays and carry no window number or team swap: the swap is the
half's, known only when every window is in, and `assemble` applies it.

Version 2 of the file adds `dot_frag`: for every dot of the map, in the map's row order, the row of
the fragment (in `win` / `pid` / ... of the assembled arrays, so also in `frags_<tag>.npz`) whose
identity the dot is drawn for, or `NO_PIECE` (-1). `dot_pieces` reads it, after the same stamp check.
`frags` never sees that array: it is the map's, not a fragment's.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np

ROLE = {'player': 0, 'keeper': 1, 'referee': 2, 'off': 3}
SAMPLE = 3  # frames between kept positions (10 per second)
VERSION = (
    2  # of the pieces file's layout: 2 adds DOT_KEY (1, from commit 1c92ce4, has the pieces alone)
)
READABLE = (1, VERSION)  # versions `frags` can use; `dot_pieces` needs VERSION
STAMP_KEY = 'map_stamp'
DOT_KEY = 'dot_frag'  # per map dot: its fragment's row in the arrays below, NO_PIECE for none
NO_PIECE = -1
NOT_FRAGS = (STAMP_KEY, 'pieces_version', DOT_KEY)  # in the file, but not in `frags_<tag>.npz`

# The arrays of the map's own file that the stamp covers (those present are hashed, in this order).
STAMP_KEYS = (
    'f', 'trk', 'x', 'y', 'seen', 'alpha', 'team', 'role', 'slot',
    'kit_rel', 'win_lo', 'win_hi', 'kit_lab', 'side_x', 'n_seen', 'swap', 'side_ok',
    'fps', 'length_m', 'width_m',
)  # fmt: skip

_F = ('pid', 'team', 'role', 'first', 'last', 'n_seen', 'feat', 'desc', 'start')
_S = ('f', 'box', 'x', 'y')
_B = ('frag', 'first', 'last', 'n', 'feat', 'stage', 'cost')


def pieces_path(map_path) -> Path:
    """Where a map's pieces live: beside it, `<name>_frags.npz`."""
    p = Path(map_path)
    return p.with_name(p.stem + '_frags.npz')


def map_stamp(arrays) -> str:
    """What names one map build: a hash of its arrays (a dict, or an open npz) as saved. A map
    made again from other detections, features, camera or windows differs somewhere in its dots,
    its windows or its kits, so its pieces cannot be taken for this map's."""
    h = hashlib.sha256()
    names = set(arrays.files) if hasattr(arrays, 'files') else set(arrays)
    for k in STAMP_KEYS:
        if k in names:
            a = np.ascontiguousarray(np.asarray(arrays[k]))
            h.update(f'{k}|{a.dtype}|{a.shape}|'.encode())
            h.update(a.tobytes())
    return h.hexdigest()


def window_pieces(res, sub, Hs, a0: int, D) -> dict:
    """One window's fragments from its linker result `res` and its detections `sub`.

    `Hs`, `a0`: the camera's image -> StatsBomb matrices and the frame of the first; `D`: the
    diag(length / 120, width / 80, 1) that takes StatsBomb units to metres. The team is the
    window's own (0 / 1 raw, 2 unknown); the half's swap is applied by `assemble`. Returns arrays
    keyed pid, team, ... (per fragment), s_* (per kept sample), b_* (per linker piece), and
    n_frag (0: no other key)."""
    F = {k: [] for k in _F}
    S = {k: [] for k in _S}
    B = {k: [] for k in _B}
    by_start = {int(j[2]): (str(j[0]), float(j[3])) for j in res.joins}
    n = 0
    for ident in res.identities:
        ok = ~ident.interp
        if ok.sum() < 3:
            continue
        team = {'team_a': 0, 'team_b': 1}.get(ident.team, 2)
        rows = ident.rows[ok]
        v = sub.feat[rows].astype(np.float64).mean(0)
        idx = np.where(ok)[0]
        idx = np.unique(np.r_[idx[::SAMPLE], idx[-1]])
        fr, bx = ident.frames[idx].astype(int), ident.boxes[idx].astype(np.float32)
        k = np.clip(fr - a0, 0, len(Hs) - 1)
        feet = np.stack([(bx[:, 0] + bx[:, 2]) / 2, bx[:, 3], np.ones(len(bx))], 1)
        g = np.einsum('ij,njk,nk->ni', D, Hs[k], feet)
        xy = g[:, :2] / g[:, 2:3]
        xy[(fr - a0 < 0) | (fr - a0 >= len(Hs))] = np.nan
        F['pid'].append(int(ident.pid))
        F['team'].append(team)
        F['role'].append(ROLE.get(ident.role, 3))
        F['first'].append(int(ident.frames[ok][0]))
        F['last'].append(int(ident.frames[ok][-1]))
        F['n_seen'].append(int(ok.sum()))
        F['feat'].append(v / (np.linalg.norm(v) or 1))
        F['desc'].append(np.nanmedian(sub.desc[rows], 0))
        fo = ident.frames[ok]
        cuts = list(ident.piece_first[1:]) + [int(fo[-1]) + 1]
        f_lo = int(fo[0])
        for k, (pc, f_hi) in enumerate(zip(ident.pieces, cuts)):
            sel = (fo >= f_lo) & (fo < f_hi)
            if sel.any():
                v = sub.feat[rows[sel]].astype(np.float64).mean(0)
                st, c = by_start.get(int(pc), ('?', np.nan)) if k else ('', np.nan)
                B['frag'].append(len(F['pid']) - 1)
                B['first'].append(int(fo[sel][0]))
                B['last'].append(int(fo[sel][-1]))
                B['n'].append(int(sel.sum()))
                B['feat'].append((v / (np.linalg.norm(v) or 1)).astype(np.float16))
                B['stage'].append(st)
                B['cost'].append(c)
            f_lo = f_hi
        F['start'].append(n)
        S['f'].append(fr)
        S['box'].append(bx)
        S['x'].append(xy[:, 0].astype(np.float32))
        S['y'].append(xy[:, 1].astype(np.float32))
        n += len(fr)
    out = {'n_frag': len(F['pid'])}
    if not out['n_frag']:
        return out
    out.update({k: np.asarray(v, np.float32 if k == 'feat' else None) for k, v in F.items()})
    out.update({f's_{k}': np.concatenate(v) for k, v in S.items()})
    out.update({f'b_{k}': np.asarray(v) for k, v in B.items()})
    return out


def assemble(wins, swap, fps: float, L: float, W: float, win_lo, win_hi) -> dict:
    """The half's `frags_<tag>.npz` arrays from its windows' `window_pieces` (in window order):
    each fragment's window, the half's team (the window's, swapped where `swap[w]`), and offsets
    into the half's sample arrays."""
    live = [(w, p) for w, p in enumerate(wins) if p['n_frag']]
    out: dict = {}
    if not live:  # a half with no fragments: the same empty arrays, none of them meaningful
        raise ValueError('no window has a fragment')
    nf = np.cumsum([0] + [p['n_frag'] for _, p in live])
    ns = np.cumsum([0] + [len(p['s_f']) for _, p in live])
    out['win'] = np.concatenate([np.full(p['n_frag'], w, np.int64) for w, p in live])
    team = np.concatenate([p['team'] for _, p in live])
    sw = np.concatenate([np.full(p['n_frag'], bool(swap[w])) for w, p in live])
    out['pid'] = np.concatenate([p['pid'] for _, p in live])
    out['team'] = np.where((team < 2) & sw, 1 - team, team)
    for k in ('role', 'first', 'last', 'n_seen', 'feat', 'desc'):
        out[k] = np.concatenate([p[k] for _, p in live])
    out['off'] = np.concatenate([p['start'] + ns[i] for i, (_, p) in enumerate(live)] + [ns[-1:]])
    for k in _S:
        out[f's_{k}'] = np.concatenate([p[f's_{k}'] for _, p in live])
    out['b_frag'] = np.concatenate([p['b_frag'] + nf[i] for i, (_, p) in enumerate(live)])
    for k in _B[1:]:
        out[f'b_{k}'] = np.concatenate([p[f'b_{k}'] for _, p in live])
    out.update(
        fps=float(fps), length_m=float(L), width_m=float(W), win_lo=np.asarray(win_lo),
        win_hi=np.asarray(win_hi),
    )  # fmt: skip
    return out


def dot_links(wins) -> np.ndarray:
    """For each dot of the map (the windows in order, each window's dots in its table order) the row
    of its fragment in `assemble(wins, ...)`'s arrays, `NO_PIECE` where it has none.

    Each window's `wins[w]` carries `dot_pid`: the linker identity (`Dot.ident.pid`, the window's
    own number) each dot is drawn for, -1 for a guess (no identity). A dot gets a row only if
    exactly one fragment of its window has that pid; an identity seen on fewer than 3 frames has no
    fragment (`window_pieces`), so its dots get none. A window's rows start after the earlier
    windows' fragments, which is how `assemble` numbers them (a window with none adds none)."""
    out, base = [], 0
    for w, p in enumerate(wins):
        if 'dot_pid' not in p:
            raise ValueError(f'window {w} carries no dot ids')
        dp = np.asarray(p['dot_pid'], np.int64)
        ids = np.full(len(dp), NO_PIECE, np.int64)
        if p['n_frag'] and len(dp):
            u, first, cnt = np.unique(
                np.asarray(p['pid'], np.int64), return_index=True, return_counts=True
            )
            k = np.minimum(np.searchsorted(u, dp), len(u) - 1)
            hit = (dp >= 0) & (u[k] == dp) & (cnt[k] == 1)
            ids[hit] = base + first[k[hit]]
        out.append(ids)
        base += p['n_frag']
    return np.concatenate(out).astype(np.int32) if out else np.zeros(0, np.int32)


def save(path, arrays: dict, stamp: str | None = None) -> Path:
    """Write `arrays` (and the map's `stamp`, if given) to `path`, whole or not at all: to
    `<name>.part.npz`, then renamed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + '.part.npz')
    extra = {} if stamp is None else {STAMP_KEY: np.array(stamp), 'pieces_version': VERSION}
    try:
        np.savez(tmp, **arrays, **extra)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return path


def check(map_path, inputs=(), need_dots: bool = False) -> tuple[str, str]:
    """Whether the map's pieces file can stand in for a linking of its windows:
    ('absent', why) there is none; ('ok', stamp); ('bad', why) there is one that is not this
    map's, is older than an input the map was made from, or does not open. With `need_dots`, a
    file that is this map's but lacks the dot ids (written before version 2) is
    ('incomplete', why)."""
    pp = pieces_path(map_path)
    if not pp.exists():
        return 'absent', f'{pp} does not exist'
    try:
        with np.load(map_path) as m:
            want = map_stamp(m)
    except Exception as e:  # missing or cut off: nothing to compare with
        return 'bad', f'{map_path} does not open ({type(e).__name__}: {e})'
    try:
        with np.load(pp) as z:
            have = str(z[STAMP_KEY]) if STAMP_KEY in z.files else None
            version = int(z['pieces_version']) if 'pieces_version' in z.files else None
            has_dots = DOT_KEY in z.files
    except Exception as e:  # cut off, not a zip
        return 'bad', f'{pp} does not open ({type(e).__name__}: {e})'
    if have != want or version not in READABLE:
        return 'bad', (
            f'{pp} was made for another build of the map (its stamp {str(have)[:12]}, this '
            f"map's {want[:12]}): delete it to link again, or map the half again with "
            'PIQ_MAP_PIECES=1'
        )
    mtime = pp.stat().st_mtime
    for i in inputs:
        if Path(i).stat().st_mtime > mtime:
            return 'bad', f'{pp} is older than {i}: the half was changed after the pieces were made'
    if need_dots and (version != VERSION or not has_dots):
        return 'incomplete', (
            f'{pp} has no dot ids (version {version}, written before they existed): map the half '
            'again with PIQ_MAP_PIECES=1'
        )
    return 'ok', want


def dot_pieces(map_path, inputs=()) -> tuple[str, np.ndarray | str]:
    """The piece of each dot of a map: ('ok', ids), `ids` an int32 array with one entry per dot in
    the map's row order, the row of the dot's fragment in the pieces file's `win` / `pid` / ...
    arrays (the same rows as `frags_<tag>.npz`), `NO_PIECE` (-1) for a dot that has none (a guess,
    or an identity seen on fewer than 3 frames). Otherwise (state, why), never an exception:
    'absent' there is no pieces file; 'incomplete' it is this map's but has no dot ids; 'bad' it is
    another build's, older than the map's inputs, cut off, or its ids do not fit the map (wrong
    length, a row out of range, a dot linked to a fragment of another window)."""
    state, why = check(map_path, inputs, need_dots=True)
    if state != 'ok':
        return state, why
    pp = pieces_path(map_path)
    try:
        with np.load(map_path) as m:
            f, win_lo = np.asarray(m['f']), np.asarray(m['win_lo'])
        with np.load(pp) as z:
            ids, win = np.asarray(z[DOT_KEY]), np.asarray(z['win'])
    except Exception as e:
        return 'bad', f'{pp} does not open ({type(e).__name__}: {e})'
    if ids.shape != f.shape or ids.dtype.kind not in 'iu':
        return 'bad', f'{pp}: {ids.shape} dot ids for {f.shape} dots of {map_path}'
    ids = ids.astype(np.int64)
    got = ids >= 0
    if ids.min(initial=0) < NO_PIECE or ids.max(initial=-1) >= len(win):
        return 'bad', f'{pp}: a dot id is outside the {len(win)} fragments'
    of_dot = np.searchsorted(win_lo, f[got], side='right') - 1  # the window the dot's frame is in
    if not np.array_equal(win[ids[got]], of_dot):
        return 'bad', f'{pp}: a dot is linked to a fragment of another window'
    return 'ok', ids.astype(np.int32)
