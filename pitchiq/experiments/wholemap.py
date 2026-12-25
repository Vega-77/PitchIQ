"""The top-down map for a whole half, end to end, saved as one table of dots.

The Map Lab only ever mapped 3 x 3-min windows a half. Statistics need the
whole half, so this links the half's detections in back-to-back windows (as the
lab does, `player_lab.run_variant('A+B+C')`), builds `topdown` on each, and
keeps every dot of every frame:

    python -m pitchiq.experiments.wholemap <tag> [--procs 3] [--win-s 180] [--lo F --hi F]
    python -m pitchiq.experiments.wholemap <tag1> <tag2> --dynamic [--procs 8]   (PIQ_MAP_DYNAMIC)

Writes ../PitchIQ-data/stats/map/<tag>.npz (or <tag>_<lo>_<hi>.npz with --lo/--hi):

    f, trk, x, y, seen, alpha, team, role, slot   one row per dot per frame
    win_lo, win_hi                                 the windows
    kit_lab (W, 2, 3), side_x (W, 2), n_seen (W, 2) per window and raw team (a, b)
    swap (W,)                                      the window's team_a is the half's team_b

Positions are metres on the pitch (x along 0..length, y across 0..width).
team: 0 / 1 = the half's two teams (after `swap`), 2 = unknown (grey).
role: 0 player, 1 keeper, 2 referee, 3 anyone else. trk is unique in the half.

Each window is linked alone, so team_a / team_b can trade names between
windows: `swap` lines them up by shirt colour, and the side each team stands
on is kept (side_x) so a disagreement shows up rather than passing silently.

On a dark half (night or a low sun: `dark_share`, `DARK_MIN`) the windows' team names are lined
up by how much lighter one team's shirts are than the grass beside them (`align`,
`REL_GAP_MIN`), not by the Lab distance to the earlier windows' kits: there a white kit and a
dark one can both read near-white in Lab, so the distance flipped whole windows (pi2: 3 of 16,
every crop in them the wrong team). Such a table also has `kit_rel` (W, 2). Any other half,
and one whose video cannot be read, keeps the colour rule, and its table is byte-for-byte what
it was. PIQ_MAP_REL_ALIGN=1 forces the rule on every half, =0 off on every half.

PIQ_MAP_PIECES=1 also saves what the player joiner (`experiments/idlink.py frags`) needs, so it need not link
the half again: each window's linker pieces (`fragpieces.window_pieces`, taken from the result the map
already holds), assembled into `<name>_frags.npz` beside the map and stamped with a hash of the map's own
arrays (`fragpieces.map_stamp`). The pieces file also says, for every dot of the map, which fragment it is
drawn for (`dot_frag`, row in the file's own arrays; -1 for a guess or an identity too short to be a fragment;
`fragpieces.dot_pieces` reads it). The map file does not change. Off by default: off, nothing extra is
computed, kept or written. A half whose
map is already complete is left alone by the fixed pool's caller (process_match skips it); `--dynamic` with
the switch on maps such a half again for its pieces only, and writes them only when the windows give back
the very map on disk.

Held out halves (nb2, pi1, wh1, co1, wb2) are refused without --final: they
are scored once, at the end.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import threading
import time
import zipfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = (REPO.parent / 'PitchIQ-data' / 'stats' / 'map').resolve()
HALVES = REPO / 'pitchiq' / 'balltrack' / 'halves.json'
HELD_OUT = {'nb2', 'pi1', 'wh1', 'co1', 'wb2'}
TEAM_CODE = {'team_a': 0, 'team_b': 1}
ROLE_CODE = {'player': 0, 'keeper': 1, 'referee': 2}

# PIQ_MAP_REL_ALIGN: a window's two teams are told apart by lightness against the grass when their
# medians are at least this far apart (kit column 3, OpenCV L units). Chosen on four dev halves'
# judged crops (pi2 night: the three flipped windows are 18-38 apart bar one at 10; wb1, wh2, co2:
# 19 or more in every window); below it the old Lab-distance rule decides, as before.
REL_GAP_MIN = 8.0


# A half is dark when, over frames spread through it, the median share of the picture with HSV
# value under DARK_V is DARK_MIN or more (dev halves 2026-12-25: wb1 0.19 floodlit, co2 0.13 and
# pi2 0.47 low sun; ww, eb, nb1 by day 0.06 or less, and wh2 0.06, floodlit but lit bright: the
# rule changed none of its windows).
DARK_V = 50
DARK_MIN = 0.09
DARK_FRAMES = 32
REL_SWITCH = 'PIQ_MAP_REL_ALIGN'


def rel_setting() -> str:
    """'1' (on everywhere) or '0' (off everywhere) from PIQ_MAP_REL_ALIGN, else 'auto'."""
    v = os.environ.get(REL_SWITCH)
    return v if v in ('0', '1') else 'auto'


def rel_align() -> bool:
    """Whether the windows measure their shirts against the grass: unless the rule is off."""
    return rel_setting() != '0'


def dark_share(video: str | None, f0: int, f1: int) -> float | None:
    """The median share of dark pixels over frames spread through f0..f1; None when fewer than
    half of them can be read."""
    import cv2

    if not video:
        return None
    cap = cv2.VideoCapture(video)
    shares = []
    for f in np.linspace(f0, f1, DARK_FRAMES + 2)[1:-1].astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
        ok, img = cap.read()
        if ok:
            v = cv2.cvtColor(cv2.resize(img, (320, 180)), cv2.COLOR_BGR2HSV)[..., 2]
            shares.append((v < DARK_V).mean())
    cap.release()
    return float(np.median(shares)) if len(shares) >= DARK_FRAMES // 2 else None


def use_rel(tag: str, f0: int, f1: int) -> bool:
    """Whether this half's windows are named by lightness against the grass; in 'auto' only a
    half seen to be dark (unsure keeps the colour rule)."""
    if rel_setting() != 'auto':
        return rel_setting() == '1'
    share = dark_share(video_of(tag), f0, f1)
    on = share is not None and share >= DARK_MIN
    seen = 'video not read' if share is None else f'{share:.0%} of the picture dark'
    print(f'{tag}: team names by {"lightness against the grass" if on else "kit colour"} ({seen})')
    return on


def pieces_on() -> bool:
    """True when PIQ_MAP_PIECES=1 (off, as it always was, otherwise)."""
    return os.environ.get('PIQ_MAP_PIECES', '0') == '1'


def video_of(tag: str) -> str | None:
    """The video for a half tag such as 'eb1' (game 'eb', half 1); None for the scrimmage."""
    H = json.loads(HALVES.read_text())
    g = H.get(tag[:-1])
    if g is None or tag[:-1] == 'scrim':
        return None
    if g.get('path'):  # process_match's games outside Downloads
        return g['path']
    return str(Path(os.environ.get('PIQ_DOWNLOADS', 'C:/Users/alexv/Downloads')) / g['video'])


_W = {}


def _init(tag):
    v = video_of(tag)
    if v:
        os.environ['PIQ_VIDEO'] = v  # unset, player_lab silently reads the scrimmage
    sys.path.insert(0, str(REPO))
    from pitchiq.balltrack import camera
    from pitchiq.experiments import player_lab

    det, meta = player_lab.load_detections(tag)
    proj, pitch = player_lab.projector(tag, meta['w'], meta['h'])
    _W.update(tag=tag, det=det, meta=meta, proj=proj, pitch=pitch, cam=camera.Camera(tag))


def pitch_map(cam, res, lo, hi, settings=None):
    """pitchiq/topdown on frames lo..hi of a linked clip: everyone's feet in metres on every
    frame, guesses while unseen. cam is the half's camera (`balltrack/camera.Camera`); no ball
    goes in. Returns the map and (StatsBomb units per metre along, across)."""
    from pitchiq import topdown
    from pitchiq.pitchtrack import PitchProjector

    Hs, a0 = cam.H, int(cam.abs[0])
    D = np.diag([cam.length_m / 120, cam.width_m / 80, 1.0])
    proj = PitchProjector({f: D @ Hs[f - a0] for f in range(lo, hi)}, 1920, 1080)
    Ai = np.linalg.inv(cam.A)
    ch_m = cam.ch_m  # metres in one camera height

    def person_px(fs, boxes):
        """Pixel height of a 1.75 m person standing at each box's feet (the camera's 3D model)."""
        out = np.empty(len(fs))
        for n, (f, b) in enumerate(zip(fs, boxes)):
            M = Ai @ Hs[f - a0]
            g = M @ [(b[0] + b[2]) / 2, b[3], 1.0]
            q = np.linalg.inv(M) @ [g[0] / g[2], g[1] / g[2], 1 - 1.75 / ch_m]
            out[n] = abs(b[3] - q[1] / q[2])
        return out

    td = topdown.build(res, proj, lo, hi, cam.length_m, cam.width_m, settings, person_px=person_px)
    return td, (120 / cam.length_m, 80 / cam.width_m)


def _one(span):
    """Link and map one window; return its dots as columns, plus kit and side per raw team."""
    from pitchiq.experiments import player_lab
    from pitchiq.experiments.spotlab import _subset

    lo, hi = span
    t0 = time.time()
    det, meta = _W['det'], _W['meta']
    dw = _subset(det, (det.frame >= lo) & (det.frame < hi))
    res = player_lab.run_variant(
        'A+B+C', dw, dict(meta, lo=lo, n=hi - lo), _W['proj'], _W['pitch']
    )[1]
    t1 = time.time()
    pc = None
    if pieces_on():  # before the map: `res` as the linker left it
        from pitchiq.experiments import fragpieces

        cam = _W['cam']
        D = np.diag([cam.length_m / 120, cam.width_m / 80, 1.0])
        try:
            pc = fragpieces.window_pieces(res, dw, cam.H, int(cam.abs[0]), D)
            pc['secs'] = time.time() - t1
        except MemoryError:  # the PC was full: the scheduler's business, not the pieces'
            raise
        except Exception as e:  # the pieces are optional: this window's map goes on without them
            print(f'  {lo}..{hi}: PIQ_MAP_PIECES: no pieces ({type(e).__name__}: {e})', flush=True)
            pc = None
    td, _ = pitch_map(_W['cam'], res, lo, hi)
    cols = {k: [] for k in ('f', 'trk', 'x', 'y', 'seen', 'alpha', 'team', 'role', 'slot')}
    side = {0: [], 1: []}
    dpid = []  # per dot: the identity it is drawn for (-1: none), for the pieces
    for f in range(lo, hi):
        for d in td.at(f):
            team = TEAM_CODE.get(d.drawn_team, 2)
            role = ROLE_CODE.get(d.group[1], 3)
            cols['f'].append(f)
            cols['trk'].append(d.track)
            cols['x'].append(d.x)
            cols['y'].append(d.y)
            cols['seen'].append(d.seen)
            cols['alpha'].append(d.alpha)
            cols['team'].append(team)
            cols['role'].append(role)
            cols['slot'].append(d.slot)
            if pc is not None:
                dpid.append(int(d.ident.pid) if d.seen and d.ident is not None else -1)
            if d.seen and team < 2 and role == 0:
                side[team].append(d.x)
    if pc is not None:
        pc['dot_pid'] = np.asarray(dpid, np.int64)
    kit = np.full((2, 3), np.nan)
    rel = np.full(2, np.nan)
    for t, name in enumerate(('team_a', 'team_b')):
        rows = [
            i.rows[i.rows >= 0] for i in res.identities if i.team == name and i.role == 'player'
        ]
        rows = np.concatenate(rows).astype(int) if rows else np.zeros(0, int)
        if len(rows):
            kit[t] = np.nanmedian(dw.desc[rows, :3], axis=0)
            if rel_align() and np.isfinite(dw.kit[rows, 3]).any():
                rel[t] = np.nanmedian(dw.kit[rows, 3])
    side_x = np.array([np.mean(side[t]) if side[t] else np.nan for t in (0, 1)])
    n_seen = np.array([len(side[t]) for t in (0, 1)])
    out = dict(
        f=np.asarray(cols['f'], np.int32),
        trk=np.asarray(cols['trk'], np.int32),
        x=np.asarray(cols['x'], np.float32),
        y=np.asarray(cols['y'], np.float32),
        seen=np.asarray(cols['seen'], bool),
        alpha=np.asarray(cols['alpha'], np.float16),
        team=np.asarray(cols['team'], np.int8),
        role=np.asarray(cols['role'], np.int8),
        slot=np.asarray(cols['slot'], np.int16),
    )
    done = (
        lo,
        hi,
        out,
        kit,
        side_x,
        n_seen,
        (t1 - t0, time.time() - t1 - (pc or {}).get('secs', 0)),
    )
    if rel_align():
        done += (rel,)
    return done + (pc,) if pc is not None else done


def _pieces_of(part) -> dict | None:
    """A window result's pieces (the last field, a dict), None when it carries none."""
    return part[-1] if len(part) > 7 and isinstance(part[-1], dict) else None


def _rel_trusted(rel: np.ndarray) -> bool:
    """One window's two teams are `REL_GAP_MIN` or more apart in lightness against the grass."""
    return bool(np.isfinite(rel).all() and abs(rel[0] - rel[1]) >= REL_GAP_MIN)


def align(
    kit: np.ndarray, side_x: np.ndarray, rel: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Per window: swap (its team_a is the half's team_b), by shirt colour against the
    windows' running consensus; and whether the side each team stands on agrees.

    kit (W, 2, 3) Lab per raw team; side_x (W, 2) mean x of seen players.
    rel (W, 2), given on a half named by the grass rule (`use_rel`): each raw team's median shirt lightness against
    the grass. A window whose two teams are `REL_GAP_MIN` or more apart there is swapped by
    which team is the lighter one, kept in the same order as the first such window (whose
    own order the colour rule sets); the other windows keep the colour rule.
    Returns swap (W,) bool and side_ok (W,) bool (True where a side is unknown)."""
    W = len(kit)
    swap = np.zeros(W, bool)
    ref = None
    orient = None  # sign of (team_a - team_b) in `rel` once a trusted window has fixed the order
    for w in range(W):
        k = kit[w]
        if not np.isfinite(k).all():
            continue
        if ref is None:
            ref = [[k[0]], [k[1]]]
            if rel is not None and _rel_trusted(rel[w]):
                orient = float(np.sign(rel[w, 0] - rel[w, 1]))  # the first window names the teams
            continue
        ra, rb = np.median(ref[0], axis=0), np.median(ref[1], axis=0)
        keep = np.linalg.norm(k[0] - ra) + np.linalg.norm(k[1] - rb)
        flip = np.linalg.norm(k[0] - rb) + np.linalg.norm(k[1] - ra)
        swap[w] = flip < keep
        if rel is not None and _rel_trusted(rel[w]):
            sign = float(np.sign(rel[w, 0] - rel[w, 1]))
            if orient is None:
                orient = -sign if swap[w] else sign
            else:
                swap[w] = sign != orient
        a, b = (k[1], k[0]) if swap[w] else (k[0], k[1])
        ref[0].append(a)
        ref[1].append(b)
    sx = np.where(swap[:, None], side_x[:, ::-1], side_x)
    d = sx[:, 0] - sx[:, 1]
    ok = np.isfinite(d)
    ref_sign = np.sign(np.nanmedian(d)) if ok.any() else 0.0
    side_ok = ~ok | (np.sign(d) == ref_sign)
    return swap, side_ok


def _plan(tag: str, win_s: float, lo: int | None, hi: int | None):
    """A half's frames, rate and windows: (f0, f1, fps, lo, hi, spans)."""
    from pitchiq.experiments import player_lab

    z = np.load(player_lab._paths(tag)['dets'])
    f0, f1 = int(z['frame'].min()), int(z['frame'].max()) + 1
    fps = float(z['fps'])
    lo, hi = max(lo or f0, f0), min(hi or f1, f1)
    win = int(round(win_s * fps))
    edges = list(range(lo, hi, win))
    spans = [(a, min(a + win, hi)) for a in edges]
    if len(spans) > 1 and spans[-1][1] - spans[-1][0] < win // 3:  # no stub window at the end
        spans[-2] = (spans[-2][0], spans[-1][1])
        spans.pop()
    return f0, f1, fps, lo, hi, spans


def _show(r, t0):
    a, b, _, _, _, n, (tl, tm) = r[:7]
    print(
        '  %d..%d  link %.0f s  map %.0f s  seen %d/%d  (%.0f s in)'
        % (a, b, tl, tm, n[0], n[1], time.time() - t0),
        flush=True,
    )


def run(
    tag: str,
    procs: int = 3,
    win_s: float = 180.0,
    lo: int | None = None,
    hi: int | None = None,
    out: Path | None = None,
):
    from pitchiq.balltrack import camera, watched
    from pitchiq.experiments import player_lab

    camera.ensure(tag)  # before the pool: the workers only read it
    v = video_of(tag)
    if v:
        os.environ['PIQ_VIDEO'] = v
    f0, f1, fps, lo, hi, spans = _plan(tag, win_s, lo, hi)
    print(tag, 'frames', lo, hi, len(spans), 'windows', flush=True)
    t0 = time.time()
    if player_lab.feature_cache(tag) is None:  # one shared, memory-mapped copy for every process
        print(f'WARNING: {tag} has no player features: the map links without them', flush=True)
    parts = []
    with watched.Pool(min(procs, len(spans)), _init, (tag,), context='spawn') as pool:
        for r in pool.imap(_one, spans):
            _show(r, t0)
            parts.append(r)
    return _write(tag, parts, f0, f1, fps, lo, hi, t0, out)


def _join(parts, on: bool | None = None):
    """The half's dots and kits from its windows' results (in window order): (cols, kit, side_x,
    rel, swap, side_ok), the windows' track numbers made unique and their teams lined up. `on`:
    name them by lightness against the grass (None: only when the rule is forced on)."""
    on = rel_setting() == '1' if on is None else on
    kit = np.stack([p[3] for p in parts])
    side_x = np.stack([p[4] for p in parts])
    rel = (
        np.stack([p[7] for p in parts])
        if on and all(len(p) > 7 and not isinstance(p[7], dict) for p in parts)
        else None
    )
    swap, side_ok = align(kit, side_x, rel)
    cols = {}
    for w, p in enumerate(parts):
        d = dict(p[2])
        d['trk'] = d['trk'] + 10000 * w
        if swap[w]:
            t = d['team'].copy()
            d['team'] = np.where(t == 0, 1, np.where(t == 1, 0, t)).astype(np.int8)
        for k, v_ in d.items():
            cols.setdefault(k, []).append(v_)
    cols = {k: np.concatenate(v_) for k, v_ in cols.items()}
    return cols, kit, side_x, rel, swap, side_ok


def _write_pieces(tag, parts, cols, kit, side_x, swap, side_ok, fps, rel, path, check=None):
    """Save the half's pieces beside its map `path`, stamped with the map's arrays as they are (or
    will be) saved. Never raises: a half whose pieces cannot be made still has its map, and a
    pieces file left from an older map (its stamp would not match) is removed. `check`: the map
    file that is already on disk, whose stamp must be the one the windows give (pieces only)."""
    from pitchiq.experiments import fragpieces

    pp = fragpieces.pieces_path(path)
    try:
        wins = [_pieces_of(p) for p in parts]
        if any(w is None for w in wins):
            raise ValueError('not every window carries its pieces')
        table = _table(tag, cols, parts, kit, side_x, swap, side_ok, fps, rel)
        stamp = fragpieces.map_stamp(table)
        if check is not None:
            with np.load(check) as z:
                if fragpieces.map_stamp(z) != stamp:
                    raise ValueError(
                        f'{check} is not the map these windows make: the inputs changed'
                    )
        arrays = fragpieces.assemble(
            wins, swap, fps, table['length_m'], table['width_m'], table['win_lo'], table['win_hi']
        )
        for w, (p, win) in enumerate(zip(parts, wins)):
            if len(win.get('dot_pid', ())) != len(p[2]['f']):
                raise ValueError(f'window {w}: its dot ids do not match its dots')
        arrays[fragpieces.DOT_KEY] = fragpieces.dot_links(wins)
        fragpieces.save(pp, arrays, stamp)
    except Exception as e:  # the pieces are optional: the map goes on
        pp.unlink(missing_ok=True)
        print(f'{tag}: PIQ_MAP_PIECES: no pieces saved ({type(e).__name__}: {e})', flush=True)
        return None
    secs = sum(w.get('secs', 0.0) for w in wins)
    print(f'{tag}: pieces {len(arrays["win"])} fragments, {secs:.0f} s -> {pp}', flush=True)
    return pp


def _write_pieces_only(tag, parts, f0, f1, fps, lo, hi, t0, out=None):
    """The pieces of a half whose map is already complete: made from its windows' results,
    saved only if they give back that map's own arrays; the map file is not touched. The teams
    are named by the rule that map was made with (it has `kit_rel` or not), whatever the
    setting is now."""
    out = Path(out) if out else OUT
    name = tag if (lo, hi) == (f0, f1) else f'{tag}_{lo}_{hi}'
    path = out / f'{name}.npz'
    with np.load(path) as z:
        on = 'kit_rel' in z.files
    cols, kit, side_x, rel, swap, side_ok = _join(parts, on)
    saved = _write_pieces(tag, parts, cols, kit, side_x, swap, side_ok, fps, rel, path, check=path)
    if saved:
        print('%s: pieces only, %.0f s -> %s' % (tag, time.time() - t0, saved), flush=True)
    return path


def _write(tag, parts, f0, f1, fps, lo, hi, t0, out=None, atomic=False):
    """The half's table from its windows' results (in window order), saved. `atomic` (the
    dynamic pool): written to `<name>.part.npz` and renamed, so a stop, a full disk or a restart
    mid-write leaves no half-written `<name>.npz` for a later run to take as finished, and a
    file already there (a broken one: a whole one is skipped before the map) is replaced."""
    cols, kit, side_x, rel, swap, side_ok = _join(parts, use_rel(tag, f0, f1))
    out = Path(out) if out else OUT
    out.mkdir(parents=True, exist_ok=True)
    name = tag if (lo, hi) == (f0, f1) else f'{tag}_{lo}_{hi}'
    path = out / f'{name}.npz'
    if out != OUT and path.exists() and not atomic:
        raise SystemExit(f'{path} exists: --out only writes new files')
    if pieces_on():  # first: a stop after this leaves pieces whose map is not there to match
        _write_pieces(tag, parts, cols, kit, side_x, swap, side_ok, fps, rel, path)
    target = path.with_name(path.stem + '.part.npz') if atomic else path
    try:
        if rel is None:
            _save(target, cols, parts, kit, side_x, swap, side_ok, fps, tag)
        else:
            _save(target, cols, parts, kit, side_x, swap, side_ok, fps, tag, rel=rel)
        if atomic:
            os.replace(target, path)
    except BaseException:
        if atomic:
            target.unlink(missing_ok=True)
        raise
    print(
        '%s: %d dots, %d windows, %d swapped, %d side disagreements, %.0f s -> %s'
        % (tag, len(cols['f']), len(parts), swap.sum(), (~side_ok).sum(), time.time() - t0, path),
        flush=True,
    )
    return path


def _table(tag, cols, parts, kit, side_x, swap, side_ok, fps, rel=None):
    """The arrays of the map's file, in the order they are saved."""
    extra = {} if rel is None else dict(kit_rel=rel)
    return dict(
        **cols,
        **extra,
        win_lo=np.array([p[0] for p in parts]),
        win_hi=np.array([p[1] for p in parts]),
        kit_lab=kit,
        side_x=side_x,
        n_seen=np.stack([p[5] for p in parts]),
        swap=swap,
        side_ok=side_ok,
        fps=fps,
        length_m=float(_pitch_size(tag)[0]),
        width_m=float(_pitch_size(tag)[1]),
    )


def _save(path, cols, parts, kit, side_x, swap, side_ok, fps, tag, rel=None):
    np.savez_compressed(path, **_table(tag, cols, parts, kit, side_x, swap, side_ok, fps, rel))


def _inputs(tag: str) -> list[Path]:
    """The files a half's map is made from, those that exist: its detections, its player features and
    its camera."""
    from pitchiq.balltrack import camera
    from pitchiq.experiments import player_lab

    p = player_lab._paths(tag)
    return [x for x in (p['dets'], p['feat'], Path(camera.path(tag))) if x.exists()]


def _complete(path: Path, spans, inputs=()) -> bool:
    """Whether `path` is a finished map of exactly these windows: a zip that opens (a cut-off
    one has no directory at its end), that holds the table and the windows it was made from, and
    that is not older than any of `inputs` (a map made before its detections, features or camera
    were rewritten is not the map of what is there now)."""
    try:
        mtime = Path(path).stat().st_mtime
        if any(Path(i).stat().st_mtime > mtime for i in inputs):
            return False
        with np.load(path) as z:
            names = set(z.files)
            if not {'f', 'x', 'y', 'swap', 'win_lo', 'win_hi', 'kit_lab'} <= names:
                return False
            return list(z['win_lo']) == [a for a, _ in spans] and list(z['win_hi']) == [
                b for _, b in spans
            ]
    except Exception:  # missing, cut off, not a zip, unreadable
        return False


def _cache_needed(tag: str) -> bool:
    """Whether player_lab.feature_cache(tag) will have to build the 4.9 GB unpacked copy now
    (the same test it makes: the features exist and the copy is missing or older)."""
    from pitchiq.experiments import player_lab

    path, raw = player_lab._paths(tag)['feat'], player_lab.feature_map_path(tag)
    if not path.exists():
        return False
    return not (raw.exists() and raw.stat().st_mtime >= path.stat().st_mtime)


def _run_log(path):
    """A function that appends a line to the run's run.log, in the form Run.say writes it."""
    if not path:
        return print

    def say(text: str) -> None:
        print(text, flush=True)
        line = f'{time.strftime("%H:%M")}  {text}'
        with open(path, 'a', encoding='utf-8') as f:
            f.write(f'{time.strftime("%Y-%m-%d")} {line}\n')

    return say


class _ProcWorker:
    """A map process the scheduler hands windows to, one at a time, over a pipe. It keeps the
    half it last loaded; a window of the other half makes it load that one."""

    def __init__(self, ctx):
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=_serve, args=(child,), daemon=True)
        self.proc.start()
        child.close()
        self.task = None
        self.started_at = 0.0
        self.broken = False  # a window could not be sent: the process is gone

    def start_task(self, task):
        try:
            self.conn.send(task)
        except (OSError, ValueError):
            self.broken = True  # it died while idle: a death like any other, its window goes back

    def poll(self):
        if self.broken:
            return ('dead', None)
        try:
            if self.conn.poll(0):
                return self.conn.recv()
            if not self.proc.is_alive():
                return self.conn.recv() if self.conn.poll(0) else ('dead', None)
        except (EOFError, OSError):
            return ('dead', None)
        return None

    def alive(self):
        return self.proc.is_alive()

    def stop(self):
        try:
            self.conn.send(None)
        except (OSError, ValueError):
            pass
        self.proc.join(15)
        if self.proc.is_alive():
            self.proc.terminate()
            self.proc.join(5)
        self.conn.close()


def _serve(conn):
    """A map process: windows in, results out, until it is sent None."""
    import traceback

    while True:
        try:
            task = conn.recv()
        except EOFError:
            return
        if task is None:
            return
        tag, lo, hi = task
        try:
            if _W.get('tag') != tag:
                _W.clear()
                _init(tag)
            conn.send(('ok', _one((lo, hi))))
        except MemoryError:  # not a bug in the window: the PC was full. Die as if killed, so the
            # scheduler puts the window back and waits (after the traceback, for the log).
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        except Exception:  # a bug in a window: said, not retried
            conn.send(('error', traceback.format_exc()))


BALL_MARK = 'pitchiq.balltrack.ball17'  # (pitchiq.mapsched.BALL_MARK)


def ball_tree_gb() -> tuple[bool, float]:
    """(whether the ball step is running, GB of commit its processes hold): `mapsched.ball_state`
    without the stage."""
    from pitchiq import mapsched

    found, gb, _ = mapsched.ball_state()
    return found, gb


def ball_reserve(
    peak_gb: float,
    started: float,
    wait_s: float = 180.0,
    every_s: float = 10.0,
    read=ball_tree_gb,
    clock=time.monotonic,
    model=None,
):
    """A function giving the commit the ball step may still grow into: its peak less what its
    process tree holds now. Before the ball's process is first seen, the whole peak for
    `wait_s`; once it was seen and is gone, nothing. Read at most every `every_s`.

    `read` gives (running, GB held) or (running, GB held, stage). With a `model`
    (mapsched.BallModel) the reserve follows the stage the ball is in, and is the whole peak less
    what it holds whenever the model cannot say (see BallModel.reserve); without, always that."""
    last = [float('-inf'), peak_gb]
    seen = [False]

    def reserve() -> float:
        if peak_gb <= 0:
            return 0.0
        if clock() - last[0] < every_s:
            return last[1]
        last[0] = clock()
        found, used, *rest = read()
        seen[0] = seen[0] or found
        if found:
            if model is None:
                last[1] = max(0.0, peak_gb - used)
            else:
                last[1] = model.reserve(clock(), used, rest[0] if rest else None)
        else:
            last[1] = 0.0 if seen[0] or clock() - started > wait_s else peak_gb
        return last[1]

    reserve.last = lambda: last[1]  # what it said at the last reading, for the memory trace
    return reserve


# Commit of building one half's unpacked features the old way (measured 4.9 GB):
FEATURE_CACHE_GB = 5.0
# The same file built by copying the zip's member in pieces (`build_feature_cache`): its commit is the
# piece (16 MB) and zlib's buffers, not the 4.9 GB array. Assumed 0.5 GB, a generous round number.
STREAM_CACHE_GB = 0.5


def cache_wait(policy) -> tuple[float, float]:
    """(room wanted, room that will do after `policy.first_wait_s`) before one half's feature copy
    is built: what the streamed build holds plus the pool's usual margins."""
    return STREAM_CACHE_GB + policy.margin_gb, STREAM_CACHE_GB + policy.force_margin_gb


def build_feature_cache(tag: str, piece: int = 1 << 24) -> Path | None:
    """`player_lab.feature_cache(tag)`'s file, without its 4.9 GB peak: `<tag>_feat.npz`'s `feat.npy`
    member is the array's .npy file, so it is copied out `piece` bytes at a time (to `.part.npy`, then
    renamed: a stop leaves no half-written copy). The copy holds the same float16s the old build
    wrote. Returns its path (also when it is already current), None when the half has no features or
    the member is not there (the caller then builds it the old way)."""
    from pitchiq.experiments import player_lab

    path, raw = player_lab._paths(tag)['feat'], player_lab.feature_map_path(tag)
    if not path.exists():
        return None
    if raw.exists() and raw.stat().st_mtime >= path.stat().st_mtime:
        return raw
    tmp = raw.with_name(raw.stem + '.part.npy')
    try:
        with zipfile.ZipFile(path) as zf:
            try:
                info = zf.getinfo('feat.npy')
            except KeyError:
                return None
            with zf.open(info) as src, open(tmp, 'wb') as dst:
                shutil.copyfileobj(src, dst, piece)
        if tmp.stat().st_size != info.file_size:
            raise OSError(f'{tmp}: {tmp.stat().st_size} bytes copied of {info.file_size}')
        os.replace(tmp, raw)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return raw


def run_dynamic(
    tags: list[str],
    procs: int = 8,
    win_s: float = 180.0,
    ball_peak_gb: float = 0.0,
    policy=None,
    free_gb=None,
    lo: int | None = None,
    hi: int | None = None,
    out: Path | None = None,
    run_log=None,
):
    """Every window of every half in one pool whose size follows free commit (pitchiq.mapsched).
    A half is written as soon as its last window is in (to a temporary name, then renamed), and
    a half whose file is already complete is left alone, so a run that stopped resumes with
    what is left. The output is the one `run` makes. `run_log`: a run.log that also gets what
    the pool says (starts, deaths, waiting for room)."""
    from dataclasses import replace

    from pitchiq import mapsched

    t_start = time.monotonic()
    videos = {video_of(t) for t in tags}
    if len(videos) > 1:
        raise SystemExit(f'{tags} are not one game: one pool needs one video')
    if videos != {None}:
        os.environ['PIQ_VIDEO'] = videos.pop()
    say = _run_log(run_log)
    policy = replace(policy or mapsched.Policy(), max_workers=max(1, procs))
    free = free_gb or mapsched.free_commit_gb
    outdir = Path(out) if out else OUT
    plans, paths = {}, {}
    t0 = time.time()
    todo = []
    only_pieces = set()  # complete maps whose pieces are missing: mapped again for them alone
    for tag in tags:
        plans[tag] = _plan(tag, win_s, lo, hi)
        f0, f1, _, lo_, hi_, spans = plans[tag]
        print(tag, 'frames', lo_, hi_, len(spans), 'windows', flush=True)
        name = tag if (lo_, hi_) == (f0, f1) else f'{tag}_{lo_}_{hi_}'
        if _complete(outdir / f'{name}.npz', spans, _inputs(tag)):
            paths[tag] = outdir / f'{name}.npz'
            if pieces_on():
                from pitchiq.experiments import fragpieces

                state, why = fragpieces.check(paths[tag], _inputs(tag), need_dots=True)
            if pieces_on() and state != 'ok':
                print(f'{tag}: {paths[tag]} is complete but has no pieces that fit it ({why}): '
                      'mapped again for its pieces only, the map file is not touched', flush=True)  # fmt: skip
                only_pieces.add(tag)
                todo.append(tag)
            else:
                print(f'{tag}: {paths[tag]} is complete: not mapped again', flush=True)
        else:
            todo.append(tag)
    # The ball step's reserve follows its stage (mapsched.BallModel); the stage seconds are scaled by
    # this game's frames against wbt's. Its stage unknown, or its commit above what the table says,
    # and it is the whole peak less what it holds.
    frames = sum(plans[t][4] - plans[t][3] for t in tags)
    model = (
        mapsched.BallModel(ball_peak_gb, scale=frames / mapsched.BALL_REF_FRAMES, note=say)
        if ball_peak_gb > 0
        else None
    )
    reserve = ball_reserve(ball_peak_gb, t_start, read=mapsched.ball_state, model=model)
    pool = []  # the scheduler, once there is one (the trace counts its workers)
    stop_trace, tracer = threading.Event(), None
    if run_log:
        tracer = threading.Thread(
            target=mapsched.trace_loop,
            args=(Path(run_log).with_name('memtrace.csv'), stop_trace),
            kwargs=dict(
                workers=lambda: len(pool[0].workers) if pool else 0, reserve=reserve.last, free=free
            ),
            daemon=True,
        )
        tracer.start()
    try:
        return _run_dynamic_pool(
            todo, plans, paths, policy, free, reserve, say, outdir, t0, pool, only_pieces
        )
    finally:
        stop_trace.set()
        if tracer:
            tracer.join(5)


def _run_dynamic_pool(
    todo, plans, paths, policy, free, reserve, say, outdir, t0, pool, only_pieces=frozenset()
):
    import multiprocessing as mp

    from pitchiq import mapsched
    from pitchiq.balltrack import camera
    from pitchiq.experiments import player_lab

    tasks = []
    for tag in todo:  # one half at a time, each when its (small) build fits beside the ball
        camera.ensure(tag)
        if _cache_needed(tag):
            mapsched.wait_for_room(*cache_wait(policy), free, reserve, policy.first_wait_s, say)
            if build_feature_cache(tag) is None:  # a file it cannot copy: the old way, its 4.9 GB
                mapsched.wait_for_room(
                    FEATURE_CACHE_GB + policy.margin_gb,
                    FEATURE_CACHE_GB + policy.force_margin_gb,
                    free,
                    reserve,
                    policy.first_wait_s,
                    say,
                )
        if player_lab.feature_cache(tag) is None:
            print(f'WARNING: {tag} has no player features: the map links without them', flush=True)
        tasks += [(tag, a, b) for a, b in plans[tag][5]]
    got = {t: {} for t in todo}

    def on_result(task, r):
        tag, lo, _ = task
        _show(r, t0)
        got[tag][lo] = r
        if len(got[tag]) == len(plans[tag][5]):
            f0, f1, fps, lo_, hi_, spans = plans[tag]
            parts = [got[tag][a] for a, _ in spans]
            if tag in only_pieces:
                paths[tag] = _write_pieces_only(tag, parts, f0, f1, fps, lo_, hi_, t0, outdir)
            else:
                paths[tag] = _write(tag, parts, f0, f1, fps, lo_, hi_, t0, outdir, atomic=True)

    if tasks:
        ctx = mp.get_context('spawn')
        sched = mapsched.Scheduler(
            tasks,
            lambda: _ProcWorker(ctx),
            free_gb=free,
            reserve_gb=reserve,
            policy=policy,
            log=say,
            on_result=on_result,
        )
        pool.append(sched)
        sched.run()
    return paths


def _pitch_size(tag):
    from pitchiq.balltrack import camera

    c = camera.Camera(tag)
    return c.length_m, c.width_m


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog='python -m pitchiq.experiments.wholemap', description=__doc__.split('\n')[0]
    )
    ap.add_argument('tag', nargs='+', help='a half; more than one only with --dynamic')
    ap.add_argument('--procs', type=int, default=3, help='most processes (--dynamic: at most)')
    ap.add_argument(
        '--dynamic',
        action='store_true',
        help='one pool for every half whose size follows free commit (pitchiq/mapsched.py)',
    )
    ap.add_argument(
        '--ball-reserve-gb',
        type=float,
        default=0.0,
        help='--dynamic: the ball step`s peak commit, kept free while it runs (process_match)',
    )
    ap.add_argument(
        '--run-log', type=Path, help='--dynamic: a run.log that also gets what the pool says'
    )
    ap.add_argument('--win-s', type=float, default=180.0)
    ap.add_argument(
        '--out', type=Path, help='write the table to this folder (new files only), not stats/map'
    )
    ap.add_argument('--lo', type=int)
    ap.add_argument('--hi', type=int)
    ap.add_argument(
        '--final', action='store_true', help='allow a held out half (score once, at the end)'
    )
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    for tag in a.tag:
        if tag in HELD_OUT and not a.final:
            raise SystemExit(f'{tag} is held out: pass --final only for the one final score')
    if a.dynamic:
        if (a.lo is not None or a.hi is not None) and len(a.tag) > 1:
            raise SystemExit('--lo and --hi are for one half')
        run_dynamic(
            a.tag, a.procs, a.win_s, a.ball_reserve_gb, lo=a.lo, hi=a.hi, out=a.out,
            run_log=a.run_log,
        )  # fmt: skip
        return
    if len(a.tag) > 1:
        raise SystemExit('more than one half needs --dynamic')
    run(a.tag[0], a.procs, a.win_s, a.lo, a.hi, a.out)


if __name__ == '__main__':
    main()
