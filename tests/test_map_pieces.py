"""PIQ_MAP_PIECES: the map saves the joiner's fragments, so `idlink frags` need not link.

No video, no GPU: the linker's result is a small fake, the map's workers are in-process, and the
reference is the loop `idlink.frags` ran before the pieces existed (copied below).
"""

import sys
import time
from pathlib import Path

import numpy as np
import pytest

from pitchiq import mapsched, topdown
from pitchiq.experiments import fragpieces, idlink, wholemap

SPANS = [(100, 200), (200, 300), (300, 400)]
ROLES = ['player', 'keeper', 'referee', 'off', 'player']
TEAMS = ['team_a', 'team_b', None, 'team_a', 'team_b']


class Ident:
    def __init__(self, pid, frames, ok, rows, team, role, rng):
        n = len(frames)
        self.pid, self.frames, self.interp = pid, frames, ~ok
        self.rows = rows
        self.boxes = rng.uniform(100, 900, (n, 4)).astype(np.float32)
        self.team, self.role = team, role
        self.pieces = [10 * pid + 1, 10 * pid + 2]
        self.piece_first = [int(frames[0]), int(frames[n // 2])]


class Res:
    def __init__(self, identities):
        self.identities = identities
        self.joins = [('stage_x', 0, i.pieces[1], 0.25 + 0.01 * i.pid) for i in identities]

    def team_at(self, ident, frame):
        return ident.team


class Sub:
    def __init__(self, rng, n=300):
        self.feat = rng.normal(size=(n, 8)).astype(np.float16)
        self.desc = rng.uniform(0, 255, (n, 6)).astype(np.float32)
        self.kit = rng.uniform(0, 255, (n, 4)).astype(np.float32)


SUB = Sub(np.random.default_rng(0))  # one set of detections for every window


def make_window(lo, hi, seed, n_ident=5):
    rng = np.random.default_rng(seed)
    sub = SUB
    idents = []
    for i in range(n_ident):
        n = hi - lo
        frames = np.arange(lo, hi)
        ok = np.ones(n, bool)
        if i == 1:
            ok[:] = False
            ok[:2] = True  # two seen frames: dropped
        elif i == 2:
            ok[20:30] = False
        rows = rng.integers(0, len(sub.feat), n)
        rows[~ok] = -1
        idents.append(Ident(seed * 10 + i, frames, ok, rows, TEAMS[i], ROLES[i], rng))
    return Res(idents), sub


def camera_args(lo=100):
    Hs = np.tile(np.eye(3), (300, 1, 1)) * np.linspace(0.9, 1.1, 300)[:, None, None]
    Hs[:, 2, 2] = 1.0
    return Hs, lo + 3, np.diag([105 / 120, 68 / 80, 1.0])  # frames before the camera's start: NaN


def old_frags(windows, swap, fps, L, W, wl, wh, Hs, a0, D):
    """The body of `idlink.frags` as it was before the pieces (only the linker's call is replaced
    by the windows given)."""
    F = {
        k: []
        for k in ('win', 'pid', 'team', 'role', 'first', 'last', 'n_seen', 'feat', 'desc', 'off')
    }
    S = {k: [] for k in ('f', 'box', 'x', 'y')}
    B = {k: [] for k in ('frag', 'first', 'last', 'n', 'feat', 'stage', 'cost')}
    n = 0
    for w, (res, sub) in enumerate(windows):
        by_start = {int(j[2]): (str(j[0]), float(j[3])) for j in res.joins}
        for ident in res.identities:
            ok = ~ident.interp
            if ok.sum() < 3:
                continue
            team = {'team_a': 0, 'team_b': 1}.get(ident.team, 2)
            if team < 2 and swap[w]:
                team = 1 - team
            rows = ident.rows[ok]
            v = sub.feat[rows].astype(np.float64).mean(0)
            idx = np.where(ok)[0]
            idx = np.unique(np.r_[idx[::3], idx[-1]])
            fr, bx = ident.frames[idx].astype(int), ident.boxes[idx].astype(np.float32)
            k = np.clip(fr - a0, 0, len(Hs) - 1)
            feet = np.stack([(bx[:, 0] + bx[:, 2]) / 2, bx[:, 3], np.ones(len(bx))], 1)
            g = np.einsum('ij,njk,nk->ni', D, Hs[k], feet)
            xy = g[:, :2] / g[:, 2:3]
            xy[(fr - a0 < 0) | (fr - a0 >= len(Hs))] = np.nan
            F['win'].append(w)
            F['pid'].append(int(ident.pid))
            F['team'].append(team)
            F['role'].append(idlink.ROLE.get(ident.role, 3))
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
                    B['frag'].append(len(F['win']) - 1)
                    B['first'].append(int(fo[sel][0]))
                    B['last'].append(int(fo[sel][-1]))
                    B['n'].append(int(sel.sum()))
                    B['feat'].append((v / (np.linalg.norm(v) or 1)).astype(np.float16))
                    B['stage'].append(st)
                    B['cost'].append(c)
                f_lo = f_hi
            F['off'].append(n)
            S['f'].append(fr)
            S['box'].append(bx)
            S['x'].append(xy[:, 0].astype(np.float32))
            S['y'].append(xy[:, 1].astype(np.float32))
            n += len(fr)
    F['off'].append(n)
    return dict(
        **{k: np.asarray(v, np.float32 if k == 'feat' else None) for k, v in F.items()},
        **{f's_{k}': np.concatenate(v) for k, v in S.items()},
        **{f'b_{k}': np.asarray(v) for k, v in B.items()},
        fps=float(fps), length_m=L, width_m=W, win_lo=wl, win_hi=wh,
    )  # fmt: skip


def same(a, b):
    assert list(a) == list(b)  # the same keys in the same order: the file is the same file
    for k in a:
        x, y = np.asarray(a[k]), np.asarray(b[k])
        assert x.dtype == y.dtype and x.shape == y.shape, k
        assert np.array_equal(x, y, equal_nan=x.dtype.kind == 'f'), k


def windows(spans=SPANS, empty=()):
    out = []
    for w, (lo, hi) in enumerate(spans):
        out.append(make_window(lo, hi, w + 1, n_ident=0 if w in empty else 5))
    return out


# -- the switch -----------------------------------------------------------------------------------


def test_the_switch_is_on_only_for_one(monkeypatch):
    for value, want in (('1', True), ('0', False), ('', False), ('true', False), ('2', False)):
        monkeypatch.setenv('PIQ_MAP_PIECES', value)
        assert wholemap.pieces_on() is want
    monkeypatch.delenv('PIQ_MAP_PIECES')
    assert wholemap.pieces_on() is False


# -- the arrays: one code for the map and for the re-link -------------------------------------------


@pytest.mark.parametrize('empty', [(), (1,), (0,), (2,)])
def test_the_pieces_assemble_into_what_the_old_frags_loop_made(empty):
    wins = windows(empty=empty)
    Hs, a0, D = camera_args()
    swap = np.array([False, True, True])
    wl, wh = np.array([a for a, _ in SPANS]), np.array([b for _, b in SPANS])
    pieces = [fragpieces.window_pieces(r, s, Hs, a0, D) for r, s in wins]
    got = fragpieces.assemble(pieces, swap, 30.0, 105.0, 68.0, wl, wh)
    want = old_frags(wins, swap, 30.0, 105.0, 68.0, wl, wh, Hs, a0, D)
    same(got, want)
    assert (0 in empty) or np.isnan(
        got['s_x']
    ).any()  # the frames before the camera's start were kept as NaN


def test_a_window_with_no_fragment_carries_only_its_count():
    res, sub = make_window(100, 200, 1, n_ident=0)
    Hs, a0, D = camera_args()
    assert fragpieces.window_pieces(res, sub, Hs, a0, D) == {'n_frag': 0}


def test_the_team_swap_is_the_halves_and_not_the_windows():
    wins = windows()
    Hs, a0, D = camera_args()
    pieces = [fragpieces.window_pieces(r, s, Hs, a0, D) for r, s in wins]
    base = fragpieces.assemble(pieces, np.zeros(3, bool), 30.0, 105.0, 68.0, [0, 1, 2], [1, 2, 3])
    flip = fragpieces.assemble(pieces, np.ones(3, bool), 30.0, 105.0, 68.0, [0, 1, 2], [1, 2, 3])
    known = base['team'] < 2
    assert known.any() and (base['team'][~known] == 2).all()
    assert (flip['team'][known] == 1 - base['team'][known]).all()
    assert (flip['team'][~known] == 2).all()  # unknown stays unknown


# -- the map stamp ----------------------------------------------------------------------------------


def dot_pids(w):
    """The identity each of `part`'s four dots is drawn for: a person with a fragment, a person
    seen on two frames only (no fragment), a guess, and a person with a fragment again."""
    return np.array([(w + 1) * 10, (w + 1) * 10 + 1, -1, (w + 1) * 10 + 4])


def part(w, span, shift=0.0, pieces=True, empty=False):
    lo, hi = span
    n = 4
    cols = dict(
        f=np.arange(lo, lo + n, dtype=np.int32), trk=np.arange(n, dtype=np.int32),
        x=np.full(n, 10.0 + w + shift, np.float32), y=np.full(n, 5.0, np.float32),
        seen=np.ones(n, bool), alpha=np.ones(n, np.float16), team=np.array([0, 1, 2, 0], np.int8),
        role=np.zeros(n, np.int8), slot=np.zeros(n, np.int16),
    )  # fmt: skip
    kit = np.array([[50.0 + 20 * w, 128, 128], [90.0 - 5 * w, 128, 128]])
    done = (lo, hi, cols, kit, np.array([40.0, 60.0]), np.array([4, 4]), (0.0, 0.0))
    if not pieces:
        return done
    res, sub = make_window(lo, hi, w + 1, n_ident=0 if empty else 5)
    Hs, a0, D = camera_args()
    pc = fragpieces.window_pieces(res, sub, Hs, a0, D)
    pc['secs'] = 0.5
    pc['dot_pid'] = dot_pids(w)
    return done + (pc,)


def parts_of(spans=SPANS, **kw):
    return [part(w, s, **kw) for w, s in enumerate(spans)]


@pytest.fixture
def wm(monkeypatch):
    monkeypatch.setattr(wholemap, '_pitch_size', lambda tag: (105.0, 68.0))
    monkeypatch.delenv('PIQ_MAP_PIECES', raising=False)
    monkeypatch.delenv('PIQ_MAP_REL_ALIGN', raising=False)
    return wholemap


def write(tmp_path, tag='zz1', parts=None, atomic=True):
    return wholemap._write(
        tag, parts or parts_of(), 100, 400, 30.0, 100, 400, time.time(), tmp_path, atomic=atomic
    )


def test_the_stamp_of_the_arrays_in_memory_is_the_stamp_of_the_file(wm, tmp_path):
    parts = parts_of()
    cols, kit, side_x, rel, swap, side_ok = wm._join(parts)
    table = wm._table('zz1', cols, parts, kit, side_x, swap, side_ok, 30.0, rel)
    path = write(tmp_path)
    with np.load(path) as z:
        assert fragpieces.map_stamp(z) == fragpieces.map_stamp(table)


def test_the_stamp_follows_the_dots_the_windows_and_the_lightness(wm, tmp_path, monkeypatch):
    base = fragpieces.map_stamp(np.load(write(tmp_path / 'a')))
    assert fragpieces.map_stamp(np.load(write(tmp_path / 'b'))) == base  # the same map, again
    moved = parts_of(shift=0.5)  # every x a half metre along
    assert fragpieces.map_stamp(np.load(write(tmp_path / 'c', parts=moved))) != base
    other = parts_of(SPANS[:2])
    assert fragpieces.map_stamp(np.load(write(tmp_path / 'd', parts=other))) != base
    monkeypatch.setenv('PIQ_MAP_REL_ALIGN', '1')
    rel = [p + (np.array([1.0, -1.0]),) for p in parts_of(pieces=False)]
    assert fragpieces.map_stamp(np.load(write(tmp_path / 'e', parts=rel))) != base  # kit_rel


# -- what the map writes ----------------------------------------------------------------------------


def test_off_the_map_writes_the_one_file_and_ignores_pieces_it_was_handed(wm, tmp_path):
    a = write(tmp_path / 'a', parts=parts_of(pieces=False))
    b = write(tmp_path / 'b', parts=parts_of())  # windows that carry pieces
    assert [p.name for p in a.parent.iterdir()] == ['zz1.npz']
    assert [p.name for p in b.parent.iterdir()] == ['zz1.npz']
    with np.load(a) as za, np.load(b) as zb:
        same({k: za[k] for k in za.files}, {k: zb[k] for k in zb.files})


def test_on_the_map_is_the_same_and_the_pieces_sit_beside_it(wm, tmp_path, monkeypatch):
    off = write(tmp_path / 'off', parts=parts_of(pieces=False))
    monkeypatch.setenv('PIQ_MAP_PIECES', '1')
    on = write(tmp_path / 'on')
    assert sorted(p.name for p in on.parent.iterdir()) == ['zz1.npz', 'zz1_frags.npz']
    with np.load(off) as za, np.load(on) as zb:
        same({k: za[k] for k in za.files}, {k: zb[k] for k in zb.files})
    state, stamp = fragpieces.check(on)
    assert state == 'ok'
    with np.load(on) as z:
        assert stamp == fragpieces.map_stamp(z)


def test_the_pieces_are_what_the_old_frags_loop_makes_on_the_maps_windows(
    wm, tmp_path, monkeypatch
):
    monkeypatch.setenv('PIQ_MAP_PIECES', '1')
    path = write(tmp_path)
    with np.load(path) as m, np.load(fragpieces.pieces_path(path)) as z:
        got = {k: z[k] for k in z.files if k not in fragpieces.NOT_FRAGS}
        swap = m['swap']
        wl, wh = m['win_lo'], m['win_hi']
    Hs, a0, D = camera_args()
    want = old_frags(windows(), swap, 30.0, 105.0, 68.0, wl, wh, Hs, a0, D)
    # the fake windows of `part` use seeds w + 1, as `windows` does
    same(got, want)
    assert swap.any()  # the windows' kits make the map swap one: the swap was in play


def test_a_window_without_pieces_means_no_pieces_file_and_the_map_still_written(
    wm, tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv('PIQ_MAP_PIECES', '1')
    parts = parts_of()
    parts[1] = part(1, SPANS[1], pieces=False)
    path = write(tmp_path, parts=parts)
    assert path.exists() and not fragpieces.pieces_path(path).exists()
    assert 'no pieces saved' in capsys.readouterr().out


def test_a_map_that_could_not_be_written_leaves_pieces_that_never_match_anything(
    wm, tmp_path, monkeypatch
):
    monkeypatch.setenv('PIQ_MAP_PIECES', '1')

    def cut_off(path, *a, **k):
        Path(path).write_bytes(b'PK\x03\x04 half a file')
        raise OSError('disk full')

    monkeypatch.setattr(wm, '_save', cut_off)
    with pytest.raises(OSError):
        write(tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ['zz1_frags.npz']  # no map, no .part
    assert fragpieces.check(tmp_path / 'zz1.npz')[0] == 'bad'  # no map to match: never used
    monkeypatch.undo()
    monkeypatch.setattr(wholemap, '_pitch_size', lambda tag: (105.0, 68.0))
    monkeypatch.setenv('PIQ_MAP_PIECES', '1')
    path = write(tmp_path)  # the run again: both, whole
    assert fragpieces.check(path)[0] == 'ok'


def test_pieces_from_another_build_of_the_map_are_refused(wm, tmp_path, monkeypatch):
    monkeypatch.setenv('PIQ_MAP_PIECES', '1')
    path = write(tmp_path)
    assert fragpieces.check(path)[0] == 'ok'
    monkeypatch.delenv('PIQ_MAP_PIECES')
    write(
        tmp_path, parts=parts_of(shift=0.5, pieces=False)
    )  # the map again, switch off, other dots
    state, why = fragpieces.check(path)
    assert state == 'bad' and 'another build' in why


def test_pieces_older_than_the_files_the_map_was_made_from_are_refused(wm, tmp_path, monkeypatch):
    monkeypatch.setenv('PIQ_MAP_PIECES', '1')
    path = write(tmp_path)
    inp = tmp_path / 'dets.npz'
    inp.write_bytes(b'x')
    pp = fragpieces.pieces_path(path)
    t = pp.stat().st_mtime
    import os

    os.utime(inp, (t - 5, t - 5))
    assert fragpieces.check(path, [inp])[0] == 'ok'
    os.utime(inp, (t + 5, t + 5))
    state, why = fragpieces.check(path, [inp])
    assert state == 'bad' and 'older' in why


def test_a_cut_off_pieces_file_is_not_taken(wm, tmp_path, monkeypatch):
    monkeypatch.setenv('PIQ_MAP_PIECES', '1')
    path = write(tmp_path)
    pp = fragpieces.pieces_path(path)
    pp.write_bytes(pp.read_bytes()[:-500])
    assert fragpieces.check(path)[0] == 'bad'


def test_a_pieces_file_is_whole_or_not_there(tmp_path, monkeypatch):
    def fail(path, **arrays):
        Path(path).write_bytes(b'PK half')
        raise OSError('disk full')

    monkeypatch.setattr(np, 'savez', fail)
    with pytest.raises(OSError):
        fragpieces.save(tmp_path / 'm_frags.npz', {'a': np.zeros(3)}, 'stamp')
    assert list(tmp_path.iterdir()) == []


# -- the dynamic pool: resume, a half already mapped, a redone window ---------------------------------


class Worker:
    """Stands in for a map process: the window's result at once; windows in `fail` are errors."""

    ran: list = []
    fail: set = set()
    shift = 0.0

    def __init__(self, ctx=None):
        self.task, self.started_at, self.res = None, 0.0, None

    def start_task(self, task):
        Worker.ran.append(task)
        tag, lo, hi = task
        w = SPANS.index((lo, hi))
        if task in Worker.fail:
            self.res = ('error', 'boom')
        else:
            self.res = ('ok', part(w, (lo, hi), Worker.shift, pieces=wholemap.pieces_on()))

    def poll(self):
        return self.res

    def alive(self):
        return True

    def stop(self):
        pass


@pytest.fixture
def dyn(wm, monkeypatch, tmp_path):
    from pitchiq.balltrack import camera
    from pitchiq.experiments import player_lab

    monkeypatch.setattr(wm, '_W', {})
    monkeypatch.setattr(wm, 'video_of', lambda tag: None)
    monkeypatch.setattr(wm, '_plan', lambda tag, win_s, lo, hi: (100, 400, 30.0, 100, 400, SPANS))
    monkeypatch.setattr(wm, '_ProcWorker', Worker)
    monkeypatch.setattr(wm, '_cache_needed', lambda tag: False)
    monkeypatch.setattr(wm, '_inputs', lambda tag: [])
    monkeypatch.setattr(camera, 'ensure', lambda tag: None)
    monkeypatch.setattr(player_lab, 'feature_cache', lambda tag: tmp_path)
    Worker.ran, Worker.fail, Worker.shift = [], set(), 0.0

    class Fast(mapsched.Scheduler):
        def run(self, sleep=lambda s: None, tick_s=0.0):
            return super().run(sleep, tick_s)

    monkeypatch.setattr(mapsched, 'Scheduler', Fast)

    def go(tags=('zz1', 'zz2')):
        return wm.run_dynamic(list(tags), procs=2, free_gb=lambda: 60.0, out=tmp_path)

    return go, tmp_path


def names(d):
    return sorted(p.name for p in d.iterdir())


def test_dynamic_off_writes_no_pieces_and_does_no_extra_work(dyn):
    go, out = dyn
    go()
    assert names(out) == ['zz1.npz', 'zz2.npz'] and len(Worker.ran) == 6


def test_dynamic_on_writes_each_halfs_pieces_with_its_map(dyn, monkeypatch):
    go, out = dyn
    monkeypatch.setenv('PIQ_MAP_PIECES', '1')
    go()
    assert names(out) == ['zz1.npz', 'zz1_frags.npz', 'zz2.npz', 'zz2_frags.npz']
    assert all(fragpieces.check(out / f'{t}.npz')[0] == 'ok' for t in ('zz1', 'zz2'))


def test_a_stopped_run_resumes_and_the_finished_half_keeps_its_files(dyn, monkeypatch):
    go, out = dyn
    monkeypatch.setenv('PIQ_MAP_PIECES', '1')
    Worker.fail = {('zz2', 300, 400)}  # the last window of the second half errors
    with pytest.raises(mapsched.SchedulerError):
        go()
    assert 'zz1.npz' in names(out) and 'zz1_frags.npz' in names(out)
    assert not [n for n in names(out) if n.startswith('zz2') or '.part' in n]  # nothing of zz2
    before = {n: (out / n).read_bytes() for n in names(out)}
    Worker.ran, Worker.fail = [], set()
    go()
    assert {t[0] for t in Worker.ran} == {'zz2'} and len(Worker.ran) == 3
    assert all((out / n).read_bytes() == b for n, b in before.items())  # zz1 not written again
    assert names(out) == ['zz1.npz', 'zz1_frags.npz', 'zz2.npz', 'zz2_frags.npz']


def test_a_stop_between_the_pieces_and_the_map_remaps_the_half_whole(dyn, monkeypatch):
    go, out = dyn
    monkeypatch.setenv('PIQ_MAP_PIECES', '1')
    go(('zz1',))
    (out / 'zz1.npz').unlink()  # the run stopped after the pieces, before the map
    Worker.ran = []
    go(('zz1',))
    assert len(Worker.ran) == 3 and fragpieces.check(out / 'zz1.npz')[0] == 'ok'


def test_a_half_mapped_before_the_switch_gets_pieces_and_its_map_is_not_touched(
    dyn, monkeypatch, capsys
):
    go, out = dyn
    go()  # switch off, as every half finished before this existed
    before = {n: (out / n).read_bytes() for n in names(out)}
    mtimes = {n: (out / n).stat().st_mtime_ns for n in names(out)}
    Worker.ran = []
    go()
    assert Worker.ran == []  # off: a finished half is left alone, as before
    monkeypatch.setenv('PIQ_MAP_PIECES', '1')
    go()
    assert len(Worker.ran) == 6  # on: the windows again, for the pieces only
    assert 'pieces only' in capsys.readouterr().out
    for t in ('zz1', 'zz2'):
        assert (out / f'{t}.npz').read_bytes() == before[f'{t}.npz']
        assert (out / f'{t}.npz').stat().st_mtime_ns == mtimes[f'{t}.npz']
        assert fragpieces.check(out / f'{t}.npz')[0] == 'ok'
    Worker.ran = []
    go()
    assert Worker.ran == []  # and now it is whole: left alone again


def test_pieces_are_not_saved_for_a_map_the_windows_no_longer_give(dyn, monkeypatch, capsys):
    go, out = dyn
    go(('zz1',))
    before = (out / 'zz1.npz').read_bytes()
    monkeypatch.setenv('PIQ_MAP_PIECES', '1')
    Worker.shift = 0.5  # the inputs changed without the map being made again
    go(('zz1',))
    assert (out / 'zz1.npz').read_bytes() == before
    assert not (out / 'zz1_frags.npz').exists()
    out_text = capsys.readouterr().out
    assert 'no pieces saved' in out_text and ': pieces only,' not in out_text


def test_a_cut_off_map_is_made_again_with_its_pieces(dyn, monkeypatch):
    go, out = dyn
    monkeypatch.setenv('PIQ_MAP_PIECES', '1')
    go(('zz1',))
    assert (out / 'zz1_frags.npz').exists()
    (out / 'zz1.npz').write_bytes((out / 'zz1.npz').read_bytes()[:-300])  # cut off: not complete
    Worker.shift = 0.5  # and made again from other dots
    go(('zz1',))
    state = fragpieces.check(out / 'zz1.npz')
    assert state[0] == 'ok'  # the pieces were remade with the map, in one pass


def test_a_window_that_is_redone_replaces_the_first_result(wm, tmp_path, monkeypatch):
    """The pool keeps `got[tag][lo]`: a window sent again overwrites. The half is written once, from
    the last result of each window, so the pieces are of the same run as the dots."""
    monkeypatch.setenv('PIQ_MAP_PIECES', '1')
    first = parts_of(shift=0.5)
    last = parts_of()
    got = {p[0]: p for p in first}
    got.update({p[0]: p for p in last})  # redone
    path = write(tmp_path, parts=[got[a] for a, _ in SPANS])
    ref = write(tmp_path / 'ref', parts=parts_of())
    with np.load(path) as a, np.load(ref) as b:
        assert fragpieces.map_stamp(a) == fragpieces.map_stamp(b)
    assert fragpieces.check(path)[0] == 'ok'


# -- idlink frags -------------------------------------------------------------------------------------


@pytest.fixture
def idl(wm, tmp_path, monkeypatch):
    """A map with its pieces, and a stand-in linker that returns the same windows."""
    monkeypatch.setattr(wholemap, '_inputs', lambda tag: [])
    mapdir = tmp_path / 'map'
    monkeypatch.setenv('PIQ_MAP_PIECES', '1')
    path = write(mapdir)
    monkeypatch.delenv('PIQ_MAP_PIECES')
    Hs, a0, _ = camera_args()
    cam = tmp_path / 'zz1_camera.npz'
    np.savez(cam, abs=np.arange(a0, a0 + len(Hs)), H=Hs)
    from pitchiq.balltrack import camera

    monkeypatch.setattr(camera, 'path', lambda tag: str(cam))
    monkeypatch.setattr(idlink, 'HG', tmp_path / 'hyb')
    called = []
    wins = windows()

    class Det:
        frame = np.arange(100, 400)

    fake_pl = type(sys)('player_lab')
    fake_pl.load_detections = lambda tag: (Det(), {})
    fake_sp = type(sys)('spotlab')
    fake_sp._subset = lambda det, m: wins[0][1]
    fake_sp.linked = lambda tag, det, meta, spans: (
        called.append(spans) or iter([r for r, _ in wins])
    )
    import pitchiq.experiments as ex

    for nm, mod in (('player_lab', fake_pl), ('spotlab', fake_sp)):
        monkeypatch.setitem(sys.modules, f'pitchiq.experiments.{nm}', mod)
        monkeypatch.setattr(ex, nm, mod, raising=False)
    return path, mapdir, tmp_path / 'out', called, cam


def frags_file(out):
    with np.load(out / 'frags_zz1.npz') as z:
        return {k: z[k] for k in z.files}


def test_frags_uses_the_pieces_and_does_not_link(idl, capsys):
    path, mapdir, out, called, _ = idl
    idlink.frags('zz1', map_dir=mapdir, out_dir=out)
    assert called == []  # no linker, no detections, no camera
    assert 'pieces from the map' in capsys.readouterr().out
    got = frags_file(out)
    assert not set(fragpieces.NOT_FRAGS) & set(got)  # the dot ids are the map's, not the joiner's
    Hs, a0, D = camera_args()
    with np.load(path) as m:
        want = old_frags(
            windows(), m['swap'], 30.0, 105.0, 68.0, m['win_lo'], m['win_hi'], Hs, a0, D
        )
    same(got, want)


def test_frags_links_again_when_the_map_saved_no_pieces_and_makes_the_same_file(idl, capsys):
    path, mapdir, out, called, _ = idl
    idlink.frags('zz1', map_dir=mapdir, out_dir=out / 'pieces')
    fragpieces.pieces_path(path).unlink()
    idlink.frags('zz1', map_dir=mapdir, out_dir=out / 'relink')
    assert len(called) == 1
    assert 'linking the half again' in capsys.readouterr().out
    with (
        np.load(out / 'pieces' / 'frags_zz1.npz') as a,
        np.load(out / 'relink' / 'frags_zz1.npz') as b,
    ):
        same({k: a[k] for k in a.files}, {k: b[k] for k in b.files})


def test_frags_stops_on_pieces_of_another_build_and_writes_nothing(idl, monkeypatch):
    path, mapdir, out, called, _ = idl
    write(mapdir, parts=parts_of(shift=0.5, pieces=False))  # the map made again, switch off
    with pytest.raises(SystemExit) as e:
        idlink.frags('zz1', map_dir=mapdir, out_dir=out)
    assert 'another build' in str(e.value)
    assert called == [] and not out.exists()


def test_frags_names_the_camera_file_it_read(idl, capsys):
    path, mapdir, out, called, cam = idl
    fragpieces.pieces_path(path).unlink()
    idlink.frags('zz1', map_dir=mapdir, out_dir=out)
    assert f'camera from {cam}' in capsys.readouterr().out


def test_the_camera_file_comes_first_and_the_old_one_only_where_it_is_missing(
    tmp_path, monkeypatch
):
    from pitchiq.balltrack import camera

    new, old = tmp_path / 'zz1_camera.npz', tmp_path / 'hyb' / 'zz1_smooth2.npz'
    old.parent.mkdir()
    Hn, Ho = np.full((4, 3, 3), 1.0), np.full((4, 3, 3), 2.0)
    monkeypatch.setattr(camera, 'path', lambda tag: str(new))
    monkeypatch.setattr(idlink, 'HG', old.parent)
    with pytest.raises(FileNotFoundError) as e:
        idlink._camera('zz1')
    assert 'neither' in str(e.value) and 'smooth2' in str(e.value)
    np.savez(old, abs=np.arange(7, 11), H=Ho)
    H, a0, src = idlink._camera('zz1')
    assert src == old and a0 == 7 and (H == 2.0).all()  # only the old one exists
    np.savez(new, abs=np.arange(5, 9), H=Hn)
    H, a0, src = idlink._camera('zz1')
    assert src == new and a0 == 5 and (H == 1.0).all()  # both: the camera file


# -- the worker: one window ---------------------------------------------------------------------------


@pytest.fixture
def one(wm, monkeypatch):
    """`wholemap._one` with a fake linker, a fake map and a fake camera."""
    import pitchiq.experiments as ex

    res, sub = make_window(100, 200, 1)
    Hs, a0, D = camera_args()

    class Det:
        frame = np.arange(100, 400)

    class Td:
        def at(self, f):
            return []

    fake_pl = type(sys)('player_lab')
    fake_pl.run_variant = lambda *a, **k: (None, res)
    fake_sp = type(sys)('spotlab')
    fake_sp._subset = lambda det, m: sub
    for nm, mod in (('player_lab', fake_pl), ('spotlab', fake_sp)):
        monkeypatch.setitem(sys.modules, f'pitchiq.experiments.{nm}', mod)
        monkeypatch.setattr(ex, nm, mod, raising=False)

    class Cam:
        H, abs, length_m, width_m = Hs, np.arange(a0, a0 + len(Hs)), 105.0, 68.0

    monkeypatch.setattr(wholemap, 'pitch_map', lambda cam, r, lo, hi: (Td(), None))
    monkeypatch.setattr(wholemap, '_W', dict(det=Det(), meta={}, proj=None, pitch=None, cam=Cam()))
    return res, sub, (Hs, a0, D)


def test_a_worker_off_returns_the_seven_fields_and_computes_no_pieces(one, monkeypatch):
    def boom(*a, **k):
        raise AssertionError('pieces computed with the switch off')

    monkeypatch.setattr(fragpieces, 'window_pieces', boom)
    r = wholemap._one((100, 200))
    assert len(r) == 7 and wholemap._pieces_of(r) is None


def test_a_worker_on_adds_its_pieces_as_the_last_field_and_leaves_the_rest(one, monkeypatch):
    res, sub, (Hs, a0, D) = one
    off = wholemap._one((100, 200))
    monkeypatch.setenv('PIQ_MAP_PIECES', '1')
    on = wholemap._one((100, 200))
    assert len(on) == 8 and on[:7] != () and on[0] == off[0] and on[1] == off[1]
    assert all(np.array_equal(on[2][k], off[2][k]) for k in off[2])
    assert np.array_equal(on[3], off[3], equal_nan=True) and np.array_equal(on[5], off[5])
    pc = wholemap._pieces_of(on)
    want = fragpieces.window_pieces(res, sub, Hs, a0, D)
    assert pc.pop('secs') >= 0
    assert pc.pop('dot_pid').shape == (0,)  # this fake map has no dots
    same(pc, want)
    monkeypatch.setenv('PIQ_MAP_REL_ALIGN', '1')
    both = wholemap._one((100, 200))  # the lightness field keeps its place, the pieces stay last
    assert len(both) == 9 and wholemap._pieces_of(both) is not None
    assert np.isfinite(both[7]).any()  # field 8 is the lightness, an array


def test_both_switches_on_the_lightness_and_the_pieces_both_reach_the_files(
    wm, tmp_path, monkeypatch
):
    monkeypatch.setenv('PIQ_MAP_REL_ALIGN', '1')
    monkeypatch.setenv('PIQ_MAP_PIECES', '1')
    parts = []
    for p in parts_of():
        parts.append(p[:7] + (np.array([5.0, -5.0]),) + p[7:])  # rel, then the pieces
    path = write(tmp_path, parts=parts)
    with np.load(path) as z:
        assert 'kit_rel' in z.files
    assert fragpieces.check(path)[0] == 'ok'


# -- the pieces are optional: they never take the map down --------------------------------------------


def test_a_worker_whose_pieces_fail_still_returns_its_map_window(one, monkeypatch, capsys):
    off = wholemap._one((100, 200))
    monkeypatch.setenv('PIQ_MAP_PIECES', '1')

    def broken(*a, **k):
        raise ValueError('odd linker result')

    monkeypatch.setattr(fragpieces, 'window_pieces', broken)
    r = wholemap._one((100, 200))
    assert len(r) == 7 and wholemap._pieces_of(r) is None  # no pieces, the window as it was
    assert r[0] == off[0] and np.array_equal(r[3], off[3], equal_nan=True)
    assert 'no pieces (ValueError: odd linker result)' in capsys.readouterr().out

    def full(*a, **k):
        raise MemoryError

    monkeypatch.setattr(fragpieces, 'window_pieces', full)
    with pytest.raises(
        MemoryError
    ):  # a full PC is the scheduler's to handle (it puts the window back)
        wholemap._one((100, 200))


def test_pieces_left_by_an_older_map_are_removed_when_the_new_ones_cannot_be_made(
    wm, tmp_path, monkeypatch
):
    monkeypatch.setenv('PIQ_MAP_PIECES', '1')
    path = write(tmp_path)
    pp = fragpieces.pieces_path(path)
    assert pp.exists()
    parts = parts_of(shift=0.5)
    parts[1] = part(1, SPANS[1], shift=0.5, pieces=False)
    write(tmp_path, parts=parts)  # the map again, a window without its pieces
    assert not pp.exists() and fragpieces.check(path)[0] == 'absent'  # frags links again, loud-free


# -- the dots' pieces: which fragment each dot of the map is drawn for -------------------------------


def downgrade_to_v1(pp):
    """The pieces file as commit 1c92ce4 wrote it: no dot ids, version 1."""
    with np.load(pp) as z:
        keep = {k: z[k] for k in z.files if k not in (fragpieces.DOT_KEY, 'pieces_version')}
    np.savez(pp, pieces_version=1, **keep)


def dot_ids(path):
    state, ids = fragpieces.dot_pieces(path)
    assert state == 'ok', ids
    return ids


def test_each_dot_is_linked_to_its_own_fragment_across_window_borders(wm, tmp_path, monkeypatch):
    monkeypatch.setenv('PIQ_MAP_PIECES', '1')
    path = write(tmp_path)
    ids = dot_ids(path)
    assert ids.dtype == np.int32 and len(ids) == 12  # three windows of four dots, the map's order
    with np.load(fragpieces.pieces_path(path)) as z:
        win, pid = z['win'], z['pid']
    # each window has four fragments (the person seen on two frames has none): 0..3, 4..7, 8..11
    want = [(w, (w + 1) * 10 + i) for w in range(3) for i in (0, 4)]
    got = [(int(win[r]), int(pid[r])) for r in ids if r >= 0]
    assert got == want
    assert list(ids[:4]) == [0, -1, -1, 3] and list(ids[4:8]) == [4, -1, -1, 7]
    assert list(ids[8:]) == [8, -1, -1, 11]  # a later window's rows follow the earlier ones'


def test_a_dot_has_no_piece_when_it_is_a_guess_or_its_person_is_too_short(
    wm, tmp_path, monkeypatch
):
    monkeypatch.setenv('PIQ_MAP_PIECES', '1')
    ids = dot_ids(write(tmp_path))
    assert (ids[[1, 5, 9]] == fragpieces.NO_PIECE).all()  # seen on two frames: no fragment
    assert (ids[[2, 6, 10]] == fragpieces.NO_PIECE).all()  # a guess: no identity at all


def test_a_window_without_fragments_leaves_the_others_rows_alone(wm, tmp_path, monkeypatch):
    monkeypatch.setenv('PIQ_MAP_PIECES', '1')
    parts = parts_of()
    parts[1] = part(1, SPANS[1], empty=True)  # the middle window links nobody
    ids = dot_ids(write(tmp_path, parts=parts))
    assert list(ids[4:8]) == [-1, -1, -1, -1]
    assert list(ids[:4]) == [0, -1, -1, 3] and list(ids[8:]) == [4, -1, -1, 7]


def test_a_pid_two_fragments_share_gives_no_piece_rather_than_a_guess():
    one = {'n_frag': 3, 'pid': np.array([5, 7, 7]), 'dot_pid': np.array([5, 7, -1, 9])}
    nxt = {'n_frag': 1, 'pid': np.array([7]), 'dot_pid': np.array([7])}
    assert list(fragpieces.dot_links([one, nxt])) == [0, -1, -1, -1, 3]


def test_a_window_that_names_no_dots_or_the_wrong_number_saves_no_pieces(
    wm, tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv('PIQ_MAP_PIECES', '1')
    parts = parts_of()
    del parts[1][7]['dot_pid']
    path = write(tmp_path / 'a', parts=parts)
    assert path.exists() and not fragpieces.pieces_path(path).exists()
    parts = parts_of()
    parts[2][7]['dot_pid'] = parts[2][7]['dot_pid'][:3]  # one dot short
    path = write(tmp_path / 'b', parts=parts)
    assert path.exists() and not fragpieces.pieces_path(path).exists()
    assert capsys.readouterr().out.count('no pieces saved') == 2


@pytest.fixture
def real_dots(one, monkeypatch):
    """`_one` on a fake map whose dots are real `topdown.Dot`s, put through the map's own drop and
    cap steps: frame 125 has a held double of a boxed teammate (dropped), a keeper whose person has
    no fragment and a guess; frame 126 a held player alone (kept: filled); frame 127 two seen
    players and a guess over the cap (the guess goes)."""
    res, sub, _ = one
    i0, i1, i3, i4 = (res.identities[k] for k in (0, 1, 3, 4))
    i4.team = 'team_a'
    i4.interp[20:30] = True  # frames 120..129: held, no box
    PL = ('team_a', topdown.PLAYER)

    def dots(f):
        guess = topdown.Dot(40.0, 40.0, False, 0.3, PL, None, 0, track=9)
        if f == 125:
            return [
                topdown.Dot(10.0, 10.0, True, 1.0, PL, i0, 0, track=0),
                topdown.Dot(10.4, 10.0, True, 1.0, PL, i4, 1, track=1),  # held double
                topdown.Dot(50.0, 50.0, True, 1.0, ('team_b', topdown.KEEPER), i1, 2, track=2),
                guess,
            ]
        if f == 126:
            return [topdown.Dot(20.0, 20.0, True, 1.0, PL, i4, 1, track=1)]
        if f == 127:
            return [
                topdown.Dot(10.0, 10.0, True, 1.0, PL, i0, 0, track=0),
                topdown.Dot(30.0, 30.0, True, 1.0, PL, i3, 3, track=3),
                guess,
            ]
        return []

    class Td:
        def at(self, f):
            kept = topdown.drop_held_doubles(dots(f), f, 1.0)
            return topdown.cap_teams(kept, res, f, 2)

    monkeypatch.setattr(wholemap, 'pitch_map', lambda cam, r, lo, hi: (Td(), None))
    return res


def test_dots_dropped_by_the_map_take_no_id_with_them(real_dots, monkeypatch):
    monkeypatch.setenv('PIQ_MAP_PIECES', '1')
    r = wholemap._one((100, 200))
    cols = r[2]
    assert list(cols['f']) == [
        125,
        125,
        125,
        126,
        127,
        127,
    ]  # the double and the capped guess are gone
    assert list(wholemap._pieces_of(r)['dot_pid']) == [10, 11, -1, 14, 10, 13]


def test_the_map_is_the_same_with_the_switch_on_and_the_ids_are_only_extra(real_dots, monkeypatch):
    off = wholemap._one((100, 200))
    monkeypatch.setenv('PIQ_MAP_PIECES', '1')
    on = wholemap._one((100, 200))
    assert len(off) == 7 and len(on) == 8 and wholemap._pieces_of(off) is None
    assert list(off[2]) == list(on[2]) and len(off[2]['f']) == 6
    for k in off[2]:
        assert off[2][k].dtype == on[2][k].dtype and np.array_equal(off[2][k], on[2][k]), k
    assert np.array_equal(off[3], on[3], equal_nan=True) and np.array_equal(off[5], on[5])


def test_a_dot_filled_while_its_person_was_unboxed_keeps_the_persons_piece(
    real_dots, wm, tmp_path, monkeypatch
):
    monkeypatch.setenv('PIQ_MAP_PIECES', '1')
    parts = [wholemap._one((100, 200)), part(1, SPANS[1]), part(2, SPANS[2])]
    path = write(tmp_path, parts=parts)
    ids = dot_ids(path)
    with np.load(fragpieces.pieces_path(path)) as z:
        win, pid, first, last = z['win'], z['pid'], z['first'], z['last']
    assert len(ids) == 6 + 8
    # frame 126: held, its person has a fragment (pid 14, window 0, its row 3); frames 120..129 unboxed
    assert ids[3] == 3 and (win[3], pid[3]) == (0, 14)
    assert first[3] <= 126 <= last[3]
    assert list(ids[:6]) == [0, -1, -1, 3, 0, 2]  # the keeper's person and the guesses: none
    assert list(ids[6:10]) == [4, -1, -1, 7] and list(ids[10:]) == [8, -1, -1, 11]  # next windows


def test_the_map_file_is_the_same_with_the_ids_saved(real_dots, wm, tmp_path, monkeypatch):
    parts_off = [
        wholemap._one((100, 200)),
        part(1, SPANS[1], pieces=False),
        part(2, SPANS[2], pieces=False),
    ]
    off = write(tmp_path / 'off', parts=parts_off)
    monkeypatch.setenv('PIQ_MAP_PIECES', '1')
    parts_on = [wholemap._one((100, 200)), part(1, SPANS[1]), part(2, SPANS[2])]
    on = write(tmp_path / 'on', parts=parts_on)
    assert sorted(p.name for p in on.parent.iterdir()) == ['zz1.npz', 'zz1_frags.npz']
    with np.load(off) as a, np.load(on) as b:
        same({k: a[k] for k in a.files}, {k: b[k] for k in b.files})  # no dot_frag in the map


def test_off_there_are_no_dot_ids_and_the_reader_says_absent(wm, tmp_path):
    path = write(tmp_path)
    assert [p.name for p in tmp_path.iterdir()] == ['zz1.npz']
    state, why = fragpieces.dot_pieces(path)
    assert state == 'absent' and 'does not exist' in why


def test_a_pieces_file_from_before_the_ids_is_incomplete_not_an_error(wm, tmp_path, monkeypatch):
    monkeypatch.setenv('PIQ_MAP_PIECES', '1')
    path = write(tmp_path)
    downgrade_to_v1(fragpieces.pieces_path(path))
    state, why = fragpieces.dot_pieces(path)
    assert state == 'incomplete' and 'no dot ids' in why
    assert fragpieces.check(path, need_dots=True)[0] == 'incomplete'
    assert fragpieces.check(path)[0] == 'ok'  # `frags` can still use the pieces themselves
    with np.load(fragpieces.pieces_path(path)) as z:
        assert fragpieces.DOT_KEY not in z.files


def test_a_version_2_file_without_the_ids_is_incomplete_too(wm, tmp_path, monkeypatch):
    monkeypatch.setenv('PIQ_MAP_PIECES', '1')
    path = write(tmp_path)
    pp = fragpieces.pieces_path(path)
    with np.load(pp) as z:
        keep = {k: z[k] for k in z.files if k != fragpieces.DOT_KEY}
    np.savez(pp, **keep)
    assert fragpieces.dot_pieces(path)[0] == 'incomplete'


def test_frags_still_takes_a_version_1_file_and_leaves_the_ids_out(idl, capsys):
    path, mapdir, out, called, _ = idl
    downgrade_to_v1(fragpieces.pieces_path(path))
    idlink.frags('zz1', map_dir=mapdir, out_dir=out)
    assert called == [] and 'pieces from the map' in capsys.readouterr().out
    assert fragpieces.DOT_KEY not in frags_file(out)


def test_ids_are_never_read_against_another_build_of_the_map(wm, tmp_path, monkeypatch):
    monkeypatch.setenv('PIQ_MAP_PIECES', '1')
    path = write(tmp_path)
    assert fragpieces.dot_pieces(path)[0] == 'ok'
    monkeypatch.delenv('PIQ_MAP_PIECES')
    write(tmp_path, parts=parts_of(shift=0.5, pieces=False))  # other dots, same file name
    state, why = fragpieces.dot_pieces(path)
    assert state == 'bad' and 'another build' in why


def tamper(path, **changes):
    pp = fragpieces.pieces_path(path)
    with np.load(pp) as z:
        arrays = {k: z[k] for k in z.files}
    arrays.update(changes)
    np.savez(pp, **arrays)


@pytest.mark.parametrize(
    'ids, what',
    [
        (np.arange(11, dtype=np.int32), 'dot ids for'),  # one dot short
        (np.full(12, 99, np.int32), 'outside'),  # a row that is no fragment
        (
            np.array([4, -1, -1, 3] + [-1] * 8, np.int32),
            'another window',
        ),  # window 1's piece on window 0
    ],
)
def test_ids_that_do_not_fit_the_map_are_bad_and_never_returned(
    wm, tmp_path, monkeypatch, ids, what
):
    monkeypatch.setenv('PIQ_MAP_PIECES', '1')
    path = write(tmp_path)
    tamper(path, **{fragpieces.DOT_KEY: ids})
    state, why = fragpieces.dot_pieces(path)
    assert state == 'bad' and what in why


def test_dynamic_maps_a_version_1_half_again_for_its_ids_and_leaves_the_map_alone(
    dyn, monkeypatch, capsys
):
    go, out = dyn
    monkeypatch.setenv('PIQ_MAP_PIECES', '1')
    go()
    before = {n: (out / n).read_bytes() for n in ('zz1.npz', 'zz2.npz')}
    for t in ('zz1', 'zz2'):
        downgrade_to_v1(out / f'{t}_frags.npz')
    Worker.ran = []
    go()
    assert len(Worker.ran) == 6 and 'no dot ids' in capsys.readouterr().out
    for t in ('zz1', 'zz2'):
        assert (out / f'{t}.npz').read_bytes() == before[f'{t}.npz']
        assert fragpieces.dot_pieces(out / f'{t}.npz')[0] == 'ok'
    Worker.ran = []
    go()
    assert Worker.ran == []  # whole now
