"""The ball step's four shortcuts (balltrack/ball_fast.py); no card, video or data here."""

import contextlib
import importlib.util
import json
import os
import sys
import types
from pathlib import Path

import numpy as np

import pytest

from pitchiq import extras
from pitchiq.balltrack import ball17, ball_fast, ballgate, tapnext_bridge
from pitchiq.cli import process_match as pm

PUSH = Path(__file__).resolve().parents[1] / 'pitchiq' / 'experiments' / 'ballpush'

# picks at 0, 2, 5, 9, 11: gaps of 1 (slow), 2 (slow), 3, and 1 (fast: 40 px a frame)
PICKS = {0: 100.0, 2: 120.0, 5: 135.0, 9: 147.0, 11: 227.0}
SLOW = [(0, 2), (2, 5)]
TRACKED = [(5, 9), (9, 11)]


def half(air_frame=None):
    x = np.full(12, np.nan)
    src = np.zeros(12, np.int8)
    for i, v in PICKS.items():
        x[i], src[i] = v, 1
    return dict(lo=1000, x=x, y=x * 0 + 50, src=src, cont=np.zeros(12, bool))


@pytest.fixture(autouse=True)
def unset(monkeypatch):
    monkeypatch.delenv(ball_fast.ENV, raising=False)


def switch(monkeypatch, fast):
    monkeypatch.setenv(ball_fast.ENV, '1' if fast else '0')


@pytest.fixture
def tn(tmp_path, monkeypatch):
    """tnclick.py imported with a made-up data folder."""
    fit = tmp_path / 'pipe' / 'ballfit'
    fit.mkdir(parents=True)
    (fit / 'halfvideo.json').write_text(
        json.dumps({t: ['v'] for t in ('nb1', 'pi2', 'wh2', 'co2', 'wb1')})
    )
    common = types.ModuleType('common')
    common.PIPE = str(tmp_path / 'pipe')
    common.CODE_BT = str(tmp_path / 'bt')
    common.OUT = str(tmp_path / 'out')
    common.HELD, common.DEV = ['zz1'], []
    monkeypatch.setitem(sys.modules, 'common', common)
    monkeypatch.setattr(sys, 'path', list(sys.path))
    spec = importlib.util.spec_from_file_location('tnclick', PUSH / 'tnclick.py')
    m = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, 'tnclick', m)
    spec.loader.exec_module(m)
    m.ALLGAPS, m.TN_TAGS = True, []
    return m


def test_the_switch(monkeypatch):
    assert ball_fast.on() and ball_fast.DEFAULT == '1'  # the owner's decision, 2026-12-27
    for v, want in (('', True), ('0', False), ('1', True)):
        monkeypatch.setenv(ball_fast.ENV, v)
        assert ball_fast.on() is want
    assert ball_fast.on({}) is True


def test_constants_and_epochs_for_each_value():
    assert ball17.rounds(False) == (1, 2, 3) and ball17.rounds(True) == (1, 3)
    assert ball17.fit_args(False) is ball17.FIT_ARGS
    assert ball17.FIT_ARGS['epochs'] == 12 and 'card' not in ball17.FIT_ARGS
    assert ball17.fit_args(True) == dict(ball17.FIT_ARGS, epochs=8, card=True)
    assert [ball17.round_cal(r, False) for r in (1, 2, 3)] == list(ball17.ROUND_CAL.values())
    assert ball17.round_cal(1, True) == (0.6328501124086522, -1.4319971109179557)
    assert ball17.round_cal(3, True) == (0.563317107894921, -1.5507052924615938)


@pytest.mark.parametrize('fast', [False, True])
def test_the_fit_gets_the_settings(tmp_path, monkeypatch, fast):
    switch(monkeypatch, fast)
    seen = []
    held = types.ModuleType('held')
    held.T1 = types.SimpleNamespace(base_data=print)
    held.T2 = types.SimpleNamespace(click_rows=print, pseudo_rows=print)
    held.HGAMES = ['nb']
    held.fit = seen.append
    monkeypatch.setitem(sys.modules, 'held', held)
    monkeypatch.setattr(sys, 'path', list(sys.path))
    ball17._fit('zz', 'zz1', str(tmp_path), str(tmp_path), 'r1s0', '0')
    assert seen[0].epochs == (8 if fast else 12) and getattr(seen[0], 'card', False) is fast


@pytest.mark.parametrize('fast', [False, True])
def test_the_rounds_and_what_each_mines_under(tmp_path, monkeypatch, fast):
    switch(monkeypatch, fast)
    g = ball17.Game('zz', ['zz1'], str(tmp_path / 'bt'), work=str(tmp_path / 'w'))
    mined = {}
    monkeypatch.setattr(g, 'run', lambda what, args, cwd, env: mined.update({what: env}))
    monkeypatch.setattr(g, 'pieces', lambda: [])
    monkeypatch.setattr(g, 'finish', lambda r: os.makedirs(g.scores_dir(r)))
    for name in ('caches', 'replay', 'bridges', 'merge'):
        monkeypatch.setattr(g, name, lambda *a: None)
    g.go(three_d=False)
    under = {k: v['ST_OOF'] for k, v in mined.items()}
    r1, r2 = g.scores_dir(1), g.scores_dir(2)
    if fast:
        assert under == {'mine_r1': g.bt, 'mine_r3': r1}
    else:
        assert under == {'mine_r1': g.bt, 'mine_r2': r1, 'mine_r3': r2}
    assert all(e[ball_fast.ENV] == ('1' if fast else '0') for e in mined.values())
    assert os.path.exists(os.path.join(g.W, ball17.MODE_FILE)) is fast


@pytest.mark.parametrize('fast', [False, True])
def test_the_scores_use_the_switch_s_constants(tmp_path, monkeypatch, fast):
    switch(monkeypatch, fast)
    bt, w = tmp_path / 'bt', tmp_path / 'w'
    monkeypatch.setattr(sys, 'path', list(sys.path))
    g = ball17.Game('zz', ['zz1'], str(bt), work=str(w))
    bt.mkdir()
    raw = np.float32([0.5, -2.0])
    np.savez(bt / 'zz1_q000.npz')
    np.savez(bt / 'zz1_q000cls.npz', f=[1, 1], j=[0, 1], p=np.float32([9, 9]))
    (w / 'cache').mkdir()
    np.savez(w / 'cache' / 'zz1_q000.npz', f=[1, 1], j=[0, 1])
    for s in ball17.SEEDS:
        os.makedirs(w / 'runs' / ('r3s%d' % s) / 'raw')
        np.save(w / 'runs' / ('r3s%d' % s) / 'raw' / 'zz1_q000.npy', raw)
    g.finish(3)
    a, b = ball17.round_cal(3, fast)
    got = np.load(w / 'r3' / 'zz1_q000cls.npz')['p']
    assert np.allclose(got, a * raw + b)


def test_which_gaps_are_slow():
    z = half()
    assert [ball_fast.slow(i, j, z['x'], z['y']) for i, j in SLOW + TRACKED] == [
        True,
        True,
        False,  # 3 frames
        False,  # 40 px a frame
    ]
    assert ball_fast.slow(0, 2, [0, 0, 24], [0, 0, 0])  # 12 px a frame is still slow
    assert not ball_fast.slow(0, 2, [0, 0, 24.1], [0, 0, 0])


def test_tracks_asked_for(tn, monkeypatch):
    switch(monkeypatch, False)
    z = half()
    assert tn.tracked_gaps(z, [], 'zz1') == SLOW + TRACKED
    off = tn.outdir('run', 'a:1')
    assert not off.endswith('_line')
    switch(monkeypatch, True)
    assert tn.tracked_gaps(z, [], 'zz1') == TRACKED
    assert tn.outdir('run', 'a:1') == off + '_line'


def score(tn, tmp_path, monkeypatch, air=None):
    z = half()
    rc, ex = tmp_path / 'rc', tmp_path / 'ex'
    rc.mkdir()
    np.savez(rc / 'bp_r1_zz1.npz', f=[1000], p=[0.0])
    tn.RC, tn.BPNAME, tn.EXPORT, tn.TN_ROOT = str(rc), 'r1', str(ex), None
    if air is not None:
        os.makedirs(os.path.join(tn.MAIN, 'pitch_registration'))
        ab = 1000 + np.arange(12)
        np.savez(
            os.path.join(tn.MAIN, 'pitch_registration', 'zz1_ball3dd.npz'),
            abs=ab,
            state=np.where(ab == 1000 + air, 'air', 'ground'),
        )
    monkeypatch.setattr(tn, 'load', lambda run, nm: ({'zz1': (z, [])}, None))
    monkeypatch.setattr(ballgate, 'best_p', ballgate.best_p, raising=False)
    monkeypatch.setattr(ballgate, 'lost', lambda t, lo, on: np.zeros(len(on), bool))
    monkeypatch.setattr(ballgate, 'short_runs', lambda on: np.zeros(len(on), bool))
    tn.cmd_score('run', 'a:1')
    return np.load(ex / 'zz1.npz')


def test_slow_short_gaps_get_the_line(tn, tmp_path, monkeypatch):
    switch(monkeypatch, True)
    m = score(tn, tmp_path, monkeypatch)
    assert m['x'][[1, 3, 4]].tolist() == [110.0, 125.0, 130.0]
    assert m['src'][[1, 3, 4]].tolist() == [3, 3, 3] and m['y'][1] == 50
    assert np.isnan(m['x'][[6, 7, 8, 10]]).all()  # no tracks given: as before


def test_no_line_across_an_air_frame(tn, tmp_path, monkeypatch):
    switch(monkeypatch, True)
    m = score(tn, tmp_path, monkeypatch, air=3)
    assert m['src'][1] == 3 and m['src'][[3, 4]].tolist() == [0, 0]


def test_switched_off_no_line(tn, tmp_path, monkeypatch, capsys):
    switch(monkeypatch, False)
    m = score(tn, tmp_path, monkeypatch)
    assert (m['src'][[1, 3, 4]] == 0).all()
    assert 'straight-line' not in capsys.readouterr().out


@pytest.mark.parametrize('fast', [False, True])
def test_the_bridges_ask_tapnext_only_for_the_other_gaps(tn, tmp_path, monkeypatch, fast):
    switch(monkeypatch, fast)
    z = half()
    reads = []

    class Group:
        def __init__(self, net, seeds):
            self.seed = seeds[0]

        def step(self, frames):
            return np.array([self.seed], float), None

    def read_range(cap, a, b, want):
        reads.append((a - 1000, b - 1000))
        return {f: None for f in want}

    cv2 = types.SimpleNamespace(VideoCapture=lambda p: None)
    amp = types.SimpleNamespace(autocast=lambda *a, **k: contextlib.nullcontext())
    torch = types.SimpleNamespace(amp=amp, float16=None)
    model = types.ModuleType('model')
    model.TAPNextPP = types.SimpleNamespace(
        from_checkpoint=lambda *a, **k: types.SimpleNamespace(_model=None)
    )
    engine = types.SimpleNamespace(S=256, Group=Group, read_range=read_range)
    monkeypatch.setitem(sys.modules, 'cv2', cv2)
    monkeypatch.setitem(sys.modules, 'torch', torch)
    for name in ('tapnet', 'tapnet.tapnextpp', 'tapnet.tapnextpp.votsp2026'):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, 'tapnet.tapnextpp.votsp2026.model', model)
    monkeypatch.setitem(sys.modules, 'pitchiq.balltrack.tapnext_bridge.tn_engine', engine)
    monkeypatch.setattr(tapnext_bridge, 'tn_engine', engine, raising=False)
    monkeypatch.setattr(extras, 'tapnext_missing', extras.tapnext_missing)
    monkeypatch.setattr(sys, 'path', list(sys.path))
    monkeypatch.setenv('PIQ_BRIDGE_READ_AHEAD', '0')
    tn.VID = {'zz1': ['v']}
    monkeypatch.setattr(tn, 'load', lambda run, nm: ({'zz1': (z, [])}, None))
    monkeypatch.setattr(tn, 'outdir', lambda run, nm: str(tmp_path / run))
    ball17._bridge('zz1', 'r1=rc')
    saved = np.load(tmp_path / 'r1' / 'zz1.npy', allow_pickle=True)
    gaps = {(int(a) - 1000, int(b) - 1000) for a, b, _, _ in saved}
    assert gaps == set(TRACKED if fast else SLOW + TRACKED)
    if fast:
        assert all(not (i < 5 and j <= 5) for i, j in reads)


def made(work, *names):
    for n in names:
        os.makedirs(os.path.join(work, n))


@pytest.mark.parametrize('fast', [False, True])
def test_a_step_is_finished_the_way_it_was_begun(tmp_path, monkeypatch, fast):
    w = str(tmp_path / 'w')
    switch(monkeypatch, fast)
    g = ball17.Game('zz', ['zz1'], str(tmp_path), work=w)
    g.keep_mode()
    made(w, 'cache', 'tcache', 'r1')
    g.keep_mode()  # the same way again
    switch(monkeypatch, not fast)
    other = ball17.Game('zz', ['zz1'], str(tmp_path), work=w)
    with pytest.raises(SystemExit, match='was begun with PIQ_BALL_FAST=%d' % fast):
        other.go()


@pytest.mark.parametrize('name', ['r3', 'runs/r1s0', 'replay_r1', 'export_r3', 'tn', 'p2d/zz1.npz'])
def test_every_kind_of_stored_output_counts(tmp_path, name):
    w = str(tmp_path)
    assert ball17.mode_problem('zz', ['zz1'], True, w) is None
    made(w, name)
    assert 'was begun with PIQ_BALL_FAST=0' in ball17.mode_problem('zz', ['zz1'], True, w)
    assert ball17.mode_problem('zz', ['zz1'], False, w) is None


def test_the_3d_pieces_count(tmp_path, monkeypatch):
    monkeypatch.setattr(ball17, 'S2', str(tmp_path))
    monkeypatch.setattr(ball17, 'DATA', str(tmp_path / 'data'))
    d = tmp_path / 'h3d_v17'
    d.mkdir()
    np.savez(d / 'zz2_ball3dd.npz')
    assert ball17.mode_problem('zz', ['zz1', 'zz2'], True)


def test_caches_alone_can_be_used_either_way(tmp_path, monkeypatch):
    w = str(tmp_path / 'w')
    switch(monkeypatch, True)
    ball17.Game('zz', ['zz1'], str(tmp_path), work=w).keep_mode()
    made(w, 'cache', 'tcache')
    switch(monkeypatch, False)
    ball17.Game('zz', ['zz1'], str(tmp_path), work=w).keep_mode()
    assert not os.path.exists(os.path.join(w, ball17.MODE_FILE))


def test_the_run_passes_it_on_and_says_a_change_early(tmp_path, monkeypatch):
    a = types.SimpleNamespace(game='zz', plan=False, video=tmp_path / 'v.mp4', lines='white')
    r = pm.Run(a)
    assert r.env[ball_fast.ENV] == '1'
    switch(monkeypatch, False)
    assert pm.Run(a).env[ball_fast.ENV] == '0'
    switch(monkeypatch, True)
    asked = []
    monkeypatch.setattr(ball17, 'mode_problem', lambda *a: asked.append(a) or 'changed')
    monkeypatch.setattr(pm, 'ball_done', lambda r: False)
    assert pm.ball_fast_problems(r) == ['changed'] and asked == [('zz', ('zz1', 'zz2'), True)]
    monkeypatch.setattr(pm, 'ball_done', lambda r: True)  # a finished ball is kept
    assert pm.ball_fast_problems(r) == []
