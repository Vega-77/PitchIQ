"""The camera file linked from the registrations (the default), against the averaged one
(PIQ_CAM_LINK=0)."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from pitchiq.balltrack import camera
from pitchiq.balltrack.pitch_registration import smooth_ball as sb

LO, HI = 1000, 1150
AT = np.arange(LO, HI + 1, 15)  # the half-second registrations' frames
BASE = np.array([[0.06, 0.004, 3.0], [0.001, 0.09, -20.0], [0.0, 0.0004, 1.0]])


def shift(x, y=0.0):
    return np.array([[1.0, 0.0, x], [0.0, 1.0, y], [0.0, 0.0, 1.0]])


def truth(f):
    """A camera panning 4 px a frame: image -> StatsBomb."""
    return BASE @ shift(4.0 * (f - LO))


@pytest.fixture
def where(tmp_path, monkeypatch):
    hom = tmp_path / 'pitch_registration'
    hom.mkdir()
    monkeypatch.setattr(camera, 'S2', str(tmp_path))
    monkeypatch.setattr(camera, 'HOM', str(hom))
    monkeypatch.delenv('PIQ_CAM_LINK', raising=False)
    return tmp_path


def write(where, tag='zz1_q000', drift=0.0, ok=None, off=None):
    """A piece's pan (drifting `drift` px a frame from the truth), registrations (exact, but
    for `off` = {index: px}) and smoothed camera (its H is a marker)."""
    f = np.arange(LO, HI + 1)
    cum = np.array([shift((4.0 + drift) * (k - LO)) for k in f])
    np.savez(where / f'{tag}pan.npz', lo=LO, hi=HI, cum=cum)
    Hsb = np.array([truth(a) for a in AT])
    for i, px in (off or {}).items():
        Hsb[i] = Hsb[i] @ shift(0.0, px)
    ok = np.ones(len(AT), bool) if ok is None else ok
    np.savez(where / 'pitch_registration' / f'{tag}_reg.npz', abs=AT, ok=ok, Hsb=Hsb)
    mark = np.tile(np.eye(3), (len(f), 1, 1))
    mark[:, 0, 2] = f
    np.savez(where / 'pitch_registration' / f'{tag}_smooth.npz', abs=f, H=mark)


def link(where, tag='zz1_q000'):
    return sb.link_H(tag, str(where / 'pitch_registration'), str(where))


def apart(H, K):
    """Largest distance on the pitch between the two at the corners."""
    return np.abs(sb.proj(H, sb.Q) - sb.proj(K, sb.Q)).max()


def stitched(where):
    camera.stitch('zz1', ['zz1_q000'], [LO, HI + 1])
    return Path(camera.path('zz1')).read_bytes(), camera.load('zz1')[1]


def test_off_the_camera_file_is_the_pieces_own(where, monkeypatch):
    write(where, drift=0.3)
    monkeypatch.setenv('PIQ_CAM_LINK', '0')
    H = stitched(where)[1]
    assert np.array_equal(H[:, 0, 2], np.arange(LO, HI + 1))


@pytest.mark.parametrize(('value', 'on'), [(None, True), ('', True), ('1', True), ('0', False)])
def test_the_link_is_on_unless_the_switch_is_0(where, monkeypatch, value, on):
    assert camera.link_on({} if value is None else {camera.LINK_ENV: value}) is on
    write(where, drift=0.3)
    if value is not None:
        monkeypatch.setenv('PIQ_CAM_LINK', value)
    assert np.array_equal(stitched(where)[1], link(where)[1]) is on


def test_on_the_file_is_linked_and_stitch_writes_no_piece(where, monkeypatch, capsys):
    write(where, drift=0.3)
    piece = where / 'pitch_registration' / 'zz1_q000_smooth.npz'
    before = piece.read_bytes()
    monkeypatch.setenv('PIQ_CAM_LINK', '1')
    H = stitched(where)[1]
    assert np.array_equal(H, link(where)[1])
    assert piece.read_bytes() == before
    assert '0 bad registrations left out' in capsys.readouterr().out


def test_closed_at_every_registration_and_no_steps(where):
    write(where, drift=0.3)
    lo, H, bad = link(where)
    assert lo == LO and len(H) == HI - LO + 1 and not len(bad)
    for a in AT:
        assert apart(H[a - LO], truth(a)) < 1e-6
    err = np.array([sb.proj(H[f - LO], sb.Q) - sb.proj(truth(f), sb.Q) for f in range(LO, HI + 1)])
    # the drift is shared out between the ends: small, and no jump from frame to frame
    step = np.abs(np.diff(err, axis=0)).max()
    assert np.abs(err).max() < 0.1 and step < 0.05


def test_a_gap_is_closed_over_the_longer_stretch(where):
    ok = np.ones(len(AT), bool)
    ok[3:7] = False
    write(where, drift=0.3, ok=ok)
    H = link(where)[1]
    for a in AT[ok]:
        assert apart(H[a - LO], truth(a)) < 1e-6
    # inside the gap: nearer the truth than either end carried alone
    f = int((AT[2] + AT[7]) // 2)
    carried = truth(AT[2]) @ shift((4.0 + 0.3) * (f - AT[2]))
    assert apart(H[f - LO], truth(f)) < 0.25 * apart(carried, truth(f))


def test_before_the_first_and_after_the_last_the_nearest_is_carried(where):
    ok = np.ones(len(AT), bool)
    ok[0] = ok[-1] = False
    write(where, ok=ok)
    H = link(where)[1]
    for f in (LO, LO + 7, HI - 7, HI):
        assert apart(H[f - LO], truth(f)) < 1e-6


def test_one_bad_registration_is_left_out_and_counted(where, monkeypatch, capsys):
    write(where, drift=0.3, off={4: 60.0})
    H, bad = link(where)[1:]
    assert list(bad) == [AT[4]]
    assert apart(H[AT[4] - LO], truth(AT[4])) < 0.2
    monkeypatch.setenv('PIQ_CAM_LINK', '1')
    stitched(where)
    assert '1 bad registrations left out' in capsys.readouterr().out


def test_the_pan_s_own_drift_is_not_called_bad(where):
    write(where, drift=2.0)  # 30 px by the next registration, either side
    assert not len(link(where)[2])


def ground_ball(where, monkeypatch, tag='zz1_q000'):
    """smooth_ball's main on a ball that stays on one picture point: its file's bytes and H."""
    from pitchiq.balltrack import render_review_video as rv

    hom = where / 'pitch_registration'
    f = np.arange(LO, HI + 1)
    np.savez(hom / f'{tag}_ballsb.npz', abs=f)
    picks = {int(k): dict(src='track', x=900.0, y=600.0) for k in f}
    monkeypatch.setattr(sb, 'HERE', str(hom))
    monkeypatch.setattr(sb, 'S2', str(where))
    monkeypatch.setattr(rv, 'picks_for', lambda t: picks)
    monkeypatch.setattr(sb.sys, 'argv', ['smooth_ball', tag])
    for k in ('VS_B3', 'VS_OUT'):
        monkeypatch.delenv(k, raising=False)
    sb.main()
    path = hom / f'{tag}_smooth.npz'
    with np.load(path) as z:
        return path.read_bytes(), z['H'], np.c_[z['zx'], z['zy']]


def test_off_the_ground_ball_keeps_the_averaged_camera(where, monkeypatch):
    write(where, drift=0.3)
    monkeypatch.setenv('PIQ_CAM_LINK', '0')
    H = ground_ball(where, monkeypatch)[1]
    assert np.array_equal(H, sb.smooth_H('zz1_q000'))
    assert not np.array_equal(H, link(where)[1])


def test_on_the_ground_ball_has_the_camera_file_s_camera(where, monkeypatch):
    write(where, drift=0.3)
    monkeypatch.setenv('PIQ_CAM_LINK', '1')
    _, H, z = ground_ball(where, monkeypatch)
    assert np.array_equal(H, link(where)[1])
    assert np.array_equal(H, stitched(where)[1])
    u = np.array([[900.0, 600.0]])
    assert np.allclose(z, [sb.proj(h, u)[0] for h in H])


@pytest.mark.parametrize(('value', 'said'), [('1', True), ('0', False)])
def test_a_copied_camera_is_said_to_be_unlinked(where, monkeypatch, value, said):
    old = where / 'h3d_hyb90'
    old.mkdir()
    f = np.arange(LO, HI + 1)
    np.savez(old / 'zz1_smooth2.npz', abs=f, H=np.tile(np.eye(3), (len(f), 1, 1)))
    monkeypatch.setenv('PIQ_CAM_LINK', value)
    assert ('NOT linked' in camera.backfill('zz1')) is said  # no pieces at all here


def test_a_linked_file_says_so(where, monkeypatch):
    write(where)
    monkeypatch.setenv('PIQ_CAM_LINK', '0')
    stitched(where)
    with np.load(camera.path('zz1')) as z:
        assert 'linked' not in z.files
    monkeypatch.setenv('PIQ_CAM_LINK', '1')
    stitched(where)
    with np.load(camera.path('zz1')) as z:
        assert z['linked']


def test_a_rerun_says_when_a_half_keeps_the_other_kind_of_camera(where, monkeypatch):
    from types import SimpleNamespace

    from pitchiq.cli import process_match as pm

    monkeypatch.setattr(pm, 'HOMOG', where / 'pitch_registration')
    monkeypatch.setattr(pm, 'MAPS', where)
    off, on = SimpleNamespace(env={'PIQ_CAM_LINK': '0'}), SimpleNamespace(env={})
    assert pm.camera_kind_problem(on, 'zz1') == ''  # no camera file yet
    write(where)
    monkeypatch.setenv('PIQ_CAM_LINK', '0')
    stitched(where)
    assert pm.camera_kind_problem(off, 'zz1') == ''
    assert 'averaged camera' in pm.camera_kind_problem(on, 'zz1')
    monkeypatch.setenv('PIQ_CAM_LINK', '1')
    stitched(where)
    assert pm.camera_kind_problem(on, 'zz1') == ''
    assert 'linked camera' in pm.camera_kind_problem(off, 'zz1')
    old = where / 'zz1.npz'
    old.write_bytes(b'')
    os.utime(old, (1, 1))
    assert 'older than' in pm.camera_kind_problem(on, 'zz1')


def test_a_ball_and_players_on_different_cameras_are_said(where, monkeypatch):
    from pitchiq.balltrack import ball17
    from pitchiq.cli import process_match as pm

    monkeypatch.setattr(pm, 'HOMOG', where / 'pitch_registration')
    monkeypatch.setattr(ball17, 'version', lambda t: 'v17')
    (where / 'h3d_v17').mkdir()
    ball = where / 'h3d_v17' / 'zz1_smooth2.npz'
    assert pm.ball_kind_problem('zz1') == ''  # nothing made yet
    write(where)
    monkeypatch.setenv('PIQ_CAM_LINK', '0')
    stitched(where)
    np.savez(ball, abs=np.arange(3))
    assert pm.ball_kind_problem('zz1') == ''
    np.savez(ball, abs=np.arange(3), linked=True)
    assert 'ground ball by the linked' in pm.ball_kind_problem('zz1')
    monkeypatch.setenv('PIQ_CAM_LINK', '1')
    stitched(where)
    assert pm.ball_kind_problem('zz1') == ''


def test_the_plan_says_when_the_ball_and_the_players_are_on_different_cameras(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    from pitchiq.cli import process_match as pm

    said = []
    monkeypatch.setattr(pm, 'MAPS', tmp_path)
    monkeypatch.setattr(pm, 'ball_done', lambda r: True)
    monkeypatch.setattr(pm, 'flight_check', lambda r: None)
    monkeypatch.setattr(pm, 'ball_kind_problem', lambda t: f'WARNING: {t}: mixed')
    r = SimpleNamespace(a=SimpleNamespace(plan=True), g='zz', tags=('zz1', 'zz2'), say=said.append)
    pm.step_ball_and_maps(r)
    assert [s for s in said if 'mixed' in s] == ['WARNING: zz1: mixed', 'WARNING: zz2: mixed']


def finished_match(where, monkeypatch, linked):
    """A match whose stats were counted before the seen pair: camera files, maps made from
    them, and each half's report and key on disk. -> (the Run, what a step_stats recounts)."""
    from types import SimpleNamespace

    from pitchiq.cli import process_match as pm

    hom = where / 'pitch_registration'
    monkeypatch.setattr(pm, 'HOMOG', hom)
    monkeypatch.setattr(pm, 'MAPS', where)
    monkeypatch.setattr(pm, 'attacks_first', lambda r: 'left')
    monkeypatch.setattr(pm, 'look_join_on', lambda: False)
    monkeypatch.delenv('PIQ_RUN_RATE', raising=False)
    old_key = pm.stats_key('lighter', 'left', None)
    assert 'run_rate' not in old_key
    for t, on in zip(('zz1', 'zz2'), linked):
        np.savez(hom / f'{t}_camera.npz', abs=np.arange(3), **({'linked': True} if on else {}))
        np.savez(where / f'{t}.npz', x=np.arange(3))
        (where / f'pipe_{t}.json').write_text('{}')
        (where / f'pipe_{t}.key.json').write_text(json.dumps(old_key))
    counted, said = [], []
    r = SimpleNamespace(
        a=SimpleNamespace(plan=False, ours='lighter', tag_log=None),
        tags=('zz1', 'zz2'),
        out=where,
        say=said.append,
        py=lambda name, *a: counted.append(name),
    )
    pm.step_stats(r)
    keys = [json.loads((where / f'pipe_{t}.key.json').read_text()) for t in r.tags]
    return counted, ['run_rate' in k for k in keys]


@pytest.mark.parametrize(
    ('linked', 'recounted'),
    [
        ((False, False), []),  # finished on the averaged camera: nothing is counted again
        ((True, True), ['stats_zz1', 'stats_zz2']),  # stitched linked and mapped again
        ((True, False), ['stats_zz1']),  # the merge then drops the pair (below)
    ],
)
def test_a_finished_match_is_counted_again_only_where_the_pair_would_be_made(
    where, monkeypatch, linked, recounted
):
    counted, with_pair = finished_match(where, monkeypatch, linked)
    assert counted == recounted
    assert with_pair == list(linked)


def test_no_pair_from_a_map_older_than_the_linked_camera(where, monkeypatch):
    monkeypatch.delenv('PIQ_RUN_RATE', raising=False)
    cam, own = where / 'c.npz', where / 'zz1.npz'
    np.savez(cam, linked=True)
    np.savez(own, x=1)
    assert camera.seen_pair(cam, own)
    os.utime(own, (1, 1))
    assert not camera.seen_pair(cam, own)
    os.utime(own)
    monkeypatch.setenv('PIQ_RUN_RATE', '0')
    assert not camera.seen_pair(cam, own)


def test_a_match_with_one_half_on_the_averaged_camera_has_no_pair():
    from pitchiq.experiments.cached_report import one_way_of_counting

    pair = {'distance_m': 10, 'seen_distance_m': 9, 'seen_s': 5}
    halves = [{'tracks': [pair]}, {'tracks': [{'distance_m': 10}]}]
    tracks = [dict(pair), {'distance_m': 10}]
    one_way_of_counting(halves, tracks)
    assert tracks == [{'distance_m': 10}, {'distance_m': 10}]
    tracks = [dict(pair), dict(pair)]
    one_way_of_counting([halves[0], halves[0]], tracks)
    assert tracks == [pair, pair]
