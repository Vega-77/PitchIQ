"""The coach's pitch pins: the solve, the panorama's trip to the site, and the run's wait.

The video work (gather, loop closure, the colour panorama, the calibration) was
checked against Woodbridge's own files when it moved into the repo: the same
keyframes, rotations, panorama pixels, carried pins and installed registration,
byte for byte. These tests cover what that check cannot: pins made up here.
"""

from __future__ import annotations

import argparse
import base64
import json

import numpy as np
import pytest

from pitchiq import autocal as A
from pitchiq import pins as P
from pitchiq import run_checks
from pitchiq.cli import process_match as pm
from pitchiq.experiments import pincal as PC

F = 2700.0  # px per radian, about Woodbridge's panorama
CX, CY = 3200.0, 900.0
TRUE = dict(C=np.array([6.0, -2.7, 1.3]), L=12.07, W=6.01)  # Woodbridge's camera and pitch, in R


def true_aim():
    """A camera on the near side looking at the centre spot."""
    C, L, W = TRUE['C'], TRUE['L'], TRUE['W']
    z = np.array([L / 2, W / 2, 0.0]) - C
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z])  # world -> camera 0


def clicks(names, nudge=None):
    """Where each landmark sits on the panorama, as a coach would pin it."""
    ang = P.project(TRUE['C'], true_aim(), TRUE['L'], TRUE['W'], names)
    xy = np.c_[ang[:, 0] * F + CX, ang[:, 1] * F + CY]
    if nudge:
        name, dx = nudge
        xy[names.index(name), 0] += dx
    return {n: [float(x), float(y)] for n, (x, y) in zip(names, xy)}


SOME = [
    'left corner near', 'left corner far', 'right corner near', 'right corner far',
    'halfway near', 'halfway far', 'centre spot', 'left box near', 'right box far',
    'left spot', 'right spot',
]  # fmt: skip


@pytest.fixture
def work(tmp_path, monkeypatch):
    monkeypatch.setattr(PC, 'WORK', tmp_path)
    for t in ('zz1', 'zz2'):
        (tmp_path / t).mkdir()
        meta = dict(tag=t, F=F, cx=CX, cy=CY, w=6400, h=1800, frames=[])
        (tmp_path / t / 'pano_rgb.json').write_text(json.dumps(meta))
    return tmp_path


def test_the_pin_solve_finds_a_known_camera():
    names = SOME
    xy = np.array([clicks(names)[n] for n in names])
    ang = np.c_[(xy[:, 0] - CX) / F, (xy[:, 1] - CY) / F]
    C, R0, L, W, rms = P.solve(names, ang)
    assert np.allclose(C, TRUE['C'], atol=1e-3)
    assert abs(L - TRUE['L']) < 1e-3 and abs(W - TRUE['W']) < 1e-3
    assert rms * F < 0.01


def test_every_pin_name_is_one_the_site_page_saves():
    # calibrate/landmarks.js maps its landmarks to these names (`pin:`); a name
    # spelled differently there would be dropped here without a word.
    js = open('calibrate/landmarks.js', encoding='utf-8').read()
    for name in P.NAMES:
        assert f"'{name}'" in js, name


def test_a_misplaced_pin_is_named(work):
    pins = clicks(SOME, nudge=('right box far', 300.0))
    (work / 'zz1' / 'pins.json').write_text(json.dumps({'pins': pins}))
    with pytest.raises(PC.BadPins, match='right box far'):
        PC.fit_pins('zz1')
    good = clicks(SOME)
    (work / 'zz1' / 'pins.json').write_text(json.dumps({'pins': good}))
    fit = PC.fit_pins('zz1', log=lambda s: None)
    assert max(fit['worst'].values()) < 1.0


def test_too_few_pins_are_refused(work):
    pins = clicks(SOME[:3])
    (work / 'zz1' / 'pins.json').write_text(json.dumps({'pins': pins}))
    with pytest.raises(PC.BadPins, match='at least 4'):
        PC.fit_pins('zz1', log=lambda s: None)


def test_pins_carry_to_a_half_turned_by_the_transfer(work):
    pins = clicks(SOME)
    (work / 'zz1' / 'pins.json').write_text(json.dumps({'pins': pins}))
    M = A.rodrigues(np.array([[0.0, 0.01, 0.0]]))[0]  # half a degree of pan
    still = {'ok': True, 'M': M.tolist(), 'zoom': 1.0}
    (work / 'zz2' / 'transfer_from_zz1.json').write_text(json.dumps(still))
    got = PC.carry_pins('zz1', 'zz2')['pins']
    dx = [got[n][0] - pins[n][0] for n in SOME]
    assert np.allclose(dx, dx[0], atol=2.0) and abs(dx[0]) > 10  # all moved alike
    (work / 'zz2' / 'transfer_from_zz1.json').write_text(json.dumps({'ok': False}))
    with pytest.raises(SystemExit, match='own pins'):
        PC.carry_pins('zz1', 'zz2')


def test_the_panorama_goes_up_in_parts_that_fit_a_document(work):
    raw = bytes(range(256)) * 9000  # 2.3 MB
    (work / 'zz1' / 'pano_rgb.jpg').write_bytes(raw)
    head, parts = PC.pano_parts('zz1')
    assert head['parts'] == len(parts) == 4 and head['w'] == 6400
    assert max(len(p) for p in parts) < 1_000_000  # Firestore holds 1 MiB a document
    assert b''.join(base64.b64decode(p) for p in parts) == raw


class FakeDb:
    """Just enough of the Firestore client for read_pins."""

    def __init__(self, docs):
        self.docs = docs

    def collection(self, name):
        return _Ref(self.docs, (name,))


class _Ref:
    def __init__(self, docs, path):
        self.docs, self.path = docs, path

    def document(self, name):
        return _Ref(self.docs, self.path + (name,))

    collection = document

    def get(self):
        d = self.docs.get('/'.join(self.path))
        return argparse.Namespace(exists=d is not None, to_dict=lambda: d)


def test_read_pins_keeps_only_landmarks_it_knows():
    db = FakeDb({
        'teams/T/matches/M/cvPins/h1': {
            'pins': {'centre spot': [10, 20], 'flag post': [1, 2], 'halfway far': [3]},
            'updatedAt': 'then',
        },
    })  # fmt: skip
    assert PC.read_pins(db, 'T', 'M', 1) == {'pins': {'centre spot': [10.0, 20.0]}, 'at': 'then'}
    assert PC.read_pins(db, 'T', 'M', 2) is None


def run_for(tmp_path, **over):
    a = argparse.Namespace(
        game='zz', video=tmp_path / 'v.mp4', lines='gold', plan=False, team='T', match='M',
        no_wait=False, pins_from=None,
    )  # fmt: skip
    vars(a).update(over)
    r = pm.Run(a)
    r.out = tmp_path / 'run'
    r.logs = r.out / 'logs'
    return r


def test_the_run_waits_past_pins_it_turned_down(work, tmp_path, monkeypatch):
    saved = [
        {'pins': clicks(SOME), 'at': 'first'},  # turned down earlier: ignored
        None,
        {'pins': clicks(SOME), 'at': 'second'},
    ]
    (work / 'zz1' / 'pins_rejected.json').write_text(json.dumps({'pins': {}, 'at': 'first'}))
    monkeypatch.setattr(PC, 'read_pins', lambda db, t, m, h: saved.pop(0))
    monkeypatch.setattr(pm.time, 'sleep', lambda s: None)
    pm.wait_for_pins(run_for(tmp_path), object(), 'zz1')
    assert json.loads((work / 'zz1' / 'pins.json').read_text())['at'] == 'second'
    assert not saved


def test_without_waiting_the_run_stops_and_says_where_to_pin(work, tmp_path, monkeypatch):
    monkeypatch.setattr(PC, 'read_pins', lambda db, t, m, h: None)
    with pytest.raises(pm.Stop, match='calibrate/\\?team=T&match=M&half=h2'):
        pm.wait_for_pins(run_for(tmp_path, no_wait=True), object(), 'zz2')
    with pytest.raises(pm.Stop, match='pins.json'):
        pm.wait_for_pins(run_for(tmp_path, team=None, match=None), None, 'zz2')


def test_turned_down_pins_are_set_aside_with_what_they_carried(work, tmp_path, monkeypatch):
    marks = []
    monkeypatch.setattr(PC, 'mark_problem', lambda db, t, m, h, why: marks.append((h, why)))
    (work / 'zz1' / 'pins.json').write_text(json.dumps({'pins': {}, 'at': 'x'}))
    (work / 'zz2' / 'pins.json').write_text(json.dumps({'pins': {}, 'from': 'zz1'}))
    pm.reject(run_for(tmp_path), object(), 'zz1', 'the other pins disagree with centre spot')
    assert (work / 'zz1' / 'pins_rejected.json').exists()
    assert not (work / 'zz1' / 'pins.json').exists() and not (work / 'zz2' / 'pins.json').exists()
    assert marks == [(1, 'the other pins disagree with centre spot')]


# ---- --pins-from: an earlier game's pins, at the same field, instead of the coach's


@pytest.fixture
def earlier(work):
    """An earlier game, yy, at the same field: its first half pinned."""
    (work / 'yy1').mkdir()
    meta = dict(tag='yy1', F=F, cx=CX, cy=CY, w=6400, h=1800, frames=[])
    (work / 'yy1' / 'pano_rgb.json').write_text(json.dumps(meta))
    (work / 'yy1' / 'pins.json').write_text(json.dumps({'pins': clicks(SOME), 'at': 'then'}))
    return work


def transfers(r, answers):
    """Each `pincal transfer` the run starts writes the next answer; None writes nothing,
    as a crash would."""
    ran = []

    def launch(name, args):
        src, dst = args[-2:]
        ran.append((src, dst))
        got = answers.pop(0)
        if got is not None:
            (PC.here(dst) / f'transfer_from_{src}.json').write_text(json.dumps(got))
        return 0 if got and got['ok'] else 1

    r.launch = launch
    return ran


STILL = {'ok': True, 'M': np.eye(3).tolist(), 'zoom': 1.0}


def test_pins_from_an_earlier_game_carry_when_its_camera_stood_there(earlier, tmp_path):
    r = run_for(tmp_path, pins_from='yy', team=None, match=None)
    ran = transfers(r, [STILL])
    pm.pins_from_game(r, 'zz1')
    got = json.loads((earlier / 'zz1' / 'pins.json').read_text())
    assert got['from'] == 'yy1' and ran == [('yy1', 'zz1')]
    assert np.allclose(got['pins']['centre spot'], clicks(SOME)['centre spot'], atol=0.1)
    pm.pins_from_game(r, 'zz1')  # pinned already: nothing runs again
    assert len(ran) == 1


def test_pins_from_a_camera_that_stood_elsewhere_stop_the_run(earlier, tmp_path):
    r = run_for(tmp_path, pins_from='yy')
    transfers(r, [{'ok': False, 'why': 'the halves do not see the same scenery'}])
    with pytest.raises(pm.Stop, match='stood somewhere else'):
        pm.pins_from_game(r, 'zz1')
    assert not (earlier / 'zz1' / 'pins.json').exists()


def test_a_transfer_that_writes_nothing_stops_the_run(work, tmp_path):
    r = run_for(tmp_path)
    transfers(r, [None])
    with pytest.raises(pm.Stop, match='comparing the cameras of zz1 and zz2 failed'):
        pm.transfer(r, 'zz1', 'zz2')


def test_carried_pins_that_do_not_fit_stop_and_stay_stopped(earlier, tmp_path, monkeypatch):
    marks = []
    monkeypatch.setattr(PC, 'mark_problem', lambda *a: marks.append(a))
    r = run_for(tmp_path, pins_from='yy')
    ran = transfers(r, [STILL])
    pm.pins_from_game(r, 'zz1')
    with pytest.raises(pm.Stop, match='carried from yy do not fit zz1'):
        pm.reject(r, object(), 'zz1', 'the other pins disagree with centre spot')
    assert marks == []  # the coach never placed them: nothing goes on the pin page
    with pytest.raises(pm.Stop, match='carried from yy1 did not fit zz1'):
        pm.pins_from_game(r, 'zz1')  # the same command again stops at once
    assert len(ran) == 1


def test_the_earlier_game_is_checked_before_anything_long(earlier, tmp_path, monkeypatch):
    monkeypatch.setattr(pm, 'registered', lambda t: False)
    r = run_for(tmp_path, pins_from='yy')
    assert 'no pins.json, panorama or keyframes' in pm.pins_from_problems(r)[0]
    for n in ('solve.pkl', 'keys.pkl', 'pano_rgb.jpg'):
        (earlier / 'yy1' / n).write_bytes(b'x')
    (earlier / 'yy1' / 'keys').mkdir()
    assert pm.pins_from_problems(r) == []
    assert pm.pins_from_problems(run_for(tmp_path, pins_from='xx'))  # no such game
    monkeypatch.setattr(pm, 'registered', lambda t: True)
    assert pm.pins_from_problems(run_for(tmp_path, pins_from='xx')) == []  # nothing to pin


# ---- the second half's own zoom (ww2, 2026-12-24): a half's loop closure knows its zoom only to
# about 1%, so pins carried by the turn alone land that far off


def yaw(a):
    return A.rodrigues(np.array([[0.0, a, 0.0]]))[0]


def made_up_halves(work, zoom, keys=7, turn=0.25):
    """Two halves of a camera on one spot, as their loop closures and keyframe features: the
    second starts looking `turn` rad away, and its solve's angles are `zoom` times the truth."""
    rng = np.random.default_rng(1)
    az, el = rng.uniform(-0.8, 1.0, 4000), rng.uniform(-0.25, 0.25, 4000)
    rays, desc = P.dirs(az, el), rng.uniform(0, 255, (4000, 128)).astype(np.float32)
    M = yaw(turn)  # the second half's sample 0 against the first's
    for tag, start, z, to0 in (('zz1', 0.0, 1.0, np.eye(3)), ('zz2', turn, zoom, M)):
        looks = start + np.linspace(0, 0.12, keys)
        R = np.array([yaw(a - start) for a in looks])
        f = np.full(keys, F)
        (work / tag / 'keys').mkdir()
        for k in range(keys):
            v = rays @ (R[k] @ to0).T  # the scenery as keyframe k really sees it
            xy = A.to_px(v, F)
            seen = np.flatnonzero((v[:, 2] > 0) & (np.abs(xy - A.CENTRE) < A.CENTRE).all(1))[:400]
            xy = (xy[seen] + rng.normal(0, 0.3, (len(seen), 2))).astype(np.float32)
            np.savez(work / tag / 'keys' / ('k%05d.npz' % k), xy=xy, d=desc[seen])
        R2, f2, _ = P.rescale_chain(R, f, z)
        PC.save(work / tag / 'solve.pkl', dict(R=R2, f=f2))
        PC.save(work / tag / 'keys.pkl', dict(keys=np.arange(keys)))
    return M


def truth_in_zz2(M, zoom):
    """Where the pins really sit on the second half's panorama."""
    xy = np.array([clicks(SOME)[n] for n in SOME])
    d = P.dirs((xy[:, 0] - CX) / F, (xy[:, 1] - CY) / F) @ M.T
    return P.angles(d) * zoom * F + [CX, CY]


def carried_miss(work, M, zoom):
    (work / 'zz1' / 'pins.json').write_text(json.dumps({'pins': clicks(SOME)}))
    got = PC.carry_pins('zz1', 'zz2')['pins']
    return np.hypot(*(np.array([got[n] for n in SOME]) - truth_in_zz2(M, zoom)).T)


@pytest.mark.parametrize('zoom', [1.011, 0.989])
def test_the_second_half_is_carried_with_its_own_zoom(work, zoom):
    M = made_up_halves(work, zoom)
    t = PC.transfer('zz1', 'zz2', log=lambda s: None)
    assert t['ok'] and abs(t['zoom'] - zoom) < 0.001
    assert carried_miss(work, M, zoom).max() < 2.0  # by the turn alone: about 20 px


def test_the_same_zoom_carries_by_the_turn_alone(work):
    M = made_up_halves(work, 1.0)
    t = PC.transfer('zz1', 'zz2', log=lambda s: None)
    assert t['zoom'] == 1.0 and 'M_zoom' not in t
    assert carried_miss(work, M, 1.0).max() < 2.0


def test_too_little_overlap_measures_no_zoom_and_carries_nothing(work):
    made_up_halves(work, 1.011, keys=3)  # 9 pairs: the camera stood there, the zoom is not known
    t = PC.transfer('zz1', 'zz2', log=lambda s: None)
    assert t['ok'] and t['zoom'] is None and 'only 9 keyframe pairs' in t['zoom_why']
    (work / 'zz1' / 'pins.json').write_text(json.dumps({'pins': clicks(SOME)}))
    with pytest.raises(SystemExit, match='zz2 needs its own pins'):
        PC.carry_pins('zz1', 'zz2')


def test_a_ratio_the_two_directions_disagree_on_is_not_used():
    assert PC.measured_zoom([1.01] * 40, [1.01] * 40)[0] is None
    assert PC.measured_zoom([1.2] * 40, [1 / 1.2] * 40)[0] is None
    assert PC.measured_zoom([1.0008] * 40, [1 / 1.0008] * 40)[0] == 1.0
    assert PC.measured_zoom([1.0015] * 40, [1 / 1.0015] * 40)[0] == 1.0015


def half_two(work, tmp_path, monkeypatch, zoom=1.0, **saved):
    """pins_fit on a camera that stayed put: the first half pinned, the transfer answered."""
    monkeypatch.setattr(pm, 'registered', lambda t: False)
    (work / 'zz1' / 'pins.json').write_text(json.dumps({'pins': clicks(SOME), 'at': 'one'}))
    t = {'ok': True, 'M': np.eye(3).tolist(), 'zoom': zoom, 'zoom_why': 'too few'}
    (work / 'zz2' / 'transfer_from_zz1.json').write_text(json.dumps(t))
    for name, doc in saved.items():
        (work / 'zz2' / f'{name}.json').write_text(json.dumps(doc))
    return run_for(tmp_path, **({'team': None, 'match': None}))


def zz2_pins(work):
    return json.loads((work / 'zz2' / 'pins.json').read_text())


def test_pins_given_for_the_second_half_are_not_overwritten(work, tmp_path, monkeypatch):
    mine = {'pins': clicks(SOME), 'from': 'a person'}
    r = half_two(work, tmp_path, monkeypatch, pins=mine)
    assert pm.pins_fit(r, None, False)
    assert zz2_pins(work) == mine


def test_pins_saved_on_the_match_for_the_second_half_beat_carried_ones(work, tmp_path, monkeypatch):
    stale = {'pins': clicks(SOME), 'from': 'zz1'}
    r = half_two(work, tmp_path, monkeypatch, pins=stale)
    r.a.team, r.a.match = 'T', 'M'
    mine = {'pins': clicks(SOME[:6]), 'at': 'two'}
    monkeypatch.setattr(PC, 'read_pins', lambda db, t, m, h: mine)
    assert pm.pins_fit(r, object(), False)
    assert zz2_pins(work) == mine


def test_without_pins_of_its_own_the_second_half_gets_the_first_s(work, tmp_path, monkeypatch):
    r = half_two(work, tmp_path, monkeypatch)
    assert pm.pins_fit(r, None, False)
    assert zz2_pins(work)['from'] == 'zz1'


def test_a_zoom_that_cannot_be_told_asks_for_the_second_half_s_pins(work, tmp_path, monkeypatch):
    stale = {'pins': clicks(SOME), 'from': 'zz1'}
    r = half_two(work, tmp_path, monkeypatch, zoom=None, pins=stale)
    with pytest.raises(pm.Stop, match='zz2 has no pins yet'):
        pm.pins_fit(r, None, False)
    assert not (work / 'zz2' / 'pins.json').exists()


def test_a_mis_click_on_the_second_half_s_own_pins_is_its_own(work, tmp_path, monkeypatch):
    bad = {'pins': clicks(SOME, nudge=('right box far', 300.0)), 'at': 'two'}
    r = half_two(work, tmp_path, monkeypatch, pins=bad)
    with pytest.raises(pm.Stop, match='pins for zz2 do not fit'):
        pm.pins_fit(r, None, False)
    assert (work / 'zz1' / 'pins.json').exists()
    # the same command again waits for new ones: it does not fall back to carried pins
    with pytest.raises(pm.Stop, match='zz2 has no pins yet'):
        pm.pins_fit(r, None, False)


def test_a_mis_click_on_the_first_half_is_not_blamed_on_the_second(work, tmp_path, monkeypatch):
    mine = {'pins': clicks(SOME), 'at': 'two'}
    r = half_two(work, tmp_path, monkeypatch, pins=mine)
    bad = {'pins': clicks(SOME, nudge=('right box far', 300.0)), 'at': 'one'}
    (work / 'zz1' / 'pins.json').write_text(json.dumps(bad))
    with pytest.raises(pm.Stop, match='pins for zz1 do not fit'):
        pm.pins_fit(r, None, False)
    assert zz2_pins(work) == mine


@pytest.mark.parametrize('old', [{'from': 'ab2'}, {'from': 'zz1'}, {'carried': True}])
def test_pins_an_earlier_run_carried_over_give_way_to_the_coach_s(work, tmp_path, monkeypatch, old):
    r = half_two(work, tmp_path, monkeypatch, pins={'pins': clicks(SOME), **old})
    r.a.team, r.a.match, r.a.no_publish = 'T', 'M', True
    assert not pm.pins_saved('zz2')  # so --no-publish still reads the match's pins
    mine = {'pins': clicks(SOME[:6]), 'at': 'two'}
    monkeypatch.setattr(PC, 'read_pins', lambda db, t, m, h: mine if h == 2 else None)
    assert pm.pins_fit(r, object(), False)
    assert zz2_pins(work) == mine


def test_the_coach_s_pins_beat_carried_ones_when_the_camera_moved(work, tmp_path, monkeypatch):
    r = half_two(work, tmp_path, monkeypatch, pins={'pins': clicks(SOME), 'from': 'ab2'})
    r.a.team, r.a.match = 'T', 'M'
    mine = {'pins': clicks(SOME[:6]), 'at': 'two'}
    monkeypatch.setattr(PC, 'read_pins', lambda db, t, m, h: mine if h == 2 else None)
    assert pm.pins_fit(r, object(), True)
    assert zz2_pins(work) == mine


def test_a_transfer_from_before_the_zoom_is_measured_again(work, tmp_path, monkeypatch):
    monkeypatch.setattr(pm, 'registered', lambda t: False)
    (work / 'zz2' / 'transfer_from_zz1.json').write_text(json.dumps({'ok': True, 'M': []}))
    r = run_for(tmp_path)
    ran = transfers(r, [STILL])
    assert pm.transfer(r, 'zz1', 'zz2')['zoom'] == 1.0 and ran == [('zz1', 'zz2')]


def test_a_second_half_far_off_the_paint_is_flagged():
    assert run_checks.paint({'zz1': 0.11, 'zz2': 0.43}).ok is False
    assert run_checks.paint({'zz1': 0.13, 'zz2': 0.11}).ok is True
    assert run_checks.paint({'zz1': 0.11, 'zz2': None}).ok is None


def test_the_paint_of_the_installed_cameras_is_read_and_logged(tmp_path, monkeypatch):
    monkeypatch.setattr(pm, 'HOMOG', tmp_path)
    monkeypatch.setattr(pm, 'venue_docs', lambda r: [])
    for t, p90 in (('zz1', 0.11), ('zz2', 0.43)):
        np.savez(tmp_path / f'{t}_venue.npz', err_p90=p90)
    assert pm.paint_errors(['zz1', 'zz2']) == {'zz1': 0.11, 'zz2': 0.43}
    r = run_for(tmp_path)
    r.out.mkdir(parents=True)
    (r.out / 'venue_zz1.json').write_text('{}')
    said = []
    r.say = said.append
    pm.venue(r)
    assert said[-1].startswith('WARNING: paint p90 0.11 m in zz1, 0.43 m in zz2 (3.9x)')


# ---- which half a bad pin is laid on (2026-12-24): one bad pin bends the joint fit, so good
# pins of either half can be over the limit


def pinned(work, tag, names, nudge=None, noise=None):
    pins = clicks(names, nudge=nudge)
    if noise is not None:
        pins = {n: [x + noise.normal(0, 5), y + noise.normal(0, 5)] for n, (x, y) in pins.items()}
    (work / tag / 'pins.json').write_text(json.dumps({'pins': pins}))


@pytest.mark.parametrize('bad', ['zz1', 'zz2'])
@pytest.mark.parametrize('seed', [1, 2, 3])
def test_one_bad_pin_among_noisy_ones_is_laid_on_its_own_half(work, bad, seed):
    rng = np.random.default_rng(seed)
    for tag in ('zz1', 'zz2'):
        nudge = ('right box far', 150.0) if tag == bad else None
        pinned(work, tag, SOME, nudge=nudge, noise=rng)
    got = PC.blame('zz1', 'zz2')
    assert list(got) == [bad] and 'right box far' in got[bad]


def test_four_pins_in_a_half_are_checked_with_the_other(work):
    pinned(work, 'zz1', SOME)
    pinned(work, 'zz2', SOME[:4])
    for tag, other in (('zz1', 'zz2'), ('zz2', 'zz1')):
        fit = PC.fit_pins(tag, [other], log=lambda s: None)
        assert max(fit['worst'].values()) < 1.0


def test_pins_that_cannot_place_the_camera_say_so(work):
    line = ['halfway near', 'halfway far', 'centre spot', 'circle near', 'circle far']
    pinned(work, 'zz1', line)
    with pytest.raises(PC.BadPins, match='do not fix the camera'):
        PC.fit_pins('zz1', log=lambda s: None)


def removals(monkeypatch, zz1, zz2, fails=True, pins=(8, 8)):
    """blame() with how well the rest fit once each half's most suspect pin is out."""

    def fit(tag, others=(), log=print):
        if fails:
            raise PC.BadPins('bad', ('a pin', 90.0))

    left = {'zz1': (zz1, 'pin one', 90.0), 'zz2': (zz2, 'pin two', 80.0)}
    monkeypatch.setattr(PC, 'fit_pins', fit)
    monkeypatch.setattr(PC, 'without_each', lambda a, b: left)
    count = dict(zip(('zz1', 'zz2'), pins, strict=True))
    monkeypatch.setattr(PC, 'pin_angles', lambda t: ([''] * count[t], None, F))
    return PC.blame('zz1', 'zz2')


def test_the_half_whose_pin_explains_the_misses_is_named(monkeypatch):
    assert list(removals(monkeypatch, 0.002, 0.009)) == ['zz1']
    assert list(removals(monkeypatch, 0.009, 0.002)) == ['zz2']
    assert removals(monkeypatch, 0.002, 0.009, fails=False) == {}


@pytest.mark.parametrize('pins', [(5, 12), (12, 5), (4, 4)])
def test_with_few_pins_in_either_half_no_half_is_singled_out(monkeypatch, pins):
    got = removals(monkeypatch, 0.002, 0.009, pins=pins)
    assert list(got) == ['zz1', 'zz2']
    assert 'check pin one in the first half and pin two in the second' in got['zz2']
    assert list(removals(monkeypatch, 0.002, 0.009, pins=(6, 6))) == ['zz1']


def test_a_half_turned_down_before_is_not_singled_out_again(work, monkeypatch):
    (work / 'zz1' / 'pins_rejected.json').write_text('{}')
    got = removals(monkeypatch, 0.002, 0.009)  # zz1 again, were it new
    assert list(got) == ['zz1', 'zz2']
    assert 'check pin one in the first half and pin two in the second' in got['zz1']
    assert list(removals(monkeypatch, 0.009, 0.002)) == ['zz2']


def test_two_equally_good_removals_name_both_halves_and_their_pins(monkeypatch):
    got = removals(monkeypatch, 0.0090, 0.0100)
    assert list(got) == ['zz1', 'zz2']
    assert 'check pin one in the first half and pin two in the second' in got['zz1']


def test_when_both_halves_are_named_both_are_set_aside(work, tmp_path, monkeypatch):
    r = half_two(work, tmp_path, monkeypatch, pins={'pins': clicks(SOME), 'at': 'two'})
    both = {'zz1': 'check both', 'zz2': 'check both'}
    with pytest.raises(pm.Stop, match='zz1 and zz2 do not fit: check both'):
        pm.reject(r, None, 'zz1', both['zz1'], {'zz2': both['zz2']})
    for tag in both:
        assert not (work / tag / 'pins.json').exists()
        assert (work / tag / 'pins_rejected.json').exists()
