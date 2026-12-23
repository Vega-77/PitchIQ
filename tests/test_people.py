"""The people step (pitchiq/people.py): plain-array functions, the joiner call, stamps.

No video, no GPU, no torch: the look step runs against stand-ins for the crops and the network, and
the joiner runs on a small made-up half.
"""

import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from pitchiq import people
from pitchiq.experiments import fragpieces, idlink, ownreid

FPS = 30.0


def dots(spec):
    """spec: list of (tid, first frame, n dots, person) -> tid, f, person arrays (one dot a frame)."""
    tid, f, p = [], [], []
    for t, f0, n, person in spec:
        tid += [t] * n
        f += list(range(f0, f0 + n))
        p += [person] * n
    return np.array(tid), np.array(f), np.array(p)


# ------------------------------------------------------------------ dot -> person


class TestDotPersons:
    def test_a_dot_takes_its_pieces_person(self):
        out = people.dot_persons([0, 2, 1, 2], [5, -1, 7])
        assert out.tolist() == [5, 7, -1, 7]

    def test_a_dot_with_no_piece_has_no_person(self):
        assert people.dot_persons([-1, -1, 0], [3]).tolist() == [-1, -1, 3]

    def test_an_id_outside_the_pieces_is_an_error_not_a_guess(self):
        with pytest.raises(ValueError):
            people.dot_persons([0, 3], [1, 2, 3])
        with pytest.raises(ValueError):
            people.dot_persons([-2], [1])

    def test_no_dots(self):
        assert len(people.dot_persons([], [1])) == 0


# ------------------------------------------------------------------ cuts


class TestCutLabels:
    def test_a_change_of_person_is_a_cut(self):
        tid, f, p = dots([(7, 0, 120, 1), (7, 120, 120, 2)])
        lab = people.cut_labels(tid, f, p, FPS)
        assert set(lab[:120]) == {1} and set(lab[120:]) == {2}
        assert people.count_cuts(tid, f, lab) == 1

    def test_a_change_shorter_than_two_seconds_is_ignored(self):
        tid, f, p = dots([(7, 0, 120, 1), (7, 120, 45, 2), (7, 165, 120, 1)])  # 1.5 s of person 2
        assert set(people.cut_labels(tid, f, p, FPS)) == {1}
        plain = people.cut_labels(tid, f, p, FPS, min_run_s=None)  # no floor: every change cuts
        assert people.count_cuts(tid, f, plain) == 2

    def test_a_run_of_two_seconds_is_kept(self):
        tid, f, p = dots([(7, 0, 120, 1), (7, 120, 60, 2), (7, 180, 120, 1)])  # exactly 2.0 s
        assert people.count_cuts(tid, f, people.cut_labels(tid, f, p, FPS)) == 2

    def test_a_dot_with_no_person_stays_with_the_run_it_is_in(self):
        tid, f, p = dots([(7, 0, 100, 1), (7, 100, 20, -1), (7, 120, 100, 1)])
        assert set(people.cut_labels(tid, f, p, FPS)) == {1}

    def test_a_dot_with_no_person_far_from_any_is_left_without(self):
        tid, f, p = dots([(7, 0, 100, 1), (7, 100, 100, -1)])
        lab = people.cut_labels(tid, f, p, FPS)
        assert set(lab[:100]) == {1}
        assert lab[100 + 29] == 1  # 30 frames (1 s) after the last placed dot
        assert lab[100 + 30] == -1 and lab[-1] == -1

    def test_a_track_of_dots_with_no_person_has_none(self):
        tid, f, p = dots([(7, 0, 50, -1)])
        assert set(people.cut_labels(tid, f, p, FPS)) == {-1}

    def test_tracks_are_cut_on_their_own(self):
        tid, f, p = dots([(7, 0, 120, 1), (8, 0, 120, 2)])
        lab = people.cut_labels(tid, f, p, FPS)
        assert people.count_cuts(tid, f, lab) == 0 and lab[0] == 1 and lab[-1] == 2

    def test_the_order_of_the_dots_does_not_matter(self):
        tid, f, p = dots([(7, 0, 120, 1), (7, 120, 45, 2), (7, 165, 120, 1), (9, 40, 200, 3)])
        want = people.cut_labels(tid, f, p, FPS)
        o = np.random.default_rng(0).permutation(len(f))
        got = people.cut_labels(tid[o], f[o], p[o], FPS)
        assert np.array_equal(got, want[o])


# ------------------------------------------------------------------ rule R-g


def entries(spec, cluster, fps=FPS):
    """spec as `dots`; cluster: dict tid -> cluster id (default -1). -> (entry per dot, info, tid, f)."""
    tid, f, p = dots(spec)
    cl = np.array([cluster.get(int(t), -1) for t in tid])
    lab = people.cut_labels(tid, f, p, fps)
    ent, info = people.entries_rg(tid, f, cl, lab, fps)
    return ent, info, tid, f


class TestRuleRg:
    def test_a_stretch_with_a_person_is_that_persons_entry_and_persons_are_never_merged(self):
        # one cluster holds both persons: they stay two entries
        ent, _, tid, _ = entries([(3, 0, 120, 1), (6, 0, 120, 2)], {3: 0, 6: 0})
        assert set(ent[tid == 3]) == {1} and set(ent[tid == 6]) == {2}

    def test_a_track_with_two_persons_is_cut_into_two_entries(self):
        ent, info, _, _ = entries([(3, 0, 120, 1), (3, 120, 120, 2)], {})
        assert set(ent[:120]) == {1} and set(ent[120:]) == {2}
        assert len(info['stretch_entry']) == 2

    def test_an_unplaced_stretch_joins_its_clusters_single_person(self):
        # tid 3 is person 1 (team 0); tid 6 (team 0) has no person, same cluster, later in time
        ent, info, tid, _ = entries([(3, 0, 120, 1), (6, 200, 90, -1)], {3: 0, 6: 0})
        assert set(ent[tid == 6]) == {1} and info['fill_joined'] == 1 and info['fill_kept'] == 0

    def test_the_guard_keeps_out_a_stretch_of_the_other_team(self):
        # tid % 3 is the team: 4 is team 1
        ent, info, tid, _ = entries([(3, 0, 120, 1), (4, 200, 90, -1)], {3: 0, 4: 0})
        assert set(ent[tid == 4]) == {people.ENTRY_RESIDUAL + 0} and info['fill_kept'] == 1

    def test_the_guard_keeps_out_a_stretch_on_screen_with_the_person(self):
        ent, info, tid, _ = entries(
            [(3, 0, 120, 1), (6, 100, 90, -1)], {3: 0, 6: 0}
        )  # 20 shared frames
        assert set(ent[tid == 6]) == {people.ENTRY_RESIDUAL + 0}

    def test_two_shared_frames_keep_it_out_since_the_review_of_2026_12_22(self):
        # R-g let up to two frames be shared (the saved scores were made so); the written rule
        # says none, and one entry is never in two places at once.
        ent, _, tid, _ = entries([(3, 0, 120, 1), (6, 118, 90, -1)], {3: 0, 6: 0})
        assert set(ent[tid == 6]) == {people.ENTRY_RESIDUAL + 0}

    def test_a_cluster_of_two_persons_leaves_its_unplaced_stretches_as_a_residual_entry(self):
        ent, _, tid, _ = entries(
            [(3, 0, 120, 1), (6, 0, 120, 2), (9, 300, 90, -1)], {3: 5, 6: 5, 9: 5}
        )
        assert set(ent[tid == 9]) == {people.ENTRY_RESIDUAL + 5}

    def test_a_cluster_with_no_person_stays_one_entry(self):
        ent, _, tid, _ = entries([(3, 0, 90, -1), (6, 200, 90, -1)], {3: 8, 6: 8})
        assert set(ent) == {people.ENTRY_CLUSTER + 8}

    def test_a_stretch_in_no_cluster_and_with_no_person_is_its_own_entry(self):
        ent, _, tid, _ = entries([(3, 0, 90, -1), (6, 0, 90, -1)], {})
        assert set(ent[tid == 3]) == {people.ENTRY_TRACK + 3}
        assert set(ent[tid == 6]) == {people.ENTRY_TRACK + 6}

    def test_a_dot_with_no_piece_never_makes_a_person(self):
        tid, f, _ = dots([(3, 0, 200, 0)])
        piece = np.full(200, -1)  # none has a piece
        person = people.dot_persons(piece, [1])
        lab = people.cut_labels(tid, f, person, FPS)
        ent, _ = people.entries_rg(tid, f, np.full(200, -1), lab, FPS)
        assert set(person) == {-1} and set(ent) == {people.ENTRY_TRACK + 3}

    def test_the_person_ids_must_stay_below_the_cluster_base(self):
        with pytest.raises(ValueError):
            people.entries_rg([3], [0], [-1], [people.BASE], FPS)
        with pytest.raises(ValueError, match='not below BASE'):
            people.entries_rg([people.BASE], [0], [-1], [-1], FPS)  # a track id
        with pytest.raises(ValueError, match='not below BASE'):
            people.entries_rg([3], [0], [people.BASE], [-1], FPS)  # a cluster id

    def test_every_dot_gets_an_entry_in_input_order(self):
        tid, f, p = dots([(3, 0, 120, 1), (3, 120, 120, 2), (6, 50, 100, -1)])
        o = np.random.default_rng(1).permutation(len(f))
        cl = np.zeros(len(f), int)
        lab = people.cut_labels(tid, f, p, FPS)
        e0, _ = people.entries_rg(tid, f, cl, lab, FPS)
        e1, _ = people.entries_rg(tid[o], f[o], cl[o], lab[o], FPS)
        assert np.array_equal(e1, e0[o]) and (e0 >= 0).all()

    def test_the_number_of_cuts(self):
        ent, _, tid, f = entries([(3, 0, 120, 1), (3, 120, 120, 2), (3, 240, 120, 1)], {})
        assert people.count_cuts(tid, f, ent) == 2


# ------------------------------------------------------------------ stamps and files


class TestStamp:
    S = people.settings_of()

    def test_it_is_stable(self):
        assert people.result_stamp('m', 'l', 'x', self.S) == people.result_stamp(
            'm', 'l', 'x', self.S
        )

    def test_each_input_changes_it(self):
        base = people.result_stamp('m', 'l', 'x', self.S)
        assert people.result_stamp('m2', 'l', 'x', self.S) != base  # the map
        assert people.result_stamp('m', 'l2', 'x', self.S) != base  # the look file
        assert people.result_stamp('m', 'l', 'x2', self.S) != base  # the model
        other = people.settings_of(dict(people.JOIN, thr=2.5))
        assert people.result_stamp('m', 'l', 'x', other) != base  # a setting

    def test_the_settings_are_the_plan_s(self):
        j = self.S['join']
        assert (j['thr'], j['w_reid'], j['reid_cut'], j['num_veto']) == (1.25, 1.0, 0.1, None)
        assert j['cues'] == ['feat', 'reid', 'place', 'last'] and self.S['numbers'] == 'none'
        assert self.S['min_run_s'] == 2.0 and self.S['rule'] == 'R-g'

    def test_the_two_second_floor_is_the_identity_bridge(self):
        from pitchiq import identity

        assert people.MIN_RUN_S == identity.MAX_BRIDGE_S

    def test_a_map_array_change_changes_the_map_stamp_the_result_is_built_on(self):
        a = {'f': np.arange(5), 'x': np.zeros(5)}
        b = {'f': np.arange(5), 'x': np.ones(5)}
        assert fragpieces.map_stamp(a) != fragpieces.map_stamp(b)

    def test_file_hash(self, tmp_path):
        a, b = tmp_path / 'a', tmp_path / 'b'
        a.write_bytes(b'abc')
        b.write_bytes(b'abd')
        assert people.file_sha256(a) != people.file_sha256(b)


class TestFiles:
    def test_atomic_write(self, tmp_path):
        p = people.atomic_savez(tmp_path / 'd' / 'x.npz', a=np.arange(3))
        assert p.exists() and not list(tmp_path.rglob('*.part.npz'))
        assert np.load(p)['a'].tolist() == [0, 1, 2]

    def test_a_failed_write_leaves_nothing_and_keeps_the_old_file(self, tmp_path, monkeypatch):
        p = people.atomic_savez(tmp_path / 'x.npz', a=np.arange(3))

        def boom(src, dst):
            raise OSError('disk went away')

        monkeypatch.setattr(people.os, 'replace', boom)
        with pytest.raises(OSError):
            people.atomic_savez(p, a=np.arange(9))
        assert not list(tmp_path.glob('*.part.npz'))
        assert np.load(p)['a'].tolist() == [0, 1, 2]

    def test_a_result_of_another_stamp_is_refused_not_mixed(self, tmp_path):
        p = people.atomic_savez(
            tmp_path / 'people_x.npz', person=np.arange(3), stamp=np.array('s1')
        )
        assert people.read_result(p, 's1')[0] == 'ok'
        assert people.read_result(p, 's2')[0] == 'stale'
        assert people.read_result(tmp_path / 'none.npz', 's1')[0] == 'absent'
        (tmp_path / 'junk.npz').write_bytes(b'not a zip')
        assert people.read_result(tmp_path / 'junk.npz', 's1')[0] == 'bad'


def test_importing_the_module_does_not_import_torch():
    root = Path(__file__).resolve().parents[1]
    code = 'import sys, pitchiq.people; assert "torch" not in sys.modules'
    r = subprocess.run([sys.executable, '-c', code], cwd=root, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


# ------------------------------------------------------------------ the look step (stand-ins, no torch)


def made_up_frags(n=4, fps=FPS):
    """n pieces, each 12 s, one every 12 s; box and sample arrays as the pieces file has them."""
    first = np.arange(n) * 400
    last = first + 359
    off = np.arange(n + 1) * 120
    s_f = np.concatenate([np.arange(a, a + 360, 3) for a in first])
    return dict(
        win=np.zeros(n, int), pid=np.arange(n), first=first, last=last, n_seen=np.full(n, 360),
        off=off, s_f=s_f, s_box=np.zeros((len(s_f), 4), np.float32), fps=fps,
    )  # fmt: skip


class FakeNet:
    def load_state_dict(self, sd):
        pass

    def eval(self):
        return self

    def cuda(self):
        return self


@pytest.fixture
def fake_look(monkeypatch):
    calls = {'crops': 0, 'embed': 0, 'dir': []}

    def crops(tag, final=False):
        calls['crops'] += 1
        calls['dir'].append(ownreid.OUT)
        (ownreid.OUT / f'crops_{tag}.npz').write_bytes(b'x')
        (ownreid.OUT / f'crops_{tag}.bin').write_bytes(b'x')

    class Crops:
        def __init__(self, tag, groups=True):
            assert groups is False
            self.of = {i: [i] for i in range(10)}

    def embed(m, C, ids):
        calls['embed'] += 1
        e = np.eye(8, dtype=np.float32)[np.arange(len(ids)) % 8]
        return e, None, None

    torch = types.ModuleType('torch')
    torch.load = lambda *a, **k: {}
    monkeypatch.setitem(sys.modules, 'torch', torch)
    monkeypatch.setattr(ownreid, 'crops', crops)
    monkeypatch.setattr(ownreid, 'Crops', Crops)
    monkeypatch.setattr(ownreid, 'net', lambda: FakeNet())
    monkeypatch.setattr(ownreid, '_embed', embed)
    return calls


class TestMakeLook:
    def test_it_writes_the_look_file_with_its_stamps_in_the_work_folder(self, tmp_path, fake_look):
        model = tmp_path / 'm.pt'
        model.write_bytes(b'weights')
        out_dir = ownreid.OUT
        p = people.make_look('zz9', made_up_frags(), tmp_path / 'w', model)
        assert p == tmp_path / 'w' / 'reid_zz9_m.npz'
        with np.load(p) as z:
            assert z['frag'].tolist() == [0, 1, 2, 3] and z['emb'].shape == (4, 8)
            assert str(z['model_sha256']) == people.file_sha256(model)
            assert str(z['frags_stamp']) == people.frags_stamp(made_up_frags())
        assert fake_look['dir'] == [tmp_path / 'w'] and ownreid.OUT == out_dir  # restored

    def test_a_look_file_that_matches_is_reused(self, tmp_path, fake_look):
        model = tmp_path / 'm.pt'
        model.write_bytes(b'weights')
        people.make_look('zz9', made_up_frags(), tmp_path / 'w', model)
        people.make_look('zz9', made_up_frags(), tmp_path / 'w', model)
        assert fake_look['crops'] == 1 and fake_look['embed'] == 1

    def test_another_model_embeds_again_but_keeps_the_crops(self, tmp_path, fake_look):
        model = tmp_path / 'm.pt'
        model.write_bytes(b'weights')
        people.make_look('zz9', made_up_frags(), tmp_path / 'w', model)
        model.write_bytes(b'other weights')
        people.make_look('zz9', made_up_frags(), tmp_path / 'w', model)
        assert fake_look['crops'] == 1 and fake_look['embed'] == 2

    def test_other_pieces_cut_new_crops(self, tmp_path, fake_look):
        model = tmp_path / 'm.pt'
        model.write_bytes(b'weights')
        people.make_look('zz9', made_up_frags(4), tmp_path / 'w', model)
        people.make_look('zz9', made_up_frags(3), tmp_path / 'w', model)
        assert fake_look['crops'] == 2 and fake_look['embed'] == 2

    def test_a_held_out_half_is_refused_before_anything_runs(self, tmp_path, fake_look):
        model = tmp_path / 'm.pt'
        model.write_bytes(b'weights')
        with pytest.raises(SystemExit, match='held out'):
            people.make_look('nb2', made_up_frags(), tmp_path / 'w', model)
        assert fake_look['crops'] == 0


# ------------------------------------------------------------------ a made-up half through the joiner


def made_up_half(tmp_path, tag='zz9'):
    """Two teams; team 0 has 7 players seen the whole half, one of whom (`split`) is two pieces with
    a gap between them; team 1 has 7. One more short piece (2 s) that the joiner leaves out.
    -> (map_dir, frags dict, look file, dict of piece rows)"""
    rng = np.random.default_rng(0)
    pieces = []  # (team, first, last, look index, x, y)
    for team in (0, 1):
        for k in range(7):
            pieces.append((team, 0, 1499, 100 * team + k, 10.0 + 12 * k, 10.0 + 8 * team))
    pieces.append((0, 0, 599, 7, 20.0, 30.0))  # the split player, first piece (team 0, look 7)
    pieces.append((0, 800, 1499, 7, 20.0, 30.0))  # ... and second
    pieces.append((0, 0, 59, 9, 33.0, 33.0))  # 2 s: under the joiner's 5 s
    n = len(pieces)
    d_look, d_emb = 64, idlink.REID_DIM
    looks = {k: rng.normal(size=d_look) for k in {p[3] for p in pieces}}
    embs = {k: rng.normal(size=d_emb) for k in looks}
    first = np.array([p[1] for p in pieces])
    last = np.array([p[2] for p in pieces])
    s_f, s_x, s_y, off = [], [], [], [0]
    for p in pieces:
        fr = np.arange(p[1], p[2] + 1, 3)
        s_f += list(fr)
        s_x += [p[4]] * len(fr)
        s_y += [p[5]] * len(fr)
        off.append(len(s_f))
    feat = np.stack([looks[p[3]] / np.linalg.norm(looks[p[3]]) for p in pieces]).astype(np.float32)
    frags = dict(
        win=np.zeros(n, np.int64), pid=np.arange(n, dtype=np.int64), team=np.array([p[0] for p in pieces]),
        role=np.zeros(n, np.int64), first=first, last=last, n_seen=last - first + 1, feat=feat,
        desc=np.zeros((n, 3), np.float32), off=np.array(off), s_f=np.array(s_f), s_x=np.array(s_x, np.float32),
        s_y=np.array(s_y, np.float32), s_box=np.zeros((len(s_f), 4), np.float32), fps=FPS, length_m=105.0,
        width_m=68.0, win_lo=np.array([0]), win_hi=np.array([1500]),
    )  # fmt: skip
    e = np.stack([embs[p[3]] / np.linalg.norm(embs[p[3]]) for p in pieces]).astype(np.float32)
    look = people.atomic_savez(tmp_path / 'look.npz', frag=np.arange(n), emb=e)
    # the map: one dot per piece per frame
    rows = sorted((f, i) for i, p in enumerate(pieces) for f in range(p[1], p[2] + 1))
    f = np.array([r[0] for r in rows])
    pc = np.array([r[1] for r in rows])
    m = dict(
        f=f, trk=pc.astype(np.int32), x=np.array([pieces[i][4] for i in pc], np.float32),
        y=np.array([pieces[i][5] for i in pc], np.float32), seen=np.ones(len(f), bool),
        alpha=np.ones(len(f), np.float32), team=np.array([pieces[i][0] for i in pc], np.int8),
        role=np.zeros(len(f), np.int8), slot=np.zeros(len(f), np.int32), win_lo=np.array([0]),
        win_hi=np.array([1500]), swap=np.array([False]), fps=FPS, length_m=105.0, width_m=68.0,
    )  # fmt: skip
    map_dir = tmp_path / 'map'
    map_dir.mkdir()
    np.savez(map_dir / f'{tag}.npz', **m)
    # a guess dot (no piece) in the middle of the first split piece's gap would need a row: make the last 5 rows guesses
    dot_frag = pc.astype(np.int32)
    dot_frag[-5:] = -1
    fragpieces.save(
        fragpieces.pieces_path(map_dir / f'{tag}.npz'), dict(frags, **{fragpieces.DOT_KEY: dot_frag}),
        fragpieces.map_stamp(m),
    )  # fmt: skip
    return map_dir, frags, look, dict(split=(n - 3, n - 2), short=n - 1, n=n)


class TestJoinPersons:
    def test_the_split_player_is_one_person_and_the_short_piece_is_left_out(self, tmp_path):
        map_dir, frags, look, rows = made_up_half(tmp_path)
        person = people.join_persons('zz9', frags, map_dir, look, tmp_path / 'w')
        a, b = rows['split']
        assert person[a] == person[b] >= 0
        assert person[rows['short']] == -1
        team = frags['team']
        for i in range(rows['n'] - 3):  # a person never holds two teams
            assert len({int(team[j]) for j in np.flatnonzero(person == person[i])}) == 1

    def test_it_leaves_the_joiners_module_settings_as_it_found_them(self, tmp_path):
        map_dir, frags, look, _ = made_up_half(tmp_path)
        before = (idlink.OUT, idlink.MAP, idlink.load_frags, np.load)
        people.join_persons('zz9', frags, map_dir, look, tmp_path / 'w')
        assert (idlink.OUT, idlink.MAP, idlink.load_frags, np.load) == before

    def test_no_number_is_read_even_when_a_numbers_file_sits_beside(self, tmp_path):
        map_dir, frags, look, _ = made_up_half(tmp_path)
        want = people.join_persons('zz9', frags, map_dir, look, tmp_path / 'w1')
        w2 = tmp_path / 'w2'
        w2.mkdir()
        np.savez(w2 / 'numbers_zz9.npz', garbage=np.arange(3))  # would break anything that opens it
        got = people.join_persons('zz9', frags, map_dir, look, w2)
        assert np.array_equal(want, got)

    def test_a_numbers_cue_or_veto_is_refused(self, tmp_path):
        map_dir, frags, look, _ = made_up_half(tmp_path)
        for bad in (
            dict(people.JOIN, cues=('feat', 'num')),
            dict(people.JOIN, num_veto=(0.5, 1.0)),
        ):
            with pytest.raises(ValueError):
                people.join_persons('zz9', frags, map_dir, look, tmp_path / 'w', join=bad)

    def test_a_number_belief_that_got_in_would_be_caught(self, tmp_path, monkeypatch):
        map_dir, frags, look, _ = made_up_half(tmp_path)
        real = idlink.Half.__init__

        def init(self, *a, **k):
            real(self, *a, **k)
            self.numP = {0: (np.zeros(100), 1.0)}

        monkeypatch.setattr(idlink.Half, '__init__', init)
        with pytest.raises(AssertionError):
            people.join_persons('zz9', frags, map_dir, look, tmp_path / 'w')


class TestBuildHalf:
    def test_one_half_end_to_end(self, tmp_path):
        map_dir, frags, look, rows = made_up_half(tmp_path)
        work = tmp_path / 'w'
        state, out = people.build_half('zz9', map_dir, work, look=look)
        assert state == 'done'
        with np.load(out) as z:
            person, lab = z['person'], z['dot_label']
            assert len(person) == rows['n'] and len(lab) == len(z['dot_piece'])
            a, b = rows['split']
            assert person[a] == person[b] >= 0
            ok = z['dot_piece'] >= 0
            # dots of a placed piece carry its person; the last dots (no piece) hold the person they sit beside
            assert np.array_equal(
                lab[ok & (person[z['dot_piece'].clip(0)] >= 0)],
                person[z['dot_piece'][ok & (person[z['dot_piece'].clip(0)] >= 0)]],
            )
            assert (z['dot_piece'][-5:] == -1).all() and (z['dot_person'][-5:] == -1).all()
        assert not list(work.glob('*.part.npz'))

    def test_the_people_step_never_loads_the_half_s_detections_or_features(
        self, tmp_path, monkeypatch
    ):
        """It works from the map's pieces: player_lab.load_detections (which would load the half's
        7-9 GB of features) and idlink.frags (which calls it) must stay out of the step."""
        from pitchiq.experiments import player_lab

        def boom(*a, **k):
            raise AssertionError('the people step loaded the half through load_detections')

        monkeypatch.setattr(player_lab, 'load_detections', boom)
        monkeypatch.setattr(idlink, 'frags', boom)
        map_dir, _, look, _ = made_up_half(tmp_path)
        assert people.build_half('zz9', map_dir, tmp_path / 'w', look=look)[0] == 'done'

    def test_a_result_with_the_same_stamp_is_kept_a_forced_one_is_redone(self, tmp_path):
        map_dir, _, look, _ = made_up_half(tmp_path)
        assert people.build_half('zz9', map_dir, tmp_path / 'w', look=look)[0] == 'done'
        assert people.build_half('zz9', map_dir, tmp_path / 'w', look=look)[0] == 'ok'
        assert people.build_half('zz9', map_dir, tmp_path / 'w', look=look, force=True)[0] == 'done'

    def test_a_new_look_file_or_map_makes_the_old_result_stale(self, tmp_path):
        map_dir, _, look, _ = made_up_half(tmp_path)
        w = tmp_path / 'w'
        people.build_half('zz9', map_dir, w, look=look)
        z = {k: v for k, v in np.load(look).items()}
        z['emb'] = z['emb'][::-1].copy()
        look2 = people.atomic_savez(tmp_path / 'look2.npz', **z)
        assert people.build_half('zz9', map_dir, w, look=look2)[0] == 'done'  # redone, not reused
        # a map with one dot moved: its pieces file's stamp no longer fits, so it is refused
        with np.load(map_dir / 'zz9.npz') as m:
            arrays = {k: m[k] for k in m.files}
        arrays['x'] = arrays['x'] + 1
        np.savez(map_dir / 'zz9.npz', **arrays)
        with pytest.raises(SystemExit, match='bad'):
            people.build_half('zz9', map_dir, w, look=look2)

    def test_a_map_without_dot_ids_is_refused_not_guessed_at(self, tmp_path):
        map_dir, _, look, _ = made_up_half(tmp_path)
        pp = fragpieces.pieces_path(map_dir / 'zz9.npz')
        with np.load(pp) as z:
            keep = {k: z[k] for k in z.files if k != fragpieces.DOT_KEY}
        np.savez(pp, **keep)
        with pytest.raises(SystemExit, match='exact dot'):
            people.build_half('zz9', map_dir, tmp_path / 'w', look=look)

    def test_a_look_file_or_a_model_is_needed(self, tmp_path):
        map_dir, _, _, _ = made_up_half(tmp_path)
        with pytest.raises(SystemExit, match='--look'):
            people.build_half('zz9', map_dir, tmp_path / 'w')


class TestCommandLine:
    @pytest.mark.parametrize('tag', sorted(idlink.HELD_OUT))
    def test_a_held_out_half_needs_final(self, tag, tmp_path):
        with pytest.raises(SystemExit, match='held out'):
            people.main(['half', tag, '--map-dir', str(tmp_path), '--work', str(tmp_path)])

    def test_with_final_the_guard_lets_it_through_to_the_next_check(self, tmp_path):
        with pytest.raises(
            SystemExit, match='exact dot'
        ):  # no map there: stopped later, by something else
            people.main(
                ['half', 'nb2', '--final', '--map-dir', str(tmp_path), '--work', str(tmp_path)]
            )

    def test_a_dev_half_runs_on_a_made_up_map(self, tmp_path, capsys):
        map_dir, _, look, _ = made_up_half(tmp_path)
        rc = people.main(
            [
                'half',
                'zz9',
                '--map-dir',
                str(map_dir),
                '--work',
                str(tmp_path / 'w'),
                '--look',
                str(look),
            ]
        )
        assert rc == 0 and 'people done' in capsys.readouterr().out
