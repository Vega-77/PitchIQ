"""What a process_match run tells the coach page: steps, the time left, the requests."""

from __future__ import annotations

import pytest

from pitchiq import run_progress as rp
from pitchiq.cli import process_match as pm

# ---------------------------------------------------------------- a fake Firestore


class Snap:
    def __init__(self, ref):
        self.reference, self.id = ref, ref.id
        self.exists = ref.data is not None

    def to_dict(self):
        return dict(self.ref_data) if self.exists else None

    @property
    def ref_data(self):
        return self.reference.data


class Doc:
    def __init__(self, id_):
        self.id, self.data, self.kids, self.sets = id_, None, {}, []

    def collection(self, name):
        return self.kids.setdefault(name, Coll())

    def get(self):
        return Snap(self)

    def set(self, data):
        self.data = dict(data)
        self.sets.append(dict(data))


class Coll:
    def __init__(self):
        self.docs = {}

    def document(self, id_):
        return self.docs.setdefault(id_, Doc(id_))

    def stream(self):
        return [Snap(d) for d in self.docs.values() if d.data is not None]


class FakeDb(Coll):
    def collection(self, name):
        return self.document('_root').collection(name)


def match(db, team, m, **fields):
    t = db.collection('teams').document(team)
    t.data = t.data or {'name': team}
    doc = t.collection('matches').document(m)
    doc.data = fields
    return doc


class Clock:
    def __init__(self):
        self.t = 1_000_000.0

    def __call__(self):
        return self.t


# ---------------------------------------------------------------- the steps


def test_the_step_list_is_the_one_the_page_reads():
    keys = [s['key'] for s in rp.load_steps()]
    assert keys[0] == 'halves' and keys[-1] == 'publish'
    assert keys.index('panorama_h1') < keys.index('pins') < keys.index('pass_h1')
    assert keys.index('pass_h2') < keys.index('ball') < keys.index('map_h1')
    assert all(s['min'][0] <= s['min'][1] for s in rp.load_steps())


@pytest.mark.parametrize(
    'name, key',
    [
        ('halves', 'halves'),
        ('pano_wb1', 'panorama_h1'),
        ('pass_wb2', 'pass_h2'),
        ('ball17_wb', 'ball'),
        ('map_co1', 'map_h1'),
        ('stats_co2', 'stats_h2'),
        ('transfer_wb2', 'calibrate'),
        ('pincal_wb1', 'calibrate'),
        ('cal_health_wb1', 'calibrate'),
        ('merge', 'publish'),
        ('publish', 'publish'),
        ('something_else', None),
    ],
)
def test_each_command_lands_on_a_page_step(name, key):
    assert rp.step_of(name) == key


def test_every_mapped_step_is_on_the_list():
    keys = {s['key'] for s in rp.load_steps()}
    for name in ('halves', 'pano_xx1', 'pano_xx2', 'pass_xx1', 'map_xx2', 'stats_xx1', 'merge'):
        assert rp.step_of(name) in keys


# ---------------------------------------------------------------- the pass's own pace


def test_a_pass_log_says_how_far_the_half_is(tmp_path):
    log = tmp_path / 'log.txt'
    assert rp.pass_fraction(log) is None  # no log yet
    log.write_text('[10:00] starting\n')
    assert rp.pass_fraction(log) is None  # not sized yet
    lines = ['[10:00] HALF wb1  1000..1999  4 pieces', '[10:02] players  1000..1499 detected']
    log.write_text('\n'.join(lines) + '\n')
    assert rp.pass_fraction(log) == pytest.approx(0.075)  # half the players detected
    lines += ['[10:04] players  1500..1999 detected', '[10:05] players  1000..1499 features']
    log.write_text('\n'.join(lines) + '\n')
    assert rp.pass_fraction(log) == pytest.approx(0.15 + 0.075)  # and half their features
    lines += ['[10:09] players  1500..1999 features', '[10:20] shipped  wb1_q000  (250 s)']
    lines += ['[10:31] shipped  wb1_q001  (250 s)']
    log.write_text('\n'.join(lines) + '\n')
    assert rp.pass_fraction(log) == pytest.approx(0.3 + 0.7 * 2 / 4)
    log.write_text('\n'.join([*lines, '[11:00] HALF DONE']) + '\n')
    assert rp.pass_fraction(log) == 1.0


def test_a_restarted_pass_counts_from_its_last_header(tmp_path):
    log = tmp_path / 'log.txt'
    old = ['[09:00] HALF wb1  1000..1999  4 pieces', '[09:05] players 1000..1999 features']
    new = ['[10:00] HALF wb1  1000..1999  4 pieces']
    log.write_text('\n'.join(old + new) + '\n')
    assert rp.pass_fraction(log) == 0.0


# ---------------------------------------------------------------- the time left


def test_without_a_site_nothing_is_written():
    p = rp.Progress(None, 'T', 'M')
    p.begin('pass_h1')
    p.finished()
    assert p.ref is None


def test_time_left_follows_the_expected_times_then_the_steps_own_pace():
    clock = Clock()
    p = rp.Progress(None, None, None, clock=clock)
    p.begin('pass_h2')
    later = sum(p.adds(k) for k in p.keys[p.keys.index('pass_h2') + 1 :])
    assert p.left_s() == pytest.approx(later + p.expected('pass_h2'))
    clock.t += 20 * 60
    p.at(0.05)  # too little to trust: still the expected time, less what went
    assert p.left_s() == pytest.approx(later + p.expected('pass_h2') - 20 * 60)
    p.at(0.5)  # half done in 20 min: 20 more
    assert p.left_s() == pytest.approx(later + 20 * 60)
    clock.t += 10 * 3600  # far over: a sliver, never below nothing
    p.fraction = 0.0
    assert p.left_s() == pytest.approx(later + 0.1 * p.expected('pass_h2'))


def test_the_maps_beside_the_ball_add_no_time():
    p = rp.Progress(None, None, None, clock=Clock())
    beside = [s['key'] for s in p.steps if s.get('beside')]
    assert beside == ['map_h1', 'map_h2']
    assert all(p.adds(k) == 0 for k in beside) and p.adds('ball') == p.expected('ball')
    p.begin('ball')
    after = ('stats_h1', 'stats_h2', 'publish')
    assert p.left_s() == pytest.approx(p.expected('ball') + sum(p.expected(k) for k in after))
    p.begin('map_h2')  # the ball ended before the second map: that map's own time is left
    assert p.left_s() == pytest.approx(p.expected('map_h2') + sum(p.expected(k) for k in after))


def test_a_step_marks_the_ones_before_it_done():
    p = rp.Progress(None, None, None, clock=Clock())
    p.begin('map_h1')
    assert p.done == p.keys[: p.keys.index('map_h1')]
    p.waiting_for_pins(['h2'], 'the other pins disagree')
    d = p.doc()
    assert d['state'] == 'pins' and d['step'] == 'pins' and d['pinHalves'] == ['h2']
    assert d['etaAt'] is None  # no clock time while it waits for the coach
    p.finished()
    d = p.doc()
    assert d['state'] == 'done' and d['done'] == p.keys and d['leftMin'] == 0


def test_writes_are_throttled_but_changes_of_state_are_not(monkeypatch):
    monkeypatch.setattr(rp, 'server_time', lambda: 'server time')  # no Firestore client in CI
    clock, db = Clock(), FakeDb()
    match(db, 'T', 'M', opponentName='X')
    p = rp.Progress(db, 'T', 'M', clock=clock)
    ref = p.ref
    p.begin('pass_h1')
    assert len(ref.sets) == 1 and ref.data['step'] == 'pass_h1'
    p.at(0.2)
    clock.t += 30
    p.at(0.3)
    assert len(ref.sets) == 1  # within the minute
    clock.t += 31
    p.at(0.4)
    assert len(ref.sets) == 2 and ref.data['fraction'] == 0.4
    p.stopped('')
    assert len(ref.sets) == 3 and ref.data['state'] == 'stopped'
    assert ref.data['updatedAt'] == 'server time'


def test_a_failed_write_never_stops_the_run(capsys, monkeypatch):
    monkeypatch.setattr(rp, 'server_time', lambda: 'server time')  # the write is what fails

    class Broken:
        def set(self, _):
            raise RuntimeError('offline')

    p = rp.Progress(None, None, None, clock=Clock())
    p.ref = Broken()
    p.begin('pass_h1')
    assert 'not written to the site' in capsys.readouterr().out


# ---------------------------------------------------------------- coach requests


def test_requests_list_the_matches_asked_for_and_not_done():
    db = FakeDb()
    asked = match(db, 'T', 'M1', opponentName='Woodbridge', date='2026-11-01', videoUrl='yt')
    asked.collection('cvRun').document('request').data = {'ours': 'darker'}
    match(db, 'T', 'M2', opponentName='Not asked')
    done = match(db, 'T', 'M3', opponentName='Finished')
    done.collection('cvRun').document('request').data = {'ours': 'lighter'}
    done.collection('cvRun').document('progress').data = {'state': 'done'}
    going = match(db, 'T', 'M4', opponentName='Running')
    going.collection('cvRun').document('request').data = {'ours': 'lighter'}
    going.collection('cvRun').document('progress').data = {'state': 'pins'}
    out = {q['match']: q for q in rp.read_requests(db)}
    assert set(out) == {'M1', 'M4'}
    assert out['M1'] == dict(
        team='T', match='M1', opponent='Woodbridge', date='2026-11-01', video='yt',
        ours='darker', state='not started',
    )  # fmt: skip
    assert out['M4']['state'] == 'pins'


def test_a_game_code_is_suggested_from_the_opponent():
    assert pm.suggest_code('Woodbridge', set()) == 'wo'
    assert pm.suggest_code('Woodbridge', {'wo'}) == 'woo'
    assert pm.suggest_code('St. Joe’s', set()) == 'st'
    assert pm.suggest_code('X', set()) == 'xz'
    assert pm.suggest_code('', set()) == 'ga'


def test_ours_comes_from_the_coachs_request(monkeypatch):
    from pitchiq import publish_to_firestore

    db = FakeDb()
    m = match(db, 'T', 'M', opponentName='Woodbridge', date='2026-11-01')
    monkeypatch.setattr(publish_to_firestore, '_client', lambda: db)
    a = pm.build_parser().parse_args(['v.mp4', '--game', 'xx', '--team', 'T', '--match', 'M'])
    with pytest.raises(pm.Stop, match='--ours is needed'):
        pm.check_site(a)
    m.collection('cvRun').document('request').data = {'ours': 'lighter'}
    assert pm.check_site(a) is db and a.ours == 'lighter'


def test_ours_given_wins_over_the_request(monkeypatch):
    from pitchiq import publish_to_firestore

    db = FakeDb()
    m = match(db, 'T', 'M', opponentName='Woodbridge')
    m.collection('cvRun').document('request').data = {'ours': 'lighter'}
    monkeypatch.setattr(publish_to_firestore, '_client', lambda: db)
    argv = ['v.mp4', '--game', 'xx', '--team', 'T', '--match', 'M', '--ours', 'darker']
    a = pm.build_parser().parse_args(argv)
    pm.check_site(a)
    assert a.ours == 'darker'


@pytest.mark.parametrize(
    'argv',
    [
        ['v.mp4', '--game', 'xx'],  # no site to ask
        ['v.mp4', '--game', 'xx', '--team', 'T', '--match', 'M', '--plan'],  # a plan reads none
    ],
)
def test_without_the_site_ours_must_be_given(argv):
    with pytest.raises(SystemExit):
        pm.main(argv)


def test_a_step_with_its_own_time_is_not_counted_at_the_tables():
    """The people step (PIQ_LOOK_JOIN) is shown on the map step, whose table time is for a map
    that runs beside the ball: at the people step it said 41 min left for a 3.5-minute step."""
    clock = Clock()
    p = rp.Progress(None, None, None, clock=clock)
    p.begin('map_h1')
    table = p.left_s()
    p.begin('ball')  # the run goes on from the ball step to the people step
    p.begin('map_h1', 5.0, 5.0)
    left = p.left_s()
    assert left < table - 15 * 60  # the map's own 27 minutes are not in it: 23 min, not 41
    later = sum(p.adds(k) for k in p.keys[p.keys.index('map_h1') + 1 :])
    assert left == pytest.approx(later + 5 * 60 + 5 * 60)
    clock.t += 2 * 60
    assert p.left_s() == pytest.approx(left - 2 * 60)
    assert p.expected('map_h1') == 5 * 60  # and the card's own pace (tick) reads the same time
    p.begin('stats_h1')  # the next step has the table's time again
    assert p.own_s is None and p.then_s == 0.0
    assert p.expected('map_h1') == 60.0 * 27.5
    p.waiting_for_pins(['h1'])
    assert p.left_s() == pytest.approx(sum(p.adds(k) for k in p.keys[p.keys.index('pins') + 1 :]))


def test_a_people_step_begun_on_the_map_step_already_running_still_takes_its_own_time():
    """After a resume the first half's people step can be done, the second map already shows on
    the bar, and begin() returned at once: the people step then showed the map's table time."""
    clock = Clock()
    p = rp.Progress(None, None, None, clock=clock)
    p.begin('map_h2')  # the map's side thread put the bar on the second map
    table = p.left_s()
    clock.t += 60
    p.begin('map_h2', 5.0, 0.0)  # the people step of the second half starts on that step
    assert p.expected('map_h2') == 5 * 60
    assert p.left_s() < table - 15 * 60
    left = p.left_s()
    p.begin('map_h2')  # a plain repeat neither undoes it nor restarts the step
    assert p.expected('map_h2') == 5 * 60
    assert p.left_s() == pytest.approx(left)
