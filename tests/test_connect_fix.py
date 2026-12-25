"""Fixes after the review of the people step (docs/full-pipeline.md, "PIQ_LOOK_JOIN").

1 a report's identity mode and the publish guard against names on the other kind of figure;
2 the two review fixes that had no failing test (pieces in the result stamp, the tie-break in
`cut_labels`); 3 pieces checked in `check_inputs`; 4 the listing split; 5 the progress card.
No site, no video, no GPU: Firestore is a fake that reads and writes a dict.
"""

import json
import types
from pathlib import Path

import numpy as np
import pytest

from pitchiq import people, pipeline, run_progress
from pitchiq import publish_to_firestore as pub
from pitchiq import viewer_data
from pitchiq.cli import process_match as pm
from pitchiq.experiments import cached_report, fragpieces
from pitchiq.report_export import identity_mode_of
from test_people import FPS, made_up_half

BASE = 'teams/T/matches/M'


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for k in ('PIQ_LOOK_JOIN', 'PIQ_LOOK_MODEL', 'PIQ_MAP_PIECES'):
        monkeypatch.delenv(k, raising=False)


# ------------------------------------------------------------------ a fake site that remembers


class Doc:
    def __init__(self, site, path):
        self.site, self.path = site, path

    def collection(self, name):
        return Col(self.site, f'{self.path}/{name}')

    def get(self, transaction=None):
        self.site.reads.append(self.path)
        if self.site.fail_reads and any(k in self.path for k in self.site.fail_reads):
            raise TimeoutError('the site did not answer')
        return self

    @property
    def exists(self):
        return self.path in self.site.docs

    def to_dict(self):
        return self.site.docs.get(self.path)

    @property
    def id(self):
        return self.path.rsplit('/', 1)[-1]

    def set(self, data):
        self.site.writes.append(('set', self.path))
        self.site.docs[self.path] = dict(data)

    def update(self, data):
        self.site.writes.append(('update', self.path))
        self.site.docs.setdefault(self.path, {}).update(data)

    def delete(self):
        self.site.writes.append(('delete', self.path))
        self.site.docs.pop(self.path, None)


class Col:
    def __init__(self, site, path):
        self.site, self.path = site, path

    def document(self, name):
        return Doc(self.site, f'{self.path}/{name}')

    def list_documents(self):
        head = self.path + '/'
        return [
            Doc(self.site, p)
            for p in self.site.docs
            if p.startswith(head) and '/' not in p[len(head) :]
        ]


class Site:
    def __init__(self, docs=None, fail_reads=()):
        # the match itself: publishing asks that it is still there
        self.docs = {'teams/T/matches/M': {}, **(docs or {})}
        self.reads, self.writes = [], []
        self.fail_reads = fail_reads

    def collection(self, name):
        return Col(self, name)


NAMED = {f'{BASE}/cvMapping/players': {'byCluster': {'3': 'p1', '4': 'p2'}}}
DECIDED = {f'{BASE}/cvReview/decisions': {'byEvent': {'e1': {'verdict': 'yes'}}, 'missed': []}}
MISSED = {f'{BASE}/cvReview/decisions': {'byEvent': {}, 'missed': [{'t': 12.0}]}}
ID = f'{BASE}/cvStats/identity'


def a_report(mode=None):
    r = {
        'schema_version': 1,
        'source': 'x',
        'window': {'start_s': 0, 'end_s': 15},
        'duration_s': 15.0,
        'quality': {},
        'warnings': [],
        'teams': {'team_a': {}},
        'clusters': [{'cluster_id': 0, 'track_ids': [1]}],
        'tracks': [{'cluster_id': 0, 'team': 'team_a', 'minutes_tracked': 2.0}],
        'events': [],
    }
    if mode is not None:
        r['identity_mode'] = mode
    return r


def publish(site, mode=None, **kw):
    return pub.publish(a_report(mode), 'T', 'M', client=site, **kw)


def nothing_written(site):
    return not site.writes


# ------------------------------------------------------------------ 1. the mark


class TestTheMark:
    def test_a_report_without_the_mark_is_clusters(self):
        assert identity_mode_of(a_report()) == 'clusters'
        assert identity_mode_of({}) == 'clusters' and identity_mode_of(None) == 'clusters'
        assert identity_mode_of(a_report('people')) == 'people'

    def test_the_old_style_identity_document_has_no_new_key(self):
        assert 'identity_mode' not in pub.identity_payload(a_report())
        assert pub.identity_payload(a_report('people'))['identity_mode'] == 'people'

    def test_the_run_that_was_told_which_team_is_ours_says_so_in_the_identity_document(self):
        from pitchiq.report_export import ours_team_of

        told = {**a_report(), 'ours_team': 'team_a'}
        assert pub.identity_payload(told)['ours_team'] == 'team_a'
        assert 'ours_team' not in pub.identity_payload(a_report())  # a report from before
        for odd in (None, '', 'both', 'team_c'):
            assert 'ours_team' not in pub.identity_payload({**a_report(), 'ours_team': odd})
        assert ours_team_of(told) == 'team_a' and ours_team_of(None) is None
        # nothing else of the document moves, and it still fits the rules' one document size
        assert {k: v for k, v in pub.identity_payload(told).items() if k != 'ours_team'} == (
            pub.identity_payload(a_report())
        )
        assert pub.stats_docs(told)['identity']['ours_team'] == 'team_a'

    def test_merge_keeps_one_mode_and_refuses_two(self):
        def half(tag, mode):
            h = {
                'source': tag,
                'window': {'start_s': 0, 'end_s': 1},
                'duration_s': 1.0,
                'teams': {},
                'clusters': [],
                'tracks': [],
                'keepers': [],
                'participants': [],
                'events': [],
                'quality': {},
            }
            if mode:
                h['identity_mode'] = mode
            return h

        assert cached_report.merge([half('a', 'people'), half('b', 'people')])['identity_mode'] == (
            'people'
        )
        assert 'identity_mode' not in cached_report.merge([half('a', None), half('b', None)])
        with pytest.raises(ValueError, match='not the same kind'):
            cached_report.merge([half('a', 'people'), half('b', None)])

    def test_a_half_from_the_people_map_is_marked_and_another_is_not(self, tmp_path, monkeypatch):
        for entries, want in (({'entry_of_tid': {}}, 'people'), (None, None)):
            half = types.SimpleNamespace(tag='zz1', fps=30.0, entries=entries, frames=range(0, 30))
            report = types.SimpleNamespace(
                to_json=lambda window, **k: {'window': window},
                summary=lambda: '',
                frame_states=None,
                attacking_ends={},
            )
            monkeypatch.setattr(
                cached_report.HalfTable, 'load', classmethod(lambda c, *a, **k: half)
            )
            monkeypatch.setattr(cached_report, 'analyse_table', lambda h, context: report)
            monkeypatch.setattr(cached_report, '_context', lambda a: None)
            monkeypatch.setattr(cached_report, 'look_join_on', lambda: entries is not None)
            monkeypatch.setattr(cached_report, 'stats_map_path', lambda t: Path('m.npz'))
            out = tmp_path / 'o.json'
            args = types.SimpleNamespace(
                video=False, seconds=None, no_pictures=True, tag='zz1', out=out
            )
            cached_report.run_half(args)
            assert json.loads(out.read_text()).get('identity_mode') == want


# ------------------------------------------------------------------ 1. the guard


class TestPublishGuard:
    def test_old_style_over_old_style_works_as_today_with_names(self):
        site = Site({**NAMED, **DECIDED, ID: {'clusters': []}})
        written = publish(site)
        assert written['summary'] and site.writes
        assert 'identity_mode' not in site.docs[ID]

    def test_old_style_over_old_style_with_no_names_reads_only_the_two_name_documents(self):
        site = Site({ID: {'clusters': []}})
        publish(site)
        assert [r for r in site.reads if '/cvMapping/' in r or '/cvReview/' in r] and not any(
            r.endswith('/cvStats/identity') for r in site.reads
        )

    @pytest.mark.parametrize('names', [NAMED, DECIDED, MISSED])
    def test_old_style_over_people_with_names_is_refused_and_writes_nothing(self, names):
        site = Site({**names, ID: {'clusters': [], 'identity_mode': 'people'}})
        with pytest.raises(pub.NamesRefused, match='is the newer kind'):
            publish(site)
        assert nothing_written(site)

    @pytest.mark.parametrize('names', [NAMED, DECIDED, MISSED])
    def test_people_over_old_style_with_names_is_refused(self, names):
        site = Site({**names, ID: {'clusters': []}})
        with pytest.raises(pub.NamesRefused, match='saved name would end up'):
            publish(site, 'people')
        assert nothing_written(site)

    def test_decisions_with_only_missed_events_count_as_work_to_protect(self):
        # a guard that read only `byEvent` let these through
        site = Site({**MISSED, ID: {'clusters': [], 'identity_mode': 'people'}})
        with pytest.raises(pub.NamesRefused, match='1 missed event'):
            publish(site)
        assert nothing_written(site)

    def test_an_empty_string_mark_is_the_older_kind_not_a_third_kind(self):
        # a guard that took '' as a mark of its own refused the old game below, or let
        # an '' report through over people names
        assert identity_mode_of({'identity_mode': ''}) == 'clusters'
        site = Site({**NAMED, ID: {'clusters': [], 'identity_mode': ''}})
        publish(site)  # '' on the site is the older kind: same kind, goes
        site = Site({**NAMED, ID: {'clusters': [], 'identity_mode': 'people'}})
        with pytest.raises(pub.NamesRefused):
            publish(site, '')  # an '' report is the older kind: over people names, refused
        assert nothing_written(site)

    def test_the_refusal_is_in_plain_words(self):
        site = Site({**NAMED, ID: {'clusters': [], 'identity_mode': 'people'}})
        with pytest.raises(pub.NamesRefused) as e:
            publish(site)
        text = str(e.value)
        assert 'Nothing was changed on the site' in text
        assert 'Choices: (1) make the same kind of report as before' in text
        assert text.index('(1)') < text.index('clear the names')  # deleting is not the first choice
        assert not any(w in text for w in ('cvMapping', 'cvReview', 'byCluster', 'identity_mode'))

    def test_people_over_people_with_names_works(self):
        site = Site({**NAMED, ID: {'clusters': [], 'identity_mode': 'people'}})
        publish(site, 'people')
        assert site.docs[ID]['identity_mode'] == 'people'

    def test_without_names_either_kind_goes_over_either(self):
        for before in ({'clusters': []}, {'clusters': [], 'identity_mode': 'people'}):
            for mode in (None, 'people'):
                site = Site({ID: before})
                publish(site, mode)
                assert site.writes

    @pytest.mark.parametrize('names', [NAMED, DECIDED, MISSED])
    @pytest.mark.parametrize('mode', [None, 'people'])
    def test_names_but_no_published_report_is_refused_whichever_kind(self, names, mode):
        # an ordinary game cannot get here (a coach names only figures the published identity
        # lists, and the site cannot delete it), so nothing shows which kind the names are on
        site = Site(dict(names))
        with pytest.raises(pub.NamesRefused, match='no published report for this match'):
            publish(site, mode)
        assert nothing_written(site)

    def test_no_names_and_no_published_report_is_a_first_publish(self):
        site = Site()
        publish(site)
        assert site.writes

    @pytest.mark.parametrize('mode', [None, 'people'])
    @pytest.mark.parametrize('failing', ['cvMapping', 'cvReview', 'cvStats/identity'])
    def test_a_read_that_fails_stops_the_publish(self, mode, failing):
        site = Site({**NAMED, ID: {'clusters': []}}, fail_reads=(failing,))
        with pytest.raises(pub.PublishError, match='could not read'):
            publish(site, mode)
        assert nothing_written(site)

    def test_a_report_of_two_kinds_is_refused_even_with_no_names(self):
        site = Site()
        with pytest.raises(pub.PublishError, match='not "clusters" or "people"'):
            publish(site, 'mixed')
        assert nothing_written(site)

    def test_the_check_is_the_last_thing_before_the_first_write(self):
        site = Site({**NAMED, ID: {'clusters': [], 'identity_mode': 'people'}})
        with pytest.raises(pub.PublishError):
            publish(site)
        assert not any(op == 'set' for op, _ in site.writes)

    def test_the_dry_run_client_still_works(self):
        from pitchiq.cli.publish_report import DryRunClient

        written = pub.publish(a_report('people'), 'T', 'M', client=DryRunClient())
        assert written['summary']


class TestPublishGuardHalves:
    def test_a_people_half_goes_over_a_published_people_game_and_an_old_half_does_not(self):
        site = Site({**NAMED, ID: {'clusters': [], 'identity_mode': 'people'}})
        publish(site, 'people')  # a half, or the merged game: the same mode
        with pytest.raises(pub.PublishError):
            publish(site, None)

    def test_an_old_half_goes_over_a_published_old_game_with_names(self):
        site = Site({**NAMED, ID: {'clusters': []}})
        publish(site)
        assert 'identity_mode' not in site.docs[ID]


class TestViewerGuard:
    def index(self, mode=None):
        idx = {
            'schema': 1,
            'halves': [{'tag': 'a', 'chunks': ['c1']}],
            'moments': [],
        }
        if mode:
            idx['identity_mode'] = mode
        return idx, [{'id': 'c1'}]

    def test_viewer_over_names_of_the_other_kind_is_refused(self):
        site = Site({**NAMED, ID: {'clusters': [], 'identity_mode': 'people'}})
        idx, chunks = self.index()
        with pytest.raises(pub.NamesRefused):
            pub.publish_viewer(idx, chunks, 'T', 'M', client=site)
        assert nothing_written(site)

    def test_viewer_of_the_same_kind_or_with_no_names_goes(self):
        site = Site({**NAMED, ID: {'clusters': [], 'identity_mode': 'people'}})
        idx, chunks = self.index('people')
        assert pub.publish_viewer(idx, chunks, 'T', 'M', client=site)['documents'] == 3
        assert site.docs[f'{BASE}/cvViewer/index']['identity_mode'] == 'people'
        site = Site({**NAMED, ID: {'clusters': []}})
        idx, chunks = self.index()
        pub.publish_viewer(idx, chunks, 'T', 'M', client=site)
        assert 'identity_mode' not in site.docs[f'{BASE}/cvViewer/index']

    def test_viewer_read_failing_stops_it(self):
        site = Site(dict(NAMED), fail_reads=('cvMapping',))
        idx, chunks = self.index()
        with pytest.raises(pub.PublishError, match='could not read'):
            pub.publish_viewer(idx, chunks, 'T', 'M', client=site)
        assert nothing_written(site)

    def test_the_viewer_index_carries_the_reports_mode_only_when_it_is_people(self, monkeypatch):
        monkeypatch.setattr(viewer_data, 'load_half', lambda *a, **k: _viewer_half())
        monkeypatch.setattr(viewer_data, 'moments', lambda h, e: ([], 0))
        monkeypatch.setattr(viewer_data, 'chunks', lambda h: [])
        monkeypatch.setattr(viewer_data, 'possession_buckets', lambda h: {})
        a, _ = viewer_data.build('g', [object()], {'identity_mode': 'people'}, 'lighter')
        b, _ = viewer_data.build('g', [object()], {}, 'lighter')
        assert a['identity_mode'] == 'people' and 'identity_mode' not in b


def _viewer_half():
    return types.SimpleNamespace(
        length_m=105.0,
        width_m=68.0,
        kits=[],
        tag='a',
        period=1,
        fps=30.0,
        f0=0,
        f1=1,
        step=6,
        hold_frame=None,
    )


# ------------------------------------------------------------------ 2. fixes with no test that failed


class TestEarlierFixesNowTested:
    def test_the_pieces_are_in_the_stamp_of_the_result(self, tmp_path):
        map_dir, frags, look, _ = made_up_half(tmp_path)
        w = tmp_path / 'w'
        assert people.build_half('zz9', map_dir, w, look=look)[0] == 'done'
        assert people.build_half('zz9', map_dir, w, look=look)[0] == 'ok'
        mp = map_dir / 'zz9.npz'
        pp = fragpieces.pieces_path(mp)
        with np.load(pp) as z:
            pieces = {k: z[k] for k in z.files if k not in (fragpieces.STAMP_KEY, 'pieces_version')}
        with np.load(mp) as m:
            mstamp = fragpieces.map_stamp(m)
        # other dot ids (two more guess dots), same map, same look file, same pieces' rows
        ids = pieces[fragpieces.DOT_KEY].copy()
        ids[-9:-5] = -1
        fragpieces.save(pp, dict(pieces, **{fragpieces.DOT_KEY: ids}), mstamp)
        assert people.build_half('zz9', map_dir, w, look=look)[0] == 'done'  # not 'ok'
        # other pieces (a piece's sample frames moved)
        assert people.build_half('zz9', map_dir, w, look=look)[0] == 'ok'
        pieces[fragpieces.DOT_KEY] = ids
        pieces['s_f'] = pieces['s_f'] + 1
        fragpieces.save(pp, pieces, mstamp)
        assert people.build_half('zz9', map_dir, w, look=look)[0] == 'done'

    def test_two_dots_on_one_track_and_frame_are_labelled_the_same_whatever_the_input_order(self):
        # one track, person 1 on frames 0..99 and person 2 on 100..199, and one more dot of
        # person 2 on frame 36, inside person 1's run: which of the two frame-36 dots comes first
        # in the input must not change any dot's label (ties go to the lower person).
        tid = np.full(201, 3)
        f = np.r_[np.arange(200), [36]]
        person = np.r_[np.full(100, 1), np.full(100, 2), [2]]
        want = people.cut_labels(tid, f, person, FPS)
        for order in (
            np.arange(201),
            np.r_[np.arange(36), [200], np.arange(36, 200)],  # the extra dot first
            np.r_[np.arange(37), [200], np.arange(37, 200)],  # the extra dot second
        ):
            got = np.empty(201, np.int64)
            got[order] = people.cut_labels(tid[order], f[order], person[order], FPS)
            assert np.array_equal(got, want)


# ------------------------------------------------------------------ 3. pieces in check_inputs


class TestMissingPiecesFoundEarly:
    def run(self, tags=('zz1', 'zz2')):
        return types.SimpleNamespace(tags=tags, a=types.SimpleNamespace(plan=False))

    def test_switch_off_nothing(self, monkeypatch, tmp_path):
        monkeypatch.setenv('PIQ_LOOK_JOIN', '0')
        monkeypatch.setattr(pm, 'MAPS', tmp_path)
        (tmp_path / 'zz1.npz').write_bytes(b'x')
        monkeypatch.setattr(fragpieces, 'dot_pieces', lambda p: pytest.fail('read with switch off'))
        assert pm.people_problems(self.run()) == []

    def test_a_finished_map_with_no_pieces_is_found_and_a_map_to_make_is_not(
        self, monkeypatch, tmp_path
    ):
        monkeypatch.setenv('PIQ_LOOK_JOIN', '1')
        model = tmp_path / 'm.pt'
        model.write_bytes(b'w')
        monkeypatch.setenv('PIQ_LOOK_MODEL', str(model))
        monkeypatch.setattr(pm, 'MAPS', tmp_path)
        (tmp_path / 'zz1.npz').write_bytes(b'x')  # finished; zz2 has no map yet
        seen = []

        def dot_pieces(p):
            seen.append(Path(p).name)
            return 'absent', 'no pieces file'

        monkeypatch.setattr(fragpieces, 'dot_pieces', dot_pieces)
        found = pm.people_problems(self.run())
        assert seen == ['zz1.npz'] and len(found) == 1
        assert 'zz1' in found[0] and 'ball step' in found[0] and 'PIQ_MAP_PIECES=1' in found[0]

    def test_a_finished_map_with_its_pieces_is_fine(self, monkeypatch, tmp_path):
        monkeypatch.setenv('PIQ_LOOK_JOIN', '1')
        model = tmp_path / 'm.pt'
        model.write_bytes(b'w')
        monkeypatch.setenv('PIQ_LOOK_MODEL', str(model))
        monkeypatch.setattr(pm, 'MAPS', tmp_path)
        (tmp_path / 'zz1.npz').write_bytes(b'x')
        monkeypatch.setattr(fragpieces, 'dot_pieces', lambda p: ('ok', np.zeros(0, np.int32)))
        assert pm.people_problems(self.run()) == []


# ------------------------------------------------------------------ 4. the listing split


class TestListingSplit:
    def test_it_prints_shown_and_left_out_and_changes_nothing(self, capsys):
        def mv(m):
            return types.SimpleNamespace(distance_m=m)

        report = types.SimpleNamespace(
            players=[
                types.SimpleNamespace(track_id=3, movement=mv(1000.0)),
                types.SimpleNamespace(track_id=6, movement=mv(300.0)),
                types.SimpleNamespace(track_id=9, movement=mv(200.0)),
                types.SimpleNamespace(track_id=12, movement=None),
            ],
            warnings=[],
        )

        def seen(seconds):
            return (np.arange(int(seconds * 30)) / 30.0, None)

        sightings = {3: seen(120), 6: seen(30), 9: seen(20), 12: seen(5), 15: seen(10)}
        entries = {'entry_of_tid': {3: 1, 6: 2, 9: 2, 12: 3}}  # tid 15 is in no entry
        before = json.dumps(report.__dict__, default=lambda o: o.__dict__, sort_keys=True)
        pipeline._listing_split(report, sightings, entries, 30.0)
        out = capsys.readouterr().out
        # entry 1 (120 s) shown; entry 2 (50 s), entry 3 (5 s) and the unplaced piece left out
        assert '1 entries shown (2 min seen, 1.0 km)' in out
        assert '3 left out (1 min seen, 0.5 km, 33% of' in out
        assert before == json.dumps(report.__dict__, default=lambda o: o.__dict__, sort_keys=True)

    def test_it_is_called_with_the_parity_only_when_the_half_has_entries(self):
        src = Path(pipeline.__file__).read_text(encoding='utf-8')
        assert src.count('_listing_split(report, sightings, entries,') == 1


# ------------------------------------------------------------------ 5. the progress card


class TestProgressCard:
    def test_the_people_step_has_its_own_step_for_each_half(self):
        keys = {s['key'] for s in run_progress.load_steps()}
        for name, key in (('people_wb1', 'people_h1'), ('people_wb2', 'people_h2')):
            assert run_progress.step_of(name) == key and key in keys

    def test_the_other_names_are_unchanged(self):
        assert run_progress.step_of('map_wb1') == 'map_h1'
        assert run_progress.step_of('pano_wb2') == 'panorama_h2'
        assert run_progress.step_of('stats_wb1') == 'stats_h1'
        assert run_progress.step_of('peoplex_wb1') is None
