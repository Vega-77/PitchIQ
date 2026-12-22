"""The early names check, the saved PIQ_KEEP/PIQ_TRUNC of a pass, and the names cards.

process_match; s4-3 tidycheck findings 1-3, and the review of 7e7af7b."""

from __future__ import annotations

import types
from pathlib import Path

import pytest

from pitchiq import publish_to_firestore as pub
from pitchiq.cli import process_match as pm

NAMED = {'teams/T/matches/M/cvMapping/players': {'byCluster': {'3': 'p1'}}}
READS = [
    'teams/T/matches/M/cvMapping/players',
    'teams/T/matches/M/cvReview/decisions',
]


class FakeSite:
    """A Firestore stand-in that only answers `.get()`, records every call, and can fail."""

    def __init__(self, docs, fail=False):
        self.docs, self.calls, self.path, self.fail = docs, [], [], fail

    def _child(self, kind, name):
        self.calls.append((kind, name))
        n = FakeSite(self.docs, self.fail)
        n.calls, n.path = self.calls, [*self.path, name]
        return n

    def collection(self, name):
        return self._child('collection', name)

    def document(self, name):
        return self._child('document', name)

    def get(self):
        self.calls.append(('get', '/'.join(self.path)))
        if self.fail:
            raise ConnectionError('offline')
        data = self.docs.get('/'.join(self.path))
        return types.SimpleNamespace(exists=data is not None, to_dict=lambda: data)


def a_run(site, **kw):
    said = []
    a = dict(team='T', match='M', plan=False, no_publish=False)
    a.update(kw)
    return types.SimpleNamespace(db=site, a=types.SimpleNamespace(**a), say=said.append), said


@pytest.fixture(autouse=True)
def joiner_off(monkeypatch):
    monkeypatch.delenv('PIQ_LOOK_JOIN', raising=False)


class TestEarlyCheck:
    def test_a_match_nobody_named_is_checked_silently(self):
        site = FakeSite({})
        r, said = a_run(site)
        pm.check_names_early(r)
        assert said == []
        assert [c[1] for c in site.calls if c[0] == 'get'] == READS

    def test_names_on_the_same_kind_of_report_are_fine(self):
        site = FakeSite({**NAMED, 'teams/T/matches/M/cvStats/identity': {}})
        r, said = a_run(site)
        pm.check_names_early(r)
        assert said == []

    def test_names_over_the_other_kind_stop_the_run_before_anything_long(self):
        site = FakeSite(
            {**NAMED, 'teams/T/matches/M/cvStats/identity': {'identity_mode': 'people'}}
        )
        r, _ = a_run(site)
        with pytest.raises(pm.Stop, match='before anything long') as e:
            pm.check_names_early(r)
        assert e.value.coach == pm.NAMES_REFUSED and 'would' in e.value.coach

    def test_names_with_no_published_report_say_could(self):
        r, _ = a_run(FakeSite(NAMED))
        with pytest.raises(pm.Stop) as e:
            pm.check_names_early(r)
        assert e.value.coach == pm.NAMES_COULD
        assert 'could put' in e.value.coach and 'would' not in e.value.coach

    def test_a_site_that_cannot_be_read_is_a_warning_and_the_run_goes_on(self):
        r, said = a_run(FakeSite({}, fail=True))
        pm.check_names_early(r)  # no Stop
        assert len(said) == 1 and 'could not be checked now' in said[0]
        assert 'carrying on' in said[0] and 'right before publishing' in said[0]

    @pytest.mark.parametrize('kw', [{'no_publish': True}, {'plan': True}])
    def test_no_publish_and_plan_touch_no_site(self, kw):
        site = FakeSite(NAMED)
        r, said = a_run(site, **kw)
        pm.check_names_early(r)
        assert site.calls == [] and said == []

    def test_no_site_no_check(self):
        r, _ = a_run(None)
        pm.check_names_early(r)

    def test_with_the_joiner_on_its_own_check_is_the_one_that_asks(self, monkeypatch):
        monkeypatch.setenv('PIQ_LOOK_JOIN', '1')
        site = FakeSite(NAMED)
        r, _ = a_run(site)
        pm.check_names_early(r)
        assert site.calls == []
        with pytest.raises(pm.Stop, match='PIQ_LOOK_JOIN=1 would change'):
            pm.check_names(r)

    def test_the_joiner_check_too_leaves_a_no_publish_run_alone(self, monkeypatch):
        monkeypatch.setenv('PIQ_LOOK_JOIN', '1')
        site = FakeSite(NAMED)
        r, _ = a_run(site, no_publish=True)
        pm.check_names(r)
        assert site.calls == []

    def test_the_check_right_before_publishing_is_still_there(self, monkeypatch, tmp_path):
        monkeypatch.setenv('PIQ_LOOK_JOIN', '1')
        ran = []
        r = types.SimpleNamespace(
            db=FakeSite(NAMED),
            a=types.SimpleNamespace(team='T', match='M', plan=False, no_publish=False),
            g='tt',
            tags=('tt1', 'tt2'),
            out=tmp_path,
            py=lambda *a, **k: ran.append(a),
        )
        with pytest.raises(pm.Stop, match='already worked on it'):
            pm.step_publish(r)
        assert ran == []

    def test_a_run_asks_before_its_first_step(self, monkeypatch):
        site = FakeSite({})
        order = []
        monkeypatch.setattr(pm, 'check_video', lambda v: 1.0)
        monkeypatch.setattr(pm, 'check_inputs', lambda r: None)
        monkeypatch.setattr(pm, 'check_site', lambda a: site)
        monkeypatch.setattr(pm, 'Progress', lambda *a: types.SimpleNamespace(finished=lambda: None))
        monkeypatch.setattr(pm, 'stop_early', lambda r: None)
        monkeypatch.setattr(pm, 'footage_note', lambda r: None)
        monkeypatch.setattr(
            pm, 'step_functions', lambda: (lambda r: order.append(len(site.calls)),)
        )
        a = types.SimpleNamespace(
            video=Path('v.mp4'), lines='x', ours='o', team='T', match='M', plan=False,
            no_publish=False,
        )  # fmt: skip
        r = types.SimpleNamespace(a=a, g='tt', say=lambda *x: None, tell=lambda *x: None)
        assert pm.run_steps(r) == 0
        assert order and order[0] > 0  # the site had been read when the first step began


class TestCards:
    def test_a_refusal_with_no_published_report_says_could(self):
        text = pub._names_refusal(['1 figure(s) named'], None, 'clusters')
        assert pm.names_card('refused: ' + text) == pm.NAMES_COULD

    def test_a_refusal_over_the_other_kind_still_says_would(self):
        text = pub._names_refusal(['1 figure(s) named'], 'people', 'clusters')
        assert pm.names_card('refused: ' + text) == pm.NAMES_REFUSED

    def test_the_words(self):
        assert 'could put' in pm.NAMES_COULD and 'would put' in pm.NAMES_REFUSED
        assert pm.NAMES_REFUSED.startswith(pm.NAMES_COULD.replace('could', 'would'))

    def test_the_refusal_says_what_to_do_next_and_who_does_it(self):
        words = pm.NAMES_REFUSED
        assert 'ask whoever runs the video processing' in words
        assert 'same kind of report as before' in words
        assert '"Not matched"' in words and 'publish again' in words

    @staticmethod
    def a_run(tmp_path, monkeypatch, results, texts):
        monkeypatch.setattr(pm, 'DATA', tmp_path)
        r = pm.Run(
            types.SimpleNamespace(game='zz', plan=False, video=tmp_path / 'v.mp4', lines='w')
        )
        r.logs.mkdir(parents=True)
        tries = []

        def launch(name, args):
            tries.append(args)
            with open(r.logs / f'{name}.log', 'a', encoding='utf-8') as f:
                f.write(texts[len(tries) - 1] + '\n')
            return results[len(tries) - 1]

        r.launch = launch
        return r, tries

    def run_publish(self, r):
        return r.py(
            'publish',
            'pitchiq',
            'publish_report',
            no_retry={pm.NAMES_REFUSED_RC: pm.names_card},
            card=pm.unread_card,
        )

    def test_a_refused_publish_with_no_report_gets_the_could_card_at_once(
        self, tmp_path, monkeypatch
    ):
        text = 'refused: ' + pub._names_refusal(['1 figure(s) named'], None, 'clusters')
        r, tries = self.a_run(tmp_path, monkeypatch, [pm.NAMES_REFUSED_RC, 0], [text, ''])
        with pytest.raises(pm.Stop) as e:
            self.run_publish(r)
        assert len(tries) == 1 and e.value.coach == pm.NAMES_COULD

    def test_a_failed_read_is_tried_again_then_says_the_names_could_not_be_checked(
        self, tmp_path, monkeypatch
    ):
        text = f'refused: {pub.UNREAD_MARK} on this match (ConnectionError); nothing was written'
        r, tries = self.a_run(tmp_path, monkeypatch, [1, 1], [text, text])
        with pytest.raises(pm.Stop, match='failed twice') as e:
            self.run_publish(r)
        assert len(tries) == 2
        assert e.value.coach == pm.NAMES_UNREAD != pm.FAILED_TWICE
        assert 'could not be checked' in e.value.coach and 'failed twice' not in e.value.coach

    def test_any_other_failure_still_says_a_step_failed_twice(self, tmp_path, monkeypatch):
        r, _ = self.a_run(tmp_path, monkeypatch, [1, 1], ['KeyError: 7', 'KeyError: 7'])
        with pytest.raises(pm.Stop) as e:
            self.run_publish(r)
        assert e.value.coach == pm.FAILED_TWICE

    def test_the_messages_carry_the_marks_unchanged(self):
        assert pub.NO_REPORT_MARK in pub._names_refusal(['x'], None, 'clusters')
        assert pub.NO_REPORT_MARK not in pub._names_refusal(['x'], 'people', 'clusters')
        assert pub.UNREAD_MARK == 'could not read what a coach has named'
        with pytest.raises(pub.PublishError, match=pub.UNREAD_MARK):
            pub.check_names_match_mode(FakeSite({}, fail=True), 'clusters')


class TestPassSwitches:
    @pytest.fixture
    def run(self, tmp_path, monkeypatch):
        monkeypatch.setattr(pm, 'TRACK', tmp_path / 'track')
        monkeypatch.setattr(pm, 'DATA', tmp_path)
        monkeypatch.setattr(pm, 'passed', lambda tag: True)
        for k in ('PIQ_KEEP', 'PIQ_TRUNC'):
            monkeypatch.delenv(k, raising=False)
        a = types.SimpleNamespace(game='zz', plan=False, video=tmp_path / 'v.mp4', lines='white')
        return pm.Run(a)

    def begin(self, tag):
        """What the pass does after the stamp: open its log."""
        d = pm.TRACK / 'half' / tag
        d.mkdir(parents=True, exist_ok=True)
        (d / 'log.txt').write_text('start\n')

    def test_defaults_leave_no_file_and_no_message(self, run):
        pm.stamp_pass('zz1')
        assert not pm.pass_stamp_file('zz1').exists()
        assert pm.switch_problems(run) == []

    def test_a_pass_with_nothing_saved_counts_as_the_defaults(self, run, monkeypatch):
        monkeypatch.setenv('PIQ_KEEP', '63')
        assert pm.pass_made_with('zz1') == pm.DEFAULT_SWITCHES
        assert pm.switch_problems(run)  # finished with the defaults, asked for 63: stop

    def test_a_run_resumed_with_the_setting_it_began_with_is_not_stopped(self, run, monkeypatch):
        monkeypatch.setenv('PIQ_KEEP', '63')
        monkeypatch.setenv('PIQ_TRUNC', '20')
        for t in run.tags:
            pm.stamp_pass(t)
            self.begin(t)
        assert pm.pass_made_with('zz1') == {'PIQ_KEEP': 63, 'PIQ_TRUNC': '20'}
        assert pm.switch_problems(run) == []

    def test_another_setting_over_the_finished_pass_still_stops(self, run, monkeypatch):
        monkeypatch.setenv('PIQ_KEEP', '63')
        for t in run.tags:
            pm.stamp_pass(t)
            self.begin(t)
        monkeypatch.setenv('PIQ_KEEP', '50')
        assert 'PIQ_KEEP=50 is set' in pm.switch_problems(run)[0]
        monkeypatch.delenv('PIQ_KEEP')
        monkeypatch.setenv('PIQ_TRUNC', '20')
        assert pm.switch_problems(run)

    def test_one_half_differing_is_enough(self, run, monkeypatch):
        monkeypatch.setenv('PIQ_KEEP', '63')
        pm.stamp_pass('zz1')
        self.begin('zz1')
        self.begin('zz2')  # begun with the defaults, nothing saved
        assert pm.switch_problems(run)

    def test_a_second_try_keeps_what_the_first_began_with(self, run, monkeypatch):
        monkeypatch.setenv('PIQ_KEEP', '63')
        pm.stamp_pass('zz1')
        self.begin('zz1')
        monkeypatch.delenv('PIQ_KEEP')
        pm.stamp_pass('zz1')  # resumed with nothing set
        assert pm.pass_made_with('zz1')['PIQ_KEEP'] == 63

    def test_an_attempt_that_never_began_leaves_no_stamp_behind(self, run, monkeypatch):
        monkeypatch.setenv('PIQ_KEEP', '63')
        pm.stamp_pass('zz1')
        assert pm.pass_stamp_file('zz1').exists()
        monkeypatch.delenv('PIQ_KEEP')
        pm.stamp_pass('zz1')
        assert not pm.pass_stamp_file('zz1').exists()

    def test_a_bad_stamp_counts_as_the_defaults(self, run):
        f = pm.pass_stamp_file('zz1')
        f.parent.mkdir(parents=True)
        f.write_text('not json')
        assert pm.pass_made_with('zz1') == pm.DEFAULT_SWITCHES


def a_half(tag, top=None):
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
    if top is not None:
        h['top_full_window'] = top
    return h


class TestMergeTopSpeedRule:
    def test_halves_made_the_same_way_merge(self):
        from pitchiq.experiments import cached_report

        assert cached_report.merge([a_half('a', True), a_half('b', True)])['top_full_window']
        assert 'top_full_window' not in cached_report.merge([a_half('a'), a_half('b')])

    def test_halves_made_two_ways_are_refused(self):
        from pitchiq.experiments import cached_report

        for pair in ((a_half('a', True), a_half('b')), (a_half('a'), a_half('b', True))):
            with pytest.raises(ValueError, match='top-speed rule'):
                cached_report.merge(list(pair))

    def test_no_mark_counts_as_off(self):
        from pitchiq.experiments import cached_report

        cached_report.merge([a_half('a', False), a_half('b')])  # no error


class TestLastTry:
    def test_the_card_judges_only_the_latest_try(self, tmp_path, monkeypatch):
        """The log is appended to: an earlier try's reason must not reach the card."""
        monkeypatch.setattr(pm, 'DATA', tmp_path)
        r = pm.Run(
            types.SimpleNamespace(game='zz', plan=False, video=tmp_path / 'v.mp4', lines='w')
        )
        r.logs.mkdir(parents=True)
        log = r.logs / 'publish.log'
        log.write_text(
            '\n=== then  x\nrefused: ' + pub._names_refusal(['x'], None, 'clusters') + '\n',
            encoding='utf-8',
        )  # an earlier run's try: no published report
        texts = ['refused: ' + pub._names_refusal(['x'], 'people', 'clusters')]

        def launch(name, args):
            with open(log, 'a', encoding='utf-8') as f:
                f.write('\n=== now  y\n' + texts[0] + '\n')
            return pm.NAMES_REFUSED_RC

        r.launch = launch
        with pytest.raises(pm.Stop) as e:
            r.py('publish', 'p', no_retry={pm.NAMES_REFUSED_RC: pm.names_card})
        assert e.value.coach == pm.NAMES_REFUSED  # 'would', not the old try's 'could'

    def test_a_twice_failed_step_ignores_the_first_trys_reason(self, tmp_path, monkeypatch):
        monkeypatch.setattr(pm, 'DATA', tmp_path)
        r = pm.Run(
            types.SimpleNamespace(game='zz', plan=False, video=tmp_path / 'v.mp4', lines='w')
        )
        r.logs.mkdir(parents=True)
        log = r.logs / 'publish.log'
        said = [f'{pub.UNREAD_MARK} on this match (X)', 'KeyError: 7']

        def launch(name, args):
            with open(log, 'a', encoding='utf-8') as f:
                f.write(f'\n=== try\n{said.pop(0)}\n')
            return 1

        r.launch = launch
        with pytest.raises(pm.Stop) as e:
            r.py('publish', 'p', card=pm.unread_card)
        assert e.value.coach == pm.FAILED_TWICE
