"""A check that stops a run before the site is read still tells the coach's card why.

`run_steps` runs `check_video` and `check_inputs` before `check_site` points the progress card
at the match, so an early stop (no look model, no disk, a wrong video) wrote nowhere: the
coach's card kept its old state, even "done". No site: Firestore is a fake that remembers sets.
"""

from pathlib import Path
from types import SimpleNamespace

import pytest

from pitchiq import publish_to_firestore, run_progress
from pitchiq.cli import notify
from pitchiq.cli import process_match as pm


class Doc:
    def __init__(self, site, path, exists=True):
        self.site, self.path, self._exists = site, path, exists

    def collection(self, name):
        return Col(self.site, f'{self.path}/{name}')

    def get(self):
        self.site.reads.append(self.path)
        return SimpleNamespace(exists=self._exists or self.path in self.site.docs)

    def set(self, data):
        self.site.docs[self.path] = dict(data)


class Col:
    def __init__(self, site, path):
        self.site, self.path = site, path

    def document(self, name):
        path = f'{self.path}/{name}'
        return Doc(self.site, path, exists=name not in self.site.missing)


class Site:
    def __init__(self, missing=()):
        self.docs, self.reads, self.missing = {}, [], missing

    def collection(self, name):
        return Col(self, name)


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setattr(pm, 'DATA', tmp_path)
    monkeypatch.setattr(notify, 'send', lambda *a, **k: None)
    monkeypatch.setattr(run_progress, 'server_time', lambda: 'server time')
    monkeypatch.setattr(pm, 'stop_early', lambda r: None)
    site = Site()
    monkeypatch.setattr(publish_to_firestore, '_client', lambda *a, **k: site)
    monkeypatch.setattr(pm, 'check_video', lambda path: 1.0)
    a = SimpleNamespace(
        game='zz', plan=False, video=Path('v.mp4'), lines='white', no_publish=False,
        team='T', match='M', ours='lighter',
    )  # fmt: skip
    r = pm.Run(a)
    r.say = lambda *x: None
    return r, site


CARD = 'teams/T/matches/M/cvRun/progress'
WORDS = 'The processing computer is not set up for the player-identity step.'


def test_a_stop_in_check_inputs_reaches_the_coach_card(run, monkeypatch):
    r, site = run

    def check_inputs(run_):
        raise pm.Stop('before anything long: no look model', coach=WORDS)

    monkeypatch.setattr(pm, 'check_inputs', check_inputs)
    assert pm.run_steps(r) == 1
    card = site.docs[CARD]
    assert card['state'] == 'stopped' and card['message'] == WORDS


def test_a_stop_in_check_video_reaches_it_too(run, monkeypatch):
    r, site = run

    def check_video(path):
        raise pm.Stop('v.mp4 is 1280x720', coach='The video is not the export.')

    monkeypatch.setattr(pm, 'check_video', check_video)
    assert pm.run_steps(r) == 1
    assert site.docs[CARD]['message'] == 'The video is not the export.'


def test_another_run_going_is_left_to_write_its_own_card(run, monkeypatch):
    r, site = run

    def check_inputs(run_):
        raise pm.Stop(f'before anything long: {pm.ANOTHER_RUN}: PID 7', coach='not ready')

    monkeypatch.setattr(pm, 'check_inputs', check_inputs)
    assert pm.run_steps(r) == 1
    assert CARD not in site.docs


def test_no_card_is_made_for_a_match_that_is_not_there_or_for_no_site(run, monkeypatch):
    r, site = run
    site.missing = ('M',)

    def check_inputs(run_):
        raise pm.Stop('before anything long: x', coach='x')

    monkeypatch.setattr(pm, 'check_inputs', check_inputs)
    assert pm.run_steps(r) == 1
    assert site.docs == {}
    r.a.no_publish, r.a.team, r.a.match = True, None, None
    assert pm.run_steps(r) == 1  # no site at all: nothing to tell, nothing breaks
    assert site.docs == {}


def test_a_site_that_cannot_be_reached_does_not_hide_the_stop(run, monkeypatch):
    r, site = run

    def refuse(*a, **k):
        raise publish_to_firestore.PublishError('no key')

    monkeypatch.setattr(publish_to_firestore, '_client', refuse)
    monkeypatch.setattr(pm, 'check_inputs', lambda run_: (_ for _ in ()).throw(pm.Stop('x')))
    assert pm.run_steps(r) == 1
    assert site.docs == {}
