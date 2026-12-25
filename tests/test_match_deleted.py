"""The PC's run and a match a coach deleted: nothing is written back under it."""

from __future__ import annotations

import pytest

from pitchiq import publish_to_firestore as ptf
from pitchiq import run_progress as rp
from pitchiq.cli import process_match as pm
from pitchiq.cli import publish_report, publish_viewer
from pitchiq.experiments import pincal as PC
from test_publish_to_firestore import FakeClient, a_report

MATCH = 'teams/T/matches/M'


class Site(FakeClient):
    """The match document can go at any point: after `writes_left` writes, or at once."""

    def __init__(self, deleted=False, writes_left=None, offline=False):
        super().__init__()
        self.deleted, self.writes_left, self.offline = deleted, writes_left, offline
        self.asked = 0

    def collection(self, name):
        return _Coll(super().collection(name))

    def under(self):
        return sorted(p for p in self.store if p.startswith(MATCH + '/'))


class _Coll:
    def __init__(self, inner):
        self.inner = inner

    def document(self, name):
        return _Doc(self.inner.document(name))

    def list_documents(self):
        return [_Doc(d) for d in self.inner.list_documents()]


class _Doc:
    def __init__(self, inner):
        self.inner, self.id, self.site, self.path = inner, inner.id, inner.client, inner.path

    def collection(self, name):
        return _Coll(self.inner.collection(name))

    def get(self, **kw):
        if self.path != MATCH:
            return self.inner.get()
        self.site.asked += 1
        if self.site.offline:
            raise ConnectionError('no route')
        return type('Snap', (), {'exists': not self.site.deleted, 'to_dict': lambda s: {}})()

    def set(self, data):
        self.inner.set(data)
        if self.site.writes_left is not None:
            self.site.writes_left -= 1
            self.site.deleted = self.site.deleted or self.site.writes_left <= 0

    def update(self, data):
        if self.site.deleted:
            raise KeyError('no document to update')
        self.inner.update(data)

    def delete(self):
        self.inner.delete()


def test_only_an_answer_of_not_there_is_deleted():
    assert rp.match_gone(Site(deleted=True), 'T', 'M')
    assert not rp.match_gone(Site(), 'T', 'M')
    assert not rp.match_gone(Site(deleted=True, offline=True), 'T', 'M')
    assert not rp.match_gone(object(), 'T', 'M')


def test_progress_stops_quietly_when_the_match_goes(capsys, monkeypatch):
    monkeypatch.setattr(rp, 'server_time', lambda: 0)
    site = Site()
    progress = rp.Progress(site, 'T', 'M')
    progress.begin('panorama_h1')
    assert site.under() == [f'{MATCH}/cvRun/progress']
    site.store.clear()  # the coach deletes the match, records and all
    site.deleted = True
    progress.begin('pins')
    progress.stopped('x')
    progress.finished()
    assert site.under() == []
    assert capsys.readouterr().out.count('deleted on the site') == 1
    assert site.asked == 2  # not asked again once known


def test_progress_is_still_written_when_the_check_cannot_be_made(monkeypatch):
    monkeypatch.setattr(rp, 'server_time', lambda: 0)
    site = Site(offline=True)
    rp.Progress(site, 'T', 'M').begin('panorama_h1')
    assert site.under() == [f'{MATCH}/cvRun/progress']


@pytest.fixture
def pano(monkeypatch):
    head = dict(w=10, h=10, parts=2, bytes=2, tag='zz1')
    monkeypatch.setattr(PC, 'pano_parts', lambda tag: (head, ['a', 'b']))


def test_no_picture_is_sent_to_a_deleted_match(pano):
    site = Site(deleted=True)
    with pytest.raises(rp.MatchDeleted):
        PC.upload_pano(site, 'T', 'M', 1, 'zz1')
    assert site.under() == []


def test_a_delete_while_the_picture_goes_up_leaves_nothing(pano):
    site = Site(writes_left=1)
    with pytest.raises(rp.MatchDeleted):
        PC.upload_pano(site, 'T', 'M', 1, 'zz1')
    assert site.under() == []


def test_a_problem_note_for_a_deleted_match_is_dropped():
    PC.mark_problem(Site(deleted=True), 'T', 'M', 1, 'no fit')
    with pytest.raises(KeyError):  # any other failure is still a failure
        site = Site()
        site.collection = lambda name: (_ for _ in ()).throw(KeyError('boom'))
        PC.mark_problem(site, 'T', 'M', 1, 'no fit')


def test_the_wait_for_pins_ends_when_the_match_is_deleted(tmp_path, monkeypatch):
    monkeypatch.setattr(PC, 'here', lambda tag: tmp_path)
    monkeypatch.setattr(PC, 'read_pins', lambda *a: None)
    run = type('Run', (), {})()
    run.a = type('A', (), {'team': 'T', 'match': 'M', 'no_wait': False})()
    with pytest.raises(pm.Stop, match='deleted on the site'):
        pm.wait_for_pins(run, Site(deleted=True), 'zz1')


@pytest.mark.parametrize('writes', [None, 1, 3])
def test_publish_leaves_nothing_under_a_deleted_match(writes):
    """Deleted before it starts (None), just after its first write, or a few in."""
    site = Site(deleted=writes is None, writes_left=writes)
    with pytest.raises(rp.MatchDeleted):
        ptf.publish(a_report(), 'T', 'M', client=site)
    assert site.under() == []


def test_publish_goes_on_when_the_match_cannot_be_read():
    site = Site(deleted=True, offline=True)
    assert ptf.publish(a_report(), 'T', 'M', client=site)['summary']
    assert f'{MATCH}/cvStats/summary' in site.under()


@pytest.mark.parametrize('writes', [None, 1])
def test_the_viewer_publish_stops_too(writes):
    site = Site(deleted=writes is None, writes_left=writes)
    index = {'schema': 1, 'halves': [{'chunks': ['xy1_00']}], 'moments': []}
    with pytest.raises(rp.MatchDeleted):
        ptf.publish_viewer(index, [{'id': 'xy1_00'}], 'T', 'M', client=site)
    assert site.under() == []


def test_the_commands_say_so_with_their_own_exit_code(tmp_path, monkeypatch, capsys):
    def gone(*a, **kw):
        raise rp.MatchDeleted('x')

    report = tmp_path / 'r.json'
    report.write_text('{}')
    monkeypatch.setattr(publish_report, 'publish', gone)
    args = [str(report), '--team', 'T', '--match', 'M']
    assert publish_report.main(args) == ptf.MATCH_DELETED_RC
    assert 'results on this computer are kept' in capsys.readouterr().err
    monkeypatch.setattr(publish_viewer, 'publish_viewer', gone)
    monkeypatch.setattr(publish_viewer, 'load_view', lambda folder: ({}, []))
    (tmp_path / 'index.json').write_text('{}')
    args = [str(tmp_path), '--team', 'T', '--match', 'M']
    assert publish_viewer.main(args) == ptf.MATCH_DELETED_RC
