"""Publishing again with the two teams the other way round, on a match a coach has worked on.

The coach's saved answer to "Which shirts are yours?" (`cvMapping/ours`) and their links
(`cvMapping/players`) were made against the report on the site. A re-run can put team_a and
team_b the other way round. The publisher then moves the saved answer to the other team, in the
same transaction as the report's `identity` and `summary`, so the coach keeps seeing the shirts
they chose; kits too alike to tell are left alone, and the warning says so.
No site: Firestore is the fake dict of `test_connect_fix`, with a transaction that buffers its
writes and applies them all or none.
"""

import pytest
from test_connect_fix import BASE, ID, Site, a_report

from pitchiq import publish_to_firestore as pub
from pitchiq.cli.publish_report import describe

LIGHT, DARK = [200.0, 128.0, 128.0], [60.0, 150.0, 150.0]
OURS = f'{BASE}/cvMapping/ours'
PLAYERS = f'{BASE}/cvMapping/players'
SUMMARY = f'{BASE}/cvStats/summary'
SAVED = {OURS: {'byCluster': {'team': 'team_a'}, 'updatedBy': 'coach-1'}}
LINKED = {PLAYERS: {'byCluster': {'3': 'p1'}}}


def clusters(team_a, team_b):
    """Four clusters a team, wearing that team's kit."""
    out = []
    for i in range(4):
        out.append({'cluster_id': i, 'team': 'team_a', 'colour': list(team_a)})
        out.append({'cluster_id': 10 + i, 'team': 'team_b', 'colour': list(team_b)})
    return out


def report(team_a, team_b):
    return {**a_report(), 'clusters': clusters(team_a, team_b)}


def published(team_a, team_b, *more):
    docs = {ID: {'clusters': clusters(team_a, team_b)}}
    for extra in more:
        docs.update(extra)
    return Site(docs)


class Aborted(RuntimeError):
    pass


class Txn:
    def __init__(self):
        self.ops = []

    def set(self, ref, data):
        self.ops.append(('set', ref, dict(data)))

    def update(self, ref, data):
        self.ops.append(('update', ref, dict(data)))


@pytest.fixture(autouse=True)
def fake_transaction(monkeypatch):
    """Firestore's transaction, on the dict site: reads at once, writes buffered and applied
    together. `site.interfere` runs once before the first commit (somebody else wrote: the
    attempt is dropped and the body runs again); `site.refuse` makes the commit fail."""
    runs = []

    def run(db, fn):
        runs.append(1)
        for _ in range(3):
            txn = Txn()
            out = fn(txn)
            if getattr(db, 'interfere', None):
                interfere, db.interfere = db.interfere, None
                interfere()
                continue
            if getattr(db, 'refuse', False):
                raise Aborted('the commit failed')
            for kind, ref, data in txn.ops:
                if kind == 'set':
                    ref.set(data)
                else:
                    for dotted, value in data.items():
                        head, _, tail = dotted.partition('.')
                        doc = db.docs[ref.path]
                        db.docs[ref.path] = {**doc, head: {**doc[head], tail: value}}
                    db.writes.append(('update', ref.path))
            return out
        raise Aborted('too many attempts')

    monkeypatch.setattr(pub, '_run_in_transaction', run, raising=False)
    return runs


def run(site, new):
    return pub.publish(new, 'T', 'M', client=site)


def test_a_flip_with_a_saved_answer_moves_it_in_the_same_write_and_says_so():
    site = published(LIGHT, DARK, SAVED, LINKED)
    written = run(site, report(DARK, LIGHT))
    assert site.docs[OURS]['byCluster']['team'] == 'team_b'  # the shirts they chose, still
    assert site.docs[OURS]['updatedBy'] == 'coach-1'  # only the team moved
    assert site.docs[PLAYERS] == LINKED[PLAYERS]  # links as they were
    assert site.docs[ID]['clusters'][0]['colour'] == DARK  # the new report landed
    assert ('set', SUMMARY) in site.writes and ('update', OURS) in site.writes
    assert len(written['warnings']) == 1
    text = written['warnings'][0]
    assert 'the other way round' in text and 'changed to team_b' in text and 'was team_a' in text
    assert 'links stay' in text
    assert any(line.lstrip().startswith('WARNING') for line in describe(written, False))


def test_publishing_the_same_report_twice_does_not_flip_it_back():
    site = published(LIGHT, DARK, SAVED)
    flipped = report(DARK, LIGHT)
    run(site, flipped)
    again = run(site, flipped)
    assert site.docs[OURS]['byCluster']['team'] == 'team_b'
    assert again['warnings'] == []
    run(site, flipped)
    assert site.docs[OURS]['byCluster']['team'] == 'team_b'


def test_a_report_that_does_not_land_moves_nothing():
    site = published(LIGHT, DARK, SAVED)
    site.refuse = True
    with pytest.raises(Aborted):
        run(site, report(DARK, LIGHT))
    assert site.docs[OURS]['byCluster']['team'] == 'team_a'
    assert site.docs[ID]['clusters'][0]['colour'] == LIGHT  # still the old identity
    assert SUMMARY not in site.docs


def test_a_coach_who_changes_the_answer_meanwhile_is_not_overwritten():
    site = published(LIGHT, DARK, SAVED)

    def coach_answers():  # they pick team_b against the old report, as the commit is tried
        site.docs[OURS] = {'byCluster': {'team': 'team_b'}, 'updatedBy': 'coach-1'}

    site.interfere = coach_answers
    written = run(site, report(DARK, LIGHT))
    assert site.docs[OURS]['byCluster']['team'] == 'team_a'  # their pick moved, not the stale one
    assert 'was team_b' in written['warnings'][0]


def test_a_coach_who_deletes_the_answer_meanwhile_gets_none_back():
    site = published(LIGHT, DARK, SAVED)
    site.interfere = lambda: site.docs.pop(OURS)
    written = run(site, report(DARK, LIGHT))
    assert OURS not in site.docs and written['warnings'] == []
    assert site.docs[ID]['clusters'][0]['colour'] == DARK


def test_kits_too_alike_to_tell_leave_the_answer_and_the_warning_says_so():
    close = [LIGHT[0] + 5, LIGHT[1] + 3, LIGHT[2]]
    for new in (report(close, LIGHT), report(LIGHT, close)):
        site = published(LIGHT, close, SAVED)
        written = run(site, new)
        assert site.docs[OURS]['byCluster']['team'] == 'team_a'
        assert len(written['warnings']) == 1
        text = written['warnings'][0]
        assert 'too alike' in text and 'left as it was' in text and 'team_a' in text
        assert written['summary'] and ('set', SUMMARY) in site.writes
    assert pub.teams_flip_state(clusters(LIGHT, close), clusters(close, LIGHT)) == 'alike'


def test_a_flip_with_only_links_changes_nothing_and_says_there_is_no_answer_to_change():
    site = published(LIGHT, DARK, LINKED)
    written = run(site, report(DARK, LIGHT))
    assert OURS not in site.docs and ('update', OURS) not in site.writes
    assert 'no saved answer to change' in written['warnings'][0]
    assert site.docs[PLAYERS] == LINKED[PLAYERS]


def test_the_same_teams_or_an_unworked_match_say_nothing_and_use_no_transaction(fake_transaction):
    site = published(LIGHT, DARK, SAVED)
    assert run(site, report(LIGHT, DARK))['warnings'] == []
    assert site.docs[OURS] == SAVED[OURS]
    assert run(published(LIGHT, DARK), report(DARK, LIGHT))['warnings'] == []  # nothing to protect
    only_not_a_player = {PLAYERS: {'byCluster': {'3': pub.NOT_A_PLAYER}}}
    assert run(published(LIGHT, DARK, only_not_a_player), report(DARK, LIGHT))['warnings'] == []
    first = Site(SAVED)  # nothing published yet: the report is written as it always was
    assert run(first, report(DARK, LIGHT))['warnings'] == []
    assert first.docs[OURS] == SAVED[OURS]
    # only the first of these had a saved answer on a published report
    assert len(fake_transaction) == 1


def test_clusters_with_no_colour_say_nothing():
    assert pub.teams_flip_state(clusters(LIGHT, DARK), []) == 'unknown'
    assert pub.teams_flip_state(clusters(LIGHT, DARK), clusters(LIGHT, DARK)) == 'same'
    assert pub.teams_flip_state(clusters(LIGHT, DARK), clusters(DARK, LIGHT)) == 'flipped'
    assert pub.teams_flip_state([{'team': 'team_a'}], clusters(DARK, LIGHT)) == 'unknown'
    site = published(LIGHT, DARK, SAVED)
    assert run(site, {**a_report(), 'clusters': []})['warnings'] == []
    assert site.docs[OURS] == SAVED[OURS]


def test_a_read_that_fails_is_a_warning_and_not_a_stop():
    site = published(LIGHT, DARK, SAVED)
    site.fail_reads = ('cvMapping/ours',)
    written = run(site, report(DARK, LIGHT))
    assert 'could not check' in written['warnings'][0]
    assert written['summary'] and site.docs[OURS] == SAVED[OURS]
