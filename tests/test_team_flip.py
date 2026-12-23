"""Publishing again with the two teams the other way round, on a match a coach has worked on.

The coach's saved answer to "Which shirts are yours?" (`cvMapping/ours`) and their links
(`cvMapping/players`) were made against the report on the site. A re-run can put team_a and
team_b the other way round; the publisher says so, in one warning, and still publishes.
No site: Firestore is the fake dict of `test_connect_fix`.
"""

from test_connect_fix import BASE, ID, Site, a_report

from pitchiq import publish_to_firestore as pub
from pitchiq.cli.publish_report import describe

LIGHT, DARK = [200.0, 128.0, 128.0], [60.0, 150.0, 150.0]
SAVED = {f'{BASE}/cvMapping/ours': {'byCluster': {'team': 'team_a'}}}
LINKED = {f'{BASE}/cvMapping/players': {'byCluster': {'3': 'p1'}}}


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


def run(site, new):
    return pub.publish(new, 'T', 'M', client=site)


def test_a_flip_with_a_saved_answer_warns_and_still_publishes():
    site = published(LIGHT, DARK, SAVED)
    written = run(site, report(DARK, LIGHT))
    assert len(written['warnings']) == 1
    text = written['warnings'][0]
    assert 'the other way round' in text and "coach's saved answer (team_a)" in text
    assert 'Change which shirts are yours' in text and 'cvMapping/ours' in text
    assert written['summary'] and ('set', f'{BASE}/cvStats/summary') in site.writes
    assert any(line.lstrip().startswith('WARNING') for line in describe(written, False))


def test_a_flip_with_only_links_warns_about_the_guess():
    written = run(published(LIGHT, DARK, LINKED), report(DARK, LIGHT))
    assert "page's guess from their links" in written['warnings'][0]


def test_the_same_teams_or_an_unworked_match_say_nothing():
    assert run(published(LIGHT, DARK, SAVED), report(LIGHT, DARK))['warnings'] == []
    assert run(published(LIGHT, DARK), report(DARK, LIGHT))['warnings'] == []  # nothing to protect
    only_not_a_player = {f'{BASE}/cvMapping/players': {'byCluster': {'3': pub.NOT_A_PLAYER}}}
    assert run(published(LIGHT, DARK, only_not_a_player), report(DARK, LIGHT))['warnings'] == []
    first = Site(SAVED)  # nothing published yet
    assert run(first, report(DARK, LIGHT))['warnings'] == []


def test_kits_too_alike_to_tell_are_not_called_a_flip():
    close = [LIGHT[0] + 5, LIGHT[1] + 3, LIGHT[2]]
    assert run(published(LIGHT, close, SAVED), report(close, LIGHT))['warnings'] == []
    assert pub.teams_are_flipped(clusters(LIGHT, DARK), clusters(DARK, LIGHT))
    assert not pub.teams_are_flipped(clusters(LIGHT, DARK), clusters(LIGHT, DARK))
    assert not pub.teams_are_flipped(clusters(LIGHT, DARK), [])  # no colours: no opinion
    assert not pub.teams_are_flipped([{'team': 'team_a'}], clusters(DARK, LIGHT))


def test_a_read_that_fails_is_a_warning_and_not_a_stop():
    site = published(LIGHT, DARK, SAVED)
    site.fail_reads = ('cvMapping/ours',)
    written = run(site, report(DARK, LIGHT))
    assert 'could not check' in written['warnings'][0]
    assert written['summary']
