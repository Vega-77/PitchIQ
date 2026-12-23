// Which tracked figures are the coach's own team's, and how much of them is matched.
//
// The pure half: `shared/report-own-team.js` on figures built like the two kinds of video
// report. What the coach sees of it is in smoke.test.js.

import { test } from 'node:test';
import assert from 'node:assert/strict';

import {
    ownTeam, ownFor, ownFigures, figureShown, figureMinutes, hasBothTeams, teamFigure, ENOUGH_SHARE,
    NOT_A_PLAYER, playerCoverage, SIDE_SIZE, coveredMinutes,
} from '../shared/report.js';
import { figuresOf, REPORT_KINDS } from './fixtures.js';

/** The first `n` figures of a team, as a mapping to players. */
function matchFirst(clusters, team, n, player = 'p-rae') {
    return Object.fromEntries(
        clusters.filter((c) => c.team === team).slice(0, n).map((c) => [String(c.cluster_id), player]),
    );
}

// ------------------------------------------------------------- which team is ours

test('what the coach said wins over what their matches show', () => {
    const { clusters, tracks } = figuresOf('joined');
    const mapping = matchFirst(clusters, 'team_a', 5);
    const found = ownTeam({ figures: clusters, tracks, mapping, saved: 'team_b' });
    assert.deepEqual(found, { shirts: 'team_b', source: 'saved', canSplit: true });
});

test('matches that agree say which team is ours, and a few strays do not change it', () => {
    const { clusters, tracks } = figuresOf('today');
    const mapping = {
        ...matchFirst(clusters, 'team_b', 6),
        // One figure of the other shirts matched too: the merge ignores teams, so it happens.
        ...matchFirst(clusters, 'team_a', 1, 'p-amir'),
    };
    const found = ownTeam({ figures: clusters, tracks, mapping, saved: null });
    assert.equal(found.shirts, 'team_b');
    assert.equal(found.source, 'links');
});

test('too few matches, or matches that split, ask instead of guessing', () => {
    const { clusters, tracks } = figuresOf('joined');
    // Two matches are not enough, however clear.
    assert.equal(ownTeam({ figures: clusters, tracks, mapping: matchFirst(clusters, 'team_a', 2) }).shirts, null);
    // Three on each side: no side is ours.
    const split = { ...matchFirst(clusters, 'team_a', 3), ...matchFirst(clusters, 'team_b', 3, 'p-amir') };
    const found = ownTeam({ figures: clusters, tracks, mapping: split });
    assert.equal(found.shirts, null);
    assert.equal(found.canSplit, true, 'a report with both teams must be asked, not left alone');
    // "Not a player" says nothing about whose shirts are whose.
    const ruledOut = matchFirst(clusters, 'team_a', 5, NOT_A_PLAYER);
    assert.equal(ownTeam({ figures: clusters, tracks, mapping: ruledOut }).shirts, null);
});

test('a report that does not tell two teams apart has nothing to ask', () => {
    const { clusters, tracks } = figuresOf('joined');
    const unknown = clusters.map((c) => ({ ...c, team: 'unknown' }));
    const noTeam = clusters.map(({ team, ...rest }) => rest);
    const oneTeam = clusters.map((c) => ({ ...c, team: c.team === 'team_b' ? 'unknown' : c.team }));
    for (const list of [unknown, noTeam, oneTeam, [], null]) {
        assert.equal(hasBothTeams(list), false);
        const found = ownTeam({ figures: list, tracks, mapping: {}, saved: 'team_a' });
        assert.deepEqual(found, { shirts: null, source: null, canSplit: false });
    }
});

// ------------------------------------------------------------- what is listed

test('today\'s report: 174 of 375 listed, the rest behind one line, longest first', () => {
    const { clusters, tracks } = figuresOf('today');
    const shape = REPORT_KINDS.today;
    assert.equal(clusters.length, shape.team_a + shape.team_b + shape.unknown);

    const view = ownFigures({ figures: clusters, tracks, mapping: {}, ours: 'team_a' });
    assert.equal(view.main.length, 174);
    assert.ok(view.main.every((r) => r.cluster.team === 'team_a'));
    assert.equal(view.others.length, 201);
    assert.equal(view.otherTeam, 182);
    assert.equal(view.unclear, 19);

    const minutes = view.main.map((r) => r.minutes);
    assert.deepEqual(minutes, [...minutes].sort((a, b) => b - a), 'not longest first');
    assert.equal(view.matchedCount, 0);
    assert.equal(view.share, 0);
});

test('the people step\'s report: 44 listed, 42 behind the line, none unclear', () => {
    const { clusters, tracks } = figuresOf('joined');
    const view = ownFigures({ figures: clusters, tracks, mapping: {}, ours: 'team_b' });
    assert.equal(view.main.length, 42);
    assert.equal(view.others.length, 44);
    assert.equal(view.otherTeam, 44);
    assert.equal(view.unclear, 0);
});

test('the two kinds of report need very different numbers of matches for "enough"', () => {
    const enough = (kind) => ownFigures({
        figures: figuresOf(kind).clusters, tracks: figuresOf(kind).tracks, mapping: {}, ours: 'team_a',
    }).enoughCount;
    assert.ok(enough('joined') < 25, `the people step needs ${enough('joined')}`);
    assert.ok(enough('today') > 60, `today's entries need ${enough('today')}`);
    assert.ok(enough('joined') < enough('today'));
});

test('an entry already matched is never hidden, whichever team it is on', () => {
    const { clusters, tracks } = figuresOf('today');
    const other = clusters.filter((c) => c.team === 'team_b').slice(0, 2).map((c) => c.cluster_id);
    const unclear = clusters.find((c) => c.team === 'unknown').cluster_id;
    const mapping = {
        [other[0]]: 'p-rae', [other[1]]: NOT_A_PLAYER, [unclear]: 'p-amir',
    };
    const view = ownFigures({ figures: clusters, tracks, mapping, ours: 'team_a' });
    const listed = new Set(view.main.map((r) => r.cluster.cluster_id));
    for (const id of [...other, unclear]) assert.ok(listed.has(id), `figure ${id} was hidden`);
    assert.equal(view.main.length, 174 + 3);
    assert.equal(view.others.length, 201 - 3);
    assert.ok(view.main.every((r) => figureShown(r.cluster, 'team_a', mapping)));
    // And an unmatched one of the other team is not shown.
    const stray = clusters.find((c) => c.team === 'team_b' && !(c.cluster_id in mapping));
    assert.equal(figureShown(stray, 'team_a', mapping), false);
});

test('the share is the matched part of what is listed, by tracked time', () => {
    const { clusters, tracks } = figuresOf('joined');
    const view = ownFigures({ figures: clusters, tracks, mapping: {}, ours: 'team_a' });
    const total = view.totalMinutes;
    assert.ok(Math.abs(total - view.main.reduce((s, r) => s + r.minutes, 0)) < 1e-9);

    // Match the longest figures until the share passes "enough".
    const mapping = {};
    let share = 0;
    let count = 0;
    while (share < ENOUGH_SHARE) {
        mapping[String(view.main[count].cluster.cluster_id)] = 'p-rae';
        count += 1;
        share = ownFigures({ figures: clusters, tracks, mapping, ours: 'team_a' }).share;
    }
    assert.equal(count, view.enoughCount, 'the line the page draws is where the share is reached');
    assert.ok(share >= ENOUGH_SHARE && share < ENOUGH_SHARE + 0.1);
    // A ruled-out figure is not matched time.
    const withRuledOut = ownFigures({
        clusters, tracks, mapping: { [view.main[0].cluster.cluster_id]: NOT_A_PLAYER }, ours: 'team_a',
    });
    assert.equal(withRuledOut.share, 0);
});

test('with no known team everything is listed in the order the page always had', () => {
    const { clusters, tracks } = figuresOf('joined');
    const view = ownFigures({ figures: clusters, tracks, mapping: {}, ours: null });
    assert.equal(view.main.length, clusters.length);
    assert.equal(view.others.length, 0);
    const frames = view.main.map((r) => r.cluster.sightings);
    assert.deepEqual(frames, [...frames].sort((a, b) => b - a));
});

test('a figure\'s time is its track row\'s, and zero without one', () => {
    assert.equal(figureMinutes({ minutes_tracked: 4 }), 4);
    assert.equal(figureMinutes(undefined), 0);
});

test('a team\'s picture is its clearest one, else the one seen most', () => {
    const { clusters } = figuresOf('joined');
    const withPicture = clusters.map((c) => (c.cluster_id === 5
        ? { ...c, thumb: 'data:image/png;base64,AA', thumb_height_px: 90 } : c));
    assert.equal(teamFigure(withPicture, 'team_a').figure.cluster_id, 5);
    assert.equal(teamFigure(clusters, 'team_a').figure.cluster_id, 0);
    assert.equal(teamFigure(clusters, 'team_b').count, 42);
    assert.deepEqual(teamFigure([], 'team_a'), { figure: null, count: 0 });
});

// -------------------------------------------- a run that was told which shirts are ours

test('the report\'s own team comes after what the coach said and before what their matches show', () => {
    const { clusters, tracks } = figuresOf('joined');
    const mapping = matchFirst(clusters, 'team_b', 6);
    // Told: team_a, even though the coach's links all sit on team_b.
    assert.deepEqual(
        ownTeam({ figures: clusters, tracks, mapping, saved: null, reported: 'team_a' }),
        { shirts: 'team_a', source: 'report', canSplit: true },
    );
    // The coach's own answer is still first.
    assert.deepEqual(
        ownTeam({ figures: clusters, tracks, mapping, saved: 'team_b', reported: 'team_a' }),
        { shirts: 'team_b', source: 'saved', canSplit: true },
    );
});

test('a report that says nothing, or something odd, is read as before', () => {
    const { clusters, tracks } = figuresOf('joined');
    for (const reported of [undefined, null, '', 'both', 'team_c']) {
        const found = ownTeam({ figures: clusters, tracks, mapping: {}, saved: null, reported });
        assert.deepEqual(found, { shirts: null, source: null, canSplit: true });
    }
    const mapping = matchFirst(clusters, 'team_b', 6);
    assert.equal(ownTeam({ figures: clusters, tracks, mapping, reported: undefined }).source, 'links');
});

test('a guess from the links is kept, and does not flip as more links are made', () => {
    const { clusters, tracks } = figuresOf('joined');
    const match = {
        cv: { identity: { clusters, tracks } },
        cvMapping: matchFirst(clusters, 'team_b', 4),
    };
    assert.equal(ownFor(match).own.shirts, 'team_b');
    // Now the coach links a longer run of the other shirts, enough to lead on its own.
    match.cvMapping = { ...match.cvMapping, ...matchFirst(clusters, 'team_a', 44, 'p-amir') };
    assert.equal(ownTeam({ figures: clusters, tracks, mapping: match.cvMapping }).shirts, 'team_a');
    assert.equal(ownFor(match).own.shirts, 'team_b', 'the guess flipped under the coach');
    assert.equal(ownFor(match).own.source, 'links');
    // Their own answer, or the report's, replaces it.
    assert.equal(ownFor({ ...match, savedOurs: 'team_a' }).own.shirts, 'team_a');
    assert.equal(ownFor({ ...match, cv: { identity: { clusters, tracks, ours_team: 'team_a' } } }).own.shirts, 'team_a');
});

test('a loaded match reads its saved answer, then its report, from where the page keeps them', () => {
    const { clusters, tracks } = figuresOf('joined');
    const match = { cv: { identity: { clusters, tracks, ours_team: 'team_b' } }, cvMapping: {} };
    assert.equal(ownFor(match).own.source, 'report');
    assert.equal(ownFor({ ...match, savedOurs: 'team_a' }).own.shirts, 'team_a');
    assert.equal(ownFor({ cv: { identity: { clusters, tracks } } }).own.shirts, null);
});

// ------------------------------------------------------------ one link per player

test('players linked: one per player however many figures, counted against who played', () => {
    const { clusters, tracks } = figuresOf('joined');
    const mapping = {
        ...matchFirst(clusters, 'team_a', 4, 'p-rae'),
        [String(clusters.filter((c) => c.team === 'team_a')[4].cluster_id)]: 'p-amir',
    };
    const view = ownFigures({ figures: clusters, tracks, mapping, ours: 'team_a' });
    const stint = [{ inS: 0, outS: null }];
    const roster = [
        { id: 'p-rae', stints: stint }, { id: 'p-amir', stints: stint },
        { id: 'p-sam', stints: stint }, { id: 'p-bench', stints: [] },
    ];
    const found = playerCoverage({ view, mapping, roster });
    // Four figures of one player and one of another: two players, of the three who played
    // (the bench player with no stint is not asked for).
    assert.equal(found.linked, 2);
    assert.equal(found.total, 3);
    assert.equal(found.source, 'lineup');
    assert.equal(found.ready, false);
    assert.deepEqual(found.players.map((p) => [p.id, p.figures]), [['p-rae', 4], ['p-amir', 1]]);
    const own = view.main.filter((r) => r.cluster.team === 'team_a');
    // The four figures overlap in time, so their minutes are what they cover together.
    const four = own.slice(0, 4);
    assert.equal(found.players[0].minutes, coveredMinutes(four.map((r) => ({
        minutes: r.minutes, startS: r.cluster.first_seen_s, endS: r.cluster.last_seen_s,
    }))));
    assert.ok(found.players[0].minutes < four.reduce((s, r) => s + r.minutes, 0));
    assert.ok(found.players[0].minutes >= found.players[1].minutes, 'longest first');

    // Everyone linked: ready. A linked player outside the lineup is extra, not a player short.
    const all = { ...mapping, [String(own[5].cluster.cluster_id)]: 'p-sam', [String(own[6].cluster.cluster_id)]: 'p-guest' };
    const full = playerCoverage({ view: ownFigures({ figures: clusters, tracks, mapping: all, ours: 'team_a' }), mapping: all, roster });
    assert.deepEqual([full.linked, full.total, full.extra, full.ready], [3, 3, 1, true]);
});

test('a player\u2019s minutes count a moment once, however many figures were on screen together', () => {
    const own = (id, first, last, minutes) => ({
        cluster: { cluster_id: id, team: 'team_a', first_seen_s: first, last_seen_s: last }, minutes,
    });
    const roster = [{ id: 'p-rae', stints: [{ inS: 0, outS: null }] }];
    const cover = (rows, limitS) => playerCoverage({
        view: { main: rows }, mapping: Object.fromEntries(rows.map((r) => [String(r.cluster.cluster_id), 'p-rae'])),
        roster, limitS,
    }).players[0].minutes;
    // Two figures on screen together for 20 of their 30 minutes each: 40 minutes, not 60.
    assert.equal(cover([own(1, 0, 1800, 30), own(2, 600, 2400, 30)]), 40);
    // Together the whole time: the time of one.
    assert.equal(cover([own(1, 0, 1800, 30), own(2, 0, 1800, 30)]), 30);
    // Apart, they add up.
    assert.equal(cover([own(1, 0, 600, 10), own(2, 1200, 1800, 10)]), 20);
    // An old report holds no spans: the sum, but never more than the half was long.
    const old = [own(1, undefined, undefined, 30), own(2, undefined, undefined, 30)];
    assert.equal(cover(old), 60);
    assert.equal(cover(old, 45 * 60), 45);
});

test('players linked: "not a player" and unlinked figures do not count, and no lineup assumes a side', () => {
    const { clusters, tracks } = figuresOf('joined');
    const mine = clusters.filter((c) => c.team === 'team_a');
    const mapping = { [String(mine[0].cluster_id)]: NOT_A_PLAYER, [String(mine[1].cluster_id)]: 'p-rae' };
    const view = ownFigures({ figures: clusters, tracks, mapping, ours: 'team_a' });
    for (const roster of [undefined, [], [{ id: 'p-rae', stints: [] }]]) {
        const found = playerCoverage({ view, mapping, roster });
        assert.deepEqual([found.linked, found.total, found.source, found.ready], [1, SIDE_SIZE, 'side', false]);
    }
    const none = playerCoverage({ view: ownFigures({ figures: clusters, tracks, mapping: {}, ours: 'team_a' }), mapping: {}, roster: [] });
    assert.deepEqual([none.linked, none.players.length], [0, 0]);
});
