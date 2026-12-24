// Which tracked figures are the coach's own team's, and how much of them is matched.
//
// The pure half: `shared/report-own-team.js` on figures built like the two kinds of video
// report. What the coach sees of it is in smoke.test.js.

import { test } from 'node:test';
import assert from 'node:assert/strict';

import {
    ownTeam, ownFor, ownFigures, figureShown, figureMinutes, hasBothTeams, teamFigure,
    NOT_A_PLAYER, playerCoverage, SIDE_SIZE, MIN_LINEUP, matchClockMap, reportHalves, pairOverlapS, overlapOf, OVERLAP_SENTENCE, OVERLAP_SENTENCE_OWN,
    cvStatsByPlayer, cvReportFields, figuresClashNote, coveredMinutes, halfIndexOf, halfWarning,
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

    // Matching the longest figure moves the share by that figure's part of the time.
    const mapping = { [String(view.main[0].cluster.cluster_id)]: 'p-rae' };
    const share = ownFigures({ figures: clusters, tracks, mapping, ours: 'team_a' }).share;
    assert.ok(Math.abs(share - view.main[0].minutes / total) < 1e-9);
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

/** A made-up squad: `n` players, the first `played` of them with a stint of the whole match. */
function squad(n, played = n) {
    return Array.from({ length: n }, (_, i) => ({
        id: `p${i}`, playerName: `Player ${i}`,
        stints: i < played ? [{ inS: 0, outS: null }] : [],
    }));
}

/** Own figures `0..n-1` of the joined report, one per player p0.. (or all to `player`). */
function linkOwn(n, { player = null, team = 'team_a', skip = 0 } = {}) {
    const { clusters, tracks } = figuresOf('joined');
    const own = clusters.filter((c) => c.team === team);
    const mapping = {};
    for (let i = 0; i < n; i += 1) mapping[String(own[skip + i].cluster_id)] = player ?? `p${i}`;
    return { clusters, tracks, mapping, own };
}

// A report of the first 45 minutes, with the second half's kick-off saved, so the lineup says who
// played it (without that nothing does: see "a half the clock cannot place" below).
const FIRST_HALF_CV = { window: { start_s: 0, end_s: 2700 }, durationS: 2700 };
const FIRST_HALF_CLOCK = matchClockMap({ videoOffsetS: 0, secondHalfVideoS: 3300, secondHalfClockS: 2700 });
const cover = ({ clusters, tracks, mapping }, roster, extra = {}) => playerCoverage({
    view: ownFigures({ figures: clusters, tracks, mapping, ours: 'team_a' }),
    mapping, roster, ours: 'team_a', cv: FIRST_HALF_CV, clock: FIRST_HALF_CLOCK, ...extra,
});

test('players linked: one per player however many figures, against the players who played', () => {
    // Four figures of one player and one of another: two players of the eleven who played.
    const { clusters, tracks, own } = linkOwn(0);
    const mapping = {
        ...Object.fromEntries(own.slice(0, 4).map((c) => [String(c.cluster_id), 'p0'])),
        [String(own[4].cluster_id)]: 'p1',
    };
    const roster = squad(14, 11); // fourteen on the roster, eleven took the field
    const found = cover({ clusters, tracks, mapping }, roster);
    assert.deepEqual([found.linked, found.total, found.source, found.ready], [2, 11, 'lineup', false]);
    assert.deepEqual(found.players.map((p) => [p.id, p.figures]), [['p0', 4], ['p1', 1]]);

    // Every player who played has a link: ready. A bench player's link is not needed.
    const all = linkOwn(11);
    assert.equal(cover(all, roster).ready, true);
    // Ten of the eleven is not "every player", even with a twelfth linked on the bench.
    const ten = linkOwn(10);
    ten.mapping[String(ten.own[10].cluster_id)] = 'p12';
    const almost = cover(ten, roster);
    assert.deepEqual([almost.linked, almost.total, almost.ready], [10, 11, false]);
});

test('players linked: a link to someone off the roster, or on the other team, counts for nothing', () => {
    const roster = squad(11);
    const base = linkOwn(9);
    const { clusters, own } = base;
    const theirs = clusters.filter((c) => c.team === 'team_b');
    const mapping = {
        ...base.mapping,
        // A player who was removed from the roster since, on two of our figures.
        [String(own[9].cluster_id)]: 'p-gone', [String(own[10].cluster_id)]: 'p-gone-too',
        // A rostered player linked on the other team's figure.
        [String(theirs[0].cluster_id)]: 'p9',
    };
    const found = cover({ ...base, mapping }, roster);
    assert.deepEqual([found.linked, found.total, found.ready], [9, 11, false]);
    assert.deepEqual(found.players.map((p) => p.id).sort(), base.own.slice(0, 9).map((_, i) => `p${i}`).sort());
    // The goal is a count of players, never past the players asked for.
    const full = linkOwn(11);
    for (const c of theirs.slice(0, 4)) full.mapping[String(c.cluster_id)] = 'p-gone';
    const done = cover(full, roster);
    assert.deepEqual([done.linked, done.total, done.ready], [11, 11, true]);
});

test('players linked: no lineup, or one too small to be a side, asks for the usual eleven and never says every player', () => {
    const six = squad(11, 6);
    const rosters = [undefined, [], squad(11, 0), squad(11, 1), six, [{ id: 'p0', stints: [{ inS: 0, outS: null }] }]];
    for (const roster of rosters) {
        const found = cover(linkOwn(11), roster || squad(11, 0).map((r) => ({ ...r, id: r.id })));
        assert.equal(found.source, 'side');
        assert.equal(found.total, SIDE_SIZE);
        assert.equal(found.ready, false, 'a side of eleven linked is still not "every player"');
    }
    // Seven who took the field is the smallest real lineup.
    assert.equal(MIN_LINEUP, 7);
    const seven = cover(linkOwn(3), squad(11, 7));
    assert.deepEqual([seven.source, seven.total, seven.lineupSize], ['lineup', 7, 7]);
    assert.equal(cover(linkOwn(3), squad(11, 6)).source, 'side');
    // A stint that never lasted does not make a player a starter.
    const blip = squad(11, 6).map((r, i) => (i === 6 ? { ...r, stints: [{ inS: 300, outS: 300 }] } : r));
    assert.equal(cover(linkOwn(3), blip).lineupSize, 6);
    // Nothing linked yet and nobody rostered: nothing counts.
    const none = cover({ ...linkOwn(0) }, []);
    assert.deepEqual([none.linked, none.players.length], [0, 0]);
});

test('players linked: "not a player" and unlinked figures do not count', () => {
    const base = linkOwn(2);
    const first = String(base.own[0].cluster_id);
    base.mapping[first] = NOT_A_PLAYER;
    const found = cover(base, squad(11));
    assert.deepEqual([found.linked, found.players.map((p) => p.id)], [1, ['p1']]);
});

test('a player\u2019s minutes count a moment once, however many figures were on screen together', () => {
    const own = (id, first, last, minutes) => ({
        cluster: { cluster_id: id, team: 'team_a', first_seen_s: first, last_seen_s: last }, minutes,
    });
    const roster = squad(8);
    const minutes = (rows, limitS) => playerCoverage({
        view: { main: rows }, roster, limitS, ours: 'team_a',
        mapping: Object.fromEntries(rows.map((r) => [String(r.cluster.cluster_id), 'p0'])),
    }).players[0].minutes;
    // Two figures on screen together for 20 of their 30 minutes each: 40 minutes, not 60.
    assert.equal(minutes([own(1, 0, 1800, 30), own(2, 600, 2400, 30)]), 40);
    // Together the whole time: the time of one.
    assert.equal(minutes([own(1, 0, 1800, 30), own(2, 0, 1800, 30)]), 30);
    // Apart, they add up.
    assert.equal(minutes([own(1, 0, 600, 10), own(2, 1200, 1800, 10)]), 20);
    // An old report holds no spans: the sum, but never more than the half was long.
    const old = [own(1, undefined, undefined, 30), own(2, undefined, undefined, 30)];
    assert.equal(minutes(old), 60);
    assert.equal(minutes(old, 45 * 60), 45);
});

// ------------------------------------------------------------ the two halves

/**
 * A made-up whole game: eleven of ours in each half (ids 100+ first half, 200+ second, as the
 * merge moves them), and as many of the other team. The first half runs 0-2400 s of video, the
 * second kicks off at 3000 s of video with the tablet clock at 2700 s (a 10 minute break
 * minus the 5 the first half was short), and the teams change ends: the second half's tracks
 * say they attack the other way.
 */
function wholeGame() {
    const clock = matchClockMap({ videoOffsetS: 0, secondHalfVideoS: 3000, secondHalfClockS: 2700 });
    const clusters = [];
    const tracks = [];
    for (const [base, from, to, end] of [[100, 0, 2400, 'right'], [200, 3000, 5400, 'left']]) {
        for (const team of ['team_a', 'team_b']) {
            for (let i = 0; i < 11; i += 1) {
                const id = base + (team === 'team_a' ? 0 : 50) + i;
                clusters.push({ cluster_id: id, team, first_seen_s: from + i * 30, last_seen_s: to - i * 30 });
                tracks.push({
                    cluster_id: id, team, minutes_tracked: (to - from - i * 60) / 60,
                    attacking_end: team === 'team_a' ? end : (end === 'left' ? 'right' : 'left'),
                });
            }
        }
    }
    // Thirteen players: ten start and play all of it, p10 goes off at 1800 (first half only),
    // p11 comes on at 2700 (second half only), p12 never plays.
    const roster = squad(13, 10);
    roster[10] = { id: 'p10', playerName: 'Player 10', stints: [{ inS: 0, outS: 1800 }] };
    roster[11] = { id: 'p11', playerName: 'Player 11', stints: [{ inS: 2700, outS: null }] };
    roster[12] = { id: 'p12', playerName: 'Player 12', stints: [] };
    return { clock, clusters, tracks, roster };
}

const coverHalves = ({ clock, clusters, tracks, roster }, mapping, cv = null) => playerCoverage({
    view: ownFigures({ figures: clusters, tracks, mapping, ours: 'team_a' }),
    mapping, roster, ours: 'team_a', clusters, clock, cv,
});

test('two halves: a figure sits in one half, so one link leaves the player unknown in the other', () => {
    const game = wholeGame();
    const { clock } = game;
    assert.equal(clock.periodAt(game.clusters[0].first_seen_s), 'first_half');
    assert.equal(clock.periodAt(game.clusters.find((c) => c.cluster_id === 200).first_seen_s), 'second_half');
    // Every figure lies inside one half: none spans the kick-off.
    for (const c of game.clusters) {
        assert.equal(clock.periodAt(c.first_seen_s), clock.periodAt(c.last_seen_s));
    }
    // p0..p9 linked in the first half only: they are not done.
    const first = Object.fromEntries(Array.from({ length: 10 }, (_, i) => [String(100 + i), `p${i}`]));
    const found = coverHalves(game, first);
    // First half: ten starters and p10 (11 played it), second half: ten starters and p11.
    assert.deepEqual(found.halves.map((h) => [h.label, h.linked, h.total, h.ready]),
        [['First half', 10, 11, false], ['Second half', 0, 11, false]]);
    assert.equal(found.ready, false);

    // The second half's figures for the same ten: first half done bar p10, second bar p11.
    const both = { ...first, ...Object.fromEntries(Array.from({ length: 10 }, (_, i) => [String(200 + i), `p${i}`])) };
    const more = coverHalves(game, both);
    assert.deepEqual(more.halves.map((h) => [h.linked, h.total]), [[10, 11], [10, 11]]);
    assert.equal(more.ready, false, 'p10 and p11 each have one half still to link');

    // p10 in the first half and p11 in the second: every player has a link in each half they played.
    const done = { ...both, '110': 'p10', '210': 'p11' };
    const full = coverHalves(game, done);
    assert.deepEqual(full.halves.map((h) => [h.linked, h.total, h.ready]), [[11, 11, true], [11, 11, true]]);
    assert.equal(full.ready, true);
    // Their minutes are over both halves, a moment once.
    assert.ok(full.players.find((p) => p.id === 'p0').minutes > 60);
});

test('two halves: teams changing ends, the other team, and a report of one half change nothing', () => {
    const game = wholeGame();
    const mapping = { '100': 'p0', '200': 'p0', '150': 'p1', '250': 'p2' }; // 150/250: the other team's
    const found = coverHalves(game, mapping);
    assert.deepEqual(found.halves.map((h) => h.linked), [1, 1], 'a link on the other team counted');
    // Only the second half's figures: one count, of the players who played that half.
    const second = {
        ...game, clusters: game.clusters.filter((c) => c.cluster_id >= 200),
        tracks: game.tracks.filter((c) => c.cluster_id >= 200),
    };
    const single = coverHalves(second, { '200': 'p0', '201': 'p11' }, { window: { start_s: 3000, end_s: 5400 }, durationS: 2400 });
    assert.equal(single.halves, null);
    assert.deepEqual([single.linked, single.total], [2, 11], 'p10 went off before this half');
    assert.equal(single.ready, false);
    // No kick-off saved and no halves in the report: a gap that cannot be placed.
    const blind = playerCoverage({
        view: ownFigures({ figures: game.clusters, tracks: game.tracks, mapping, ours: 'team_a' }),
        mapping, roster: game.roster, ours: 'team_a', clusters: game.clusters,
        clock: matchClockMap({ videoOffsetS: 0 }),
    });
    // The figures show a ten minute gap, and nothing places it: unsure, never ready.
    assert.deepEqual([blind.halves, blind.unsure, blind.ready, blind.total], [null, true, false, null]);
});

// ------------------------------------------- finding the halves from the report itself

/** Figures spanning `[from, to]` of video, one per second-stretch, for the coach's team. */
const figs = (ranges) => ranges.flatMap(([from, to], r) => Array.from({ length: 11 }, (_, i) => ({
    cluster_id: r * 100 + i, team: 'team_a', first_seen_s: from + i * 20, last_seen_s: to - i * 20,
})));
const pieces = (clusters) => clusters.map((c) => ({
    cluster_id: c.cluster_id, team: c.team, minutes_tracked: (c.last_seen_s - c.first_seen_s) / 60,
}));
// A full lineup of eleven, all on the whole match.
const lineup = () => squad(11);
const noClock = matchClockMap({ videoOffsetS: 0 });
const coverOf = (clusters, mapping, cv, clock = noClock, roster = lineup()) => playerCoverage({
    view: ownFigures({ figures: clusters, tracks: pieces(clusters), mapping, ours: 'team_a' }),
    mapping, roster, ours: 'team_a', clusters, clock, cv,
});
const firstOnly = (clusters) => Object.fromEntries(
    clusters.filter((c) => c.cluster_id < 100).map((c, i) => [String(c.cluster_id), `p${i}`]));

test('halves: a new report says where they are, and no saved kick-off is needed', () => {
    const clusters = figs([[630, 3330], [4230, 6985]]);
    const cv = { halves: [{ start_s: 630, end_s: 3330 }, { start_s: 4230, end_s: 6985 }], window: { start_s: 630, end_s: 6985 } };
    assert.deepEqual(reportHalves({ cv, clusters, clock: noClock }), {
        kind: 'periods', ranges: [[630, 3330], [4230, 6985]], source: 'report',
    });
    // Eleven linked in the first half only: no kick-off saved, and the page does not say every player.
    const found = coverOf(clusters, firstOnly(clusters), cv);
    assert.equal(found.ready, false);
    assert.deepEqual(found.halves.map((h) => [h.label, h.linked]), [['First half', 11], ['Second half', 0]]);
    assert.equal(found.unsure, true, 'with no match clock the per-half totals are unknown');
});

test('halves: an old report is read from the window, the durationS and the gap between figures', () => {
    const clusters = figs([[630, 3330], [4230, 6985]]);
    // Window 630..6985 = 6355 s over 5455 s of footage: a 900 s break, and the figures show it.
    const cv = { window: { start_s: 630, end_s: 6985 }, durationS: 5455 };
    const found = reportHalves({ cv, clusters, clock: noClock });
    assert.equal(found.kind, 'periods');
    assert.equal(found.source, 'window');
    assert.ok(found.ranges[0][1] < 3400 && found.ranges[1][0] > 4100);
    assert.equal(coverOf(clusters, firstOnly(clusters), cv).ready, false);
    // A short (five minute) break is found too.
    const short = figs([[0, 2400], [2700, 5100]]);
    const brief = reportHalves({ cv: { window: { start_s: 0, end_s: 5100 }, durationS: 4800 }, clusters: short, clock: noClock });
    assert.equal(brief.kind, 'periods');
});

test('halves: one half, and a long stoppage inside a half, are not half-time', () => {
    const one = figs([[0, 2700]]);
    assert.equal(reportHalves({ cv: { window: { start_s: 0, end_s: 2700 }, durationS: 2700 }, clusters: one, clock: noClock }).kind, 'one');
    // Seven minutes with no figures at all inside one half: the window is as long as the footage.
    const stoppage = figs([[0, 1200], [1620, 2700]]);
    const cv = { window: { start_s: 0, end_s: 2700 }, durationS: 2700 };
    assert.equal(reportHalves({ cv, clusters: stoppage, clock: noClock }).kind, 'one');
    const found = coverOf(stoppage, firstOnly(stoppage), cv);
    assert.equal(found.halves, null);
});

test('halves: when a break is likely but cannot be placed the page is unsure, and never ready', () => {
    // A gap of ten minutes and nothing to weigh it against: no window length, no saved kick-off.
    const clusters = figs([[0, 1200], [1800, 3000]]);
    const found = reportHalves({ cv: {}, clusters, clock: noClock });
    assert.equal(found.kind, 'unsure');
    const all = Object.fromEntries(clusters.filter((c) => c.cluster_id < 100).map((c, i) => [String(c.cluster_id), `p${i}`]));
    const cover = coverOf(clusters, all, {});
    assert.deepEqual([cover.unsure, cover.ready, cover.linked, cover.total], [true, false, 11, null]);
    // The saved kick-off is the last resort, and then it decides.
    const clock = matchClockMap({ videoOffsetS: 0, secondHalfVideoS: 1500, secondHalfClockS: 1200 });
    assert.equal(reportHalves({ cv: {}, clusters, clock }).source, 'saved');
});

test('halves: extra time is a period of its own, and a player who is only on after the footage is not asked for', () => {
    const clusters = figs([[0, 2400], [3000, 5400]]);
    const cv = {
        halves: [{ start_s: 0, end_s: 2400 }, { start_s: 3000, end_s: 5400 }],
        window: { start_s: 0, end_s: 5400 }, durationS: 4800,
    };
    const clock = matchClockMap({ videoOffsetS: 0, secondHalfVideoS: 3000, secondHalfClockS: 2400 });
    // Twelve on the roster: eleven play the match, the twelfth is on only from 4900 s of clock.
    const roster = [...squad(11), { id: 'p11', playerName: 'Player 11', stints: [{ inS: 4900, outS: 5200 }] }];
    const mapping = Object.fromEntries(clusters.map((c, i) => [String(c.cluster_id), `p${i % 11}`]));
    const found = coverOf(clusters, mapping, cv, clock, roster);
    assert.deepEqual(found.halves.map((h) => h.total), [11, 11], 'asked for a player the footage never shows');
    assert.equal(found.ready, true);
    // Three periods (extra time stamped in the report) get three rows.
    const more = { ...cv, halves: [...cv.halves, { start_s: 5400, end_s: 6000 }] };
    assert.deepEqual(reportHalves({ cv: more, clusters, clock }).ranges.length, 3);
});

// ------------------------------------------- figures that were on screen together

// The joiner report's figures 3 and 6 (cluster ids 2 and 5): seen for 16.74 and 16.27 minutes
// inside spans of 34.6 and 41.1 minutes that overlap for 32m30s. Summing the tracked minutes
// gave 33; the people they cover are one at most 17 minutes of footage.
const SAM_3 = { cluster_id: 2, team: 'team_a', first_seen_s: 668.03, last_seen_s: 2742.87 };
const SAM_6 = { cluster_id: 5, team: 'team_a', first_seen_s: 792.63, last_seen_s: 3258.3 };

test('overlap: the chip takes off the overlap the row warning works out, never below the longest figure', () => {
    assert.ok(Math.abs(pairOverlapS(SAM_3, SAM_6) - 1950.24) < 0.01);
    const sam = overlapOf([SAM_3, SAM_6]);
    assert.deepEqual([sam.clash, Math.round(sam.overlapS)], [true, 1950]);
    const rows = [{ cluster: SAM_3, minutes: 1004.23 / 60 }, { cluster: SAM_6, minutes: 976.07 / 60 }];
    const found = playerCoverage({
        view: { main: rows }, roster: squad(8), ours: 'team_a',
        mapping: { 2: 'p0', 5: 'p0' },
    });
    // Spans of 34.6 and 41.1 minutes, tracked 16.7 and 16.3: the overlap of the spans (32.5 min)
    // is scaled by the share of the spans that was tracked (33 of 75.7 minutes), so 33 - 14.2 = 19.
    assert.equal(Math.round(found.players[0].minutes), 19, 'two figures on screen together read as about one');
    assert.ok(found.players[0].minutes >= 1004.23 / 60 && found.players[0].minutes <= (1004.23 + 976.07) / 60);
    assert.equal(found.players[0].clash, true);
    // Figures apart in time still add up, and no clash is said.
    const apart = [{ cluster: { ...SAM_3, last_seen_s: 1000 }, minutes: 5 }, { cluster: { ...SAM_6, first_seen_s: 2000 }, minutes: 7 }];
    const sum = playerCoverage({ view: { main: apart }, roster: squad(8), ours: 'team_a', mapping: { 2: 'p0', 5: 'p0' } });
    assert.deepEqual([sum.players[0].minutes, sum.players[0].clash], [12, false]);
    // One half apart, the second half's figure keeps its own minutes whatever the first half holds.
    const SECOND = { cluster_id: 1003, team: 'team_a', first_seen_s: 4230, last_seen_s: 5300 };
    const both = playerCoverage({
        view: { main: [...rows, { cluster: SECOND, minutes: 16.3 }] }, roster: squad(8), ours: 'team_a',
        mapping: { 2: 'p0', 5: 'p0', 1003: 'p0' },
    });
    const firstHalfOnly = found.players[0].minutes;
    assert.ok(Math.abs(both.players[0].minutes - (firstHalfOnly + 16.3)) < 1e-9, 'the overlap in one half takes nothing off the other');
    assert.ok(both.players[0].minutes > 33, 'was 17 when the floor and the overlap were taken over both halves together');
    // Dense figures (minutes equal their spans, an old report) subtract the whole overlap.
    const dense = [{ cluster: { cluster_id: 1, team: 'team_a', first_seen_s: 0, last_seen_s: 600 }, minutes: 10 },
        { cluster: { cluster_id: 2, team: 'team_a', first_seen_s: 300, last_seen_s: 900 }, minutes: 10 },
        { cluster: { cluster_id: 3, team: 'team_a', first_seen_s: 4000, last_seen_s: 4600 }, minutes: 10 }];
    const old = playerCoverage({ view: { main: dense }, roster: squad(8), ours: 'team_a', mapping: { 1: 'p0', 2: 'p0', 3: 'p0' } });
    assert.equal(old.players[0].minutes, 15 + 10);
    // Three dense figures stacked on one stretch are the time of one, not of two.
    const stacked = [0, 1, 2].map((i) => ({ cluster: { cluster_id: i, team: 'team_a', first_seen_s: 0, last_seen_s: 1800 }, minutes: 30 }));
    const three = playerCoverage({ view: { main: stacked }, roster: squad(8), ours: 'team_a', mapping: { 0: 'p0', 1: 'p0', 2: 'p0' } });
    assert.equal(three.players[0].minutes, 30);
    // A seam of two seconds or less is not a clash (the row warning's threshold).
    assert.equal(overlapOf([{ first_seen_s: 0, last_seen_s: 100 }, { first_seen_s: 98.5, last_seen_s: 200 }]).clash, false);
});

test('overlap: the same rule reaches the player table and the player\u2019s own page', () => {
    const tracks = [{ cluster_id: 2, minutes_tracked: 16.74 }, { cluster_id: 5, minutes_tracked: 16.27 }, { cluster_id: 9, minutes_tracked: 5 }];
    const clusters = [SAM_3, SAM_6, { cluster_id: 9, first_seen_s: 10, last_seen_s: 20 }];
    const out = cvStatsByPlayer(tracks, { 2: 'a', 5: 'a', 9: 'b' }, { clusters });
    assert.deepEqual([out.a.figuresClash, out.b.figuresClash], [true, false]);
    assert.equal(out.a.minutes_tracked, 33.01, 'the published minutes are left as they are');
    // The player's own page shows the minutes with the clash counted once, from the same function.
    assert.ok(Math.abs(out.a.minutesCovered - 19) < 0.5 && out.b.minutesCovered === undefined);
    assert.equal(cvReportFields(out.a, null).cvMinutesCovered, out.a.minutesCovered);
    assert.equal(cvReportFields(out.b, null).cvMinutesCovered, null);
    assert.ok(Object.keys(cvReportFields(null)).includes('cvMinutesCovered'), 'unnaming must clear it');
    assert.equal(figuresClashNote({ cvFiguresClash: true }, { own: true }), OVERLAP_SENTENCE_OWN);
    assert.ok(!/this player/.test(OVERLAP_SENTENCE_OWN), 'said to the player, not about them');
    assert.equal(cvReportFields(out.a, null).cvFiguresClash, true);
    assert.equal(cvReportFields(out.b, null).cvFiguresClash, null);
    assert.ok(Object.keys(cvReportFields(null)).includes('cvFiguresClash'), 'unnaming must clear it');
    assert.equal(figuresClashNote({ cvFiguresClash: true }), OVERLAP_SENTENCE, 'the table row and the player page say it');
    assert.equal(figuresClashNote({ cvFiguresClash: null }), '');
    assert.match(OVERLAP_SENTENCE, /^Two of this player.s figures were on screen at the same time, so one of them may be someone else\.$/);
});

// ----------------------------------------------- a half the clock cannot place

test('a half the clock cannot place: how many are linked, with no target', () => {
    // A report of one half and no saved second-half kick-off: nothing says who played it, so the
    // whole lineup (players who came on later included) is not the target.
    const roster = [...squad(11), { id: 'p11', playerName: 'Player 11', stints: [{ inS: 3000, outS: null }] }];
    const link = linkOwn(5);
    const none = cover(link, roster, { clock: matchClockMap({ videoOffsetS: 0 }) });
    assert.deepEqual([none.linked, none.total, none.ready, none.needsClock, none.source], [5, null, false, true, 'lineup']);
    // Even with everyone linked: never "ready", and no target to reach with a wrong link.
    const all = cover(linkOwn(11), roster, { clock: matchClockMap({ videoOffsetS: 0 }) });
    assert.deepEqual([all.linked, all.total, all.ready], [11, null, false]);
    // With the kick-off saved the half's own players are asked for (p11 comes on after it).
    const clocked = cover(link, roster);
    assert.deepEqual([clocked.total, clocked.needsClock], [11, false]);
    // No window at all is the same: no way to say who was on.
    assert.equal(cover(link, roster, { cv: null }).total, null);
    // A whole game whose halves are known but whose clock is not says what it needs.
    const clusters = figs([[630, 3330], [4230, 6985]]);
    const cv = { halves: [{ start_s: 630, end_s: 3330 }, { start_s: 4230, end_s: 6985 }], window: { start_s: 630, end_s: 6985 } };
    const found = coverOf(clusters, firstOnly(clusters), cv);
    assert.deepEqual([found.needsClock, found.ready, found.total], [true, false, null]);
    const known = coverOf(clusters, firstOnly(clusters), cv, matchClockMap({ videoOffsetS: 630, secondHalfVideoS: 4230, secondHalfClockS: 2700 }));
    assert.equal(known.needsClock, false);
    // Lineup too small to be a side: its own message, no kick-off line.
    assert.equal(cover(link, squad(11, 3)).needsClock, false);
});

test('overlap: adding a figure never lowers the minutes, and they stay between the longest figure and the sum', () => {
    // A wide, sparse figure chaining two stretches together used to pull both floors down to one.
    let seed = 7;
    const rand = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
    for (let trial = 0; trial < 300; trial += 1) {
        const parts = [];
        let last = 0;
        for (let i = 0; i < 7; i += 1) {
            const start = rand() * 2400;
            const span = 60 + rand() * 2200;
            const part = { startS: start, endS: start + span, minutes: (span / 60) * (0.05 + rand() * 0.95) };
            parts.push(part);
            const now = coveredMinutes(parts);
            assert.ok(now >= last - 1e-9, `trial ${trial}: ${last} fell to ${now} adding figure ${i + 1}`);
            assert.ok(now >= Math.max(...parts.map((p) => p.minutes)) - 1e-9);
            assert.ok(now <= parts.reduce((s, p) => s + p.minutes, 0) + 1e-9);
            last = now;
        }
    }
    // More figures than the group search tries every group of: still within the bounds.
    const many = Array.from({ length: 15 }, (_, i) => ({ startS: i * 100, endS: i * 100 + 900, minutes: 4 }));
    const all = coveredMinutes(many);
    assert.ok(all >= 4 && all <= 60);
});

// ------------------------------------------------- listing figures under their half

test('a figure is listed under the half it starts in, and one in the break goes with the half before', () => {
    const ranges = [[0, 2580], [4020, 7005]];
    const at = (first) => halfIndexOf(ranges, { first_seen_s: first });
    assert.deepEqual([0, 100, 2579, 4020, 6000].map(at), [0, 0, 0, 1, 1]);
    // Started in the break, or before the first half, or after the last: always an answer.
    assert.deepEqual([3000, 3999, -50, 9000].map(at), [0, 0, 0, 1]);
    assert.equal(halfIndexOf(ranges, {}), 0);
});

test('a whole game\'s warning names its half, and only a tag at the start of the sentence', () => {
    const w = (text, source = 'ww1+ww2') => halfWarning(text, source);
    assert.equal(w('ww1: a ball holder was identifiable in only 13% of frames'), 'First half: a ball holder was identifiable in only 13% of frames');
    assert.equal(w('ww2: the ball was lost'), 'Second half: the ball was lost');
    assert.equal(w('ww1+ww2 sentences look like ww1 here'), 'ww1+ww2 sentences look like ww1 here');
    assert.equal(w('ww10: not a half tag'), 'ww10: not a half tag');
    assert.equal(w('self-check (air): ball in the air ww1 13.3%, ww2 13.3%'), 'self-check (air): ball in the air ww1 13.3%, ww2 13.3%');
    assert.equal(w('ww3: no such half'), 'ww3: no such half');
    // One source: its own tag is left out and the sentence starts with a capital letter.
    assert.equal(w('ww1: a sentence', 'ww1'), 'A sentence');
    assert.equal(w('wbt1: the ball was lost', 'wbt1'), 'The ball was lost');
    // Only the exact tag of the report's own source, followed by a colon and a space.
    assert.equal(w('ww2: a sentence', 'ww1'), 'ww2: a sentence');
    assert.equal(w('ww10: a sentence', 'ww1'), 'ww10: a sentence');
    assert.equal(w('ww1 a sentence', 'ww1'), 'ww1 a sentence');
    assert.equal(w('a sentence about ww1: here', 'ww1'), 'a sentence about ww1: here');
    assert.equal(w('self-check (air): ball in the air', 'ww1'), 'self-check (air): ball in the air');
    assert.equal(w('ww1: ', 'ww1'), 'ww1: ');
    assert.equal(w('ww1: a sentence', null), 'ww1: a sentence');
    assert.equal(w('ww1: a sentence', ''), 'ww1: a sentence');
    assert.equal(halfWarning(undefined, 'ww1+ww2'), undefined);
});
