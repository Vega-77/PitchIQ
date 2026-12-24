/**
 * The run's warnings in plain words: the known ones said once for both halves, the rest exactly
 * as the run wrote them, and every original line still reachable.
 *
 * Run:  node --test tests/report-warnings.test.js
 */

import { test, describe } from 'node:test';
import assert from 'node:assert/strict';

import * as report from '../shared/report.js';

const DASH = '\u2014';
const EB = [
    'The video lost sight of the ball too often: possession came out as 531 separate pieces, too many to be real.',
    `eb1: no tagged log supplied, so stoppages count as possession ${DASH} a throw-in reads as the taker holding the ball`,
    'eb1: the ball was not located for 67s from 4259s, and 8 more like it, and with no tagged log there is nothing that could explain it. Nothing in that stretch reached possession, territory or the event list',
    'eb1: a ball holder was identifiable in only 10% of frames',
    `eb1: 3845 tracks for a match with ~22 players ${DASH} per-player figures are fragments, not totals`,
    'eb1: Some players show up as several figures in the list, so link every figure that is the same player, or their minutes and distance will come out too low',
    `eb2: no tagged log supplied, so stoppages count as possession ${DASH} a throw-in reads as the taker holding the ball`,
    'eb2: the ball was not located for 122s from 5625s, and 11 more like it, and with no tagged log there is nothing that could explain it. Nothing in that stretch reached possession, territory or the event list',
    'eb2: a ball holder was identifiable in only 11% of frames',
    `eb2: 3885 tracks for a match with ~22 players ${DASH} per-player figures are fragments, not totals`,
    'eb2: Some players show up as several figures in the list, so link every figure that is the same player, or their minutes and distance will come out too low',
    'per-player rows: 200 of 663 track clusters kept, the ones tracked for 1 min or more; team figures count every one',
];

describe('a whole game: both halves said once', () => {
    const { shown, folded } = report.plainWarnings(EB, 'eb1+eb2', {
        when: (s) => `${Math.floor(s / 60)}:${String(Math.round(s % 60)).padStart(2, '0')}`,
    });

    test('twelve lines become six sentences, in the order they first came', () => {
        assert.deepEqual(shown, [
            'The video lost sight of the ball too often: possession came out as 531 separate pieces, too many to be real.',
            'Nobody tagged this match, so pauses in play count as possession: a throw-in reads as the taker holding the ball.',
            'The video lost the ball for long stretches: 9 in the first half (the longest 1 min 7 s, from 70:59) and 12 in the second half (the longest 2 min 2 s, from 93:45). The possession and territory figures and the event list leave those stretches out.',
            'The video could tell which team had the ball in only 10% of the first half and 11% of the second half, so the possession split rests on little play.',
            'Players show up as several figures, so one figure is often only a piece of a player. One link per player in each half they played says who is who; their minutes and distance then count only the time that figure was followed.',
            'The player list shows the 200 figures followed for 1 min or more, of 663; the team figures count all 663.',
        ]);
    });

    test('every original line stays behind the fold, the half tag turned into the half', () => {
        assert.equal(folded.length, EB.length);
        assert.match(folded[1], /^First half: no tagged log supplied/);
        assert.match(folded[4], /^First half: 3845 tracks for a match with ~22 players/);
        assert.match(folded[9], /^Second half: 3885 tracks/);
    });

    test('no raw seconds, tags or jargon in what is shown', () => {
        for (const line of shown) {
            assert.doesNotMatch(line, /\d+s from|eb[12]:|tracks for a match|spells|fragments|frames|clusters/);
        }
    });
});

describe('what each sentence rests on', () => {
    const plain = (lines, source = 'x1+x2') => report.plainWarnings(lines, source).shown;

    test('a warning in one half only says which half', () => {
        const [line] = plain([
            `x2: no tagged log supplied, so stoppages count as possession ${DASH} a throw-in reads as the taker holding the ball`,
        ]);
        assert.equal(line, 'Nobody tagged the second half, so pauses in play count as possession there: a throw-in reads as the taker holding the ball.');
    });

    test('the same figure in both halves is said once', () => {
        const [line] = plain(['x1: a ball holder was identifiable in only 12% of frames', 'x2: a ball holder was identifiable in only 12% of frames']);
        assert.equal(line, 'The video could tell which team had the ball in only 12% of each half, so the possession split rests on little play.');
    });

    test('possession says only what was measured: the pieces, never a length, however it was stored', () => {
        const under = 'The video lost sight of the ball too often: possession came out as 594 separate pieces, too many to be real.';
        const stored = [
            'self-check (possession): 594 spells, 4.5 s each on average: under 5 s, the ball is lost too often to follow a possession',
            'The video lost sight of the ball too often: possession came out as 594 separate pieces.',
            under,
        ];
        for (const text of stored) assert.deepEqual(report.plainWarnings([text], null).shown, [under], text);
        assert.deepEqual(report.plainWarnings(['x1: ' + stored[1]], 'x1').shown, [under]);
        const over = 'The video kept a player on the ball through stoppages: possession came out as only 12 separate pieces for the time the ball was seen, too few to be real.';
        for (const text of [
            'self-check (possession): 12 spells, 61.0 s each on average: over 40 s, a holder was kept through stoppages',
            'The video kept a player on the ball through stoppages: possession came out as only 12 separate pieces for the time the ball was seen.',
            over,
        ]) assert.deepEqual(report.plainWarnings([text], null).shown, [over], text);
        const all = JSON.stringify(report.plainWarnings([stored[0]], null).shown);
        assert.ok(!/averag|\d s |short/.test(all), all);
    });

    test('the demand to link every figure is the one-link-per-player advice, old and new report alike', () => {
        const old = 'Some players show up as several figures in the list, so link every figure that is the same player, or their minutes and distance will come out too low';
        const now = 'Some players show up as several figures in the list, so one link per player in each half they played says who is who; their minutes and distance then count only the time that figure was followed';
        const a = report.plainWarnings([old], null).shown;
        assert.deepEqual(a, report.plainWarnings([now], null).shown);
        assert.match(a[0], /One link per player in each half they played/);
        assert.doesNotMatch(a[0], /every figure/);
    });

    test('a stretch with a log that explained nothing is said as that, not as no log', () => {
        const [line] = plain(['x1: the ball was not located for 40s from 600s, with nothing tagged to explain it. Nothing in that stretch reached possession, territory or the event list'], 'x1');
        assert.match(line, /^The video lost the ball for long stretches: 1 in all \(the longest 40 s, from 10:00\)\. The possession and territory figures and the event list leave those stretches out\.$/);
    });

    test('the piece count is said alone only when the advice is missing', () => {
        const only = plain([`x1: 3845 tracks for a match with ~22 players ${DASH} per-player figures are fragments, not totals`], 'x1');
        assert.deepEqual(only, ['The video followed 3845 separate pieces for about 22 players, so a per-player figure is a piece of a player, not a total.']);
    });

    test('a one-half report loses its tag and keeps the sentence', () => {
        const { shown } = report.plainWarnings(['wbt1: a ball holder was identifiable in only 9% of frames'], 'wbt1');
        assert.deepEqual(shown, ['The video could tell which team had the ball in only 9% of the time, so the possession split rests on little play.']);
    });

    test('a line nothing here knows stays as the run wrote it, and is never folded away', () => {
        const odd = 'x1: two kits are only 4 apart in colour, too close to separate reliably';
        const { shown, folded } = report.plainWarnings([odd], 'x1+x2');
        assert.deepEqual(shown, ['First half: two kits are only 4 apart in colour, too close to separate reliably']);
        assert.deepEqual(folded, [], 'a fold with nothing reworded in it');
        const mixed = report.plainWarnings([odd, 'x1: a ball holder was identifiable in only 9% of frames'], 'x1+x2');
        assert.equal(mixed.shown.length, 2);
        assert.equal(mixed.folded.length, 2);
    });

    test('an old report with no source tag and untagged lines still reads', () => {
        const { shown } = report.plainWarnings([
            'a ball holder was identifiable in only 20% of frames',
            'the tagged log has a goal at 24:10 that the pipeline did not find',
        ], undefined);
        assert.deepEqual(shown, [
            'The video could tell which team had the ball in only 20% of the time, so the possession split rests on little play.',
            'the tagged log has a goal at 24:10 that the pipeline did not find',
        ]);
        assert.deepEqual(report.plainWarnings(undefined, 'a+b').shown, []);
    });

    test('an old possession line is said as the newer one is', () => {
        assert.deepEqual(plain(['self-check (possession): 1 spells, 90.0 s each on average: over 60 s, the ball is held through stoppages']),
            ['The video kept a player on the ball through stoppages: possession came out as only 1 separate piece for the time the ball was seen, too few to be real.']);
    });
});

describe('what the warnings say to a coach', () => {
    const ww = (extra = {}) => report.plainWarnings([
        'ww1: the ball was not located for 34s from 3320s, and 2 more like it, and with no tagged log there is nothing that could explain it. Nothing in that stretch reached possession, territory or the event list',
        'ww2: the ball was not located for 63s from 6606s, and 7 more like it, and with no tagged log there is nothing that could explain it. Nothing in that stretch reached possession, territory or the event list',
    ], 'ww1+ww2', { when: (s) => `at ${s}`, ...extra }).shown[0];

    test('the ball not seen says how much of the match, from the run\'s own seconds', () => {
        // ww: 2872 s with no ball of 5565 s.
        assert.match(ww({ ball: { noBallS: 2872.3, totalS: 5565 } }),
            /^The video did not see the ball for about half of the match, including long stretches: 3 in the first half/);
        // eb: 3144 s of 5330 s.
        assert.match(ww({ ball: { noBallS: 3144.3, totalS: 5330 } }), /for about 60% of the match, including/);
        assert.match(ww({ ball: { noBallS: 1400, totalS: 5400 } }), /for about a quarter of the match,/);
        // Without the figures, or with a small share, the older words stand.
        assert.match(ww(), /^The video lost the ball for long stretches: 3 in the first half/);
        assert.match(ww({ ball: { noBallS: 100, totalS: 5400 } }), /^The video lost the ball for long stretches/);
        assert.equal(report.shareWords({ noBallS: 5400, totalS: 5400 }), 'nearly all of the match');
        // wbt1: one half's report, 1759.5 s of 2755 s.
        const half = report.plainWarnings(['wbt1: the ball was not located for 80s from 2493s, and 8 more like it, and with no tagged log there is nothing that could explain it. Nothing in that stretch reached possession, territory or the event list'], 'wbt1', { ball: { noBallS: 1759.5, totalS: 2755 } }).shown[0];
        assert.match(half, /^The video did not see the ball for about two thirds of the footage, including long stretches: 9 in all \(the longest 1 min 20 s/);
    });

    test('a stretch is said "from" a time, whatever words the page gives the time', () => {
        assert.match(ww({ when: () => '42:20 into the first half' }), /\(the longest 34 s, from 42:20 into the first half\)/);
        assert.match(ww({ when: () => '55:20 into the video' }), /from 55:20 into the video\)/);
    });

    test('the piece count is a sentence, for one half, two halves, or one half of two', () => {
        const line = (lines, source) => report.plainWarnings(lines, source).shown[0];
        const one = `wbt1: 3656 tracks for a match with ~22 players ${DASH} per-player figures are fragments, not totals`;
        assert.equal(line([one], 'wbt1'), 'The video followed 3656 separate pieces for about 22 players, so a per-player figure is a piece of a player, not a total.');
        const two = [one.replace('wbt1', 'x1'), one.replace('wbt1', 'x2').replace('3656', '3969')];
        assert.equal(line(two, 'x1+x2'), 'The video followed 3656 separate pieces in the first half and 3969 in the second half for about 22 players, so a per-player figure is a piece of a player, not a total.');
        assert.equal(line([two[1]], 'x1+x2'), 'The video followed 3969 separate pieces in the second half for about 22 players, so a per-player figure is a piece of a player, not a total.');
    });

    test('the old one-half line about merged tracks has plain words', () => {
        const old = `wbt1: 4918 tracks merged into 501 clusters (4.8 tracks each) ${DASH} per-player figures are fragments until a human confirms the mapping`;
        const { shown, folded } = report.plainWarnings([old], 'wbt1');
        assert.deepEqual(shown, ['The video followed 4918 separate pieces and grouped them into 501 figures, so a figure is only a piece of a player, not a total. One link per player in each half they played says who is who; their minutes and distance then count only the time that figure was followed.']);
        assert.equal(folded.length, 1);
        assert.match(folded[0], /tracks merged into 501 clusters/);
        // Beside the piece count, only the merged line is said.
        const both = report.plainWarnings([`wbt1: 4918 tracks for a match with ~22 players ${DASH} per-player figures are fragments, not totals`, old], 'wbt1').shown;
        assert.equal(both.length, 1);
    });

    test('a share said for one half only names that half; no sentence says frames', () => {
        const one = report.plainWarnings(['x2: a ball holder was identifiable in only 12% of frames'], 'x1+x2').shown[0];
        assert.equal(one, 'The video could tell which team had the ball in only 12% of the second half, so the possession split rests on little play.');
        for (const text of [one, ww({ ball: { noBallS: 2872.3, totalS: 5565 } })]) assert.doesNotMatch(text, /frames|tracks|clusters|fragments/);
    });
});
