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
    'self-check (possession): 531 spells, 4.1 s each on average: under 5 s, the ball is lost too often to follow a possession',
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
            'The video lost sight of the ball too often: possession came out as 531 separate pieces.',
            'Nobody tagged this match, so pauses in play count as possession: a throw-in reads as the taker holding the ball.',
            'The video lost the ball for long stretches: 9 in the first half (the longest 1 min 7 s, starting at 70:59) and 12 in the second half (the longest 2 min 2 s, starting at 93:45). With nothing tagged, nothing explains them. Nothing in those stretches reached the possession or territory figures or the event list.',
            'The video could tell which team had the ball in only 10% of the first half and 11% of the second half, so the possession split rests on little play.',
            'Players show up as several figures, each only a piece of a player: link every figure that is the same player, or their minutes and distance come out too low.',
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
            assert.doesNotMatch(line, /\d+s from|eb[12]:|tracks for a match|spells|fragments/);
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
        assert.equal(line, 'The video could tell which team had the ball in only 12% of frames, so the possession split rests on little play.');
    });

    test('a stretch with a log that explained nothing is said as that, not as no log', () => {
        const [line] = plain(['x1: the ball was not located for 40s from 600s, with nothing tagged to explain it. Nothing in that stretch reached possession, territory or the event list'], 'x1');
        assert.match(line, /^The video lost the ball for long stretches: 1 in all \(the longest 40 s, starting at 10:00\)\. Nothing that was tagged explains them\./);
    });

    test('the piece count is said alone only when the advice is missing', () => {
        const only = plain([`x1: 3845 tracks for a match with ~22 players ${DASH} per-player figures are fragments, not totals`], 'x1');
        assert.deepEqual(only, ['The video followed 3845 separate pieces for about 22 players, so a per-player figure is a piece of a player, not a total.']);
    });

    test('a one-half report loses its tag and keeps the sentence', () => {
        const { shown } = report.plainWarnings(['wbt1: a ball holder was identifiable in only 9% of frames'], 'wbt1');
        assert.deepEqual(shown, ['The video could tell which team had the ball in only 9% of frames, so the possession split rests on little play.']);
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
            'The video could tell which team had the ball in only 20% of frames, so the possession split rests on little play.',
            'the tagged log has a goal at 24:10 that the pipeline did not find',
        ]);
        assert.deepEqual(report.plainWarnings(undefined, 'a+b').shown, []);
    });

    test('an old possession line is said as the newer one is', () => {
        assert.deepEqual(plain(['self-check (possession): 1 spells, 90.0 s each on average: over 60 s, the ball is held through stoppages']),
            ['The video kept a player on the ball through stoppages: possession came out as only 1 separate piece for the time the ball was seen.']);
    });
});
