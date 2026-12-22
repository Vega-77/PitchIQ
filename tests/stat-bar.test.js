/**
 * The bar for showing a stat (session step 4.6, docs/stat-bar.md): how the pages
 * read the run's `statBar`, and the per-player rules of the owner's B6.
 *
 * Run:  node --test tests/stat-bar.test.js
 */

import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

import * as report from '../shared/report.js';
import * as sample from '../shared/sample-report.js';

const bar = (stats, label = null) => ({ version: 1, stats, label });
const hide = (text) => ({ state: 'hidden', text });
const floor = (text) => ({ state: 'floor', text });

describe('a report published before the bar', () => {
    test('shows every stat, as it always did', () => {
        assert.equal(report.isHidden(null, 'shots'), false);
        assert.deepEqual(report.statState(undefined, 'xg'), { state: 'shown', text: '' });
        const rows = report.teamStatRows(sample.sampleCvSummary());
        assert.deepEqual(report.barRows(rows, null), rows);
        const fields = { cvTouches: 9 };
        assert.equal(report.barPlayerFields(fields, null), fields);
    });

    test('so does a stat the bar does not name', () => {
        assert.equal(report.isHidden(bar({}), 'shots'), false);
    });
});

describe('the video\'s reading of a shot\'s result', () => {
    // Owner decision B3: on target, goals and saves from the video stay hidden
    // until checked. The shot log lists the shots for a coach to mark either way.
    test('is shown on a report published before the bar', () => {
        assert.equal(report.videoResultsShown(null), true);
        assert.equal(report.videoResultsShown(bar({})), true);
    });

    test('goes when the bar hides on target, saves or goals', () => {
        for (const key of ['on_target', 'saves', 'goals']) {
            assert.equal(report.videoResultsShown(bar({ [key]: hide('unchecked') })), false, key);
        }
    });

    test('stays when the bar hides only other things', () => {
        assert.equal(report.videoResultsShown(bar({ xg: hide('x'), shots: hide('y') })), true);
    });

    test('the Woodbridge bar hides it, so its shot log does not print the video\'s reading', () => {
        const wbt = bar({
            on_target: hide('The video finds too few shots to say which were on target.'),
            saves: hide('Saves wait on shots on target.'),
            goals: { state: 'shown', text: '' },
        });
        assert.equal(report.videoResultsShown(wbt), false);
    });

    const hidden = bar({ on_target: hide('unchecked') });

    test('shownOutcome drops a shot\'s result under a bar that hides it, and only a shot\'s', () => {
        assert.equal(report.shownOutcome('shot', 'saved', hidden), null);
        assert.equal(report.shownOutcome('shot', 'saved', null), 'saved');
        assert.equal(report.shownOutcome('shot', undefined, null), null);
        assert.equal(report.shownOutcome('pass', 'completed', hidden), 'completed');
    });

    // The pages cannot be loaded in Node, so this reads their source: each page that prints
    // an event's result must ask the bar, not only have a check that works.
    const source = (path) => readFileSync(
        fileURLToPath(new URL(`../${path}`, import.meta.url)), 'utf8');

    test('the review strip and the viewer ask the bar before they print a shot\'s result', () => {
        assert.match(source('coach/review.js'), /shownOutcome\(event\.type, event\.outcome,[^)]*statBar\)/);
        assert.match(source('coach/viewer.js'), /showShotResults: videoResultsShown\(/);
        assert.match(source('coach/match-shots.js'), /videoResultsShown\(/);
        // And the viewer's list goes through the one function that honours the flag.
        const viewer = source('shared/match-viewer.js');
        assert.match(viewer, /momentOutcome\(m, showShotResults\)/);
        assert.match(viewer, /whyText\(m, nameOf, showShotResults\)/);
        assert.doesNotMatch(viewer, /\$\{m\.out\}/);
        assert.doesNotMatch(source('coach/review.js'), /\$\{event\.outcome\}/);
    });
});

describe('barRows', () => {
    const rows = report.teamStatRows(sample.sampleCvSummary());

    test('every team row names the stat it stands on', () => {
        assert.ok(rows.length > 10);
        for (const row of rows) assert.ok(row.bar, row.label);
    });

    test('a hidden row loses its figures and keeps its reason', () => {
        const out = report.barRows(rows, bar({ possession: hide('Not checked yet.') }));
        const row = out.find((r) => r?.bar === 'possession');
        assert.equal(row.value, null);
        assert.equal(row.themValue, null);
        assert.equal(row.usN, null);
        assert.equal(row.hidden, 'Not checked yet.');
        // Its group says so, rather than leaving a gap nobody can explain.
        const group = report.groupStats(out).find((g) => g.id === row.type);
        assert.ok(!group.rows.some((r) => r.label === row.label));
        assert.deepEqual(group.hidden, [{ label: row.label, text: 'Not checked yet.' }]);
    });

    test('a hidden row that had no figure leaves no line', () => {
        const empty = [{ type: 'attacking', label: 'Shots', value: null, bar: 'shots' }];
        const out = report.barRows(empty, bar({ shots: hide('Not checked.') }));
        assert.deepEqual(out, [null]);
        assert.deepEqual(report.groupStats(out), []);
    });

    test('a floor row says "at least"', () => {
        const one = [{ type: 'attacking', label: 'Shots', value: 3, themValue: 1, bar: 'shots' }];
        const [row] = report.barRows(one, bar({ shots: floor('Shots the video saw.') }));
        assert.equal(row.value, 'at least 3');
        assert.equal(row.themValue, 'at least 1');
        assert.equal(row.floor, 'Shots the video saw.');
    });
});

describe('hiddenLines', () => {
    test('one line per reason, naming each stat once', () => {
        assert.deepEqual(report.hiddenLines([
            { label: 'Passes', text: 'Not checked.' },
            { label: 'Crosses', text: 'Not checked.' },
            { label: 'Passes', text: 'Not checked.' },
            { label: 'PPDA', text: 'Out of range.' },
        ]), ['Not shown: Passes, Crosses. Not checked.', 'Not shown: PPDA. Out of range.']);
    });
});

describe('floorLines', () => {
    test('a floor row says what it is a floor of', () => {
        const one = [
            { type: 'attacking', label: 'Shots', value: 3, bar: 'shots' },
            { type: 'attacking', label: 'Crosses', value: 9, bar: 'crosses' },
        ];
        const rows = report.barRows(one, bar({ shots: floor('Shots the video saw.') }));
        assert.deepEqual(report.floorLines(rows), ['At least: Shots. Shots the video saw.']);
        assert.deepEqual(report.floorLines(report.barRows(one, null)), []);
    });
});

describe("a player's report under the bar", () => {
    const stats = { touches: 9, passes_attempted: 5, passes_completed: 4, distance_m: 5000 };

    test('a hidden stat goes out as null and the rest stand', () => {
        const fields = report.cvReportFields(stats, null, null, bar({
            touches: hide('Not checked.'), running: hide('Not checked.'),
        }));
        assert.equal(fields.cvTouches, null);
        assert.equal(fields.cvTouchTimes, null);
        assert.equal(fields.cvDistanceM, null);
        assert.equal(fields.cvPassesAttempted, 5);
        // The same keys either way: a merge must clear what a hidden stat had.
        assert.deepEqual(Object.keys(fields), Object.keys(report.cvReportFields(stats)));
    });

    test('with xG hidden, the seen shots stay and lose their ratings', () => {
        const fields = { cvShotMap: [{ x: 90, y: 30, xg: 0.3, xg_header: 0.1 }] };
        const out = report.barPlayerFields(fields, bar({ xg: hide('Not checked.') }));
        assert.deepEqual(out.cvShotMap, [{ x: 90, y: 30, xg: null, xg_header: null }]);
        assert.equal(fields.cvShotMap[0].xg, 0.3, 'the input is not changed');
    });
});

describe('distance under B6', () => {
    test('only for a player held for 70% of their filmed minutes', () => {
        assert.equal(report.TRACKED_SHARE_FLOOR, 0.7);
        assert.equal(report.distanceShown(5000, 0.7), 5000);
        assert.equal(report.distanceShown(5000, 0.69), null);
    });

    test('an unknown share hides it too', () => {
        assert.equal(report.distanceShown(5000, null), null);
        assert.equal(report.distanceShown(null, 0.9), null);
    });
});
