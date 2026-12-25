// The match page's "Video processing" card: what it says before, during and
// after a run, from the same step list the run itself reads.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

import { durationText, estimate, runView, halvesCovered, STALE_MIN } from '../shared/run-view.js';

const { steps } = JSON.parse(readFileSync(new URL('../shared/run-steps.json', import.meta.url)));
const MIN = 60000;
const NOW = Date.UTC(2026, 10, 9, 20, 0);

test('the step list is the one the run reads, with one step for the coach', () => {
    const python = readFileSync(new URL('../pitchiq/run_progress.py', import.meta.url), 'utf8');
    assert.match(python, /shared' \/ 'run-steps\.json/);
    assert.deepEqual(steps.filter((s) => s.you).map((s) => s.key), ['pins']);
    for (const s of steps) assert.ok(s.min[0] <= s.min[1], s.key);
});

test('before a run: the estimate and when the pins are asked for', () => {
    const e = estimate(steps);
    assert.equal(e.text, 'about 4 to 8 hours'); // stats from the table, the maps beside the ball
    assert.equal(e.pinsAfter, '20 to 40 minutes');
    assert.equal(runView({ steps, request: null, progress: null, hasVideo: true }).phase, 'offer');
    assert.equal(runView({ steps, request: null, progress: null, hasVideo: false }).phase, 'novideo');
});

test('a match that already has stats is not asked for a video or a run', () => {
    // Published by hand or before the card existed: no request and no progress document.
    for (const hasVideo of [false, true]) {
        const v = runView({ steps, request: null, progress: null, hasVideo, hasStats: true });
        assert.equal(v.phase, 'done');
        assert.equal(v.finishedAt, null);
    }
    // Still true to the old callers, and a new request on such a match still shows as asked for.
    assert.equal(runView({ steps, request: null, progress: null, hasVideo: false }).phase, 'novideo');
    const again = runView({ steps, request: { ours: 'lighter' }, progress: null, hasStats: true });
    assert.equal(again.phase, 'requested');
});

test('asked for and not started yet', () => {
    const v = runView({ steps, request: { ours: 'darker', requestedAt: NOW - 5 * MIN }, progress: null });
    assert.equal(v.phase, 'requested');
    assert.equal(v.ours, 'darker');
});

test('halfway through the first pass: the bar, the step and the time left', () => {
    const progress = {
        state: 'running', step: 'pass_h1', fraction: 0.5,
        done: ['halves', 'panorama_h1', 'panorama_h2', 'pins', 'calibrate'],
        leftMin: 290, etaAt: NOW + 290 * MIN, updatedAt: NOW - 2 * MIN,
    };
    const v = runView({ steps, request: { ours: 'lighter' }, progress, now: NOW });
    assert.equal(v.phase, 'running');
    assert.deepEqual(v.step, { n: 6, of: 15, label: 'Following the ball and the players, first half' });
    assert.equal(v.leftText, '4 h 50 min');
    assert.ok(v.percent > 12 && v.percent < 30, v.percent);
    assert.equal(v.stale, false);
    assert.deepEqual(v.list.slice(4, 7).map((s) => s.status), ['done', 'now', 'todo']);
});

test('a run that has gone quiet is called out, a pin wait is not', () => {
    const quiet = { state: 'running', step: 'map_h1', updatedAt: NOW - (STALE_MIN + 1) * MIN };
    assert.equal(runView({ steps, request: {}, progress: quiet, now: NOW }).stale, true);
    const pins = { ...quiet, state: 'pins', step: 'pins', pinHalves: ['h1'] };
    const v = runView({ steps, request: {}, progress: pins, now: NOW });
    assert.equal(v.stale, false);
    assert.equal(v.phase, 'pins');
    assert.deepEqual(v.pinHalves, ['h1']);
});

test('done, and a new request after a finished run starts afresh', () => {
    const done = { state: 'done', step: '', done: steps.map((s) => s.key), updatedAt: NOW - 60 * MIN };
    const v = runView({ steps, request: { requestedAt: NOW - 600 * MIN }, progress: done, now: NOW });
    assert.equal(v.phase, 'done');
    assert.equal(v.percent, 100);
    const again = runView({ steps, request: { requestedAt: NOW - 1 * MIN }, progress: done, now: NOW });
    assert.equal(again.phase, 'requested');
});

test('durations read the way a person says them', () => {
    assert.equal(durationText(0), '1 min');
    assert.equal(durationText(45), '45 min');
    assert.equal(durationText(60), '1 h');
    assert.equal(durationText(200), '3 h 20 min');
    assert.equal(durationText(358), '6 h');
});

test('which half the published stats cover', () => {
    // ww and eb: both halves. wbt1: the first half alone. An old report says nothing, so as before.
    assert.equal(halvesCovered({ source: 'ww1+ww2', halves: [{}, {}] }), 'both');
    assert.equal(halvesCovered({ source: 'eb1+eb2' }), 'both');
    assert.equal(halvesCovered({ source: 'wbt1', halves: [{ start_s: 780, end_s: 3360 }] }), 'first');
    assert.equal(halvesCovered({ source: 'xx2' }), 'second');
    assert.equal(halvesCovered({ halves: [{ start_s: 0, end_s: 2400 }] }), 'one');
    assert.equal(halvesCovered({ source: 'scrimmage' }), 'both');
    assert.equal(halvesCovered(null), 'both');
});
