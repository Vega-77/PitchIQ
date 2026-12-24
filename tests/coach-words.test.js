// Words a coach reads. A coach never ran anything: the sentences say "this match" or "the video",
// not "this run" or "the run".
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

import { networkNote } from '../shared/passing.js';
import { headerNote } from '../shared/report-shots.js';

const FILES = ['passing.js', 'report-positions.js', 'report-shots.js', 'report-stats.js'];

test('no sentence a coach reads says "this run" or "the run"', () => {
    for (const name of FILES) {
        const code = readFileSync(new URL(`../shared/${name}`, import.meta.url), 'utf8')
            .split(/\r?\n/)
            .filter((line) => !/^\s*(\/\/|\*|\/\*)/.test(line));
        const bad = code.filter((line) => /\b(this|the) run\b|\ba run made\b/i.test(line));
        assert.deepEqual(bad, [], `${name} says "run" to a coach`);
    }
});

test('the notes that used to say "run" say what is true', () => {
    const unplaced = networkNote({ nodes: [], edges: [], unplaced: 2 });
    assert.match(unplaced || '', /this video has no pitch calibration/);
    const note = headerNote({ headers: 5, unscorable: 2, from: 1.2, to: 1.5 });
    assert.match(note, /came from a match processed before the header figure existed/);
    assert.doesNotMatch(note, /\brun\b/);
});
