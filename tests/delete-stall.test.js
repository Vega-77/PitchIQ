// The signal drops in the middle of deleting a match: the write is queued and
// never answered. The dialog gives up, unlocks, and a late answer breaks nothing.
//
// Run:  node --test tests/delete-stall.test.js

import './module-hooks.js';
import { test, after, mock } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

import { installDom } from './dom-shim.js';
import {
    reset, seed, signInAs, snapshotOf, pathsUnder, stallDeletesOf, answerStalled,
} from './fake-firebase.js';
import { filmed, COACH, TEAM_ID, MATCH_ID } from './fixtures.js';

const root = new URL('../', import.meta.url);
const MATCH = `teams/${TEAM_ID}/matches/${MATCH_ID}`;
let live = null;
const failures = [];
process.on('unhandledRejection', (err) => failures.push(String(err?.message || err)));
after(() => live?.restore());

const settle = async (rounds = 30) => {
    for (let i = 0; i < rounds; i += 1) await new Promise((resolve) => setImmediate(resolve));
};
const el = (id) => live.document.getElementById(id);
const open = () => el('dialog-delete-match').hasAttribute('open');
const press = async (id) => { el(id).click(); await settle(); };

/** The match page with the dialog filled in; a fresh page each `variant`. */
async function ready(variant) {
    mock.timers.reset();
    reset();
    seed(await filmed());
    live?.restore();
    live = installDom(readFileSync(new URL('coach/index.html', root), 'utf8'),
        { url: `http://localhost:5000/coach/?team=${TEAM_ID}` });
    failures.length = 0;
    await import(`${new URL('coach/coach.js', root).href}?case=${variant}`);
    await signInAs(COACH);
    await settle();
    live.document.querySelectorAll('#match-list .list-item')
        .find((c) => c.textContent.includes('Northgate')).click();
    await settle();
    await press('btn-delete-match');
    el('input-delete-match').value = 'Northgate';
    el('input-delete-match').dispatchEvent(new Event('input'));
    mock.timers.enable({ apis: ['setTimeout'] });
}

async function stalledOut() {
    await press('btn-delete-confirm');
    mock.timers.tick(19000);
    await settle();
    assert.equal(el('btn-delete-cancel').disabled, true, 'still waiting at 19 s');
    mock.timers.tick(1500);
    await settle();
}

test('a write with no answer: partly deleted, Try again, and Cancel and Escape work', async () => {
    await ready('stall');
    stallDeletesOf(/\/log\//);
    await stalledOut();

    assert.match(el('delete-match-error').textContent, /only partly deleted.*connection/);
    assert.equal(el('btn-delete-confirm').textContent.trim(), 'Try again');
    assert.equal(el('btn-delete-confirm').disabled, false);
    assert.equal(el('btn-delete-cancel').disabled, false);
    const escape = Object.assign(new Event('keydown'), { key: 'Escape' });
    el('dialog-delete-match').dispatchEvent(escape);
    assert.ok(!escape.defaultPrevented);
    await press('btn-delete-cancel');
    assert.ok(!open());

    // The answer turns up afterwards: nothing moves and nothing throws.
    await answerStalled();
    await settle();
    assert.ok(!open());
    assert.ok(snapshotOf(MATCH), 'the abandoned delete does not carry on to the match');
    assert.deepEqual(failures, []);
});

test('Try again after a late answer finishes the job', async () => {
    await ready('late');
    stallDeletesOf(/\/log\//);
    await stalledOut();
    await answerStalled();
    await settle();
    assert.ok(open(), 'a late success changes nothing on screen by itself');

    await press('btn-delete-confirm');
    assert.ok(!open());
    assert.equal(snapshotOf(MATCH), null);
    assert.deepEqual(pathsUnder(`${MATCH}/`), []);
    assert.deepEqual(failures, []);
});

test('the match itself going late is not an error on the next go', async () => {
    await ready('last');
    stallDeletesOf(/\/log\//);
    await stalledOut();
    await answerStalled();
    await (await import('./fake-firebase.js')).deleteDoc({ path: MATCH });

    await press('btn-delete-confirm');
    assert.ok(!open());
    assert.match(el('toast').textContent, /Northgate deleted/);
    assert.deepEqual(failures, []);
});
