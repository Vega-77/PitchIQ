// Deleting a match as the pages show it: the dialog on the coach's match page,
// a delete that stops part way, and what every page says about a match that is
// no longer there.
//
// The pages run against the in-memory Firestore and the DOM shim, so nothing
// here says how the dialog looks, or which writes the real rules refuse
// (tests/rules.test.js does that).
//
// Run:  node --test tests/delete-page.test.js

import './module-hooks.js';
import { test, before, after } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

import { installDom } from './dom-shim.js';
import {
    reset, seed, signInAs, snapshotOf, pathsUnder, deleteDoc, doc,
    refuseDeletesOf, acceptDeletes, goOffline,
} from './fake-firebase.js';
import { fixture, filmed, COACH, TEAM_ID, MATCH_ID } from './fixtures.js';

const root = new URL('../', import.meta.url);
const read = (path) => readFileSync(new URL(path, root), 'utf8');
const MATCH = `teams/${TEAM_ID}/matches/${MATCH_ID}`;

let live = null;
const failures = [];

async function settle(rounds = 30) {
    for (let i = 0; i < rounds; i += 1) {
        await new Promise((resolve) => setImmediate(resolve));
    }
}

/** As smoke.test.js loads a page: `variant` gets the entry point run again. */
async function openPage({ html, entry, url, variant, documents = fixture() }) {
    reset();
    seed(documents);
    live?.restore();
    live = installDom(read(html), { url });
    failures.length = 0;
    await import(`${new URL(entry, root).href}?case=${variant}`);
    await signInAs(COACH);
    await settle();
}

const el = (id) => live.document.getElementById(id);
const text = (id) => el(id).textContent.trim();
const shown = (id) => !el(id).classList.contains('hidden');
const open = () => el('dialog-delete-match').hasAttribute('open');
const press = async (id) => { el(id).click(); await settle(); };
const rows = (selector) => live.document.querySelectorAll(selector)
    .filter((c) => c.textContent.includes('Northgate'));

function type(value) {
    el('input-delete-match').value = value;
    el('input-delete-match').dispatchEvent(new Event('input'));
}

async function openMatchPage(variant, documents) {
    await openPage({
        html: 'coach/index.html', entry: 'coach/coach.js',
        url: `http://localhost:5000/coach/?team=${TEAM_ID}`, variant, documents,
    });
    rows('#match-list .list-item')[0].click();
    await settle();
}

before(() => {
    process.on('unhandledRejection', (err) => failures.push(String(err?.message || err)));
});
after(() => live?.restore());

test('the dialog names the match, focuses Cancel and wants the name typed', async () => {
    await openMatchPage('dialog');
    await press('btn-delete-match');

    assert.ok(open());
    assert.match(text('delete-match-name'), /vs Northgate .* 2026-08-14/);
    assert.equal(text('delete-match-word'), 'Northgate');
    assert.equal(live.document.activeElement, el('btn-delete-cancel'));
    assert.equal(el('btn-delete-confirm').disabled, true);

    type('North');
    assert.equal(el('btn-delete-confirm').disabled, true);
    // Enter in the box does nothing until the name is right.
    el('input-delete-match').dispatchEvent(Object.assign(new Event('keydown'), { key: 'Enter' }));
    await settle();
    assert.ok(snapshotOf(MATCH));

    type('  northgate ');
    assert.equal(el('btn-delete-confirm').disabled, false);

    await press('btn-delete-cancel');
    assert.ok(!open());
    assert.ok(snapshotOf(MATCH), 'Cancel deletes nothing');

    // Opened again, it starts empty.
    await press('btn-delete-match');
    assert.equal(el('input-delete-match').value, '');
    assert.equal(el('btn-delete-confirm').disabled, true);
    assert.deepEqual(failures, []);
});

test('deleting says so, blocks a second press, and returns to a list without it', async () => {
    await openMatchPage('deletes', await filmed());
    const matches = Number(text('count-matches'));
    await press('btn-delete-match');
    type('Northgate');
    el('btn-delete-confirm').click();

    // Before anything has come back.
    assert.match(text('delete-match-status'), /Deleting/);
    assert.equal(el('btn-delete-confirm').disabled, true);
    assert.equal(el('btn-delete-cancel').disabled, true);
    assert.equal(el('input-delete-match').disabled, true);
    const escape = Object.assign(new Event('keydown'), { key: 'Escape' });
    el('dialog-delete-match').dispatchEvent(escape);
    assert.ok(escape.defaultPrevented, 'Escape cannot close it while it runs');
    el('dialog-delete-match').close();
    assert.ok(open(), 'and if the browser closes it anyway, it comes back');

    await settle();
    assert.ok(!open());
    assert.equal(snapshotOf(MATCH), null);
    assert.deepEqual(pathsUnder(`${MATCH}/`), []);
    assert.ok(shown('view-main'));
    assert.ok(!shown('view-match'));
    assert.equal(rows('#match-list .list-item').length, 0);
    assert.equal(text('toast'), 'Match vs Northgate deleted');
    assert.equal(Number(text('count-matches')), matches - 1, 'the season is added up again');
    assert.deepEqual(failures, []);
});

test('stopped part way: says it is partly deleted, and Try again finishes it', async () => {
    await openMatchPage('halfway', await filmed());
    refuseDeletesOf(/\/log\//, 'unavailable');
    await press('btn-delete-match');
    type('Northgate');
    await press('btn-delete-confirm');

    assert.ok(open());
    assert.ok(shown('delete-match-error'));
    assert.match(text('delete-match-error'), /only partly deleted/);
    assert.ok(!shown('delete-match-status'));
    assert.equal(text('btn-delete-confirm'), 'Try again');
    assert.equal(el('btn-delete-confirm').disabled, false);
    assert.ok(snapshotOf(MATCH), 'the match is still there to try again on');

    acceptDeletes();
    await press('btn-delete-confirm');
    assert.ok(!open());
    assert.equal(snapshotOf(MATCH), null);
    assert.deepEqual(pathsUnder(`${MATCH}/`), []);
    assert.deepEqual(failures, []);
});

test('refused before anything went: says nothing was removed', async () => {
    await openMatchPage('refused', await filmed());
    refuseDeletesOf(/\/cvStats\//);
    await press('btn-delete-match');
    type('Northgate');
    await press('btn-delete-confirm');

    assert.match(text('delete-match-error'), /^Nothing was removed\./);
    assert.ok(snapshotOf(`${MATCH}/cvStats/summary`));

    // Closing leaves the match open, read again.
    await press('btn-delete-cancel');
    assert.ok(shown('view-match'));
    assert.equal(text('match-title'), 'vs Northgate');
    assert.deepEqual(failures, []);
});

test('with no signal nothing is touched', async () => {
    await openMatchPage('offline', await filmed());
    goOffline();
    await press('btn-delete-match');
    type('Northgate');
    await press('btn-delete-confirm');

    assert.match(text('delete-match-error'), /Nothing was removed.*connection/);
    assert.ok(snapshotOf(`${MATCH}/roster/p-rae`));
});

test('a row for a match deleted elsewhere says it is gone and drops off', async () => {
    await openPage({
        html: 'coach/index.html', entry: 'coach/coach.js',
        url: `http://localhost:5000/coach/?team=${TEAM_ID}`, variant: 'gone',
    });
    const [row] = rows('#match-list .list-item');
    await deleteDoc(doc(null, MATCH));
    row.click();
    await settle();

    assert.equal(text('toast'), 'This match no longer exists.');
    assert.ok(shown('view-main'));
    assert.ok(!shown('view-match'));
    assert.ok(!shown('loading'));
    assert.equal(rows('#match-list .list-item').length, 0);
    assert.deepEqual(failures, []);
});

const tagging = async (variant) => openPage({
    html: 'live-tagging/index.html', entry: 'live-tagging/tagging.js',
    url: `http://localhost:5000/live-tagging/?team=${TEAM_ID}`, variant,
});
const view = () => live.document.querySelector('.view.active').getAttribute('id');

test('the tagging page leaves a match deleted while it is live, and writes nothing', async () => {
    await tagging('live-gone');
    rows('#match-cards .match-card')[0].click();
    await settle();
    assert.equal(view(), 'view-live');

    el('btn-clock').click();
    await deleteDoc(doc(null, MATCH));
    for (const path of pathsUnder(`${MATCH}/`)) await deleteDoc(doc(null, path));
    await settle();

    assert.equal(view(), 'view-setup');
    assert.ok(!el('overlay-clock').classList.contains('open'));
    assert.match(text('toast'), /no longer exists/);
    assert.equal(rows('#match-cards .match-card').length, 0);
    assert.equal(globalThis.window._tagger.state.matchId, null);

    // Nothing left on screen or in the page writes it back.
    el('btn-undo').click();
    await settle();
    assert.equal(snapshotOf(MATCH), null);
    assert.deepEqual(failures, []);
});

test('a card for a match already deleted says so', async () => {
    await tagging('card-gone');
    const [card] = rows('#match-cards .match-card');
    await deleteDoc(doc(null, MATCH));
    card.click();
    await settle();

    assert.equal(view(), 'view-setup');
    assert.match(text('toast'), /no longer exists/);
    assert.equal(rows('#match-cards .match-card').length, 0);
    assert.deepEqual(failures, []);
});

test('the pinning page says a deleted match is gone', async () => {
    await openPage({
        html: 'calibrate/index.html', entry: 'calibrate/calibrate.js',
        url: `http://localhost:5000/calibrate/?team=${TEAM_ID}&match=nothing&half=h1`,
        variant: 'gone',
    });
    assert.equal(text('site-status'), 'This match no longer exists.');
});

test('the half-time page says a deleted match is gone', async () => {
    await openPage({
        html: 'halftime/index.html', entry: 'halftime/halftime.js',
        url: `http://localhost:5000/halftime/?team=${TEAM_ID}&match=nothing`,
        variant: 'gone',
    });
    assert.match(live.document.body.textContent, /That match no longer exists\./);
});
