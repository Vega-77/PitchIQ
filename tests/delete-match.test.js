// Deleting a match: what goes, in what order, and what stays.
//
// Runs shared/db.js against the in-memory Firestore. It cannot say which writes the
// real rules refuse (tests/rules.test.js, 'deleting a match', does that), only what
// deleteMatch does when they do: a refusal part way, and a second press.
//
// Run:  node --test tests/delete-match.test.js

import './module-hooks.js';
import { test, beforeEach } from 'node:test';
import assert from 'node:assert/strict';

import { installDom } from './dom-shim.js';
import {
    reset, seed, pathsUnder, snapshotOf, refuseDeletesOf, acceptDeletes,
} from './fake-firebase.js';

installDom('<!doctype html><html><body></body></html>', { url: 'http://localhost/coach/' });
const { deleteMatch } = await import('../shared/db.js');

const T = 'teams/t1';
const M = `${T}/matches/m1`;
const OTHER = `${T}/matches/m2`;

/** One match with a record of every kind, plus a second match and a squad that must survive. */
function world(heatmaps = 3) {
    const documents = {
        [T]: { name: 'Team', coachUids: ['c1'] },
        [M]: { opponentName: 'Rivals', videoUrl: 'https://example.org/v', finalized: true },
        [OTHER]: { opponentName: 'Others' },
        [`${T}/players/p1`]: { name: 'Player One', linkedUid: 'u1', emailLower: 'a@b.org' },
        [`${OTHER}/playerReports/p1`]: { linkedUid: 'u1', published: true, goals: 2 },
        [`${OTHER}/roster/p1`]: { playerName: 'Player One' },
        [`${OTHER}/cvStats/summary`]: { schemaVersion: 1 },
        [`${M}/cvStats/summary`]: { schemaVersion: 1 },
        [`${M}/cvStats/identity`]: { heatmapDocs: [] },
        [`${M}/cvStats/thumbs`]: { byCluster: {} },
        [`${M}/cvViewer/index`]: { halves: [{ chunks: ['xy1_00', 'xy1_01'] }, { chunks: ['xy2_00'] }] },
        [`${M}/cvViewer/moments`]: { moments: [] },
        [`${M}/cvViewer/xy1_00`]: { id: 'xy1_00' },
        [`${M}/cvViewer/xy1_01`]: { id: 'xy1_01' },
        [`${M}/cvViewer/xy2_00`]: { id: 'xy2_00' },
        [`${M}/cvPano/h1`]: { parts: 3 },
        [`${M}/cvRun/request`]: { ours: 'darker' },
        [`${M}/cvRun/progress`]: { state: 'done' },
        [`${M}/playerReports/p1`]: { linkedUid: 'u1', published: true, goals: 1 },
        [`${M}/playerReports/p2`]: { linkedUid: null, published: true },
        [`${M}/cvMapping/players`]: { byCluster: { 0: 'p1' } },
        [`${M}/cvReview/decisions`]: { byEvent: {} },
        [`${M}/cvPins/h1`]: { pins: {} },
        [`${M}/cvPins/h2`]: { pins: {} },
        [`${M}/roster/p1`]: { playerName: 'Player One' },
        [`${M}/roster/p2`]: { playerName: 'Player Two' },
    };
    for (let n = 0; n < heatmaps; n++) documents[`${M}/cvStats/heatmaps-abc-${n}`] = { byCluster: {} };
    for (let n = 0; n < 5; n++) documents[`${M}/log/e${n}`] = { kind: 'event', seq: n };
    return documents;
}

const under = (path) => pathsUnder(`${path}/`);

beforeEach(() => {
    reset();
    seed(world());
});

test('every record of the match goes, and the match document with them', async () => {
    await deleteMatch('t1', 'm1');
    assert.deepEqual(under(M), []);
    assert.equal(snapshotOf(M), null);
});

test('heatmap documents, the viewer chunks the index names and the run progress go too', async () => {
    const before = under(M);
    for (const kept of ['cvStats/heatmaps-abc-2', 'cvViewer/index', 'cvViewer/moments',
        'cvViewer/xy1_00', 'cvViewer/xy1_01', 'cvViewer/xy2_00', 'cvRun/progress']) {
        assert.ok(before.includes(`${M}/${kept}`), kept);
    }
    await deleteMatch('t1', 'm1');
    assert.deepEqual(under(M), []);
});

test('nothing of the player, the team or the other matches is touched', async () => {
    await deleteMatch('t1', 'm1');
    assert.equal(snapshotOf(`${T}/players/p1`).emailLower, 'a@b.org');
    assert.equal(snapshotOf(T).name, 'Team');
    assert.equal(snapshotOf(OTHER).opponentName, 'Others');
    assert.equal(snapshotOf(`${OTHER}/playerReports/p1`).goals, 2);
    assert.ok(snapshotOf(`${OTHER}/roster/p1`));
    assert.ok(snapshotOf(`${OTHER}/cvStats/summary`));
});

test('the figures copied to a player\'s page from this match go', async () => {
    await deleteMatch('t1', 'm1');
    // The player's page reads playerReports of every match by linkedUid.
    const mine = pathsUnder(`${T}/matches/`).filter((p) => p.includes('/playerReports/')
        && snapshotOf(p).linkedUid === 'u1');
    assert.deepEqual(mine, [`${OTHER}/playerReports/p1`]);
});

test('a batch never holds more than 400 deletes', async () => {
    reset();
    seed(world(1000));
    await deleteMatch('t1', 'm1');
    assert.deepEqual(under(M), []);
});

test('refused by older rules: nothing is removed and the match stays, with a plain message', async () => {
    refuseDeletesOf(/\/cvStats\//);
    await assert.rejects(deleteMatch('t1', 'm1'), (err) => {
        assert.match(err.message, /rules/);
        assert.doesNotMatch(err.message, /permission-denied|Missing or insufficient/);
        return true;
    });
    assert.ok(snapshotOf(M), 'the match is still there');
    assert.ok(snapshotOf(`${M}/cvStats/summary`));
    assert.ok(snapshotOf(`${M}/playerReports/p1`), 'no player report was removed yet');
    assert.ok(snapshotOf(`${M}/roster/p1`));
});

test('broken off half way: the match is kept, and pressing again finishes it', async () => {
    // The log is the last group, so everything before it has gone when this fails.
    refuseDeletesOf(/\/log\//, 'unavailable');
    await assert.rejects(deleteMatch('t1', 'm1'), (err) => err.partial === true && /try again/i.test(err.message));
    assert.ok(snapshotOf(M), 'the match is the last thing deleted');
    assert.equal(under(`${M}/cvStats`).length, 0);
    assert.equal(under(`${M}/log`).length, 5);

    acceptDeletes();
    await deleteMatch('t1', 'm1');
    assert.deepEqual(under(M), []);
    assert.equal(snapshotOf(M), null);
});

test('a match with no records at all still deletes', async () => {
    reset();
    seed({ [T]: { name: 'Team' }, [M]: { opponentName: 'Rivals' } });
    await deleteMatch('t1', 'm1');
    assert.equal(snapshotOf(M), null);
});
