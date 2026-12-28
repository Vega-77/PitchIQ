/**
 * Publishing, run for real: `shared/db.js` against the emulator, under the rules.
 *
 * `PIQ_RULES` names another rules file, so the same writes can be held to the rules that are
 * live rather than only to the ones in this tree.
 */

import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join, resolve } from 'node:path';
import { registerHooks } from 'node:module';
import { before, after, beforeEach, describe, it } from 'node:test';
import assert from 'node:assert/strict';

import { initializeTestEnvironment } from '@firebase/rules-unit-testing';
import { doc, setDoc, getDoc, updateDoc } from 'firebase/firestore';

// The page's modules name the SDK by URL and take `db` from a file that signs in. Here the SDK
// is the npm one and `db` is whoever the test says.
const STUB = 'piq:firebase-init';
registerHooks({
    resolve(specifier, context, next) {
        if (specifier.startsWith('https://www.gstatic.com/firebasejs/')) {
            return next('firebase/firestore', { ...context, parentURL: import.meta.url });
        }
        if (specifier.includes('firebase-init.js')) return { url: STUB, shortCircuit: true };
        return next(specifier, context);
    },
    load(url, context, next) {
        if (url !== STUB) return next(url, context);
        return {
            format: 'module',
            shortCircuit: true,
            source: 'export let db; export const use = (value) => { db = value; };',
        };
    },
});

const { publishReports, pushVideoToReports } = await import('../shared/db.js');
const { use } = await import(STUB);

const HERE = dirname(fileURLToPath(import.meta.url));
const RULES = process.env.PIQ_RULES
    ? resolve(process.env.PIQ_RULES)
    : join(HERE, '..', 'firestore.rules');

const COACH = { uid: 'coach1', email: 'coach@school.org' };
const TEAM = 'team1';
const MATCH = 'match1';
const PLAYER = { id: 'p1', playerName: 'Test Nine', jerseyNumber: 9 };

let testEnv;
let db;

before(async () => {
    testEnv = await initializeTestEnvironment({
        projectId: 'pitchiq-publish-test',
        firestore: { rules: readFileSync(RULES, 'utf8'), host: '127.0.0.1', port: 8085 },
    });
});

after(async () => { await testEnv?.cleanup(); });

beforeEach(async () => {
    await testEnv.clearFirestore();
    await testEnv.withSecurityRulesDisabled(async (ctx) => {
        const seed = ctx.firestore();
        await setDoc(doc(seed, 'coachAllowlist', COACH.email), { note: 'head coach' });
        await setDoc(doc(seed, 'teams', TEAM), {
            name: 'Test High', coachUids: [COACH.uid], taggerUids: [],
            archived: false, createdBy: COACH.uid,
        });
        await setDoc(doc(seed, 'teams', TEAM, 'players', PLAYER.id), {
            name: PLAYER.playerName, jerseyNumber: 9, emailLower: '', linkedUid: null, active: true,
        });
    });
    db = testEnv.authenticatedContext(COACH.uid, {
        sub: COACH.uid, email: COACH.email, email_verified: true,
        firebase: { sign_in_provider: 'google.com' },
    }).firestore();
    use(db);
});

const matchRef = () => doc(db, 'teams', TEAM, 'matches', MATCH);
const reportRef = () => doc(db, 'teams', TEAM, 'matches', MATCH, 'playerReports', PLAYER.id);
const read = async (ref) => (await getDoc(ref)).data();

/** A match as `createMatch` sets one up, with `over` on it. */
async function match(over) {
    const fields = {
        opponentName: 'Linden', date: '2026-07-27', status: 'full_time', finalized: false,
        scoreUs: 0, scoreThem: 0, createdBy: COACH.uid, ...over,
    };
    await testEnv.withSecurityRulesDisabled((ctx) => setDoc(
        doc(ctx.firestore(), 'teams', TEAM, 'matches', MATCH), fields,
    ));
    return fields;
}

const TAGGED = [
    { kind: 'period', type: 'kickoff_1st', matchClockS: 0 },
    { kind: 'event', type: 'goal', side: 'us', matchClockS: 600, playerId: PLAYER.id },
];

/** Publish as the coach page does: with no log, its counted score is 0-0. */
const publish = (fields, log = []) => publishReports({
    teamId: TEAM, matchId: MATCH, match: { id: MATCH, ...fields }, team: { name: 'Test High' },
    players: [{
        ...PLAYER, minutesPlayed: 0, goals: log.length ? 1 : 0, assists: 0, yellowCards: 0,
        redCards: 0, fouls: 0,
    }],
    score: { us: log.length ? 1 : 0, them: 0 },
    extra: { log, roster: [] },
});

describe(`publishing and the score, under ${process.env.PIQ_RULES ? 'PIQ_RULES' : 'the tree rules'}`, () => {
    it('keeps a stored score over an untagged match, published and published again', async () => {
        const fields = await match({ scoreUs: 3, scoreThem: 2 });
        for (const finalized of [false, true]) {
            await publish({ ...fields, finalized });
            const stored = await read(matchRef());
            assert.deepEqual([stored.finalized, stored.scoreUs, stored.scoreThem], [true, 3, 2]);
            const report = await read(reportRef());
            assert.deepEqual([report.scoreUs, report.scoreThem, report.tagged], [3, 2, false]);
        }
    });

    it('states no score for an untagged match that has none', async () => {
        await publish(await match({ status: 'scheduled' }));
        const report = await read(reportRef());
        assert.deepEqual([report.scoreUs, report.scoreThem], [null, null]);
        // The rules want integers on a published match; status 'scheduled' and 0-0 read as none.
        const stored = await read(matchRef());
        assert.deepEqual([stored.finalized, stored.scoreUs, stored.scoreThem], [true, 0, 0]);
    });

    it('takes the score from the log when there is one', async () => {
        await publish(await match({ scoreUs: 3, scoreThem: 2 }), TAGGED);
        const stored = await read(matchRef());
        assert.deepEqual([stored.scoreUs, stored.scoreThem], [1, 0]);
    });

    it('publishes a match never ended without touching its status', async () => {
        await publish(await match({ status: 'second_half' }), TAGGED);
        const stored = await read(matchRef());
        assert.deepEqual([stored.status, stored.finalized, stored.scoreUs], ['second_half', true, 1]);
    });

    it('stores an unsaved kick-off as null, on publishing and on saving the video', async () => {
        const fields = await match({});
        await publish(fields);
        assert.equal((await read(reportRef())).videoOffsetS, null);

        await updateDoc(reportRef(), { videoOffsetS: 12 });
        await pushVideoToReports(TEAM, MATCH, 'https://youtu.be/dQw4w9WgXcQ', {});
        assert.equal((await read(reportRef())).videoOffsetS, null);
    });
});

describe('publishing the seen pair metres a minute is made from', () => {
    const track = { cluster_id: 7, distance_m: 5000, minutes_tracked: 40 };
    const withPair = { ...track, seen_distance_m: 4400, seen_s: 2100 };
    const send = (fields, t) => publishReports({
        teamId: TEAM, matchId: MATCH, match: { id: MATCH, ...fields }, team: { name: 'Test High' },
        players: [{
            ...PLAYER, minutesPlayed: 80, goals: 0, assists: 0, yellowCards: 0, redCards: 0,
            fouls: 0,
        }],
        score: { us: 0, them: 0 },
        extra: { log: [], roster: [], cvTracks: [t], cvMapping: { 7: PLAYER.id } },
    });

    it('stores it, and a publish without it takes it away', async () => {
        const fields = await match({});
        for (const [t, expected] of [[track, undefined], [withPair, 2100], [track, undefined]]) {
            await send(fields, t);
            const report = await read(reportRef());
            assert.equal(report.cvDistanceM, 5000);
            assert.equal(report.cvSeenS, expected);
            assert.equal('cvSeenDistanceM' in report, expected !== undefined);
        }
    });
});
