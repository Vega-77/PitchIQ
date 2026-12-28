// All Firestore reads and writes. Keeping them here means the surfaces stay
// declarative and there's one place to audit data access.

import {
    doc, collection, collectionGroup,
    getDoc, getDocs, getDocsFromServer, setDoc, updateDoc, deleteDoc, onSnapshot,
    query, where, orderBy, writeBatch, serverTimestamp, deleteField,
} from 'https://www.gstatic.com/firebasejs/12.16.0/firebase-firestore.js';

import { db } from './firebase-init.js?v=193';
import { EVENT_TYPES } from './events.js?v=193';
// Kept in dependency-free modules so the rules about what a player may see
// can be tested without opening a Firestore connection. See report.js.
import {
    playerTimeline, cvStatsByPlayer, cvReportFields, trackedCoverage, clockFromMatch,
    mappingWithout, positionOf, whistleFrom, minutesFrom, knownMinutes, seasonTotals,
    matchScore, hasTagLog, videoHalvesOf,
} from './report.js?v=193';

export {
    playerTimeline, cvStatsByPlayer, cvReportFields, trackedCoverage, clockFromMatch,
    // Both moved out of this file so the pure suites (`npm run test:unit`) can reach them.
    // `minutesFrom` is still exported from here because three pages import it
    // by that name, and `tests/flow.test.js` used to carry a hand-copied
    // duplicate of it precisely because it could not be imported.
    whistleFrom, minutesFrom, knownMinutes,
    // Moved out with the rest of the season's arithmetic, so the pure suites reach it.
    seasonTotals,
};

export const PERIOD_STATUS = {
    kickoff_1st: 'first_half',
    halftime: 'halftime',
    kickoff_2nd: 'second_half',
    full_time: 'full_time',
};

// ---------------------------------------------------------------- teams

export async function createTeam(user, name, kit = null) {
    const ref = doc(collection(db, 'teams'));
    await setDoc(ref, {
        name,
        // Two hex codes, or null: every page the team owns is painted in
        // them (shared/kit.js), and a team without them wears the house kit.
        kit: kit ? { primary: kit.primary, secondary: kit.secondary } : null,
        coachUids: [user.uid],
        // Neither of the next two is read by any page, and both are
        // deliberate. `firestore.rules` requires a new team to carry them
        // and to carry exactly these values, so leaving either out fails
        // the create outright. `taggerUids` is a real access grant the
        // rules honour wherever a coach is checked; nothing populates it
        // yet because the tagger-versus-coach split is still an open
        // question about people, not code (ROADMAP.md, "Decide role
        // split"). `archived` is the seat a team-hiding switch will sit
        // in; the rules already allow a coach to flip it.
        taggerUids: [],
        archived: false,
        createdAt: serverTimestamp(),
        createdBy: user.uid,
    });
    return ref.id;
}

/** Change a squad's colours. `kit` is `{ primary, secondary }`, both `#rrggbb`. */
export async function updateTeamKit(teamId, kit) {
    await updateDoc(doc(db, 'teams', teamId), {
        kit: { primary: kit.primary, secondary: kit.secondary },
    });
}

export async function getTeam(teamId) {
    const snap = await getDoc(doc(db, 'teams', teamId));
    return snap.exists() ? { id: snap.id, ...snap.data() } : null;
}

// ---------------------------------------------------------------- staff

/**
 * The coaching staff, as names rather than uids.
 *
 * coachUids on the team document stays the authority; this only supplies the
 * labels. A uid with no directory entry still appears, because dropping it
 * would hide a real coach from the list — the more misleading of the two
 * failures.
 */
export async function listStaff(team) {
    const snap = await getDocs(collection(db, 'teams', team.id, 'staff'))
        .catch(() => null);

    const byUid = new Map(
        (snap?.docs ?? []).map((d) => [d.id, { uid: d.id, ...d.data() }])
    );

    return (team.coachUids || []).map((uid) => byUid.get(uid) ?? {
        uid,
        displayName: 'Coach',
        emailLower: '',
        role: 'coach',
        unknown: true,
    });
}

/** Invite someone to help run a team. The invite is the grant — coaches only. */
export function inviteCoach(user, team, email) {
    const emailLower = (email || '').trim().toLowerCase();
    if (!emailLower) throw new Error('Enter an email address.');

    return setDoc(doc(db, 'invites', emailLower, 'from', team.id), {
        // A staff invite carries no roster slot; the rules reject one that does.
        playerId: null,
        role: 'coach',
        teamName: team.name,
        coachName: user.displayName || 'A coach',
        createdAt: serverTimestamp(),
        createdBy: user.uid,
    });
}

function cancelInvite(emailLower, teamId) {
    return deleteDoc(doc(db, 'invites', emailLower, 'from', teamId));
}

/**
 * Take someone off a team's staff.
 *
 * Only the coach who created the team may do this — the rules enforce it, so an
 * assistant cannot lock the head coach out of their own squad.
 */
export function removeCoach(team, uid) {
    const remaining = (team.coachUids || []).filter((id) => id !== uid);
    if (!remaining.length) {
        throw new Error('A team has to keep at least one coach.');
    }
    return updateDoc(doc(db, 'teams', team.id), { coachUids: remaining });
}

// ---------------------------------------------------------------- roster

export async function listPlayers(teamId) {
    const snap = await getDocs(collection(db, 'teams', teamId, 'players'));
    return snap.docs
        .map((d) => ({ id: d.id, ...d.data() }))
        .sort((a, b) => (a.jerseyNumber ?? 999) - (b.jerseyNumber ?? 999));
}

export async function addPlayer(teamId, { name, jerseyNumber, email, position }) {
    const ref = doc(collection(db, 'teams', teamId, 'players'));
    await setDoc(ref, {
        name,
        jerseyNumber: jerseyNumber ?? null,
        emailLower: (email || '').toLowerCase(),
        // Null rather than a default. A squad list that arrives with everyone
        // pre-marked as a midfielder is a page of claims nobody made, and the
        // table reads them as a coach's answer.
        position: positionOf(position),
        linkedUid: null,
        active: true,
        createdAt: serverTimestamp(),
    });
    return ref.id;
}

/**
 * Which line of the team this player is in, or null for unset.
 *
 * Nothing is recomputed when it changes: a position is not an input to any
 * figure, it is a heading over one. That is the whole reason it can be edited
 * freely months after a match without any published report going stale.
 */
export function setPlayerPosition(teamId, playerId, position) {
    return updateDoc(doc(db, 'teams', teamId, 'players', playerId), {
        position: positionOf(position),
    });
}

/**
 * Take a player off the squad list, keeping everything they did.
 *
 * They have left the team, not the record. Their match reports stay, because a
 * report is an account of a match that happened and deleting it would change
 * the team's own results — and the log the minutes are counted from names
 * nobody, so removing them from it would take time off whoever they replaced.
 *
 * A flag rather than a deletion, so it can be undone by a coach who pressed the
 * wrong row. `active` has existed on every player document since the first one
 * was written and until now nothing read it.
 */
export function setPlayerActive(teamId, playerId, active) {
    return updateDoc(doc(db, 'teams', teamId, 'players', playerId), { active });
}

/**
 * Everywhere this student's name currently is, found by reading rather than
 * assumed from what ought to exist.
 *
 * A coach is about to be asked to confirm something irreversible, and a
 * confirmation quoting a number nobody checked is worse than one quoting none.
 * Reads are per match and there are a few dozen in a season, so this is cheap
 * enough to do on the press rather than kept as a running total that could be
 * wrong in exactly the situation it matters.
 */
export async function playerFootprint(teamId, playerId) {
    const [matches, player] = await Promise.all([
        listMatches(teamId),
        getDoc(doc(db, 'teams', teamId, 'players', playerId)).catch(() => null),
    ]);
    const email = player?.exists() ? (player.data().emailLower || '') : '';

    const found = await Promise.all(matches.map(async (match) => {
        const [roster, report, mapping] = await Promise.all([
            getDoc(doc(db, 'teams', teamId, 'matches', match.id, 'roster', playerId))
                .catch(() => null),
            getDoc(doc(db, 'teams', teamId, 'matches', match.id, 'playerReports', playerId))
                .catch(() => null),
            getDoc(doc(db, 'teams', teamId, 'matches', match.id, 'cvMapping', 'players'))
                .catch(() => null),
        ]);
        const byCluster = mapping?.exists() ? (mapping.data().byCluster || {}) : {};
        return {
            id: match.id,
            label: match.opponentName || 'a match',
            hasRoster: Boolean(roster?.exists()),
            hasReport: Boolean(report?.exists()),
            clusters: Object.values(byCluster).filter((id) => id === playerId).length,
        };
    }));

    // An invitation cannot be checked for, only removed. The rules let the
    // invitee read their own invite and nobody else — `emailKey == email()` —
    // which is what stops a coach account from enumerating students' addresses,
    // and is a good rule to keep. So this reports whether there is an address
    // that *would* have one, and the erase deletes blind; deleting a document
    // that is not there costs nothing and tells no one anything.
    return { matches: found, hasInvite: Boolean(email) };
}

/**
 * Delete everything that names this student, everywhere.
 *
 * For the case a guardian asks, which is the case the whole consent
 * conversation is about. Irreversible on purpose: a soft-deleted erasure is not
 * an erasure.
 *
 * One batch per match rather than one for the season. Firestore caps a batch at
 * 500 writes and a season is well inside that, but a partial failure halfway
 * through a single giant batch would leave a state nobody could describe;
 * per-match, a failure leaves whole matches done and whole matches not, which
 * is a state the coach can be told about and this can be re-run against.
 *
 * The squad document goes last. It is the only place the coach can find this
 * player again, so deleting it first would strand anything that failed after.
 */
export async function erasePlayer(user, teamId, playerId, footprint = null) {
    const found = footprint || await playerFootprint(teamId, playerId);
    const player = await getDoc(doc(db, 'teams', teamId, 'players', playerId))
        .catch(() => null);
    const email = player?.exists() ? (player.data().emailLower || '') : '';

    for (const match of found.matches) {
        const batch = writeBatch(db);
        if (match.hasRoster) {
            batch.delete(doc(db, 'teams', teamId, 'matches', match.id, 'roster', playerId));
        }
        if (match.hasReport) {
            batch.delete(
                doc(db, 'teams', teamId, 'matches', match.id, 'playerReports', playerId),
            );
        }
        if (match.clusters) {
            // Rewritten rather than deleted: the document maps every tracked
            // figure in the match, and the other players' mappings are somebody
            // else's work to redo.
            const ref = doc(db, 'teams', teamId, 'matches', match.id, 'cvMapping', 'players');
            const snap = await getDoc(ref).catch(() => null);
            if (snap?.exists()) {
                // A whole-document write, deliberately not `{ merge: true }`.
                // Firestore merges a map field key by key, so merging a
                // *smaller* `byCluster` leaves every removed key exactly where
                // it was — the erase would appear to work and the figures would
                // still point at the student. tests/flow.test.js caught this;
                // the rules cap the document at these three fields, so replacing
                // it whole cannot drop anything else.
                batch.set(ref, {
                    byCluster: mappingWithout(snap.data().byCluster, playerId),
                    updatedAt: serverTimestamp(),
                    updatedBy: user.uid,
                });
            }
        }
        await batch.commit();
    }

    // Read it all back before saying it worked.
    //
    // Everything above is a write that can half-happen: a batch per match, a
    // match list that came back short, a connection that dropped between two of
    // them. For an ordinary feature that is what retries are for; for this one
    // the failure mode is telling a coach a student's data is gone when it is
    // not, and they have no reason to ever check again. So the claim is
    // verified rather than assumed, and a leftover is an error rather than a
    // silence.
    const left = await playerFootprint(teamId, playerId);
    const missed = left.matches.filter((m) => m.hasRoster || m.hasReport || m.clusters);
    if (missed.length) {
        // Not "nothing was deleted" — plenty was. What is true is that it did
        // not finish, that the squad entry is still there so this can be run
        // again, and that until it is the coach should not tell anyone the data
        // is gone.
        throw new Error(
            `${missed.length} of their matches still hold their details, so they `
            + 'have not been erased. The rest was cleared and they are still on '
            + 'the roster — run this again.'
        );
    }

    // Their address, which lives nowhere else once the squad document is gone.
    if (email) await cancelInvite(email, teamId).catch(() => {});

    await deleteDoc(doc(db, 'teams', teamId, 'players', playerId));
}

/** An invite is a pointer; the claim itself re-verifies against the roster. */
export async function invitePlayer(user, team, player) {
    const email = (player.emailLower || '').toLowerCase();
    if (!email) throw new Error('That player has no email address on file.');

    await setDoc(doc(db, 'invites', email, 'from', team.id), {
        playerId: player.id,
        teamName: team.name,
        coachName: user.displayName || 'Your coach',
        createdAt: serverTimestamp(),
        createdBy: user.uid,
    });
}

// ---------------------------------------------------------------- matches

export async function listMatches(teamId) {
    const snap = await getDocs(collection(db, 'teams', teamId, 'matches'));
    return snap.docs
        .map((d) => ({ id: d.id, ...d.data() }))
        .sort((a, b) => (b.date || '').localeCompare(a.date || ''));
}

export async function getMatch(teamId, matchId) {
    const snap = await getDoc(doc(db, 'teams', teamId, 'matches', matchId));
    return snap.exists() ? { id: snap.id, ...snap.data() } : null;
}

export async function createMatch(user, teamId, { opponentName, date }) {
    const ref = doc(collection(db, 'teams', teamId, 'matches'));
    await setDoc(ref, {
        opponentName,
        date,
        status: 'scheduled',
        finalized: false,
        scoreUs: 0,
        scoreThem: 0,
        createdAt: serverTimestamp(),
        createdBy: user.uid,
    });
    return ref.id;
}

export function updateMatch(teamId, matchId, patch) {
    return updateDoc(doc(db, 'teams', teamId, 'matches', matchId), patch);
}

/** Deletes per batch while a match is taken apart. Firestore stops at 500. */
const MATCH_BATCH = 400;

/**
 * The pipeline's documents can be near Firestore's 1 MiB each, with thousands of
 * index entries, and a batch has a size limit too. They go a few at a time.
 */
const LARGE_BATCH = 5;
const LARGE = ['cvStats', 'cvViewer', 'cvPano'];

/**
 * What is stored under one match, in the order it is safe to remove it, as
 * `{ name, ids }` groups of document ids.
 *
 * Firestore deletes none of a match's children with it. The order is the point:
 *
 *   1. what the pipeline wrote (`cvStats`, which holds the `heatmaps-<hash>-<n>`
 *      documents, `cvViewer`, `cvPano`, and the run's `cvRun/progress`). These
 *      first because they are the ones older rules refuse, so a site on those
 *      stops with nothing removed, not after the coach's own work is gone;
 *   2. the player reports, the only copy a player can read;
 *   3. what coaches made: the links, the review, the pins, the run request;
 *   4. the roster and the log;
 *
 * and the match document itself last, by `deleteMatch`, because it is the only
 * thing the coach can press delete on again.
 *
 * Read from the server, never the tablet's cache: a cached list can be short,
 * and what it left out would stay behind for good.
 */
/** How long one read or write may go unanswered before a delete gives up. */
const STALL_MS = 20000;

/**
 * `promise`, or an error after STALL_MS: with no signal a write is only queued,
 * and its promise does not settle. A late answer is ignored; the write may still
 * land, which a second go finds already done.
 */
function answered(promise) {
    return new Promise((resolve, reject) => {
        const timer = setTimeout(
            () => reject(Object.assign(new Error('No answer.'), { code: 'stalled' })), STALL_MS
        );
        promise.then(resolve, reject).finally(() => clearTimeout(timer));
    });
}

async function matchRecords(teamId, matchId) {
    const names = [
        'cvStats', 'cvViewer', 'cvPano', 'cvRun', 'playerReports',
        'cvMapping', 'cvReview', 'cvPins', 'roster', 'log',
    ];
    const groups = await Promise.all(names.map(async (name) => ({
        name,
        ids: (await answered(getDocsFromServer(
            collection(db, 'teams', teamId, 'matches', matchId, name)
        ))).docs.map((d) => d.id),
    })));
    return groups.filter((g) => g.ids.length);
}

/**
 * Delete a match and everything that belongs only to it.
 *
 * Nothing of a player's is touched except the report copied from this match:
 * the squad entry, their invite and their other matches stay. The footage is a
 * link on the match document, so the video itself stays where it is hosted.
 *
 * Group by group in batches, the match document last. A failure part way leaves
 * the match in the list with fewer children, and calling this again finishes
 * the job. The children are read back before the match goes. The error thrown
 * says, as `partial`, whether this attempt removed anything.
 *
 * Needs `firestore.rules` that let a coach delete the pipeline's own documents.
 * Under earlier rules it is refused before anything is removed.
 */
export async function deleteMatch(teamId, matchId) {
    const base = ['teams', teamId, 'matches', matchId];
    let removed = 0;
    let sent = false;

    const remove = async (groups) => {
        for (const { name, ids } of groups) {
            const size = LARGE.includes(name) ? LARGE_BATCH : MATCH_BATCH;
            for (let at = 0; at < ids.length; at += size) {
                const batch = writeBatch(db);
                const some = ids.slice(at, at + size);
                for (const id of some) batch.delete(doc(db, ...base, name, id));
                sent = true;
                await answered(batch.commit());
                removed += some.length;
            }
        }
    };

    try {
        await remove(await matchRecords(teamId, matchId));
        const left = await matchRecords(teamId, matchId);
        if (left.length) {
            const n = left.reduce((total, g) => total + g.ids.length, 0);
            throw Object.assign(
                new Error(`${n} records of this match are still there.`),
                { code: 'left-behind' },
            );
        }
        sent = true;
        await answered(deleteDoc(doc(db, ...base)));
    } catch (err) {
        let message = 'Check the connection and try again.';
        if (err?.code === 'permission-denied') {
            message = 'The database refused it. The site\'s rules may be out of date: '
                + 'ask whoever runs PitchIQ.';
        } else if (err?.code === 'left-behind') {
            message = `${err.message} Try again.`;
        }
        // A write that was sent and never answered may or may not have landed.
        const partial = removed > 0 || (err?.code === 'stalled' && sent);
        throw Object.assign(new Error(message), { partial });
    }

    // A tablet's tap can land between the read-back and the match going. The
    // rules refuse any after that, so one more pass is enough. The match is
    // gone whether or not this works.
    await matchRecords(teamId, matchId).then(remove).catch(() => {});
}

/**
 * Call `onGone` once the server says this match has been deleted. The cache
 * saying it does not know the match is not that.
 */
export function watchMatch(teamId, matchId, onGone) {
    return onSnapshot(
        doc(db, 'teams', teamId, 'matches', matchId),
        { includeMetadataChanges: true },
        (snap) => {
            if (!snap.exists() && !snap.metadata.fromCache) onGone();
        },
        () => { /* The writes themselves are still refused by the rules. */ },
    );
}

// ---------------------------------------------------------------- match roster

/**
 * Write the starting eleven, or correct one already written.
 *
 * `existing` is the roster as it stands, and passing it is what makes the
 * second call legal rather than rejected. `firestore.rules` guards these
 * documents with an optimistic lock — an update must carry
 * `version == resource.data.version + 1` — so the create-shaped write this
 * used to send every time was accepted exactly once per match and refused
 * silently on any correction. Nothing surfaced that, because until the picker
 * could be reached a second time nobody ever sent a second one.
 *
 * Corrections go through `update` rather than `set` for the same reason: the
 * update rule admits only `isStarter`, `isActive`, `stints` and `version` as
 * changed keys, so rewriting the name and the shirt number alongside them
 * would fail the moment either had been edited since the lineup was saved.
 */
export async function setLineup(teamId, matchId, players, starterIds, existing = []) {
    const versions = new Map(existing.map((entry) => [entry.id, entry.version]));
    const batch = writeBatch(db);
    for (const player of players) {
        const isStarter = starterIds.includes(player.id);
        const ref = doc(
            db, 'teams', teamId, 'matches', matchId, 'roster', player.id
        );
        const picked = {
            isStarter,
            isActive: isStarter,
            stints: isStarter ? [{ inS: 0, outS: null }] : [],
        };
        const was = versions.get(player.id);

        if (was === undefined) {
            batch.set(ref, {
                playerName: player.name,
                jerseyNumber: player.jerseyNumber ?? null,
                ...picked,
                version: 0,
            });
        } else {
            batch.update(ref, { ...picked, version: was + 1 });
        }
    }
    await batch.commit();
}

export async function listMatchRoster(teamId, matchId) {
    const snap = await getDocs(
        collection(db, 'teams', teamId, 'matches', matchId, 'roster')
    );
    return snap.docs
        .map((d) => ({ id: d.id, ...d.data() }))
        .sort((a, b) => (a.jerseyNumber ?? 999) - (b.jerseyNumber ?? 999));
}

// ---------------------------------------------------------------- match log

/**
 * Log entry IDs are {deviceId}_{seq}, which makes undo a direct reference
 * rather than a query — so it works offline and can't race another tagger.
 */
export function logId(deviceId, seq) {
    return `${deviceId}_${String(seq).padStart(6, '0')}`;
}

/**
 * The fields every log entry carries, whatever kind it is.
 *
 * Three of them have no reader anywhere, and each stays for its own reason.
 *
 * `source` is required by `firestore.rules` — a missing one fails the create —
 * and the rule admits two values this file never writes, `cv_candidate` and
 * `reviewer_confirmed`. It is the field that will tell a tapped event from a
 * proposed one on the day the pipeline is allowed to append to this log, and
 * writing it now means the entries from before that day still answer the
 * question.
 *
 * `detail` is the seat for structured extras the rules already size-limit; no
 * caller passes one today, so it is null on every entry ever written.
 *
 * `tappedAt` is the only record of when the tap happened rather than when the
 * write landed. `createdAt` is a server timestamp, so a write the SDK queued
 * while the tablet was off the network is stamped minutes after the moment it
 * describes, and nothing else on the entry could tell you that.
 */
function baseEntry(user, deviceId, seq) {
    return {
        playerId: null,
        assistPlayerId: null,
        cardColor: null,
        subOutId: null,
        subInId: null,
        detail: null,
        source: 'live_tag',
        seq,
        deviceId,
        revert: null,
        tappedAt: Date.now(),
        createdAt: serverTimestamp(),
        createdBy: user.uid,
    };
}

export function writeEvent(user, teamId, matchId, {
    deviceId, seq, type, matchClockS, side,
    playerId, assistPlayerId, cardColor, detail,
}) {
    return setDoc(
        doc(db, 'teams', teamId, 'matches', matchId, 'log', logId(deviceId, seq)),
        {
            ...baseEntry(user, deviceId, seq),
            kind: 'event',
            type,
            matchClockS,
            side: side ?? null,
            playerId: playerId ?? null,
            // Only ever set on the events that can carry them; the rules
            // enforce the same constraint server-side.
            assistPlayerId: type === 'goal' ? (assistPlayerId ?? null) : null,
            cardColor: type === 'card' ? (cardColor ?? null) : null,
            detail: detail ?? null,
        }
    );
}

export async function writePeriod(user, teamId, matchId, { deviceId, seq, period, matchClockS, prevStatus }) {
    const batch = writeBatch(db);

    batch.set(
        doc(db, 'teams', teamId, 'matches', matchId, 'log', logId(deviceId, seq)),
        {
            ...baseEntry(user, deviceId, seq),
            kind: 'period',
            type: period,
            matchClockS,
            side: null,
            // Storing the inverse means undo is a field read rather than a
            // second query to re-derive what the previous state was.
            revert: { prevStatus },
        }
    );

    // The clock stops at the break and restarts from the same second, so this
    // one reading is both the end of the first half and the start of the
    // second. It is written onto the match because that is where every reader
    // of the footage looks: without it nothing outside the tag log can tell a
    // second-half video position from a first-half one, and the offset alone
    // puts every second-half moment out by the length of the interval. See
    // `matchClockMap` in report.js.
    const patch = { status: PERIOD_STATUS[period] };
    if (period === 'halftime') patch.halfTimeClockS = matchClockS;

    batch.update(doc(db, 'teams', teamId, 'matches', matchId), patch);

    await batch.commit();
}

/**
 * A substitution touches three documents. runTransaction would be the obvious
 * tool but it fails outright when offline, which is exactly match-day
 * conditions. A writeBatch queues and replays offline; the `version` field,
 * checked in the rules as version + 1, supplies the compare-and-swap that the
 * batch alone doesn't — a conflicting concurrent write is rejected at sync time
 * instead of silently clobbering.
 */
export async function writeSubstitution(user, teamId, matchId, { deviceId, seq, outEntry, inEntry, matchClockS }) {
    if (!outEntry.isActive) throw new Error('That player is not on the field.');
    if (inEntry.isActive) throw new Error('That player is already on the field.');

    const outStints = (outEntry.stints || []).map((s) => ({ ...s }));
    if (outStints.length && outStints[outStints.length - 1].outS === null) {
        outStints[outStints.length - 1].outS = matchClockS;
    }

    const inStints = [...(inEntry.stints || []), { inS: matchClockS, outS: null }];

    const batch = writeBatch(db);
    const rosterPath = (id) =>
        doc(db, 'teams', teamId, 'matches', matchId, 'roster', id);

    batch.update(rosterPath(outEntry.id), {
        isActive: false,
        stints: outStints,
        version: (outEntry.version ?? 0) + 1,
    });

    batch.update(rosterPath(inEntry.id), {
        isActive: true,
        stints: inStints,
        version: (inEntry.version ?? 0) + 1,
    });

    batch.set(
        doc(db, 'teams', teamId, 'matches', matchId, 'log', logId(deviceId, seq)),
        {
            ...baseEntry(user, deviceId, seq),
            kind: 'sub',
            type: 'sub',
            matchClockS,
            side: 'us',
            subOutId: outEntry.id,
            subInId: inEntry.id,
            // Capture the exact prior state. Re-deriving it later is how the old
            // SQL implementation lost a player's earlier stint on re-entry.
            revert: {
                out: {
                    id: outEntry.id,
                    isActive: outEntry.isActive,
                    stints: outEntry.stints || [],
                    version: outEntry.version ?? 0,
                },
                in: {
                    id: inEntry.id,
                    isActive: inEntry.isActive,
                    stints: inEntry.stints || [],
                    version: inEntry.version ?? 0,
                },
            },
        }
    );

    await batch.commit();
}

/** Undo by direct reference — no query, so it works offline. */
export async function undoEntry(teamId, matchId, entry) {
    const batch = writeBatch(db);
    const entryRef = doc(db, 'teams', teamId, 'matches', matchId, 'log', entry.id);

    if (entry.kind === 'sub' && entry.revert) {
        for (const side of ['out', 'in']) {
            const prior = entry.revert[side];
            if (!prior) continue;
            batch.update(
                doc(db, 'teams', teamId, 'matches', matchId, 'roster', prior.id),
                {
                    isActive: prior.isActive,
                    stints: prior.stints,
                    version: prior.version + 2, // +1 for the sub, +1 for this undo
                }
            );
        }
    }

    if (entry.kind === 'period' && entry.revert?.prevStatus) {
        const patch = { status: entry.revert.prevStatus };
        // Undoing the half-time tap has to take the clock reading with it. Left
        // behind, it would anchor the second half to a break that the log no
        // longer says happened, and every second-half timestamp would be
        // converted against it.
        if (entry.type === 'halftime') patch.halfTimeClockS = null;
        batch.update(doc(db, 'teams', teamId, 'matches', matchId), patch);
    }

    batch.delete(entryRef);
    await batch.commit();
}

export async function listLog(teamId, matchId) {
    const snap = await getDocs(
        collection(db, 'teams', teamId, 'matches', matchId, 'log')
    );
    // Ordered by match clock, never createdAt: serverTimestamp() reads as null
    // locally until the write is acknowledged and then resolves to sync time,
    // not tap time — so it misorders exactly when offline.
    return snap.docs
        .map((d) => ({ id: d.id, ...d.data() }))
        .sort((a, b) => a.matchClockS - b.matchClockS);
}

/**
 * Watch how much of the log is still only on this tablet.
 *
 * `includeMetadataChanges` is the whole point of this listener. Without it a
 * snapshot only fires when the *data* changes, so the moment that matters most
 * — a queued write finally being acknowledged, which changes no field on any
 * document — never arrives, and the indicator would sit on "waiting" until
 * somebody tapped something else.
 *
 * `hasPendingWrites` is per document and exact: it is false once the server has
 * acknowledged that write. `fromCache` is per snapshot and says the read never
 * reached the server at all, which is the honest replacement for
 * `navigator.onLine` — a link is not a reachable server, and a school field
 * with a captive portal has the first without the second.
 *
 * Returns the unsubscribe function. One listener over a collection that holds
 * around two hundred entries by full time, and the page already read the whole
 * thing twice.
 *
 * `entries` is the log itself, and it costs nothing. Every document was already
 * downloaded, parsed and handed to this callback — the counts above are
 * computed from it and then it was dropped on the floor, so anything on screen
 * that wanted to show what had been tagged had to either fetch the collection
 * again or keep its own running total by hand. Both are worse. A second fetch
 * is a network round trip on a touchline; a hand-kept total drifts, because it
 * only ever sees this tablet’s own taps and cannot see a write the server
 * later refused. Passing the documents through means the screen is a view of
 * the record rather than a guess about it, and Firestore’s local cache
 * carries a tap into the snapshot immediately, so it is still instant offline.
 *
 * Undo deletes the document, so an undone tag leaves here on its own.
 */
export function watchSync(teamId, matchId, onChange) {
    return onSnapshot(
        collection(db, 'teams', teamId, 'matches', matchId, 'log'),
        { includeMetadataChanges: true },
        (snap) => onChange({
            pending: snap.docs.filter((d) => d.metadata.hasPendingWrites).length,
            fromCache: snap.metadata.fromCache,
            total: snap.size,
            entries: snap.docs.map((d) => ({ id: d.id, ...d.data() })),
        }),
        // A listener that dies takes the indicator's meaning with it, and a
        // stuck "Saved" is worse than no indicator. Report it as disconnected,
        // which is the pessimistic answer and the safe one.
        //
        // `entries` is deliberately absent rather than empty: the listener
        // failing says nothing about what was tagged, and an empty log would
        // wipe a screen full of true counts. Callers keep what they had.
        () => onChange({ pending: 0, fromCache: true, total: 0 }),
    );
}

// ---------------------------------------------------------------- stats

/** Aggregate a match log client-side. ~200 entries, so this is cheap. */
export function aggregateMatch(log, roster) {
    const counts = { us: {}, them: {} };
    for (const type of EVENT_TYPES) {
        counts.us[type] = 0;
        counts.them[type] = 0;
    }

    let subs = 0;
    for (const entry of log) {
        if (entry.kind === 'sub') { subs += 1; continue; }
        if (entry.kind !== 'event') continue;
        const side = entry.side === 'them' ? 'them' : 'us';
        if (entry.type in counts[side]) counts[side][entry.type] += 1;
    }

    // Null when nothing in the log can date a whistle, which is an ordinary
    // state and not an error: a lineup is set hours before kick-off, so a match
    // that was filmed and never tagged has a full roster of open stints and an
    // empty log. `matchEndSource` travels with it because a tagged whistle and
    // a whistle inferred from the last tap are different facts.
    const { matchEndS, source: matchEndSource } = whistleFrom(log);

    const isOurs = (e) => e.side !== 'them';

    const players = roster.map((entry) => ({
        ...entry,
        minutesPlayed: minutesFrom(entry.stints, matchEndS),
        goals: log.filter(
            (e) => e.kind === 'event' && e.type === 'goal'
                && isOurs(e) && e.playerId === entry.id
        ).length,
        assists: log.filter(
            (e) => e.kind === 'event' && e.type === 'goal'
                && isOurs(e) && e.assistPlayerId === entry.id
        ).length,
        yellowCards: log.filter(
            (e) => e.kind === 'event' && e.type === 'card' && e.playerId === entry.id
                && (e.cardColor === 'yellow' || e.cardColor === 'second_yellow')
        ).length,
        redCards: log.filter(
            (e) => e.kind === 'event' && e.type === 'card' && e.playerId === entry.id
                && e.cardColor === 'red'
        ).length,
        fouls: log.filter(
            (e) => e.kind === 'event' && e.type === 'foul' && e.playerId === entry.id
        ).length,
    }));

    return { counts, subs, matchEndS, matchEndSource, players };
}

// ---------------------------------------------------------------- reports

/**
 * Written at finalize. These documents exist because Firestore evaluates a list
 * rule against the query rather than per document — there is no way to let a
 * player read only their own row out of the shared match data, so the coach
 * publishes a per-player document instead.
 *
 * `extra` carries what only some reports need: the log, roster and counts for
 * the timeline and the scoreline, and the cv* inputs that reach a player only
 * through a mapping a coach confirmed.
 */
/**
 * Where the halves are in the video, for a player's copy of the match, so their page names a
 * moment by the same half the coach's does. Nothing when the report does not say.
 */
function videoHalvesField(match) {
    const halves = videoHalvesOf(match);
    if (!halves) return {};
    return { videoHalves: halves.map(([a, b]) => ({ start_s: a, end_s: b })) };
}

export async function publishReports({ teamId, matchId, match, team, players, score, extra = {} }) {
    const batch = writeBatch(db);

    // Video stats reach a player only through a mapping a coach confirmed.
    // Without one this is empty and no cv* field is written at all — an
    // unconfirmed cluster is a guess about identity, and a guess with a name
    // attached is the one thing that would make these numbers untrustworthy.
    const cvByPlayer = cvStatsByPlayer(extra.cvTracks, extra.cvMapping, {
        events: extra.cvEvents,
        review: extra.cvReview,
        clusters: extra.cvClusters,
    });

    // What each player's video figures were measured over. The roster is the
    // only thing that knows this — Python never sees the sub log — so the join
    // happens here, at the one point where the stints, the processed window and
    // the tracked minutes are all in the same scope.
    const coverageContext = {
        window: extra.cvWindow,
        clock: clockFromMatch(match),
        matchEndS: extra.matchEndS ?? null,
        // The length of the footage the report covers; null when the report does not hold it.
        lengthS: extra.matchLengthS ?? null,
    };
    // A tag log gives the score. With none, the score the match already holds stays as it is,
    // and the counts of `score` (all nought) are never written over it.
    const tagged = hasTagLog(extra.log, match);
    const context = {
        matchId, match, team, tagged,
        score: tagged ? score : matchScore(match),
        log: extra.log || [],
        roster: extra.roster || [],
        counts: extra.counts || null,
        cvByPlayer,
        coverageContext,
        cvShotRows: extra.cvShotRows || null,
        matchStatBar: extra.matchStatBar || null,
    };

    for (const player of players) {
        const rosterDoc = await getDoc(
            doc(db, 'teams', teamId, 'players', player.id)
        ).catch(() => null);
        const linkedUid = rosterDoc?.exists() ? rosterDoc.data().linkedUid : null;

        batch.set(
            doc(db, 'teams', teamId, 'matches', matchId, 'playerReports', player.id),
            // The report's own pair, where it has one, lands on top of the deletes.
            { ...seenPairDeletes(), ...playerReportDoc(player, linkedUid, context) },
            // Merged, not overwritten. `pitchiq/publish_to_firestore.py` fills in the heatmap,
            // the shot map's attacking end and the calibration error *after*
            // this document is created — a plain set() deleted all of them
            // every time a coach re-published, and nothing noticed because
            // nothing here reads them back. cvReportFields nulls every video
            // field explicitly when a player has no mapping, which is what the
            // overwrite used to do for free.
            { merge: true },
        );
    }

    // Store the score on the match itself so the dashboard can show a season
    // record without re-reading every match's full event log. Untagged, the stored score is
    // not touched. The rules want both numbers on a published match, so a document that has
    // none gets the 0-0 every match is set up with, which the pages read as no score.
    const result = { finalized: true };
    if (tagged) {
        result.scoreUs = score?.us ?? 0;
        result.scoreThem = score?.them ?? 0;
    } else if (!Number.isInteger(match.scoreUs) || !Number.isInteger(match.scoreThem)) {
        result.scoreUs = 0;
        result.scoreThem = 0;
    }
    batch.update(doc(db, 'teams', teamId, 'matches', matchId), result);
    await batch.commit();
    return result;
}

/**
 * The pair metres a minute is made from, as deletes. Only some reports have the pair, so
 * cvReportFields cannot null it: without this an earlier publish's pair would stay behind
 * the merge. The names are those of `seenPairFields` in report-player.js, spelled out so that
 * tests/test_write_seam.py can read what is written.
 */
function seenPairDeletes() {
    return {
        cvSeenDistanceM: deleteField(),
        cvSeenS: deleteField(),
    };
}

/**
 * The report document for one player, as `publishReports` writes it.
 *
 * `context` is the match-wide part every player's document shares: the match,
 * team and score, the log and roster their timeline is labelled from, and the
 * mapped cv figures with what they were measured over.
 */
function playerReportDoc(player, linkedUid, context) {
    const {
        matchId, match, team, score, tagged, log, roster, counts,
        cvByPlayer, coverageContext, cvShotRows, matchStatBar,
    } = context;
    return {
        linkedUid: linkedUid ?? null,
        published: true,
        playerName: player.playerName,
        jerseyNumber: player.jerseyNumber ?? null,
        // `minutesPlayed` stays a number because `firestore.rules`
        // requires one — `minutesPlayed is number && >= 0` — and every
        // report already published carries one. The boolean beside it
        // is what says whether the number is a measurement or a
        // stand-in, and it needed no rules change: this block has no
        // `hasOnly`, so it takes a new key as it is.
        //
        // Read as *true when absent* on the way back out, which is both
        // the old behaviour and the right default for every report
        // written before this field existed.
        minutesPlayed: player.minutesPlayed ?? 0,
        minutesKnown: player.minutesPlayed != null,
        goals: player.goals,
        assists: player.assists ?? 0,
        // No summed `cards` field, deliberately. One was written here
        // for a while and read by nothing, which was lucky: a yellow
        // and a red mean completely different things, so a total of
        // the two is a number with no meaning. See the rule this
        // breaks at shared/ui.js::cardChips.
        yellowCards: player.yellowCards ?? 0,
        redCards: player.redCards ?? 0,
        fouls: player.fouls ?? 0,
        stints: player.stints || [],
        matchDate: match.date || '',
        opponentName: match.opponentName || '',
        teamName: team.name || '',
        // So the player's own page wears the squad's colours.
        teamKit: team.kit ?? null,

        // Denormalized so a player can see the match they played in.
        // Their entire read surface is this one document — there is no
        // rules-only way to give them part of a collection — so
        // anything they should see has to be copied here at publish
        // time. See the collection-group note in firestore.rules.
        // Null is "not known", never 0-0. `tagged` is what says the counts above are
        // counts and not blanks: an entered score is no evidence of that.
        scoreUs: score?.us ?? null,
        scoreThem: score?.them ?? null,
        tagged,
        teamCounts: counts || null,
        timeline: playerTimeline(log, roster, player.id),
        matchId,
        videoUrl: match.videoUrl || null,
        ...videoHalvesField(match),
        // All three, because the player portal seeks this footage too
        // and one offset only reaches half-time. See `clockFromMatch`.
        videoOffsetS: match.videoOffsetS ?? null,
        secondHalfVideoS: match.secondHalfVideoS ?? null,
        halfTimeClockS: match.halfTimeClockS ?? null,

        ...cvReportFields(
            cvByPlayer[player.id],
            {
                ...trackedCoverage(
                    cvByPlayer[player.id]?.minutes_tracked,
                    player.stints,
                    coverageContext,
                ),
                matchS: coverageContext.lengthS,
            },
            // The coach's body-part tags, so a player's own shot map
            // and xG say what the coach's screen says.
            cvShotRows,
            matchStatBar,
        ),
    };
}

/** Season totals derived from finalized matches. */
/**
 * Push a changed video link onto reports that were already published.
 *
 * `publishReports` copies `videoUrl` onto every player's document, because a
 * player's entire read surface is that one document — there is no rules-only
 * way to let them see a field of the match. That copy is taken at publish time,
 * which means the very common order of events breaks it: publish the reports
 * after the match, upload the footage that evening, paste the link. Every
 * player's report keeps saying "no video for this match yet" until somebody
 * thinks to publish a second time, and nothing on the page suggests that.
 *
 * So saving a link fixes the copies too. Update, never create: a report exists
 * because a coach published the match, and inventing one here would put a
 * document in front of a player for a match whose reports were never finished.
 *
 * Returns how many were updated, so the coach is told a number rather than
 * being left to wonder whether it reached anyone.
 */
export async function pushVideoToReports(teamId, matchId, videoUrl, timing = {}) {
    const snap = await getDocs(
        collection(db, 'teams', teamId, 'matches', matchId, 'playerReports')
    );
    if (snap.empty) return 0;

    const batch = writeBatch(db);
    for (const report of snap.docs) {
        batch.update(report.ref, {
            videoUrl: videoUrl || null,
            // The whole clock, not just the kick-off. A player whose copy had
            // the offset but not the second anchor would seek every one of
            // their second-half touches into the interval — which looks like
            // the video being broken rather than like a number being unset.
            videoOffsetS: timing.videoOffsetS ?? null,
            secondHalfVideoS: timing.secondHalfVideoS ?? null,
            halfTimeClockS: timing.halfTimeClockS ?? null,
        });
    }
    await batch.commit();
    return snap.size;
}

export function seasonSummary(matches) {
    const played = matches.filter((m) => m.finalized);
    // A published match nobody scored is played, but has no result to count.
    const scores = played.map(matchScore).filter(Boolean);

    let won = 0, drawn = 0, lost = 0, scored = 0, conceded = 0;
    for (const { us, them } of scores) {
        scored += us;
        conceded += them;
        if (us > them) won += 1;
        else if (us < them) lost += 1;
        else drawn += 1;
    }

    return {
        played: played.length,
        upcoming: matches.length - played.length,
        unscored: played.length - scores.length,
        // With no score at all there is no record to show, not a record of noughts.
        won, drawn, lost,
        scored: scores.length || !played.length ? scored : null,
        conceded: scores.length || !played.length ? conceded : null,
        goalDifference: scores.length || !played.length ? scored - conceded : null,
        record: scores.length || !played.length ? `${won}-${drawn}-${lost}` : '—',
    };
}

/**
 * Every published report for one player, for the coach's own view.
 *
 * Deliberately not a collection-group query: the collection-group rule is
 * scoped to `linkedUid == request.auth.uid`, which is what keeps a player from
 * reading a teammate's row, and a coach is not the linkedUid on anyone's
 * report. Coaches read each report by path instead, which the per-match rule
 * does allow. That is one read per finalized match — trivial for a season.
 */
export async function playerSeason(teamId, matches, playerId) {
    const finalized = matches.filter((m) => m.finalized);

    const reports = await Promise.all(finalized.map(async (match) => {
        const snap = await getDoc(
            doc(db, 'teams', teamId, 'matches', match.id, 'playerReports', playerId)
        ).catch(() => null);
        return snap?.exists() ? { matchId: match.id, ...snap.data() } : null;
    }));

    return reports
        .filter(Boolean)
        .sort((a, b) => (b.matchDate || '').localeCompare(a.matchDate || ''));
}

// ---------------------------------------------------------------- CV stats

/**
 * What the video pipeline derived for a match, or null if it was never run.
 *
 * These documents are written by pitchiq/publish_to_firestore.py through the Admin SDK; the
 * security rules make them read-only to every client, so what comes back here
 * genuinely came from the pipeline rather than from somebody's browser.
 */
export async function readCvStats(teamId, matchId) {
    const base = ['teams', teamId, 'matches', matchId, 'cvStats'];
    const [summary, identity, thumbs] = await Promise.all([
        getDoc(doc(db, ...base, 'summary')),
        getDoc(doc(db, ...base, 'identity')),
        // A separate document so a coach can delete the pictures without
        // destroying a statistic, and absent whenever they have. See
        // THUMBS_DOC in pitchiq/publish_to_firestore.py for why they are kept apart at all.
        getDoc(doc(db, ...base, 'thumbs')).catch(() => null),
    ]);
    if (!summary.exists()) return null;

    const data = identity.exists() ? identity.data() : null;
    const heatmaps = await readHeatmapDocs(base, data);
    return {
        ...summary.data(),
        identity: data ? {
            ...data,
            clusters: withThumbs(data.clusters, thumbs),
            tracks: withHeatmaps(data.tracks, heatmaps),
        } : null,
    };
}

/**
 * The documents holding the track heatmaps, which the identity document names.
 *
 * Their own documents since a full game's put `identity` over Firestore's 1 MiB
 * (HEATMAP_DOC_PREFIX in pitchiq/publish_to_firestore.py). A part that fails to
 * load costs its players their heatmap, not the page.
 */
function readHeatmapDocs(base, identity) {
    return Promise.all((identity?.heatmapDocs || []).map(
        (id) => getDoc(doc(db, ...base, id)).catch(() => null),
    ));
}

/**
 * Put each track's heatmap back on its row, where cvStatsByPlayer expects it.
 *
 * The same `{cols, rows, values}` the row carried inline before the heatmaps
 * moved out, so nothing downstream knows they did. A row that still carries
 * one, from a run published before then, keeps it.
 */
function withHeatmaps(tracks, snaps) {
    const byCluster = {};
    for (const snap of snaps) {
        if (snap?.exists()) Object.assign(byCluster, snap.data().byCluster || {});
    }
    return (tracks || []).map((track) => {
        const found = byCluster[String(track.cluster_id)];
        return found && !track.heatmap ? { ...track, heatmap: found } : track;
    });
}

/**
 * The match viewer's index for a match, or null if the run never published one.
 *
 * A few KB: the halves, the kits and possession, plus how many chunks and moments there
 * are. The moments and the map's chunks are read only when a coach opens the viewer
 * (`readCvViewerDoc`). Written by publish_viewer in pitchiq/publish_to_firestore.py; the
 * rules allow reading by id and nothing else (firestore.rules, cvViewer).
 */
export async function readCvViewer(teamId, matchId) {
    const snap = await getDoc(doc(db, 'teams', teamId, 'matches', matchId, 'cvViewer', 'index'));
    return snap.exists() ? snap.data() : null;
}

/** One of the viewer's other documents, by id: `moments`, or a chunk the index names. */
export async function readCvViewerDoc(teamId, matchId, id) {
    const snap = await getDoc(doc(db, 'teams', teamId, 'matches', matchId, 'cvViewer', id));
    if (!snap.exists()) throw new Error(`The viewer's ${id} is missing; the run may still be publishing.`);
    return snap.data();
}

/**
 * Put each figure's picture back on its cluster, where the picker expects it.
 *
 * Rejoined here rather than at the point of use so that nothing downstream has
 * to know the pictures live somewhere else — the picker asks a cluster what it
 * looks like, exactly as it did when the crop was stored inline.
 *
 * A missing document, a missing entry and a deleted set all produce the same
 * thing: a cluster with no `thumb`, which the picker already draws as "no clear
 * view". A figure the tracker never saw cleanly and one whose picture has been
 * removed are both figures you cannot look at, and neither is a fault.
 */
function withThumbs(clusters, snap) {
    const byCluster = snap?.exists() ? (snap.data().byCluster || {}) : {};
    return (clusters || []).map((cluster) => {
        const found = byCluster[String(cluster.cluster_id)];
        return found
            ? { ...cluster, thumb: found.thumb, thumb_height_px: found.thumb_height_px }
            : cluster;
    });
}

/**
 * Delete every cropped picture from this match.
 *
 * The pictures are cut out of the footage so a coach can look at a tracked
 * figure and say which of their players it is. Once that mapping is done they
 * have no further job, and what remains is photographs of children in a
 * database. This is the control that lets somebody act on that.
 *
 * Deleting the document rather than emptying it: an empty `byCluster` and no
 * document read identically to `withThumbs`, and a delete is the one operation
 * the rules grant a client on `cvStats`. Nothing else in the match is touched —
 * the clusters, the per-track stats and the coach's mapping all live in
 * `identity`, which is why the pictures were moved out of it.
 */
export function clearThumbs(teamId, matchId) {
    return deleteDoc(doc(db, 'teams', teamId, 'matches', matchId, 'cvStats', 'thumbs'));
}

/**
 * How much to trust a video-derived figure: 'high', 'medium' or 'low'.
 *
 * Three bands rather than a number, because the uncertainty here is not
 * calibrated well enough to justify one. What each band means is "how much of
 * the thing this stat is built from did we actually see":
 *
 *   - possession and touch counts rest on finding the ball, so they are graded
 *     on ball coverage and on how often a clear holder was identifiable;
 *   - passes, tackles and the rest rest on the touch detector, so they are
 *     graded on its confidence spread;
 *   - anything per-player additionally rests on fragmented tracks having been
 *     merged and confirmed, which caps it at 'low' until a human has done that.
 *
 * The floors match the pipeline's own: 25% clear-holder is where pitchiq/pipeline.py
 * stops believing possession at all.
 */
export function cvConfidence(quality = {}, kind = 'team', mappingConfirmed = false) {
    if (!quality) return 'low';

    // The share of frames the ball was actually *seen* in, never the share it
    // has a position for. Positions between sightings are a straight line
    // drawn through a gap, and grading on those would let a run that barely
    // saw the ball score as well as one that watched it throughout.
    const coverage = quality.ball_seen_share ?? quality.ballSeenShare ?? 0;
    const holder = quality.clear_holder_share ?? quality.clearHolderShare ?? 0;
    const touchP50 = quality.touch_confidence_p50 ?? quality.touchConfidenceP50 ?? 0;

    if (kind === 'player' && !mappingConfirmed) return 'low';

    if (kind === 'possession') {
        if (coverage >= 0.75 && holder >= 0.5) return 'high';
        if (coverage >= 0.5 && holder >= 0.25) return 'medium';
        return 'low';
    }

    // Event-derived. The touch detector is the floor under all of it.
    if (coverage >= 0.75 && touchP50 >= 0.6) return 'high';
    if (coverage >= 0.5 && touchP50 >= 0.4) return 'medium';
    return 'low';
}

/**
 * Which tracked figure a coach has said is which player.
 *
 * Its own document, separate from cvStats, because that collection is
 * pipeline-authored and read-only to clients. This one is a human's judgement,
 * and keeping the two apart means a coach correcting an identity can never be
 * mistaken for the pipeline having measured something.
 */
export async function readCvMapping(teamId, matchId) {
    const snap = await getDoc(
        doc(db, 'teams', teamId, 'matches', matchId, 'cvMapping', 'players')
    ).catch(() => null);
    return snap?.exists() ? (snap.data().byCluster || {}) : {};
}

/**
 * The links as they are stored right now, from the server, and an error when they cannot be
 * read. `readCvMapping` answers {} for a failed read, which is right for opening a page but would
 * wipe a coach's screen if it were used to put it back after a refused save.
 */
export async function readStoredCvMapping(teamId, matchId) {
    const snap = await getDoc(
        doc(db, 'teams', teamId, 'matches', matchId, 'cvMapping', 'players')
    );
    return snap?.exists() ? (snap.data().byCluster || {}) : {};
}

export function saveCvMapping(user, teamId, matchId, byCluster) {
    // Unassigned clusters are dropped rather than stored as null, so the
    // document stays a plain "these are the ones we know" rather than a list
    // of every figure the tracker ever produced.
    const cleaned = Object.fromEntries(
        Object.entries(byCluster || {}).filter(([, playerId]) => Boolean(playerId))
    );
    return setDoc(
        doc(db, 'teams', teamId, 'matches', matchId, 'cvMapping', 'players'),
        { byCluster: cleaned, updatedAt: serverTimestamp(), updatedBy: user.uid },
    );
}

/**
 * Which team's shirts are the coach's, as the coach said: 'team_a', 'team_b' or null.
 *
 * Kept in its own document beside `cvMapping/players`, in the one shape the existing
 * `cvMapping/{doc}` rule admits (`byCluster` is a map), so no rules change is needed and
 * nothing that reads `cvMapping/players` sees it. Not stored in `players` itself: the
 * publisher counts every entry there as a named figure.
 */
export async function readCvOurs(teamId, matchId) {
    const snap = await getDoc(
        doc(db, 'teams', teamId, 'matches', matchId, 'cvMapping', 'ours')
    ).catch(() => null);
    const team = snap?.exists() ? snap.data().byCluster?.team : null;
    return team === 'team_a' || team === 'team_b' ? team : null;
}

export function saveCvOurs(user, teamId, matchId, team) {
    return setDoc(
        doc(db, 'teams', teamId, 'matches', matchId, 'cvMapping', 'ours'),
        { byCluster: { team }, updatedAt: serverTimestamp(), updatedBy: user.uid },
    );
}

/**
 * One half's panorama for the coach's pitch pins, as a picture the browser can
 * open, or null.
 *
 * `cvPano/h1` and `h2` describe each half's picture (size, how many parts,
 * whether that half needs pins of its own or takes the first half's, and the
 * pipeline's complaint about pins already saved); the JPEG itself is split over
 * `h1_0`, `h1_1`... because a Firestore document holds at most 1 MiB.
 * Written by pitchiq/experiments/pincal.py; read-only here.
 */
export async function readPitchPanoImage(teamId, matchId, half) {
    const col = ['teams', teamId, 'matches', matchId, 'cvPano'];
    // Not caught: a refused read (wrong account) must not look like "no panorama yet".
    const head = await getDoc(doc(db, ...col, half));
    if (!head.exists()) return null;
    const meta = head.data();
    const parts = await Promise.all(
        Array.from({ length: meta.parts }, (_, i) => getDoc(doc(db, ...col, `${half}_${i}`)))
    );
    const bytes = parts.map((p) => {
        const s = atob(p.data()?.data || '');
        const b = new Uint8Array(s.length);
        for (let i = 0; i < s.length; i++) b[i] = s.charCodeAt(i);
        return b;
    });
    return { meta, blob: new Blob(bytes, { type: 'image/jpeg' }) };
}

/** The coach's pins for one half ('h1' or 'h2'): {name: [x, y]} in panorama pixels, or null. */
export async function readPitchPins(teamId, matchId, half) {
    const snap = await getDoc(
        doc(db, 'teams', teamId, 'matches', matchId, 'cvPins', half)
    ).catch(() => null);
    return snap?.exists() ? snap.data() : null;
}

export function savePitchPins(user, teamId, matchId, half, pins, w, h) {
    return setDoc(
        doc(db, 'teams', teamId, 'matches', matchId, 'cvPins', half),
        { pins, w, h, updatedAt: serverTimestamp(), updatedBy: user.uid },
    );
}

/**
 * The coach's request to process this match's video and the run's progress,
 * live: `onChange({ request, progress })`, each a document's data or null.
 * `progress` is written by pitchiq/run_progress.py on the processing computer.
 * Returns the unsubscribe function.
 */
export function watchRun(teamId, matchId, onChange, onError) {
    return onSnapshot(
        collection(db, 'teams', teamId, 'matches', matchId, 'cvRun'),
        (snap) => {
            const by = Object.fromEntries(snap.docs.map((d) => [d.id, d.data()]));
            onChange({ request: by.request || null, progress: by.progress || null });
        },
        (err) => onError?.(err),
    );
}

/** Ask for this match's video to be processed; `ours` is 'lighter' or 'darker'. */
export function requestRun(user, teamId, matchId, ours) {
    return setDoc(
        doc(db, 'teams', teamId, 'matches', matchId, 'cvRun', 'request'),
        { ours, requestedAt: serverTimestamp(), requestedBy: user.uid },
    );
}

export function cancelRunRequest(teamId, matchId) {
    return deleteDoc(doc(db, 'teams', teamId, 'matches', matchId, 'cvRun', 'request'));
}

/**
 * The individual events the pipeline found, for checking one at a time.
 *
 * Absent for any match published before the review tool existed, and for any
 * run that predates schema 2 — so the caller gets null and hides the tool
 * rather than showing an empty list that looks like "it found nothing".
 */
export async function readCvEvents(teamId, matchId) {
    const snap = await getDoc(
        doc(db, 'teams', teamId, 'matches', matchId, 'cvStats', 'events')
    ).catch(() => null);
    return snap?.exists() ? snap.data() : null;
}

/**
 * What a coach decided about those events.
 *
 * `byEvent` is keyed by event id: confirmed, rejected, or edited with what it
 * should have been. `missed` is the other half of the same job — the moments
 * the pipeline found nothing and should have. Precision comes from the first
 * and recall only from the second, and recall is the number that says whether
 * the detector is good enough.
 */
export async function readCvReview(teamId, matchId) {
    const snap = await getDoc(
        doc(db, 'teams', teamId, 'matches', matchId, 'cvReview', 'decisions')
    ).catch(() => null);
    const data = snap?.exists() ? snap.data() : {};
    return { byEvent: data.byEvent || {}, missed: data.missed || [] };
}

export function saveCvReview(user, teamId, matchId, review) {
    return setDoc(
        doc(db, 'teams', teamId, 'matches', matchId, 'cvReview', 'decisions'),
        {
            byEvent: review.byEvent || {},
            missed: review.missed || [],
            updatedAt: serverTimestamp(),
            updatedBy: user.uid,
        },
    );
}

/**
 * How much to trust one player's video stats, from how cleanly they were
 * tracked.
 *
 * A player's numbers only exist at all once a coach has matched a tracked
 * figure to them, so the question is no longer whether they were identified —
 * it is how many pieces they had to be assembled from. Someone followed
 * through the whole match is a much stronger claim than someone stitched out
 * of nine fragments, where every join is a place the tracker could have picked
 * up the wrong person.
 */
export function cvPlayerConfidence(clusterCount = 0) {
    if (!clusterCount) return 'low';
    if (clusterCount <= 2) return 'high';
    return clusterCount <= 5 ? 'medium' : 'low';
}

/** The player portal's single query. Must filter on linkedUid to be permitted. */
export async function myReports(uid) {
    const snap = await getDocs(query(
        collectionGroup(db, 'playerReports'),
        where('linkedUid', '==', uid),
        where('published', '==', true),
        orderBy('matchDate', 'desc'),
    ));
    return snap.docs.map((d) => ({ id: d.id, ...d.data() }));
}
