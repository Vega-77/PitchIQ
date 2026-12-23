// One squad, one filmed match, one played match, shared by every page.
//
// Deliberately small and deliberately awkward: a substitute who came on, a
// player on a yellow, a match with a log and a match without one. A fixture
// where everybody played ninety minutes and nothing happened would load every
// page and prove almost nothing.

export const COACH = {
    uid: 'uid-coach',
    email: 'coach@example.com',
    displayName: 'A Coach',
    emailVerified: true,
};

export const STUDENT = {
    uid: 'uid-rae',
    email: 'rae@example.com',
    displayName: 'Rae Nkemelu',
    emailVerified: true,
};

export const TEAM_ID = 'team-1';
export const MATCH_ID = 'match-1';

const log = (id, entry) => [
    `teams/${TEAM_ID}/matches/${MATCH_ID}/log/${id}`,
    {
        kind: 'event', type: null, matchClockS: 0, side: 'us', playerId: null,
        assistPlayerId: null, cardColor: null, subOutId: null, subInId: null,
        detail: null, source: 'live_tag', seq: 1, deviceId: 'dev-a',
        revert: null, tappedAt: 0, createdBy: COACH.uid, ...entry,
    },
];

/**
 * A published per-player report, the way `publishReports` writes one.
 *
 * The two students get deliberately different seasons. A fixture where every
 * player's totals matched would load the coach's player view twice and never
 * notice a rail still showing the first one — which is the bug this fixture was
 * built for.
 */
const report = (matchId, playerId, fields) => [
    `teams/${TEAM_ID}/matches/${matchId}/playerReports/${playerId}`,
    {
        published: true, linkedUid: null, jerseyNumber: null,
        minutesPlayed: 90, minutesKnown: true, goals: 0, assists: 0,
        yellowCards: 0, redCards: 0, fouls: 0, stints: [{ inS: 0, outS: 5400 }],
        matchDate: '', opponentName: '', teamName: 'Riverside High',
        scoreUs: 0, scoreThem: 0, teamCounts: null, timeline: [],
        matchId, videoUrl: null, videoOffsetS: 0, secondHalfVideoS: null,
        halfTimeClockS: null, cvTouches: null,
        ...fields,
    },
];

/**
 * A filmed match: the summary the pipeline publishes, plus the candidate events
 * the review tool works through.
 *
 * Built from `shared/sample-report.js` rather than invented again here, so the
 * one place that describes what a run looks like stays the one place. The
 * caller passes it in — most pages are opened against a match nobody filmed,
 * because most matches are.
 */
/**
 * A handful of shots, and the tracked figures the coach has to name.
 *
 * Neither comes from `shared/sample-report.js`, and both would have if they
 * could. That module's event list is the **preview** a coach sees before there
 * is any footage, and its docstring says why it holds no shots: the review tool
 * and the shot ledger write back to Firestore, and a verdict tapped against an
 * invented id would put a decision about nothing into a real document. A stored
 * fixture is under no such constraint — these ids belong to a match.
 *
 * The consequence of never having them was that three surfaces of the coach's
 * match view had never been loaded by any test: the shot ledger, the xG
 * calibration check underneath it, and the cluster picker where every tracked
 * figure gets a name. A match with no shots in it does not open the first two,
 * and a run with no identity document does not open the third.
 *
 * Track ids are `SAMPLE_SHAPE`'s, so the clusters, the passing network and the
 * shots are all about the same eleven figures rather than three unrelated sets.
 */
const SHOT_TRACKS = [10, 9, 11, 10, 8];

function shots(startS) {
    // Spread across the half at a rate a real match produces, and deliberately
    // uneven: two from the same figure, one from a player the fixture's roster
    // has no name for. `xgHeader` is the second reading `pitchiq/xg_bridge.py` sends
    // for every shot, and the ledger picks between them when a coach says a
    // shot was headed.
    return SHOT_TRACKS.map((trackId, index) => ({
        id: `fixture-shot-${index}`,
        type: 'shot',
        timestampS: startS + index * 331,
        trackId,
        team: 'team_a',
        confidence: 0.55 + index * 0.06,
        inPlay: true,
        outcome: index === 1 ? 'goal' : 'saved',
        xg: [0.07, 0.31, 0.04, 0.12, 0.09][index],
        xgHeader: [0.03, 0.17, 0.02, 0.05, 0.04][index],
        startM: [[88, 40], [96, 33], [79, 21], [84, 46], [72, 30]][index],
    }));
}

function clusters() {
    // One per figure in the sample shape, biggest first once the picker sorts
    // them. Two are named below and the rest are not, which is the state a
    // coach actually opens this page in — and the state the rail's "still
    // unmatched" badge is counting.
    return [
        [1, 'team_a', 0, 2700, 2410],
        [6, 'team_a', 0, 2700, 2380],
        [8, 'team_a', 0, 1800, 1602],
        [10, 'team_a', 0, 2700, 2290],
        [9, 'team_a', 1800, 2700, 780],
        [11, 'team_b', 120, 2660, 1994],
    ].map(([trackId, team, firstS, lastS, sightings], index) => ({
        cluster_id: index,
        track_ids: [trackId],
        team,
        first_seen_s: firstS,
        last_seen_s: lastS,
        minutes_tracked: Number(((lastS - firstS) / 60).toFixed(2)),
        sightings,
        colour: team === 'team_a' ? [0.1, 0.3, 0.8] : [0.9, 0.2, 0.2],
        heatmap: null,
        // No pictures. `pitchiq/player_thumbnails.py` writes those to a separate document
        // precisely so a coach can delete them, and a fixture that always has
        // them would never load the picker's no-picture path — which is the one
        // every run without `--thumbs` takes.
        thumb: null,
        thumb_height_px: null,
    }));
}

export async function filmed() {
    // No `?v=` on this one specifier, deliberately. Every import inside the app
    // carries the cache-busting stamp and `python stamp_version.py` rewrites
    // them all; a stamp in here would be a copy of that number nothing updates,
    // and it would go stale silently rather than fail. sample-report.js imports
    // nothing, so a second instance of it costs nothing either.
    const { sampleCvSummary, samplePassEvents, sampleShapeGrids } =
        await import('../shared/sample-report.js');
    const cv = sampleCvSummary();
    const base = `teams/${TEAM_ID}/matches/${MATCH_ID}`;

    const events = samplePassEvents();
    const counts = {};
    for (const event of events) counts[event.type] = (counts[event.type] || 0) + 1;

    const shotEvents = shots(events.length ? events[0].timestampS : 30);
    for (const shot of shotEvents) counts[shot.type] = (counts[shot.type] || 0) + 1;

    const figures = clusters();

    // Where each figure spent the match. Real grids rather than the nulls the
    // cluster rows above carry, because a track's heatmap has exactly one
    // reader — the coach page's "where each player played" block — and with
    // nulls here every step from the coach's mapping to a drawn bar went
    // untested.
    //
    // Assigned so the two *mapped* figures agree with the roster they are
    // mapped to: cluster 0 is p-rae, a midfielder, and cluster 3 is p-amir, a
    // forward. A fixture that put the forward behind the midfielder would make
    // the block's out-of-line remark fire on a fixture nobody designed to
    // produce one, and every later test would then be written against it.
    const gridOf = new Map(sampleShapeGrids().map((row) => [row.playerId, row.grid]));
    const shapeOf = ['lcm', 'rb', 'lcb', 'st', 'rcm', 'dm'];

    // In a document of their own that `identity` names, as the pipeline publishes
    // them (`heatmap_docs` in pitchiq/publish_to_firestore.py), so the page only has
    // them if shared/db.js puts them back on the track rows.
    const heatmaps = {};
    figures.forEach((figure, index) => {
        const grid = gridOf.get(shapeOf[index]);
        if (grid) heatmaps[String(figure.cluster_id)] = grid;
    });

    return {
        ...fixture(),
        [`${base}/cvStats/summary`]: cv,
        [`${base}/cvStats/identity`]: {
            clusters: figures,
            // Enough of a track row for the picker and the per-player rollups;
            // the pipeline writes far more per track, and nothing on this page
            // reads a field that is not here.
            tracks: figures.map((figure) => ({
                cluster_id: figure.cluster_id,
                team: figure.team,
                track_ids: figure.track_ids,
                minutes_tracked: figure.minutes_tracked,
            })),
            playerByCluster: {},
            heatmapDocs: ['heatmaps-fixture-0'],
        },
        [`${base}/cvStats/heatmaps-fixture-0`]: { byCluster: heatmaps },
        // Two of the six figures named, which is what makes the passing network
        // and the per-player video stats draw at all. The other four are the
        // work still in front of the coach.
        [`${base}/cvMapping/players`]: {
            byCluster: { 0: 'p-rae', 3: 'p-amir' },
            updatedBy: COACH.uid,
        },
        [`${base}/cvStats/events`]: {
            schemaVersion: 3,
            events: [...events, ...shotEvents]
                .sort((a, b) => a.timestampS - b.timestampS),
            counts,
            truncated: false,
            droppedBelowConfidence: null,
        },
    };
}

export function fixture() {
    return Object.fromEntries([
        [`users/${COACH.uid}`, { teamIds: [TEAM_ID] }],
        [`users/${STUDENT.uid}`, {
            teamIds: [],
            lastPlayerRef: { teamId: TEAM_ID, playerId: 'p-rae' },
        }],

        [`teams/${TEAM_ID}`, {
            name: 'Riverside High',
            coachUids: [COACH.uid],
            taggerUids: [],
            archived: false,
            createdBy: COACH.uid,
        }],
        // The shape `saveStaffProfile` writes and the rules allow. It was once
        // `{ name, role }`, which no real entry has, and the staff tab read
        // "undefined (you)" in every run on this fixture.
        [`teams/${TEAM_ID}/staff/${COACH.uid}`, {
            displayName: COACH.displayName, emailLower: COACH.email, role: 'coach',
        }],

        [`teams/${TEAM_ID}/players/p-rae`, {
            name: 'Rae Nkemelu', jerseyNumber: 7, emailLower: STUDENT.email,
            position: 'mid', linkedUid: STUDENT.uid, active: true,
        }],
        [`teams/${TEAM_ID}/players/p-amir`, {
            name: 'Amir Vance', jerseyNumber: 9, emailLower: '',
            position: 'fwd', linkedUid: null, active: true,
        }],
        [`teams/${TEAM_ID}/players/p-sam`, {
            name: 'Sam Okonjo', jerseyNumber: 14, emailLower: '',
            position: null, linkedUid: null, active: true,
        }],

        // Played, tagged, and mid-match: status 'halftime' is the state the
        // half-time page exists for, and the one no other fixture covers.
        [`teams/${TEAM_ID}/matches/${MATCH_ID}`, {
            opponentName: 'Northgate', date: '2026-08-14', status: 'halftime',
            finalized: false, scoreUs: 1, scoreThem: 0, videoOffsetS: 0,
            halfTimeClockS: 2700, videoUrl: null, createdBy: COACH.uid,
        }],
        // Scheduled, nothing tagged: the empty path every page also has to draw.
        [`teams/${TEAM_ID}/matches/match-2`, {
            opponentName: 'Eastvale', date: '2026-08-21', status: 'scheduled',
            finalized: false, scoreUs: 0, scoreThem: 0, createdBy: COACH.uid,
        }],

        [`teams/${TEAM_ID}/matches/${MATCH_ID}/roster/p-rae`, {
            playerName: 'Rae Nkemelu', jerseyNumber: 7, isStarter: true,
            isActive: true, stints: [{ inS: 0, outS: null }], version: 0,
        }],
        [`teams/${TEAM_ID}/matches/${MATCH_ID}/roster/p-amir`, {
            playerName: 'Amir Vance', jerseyNumber: 9, isStarter: true,
            isActive: false, stints: [{ inS: 0, outS: 1800 }], version: 1,
        }],
        [`teams/${TEAM_ID}/matches/${MATCH_ID}/roster/p-sam`, {
            playerName: 'Sam Okonjo', jerseyNumber: 14, isStarter: false,
            isActive: true, stints: [{ inS: 1800, outS: null }], version: 1,
        }],

        // Two matches already played and published, so a season exists to open.
        [`teams/${TEAM_ID}/matches/match-0`, {
            opponentName: 'Westbrook', date: '2026-08-07', status: 'full_time',
            finalized: true, scoreUs: 2, scoreThem: 2, createdBy: COACH.uid,
        }],
        [`teams/${TEAM_ID}/matches/match-00`, {
            opponentName: 'Southbank', date: '2026-07-31', status: 'full_time',
            finalized: true, scoreUs: 0, scoreThem: 3, createdBy: COACH.uid,
        }],

        report('match-0', 'p-amir', {
            playerName: 'Amir Vance', jerseyNumber: 9, minutesPlayed: 90,
            goals: 2, assists: 1, fouls: 3, matchDate: '2026-08-07',
            opponentName: 'Westbrook', scoreUs: 2, scoreThem: 2,
            cvTouches: 54, cvPassesAttempted: 41, cvPassesCompleted: 31,
            cvDistanceM: 9200,
        }),
        report('match-00', 'p-amir', {
            playerName: 'Amir Vance', jerseyNumber: 9, minutesPlayed: 62,
            goals: 0, assists: 0, fouls: 1, matchDate: '2026-07-31',
            opponentName: 'Southbank', scoreUs: 0, scoreThem: 3,
        }),
        // One match, no goals, and minutes nobody could measure — the season
        // that must not come back reading like somebody else's.
        report('match-0', 'p-rae', {
            playerName: 'Rae Nkemelu', jerseyNumber: 7, linkedUid: STUDENT.uid,
            minutesPlayed: 0, minutesKnown: false, goals: 0, assists: 0,
            fouls: 0, matchDate: '2026-08-07', opponentName: 'Westbrook',
            scoreUs: 2, scoreThem: 2,
            // Past MAX_ACCEL_NOISE_M in pitchiq/metrics.py, which is why this
            // report has no `cvAccelerations` beside it. The pair is the
            // state the player page has to explain: a Bursts card that is
            // missing, and the one sentence on the page saying why.
            cvPositionNoiseM: 0.42,
            // Two figures were on screen together: 50 minutes added up, 31 they cover.
            cvMinutesTracked: 50, cvMinutesCovered: 31, cvFiguresClash: true,
        }),

        log('dev-a_000001', { kind: 'period', type: 'kickoff_1st', side: null, seq: 1 }),
        log('dev-a_000002', { type: 'corner', matchClockS: 320, seq: 2 }),
        log('dev-a_000003', {
            type: 'goal', matchClockS: 940, playerId: 'p-amir',
            assistPlayerId: 'p-rae', seq: 3,
        }),
        log('dev-a_000004', {
            type: 'card', matchClockS: 1500, side: 'us', playerId: 'p-rae',
            cardColor: 'yellow', seq: 4,
        }),
        log('dev-a_000005', { type: 'foul', matchClockS: 1500, side: 'us', seq: 5 }),
        log('dev-a_000006', {
            kind: 'sub', type: 'sub', matchClockS: 1800, side: 'us',
            subOutId: 'p-amir', subInId: 'p-sam', seq: 6,
        }),
        log('dev-a_000007', { type: 'corner', matchClockS: 2100, side: 'them', seq: 7 }),
        log('dev-a_000008', {
            kind: 'period', type: 'halftime', side: null, matchClockS: 2700, seq: 8,
        }),
    ]);
}

// ------------------------------------------------- the two kinds of video report
//
// A report's "entries" are stretches of one tracked figure. Today's method lists a few
// hundred for both teams; the people step lists far fewer. The counts here are the ones
// one half of the Woodbridge game gave (375 = 174 + 182 + 19, and 86 = 44 + 42), so a page
// test that counts rows is counting what a coach would face.

export const REPORT_KINDS = {
    today: { team_a: 174, team_b: 182, unknown: 19, start: 12, decay: 0.993, floor: 1 },
    joined: { team_a: 44, team_b: 42, unknown: 0, start: 40, decay: 0.94, floor: 1 },
};

/**
 * `{ clusters, tracks }` for one of `REPORT_KINDS`, longest first within each team.
 *
 * Ids run team_a, team_b, then unknown, so the id order is not the length order across
 * teams. A figure's track carries the minutes, as the published `identity` does.
 */
export function figuresOf(kind) {
    const shape = REPORT_KINDS[kind];
    const clusters = [];
    const tracks = [];
    for (const team of ['team_a', 'team_b', 'unknown']) {
        for (let i = 0; i < shape[team]; i += 1) {
            const minutes = Math.max(shape.floor, Number((shape.start * shape.decay ** i).toFixed(2)));
            const id = clusters.length;
            const firstS = (id * 37) % 1800;
            clusters.push({
                cluster_id: id,
                track_ids: [1000 + id],
                team,
                first_seen_s: firstS,
                last_seen_s: firstS + Math.round(minutes * 60),
                minutes_tracked: minutes,
                sightings: Math.round(minutes * 120),
                colour: team === 'team_a' ? [0.1, 0.3, 0.8]
                    : team === 'team_b' ? [0.9, 0.2, 0.2] : null,
                heatmap: null,
                thumb: null,
                thumb_height_px: null,
            });
            tracks.push({
                cluster_id: id, team, track_ids: [1000 + id], minutes_tracked: minutes,
            });
        }
    }
    return { clusters, tracks };
}

/**
 * `documents` (from `filmed()`) with the video's figures, the coach's links and, when given,
 * the shirts the coach said are theirs replaced. `ours` of `undefined` writes no answer.
 */
/**
 * A made-up squad as roster documents: `n` players (`p0`..), the first `played` of them with a
 * stint of the whole match (`stints` overrides one player's, by index), the rest on the bench.
 */
export function squadDocs(n, played = n, stints = {}) {
    const names = ['Sam Alder', 'Rae Birch', 'Amir Cole', 'Jo Dunn', 'Kit Ellis', 'Lee Frost',
        'Max Gray', 'Noa Hale', 'Ola Ives', 'Pat Jove', 'Quin Kerr', 'Rio Lane', 'Sky Marsh',
        'Tai North'];
    return Object.fromEntries(Array.from({ length: n }, (_, i) => [`p${i}`, {
        playerName: names[i % names.length] + (i >= names.length ? ` ${i}` : ''),
        jerseyNumber: i + 1, isStarter: i < played, isActive: i < played, version: 0,
        stints: stints[i] ?? (i < played ? [{ inS: 0, outS: null }] : []),
    }]));
}

export function withFigures(
    documents, { clusters, tracks, mapping = {}, ours, reported, squad = null, matchFields = null, summary = null },
) {
    const base = `teams/${TEAM_ID}/matches/${MATCH_ID}`;
    const out = { ...documents };
    if (squad) {
        for (const path of Object.keys(out)) {
            if (path.startsWith(`${base}/roster/`)) delete out[path];
        }
        for (const [id, doc] of Object.entries(squad)) out[`${base}/roster/${id}`] = doc;
    }
    if (matchFields) out[base] = { ...out[base], ...matchFields };
    if (summary) out[`${base}/cvStats/summary`] = { ...out[`${base}/cvStats/summary`], ...summary };
    out[`${base}/cvStats/identity`] = {
        ...documents[`${base}/cvStats/identity`],
        clusters,
        tracks,
        heatmapDocs: [],
        // The run's own word on which team is ours (`ours_team`), when it was told.
        ...(reported ? { ours_team: reported } : {}),
    };
    delete out[`${base}/cvStats/heatmaps-fixture-0`];
    out[`${base}/cvMapping/players`] = { byCluster: mapping, updatedBy: COACH.uid };
    if (ours) {
        out[`${base}/cvMapping/ours`] = { byCluster: { team: ours }, updatedBy: COACH.uid };
    }
    return out;
}
