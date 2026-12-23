// One match's worth of made-up numbers, shaped exactly like a real published
// run.
//
// Every CV block on this site hides itself when there is nothing to draw, which
// is right — an empty pitch reads as a player who never moved. The cost is that
// until footage exists, most of what has been built is invisible, and a wiring
// mistake between the pipeline and a renderer cannot be seen at all. This module
// is the fixture that makes those blocks appear on demand, so the path from a
// published document to a drawn pitch is exercised before there is anything real
// to put through it.
//
//     It is a fixture, not a demo.
//
// The shapes below are copied from `pitchiq/publish_to_firestore.py` — `summary_payload` and
// `player_report_fields` — key for key. That is the whole point: when the first
// real run lands, nothing needs to change for it to render, and if something
// does, this file was wrong and the tests that read it should have said so.
//
//     Honest about what a real run looks like.
//
// The tempting thing is a flawless match: ball seen in every frame, one track
// per player, no disagreements. That would make the preview useless, because it
// would set an expectation the footage will not meet and hide every caveat the
// pages exist to show. So the numbers here are drawn from what this pipeline has
// actually measured — 83% ball coverage, 3.4 tracks per player, a couple of
// officials it could not rule out, one goal the two records disagree about. The
// preview shows the warnings because a real run will have them.
//
// The one place it is generous is the calibration: 0.42m, inside the band
// `FOOTAGE_DAY.md` asks for. A looser fit would be just as realistic but would
// flatten the shot map through `xgTrust`, and then the preview would not show
// the sized version at all. It is set at the good end deliberately, and this
// sentence is why.
//
// One block of figures is not invented at all. Every `xg` below is what the
// real model returns for a freeze frame written down in tests/test_sample_xg.py,
// and that test fails if the two ever disagree — so the totals a coach sees in
// the preview are the totals the pipeline would publish for those shots. See
// the note above OUR_SHOTS.
//
//     Nothing here is ever written.
//
// No function in this file touches Firestore, and nothing that consumes it may
// pass it to a write. Every object carries `isSample: true` so a check is
// cheap and a mistake is greppable.

/** Said wherever sample data is on screen. Short enough to fit in a banner. */
export const SAMPLE_NOTICE = 'Sample data — made-up numbers, so you can see '
    + 'the layout before there is footage.';

/** Whether a value came from this module. Nothing sampled may be saved. */
export function isSample(value) {
    return Boolean(value && value.isSample === true);
}

// ------------------------------------------------------------ the heatmap
//
// Generated rather than typed out: a 12x8 grid is 96 numbers and a wall of
// literals is unreadable and unmaintainable. Deterministic, so two loads of the
// preview draw the same pitch and a screenshot diff means something.

const COLS = 12;
const ROWS = 8;
// A cell in metres. Written out rather than imported from `pitch-backdrop.js`
// because this module has no imports and the tests that read it rely on that —
// same reason COLS and ROWS are literals here rather than read from
// `pitchiq/metrics.py`. The pitch is the one `Pitch` defaults to; a fixture built on
// a different pitch would place every player somewhere they never stood.
const CELL_LENGTH_M = 105 / COLS;
const CELL_WIDTH_M = 68 / ROWS;

/**
 * A plausible occupancy grid for a player who lived in one part of the pitch.
 *
 * Two Gaussian blobs — a main station and a secondary one — because that is what
 * a real heatmap looks like: a left-back has a home and an overlap, not one
 * smooth hill. Normalised to sum to 1, which is the contract every consumer of
 * `mergeHeatmaps` relies on.
 *
 * `cx`/`cy` are in grid cells, not metres. The grid is in absolute pitch
 * coordinates and knows nothing about direction; `attackingEnd` is what makes it
 * readable, and it travels beside this.
 *
 * The defaults put this player in the attacking half, because the player they
 * belong to takes both of their shots from inside the box. The first version
 * centred them on the halfway line and it looked wrong the moment it was drawn
 * next to their own shot map — a fixture whose two plots describe different
 * players teaches whoever reads it to stop expecting them to agree.
 */
export function sampleHeatmap(
    { cx = 7.6, cy = 3.2, spread = 1.15, cx2 = 9.6, cy2 = 4.4, weight2 = 0.4 } = {},
) {
    // The spread is tuned by looking at it, not picked. At 1.15 the busiest cell
    // is about eight times an evenly-covered pitch and only 35 of the 96 cells
    // clear heatmap.js's FLOOR, so the plot is a station with a run off it and
    // two thirds of the pitch stays dark.
    //
    // The first attempt used 1.5 and rendered as a single teal mass across the
    // middle of the pitch — which passed every assertion about peaks and sums
    // and still looked like "they were everywhere", the exact wash the FLOOR
    // exists to prevent. Worth remembering that the numbers agreed with it.
    const values = new Array(COLS * ROWS).fill(0);
    const blob = (x, y, ax, ay, s) =>
        Math.exp(-(((x - ax) ** 2) + ((y - ay) ** 2)) / (2 * s * s));

    let total = 0;
    for (let x = 0; x < COLS; x += 1) {
        for (let y = 0; y < ROWS; y += 1) {
            const v = blob(x, y, cx, cy, spread)
                + weight2 * blob(x, y, cx2, cy2, spread * 0.85);
            // Column-major: values[x * rows + y]. Matching the np.histogram2d
            // layout in pitchiq/metrics.py, which is the only layout in the system.
            values[x * ROWS + y] = v;
            total += v;
        }
    }

    return {
        cols: COLS,
        rows: ROWS,
        values: values.map((v) => Number((v / total).toFixed(5))),
    };
}

/**
 * A team's heatmap as the top-down map publishes it (`pitchiq/map_stats.py::
 * report_block`): 21 x 14 cells of 5 m, turned to attack right, with `seen`,
 * the part of each cell's time the camera saw rather than the map guessed.
 *
 * Seen falls off toward the attacking end, because that is where the real
 * maps are most guessed (66-75% in the attacking corners on the dev halves,
 * 44-65% for a pinned side), so the preview shows the hatching where a real
 * report would. `heightM` is where the team's outfield centre sat.
 */
function sampleTeamMap(heightM, { seenFar = 0.6 } = {}) {
    const cols = 21;
    const rows = 14;
    const cx = heightM / 5;
    const values = [];
    const seen = [];
    let total = 0;
    for (let x = 0; x < cols; x += 1) {
        for (let y = 0; y < rows; y += 1) {
            const v = Math.exp(-(((x - cx) / 4.2) ** 2 + ((y - 6.5) / 4.5) ** 2) / 2);
            values.push(v);
            total += v;
            seen.push(Number((0.95 - ((0.95 - seenFar) * x) / (cols - 1)).toFixed(2)));
        }
    }
    return { cols, rows, values: values.map((v) => Number((v / total).toFixed(4))), seen };
}

// ------------------------------------------------------ stats by position
//
// The nine places each side's outfielders stood (`pitchiq/positions.py`), one
// half's worth. The shots add up to each side's shot map below (6 and 2 goals
// for us, 4 and 1 for them), and the minutes to about ten outfielders for most
// of 45 minutes, the rest being moments the map had too few of a team to
// give anyone a place.

const ROLE_NAMES = [
    'back_left', 'back_centre', 'back_right',
    'middle_left', 'middle_centre', 'middle_right',
    'front_left', 'front_centre', 'front_right',
];

// minutes, touches, passes, completed, carries, shots, goals, defensive actions, km
const OUR_ROLE_FIGURES = [
    [44, 21, 15, 12, 3, 0, 0, 5, 4.4], [88, 32, 29, 26, 2, 0, 0, 9, 7.9],
    [43, 19, 14, 11, 3, 0, 0, 4, 4.5], [31, 15, 11, 8, 4, 0, 0, 3, 3.3],
    [76, 44, 37, 30, 5, 1, 0, 7, 8.5], [29, 14, 10, 7, 4, 1, 0, 2, 3.2],
    [17, 7, 4, 3, 3, 1, 0, 1, 1.8], [40, 16, 9, 5, 3, 2, 1, 2, 4.1],
    [15, 6, 4, 2, 3, 1, 1, 1, 1.6],
];
const THEIR_ROLE_FIGURES = [
    [42, 18, 12, 9, 2, 0, 0, 7, 4.3], [86, 30, 24, 20, 1, 0, 0, 12, 7.6],
    [44, 17, 12, 8, 2, 0, 0, 6, 4.6], [33, 13, 10, 6, 3, 0, 0, 4, 3.5],
    [70, 36, 30, 21, 4, 1, 0, 9, 7.8], [31, 12, 9, 5, 3, 0, 0, 3, 3.4],
    [14, 5, 3, 1, 2, 1, 0, 1, 1.5], [44, 14, 8, 4, 3, 2, 1, 2, 4.4],
    [12, 4, 3, 1, 2, 0, 0, 1, 1.3],
];

// Who stood where for us, by the sample players' cluster ids.
const SAMPLE_ROLE_HOLDERS = {
    back_left: ['lb'], back_centre: ['lcb', 'rcb'], back_right: ['rb'],
    middle_left: ['lcm'], middle_centre: ['dm', 'rcm'], middle_right: ['rw'],
    front_left: ['lw'], front_centre: ['st'], front_right: ['rw'],
};
const SAMPLE_CLUSTER_OF = {
    lb: 1, lcb: 2, rcb: 3, rb: 4, dm: 5, lcm: 6, rcm: 7, lw: 8, st: 9, rw: 10,
};

/** One role's heat map: a 12 x 8 blob where the role stands, turned to attack right. */
function sampleRoleMap(index) {
    const cols = 12;
    const rows = 8;
    const cx = 2.8 + 3 * Math.floor(index / 3);
    const cy = [1.6, 3.5, 5.4][index % 3];
    const values = [];
    const seen = [];
    let total = 0;
    for (let x = 0; x < cols; x += 1) {
        for (let y = 0; y < rows; y += 1) {
            const v = Math.exp(-(((x - cx) / 1.6) ** 2 + ((y - cy) / 1.2) ** 2) / 2);
            values.push(v);
            total += v;
            seen.push(Number((0.95 - (0.3 * x) / (cols - 1)).toFixed(2)));
        }
    }
    return { cols, rows, values: values.map((v) => Number((v / total).toFixed(4))), seen };
}

/** Our holders for a role: each player there most minutes of the half. */
function sampleRoleHolders(role, minutes) {
    const players = SAMPLE_ROLE_HOLDERS[role];
    const each = Math.min(60, Math.round(((minutes / players.length) / 45) * 60));
    const minute = [];
    const clusterId = [];
    const seconds = [];
    for (let m = 0; m < 45; m += 1) {
        for (const player of players) {
            minute.push(m);
            clusterId.push(SAMPLE_CLUSTER_OF[player]);
            seconds.push(each);
        }
    }
    return [{ half: 1, start_s: 0, minute, cluster_id: clusterId, seconds }];
}

function samplePositions(figures, ours) {
    const roles = {};
    ROLE_NAMES.forEach((role, i) => {
        const [minutes, touches, passes, completed, carries, shots, goals, actions, km] = figures[i];
        const players = role.endsWith('_centre') && role !== 'front_centre' ? 2 : 1;
        roles[role] = {
            minutes,
            occupied_share: Number(Math.min(1, minutes / players / 45).toFixed(3)),
            players_mean: Number((minutes / 45).toFixed(2)),
            touches,
            passes_attempted: passes,
            passes_completed: completed,
            passes_unknown: Math.round(passes * 0.03),
            carries,
            shots,
            goals,
            defensive_actions: actions,
            distance_m: km * 1000,
            seen_share: 0.79,
            heatmap: sampleRoleMap(i),
            holders: ours ? sampleRoleHolders(role, minutes) : null,
            unnamed_minutes: ours ? Number((minutes * 0.08).toFixed(2)) : null,
        };
    });
    return { roles, shaped_minutes: 43.5, method: 'place' };
}

/**
 * Which sample cluster is which sample player, for the preview's "who played
 * there": the same shape as a match's `cvMapping`, and the names to show.
 */
export function samplePositionMapping() {
    const mapping = {};
    const names = new Map();
    for (const [player, cluster] of Object.entries(SAMPLE_CLUSTER_OF)) {
        mapping[String(cluster)] = player;
        names.set(player, SAMPLE_NAMES[player]);
    }
    return { mapping, names };
}

// -------------------------------------------------------------- the shots
//
// Positions are in metres on a 105x68 pitch, already mirrored to attack right,
// which is what `pitchiq/report_export.py::shot_marks` guarantees to every renderer.
//
//     The xG figures came out of the model. They are not invented.
//
// They used to be, and it showed: numbers picked to look like a plausible shot
// map, which is a fixture teaching whoever reads it that the shape of the
// output is the thing to check rather than the output. Each shot below now has
// a freeze frame behind it — where the keeper was standing, who was between the
// ball and the goal — written down in tests/test_sample_xg.py, and each `xg` is
// what `pitchiq/xg_bridge.predict_xg` returns for that frame against the real
// xg_model8.onnx. That test re-runs the model and fails if a figure here drifts
// from what the model says, so this is a fixture that cannot quietly become
// fiction.
//
// The frames are still invented, and that is the honest limit of this: it shows
// what the model does with a set of positions, not what a match looked like.
//
// Two of them are worth reading twice. The 6-metre miss at 908.7 is the best
// chance in the match at 0.479, and it went off target — which is the whole
// argument for having xG on the page at all. The block from 29 metres at 1204.2
// is **0.0**, not null: two defenders in front of it and a calibrated model says
// a shot from there is worth nothing. Absent is not zero, and this is the zero.

const OUR_SHOTS = [
    { video_s: 412.4, x_m: 92.1, y_m: 33.8, xg: 0.098, outcome: 'goal', on_target: true, track_id: 7 },
    { video_s: 631.0, x_m: 84.6, y_m: 27.2, xg: 0.013, outcome: 'saved', on_target: true, track_id: 11 },
    { video_s: 908.7, x_m: 99.2, y_m: 38.4, xg: 0.479, outcome: 'off_target', on_target: false, track_id: 7 },
    { video_s: 1204.2, x_m: 76.3, y_m: 41.9, xg: 0.0, outcome: 'blocked', on_target: false, track_id: 4 },
    { video_s: 1655.8, x_m: 95.8, y_m: 30.1, xg: 0.109, outcome: 'saved', on_target: true, track_id: 9 },
    { video_s: 2210.5, x_m: 88.4, y_m: 34.6, xg: 0.099, outcome: 'goal', on_target: true, track_id: 11 },
];

const THEIR_SHOTS = [
    { video_s: 520.3, x_m: 81.7, y_m: 24.5, xg: 0.009, outcome: 'off_target', on_target: false, track_id: 23 },
    { video_s: 1420.9, x_m: 97.4, y_m: 35.2, xg: 0.390, outcome: 'goal', on_target: true, track_id: 19 },
    { video_s: 1888.1, x_m: 90.2, y_m: 44.8, xg: 0.025, outcome: 'saved', on_target: true, track_id: 23 },
    { video_s: 2402.6, x_m: 72.9, y_m: 31.4, xg: 0.008, outcome: 'off_target', on_target: false, track_id: 27 },
];

/** The team total, so it is the sum of the map and cannot drift from it. */
const totalXg = (shots) =>
    Number(shots.reduce((sum, shot) => sum + shot.xg, 0).toFixed(3));

// ------------------------------------------------------- the team document
//
// Key for key with `pitchiq/publish_to_firestore.py::summary_payload`. A key that exists there and
// not here is a block this preview silently cannot check.

/**
 * A fresh copy of one of the blocks below, so a page that sorts or annotates
 * what it was handed cannot change the next preview. Plain data only: every
 * value in them is a number, string, boolean, null, array or object.
 */
const copy = (value) => JSON.parse(JSON.stringify(value));

const SAMPLE_QUALITY = {
    // Measured on the real spike, not invented: the ball is the hard
    // part and the preview should say so.
    ball_seen_share: 0.83,
    // A camera framed the way FOOTAGE_DAY insists on, which is why this
    // one is not a flaw like the rest of the block. The whole Reality
    // Check turns on framing being right, so a preview that shipped a
    // partial-coverage caveat would teach a coach to expect a line that
    // should never appear on a well-set-up camera. The metre grid clips
    // the touchlines by half a cell, so a genuinely complete camera
    // reads a shade under 1.0 rather than exactly it.
    pitch_coverage: {
        visible_share: 0.994,
        thirds: { left: 0.993, middle: 1.0, right: 0.99 },
        goalmouths: { left: 1.0, right: 1.0 },
        complete: true,
        cell_m: 1.0,
    },
    // A phone export read at half rate — the case the sampling
    // measurement exists for, and the one the preview should show,
    // because a full-rate run says nothing about it at all.
    source_fps: 60,
    sample_fps: 30,
    no_ball_s: 459,
    live_share: 0.71,
    stoppages: 34,
    // What those 459 seconds turned out to be. Most of it is stoppages
    // — that is what a well-tagged half looks like from a camera, and
    // showing it is the point: 95s of live football nobody could see
    // is a very different report from 459s of blindness, and the two
    // were the same number until pitchiq/ball_visibility.py split them.
    //
    // The three add to the total, and the worst single stretch is
    // under the threshold that would have raised a warning, which is
    // why there is no matching entry in `warnings` below.
    blind: {
        total_s: 459,
        checked: true,
        dead_s: 268,
        accounted_s: 96,
        unexplained_s: 95,
        worst: [
            { start_s: 1284, end_s: 1312, duration_s: 28,
              kind: 'unexplained', tags: [] },
            { start_s: 402, end_s: 421, duration_s: 19,
              kind: 'unexplained', tags: [] },
            { start_s: 2211, end_s: 2225, duration_s: 14,
              kind: 'unexplained', tags: [] },
        ],
    },
    // ---- the rest of what a run publishes ----
    //
    // Added when a guard that only checked top-level keys was extended
    // to look inside `quality`, and found thirteen of these missing.
    // The fixture had been drifting from the published shape for
    // months and nothing noticed, which is the exact failure
    // tests/test_sample_report.py exists to catch, one level down.
    //
    // Every figure below is consistent with the story the block above
    // already tells rather than freshly invented: 22 figures at the
    // measured 3.4 tracks each is 75 tracks, and 83% of frames with a
    // sighting plus interpolation between them is the 94% filled.
    tracks: 75,
    clusters: 22,
    ball_filled_share: 0.94,
    clear_holder_share: 0.72,
    kit_separation: 34.6,
    // Of 2700 seconds, 71% live — the same split `live_share` states,
    // written out because the two are published separately and a
    // preview where they disagreed would be worse than either.
    dead_ball_s: 783,
    // Six figures dropped as off-field, and the keeper found the
    // ordinary way. Both are counts of corrections rather than faults.
    excluded_tracks: 6,
    keeper_method: 'colour+position',
    touch_confidence_p50: 0.66,
    touch_confidence_p10: 0.31,
    unseen_spans: 12,
    // A camera that held still, checked and confirmed. Null would mean
    // nobody looked, which is a different report — and the preview
    // should show the case a coach is meant to achieve, matching the
    // complete `pitch_coverage` above.
    camera: { checked: true, moved: false, first_s: null, shifts: [] },
    // Under 1, so the run would have finished before the whistle. The
    // preview should not carry a lateness warning for a machine
    // nobody's footage has met yet.
    realtime_factor: 0.62,
    // Kept, never dropped — see pitchiq/participants.py. Two figures the
    // classifier could not rule out are inside the counts above.
    flagged_officials: 2,
    // 3.4 was the measured figure after pitchiq/identity.py merges. Above
    // the threshold that adds the "broke each player into pieces" note,
    // which is correct: it is true today and will be true on day one.
    tracks_per_cluster: 3.4,
    touch_confidence: 0.62,
    // Comfortably under the 0.3m ceiling, so the preview shows bursts
    // being counted rather than being withheld — the version worth
    // seeing.
    position_noise_m: 0.14,
    // The window that wobble earns, and what it still costs. Both come
    // from the pipeline rather than being re-derived here; see
    // SMOOTH_BANDS in pitchiq/metrics.py for the fit and `phantom_m_per_minute`
    // for the arithmetic. 0.14m lands in the middle band.
    smoothing_s: 0.7,
    phantom_m_per_minute: 21.3,
};

const SAMPLE_TEAMS = {
    team_a: {
        team: 'team_a',
        possession_pct: 0.58,
        possession_s: 1450,
        touches: 604,
        passes_attempted: 341,
        passes_completed: 246,
        // Results never seen, left out of the rate: 246 / (341 - 12).
        passes_unknown: 12,
        pass_accuracy: 0.748,
        // Buckets named by pitchiq/events.py::_bucket and ::_direction. They
        // sum to passes_attempted, which is the check worth having: a
        // breakdown that does not add up to its own total is the kind of
        // thing a preview should never model as acceptable.
        passes_by_length: { short: 198, medium: 109, long: 34 },
        passes_by_direction: { forward: 142, sideways: 131, backward: 68 },
        progressive_passes: 74,
        final_third_entries: 31,
        box_entries: 12,
        switches: 9,
        crosses: 14,
        carries: 118,
        shots: OUR_SHOTS.length,
        shots_on_target: 4,
        goals: 2,
        // Every goal here has its shot, so the chances read can weigh them.
        goals_shot_unseen: 0,
        xg: totalXg(OUR_SHOTS),
        tackles: 17,
        interceptions: 22,
        recoveries: 39,
        duels: 44,
        // 145 passes allowed to 21 challenges across the 45 minutes.
        // The blocks below are that total split three ways and they
        // have to agree with it, because the chart sits under the row
        // that prints this number.
        ppda: 6.9,
        ppda_allowed: 145,
        ppda_actions: 21,
        // A side that pressed hard, eased off, and stopped. The last
        // block is deliberately too thin to divide: three challenges is
        // a number about three moments, and the preview should show
        // what the page does with one rather than only the happy case.
        pressing_segments: [
            { start_s: 0, end_s: 900, allowed: 48, actions: 12, ppda: 4.0 },
            { start_s: 900, end_s: 1800, allowed: 52, actions: 6, ppda: 8.67 },
            { start_s: 1800, end_s: 2700, allowed: 45, actions: 3, ppda: null },
        ],
        // The line sits deep, which is the same story the two
        // figures above and below it already tell: a side with 47% of
        // its possession in its own third was not defending on
        // halfway. `attacking_end` is 'right', so this is metres from
        // the left goal.
        shape: {
            width_m: 41.2, depth_m: 33.8, compactness_m: 14.6,
            line_m: 28.4,
        },
        // Fires the pinned-back read: more than PINNED_BACK_SHARE of
        // possession spent in their own third.
        territory: { defensive: 0.47, middle: 0.36, attacking: 0.17 },
        // A side that gets the ball a lot and struggles to move it: 88
        // possessions, only a third reach the final third, and the
        // passing falls off a cliff once they do. The interesting shape
        // to preview, because a funnel that only narrows gently shows
        // nothing a coach would act on.
        //
        // Consistent by construction: reached is cumulative, so
        // defensive >= middle >= attacking >= shots, and 41 of the 88
        // started at the back with 23 escaping it.
        phase_of_play: {
            total: 88,
            started: { defensive: 41, middle: 34, attacking: 13 },
            reached: { defensive: 88, middle: 61, attacking: 29 },
            ended: { shot: 10, lost: 44, stopped: 34 },
            passes: { defensive: 121, middle: 154, attacking: 76 },
            passes_completed: { defensive: 111, middle: 108, attacking: 41 },
            passes_unknown: { defensive: 3, middle: 5, attacking: 4 },
            escaped_defence: 23,
        },
        shape_drift: {
            // Dropped six metres by the end, which is the same side of
            // the story as the pressing blocks above: a team that
            // stopped pressing sat back. Past SHAPE_MOVE_M, so the
            // preview shows the sentence rather than only the row.
            change: {
                width_m: 4.3, depth_m: -3.6, compactness_m: 1.1,
                line_m: -6.2,
            },
        },
        // From the map: the same deep side the rows above describe, and
        // play in our final third only 17% of the half. Shares are each
        // side's own direction, so theirs below mirror these.
        field_position: {
            height_m: 38.6,
            third_share: { defensive: 0.42, middle: 0.43, attacking: 0.15 },
            play_third_share: { defensive: 0.36, middle: 0.47, attacking: 0.17 },
            heatmap: sampleTeamMap(38.6, { seenFar: 0.55 }),
            seen_share: 0.81,
            kept_share: 0.94,
        },
        positions: samplePositions(OUR_ROLE_FIGURES, true),
        attacking_end: 'right',
        shot_map: OUR_SHOTS,
        turnovers_by_third: { defensive: 9, middle: 14, attacking: 11 },
    },
    team_b: {
        team: 'team_b',
        possession_pct: 0.42,
        possession_s: 1050,
        touches: 471,
        passes_attempted: 268,
        passes_completed: 171,
        passes_unknown: 9,
        pass_accuracy: 0.66,
        passes_by_length: { short: 141, medium: 88, long: 39 },
        passes_by_direction: { forward: 118, sideways: 96, backward: 54 },
        progressive_passes: 61,
        final_third_entries: 24,
        box_entries: 9,
        switches: 6,
        crosses: 11,
        carries: 96,
        shots: THEIR_SHOTS.length,
        shots_on_target: 2,
        goals: 1,
        goals_shot_unseen: 0,
        xg: totalXg(THEIR_SHOTS),
        tackles: 21,
        interceptions: 18,
        recoveries: 33,
        duels: 44,
        // 130 to 15, and unlike ours it holds all the way through —
        // the contrast is the point of carrying the opponent's blocks
        // at all.
        ppda: 8.67,
        ppda_allowed: 130,
        ppda_actions: 15,
        pressing_segments: [
            { start_s: 0, end_s: 900, allowed: 40, actions: 5, ppda: 8.0 },
            { start_s: 900, end_s: 1800, allowed: 46, actions: 5, ppda: 9.2 },
            { start_s: 1800, end_s: 2700, allowed: 44, actions: 5, ppda: 8.8 },
        ],
        shape: {
            width_m: 37.9, depth_m: 30.2, compactness_m: 13.1,
            // Higher than ours, from the other goal. The side that
            // spent more of the match in our half.
            line_m: 35.6,
        },
        territory: { defensive: 0.31, middle: 0.38, attacking: 0.31 },
        // Fewer possessions and a wider funnel — they do more with
        // less, which is what makes the two columns worth showing side
        // by side rather than either one alone.
        phase_of_play: {
            total: 71,
            started: { defensive: 26, middle: 31, attacking: 14 },
            reached: { defensive: 71, middle: 55, attacking: 31 },
            ended: { shot: 8, lost: 33, stopped: 30 },
            passes: { defensive: 84, middle: 119, attacking: 65 },
            passes_completed: { defensive: 74, middle: 65, attacking: 32 },
            passes_unknown: { defensive: 2, middle: 4, attacking: 3 },
            escaped_defence: 19,
        },
        shape_drift: null,
        field_position: {
            height_m: 47.2,
            third_share: { defensive: 0.27, middle: 0.48, attacking: 0.25 },
            play_third_share: { defensive: 0.17, middle: 0.47, attacking: 0.36 },
            heatmap: sampleTeamMap(47.2),
            seen_share: 0.78,
            kept_share: 0.94,
        },
        positions: samplePositions(THEIR_ROLE_FIGURES, false),
        attacking_end: 'left',
        shot_map: THEIR_SHOTS,
        turnovers_by_third: { defensive: 12, middle: 17, attacking: 8 },
    },
};

// Key for key with `KeeperReport.to_json()`. The shot figures are read
// straight off the two maps above rather than invented: our keeper
// faced the four in THEIR_SHOTS, two of which were on target — one
// saved, one the 0.390 goal — and theirs faced the six in OUR_SHOTS,
// four on target, two saved and two in. The distribution counts split
// the same way `_distribution_kind` splits them, which is why they do
// not add up to the three accuracies: 14 kicks and 9 throws out of 26
// leaves 3 balls that were long with no hold, and 'unknown' is the only
// honest answer for those from one camera.
//
// Our keeper never punted, so `punt_accuracy` is null and the row draws
// a dash against their 40% instead of a nought per cent. That is the
// case this preview exists to show.
const SAMPLE_KEEPERS = [
    {
        team: 'team_a', track_ids: [2],
        shots_faced: 4, shots_on_target_faced: 2,
        saves: 1, goals_conceded: 1, save_pct: 0.5,
        claims: 3, sweeper_actions: 2, sweeper_max_distance_m: 21.4,
        distributions: 26,
        kick_accuracy: 0.5, punt_accuracy: null, throw_accuracy: 0.889,
        mean_kick_distance_m: 39.2, mean_punt_distance_m: null,
        distribution_counts: {
            kick: { n: 14, completed: 7, unknown: 0 },
            punt: { n: 0, completed: 0, unknown: 0 },
            throw: { n: 9, completed: 8, unknown: 0 },
        },
    },
    {
        team: 'team_b', track_ids: [18],
        shots_faced: 6, shots_on_target_faced: 4,
        saves: 2, goals_conceded: 2, save_pct: 0.5,
        claims: 1, sweeper_actions: 5, sweeper_max_distance_m: 28.6,
        distributions: 31,
        kick_accuracy: 0.35, punt_accuracy: 0.4, throw_accuracy: 0.75,
        mean_kick_distance_m: 44.8, mean_punt_distance_m: 52.1,
        distribution_counts: {
            kick: { n: 20, completed: 7, unknown: 0 },
            punt: { n: 5, completed: 2, unknown: 0 },
            throw: { n: 4, completed: 3, unknown: 0 },
        },
    },
];

// Two figures the classifier acted on, each with the sentence its own
// guess produced. An exclusion a coach cannot question looks like the
// pipeline knowing something it does not.
const SAMPLE_PARTICIPANTS = [
    {
        trackId: 31, role: 'official',
        reason: 'kit matched neither team, and stayed away from both goals',
        screenTimeS: 2280,
    },
    {
        trackId: 44, role: 'offfield',
        reason: 'never entered the pitch bounds',
        screenTimeS: 640,
    },
];

// One goal the two records disagree about, which is the highest-value
// thing on the page: a moment where two independent records conflict
// beats a moment where only one of them spoke.
const SAMPLE_RECONCILIATION = {
    goal_agreement: 0.75,
    exit_agreement: 0.62,
    goals: { agreed: 3, cv_only: 0, tag_only: 1 },
    exits: { agreed: 21, cv_only: 7, tag_only: 6 },
    exits_checked: true,
    disagreements: [
        {
            kind: 'goal', status: 'tag_only',
            cv_s: null, tag_s: 1450.0, tag_type: 'goal', detail: null,
        },
    ],
};

/**
 * A `cvStats/summary` document, as the coach's match view and the half-time page
 * read it.
 *
 * The numbers are internally consistent on purpose: possession, passes and
 * territory describe one side that had the ball a lot and spent too much of it
 * in its own third, which is what makes the pinned-back read in `cvReads` fire.
 * A preview whose figures contradict each other would train whoever reads it to
 * stop checking whether the figures agree.
 */
export function sampleCvSummary() {
    return {
        isSample: true,
        // Provenance only — nothing in the browser branches on it. Kept in
        // step with pitchiq/report_export.py::SCHEMA_VERSION so a sample summary
        // never claims to be older than the pipeline that would write it.
        schemaVersion: 15,
        // Which half, and what decided it. `log` is the good case on purpose:
        // the caveated version of this is a one-line change and the preview
        // already carries plenty of caveats, whereas nobody has yet seen what
        // the confident version reads like.
        period: 'first_half',
        periodSource: 'log',
        source: 'sample',
        window: { start_s: 0, end_s: 2700 },
        durationS: 2700,
        calibrated: true,
        calibrationErrorM: 0.42,

        quality: copy(SAMPLE_QUALITY),

        warnings: [
            'the tagged log has a goal at 24:10 that the pipeline did not find',
        ],
        trustworthy: false,

        teams: copy(SAMPLE_TEAMS),
        keepers: copy(SAMPLE_KEEPERS),
        participants: copy(SAMPLE_PARTICIPANTS),
        reconciliation: copy(SAMPLE_RECONCILIATION),
        // No bar (docs/stat-bar.md), which the pages read as every stat shown:
        // the preview is there to show what each block looks like, and a real
        // match's bar would hide most of them.
        statBar: null,
    };
}

// ------------------------------------------------------ the player document
//
// Key for key with `pitchiq/publish_to_firestore.py::player_report_fields`.

// ------------------------------------------------------ the passing network
//
// A 4-3-3 that built down its own left, which is what the picture should show:
// the left-back and left midfielder are the busiest pair on the pitch, and the
// right winger is barely connected to anyone. Positions are mean pass origins
// in metres, attacking right, so they read as a shape.
//
// Deliberately *not* eleven tidy players. Two of the passers are unnamed on
// purpose (tracks 60 and 61 map to no cluster in the sample) and a handful of
// passes go nowhere, because the note under the diagram is most of what it is
// for — a network drawn from two thirds of the passes looks exactly like one
// drawn from all of them.

const SAMPLE_SHAPE = [
    // [trackId, playerId, x_m, y_m, passes, completed]
    [1, 'gk', 8, 34, 24, 21],
    [2, 'rb', 38, 58, 31, 24],
    [3, 'rcb', 27, 41, 40, 36],
    [4, 'lcb', 27, 27, 44, 40],
    [5, 'lb', 41, 11, 52, 43],
    [6, 'dm', 46, 34, 58, 50],
    [7, 'rcm', 58, 45, 41, 32],
    [8, 'lcm', 61, 20, 55, 46],
    [9, 'rw', 76, 57, 19, 11],
    [10, 'st', 79, 34, 27, 17],
    [11, 'lw', 80, 13, 34, 24],
];

// Who fed whom. Weighted down the left, and the right winger connects to one
// player only — the thing a coach is meant to see at a glance.
const SAMPLE_LINKS = [
    ['lb', 'lcm', 17], ['lcm', 'lb', 12], ['lcb', 'lb', 14], ['lb', 'lcb', 9],
    ['lcm', 'lw', 11], ['lw', 'lcm', 7], ['dm', 'lcb', 10], ['lcb', 'dm', 9],
    ['rcb', 'rb', 12], ['rb', 'rcb', 8], ['dm', 'rcm', 9], ['rcm', 'dm', 8],
    ['gk', 'rcb', 8], ['gk', 'lcb', 9], ['rcm', 'rw', 6], ['rw', 'rcm', 5],
    ['lcm', 'st', 7], ['st', 'lcm', 4], ['dm', 'lcm', 8], ['lcm', 'dm', 9],
    ['rcb', 'lcb', 6], ['lcb', 'rcb', 7], ['lw', 'st', 5], ['st', 'lw', 3],
];

/**
 * Pass events shaped exactly like `cvStats/events`, for previewing the network.
 *
 * A separate export from `sampleCvSummary` on purpose. That fixture carries no
 * events at all so the review tool and the shot log stay empty under the
 * preview — both write back to Firestore, and a verdict tapped against an
 * invented id would put a decision about nothing into a real document. Drawing
 * a diagram writes nothing, so this one is safe to hand over, and it is the
 * only way anybody sees this feature before there is footage.
 */
export function samplePassEvents() {
    const trackOf = new Map(SAMPLE_SHAPE.map(([t, id]) => [id, t]));
    const events = [];
    let n = 0;

    const push = (trackId, receiverTrackId, xy, outcome) => {
        events.push({
            id: `sample-pass-${n}`,
            type: 'pass',
            timestampS: 30 + n * 7,
            trackId,
            receiverTrackId,
            team: 'team_a',
            confidence: 0.72,
            inPlay: true,
            outcome,
            startM: xy,
        });
        n += 1;
    };

    const posOf = new Map(SAMPLE_SHAPE.map(([, id, x, y]) => [id, [x, y]]));
    for (const [from, to, count] of SAMPLE_LINKS) {
        for (let i = 0; i < count; i += 1) {
            // Scattered a little around the mean, so the average this comes
            // back out at is an average of something rather than one point
            // repeated — which is what a real run produces.
            const [x, y] = posOf.get(from);
            const jitter = ((i % 5) - 2) * 1.6;
            push(trackOf.get(from), trackOf.get(to), [x + jitter, y - jitter], 'completed');
        }
    }

    // The passes that found nobody. In each player's own count, on no line.
    for (const [trackId, id, x, y, passes, completed] of SAMPLE_SHAPE) {
        const made = SAMPLE_LINKS
            .filter(([from]) => from === id)
            .reduce((sum, [, , count]) => sum + count, 0);
        for (let i = 0; i < Math.max(0, passes - made); i += 1) {
            push(trackId, null, [x, y], i < completed - made ? 'completed' : 'incomplete');
        }
    }

    // Two figures nobody has named, so the note has something real to report.
    for (const trackId of [60, 61]) {
        for (let i = 0; i < 4; i += 1) push(trackId, null, [52, 34], 'completed');
    }

    return events;
}

// Which line each invented figure was put in, and how much ground they covered.
//
// `spread` is the standard deviation of their occupancy along the pitch, in
// grid cells, and it is the figure the whole block turns on: a mean position is
// only worth comparing if it is the mean of something narrow. The values are
// ordered the way a team is — centre-backs hold a band, full-backs and wingers
// run a channel — because a fixture where everybody covered the same ground
// would draw eleven identical bars and teach nobody anything about the plot.
//
// None of them is wide enough to be withheld. That is deliberate: the withheld
// cases each have a test, and the preview is the one place a coach sees what
// the *working* version reads like.
const SAMPLE_LINES = {
    gk: ['gk', 0.7], rb: ['def', 1.5], rcb: ['def', 0.9], lcb: ['def', 0.9],
    lb: ['def', 1.5], dm: ['mid', 1.0], rcm: ['mid', 1.3], lcm: ['mid', 1.3],
    rw: ['fwd', 1.4], st: ['fwd', 1.2], lw: ['fwd', 1.4],
};

/**
 * Each invented player's occupancy grid, ready to be turned into a position.
 *
 * Built from the same `SAMPLE_SHAPE` the passing network is drawn from, so the
 * two plots in the preview describe one team rather than two — the rule the
 * heatmap fixture above already set for itself.
 *
 *     Where the fixture is simpler than a real run, and says so.
 *
 * On real footage these two would not agree, and should not be expected to.
 * `SAMPLE_SHAPE` holds mean **pass origins**; this block reads mean
 * **occupancy**. A full-back who overlaps spends time high up the pitch and
 * still passes from deep, so the video will place them further forward here
 * than the network does. The fixture collapses that difference because it has
 * only one set of positions to work from, and a preview that showed the same
 * player in two places would read as a bug rather than as the two different
 * questions it is.
 *
 * Metres in, cells out: the grid is 12x8 over 105x68, so a cell is 8.75m by
 * 8.5m and the centre of cell `i` sits at `(i + 0.5)` cells. Nothing else in
 * this file needs that conversion, which is why it is not a shared helper —
 * `sampleHeatmap` takes cells because the blob it draws is drawn in cells.
 */
export function sampleShapeGrids() {
    return SAMPLE_SHAPE.map(([, playerId, xM, yM]) => {
        const [position, spread] = SAMPLE_LINES[playerId];
        return {
            playerId,
            name: SAMPLE_NAMES[playerId],
            position,
            // Tracked for most of the half but not all of it, which is what the
            // 83% ball coverage and 3.4 fragments per player above imply. A
            // fixture claiming a full 45 would hide the term in the band that
            // depends on it.
            minutesTracked: 38.5,
            grid: sampleHeatmap({
                cx: xM / CELL_LENGTH_M - 0.5,
                cy: yM / CELL_WIDTH_M - 0.5,
                spread,
                // One blob, not two. The default fixture is a station with a
                // run off it because it belongs to one player taking shots; a
                // whole team drawn that way would give every figure the same
                // second home, which is a pattern and not a team.
                weight2: 0,
                cx2: 0,
                cy2: 0,
            }),
        };
    });
}

const SAMPLE_NAMES = {
    gk: 'Rae Nkemelu', rb: 'Sam Iyer', rcb: 'Jo Marchetti', lcb: 'Kit Osei',
    lb: 'Dee Okafor', dm: 'Ada Fenwick', rcm: 'Cass Ide', lcm: 'Noor Haddad',
    rw: 'Bo Lindqvist', st: 'Ren Achebe', lw: 'Val Sorensen',
};

/**
 * Which invented figure is which invented player, and what to call them.
 *
 * Returned together because the preview needs both and pairing them anywhere
 * else would let a name drift away from the track it belongs to.
 */
export function samplePassMapping() {
    return {
        byTrack: new Map(SAMPLE_SHAPE.map(([trackId, playerId]) => [trackId, playerId])),
        nameOf: (playerId) => SAMPLE_NAMES[playerId] || playerId,
    };
}

/**
 * The `cv*` fields one player's match report carries.
 *
 * Consistent with the team document above rather than freshly invented: this is
 * track 7, who took two of the six shots on `team_a`'s map and scored one of
 * them. A preview where a player's shots do not appear on their own team's map
 * would be a preview of a bug.
 */
export function samplePlayerReport() {
    const mine = OUR_SHOTS.filter((s) => s.track_id === 7);

    return {
        isSample: true,
        cvTouches: 61,
        cvPassesAttempted: 38,
        cvPassesCompleted: 29,
        cvPassesUnknown: 1,
        cvCarries: 17,
        cvTackles: 3,
        cvInterceptions: 4,
        cvRecoveries: 6,
        cvShots: mine.length,
        cvXg: mine.reduce((sum, s) => sum + s.xg, 0),
        cvDistanceM: 9340,
        cvTopSpeedKmh: 27.4,
        cvSprintCount: 21,
        // More bursts than sprints, which is the ordinary relationship: most
        // hard accelerations never reach 7 m/s.
        cvAccelerations: 48,
        // The hardest of the forty-eight. Bursts are counted from 2 m/s² up
        // (`MIN_ACCEL_MS2`), so a peak twice the threshold is an ordinary good
        // one — not the number that would make the preview look superhuman.
        cvTopAcceleration: 4.2,
        cvPositionNoiseM: 0.14,
        cvMinutesTracked: 71.5,
        // Played the whole 90, all of it filmed, and the tracker held them for
        // 71.5 of those minutes — a share of 0.79. Above the floor on purpose:
        // the preview should show the clean version of the coverage sentence,
        // and the caveated one is already covered by the team preview's 3.4
        // tracks per player. A fixture where every caveat fires at once teaches
        // nobody which caveat means what.
        cvMinutesOnPitch: 90,
        cvMinutesFilmed: 90,
        cvTrackedShare: 71.5 / 90,
        cvTouchTimes: OUR_SHOTS.map((s) => s.video_s),
        // Three fragments. Below the threshold that adds the "lost and refound
        // you" caveat, so the clean version of the note is what shows — the
        // caveated one is already covered by the team preview's 3.4.
        cvClusterCount: 3,
        cvHeatmap: sampleHeatmap(),
        cvAttackingEnd: 'right',
        cvShotMap: mine,
        cvCalibrationErrorM: 0.42,
        // Nobody has reviewed a match that never happened, and false is
        // what a real report carries until a coach opens the review tool
        // and changes something. Set rather than left out because the
        // browser writes this field on every publish: a fixture missing it
        // is a fixture one key short of the document it stands in for.
        cvReviewed: false,
        // Nobody was linked to two figures on screen at once in a match that never happened.
        cvFiguresClash: null,
        cvMinutesCovered: null,
        // The preview's footage is the whole match.
        cvMatchMinutes: 90,
    };
}

/**
 * A season of published reports for one player, newest first.
 *
 * `playerSeason` hands them back in that order and the season chart reverses
 * them itself, so a fixture in any other order would preview a season running
 * backwards and every assertion about it would still pass.
 *
 * Eight matches, and deliberately not eight clean ones. Two were never filmed
 * and one was filmed and tracked for six minutes, because those are the two
 * things a real season is full of and they are exactly what the chart has to
 * refuse to draw through. A fixture of eight good matches would preview a
 * feature that does not exist.
 *
 * The **order** of the gaps was chosen rather than sprinkled. The chart joins
 * consecutive measured matches and never draws across a gap, so a fixture with
 * a gap between every measured pair renders as five loose dots and proves only
 * half the rule. This one has two runs of adjacent filmed matches and two
 * separate breaks, so both halves of that behaviour show up in the preview.
 *
 * The story in the numbers is a player whose work rate climbed across the
 * season while her passing wobbled and then held — a shape worth being able to
 * see, and the reason for drawing rates rather than adding totals up.
 */
export function sampleSeason() {
    const played = (n, opponent, date, extra) => ({
        isSample: true,
        matchId: `sample-${n}`,
        opponentName: opponent,
        matchDate: date,
        minutesPlayed: extra.minutesPlayed ?? 90,
        goals: extra.goals || 0,
        assists: extra.assists || 0,
        yellowCards: 0,
        redCards: 0,
        fouls: extra.fouls || 0,
        ...extra,
    });

    // Oldest first here because that is the order the story reads in; reversed
    // on the way out so the fixture matches what the database returns.
    const season = [
        // A run of two, so the chart has a segment to draw.
        played(1, 'Hillsborough', '2026-03-14', {
            goals: 0, cvMinutesTracked: 42, cvDistanceM: 3700, cvTouches: 48,
            cvPassesAttempted: 31, cvPassesCompleted: 24, cvTopSpeedKmh: 25.9,
        }),
        played(2, 'Montgomery', '2026-03-21', {
            goals: 1, cvMinutesTracked: 48, cvDistanceM: 4290, cvTouches: 55,
            cvPassesAttempted: 38, cvPassesCompleted: 29, cvTopSpeedKmh: 26.3,
        }),
        // Nobody brought a camera. Not a zero, and not a missing match.
        played(3, 'Princeton', '2026-03-28', { goals: 0, assists: 1, minutesPlayed: 78 }),
        // And a second run, either side of the break.
        played(4, 'West Windsor', '2026-04-04', {
            goals: 0, cvMinutesTracked: 58, cvDistanceM: 5300, cvTouches: 71,
            cvPassesAttempted: 44, cvPassesCompleted: 33, cvTopSpeedKmh: 26.8,
        }),
        played(5, 'Notre Dame', '2026-04-11', {
            goals: 1, cvMinutesTracked: 66, cvDistanceM: 6250, cvTouches: 84,
            cvPassesAttempted: 52, cvPassesCompleted: 41, cvTopSpeedKmh: 27.1,
        }),
        // Filmed, and the tracker lost her after six minutes. Every figure in
        // this row is real and none of them is a match.
        played(6, 'Steinert', '2026-04-18', {
            goals: 0, cvMinutesTracked: 6, cvDistanceM: 520, cvTouches: 8,
            cvPassesAttempted: 5, cvPassesCompleted: 4, cvTopSpeedKmh: 24.1,
        }),
        played(7, 'Allentown', '2026-04-25', { goals: 2 }),
        played(8, 'Robbinsville', '2026-05-02', {
            goals: 0, assists: 2, cvMinutesTracked: 74, cvDistanceM: 7350,
            cvTouches: 101, cvPassesAttempted: 66, cvPassesCompleted: 54,
            cvTopSpeedKmh: 28.0,
        }),
    ];

    return season.reverse();
}

// ------------------------------------------- a match with substitutions in it
//
// The substitution block needs three things a coach's real match usually has
// and the other fixtures deliberately do not: stints, both teams' events, and a
// clock that reaches past half-time. `samplePassEvents` is one team's passes
// over half an hour and is exactly right for a passing network — a network of
// two teams' passes would be two networks — so this is its own fixture rather
// than a widening of that one.
//
// Four changes, chosen so the preview shows all four things the block can say
// rather than four rows of the same thing:
//
//   45:00  at the interval — listed, never measured
//   58:20  measured, and the one swing large enough to survive the noise test
//   78:00  measured, and a draw, which is what most changes look like
//   89:30  a double change, grouped into one row, and refused: there are only
//          two and a half minutes of match left to compare against

const SAMPLE_SUB_MATCH_END_S = 92 * 60;

/** The clock this fixture's stints and events agree on. */
export function sampleSubClock() {
    return {
        videoOffsetS: 42,
        secondHalfVideoS: 42 + 45 * 60 + 13 * 60,
        secondHalfClockS: 45 * 60,
        matchEndS: SAMPLE_SUB_MATCH_END_S,
        window: { start_s: 0, end_s: 42 + SAMPLE_SUB_MATCH_END_S + 13 * 60 },
    };
}

/**
 * A roster shaped like `teams/{t}/matches/{m}/roster`, carrying stints only.
 *
 * Names, not initials: the block prints who came on, and "S. I." beside a
 * possession share reads as an abbreviation the reader is expected to decode.
 */
export function sampleSubRoster() {
    const start = (name) => ({ playerName: name, stints: [{ inS: 0, outS: null }] });
    const swap = (name, offS) => ({ playerName: name, stints: [{ inS: 0, outS: offS }] });
    const on = (name, inS) => ({ playerName: name, stints: [{ inS, outS: null }] });

    return [
        start('Rae Nkemelu'), start('Jo Marchetti'), start('Kit Osei'),
        start('Ada Fenwick'), start('Bo Lindqvist'),
        swap('Sam Iyer', 45 * 60),
        on('Priya Raman', 45 * 60),
        swap('Dee Okafor', 58 * 60 + 20),
        on('Marcus Bell', 58 * 60 + 20),
        swap('Ren Achebe', 78 * 60),
        on('Tess Vogel', 78 * 60),
        // Two at once, thirty seconds apart on the tablet: one decision, and
        // one row.
        swap('Val Sorensen', 89 * 60 + 30),
        on('Ines Duarte', 89 * 60 + 30),
        swap('Cass Ide', 90 * 60),
        on('Noor Haddad', 90 * 60),
    ];
}

/**
 * Both teams' on-ball events across the whole match, in video seconds.
 *
 * Generated from a share that changes at the two moments worth seeing rather
 * than hand-listed: the block counts events, and a hundred and fifty of them a
 * window is what makes its noise test answer anything at all. Written out one
 * by one they would be a thousand lines of fixture nobody would ever check.
 *
 * The share runs at 46% for most of the match, climbs to 68% for exactly the
 * ten minutes after 58:20 and settles back — a twenty-two point swing, which is
 * comfortably over the twelve points this many events can resolve, so the
 * preview shows one real read rather than four "within chance" rows. It falls
 * back before 78:00 so that change reads as the draw it is meant to be, rather
 * than picking up the end of somebody else's good spell.
 */
export function sampleSubEvents() {
    const { videoOffsetS, secondHalfVideoS, secondHalfClockS } = sampleSubClock();
    const toVideo = (clockS) => (clockS >= secondHalfClockS
        ? secondHalfVideoS + (clockS - secondHalfClockS)
        : clockS + videoOffsetS);

    // One on-ball event every four seconds between the two sides, which is
    // roughly what a pipeline that sees the ball produces and is the rate the
    // window arithmetic was sized against.
    const STEP_S = 4;
    const shareAt = (clockS) => (
        clockS >= 58 * 60 + 20 && clockS < 68 * 60 + 20 ? 0.68 : 0.46
    );

    const events = [];
    let n = 0;
    for (let clockS = 20; clockS < SAMPLE_SUB_MATCH_END_S; clockS += STEP_S) {
        // Deterministic and evenly spread, so the fixture reads the same on
        // every machine and the counts are the share rather than a sample of it.
        n += 1;
        const ours = ((n * shareAt(clockS)) % 1) < shareAt(clockS);
        events.push({
            id: `sample-sub-${n}`,
            type: n % 47 === 0 ? 'shot' : 'pass',
            timestampS: toVideo(clockS),
            team: ours ? 'team_a' : 'team_b',
            confidence: 0.7,
            inPlay: true,
            xg: n % 47 === 0 ? 0.09 : null,
        });
    }
    return events;
}
