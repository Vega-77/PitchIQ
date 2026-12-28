// What a player's own report may carry.
//
// Part of `report.js`, which re-exports it.

import { count, passRate, reportScore } from './report-format.js?v=193';
import { knownMinutes } from './report-clock.js?v=193';
import { CONFIRMED_STATUS, REJECTED_STATUS, EDITED_STATUS } from './report-review.js?v=193';
import { correctedShotMarks } from './report-shots.js?v=193';
import { barPlayerFields } from './report-bar.js?v=193';
import { overlapOf, OVERLAP_SENTENCE, OVERLAP_SENTENCE_OWN } from './report-overlap.js?v=193';

// What a player is allowed to see of a match they played in.
//
// This module imports nothing but the other report-*.js files, which is
// deliberate. It decides which names and which events cross from the coach's
// record into a document a sixteen-year-old can read, and that decision should
// be testable on its own — not reachable only through a module that opens a
// Firestore connection at import time.
//
// The rule it enforces: a player sees everything they did, plus the goals.
// Goals get named because they are shouted across a pitch and announced to
// everyone present; that justification does not extend to anything else. No
// teammate's minutes, no teammate's fouls, and above all no teammate's cards —
// one minor's disciplinary record is not something to publish to another minor.
//
// Labels are built here rather than on the player's page. That is the
// mechanism, not a convenience: the portal never receives the roster, so the
// only name that can reach it is one this function chose to write.

// A player's report may carry at most this many timeline entries. A tagged
// match produces a few dozen; the cap exists so a runaway log cannot push a
// document towards Firestore's 1MB limit and fail the whole publish batch —
// which would block every player's report, not just one.
const MAX_TIMELINE = 120;

// Touch timestamps kept per player. A full match is thousands; both the
// document size limit and the readability of a timeline strip run out long
// before that.
export const MAX_TOUCH_TIMES = 400;

// Counting stats add up across a player's clusters. Speed does not — a player
// who hit 31 km/h in one fragment did not hit 62 across two.
// The answer to "who is this tracked figure?" when the answer is "nobody" — a
// referee, a substitute warming up, somebody's dad on the touchline.
//
// It lives in `byCluster` alongside real player ids rather than in a field of
// its own because the cvMapping rules pin that document to exactly three keys
// (`firestore.rules`), and a fourth would need a rules change to store the same
// judgement. It is a real answer to the same question, not a missing one, which
// is why it is not just left blank: blank means "not looked at yet", and a
// coach who has ruled a figure out should not be asked again.
//
// Every reader has to skip it. There are two, and both are marked.
export const NOT_A_PLAYER = '__not_a_player';

const SUMMED = [
    'touches', 'passes_attempted', 'passes_completed', 'passes_unknown', 'carries',
    'tackles', 'interceptions', 'recoveries', 'shots', 'goals', 'xg',
    'distance_m', 'sprint_count', 'sprint_distance_m', 'minutes_tracked',
    // Bursts add across fragments the way sprints do. A cluster that could not
    // answer publishes null and is skipped below rather than adding zero, so a
    // player whose fragments were all too short or too noisy ends with no
    // figure instead of with a figure of none.
    'accelerations',
];
// Taken at the worst fragment, not averaged: a player assembled from a clean
// track and a jittery one is only as trustworthy as the jittery one, and an
// average would hide it behind the clean one.
// The hardest burst joins them for the same reason the top speed does: the
// peak of two fragments is the peak of the player, and a sum would credit
// somebody who was substituted on twice with twice the acceleration.
const MAXED = ['top_speed_kmh', 'position_noise_m', 'top_acceleration_ms2'];

/**
 * The minutes a player's figures cover together, counting any moment once.
 *
 * `parts` is one `{ minutes, startS, endS }` per figure: the minutes it was tracked and the
 * span it was seen over (`first_seen_s`..`last_seen_s` of its cluster row). The answer is worked
 * out stretch by stretch and added up. A stretch is a run of figures whose spans chain into one
 * another; the first half's figures and the second half's can never chain (a figure ends at
 * half-time), so a stretch is a half, or part of one. In each stretch:
 *
 *   tracked minutes added up, minus the time two figures were on screen together,
 *   never below the longest single figure of the stretch, never above the sum.
 *
 * Doing it stretch by stretch matters: the longest-figure floor and the overlap belong to one
 * half, so a duplicate in the first half can no longer eat into the second half's minutes.
 *
 * The overlap comes from the spans (`overlapOf`, the same rule the warning under a figure uses),
 * but a people entry is seen for only part of its span (`seen_s`; its minutes are that, not the
 * span), so the spans' overlap is more than the time both were tracked. The report holds how
 * long each figure was seen, not which stretches, so the overlap is scaled by how much of its
 * span the figures were tracked for: the stretch's tracked minutes over its spans' minutes (1
 * for an old report, whose minutes are its span). That is the share of the overlap that was
 * tracked time, taking the figures to be seen evenly across their spans.
 *
 * Adding a figure never lowers the answer (see the group search below). A figure with no span adds its minutes as they are. `limitS`, the length of the footage the
 * report covers, is a ceiling on the answer: nobody was followed for longer than the report ran.
 *
 * The linking page's chips use this, and so does the player's own page (`cvMinutesCovered`,
 * published beside `cvMinutesTracked`). `cvStatsByPlayer` still adds the figures' minutes and
 * distance together, so a player's metres a minute stays one rate over one set of figures.
 */
export function coveredMinutes(parts, limitS = null) {
    const spanned = [];
    let loose = 0;
    for (const part of parts || []) {
        const minutes = Number.isFinite(part?.minutes) ? part.minutes : 0;
        if (Number.isFinite(part?.startS) && Number.isFinite(part?.endS) && part.endS > part.startS) {
            spanned.push({ minutes, first_seen_s: part.startS, last_seen_s: part.endS });
        } else {
            loose += minutes;
        }
    }
    // Never lower with another figure: the answer is the best any group of the figures supports
    // (what some of them cover, the rest cover at least), found over every group up to
    // `MAX_GROUPED` figures and over each figure left out beyond that. Without it a wide, sparse
    // figure that chains two stretches together can pull the floor of both down to one.
    const n = spanned.length;
    let best;
    if (n <= MAX_GROUPED) {
        best = new Array(1 << n).fill(0);
        for (let mask = 1; mask < (1 << n); mask += 1) {
            let top = coveredBy(spanned.filter((_, i) => mask & (1 << i)));
            for (let i = 0; i < n; i += 1) if (mask & (1 << i)) top = Math.max(top, best[mask ^ (1 << i)]);
            best[mask] = top;
        }
        best = best[(1 << n) - 1] ?? 0;
    } else {
        best = coveredBy(spanned);
        for (let i = 0; i < n; i += 1) best = Math.max(best, coveredBy(spanned.filter((_, j) => j !== i)));
    }
    const minutes = loose + best;
    return Number.isFinite(limitS) && limitS > 0 ? Math.min(minutes, limitS / 60) : minutes;
}

// How many figures of one player `coveredMinutes` tries every group of (2^n groups).
const MAX_GROUPED = 12;

/**
 * The minutes one set of spanned figures covers: stretch by stretch (see `coveredMinutes`), each
 * between its longest figure and its sum, and no more than the stretch is long.
 */
function coveredBy(figures) {
    const sorted = [...figures].sort((x, y) => x.first_seen_s - y.first_seen_s);
    const stretches = [];
    let reach = -Infinity;
    for (const figure of sorted) {
        if (!stretches.length || figure.first_seen_s >= reach) {
            stretches.push({ figures: [figure], from: figure.first_seen_s, to: figure.last_seen_s });
            reach = figure.last_seen_s;
        } else {
            const stretch = stretches[stretches.length - 1];
            stretch.figures.push(figure);
            stretch.to = reach = Math.max(reach, figure.last_seen_s);
        }
    }
    let minutes = 0;
    for (const { figures: list, from, to } of stretches) {
        const sum = list.reduce((s, f) => s + f.minutes, 0);
        const longest = list.reduce((m, f) => Math.max(m, f.minutes), 0);
        const spanMinutes = list.reduce((s, f) => s + (f.last_seen_s - f.first_seen_s) / 60, 0);
        const tracked = spanMinutes > 0 ? Math.min(1, sum / spanMinutes) : 1;
        const together = (overlapOf(list).overlapS / 60) * tracked;
        const covered = Math.min(sum, Math.max(longest, sum - together));
        minutes += Math.max(longest, Math.min(covered, (to - from) / 60));
    }
    return minutes;
}

/**
 * "45 of 93 min": the minutes the video followed a player, out of the length of the footage the
 * report holds (a whole game's two halves, or the one half; `reportLengthS`). Only "45 min" when
 * the report does not say how long it is, or when the length is shorter than the minutes (the
 * two cannot both be right, so nothing is claimed about it).
 */
export function minutesOf(minutes, lengthS) {
    const whole = Number.isFinite(lengthS) && lengthS > 0 ? Math.round(lengthS / 60) : null;
    const followed = Math.round(minutes);
    return whole && whole >= followed ? `${followed} of ${whole} min` : `${followed} min`;
}

/**
 * What a player's "Followed for 45′" is out of: "of the 93 minutes of video" when the report
 * holds how long the footage is (`cvMatchMinutes`), else the plain "of video" and no length (a
 * report published before the length was kept, or one that did not say).
 */
export function followedNote(report) {
    const length = report?.cvMatchMinutes;
    const followed = report?.cvMinutesCovered ?? report?.cvMinutesTracked;
    const whole = Number.isFinite(length) && length > 0 ? Math.round(length) : null;
    return whole && (!Number.isFinite(followed) || whole >= Math.round(followed))
        ? `of the ${whole} minutes of video` : 'of video';
}

/** The sentence for a player report, or a squad's, whose figures were on screen together. */
export function figuresClashNote(card, { own = false } = {}) {
    if (!card?.cvFiguresClash) return '';
    return own ? OVERLAP_SENTENCE_OWN : OVERLAP_SENTENCE;
}

/** How long the footage a report covers is, in seconds: its own length, else its window. */
export function reportLengthS(cv) {
    if (Number.isFinite(cv?.durationS) && cv.durationS > 0) return cv.durationS;
    const span = (cv?.window?.end_s ?? NaN) - (cv?.window?.start_s ?? NaN);
    return Number.isFinite(span) && span > 0 ? span : null;
}

/**
 * Roll the video's tracked figures up into the players a coach named them as.
 *
 * A player can legitimately be several clusters. The tracker loses people when
 * they leave frame, and `pitchiq/identity.py` only re-joins fragments separated by
 * a couple of seconds — anyone who went off and came back later stays split.
 * That is the safe failure: two clusters mapped to one player still sum
 * correctly, whereas a wrong automatic merge would credit one player with
 * another's work and could not be undone.
 *
 * So this is many-to-one on purpose, and the arithmetic has to respect what
 * each stat means. Touches add. Top speed does not.
 */
export function cvStatsByPlayer(tracks, byCluster, options = {}) {
    const byId = new Map((tracks || []).map((t) => [String(t.cluster_id), t]));
    const out = {};

    for (const [clusterId, playerId] of Object.entries(byCluster || {})) {
        if (!playerId || playerId === NOT_A_PLAYER) continue;
        const track = byId.get(String(clusterId));
        if (!track) continue;

        const acc = out[playerId] ||= {
            clusters: [], touchTimes: [], shotMap: [], heatmaps: [],
        };
        acc.clusters.push(Number(clusterId));

        // The pair metres a minute is made from (not with PIQ_RUN_RATE=0): added up, never averaged.
        // A piece with a distance and no pair means the player has no pair.
        if (track.seen_s != null) {
            acc.seen_distance_m = (acc.seen_distance_m ?? 0) + track.seen_distance_m;
            acc.seen_s = (acc.seen_s ?? 0) + track.seen_s;
        } else if (track.distance_m != null) {
            acc.seenPartial = true;
        }
        for (const key of SUMMED) {
            const value = track[key];
            if (value == null) continue;
            acc[key] = (acc[key] ?? 0) + value;
        }
        for (const key of MAXED) {
            const value = track[key];
            if (value == null) continue;
            acc[key] = Math.max(acc[key] ?? 0, value);
        }
        if (Array.isArray(track.touch_times_s)) acc.touchTimes.push(...track.touch_times_s);
        // Their own shots, so a publish can carry the coach's body-part
        // corrections into the player's report. Without these the coach's page
        // would show a corrected total and the player's would show the
        // uncorrected one for the same match.
        if (Array.isArray(track.shot_map)) acc.shotMap.push(...track.shot_map);
        // Kept unmerged, and kept out of `cvReportFields`. Combining occupancy
        // grids needs pitch dimensions and this module has none by design, so
        // the entries travel in the shape `mergeHeatmaps` takes and whoever can
        // import it does the merging. `minutes` is this cluster's own rather
        // than the player's total: that weight is what stops an eight-second
        // fragment counting for as much as a half.
        if (track.heatmap) {
            // `attackingEnd` is the end this cluster's team attacked in its half,
            // when the run said (undefined for a report from before it did).
            acc.heatmaps.push({
                grid: track.heatmap,
                minutes: track.minutes_tracked,
                attackingEnd: track.attacking_end,
            });
        }
    }

    const seen = new Map((options.clusters || []).map((c) => [String(c.cluster_id), c]));
    for (const acc of Object.values(out)) {
        acc.figuresClash = overlapOf(acc.clusters.map((id) => seen.get(String(id)))).clash;
        // The minutes the figures cover together (`coveredMinutes`), kept beside the summed
        // `minutes_tracked`; only where they differ (figures on screen together).
        const covered = coveredMinutes(acc.clusters.map((id) => ({
            minutes: byId.get(String(id))?.minutes_tracked,
            startS: seen.get(String(id))?.first_seen_s,
            endS: seen.get(String(id))?.last_seen_s,
        })));
        if (Number.isFinite(acc.minutes_tracked) && covered < acc.minutes_tracked - 0.05) acc.minutesCovered = covered;
    }

    for (const acc of Object.values(out)) {
        // Clusters arrive in whatever order the mapping was written, so the
        // combined touch list has to be re-sorted before it means anything as
        // a timeline.
        acc.touchTimes.sort((a, b) => a - b);
        acc.shotMap.sort((a, b) => (a.video_s ?? 0) - (b.video_s ?? 0));
        acc.touchTimes = acc.touchTimes.slice(0, MAX_TOUCH_TIMES);
        acc.clusters.sort((a, b) => a - b);
        acc.passAccuracy = passRate(
            acc.passes_completed, acc.passes_attempted, acc.passes_unknown,
        );
    }

    // The coach's verdicts, applied last. See `reviewedCorrections` for what
    // moves and what deliberately does not — and note the order: accuracy is
    // recomputed after the corrections, because a rejected pass changes both
    // halves of that fraction.
    const deltas = reviewedCorrections(
        options.events, options.review, options.clusters, byCluster,
    );
    for (const [playerId, delta] of Object.entries(deltas)) {
        const acc = out[playerId];
        // A correction for somebody with no mapped cluster has nowhere to land.
        // Making one up would invent a player's whole video record out of one
        // retyped tackle, which is worse than losing the correction.
        if (!acc) continue;
        for (const [key, change] of Object.entries(delta)) {
            if (acc[key] == null) continue;
            acc[key] = Math.max(0, acc[key] + change);
        }
        acc.reviewed = true;
        acc.passAccuracy = passRate(
            acc.passes_completed, acc.passes_attempted, acc.passes_unknown,
        );
    }
    return out;
}

// Which published counter each kind of event feeds. `shot` is deliberately
// absent: a shot's fate is already decided by the ledger and carried by
// `correctedShotMarks`, and a second subtraction here would take it off twice.
// `duel` and `clearance` are absent for different reasons, and the difference
// matters to anyone tempted to add them. Duels are published per team and not
// per player, so there is no player figure here to move. Clearances are
// published nowhere and the pipeline never produces one — see
// `HUMAN_ONLY_TYPES` in `pitchiq/events.py`. Either way a retype into one removes
// the original and adds nothing, which is the truth.
const EVENT_COUNTERS = {
    pass: 'passes_attempted',
    carry: 'carries',
    tackle: 'tackles',
    interception: 'interceptions',
    recovery: 'recoveries',
};

/**
 * What the coach's review does to each player's video figures.
 *
 * The review tool's whole purpose is to correct the pipeline, and until now its
 * corrections reached the scorecard and the xG check and **nothing a player
 * ever saw**. A coach could reject thirty phantom passes, watch precision fall,
 * and still publish a report crediting the player with all thirty.
 *
 *     What moves.
 *
 * The event counts, and only the event counts. A rejected pass is a pass that
 * did not happen. A pass retyped as a tackle is one fewer pass and one more
 * tackle. A tackle reassigned to another player moves whole — which is the
 * correction that matters most, because it is how a coach fixes an identity the
 * cluster mapping got wrong without re-doing the mapping.
 *
 *     What does not, and why.
 *
 * Distance, top speed, sprints and bursts come from the *track*, not from the
 * event list. No verdict about an event is a verdict about where a player ran,
 * and subtracting metres because a pass was imaginary would be inventing a
 * correction nobody made. Touches are left alone for the same reason: a touch
 * is a moment the ball's motion changed near a player, and rejecting the event
 * derived from it does not prove the ball never moved.
 *
 *     What stays counted.
 *
 * Everything unreviewed. The review is partial by nature — twelve events out of
 * five hundred — so this starts from the pipeline's totals and subtracts what a
 * human contradicted, rather than starting from nothing and adding what a human
 * confirmed. The other way round, a coach who checked ten events would wipe out
 * the match.
 */
function reviewedCorrections(events, review, clusters, byCluster) {
    const byEvent = review?.byEvent || {};
    if (!events?.length || !Object.keys(byEvent).length) return {};

    // Track id to player, the same walk `whoIs` does on the coach's screen:
    // events carry track ids, the mapping is keyed by cluster.
    const playerOfTrack = new Map();
    for (const cluster of clusters || []) {
        const playerId = (byCluster || {})[String(cluster.cluster_id)];
        if (!playerId || playerId === NOT_A_PLAYER) continue;
        for (const trackId of cluster.track_ids || []) {
            playerOfTrack.set(Number(trackId), playerId);
        }
    }

    const deltas = {};
    const bump = (playerId, key, by) => {
        if (!playerId || !key || !by) return;
        const delta = deltas[playerId] ||= {};
        delta[key] = (delta[key] ?? 0) + by;
    };

    for (const event of events) {
        const decision = byEvent[event.id];
        if (!decision || decision.status === CONFIRMED_STATUS) continue;

        const from = playerOfTrack.get(Number(event.trackId));
        if (!from) continue;

        const claimed = EVENT_COUNTERS[event.type];
        const rejected = decision.status === REJECTED_STATUS;
        const retyped = decision.status === EDITED_STATUS
            && decision.type && decision.type !== event.type;
        const moved = decision.status === EDITED_STATUS
            && decision.playerId && decision.playerId !== from;

        if (!rejected && !retyped && !moved) continue;

        // Off the player it was credited to, under the type it was claimed as.
        bump(from, claimed, -1);
        if (event.type === 'pass' && event.outcome === 'completed') {
            bump(from, 'passes_completed', -1);
        }
        // An unseen result travels the same way, so the rate's denominator
        // moves with the pass (the owner's D1).
        if (event.type === 'pass' && event.outcome === 'unknown') {
            bump(from, 'passes_unknown', -1);
        }
        if (rejected) continue;

        // And back on, wherever the coach put it. A pass retyped into a shot
        // adds nothing: the pipeline never computed a position or an xG for it,
        // so it cannot become a shot anything downstream could use.
        const to = moved ? decision.playerId : from;
        const becomes = EVENT_COUNTERS[retyped ? decision.type : event.type];
        bump(to, becomes, +1);
        if (!retyped && event.type === 'pass' && event.outcome === 'completed') {
            bump(to, 'passes_completed', +1);
        }
        if (!retyped && event.type === 'pass' && event.outcome === 'unknown') {
            bump(to, 'passes_unknown', +1);
        }
    }

    return deltas;
}

// Everything a player's report can hold from the video, including the four
// fields `pitchiq/publish_to_firestore.py` writes and this module does not. Used to blank them
// all when a player has no confirmed mapping.
//
// It has to be a list rather than "whatever this function returns", because the
// publish is a merge now: a key the payload leaves out is a key that keeps
// whatever it had. Before the merge, an unmapped player was cleaned up by the
// overwrite; the same write was also silently deleting the pipeline's heatmaps
// and shot maps on every re-publish, which is the bug that forced the merge.
/**
 * Total xG over a set of marks, or null when not one of them carries a figure.
 *
 * Null rather than zero, matching `shotSummary`: a run from before the model was
 * wired in has no expected goals, which is not the same as no chances. A header
 * the run cannot score is also null and drops out here, which is the point —
 * the player's total then leaves it out exactly as the coach's map does.
 */
function sumXg(marks) {
    const scored = (marks || []).filter((m) => m.xg != null);
    if (!scored.length) return null;
    return Math.round(scored.reduce((sum, m) => sum + m.xg, 0) * 1e4) / 1e4;
}

// The pair metres a minute is made from (not with PIQ_RUN_RATE=0). Absent, not null, on a report without
// it, so its player reports are unchanged. That keeps the two off the clearing list below:
// `publishReports` deletes them where they are absent (`seenPairDeletes` in db.js).
function seenPairFields(stats) {
    if (stats.seen_s == null || stats.seenPartial) return {};
    return {
        cvSeenDistanceM: stats.seen_distance_m,
        cvSeenS: stats.seen_s,
    };
}

const CV_REPORT_KEYS = [
    'cvMinutesOnPitch', 'cvMinutesFilmed', 'cvTrackedShare', 'cvTouches',
    'cvPassesAttempted', 'cvPassesCompleted', 'cvPassesUnknown', 'cvCarries', 'cvTackles',
    'cvInterceptions', 'cvRecoveries', 'cvShots', 'cvXg', 'cvDistanceM',
    'cvTopSpeedKmh', 'cvSprintCount', 'cvAccelerations', 'cvTopAcceleration',
    'cvPositionNoiseM',
    'cvMinutesTracked', 'cvMinutesCovered', 'cvMatchMinutes', 'cvTouchTimes',
    'cvClusterCount', 'cvShotMap', 'cvReviewed', 'cvFiguresClash',
    // Written only by the pipeline, cleared only here.
    'cvHeatmap', 'cvAttackingEnd', 'cvCalibrationErrorM',
];

/**
 * The `cv`-prefixed fields for one player's match report.
 *
 * `coverage` is optional and comes from the roster rather than the pipeline —
 * Python has no sub log and cannot compute it, which is why those fields have
 * no twin in `pitchiq/publish_to_firestore.py::player_report_fields`. Without it the report is
 * exactly what it was before, with the totals unqualified.
 *
 * `shotRows` is the coach's shot ledger. It is what carries a body-part tag
 * through to the player: without it the coach's own page would show a corrected
 * total for a match and the player's page would show the uncorrected one.
 *
 * `bar` is the match's stat bar (`statBar` on the summary, session step 4.6):
 * the fields of a stat hidden on this match go out as null, because a player
 * never reads the team document and so could never be shown the reason. Without
 * one (a report from before the bar) every field is kept.
 *
 * With no stats at all, every video field is explicitly nulled rather than
 * omitted. Omitting them was right while this was an overwrite and is wrong now
 * that it is a merge — a player whose cluster a coach un-mapped would otherwise
 * keep the numbers from before.
 */
export function cvReportFields(stats, coverage = null, shotRows = null, bar = null) {
    if (!stats) return Object.fromEntries(CV_REPORT_KEYS.map((k) => [k, null]));
    if (bar) return barPlayerFields(cvReportFields(stats, coverage, shotRows), bar);
    const num = (v) => (v == null ? null : v);
    const published = stats.shotMap || [];
    const marks = correctedShotMarks(published, shotRows);
    return {
        // How much of this player's own minutes the figures above rest on, so
        // the player's page can say it without re-reading the roster and the
        // window — neither of which a player is allowed to see.
        cvMinutesOnPitch: coverage?.onPitchS == null ? null : coverage.onPitchS / 60,
        cvMinutesFilmed: coverage?.watchedS == null ? null : coverage.watchedS / 60,
        cvTrackedShare: coverage?.share ?? null,
        cvTouches: num(stats.touches),
        cvPassesAttempted: num(stats.passes_attempted),
        cvPassesCompleted: num(stats.passes_completed),
        // The passes whose result was never seen, so a page can leave them out
        // of the rate (the owner's D1).
        cvPassesUnknown: num(stats.passes_unknown),
        cvCarries: num(stats.carries),
        cvTackles: num(stats.tackles),
        cvInterceptions: num(stats.interceptions),
        cvRecoveries: num(stats.recoveries),
        // Counted off the corrected marks for the same reason the xG below is:
        // a shot the coach rejected is not a shot, and a report that dropped it
        // from the map while keeping it in the count would disagree with
        // itself. `published` rather than `marks.length` decides the fallback —
        // otherwise a player whose only shot was rejected would fall back to
        // the pipeline's total and get it handed straight back.
        cvShots: published.length ? marks.length : num(stats.shots),
        // Summed off the corrected marks rather than off the pipeline's own
        // per-track total, so the header tags reach it. Falls back to the
        // pipeline's figure when there are no marks to sum — a report from
        // before shot maps existed still has an xG.
        //
        // Three outcomes, not two, and the middle one is the point. Marks that
        // survive with no xG between them give null: those shots happened and
        // cannot be scored. Marks that were all rejected give **zero**: a coach
        // looked and concluded there were none, which is a measurement rather
        // than an absence, and it is what makes this agree with `cvShots: 0`.
        cvXg: published.length
            ? (marks.length ? sumXg(marks) : 0)
            : num(stats.xg),
        cvShotMap: marks,
        cvDistanceM: num(stats.distance_m),
        ...seenPairFields(stats),
        cvTopSpeedKmh: num(stats.top_speed_kmh),
        cvSprintCount: num(stats.sprint_count),
        cvAccelerations: num(stats.accelerations),
        // How hard the hardest one was. The count above says a player changed
        // gear; this says whether the change was a jog into a stride or a
        // standing start, which is the half of the pair a coach can act on.
        cvTopAcceleration: num(stats.top_acceleration_ms2),
        cvPositionNoiseM: num(stats.position_noise_m),
        cvMinutesTracked: num(stats.minutes_tracked),
        // What the figures cover with any time on screen together counted once; absent when
        // that is the same number. The player's own page shows this, the rate keeps the sum.
        cvMinutesCovered: num(stats.minutesCovered),
        // How long the footage the report covers is, so a page can say "45 of 93 minutes".
        // From the report (`reportLengthS`); null when the report does not say.
        cvMatchMinutes: coverage?.matchS == null ? null : coverage.matchS / 60,
        cvTouchTimes: stats.touchTimes || [],
        // How many tracked fragments this player was assembled from. Shown to
        // the coach, because a player stitched out of nine pieces is a weaker
        // claim than one tracked cleanly throughout.
        cvClusterCount: (stats.clusters || []).length,
        // Whether two of the player's figures were on screen together (`overlapOf`), so a page
        // can say one of them may be someone else. Absent, not false, when they were not.
        cvFiguresClash: stats.figuresClash ? true : null,
        // Whether a human moved any of the counts above. A figure that changed
        // between two visits looks like a bug unless something says a coach
        // changed it — and it travels to the player's own report for the same
        // reason every other caveat does.
        cvReviewed: Boolean(stats.reviewed),
    };
}

/**
 * One sentence about a student's afternoon, for the top of their own report.
 *
 * Here rather than in `player.js` because it is the sentence most likely to be
 * read twice by the person it is about, and every branch of it needs a test.
 *
 * Three things it has to get right, all of them learned the hard way:
 *
 * 1. **Every branch carries its own verb.** The phrases used to be spliced in
 *    after a fixed "You played", which produced *"You played an unused
 *    substitute."* — on the report of the one student most likely to reread it.
 * 2. **Zero minutes is two different afternoons.** `minutesFrom` rounds, so a
 *    substitute who came on with twenty-five seconds left comes back as 0 with
 *    a stint against their name, and a player who never left the bench comes
 *    back as 0 with none. Only `stints` separates them, and telling somebody
 *    who came on that they did not is the same failure as the one this whole
 *    sentence was rewritten for once already. See `whistleFrom`.
 * 3. **"1 minutes"** — the count was interpolated with a hard-coded plural.
 */
export function matchLine(report) {
    const bits = [];
    if (report?.goals) bits.push(count(report.goals, 'goal'));
    if (report?.assists) bits.push(count(report.assists, 'assist'));

    const minutes = knownMinutes(report) ? (report?.minutesPlayed ?? 0) : null;
    // Anything they did is evidence they were on, whatever the clock rounded to.
    const wasOn = (report?.stints || []).length > 0 || bits.length > 0;

    const played = minutes == null
        ? 'You played, but nobody kept the clock'
        : (minutes
            ? `You played ${count(minutes, 'minute')}`
            : (wasOn ? 'You were on for under a minute' : 'You did not get on'));

    const got = bits.length ? ` and got ${bits.join(' and ')}` : '';
    const score = reportScore(report);
    if (!score) return `${played}${got}.`;

    const result = score.us > score.them ? 'Won'
        : score.us < score.them ? 'Lost' : 'Drew';
    return `${result}. ${played}${got}.`;
}

const PERIOD_TEXT = {
    kickoff_1st: 'Kick-off',
    halftime: 'Half-time',
    kickoff_2nd: 'Second half',
    full_time: 'Full time',
};

const MINE_TEXT = {
    foul: 'You conceded a foul',
    offside: 'You were caught offside',
};

/**
 * The moments from a match that belong to `playerId`, plus the goals.
 *
 * `log` and `roster` are the coach's full record. Nothing from either reaches
 * the caller except through the labels built below.
 */
export function playerTimeline(log, roster, playerId) {
    const nameById = new Map((roster || []).map((r) => [r.id, r.playerName]));
    const entries = [];

    for (const e of log || []) {
        const mine = e.playerId === playerId
            || e.assistPlayerId === playerId
            || e.subInId === playerId
            || e.subOutId === playerId;

        if (e.kind === 'period') {
            entries.push({
                clockS: e.matchClockS, type: e.type, mine: false,
                label: PERIOD_TEXT[e.type] || e.type,
            });
            continue;
        }

        if (e.kind === 'sub') {
            if (!mine) continue;
            entries.push({
                clockS: e.matchClockS, type: 'sub', mine: true,
                label: e.subInId === playerId ? 'Came on' : 'Came off',
            });
            continue;
        }

        if (e.kind !== 'event') continue;

        if (e.type === 'goal') {
            const ours = e.side !== 'them';
            const scorer = nameById.get(e.playerId);
            let label;
            if (e.playerId === playerId) label = 'You scored';
            else if (e.assistPlayerId === playerId) label = `You assisted ${scorer || 'the goal'}`;
            else if (!ours) label = 'Goal conceded';
            else label = scorer ? `${scorer} scored` : 'Goal';
            entries.push({ clockS: e.matchClockS, type: 'goal', mine, label });
            continue;
        }

        // Everything else belongs to whoever it happened to, and is shown only
        // to them. This `continue` is the privacy boundary.
        if (!mine) continue;

        const label = e.type === 'card'
            ? `You were booked${e.cardColor === 'red' ? ' — red' : ''}`
            : MINE_TEXT[e.type] || `You: ${e.type.replace(/_/g, ' ')}`;
        entries.push({ clockS: e.matchClockS, type: e.type, mine: true, label });
    }

    return entries
        .sort((a, b) => a.clockS - b.clockS)
        .slice(0, MAX_TIMELINE);
}
