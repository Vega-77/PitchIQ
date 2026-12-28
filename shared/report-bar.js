/**
 * The bar for showing a stat (session step 4.6, docs/stat-bar.md).
 *
 * The run decides, on every match, whether each video stat is shown, shown as a
 * floor ("the video saw at least N"), or hidden with a one-line reason
 * (`pitchiq/stat_bar.py`, published as `statBar` on the summary). This module is
 * how the pages read it; like the other report parts it imports nothing but
 * them, so the Node suites load it straight from disk. Every function treats a report without a `statBar` —
 * one published before the bar existed — as all shown, so an old match draws as
 * it always did.
 *
 * The per-player rules of the owner's B6 live here too, because they need the
 * sub log and only the site has it: distance only for a player tracked for at
 * least `TRACKED_SHARE_FLOOR` of their filmed minutes, metres a minute only from
 * `MPM_MIN_MINUTES` tracked minutes.
 */

import { TRACKED_SHARE_FLOOR } from './report-clock.js?v=193';

const SHOWN = 'shown';
export const FLOOR = 'floor';
export const HIDDEN = 'hidden';

const ALL_SHOWN = Object.freeze({ state: SHOWN, text: '' });

/**
 * One stat's `{ state, text }` on this match. `text` is the reason a hidden stat
 * gives, the label a floor carries, or a note on a shown one.
 */
export function statState(bar, key) {
    return bar?.stats?.[key] || ALL_SHOWN;
}

export function isHidden(bar, key) {
    return statState(bar, key).state === HIDDEN;
}

/**
 * Whether the video's own reading of a shot's result may be printed.
 *
 * The owner's B3 hides shots on target, goals and saves from the video until
 * they are checked. The shot log still lists every shot for a coach to mark, but
 * "video read it as saved" is the same figure under another name, so it goes
 * when any of the three is hidden. A report with no bar shows it, as it always did.
 */
export function videoResultsShown(bar) {
    return !['on_target', 'saves', 'goals'].some((key) => isHidden(bar, key));
}

/**
 * The video's reading of an event's result ("saved", "goal"), or null where the bar hides it.
 * A pass's "completed" is not a shot result and is always passed through; a shot's is the
 * same figure the hidden rows would have shown, so every page that prints an event's outcome
 * (the review strip, the viewer's moment list) asks here rather than printing `outcome`.
 */
export function shownOutcome(type, outcome, bar) {
    if (!outcome) return null;
    if (type === 'shot' && !videoResultsShown(bar)) return null;
    return outcome;
}

/**
 * Team rows (`teamStatRows`, each carrying its `bar` key) under the bar.
 *
 * A hidden row loses its figures and keeps its reason as `hidden`, which
 * `groupStats` turns into a "Not shown" line under its group rather than a gap
 * nobody can explain. A row that had no figure to hide stays out of that line:
 * there was nothing to show. A floor row's figures say "at least".
 */
export function barRows(rows, bar) {
    if (!bar) return rows || [];
    return (rows || []).map((row) => {
        if (!row?.bar) return row;
        const { state, text } = statState(bar, row.bar);
        if (state === HIDDEN) {
            const had = row.value != null || row.themValue != null;
            return had ? {
                ...row, value: null, themValue: null, usN: null, themN: null,
                hidden: text,
            } : null;
        }
        if (state === FLOOR) {
            const least = (v) => (v == null ? null : `at least ${v}`);
            return { ...row, value: least(row.value), themValue: least(row.themValue),
                floor: text };
        }
        return row;
    });
}

function linesByText(items, lead) {
    const byText = new Map();
    for (const { label, text } of items) {
        if (!byText.has(text)) byText.set(text, []);
        if (!byText.get(text).includes(label)) byText.get(text).push(label);
    }
    return [...byText].map(([text, labels]) => `${lead}: ${labels.join(', ')}. ${text}`);
}

/**
 * The "Not shown" lines of a group: one per reason, naming the stats it hid.
 */
export function hiddenLines(hidden) {
    return linesByText(hidden || [], 'Not shown');
}

/**
 * The "At least" lines of a group's floor rows: one per label, naming the
 * stats it covers, so a floor is never read as the whole count (B3).
 */
export function floorLines(rows) {
    const floors = (rows || []).filter((row) => row?.floor);
    return linesByText(floors.map((row) => ({ label: row.label, text: row.floor })), 'At least');
}

/**
 * Each `cv` field of a player's report and the stat it stands on. A player
 * never reads the team document, so a hidden stat's fields are published as
 * null rather than drawn and hidden. `pitchiq/stat_bar.py::PLAYER_FIELDS` is
 * the twin, for the pipeline's own publish.
 */
const PLAYER_FIELDS = Object.freeze({
    cvTouches: 'touches',
    cvTouchTimes: 'touches',
    cvPassesAttempted: 'passes',
    cvPassesCompleted: 'pass_accuracy',
    cvPassesUnknown: 'pass_accuracy',
    cvCarries: 'carries',
    cvTackles: 'tackles',
    cvInterceptions: 'interceptions',
    cvRecoveries: 'recoveries',
    cvShots: 'shots',
    cvXg: 'xg',
    cvShotMap: 'shot_map',
    cvDistanceM: 'running', cvSeenDistanceM: 'running', cvSeenS: 'running',
    cvTopSpeedKmh: 'top_speed',
    cvSprintCount: 'sprints',
    cvAccelerations: 'bursts',
    cvTopAcceleration: 'bursts',
    cvHeatmap: 'player_position',
});

/** A player's `cv` fields with every hidden stat's fields nulled. */
export function barPlayerFields(fields, bar) {
    if (!bar || !fields) return fields;
    const out = { ...fields };
    for (const [field, key] of Object.entries(PLAYER_FIELDS)) {
        if (field in out && isHidden(bar, key)) out[field] = null;
    }
    // The seen shots can stay while their chance ratings go: then every mark
    // loses its xG, so the player's map draws them one size, as the coach's does.
    if (Array.isArray(out.cvShotMap) && isHidden(bar, 'xg')) {
        out.cvShotMap = out.cvShotMap.map((mark) => ({ ...mark, xg: null, xg_header: null }));
    }
    return out;
}

/**
 * A player's distance, only when the video held them for at least
 * `TRACKED_SHARE_FLOOR` of their filmed minutes (B6: hidden below, where it
 * used to carry a note). An unknown share hides it too: a total over an
 * unknown part of a match says nothing about the match.
 */
export function distanceShown(distanceM, trackedShare) {
    if (distanceM == null || trackedShare == null) return null;
    return trackedShare >= TRACKED_SHARE_FLOOR ? distanceM : null;
}
