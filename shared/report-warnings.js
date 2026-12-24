// The run's warnings, said for a coach.
//
// Part of `report.js`, which re-exports it. Pure: no DOM, no database.
//
// A run writes its warnings in the pipeline's own words, once per half in a whole game
// ("eb1: 3845 tracks for a match with ~22 players — per-player figures are fragments, not
// totals"). Most of what a coach has to take from them is a handful of facts about how to read
// a number, and the same fact twice for two halves is one fact. `plainWarnings` says the known
// ones in plain words, the halves together, times as minutes, and leaves every line it does not
// know exactly as the run wrote it (a warning is never dropped because nothing here knew it).
//
// Each known sentence says only what its check measures. The checks are:
//   - no tagged log (pitchiq/pipeline.py): stoppages count as possession.
//   - ball not located (pitchiq/ball_visibility.py `blindness_warnings`): the longest of the
//     stretches with no ball and no explanation, and how many more like it; nothing in them
//     reached possession, territory or the events.
//   - a ball holder identifiable (pitchiq/pipeline.py): the share of frames in which a team
//     could be named as holding the ball, warned when it is low.
//   - tracks for ~22 players, and "some players show up as several figures": identity broke up
//     into many pieces, so a per-player figure is a piece.
//   - per-player rows (pitchiq/experiments/cached_report.py): the player list keeps only the
//     figures followed for a minimum time; the team figures count every one.
//   - the possession self-check, as it used to be written ("self-check (possession): 531
//     spells, 4.1 s each on average: under 5 s, ...").

import { halfWarning, HALF_ROW_LABELS } from './report-halves.js?v=188';

const DASH = '[\\u2014\\u2013-]';

const RULES = [
    { kind: 'nolog', re: /^no tagged log supplied, so stoppages count as possession/i },
    {
        kind: 'lost',
        re: /^the ball was not located for (\d+)s from (\d+)s(?:, and (\d+) more like it)?, (with nothing tagged to explain it|and with no tagged log there is nothing that could explain it)\. Nothing in that stretch reached possession, territory or the event list$/i,
    },
    { kind: 'holder', re: /^a ball holder was identifiable in only (\d+)% of frames$/i },
    {
        kind: 'tracks',
        re: new RegExp(`^(\\d+) tracks for a match with ~22 players\\s*${DASH}\\s*per-player figures are fragments, not totals$`, 'i'),
    },
    {
        kind: 'several',
        re: /^some players show up as several figures in the list, so (?:link every figure that is the same player, or their minutes and distance will come out too low|one link per player in each half they played says who is who; their minutes and distance then count only the time that figure was followed)$/i,
    },
    {
        kind: 'rows',
        re: /^per-player rows: (\d+) of (\d+) track clusters kept, the ones tracked for ([\d.]+) min or more; team figures count every one$/i,
    },
    {
        kind: 'merged',
        re: new RegExp(`^(\\d+) tracks merged into (\\d+) clusters \\([\\d.]+ tracks each\\)\\s*${DASH}\\s*per-player figures are fragments until a human confirms the mapping$`, 'i'),
    },
    { kind: 'oldpossession', re: /^self-check \(possession\): (\d+) spells, ([\d.]+) s each on average: (under|over) /i },
    // The sentences the run itself writes now (run_checks.plain_possession), with or without the
    // closing words an earlier run left off. Same three groups as above: count, (unused), side.
    {
        kind: 'oldpossession',
        re: /^the video lost sight of the ball too often: possession came out as ()(\d+) separate pieces?(?:, too many to be real)?\.?$/i,
        side: 'under',
    },
    {
        kind: 'oldpossession',
        re: /^the video kept a player on the ball through stoppages: possession came out as only ()(\d+) separate pieces? for the time the ball was seen(?:, too few to be real)?\.?$/i,
        side: 'over',
    },
];

/**
 * How much of the match something took, in words: "about half of the match", "about a third",
 * or "about 60%". `ball` is `{ noBallS, totalS }` from the run's own quality figures; null with
 * nothing to go on, or when it was a small part (the lines below it say enough then).
 */
export function shareWords(ball) {
    const lost = Number(ball?.noBallS);
    const total = Number(ball?.totalS);
    if (!(lost > 0) || !(total > 0)) return null;
    const p = Math.min(1, lost / total);
    if (p < 0.1) return null;
    const named = [[1 / 4, 'a quarter'], [1 / 3, 'a third'], [1 / 2, 'half'], [2 / 3, 'two thirds'], [3 / 4, 'three quarters']]
        .find(([at]) => Math.abs(p - at) <= 0.05);
    const of = ball.unit || 'match';
    if (named) return `about ${named[1]} of the ${of}`;
    return p >= 0.95 ? `nearly all of the ${of}` : `about ${Math.round(p * 20) * 5}% of the ${of}`;
}

const halfName = (i) => (HALF_ROW_LABELS[i] || `Period ${i + 1}`).toLowerCase();

/** "1 min 7 s", "45 s": a length of time in words. */
function lengthText(seconds) {
    const total = Math.round(seconds || 0);
    if (total < 60) return `${total} s`;
    const mins = Math.floor(total / 60);
    const rest = total % 60;
    return rest ? `${mins} min ${rest} s` : `${mins} min`;
}

const mmss = (seconds) => {
    const total = Math.max(0, Math.floor(seconds || 0));
    return `${String(Math.floor(total / 60)).padStart(2, '0')}:${String(total % 60).padStart(2, '0')}`;
};

const plural = (n, one, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;

function parse(text, tags) {
    let at = -1;
    let body = String(text ?? '');
    const found = tags.findIndex((tag) => tag && body.startsWith(`${tag}: `));
    if (found >= 0) {
        at = found;
        body = body.slice(tags[found].length + 2);
    }
    for (const rule of RULES) {
        const m = rule.re.exec(body);
        if (m) return { kind: rule.kind, m: rule.side ? [m[0], m[2], null, rule.side] : m, at, text };
    }
    return { kind: null, m: null, at, text };
}

/**
 * Where in the match a set of warnings applies: '' for the whole match (one report, an untagged
 * line, or every half), else "the first half" / "the second half".
 */
function where(items, total) {
    if (total <= 1 || items.some((i) => i.at < 0)) return '';
    const halves = [...new Set(items.map((i) => i.at))].sort((a, b) => a - b);
    if (halves.length >= total) return '';
    return `the ${halves.map(halfName).join(' and the ')}`;
}

/** Each item's half, said in front of its figures: "in the first half", or '' for a single report. */
const inHalf = (item, total) => (total > 1 && item.at >= 0 ? ` in the ${halfName(item.at)}` : '');

/**
 * The warnings of a report, `{ shown, folded }`.
 *
 * `shown` is what a coach reads: the known warnings in plain words (the halves together), and
 * every other warning as the run wrote it with its half's tag turned into the half. `folded` is
 * every line as the run wrote it (the tag turned into the half), for a fold under the list; it
 * is empty when nothing was reworded, so a report of unknown lines shows no fold.
 *
 * `source` is the report's own list of tags, "ww1+ww2", in half order (see `halfWarning`).
 * `when(videoS)` says a position in the footage as the page reads it (a match minute, or the
 * half and the time into it, `clock.stamp`); without it, minutes and seconds of the video.
 */
export function plainWarnings(warnings, source, options = {}) {
    const { when = mmss } = options;
    // `options.ball`: `{ noBallS, totalS }`, the run's seconds with no ball over the seconds it covered.
    const tags = typeof source === 'string' ? source.split('+') : [];
    const total = Math.max(1, tags.length);
    const items = (warnings || []).map((text) => parse(text, tags));
    const of = (kind) => items.filter((i) => i.kind === kind);

    const said = {
        nolog: () => {
            const here = where(of('nolog'), total);
            return `Nobody tagged ${here || 'this match'}, so pauses in play count as possession`
                + `${here ? ' there' : ''}: a throw-in reads as the taker holding the ball.`;
        },
        lost: () => {
            const list = of('lost');
            const clauses = list.map((item) => {
                const more = Number(item.m[3] || 0);
                return `${1 + more}${inHalf(item, total) || ' in all'} (the longest ${lengthText(Number(item.m[1]))}, `
                    + `from ${when(Number(item.m[2]))})`;
            });
            // "of the match" for a whole game; one half's report is "of the footage".
            const share = shareWords(options.ball && { unit: total > 1 ? 'match' : 'footage', ...options.ball });
            const joined = clauses.length > 1
                ? `${clauses.slice(0, -1).join(', ')} and ${clauses.at(-1)}` : clauses[0];
            const lead = share
                ? `The video did not see the ball for ${share}, including long stretches: `
                : 'The video lost the ball for long stretches: ';
            return `${lead}${joined}. The possession and territory figures and the event list leave those stretches out.`;
        },
        holder: () => {
            const list = of('holder');
            const pct = (item) => `${item.m[1]}%`;
            const same = new Set(list.map(pct)).size === 1;
            // The share of the time a team could be named, so it is said as a share of the time,
            // and of the half it was measured in when only that half warned.
            let span;
            if (total > 1 && list.length === 1 && list[0].at >= 0) {
                span = `${pct(list[0])} of the ${halfName(list[0].at)}`;
            } else if (same) {
                span = `${pct(list[0])} of ${list.length > 1 ? 'each half' : 'the time'}`;
            } else {
                span = list.map((item) => `${pct(item)} of the ${halfName(item.at)}`).join(' and ');
            }
            return `The video could tell which team had the ball in only ${span}, `
                + 'so the possession split rests on little play.';
        },
        several: () => 'Players show up as several figures, so one figure is often only a piece of a '
            + 'player. One link per player in each half they played says who is who; their minutes '
            + 'and distance then count only the time that figure was followed.',
        tracks: () => {
            const list = of('tracks');
            const counts = list.map((item, i) => `${item.m[1]}${i ? '' : ' separate pieces'}`
                + `${inHalf(item, total)}`).join(' and ');
            return `The video followed ${counts} for about 22 players, `
                + 'so a per-player figure is a piece of a player, not a total.';
        },
        merged: () => {
            const [, pieces, figures] = of('merged')[0].m;
            return `The video followed ${pieces} separate pieces and grouped them into ${figures} `
                + 'figures, so a figure is only a piece of a player, not a total. One link per '
                + 'player in each half they played says who is who; their minutes and distance '
                + 'then count only the time that figure was followed.';
        },
        rows: () => of('rows').map((item) => {
            const half = inHalf(item, total);
            const [, keep, all, min] = item.m;
            return `The player list${half} shows the ${plural(Number(keep), 'figure')} followed for `
                + `${min} min or more, of ${all}; the team figures count all ${all}.`;
        }).join(' '),
        oldpossession: () => {
            // Only what the check measures: the number of pieces. Its "4.5 s each" is the time the
            // ball was seen over the pieces, not how long a piece lasted, so it is never repeated.
            const [, count, , side] = of('oldpossession')[0].m;
            const n = Number(count);
            const pieces = `${n} separate piece${n === 1 ? '' : 's'}`;
            return side.toLowerCase() === 'under'
                ? `The video lost sight of the ball too often: possession came out as ${pieces}`
                    + `${n > 1 ? ', too many to be real' : ''}.`
                : 'The video kept a player on the ball through stoppages: possession came out as '
                    + `only ${pieces} for the time the ball was seen, too few to be real.`;
        },
    };

    const shown = [];
    const doneKinds = new Set();
    for (const item of items) {
        if (!item.kind) {
            shown.push(halfWarning(item.text, source));
            continue;
        }
        if (doneKinds.has(item.kind)) continue;
        doneKinds.add(item.kind);
        // The per-run count of pieces is the same fact as "several figures", said without the
        // advice, so it is said alone only where the advice is missing.
        if ((item.kind === 'tracks' || item.kind === 'merged') && of('several').length) continue;
        // The merged line says the same and more.
        if (item.kind === 'tracks' && of('merged').length) continue;
        shown.push(said[item.kind]());
    }

    const reworded = items.some((i) => i.kind);
    const folded = reworded ? (warnings || []).map((text) => halfWarning(text, source)) : [];
    return { shown, folded };
}
