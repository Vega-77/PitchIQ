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

import { halfWarning, HALF_ROW_LABELS } from './report-halves.js?v=178';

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
        re: /^some players show up as several figures in the list, so link every figure that is the same player, or their minutes and distance will come out too low$/i,
    },
    {
        kind: 'rows',
        re: /^per-player rows: (\d+) of (\d+) track clusters kept, the ones tracked for ([\d.]+) min or more; team figures count every one$/i,
    },
    { kind: 'oldpossession', re: /^self-check \(possession\): (\d+) spells, [\d.]+ s each on average: (under|over) /i },
];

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
        if (m) return { kind: rule.kind, m, at, text };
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
                    + `starting at ${when(Number(item.m[2]))})`;
            });
            const unchecked = list.map((i) => /no tagged log/i.test(i.m[4]));
            const why = unchecked.every(Boolean)
                ? ' With nothing tagged, nothing explains them.'
                : unchecked.some(Boolean) ? '' : ' Nothing that was tagged explains them.';
            const joined = clauses.length > 1
                ? `${clauses.slice(0, -1).join(', ')} and ${clauses.at(-1)}` : clauses[0];
            return `The video lost the ball for long stretches: ${joined}.${why} `
                + 'Nothing in those stretches reached the possession or territory figures or the event list.';
        },
        holder: () => {
            const list = of('holder');
            const pct = (item) => `${item.m[1]}%`;
            const same = new Set(list.map(pct)).size === 1;
            const span = same || list.length === 1 ? `${pct(list[0])} of frames`
                : list.map((item) => `${pct(item)} of the ${halfName(item.at)}`).join(' and ');
            return `The video could tell which team had the ball in only ${span}, `
                + 'so the possession split rests on little play.';
        },
        several: () => 'Players show up as several figures, each only a piece of a player: link every '
            + 'figure that is the same player, or their minutes and distance come out too low.',
        tracks: () => {
            const list = of('tracks');
            const counts = list.map((item) => `${item.m[1]}${inHalf(item, total)}`).join(' and ');
            return `The video followed ${counts} separate pieces for about 22 players, `
                + 'so a per-player figure is a piece of a player, not a total.';
        },
        rows: () => of('rows').map((item) => {
            const half = inHalf(item, total);
            const [, keep, all, min] = item.m;
            return `The player list${half} shows the ${plural(Number(keep), 'figure')} followed for `
                + `${min} min or more, of ${all}; the team figures count all ${all}.`;
        }).join(' '),
        oldpossession: () => {
            const n = Number(of('oldpossession')[0].m[1]);
            const pieces = `${n} separate piece${n === 1 ? '' : 's'}`;
            return of('oldpossession')[0].m[2].toLowerCase() === 'under'
                ? `The video lost sight of the ball too often: possession came out as ${pieces}.`
                : 'The video kept a player on the ball through stoppages: possession came out as '
                    + `only ${pieces} for the time the ball was seen.`;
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
        if (item.kind === 'tracks' && of('several').length) continue;
        shown.push(said[item.kind]());
    }

    const reworded = items.some((i) => i.kind);
    const folded = reworded ? (warnings || []).map((text) => halfWarning(text, source)) : [];
    return { shown, folded };
}
