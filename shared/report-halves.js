// Which half of a whole game each tracked figure is in, from the report itself.
//
// Part of `report.js`, which re-exports it. Pure: no DOM, no database.
//
// A figure never spans the break (`cached_report.merge` keeps each half's figures apart), so a
// link on a first-half figure says nothing about the second half. The page needs to know where
// the halves are in the video, in the clock the figures' `first_seen_s`/`last_seen_s` use, and
// it must not depend on a kick-off time the coach may never have saved. In order of trust:
//
//   1. `cv.halves`, which a merged report carries (`[{ start_s, end_s }, ...]`).
//   2. A report made before that: the break is the difference between the window's span and
//      `durationS` (a merged window spans both halves and the break; one half's span is its
//      length), and it must show up as a gap in the figures' spans of about that size. A long
//      stoppage inside a half moves neither, so it is not taken for half-time.
//   3. The coach's saved kick-off, only as a last resort.
//   4. Otherwise `unsure`, and the page says each half needs its own links, never "every player".

// The shortest break taken as half-time. Shorter gaps are a stoppage or a lost camera.
const MIN_BREAK_S = 240;
// A window this much longer than the footage it holds is a window over a break.
const SPAN_SLACK_S = 60;

const finite = Number.isFinite;

/** The largest gap in the union of the figures' spans: `{ from, to }`, or null with none. */
function biggestGap(clusters) {
    const spans = (clusters || [])
        .filter((c) => finite(c?.first_seen_s) && finite(c?.last_seen_s) && c.last_seen_s > c.first_seen_s)
        .map((c) => [c.first_seen_s, c.last_seen_s])
        .sort((a, b) => a[0] - b[0]);
    let best = null;
    let reach = null;
    for (const [a, b] of spans) {
        if (reach != null && a > reach && (!best || a - reach > best.to - best.from)) {
            best = { from: reach, to: a };
        }
        reach = reach == null ? b : Math.max(reach, b);
    }
    return best;
}

const ordered = (ranges) => ranges.every(
    ([a, b], i) => finite(a) && finite(b) && b > a && (i === 0 || a >= ranges[i - 1][1]),
);

/**
 * The periods of the video the report covers: `{ kind, ranges, source }`.
 *
 * `kind` is 'periods' (`ranges` are `[startS, endS]`, two for a whole game, more with extra
 * time), 'one' (one half, nothing to split), or 'unsure' (a break is likely but cannot be
 * placed safely). `source` says where the answer came from: 'report', 'window' or 'saved'.
 * `cv` is the published summary (`halves`, `window`, `durationS`), `clusters` every figure,
 * `clock` the match's `matchClockMap` (used last).
 */
export function reportHalves({ cv, clusters, clock }) {
    const listed = (cv?.halves || []).map((h) => [h?.start_s, h?.end_s]);
    if (listed.length >= 2 && ordered(listed)) {
        return { kind: 'periods', ranges: listed, source: 'report' };
    }

    const w = cv?.window || {};
    const span = finite(w.start_s) && finite(w.end_s) ? w.end_s - w.start_s : null;
    const breakS = span != null && finite(cv?.durationS) ? span - cv.durationS : null;
    if (breakS != null && breakS < SPAN_SLACK_S) return { kind: 'one', ranges: [], source: 'window' };

    const gap = biggestGap(clusters);
    const real = gap && gap.to - gap.from >= MIN_BREAK_S ? gap : null;
    if (breakS != null && breakS >= MIN_BREAK_S && real && real.to - real.from >= breakS / 2) {
        return {
            kind: 'periods', source: 'window',
            ranges: [[w.start_s, real.from], [real.to, w.end_s]],
        };
    }

    // Nothing in the report says. The saved kick-off, if the figures sit on both sides of it.
    if (clock?.knowsSecondHalf && finite(clock.secondHalfVideoS)) {
        const kick = clock.secondHalfVideoS;
        const sides = new Set((clusters || []).map((c) => (c?.first_seen_s ?? 0) < kick));
        if (sides.size === 2) {
            return { kind: 'periods', ranges: [[-Infinity, kick], [kick, Infinity]], source: 'saved' };
        }
        if (!real && breakS == null) return { kind: 'one', ranges: [], source: 'saved' };
    }
    // No sign of a break at all (or none that could be one): one half. A sign that cannot be
    // placed (a gap but no window to weigh it against, or a window a little long): unsure.
    if (!real && (breakS == null || breakS < MIN_BREAK_S) && !(breakS != null && breakS >= SPAN_SLACK_S)) {
        return { kind: 'one', ranges: [], source: 'window' };
    }
    return { kind: 'unsure', ranges: [], source: null };
}

/** The index of the range a figure starts in, or -1. */
export function periodIndexOf(ranges, cluster) {
    const at = cluster?.first_seen_s ?? 0;
    return ranges.findIndex(([a, b]) => at >= a - 1 && at < b);
}

/**
 * The index of the period a figure belongs to, always an answer: where it starts, else (a figure
 * that starts in the break, or before the first period) the last period that began before it.
 * `ranges` are the periods of `reportHalves`. For listing figures under their half; the
 * coverage count keeps `periodIndexOf`, where a figure outside every period counts for none.
 */
export function halfIndexOf(ranges, cluster) {
    const at = periodIndexOf(ranges, cluster);
    if (at >= 0) return at;
    const start = cluster?.first_seen_s ?? 0;
    let found = 0;
    ranges.forEach(([from], i) => { if (start >= from) found = i; });
    return found;
}

export const HALF_ROW_LABELS = ['First half', 'Second half', 'Extra time', 'Extra time, second half'];

/**
 * A warning with its half's tag shown the way a coach reads it.
 *
 * A whole game is two halves' reports joined (`cached_report.merge`), and it puts each half's
 * tag in front of that half's warnings: "ww1: the ball was not located ...". `source` is the
 * report's own list of those tags, "ww1+ww2", in half order. Only a warning that starts with
 * exactly one of them and a colon is changed ("First half: the ball was not located ..."); a
 * sentence that merely contains such a tag, or sits beside them, is left as it was.
 *
 * A report of one half has one source, "wbt1", and its warnings still start with that tag. It is
 * left out and the sentence starts with a capital letter ("A ball holder was identifiable ...").
 * The same care: only exactly that tag and a colon at the start, nothing else is touched.
 */
export function halfWarning(text, source) {
    const tags = typeof source === 'string' ? source.split('+') : [];
    if (typeof text !== 'string') return text;
    if (tags.length === 1) {
        const rest = tags[0] && text.startsWith(`${tags[0]}: `) ? text.slice(tags[0].length + 2) : '';
        return rest ? rest[0].toUpperCase() + rest.slice(1) : text;
    }
    if (tags.length < 2) return text;
    const at = tags.findIndex((tag) => tag && text.startsWith(`${tag}: `));
    if (at < 0) return text;
    return `${HALF_ROW_LABELS[at] || `Period ${at + 1}`}: ${text.slice(tags[at].length + 2)}`;
}
