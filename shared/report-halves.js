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
export const MIN_BREAK_S = 240;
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

export const PERIOD_LABELS = ['First half', 'Second half', 'Extra time', 'Extra time, second half'];
