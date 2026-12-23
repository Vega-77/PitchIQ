// Figures of one player that were on screen at the same time.
//
// Part of `report.js`, which re-exports it. Pure: no DOM, no database.
//
// One person cannot be in two places, so two figures linked to one player that overlap for
// long usually mean one link is wrong. This is the one rule for that, read by the warning
// under a figure on the linking page, the minutes beside a linked player, the match report's
// player table and the player's own page.

// The longest gap `pitchiq/identity.py` will bridge, and so the largest overlap two figures can
// show while still being one person seen either side of it: above this the pair is a clash.
export const BRIDGE_S = 2.0;

/** The same, said to the player on their own page. */
export const OVERLAP_SENTENCE_OWN = 'Two of the figures that followed you were on screen at the same time, '
    + 'so one of them may be someone else.';

/** The one sentence said wherever a coach sees the minutes or metres a minute of such a player. */
export const OVERLAP_SENTENCE = 'Two of this player\u2019s figures were on screen at the same time, '
    + 'so one of them may be someone else.';

const spanOf = (c) => [c?.first_seen_s ?? 0, Math.max(c?.first_seen_s ?? 0, c?.last_seen_s ?? 0)];

/** Seconds two figures were on screen together (their first-to-last-seen spans overlap by). */
export function pairOverlapS(a, b) {
    const [a0, a1] = spanOf(a);
    const [b0, b1] = spanOf(b);
    return Math.max(0, Math.min(a1, b1) - Math.max(a0, b0));
}

/**
 * How one player's figures overlap: `{ overlapS, longestS, clash }`. `overlapS` is the time
 * counted more than once (three figures together for a minute are two minutes: their spans add up
 * to that much more than the time they cover), `longestS` the largest overlap of any
 * pair, and `clash` is true when that is above `BRIDGE_S`: the row warning's own threshold.
 */
export function overlapOf(figures) {
    const list = (figures || []).filter(Boolean);
    let longestS = 0;
    for (let i = 0; i < list.length; i += 1) {
        for (let j = i + 1; j < list.length; j += 1) {
            longestS = Math.max(longestS, pairOverlapS(list[i], list[j]));
        }
    }
    // Time under two or more spans: sweep the span ends.
    const edges = list.flatMap((c) => {
        const [a, b] = spanOf(c);
        return b > a ? [[a, 1], [b, -1]] : [];
    }).sort((x, y) => x[0] - y[0] || x[1] - y[1]);
    let depth = 0;
    let since = 0;
    let overlapS = 0;
    for (const [at, step] of edges) {
        if (depth >= 2) overlapS += (depth - 1) * (at - since);
        depth += step;
        since = at;
    }
    return { overlapS, longestS, clash: longestS > BRIDGE_S };
}
