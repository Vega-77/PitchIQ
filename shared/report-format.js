// Small helpers the other report-*.js modules share. None of them is part
// of `report.js`'s public face, so nothing re-exports them.

export const num = (value) => (
    typeof value === 'number' && Number.isFinite(value) ? value : null
);

/**
 * A match document's score, or null when nobody entered one.
 *
 * A match is stored as 0-0 from the moment it is set up, and publishing one nobody tagged
 * keeps it at 0-0, so the two noughts alone say nothing. They are a result only when a
 * tablet ran the match (`status` has left 'scheduled') or a goal is on either side.
 */
export function matchScore(match) {
    const us = num(match?.scoreUs);
    if (us == null) return null;
    const them = num(match?.scoreThem) ?? 0;
    if (us + them > 0 || match.status !== 'scheduled') return { us, them };
    return null;
}

/**
 * Whether a match's log gives its score: it has a goal, or the tablet started the match (a
 * period was tapped) and either ran it to full time or has no entered score to overrule. A
 * stray foul, or a kick-off tapped by mistake, does not turn a stored 3-2 into 0-0.
 */
export function hasTagLog(log, match) {
    const entries = log || [];
    if (entries.some((e) => e.type === 'goal')) return true;
    if (!entries.some((e) => e.kind === 'period')) return false;
    if (entries.some((e) => e.type === 'full_time')) return true;
    return (num(match?.scoreUs) ?? 0) + (num(match?.scoreThem) ?? 0) === 0;
}

/**
 * The score the coach's screens show for one match: the tags where there are any, else a score
 * the match holds, else null. The 0-0 a match is set up with is not one until its reports have
 * gone out.
 */
export function shownScore(match, counts, log) {
    if (hasTagLog(log, match)) return { us: counts?.us?.goal ?? 0, them: counts?.them?.goal ?? 0 };
    const stored = matchScore(match);
    return stored && (match.finalized || stored.us + stored.them > 0) ? stored : null;
}

/** A match the tablet started and never ended: its status is stuck in a half or the break. */
export function neverEnded(match, log) {
    return ['first_half', 'halftime', 'second_half'].includes(match?.status) && hasTagLog(log, match);
}

/**
 * Whether anybody tagged the match a player's report is about. A report says so itself; an
 * older one does not, and carries no status, so it is read from what tagging leaves behind: a
 * period in the timeline, or a count. The score is no evidence: one can be entered without a
 * log. A report from before either was saved is taken at its word.
 */
export function reportTagged(report) {
    if (typeof report?.tagged === 'boolean') return report.tagged;
    if (report?.timeline === undefined && report?.teamCounts === undefined) return true;
    const some = (values) => values.some((v) => (num(v) ?? 0) > 0);
    return (report.timeline || []).some((e) => e.type !== 'sub')
        || some(Object.values(report.teamCounts?.us || {}))
        || some(Object.values(report.teamCounts?.them || {}))
        || some([report.goals, report.assists, report.fouls, report.yellowCards,
            report.redCards]);
}

/** A player report's score, or null when nobody entered one. */
export function reportScore(report) {
    const us = num(report?.scoreUs);
    if (us == null) return null;
    const them = num(report.scoreThem) ?? 0;
    // A report that says whether it was tagged holds a score only when one is known. An older
    // one holds 0-0 for a match nobody scored.
    const old = typeof report.tagged !== 'boolean';
    if (old && us + them === 0 && !reportTagged(report)) return null;
    return { us, them };
}

export const share = (value) => (value == null ? null : `${Math.round(value * 100)}%`);

// `ui.js` has a `plural`, and this module imports nothing on purpose so that
// the pure test suites can load it. Two words is a cheaper duplication than an
// import that would take those suites' reason for existing with it.
export const count = (n, word, plural = `${word}s`) => `${n} ${n === 1 ? word : plural}`;

// The share of passes whose result may go unseen before a pass accuracy is
// withheld. The same rule as `pitchiq/events.py::known_rate` (the owner's D1,
// docs/stat-dictionary.md), so a page never prints a rate Python refused.
const MAX_UNKNOWN_SHARE = 0.5;

/**
 * Completed passes over the passes whose result was seen, 0..1, or null.
 *
 * Null when nothing was attempted, when no result was seen, or when more than
 * half the results went unseen: a rate from the few that were seen would speak
 * for passes nobody saw. `unknown` is absent on reports from before 24 Nov
 * 2026, and then this is the plain completed-over-attempted it always was.
 */
export function passRate(completed, attempted, unknown = 0) {
    const tried = attempted || 0;
    const unseen = unknown || 0;
    const known = tried - unseen;
    if (tried <= 0 || known <= 0 || unseen > tried * MAX_UNKNOWN_SHARE) return null;
    return (completed || 0) / known;
}

/**
 * Whether a side's counts of completed passes can be shown: false when more than
 * half its passes have no visible result, the same line as `passRate`.
 *
 * Progressive passes and the final-third and box entries count completed passes
 * only (the owner's D2). With most landings unseen those are floors, and the
 * owner chose on 24 Nov 2026 to hide them rather than print a floor as a count.
 * Reports from before then have no `passes_unknown`, and show as before.
 */
export function passResultsSeen(side) {
    const tried = side?.passes_attempted || 0;
    return (side?.passes_unknown || 0) <= tried * MAX_UNKNOWN_SHARE;
}

// Shots on target, saves and save percentage wait on session step 4.4 (the
// owner's D5): from one camera the ball's height is a guess, so a shot over
// the bar and one under it look alike. Hidden, not zeroed, until 4.4 says
// they can be told apart; the pipeline still publishes them.
export const SHOT_RESULTS_SHOWN = false;
