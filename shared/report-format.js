// Small helpers the other report-*.js modules share. None of them is part
// of `report.js`'s public face, so nothing re-exports them.

export const num = (value) => (
    typeof value === 'number' && Number.isFinite(value) ? value : null
);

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
