// Who was on and when, video time against the match clock, and how much
// of a match was watched.
//
// Part of `report.js`, which re-exports it.

import { num } from './report-format.js?v=193';
import { reportHalves } from './report-halves.js?v=193';

// ------------------------------------------------- who was on, and when
//
// A tracked figure appears between two moments in the video, and the roster
// knows who was on the pitch between two moments of the match. Those are the
// same question asked on two different clocks, and lining them up turns a
// picker offering all twenty players into one offering the four it could be.
//
// Nothing here filters. It ranks, and the picker groups by the ranking — see
// `clusterRow` in coach/mapping.js for why that distinction is load-bearing.

/** Everyone on the pitch at a given match-clock moment. */
// --------------------------------------------------- when the match ended,
//                                                       and how anyone knows
//
// `matchEndS` closes every open stint, so it decides how many minutes each
// player is recorded as having played. It came out of the tag log as
// `max(matchClockS)`, defaulting to **zero** — and zero is not a final whistle,
// it is the absence of one.
//
// That default is reachable in the most ordinary way there is. `setLineup`
// writes a starter's `{inS: 0, outS: null}` the moment a lineup is set, hours
// before kick-off. So a match that was filmed and processed but that nobody ran
// the tablet for has a full roster of open stints and an empty log — and every
// one of those players was recorded as having played **nought minutes**.
//
// It did not stop there. `trackedCoverage` guards on `matchEndS != null`, which
// zero passes, so a starter came out with `onPitchS` of 0 and `watchedS` of 0;
// `share` then fell to null and `coverageNote` — the sentence that exists to
// explain a shortfall — said nothing at all. `cvReportFields` published
// `cvMinutesOnPitch: 0` beside a real `cvDistanceM` of four kilometres. And the
// player portal, reading `minutesPlayed` of 0, described a starter to their own
// face as **"an unused substitute"**.
//
// The fix is provenance rather than a better default. A whistle that was tagged
// and a whistle that was inferred from the last thing anybody tapped are two
// different facts, and no whistle at all is a third.

/** The match was tagged as finished, so this is when it finished. */
export const FROM_WHISTLE = 'whistle';

/**
 * Nobody tagged full time, so this is the last thing anybody tapped.
 *
 * An underestimate by however long the match ran on afterwards, and only in one
 * direction — which makes it usable and makes saying so compulsory.
 */
export const FROM_LAST_TAG = 'last_tag';

/**
 * When the match ended, and how that was arrived at.
 *
 * Returns `{ matchEndS, source }`, with **both** null when the log holds
 * nothing that can date a whistle. Null rather than zero: the callers all treat
 * an absent end as unanswerable and a zero as a real instant, and it is the
 * second reading that turns a full ninety into nothing.
 */
export function whistleFrom(log) {
    const entries = (log || []).filter((e) => num(e?.matchClockS) != null);
    if (!entries.length) return { matchEndS: null, source: null };

    const whistle = entries.find((e) => e.type === 'full_time');
    if (whistle) {
        return { matchEndS: whistle.matchClockS, source: FROM_WHISTLE };
    }
    return {
        matchEndS: entries.reduce((max, e) => Math.max(max, e.matchClockS), 0),
        source: FROM_LAST_TAG,
    };
}

/**
 * How many minutes a player was on the pitch, or null when nobody can say.
 *
 * Lived in `db.js` until 2026-08-15, where the pure test suites could not
 * reach it — so `tests/flow.test.js` carried a hand-copied second version under
 * a comment reading "mirrors minutesFrom() in shared/db.js", and four tests
 * pinned the copy. Moved here for the same reason `playerTimeline` is here.
 *
 * **A closed stint is still knowable without a whistle.** A player who came off
 * on 60 minutes played sixty of them whether or not anybody tagged full time,
 * so only an *open* stint needs the end of the match. That is most of a
 * substituted squad kept rather than blanked.
 */
export function minutesFrom(stints, matchEndS) {
    if (!stints?.length) return 0;

    let seconds = 0;
    for (const stint of stints) {
        const end = stint.outS ?? matchEndS;
        // Still on the pitch at a whistle nobody recorded. There is no number
        // here, and zero is the one answer that is certainly wrong.
        if (num(end) == null) return null;
        seconds += Math.max(0, end - stint.inS);
    }
    return Math.round(seconds / 60);
}

/**
 * Whether a published report's `minutesPlayed` is a measurement or a stand-in.
 *
 * The document always carries a number — `firestore.rules` requires one, and so
 * does every report written before this question was asked — so the boolean
 * beside it is the only thing that can tell the two apart.
 *
 * **Absent counts as known.** Reports published before `minutesKnown` existed
 * carry real minutes and no flag, and reading that absence as "unknown" would
 * blank whole seasons to fix a handful of matches.
 */
export const knownMinutes = (report) => report?.minutesKnown !== false;

/**
 * What the minutes column is worth, in one sentence, or null when it is fine.
 *
 * Said once under a table rather than per row: on an untagged match every row
 * has the same thing wrong with it, and eleven identical footnotes is a wall a
 * reader learns to skip.
 */
export function minutesNote(source, options = {}) {
    const { second = false, over = true } = options;
    const who = second ? 'you were' : 'anybody was';

    if (source == null) {
        const nobody = second
            ? 'no minutes for you if you were still on at the end'
            : 'no minutes for anyone still on at the end';
        return 'Nobody tagged this match, so there is no clock to say when it '
            + `ended and ${nobody} — not nought minutes, no answer. Anything `
            + 'the video measured was measured all the same.';
    }
    // A match still being played has no final whistle to have tagged, and
    // saying so at every half-time is how a warning becomes wallpaper. The
    // no-log case above is *not* gated on this: a tablet that has recorded
    // nothing by half-time is worth knowing about immediately.
    if (source === FROM_LAST_TAG && !over) return null;

    if (source === FROM_LAST_TAG) {
        return 'Nobody tagged the final whistle, so the match is counted as '
            + `ending at the last thing anybody tapped. If ${who} still on the `
            + 'pitch then, the minutes here are short by however long it ran on '
            + 'afterwards.';
    }
    return null;
}

export function onPitchAt(roster, clockS) {
    const out = new Set();
    for (const entry of roster || []) {
        for (const stint of entry.stints || []) {
            const end = stint.outS ?? Infinity;
            if (stint.inS <= clockS && clockS < end) {
                out.add(entry.id);
                break;
            }
        }
    }
    return out;
}

/**
 * How many seconds of a player's stints overlap a window.
 *
 * `matchEndS` closes an open stint. A stint with `outS === null` means the
 * player was still on when the log ended, not that they played forever.
 *
 * **An unknown match end closes an open stint at the end of the window asked
 * about, not at second zero.** Passing zero used to do the latter, and every
 * caller reads the result as time on the pitch: the cluster picker ranked a
 * whole untagged squad at nought seconds of overlap, so the figure a coach was
 * looking at could not be offered its own player. Whoever genuinely cannot
 * answer — `trackedCoverage` — checks for the null itself before asking.
 */
export function stintOverlapS(stints, startS, endS, matchEndS) {
    if (endS <= startS) return 0;
    let total = 0;
    for (const stint of stints || []) {
        const end = stint.outS ?? (num(matchEndS) ?? endS);
        total += Math.max(0, Math.min(end, endS) - Math.max(stint.inS, startS));
    }
    return total;
}

// ------------------------------------------------- video time vs the match clock
//
// Two clocks, and until now one subtraction related them.
//
// The tablet keeps a match clock: zero at the first kick-off, and **frozen for
// the whole of half-time** — `advancePeriod` in tagging.js stops it at the
// break and restarts it from the same second. The video's clock is a position
// in a file and freezes for nothing; it runs straight through the oranges.
//
// So `clockS = videoS - offsetS` is exact for the first half and wrong for the
// entire second half by however long that break lasted, in both directions at
// once. A goal tagged at 52:30 seeks to a video position somewhere in the
// middle of the interval, and a shot the pipeline found at video 68:00 is
// reported as the 68th minute of a match that was 53 minutes old. Ten to
// fifteen minutes of error on every second-half timestamp in the app, and
// invisible, because both numbers come out looking like plausible minutes.
//
// Fixing it needs exactly one fact the offset does not carry: where in the
// video the second half kicks off. Nothing can derive it. The break's length is
// not in the tag log — the tag log is the thing that froze — so the coach
// supplies it the way they already supply the first offset, and the clock the
// second half restarts on comes from the tablet, which knew it at the time and
// now writes it down.
//
// With both anchors the map is piecewise and exact at each of them. With only
// the offset it degrades to precisely today's behaviour and says so, so a
// caller can decline to quote a match minute it cannot stand behind.

export const FIRST_HALF = 'first_half';
export const HALF_TIME = 'half_time';
export const SECOND_HALF = 'second_half';

// Short names for a half of the footage, in the order the report lists them.
const PERIOD_WORDS = ['1st half', '2nd half', 'extra time', 'extra time, 2nd half'];
// The same halves said inside a sentence: "31:03 into the first half".
const PERIOD_INTO = ['the first half', 'the second half', 'extra time', 'the second half of extra time'];

function mmss(seconds) {
    const total = Math.max(0, Math.floor(Number(seconds) || 0));
    return `${String(Math.floor(total / 60)).padStart(2, '0')}:${String(total % 60).padStart(2, '0')}`;
}

// ------------------------------------------------ is a saved kick-off possible
//
// The halves a report gives for the video are estimates: up to 2.6 minutes out on the games
// where they were checked. A saved second-half kick-off that nobody's half-time tap can check is
// used only this close to where the report starts the second half.
const KICKOFF_SLACK_S = 180;
// This much after the report's second half starts, no estimate explains a kick-off time.
const KICKOFF_LATE_S = 600;
// A saved second-half kick-off this far from the report's estimate is used, and asked about.
const KICKOFF_CHECK_S = 60;
// A first kick-off saved as 0 cannot be one when the halves of the video start this late.
const ZERO_KICKOFF_PLAY_S = 300;

/** Why a second-half kick-off time cannot be used with these halves, or null. */
function secondKickoffFault(kickoffS, offsetS, halves) {
    if (offsetS != null && kickoffS <= offsetS) return 'beforeFirst';
    if (!halves || halves.length < 2) return null;
    if (kickoffS <= halves[0][1]) return 'inFirstHalf';
    if (kickoffS >= halves[1][1]) return 'pastEnd';
    return Math.abs(kickoffS - halves[1][0]) > KICKOFF_SLACK_S ? 'farFromHalf' : null;
}

/**
 * The same, for a time that cannot be right whatever the estimate's error: it is refused when
 * the coach saves it. `offsetS` is null when no first kick-off is saved; `halves` is
 * `videoHalvesOf(match)`.
 */
export function impossibleSecondKickoff(kickoffS, offsetS, halves) {
    if (kickoffS == null) return null;
    if (offsetS != null && kickoffS <= offsetS) return 'beforeFirst';
    if (!halves || halves.length < 2) return null;
    if (kickoffS < halves[0][1] - KICKOFF_SLACK_S) return 'inFirstHalf';
    if (kickoffS >= halves[1][1]) return 'pastEnd';
    return kickoffS > halves[1][0] + KICKOFF_LATE_S ? 'farFromHalf' : null;
}

/** The reason for one of the two answers above, to finish "... because". */
export function kickoffFaultReason(fault, halves, clockText = mmss) {
    if (fault === 'beforeFirst') return 'it is not after the first-half kick-off';
    if (fault === 'inFirstHalf') {
        return 'the video shows the first half still being played then (it ends about '
            + `${clockText(halves[0][1])} into the video)`;
    }
    if (fault === 'pastEnd') {
        return 'it is after the second half ends in the video (about '
            + `${clockText(halves[1][1])} into it)`;
    }
    return `the video shows the second half starting about ${clockText(halves[1][0])} into it `
        + `(${Math.round(halves[1][0])} s), not at that time`;
}

/**
 * The map between a position in the footage and a reading on the match clock.
 *
 * `secondHalfClockS` is what the tablet's clock read when the second half
 * kicked off — which, because it froze at the break, is also what it read when
 * the first half ended. `secondHalfVideoS` is where that same moment sits in
 * the video.
 *
 * A pair that implies a **negative** break is refused outright rather than
 * used. It means one of the two numbers is mistyped, and honouring it would
 * make the map run backwards: two different moments in the footage would map to
 * one reading on the clock, and the marks on the timeline would cross over each
 * other. Today's one-anchor behaviour is wrong by a known amount in a known
 * direction; a non-monotonic clock is wrong in a way nothing downstream could
 * even describe. `inconsistent` is set so the coach can be told which it is,
 * because a silently ignored number reads as a field that does not work.
 *
 * `period` is `null`, never a guess, whenever only the offset is known. Half of
 * the point here is being able to say "this is a position in the footage, not a
 * match minute".
 */
export function matchClockMap(options = {}) {
    const {
        videoOffsetS = 0, secondHalfVideoS = null, secondHalfClockS = null,
        // False when no kick-off offset was ever saved. That is not the same as one saved as
        // 0: a missing offset leaves the first half's minutes unknown, a saved 0 is a kick-off
        // at the start of the file.
        offsetKnown = true,
        // Where play starts in the video, given only when it rules out a kick-off saved as 0.
        zeroPlayS = null,
        // A kick-off saved as 0 with no halves to check it against (see `videoStamp`).
        zeroUnchecked = false,
    } = options;
    const given = Array.isArray(options.periods) ? options.periods : [];
    const rangesOk = given.every((r) => num(r?.[0]) != null && num(r?.[1]) != null);
    // Two or more halves, or (only with no kick-off saved) the one half a one-half report has.
    const spans = rangesOk && (given.length >= 2 || (!offsetKnown && given.length === 1))
        ? given.map((r) => [Number(r[0]), Number(r[1])]) : null;

    const offsetS = Number(videoOffsetS) || 0;
    const kickoffS = num(secondHalfVideoS);
    const restartClockS = num(secondHalfClockS);

    // Both halves of the anchor, and a clock that actually ran before it. A
    // second half restarting at 00:00 is not a second half.
    const paired = offsetKnown && kickoffS != null && restartClockS != null && restartClockS > 0;
    const breakS = paired ? (kickoffS - offsetS) - restartClockS : null;
    const inconsistent = paired && breakS < 0;
    const knowsSecondHalf = paired && !inconsistent;
    // Where the halves sit in the video, from the report, and only used while the clock cannot
    // place the second half itself.
    let periods = knowsSecondHalf ? null : spans;
    // A saved second-half kick-off with no half-time tap: the match clock at the restart is not
    // known, but where the half starts in the video is, so its times are counted from there and
    // not from the report's estimate. Only where the saved time is close to that estimate.
    const secondFault = kickoffS != null && periods != null
        ? secondKickoffFault(kickoffS, offsetKnown ? offsetS : null, periods) : null;
    const countedFromSaved = offsetKnown && kickoffS != null
        && !(restartClockS != null && restartClockS > 0)
        && periods != null && periods.length >= 2 && secondFault == null;
    // Where the report starts the second half. Between that and a later saved kick-off, the
    // two disagree about whether the half has begun.
    const estimateS = countedFromSaved ? periods[1][0] : null;
    const reportHalfList = periods;
    if (countedFromSaved) {
        periods = periods.map((r, i) => (i === 1 ? [kickoffS, r[1]] : r));
    }
    // The last period that had begun by this position in the footage, or -1.
    const periodIndex = (videoS) => {
        let at = -1;
        (periods || []).forEach(([from], i) => { if (videoS >= from - 1) at = i; });
        return at;
    };
    // Where the report has begun the second half and the saved kick-off has not.
    const doubtful = (videoS) => estimateS != null && videoS >= estimateS && videoS < kickoffS - 1;
    const pastEnd = (videoS, i) => i >= 0 && i < periods.length - 1 && videoS > periods[i][1] + 30;
    // "1st half, 42:20 in" for one of several halves, "42:20 into the half" for the only one.
    const halfName = (i) => PERIOD_WORDS[i] || `period ${i + 1}`;
    const inHalf = (i, text) => (periods.length === 1 ? `${text} into the half` : `${halfName(i)}, ${text} in`);
    const spanInHalf = (i, from, to, unit = '') => (periods.length === 1
        ? `${from}–${to}${unit} into the half` : `${halfName(i)}, ${from}–${to}${unit} in`);

    return {
        videoOffsetS: offsetS,
        offsetKnown,
        knowsSecondHalf,
        inconsistent,
        // What has been saved or tapped, whether or not the two add up to a second half.
        secondHalfSaved: kickoffS != null,
        countedFromSaved,
        // Why the saved second-half kick-off does not fit the report's halves, and those halves.
        secondFault,
        reportHalves: reportHalfList,
        zeroPlayS,
        restartKnown: restartClockS != null && restartClockS > 0,
        // How long the video spent on the interval. Null when unknown — which
        // is a different thing from a match played without a break.
        breakS: knowsSecondHalf ? breakS : null,
        secondHalfVideoS: knowsSecondHalf ? kickoffS : null,
        secondHalfClockS: knowsSecondHalf ? restartClockS : null,

        /** What the clock read at a position in the footage. */
        toClock(videoS) {
            const v = Number(videoS) || 0;
            if (!knowsSecondHalf) {
                return { clockS: Math.max(0, v - offsetS), period: null };
            }
            if (v >= kickoffS) {
                return { clockS: restartClockS + (v - kickoffS), period: SECOND_HALF };
            }
            const first = v - offsetS;
            // Inside the break the clock really did read the same second the
            // whole time, so that is what is returned — with the period saying
            // it is a frozen reading rather than a moment in a half.
            if (first >= restartClockS) {
                return { clockS: restartClockS, period: HALF_TIME };
            }
            return { clockS: Math.max(0, first), period: FIRST_HALF };
        },

        /** Where in the footage the clock read this.
         *
         * The restart's own second belongs to the second half: a `kickoff_2nd`
         * tag and the `halftime` tag before it share a clock reading, and of the
         * two positions that could mean, the restart is the one worth seeking
         * to.
         */
        toVideo(clockS) {
            const c = Math.max(0, Number(clockS) || 0);
            if (knowsSecondHalf && c >= restartClockS) {
                return kickoffS + (c - restartClockS);
            }
            return Math.max(0, c + offsetS);
        },

        /** Which half a position in the footage falls in, or null. */
        periodAt(videoS) {
            return this.toClock(videoS).period;
        },

        /** The halves of the footage when the clock cannot place the second half, else null. */
        periods,

        /**
         * Whether the reading at this position is a minute of the match. False with no kick-off
         * saved (the first half's clock is not known), and in a half after the first with no
         * second-half kick-off saved.
         */
        isMatchMinute(videoS) {
            if (!periods) return offsetKnown;
            const v = Number(videoS) || 0;
            return offsetKnown && periodIndex(v) <= 0 && !doubtful(v);
        },

        /**
         * A position in the footage, said for a coach.
         *
         * A match minute where the clock knows it; "half-time" in the break; and, in a half whose
         * kick-off was never saved, the half and the time into it ("2nd half, 06:52 in"), counted
         * from where the report says that half starts in the video. Running the first half's
         * clock through the break would put a second-half minute late by as long as the break
         * lasted, and a first half with no offset saved would read the video's own time as a
         * match minute. With no halves to count from, the time is a position in the video.
         */
        stamp(videoS, clockText = mmss, inSentence = false) {
            const v = Number(videoS) || 0;
            const read = this.toClock(v);
            if (read.period === HALF_TIME) return 'half-time';
            if (!periods) return offsetKnown ? clockText(read.clockS) : `${clockText(v)} into the video`;
            if (doubtful(v)) {
                return `${clockText(v)} into the video`;
            }
            const i = periodIndex(v);
            if (pastEnd(v, i)) return 'half-time';
            if (i <= 0 && offsetKnown) return clockText(read.clockS);
            const j = Math.max(0, i);
            const text = clockText(Math.max(0, v - periods[j][0]));
            if (inSentence && periods.length > 1) return `${text} into ${PERIOD_INTO[j] || `period ${j + 1}`}`;
            return inHalf(j, text);
        },

        /**
         * `stamp` for a moment the video found, on a page that may not know which half it is in:
         * a match minute or a half's time only where that is certain, else the video's own time.
         * With no halves in the report, only a half-time tap proves a moment is in the first.
         */
        videoStamp(videoS, clockText = mmss) {
            const v = Number(videoS) || 0;
            const video = `${clockText(v)} into the video`;
            if (offsetKnown && v < offsetS) return video;
            // The site used to save 0 for a box nobody filled, so only a second half anchored
            // on its own kick-off is known here.
            if (zeroUnchecked && !(knowsSecondHalf && v >= kickoffS)) return video;
            if (knowsSecondHalf || periods) return this.stamp(v, clockText);
            const beforeBreak = offsetKnown && !inconsistent && restartClockS != null
                && v - offsetS < restartClockS;
            return beforeBreak ? clockText(v - offsetS) : video;
        },

        /** Whether `videoStamp` here is a half's time counted from the report's estimate. */
        fromEstimate(videoS) {
            const v = Number(videoS) || 0;
            if (!periods || (offsetKnown && v < offsetS) || doubtful(v)) return false;
            const i = periodIndex(v);
            if (pastEnd(v, i) || (offsetKnown && i <= 0)) return false;
            return !(countedFromSaved && i === 1);
        },

        /**
         * `stamp` for a time that stands inside a sentence ("from 31:03 into the first half"). The
         * short form ("1st half, 31:03 in") is for lists and tables.
         */
        stampInSentence(videoS, clockText = mmss) {
            return this.stamp(videoS, clockText, true);
        },

        /** Two positions as one span: "12:03–31:40", or "2nd half, 02:30–40:21 in". */
        stampRange(fromS, toS, clockText = mmss) {
            const a = Number(fromS) || 0;
            const b = Number(toS) || 0;
            if (!periods) {
                return offsetKnown
                    ? `${clockText(this.toClock(a).clockS)}–${clockText(this.toClock(b).clockS)}`
                    : `${clockText(a)}–${clockText(b)} into the video`;
            }
            if (doubtful(a) && doubtful(b)) return `${clockText(a)}–${clockText(b)} into the video`;
            const sa = this.stamp(a, clockText);
            const sb = this.stamp(b, clockText);
            if (sa === 'half-time' && sb === 'half-time') return 'half-time';
            const ia = Math.max(0, periodIndex(a));
            const ib = Math.max(0, periodIndex(b));
            if (sa !== 'half-time' && sb !== 'half-time' && ia === ib
                && !doubtful(a) && !doubtful(b)) {
                if (ia === 0 && offsetKnown) {
                    return `${clockText(this.toClock(a).clockS)}–${clockText(this.toClock(b).clockS)}`;
                }
                const from = periods[ia][0];
                return spanInHalf(ia, clockText(Math.max(0, a - from)), clockText(Math.max(0, b - from)));
            }
            return `${sa} – ${sb}`;
        },

        /** Whole minutes of a span, for a bar: "12–18'", or "2nd half, 3–9 min in". */
        minuteRange(fromS, toS) {
            const a = Number(fromS) || 0;
            const b = Number(toS) || 0;
            const min = (s) => Math.max(0, Math.round(s / 60));
            if (!periods) {
                return offsetKnown
                    ? `${min(this.toClock(a).clockS)}–${min(this.toClock(b).clockS)}'`
                    : `${min(a)}–${min(b)} min into the video`;
            }
            const ia = Math.max(0, periodIndex(a));
            const ib = Math.max(0, periodIndex(b));
            // Across the break, or where its two ends cannot both be placed, neither a match
            // minute nor a half's is true of the whole stretch.
            if (ia !== ib || pastEnd(b, ib) || doubtful(a) || doubtful(b)) {
                return `${min(a)}–${min(b)} min into the video`;
            }
            if (ia >= 1 || !offsetKnown) {
                const from = periods[ia][0];
                return periods.length === 1
                    ? `${min(a - from)}–${min(b - from)} min into the half`
                    : `${halfName(ia)}, ${min(a - from)}–${min(b - from)} min in`;
            }
            return `${min(this.toClock(a).clockS)}–${min(this.toClock(b).clockS)}'`;
        },
    };
}

/**
 * The clock map for a match document, or for a player's copy of one.
 *
 * Both carry the same three fields under the same names — `pushVideoToReports`
 * makes sure of it — so the coach's screen, the half-time view and the player
 * portal cannot end up converting the same moment differently. Which was the
 * previous state of affairs by accident rather than by design: they each did
 * the same subtraction separately, and they were each wrong by the same
 * fifteen minutes, so nothing ever disagreed loudly enough to notice.
 */
/**
 * What the two numbers beside the video link add up to, in a sentence.
 *
 * Four states, and the one worth the most is the first: a coach who has never
 * filled the second field in has no reason to suspect anything is wrong, since
 * the timestamps they get look like ordinary minutes. So the absence is stated
 * as a consequence — moments placed as if the match never stopped — rather than
 * as a blank field.
 *
 * `clockText` is passed in rather than imported: the report-*.js files import
 * only each other, by design, so the whole of it can be tested without a DOM,
 * and `renderMatchVideo` already takes its formatter the same way.
 */
export function clockMapNote(inputs = {}, clockText = (s) => `${Math.round(s)}s`) {
    const {
        videoOffsetS = 0, secondHalfVideoS = null, halfTimeClockS = null, halvesKnown = false,
        // The clock map's own answers about these two numbers (see `clockFromMatch`), and the
        // report's halves.
        secondFault = null, zeroPlayS = null, halves = null,
        // True while what is in the boxes is not what the match holds.
        unsaved = false,
    } = inputs;

    if (zeroPlayS != null) {
        const half = halves?.length === 1 ? 'the half' : 'the first half';
        return {
            tone: 'warn',
            text: (unsaved
                ? `Not saved yet. In this video ${half} starts about ${clockText(zeroPlayS)} `
                    + 'in, so a first-half kick-off of 0 would not be used.'
                : `The first-half kick-off is saved as 0, but in this video ${half} starts `
                    + `about ${clockText(zeroPlayS)} in, so 0 is not used.`)
                + ' Type when the kick-off is, in seconds, or clear the box.',
        };
    }

    const impossible = impossibleSecondKickoff(num(secondHalfVideoS), num(videoOffsetS), halves);
    if (impossible) {
        return {
            tone: 'warn',
            text: 'The second-half kick-off cannot be right, because '
                + `${kickoffFaultReason(impossible, halves, clockText)}. Correct it or clear `
                + 'the box.',
        };
    }

    if (num(secondHalfVideoS) == null && halvesKnown) {
        return {
            tone: 'muted',
            text: 'Without this, second-half moments are shown as the time into the '
                + 'second half of the video, not as a minute of the match.',
        };
    }
    if (num(secondHalfVideoS) == null) {
        return {
            tone: 'muted',
            text: 'Without this, second-half moments are placed as if the match '
                + 'never stopped — every one of them lands late by however long '
                + 'the break ran.',
        };
    }
    if (videoOffsetS === null) {
        return {
            tone: 'warn',
            text: 'Save the first-half kick-off as well. Without it the second-half one is '
                + 'not used.',
        };
    }

    // Used, but far enough from where the report puts the restart to be worth a second look.
    const estimate = halves?.length >= 2 ? halves[1][0] : null;
    const check = estimate != null && Math.abs(secondHalfVideoS - estimate) > KICKOFF_CHECK_S
        ? ` This is ${clockText(secondHalfVideoS)} into the video (${Math.round(secondHalfVideoS)} s), `
            + 'but the video report starts the second half about '
            + `${clockText(estimate)} into it (${Math.round(estimate)} s), so check your time `
            + 'against the video.'
        : '';

    if (num(halfTimeClockS) == null || halfTimeClockS <= 0) {
        // `secondHalfCounted` is the clock map's own answer: it used the saved time.
        if (inputs.secondHalfCounted) {
            const counted = 'from this kick-off (\u201c2nd half, 06:52 in\u201d), not as minutes '
                + 'of the match';
            return {
                tone: check ? 'warn' : 'muted',
                text: (unsaved
                    ? `Not saved yet. Once saved, second-half times will count ${counted}, because `
                        + 'nobody tapped half-time on the tablet.'
                    : 'Saved. Nobody tapped half-time on the tablet for this match, so '
                        + `second-half times count ${counted}.`) + check,
            };
        }
        if (secondFault) {
            return {
                tone: 'warn',
                text: (unsaved ? 'Not saved yet, and it would not be used, because '
                    : 'Saved, but not used, because ')
                    + `${kickoffFaultReason(secondFault, halves, clockText)}. Second-half times `
                    + `${unsaved ? 'would ' : ''}count from the start of that half in the video.`,
            };
        }
        return {
            tone: 'warn',
            text: (unsaved ? 'Not saved yet, and it would not be used: '
                : 'Saved, but not used: ')
                + 'nobody tapped half-time on the tablet for this match, '
                + 'and there is no video report showing both halves to check this time '
                + 'against. Until then second-half moments read late by the length of the '
                + 'break.',
        };
    }

    const breakS = (secondHalfVideoS - (Number(videoOffsetS) || 0)) - halfTimeClockS;
    if (breakS < 0) {
        return {
            tone: 'warn',
            text: `That puts the second-half kick-off before the first half ended `
                + `— the tablet had the clock at ${clockText(halfTimeClockS)} when `
                + `half-time was tapped. One of these two numbers is wrong, so the `
                + `second half is still being placed without them.`,
        };
    }
    return {
        tone: 'ok',
        text: (unsaved ? `Not saved yet. Half-time would run ${clockText(breakS)} in the footage.`
            : `Half-time ran ${clockText(breakS)} in the footage. Second-half `
                + 'moments are placed across it.') + check,
    };
}

// The halves' starts in the video are placed by eye or fitted from the footage (halves.json): good
// to about a minute, and the fitted ones were up to 2.6 minutes out on the games where it was checked.
export const HALF_START_ESTIMATE = 'The start of a half is estimated from the video, so a time can be a minute or more off the match clock.';
const WHERE_TO_SAVE = 'Save the kick-off under Video link on the match page.';

/**
 * One short sentence on what the times on a match page count from, or null when they are all
 * minutes of the match (or when an old report gives nothing to say about them).
 *
 * Said once per page, because every time the page prints says the same thing about itself.
 */
export function clockBasisNote(clock) {
    if (!clock || clock.knowsSecondHalf) return null;
    const periods = clock.periods;
    if (clock.zeroPlayS != null) {
        const one = periods?.length === 1;
        const from = one
            ? 'the half in the video (\u201c12:03 into the half\u201d)'
            : 'each half in the video (\u201c2nd half, 06:52 in\u201d)';
        return `The kick-off is saved as 0, but in the video ${one ? 'the half' : 'the first half'} starts about `
            + `${mmss(clock.zeroPlayS)} in, so 0 is not used: times count from the start of ${from}. `
            + `${HALF_START_ESTIMATE} ${WHERE_TO_SAVE}`;
    }
    if (!clock.offsetKnown) {
        if (!periods) {
            return 'No kick-off time is saved for this match, so times are positions in the '
                + `video (\u201c12:03 into the video\u201d), not minutes of the match. ${WHERE_TO_SAVE}`;
        }
        return periods.length === 1
            ? 'No kick-off time is saved for this match, so times count from the start of the half '
                + `in the video (\u201c12:03 into the half\u201d). ${HALF_START_ESTIMATE} ${WHERE_TO_SAVE}`
            : 'No kick-off time is saved for this match, so times count from the start of each half '
                + 'in the video (\u201c1st half, 42:20 in\u201d, \u201c2nd half, 06:52 in\u201d). '
                + `${HALF_START_ESTIMATE} ${WHERE_TO_SAVE}`;
    }
    if (periods && periods.length >= 2 && clock.countedFromSaved) {
        return 'Nobody tapped half-time on the tablet for this match, so first-half times are '
            + 'minutes of the match and second-half times count from the saved second-half '
            + 'kick-off (\u201c2nd half, 06:52 in\u201d).';
    }
    if (periods && periods.length >= 2 && !clock.restartKnown && clock.secondFault) {
        return 'The saved second-half kick-off is not used, because '
            + `${kickoffFaultReason(clock.secondFault, clock.reportHalves)}. Second-half times `
            + 'count from the start of that half in the video (\u201c2nd half, 06:52 in\u201d). '
            + `${HALF_START_ESTIMATE} Check it under Video link on the match page.`;
    }
    if (periods && periods.length >= 2 && !clock.restartKnown) {
        return 'Nobody tapped half-time on the tablet for this match, so first-half times are '
            + 'minutes of the match and second-half times count from the start of that half in '
            + `the video (\u201c2nd half, 06:52 in\u201d). ${HALF_START_ESTIMATE}`;
    }
    if (periods && periods.length >= 2 && clock.secondHalfSaved) {
        return 'The saved second-half kick-off is before the first half ended, so it is not '
            + 'used: second-half times count from the start of that half in the video '
            + `(\u201c2nd half, 06:52 in\u201d). ${HALF_START_ESTIMATE} Check it under Video link on the `
            + 'match page.';
    }
    if (periods && periods.length >= 2) {
        return 'No second-half kick-off is saved, so first-half times are minutes of the match '
            + 'and second-half times count from the start of that half in the video '
            + `(\u201c2nd half, 06:52 in\u201d). ${HALF_START_ESTIMATE} Save the second-half kick-off under `
            + 'Video link on the match page.';
    }
    return null;
}

/**
 * Where the halves are in the video, as `[startS, endS]` pairs, or null: from the merged report
 * a coach's match holds, else from the copy of it on a player's report (`videoHalves`).
 */
export function videoHalvesOf(match) {
    const listed = (halves) => (halves || []).map((h) => [num(h?.start_s), num(h?.end_s)])
        .filter(([a, b]) => a != null && b != null);
    if (match?.cv) {
        const found = reportHalves({
            cv: match.cv, clusters: match.cv.identity?.clusters, clock: null,
        });
        if (found.kind === 'periods' && found.source !== 'saved') return found.ranges;
        // A report of one half: where that half starts, used only while no offset is saved.
        const only = listed(match.cv.halves);
        return only.length === 1 ? only : null;
    }
    const copied = listed(match?.videoHalves);
    return copied.length ? copied : null;
}

export function clockFromMatch(match) {
    // Where the halves are in the video. Only a match with a saved second-half kick-off has a
    // clock for the second half; the rest show the half instead.
    const periods = videoHalvesOf(match);
    const saved = num(match?.videoOffsetS);
    // The site used to save 0 for a kick-off box nobody filled. Where the halves of the video
    // start minutes later, that 0 is not the kick-off, whoever wrote it.
    const zeroPlayS = saved === 0 && periods?.length && periods[0][0] > ZERO_KICKOFF_PLAY_S
        ? periods[0][0] : null;
    return matchClockMap({
        videoOffsetS: match?.videoOffsetS ?? 0,
        offsetKnown: saved != null && zeroPlayS == null,
        secondHalfVideoS: match?.secondHalfVideoS ?? null,
        secondHalfClockS: match?.halfTimeClockS ?? null,
        periods,
        zeroPlayS,
        zeroUnchecked: saved === 0 && !(periods?.length >= 2),
    });
}

/**
 * Rank a roster by how well each player's time on the pitch fits a cluster's.
 *
 * The cluster's first and last sightings are in video time and the stints are
 * in match clock, related by `matchClockMap` above — which is piecewise across
 * the break, so a substitute who came on in the second half is scored against
 * the right stretch of footage rather than one shifted by the interval.
 *
 * Returned in full and sorted, never filtered. If that offset is wrong — and it
 * is the single most fiddly number in the app — then every overlap here is
 * wrong too, and a picker that had hidden the non-overlapping players would
 * have hidden the right answer.
 */
export function rankRosterForCluster(roster, cluster, options = {}) {
    const { matchEndS = null } = options;
    const clock = clockOf(options);
    const startS = clock.toClock(cluster?.first_seen_s ?? 0).clockS;
    const endS = clock.toClock(cluster?.last_seen_s ?? 0).clockS;
    const span = Math.max(0, endS - startS);

    return (roster || [])
        .map((entry) => {
            const overlapS = stintOverlapS(entry.stints, startS, endS, matchEndS);
            return {
                entry,
                overlapS,
                // What fraction of the time this figure was on screen the
                // player was actually playing. The useful number for a human:
                // "on for all of it" beats "on for 40 seconds" when the figure
                // was only tracked for 40 seconds.
                overlapShare: span > 0 ? overlapS / span : 0,
            };
        })
        .sort((a, b) => (
            b.overlapS - a.overlapS
            || (a.entry.jerseyNumber ?? 999) - (b.entry.jerseyNumber ?? 999)
        ));
}

// --------------------------------------------- how much of a match was watched
//
// A player's card puts "Minutes 71" next to "km covered 1.9". Those are two
// different denominators printed as one row. The first is the sub log — the
// whole time they were on the pitch. The second is the video: however much of
// that the tracker kept hold of, inside whatever window of footage was actually
// processed. At 3.4 tracks per player the gap between them is not small, and a
// coach ranking a roster by the second column is mostly ranking who the tracker
// happened to follow.
//
// So every per-player figure from the video carries the share of that player's
// own minutes it was measured over. Nothing here scales a figure up to what it
// would have been: a total measured over a third of someone's match is a third
// of a total, and tripling it would be inventing the other two thirds. The
// comparable figure is a rate, and it is offered as its own number.

/**
 * Below this share of a player's minutes, a video total is a sample, not a total.
 *
 * Set where the arithmetic stops being a rounding difference and starts being a
 * different claim: at 0.8 a distance reads a fifth low, which is wrong but still
 * recognisably the player's match. At 0.5 it is half their match with the label
 * of a whole one.
 */
export const TRACKED_SHARE_FLOOR = 0.7;

/**
 * The stretch of footage that was processed, in match-clock seconds.
 *
 * `window` is in video seconds, because it is a pair of seek positions in a
 * file. Stints are in match clock, because that is what a tablet on the
 * touchline records. `matchClockMap` above is the only thing relating them, and
 * getting this backwards would score a substitute against the warm-up.
 *
 * An absent bound means the pipeline ran to that edge of the file, so it is
 * answered from the match rather than guessed at: kick-off for a missing start,
 * and the last thing the log recorded for a missing end. With neither the window
 * nor a match end there is nothing to answer from, and this returns null —
 * which is a different thing from a window of zero length.
 */
export function windowClockRange(window, options = {}) {
    const { matchEndS = null } = options;
    const clock = clockOf(options);
    const startVideoS = window?.start_s ?? window?.startS ?? null;
    const endVideoS = window?.end_s ?? window?.endS ?? null;

    const endS = endVideoS == null ? matchEndS : clock.toClock(endVideoS).clockS;
    if (endS == null) return null;

    const startS = startVideoS == null ? 0 : clock.toClock(startVideoS).clockS;
    return { startS: Math.max(0, startS), endS };
}

/**
 * The clock map a caller supplied, or the one its offset alone describes.
 *
 * Every one of these options bags used to carry a bare `videoOffsetS`, and a
 * caller that still does gets exactly the behaviour it had. There is only one
 * implementation of the conversion; this is only two ways of naming what is
 * known about it.
 */
export function clockOf(options = {}) {
    return options.clock || matchClockMap({ videoOffsetS: options.videoOffsetS ?? 0 });
}

/**
 * How one player's video figures relate to the match they actually played.
 *
 * Three different spans, and the difference between them is the whole point:
 *
 *   - `onPitchS` — what the sub log says they played.
 *   - `watchedS` — how much of that fell inside the processed footage. On a
 *     three-minute clip this is three minutes for everyone, which is why the
 *     window has to be intersected rather than assumed away: without it every
 *     player on a short clip would show a coverage of about 3%, and the figure
 *     would be a statement about the clip rather than about them.
 *   - `trackedS` — how much of *that* the tracker held on to. The shortfall is
 *     fragmentation, and it is the number nobody has been able to see per
 *     player until now.
 *
 * Every field is null rather than zero when it cannot be answered. A player
 * whose stints were never recorded did not play no minutes.
 */
export function trackedCoverage(minutesTracked, stints, context = {}) {
    const { window, matchEndS = null } = context;

    const trackedS = minutesTracked == null ? null : minutesTracked * 60;
    const known = Array.isArray(stints) && stints.length > 0 && matchEndS != null;
    const range = windowClockRange(window, { clock: clockOf(context), matchEndS });

    const onPitchS = known ? stintOverlapS(stints, 0, matchEndS, matchEndS) : null;
    const watchedS = known && range
        ? stintOverlapS(stints, range.startS, range.endS, matchEndS)
        : null;

    // `watchedS` of zero is falsy on purpose. A player who was not on the pitch
    // for any of the processed footage has no share — not a share of nothing.
    // Never above one: time two linked entries share is not time the player was filmed twice.
    // `unclamped` keeps the symptom `coverageNote` reads, which is far enough above one to be
    // more than overlap at a seam.
    const unclamped = trackedS != null && watchedS ? trackedS / watchedS : null;
    const share = unclamped == null ? null : Math.min(1, unclamped);
    return { trackedS, onPitchS, watchedS, share, unclamped };
}

// Metres a minute only from at least this many tracked minutes (the owner's B6,
// docs/stat-bar.md): a rate over a few minutes is a sprint or a stroll, not a match.
export const MPM_MIN_MINUTES = 20;

/** Said beside a rate that stands on the seen pair (not with PIQ_RUN_RATE=0). */
export const SEEN_RATE_NOTE =
    'Metres a minute counts only the time the camera saw this player.';

/** Said where some matches' rates stand on the seen pair and some do not. */
export const MIXED_RATE_NOTE =
    'Some matches count metres a minute only while the camera saw the player, '
    + 'which usually reads a little lower, so compare them with care.';

/**
 * Metres per minute of the time the video actually held a player.
 *
 * The one movement figure that survives fragmentation. A total is a fraction of
 * the truth when the tracker only had someone for half of their match; a rate
 * over the half it did have is still a rate. It says roughly how hard one player
 * worked (separate stretches of their own minutes agree to about 10%), which a
 * column of kilometres never did.
 *
 * It is NOT comparable between team-mates. Their rates sit within about 10% of
 * each other, no more than the figure moves from one stretch of a player's own
 * minutes to the next, and separate stretches put only 57-67% of pairs in the same
 * order (PitchIQ-data/s4-3/onelinkcheck/CHECK.md). Nothing may rank players by it.
 *
 * Not unbiased, and worth saying so: the tracker loses people in the congested,
 * fast passages where they are working hardest, so this reads low rather than
 * randomly. Low and comparable beats a total that is neither.
 */
export function metresPerMinute(distanceM, minutesTracked, seenDistanceM, seenS) {
    if (distanceM == null || !minutesTracked || minutesTracked < MPM_MIN_MINUTES) return null;
    // Metres over the seconds the player was seen, where the report has the pair. Whether
    // the figure is shown at all still rests on the tracked minutes.
    if (seenDistanceM != null && seenS > 0) return seenDistanceM / (seenS / 60);
    return distanceM / minutesTracked;
}

/**
 * One sentence on how much of a player's match the video was able to measure.
 *
 * The fraction is against `watchedS`, not against the minutes they played, and
 * the difference matters on any run short of a full match: a three-minute clip
 * of a player who was on for seventy would otherwise report 4% and read as a
 * tracker that lost them, when in fact nobody filmed the other sixty-seven
 * minutes. Filmed and played are named separately whenever they differ, because
 * they are two different shortfalls and only one of them is the software's.
 *
 * Null when there is nothing to say — no sub log, no window, no confirmed
 * cluster — since a sentence hedging about a number that is not on screen is
 * noise, and this sits under figures that are often all a player has.
 */
export function coverageNote(coverage, options = {}) {
    const { second = false } = options;
    const { trackedS, onPitchS, watchedS, share, unclamped = share } = coverage || {};
    if (share == null || trackedS == null) return null;

    const they = second ? 'you' : 'they';
    const mins = (seconds) => Math.round(seconds / 60);

    // Above one means two figures mapped to this player were on screen at once,
    // which one player cannot be — so it is evidence the mapping double-counts,
    // and every total resting on it is inflated. Said outright, from the share before
    // it is held at 100%, so the only symptom is not hidden.
    if (unclamped > 1.15) {
        return `Two of the tracked figures matched to ${second ? 'you' : 'this player'}`
            + ' were on screen at the same time, so these totals count part of'
            + ' the match twice.';
    }

    const tracked = mins(trackedS);
    const played = onPitchS == null ? null : mins(onPitchS);
    const filmed = mins(watchedS);

    // Within a minute they are the same span, and saying it twice would invite
    // the reader to look for a distinction that is not there.
    const partial = played != null && Math.abs(played - filmed) >= 1;
    const head = partial
        ? `The video covered ${filmed} of the ${played} minutes ${they} played,`
            + ` and measured ${tracked} of those`
        : `The video measured ${tracked}`
            + (played == null ? ' minutes' : ` of the ${played} minutes ${they} played`);

    if (share >= TRACKED_SHARE_FLOOR) return `${head}.`;
    return `${head} — so the totals here are part of the match rather than all of it.`;
}
