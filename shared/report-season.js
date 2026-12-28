// A player's season grouped, and the season at a glance.
//
// Part of `report.js`, which re-exports it.

import { num, count, passRate, matchScore, reportTagged } from './report-format.js?v=193';
import {
    knownMinutes, metresPerMinute, MIXED_RATE_NOTE, SEEN_RATE_NOTE,
} from './report-clock.js?v=193';
import { distanceShown } from './report-bar.js?v=193';
import { positionOf } from './report-positions.js?v=193';

// ------------------------------------------------ a player's season, grouped
//
// The same season is read on three screens — the player's own page, the coach's
// view of that player, and the coach's roster. It was three piles of boxes
// built three times, and they had already drifted: one called it "Tackles" and
// another "Tackles won", one counted interceptions and another did not, and
// only one of them had ever heard of carries.
//
// Worse than the drift is what a flat pile hides. Thirteen boxes in a row is a
// wall a reader scans left to right to find the one thing they came for, and it
// flattens the distinction this project cares most about: a goal somebody
// pressed a button for and a distance a machine estimated end up as the same
// box with a small dot in the corner.
//
// So the grouping is a decision, made once, here, and tested — and it hands
// back specs rather than elements, so `statGroup` in ui.js can draw them and
// this module can stay importable by a test file with no DOM.

/** A full high-school match: two forty-minute halves. The reference line on
 *  the minutes charts is this too, so a full shift reaches it rather than
 *  stopping short of a professional ninety. */
export const FULL_MATCH_MIN = 80;

/**
 * A player's season as titled groups of figures.
 *
 * `reports` is needed as well as `totals` for the two figures that are about
 * particular matches rather than about the sum: their best afternoon, and how
 * many full matches they played. The rest is arithmetic over `seasonTotals`.
 *
 * Groups with nothing in them are dropped, so a season nobody filmed comes back
 * as one group rather than one group and three empty headings.
 */
export function seasonGroups(reports, totals, options = {}) {
    // Whose season this is being read as. A player opens their own page and a
    // coach opens the same season about somebody else, so one of the notes has
    // to change person — and doing that by patching the finished string is how
    // "a pass is two touches with a ball between them" became "…between you".
    const { second = false } = options;
    const them = second ? 'you' : 'them';
    const played = reports || [];
    const t = totals || {};
    const involvements = (r) => (r?.goals || 0) + (r?.assists || 0);

    // Matches nobody tagged have no goals or fouls to add up. `tagged` is absent from a
    // hand-built total, which is then taken as tagged throughout.
    const none = t.tagged === 0 && t.matches > 0;
    const heard = (value) => (none ? '—' : value ?? 0);

    const tagged = [
        { value: t.matches ?? 0, label: 'Matches' },
        {
            // Absent is not zero: a season made of untagged matches has no
            // minutes total, and printing 0 would say they never played.
            value: t.minutes || '—',
            label: 'Minutes played',
            tone: t.minutesUnknown ? 'is-muted' : '',
        },
        { value: heard(t.goals), label: 'Goals', tone: t.goals ? 'is-good' : 'is-muted' },
        { value: heard(t.assists), label: 'Assists', tone: t.assists ? 'is-good' : 'is-muted' },
    ];

    // Both discipline figures, and always both. A foul count that only appears
    // when somebody has fouled would make an empty column read as a clean
    // record on one screen and as a missing feature on the next.
    tagged.push({ value: heard(t.fouls), label: 'Fouls', tone: 'is-muted' });

    const cards = (t.yellowCards || 0) + (t.redCards || 0);
    tagged.push({ value: heard(cards), label: 'Cards', tone: cards ? 'is-warn' : 'is-muted' });

    // The figure that survives uneven minutes, which is exactly the comparison
    // between a starter and a squad player. Below 45 minutes the denominator is
    // too small to divide into. Per full match as this site counts one — the
    // professional "per 90" would be a match these players never play.
    // Over the minutes of tagged matches only: an untagged one has no goals to have scored.
    const rated = t.taggedMinutes ?? t.minutes;
    if (!none && rated >= 45) {
        tagged.push({
            value: ((t.goals + t.assists) / rated * FULL_MATCH_MIN).toFixed(2),
            label: `G+A per ${FULL_MATCH_MIN} min`,
            tone: 'is-muted',
        });
    }

    // Their best afternoon — the thing a player actually opens their own page
    // to find, and the thing a coach reaches for first in a conversation.
    const best = played.reduce(
        (a, b) => (involvements(b) > involvements(a) ? b : a), played[0],
    );
    if (best && involvements(best) > 0) {
        tagged.push({
            value: involvements(best),
            label: `Best · ${best.opponentName || 'opponent'}`,
            tone: 'is-good',
        });
    }

    // Unknown is not short. A match with no clock cannot count as a full one,
    // and must not count against them either — it is simply not in the
    // denominator, which is why the card says nothing when there are none.
    const full = played.filter(
        (r) => knownMinutes(r) && (r.minutesPlayed || 0) >= FULL_MATCH_MIN,
    ).length;
    if (full) tagged.push({ value: full, label: 'Full matches', tone: 'is-muted' });

    const groups = [{
        id: 'tagged',
        title: 'The season',
        note: untaggedNote(t) || 'Tagged during the match.',
        rows: tagged,
    }];

    if (!t.cvMatches) return groups;

    // Each tile says which figure it stands on (`matchesWith`'s key), and a group's note counts
    // the matches that had that tile's figure, not every filmed match: a group whose only tile
    // was measured in one of three matches is not "estimated from 3". Tiles of one group can
    // stand on different counts, and then the note gives the range, which is true of each.
    const keys = new Map();
    const seen = (value, label, key) => {
        const row = { value, label, tone: 'is-muted', confidence: 'medium' };
        keys.set(row, key);
        return row;
    };
    const over = (rows) => {
        const counts = rows.map((row) => t.matchesWith?.[keys.get(row)] || 0);
        const most = Math.max(0, ...counts);
        const least = counts.length ? Math.min(...counts) : 0;
        const matches = count(most, 'filmed match', 'filmed matches');
        return `Estimated from ${least < most ? `${least} to ` : ''}${matches}`;
    };

    // Each figure is drawn only when some match had it. A total of the matches that did
    // not (hidden by the bar, or never measured) is unknown, and printing it as 0 says the
    // player never touched the ball.
    const have = (key) => (t.matchesWith?.[key] || 0) > 0;

    const ball = [];
    if (have('touches')) ball.push(seen(t.cvTouches ?? 0, 'Touches', 'touches'));
    // Out of the passes whose result was seen (the owner's D1), and absent
    // when more than half of them were not.
    const rate = passRate(t.cvPassesCompleted, t.cvPassesAttempted, t.cvPassesUnknown);
    if (rate != null) ball.push(seen(`${Math.round(rate * 100)}%`, 'Pass accuracy', 'passes'));
    if (t.cvPassesAttempted) ball.push(seen(t.cvPassesCompleted, 'Passes completed', 'passes'));
    if (t.cvCarries) ball.push(seen(t.cvCarries, 'Carries', 'carries'));
    if (t.cvShots) ball.push(seen(t.cvShots, 'Shots', 'shots'));

    const running = [];
    if (t.cvDistanceM) {
        running.push(seen((t.cvDistanceM / 1000).toFixed(1), 'km covered', 'distance'));
    }
    if (t.cvTopSpeedKmh) {
        running.push(seen(t.cvTopSpeedKmh.toFixed(1), 'Top speed km/h', 'topSpeed'));
    }
    if (t.cvSprintCount) running.push(seen(t.cvSprintCount, 'Sprints', 'sprints'));
    if (t.cvAccelerations) running.push(seen(t.cvAccelerations, 'Bursts', 'accelerations'));
    if (t.cvTopAcceleration) {
        running.push(seen(t.cvTopAcceleration.toFixed(1), 'Hardest burst m/s²', 'topAcceleration'));
    }

    const defending = [];
    if (have('tackles')) defending.push(seen(t.cvTackles ?? 0, 'Tackles won', 'tackles'));
    if (t.cvInterceptions) defending.push(seen(t.cvInterceptions, 'Interceptions', 'interceptions'));
    if (t.cvRecoveries) defending.push(seen(t.cvRecoveries, 'Recoveries', 'recoveries'));

    groups.push(
        {
            id: 'ball',
            title: 'On the ball',
            note: `${over(ball)}. Passing is what the pipeline sees most of, because a `
                + 'pass is two touches with a ball between them.',
            rows: ball,
        },
        {
            id: 'running',
            title: 'Running',
            note: `${over(running)}, over the minutes the tracker actually held on to ${them}.`
                + rateCounting(reports),
            rows: running,
        },
        { id: 'defending', title: 'Defending', note: `${over(defending)}.`, rows: defending },
    );

    return groups.filter((group) => group.rows.length);
}

/**
 * What to say about how a season's metres a minute were counted: nothing where no match with a
 * rate has the seen pair, one sentence where all do, another where only some do.
 */
function rateCounting(reports) {
    const rated = reports.filter(
        (r) => metresPerMinute(r.cvDistanceM, r.cvMinutesTracked) != null);
    const seen = rated.filter((r) => r.cvSeenDistanceM != null && r.cvSeenS > 0).length;
    if (!seen) return '';
    return ` ${seen === rated.length ? SEEN_RATE_NOTE : MIXED_RATE_NOTE}`;
}

// -------------------------------------------------------- the season's totals
//
// Here rather than in db.js, which opens a Firestore connection the moment it is imported, so
// that `npm run test:unit` can reach it. db.js re-exports it.

// The video figures a season tile can stand on, by the key `matchesWith` counts them under. A
// figure is "had" by a match when it was published for the player and not hidden by the
// stat bar, which sends a hidden one as null. Distance goes by what the page shows
// (`distanceShown`), the same rule the match page uses.
const CV_HAVE = {
    touches: (r) => r.cvTouches,
    passes: (r) => r.cvPassesAttempted,
    carries: (r) => r.cvCarries,
    tackles: (r) => r.cvTackles,
    interceptions: (r) => r.cvInterceptions,
    recoveries: (r) => r.cvRecoveries,
    shots: (r) => r.cvShots,
    xg: (r) => r.cvXg,
    distance: (r) => distanceShown(r.cvDistanceM, r.cvTrackedShare),
    topSpeed: (r) => r.cvTopSpeedKmh,
    sprints: (r) => r.cvSprintCount,
    accelerations: (r) => r.cvAccelerations,
    topAcceleration: (r) => r.cvTopAcceleration,
};
const had = (value) => value !== null && value !== undefined;

/**
 * Whether the video followed this player in this match at all.
 *
 * Any video figure says so, and so does a followed time with every figure hidden: on a match
 * whose stat bar hides touches and passes and whose full time nobody tagged (no share to set
 * the distance against), what is left is "Followed for 37 min". That match was filmed.
 */
const followed = (r) => Object.values(CV_HAVE).some((f) => had(f(r)))
    || [r.cvMinutesTracked, r.cvMinutesCovered, r.cvMinutesFilmed].some((m) => Number(m) > 0);

/** Totals across a set of per-match reports. */
export function seasonTotals(reports) {
    return reports.reduce((acc, r) => ({
        matches: acc.matches + 1,
        // How many of them anybody tagged: with none, goals and fouls are not known.
        tagged: acc.tagged + (reportTagged(r) ? 1 : 0),

        // Only the matches whose minutes are a measurement. A season total is
        // divided into for a per-90, and folding a placeholder zero into the
        // denominator makes every rate above it read high — the same reason
        // `cvMatches` is counted apart from `matches` two lines down.
        //
        // Absent means true. Every report published before `minutesKnown`
        // existed carries real minutes and no flag, and treating those as
        // unknown would blank a whole season to fix a handful of matches.
        minutes: acc.minutes + (knownMinutes(r) ? (r.minutesPlayed || 0) : 0),
        minutesUnknown: acc.minutesUnknown + (knownMinutes(r) ? 0 : 1),
        taggedMinutes: acc.taggedMinutes
            + (reportTagged(r) && knownMinutes(r) ? (r.minutesPlayed || 0) : 0),
        goals: acc.goals + (r.goals || 0),
        assists: acc.assists + (r.assists || 0),
        yellowCards: acc.yellowCards + (r.yellowCards || 0),
        redCards: acc.redCards + (r.redCards || 0),
        fouls: acc.fouls + (r.fouls || 0),

        // Video-derived, and only present on matches that were filmed and
        // published. `cvMatches` counts those separately, because averaging
        // touches over a whole season would divide by matches nobody filmed.
        //
        // A match is filmed when it has any video figure for this player, not when
        // its touches are non-null: the stat bar hides touches on most matches and
        // leaves distance and metres a minute. And `matchesWith` counts, figure by
        // figure, the matches that have it, which is what a tile or an average
        // over that figure divides by and whether it has anything to say at all.
        // A figure no match had is unknown, not a total of 0.
        cvMatches: acc.cvMatches + (Object.values(CV_HAVE).some((f) => had(f(r))) ? 1 : 0),
        // Every match the video followed the player in, shown figures or not. This is what
        // "Filmed 2 of 5" counts; `cvMatches` stays the matches that have a figure to average.
        filmedMatches: acc.filmedMatches + (followed(r) ? 1 : 0),
        matchesWith: Object.fromEntries(Object.entries(CV_HAVE).map(
            ([key, figure]) => [key, acc.matchesWith[key] + (had(figure(r)) ? 1 : 0)],
        )),
        cvTouches: acc.cvTouches + (r.cvTouches || 0),
        cvPassesAttempted: acc.cvPassesAttempted + (r.cvPassesAttempted || 0),
        cvPassesCompleted: acc.cvPassesCompleted + (r.cvPassesCompleted || 0),
        cvPassesUnknown: acc.cvPassesUnknown + (r.cvPassesUnknown || 0),
        cvCarries: acc.cvCarries + (r.cvCarries || 0),
        cvTackles: acc.cvTackles + (r.cvTackles || 0),
        cvInterceptions: acc.cvInterceptions + (r.cvInterceptions || 0),
        cvRecoveries: acc.cvRecoveries + (r.cvRecoveries || 0),
        cvShots: acc.cvShots + (r.cvShots || 0),
        cvXg: acc.cvXg + (r.cvXg || 0),
        // Only matches where the video held the player for most of their filmed
        // minutes (the owner's B6, session step 4.6); a fragment is not a total.
        cvDistanceM: acc.cvDistanceM + (distanceShown(r.cvDistanceM, r.cvTrackedShare) || 0),
        cvTopSpeedKmh: Math.max(acc.cvTopSpeedKmh, r.cvTopSpeedKmh || 0),
        cvSprintCount: acc.cvSprintCount + (r.cvSprintCount || 0),
        // Matches where it could not be measured contribute nothing rather
        // than a zero, which is the same thing the per-match card does.
        cvAccelerations: acc.cvAccelerations + (r.cvAccelerations || 0),
        // Maxed rather than summed, like the top speed above: a season's
        // hardest burst is the hardest single one, not all of them added up.
        cvTopAcceleration: Math.max(
            acc.cvTopAcceleration, r.cvTopAcceleration || 0,
        ),
    }), {
        matches: 0, tagged: 0, taggedMinutes: 0, minutes: 0, minutesUnknown: 0, goals: 0, assists: 0,
        yellowCards: 0, redCards: 0, fouls: 0,
        cvMatches: 0, filmedMatches: 0, matchesWith: Object.fromEntries(Object.keys(CV_HAVE).map((key) => [key, 0])),
        cvTouches: 0, cvPassesAttempted: 0, cvPassesCompleted: 0,
        cvPassesUnknown: 0,
        cvCarries: 0, cvTackles: 0, cvInterceptions: 0, cvRecoveries: 0,
        cvShots: 0, cvXg: 0, cvDistanceM: 0, cvTopSpeedKmh: 0, cvSprintCount: 0,
        cvAccelerations: 0, cvTopAcceleration: 0,
    });
}

// --------------------------------------------------- the season, at a glance
//
// Two things a squad page can say from documents it has already loaded, and
// said neither of until now: how the last few games went, and what is still
// waiting to be done.
//
// Both are arithmetic over the match list and the roster, so both live here
// rather than in coach.js, and both are covered in tests/season.test.js. The
// second one especially: "what is outstanding" is a claim that a coach will act
// on, and a job that appears when it should not — or worse, does not appear
// when it should — is the kind of thing a browser check would never catch.

/** What to say beside a record that leaves published matches out, or null when none are. */
export function unscoredNote(summary) {
    const n = summary?.unscored ?? 0;
    if (!n) return null;
    return n === 1
        ? '1 published match has no score, because nobody tagged it. It is not in the record.'
        : `${n} published matches have no score, because nobody tagged them. `
          + 'They are not in the record.';
}

/**
 * What to say about a season's goals and fouls when some or all of its matches were not
 * tagged, or null when every one of them was.
 */
export function untaggedNote(totals) {
    const matches = totals?.matches ?? 0;
    const tagged = totals?.tagged ?? matches;
    if (tagged >= matches) return null;
    return tagged === 0
        ? 'Nobody tagged these matches, so goals, assists, fouls and cards are not known.'
        : `Goals, assists, fouls and cards come from the ${tagged} of ${matches} matches `
          + 'that were tagged.';
}

/** A finalized match, read as a result. Null when it was never played. */
function resultOf(match) {
    if (!match?.finalized) return null;
    const score = matchScore(match);
    if (!score) return null;
    const { us, them } = score;
    if (us > them) return 'W';
    if (us < them) return 'L';
    return 'D';
}

/**
 * The last few results, oldest first — the way a form guide is always read.
 *
 * Only finalized matches. A fixture that has not been played is not a blank in
 * the run, it is simply not in it: five results with a gap in the middle would
 * say a match was played and produced nothing.
 *
 * The list arrives newest first (that is the order the matches tab wants), so
 * this takes from the front and reverses.
 */
export function formGuide(matches, limit = 5) {
    const played = (matches || []).filter((m) => m?.finalized && matchScore(m));
    return played
        .slice(0, Math.max(0, limit))
        .map((match) => ({
            id: match.id ?? null,
            opponentName: match.opponentName || 'opponent',
            date: match.date || null,
            result: resultOf(match),
            scoreUs: num(match.scoreUs) ?? 0,
            scoreThem: num(match.scoreThem) ?? 0,
        }))
        .reverse();
}

/**
 * Days from one YYYY-MM-DD to another, or null if either is not one.
 *
 * Parsed as UTC noon rather than midnight local. Both ends of this comparison
 * are calendar dates with no time on them, and midnight is exactly where a
 * timezone offset flips one of them to the day before — which would put "today"
 * a day out for every coach west of Greenwich, which is all of them.
 */
export function daysBetween(from, to) {
    const parse = (value) => {
        const match = /^(\d{4})-(\d{2})-(\d{2})$/.exec(String(value ?? ''));
        if (!match) return null;
        return Date.UTC(+match[1], +match[2] - 1, +match[3], 12);
    };
    const a = parse(from);
    const b = parse(to);
    if (a == null || b == null) return null;
    return Math.round((b - a) / 86400000);
}

/**
 * The next fixture that has not been played, or null.
 *
 * "Next" means today or later. A match whose date has passed and which nobody
 * tagged is not the next fixture — it is a job, and `seasonJobs` above already
 * says so. Showing it here under "next up" would put a game that has already
 * been played at the top of the page every week until somebody dealt with it.
 *
 * Dateless fixtures are skipped rather than sorted to one end. A match with no
 * date cannot be shown as "in three days", and a card that says "next up" over
 * a blank is worse than no card.
 */
export function nextFixture(matches, today) {
    if (!today) return null;

    let best = null;
    let bestAway = null;
    for (const match of matches || []) {
        if (!match || match.finalized) continue;
        const away = daysBetween(today, match.date);
        if (away == null || away < 0) continue;
        if (bestAway == null || away < bestAway) {
            best = match;
            bestAway = away;
        }
    }

    if (!best) return null;
    return { match: best, daysAway: bestAway };
}

/** "today" / "tomorrow" / "in 4 days", from a day count. */
export function whenLabel(daysAway) {
    if (daysAway == null) return null;
    if (daysAway <= 0) return 'today';
    if (daysAway === 1) return 'tomorrow';
    if (daysAway < 7) return `in ${daysAway} days`;
    if (daysAway < 14) return 'next week';
    return `in ${Math.round(daysAway / 7)} weeks`;
}

/**
 * What is still waiting on the coach, most pressing first.
 *
 * Every one of these is a job with an obvious next action, which is the test
 * for whether it belongs here. "3 matches have no footage" is not a job — most
 * matches never will have — and a panel that lists the shape of the world
 * rather than the work teaches people to stop reading it.
 *
 * `today` is passed in rather than read from the clock, so a test can say what
 * day it is and so a fixture cannot go stale.
 */
export function seasonJobs({ matches = [], players = [], today = null } = {}) {
    const squad = players.filter((p) => p?.active !== false);
    const jobs = [];

    // Played and not published. The most pressing by a distance: the match is
    // over, the numbers exist, and every player is waiting on one press.
    const unpublished = matches.filter(
        (m) => !m?.finalized && m?.status === 'full_time',
    );
    if (unpublished.length) {
        jobs.push({
            id: 'publish',
            count: unpublished.length,
            title: `${count(unpublished.length, 'match', 'matches')} to publish`,
            note: 'Played and tagged. Nobody can see their report until you publish.',
            tab: 'matches',
        });
    }

    // A fixture whose date has passed and which nobody ever started tagging.
    // Only in the past: a match created for Saturday is not outstanding work on
    // Thursday, and listing it as such would make this panel noise every week.
    if (today) {
        const missed = matches.filter(
            (m) => !m?.finalized
                && (!m?.status || m.status === 'scheduled')
                && m?.date && m.date < today,
        );
        if (missed.length) {
            jobs.push({
                id: 'untagged',
                count: missed.length,
                title: `${count(missed.length, 'match', 'matches')} nobody tagged`,
                note: 'The date has passed and the tagging tool was never opened '
                    + 'for it. Minutes cannot be recovered later.',
                tab: 'matches',
            });
        }
    }

    // Players who have never signed in. They have a report and no way to read
    // it, which is the whole point of the portal.
    const unclaimed = squad.filter((p) => !p?.linkedUid);
    if (unclaimed.length) {
        jobs.push({
            id: 'invite',
            count: unclaimed.length,
            title: `${count(unclaimed.length, 'player')} not signed in`,
            note: 'They cannot see their own numbers until they accept an invite.',
            tab: 'roster',
        });
    }

    // A position is not an input to any figure — it is a heading over one — so
    // this is the least pressing of the four and sits last.
    const unplaced = squad.filter((p) => !positionOf(p?.position));
    if (unplaced.length) {
        jobs.push({
            id: 'position',
            count: unplaced.length,
            title: `${count(unplaced.length, 'player')} with no position`,
            note: 'The squad list groups by line, and these sit under '
                + '“No position set”.',
            tab: 'roster',
        });
    }

    return jobs;
}

/**
 * A player's own moments across the season: every goal they scored or set up
 * and every card they were shown, newest match first and in match order
 * within it.
 *
 * Read off the timelines already in their reports, which `playerTimeline`
 * built for them alone, so this can show nothing the match pages could not.
 * Each moment carries its report so the page can open that match. Reports
 * published before timelines existed simply contribute nothing.
 */
export function seasonMoments(reports, { limit = 12 } = {}) {
    const moments = [];
    for (const report of reports || []) {
        const own = (report.timeline || [])
            .filter((e) => e.mine && (e.type === 'goal' || e.type === 'card'))
            .sort((a, b) => (a.clockS || 0) - (b.clockS || 0));
        for (const entry of own) {
            const kind = entry.type === 'card' ? 'card'
                : /^You assisted/.test(entry.label) ? 'assist' : 'goal';
            moments.push({
                kind,
                label: entry.label,
                minute: `${Math.floor((entry.clockS || 0) / 60) + 1}′`,
                report,
            });
        }
    }
    return moments.slice(0, limit);
}
