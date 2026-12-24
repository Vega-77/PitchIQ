// Which tracked figures are the coach's own team's, and how much of that is linked.
//
// Part of `report.js`, which re-exports it.

import { NOT_A_PLAYER, coveredMinutes } from './report-player.js?v=179';
import { reportHalves, periodIndexOf, HALF_ROW_LABELS } from './report-halves.js?v=179';
import { overlapOf } from './report-overlap.js?v=179';

const finite = Number.isFinite;

// A coach links figures to put their own players to their profiles, so they know who they
// are. The other team's figures are never asked for: a full half lists hundreds of figures
// for each side (today's method) or about 40 (the people step), and the other side's are not
// worth a link. This module says which figures are ours and which are not, and how far
// through ours the coach is. It draws nothing and reads no database.
//
// Which side is ours is a fact the video cannot tell. A run told which shirts are the coach's
// (`ours_kit`, `--ours`) puts them in `team_a` and says so in the published identity
// (`ours_team`); a run that was not told, and every report made before the field existed,
// says nothing, so the page does not assume it. It takes, in this order: what the coach said,
// then what the report says, then what their links show, then it asks.

export const TEAM_A = 'team_a';
export const TEAM_B = 'team_b';

// A side on the pitch, for a match whose lineup was never set (so nothing says who played).
export const SIDE_SIZE = 11;

// The fewest players that can be a lineup. The smallest side that plays is seven-a-side, so a
// roster that gives fewer than seven players a stint (one player entered by mistake, say) is
// not a lineup: the page then asks for the usual eleven and does not say how many played.
export const MIN_LINEUP = 7;

/** A stint that lasted: still open (no `outS`), or ending after it began. */
const realStint = (stint) => stint && (stint.outS == null || stint.outS > stint.inS);

// Links are read as "these are ours" only when there are at least this many of them and this
// share of the linked time sits on one side. About 5% of a team's time can sit under the other
// shirts today, so a lone stray link must not decide it, and nor may two links.
const INFER_MIN_LINKS = 3;
const INFER_AGREE_SHARE = 0.8;

const isTeam = (team) => team === TEAM_A || team === TEAM_B;

/** Whether the coach has said anything about this figure, a player or "not a player". */
const answered = (mapping, id) => Boolean((mapping || {})[String(id)]);

/**
 * How long a figure was tracked, in minutes, off its track row (the published cluster row
 * does not carry it). The track is what a player's stats are summed from. Zero for a figure
 * with no track row, which then sorts by frames seen.
 */
export function figureMinutes(track) {
    return Number.isFinite(track?.minutes_tracked) ? track.minutes_tracked : 0;
}

/**
 * The minutes a figure was followed, for the linking list: its track row's `minutes_tracked`,
 * the number every other minute on the page comes from. A report that left that row out says
 * `seen_s` on the figure, and one that says neither has only `sightings`, frames seen at the
 * processing rate (`sampleFps`, the report's `quality.sample_fps`). Null when none of the three
 * can be turned into time, so the page says nothing rather than a guess.
 */
export function followedMinutes(cluster, track, sampleFps = null) {
    if (Number.isFinite(track?.minutes_tracked)) return track.minutes_tracked;
    if (Number.isFinite(cluster?.seen_s)) return cluster.seen_s / 60;
    if (Number.isFinite(cluster?.sightings) && Number.isFinite(sampleFps) && sampleFps > 0) {
        return cluster.sightings / sampleFps / 60;
    }
    return null;
}

/**
 * The figure that shows a team best (the clearest picture, else the most frames seen) and
 * how many figures the team has: `{ figure, count }`, `figure` null with none.
 */
export function teamFigure(figures, team) {
    const mine = [];
    for (const figure of figures || []) {
        if (figure.team === team) mine.push(figure);
    }
    const clarity = (c) => (c.thumb ? c.thumb_height_px ?? 0 : -1);
    const best = [...mine].sort(
        (a, b) => clarity(b) - clarity(a) || (b.sightings || 0) - (a.sightings || 0),
    )[0];
    return { figure: best ?? null, count: mine.length };
}

/** Whether the report tells two teams apart at all: figures of both, not just one or neither. */
export function hasBothTeams(figures) {
    const seen = new Set();
    for (const figure of figures || []) {
        if (isTeam(figure?.team)) seen.add(figure.team);
    }
    return seen.size === 2;
}

/**
 * Which team is the coach's: `{ shirts, source, canSplit }`.
 *
 * `source` is 'saved' (the coach said), 'report' (the run was told which shirts are ours),
 * 'links' (their links agree: a guess), or null (ask them). `reported` is the report's
 * `ours_team`. `held` is a guess made earlier in this visit: it stands, so the list does not
 * change under the coach's hands while they link (a link on the other shirts can move the
 * shares); only an answer from the coach or the report replaces it.
 * `canSplit` is false when the report does not tell two teams apart, so there is nothing to
 * ask and nothing to hide.
 */
export function ownTeam({ figures, tracks, mapping, saved, reported, held }) {
    if (!hasBothTeams(figures)) return { shirts: null, source: null, canSplit: false };
    if (isTeam(saved)) return { shirts: saved, source: 'saved', canSplit: true };
    if (isTeam(reported)) return { shirts: reported, source: 'report', canSplit: true };
    if (isTeam(held)) return { shirts: held, source: 'links', canSplit: true };

    const byId = new Map((tracks || []).map((t) => [String(t.cluster_id), t]));
    const links = { [TEAM_A]: 0, [TEAM_B]: 0 };
    const minutes = { [TEAM_A]: 0, [TEAM_B]: 0 };
    for (const cluster of figures) {
        const player = (mapping || {})[String(cluster.cluster_id)];
        if (!player || player === NOT_A_PLAYER || !isTeam(cluster.team)) continue;
        links[cluster.team] += 1;
        minutes[cluster.team] += figureMinutes(byId.get(String(cluster.cluster_id)));
    }
    const lead = minutes[TEAM_A] >= minutes[TEAM_B] ? TEAM_A : TEAM_B;
    const total = minutes[TEAM_A] + minutes[TEAM_B];
    const agreed = links[lead] >= INFER_MIN_LINKS && total > 0
        && minutes[lead] / total >= INFER_AGREE_SHARE;
    return { shirts: agreed ? lead : null, source: agreed ? 'links' : null, canSplit: true };
}

/** Whether a figure is on the list the coach sees: ours, or one they have already answered. */
export function figureShown(cluster, ours, mapping) {
    if (!isTeam(ours)) return true;
    return cluster?.team === ours || answered(mapping, cluster?.cluster_id);
}

/**
 * The figures to list, split into the main list and the ones behind the "show" line.
 *
 * With no `ours` everything is in `main`, in the order the page always had (most frames
 * first). With one, `main` is ours plus anything already linked, longest first, and `others`
 * is the rest, longest first, with how many are the other team's and how many are unclear.
 * `share` is the part of `main`'s time linked to a player. (The coach's goal is not a share of
 * the time: it is one link per player, `playerCoverage`.)
 */
export function ownFigures({ figures, tracks, mapping, ours }) {
    const byId = new Map((tracks || []).map((t) => [String(t.cluster_id), t]));
    // New rows of their own (a figure and its time), not the published figures reordered.
    const rows = Array.from(figures || [], (cluster) => ({
        cluster,
        minutes: figureMinutes(byId.get(String(cluster.cluster_id))),
    }));
    const longest = (a, b) => (
        b.minutes - a.minutes
        || (b.cluster.sightings || 0) - (a.cluster.sightings || 0)
        || a.cluster.cluster_id - b.cluster.cluster_id
    );

    if (!isTeam(ours)) {
        const main = rows.sort((a, b) => (b.cluster.sightings || 0) - (a.cluster.sightings || 0));
        return summary(main, [], mapping);
    }

    const main = rows.filter((r) => figureShown(r.cluster, ours, mapping)).sort(longest);
    const others = rows.filter((r) => !figureShown(r.cluster, ours, mapping)).sort(longest);
    return summary(main, others, mapping);
}

/**
 * `{ own, view }` for a match: which team is ours (`ownTeam`) and the figures to list
 * (`ownFigures`), from the published figures and tracks, the coach's matches and their
 * saved answer.
 */
function ownFiguresOf(figures, tracks, mapping, saved, reported, held) {
    const own = ownTeam({ figures, tracks, mapping, saved, reported, held });
    const view = ownFigures({ figures, tracks, mapping, ours: own.shirts });
    return { own, view };
}

/**
 * `ownFiguresOf` for a loaded match: its published figures, matches, saved answer, report.
 * The first time the coach's links decide the team, the guess is kept on the match
 * (`heldGuess`, gone when another match is opened) and returned from then on.
 */
export function ownFor(match) {
    const identity = match?.cv?.identity;
    const found = ownFiguresOf(
        identity?.clusters, identity?.tracks, match?.cvMapping, match?.savedOurs,
        identity?.ours_team, match?.heldGuess,
    );
    if (match && found.own.source === 'links') match.heldGuess = found.own.shirts;
    return found;
}

/**
 * How many of the coach's own players have a link, and the minutes each has.
 *
 * The goal is one link per player. `view` is `ownFigures`' result, `mapping` the coach's
 * links, `roster` the match's lineup and `ours` the coach's team. A link counts only when
 * it names a player who is on the roster now (a player removed since leaves a link that
 * names nobody) and sits on one of the coach's figures, or one whose team is unclear: a
 * link on the other team's figure counts for nothing, and neither do its minutes.
 *
 * Who is asked for. A player "played" when the roster gives them a stint of any length. A
 * lineup of at least `MIN_LINEUP` such players is a real side and is the goal (`source:
 * 'lineup'`): `total` is how many played, `ready` is true only when each of them has a link.
 * Fewer than that (none, or one entered by mistake) is no lineup (`source: 'side'`): nothing
 * says how many played, so `total` is only the `SIDE_SIZE` to start with, `ready` is never
 * true, and `lineupSize` says how many the roster listed.
 *
 * Two halves. A report of a whole game is the two halves' reports joined (`cached_report.merge`
 * keeps every figure in the half it was tracked in, ids moved clear), so a figure belongs to
 * one half only and a link in one half says nothing of the other: a player linked only in the
 * first half is still unknown in the second. Where the halves are comes from the report
 * (`reportHalves`, shared/report-halves.js: `cv.halves`, else the break read off the window and
 * the figures' spans, else the saved kick-off as a last resort). With two or more periods the
 * goal is one link per player in each half they played, and `halves` says how far each is:
 * `[{ key, label, linked, total, ready }]`. A half's players are those with a stint overlapping
 * the footage of that half (a stint still open runs to the end, one after the footage is not
 * asked for); without the match clock `total` is null and nothing is ever ready. When a break
 * is likely but cannot be placed, `unsure` is true: the plain number linked, never ready. A
 * report of one half asks for the players of that half only, when the clock can place it. Who
 * is on the pitch is a fact about the match, so teams changing ends change nothing here. A
 * one-half report whose half the clock cannot place (no saved second-half kick-off) has no target
 * either: `total` is null and `ready` false, because the whole-match lineup would ask for players
 * who came on later. `needsClock` is true whenever a target is withheld only for want of that
 * saved kick-off, so the page can say where to save it.
 *
 * Minutes are the time the player's linked figures cover together, a moment counted once
 * (`coveredMinutes`, from each figure's `first_seen_s`..`last_seen_s`); `limitS`, the length
 * of the report's footage, is a ceiling for a report that holds no spans.
 *
 * `{ linked, total, source, lineupSize, ready, halves, players: [{ id, minutes, figures }] }`,
 * players longest first; `halves` is null unless the goal is counted half by half.
 */
export function playerCoverage({
    view, mapping, roster, ours = null, limitS = null, clusters = null, clock = null, cv = null,
}) {
    // Which half (period of the video) the report's figures sit in: from the report itself.
    const found = reportHalves({ cv, clusters, clock });
    const periods = found.kind === 'periods' ? found.ranges : null;
    const periodOf = (cluster) => (periods ? periodIndexOf(periods, cluster) : -1);
    const onRoster = new Set((roster || []).filter((r) => r?.id != null).map((r) => r.id));
    const byPlayer = new Map();
    for (const row of view?.main || []) {
        const player = (mapping || {})[String(row.cluster.cluster_id)];
        if (!player || player === NOT_A_PLAYER || !onRoster.has(player)) continue;
        if (isTeam(ours) && isTeam(row.cluster.team) && row.cluster.team !== ours) continue;
        const have = byPlayer.get(player) || { id: player, parts: [], figures: 0, halves: new Set(), seen: [] };
        have.seen.push(row.cluster);
        have.halves.add(periodOf(row.cluster));
        have.parts.push({
            minutes: row.minutes, startS: row.cluster.first_seen_s, endS: row.cluster.last_seen_s,
        });
        have.figures += 1;
        byPlayer.set(player, have);
    }
    const players = [...byPlayer.values()]
        .map(({ id, parts, figures, halves, seen }) => (
            {
                id, figures, halves, minutes: coveredMinutes(parts, limitS),
                // Two of the figures were on screen together: one of them may be someone else.
                clash: overlapOf(seen).clash,
            }))
        .sort((a, b) => b.minutes - a.minutes);

    const took = (roster || []).filter((r) => r?.id != null && (r.stints || []).some(realStint));
    const played = new Set(took.map((r) => r.id));
    if (played.size < MIN_LINEUP) {
        return {
            linked: players.length, total: SIDE_SIZE, source: 'side', lineupSize: played.size,
            ready: false, halves: null, unsure: false, needsClock: false, players,
        };
    }

    // A stint counts for a period of the video only where the footage is: the match clock over
    // that period (a player who came on after the footage ends is not asked for).
    const clockRange = (a, b) => (clock?.knowsSecondHalf ? [
        clock.toClock(Math.max(a, finite(clock.videoOffsetS) ? clock.videoOffsetS : a)).clockS,
        clock.toClock(b === Infinity ? 1e9 : b).clockS,
    ] : null);
    const playedIn = (entry, range) => range && (entry.stints || []).some(
        (s) => realStint(s) && Math.min(s.outS ?? Infinity, range[1]) > Math.max(s.inS, range[0]),
    );
    const base = { source: 'lineup', lineupSize: played.size, players };
    // Who played which half is known only from the match clock (the saved second-half kick-off).
    const noClock = !clock?.knowsSecondHalf;

    if (periods) {
        const rows = periods.map((range, i) => {
            const clocked = clockRange(range[0], range[1]);
            const expected = clocked
                ? new Set(took.filter((r) => playedIn(r, clocked)).map((r) => r.id)) : null;
            const here = players.filter((p) => p.halves.has(i) && (!expected || expected.has(p.id)));
            return {
                key: `period-${i}`, label: HALF_ROW_LABELS[i] || `Period ${i + 1}`, linked: here.length,
                total: expected ? expected.size : null,
                ready: expected ? expected.size > 0 && here.length >= expected.size : false,
            };
        });
        const known = rows.every((r) => r.total != null);
        return {
            ...base, halves: rows, unsure: !known, needsClock: !known, linked: rows.reduce((s, r) => s + r.linked, 0),
            total: known ? rows.reduce((s, r) => s + r.total, 0) : null,
            ready: known && rows.every((r) => r.ready),
        };
    }
    if (found.kind === 'unsure') {
        return {
            ...base, halves: null, unsure: true, needsClock: noClock, linked: players.length, total: null, ready: false,
        };
    }
    // One half: only that half's players, when the clock can place the window. When it cannot,
    // nothing says who played this half (the lineup is the whole match, and a player who came on
    // later is not in this half's footage), so there is no target: a count of links, never ready.
    const w = cv?.window;
    const range = finite(w?.start_s) && finite(w?.end_s) ? clockRange(w.start_s, w.end_s) : null;
    if (!range) {
        return {
            ...base, linked: players.length, total: null, halves: null, unsure: false,
            needsClock: noClock, ready: false,
        };
    }
    const expected = new Set(took.filter((r) => playedIn(r, range)).map((r) => r.id));
    const linked = players.filter((p) => expected.has(p.id)).length;
    return {
        ...base, linked, total: expected.size, halves: null, unsure: false, needsClock: false,
        ready: expected.size > 0 && linked >= expected.size,
    };
}

function summary(main, others, mapping) {
    const total = main.reduce((sum, r) => sum + r.minutes, 0);
    const matched = main.filter((r) => {
        const player = (mapping || {})[String(r.cluster.cluster_id)];
        return player && player !== NOT_A_PLAYER;
    });
    const linked = matched.reduce((sum, r) => sum + r.minutes, 0);

    return {
        main,
        others,
        otherTeam: others.filter((r) => isTeam(r.cluster.team)).length,
        unclear: others.filter((r) => !isTeam(r.cluster.team)).length,
        totalMinutes: total,
        linkedMinutes: linked,
        matchedCount: matched.length,
        share: total > 0 ? linked / total : 0,
    };
}
