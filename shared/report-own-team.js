// Which tracked figures are the coach's own team's, and how much of that is linked.
//
// Part of `report.js`, which re-exports it.

import { NOT_A_PLAYER } from './report-player.js?v=169';

// A coach links figures to put their own players to their profiles, so they know who they
// are. The other team's figures are never asked for: a full half lists hundreds of figures
// for each side (today's method) or about 40 (the people step), and the other side's are not
// worth a link. This module says which figures are ours and which are not, and how far
// through ours the coach is. It draws nothing and reads no database.
//
// Which side is ours is a fact the video cannot tell and the report does not record. A run
// made with `ours_kit` puts the coach's shirts in `team_a` (`pitchiq/map_table.py`), but
// nothing in the published identity says a run was made that way, so the page does not
// assume it. It takes, in this order: what the coach said, then what their links show, then
// it asks.

export const TEAM_A = 'team_a';
export const TEAM_B = 'team_b';

// A team's listed time is "linked enough" at this share. Measured on a full half: the
// longest 22 entries of one team cover 80% of its time with the people step, about 120 with
// today's entries; the rest are short and optional either way.
export const ENOUGH_SHARE = 0.8;

// Links are read as "these are ours" only when there are at least this many of them and this
// share of the linked time sits on one side. About 5% of a team's time can sit under the other
// shirts today, so a lone stray link must not decide it, and nor may two links.
export const INFER_MIN_LINKS = 3;
export const INFER_AGREE_SHARE = 0.8;

const isTeam = (team) => team === TEAM_A || team === TEAM_B;

/** Whether the coach has said anything about this figure, a player or "not a player". */
const answered = (mapping, id) => Boolean((mapping || {})[String(id)]);

/**
 * How long a figure was tracked, in minutes: the track's own figure, then the people step's
 * seen time, then the span. The track is what a player's stats are summed from.
 */
export function figureMinutes(cluster, track) {
    const fromTrack = track?.minutes_tracked;
    if (Number.isFinite(fromTrack)) return fromTrack;
    if (Number.isFinite(cluster?.seen_s)) return cluster.seen_s / 60;
    return Number.isFinite(cluster?.minutes_tracked) ? cluster.minutes_tracked : 0;
}

/** Whether the report tells two teams apart at all: figures of both, not just one or neither. */
export function hasBothTeams(clusters) {
    const seen = new Set((clusters || []).map((c) => c?.team).filter(isTeam));
    return seen.size === 2;
}

/**
 * Which team is the coach's: `{ team, source, canSplit }`.
 *
 * `source` is 'saved' (the coach said), 'links' (their links agree), or null (ask them).
 * `canSplit` is false when the report does not tell two teams apart, so there is nothing to
 * ask and nothing to hide.
 */
export function ownTeam({ clusters, tracks, mapping, saved }) {
    if (!hasBothTeams(clusters)) return { team: null, source: null, canSplit: false };
    if (isTeam(saved)) return { team: saved, source: 'saved', canSplit: true };

    const byId = new Map((tracks || []).map((t) => [String(t.cluster_id), t]));
    const links = { [TEAM_A]: 0, [TEAM_B]: 0 };
    const minutes = { [TEAM_A]: 0, [TEAM_B]: 0 };
    for (const cluster of clusters) {
        const player = (mapping || {})[String(cluster.cluster_id)];
        if (!player || player === NOT_A_PLAYER || !isTeam(cluster.team)) continue;
        links[cluster.team] += 1;
        minutes[cluster.team] += figureMinutes(cluster, byId.get(String(cluster.cluster_id)));
    }
    const lead = minutes[TEAM_A] >= minutes[TEAM_B] ? TEAM_A : TEAM_B;
    const total = minutes[TEAM_A] + minutes[TEAM_B];
    const agreed = links[lead] >= INFER_MIN_LINKS && total > 0
        && minutes[lead] / total >= INFER_AGREE_SHARE;
    return { team: agreed ? lead : null, source: agreed ? 'links' : null, canSplit: true };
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
 * `share` is the part of `main`'s time linked to a player, and `enoughCount` how many rows
 * from the top it takes to reach `ENOUGH_SHARE` of that time.
 */
export function ownFigures({ clusters, tracks, mapping, ours }) {
    const byId = new Map((tracks || []).map((t) => [String(t.cluster_id), t]));
    const rows = (clusters || []).map((cluster) => ({
        cluster,
        minutes: figureMinutes(cluster, byId.get(String(cluster.cluster_id))),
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
 * (`ownFigures`), from the published `identity`, the coach's matches and their saved answer.
 */
export function ownFiguresOf(identity, mapping, saved) {
    const clusters = identity?.clusters;
    const tracks = identity?.tracks;
    const own = ownTeam({ clusters, tracks, mapping, saved });
    return { own, view: ownFigures({ clusters, tracks, mapping, ours: own.team }) };
}

function summary(main, others, mapping) {
    const total = main.reduce((sum, r) => sum + r.minutes, 0);
    const matched = main.filter((r) => {
        const player = (mapping || {})[String(r.cluster.cluster_id)];
        return player && player !== NOT_A_PLAYER;
    });
    const linked = matched.reduce((sum, r) => sum + r.minutes, 0);

    let enoughCount = main.length;
    let enoughShare = total > 0 ? 1 : 0;
    let running = 0;
    for (let i = 0; i < main.length; i += 1) {
        running += main[i].minutes;
        if (total > 0 && running >= ENOUGH_SHARE * total) {
            enoughCount = i + 1;
            enoughShare = running / total;
            break;
        }
    }

    return {
        main,
        others,
        otherTeam: others.filter((r) => isTeam(r.cluster.team)).length,
        unclear: others.filter((r) => !isTeam(r.cluster.team)).length,
        totalMinutes: total,
        linkedMinutes: linked,
        matchedCount: matched.length,
        share: total > 0 ? linked / total : 0,
        enoughCount,
        enoughShare,
    };
}
