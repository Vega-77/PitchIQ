// Team shape: about where each linked player usually was in the team, per half.
//
// `teams.team_a.team_shape` (`pitchiq/team_shape.py`, written only when the run was made with
// PIQ_TEAM_SHAPE=1) lists each figure of the coach's team that the camera followed for 5 minutes
// or more: its usual place against the team-mates in view (metres ahead of / across the team's
// centre, turned to the team's own attack) and a back / middle / front word when it is clear.
// This turns that into what the page draws: one soft area per linked player, who is missing,
// and why, in plain words.
//
// What the figures support: the order of team-mates front to back and side to side, a place
// good to about 6 m, and "mostly back, middle or front". Not an exact spot, a formation, a
// left / centre / right word, or a distance between two players, so none of those is made here.
//
// The picture needs MIN_PLAYERS placed players in a half; fewer draw nothing and say how many
// more links would. A player with two figures in one half gets one area when the two agree
// within AGREE_M on both axes (weighted by minutes), and none when they do not.

import { NOT_A_PLAYER } from './report-player.js?v=176';

export const MIN_PLAYERS = 4;
const AGREE_M = 6;

const LEDE = 'About where each player usually was in the team, from the minutes the '
    + 'camera followed them.';
const SOFT_NOTE = 'The areas are soft on purpose: a place is good to about 6 metres, and '
    + 'a player who changed position during a half shows between the two places.';

const BAND_WORD = {
    back: 'mostly at the back', middle: 'mostly in the middle', front: 'mostly at the front',
};
export const NO_LINE = 'no clear line';
export const ROUGH_NOTE = 'The order is rough when players are close together.';

/** "Max Cedar (7)", or just the name when there is no shirt number. */
export function whoText(area) {
    return area.number != null && area.number !== '' ? `${area.name} (${area.number})` : area.name;
}

/** Whether the report carries a team-shape block with at least one half in it. */
export function hasTeamShape(block) {
    return Array.isArray(block?.halves) && block.halves.length > 0;
}

/** "First half" or "Second half" for a half's number. */
export function halfTitle(half) {
    return half === 2 ? 'Second half' : 'First half';
}

/** The word for a figure's line: "mostly front", or null when it sat between two lines. */
export function bandWord(band) {
    return BAND_WORD[band] || null;
}

/** "Sam", "Sam and Alex", "Sam, Alex and Lee". */
export function nameList(names) {
    if (names.length < 2) return names.join('');
    return `${names.slice(0, -1).join(', ')} and ${names[names.length - 1]}`;
}

/** What to write on a player's area: the shirt number, else a short name. */
export function areaLabel(person) {
    if (person?.number != null && person.number !== '') return String(person.number);
    const first = String(person?.name || '').trim().split(/\s+/)[0] || '?';
    return first.length > 9 ? `${first.slice(0, 8)}.` : first;
}

function weighted(figures, key) {
    const total = figures.reduce((sum, f) => sum + f.minutes, 0);
    return figures.reduce((sum, f) => sum + f[key] * f.minutes, 0) / total;
}

/** Whether every pair of figures sits within AGREE_M of each other on both axes. */
export function figuresAgree(figures) {
    for (let i = 0; i < figures.length; i += 1) {
        for (let j = i + 1; j < figures.length; j += 1) {
            if (Math.abs(figures[i].depth_m - figures[j].depth_m) > AGREE_M) return false;
            if (Math.abs(figures[i].width_m - figures[j].width_m) > AGREE_M) return false;
        }
    }
    return true;
}

function commonBand(figures) {
    // The pooled place keeps a band only when every figure had the same one.
    const bands = new Set(figures.map((f) => f.band));
    return bands.size === 1 ? [...bands][0] : null;
}

function isFigure(f) {
    return f && Number.isFinite(f.depth_m) && Number.isFinite(f.width_m)
        && Number.isFinite(f.minutes) && f.minutes > 0;
}

function linkedPlayer(mapping, clusterId, people) {
    const pid = mapping?.[String(clusterId)];
    // A link to someone not on the roster is no player: skipped, not drawn as "?".
    return pid && pid !== NOT_A_PLAYER && people.has(pid) ? pid : null;
}

function nameOf(people, pid) {
    return people.get(pid)?.name || 'A player';
}

/** Asks for links only when enough unlinked figures with a place exist to make them help. */
function fewSentence(needMore, unlinked, followed) {
    if (!followed) return 'No player was followed long enough in this half.';
    if (unlinked < needMore) return 'Too few players were followed long enough in this half to draw it.';
    return `Not enough to draw yet: ${needMore} more ${needMore === 1 ? 'player' : 'players'} `
        + 'linked to a figure followed for 5 minutes or more would show this half.';
}

/** One half's picture and notes. `expected` is how many players started or played. */
function buildHalf(half, mapping, people, expected) {
    const figures = (half.figures || []).filter(isFigure);
    const known = half.direction_known !== false;
    const byPlayer = new Map();
    let notLinked = 0;
    for (const f of figures) {
        const pid = linkedPlayer(mapping, f.cluster_id, people);
        if (!pid) {
            if (!mapping?.[String(f.cluster_id)]) notLinked += 1;
            continue;
        }
        if (!byPlayer.has(pid)) byPlayer.set(pid, []);
        byPlayer.get(pid).push(f);
    }
    const areas = [];
    const apart = [];
    for (const [pid, own] of byPlayer) {
        if (own.length > 1 && !figuresAgree(own)) {
            apart.push(pid);
            continue;
        }
        const person = people.get(pid) || {};
        areas.push({
            playerId: pid,
            name: nameOf(people, pid),
            label: areaLabel(person),
            number: person.number ?? null,
            depth: weighted(own, 'depth_m'),
            width: weighted(own, 'width_m'),
            band: commonBand(own),
            minutes: own.reduce((sum, f) => sum + f.minutes, 0),
            figures: own.length,
        });
    }
    areas.sort((a, b) => b.depth - a.depth || a.name.localeCompare(b.name));

    // Linked players seen in this half whose figures were all too short to place.
    const short = new Set();
    for (const id of half.cluster_ids || []) {
        const pid = linkedPlayer(mapping, id, people);
        if (pid && !byPlayer.has(pid)) short.add(pid);
    }
    const shortNames = [...short].map((pid) => nameOf(people, pid)).sort();

    const notes = [];
    if (!known) {
        notes.push('The camera could not tell which way the team attacked in this half, so '
            + 'nobody can be placed.');
    } else {
        // Players still missing, never figures: only while fewer players are linked here than
        // started or played, and never more than there are figures to link.
        const linkedHere = byPlayer.size + apart.length + short.size;
        const missing = Math.min(notLinked, Math.max(0, expected - linkedHere));
        if (missing) {
            notes.push(`Not linked yet: up to ${missing} more ${missing === 1 ? 'player' : 'players'} `
                + 'with a figure followed for 5 minutes or more.');
        }
        if (shortNames.length) {
            notes.push(`Followed for under 5 minutes: ${nameList(shortNames)}.`);
        }
        if (apart.length) {
            const names = apart.map((pid) => nameOf(people, pid)).sort();
            notes.push(`${nameList(names)}: their two figures were in different places, so `
                + 'they are left out.');
        }
    }
    const picture = known && areas.length >= MIN_PLAYERS;
    const needMore = known && !picture ? MIN_PLAYERS - areas.length : 0;
    return {
        half: half.half,
        title: halfTitle(half.half),
        attackingEnd: half.attacking_end ?? null,
        directionKnown: known,
        picture,
        areas: picture ? areas : [],
        placed: areas.length,
        needMore,
        notes,
        fewSentence: needMore ? fewSentence(needMore, notLinked, figures.length) : null,
    };
}

/**
 * What the Team shape block shows: `block` is `teams.team_a.team_shape`, `mapping` the coach's
 * cluster-to-player choices (`cvMapping`), `people` a Map from player id to `{ name, number }`.
 * Returns `null` when the report has no such block, so the page draws nothing at all.
 */
export function buildTeamShape(block, mapping, people = new Map(), expected = 11) {
    if (!hasTeamShape(block)) return null;
    const halves = [...block.halves]
        .sort((a, b) => (a.half ?? 1) - (b.half ?? 1))
        .map((half) => buildHalf(half, mapping || {}, people, expected));
    return { lede: LEDE, softNote: SOFT_NOTE, halves };
}

/** The text version of one half's picture, for a screen reader: two orders, no numbers. */
export function halfText(half) {
    if (!half.picture) return half.fewSentence || half.notes[0] || '';
    const front = half.areas.map((a) => `${whoText(a)}, ${bandWord(a.band) || NO_LINE}`);
    const across = [...half.areas].sort((a, b) => a.width - b.width).map(whoText);
    return `${half.title}, the team attacking forward. From the front of the team to the back: `
        + `${front.join('; ')}. Across the team, from one touchline to the other: `
        + `${nameList(across)}. ${ROUGH_NOTE}`;
}
