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

import { NOT_A_PLAYER } from './report-player.js?v=178';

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
    return { lede: LEDE, softNote: SOFT_NOTE, turnNote: turnNote(halves), halves };
}

/**
 * Says which way our team attacks in the pictures: to the right in every one, whichever way it
 * really attacked in that half (a half's figures are already turned to the team's own attack,
 * `pitchiq/team_shape.py`, and the picture always draws that arrow to the right). It does not
 * say a picture was "turned": only some are, and that is not something a coach needs. Null when
 * no picture is drawn.
 */
export function turnNote(halves) {
    const drawn = (halves || []).filter((h) => h.picture).length;
    if (!drawn) return null;
    const which = drawn === 1 ? 'In the picture' : drawn === 2 ? 'In both pictures' : 'In all the pictures';
    return `${which} our team attacks to the right.`;
}

const CHAR_PX = 10; // a label's width per character at the picture's label size (17px, bold)
const LABEL_BOX_H = 18;
const SEARCH_STEP_PX = 8;

/**
 * Where each area and its label go in the picture.
 *
 * `g` is the picture's geometry: `{ width, centreY, pxPerM, reachDepthM, reachWidthM, radiusPx }`
 * (the soft area's radius in pixels). An area sits at its depth and width from the team's centre,
 * clamped to the reach. Its label starts on the area and moves the least distance that clears
 * every label already placed (a box a character wide each, a few pixels of air round it), but
 * never further from the area's centre than inside its soft area (`radiusPx` less a margin), and
 * never off the picture. When no spot is clear (more labels than room) the least-crowded spot is
 * taken. Placed in the order given, so the same report always draws the same picture.
 * Returns `[{ x, y, labelX, labelY, area }]`: the area's centre and the label's centre.
 */
export function placeLabels(areas, g) {
    const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
    const reach = g.radiusPx - 6;
    const offsets = [];
    const steps = Math.floor(reach / SEARCH_STEP_PX);
    for (let j = -steps; j <= steps; j += 1) {
        for (let i = -steps; i <= steps; i += 1) {
            const dx = i * SEARCH_STEP_PX;
            const dy = j * SEARCH_STEP_PX;
            if (Math.hypot(dx, dy) <= reach) offsets.push([dx, dy]);
        }
    }
    offsets.sort((a, b) => Math.hypot(...a) - Math.hypot(...b) || a[1] - b[1] || a[0] - b[0]);

    const crowd = (box, others) => others.reduce((sum, o) => {
        const w = Math.min(box.x + box.w / 2, o.x + o.w / 2) - Math.max(box.x - box.w / 2, o.x - o.w / 2);
        const h = Math.min(box.y + box.h / 2, o.y + o.h / 2) - Math.max(box.y - box.h / 2, o.y - o.h / 2);
        return sum + (w > -2 && h > -2 ? (w + 2) * (h + 2) : 0);
    }, 0);

    const boxes = [];
    return areas.map((area) => {
        const x = g.width / 2 + clamp(area.depth, -g.reachDepthM, g.reachDepthM) * g.pxPerM;
        const y = g.centreY + clamp(area.width, -g.reachWidthM, g.reachWidthM) * g.pxPerM;
        const w = String(area.label).length * CHAR_PX;
        let best = null;
        for (const [dx, dy] of offsets) {
            const box = { x: x + dx, y: y + dy, w, h: LABEL_BOX_H };
            if (box.x - w / 2 < 0 || box.x + w / 2 > g.width) continue;
            const overlap = crowd(box, boxes);
            if (!best || overlap < best.overlap) best = { box, overlap };
            if (!overlap) break;
        }
        best ||= { box: { x, y, w, h: LABEL_BOX_H } };
        boxes.push(best.box);
        return { x, y, labelX: best.box.x, labelY: best.box.y, area };
    });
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
