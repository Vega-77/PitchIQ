// Team shape on the coach's match report: about where each linked player usually was in the
// team, one soft area each, a half at a time.
//
// One of the coach page's modules. The reading of the report is `shared/team-shape.js`; this
// only draws it. A report with no `teams.team_a.team_shape` (the run was not made with
// PIQ_TEAM_SHAPE=1) gets no block at all. Only the coach's own team is ever shown.

import { svgEl } from '../shared/svg.js?v=176';
import {
    buildTeamShape, halfText, bandWord, whoText, NO_LINE, ROUGH_NOTE,
} from '../shared/team-shape.js?v=176';
import { byId, setText } from '../shared/ui.js?v=176';
import { activeCv, state } from './shell.js?v=176';

// The picture: the team's centre in the middle, the team attacking to the right. No pitch is
// drawn, because a place against the team's own players says nothing about the lines.
const VIEW_W = 480;
const VIEW_H = 500;
const PX_PER_M = 9.5;
const REACH_DEPTH_M = 24;
const REACH_WIDTH_M = 17;
const AREA_RADIUS_M = 6; // the soft area: a place is good to about this much
const LABEL_STEP = 17;
const CENTRE_Y = 222;

const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

/** A player id -> `{ name, number }` from the match's roster. */
function rosterPeople(roster) {
    return new Map((roster || []).map((p) => [p.id, { name: p.playerName, number: p.jerseyNumber }]));
}

/** How many players started or played: those with a stint, else a side of 11. */
function expectedPlayers(roster) {
    const played = (roster || []).filter((p) => (p.stints || []).length).length;
    return played >= 7 ? played : 11;
}

/** Where each area sits and where its label goes: a later label steps down off an earlier one. */
function spreadLabels(areas) {
    const placed = [];
    for (const area of areas) {
        const x = VIEW_W / 2 + clamp(area.depth, -REACH_DEPTH_M, REACH_DEPTH_M) * PX_PER_M;
        const y = CENTRE_Y + clamp(area.width, -REACH_WIDTH_M, REACH_WIDTH_M) * PX_PER_M;
        // The label stays on its own area: nudged up or down a step or two, never far.
        const clear = (ly) => !placed.some((p) => Math.abs(p.x - x) < 34 && Math.abs(p.labelY - ly) < LABEL_STEP);
        const labelY = [0, LABEL_STEP, -LABEL_STEP, 2 * LABEL_STEP, -2 * LABEL_STEP]
            .map((d) => y + d).find(clear) ?? y;
        placed.push({ x, y, labelY, area });
    }
    return placed;
}

function drawPicture(half, index) {
    const svg = svgEl('svg', {
        viewBox: `0 0 ${VIEW_W} ${VIEW_H}`,
        class: 'teamshape-svg',
        role: 'img',
        'aria-label': halfText(half),
    });
    const gradient = `teamshape-soft-${index}`;
    const defs = svgEl('defs');
    const radial = svgEl('radialGradient', { id: gradient });
    radial.append(
        svgEl('stop', { offset: '0%', class: 'teamshape-stop teamshape-stop-in' }),
        svgEl('stop', { offset: '100%', class: 'teamshape-stop teamshape-stop-out' }),
    );
    defs.append(radial);
    svg.append(defs);

    const radius = AREA_RADIUS_M * PX_PER_M;
    const spots = spreadLabels(half.areas);
    for (const { x, y } of spots) {
        svg.append(svgEl('circle', {
            cx: x, cy: y, r: radius, fill: `url(#${gradient})`, class: 'teamshape-area',
        }));
    }
    for (const { x, labelY, area } of spots) {
        const text = svgEl('text', {
            x, y: labelY + 5, 'text-anchor': 'middle', class: 'teamshape-label',
        });
        text.textContent = area.label;
        svg.append(text);
    }

    // The way the team attacked: an arrow and words, so it needs no colour.
    const base = VIEW_H - 14;
    const mid = VIEW_W / 2;
    svg.append(
        svgEl('line', { x1: mid - 90, y1: base, x2: mid + 70, y2: base, class: 'teamshape-arrow' }),
        svgEl('polygon', {
            points: `${mid + 82},${base} ${mid + 66},${base - 7} ${mid + 66},${base + 7}`, class: 'teamshape-arrowhead',
        }),
    );
    const words = svgEl('text', {
        x: mid - 4, y: base - 14, 'text-anchor': 'middle', class: 'teamshape-axis',
    });
    words.textContent = 'The team attacks this way';
    svg.append(words);
    return svg;
}

function drawList(half) {
    const list = document.createElement('ul');
    list.className = 'teamshape-list';
    for (const area of half.areas) {
        const item = document.createElement('li');
        const who = document.createElement('span');
        who.className = 'teamshape-who';
        who.textContent = whoText(area);
        const label = document.createElement('span');
        label.className = 'teamshape-where';
        label.textContent = bandWord(area.band) || NO_LINE;
        item.append(who, label);
        list.append(item);
    }
    return list;
}

function drawHalf(half, index) {
    const wrap = document.createElement('div');
    wrap.className = 'teamshape-half';
    const title = document.createElement('h4');
    title.className = 'teamshape-title';
    title.textContent = half.title;
    wrap.append(title);
    if (half.picture) {
        const figure = document.createElement('div');
        figure.className = 'teamshape-figure';
        figure.append(drawPicture(half, index));
        const side = document.createElement('div');
        side.className = 'teamshape-side';
        const head = document.createElement('p');
        head.className = 'muted teamshape-listhead';
        head.textContent = 'From the front of the team to the back';
        const rough = document.createElement('p');
        rough.className = 'muted teamshape-rough';
        rough.textContent = ROUGH_NOTE;
        side.append(head, drawList(half), rough);
        figure.append(side);
        wrap.append(figure);
    } else if (half.fewSentence) {
        const few = document.createElement('p');
        few.textContent = half.fewSentence;
        wrap.append(few);
    }
    for (const note of half.notes) {
        const p = document.createElement('p');
        p.className = 'muted teamshape-note';
        p.textContent = note;
        wrap.append(p);
    }
    return wrap;
}

export function renderTeamShape() {
    const block = byId('cv-teamshape-block');
    if (!block) return;
    const view = state.cvPreview ? null : buildTeamShape(
        activeCv()?.teams?.team_a?.team_shape,
        state.match?.cvMapping,
        rosterPeople(state.match?.roster),
        expectedPlayers(state.match?.roster),
    );
    block.classList.toggle('hidden', !view);
    if (!view) return;
    setText('cv-teamshape-lede', view.lede);
    const halves = byId('cv-teamshape-halves');
    halves.innerHTML = '';
    view.halves.forEach((half, i) => halves.append(drawHalf(half, i)));
    setText('cv-teamshape-note', view.softNote);
}
