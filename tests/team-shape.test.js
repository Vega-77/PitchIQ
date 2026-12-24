/**
 * Team shape: what the coach's page makes of `teams.team_a.team_shape`.
 *
 * Run:  node --test tests/team-shape.test.js
 */

import { test, describe } from 'node:test';
import assert from 'node:assert/strict';

import * as S from '../shared/team-shape.js';
import { NOT_A_PLAYER } from '../shared/report-player.js';

const fig = (cluster_id, minutes, depth_m, width_m, band = null) => (
    { cluster_id, minutes, depth_m, width_m, band }
);
const people = new Map([
    ['a', { name: 'Sam Alder', number: 4 }],
    ['b', { name: 'Rae Birch', number: 7 }],
    ['c', { name: 'Amir Cole', number: null }],
    ['d', { name: 'Jo Dunn', number: 11 }],
    ['e', { name: 'Konstantinopoulos', number: null }],
]);
const half = (figures, extra = {}) => (
    { half: 1, direction_known: true, attacking_end: 'right', figures, cluster_ids: [], ...extra }
);
const block = (...halves) => ({ halves });
const four = [fig(0, 12, -9, 5, 'back'), fig(1, 10, -2, -6, 'middle'), fig(2, 8, 5, 8, 'front'), fig(3, 7, 9, -9, 'front')];
const linkAll = { 0: 'a', 1: 'b', 2: 'c', 3: 'd' };

describe('a report with no team shape', () => {
    test('has no block at all', () => {
        assert.equal(S.hasTeamShape(undefined), false);
        assert.equal(S.hasTeamShape({}), false);
        assert.equal(S.hasTeamShape({ halves: [] }), false);
        assert.equal(S.buildTeamShape(undefined, linkAll, people), null);
        assert.equal(S.buildTeamShape({ halves: [] }, linkAll, people), null);
        assert.equal(S.buildTeamShape(null, null), null);
    });
});

describe('the picture', () => {
    test('one soft area per linked player, the front of the team first', () => {
        const view = S.buildTeamShape(block(half(four)), linkAll, people);
        const [first] = view.halves;
        assert.equal(first.picture, true);
        assert.equal(first.title, 'First half');
        assert.deepEqual(first.areas.map((a) => a.playerId), ['d', 'c', 'b', 'a']);
        assert.deepEqual(first.areas.map((a) => a.label), ['11', 'Amir', '7', '4']);
        assert.equal(first.needMore, 0);
        assert.deepEqual(first.notes, []);
    });

    test('a shirt number labels the area, else a short first name', () => {
        assert.equal(S.areaLabel({ name: 'Sam Alder', number: 4 }), '4');
        assert.equal(S.areaLabel({ name: 'Sam Alder', number: null }), 'Sam');
        assert.equal(S.areaLabel({ name: 'Konstantinopoulos' }), 'Konstant.');
        assert.equal(S.areaLabel({}), '?');
    });

    test('the place is the figure\'s own, in metres, with its band word when clear', () => {
        const [a] = S.buildTeamShape(block(half(four)), linkAll, people).halves[0].areas.slice(-1);
        assert.equal(a.depth, -9);
        assert.equal(a.width, 5);
        assert.equal(a.band, 'back');
        assert.equal(S.bandWord('back'), 'mostly at the back');
        assert.equal(S.bandWord('middle'), 'mostly in the middle');
        assert.equal(S.bandWord('front'), 'mostly at the front');
        assert.equal(S.bandWord(null), null);
    });

    test('a figure with no clear numbers is not drawn', () => {
        const bad = [...four, fig(4, 9, Number.NaN, 2), { cluster_id: 5, minutes: 6 }];
        const view = S.buildTeamShape(block(half(bad)), { ...linkAll, 4: 'e', 5: 'e' }, people);
        assert.equal(view.halves[0].areas.length, 4);
    });
});

describe('who is missing, and why', () => {
    test('a figure nobody linked is counted, once or many', () => {
        const one = S.buildTeamShape(block(half([...four, fig(9, 6, 1, 1)])), linkAll, people);
        assert.deepEqual(one.halves[0].notes, ['Not linked yet: up to 1 more player with a figure followed for 5 minutes or more.']);
        const two = S.buildTeamShape(block(half([...four, fig(9, 6, 1, 1), fig(10, 5, 2, 2)])), linkAll, people);
        assert.deepEqual(two.halves[0].notes, ['Not linked yet: up to 2 more players with a figure followed for 5 minutes or more.']);
    });

    test('a figure the coach marked not-a-player is neither drawn nor asked for', () => {
        const view = S.buildTeamShape(block(half([...four, fig(9, 6, 1, 1)])), { ...linkAll, 9: NOT_A_PLAYER }, people);
        assert.equal(view.halves[0].areas.length, 4);
        assert.deepEqual(view.halves[0].notes, []);
    });

    test('it asks only while fewer players are linked than started, and for players not figures', () => {
        const extra = [...four, fig(9, 6, 1, 1), fig(10, 6, 2, 2), fig(11, 6, 3, 3)];
        const asked = (expected) => S.buildTeamShape(block(half(extra)), linkAll, people, expected).halves[0].notes;
        assert.deepEqual(asked(5), ['Not linked yet: up to 1 more player with a figure followed for 5 minutes or more.']);
        assert.deepEqual(asked(4), []);
        assert.deepEqual(asked(2), []);
    });

    test('a second figure of a player already linked asks for nothing', () => {
        const view = S.buildTeamShape(block(half([...four, fig(9, 6, -8, 5)])), { ...linkAll, 9: 'a' }, people, 4);
        assert.deepEqual(view.halves[0].notes, []);
    });

    test('a link to someone not on the roster is skipped, not drawn as a question mark', () => {
        const view = S.buildTeamShape(block(half([...four, fig(9, 6, 1, 1)])), { ...linkAll, 9: 'gone' }, people);
        assert.equal(view.halves[0].areas.length, 4);
        assert.ok(view.halves[0].areas.every((a) => a.label !== '?' && a.name !== 'A player'));
        assert.deepEqual(view.halves[0].notes, []);
    });

    test('a linked player seen in the half but under 5 minutes is named', () => {
        const h = half(four, { cluster_ids: [0, 1, 2, 3, 40, 41] });
        const view = S.buildTeamShape(block(h), { ...linkAll, 40: 'e', 41: 'e' }, people);
        assert.deepEqual(view.halves[0].notes, ['Followed for under 5 minutes: Konstantinopoulos.']);
    });

    test('two such players read as a list', () => {
        const h = half(four, { cluster_ids: [40, 41] });
        const view = S.buildTeamShape(block(h), { ...linkAll, 40: 'e', 41: 'c' }, people);
        // Amir has a place from his other figure, so only the one with none is named
        assert.deepEqual(view.halves[0].notes, ['Followed for under 5 minutes: Konstantinopoulos.']);
        assert.equal(S.nameList(['Sam', 'Rae']), 'Sam and Rae');
        assert.equal(S.nameList(['Sam', 'Rae', 'Jo']), 'Sam, Rae and Jo');
        assert.equal(S.nameList([]), '');
    });

    test('no attack direction: nobody is placed and it says so', () => {
        const h = half([], { direction_known: false, attacking_end: null, cluster_ids: [0, 1] });
        const view = S.buildTeamShape(block(h), linkAll, people);
        const [first] = view.halves;
        assert.equal(first.picture, false);
        assert.equal(first.needMore, 0);
        assert.equal(first.fewSentence, null);
        assert.deepEqual(first.notes, [
            'The camera could not tell which way the team attacked in this half, so nobody can be placed.',
        ]);
    });
});

describe('too few players', () => {
    test('fewer than four draw nothing and say how many more links would', () => {
        const three = four.slice(0, 3);
        const view = S.buildTeamShape(block(half([...three, fig(9, 6, 1, 1)])), linkAll, people);
        const [first] = view.halves;
        assert.equal(first.picture, false);
        assert.deepEqual(first.areas, []);
        assert.equal(first.needMore, 1);
        assert.equal(first.fewSentence,
            'Not enough to draw yet: 1 more player linked to a figure followed for 5 minutes or more '
            + 'would show this half.');
        const none = S.buildTeamShape(block(half([...three, fig(9, 6, 1, 1)])), {}, people).halves[0];
        assert.equal(none.needMore, 4);
        assert.match(none.fewSentence, /^Not enough to draw yet: 4 more players linked/);
        const lots = S.buildTeamShape(block(half([...four, fig(9, 6, 1, 1), fig(10, 6, 1, 1)])), {}, people).halves[0];
        assert.match(lots.fewSentence, /^Not enough to draw yet: 4 more players linked/);
    });

    test('a half nobody was followed long enough in never asks for links', () => {
        const h = S.buildTeamShape(block(half([])), linkAll, people).halves[0];
        assert.equal(h.fewSentence, 'No player was followed long enough in this half.');
        const two = S.buildTeamShape(block(half(four.slice(0, 2))), linkAll, people).halves[0];
        assert.equal(two.fewSentence, 'Too few players were followed long enough in this half to draw it.');
    });

    test('exactly four is enough', () => {
        assert.equal(S.MIN_PLAYERS, 4);
        assert.equal(S.buildTeamShape(block(half(four)), linkAll, people).halves[0].picture, true);
    });
});

describe('a player with two figures in one half', () => {
    const two = (a, b) => [fig(0, 10, a[0], a[1]), fig(5, 20, b[0], b[1]), ...four.slice(1)];
    const map = { ...linkAll, 5: 'a' };

    test('agreeing within 6 m on both axes: one area, weighted by minutes', () => {
        const view = S.buildTeamShape(block(half(two([0, 0], [6, 3]))), map, people);
        const sam = view.halves[0].areas.find((a) => a.playerId === 'a');
        assert.equal(view.halves[0].areas.filter((a) => a.playerId === 'a').length, 1);
        assert.ok(Math.abs(sam.depth - 4) < 1e-9, sam.depth);
        assert.ok(Math.abs(sam.width - 2) < 1e-9, sam.width);
        assert.equal(sam.minutes, 30);
        assert.equal(sam.figures, 2);
        assert.deepEqual(view.halves[0].notes, []);
    });

    test('the pooled place keeps a band only when both figures had it', () => {
        const same = [{ ...fig(0, 10, 5, 0), band: 'front' }, { ...fig(5, 10, 6, 0), band: 'front' }];
        const mixed = [{ ...fig(0, 10, 5, 0), band: 'front' }, { ...fig(5, 10, 6, 0), band: null }];
        const run = (pair) => S.buildTeamShape(block(half([...pair, ...four.slice(1)])), map, people)
            .halves[0].areas.find((a) => a.playerId === 'a').band;
        assert.equal(run(same), 'front');
        assert.equal(run(mixed), null);
    });

    test('exactly 6 m apart still agree; further on either axis is left out and said', () => {
        assert.equal(S.figuresAgree([fig(0, 5, 0, 0), fig(1, 5, 6, -6)]), true);
        assert.equal(S.figuresAgree([fig(0, 5, 0, 0), fig(1, 5, 6.1, 0)]), false);
        assert.equal(S.figuresAgree([fig(0, 5, 0, 0), fig(1, 5, 0, 6.1)]), false);
        const view = S.buildTeamShape(block(half([...two([0, 0], [7, 0]), fig(7, 5, 3, 3)])), { ...map, 7: 'e' }, people);
        const [first] = view.halves;
        assert.equal(first.areas.some((a) => a.playerId === 'a'), false);
        assert.equal(first.areas.length, 4); // b, c, d and e: Sam is not counted
        assert.ok(first.notes.includes('Sam Alder: their two figures were in different places, so they are left out.'));
    });

    test('two players left out read together', () => {
        const figs = [fig(0, 10, 0, 0), fig(5, 10, 9, 0), fig(1, 10, 0, 0), fig(6, 10, 0, 9), fig(2, 8, 5, 5), fig(3, 7, 9, 9)];
        const view = S.buildTeamShape(block(half(figs)), { 0: 'a', 5: 'a', 1: 'b', 6: 'b', 2: 'c', 3: 'd' }, people);
        assert.ok(view.halves[0].notes.includes(
            'Rae Birch and Sam Alder: their two figures were in different places, so they are left out.',
        ) || view.halves[0].notes.includes(
            'Sam Alder and Rae Birch: their two figures were in different places, so they are left out.',
        ));
        assert.equal(view.halves[0].picture, false); // only two players placed
    });
});

describe('two halves', () => {
    test('each half stands alone, in order, with its own title and numbers', () => {
        const second = { ...half(four.slice(0, 2).map((f) => ({ ...f, depth_m: -f.depth_m }))), half: 2, attacking_end: 'left' };
        const view = S.buildTeamShape(block(second, half(four)), linkAll, people);
        assert.deepEqual(view.halves.map((h) => h.title), ['First half', 'Second half']);
        assert.equal(view.halves[0].picture, true);
        assert.equal(view.halves[1].picture, false);
        assert.equal(view.halves[1].needMore, 2);
        assert.match(view.halves[1].fewSentence, /^Too few/);
        assert.equal(view.halves[1].attackingEnd, 'left');
        assert.equal(S.halfTitle(2), 'Second half');
        assert.equal(S.halfTitle(1), 'First half');
    });

    test('a report of the second half alone is not called the first', () => {
        const view = S.buildTeamShape(block({ ...half(four), half: 2 }), linkAll, people);
        assert.equal(view.halves[0].title, 'Second half');
    });
});

describe('the words', () => {
    test('the plain sentence and the footnote', () => {
        const view = S.buildTeamShape(block(half(four)), linkAll, people);
        assert.equal(view.lede,
            'About where each player usually was in the team, from the minutes the camera followed them.');
        assert.equal(view.softNote,
            'The areas are soft on purpose: a place is good to about 6 metres, and a player who changed '
            + 'position during a half shows between the two places.');
    });

    test('nothing in the words is a formation, a left/right label or a distance', () => {
        const view = S.buildTeamShape(block(half([...four, fig(9, 6, 1, 1)], { cluster_ids: [40] })), { ...linkAll, 40: 'e' }, people);
        const all = [view.lede, view.softNote, ...view.halves.flatMap((h) => [...h.notes, S.halfText(h)])].join(' ');
        assert.doesNotMatch(all, /\b(left|right|centre|4-4-2|formation|wing)\b/i);
    });

    test('the text version gives the order front to back, then across', () => {
        const text = S.halfText(S.buildTeamShape(block(half(four)), linkAll, people).halves[0]);
        assert.equal(text,
            'First half, the team attacking forward. From the front of the team to the back: '
            + 'Jo Dunn (11), mostly at the front; Amir Cole, mostly at the front; '
            + 'Rae Birch (7), mostly in the middle; Sam Alder (4), mostly at the back. '
            + 'Across the team, from one touchline to the other: '
            + 'Jo Dunn (11), Rae Birch (7), Sam Alder (4) and Amir Cole. '
            + 'The order is rough when players are close together.');
        assert.equal(S.whoText({ name: 'Max Cedar', number: 7 }), 'Max Cedar (7)');
        assert.equal(S.NO_LINE, 'no clear line');
    });

    test('a half with no picture reads as its sentence', () => {
        const h = S.buildTeamShape(block(half(four.slice(0, 2))), linkAll, people).halves[0];
        assert.equal(S.halfText(h), h.fewSentence);
    });
});

describe('the labels on the picture', () => {
    const g = { width: 480, centreY: 222, pxPerM: 9.5, reachDepthM: 24, reachWidthM: 17, radiusPx: 57 };
    const area = (label, depth, width) => ({ label, depth, width });
    const boxOf = (p) => ({ x: p.labelX, y: p.labelY, w: String(p.area.label).length * 10 });
    const touch = (a, b) => Math.abs(a.x - b.x) < (a.w + b.w) / 2 && Math.abs(a.y - b.y) < 18;
    const apart = (placed) => placed.every((p, i) => placed.slice(i + 1).every((q) => !touch(boxOf(p), boxOf(q))));
    const near = (placed) => placed.every((p) => Math.hypot(p.labelX - p.x, p.labelY - p.y) <= g.radiusPx);

    test('two players at the same spot get two labels that do not touch, each on its own area', () => {
        const placed = S.placeLabels([area('6', -11.2, -5.0), area('11', -11.2, -5.0)], g);
        assert.equal(placed.length, 2);
        assert.ok(apart(placed), JSON.stringify(placed));
        assert.ok(near(placed));
        // The first stays where it is; only the later one moves.
        assert.deepEqual([placed[0].labelX, placed[0].labelY], [placed[0].x, placed[0].y]);
    });

    test('a crowded half keeps every label apart and near its area (the second half of a whole game)', () => {
        // The second half's figures of the full-match report: depth, width, in metres.
        const crowd = [
            ['1', 5.2, -5.9], ['2', 0.4, 8.8], ['3', 7.0, -17.8], ['4', -3.5, 14.0], ['5', 7.0, -17.8],
            ['6', -11.2, -5.0], ['7', -11.2, -5.0], ['8', -6.0, -3.2], ['9', -9.5, -9.1], ['10', 4.0, 3.0],
            ['11', -11.2, -5.0],
        ].map(([label, depth, width]) => area(label, depth, width));
        const placed = S.placeLabels(crowd, g);
        assert.ok(apart(placed), 'two labels touch');
        assert.ok(near(placed), 'a label left its area');
        assert.deepEqual(S.placeLabels(crowd, g), placed, 'the same half drew two ways');
    });

    test('names fit too, and nothing leaves the picture', () => {
        const placed = S.placeLabels([area('Konstant.', 24, 17), area('Amir', 24, 17), area('4', -30, -20)], g);
        assert.ok(apart(placed));
        for (const p of placed) {
            const w = String(p.area.label).length * 10;
            assert.ok(p.labelX - w / 2 >= 0 && p.labelX + w / 2 <= g.width, p.area.label);
        }
    });

    test('a lone area keeps its label on it', () => {
        const [p] = S.placeLabels([area('7', 3, 4)], g);
        assert.deepEqual([p.labelX, p.labelY], [p.x, p.y]);
        assert.equal(p.x, 240 + 3 * 9.5);
    });
});

describe('how the pictures are turned', () => {
    const second = (figures) => ({ ...half(figures), half: 2, attacking_end: 'left' });

    test('two pictures say our team attacks to the right in both, and nothing about turning', () => {
        const view = S.buildTeamShape(block(half(four), second(four)), linkAll, people);
        assert.equal(view.turnNote, 'In both pictures our team attacks to the right.');
        assert.ok(!/turned/.test(view.turnNote));
    });

    test('one picture says so for the one, and a half with no picture is not counted', () => {
        const one = S.buildTeamShape(block(half(four)), linkAll, people);
        assert.equal(one.turnNote, 'In the picture our team attacks to the right.');
        const mixed = S.buildTeamShape(block(half(four), second(four.slice(0, 2))), linkAll, people);
        assert.equal(mixed.turnNote, 'In the picture our team attacks to the right.');
        const none = S.buildTeamShape(block(half(four.slice(0, 2))), linkAll, people);
        assert.equal(none.turnNote, null);
        assert.equal(S.turnNote([]), null);
        assert.equal(S.turnNote(undefined), null);
    });
});
