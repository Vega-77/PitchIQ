/**
 * The score nobody entered and the score somebody did.
 *
 * A tag log gives a match's score. Without one the stored score stands, and an entered score is
 * no evidence that goals, assists, fouls and cards were counted.
 */

import { test } from 'node:test';
import assert from 'node:assert/strict';

import * as report from '../shared/report.js';

const PERIOD = { kind: 'period', type: 'kickoff_1st' };

test('only a period or an event makes a tag log', () => {
    assert.equal(report.hasTagLog([]), false);
    assert.equal(report.hasTagLog(null), false);
    assert.equal(report.hasTagLog([{ kind: 'sub', type: 'sub' }]), false);
    assert.equal(report.hasTagLog([PERIOD]), true);
});

test('the coach sees the tags, else the stored score of a published match, else nothing', () => {
    const counts = { us: { goal: 1 }, them: { goal: 0 } };
    const stored = { finalized: true, status: 'full_time', scoreUs: 3, scoreThem: 2 };
    assert.deepEqual(report.shownScore(stored, counts, [PERIOD]), { us: 1, them: 0 });
    assert.deepEqual(report.shownScore(stored, counts, []), { us: 3, them: 2 });
    assert.deepEqual(report.shownScore({ ...stored, finalized: false }, counts, []),
        { us: 3, them: 2 });
    assert.equal(report.shownScore(
        { finalized: false, status: 'first_half', scoreUs: 0, scoreThem: 0 }, counts, [],
    ), null);
    assert.equal(report.shownScore(
        { finalized: true, status: 'scheduled', scoreUs: 0, scoreThem: 0 }, counts, [],
    ), null);
});

test('never ended: tagged, and the status is still in a half or the break', () => {
    for (const status of ['first_half', 'halftime', 'second_half']) {
        assert.equal(report.neverEnded({ status }, [PERIOD]), true, status);
        assert.equal(report.neverEnded({ status }, []), false, status);
    }
    assert.equal(report.neverEnded({ status: 'full_time' }, [PERIOD]), false);
    assert.equal(report.neverEnded({ status: 'scheduled' }, [PERIOD]), false);
});

test('an entered score does not make an untagged report a tagged one', () => {
    // As published before reports said `tagged`: a score of 3-2, no log, noughts.
    const old = {
        scoreUs: 3, scoreThem: 2, goals: 0, assists: 0, fouls: 0, yellowCards: 0, redCards: 0,
        timeline: [], teamCounts: { us: { goal: 0 }, them: { goal: 0 } },
    };
    assert.equal(report.reportTagged(old), false);
    assert.deepEqual(report.reportScore(old), { us: 3, them: 2 });
    const now = { ...old, tagged: false };
    assert.equal(report.reportTagged(now), false);
    assert.deepEqual(report.reportScore(now), { us: 3, them: 2 });
    assert.equal(report.reportScore({ ...now, scoreUs: null, scoreThem: null }), null);
    // A tagged 0-0 and an old 0-0 nobody scored read as they did.
    assert.deepEqual(report.reportScore({ ...now, tagged: true, scoreUs: 0, scoreThem: 0 }),
        { us: 0, them: 0 });
    assert.equal(report.reportScore({ ...old, scoreUs: 0, scoreThem: 0 }), null);
});

const mmss = (s) => `${String(Math.floor(s / 60)).padStart(2, '0')}:${String(Math.floor(s % 60)).padStart(2, '0')}`;
// The second half starts at 5625 s by the report's estimate; the coach saved 5700.
const MATCH = {
    videoOffsetS: 2560, secondHalfVideoS: 5700, halfTimeClockS: null,
    cv: { halves: [{ start_s: 2560, end_s: 5145 }, { start_s: 5625, end_s: 8370 }] },
};

test('a saved second-half kick-off is counted from when half-time was never tapped', () => {
    const clock = report.clockFromMatch(MATCH);
    assert.equal(clock.knowsSecondHalf, false);
    assert.equal(clock.stamp(6112, mmss), '2nd half, 06:52 in');
    assert.equal(clock.isMatchMinute(6112), false);
    assert.equal(report.clockBasisNote(clock),
        'Nobody tapped half-time on the tablet for this match, so first-half times are minutes '
        + 'of the match and second-half times count from the saved second-half kick-off '
        + '(\u201c2nd half, 06:52 in\u201d).');
    assert.deepEqual(report.clockMapNote({ ...MATCH, secondHalfCounted: true }), {
        tone: 'muted',
        text: 'Saved. Nobody tapped half-time on the tablet for this match, so second-half '
            + 'times count from this kick-off (\u201c2nd half, 06:52 in\u201d), not as minutes '
            + 'of the match.',
    });
});

test('a saved kick-off that does not fit between the halves is not used', () => {
    for (const secondHalfVideoS of [100, 9000]) {
        const clock = report.clockFromMatch({ ...MATCH, secondHalfVideoS });
        assert.equal(clock.countedFromSaved, false, String(secondHalfVideoS));
        assert.equal(clock.stamp(6037, mmss), '2nd half, 06:52 in');
    }
});
