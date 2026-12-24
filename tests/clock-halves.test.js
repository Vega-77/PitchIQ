/**
 * The match clock with no second-half kick-off saved.
 *
 * A merged report knows where each half sits in the video (`cv.halves`) but not what the match
 * clock read when the second half started. Running the first half's clock straight through the
 * break put every second-half minute late by as long as the break lasted, so such a moment is
 * said as the half and the time into that half's video. With a saved kick-off nothing changes.
 *
 * Run:  node --test tests/clock-halves.test.js
 */

import { test, describe } from 'node:test';
import assert from 'node:assert/strict';

import * as report from '../shared/report.js';

const mmss = (s) => {
    const t = Math.max(0, Math.floor(s));
    return `${String(Math.floor(t / 60)).padStart(2, '0')}:${String(t % 60).padStart(2, '0')}`;
};

// eb: first half 2560..5145 s of the video, second half 5625..8370 s, kick-off offset 2560.
const EB = {
    videoOffsetS: 2560,
    cv: { halves: [{ start_s: 2560, end_s: 5145 }, { start_s: 5625, end_s: 8370 }] },
};

describe('a second half with no saved kick-off', () => {
    const clock = report.clockFromMatch(EB);

    test('says the half and the time into its video, not a late minute', () => {
        // The shot log's 57:57 (video 6037 s) was six minutes late.
        assert.equal(clock.stamp(6037, mmss), '2nd half, 06:52 in');
        assert.equal(clock.stamp(5625, mmss), '2nd half, 00:00 in');
    });

    test('the first half keeps its match minute, and the break is named', () => {
        assert.equal(clock.stamp(2560 + 600, mmss), '10:00');
        assert.equal(clock.stamp(5400, mmss), 'half-time');
    });

    test('a span in one half is said once, in two halves it is said twice', () => {
        assert.equal(clock.stampRange(5625 + 150, 5625 + 2421, mmss), '2nd half, 02:30–40:21 in');
        assert.equal(clock.stampRange(2560 + 60, 2560 + 1860, mmss), '01:00–31:00');
        assert.equal(
            clock.stampRange(2560 + 2400, 5625 + 120, mmss),
            '40:00 – 2nd half, 02:00 in',
        );
    });

    test('a bar says minutes, the same way', () => {
        assert.equal(clock.minuteRange(5625 + 180, 5625 + 540), '2nd half, 3–9 min in');
        assert.equal(clock.minuteRange(2560 + 720, 2560 + 1080), "12–18'");
    });

    test('only the second half is not a match minute', () => {
        assert.equal(clock.isMatchMinute(2600), true);
        assert.equal(clock.isMatchMinute(6000), false);
        assert.equal(clock.knowsSecondHalf, false);
    });

    test('the conversion the rest of the page uses is untouched', () => {
        assert.equal(clock.toClock(6037).clockS, 3477);
        assert.equal(clock.toVideo(3477), 6037);
    });
});

describe('where the halves come from', () => {
    test('a saved kick-off wins: minutes as before', () => {
        const clock = report.clockFromMatch({ ...EB, secondHalfVideoS: 5625, halfTimeClockS: 2585 });
        assert.equal(clock.knowsSecondHalf, true);
        assert.equal(clock.periods, null);
        assert.equal(clock.stamp(6037, mmss), '49:57');
        assert.equal(clock.stampRange(6037, 6100, mmss), '49:57–51:00');
        assert.equal(clock.minuteRange(5625 + 180, 5625 + 540), "46–52'");
    });

    test('an old report with no halves list reads as it always did', () => {
        const clock = report.clockFromMatch({ videoOffsetS: 2560, cv: { durationS: 5330 } });
        assert.equal(clock.periods, null);
        assert.equal(clock.stamp(6037, mmss), '57:57');
    });

    test('no report at all, or a one-half report, reads as it always did', () => {
        assert.equal(report.clockFromMatch({ videoOffsetS: 60 }).stamp(660, mmss), '10:00');
        const one = report.clockFromMatch({
            videoOffsetS: 0, cv: { halves: [{ start_s: 0, end_s: 2400 }] },
        });
        assert.equal(one.stamp(2000, mmss), '33:20');
        assert.equal(one.isMatchMinute(2000), true);
    });

    test('the pressing bars use the same words', () => {
        const trend = report.pressingTrend(
            [{ start_s: 6000, end_s: 6300, allowed: 5, actions: 2, ppda: 2.5 }],
            { clock: report.clockFromMatch(EB) },
        );
        assert.equal(trend.blocks[0].when, '2nd half, 6–11 min in');
        const old = report.pressingTrend(
            [{ start_s: 6000, end_s: 6300, allowed: 5, actions: 2, ppda: 2.5 }], {},
        );
        assert.equal(old.blocks[0].when, "100–105'");
    });

    test('the footage note says what is shown when the halves are known', () => {
        const said = report.clockMapNote({ videoOffsetS: 2560, halvesKnown: true });
        assert.match(said.text, /time into the second half of the video/);
        assert.match(report.clockMapNote({ videoOffsetS: 2560 }).text, /land[s]? late/);
    });
});

describe('minutes a figure was followed (the linking list)', () => {
    test('the track row first, then the figure\'s seen time, then frames at the report rate', () => {
        const cluster = { sightings: 42801, seen_s: 1426.7 };
        assert.equal(report.followedMinutes(cluster, { minutes_tracked: 23.78 }, 30), 23.78);
        assert.equal(report.followedMinutes(cluster, null, 30), 1426.7 / 60);
        assert.equal(report.followedMinutes({ sightings: 42801 }, null, 30), 42801 / 30 / 60);
    });

    test('without a rate there is no time, and no guess', () => {
        assert.equal(report.followedMinutes({ sightings: 42801 }, null, null), null);
        assert.equal(report.followedMinutes({ sightings: 42801 }, { minutes_tracked: null }), null);
        assert.equal(report.followedMinutes(null, null, 30), null);
    });
});
