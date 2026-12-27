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
        assert.equal(trend.blocks[0].label, null);
        assert.equal(trend.inVideo, false);
        const old = report.pressingTrend(
            [{ start_s: 6000, end_s: 6300, allowed: 5, actions: 2, ppda: 2.5 }], {},
        );
        assert.equal(old.blocks[0].when, '100–105 min into the video');
        assert.equal(old.blocks[0].label, '100–105 min');
        assert.equal(old.inVideo, true);
    });

    test('with no halves and no half-time tap the pressing rows do not claim match minutes', () => {
        // The clock runs through the break here, so "100–105'" would be a minute nobody played.
        const trend = report.pressingTrend(
            [{ start_s: 6600, end_s: 6900, allowed: 5, actions: 2, ppda: 2.5 }],
            { clock: report.clockFromMatch({ videoOffsetS: 600, cv: { durationS: 7000 } }) },
        );
        assert.equal(trend.blocks[0].when, '110–115 min into the video');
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

// The two real matches with no kick-off offset saved, against the raw event times of their
// reports (PitchIQ-data/s4-3 ww_report.json, eb_report.json): a moment's time into its half is
// its timestamp minus where that half starts in `cv.halves`.
const WW_NONE = { cv: { halves: [{ start_s: 780, end_s: 3360.033 }, { start_s: 4020, end_s: 7005.033 }] } };
const EB_NONE = { cv: { halves: [{ start_s: 2560, end_s: 5145.033 }, { start_s: 5625, end_s: 8370.033 }] } };
const WW_FIRST = [[831.433, '00:51'], [1353.5, '09:33'], [1930.633, '19:10'], [2416.867, '27:16'], [3260.4, '41:20']];
const EB_FIRST = [[2582.8, '00:22'], [3172.933, '10:12'], [3968.8, '23:28'], [4563.167, '33:23'], [5039.8, '41:19']];

describe('a first half with no kick-off offset saved', () => {
    for (const [name, match, first, second, secondAt] of [
        ['ww', WW_NONE, WW_FIRST, 5407, '23:07'],
        ['eb', EB_NONE, EB_FIRST, 7112, '24:47'],
    ]) {
        test(`${name}: the first half counts from where it starts, not from the video's start`, () => {
            const clock = report.clockFromMatch(match);
            assert.equal(clock.offsetKnown, false);
            for (const [t, into] of first) assert.equal(clock.stamp(t, mmss), `1st half, ${into} in`);
            assert.equal(clock.stamp(second, mmss), `2nd half, ${secondAt} in`);
            assert.equal(clock.isMatchMinute(first[0][0]), false);
            assert.equal(clock.isMatchMinute(second), false);
        });
    }

    test('ww and eb: the longest lost stretches the check reported (the fault was 55:20 and 70:59)', () => {
        assert.equal(report.clockFromMatch(WW_NONE).stamp(3320, mmss), '1st half, 42:20 in');
        assert.equal(report.clockFromMatch(EB_NONE).stamp(4259, mmss), '1st half, 28:19 in');
        assert.equal(report.clockFromMatch(WW_NONE).stamp(6606, mmss), '2nd half, 43:06 in');
    });

    test('inside a sentence the time reads "31:03 into the first half"; lists keep the short form', () => {
        const ww = report.clockFromMatch(WW_NONE);
        assert.equal(ww.stampInSentence(3320, mmss), '42:20 into the first half');
        assert.equal(ww.stampInSentence(6606, mmss), '43:06 into the second half');
        assert.equal(ww.stamp(3320, mmss), '1st half, 42:20 in');
        assert.equal(ww.stampInSentence(3400, mmss), 'half-time');
        // A time that is already a match minute, or only one half's footage, reads as before.
        assert.equal(report.clockFromMatch({ videoOffsetS: 60 }).stampInSentence(660, mmss), '10:00');
        assert.equal(report.clockFromMatch({ cv: { halves: [{ start_s: 100, end_s: 3000 }] } })
            .stampInSentence(1000, mmss), '15:00 into the half');
        const warnings = ['ww1: the ball was not located for 34s from 3320s, and with no tagged log there is nothing that could explain it. Nothing in that stretch reached possession, territory or the event list'];
        const [line] = report.plainWarnings(warnings, 'ww1+ww2', { when: (t) => ww.stampInSentence(t, mmss) }).shown;
        assert.match(line, /from 42:20 into the first half\)/);
    });

    test('ranges, bars and the break say the same thing', () => {
        const ww = report.clockFromMatch(WW_NONE);
        assert.equal(ww.stampRange(780 + 60, 780 + 1860, mmss), '1st half, 01:00\u201331:00 in');
        assert.equal(ww.stampRange(780 + 2400, 4020 + 120, mmss), '1st half, 40:00 in \u2013 2nd half, 02:00 in');
        assert.equal(ww.stampRange(3400, 3900, mmss), 'half-time');
        assert.equal(ww.stamp(3600, mmss), 'half-time');
        assert.equal(ww.minuteRange(780 + 720, 780 + 1080), '1st half, 12\u201318 min in');
        // eb's first two pressing blocks read "13-28'" and "43-58'" when the video's time stood in for the clock.
        const eb = report.clockFromMatch(EB_NONE);
        assert.equal(eb.minuteRange(2560 + 13 * 60, 2560 + 28 * 60), '1st half, 13\u201328 min in');
        assert.equal(eb.minuteRange(5625 + 180, 5625 + 540), '2nd half, 3\u20139 min in');
        assert.equal(eb.stamp(100, mmss), '1st half, 00:00 in', 'before the half starts reads as its start');
    });

    test('a missing offset is not an offset saved as 0', () => {
        // Halves that start at the start of the video: a saved 0 is a kick-off there.
        const saved0 = report.clockFromMatch({
            videoOffsetS: 0,
            cv: { halves: [{ start_s: 0, end_s: 2580 }, { start_s: 3240, end_s: 6225 }] },
        });
        assert.equal(saved0.offsetKnown, true);
        assert.equal(saved0.stamp(1000, mmss), '16:40');
        assert.equal(report.clockFromMatch({ ...WW_NONE, videoOffsetS: null }).offsetKnown, false);
        assert.equal(report.clockFromMatch({ ...WW_NONE, videoOffsetS: 780 }).stamp(3320, mmss), '42:20');
    });

    test('a kick-off with no offset beside it is not used to place the second half', () => {
        const clock = report.clockFromMatch({ ...WW_NONE, secondHalfVideoS: 4020, halfTimeClockS: 2580 });
        assert.equal(clock.knowsSecondHalf, false);
        assert.equal(clock.stamp(5407, mmss), '2nd half, 23:07 in');
    });

    test('a report of one half, or of none, says what is true of it', () => {
        const one = report.clockFromMatch({ cv: { halves: [{ start_s: 780, end_s: 3360 }] } });
        assert.equal(one.stamp(3320, mmss), '42:20 into the half');
        assert.equal(one.stampRange(780, 1380, mmss), '00:00\u201310:00 into the half');
        assert.equal(one.minuteRange(780 + 120, 780 + 600), '2\u201310 min into the half');
        assert.equal(one.isMatchMinute(3320), false);
        const none = report.clockFromMatch({ cv: { durationS: 5330 } });
        assert.equal(none.stamp(3320, mmss), '55:20 into the video');
        assert.equal(none.stampRange(60, 660, mmss), '01:00\u201311:00 into the video');
        assert.equal(none.minuteRange(60, 660), '1\u201311 min into the video');
        assert.equal(report.clockFromMatch(undefined).stamp(3320, mmss), '55:20 into the video');
    });

    test('one half starting well after 0 rules out a kick-off saved as 0', () => {
        const halves = [{ start_s: 780, end_s: 3360 }];
        const late = report.clockFromMatch({ videoOffsetS: 0, cv: { halves } });
        assert.equal(late.stamp(1378, mmss), '09:58 into the half');
        assert.equal(late.videoStamp(1378, mmss), '22:58 into the video');
        assert.equal(late.isMatchMinute(1378), false);
        assert.match(report.clockBasisNote(late), /saved as 0.*from the start of the half .*into the half/);
        assert.match(report.clockMapNote({ zeroPlayS: 780, halves }, mmss).text, /in this video the half starts about 13:00 in/);
        // A half that starts with the video fits a saved 0.
        const fits = report.clockFromMatch({ videoOffsetS: 0, cv: { halves: [{ start_s: 40, end_s: 2600 }] } });
        assert.equal(fits.stamp(1378, mmss), '22:58');
        assert.equal(report.clockBasisNote(fits), null);
    });

    test('with everything saved nothing changes', () => {
        const ww = report.clockFromMatch({ ...WW_NONE, videoOffsetS: 780, secondHalfVideoS: 4020, halfTimeClockS: 2580 });
        assert.equal(ww.periods, null);
        for (const [t, into] of WW_FIRST) assert.equal(ww.stamp(t, mmss), into);
        assert.equal(ww.stamp(5407, mmss), mmss(2580 + 5407 - 4020));
        assert.equal(ww.stampRange(831.433, 1353.5, mmss), '00:51\u201309:33');
        assert.equal(ww.minuteRange(780 + 720, 780 + 1080), "12\u201318'");
        assert.equal(report.clockBasisNote(ww), null);
    });
});

describe('the one sentence about what the times count from', () => {
    test('says it once, for each state of the clock', () => {
        const note = (match) => report.clockBasisNote(report.clockFromMatch(match));
        assert.equal(note(WW_NONE), 'No kick-off time is saved for this match, so times count from the start of each half in the video (\u201c1st half, 42:20 in\u201d, \u201c2nd half, 06:52 in\u201d). The start of a half is estimated from the video, so a time can be a minute or more off the match clock. Save the kick-off under Video link on the match page.');
        assert.equal(note({ ...EB_NONE, videoOffsetS: 2560, halfTimeClockS: 2585 }), 'No second-half kick-off is saved, so first-half times are minutes of the match and second-half times count from the start of that half in the video (\u201c2nd half, 06:52 in\u201d). The start of a half is estimated from the video, so a time can be a minute or more off the match clock. Save the second-half kick-off under Video link on the match page.');
        assert.match(note({ cv: { halves: [{ start_s: 780, end_s: 3360 }] } }), /from the start of the half in the video.*12:03 into the half/);
        assert.match(note({ cv: { durationS: 5330 } }), /times are positions in the video/);
        assert.equal(note({ ...EB_NONE, videoOffsetS: 2560, secondHalfVideoS: 5625, halfTimeClockS: 2585 }), null);
        assert.equal(note({ videoOffsetS: 2560, cv: { durationS: 5330 } }), null, 'an old report with an offset reads as it did');
    });
});
