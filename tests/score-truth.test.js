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
const GOAL = { kind: 'event', type: 'goal' };

test('a goal or a match the tablet ran makes a tag log', () => {
    assert.equal(report.hasTagLog([]), false);
    assert.equal(report.hasTagLog(null), false);
    assert.equal(report.hasTagLog([{ kind: 'sub', type: 'sub' }]), false);
    assert.equal(report.hasTagLog([PERIOD]), true);
});

test('the coach sees the tags, else the stored score of a published match, else nothing', () => {
    const counts = { us: { goal: 1 }, them: { goal: 0 } };
    const stored = { finalized: true, status: 'full_time', scoreUs: 3, scoreThem: 2 };
    assert.deepEqual(report.shownScore(stored, counts, [PERIOD, GOAL]), { us: 1, them: 0 });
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

test('a stray tap does not turn a stored 3-2 into 0-0', () => {
    const match = { status: 'full_time', finalized: true, scoreUs: 3, scoreThem: 2 };
    const none = { us: { goal: 0 }, them: { goal: 0 } };
    for (const stray of [
        { kind: 'event', type: 'foul' }, { kind: 'event', type: 'corner' },
        { kind: 'period', type: 'kickoff_1st' }, { kind: 'period', type: 'halftime' },
    ]) {
        assert.equal(report.hasTagLog([stray], match), false, stray.type);
        assert.deepEqual(report.shownScore(match, none, [stray]), { us: 3, them: 2 }, stray.type);
    }
    assert.equal(report.neverEnded({ ...match, status: 'first_half' }, [PERIOD]), false);
});

test('a match tagged 0-0 stays 0-0, and so does one whose wrong goal was undone', () => {
    const full = [PERIOD, { kind: 'period', type: 'full_time' }];
    const none = { us: { goal: 0 }, them: { goal: 0 } };
    for (const [scoreUs, finalized] of [[0, false], [0, true], [1, true]]) {
        const match = { status: 'full_time', finalized, scoreUs, scoreThem: 0 };
        assert.equal(report.hasTagLog(full, match), true);
        assert.deepEqual(report.shownScore(match, none, full), { us: 0, them: 0 });
    }
    // Started and still running, 0-0 as set up.
    assert.equal(report.hasTagLog([PERIOD], { status: 'first_half', scoreUs: 0, scoreThem: 0 }), true);
    assert.equal(report.hasTagLog([GOAL], { status: 'scheduled' }), true);
});

// The two full matches' halves, as their reports hold them.
const WW = { halves: [{ start_s: 780, end_s: 3360 }, { start_s: 4020, end_s: 7005 }] };
const EB = { halves: [{ start_s: 2560, end_s: 5145 }, { start_s: 5625, end_s: 8370 }] };
const saved = (cv, videoOffsetS, secondHalfVideoS) => ({ cv, videoOffsetS, secondHalfVideoS });

test('a wrong second kick-off does not rename first-half moments or break second-half play', () => {
    // First kick-off + 60 s, + 1000 s, 45:00 typed, the last five minutes of the video.
    for (const [cv, off, wrong] of [[WW, 780, 840], [WW, 780, 1780], [EB, 2560, 2620],
        [EB, 2560, 3560], [EB, 2560, 2700], [WW, 780, 6705], [EB, 2560, 8070]]) {
        const clock = report.clockFromMatch(saved(cv, off, wrong));
        const [first, second] = cv.halves;
        assert.equal(clock.countedFromSaved, false, String(wrong));
        assert.equal(clock.stamp(off + 2520, mmss), '42:00', String(wrong));
        assert.equal(clock.stamp(off + 600, mmss), '10:00', String(wrong));
        assert.equal(clock.stamp(second.start_s + 600, mmss), '2nd half, 10:00 in', String(wrong));
        assert.ok(first);
    }
});

test('a second kick-off near where the report starts the half is used, and no further', () => {
    for (const [cv, off] of [[WW, 780], [EB, 2560]]) {
        const start = cv.halves[1].start_s;
        for (const near of [start - 180, start, start + 60, start + 180]) {
            const clock = report.clockFromMatch(saved(cv, off, near));
            assert.equal(clock.countedFromSaved, true, String(near));
            assert.equal(clock.stamp(near + 412, mmss), '2nd half, 06:52 in');
        }
        for (const far of [start - 181, start + 181]) {
            assert.equal(report.clockFromMatch(saved(cv, off, far)).countedFromSaved, false);
        }
    }
});

test('between the report and a later saved kick-off a moment is a time in the video', () => {
    const clock = report.clockFromMatch(saved(EB, 2560, 5625 + 150));
    assert.equal(clock.stamp(5625 + 100, mmss), '95:25 into the video');
    assert.equal(clock.stamp(5400, mmss), 'half-time');
});

test('the note beside the video link gives the true reason', () => {
    const note = (cv, videoOffsetS, secondHalfVideoS) => {
        const map = report.clockFromMatch(saved(cv, videoOffsetS, secondHalfVideoS));
        return report.clockMapNote({
            videoOffsetS, secondHalfVideoS, secondHalfCounted: map.countedFromSaved,
            secondFault: map.secondFault, zeroPlayS: map.zeroPlayS,
            halves: cv ? report.videoHalvesOf({ cv }) : null,
        }, mmss).text;
    };
    assert.match(note(EB, 2560, 2620), /cannot be right, because the video shows the first half still being played then \(it ends about 85:45/);
    assert.match(note(EB, 2560, 2500), /because it is not after the first-half kick-off/);
    assert.match(note(EB, 2560, 9000), /because it is after the second half ends in the video/);
    assert.match(note(EB, 2560, 5900), /^Saved, but not used, because the video shows the second half starting about 93:45/);
    assert.match(note(EB, null, 5700), /^Save the first-half kick-off as well/);
    assert.match(note(null, 2560, 5700), /nobody tapped half-time .* no video report showing both halves/);
    assert.match(note(EB, 2560, 5700), /count from this kick-off/);
});

test('an impossible second kick-off is refused, a doubtful one is not', () => {
    const halves = report.videoHalvesOf({ cv: EB });
    const refuse = (s, off = 2560) => report.impossibleSecondKickoff(s, off, halves);
    assert.equal(refuse(2620), 'inFirstHalf');
    assert.equal(refuse(2560), 'beforeFirst');
    assert.equal(refuse(6300), 'farFromHalf');
    assert.equal(refuse(8370), 'pastEnd');
    for (const fine of [null, 5000, 5625, 6200]) assert.equal(refuse(fine), null, String(fine));
    assert.equal(report.impossibleSecondKickoff(2000, 2560, null), 'beforeFirst');
    assert.equal(report.impossibleSecondKickoff(3000, 2560, null), null);
});

test('a kick-off saved as 0 is not believed where the halves start minutes later', () => {
    const clock = report.clockFromMatch(saved(WW, 0, null));
    assert.equal(clock.offsetKnown, false);
    assert.equal(clock.stamp(780 + 600, mmss), '1st half, 10:00 in');
    assert.match(report.clockBasisNote(clock), /^The kick-off is saved as 0, but in the video the first half starts about 13:00 in/);
    // Nothing to check it against: left as it is.
    assert.equal(report.clockFromMatch({ videoOffsetS: 0 }).offsetKnown, true);
    const one = { halves: [{ start_s: 3905, end_s: 6810 }] };
    // One half that starts late is something to check it against too.
    assert.equal(report.clockFromMatch(saved(one, 0, null)).offsetKnown, false);
    // A player's copy carries the halves, so it is caught there too.
    assert.equal(report.clockFromMatch({ videoOffsetS: 0, videoHalves: WW.halves }).offsetKnown, false);
});

test('a touch is called a match minute only where its half is certain', () => {
    const at = (match, videoS) => report.clockFromMatch(match).videoStamp(videoS, mmss);
    // Both kick-offs and the half-time tap: match minutes in both halves.
    const full = { videoOffsetS: 778, secondHalfVideoS: 3965, halfTimeClockS: 2500 };
    assert.equal(at(full, 1378), '10:00');
    assert.equal(at(full, 4565), '51:40');
    // A half-time tap and no second kick-off: only what came before the tap's reading is certain.
    const tapped = { videoOffsetS: 778, halfTimeClockS: 2500 };
    assert.equal(at(tapped, 1378), '10:00');
    assert.equal(at(tapped, 4565), '76:05 into the video');
    // No tap, no halves: the video's time, whether or not a kick-off is saved.
    assert.equal(at({ videoOffsetS: 778 }, 1378), '22:58 into the video');
    assert.equal(at({}, 1378), '22:58 into the video');
    // The report's halves copied onto the player's report.
    const copy = { videoOffsetS: 778, videoHalves: [{ start_s: 630, end_s: 3385 }, { start_s: 3905, end_s: 6810 }] };
    assert.equal(at(copy, 1378), '10:00');
    assert.equal(at(copy, 4565), '2nd half, 11:00 in');
    assert.equal(at({ videoHalves: copy.videoHalves }, 4565), '2nd half, 11:00 in');
    // Before the kick-off.
    assert.equal(at(full, 100), '01:40 into the video');
});

test('beside a later saved kick-off no span is given as minutes of the first half', () => {
    // The report starts the second half at 5625 s; the coach saved 5750.
    const clock = report.clockFromMatch(saved(EB, 2560, 5750));
    assert.equal(clock.countedFromSaved, true);
    assert.equal(clock.isMatchMinute(5700), false);
    assert.equal(clock.minuteRange(5625, 6525), '94\u2013109 min into the video');
    assert.equal(clock.minuteRange(4700, 6525), '78\u2013109 min into the video');
    assert.equal(clock.stampRange(5640, 5700, mmss), '94:00\u201395:00 into the video');
    assert.equal(clock.stampRange(5640, 6050, mmss),
        '94:00 into the video \u2013 2nd half, 05:00 in');
    // A stretch across the break, with no saved kick-off at all.
    const none = report.clockFromMatch(saved(EB, 2560, null));
    assert.equal(none.minuteRange(4700, 6525), '78\u2013109 min into the video');
    assert.equal(none.minuteRange(4700, 5400), '78\u201390 min into the video');
    assert.equal(none.minuteRange(2560 + 720, 2560 + 1080), "12\u201318'");
});

const noteFor = (secondHalfVideoS, over = {}) => report.clockMapNote({
    videoOffsetS: 2560, secondHalfVideoS, secondHalfCounted: true,
    halves: report.videoHalvesOf({ cv: EB }), ...over,
}, mmss);

test('a kick-off more than a minute from the report\u2019s estimate is used and asked about', () => {
    const asked = 'This is 95:00 into the video (5700 s), but the video report starts the '
        + 'second half about 93:45 into it (5625 s), so check your time against the video.';
    const far = noteFor(5700);
    assert.equal(far.tone, 'warn');
    assert.match(far.text, /^Saved\. .*count from this kick-off/);
    assert.ok(far.text.endsWith(asked), far.text);
    const tapped = noteFor(5700, { halfTimeClockS: 2585 });
    assert.equal(tapped.tone, 'ok');
    assert.ok(tapped.text.endsWith(asked), tapped.text);
    for (const near of [5565, 5625, 5685]) assert.doesNotMatch(noteFor(near).text, /check your time/);
});

test('a kick-off that is only typed is not called saved', () => {
    const unsaved = { unsaved: true };
    assert.match(noteFor(5650, unsaved).text,
        /^Not saved yet\. Once saved, second-half times will count from this kick-off/);
    assert.match(noteFor(5900, { ...unsaved, secondHalfCounted: false, secondFault: 'farFromHalf' }).text,
        /^Not saved yet, and it would not be used, because the video shows/);
    assert.match(noteFor(5650, { ...unsaved, secondHalfCounted: false, halves: null }).text,
        /^Not saved yet, and it would not be used: nobody tapped half-time/);
    assert.match(noteFor(5650, { ...unsaved, halfTimeClockS: 2585 }).text,
        /^Not saved yet\. Half-time would run /);
    const zero = noteFor(null, { ...unsaved, videoOffsetS: 0, zeroPlayS: 780 }).text;
    assert.match(zero, /^Not saved yet\. .*13:00 in, so a first-half kick-off of 0 would not be used\./);
    assert.doesNotMatch(zero, /is saved as 0/);
    assert.match(noteFor(null, { videoOffsetS: 0, zeroPlayS: 780 }).text,
        /^The first-half kick-off is saved as 0, /);
});

test('an old report\u2019s zero kick-off with a half-time tap proves no minute', () => {
    const old = report.clockFromMatch({ videoOffsetS: 0, halfTimeClockS: 2500 });
    assert.equal(old.videoStamp(1378, mmss), '22:58 into the video');
    // Where the halves are copied and start at the beginning, 0 is believed.
    const halves = [{ start_s: 0, end_s: 2500 }, { start_s: 3200, end_s: 5700 }];
    const copy = report.clockFromMatch({ videoOffsetS: 0, videoHalves: halves });
    assert.equal(copy.videoStamp(600, mmss), '10:00');
});

test('the press sentence says which minutes it means', () => {
    const seg = (start_s, ppda) => ({ start_s, end_s: start_s + 900, allowed: 40, actions: 10, ppda });
    const read = (match, starts) => report.pressingRead(report.pressingTrend(
        [seg(starts[0], 4), seg(starts[1], 9)], { clock: report.clockFromMatch(match) })).detail;
    const tail = (when) => `Early on you challenged every 4.0 passes they made; in the last stretch (${when}) it took 9.0.`;
    // No halves and no tap: nothing says how long the break ran.
    assert.equal(read({ videoOffsetS: 780 }, [780, 5040]), tail('84\u201399 min into the video'));
    assert.equal(read(saved(WW, 780, null), [780, 4200]), tail('2nd half, 3\u201318 min in'));
    assert.equal(read({ videoOffsetS: 780, secondHalfVideoS: 4020, halfTimeClockS: 2580 }, [780, 4200]),
        tail("46\u201361'"));
});

test('the help beside the second kick-off says what it changes', async () => {
    const { readFileSync } = await import('node:fs');
    const html = readFileSync(new URL('../coach/index.html', import.meta.url), 'utf8')
        .replace(/\s+/g, ' ');
    assert.doesNotMatch(html, /every second-half moment lands too late/);
    assert.match(html, /If half-time was tapped but this is not saved, a tagged second-half moment opens the video too early/);
    assert.match(html, /Moments found in the video/);
});

test('the lines at the top of the match page read the video on the page\u2019s own clock', async () => {
    const { readFileSync } = await import('node:fs');
    const page = readFileSync(new URL('../coach/match-overview.js', import.meta.url), 'utf8');
    assert.match(page, /reads: cvReads\(cv, \{[^}]*clock: clockFromMatch\(match\)/);
});
