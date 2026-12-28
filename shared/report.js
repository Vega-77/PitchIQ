// The match report's logic, gathered from the report-*.js files beside it.
//
// Pages and the pure test suites import from here. The parts import nothing but
// each other: no DOM and no Firestore, which is deliberate. It keeps every
// decision about what a report says testable on its own, and lets Node load
// this file straight from disk. tests/test_report_parts.py holds that line.

export {
    FROM_WHISTLE, FROM_LAST_TAG, whistleFrom, minutesFrom, knownMinutes, minutesNote, onPitchAt,
    stintOverlapS, FIRST_HALF, HALF_TIME, SECOND_HALF, matchClockMap, clockMapNote, clockBasisNote,
    HALF_START_ESTIMATE,
    clockFromMatch, videoHalvesOf, impossibleSecondKickoff, kickoffFaultReason, rankRosterForCluster, TRACKED_SHARE_FLOOR, windowClockRange, trackedCoverage,
    metresPerMinute, coverageNote, SEEN_RATE_NOTE,
} from './report-clock.js?v=193';

export {
    FROM_VIDEO, FROM_TAGGED, BY_CLOCK, BY_DOUBT, orderFeed, orderCaveat, GOAL_PAIR_S, reviewFeed,
    CONFIRMED_STATUS, REJECTED_STATUS, EDITED_STATUS, hasVerdict, currentAnswers, reviewScore,
    reviewLabels,
} from './report-review.js?v=193';

export {
    SHOT_RESULTS, shotLedger, headerCorrection, headerNote, correctedShotMarks, xgTally,
    sumXgTallies, xgCalibration, calibrationNote,
} from './report-shots.js?v=193';

export {
    MAX_TOUCH_TIMES, NOT_A_PLAYER, figuresClashNote, coveredMinutes, reportLengthS, minutesOf, followedNote, cvStatsByPlayer, cvReportFields, matchLine, playerTimeline,
    CV_PAIR_KEYS,
} from './report-player.js?v=193';

export {
    FLOOR, HIDDEN, statState, isHidden, barRows, hiddenLines, floorLines, barPlayerFields,
    distanceShown, videoResultsShown, shownOutcome,
} from './report-bar.js?v=193';

export { OVERLAP_SENTENCE, OVERLAP_SENTENCE_OWN, pairOverlapS, overlapOf } from './report-overlap.js?v=193';
export { reportHalves, halfIndexOf, halfWarning, HALF_ROW_LABELS } from './report-halves.js?v=193';

export {
    SAME_KIT_CHROMA, BRIDGE_S, kitDistance, sameFigureCandidates,
} from './report-same-person.js?v=193';

export {
    TEAM_A, TEAM_B, SIDE_SIZE, MIN_LINEUP, playerCoverage, figureMinutes, followedMinutes, hasBothTeams, teamFigure,
    ownTeam, figureShown, ownFigures, ownFor,
} from './report-own-team.js?v=193';

export {
    possessionIsInPlay, printStamp, roughDuration, shapeConfidence, shapeError, xgTrust,
    periodNote,
    ACCEL_NOISE_CEILING_M, playerWobbleNote, blindSplit, cvQualityNotes, officialsFromMap,
} from './report-quality-notes.js?v=193';

export { plainWarnings, shareWords } from './report-warnings.js?v=193';

export {
    railTarget,
} from './report-rail.js?v=193';

export {
    STAT_TYPES, groupStats,
} from './report-stats.js?v=193';

export {
    POSITIONS, positionOf, positionLabel, isKeeper, groupByPosition, MAX_BAND_M, positionBand,
    coverageVerdict, positionalPlay,
} from './report-positions.js?v=193';

export {
    matchScore, reportScore, reportTagged, hasTagLog, shownScore, neverEnded,
} from './report-format.js?v=193';
export {
    FULL_MATCH_MIN, seasonGroups, seasonTotals, formGuide, untaggedNote, unscoredNote, daysBetween, nextFixture, whenLabel, seasonJobs,
    seasonMoments,
} from './report-season.js?v=193';

export {
    SHARE, COUNT, RATE, comparePair, verdict, insideNoise, taggedTeamRows,
    teamStatRows, shapeStatRows, positionStatRows, keeperStatRows, combineKeepers, keeperOfTrack,
} from './report-teams.js?v=193';

export {
    syncState, safeToClose,
} from './report-sync.js?v=193';

export {
    pressingTrend, pressingRead, pressingNote, cvReads,
} from './report-press.js?v=193';

export {
    matchBrief,
} from './report-brief.js?v=193';

export {
    shareShifted, substitutionChanges, substitutionWindows, substitutionRead, CHANGE_REASONS,
    substitutionNote,
} from './report-substitutions.js?v=193';

export {
    mappingWithout, erasureNote,
} from './report-erasure.js?v=193';
