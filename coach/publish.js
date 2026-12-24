// Publishing a match's player reports.
//
// One of the coach page's modules; `coach.js` loads them and wires the page up.

import { listMatches, publishReports } from '../shared/db.js?v=189';
import { shotLedger, reportLengthS, neverEnded, hasTagLog, matchScore } from '../shared/report.js?v=189';
import { byId, toast } from '../shared/ui.js?v=189';
import { state } from './shell.js?v=189';
import { renderHero } from './season.js?v=189';
import { renderMatchStatus } from './match.js?v=189';
import { renderMatches } from './matches.js?v=189';

export async function doPublish() {
    // A match the tablet never ended publishes its score so far as the final one. The match
    // document has nowhere to say "no result", so the coach is asked before anything goes out.
    const { match } = state;
    if (neverEnded(match, match.log)) {
        const so = `${match.stats.counts.us.goal ?? 0}\u2013${match.stats.counts.them.goal ?? 0}`;
        if (!confirm(
            `This match was never ended on the tablet. Is ${so} the final score?\n\n`
            + `OK: yes, publish ${so} as the final score.\n`
            + (match.finalized ? 'Cancel: publish nothing.'
                : 'Once published, the match leaves Live tagging and cannot be ended there.\n'
                  + 'Cancel: publish nothing, so it can still be ended in Live tagging.')
        )) return;
    }

    // A stray goal tap, or a match tagged to full time with no goals, must not quietly replace
    // a score the match already holds. The 0-0 it was set up with is not one.
    const held = hasTagLog(match.log, match) ? matchScore(match) : null;
    const us = match.stats.counts.us.goal ?? 0;
    const them = match.stats.counts.them.goal ?? 0;
    if (held && (match.finalized || held.us + held.them > 0) && (held.us !== us || held.them !== them)
        && !confirm(`The tablet log says ${us}\u2013${them}, but the saved score is `
            + `${held.us}\u2013${held.them}. Publish ${us}\u2013${them}?`)) return;

    const button = byId('btn-publish');
    button.disabled = true;

    try {
        const stored = await publishReports({
            teamId: state.team.id,
            matchId: state.match.id,
            match: state.match,
            team: state.team,
            players: state.match.stats.players,
            score: {
                us: state.match.stats.counts.us.goal ?? 0,
                them: state.match.stats.counts.them.goal ?? 0,
            },
            // The log and roster go in so each report can carry that player's
            // own timeline. They are read here and never reach the player —
            // publishReports turns them into labels first.
            extra: {
                log: state.match.log,
                roster: state.match.roster,
                counts: state.match.stats.counts,
                // Only reaches a player's report where a coach matched the
                // figure to them. No mapping, no cv* fields.
                cvTracks: state.match.cv?.identity?.tracks,
                cvMapping: state.match.cvMapping,
                // The review, so a published report carries the same
                // corrections the coach is looking at. Sending the tracks
                // without them would publish the uncorrected figures from the
                // screen that shows the corrected ones.
                cvEvents: state.match.cvEvents?.events,
                cvReview: state.match.cvReview,
                cvClusters: state.match.cv?.identity?.clusters,
                // Both only exist to say what each player's video figures were
                // measured over. Without the window a short clip would score
                // every player against the whole match and read as a tracker
                // that lost everybody.
                cvWindow: state.match.cv?.window,
                // How long the footage is, for "followed for 45 of 93 minutes".
                matchLengthS: reportLengthS(state.match.cv),
                // What each stat may show on this match (session step 4.6): a
                // stat hidden on the coach's page is not sent to a player.
                matchStatBar: state.match.cv?.statBar,
                matchEndS: state.match.stats.matchEndS,
                // The shots a coach said were headed. Without these the same
                // match would read one way on this page and another on the
                // player's, which is the worst kind of disagreement — neither
                // side can see the other to know there is one.
                cvShotRows: shotLedger(
                    state.match.cvEvents?.events || [], state.match.cvReview,
                ),
            },
        });
        toast('Player reports published');
        // The open match, not just the list behind it. `publishReports` sets
        // `finalized` (and, for a tagged match, the score) on the match document; without
        // mirroring that here the page a coach is actually looking at goes on saying the
        // reports have not been sent.
        Object.assign(state.match, stored);
        renderMatchStatus();

        state.matches = await listMatches(state.team.id);
        renderHero();
        renderMatches();
    } catch (err) {
        toast(err.message || 'Could not publish reports.', true);
    } finally {
        button.disabled = false;
    }
}
