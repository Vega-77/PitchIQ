// Deleting a match, from the bottom of its page: the dialog that asks, the wait,
// and what to say when it stops part way.
//
// One of the coach page's modules; `coach.js` loads them and wires the page up.

import { deleteMatch } from '../shared/db.js?v=191';
import { byId, setText, toast } from '../shared/ui.js?v=191';
import { show, state } from './shell.js?v=191';
import { leaveReview } from './review.js?v=191';
import { leaveMatchVideo } from './footage.js?v=191';
import { openMatch, onMatchGone } from './match.js?v=191';
import { loadTeamData } from './team.js?v=191';
import { leaveRun } from './run.js?v=191';
import { leaveViewer } from './viewer.js?v=191';

/** The match the open dialog is about, fixed when it opened. */
let target = null;
let running = false;
/** Whether any attempt since the dialog opened has removed something. */
let partial = false;
let tried = false;

const squash = (text) => String(text || '').trim().replace(/\s+/g, ' ').toLowerCase();

/** What has to be typed: the opponent's name, which says which match this is. */
const word = () => (target.match.opponentName || '').trim() || 'delete';

const typed = () => squash(byId('input-delete-match').value) === squash(word());

function openDialog() {
    if (!state.match || running) return;
    target = { teamId: state.team.id, matchId: state.match.id, match: state.match };
    partial = false;
    tried = false;

    const { opponentName, date } = target.match;
    setText('delete-match-name', `vs ${opponentName || '—'} · ${date || 'no date'}`);
    setText('delete-match-word', word());
    byId('input-delete-match').value = '';
    say('', '');
    draw();

    byId('dialog-delete-match').showModal();
    // The safe answer is the one a stray Enter gets.
    byId('btn-delete-cancel').focus();
}

function say(status, error) {
    setText('delete-match-status', status);
    byId('delete-match-status').classList.toggle('hidden', !status);
    setText('delete-match-error', error);
    byId('delete-match-error').classList.toggle('hidden', !error);
}

function draw() {
    byId('btn-delete-confirm').disabled = running || !typed();
    setText('btn-delete-confirm', tried ? 'Try again' : 'Delete match');
    byId('btn-delete-cancel').disabled = running;
    setText('btn-delete-cancel', tried ? 'Close' : 'Cancel');
    byId('input-delete-match').disabled = running;
}

async function confirmDelete() {
    if (running || !target || !typed()) return;
    running = true;
    say('Deleting… Keep this page open until it says it is done.', '');
    draw();

    // Stop everything listening to or playing from the match first: the run
    // card would otherwise redraw from records as they disappear.
    leaveReview();
    leaveMatchVideo();
    leaveViewer();
    leaveRun();

    const { teamId, matchId, match } = target;
    try {
        await deleteMatch(teamId, matchId);
    } catch (err) {
        running = false;
        tried = true;
        partial = partial || Boolean(err.partial);
        say('', partial
            ? 'This match is only partly deleted: some of its records are gone and it is '
                + `still in your list. ${err.message}`
            : `Nothing was removed. ${err.message}`);
        draw();
        byId('btn-delete-confirm').focus();
        return;
    }

    running = false;
    tried = false;
    target = null;
    byId('dialog-delete-match').close();
    state.match = null;
    await forget(matchId);
    show('view-main');
    window.scrollTo(0, 0);
    toast(`Match vs ${match.opponentName || '—'} deleted`);
}

/** Take a deleted match off every list, and add the season up again. */
async function forget(matchId) {
    state.matches = state.matches.filter((m) => m.id !== matchId);
    try {
        await loadTeamData();
    } catch (err) {
        toast(err.message || 'Reload the page to bring the lists up to date.', true);
    }
}

/**
 * The dialog closed without a delete. After a failed attempt the page behind it
 * is out of date, and no longer listening, so open the match afresh.
 */
function closed() {
    // A second Escape closes a dialog whatever its `cancel` handler says.
    if (running) {
        byId('dialog-delete-match').showModal();
        return;
    }
    if (tried && target) openMatch(target.matchId);
    tried = false;
}

export function wireDeleteMatch() {
    onMatchGone(forget);
    const dialog = byId('dialog-delete-match');
    byId('btn-delete-match').addEventListener('click', openDialog);
    byId('btn-delete-cancel').addEventListener('click', () => {
        if (!running) dialog.close();
    });
    byId('btn-delete-confirm').addEventListener('click', confirmDelete);
    byId('input-delete-match').addEventListener('input', draw);
    byId('input-delete-match').addEventListener('keydown', (event) => {
        if (event.key === 'Enter') confirmDelete();
    });
    dialog.addEventListener('keydown', (event) => {
        if (event.key === 'Escape' && running) event.preventDefault();
    });
    dialog.addEventListener('cancel', (event) => {
        if (running) event.preventDefault();
    });
    dialog.addEventListener('close', closed);
}
