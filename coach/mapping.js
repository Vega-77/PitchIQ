// Who is who: naming the figures the video tracked, spotting the same
// player tracked twice, and the thumbnails that make either possible.
//
// One of the coach page's modules; `coach.js` loads them and wires the page up.

import { clearThumbs, readStoredCvMapping, saveCvMapping, saveCvOurs } from '../shared/db.js?v=187';
import {
    NOT_A_PLAYER, rankRosterForCluster, sameFigureCandidates, SAME_KIT_CHROMA, BRIDGE_S, roughDuration,
    currentAnswers, TEAM_A, TEAM_B, playerCoverage, SIDE_SIZE, ownFor, figureShown, reportLengthS, OVERLAP_SENTENCE,
    teamFigure, minutesOf, followedMinutes, reportHalves, halfIndexOf, HALF_ROW_LABELS,
} from '../shared/report.js?v=187';
import { byId, setText, toast, clockText, plural, figure } from '../shared/ui.js?v=187';
import { state } from './shell.js?v=187';
import { clockMap } from './review.js?v=187';
import { renderMatchRail, renderPlayerTable, mergeCvPlayers } from './match-overview.js?v=187';
import { renderShape, renderPassing, renderPositions } from './match-play.js?v=187';
import { renderTeamShape } from './match-shape.js?v=187';

// ---------------------------------------------------------------- who is who

/**
 * Put names to the figures the video tracked.
 *
 * The tracker cannot tell one player from another — it loses people behind
 * opponents and when the camera pans, and gives each reappearance a new
 * identity. pitchiq/identity.py stitches those fragments into clusters, but which
 * cluster is which teenager is not something footage at this distance can
 * answer: shirt numbers are a few pixels tall.
 *
 * So this is the step that turns tracked motion into a player's stats, and
 * nothing per-player is written until it is done. Read-only here: confirming a
 * mapping writes to cvStats, which every client is denied — the coach's choices
 * go back through pitchiq/publish_to_firestore.py. What this view does is make the mapping
 * possible to work out.
 */
export function renderClusterMapping() {
    const host = byId('cv-clusters');
    if (!host) return;

    const cv = state.match?.cv;
    const clusters = cv?.identity?.clusters || [];
    const section = byId('cv-clusters-block');

    if (!clusters.length) {
        if (section) section.classList.add('hidden');
        return;
    }
    if (section) section.classList.remove('hidden');

    const mapping = state.match.cvMapping || {};
    const { own, view } = currentOwn();
    // Biggest first — a figure tracked through most of the match is both the
    // easiest to recognise and the one worth the coach's attention. The tail
    // of two-second fragments can be left unassigned without losing much.
    // With the coach's shirts known, only those are listed (and anything
    // already matched); the rest sit behind one line below the list.
    const asking = own.canSplit && (!own.shirts || changingTeam);
    drawnOurs = own.shirts;

    host.innerHTML = '';
    byId('cv-clusters-others').innerHTML = '';
    updateMappingNote();
    renderThumbControl(view);
    renderOwnTeam(own, asking, view);

    // Nothing is listed until the coach has said which shirts are theirs: the
    // whole list is both teams, and it is the thing this question exists to cut.
    if (own.canSplit && !own.shirts) return;

    // The list's order is the view's; the figures themselves are the published ones.
    const place = new Map(view.main.map((row, at) => [row.cluster.cluster_id, at]));
    const ordered = [...clusters]
        .filter((c) => place.has(c.cluster_id))
        .sort((a, b) => place.get(a.cluster_id) - place.get(b.cluster_id));
    appendRows(host, ordered, mapping);
    renderOthers(view, mapping);
    restoreFocus();
}

// ------------------------------------------------------ which shirts are ours
//
// A coach links figures so their own players are tied to their profiles. The
// other team's figures are not worth a link, and a half lists hundreds of each.
// So the page lists only the coach's shirts, asks once which they are when it
// cannot tell, and keeps the rest behind one line.

/** Whether the "which shirts" question is open to change an answer already given. */
let changingTeam = false;
/** Whether the other team's and unclear figures are showing. */
let othersOpen = false;
/** The team the list was last drawn for, so the suggestions follow the same rule. */
let drawnOurs = null;

/** For opening another match. */
export function closeOwnTeam() {
    changingTeam = false;
    othersOpen = false;
    drawnOurs = null;
}

function currentOwn() {
    return ownFor(state.match);
}

/** Whether the coach has linked any figure to a player or ruled one out. */
function hasLinks() {
    return Object.values(state.match?.cvMapping || {}).some(Boolean);
}

function renderOwnTeam(own, asking, view) {
    const host = byId('cv-own-team');
    host.innerHTML = '';
    if (!own.canSplit) return;

    if (asking) {
        const title = document.createElement('p');
        title.className = 'own-team-ask';
        title.textContent = 'Which shirts are yours?';
        const help = document.createElement('p');
        help.className = 'muted';
        help.textContent = 'The video cannot tell your team from the other one. Pick the side '
            + 'your players are on. You say this once for this match and can change it any time.'
            + (hasLinks() ? ' The links you made earlier are kept as they are.' : '');
        const choices = document.createElement('div');
        choices.className = 'own-team-choices';
        for (const team of [TEAM_A, TEAM_B]) {
            choices.append(teamChoice(team, own.shirts === team));
        }
        host.append(title, help, choices);
        if (own.shirts) {
            const keep = document.createElement('button');
            keep.type = 'button';
            keep.className = 'btn small';
            keep.textContent = 'Keep it as it is';
            keep.addEventListener('click', () => { changingTeam = false; renderClusterMapping(); });
            host.append(keep);
        }
        return;
    }

    const line = document.createElement('p');
    line.className = 'own-team-line muted';
    const guessed = own.source === 'links';
    line.textContent = `Showing your shirts only: ${plural(view.main.length, 'figure')}. `
        + (guessed
            ? 'We are guessing these are your shirts, because most of the players you have '
                + 'matched are in them. If that is wrong, tap the button to show the other shirts. '
            : '');
    if (guessed) {
        const other = own.shirts === TEAM_A ? TEAM_B : TEAM_A;
        const wrong = document.createElement('button');
        wrong.type = 'button';
        wrong.className = 'btn small own-team-switch';
        wrong.textContent = 'Wrong: show the other shirts';
        wrong.addEventListener('click', () => chooseOwnTeam(other));
        line.append(wrong, ' ');
    }
    const change = document.createElement('button');
    change.type = 'button';
    change.className = 'same-as-toggle own-team-change';
    change.textContent = 'Change which shirts are yours';
    change.addEventListener('click', () => { changingTeam = true; renderClusterMapping(); });
    line.append(change);
    host.append(line);
}

function teamChoice(team, current) {
    const { figure: rep, count } = teamFigure(state.match?.cv?.identity?.clusters, team);
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'own-team-choice';
    button.classList.toggle('current', current);
    if (rep) button.append(clusterFace(rep));
    // A solid patch of the shirt colour as well: with no clear picture of either side, the
    // two buttons would otherwise differ only by a count.
    if (rep?.colour) {
        const swatch = document.createElement('span');
        swatch.className = 'own-swatch';
        swatch.style.background = labToCss(rep.colour);
        button.append(swatch);
    }
    const text = document.createElement('span');
    text.className = 'same-as-text';
    const title = document.createElement('strong');
    title.textContent = 'These are my shirts';
    const small = document.createElement('small');
    small.textContent = `${plural(count, 'figure')} like this${current ? ' · chosen now' : ''}`;
    text.append(title, small);
    button.append(text);
    button.addEventListener('click', () => chooseOwnTeam(team));
    return button;
}

async function chooseOwnTeam(team) {
    state.match.savedOurs = team;
    changingTeam = false;
    renderClusterMapping();
    const badge = byId('cv-save-state');
    try {
        if (badge) badge.textContent = 'Saving…';
        await saveCvOurs(state.user, state.team.id, state.match.id, team);
        if (badge) badge.textContent = 'Saved';
    } catch (err) {
        if (badge) badge.textContent = '';
        toast('Could not save which shirts are yours, so this page will ask again '
            + 'next time. ' + (err.message || ''), true);
    }
}

/** The other team's figures and the unclear ones, behind one line that says how many. */
function renderOthers(view, mapping) {
    const host = byId('cv-clusters-others');
    if (!view.others.length) return;

    const parts = [];
    if (view.otherTeam) parts.push(`${plural(view.otherTeam, 'figure')} in the other team’s shirts`);
    if (view.unclear) parts.push(`${plural(view.unclear, 'figure')} the video could not place`);

    const toggle = document.createElement('button');
    toggle.type = 'button';
    toggle.className = 'same-as-toggle others-toggle';
    toggle.setAttribute('aria-expanded', String(othersOpen));
    toggle.textContent = `${othersOpen ? 'Hide' : 'Show'} ${view.others.length} figures not in your shirts`;
    toggle.addEventListener('click', () => { othersOpen = !othersOpen; renderClusterMapping(); });

    const why = document.createElement('p');
    why.className = 'muted others-why';
    why.textContent = `${parts.join(' and ')}. A few of a team’s minutes can end up under the wrong `
        + 'shirts, so look here if one of your players seems to be missing above.';

    host.append(toggle, why);
    if (!othersOpen) return;
    const list = document.createElement('div');
    list.className = 'list';
    appendRows(list, view.others.map((row) => row.cluster), mapping);
    host.append(list);
}

/**
 * The figures as rows. A report of two or more periods (a whole game) lists them under
 * "First half" and "Second half", each half's figures in the order they came (longest first),
 * so a link is never made in the wrong half by mistake and nothing extra is tapped. A report of
 * one half draws the plain list.
 */
function appendRows(host, figures, mapping) {
    const cv = state.match?.cv;
    const found = reportHalves({ cv, clusters: cv?.identity?.clusters, clock: clockMap() });
    if (found.kind !== 'periods') {
        for (const cluster of figures) host.append(clusterRow(cluster, mapping));
        return;
    }
    found.ranges.forEach((_, i) => {
        const here = figures.filter((c) => halfIndexOf(found.ranges, c) === i);
        if (!here.length) return;
        const head = document.createElement('p');
        head.className = 'link-half-head';
        head.textContent = HALF_ROW_LABELS[i] || `Period ${i + 1}`;
        host.append(head);
        for (const cluster of here) host.append(clusterRow(cluster, mapping));
    });
}

/**
 * The control to put the cursor back on after the list is rebuilt.
 *
 * Naming a figure now rebuilds every row, because one answer changes what the
 * other rows can suggest. That is fine for a mouse and quietly hostile to a
 * keyboard: the `<select>` the coach just used no longer exists, focus falls
 * back to the body, and the next Tab starts again from the top of the page —
 * fifteen times over.
 */
let pendingFocus = null;

function restoreFocus() {
    if (!pendingFocus) return;
    const { clusterId, control } = pendingFocus;
    pendingFocus = null;
    byId('cv-clusters-block')
        ?.querySelector(`[data-cluster="${clusterId}"] ${control}`)
        ?.focus();
}

// A crop below this many pixels tall in the original footage has no face, no
// number and no hair in it. Matching pitchiq/player_thumbnails.py's own floor for storing one
// at all; this second, higher line is about how much to believe what you see.
const FAINT_THUMB_PX = 40;

/**
 * What a tracked figure looked like — the picture, or an honest substitute.
 *
 * This is the control the whole mapping step turns on. Everything else in the
 * row (a time span, a fragment count, a kit swatch) describes the figure
 * without answering the only question being asked, which is visual.
 *
 * The kit swatch survives as a strip along the bottom rather than being
 * replaced. On the wide framing this pipeline runs on, a crop is often too small
 * to read a shirt colour off, and which side somebody was on is the one thing
 * the clustering is genuinely confident about.
 */
function clusterFace(cluster) {
    const face = document.createElement('div');
    face.className = 'cluster-thumb';

    if (cluster.thumb) {
        const img = document.createElement('img');
        // Not from a URL: the crop is a data: URI written by the pipeline, so
        // there is no request, no storage bucket and no third party involved in
        // showing a photograph of a minor.
        img.src = cluster.thumb;
        img.alt = `Tracked figure ${cluster.cluster_id + 1}`;
        img.loading = 'lazy';
        face.append(img);

        const seen = cluster.thumb_height_px;
        if (seen != null && seen < FAINT_THUMB_PX) {
            face.classList.add('faint');
            face.title = `Only ${Math.round(seen)} pixels tall in the footage`;
        }
    } else {
        // Not an empty box: with no text, "the tracker never saw this figure
        // cleanly" and "the image has not loaded yet" look exactly the same.
        face.classList.add('none');
        face.textContent = 'no clear view';
    }

    const kit = document.createElement('span');
    kit.className = 'kit';
    if (cluster.colour) kit.style.background = labToCss(cluster.colour);
    else kit.style.background = 'var(--line)';
    face.append(kit);

    return face;
}

/** Which shirts a figure wore, in words: yours once the coach has said which are, else team a or b. */
function teamWords(team) {
    if (team !== TEAM_A && team !== TEAM_B) return 'kit unclear';
    if (!drawnOurs) return team.replace('_', ' ');
    return team === drawnOurs ? 'your shirts' : 'other team’s shirts';
}

function clusterRow(cluster, mapping) {
    const row = document.createElement('div');
    row.className = 'list-item cluster-row';
    row.dataset.cluster = String(cluster.cluster_id);
    row.innerHTML = `
        <div class="grow">
            <div class="title"></div>
            <div class="sub"></div>
        </div>
        <div class="figures"></div>
        <label class="cluster-pick">
            <span class="sr-only">Who is this?</span>
            <select></select>
        </label>`;
    row.prepend(clusterFace(cluster));

    const clock = clockMap();
    row.querySelector('.title').textContent = `Figure ${cluster.cluster_id + 1}`;
    row.querySelector('.sub').textContent = [
        teamWords(cluster.team),
        // On the match clock, not the video's, so it can be read against the
        // substitutions below it. With no second-half kick-off saved, a second-half figure
        // says so and counts from the start of that half's video instead.
        clock.stampRange(cluster.first_seen_s ?? 0, cluster.last_seen_s ?? 0, clockText),
    ].join(' · ');

    // How long the video followed this figure: the same minutes as the player chips and the
    // totals, not a count of frames.
    const cv = state.match?.cv;
    const track = (cv?.identity?.tracks || []).find((t) => t.cluster_id === cluster.cluster_id);
    const followed = followedMinutes(cluster, track, cv?.quality?.sample_fps ?? cv?.quality?.sampleFps);
    row.querySelector('.figures').append(figure(
        followed == null ? '–' : (followed < 1 ? '<1' : String(Math.round(followed))),
        'min followed',
    ));

    const select = row.querySelector('select');
    const key = String(cluster.cluster_id);

    fillClusterPicker(select, cluster, clock);

    select.value = mapping[key] || '';

    select.addEventListener('change', () => {
        const next = { ...(state.match.cvMapping || {}) };
        if (select.value) next[key] = select.value;
        else delete next[key];
        state.match.cvMapping = next;

        // The suggestions are about the player just named, so a change of name
        // is a change of question. Opening the strip on the row the coach is
        // working on is also the only moment it is worth their attention.
        sameAsOpen = select.value && select.value !== NOT_A_PLAYER
            ? cluster.cluster_id
            : null;

        pendingFocus = { clusterId: cluster.cluster_id, control: 'select' };
        updateMappingNote();
        queueMappingSave();
        renderClusterMapping();
    });

    row.classList.toggle('unmatched', !select.value);

    const clash = overlapNote(cluster, mapping);
    if (clash) row.append(clash);

    const strip = sameAsStrip(cluster, mapping);
    if (strip) row.append(strip);

    return row;
}

/**
 * Said under a figure whose player already has another figure on screen at the same time.
 *
 * Only said, never refused: a figure's first and last times can overlap another's while
 * the player is seen in just one of them, so the coach can still keep both. The minutes beside
 * the player count that time once (`coveredMinutes`), and the sentence says so.
 */
function overlapNote(cluster, mapping) {
    const player = mapping[String(cluster.cluster_id)];
    if (!player || player === NOT_A_PLAYER) return null;

    const clash = sameFigureCandidates(state.match?.cv?.identity?.clusters || [], cluster, {
        mapping,
        player,
    }).filter((r) => !r.takenBy && mapping[String(r.cluster.cluster_id)] === player
        && r.overlapS > BRIDGE_S)
        .sort((a, b) => b.overlapS - a.overlapS)[0];
    if (!clash) return null;

    const note = document.createElement('p');
    note.className = 'same-as-note';
    note.textContent = `Figure ${clash.cluster.cluster_id + 1} is also ${nameOf(player)} and was `
        + `on screen at the same time for ${roughDuration(clash.overlapS)}, so one of them may `
        + 'be somebody else. You can keep both: their minutes count that time once.';
    return note;
}

/**
 * The picker's options: nobody, not a player, then the roster split by who
 * was on the pitch while `cluster` was on screen.
 */
function fillClusterPicker(select, cluster, clock) {
    const blank = document.createElement('option');
    blank.value = '';
    blank.textContent = 'Not matched';
    select.append(blank);

    const notPlayer = document.createElement('option');
    notPlayer.value = NOT_A_PLAYER;
    notPlayer.textContent = 'Not a player (referee, bench)';
    select.append(notPlayer);

    // Grouped by who was on the pitch while this figure was on screen, and
    // never filtered by it. The offset relating the two clocks is the fiddliest
    // number in the app, and if it is wrong then so is every overlap here —
    // hiding the players who do not fit would hide the right answer.
    //
    // Every rostered player stays pickable however many times they have been
    // used. A player who left the frame and came back is genuinely several
    // figures; pitchiq/identity.py only rejoins fragments seconds apart.
    const ranked = rankRosterForCluster(state.match.roster, cluster, {
        clock,
        matchEndS: state.match.stats?.matchEndS ?? null,
    });

    const onPitch = document.createElement('optgroup');
    onPitch.label = 'On the pitch then';
    const others = document.createElement('optgroup');
    others.label = 'Everyone else';

    for (const { entry, overlapS, overlapShare } of ranked) {
        const option = document.createElement('option');
        option.value = entry.id;
        const name = entry.jerseyNumber != null
            ? `${entry.jerseyNumber} · ${entry.playerName}`
            : entry.playerName;
        option.textContent = overlapS > 0
            ? `${name} — on for ${Math.round(overlapShare * 100)}% of it`
            : name;
        (overlapS > 0 ? onPitch : others).append(option);
    }

    if (onPitch.children.length) select.append(onPitch);
    if (others.children.length) select.append(others);
}

// ------------------------------------------------ the same player, seen twice
//
// `pitchiq/identity.py` will not bridge an absence longer than two seconds, so a
// player who goes off, or who leaves frame while the camera pans, comes back as
// a second figure. Naming both is already the whole fix — the picker is
// many-to-one and `cvStatsByPlayer` sums across every cluster mapped to a name.
//
// What was missing is the saying-so. The list is ordered by how long each
// figure was tracked, so the two halves of one player's match sit nowhere near
// each other, and finding the second one means recognising a face in a forty-row
// list you have already scrolled past. This puts the shortlist under the row
// you are on, with the reasoning shown rather than implied.

/** The row whose suggestions are open. One at a time; a wall of them is noise. */
let sameAsOpen = null;

/** Close the open strip, for opening another match. */
export function closeSameAs() {
    sameAsOpen = null;
}

/**
 * What to say about a candidate, in the order the objections matter.
 *
 * A ruled-out row keeps its reason on it. It is there to be seen and dismissed
 * — an empty space where a figure used to be reads as a bug, and the coach who
 * wonders "why isn't Figure 12 offered?" deserves the answer on screen.
 */
function sameAsWhy(row, clock) {
    if (row.overlapS > 0 && row.ruledOut) {
        return `on screen at the same time for ${roughDuration(row.overlapS)}`;
    }
    if (row.sameTeam === false) return 'the other team’s kit';

    const bits = [];
    const at = clock.stampInSentence(row.cluster.first_seen_s ?? 0, clockText);
    bits.push(row.gapS > 0
        ? `${roughDuration(row.gapS)} ${row.before ? 'earlier' : 'later'}, from ${at}`
        : `from ${at}`);
    if (row.kitS != null && row.kitS > SAME_KIT_CHROMA) bits.push('a different shirt');
    // Zero is the case worth naming: the player this would join was on the
    // bench for every second of it, so either the suggestion or the sub log is
    // wrong. A partial share is ordinary — figures straddle a substitution.
    // Set off with a dash rather than another dot, because it is an objection
    // rather than one more fact in the row.
    return bits.join(' · ')
        + (row.playedShare === 0 ? ' — but they were off the pitch' : '');
}

function sameAsCard(row, clusterId, player, playerName) {
    const card = document.createElement('button');
    card.type = 'button';
    card.className = 'same-as-card';
    card.dataset.same = String(row.cluster.cluster_id);
    const joined = row.takenBy === null
        && (state.match.cvMapping || {})[String(row.cluster.cluster_id)] === player;
    card.classList.toggle('joined', joined);
    card.classList.toggle('ruled-out', !!row.ruledOut);
    // Not merely dimmed. Two figures on screen together are two people, and
    // that is the one thing here that is a certainty rather than evidence — so
    // it is the one thing the control refuses to let a coach do by mistake.
    card.disabled = !!row.ruledOut;

    card.append(clusterFace(row.cluster));

    const text = document.createElement('span');
    text.className = 'same-as-text';
    const title = document.createElement('strong');
    title.textContent = `Figure ${row.cluster.cluster_id + 1}`;
    const why = document.createElement('small');
    why.textContent = row.takenBy
        ? `already ${nameOf(row.takenBy)}`
        : sameAsWhy(row, clockMap());
    text.append(title, why);
    card.append(text);

    const verb = document.createElement('span');
    verb.className = 'same-as-verb';
    verb.textContent = joined ? '✓ joined' : 'Same player';
    card.append(verb);

    card.addEventListener('click', () => {
        const next = { ...(state.match.cvMapping || {}) };
        const at = String(row.cluster.cluster_id);
        if (joined) delete next[at];
        else next[at] = player;
        state.match.cvMapping = next;
        toast(joined
            ? `Figure ${row.cluster.cluster_id + 1} is no longer ${playerName}.`
            : `Figure ${row.cluster.cluster_id + 1} counts towards ${playerName} too.`);
        // Back on the card just pressed, not on the row it belongs to: joining
        // two fragments is often three cards in a row, and the answer to "was
        // that right?" is the card changing under the cursor.
        pendingFocus = { clusterId, control: `[data-same="${row.cluster.cluster_id}"]` };
        updateMappingNote();
        queueMappingSave();
        renderClusterMapping();
    });

    return card;
}

function nameOf(playerId) {
    if (playerId === NOT_A_PLAYER) return 'ruled out';
    const entry = (state.match.roster || []).find((r) => r.id === playerId);
    return entry?.playerName || 'someone else';
}

/**
 * The strip of other figures that could be this same player.
 *
 * Ruled-out rows are kept and shown last rather than dropped. Only one thing
 * here is a certainty — two figures on screen together are two people — and
 * everything else is evidence; hiding a poor fit on evidence would hide the
 * right answer on the day the kit colour or the video offset is wrong, which is
 * the same rule the picker above already follows.
 */
function sameAsStrip(cluster, mapping) {
    const player = mapping[String(cluster.cluster_id)];
    if (!player || player === NOT_A_PLAYER) return null;

    const clusters = state.match?.cv?.identity?.clusters || [];
    // Only the figures on the list: ours, and any already matched. The other
    // team's and the unclear ones are behind the "show" line, so they are not
    // offered here either.
    const rows = sameFigureCandidates(clusters, cluster, {
        mapping,
        player,
        roster: state.match.roster || [],
        clock: clockMap(),
        matchEndS: state.match.stats?.matchEndS ?? null,
    }).filter((r) => figureShown(r.cluster, drawnOurs, mapping));
    if (!rows.length) return null;

    const playerName = nameOf(player);
    const open = sameAsOpen === cluster.cluster_id;
    const offered = rows.filter((r) => !r.ruledOut && !r.takenBy).length;
    const joined = rows.filter(
        (r) => !r.takenBy && mapping[String(r.cluster.cluster_id)] === player,
    ).length;

    const wrap = document.createElement('div');
    wrap.className = 'same-as';

    const toggle = document.createElement('button');
    toggle.type = 'button';
    toggle.className = 'same-as-toggle';
    toggle.setAttribute('aria-expanded', String(open));
    toggle.textContent = joined
        ? `${playerName} is ${plural(joined + 1, 'figure')} · change`
        : `${offered ? plural(offered, 'other figure') : 'No other figure'} `
          + `could also be ${playerName}`;
    toggle.addEventListener('click', () => {
        sameAsOpen = open ? null : cluster.cluster_id;
        renderClusterMapping();
    });
    wrap.append(toggle);

    if (!open) return wrap;

    const list = document.createElement('div');
    list.className = 'same-as-list';
    for (const row of rows) {
        list.append(sameAsCard(row, cluster.cluster_id, player, playerName));
    }
    wrap.append(list);

    const note = document.createElement('p');
    note.className = 'same-as-note';
    note.textContent = 'A player who left the frame and came back is genuinely '
        + 'two figures, and both count towards them. The ones greyed out were on '
        + 'screen at the same time, so they are somebody else.';
    wrap.append(note);

    return wrap;
}

// Said only when saving the second-half kick-off will really let the page show who is done: the
// tablet tagged half-time (the clock needs both, `matchClockMap`) and no kick-off is saved yet. It
// is saved in the "Match video" block of the match page (coach/index.html, rail tab "Video link").
// Half-time can only be tapped live on the tablet (live-tagging); nothing on the coach site adds
// it afterwards, so a match without that tap is never told to do anything.
const KICKOFF_LINE = 'Save when the second half kicks off under Video link (Match video) and this page '
    + 'can show when everyone is done.';
const OPTIONAL_LINE = 'More links to the same player are optional.';

function updateMappingNote() {
    const clusters = state.match?.cv?.identity?.clusters || [];
    const answers = currentAnswers(
        clusters.map((cluster) => cluster.cluster_id), state.match?.cvMapping,
    );
    // Ruled out is an answer, but it is not a player, and counting it as one
    // would tell a coach their stats are further along than they are.
    const matched = answers.filter((id) => id && id !== NOT_A_PLAYER).length;
    const ruledOut = answers.filter((id) => id === NOT_A_PLAYER).length;
    const tail = ruledOut ? ` ${plural(ruledOut, 'figure')} ruled out.` : '';

    renderMatchRail();

    const { own, view } = currentOwn();
    if (own.canSplit && !own.shirts) {
        renderLinkMinutes(null);
        renderLinkGoal(null);
        setText('cv-clusters-note', `The video tracked ${clusters.length} figures from two teams. `
            + 'Say which shirts are yours first, and only your team’s figures are listed.');
        return;
    }
    if (own.shirts) {
        const cover = playerCoverage({
            view, mapping: state.match?.cvMapping, roster: state.match?.roster, ours: own.shirts,
            limitS: reportLengthS(state.match?.cv), clusters, clock: clockMap(), cv: state.match?.cv,
        });
        // The count comes first and is drawn as a number and a bar; the note says what to do
        // in three sentences or fewer. With a lineup the goal is the players who played, and in
        // a whole game once in each half they played. Without one nothing says how many played,
        // so the page counts what is linked and suggests the side that started.
        renderLinkGoal(cover, tail);
        // A whole game whose clock is missing: say what is missing only when supplying it works.
        const saveKickoff = cover.needsClock && cover.unsure
            && Number(state.match?.halfTimeClockS) > 0 && state.match?.secondHalfVideoS == null;
        const first = cover.ready
            ? (cover.halves ? 'Every player has a link in each half they played.' : 'Every player has a link.')
            : cover.unsure
                ? (cover.needsClock && !saveKickoff
                    ? 'Link each player once for each half they played.'
                    : 'Each half needs its own links.')
            : cover.needsClock
                ? 'Link each player who played once.'
            : cover.halves
                ? 'A figure ends at half-time, so link each player once in each half they played.'
                : cover.source === 'lineup'
                    ? 'Link each of your players to the longest figure you can tell is them.'
                    : (cover.lineupSize
                        ? `The lineup lists only ${plural(cover.lineupSize, 'player')}, too few for a side, `
                        : 'No lineup is set, ')
                      + `so start with the ${SIDE_SIZE} who started.`;
        const second = saveKickoff ? KICKOFF_LINE : OPTIONAL_LINE;
        setText('cv-clusters-note', `${first} ${second} `
            + (matched ? 'Publish the reports again to send these numbers to the players.'
                : 'A figure left unmatched is simply not counted.'));
        renderLinkMinutes(cover);
        return;
    }
    renderLinkMinutes(null);
    renderLinkGoal(null);

    setText('cv-clusters-note', matched
        ? `${matched} of ${clusters.length} tracked figures matched.${tail} `
          + 'Publish the reports again to send these numbers to the players.'
        : `The video tracked ${clusters.length} figures and cannot tell who is `
          + 'who — shirt numbers are a few pixels tall at this distance. Match '
          + 'the big ones to a player and their stats appear. A figure left '
          + 'unmatched is simply not counted.');
}

/**
 * How many players are linked, as a number with a bar: the first thing in the block.
 *
 * One row for a lineup (3 of 11 players linked), one per half for a whole game, and a plain
 * number with no bar when no lineup says how many played. `tail` is the ruled-out figures.
 */
function renderLinkGoal(cover, tail = '') {
    const host = byId('cv-link-goal');
    if (!host) return;
    host.innerHTML = '';
    host.classList.toggle('is-ready', Boolean(cover?.ready));
    if (!cover) return;
    const rows = cover.halves
        ? cover.halves.map((h) => ({ label: h.label, linked: h.linked, total: h.total }))
        : [{ label: '', linked: cover.linked, total: cover.source === 'lineup' && cover.total != null ? cover.total : null }];
    for (const row of rows) {
        const line = document.createElement('p');
        line.className = 'link-goal-count';
        if (row.label) {
            const label = document.createElement('span');
            label.className = 'link-goal-label';
            label.textContent = row.label;
            line.append(label, ' ');
        }
        const number = document.createElement('strong');
        number.textContent = row.total == null ? String(row.linked) : `${row.linked} of ${row.total}`;
        // With a target, say what it counts: the players the lineup says played (in that half),
        // not the eleven on the pitch, so 18 reads as the squad that played and not as a miss.
        line.append(number, row.total == null
            ? ` ${row.linked === 1 ? 'player' : 'players'} linked`
            : ` ${row.total === 1 ? 'player who played is' : 'players who played are'} linked`);
        host.append(line);
        if (row.total != null) {
            const track = document.createElement('span');
            track.className = 'coverage-track';
            track.setAttribute('role', 'progressbar');
            track.setAttribute('aria-label', `${row.label ? `${row.label}: ` : ''}players linked`);
            track.setAttribute('aria-valuemin', '0');
            track.setAttribute('aria-valuemax', String(row.total));
            track.setAttribute('aria-valuenow', String(row.linked));
            const bar = document.createElement('span');
            bar.className = 'coverage-bar';
            bar.style.width = `${row.total ? Math.round(Math.min(1, row.linked / row.total) * 100) : 0}%`;
            track.append(bar);
            host.append(track);
        }
    }
    if (tail.trim()) {
        const out = document.createElement('p');
        out.className = 'link-goal-aside muted';
        out.textContent = tail.trim();
        host.append(out);
    }
}

/** Each linked player and the minutes the video followed them, from their linked figures. */
function renderLinkMinutes(cover) {
    const host = byId('cv-link-minutes');
    if (!host) return;
    host.innerHTML = '';
    if (!cover?.players.length) return;
    const lengthS = reportLengthS(state.match?.cv);
    // Every counted player is on the roster, so each has a name or at least a shirt number.
    const names = new Map((state.match?.roster || []).map(
        (r) => [r.id, r.playerName || (r.jerseyNumber != null ? `Number ${r.jerseyNumber}` : 'Unnamed player')],
    ));
    for (const player of cover.players) {
        const chip = document.createElement('span');
        chip.className = 'link-minute';
        const minutes = player.minutes < 1 ? 'under a minute' : minutesOf(player.minutes, lengthS);
        chip.textContent = `${names.get(player.id)} · ${minutes}`;
        chip.classList.toggle('is-clash', player.clash);
        host.append(chip);
    }
    // One plain sentence for each player whose figures cannot both be right.
    for (const player of cover.players.filter((p) => p.clash)) {
        const note = document.createElement('p');
        note.className = 'link-overlap-note muted';
        note.textContent = `${names.get(player.id)}: ${OVERLAP_SENTENCE}`;
        host.append(note);
    }
}

// ------------------------------------------------- the pictures, and dropping them
//
// `pitchiq/player_thumbnails.py` cuts a crop of each tracked figure out of the footage so a
// coach can look at a row and say which of their players it is. They are
// photographs of children, and they exist for that one job.
//
// Once the mapping is done the job is finished, and what is left is pictures of
// minors in a database with no remaining purpose. Nobody could remove them:
// they rode inside `cvStats/identity` next to every per-track statistic, and
// `cvStats` is `allow write: if false` to every client. Now they have their own
// document, a coach may delete that one document, and deleting it costs no
// number at all.
//
// Not done automatically on the last name being picked. A coach may reasonably
// want to check their work the next morning, and a control that quietly
// destroyed evidence the moment it judged you finished would be worse than one
// that waits to be pressed.

function renderThumbControl(view) {
    const host = byId('cv-thumb-control');
    if (!host) return;

    const clusters = state.match?.cv?.identity?.clusters || [];
    const withPictures = clusters.filter((c) => c.thumb).length;

    host.innerHTML = '';
    if (!withPictures) {
        // Deliberately says the pictures are gone rather than saying nothing.
        // "There are no photographs of your players stored" is the reassuring
        // half of this feature, and it only reassures if it is stated.
        host.textContent = clusters.length
            ? 'No pictures of the tracked figures are stored for this match.'
            : '';
        return;
    }

    const line = document.createElement('p');
    line.className = 'thumb-note';
    // The list's own rows: the coach's shirts, and anything already linked to a player.
    const ours = drawnOurs ? view.main.filter((row) => row.cluster.thumb).length : null;
    const rest = withPictures - (ours ?? 0);
    line.textContent = (ours == null
        ? `${plural(withPictures, 'picture')} of tracked figures, both teams, cut out of the `
          + 'footage so you could match the figures to names.'
        : `${plural(ours, 'picture')} of your players, cut out of the footage so you could `
          + 'match the figures to names.'
          + (rest === 1 ? ' 1 more is of the other team or of a figure whose team is unclear; '
              + 'the button deletes that one too.' : '')
          + (rest > 1 ? ` ${rest} more are of the other team or of figures whose team is `
              + 'unclear; the button deletes those too.' : ''))
        + ' Once the matching is done they are not needed.';
    host.append(line);

    const button = document.createElement('button');
    button.className = 'btn small';
    button.textContent = 'Delete the pictures';
    button.title = 'Deletes only the pictures. Every figure, statistic and name '
        + 'you have matched stays exactly as it is.';
    button.addEventListener('click', () => clearMatchThumbs(button));
    host.append(button);
}

async function clearMatchThumbs(button) {
    if (!confirm(
        'Delete the pictures cut from the footage?\n\n'
        + 'The figures, their statistics and the names you have matched are all '
        + 'kept — only the photographs go. Running the pipeline on this match '
        + 'again would produce them a second time.'
    )) return;

    button.disabled = true;
    try {
        await clearThumbs(state.team.id, state.match.id);
        // Dropped from what is already on screen rather than re-fetched: the
        // rows redraw as "no clear view", which is the same thing they show for
        // a figure the tracker never saw cleanly, and is what they will show on
        // every future load.
        for (const cluster of state.match.cv?.identity?.clusters || []) {
            delete cluster.thumb;
            delete cluster.thumb_height_px;
        }
        renderClusterMapping();
        toast('The pictures have been deleted. Everything else is untouched.');
    } catch (err) {
        toast(err.message || 'Could not delete the pictures.', true);
        button.disabled = false;
    }
}

/**
 * Save shortly after the coach stops changing things.
 *
 * Mapping fifteen figures is fifteen changes in quick succession, and writing
 * on each one would be fifteen round trips racing each other to be last.
 */
let mappingSaveTimer = null;
function queueMappingSave() {
    // The screen changes now; only the write waits. These three were redrawn
    // inside `saveMappingNow` until this line existed, which meant they lagged
    // the coach by 600 ms and did not redraw at all when the write failed —
    // leaving the passing map drawing lines to a player who had just been
    // unmapped, and the shape bars standing under a name nobody had claimed.
    redrawMappedViews();
    clearTimeout(mappingSaveTimer);
    mappingSaveTimer = setTimeout(saveMappingNow, 600);
}

/**
 * Everything drawn from the coach's cluster mapping, and nothing else.
 *
 * A smaller list than `redrawShotViews`, on purpose: these blocks do not read
 * the review, so putting them on that redraw would say they went stale in
 * places they cannot.
 */
function redrawMappedViews() {
    if (state.match?.stats?.players) {
        mergeCvPlayers(
            state.match.stats.players, state.match, state.match.stats.matchEndS,
        );
        renderPlayerTable(state.match.stats.players);
    }
    renderPassing();
    renderShape();
    renderPositions();
    renderTeamShape();
}

async function saveMappingNow() {
    const badge = byId('cv-save-state');
    try {
        if (badge) badge.textContent = 'Saving…';
        await saveCvMapping(
            state.user, state.team.id, state.match.id, state.match.cvMapping,
        );
        if (badge) badge.textContent = 'Saved';
    } catch (err) {
        if (badge) badge.textContent = '';
        await putLinksBack(err, state.match.cvMapping);
    }
}

/**
 * The most links the live database is known to take for one match. The rules in this repo say
 * 2000 but are deployed separately, so the page cannot know which limit is live; at this many
 * links a refusal is said to be possibly the limit.
 */
const LINK_LIMIT_HINT = 200;

/**
 * A save was refused: the screen goes back to what is really stored, and the coach is told that
 * this link was not saved. Without this the row kept showing a link the record never had, and it
 * was gone after a reload.
 */
async function putLinksBack(err, tried) {
    const links = Object.values(tried || {}).filter(Boolean).length;
    clearTimeout(mappingSaveTimer);
    let stored = null;
    try {
        stored = await readStoredCvMapping(state.team.id, state.match.id);
    } catch {
        stored = null;
    }
    if (stored) {
        state.match.cvMapping = stored;
        updateMappingNote();
        redrawMappedViews();
        renderClusterMapping();
    }
    toast(`That link was not saved.${stored ? ' The row is back to what is stored.' : ' Reload the page to see what is stored.'}`
        + (links >= LINK_LIMIT_HINT
            ? ` This match has ${links} links, so it may be at its limit.` : ''), true);
}

/**
 * A Lab colour from the pipeline to something a browser can paint.
 *
 * Approximate on purpose: this is a swatch to help a coach recognise a kit at a
 * glance, not a colour-managed reproduction. Lightness is fixed at mid-grey
 * because the clustering drops it — two sightings of one shirt in sun and shade
 * differ in lightness far more than two different kits differ in chroma.
 */
function labToCss(lab) {
    const [, a = 0, b = 0] = lab;
    const y = 0.6;
    const r = Math.max(0, Math.min(255, Math.round(255 * (y + a / 128 * 0.5))));
    const g = Math.max(0, Math.min(255, Math.round(255 * (y - a / 256 - b / 256))));
    const bl = Math.max(0, Math.min(255, Math.round(255 * (y - b / 128 * 0.5))));
    return `rgb(${r}, ${g}, ${bl})`;
}
