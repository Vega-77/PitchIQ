// Load every page the site serves, and check it came up.
//
// This is the suite the other two kinds could not be. The pure suites
// (`npm run test:unit`) cannot import a module that touches the DOM;
// `tests/rules.test.js` and `tests/flow.test.js` drive the real emulator and
// never load a page. Between them sat the entire user interface, and two bugs
// walked through the gap in two days: a `ReferenceError` on the second
// statement of the live-tagging entry point that left the tablet dead for eight
// days, and three section rails that showed the first player opened for every
// player after.
//
// What a page passing here does and does not mean:
//   IT DOES   — every module imported, every top-level statement ran, `init()`
//               wired its handlers, the auth callback fired, the data path
//               rendered, and the page put something on screen.
//   IT DOES NOT — say any of it is laid out, styled, legible or correct. There
//               is no CSS here and no layout engine. A bar of the wrong width
//               and a column that collapses on a phone are still browser work.

import './module-hooks.js';
import {
    coveredMinutes, formGuide, matchLine, clockBasisNote, clockFromMatch, clockMapNote,
    seasonGroups, seasonTotals,
} from '../shared/report.js';

import { test, before, beforeEach, after } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';

import { installDom } from './dom-shim.js';
import {
    reset, seed, signInAs, snapshotOf, pathsUnder,
    goOffline, goOnline, queuedWrites, refuseWrites, acceptWrites, refuseUpdatesOf, acceptUpdates,
} from './fake-firebase.js';
import {
    fixture, filmed, figuresOf, withFigures, squadDocs, COACH, STUDENT, TEAM_ID, MATCH_ID,
} from './fixtures.js';

const root = new URL('../', import.meta.url);
const read = (path) => readFileSync(new URL(path, root), 'utf8');

let live = null;
const failures = [];

/**
 * A module's top level runs once per URL, and several of these pages read
 * `location.search` there — so a second look at the same page under different
 * query parameters needs `variant`, which loads it under a specifier Node has
 * not cached. Everything the page imports still resolves to the one shared
 * copy; only the entry point is duplicated. `reset()` drops the previous
 * instance's auth callback, so the old page does not render over the new one.
 */
async function openPage({
    html, entry, url, user = COACH, documents = fixture(), variant = null,
}) {
    reset();
    seed(documents);

    live?.restore();
    live = installDom(read(html), { url });

    // A page that throws inside a promise nobody awaited still renders a blank
    // screen to a coach, so an unhandled rejection has to fail the test rather
    // than print a warning after it has passed.
    failures.length = 0;

    const specifier = new URL(entry, root).href + (variant ? `?case=${variant}` : '');
    await import(specifier);
    if (user) await signInAs(user);
    await settle();

    assert.deepEqual(failures, [], `${html} raised: ${failures.join(' | ')}`);
    return live;
}

/** Let the page's own promise chains finish before looking at the screen. */
async function settle(rounds = 12) {
    for (let i = 0; i < rounds; i += 1) {
        await new Promise((resolve) => setImmediate(resolve));
    }
}

const text = (id) => live.document.getElementById(id)?.textContent.trim() ?? null;
const el = (id) => live.document.getElementById(id);
const shown = (id) => {
    const node = el(id);
    return !!node && !node.classList.contains('hidden');
};

before(() => {
    process.on('unhandledRejection', (err) => failures.push(String(err?.message || err)));
    process.on('uncaughtException', (err) => failures.push(String(err?.message || err)));
});

beforeEach(() => { failures.length = 0; });

after(() => live?.restore());

// ------------------------------------------------------------- the fixture
//
// A fixture that seeds values the app never writes tests a path the app never
// takes, and does it while looking like coverage. That has happened twice here
// already: a `kickoff_first` period, which the timeline printed as the literal
// words "kickoff first" among a column of sentences, and a `midfield` position,
// which `positionOf` correctly threw away — so every test touching a squad had
// been quietly exercising the nobody-said-yet path instead.
//
// Both were caught by eye. This is the check that means the next one is not.

test('the fixture only contains values the app recognises', async () => {
    const { POSITIONS, cvReportFields } = await import('../shared/report.js');
    const { EVENT_TYPES, PERIOD_LABELS } = await import('../shared/events.js');

    const ids = new Set(POSITIONS.map((p) => p.id));
    const types = new Set(EVENT_TYPES);
    const periods = new Set(Object.keys(PERIOD_LABELS));
    // Every `cv`-prefixed key a published report can carry, taken from the
    // function that writes them rather than listed again here. A misspelt one
    // is invisible: the page reads `undefined`, renders a dash, and looks
    // exactly like a match nobody filmed. `cvPasses` sat in this fixture doing
    // that until 2026-08-17 — the real names are cvPassesAttempted and
    // cvPassesCompleted, and neither the fixture nor any test ever said so.
    const cvKeys = new Set(Object.keys(cvReportFields(null)));

    for (const [path, doc] of Object.entries(fixture())) {
        if (/\/players\/[^/]+$/.test(path)) {
            assert.ok(doc.position === null || ids.has(doc.position),
                `${path}: "${doc.position}" is not a position this app stores`);
        }
        if (/\/playerReports\/[^/]+$/.test(path)) {
            for (const key of Object.keys(doc)) {
                if (!key.startsWith('cv')) continue;
                assert.ok(cvKeys.has(key),
                    `${path}: "${key}" is not a field the pipeline writes`);
            }
        }
        if (/\/log\/[^/]+$/.test(path)) {
            const known = doc.kind === 'period' ? periods
                : (doc.kind === 'sub' ? new Set(['sub']) : types);
            assert.ok(known.has(doc.type),
                `${path}: "${doc.type}" is not a ${doc.kind} this app writes`);
        }
    }
});

/**
 * `.btn` is the one class here with a family of variants — `primary`, `ghost`,
 * `danger`, `block`, `small`, `tiny`, `on`, `active` — which makes it the one
 * place where an invented variant reads as a deliberate choice and does
 * nothing. `class="btn secondary"` sat on five controls until 2026-08-17: no
 * rule in any stylesheet mentioned `.secondary`, and in a real browser those
 * buttons computed byte-identical to a plain `.btn`. Nothing looked broken,
 * which is exactly why it survived — the default already *is* the quiet
 * variant, so the markup was asking for what it would have got anyway, in a
 * word that looked like a decision. The cost was never the pixels; it was the
 * next person copying the line believing it meant something.
 *
 * A token beside `btn` passes if a stylesheet defines it **or** if JS queries
 * it: `.edit-save` and `.shot-header-btn` are handles for `querySelector`,
 * never styling, and writing rules for them to satisfy a test would be worse
 * than leaving them bare. A token that is neither is a variant that does not
 * exist.
 *
 * Scoped to `.btn` on purpose. A blanket "every class must be styled" sweep
 * over this repo turns up mostly structural wrappers and query handles, and a
 * test whose body is a twelve-name allowlist is a snapshot, not a check.
 */
test('every button variant the markup asks for is one the stylesheet has', () => {
    const skip = new Set([
        'node_modules', '.venv', 'xg_training', '.git', 'runs', 'scratch_frames',
        'pitchiq', 'baselines', 'tests',
    ]);
    const files = [];
    (function walk(dir) {
        for (const entry of readdirSync(dir, { withFileTypes: true })) {
            if (skip.has(entry.name)) continue;
            const path = `${dir}/${entry.name}`;
            if (entry.isDirectory()) walk(path);
            else if (/\.(js|html|css)$/.test(entry.name)) files.push(path);
        }
    })(new URL('.', root).pathname.replace(/^\/([A-Za-z]:)/, '$1'));

    const styled = new Set();
    const queried = new Set();
    const lists = [];

    for (const path of files) {
        const source = readFileSync(path, 'utf8');
        if (path.endsWith('.css')) {
            const css = source.replace(/\/\*[\s\S]*?\*\//g, '');
            for (const m of css.matchAll(/\.(-?[_a-zA-Z][\w-]*)/g)) styled.add(m[1]);
            continue;
        }
        for (const m of source.matchAll(/querySelector(?:All)?\(\s*(["'`])\.([\w-]+)/g)) {
            queried.add(m[2]);
        }
        // Literal class lists only. One built by interpolation cannot be read
        // statically, and guessing at the halves either side of a `${}` would
        // invent variants nobody wrote.
        const note = (value) => {
            const tokens = value.split(/\s+/).filter(Boolean);
            if (tokens.includes('btn')) lists.push({ tokens, path });
        };
        for (const m of source.matchAll(/class\s*=\s*"([^"$`]*)"/g)) note(m[1]);
        for (const m of source.matchAll(/class\s*=\s*'([^'$`]*)'/g)) note(m[1]);
        for (const m of source.matchAll(/className\s*=\s*(["'])([\w -]*)\1/g)) note(m[2]);
    }

    assert.ok(lists.length > 20, `only found ${lists.length} button class lists — the scan is broken, not the markup`);
    assert.ok(styled.has('primary') && styled.has('ghost'), 'no stylesheet was read');

    const dead = [];
    for (const { tokens, path } of lists) {
        for (const token of tokens) {
            if (token === 'btn' || styled.has(token) || queried.has(token)) continue;
            dead.push(`${path.split('/').slice(-2).join('/')}: .${token}`);
        }
    }
    assert.deepEqual(dead, [],
        `these buttons ask for a variant no stylesheet defines and no script queries:\n  ${dead.join('\n  ')}`);
});
/**
 * Every field a match page reads off a match document is one something writes.
 *
 * A read of a field nobody writes is the quietest bug this codebase has. It
 * throws nothing, logs nothing and renders nothing — `undefined` falls through
 * whatever `||` or `??` is beside it and the page shows the fallback, which
 * looks exactly like a match that simply had no opponent named. Two of them sat
 * on screen for weeks: a shot-map caption reading `match.opponent` when the
 * field is `opponentName`, and a downloaded label file stamping
 * `match.playedOn` when the field is `date`.
 *
 * So compare the two sides directly. A name is legitimate if it is either:
 *   - a field `firestore.rules` lets somebody write to the match document, or
 *   - a key the page merges on itself after loading it.
 * Both sides are read out of the real files, so renaming a field in the rules
 * or dropping one from the merge fails here rather than on the screen.
 *
 * The two pages get different answers on purpose. The coach page assembles its
 * match out of a document plus several subcollections, so its merge literal is
 * part of the writer side. The half-time page assigns the snapshot straight
 * through — `state.match = match` — so the document alone is the whole of what
 * it may read, and a field the coach page merges in is not one it can borrow.
 *
 * `player/player.js` is deliberately absent. Its `report` is a published player
 * report from another collection that happens to carry an opponent name and a
 * video link too; checking it against the match rules would compare a document
 * against somebody else's writer list and pass or fail for no reason.
 *
 * Scoped to `state.match` on purpose. It is the object with two authors — a
 * server document and a client merge — and that seam is where the mismatches
 * were. The subcollections it carries have single authors and single readers.
 */
test('every match field the match pages read is one something writes', () => {
    const read = (name) => readFileSync(new URL(name, root), 'utf8');
    // The coach page is every module in coach/, and the scan below has to see
    // all of them or it quietly stops checking whatever moved. `xgCheck` is
    // read only in review.js; when that block lived in coach.js this scan
    // covered it, and a scan that shrinks when a file is split is a scan that
    // lies -- so it reads the folder rather than a list of names.
    const coachPage = readdirSync(new URL('coach/', root))
        .filter((name) => name.endsWith('.js'))
        .sort()
        .map((name) => read(`coach/${name}`))
        .join('\n');
    const halftime = read('halftime/halftime.js');
    const rules = read('firestore.rules');
    const db = read('shared/db.js');

    // The rules are the writer of record for the document itself: a field not
    // named in a create or an update list cannot reach Firestore at all.
    const from = rules.indexOf('match /matches/{m}');
    const to = rules.indexOf('match /roster/', from);
    const block = rules.slice(from, to);
    const stored = new Set();
    for (const list of block.matchAll(/(?:hasOnly|changed)\(\s*\[([^\]]*)\]/g)) {
        for (const field of list[1].matchAll(/'(\w+)'/g)) stored.add(field[1]);
    }
    // ...plus `id`, which lives on the snapshot rather than inside it. That is
    // the document as any page receives it.
    for (const own of db.matchAll(/(\w+):\s*snap\.(?:id|ref)\b/g)) stored.add(own[1]);

    // The coach page alone merges the subcollections in, so the page has one
    // object rather than five.
    const merged = new Set(stored);
    const merge = coachPage.match(/state\.match\s*=\s*\{([^}]*)\}/);
    assert.ok(merge, 'no `state.match = {...}` literal found — the scan is broken');
    for (const key of merge[1].split(',')) {
        const token = key.trim();
        if (/^\w+$/.test(token)) merged.add(token);
    }

    assert.ok(stored.has('opponentName') && stored.has('xgCheck'),
        'no rules file was read');
    assert.ok(merged.has('id') && merged.has('roster'),
        'the client-assembled keys were not picked up');

    // The minimum is per page and only there to catch a scan that has stopped
    // finding anything: the coach page reads dozens, the half-time page a
    // handful, and a rename that empties either one should fail loudly rather
    // than pass with nothing to check.
    for (const [name, source, writable, least] of [
        ['the coach page', coachPage, merged, 12],
        ['halftime/halftime.js', halftime, stored, 3],
    ]) {
        const readFields = [...new Set(
            [...source.matchAll(/state\.match\??\.(\w+)/g)].map((m) => m[1]),
        )].sort();
        assert.ok(readFields.length >= least,
            `only found ${readFields.length} reads of state.match in ${name}`
            + ' — the scan is broken, not the page');

        const dead = readFields.filter((field) => !writable.has(field));
        assert.deepEqual(dead, [],
            `${name} reads these off a match, and nothing writes them:\n  `
            + `${dead.join('\n  ')}`);
    }
});


/**
 * Every figure the pipeline publishes is one some page can put on a screen.
 *
 * The mirror of the test above, and the harder direction of the same seam.
 * That one catches a read with no writer — a page asking a match document for
 * a field nothing ever fills in. This one catches a write with no reader: a
 * number computed in Python, serialised, carried through `pitchiq/publish_to_firestore.py` into
 * a Firestore document every client downloads, and then drawn by nothing at
 * all.
 *
 * It is the quietest of the three ways a write and a read can fail to meet,
 * because nothing anywhere is wrong. The pipeline is right, the document is
 * right, and the pages are right about everything they do draw. The only
 * symptom is a screen missing something, which is indistinguishable from a
 * feature nobody has asked for yet. `keepers` sat exactly like that: a
 * complete stat block per goalkeeper — saves, save percentage, claims, sweeper
 * actions, distribution accuracy by kick, punt and throw — in every published
 * summary, on no screen, for as long as the field existed. Goalkeeper
 * *detection* was a ticked roadmap item; goalkeeper *display* was never
 * written down anywhere, which is how a finished figure ends up with nowhere
 * to go.
 *
 * All five payloads, not just the summary. The first version of this test
 * scanned `summary_payload` alone, which was where `keepers` had been hiding,
 * and covering one of five is the kind of half-check that reads as a solved
 * problem. Widening it found `cvPositionNoiseM` on the player report the same
 * afternoon — published for every player, mirrored into the browser's own
 * `cvReportFields`, listed in `CV_REPORT_KEYS` so that clearing a run clears
 * it too, and rendered nowhere.
 *
 * Both sides come out of the real files. The keys are parsed from each
 * builder's own body rather than listed here, so a figure added to any payload
 * fails this the day it is added, instead of the month somebody notices the
 * screen never changed.
 *
 * A published key with no reader is not automatically a bug, so there is an
 * escape hatch — and it deliberately costs a sentence. Writing down why a
 * figure has nowhere to go is the entire point of the test; the five below
 * have real answers and `keepers` no longer does.
 *
 * What it cannot tell you is *which* object a `.key` was read off. A page that
 * happens to use `participants` for something unrelated would satisfy this on
 * the summary's behalf, and short generic names — `id`, `type`, `team` on an
 * event — are effectively unchecked, since every one of them is a property of
 * something else somewhere. That is the price of a check that needs no runtime
 * and no fixture, and it is worth paying: the failure this catches is a key
 * nobody anywhere mentions, which no amount of aliasing produces by accident.
 *
 * The events document is almost entirely those generic names, so it gets a
 * second check that does what this one cannot: `tests/test_events_seam.py`
 * follows the published list from the one handle it lands under to wherever a
 * field is read off it, and a `.team` there has to be a `.team` on an event.
 */
test('every figure the pipeline publishes is one some page reads', () => {
    const payload = read('pitchiq/publish_to_firestore.py');

    // Every builder in the file, with where what it returns ends up. A new
    // payload added without a line here is the one gap this cannot see, so the
    // table is checked against the file rather than trusted.
    const builders = [
        ['summary_payload', 'cvStats/summary'],
        ['events_payload', 'cvStats/events'],
        ['identity_payload', 'cvStats/identity'],
        ['thumbs_payload', 'cvStats/thumbs'],
        ['player_report_fields', 'each player report'],
    ];
    const defined = [...payload.matchAll(/^def (\w+_payload|player_report_fields)\(/gm)]
        .map((match) => match[1]).sort();
    assert.deepEqual(defined, builders.map(([name]) => name).sort(),
        'pitchiq/publish_to_firestore.py has gained or lost a payload builder — add it to the'
        + ' table above, or this scan quietly stops covering it');

    const published = new Map();
    for (const [name] of builders) {
        const from = payload.indexOf(`def ${name}(`);
        const body = payload.slice(from, payload.indexOf('\ndef ', from + 1));
        // A key of the returned dict, at the start of its own line. The
        // literals inside `.get('events')` and `cluster['thumb']` are lookups
        // rather than keys, and none of them is followed by a colon.
        const keys = new Set([
            ...[...body.matchAll(/^\s*(?:return\s*)?\{?\s*'(\w+)':/gm)].map((m) => m[1]),
            // `player_report_fields` builds its names out of one prefix and
            // twenty suffixes, so no finished field appears as a literal.
            ...[...body.matchAll(/^\s*f'\{CV_FIELD_PREFIX\}(\w+)':/gm)]
                .map((m) => `cv${m[1]}`),
        ]);
        assert.ok(keys.size >= 2,
            `only found ${keys.size} keys in ${name} — the scan is broken`);
        published.set(name, [...keys].sort());
    }

    assert.ok(published.get('summary_payload').includes('keepers')
        && published.get('events_payload').includes('startM')
        && published.get('player_report_fields').includes('cvTouches'),
        'the keys parsed out are not the ones pitchiq/publish_to_firestore.py publishes');

    // Whatever the site serves. The fixture is skipped on purpose: it writes
    // these keys rather than reading them, so counting it as a reader would
    // let the preview keep a figure alive that no page has ever drawn.
    const skip = new Set([
        'node_modules', '.venv', 'xg_training', '.git', 'runs', 'scratch_frames',
        'pitchiq', 'baselines', 'tests', 'sample-report.js',
    ]);
    const sources = [];
    (function walk(dir) {
        for (const entry of readdirSync(dir, { withFileTypes: true })) {
            if (skip.has(entry.name)) continue;
            const path = `${dir}/${entry.name}`;
            if (entry.isDirectory()) walk(path);
            else if (entry.name.endsWith('.js')) sources.push(readFileSync(path, 'utf8'));
        }
    })(new URL('.', root).pathname.replace(/^\/([A-Za-z]:)/, '$1'));

    // A property access, not a bare word. `window`, `source` and `period` are
    // all ordinary identifiers in this codebase and every one of them would
    // match a naked name search on a page that never touches the summary.
    const seen = new Set();
    for (const source of sources) {
        for (const hit of source.matchAll(/[\w)\]]\s*\??\.(\w+)\b/g)) seen.add(hit[1]);
    }

    // Five keys travel without a reader, and each is here because the reason
    // is worth stating rather than because the test was inconvenient. Three of
    // them say so in `pitchiq/publish_to_firestore.py` already; this is where that claim stops
    // being a comment nobody rechecks.
    const unread = {
        // Provenance, and `summary_payload` says so itself: "No page branches
        // on the version, and none should — a client that renders differently
        // per version is two clients." It exists so a document found in the
        // console can be dated against pitchiq/report_export.py::SCHEMA_VERSION.
        'summary_payload.schemaVersion': 'provenance — nothing may branch on it',
        'events_payload.schemaVersion': 'provenance — nothing may branch on it',
        // Derived, and its input is already fully on the screen.
        // `trustworthy` is `not warnings` (pitchiq/report_export.py), and
        // `cvWarnings` in coach/match-overview.js draws every warning in full. A page
        // rendering the boolean as well would be telling a coach this run
        // cannot be trusted directly above the list of what was wrong with it.
        'summary_payload.trustworthy': 'derived from `warnings`, which is drawn in full',
        // For whoever is tuning the detector, not for a coach: the confidence
        // the event list was trimmed at. `events_payload` explains why no page
        // should draw it — confidence is a model-internal scale nothing on
        // screen explains, so a number a coach cannot act on is worse than the
        // sentence the notes already give them.
        'events_payload.droppedBelowConfidence': 'a tuning figure, deliberately not shown',
        // The naming as it stood when the run was published. Every page joins
        // on `cvMapping/players.byCluster` instead, which a coach can change
        // afterwards; this one records which naming produced the figures in
        // the document beside it.
        'identity_payload.playerByCluster': 'provenance — the live mapping is elsewhere',
    };

    const dead = [];
    for (const [name, destination] of builders) {
        for (const key of published.get(name)) {
            if (seen.has(key) || `${name}.${key}` in unread) continue;
            dead.push(`${key} — published to ${destination} by ${name}`);
        }
    }
    assert.deepEqual(dead, [],
        'pitchiq/publish_to_firestore.py publishes these and no page reads them:\n  '
        + `${dead.join('\n  ')}`);

    // And the allowlist itself has to stay honest: a key that gains a reader,
    // or leaves its payload, should not keep its excuse.
    const stale = Object.keys(unread).filter((entry) => {
        const [name, key] = entry.split('.');
        return !(published.get(name) || []).includes(key) || seen.has(key);
    });
    assert.deepEqual(stale, [],
        'these are excused from needing a reader and no longer need excusing:\n  '
        + `${stale.join('\n  ')}`);
});

/**
 * And every field a client is allowed to write is one something reads.
 *
 * The third and last of the three ways a write and a read can fail to meet.
 * The first two tests above cover a match page reading a field nothing writes,
 * and the pipeline publishing a figure no page draws. This one covers the
 * client's own documents: a field the tablet or the dashboard writes to
 * Firestore on every match, stored, replicated, paid for, and consulted by
 * nothing.
 *
 * `firestore.rules` is the writer of record, and the only honest one. A field
 * not named in a `hasOnly` or a `changed` list cannot reach Firestore at all,
 * whatever the client passes, so the rules are the complete and exact set of
 * what may be stored — 75 fields across eleven document shapes, none of them
 * listed here by hand.
 *
 * A *reader* is one of four things: a property access in served JavaScript, a
 * field named as a string inside `where(...)` or `orderBy(...)`, a name the
 * Python pipeline uses, or a place the rules themselves consult the value.
 *
 * That last one needs a line, because it is where this scan earns its keep. A
 * type check is not a read. `request.resource.data.isStarter is bool` says the
 * write must be a boolean; nothing anywhere looks at the boolean. Counting
 * shape constraints as readers marks every field alive by construction — the
 * first version of this scan did, and found nothing at all, because a rules
 * file that validates a field necessarily mentions it. Comparisons are
 * different and do count: `request.resource.data.source in [...]` restricts a
 * vocabulary, which is a decision made on the value.
 *
 * The three it found were three different things, and only one was a bug.
 *
 * `isStarter` was written by `setLineup` on every match and read by nobody,
 * and it was covering a hole rather than sitting idle: the picker painted from
 * an in-memory flag, so a reload lost the saved XI off the screen while
 * leaving it in the database. The field was already the answer; nothing had
 * ever asked it. `live-tagging/tagging.js::restoreLineup` asks it now.
 *
 * `joinedAt` was written unconditionally by a function that runs on every
 * sign-in, so it held the last time somebody opened the dashboard under a name
 * claiming it held a joining date. Nothing read it, which is the only reason
 * nobody had been misled by it yet.
 *
 * `tappedAt` is genuinely dead and stays, and the escape hatch below costs a
 * sentence on purpose — writing down why a field has no reader is the whole
 * point, and two of the three turned out not to have an answer.
 *
 * The limit is the same one the test above states: this cannot tell which
 * object a `.key` was read off. `source` and `detail` are called dead in
 * `shared/db.js`'s own docstring and pass here, because the rules constrain
 * both values. Short generic names are effectively unchecked. What survives
 * that is the failure worth catching: a field no line anywhere mentions.
 */
test('every field the rules let a client write is one something reads', () => {
    // Comments first: a field named in a comment is not a reader of it, and
    // this file explains itself at length.
    const rules = read('firestore.rules').replace(/\/\/[^\n]*/g, '');

    // A field's *shape* is not a reader of it. `x is bool` says what may be
    // stored, `x >= 0` says the same thing about a number, and neither is
    // anybody consulting the value — so both come out before the scan runs.
    // Comparisons between two fields (`version == version + 1`) stay in,
    // because relating one field to another is exactly a read.
    const values = rules
        .replace(/[\w.$/()]+\s+is\s+\w+/g, ' ')
        .replace(/[\w.$/()]+\s*[<>]=?\s*-?\d+/g, ' ')
        .replace(/[\w.$/()]+\.(?:size|keys)\(\)/g, ' ');
    const consulted = new Set(
        [...values.matchAll(/\bdata\.(\w+)/g)].map((hit) => hit[1]),
    );
    assert.ok(consulted.has('coachUids') && consulted.has('version'),
        'no rules file was read');
    assert.ok(!consulted.has('isStarter') && !consulted.has('tappedAt'),
        'a shape constraint is being counted as a read — the scan is broken');

    // Every document shape the rules give a writable field list, keyed by the
    // path as the rules write it.
    const shapes = new Map();
    const heads = [...rules.matchAll(/match \/(\S+)/g)];
    for (let i = 0; i < heads.length; i += 1) {
        const to = i + 1 < heads.length ? heads[i + 1].index : rules.length;
        const block = rules.slice(heads[i].index, to);
        const fields = new Set();
        for (const list of block.matchAll(/(?:hasOnly|changed)\(\s*\[([^\]]*)\]/g)) {
            for (const field of list[1].matchAll(/'(\w+)'/g)) fields.add(field[1]);
        }
        if (fields.size) shapes.set(heads[i][1], [...fields].sort());
    }

    const total = [...shapes.values()].reduce((sum, list) => sum + list.length, 0);
    assert.ok(shapes.size >= 10 && total >= 70,
        `only found ${total} writable fields across ${shapes.size} shapes`
        + ' — the scan is broken, not the rules');

    // Everything the site serves, plus everything the pipeline runs. The tests
    // are skipped: a fixture naming a field is not a page reading it, and the
    // emulator suite writes most of these by hand.
    const skip = new Set([
        'node_modules', '.venv', 'xg_training', '.git', 'runs', 'scratch_frames',
        'baselines', '.firebase', 'tests',
    ]);
    const seen = new Set();
    (function walk(dir) {
        for (const entry of readdirSync(dir, { withFileTypes: true })) {
            if (skip.has(entry.name)) continue;
            const path = `${dir}/${entry.name}`;
            if (entry.isDirectory()) { walk(path); continue; }
            if (entry.name.endsWith('.js')) {
                const source = readFileSync(path, 'utf8');
                for (const hit of source.matchAll(/[\w)\]]\s*\??\.(\w+)\b/g)) {
                    seen.add(hit[1]);
                }
                // A field named rather than reached: `where('emailLower', ...)`.
                for (const hit of source.matchAll(
                    /(?:where|orderBy)\(\s*['"](\w+)['"]/g)) seen.add(hit[1]);
            } else if (entry.name.endsWith('.py')) {
                const source = readFileSync(path, 'utf8');
                for (const hit of source.matchAll(
                    /\.get\(\s*'(\w+)'|\['(\w+)'\]|\.(\w+)\b/g)) {
                    seen.add(hit[1] || hit[2] || hit[3]);
                }
            }
        }
    })(new URL('.', root).pathname.replace(/^\/([A-Za-z]:)/, '$1'));

    assert.ok(seen.has('opponentName') && seen.has('halfTimeClockS'),
        'the reader scan found no served source');

    // One field is stored for nobody, and the reason is already written down
    // twice — in `baseEntry`'s docstring in shared/db.js, and in the roadmap.
    // This is where that claim stops being a comment nobody rechecks.
    const unread = {
        // The only record of when the tap happened rather than when the write
        // landed. `createdAt` is a server timestamp, so an entry the SDK
        // queued while the tablet was off the network is stamped minutes after
        // the moment it describes, and nothing else on the entry could say so.
        // Nothing reads it because nothing has yet had to reconstruct a match
        // whose tablet was offline; the field exists so that day is possible.
        'log/{entryId}.tappedAt': 'the tap time, kept against a queued write',
    };

    const dead = [];
    for (const [shape, fields] of shapes) {
        for (const field of fields) {
            if (seen.has(field) || consulted.has(field)) continue;
            if (`${shape}.${field}` in unread) continue;
            dead.push(`${field} — writable on ${shape}, read nowhere`);
        }
    }
    assert.deepEqual(dead, [],
        'the rules let a client store these and nothing ever reads them:\n  '
        + `${dead.join('\n  ')}`);

    // And an excuse may not outlive its reason: a field that gains a reader,
    // or stops being writable at all, loses its place here.
    const stale = Object.keys(unread).filter((entry) => {
        const cut = entry.lastIndexOf('.');
        const [shape, field] = [entry.slice(0, cut), entry.slice(cut + 1)];
        return !(shapes.get(shape) || []).includes(field)
            || seen.has(field) || consulted.has(field);
    });
    assert.deepEqual(stale, [],
        'these are excused from needing a reader and no longer need excusing:\n  '
        + `${stale.join('\n  ')}`);
});



/**
 * And the preview carries the same shape the pipeline does.
 *
 * `sampleCvSummary` is what all three pages render when a coach presses the
 * sample button, and it is the only version of a match report anybody has
 * looked at, since no footage exists yet. So it is not a fixture in the usual
 * sense — it is the demo, and a key it spells differently from the pipeline is
 * a feature that works in the preview and fails on the first real match.
 *
 * That has already happened once: the sample's keeper block carried `track_id`
 * where the pipeline writes `track_ids`, alongside a dozen stats it did not
 * have at all, so the fixture was not exercising the real shape of the one
 * field nothing rendered.
 *
 * `isSample` is the only key excused, and only in one direction: it is the
 * fixture's own marker, the thing `isSample()` tests for so that a page can
 * label an invented figure as invented, and it has no business in a document
 * written from real footage.
 */
test('the sample summary carries the keys a published one does', async () => {
    const { sampleCvSummary } = await import('../shared/sample-report.js');
    const payload = read('pitchiq/publish_to_firestore.py');
    const from = payload.indexOf('def summary_payload(');
    const body = payload.slice(from, payload.indexOf('\ndef ', from + 1));
    const published = [...body.matchAll(/^\s{8}'(\w+)':/gm)].map((m) => m[1]).sort();

    const sample = Object.keys(sampleCvSummary())
        .filter((key) => key !== 'isSample')
        .sort();

    assert.deepEqual(sample, published,
        'the preview and the pipeline disagree about what a summary holds');
});


/**
 * The shot map's marks, as controls.
 *
 * There is no other suite this can live in. The pure suites cover pure
 * functions and cannot import a module that calls `createElementNS`; the
 * emulator suites never build an element. So the one renderer in the repo that
 * puts interactive controls inside an `<svg>` had no test of any kind until the
 * day it turned out not to have controls at all — a click listener on a bare
 * `<circle>` under `role="img"`, styled `cursor: pointer`, with a docstring
 * calling it a button.
 *
 * What is pinned here is the contract, not the shapes: a mark you can activate
 * has a role, a tab stop, a name, and answers to the two keys a real button
 * answers to; a mark you cannot activate has none of them and the map stays a
 * picture. Space is checked for `preventDefault` specifically, because on both
 * pages that draw this map the video being seeked to sits above it, and the
 * unprevented keystroke would jump the video and scroll it out of view at once.
 */
test('a shot mark you can activate is one a keyboard can reach', async () => {
    live?.restore();
    live = installDom('<main></main>', { url: 'http://localhost:5000/coach/' });

    const { shotMapSvg, markLabel } = await import(
        new URL('shared/shot-map.js', root).href
    );

    const marks = [
        { x_m: 96, y_m: 34, xg: 0.42, outcome: 'goal', on_target: true, video_s: 120 },
        { x_m: 78, y_m: 24, xg: 0.05, outcome: 'saved', on_target: true, video_s: 300 },
    ];
    const names = new Set(marks.map((m) => markLabel(m)));

    const inert = shotMapSvg(marks);
    assert.equal(inert.getAttribute('role'), 'img',
        'a map with nothing to activate is a picture');
    const still = inert.querySelectorAll('.shot-mark');
    assert.equal(still.length, marks.length, 'the map drew the wrong number of marks');
    for (const dot of still) {
        assert.equal(dot.getAttribute('tabindex'), null,
            'an inert mark is a tab stop that does nothing');
        assert.equal(dot.getAttribute('role'), null);
        assert.ok(!dot.classList.contains('is-pickable'));
    }

    const picked = [];
    const map = shotMapSvg(marks, { onPick: (mark) => picked.push(mark) });
    assert.equal(map.getAttribute('role'), 'group',
        'role="img" would collapse the marks into the picture and announce them as nothing');

    const dots = map.querySelectorAll('.shot-mark');
    assert.equal(dots.length, marks.length);
    for (const dot of dots) {
        assert.equal(dot.getAttribute('role'), 'button');
        assert.equal(dot.getAttribute('tabindex'), '0');
        // `<title>` is a hover tooltip; a control needs a name of its own.
        assert.ok(names.has(dot.getAttribute('aria-label')),
            `a mark is named ${JSON.stringify(dot.getAttribute('aria-label'))}, which is not one of its shots`);
    }

    for (const key of ['Enter', ' ']) {
        picked.length = 0;
        const event = new KeyboardEvent('keydown', { key, bubbles: true });
        dots[0].dispatchEvent(event);
        assert.equal(picked.length, 1, `${JSON.stringify(key)} did not activate the mark`);
        assert.equal(event.defaultPrevented, true,
            `${JSON.stringify(key)} was left to the page — Space would scroll the video out of view`);
    }

    picked.length = 0;
    const other = new KeyboardEvent('keydown', { key: 'a', bubbles: true });
    dots[0].dispatchEvent(other);
    assert.equal(picked.length, 0, 'every key seeked the video, not the two that should');
    assert.equal(other.defaultPrevented, false);

    picked.length = 0;
    dots[0].dispatchEvent(new Event('click', { bubbles: true }));
    assert.equal(picked.length, 1, 'the pointer path broke while the keyboard one was added');
});

// ------------------------------------------------------------------- pages

test('the landing page greets a signed-in coach with their squads', async () => {
    await openPage({
        html: 'index.html',
        entry: 'shared/landing.js',
        url: 'http://localhost:5000/',
    });

    assert.ok(!shown('loading'), 'the spinner is still up');
    assert.match(live.document.body.textContent, /Riverside High/);
});

test('the coach dashboard lists the squad and its matches', async () => {
    await openPage({
        html: 'coach/index.html',
        entry: 'coach/coach.js',
        url: `http://localhost:5000/coach/?team=${TEAM_ID}`,
    });

    assert.ok(!shown('loading'));
    const body = live.document.body.textContent;
    assert.match(body, /Rae Nkemelu/, 'the roster did not render');
    assert.match(body, /Northgate/, 'the match list did not render');
});

test('opening a second player replaces the first one, rail included', async () => {
    // The other bug this suite exists for. `mountRail` builds once and keeps
    // the callback it was handed, so a rail closing over its arguments pins
    // itself to whichever subject was opened first — and goes on reporting that
    // student's matches, minutes and goals beside every student after them. The
    // numbers are well formed, plausible, and somebody else's, which is why
    // reading the page is the only way this was ever going to be caught.
    const open = (name) => {
        const row = live.document.querySelectorAll('.open-player')
            .find((button) => button.closest('li, tr, div')?.textContent.includes(name));
        assert.ok(row, `no way to open ${name}`);
        row.click();
    };

    open('Amir Vance');
    await settle();
    assert.equal(text('pv-name'), 'Amir Vance');
    const amir = text('pv-rail');
    assert.match(amir, /2 matches|Matches/, 'the rail carries no facts at all');
    assert.match(amir, /152/, "Amir's minutes are missing from the rail");
    assert.match(amir, /Filmed\s*1 of 2/);

    open('Rae Nkemelu');
    await settle();
    assert.equal(text('pv-name'), 'Rae Nkemelu');
    const rae = text('pv-rail');
    assert.notEqual(rae, amir, 'the rail beside the second player is the first');
    assert.doesNotMatch(rae, /152/, "the rail still shows Amir's minutes");
    assert.match(rae, /without a clock/, 'a season with no measured minutes reads as measured');
    // Followed for 50 minutes with every figure hidden is still a match the video followed.
    assert.match(rae, /Filmed\s*1 of 1/, 'a followed player reads as not filmed');
    assert.doesNotMatch(rae, /none yet/);
});

test('the review tool counts one list once', async () => {
    // Found by loading this page for the first time. The filter chips and the
    // truncation note under the rows are two counts of the same list, six lines
    // apart, and they disagreed by exactly the number of hand-tagged entries —
    // which `all` shows and the chip did not count.
    const documents = await filmed();
    const candidates =
        documents[`teams/${TEAM_ID}/matches/${MATCH_ID}/cvStats/events`].events.length;

    await openPage({
        html: 'coach/index.html',
        entry: 'coach/coach.js',
        url: `http://localhost:5000/coach/?team=${TEAM_ID}`,
        variant: 'filmed',
        documents,
    });

    live.document.querySelectorAll('.title')
        .find((t) => t.textContent.includes('Northgate'))
        ?.closest('div')
        ?.click();
    await settle();

    assert.ok(shown('cv-review-block'), 'the review tool never opened');

    const chip = live.document.querySelectorAll('#cv-review-filters .chip')
        .find((c) => c.textContent.startsWith('Everything'));
    const tagged = live.document.querySelectorAll('#cv-review-filters .chip')
        .find((c) => c.textContent.startsWith('tagged by hand'));
    assert.ok(chip && tagged, 'the filter chips are missing');

    const number = (node) => Number(/\((\d+)\)/.exec(node.textContent)?.[1]);
    const shownOf = Number(
        /of (\d+)\./.exec(el('cv-review-list').textContent)?.[1] ?? NaN,
    );

    assert.ok(shownOf > 0, 'the list is short enough that nothing was truncated');
    assert.equal(number(chip), shownOf,
        'the Everything chip and the row count disagree about one list');
    assert.equal(number(chip), number(tagged) + candidates,
        'Everything is not the candidates plus the tagged log');
});

test('a verdict taken back is a verdict taken back', async () => {
    // Found by tapping the buttons. `decide` clears a verdict when the same one
    // is tapped twice, keeping whatever the shot ledger had put beside it —
    // but it kept that under `if (kept)`, and `kept` is an object either way.
    // So the delete never ran and an undone verdict left `{}` behind: an entry
    // with no verdict in it that three separate counts still read as a checked
    // event.
    //
    // The costly one is the last: "Not checked yet" hid the row, so a mis-tap
    // took an event out of the only list built for working through them, and
    // the scorecard below went on correctly reporting nothing checked while the
    // line above it said one.
    const documents = await filmed();
    const path = `teams/${TEAM_ID}/matches/${MATCH_ID}/cvStats/events`;
    // Short enough that nothing is truncated, so a filtered list can be counted
    // exactly rather than against the 200-row cap.
    const events = documents[path].events.slice(0, 6);
    documents[path] = { ...documents[path], events };

    await openPage({
        html: 'coach/index.html',
        entry: 'coach/coach.js',
        url: `http://localhost:5000/coach/?team=${TEAM_ID}`,
        variant: 'undo',
        documents,
    });
    live.document.querySelectorAll('.title')
        .find((t) => t.textContent.includes('Northgate'))
        ?.closest('div')
        ?.click();
    await settle();

    const rows = () => live.document.querySelectorAll('.review-row');
    const chip = (label) => live.document.querySelectorAll('#cv-review-filters .chip')
        .find((c) => c.textContent.startsWith(label));
    const clockOf = (row) => row.querySelector('.review-clock').textContent.trim();

    const before = rows().length;
    assert.ok(before >= 2, 'the review list came up empty');
    const clock = clockOf(rows()[0]);

    rows()[0].querySelector('[data-act="confirmed"]').click();
    await settle();
    assert.match(text('cv-review-progress'), /^1 of \d+ checked/,
        'confirming a row did not count');

    rows()[0].querySelector('[data-act="confirmed"]').click();
    await settle();

    assert.match(text('cv-review-progress'), /^0 of \d+ checked/,
        'the progress line still counts a verdict that was taken back');
    assert.ok(!text('cv-review-progress').includes('% of those were real'),
        'nothing has been checked, so nothing can be a share of what was real');
    assert.ok(!rows()[0].className.includes('is-'),
        `the row kept a verdict class: ${rows()[0].className}`);

    chip('Not checked yet').click();
    await settle();
    assert.equal(rows().length, before,
        'un-confirming a row hid it from the list of rows still to check');
    assert.ok(rows().map(clockOf).includes(clock),
        `the row taken back at ${clock} is not in the unchecked list`);

    // And nothing is left in the document either — an empty map per mis-tap
    // would eat the 1500-entry budget `firestore.rules` allows.
    //
    // A real wait, not `settle`: the save is debounced on a 600 ms timer, and
    // spinning microtasks does not move a timer. Asserting on the document
    // before the debounce has fired would pass against any bug at all.
    await new Promise((resolve) => setTimeout(resolve, 800));
    await settle();
    const stored = snapshotOf(
        `teams/${TEAM_ID}/matches/${MATCH_ID}/cvReview/decisions`,
    );
    assert.deepEqual(stored?.byEvent ?? {}, {},
        'an entry with no verdict in it was written to the match');
});

test('marking what a shot did is not a verdict on whether it was one', async () => {
    // The other half of the entry above, and the one that arrives honestly:
    // tapping "Saved" in the shot ledger writes `{result: 'saved'}` against an
    // event nobody has yet agreed was a shot. `reviewScore` has always known
    // the difference — "counting it as a confirmation would let the xG log
    // quietly inflate this scorecard" — while the progress line, the rail badge
    // and the "not checked yet" filter counted every key in the map.
    //
    // This is also the first test to open the shot ledger and the xG check at
    // all. Both were unreachable until the fixture had a shot in it.
    await openPage({
        html: 'coach/index.html',
        entry: 'coach/coach.js',
        url: `http://localhost:5000/coach/?team=${TEAM_ID}`,
        variant: 'ledger',
        documents: await filmed(),
    });
    live.document.querySelectorAll('.title')
        .find((t) => t.textContent.includes('Northgate'))
        ?.closest('div')
        ?.click();
    await settle();

    const shots = () => live.document.querySelectorAll('.shot-row');
    const railFor = (label) => live.document
        .querySelectorAll('#match-rail button, #match-rail a')
        .find((n) => n.textContent.includes(label))?.textContent.trim();

    assert.ok(shots().length, 'the shot ledger did not open');
    assert.ok(el('cv-xg-check').classList.contains('hidden'),
        'the xG check drew a comparison before anything was marked');
    assert.match(text('cv-review-progress'), /^0 of \d+ checked/);
    const reviewBefore = railFor('Review');
    const progressBefore = text('cv-review-progress');

    for (const row of shots()) {
        row.querySelectorAll('.shot-results .btn')
            .find((b) => b.textContent === 'Saved')
            .click();
        await settle(4);
    }
    await settle();

    // Marked, and the check below now has something to check.
    assert.match(text('cv-shotlog-note'), /^5 of 5 shots marked/);
    assert.ok(!el('cv-xg-check').classList.contains('hidden'),
        'five marked shots did not open the xG check');
    assert.match(text('cv-xg-check'), /the model expected/);

    // And nothing above it moved, because none of that was a verdict.
    assert.equal(text('cv-review-progress'), progressBefore,
        'marking a shot outcome counted as checking the event');
    assert.equal(railFor('Review'), reviewBefore,
        'the rail counted five marked shots as five events checked');
    assert.ok(el('cv-scorecard').classList.contains('hidden'),
        'the scorecard scored events nobody has given a verdict on');

    // The marks themselves are kept — this is only about what they mean.
    await new Promise((resolve) => setTimeout(resolve, 800));
    await settle();
    const stored = snapshotOf(
        `teams/${TEAM_ID}/matches/${MATCH_ID}/cvReview/decisions`,
    )?.byEvent ?? {};
    assert.equal(Object.keys(stored).length, 5, 'the marks were not saved');
    for (const [id, entry] of Object.entries(stored)) {
        assert.equal(entry.result, 'saved', id);
        assert.equal(entry.status, undefined,
            `${id} was given a verdict nobody tapped`);
    }

    // Opened again the next day, which is where this actually bit: the progress
    // line is written on load and on every verdict, and marking a shot outcome
    // does not redraw it — so in one sitting the wrong count was merely late,
    // and coming back to the match was what showed it.
    await openPage({
        html: 'coach/index.html',
        entry: 'coach/coach.js',
        url: `http://localhost:5000/coach/?team=${TEAM_ID}`,
        variant: 'ledger-again',
        documents: {
            ...await filmed(),
            [`teams/${TEAM_ID}/matches/${MATCH_ID}/cvReview/decisions`]: {
                byEvent: stored, missed: [], updatedBy: COACH.uid,
            },
        },
    });
    live.document.querySelectorAll('.title')
        .find((t) => t.textContent.includes('Northgate'))
        ?.closest('div')
        ?.click();
    await settle();

    assert.equal(text('cv-review-progress'), progressBefore,
        'five shot outcomes came back as five checked events');
    assert.equal(railFor('Review'), reviewBefore,
        'the rail took five marked shots off the work still to do');
    assert.ok(el('cv-scorecard').classList.contains('hidden'),
        'the scorecard scored events nobody has given a verdict on');
});

test('publishing says so on the page the coach is looking at', async () => {
    // The write that reaches children, and the one place the screen most
    // needed to agree with the database. `doPublish` refreshed the dashboard
    // *behind* the match view and left the view itself reading
    // `finalized: false` — so after the most consequential thing a coach does,
    // the button still said "Publish player reports" and the subtitle still
    // omitted it, with a toast that clears itself in under three seconds as
    // the only sign anything had happened.
    const documents = fixture();
    const match = `teams/${TEAM_ID}/matches/${MATCH_ID}`;
    documents[match].status = 'full_time';
    documents[`${match}/log/dev-a_000009`] = {
        kind: 'period', type: 'full_time', matchClockS: 5400, side: null,
        playerId: null, assistPlayerId: null, cardColor: null, subOutId: null,
        subInId: null, detail: null, source: 'live_tag', seq: 9,
        deviceId: 'dev-a', revert: null, tappedAt: 0, createdBy: COACH.uid,
    };

    await openPage({
        html: 'coach/index.html',
        entry: 'coach/coach.js',
        url: `http://localhost:5000/coach/?team=${TEAM_ID}`,
        variant: 'publish',
        documents,
    });

    live.document.querySelectorAll('.title')
        .find((t) => t.textContent.includes('Northgate'))
        ?.closest('div')
        ?.click();
    await settle();
    assert.equal(text('btn-publish'), 'Publish player reports');

    el('btn-publish').click();
    await settle(40);

    assert.equal(text('btn-publish'), 'Re-publish player reports');
    assert.match(text('match-sub'), /reports published/);
    assert.equal(snapshotOf(match).finalized, true);

    // And the reports themselves: one per squad member, with the minutes the
    // stints actually add up to across the substitution.
    const written = Object.fromEntries(
        pathsUnder(`${match}/playerReports/`)
            .map((path) => { const r = snapshotOf(path); return [r.playerName, r]; }),
    );
    assert.deepEqual(Object.keys(written).sort(),
        ['Amir Vance', 'Rae Nkemelu', 'Sam Okonjo']);
    assert.equal(written['Amir Vance'].minutesPlayed, 30, 'came off on 30');
    assert.equal(written['Sam Okonjo'].minutesPlayed, 60, 'came on on 30');
    assert.equal(written['Rae Nkemelu'].minutesPlayed, 90, 'was on throughout');
    // Only the student who has signed in gets a uid on their report; the rest
    // are claimed when they do.
    assert.equal(written['Rae Nkemelu'].linkedUid, STUDENT.uid);
    assert.equal(written['Amir Vance'].linkedUid, null);
});

test('the player portal opens a season for the student it belongs to', async () => {
    await openPage({
        html: 'player/index.html',
        entry: 'player/player.js',
        url: 'http://localhost:5000/player/',
        user: STUDENT,
    });

    assert.ok(!shown('loading'));

    // And then the match under it, because the season list is not where the
    // figures are. Everything below this line is the other half of the
    // published-field guard further up the file: that one proves
    // `cvPositionNoiseM` is mentioned somewhere in the served JavaScript, which
    // is as far as a scan of source text can go. This proves the mention puts
    // it on a screen — the thing that was actually missing for as long as the
    // field existed, and the thing a scan can never tell you.
    const row = live.document.querySelectorAll('.match-row')
        .find((button) => button.textContent.includes('Westbrook'));
    assert.ok(row, 'the season list offers no match to open');
    row.click();
    await settle();
    assert.ok(shown('view-match'), 'the match never opened');

    const note = text('md-stats-note');
    assert.match(note, /wobbled about 0\.42m/, 'the wobble on their own track is unsaid');
    assert.match(note, /count of bursts is a count of that wobble/);
    // Said about a card that is genuinely absent. A note explaining away a
    // number sitting directly above it would be worse than no note, and the
    // fixture is built to be exactly that case: 0.42m is past the ceiling in
    // pitchiq/metrics.py, so the pipeline withheld the count.
    assert.doesNotMatch(text('md-stats'), /Bursts/);
    // "Followed for" counts the time the player's figures were on screen together once.
    assert.match(text('md-rail'), /Followed for\s*31′/);
    assert.doesNotMatch(text('md-rail'), /50′/);
});

test('the half-time page reads the half', async () => {
    await openPage({
        html: 'halftime/index.html',
        entry: 'halftime/halftime.js',
        url: `http://localhost:5000/halftime/?team=${TEAM_ID}&match=${MATCH_ID}`,
    });

    assert.ok(shown('view-report'), 'the report never opened');
    assert.equal(text('ht-us'), 'Riverside High');
    assert.equal(text('ht-them'), 'Northgate');
    assert.equal(text('ht-score-us'), '1');
    assert.equal(text('ht-score-them'), '0');

    // The two things the page exists to say: who is a booking away from a red,
    // and who has run the whole half.
    const decisions = el('decisions').textContent;
    assert.match(decisions, /Rae Nkemelu is on a yellow/);
    // The fixture card sits at matchClockS 1500 -- 25:00 exactly, the first
    // instant of the twenty-sixth minute. A match clock is read aloud
    // one-indexed, which is the whole reason halftime.js::cardMinute floors
    // and adds one: without it a card in the opening minute printed
    // "Booked on 0′", which reads as before kickoff.
    assert.match(decisions, /26′/, 'the card minute is missing');
    assert.match(el('minutes').textContent, /Sam Okonjo/);
});

test('the live-tagging tool wires up its buttons for a signed-in coach', async () => {
    await openPage({
        html: 'live-tagging/index.html',
        entry: 'live-tagging/tagging.js',
        url: `http://localhost:5000/live-tagging/?team=${TEAM_ID}&match=${MATCH_ID}`,
    });

    // The eight-day bug, in one assertion. `init()` threw on its second
    // statement, so nothing below it ever ran and every button on the tablet
    // was inert while the page looked completely normal.
    assert.ok(globalThis.window._tagger, 'the test seam was never installed');
    assert.ok(!shown('view-signin'), 'a signed-in coach was shown the sign-in screen');
});

// ------------------------------------------------------ the tablet, tap by tap
//
// Every number in this system is derived from what somebody tapped here, and
// until now this tool had exactly one assertion against it — that `init()` ran.
// The walkthrough below is the demo path: pick a match, set a lineup, kick off,
// tag, substitute, undo, half-time, restart. It reads the database back after
// each tap rather than the screen, because what the screen said and what
// reached Firestore is precisely the pair that came apart in August.

const entries = (matchId) => pathsUnder(`teams/${TEAM_ID}/matches/${matchId}/log/`)
    .sort()
    .map((path) => {
        const e = snapshotOf(path);
        return `${e.kind}/${e.type}@${Math.round(e.matchClockS)}`;
    });

const stints = (matchId) => Object.fromEntries(
    pathsUnder(`teams/${TEAM_ID}/matches/${matchId}/roster/`).map((path) => {
        const r = snapshotOf(path);
        return [r.playerName, { on: r.isActive, v: r.version, stints: r.stints }];
    }),
);

const activeView = () => live.document.querySelectorAll('.view')
    .filter((v) => v.classList.contains('active')).map((v) => v.id).join(',');

/** The tally rail as `{label: 'us:them'}`, read off the screen. */
const rail = () => Object.fromEntries(
    live.document.querySelectorAll('#tally-rows .tally').map((row) => [
        row.querySelector('.t-label').textContent.trim(),
        [row.querySelector('.t-us').textContent.trim(),
         row.querySelector('.t-them').textContent.trim()].join(':'),
    ]),
);

test('a match can be tagged from the first tap to the second half', async () => {
    await openPage({
        html: 'live-tagging/index.html',
        entry: 'live-tagging/tagging.js',
        url: `http://localhost:5000/live-tagging/?team=${TEAM_ID}&match=match-2`,
        variant: 'walkthrough',
    });

    // ---- pick the match
    const cards = live.document.querySelectorAll('#match-cards .match-card');
    assert.ok(cards.length, 'no match to pick');
    cards.find((c) => c.textContent.includes('Eastvale')).click();
    await settle();

    // ---- the lineup. Two start and one sits, because a squad with nobody on
    // the bench cannot be substituted and would walk past the half of this
    // that matters.
    const picks = live.document.querySelectorAll('#roster-list .pick');
    assert.equal(picks.length, 3, 'the squad did not reach the lineup picker');
    picks.find((p) => p.textContent.includes('Rae')).click();
    picks.find((p) => p.textContent.includes('Amir')).click();
    await settle();
    assert.equal(text('starter-count'), '2');

    el('btn-save-lineup').click();
    await settle();
    assert.match(activeView(), /view-kickoff/, 'a saved lineup did not reach kick-off');

    // A starter's stint opens at zero the moment the lineup is saved — hours
    // before kick-off — which is the write that made `whistleFrom` necessary.
    const lineup = stints('match-2');
    assert.equal(Object.keys(lineup).length, 3, 'the whole squad was not written');
    assert.deepEqual(lineup['Rae Nkemelu'].stints, [{ inS: 0, outS: null }]);
    // And a substitute gets no stint at all rather than one of zero length —
    // an unused substitute has not played, which is not the same as having
    // played none of it.
    assert.deepEqual(lineup['Sam Okonjo'].stints, []);
    assert.equal(lineup['Sam Okonjo'].on, false);
    assert.deepEqual(entries('match-2'), [], 'a lineup wrote a log entry');

    // ---- kick off
    el('btn-kickoff').click();
    await settle();
    assert.match(activeView(), /view-live/);
    assert.deepEqual(entries('match-2'), ['period/kickoff_1st@0']);

    // ---- one tagged event, through the side sheet
    live.document.querySelectorAll('.ev')
        .find((b) => /corner/i.test(b.textContent)).click();
    await settle();
    assert.ok(el('overlay-event').classList.contains('open'),
        'the tag sheet never opened');
    globalThis.window._tagger.onSideChosen('us');
    await settle();
    assert.equal(entries('match-2').length, 2, 'the corner never reached the log');

    // ---- a substitution, which is the arithmetic the minutes column is made of
    el('btn-sub').click();
    await settle();
    assert.ok(el('overlay-sub').classList.contains('open'), 'the sub sheet never opened');
    assert.equal(el('btn-sub-confirm').disabled, true,
        'confirm was live before anybody had been chosen');

    live.document.querySelectorAll('#sub-off-list .pick')
        .find((p) => p.textContent.includes('Rae')).click();
    const bench = live.document.querySelectorAll('#sub-on-list .pick');
    assert.equal(bench.length, 1, 'the bench is not who was left out of the lineup');
    bench[0].click();
    await settle();
    assert.equal(el('btn-sub-confirm').disabled, false);

    el('btn-sub-confirm').click();
    await settle();
    const after = stints('match-2');
    assert.equal(after['Rae Nkemelu'].on, false, 'the player who came off is still on');
    assert.equal(after['Rae Nkemelu'].stints[0].outS != null, true,
        "the outgoing player's stint never closed");
    assert.equal(after['Rae Nkemelu'].v, 1, 'the version did not move');

    // ---- and undo puts all three writes back
    el('btn-undo').click();
    await settle();
    const undone = stints('match-2');
    assert.equal(undone['Rae Nkemelu'].on, true, 'undo left the player off');
    assert.deepEqual(undone['Rae Nkemelu'].stints, [{ inS: 0, outS: null }],
        'undo left a closed stint behind');
    assert.equal(entries('match-2').length, 2, 'undo left the log entry');

    // ---- half-time, and the restart
    assert.equal(text('btn-period'), 'Half-time');
    el('btn-period').click();
    await settle();
    const atBreak = snapshotOf(`teams/${TEAM_ID}/matches/match-2`);
    assert.equal(atBreak.status, 'halftime');
    // Without this the second half's video offset is a guess, and every
    // second-half moment lands late by however long the break ran.
    assert.ok(atBreak.halfTimeClockS != null, 'the break was not written to the match');
    assert.equal(text('btn-period'), 'Start 2nd half');

    el('btn-period').click();
    await settle();
    assert.equal(
        snapshotOf(`teams/${TEAM_ID}/matches/match-2`).status, 'second_half',
    );
    assert.match(entries('match-2').join(' '), /period\/kickoff_2nd/);
});

test('a tagger who had to restart lands back in the match, not in the lineup', async () => {
    // The setup screen promises this in as many words — "if you started one
    // earlier and had to stop, choose it again, nothing you already tapped is
    // lost" — and a tablet that dies mid-half is the likeliest thing to happen
    // on the day.
    const documents = fixture();
    documents[`teams/${TEAM_ID}/matches/${MATCH_ID}`].status = 'first_half';
    delete documents[`teams/${TEAM_ID}/matches/${MATCH_ID}/log/dev-a_000008`];

    await openPage({
        html: 'live-tagging/index.html',
        entry: 'live-tagging/tagging.js',
        url: `http://localhost:5000/live-tagging/?team=${TEAM_ID}&match=${MATCH_ID}`,
        variant: 'resume',
        documents,
    });

    const card = live.document.querySelectorAll('#match-cards .match-card')
        .find((c) => c.textContent.includes('Northgate'));
    assert.ok(card, 'the match in progress was not offered');
    assert.match(card.textContent, /resume/, 'a match in progress was offered as new');

    card.click();
    await settle();

    assert.match(activeView(), /view-live/, 'resuming asked for a lineup again');
    // The clock picks up from the last thing anybody tapped, not from zero.
    assert.equal(Math.round(globalThis.window._tagger.state.clockOffset), 2100);

    // And so does the rail. Everything tagged before the tablet died is on the
    // screen, per side, because the rail is drawn from the log rather than from
    // a counter this page kept — which is the whole reason a tally that
    // survives a restart is possible at all. The fixture’s half holds two
    // corners (one each), one foul and one card, and the goal is deliberately
    // absent: it belongs to the score above, not here.
    assert.deepEqual(rail(), {
        Foul: '1:0', Card: '1:0', Offside: '0:0',
        Corner: '1:1', 'Free kick': '0:0', 'Throw-in': '0:0', 'Goal kick': '0:0',
    });
    // The key says whose column is whose. Two columns of digits over "Us" and
    // "Them" would be a different match depending on which is which.
    assert.equal(text('tally-us'), 'Riverside High');
    assert.equal(text('tally-them'), 'Northgate');

    // And a player who has already been off is offered back, marked as such,
    // rather than being hidden or offered as though they were fresh.
    el('btn-sub').click();
    await settle();
    const back = live.document.querySelectorAll('#sub-on-list .pick')
        .find((p) => p.textContent.includes('Amir Vance'));
    assert.ok(back, 'a substituted player cannot come back on');
    assert.match(back.textContent, /been on/);
});

test('a lineup saved before kick-off survives a reload of the tablet', async () => {
    // Between the team sheet and the whistle is most of an hour on a Saturday,
    // and a tablet that has been closed and reopened in it is the ordinary
    // case rather than the unlucky one. The roster document survives that; the
    // picker's memory of who was tapped does not, and until `isStarter` had a
    // reader the saved eleven was safe in Firestore and off the screen — on a
    // page that tells the coach "you can change this later".
    const documents = fixture();
    const roster = (id, playerName, jerseyNumber, isStarter) => {
        documents[`teams/${TEAM_ID}/matches/match-2/roster/${id}`] = {
            playerName, jerseyNumber, isStarter, isActive: isStarter,
            stints: isStarter ? [{ inS: 0, outS: null }] : [],
            version: 0,
        };
    };
    roster('p-rae', 'Rae Nkemelu', 7, true);
    roster('p-sam', 'Sam Okonjo', 14, true);
    roster('p-amir', 'Amir Vance', 9, false);

    await openPage({
        html: 'live-tagging/index.html',
        entry: 'live-tagging/tagging.js',
        url: `http://localhost:5000/live-tagging/?team=${TEAM_ID}&match=match-2`,
        variant: 'saved-lineup',
        documents,
    });

    live.document.querySelectorAll('#match-cards .match-card')
        .find((card) => card.textContent.includes('Eastvale')).click();
    await settle();

    // A coach who is ready to start still lands where they always did. The
    // lineup is what is *behind* this screen, not in front of it.
    assert.match(activeView(), /view-kickoff/, 'a saved lineup did not resume');

    el('btn-back-setup').click();
    await settle();
    assert.match(activeView(), /view-setup/);
    assert.ok(shown('lineup-block'), 'going back landed somewhere else');
    assert.ok(!shown('match-picker'), 'the saved lineup was offered as a new one');
    assert.equal(text('starter-count'), '2', 'the saved eleven came back wrong');

    const pressed = live.document.querySelectorAll('#roster-list .pick')
        .filter((pick) => pick.getAttribute('aria-pressed') === 'true')
        .map((pick) => pick.textContent);
    assert.equal(pressed.length, 2, `${pressed.length} shown as starting`);
    assert.ok(pressed.some((name) => name.includes('Rae'))
        && pressed.some((name) => name.includes('Sam')),
        `the wrong players came back pressed: ${pressed.join(' / ')}`);

    // And the correction that was impossible before now saves. Every one of
    // these documents already exists at version 0, so this is an update under
    // an optimistic lock rather than a create — the write `firestore.rules`
    // accepts is the one that bumps the version, and the create-shaped write
    // this used to send would be refused.
    const pick = (name) => live.document.querySelectorAll('#roster-list .pick')
        .find((row) => row.textContent.includes(name));
    pick('Sam').click();
    pick('Amir').click();
    await settle();
    assert.equal(text('starter-count'), '2');

    el('btn-save-lineup').click();
    await settle();
    assert.match(activeView(), /view-kickoff/, 'the correction did not save');

    const lineup = stints('match-2');
    assert.deepEqual(lineup['Amir Vance'],
        { on: true, v: 1, stints: [{ inS: 0, outS: null }] });
    // Dropped, and dropped all the way: a player who no longer starts has no
    // stint at all, not one of zero length.
    assert.deepEqual(lineup['Sam Okonjo'], { on: false, v: 1, stints: [] });
    assert.equal(lineup['Rae Nkemelu'].v, 1, 'an untouched starter was left behind');

    const saved = (id) =>
        snapshotOf(`teams/${TEAM_ID}/matches/match-2/roster/${id}`).isStarter;
    assert.deepEqual([saved('p-rae'), saved('p-amir'), saved('p-sam')],
        [true, true, false], 'the corrected lineup is not what was picked');
});

test('the tablet keeps working when the server stops answering', async () => {
    // The most consequential bug this project has shipped, as an assertion.
    // Firestore makes a write durable the instant it is issued and resolves its
    // promise only on *server* acknowledgement — so six handlers that awaited
    // that promise before touching the screen did nothing at all at a field
    // with no signal. The sheet stayed open, the strip stayed stale, and the
    // remedy a person reaches for is to tap again.
    await openPage({
        html: 'live-tagging/index.html',
        entry: 'live-tagging/tagging.js',
        url: `http://localhost:5000/live-tagging/?team=${TEAM_ID}&match=${MATCH_ID}`,
        variant: 'offline',
        documents: (() => {
            const docs = fixture();
            docs[`teams/${TEAM_ID}/matches/${MATCH_ID}`].status = 'first_half';
            delete docs[`teams/${TEAM_ID}/matches/${MATCH_ID}/log/dev-a_000008`];
            return docs;
        })(),
    });

    live.document.querySelectorAll('#match-cards .match-card')
        .find((c) => c.textContent.includes('Northgate')).click();
    await settle();
    const before = entries(MATCH_ID).length;

    goOffline();

    // ---- a tag, with the signal gone
    live.document.querySelectorAll('.ev')
        .find((b) => /corner/i.test(b.textContent)).click();
    await settle();
    globalThis.window._tagger.onSideChosen('them');
    await settle();

    assert.ok(!el('overlay-event').classList.contains('open'),
        'the sheet stayed open with no signal — the tap looks ignored');
    assert.equal(entries(MATCH_ID).length, before + 1,
        'the tag never reached the local cache');
    assert.ok(queuedWrites() > 0, 'nothing was left waiting for the server');

    // ---- and a substitution, which is the one that corrupts minutes when a
    // tagger presses Confirm again because nothing appeared to happen.
    el('btn-sub').click();
    await settle();
    live.document.querySelectorAll('#sub-off-list .pick')
        .find((p) => p.textContent.includes('Rae')).click();
    live.document.querySelectorAll('#sub-on-list .pick')[0].click();
    await settle();
    el('btn-sub-confirm').click();
    await settle();

    assert.ok(!el('overlay-sub').classList.contains('open'),
        'the substitution sheet never closed with no signal');
    const off = stints(MATCH_ID)['Rae Nkemelu'];
    assert.equal(off.on, false, 'the substitution did not reach the local cache');

    // Pressing Confirm again must do nothing. It used to queue a second
    // substitution, closing and reopening a stint each time — which is the
    // arithmetic the minutes column is made of.
    const logged = entries(MATCH_ID).length;
    el('btn-sub-confirm').click();
    el('btn-sub-confirm').click();
    await settle();
    assert.equal(entries(MATCH_ID).length, logged,
        'pressing Confirm again queued another substitution');

    // ---- the signal comes back and everything settles with no duplicates
    await goOnline();
    await settle();
    assert.equal(queuedWrites(), 0);
    assert.equal(entries(MATCH_ID).length, logged);
    assert.deepEqual(
        stints(MATCH_ID)['Rae Nkemelu'].stints.filter((s) => s.outS != null).length, 1,
        'the stint was closed more than once',
    );
});

test('a refused undo leaves the roster the way the record has it', async () => {
    // `sendWrite`'s compensator exists for one case: the server said no, so
    // whatever the screen did optimistically has to come back off it. Undo
    // moves four things and the compensator used to restore two — the two that
    // are easy to see. The roster is not one of them, and the roster is what
    // the event sheet offers to attribute the next goal to.
    //
    // So: make a substitution that lands, then undo it against a server that
    // refuses. The record still holds the substitution. If the screen keeps the
    // undo, the next goal is offered to a player the record has on the bench.
    await openPage({
        html: 'live-tagging/index.html',
        entry: 'live-tagging/tagging.js',
        url: `http://localhost:5000/live-tagging/?team=${TEAM_ID}&match=${MATCH_ID}`,
        variant: 'refused-undo',
        documents: (() => {
            const docs = fixture();
            const match = docs[`teams/${TEAM_ID}/matches/${MATCH_ID}`];
            match.status = 'first_half';
            match.halfTimeClockS = null;
            delete docs[`teams/${TEAM_ID}/matches/${MATCH_ID}/log/dev-a_000008`];
            return docs;
        })(),
    });

    live.document.querySelectorAll('#match-cards .match-card')
        .find((c) => c.textContent.includes('Northgate')).click();
    await settle();
    const logged = entries(MATCH_ID).length;

    // Rae off, Amir on — the only two the fixture allows, and it puts them on
    // opposite sides of the sheet.
    el('btn-sub').click();
    await settle();
    live.document.querySelectorAll('#sub-off-list .pick')
        .find((p) => p.textContent.includes('Rae')).click();
    live.document.querySelectorAll('#sub-on-list .pick')
        .find((p) => p.textContent.includes('Amir')).click();
    await settle();
    el('btn-sub-confirm').click();
    await settle();

    assert.equal(entries(MATCH_ID).length, logged + 1, 'the substitution was not logged');
    assert.equal(stints(MATCH_ID)['Rae Nkemelu'].on, false, 'Rae did not come off');
    assert.equal(stints(MATCH_ID)['Amir Vance'].on, true, 'Amir did not come on');

    refuseWrites('permission denied');
    el('btn-undo').click();
    await settle();
    acceptWrites();

    // Nothing of the undo landed, which is the premise of the rest of this.
    assert.equal(entries(MATCH_ID).length, logged + 1,
        'the refused undo deleted the entry anyway');
    assert.equal(stints(MATCH_ID)['Rae Nkemelu'].on, false,
        'the refused undo put Rae back in the record');
    assert.equal(stints(MATCH_ID)['Amir Vance'].on, true,
        'the refused undo took Amir out of the record');

    // And the screen agrees with it. This is the assertion that failed before:
    // the roster was left reverted, so the goal sheet offered Rae — who the
    // record has on the bench — and not Amir, who is on the field.
    live.document.querySelectorAll('.ev')
        .find((b) => b.dataset.event === 'goal').click();
    await settle();
    globalThis.window._tagger.onSideChosen('us');
    await settle();

    const offered = live.document.querySelectorAll('#player-choices .pick')
        .map((p) => p.textContent).join(' / ');
    assert.ok(offered.includes('Amir'),
        `a goal cannot be given to the player who is on: ${offered}`);
    assert.ok(!offered.includes('Rae'),
        `a goal can be given to a player the record has on the bench: ${offered}`);
});

test('a refused period tap leaves the clock and the button where they were', async () => {
    // The other half of the same rule, on the control that is hardest to
    // recover from by hand. Half-time freezes the clock, relabels the period
    // and writes the reading the second half is anchored to; a compensator
    // that restores only the status leaves a screen saying the half is over
    // against a record that says it is still running.
    await openPage({
        html: 'live-tagging/index.html',
        entry: 'live-tagging/tagging.js',
        url: `http://localhost:5000/live-tagging/?team=${TEAM_ID}&match=${MATCH_ID}`,
        variant: 'refused-period',
        documents: (() => {
            const docs = fixture();
            const match = docs[`teams/${TEAM_ID}/matches/${MATCH_ID}`];
            match.status = 'first_half';
            match.halfTimeClockS = null;
            delete docs[`teams/${TEAM_ID}/matches/${MATCH_ID}/log/dev-a_000008`];
            return docs;
        })(),
    });

    live.document.querySelectorAll('#match-cards .match-card')
        .find((c) => c.textContent.includes('Northgate')).click();
    await settle();
    assert.equal(text('period-label'), '1st half');

    // ---- the tap the server refuses
    refuseWrites('permission denied');
    el('btn-period').click();
    await settle();
    acceptWrites();

    assert.equal(text('period-label'), '1st half',
        'a refused half-time left the screen in the break');
    assert.equal(text('btn-period'), 'Half-time',
        'a refused half-time left the button offering the second half');
    assert.equal(snapshotOf(`teams/${TEAM_ID}/matches/${MATCH_ID}`).status, 'first_half',
        'a refused half-time reached the record');

    // ---- and now the tap that lands, undone against a refusal
    el('btn-period').click();
    await settle();
    assert.equal(text('btn-period'), 'Start 2nd half', 'half-time did not take');

    refuseWrites('permission denied');
    el('btn-undo').click();
    await settle();
    acceptWrites();

    assert.equal(snapshotOf(`teams/${TEAM_ID}/matches/${MATCH_ID}`).status, 'halftime',
        'the refused undo restarted the half in the record');
    assert.equal(text('btn-period'), 'Start 2nd half',
        'the screen came out of the break the record still says it is in');
});

// ------------------------------------------------------- the absent cases
//
// Every page above renders a squad that exists. The bugs this repo has actually
// shipped were in the other direction — a match with no log reported as a match
// nobody played, a rail showing the previous subject — so the empty and the
// second-subject paths are worth as much as the full one.

// ------------------------------------------------------- the absent cases
//
// Every page above renders a squad that exists. The mistakes this repo has
// actually shipped were in the other direction — a match nobody tagged reported
// as a match nobody played, a squad of nought-minute starters — so the paths
// where the data is missing are worth at least as much as the path where it is
// all there.

test('a match nobody tagged says so, rather than reporting a nil-all half', async () => {
    await openPage({
        html: 'halftime/index.html',
        entry: 'halftime/halftime.js',
        url: `http://localhost:5000/halftime/?team=${TEAM_ID}&match=match-2`,
        variant: 'untagged',
    });

    assert.ok(shown('view-report'), 'the report never opened');
    assert.equal(text('ht-clock'), 'Nothing tagged yet');
    // The clock said so and the scoreline three inches above it said 0–0.
    assert.equal(text('ht-score-us'), '—');
    assert.equal(text('ht-score-them'), '—');
    assert.match(el('timeline').textContent, /Nothing tagged yet/);
    assert.match(el('minutes').textContent, /No lineup was saved/);
    assert.match(el('decisions').textContent, /Nothing needs a decision/);
});

test('a match nobody tagged has no score, on either page', async () => {
    // 0–0 in the largest type on the page, for a match nobody ran the tablet
    // for. Both pages did this; the half-time clock beneath it already said
    // "Nothing tagged yet" while the scoreline above contradicted it.
    await openPage({
        html: 'coach/index.html',
        entry: 'coach/coach.js',
        url: `http://localhost:5000/coach/?team=${TEAM_ID}`,
        variant: 'untagged-coach',
    });

    live.document.querySelectorAll('.title')
        .find((t) => t.textContent.includes('Eastvale'))
        ?.closest('div')
        ?.click();
    await settle();

    assert.equal(text('score-us'), '—');
    assert.equal(text('score-them'), '—');
    assert.equal(el('team-stats').textContent.trim(), '',
        'a match nobody tagged still reported counts');
    assert.match(text('team-untagged'), /Nobody ran the tablet/);
});

test('the coach report and the half-time page agree, figure for figure', async () => {
    // The drift this consolidation was for. Two hand-written lists described
    // one tag log, and the three-minute half-time read carried figures the full
    // post-match report did not have at all.
    const readTallies = () => Object.fromEntries(
        live.document.querySelectorAll('.tally').map((row) => [
            row.querySelector('.t-label')?.textContent,
            `${row.querySelector('.t-us')?.textContent}/${row.querySelector('.t-them')?.textContent}`,
        ]),
    );

    await openPage({
        html: 'halftime/index.html',
        entry: 'halftime/halftime.js',
        url: `http://localhost:5000/halftime/?team=${TEAM_ID}&match=${MATCH_ID}`,
        variant: 'agree-ht',
    });
    const atHalfTime = readTallies();
    assert.ok(Object.keys(atHalfTime).length, 'the half-time page drew no tallies');

    await openPage({
        html: 'coach/index.html',
        entry: 'coach/coach.js',
        url: `http://localhost:5000/coach/?team=${TEAM_ID}`,
        variant: 'agree-coach',
    });
    live.document.querySelectorAll('.title')
        .find((t) => t.textContent.includes('Northgate'))
        ?.closest('div')
        ?.click();
    await settle();
    const inTheReport = readTallies();

    // Not equality: the report is a superset on purpose — it keeps the goals
    // row and the rows neither side registered, both of which the touchline
    // page drops for a reader who is standing up. What it may never be is
    // *missing* something the shorter page found room for.
    for (const [label, value] of Object.entries(atHalfTime)) {
        assert.ok(label in inTheReport,
            `the half-time page shows "${label}" and the full report does not`);
        assert.equal(inTheReport[label], value, `"${label}" disagrees between the two`);
    }
    assert.ok('Goals' in inTheReport, 'the report dropped its own goals row');
});

test('a squad with nobody in it is an empty squad, not a squad of zeroes', async () => {
    await openPage({
        html: 'coach/index.html',
        entry: 'coach/coach.js',
        url: `http://localhost:5000/coach/?team=${TEAM_ID}`,
        variant: 'bare',
        documents: {
            [`users/${COACH.uid}`]: { teamIds: [TEAM_ID] },
            [`teams/${TEAM_ID}`]: {
                name: 'Riverside High', coachUids: [COACH.uid], taggerUids: [],
                archived: false, createdBy: COACH.uid,
            },
        },
    });

    assert.ok(!shown('loading'), 'the spinner is still up on an empty squad');
    assert.doesNotMatch(live.document.body.textContent, /NaN|undefined|Infinity/);
});

test('a student who did not get on is told so in a sentence', async () => {
    // The lede on a student's own report, end to end. It read "Lost. You
    // played an unused substitute." — on the page of the one reader most
    // likely to go over it twice.
    const documents = fixture();
    documents[`teams/${TEAM_ID}/matches/match-00/playerReports/p-rae`] = {
        published: true, linkedUid: STUDENT.uid, playerName: 'Rae Nkemelu',
        jerseyNumber: 7, minutesPlayed: 0, minutesKnown: true, goals: 0,
        assists: 0, yellowCards: 0, redCards: 0, fouls: 0, stints: [],
        matchDate: '2026-07-31', opponentName: 'Southbank',
        teamName: 'Riverside High', scoreUs: 0, scoreThem: 3, teamCounts: null,
        timeline: [{ type: 'kickoff_1st', clockS: 0 }], matchId: 'match-00', videoUrl: null, videoOffsetS: 0,
        secondHalfVideoS: null, halfTimeClockS: null, cvTouches: null,
    };

    await openPage({
        html: 'player/index.html',
        entry: 'player/player.js',
        url: 'http://localhost:5000/player/',
        user: STUDENT,
        variant: 'bench',
        documents,
    });

    live.document.querySelectorAll('#match-list .match-row')
        .find((r) => r.textContent.includes('Southbank'))
        .click();
    await settle();

    assert.equal(text('md-line'), 'Lost. You did not get on.');
});

test('a student whose season has not started is not shown somebody else\'s', async () => {
    await openPage({
        html: 'player/index.html',
        entry: 'player/player.js',
        url: 'http://localhost:5000/player/',
        user: STUDENT,
        variant: 'nothing',
        documents: {
            [`users/${STUDENT.uid}`]: {
                teamIds: [],
                lastPlayerRef: { teamId: TEAM_ID, playerId: 'p-rae' },
            },
            [`teams/${TEAM_ID}/players/p-rae`]: {
                name: 'Rae Nkemelu', jerseyNumber: 7, position: 'midfield',
                linkedUid: STUDENT.uid, active: true, emailLower: STUDENT.email,
            },
        },
    });

    assert.ok(!shown('loading'));
    const body = live.document.body.textContent;
    assert.doesNotMatch(body, /NaN|undefined|Infinity/);
    assert.doesNotMatch(body, /Amir Vance/, "another player's season is on screen");
});


test('where each player played is drawn from the coach\'s own mapping', async () => {
    // The whole path in one go: a track's occupancy grid, merged over that
    // player's figures, oriented by the attacking end, turned into metres up
    // the pitch and drawn as a bar. Every step of it existed as a tested pure
    // function before this test and none of it had ever run against a page.
    //
    // Two rows, not six: four of the six figures are nobody yet, and a bar
    // under no name is a bar a coach cannot act on.
    await openPage({
        html: 'coach/index.html',
        entry: 'coach/coach.js',
        url: `http://localhost:5000/coach/?team=${TEAM_ID}`,
        variant: 'shape',
        documents: await filmed(),
    });
    live.document.querySelectorAll('.title')
        .find((t) => t.textContent.includes('Northgate'))
        ?.closest('div')
        ?.click();
    await settle();

    assert.ok(shown('cv-shape-block'), 'the shape block did not come up');
    const rows = live.document.querySelectorAll('.shape-row');
    assert.equal(rows.length, 2, 'a bar was drawn for a figure nobody has named');

    const names = rows.map((r) => r.querySelector('.shape-name').textContent);
    assert.deepEqual(names, ['Rae Nkemelu', 'Amir Vance'],
        'the bars are not in order of how far up the pitch they averaged');

    // The figure beside the bar, and the bar itself, have to be the same
    // claim — a percentage width computed from one number and a caption from
    // another is exactly how these two drift apart.
    const metres = rows.map((r) => Number(r.querySelector('.shape-value').textContent.replace(' m', '')));
    assert.ok(metres[0] > 0 && metres[1] > metres[0],
        `the forward did not average further up than the midfielder: ${metres}`);
    const widths = rows.map((r) => Number.parseFloat(r.querySelector('.shape-fill').style.width));
    assert.ok(Math.abs(widths[0] - (metres[0] / 105) * 100) < 1.2,
        `the bar and the number disagree: ${widths[0]}% vs ${metres[0]} m`);

    for (const row of rows) {
        assert.match(row.querySelector('.shape-sub').textContent, /min tracked/,
            'a bar was drawn without saying how much of the match it covers');
    }

    // A fixture built so the two mapped figures sit in the lines they were
    // picked in. No remark is the right answer here, and the block still has
    // to say that out loud rather than leave an empty list looking broken.
    assert.equal(live.document.querySelectorAll('.shape-remarks li').length, 0);
    assert.match(text('cv-shape-note'), /which is the usual answer/);
    assert.match(text('cv-shape-note'), /Sides are not checked/);
});

test('the sample preview shows a whole team of bars, not two', async () => {
    // The other reader of this block: a coach with no footage at all, deciding
    // whether any of this is worth filming a match for.
    await openPage({
        html: 'coach/index.html',
        entry: 'coach/coach.js',
        url: `http://localhost:5000/coach/?team=${TEAM_ID}`,
        variant: 'shape-sample',
    });
    live.document.querySelectorAll('.title')
        .find((t) => t.textContent.includes('Northgate'))
        ?.closest('div')
        ?.click();
    await settle();

    assert.ok(!shown('cv-shape-block'), 'a match with no video drew position bars');
    el('btn-cv-sample').click();
    await settle();

    assert.ok(shown('cv-shape-block'), 'the preview did not bring the block up');
    const rows = live.document.querySelectorAll('.shape-row');
    assert.equal(rows.length, 11, 'the sample team is not eleven players');
    assert.ok(el('cv-shape-rows').className.includes('is-sample-plot'),
        'invented bars are not marked as invented');

    // Grouped by line, and the keeper's group is one of them — a goalkeeper is
    // never judged out of position and is still somebody a coach looks for.
    const lines = live.document.querySelectorAll('.shape-line').map((h) => h.textContent);
    assert.ok(lines.length >= 3, `the bars were not grouped by line: ${lines}`);

    el('btn-cv-sample').click();
    await settle();
    assert.ok(!shown('cv-shape-block'), 'the bars stayed up after the sample was hidden');
});

// ------------------------------------------------ the figures list is the coach's own team
//
// What a coach sees on "Who the video tracked": only their own shirts, a question when
// nobody has said which those are, the other team behind one line, and how much of their
// team is matched. The counts are one half of a real game's, for both kinds of report.

const MAPPING_PATH = `teams/${TEAM_ID}/matches/${MATCH_ID}/cvMapping/players`;
const OURS_PATH = `teams/${TEAM_ID}/matches/${MATCH_ID}/cvMapping/ours`;

/** Open the filmed match with these figures, the way a coach opens it. */
async function openFigures(kind, options = {}, variant = 'figures') {
    const figures = typeof kind === 'string' ? figuresOf(kind) : kind;
    await openPage({
        html: 'coach/index.html',
        entry: 'coach/coach.js',
        url: `http://localhost:5000/coach/?team=${TEAM_ID}`,
        variant: `${variant}-${Math.random().toString(36).slice(2)}`,
        documents: withFigures(await filmed(), { ...figures, ...options }),
    });
    live.document.querySelectorAll('.title')
        .find((t) => t.textContent.includes('Northgate'))
        ?.closest('div')
        ?.click();
    await settle();
    return figures;
}

const listedRows = () => el('cv-clusters').querySelectorAll('.cluster-row');
const rowTitles = () => listedRows().map((r) => r.querySelector('.title').textContent);
const othersToggle = () => el('cv-clusters-others').querySelector('.others-toggle');
// The two choices come in the order team a, team b.
const choiceFor = (team) => el('cv-own-team').querySelectorAll('.own-team-choice')[team === 'team_a' ? 0 : 1];

test('nobody has said which shirts are theirs: the page asks first and lists no one', async () => {
    const { clusters } = await openFigures('today');

    assert.equal(clusters.length, 375);
    assert.match(text('cv-own-team'), /Which shirts are yours\?/);
    assert.ok(choiceFor('team_a') && choiceFor('team_b'), 'a side has no button');
    assert.match(choiceFor('team_a').textContent, /These are my shirts/);
    assert.match(choiceFor('team_a').textContent, /174 figures like this/);
    assert.match(choiceFor('team_b').textContent, /182 figures like this/);
    assert.equal(listedRows().length, 0, 'both teams were listed before the question was answered');
    assert.equal(listedRows().length + el('cv-clusters-others').querySelectorAll('.cluster-row').length, 0);
    assert.match(text('cv-clusters-note'), /Say which shirts are yours first/);
});

test('the answer shows only that team, is saved beside the matches, and survives a reload', async () => {
    const figures = await openFigures('today');
    const before = snapshotOf(MAPPING_PATH);

    choiceFor('team_b').click();
    await settle();

    // Before: all 375 rows. After: this team's 182, longest first.
    assert.equal(listedRows().length, 182);
    assert.equal(rowTitles()[0], `Figure ${figures.clusters.find((c) => c.team === 'team_b').cluster_id + 1}`);
    assert.match(text('cv-own-team'), /^Showing your shirts only: 182 figures\./);
    assert.ok(!/worked this out/.test(text('cv-own-team')));
    assert.ok(listedRows().every((r) => /your shirts/.test(r.querySelector('.sub').textContent)));
    assert.equal(text('cv-save-state'), 'Saved');

    // Saved where the rules already allow, and the matches themselves untouched.
    assert.equal(snapshotOf(OURS_PATH).byCluster.team, 'team_b');
    assert.deepEqual(snapshotOf(MAPPING_PATH), before);

    // The other team and the unclear figures: one line, how many, and why.
    assert.equal(othersToggle().textContent, 'Show 193 figures not in your shirts');
    assert.equal(othersToggle().getAttribute('aria-expanded'), 'false');
    assert.match(text('cv-clusters-others'), /174 figures in the other team’s shirts and 19 figures the video could not place\./);
    assert.match(text('cv-clusters-others'), /look here if one of your players seems to be missing/);
    assert.equal(el('cv-clusters-others').querySelectorAll('.cluster-row').length, 0);

    othersToggle().click();
    await settle();
    assert.equal(el('cv-clusters-others').querySelectorAll('.cluster-row').length, 193);
    assert.equal(othersToggle().textContent, 'Hide 193 figures not in your shirts');
    assert.ok(el('cv-clusters-others').querySelectorAll('.cluster-row')
        .every((r) => !/your shirts/.test(r.querySelector('.sub').textContent)
            || /other team’s shirts/.test(r.querySelector('.sub').textContent)));

    // A reload: the page opens again from what was saved, and does not ask.
    await openFigures(figuresOf('today'), { ours: snapshotOf(OURS_PATH).byCluster.team }, 'reload');
    assert.equal(el('cv-own-team').querySelector('.own-team-choice'), null, 'it asked a second time');
    assert.equal(listedRows().length, 182);
});

test('the people step\'s report: 42 of 86 listed, none unclear', async () => {
    await openFigures('joined', { ours: 'team_a' });

    assert.equal(listedRows().length, 44);
    assert.equal(othersToggle().textContent, 'Show 42 figures not in your shirts');
    assert.match(text('cv-clusters-others'), /^Show 42 figures not in your shirts42 figures in the other team’s shirts\./);
    assert.ok(!/could not place/.test(text('cv-clusters-others')), 'said there were unclear ones');
});

test('matches that agree say which shirts are yours, and the coach can still change it', async () => {
    const { clusters } = figuresOf('joined');
    const own = clusters.filter((c) => c.team === 'team_b').slice(0, 4);
    const mapping = Object.fromEntries(own.map((c) => [String(c.cluster_id), 'p-rae']));
    await openFigures('joined', { mapping });

    assert.equal(el('cv-own-team').querySelector('.own-team-choice'), null, 'asked when it could tell');
    assert.match(text('cv-own-team'), /We are guessing these are your shirts, because most of the players you have matched are in them\./);
    assert.equal(listedRows().length, 42);
    assert.equal(snapshotOf(OURS_PATH), null, 'an inferred answer was written down');

    // One tap on "Wrong" shows the other shirts and says so as the coach's answer.
    el('cv-own-team').querySelector('.own-team-switch').click();
    await settle();
    assert.equal(snapshotOf(OURS_PATH).byCluster.team, 'team_a');
    assert.ok(!/guessing/.test(text('cv-own-team')), 'still guessing after the coach answered');
    assert.equal(listedRows().length, 44 + own.length);
    await openFigures('joined', { mapping });
    assert.ok(el('cv-own-team').querySelector('.own-team-switch'), 'no way to switch a guess');

    // Wrong? One tap opens the question again, with the current answer marked.
    el('cv-own-team').querySelector('.own-team-change').click();
    await settle();
    assert.match(text('cv-own-team'), /Which shirts are yours\?/);
    assert.match(choiceFor('team_b').textContent, /chosen now/);
    assert.equal(listedRows().length, 42, 'the list went away while the answer was being changed');

    choiceFor('team_a').click();
    await settle();
    assert.equal(listedRows().length, 44 + own.length, 'the matched figures of the other shirts were hidden');
    assert.equal(snapshotOf(OURS_PATH).byCluster.team, 'team_a');
});

test('a run that was told which shirts are ours says so: no question, no guess, no change to links', async () => {
    const { clusters } = figuresOf('joined');
    // The coach's links sit on team_b, but the run says team_a is ours and nothing was saved.
    const link = clusters.filter((c) => c.team === 'team_b').slice(0, 4);
    const mapping = Object.fromEntries(link.map((c) => [String(c.cluster_id), 'p-rae']));
    await openFigures('joined', { reported: 'team_a', mapping });

    assert.equal(el('cv-own-team').querySelector('.own-team-choice'), null, 'asked when it was told');
    assert.ok(!/guessing/.test(text('cv-own-team')), 'called a told answer a guess');
    assert.equal(el('cv-own-team').querySelector('.own-team-switch'), null);
    assert.equal(listedRows().length, 44 + link.length, 'team_a plus the matched figures of team_b');
    assert.equal(snapshotOf(OURS_PATH), null, 'the report\'s word was written down as the coach\'s');

    // The coach's own saved answer still comes first.
    await openFigures('joined', { reported: 'team_a', ours: 'team_b' });
    assert.equal(listedRows().length, 42);
});

test('a figure already matched stays on the list even in the other team\'s shirts', async () => {
    const { clusters } = figuresOf('today');
    const theirs = clusters.filter((c) => c.team === 'team_b').slice(0, 2);
    const unclear = clusters.find((c) => c.team === 'unknown');
    const mapping = {
        [String(theirs[0].cluster_id)]: 'p-rae',
        [String(theirs[1].cluster_id)]: 'p-amir',
        [String(unclear.cluster_id)]: 'p-sam',
    };
    await openFigures('today', { ours: 'team_a', mapping });

    assert.equal(listedRows().length, 174 + 3);
    const titles = rowTitles();
    for (const c of [...theirs, unclear]) assert.ok(titles.includes(`Figure ${c.cluster_id + 1}`));
    assert.equal(othersToggle().textContent, 'Show 198 figures not in your shirts');
    const words = listedRows()
        .filter((r) => !/your shirts/.test(r.querySelector('.sub').textContent))
        .map((r) => r.querySelector('.sub').textContent.split(' · ')[0]);
    assert.deepEqual(words.sort(), ['kit unclear', 'other team’s shirts', 'other team’s shirts']);
});

test('a report with no team information lists everyone and asks nothing', async () => {
    const figures = figuresOf('joined');
    const noTeam = {
        clusters: figures.clusters.map(({ team, ...rest }) => rest),
        tracks: figures.tracks.map(({ team, ...rest }) => rest),
    };
    await openFigures(noTeam, {}, 'noteam');
    assert.equal(listedRows().length, 86);
    assert.equal(text('cv-own-team'), '');
    assert.equal(el('cv-clusters-others').children.length, 0);
    assert.match(text('cv-clusters-note'), /^The video tracked 86 figures and cannot tell who is who/);
    assert.ok(listedRows().every((r) => /kit unclear/.test(r.querySelector('.sub').textContent)));

    // Unclear for every figure is the same: nothing to tell apart.
    const unknown = {
        clusters: figures.clusters.map((c) => ({ ...c, team: 'unknown' })),
        tracks: figures.tracks,
    };
    await openFigures(unknown, { ours: 'team_a' }, 'unknown');
    assert.equal(listedRows().length, 86, 'a saved answer hid figures of a report with no teams');
    assert.equal(text('cv-own-team'), '');
});

// The goal block: the count first (a number and a bar), then at most three short sentences.
const goalText = () => text('cv-link-goal');
const noteText = () => text('cv-clusters-note');
const chipTexts = () => el('cv-link-minutes').querySelectorAll('.link-minute').map((n) => n.textContent);
const sentences = (s) => s.split(/(?<=[.!?])\s+/).filter(Boolean);

/** The joined half and a copy of it as the second half (ids +1000, video 3000 s on). */
function twoHalves() {
    const joined = figuresOf('joined');
    // Each half's figures end with the half (the fixture's other-team figures run on past it).
    const half = {
        ...joined,
        clusters: joined.clusters.map((c) => ({
            ...c, first_seen_s: Math.min(c.first_seen_s, 2300), last_seen_s: Math.min(c.last_seen_s, 2400),
        })),
    };
    const later = (c) => ({ ...c, cluster_id: c.cluster_id + 1000, track_ids: [c.track_ids[0] + 5000] });
    return {
        clusters: [...half.clusters, ...half.clusters.map((c) => ({
            ...later(c), first_seen_s: c.first_seen_s + 3000, last_seen_s: c.last_seen_s + 3000,
        }))],
        tracks: [...half.tracks, ...half.tracks.map(later)],
    };
}

// A report of the first 45 minutes with the second-half kick-off saved: the lineup says who played it.
const HALF_ONE = {
    matchFields: { secondHalfVideoS: 3300, halfTimeClockS: 2700 },
    summary: { halves: undefined, window: { start_s: 0, end_s: 2700 }, durationS: 2700 },
};

test('the progress is a count first, then one note of three sentences or fewer', async () => {
    const figures = figuresOf('joined');
    const own = figures.clusters.filter((c) => c.team === 'team_a');
    const squad = squadDocs(12, 11);
    // Five figures, all of one player: five links but one player of the eleven who played.
    const five = Object.fromEntries(own.slice(0, 5).map((c) => [String(c.cluster_id), 'p0']));
    await openFigures(figures, { ours: 'team_a', mapping: five, squad, ...HALF_ONE }, 'progress-few');

    assert.equal(goalText(), '1 of 11 players who played are linked');
    assert.equal(el('cv-link-goal').querySelector('[role=progressbar]').getAttribute('aria-valuenow'), '1');
    assert.equal(noteText(),
        'Link each of your players to the longest figure you can tell is them. '
        + 'More links to the same player are optional. '
        + 'Publish the reports again to send these numbers to the players.');
    // The count sits above the note, and the note above the chips.
    const block = el('cv-link-goal').parentNode.children;
    const order = (id) => block.indexOf(el(id));
    assert.ok(order('cv-link-goal') < order('cv-clusters-note') && order('cv-clusters-note') < order('cv-link-minutes'));
    assert.ok(sentences(noteText()).length <= 3);
    assert.ok(!/80%|plenty|covering/.test(noteText()), 'the old goal is still there');
    assert.equal(el('cv-clusters').querySelector('.cluster-enough'), null, 'the 80% line is still drawn');
    // The five figures overlap in time: the chip counts what they cover together, not their sum.
    const minutes = (ids) => Math.round(coveredMinutes(ids.map((c) => ({
        minutes: c.minutes_tracked, startS: c.first_seen_s, endS: c.last_seen_s,
    }))));
    // Out of the length of the half the report holds (durationS 2700 s).
    assert.deepEqual(chipTexts(), [`Sam Alder · ${minutes(own.slice(0, 5))} of 45 min`]);
    assert.ok(minutes(own.slice(0, 5)) <= 40, 'a player cannot be followed for longer than the half');
    // Figures of one player on screen together: the one plain sentence, under the chips.
    assert.match(text('cv-link-minutes'), /Sam Alder: Two of this player.s figures were on screen at the same time, so one of them may be someone else\./);

    // The row under a figure says the same thing the chip does: that time counts once.
    assert.match(text('cv-clusters'), /so one of them may be somebody else\. You can keep both: their minutes count that time once\./);
    assert.ok(!/twice/.test(text('cv-clusters')));

    // One link each for the eleven: every player has one.
    const eleven = Object.fromEntries(own.slice(0, 11).map((c, i) => [String(c.cluster_id), `p${i}`]));
    await openFigures(figures, { ours: 'team_a', mapping: eleven, squad, ...HALF_ONE }, 'progress-all');
    assert.equal(goalText(), '11 of 11 players who played are linked');
    assert.equal(noteText(),
        'Every player has a link. More links to the same player are optional. '
        + 'Publish the reports again to send these numbers to the players.');
    assert.equal(chipTexts().length, 11);

    // Ten of the eleven, and a twelfth who did not play: not every player, and not 11 of 11.
    const ten = Object.fromEntries(own.slice(0, 11).map((c, i) => [String(c.cluster_id), i < 10 ? `p${i}` : 'p11']));
    await openFigures(figures, { ours: 'team_a', mapping: ten, squad, ...HALF_ONE }, 'progress-ten');
    assert.equal(goalText(), '10 of 11 players who played are linked');
    assert.ok(!/Every player/.test(noteText()));

    // A link to a player no longer on the roster, and one on the other team's figure: neither counts.
    const theirs = figures.clusters.filter((c) => c.team === 'team_b');
    const stray = {
        ...Object.fromEntries(own.slice(0, 3).map((c, i) => [String(c.cluster_id), `p${i}`])),
        [String(own[3].cluster_id)]: 'p-removed', [String(theirs[0].cluster_id)]: 'p5',
    };
    await openFigures(figures, { ours: 'team_a', mapping: stray, squad, ...HALF_ONE }, 'progress-stray');
    assert.equal(goalText(), '3 of 11 players who played are linked');
    assert.equal(chipTexts().length, 3);
    assert.ok(chipTexts().every((c) => !/A player/.test(c)), chipTexts().join('|'));

    // No lineup set (nobody has a stint): the plain number, no bar, and the eleven to start with.
    await openFigures(figures, { ours: 'team_a', mapping: five, squad: squadDocs(12, 0) }, 'progress-side');
    assert.equal(goalText(), '1 player linked');
    assert.equal(el('cv-link-goal').querySelector('[role=progressbar]'), null);
    assert.equal(noteText(),
        'No lineup is set, so start with the 11 who started. More links to the same player are optional. '
        + 'Publish the reports again to send these numbers to the players.');
    // One player in the lineup is no lineup either, and the page says why in a few words.
    await openFigures(figures, { ours: 'team_a', mapping: five, squad: squadDocs(12, 1) }, 'progress-one');
    assert.equal(goalText(), '1 player linked');
    assert.match(noteText(), /^The lineup lists only 1 player, too few for a side, so start with the 11 who started\./);
    assert.ok(!/every player/i.test(noteText()));

    // Nothing linked yet: 0 of 11, no minutes list, and nothing promises minutes "below".
    await openFigures(figures, { ours: 'team_a', mapping: {}, squad, ...HALF_ONE }, 'progress-none');
    assert.equal(goalText(), '0 of 11 players who played are linked');
    assert.equal(noteText(),
        'Link each of your players to the longest figure you can tell is them. '
        + 'More links to the same player are optional. A figure left unmatched is simply not counted.');
    assert.ok(!/minutes are shown|shown below/.test(noteText()));
    assert.equal(chipTexts().length, 0);
});

test('a whole game counts each half, and says why in a few words', async () => {
    const game = twoHalves();
    const own = game.clusters.filter((c) => c.team === 'team_a');
    const firstHalf = own.filter((c) => c.cluster_id < 1000);
    const secondHalf = own.filter((c) => c.cluster_id >= 1000);
    const squad = squadDocs(12, 11);
    // The report says where its halves are (a merged report): no kick-off is saved on the match.
    const summary = {
        halves: [{ start_s: 0, end_s: 2400 }, { start_s: 3000, end_s: 5400 }],
        window: { start_s: 0, end_s: 5400 }, durationS: 4800,
    };
    const matchFields = { secondHalfVideoS: 3000 };
    // Eleven players linked in the first half only: not done, the second half has none.
    const first = Object.fromEntries(firstHalf.slice(0, 11).map((c, i) => [String(c.cluster_id), `p${i}`]));
    await openFigures(game, { ours: 'team_a', mapping: first, squad, matchFields, summary }, 'halves-one');
    assert.equal(goalText(), 'First half 11 of 11 players who played are linkedSecond half 0 of 11 players who played are linked');
    assert.equal(noteText(),
        'A figure ends at half-time, so link each player once in each half they played. '
        + 'More links to the same player are optional. Publish the reports again to send these numbers to the players.');
    assert.equal(el('cv-link-goal').querySelectorAll('[role=progressbar]').length, 2);

    // A link in each half for all eleven: every player has a link in each half they played.
    const both = {
        ...first,
        ...Object.fromEntries(secondHalf.slice(0, 11).map((c, i) => [String(c.cluster_id), `p${i}`])),
    };
    await openFigures(game, { ours: 'team_a', mapping: both, squad, matchFields, summary }, 'halves-both');
    assert.equal(goalText(), 'First half 11 of 11 players who played are linkedSecond half 11 of 11 players who played are linked');
    assert.match(noteText(), /^Every player has a link in each half they played\. More links/);
    // The figures are listed under their half, each half's in the order they came; no extra tap.
    const heads = () => el('cv-clusters').querySelectorAll('.link-half-head').map((n) => n.textContent);
    assert.deepEqual(heads(), ['First half', 'Second half']);
    const order = el('cv-clusters').children.map((n) => (
        n.classList.contains('link-half-head') ? n.textContent
            : Number(n.querySelector('.title').textContent.replace('Figure ', '')) > 1000 ? 'second' : 'first'
    ));
    assert.deepEqual([...new Set(order)], ['First half', 'first', 'Second half', 'second']);
    assert.equal(order.indexOf('Second half'), order.lastIndexOf('first') + 1, 'a first-half row sits in the second half');
    const firstRows = order.slice(1, order.indexOf('Second half'));
    assert.equal(firstRows.length, firstHalf.length, 'every first-half figure of ours is listed once');
    assert.equal(order.length - firstRows.length - 2, secondHalf.length);
    // Chips say what they are out of: 4800 s of footage is 80 minutes.
    assert.ok(chipTexts().length && chipTexts().every((c) => / · \d+ of 80 min$/.test(c)), chipTexts().join('|'));

    // An old report (no halves) and no kick-off saved: the window and the gap between the figures
    // still show the break, so the first-half links are not "every player".
    const old = { window: summary.window, durationS: summary.durationS };
    await openFigures(game, { ours: 'team_a', mapping: first, squad, summary: { ...old, halves: undefined } }, 'halves-old');
    // The halves are found, the totals are not (no kick-off to place the stints): counts only.
    assert.equal(goalText(), 'First half 11 players linkedSecond half 0 players linked');
    assert.match(noteText(), /^Each half needs its own links\. /);
    assert.ok(!/Every player/.test(noteText()), noteText());
    // A gap the report cannot place and no kick-off: the plain number and "Each half needs its own links".
    await openFigures(game, { ours: 'team_a', mapping: first, squad, summary: { halves: undefined, window: {}, durationS: null } }, 'halves-blind');
    assert.equal(goalText(), '11 players linked');
    assert.equal(noteText(),
        'Each half needs its own links. Save when the second half kicks off under Video link (Match video) and this page '
        + 'can show when everyone is done. Publish the reports again to send these numbers to the players.');
    // The tablet never tagged half-time: saving the kick-off would change nothing, so no task and no promise.
    await openFigures(game, {
        ours: 'team_a', mapping: first, squad, matchFields: { halfTimeClockS: null },
        summary: { halves: undefined, window: {}, durationS: null },
    }, 'halves-blind-notag');
    assert.equal(noteText(),
        'Link each player once for each half they played. More links to the same player are optional. '
        + 'Publish the reports again to send these numbers to the players.');
    // The place the line points to exists on this page: the "Match video" block, rail tab "Video link".
    const html = readFileSync(new URL('../coach/index.html', import.meta.url), 'utf8');
    assert.match(html, /data-rail="Video link">\s*<h3>Match video<\/h3>/);
    assert.match(html, /id="input-second-half"/);

    // A report of one half shows a single count.
    await openFigures(figuresOf('joined'), { ours: 'team_a', mapping: {}, squad, matchFields, summary: { halves: undefined, window: { start_s: 0, end_s: 2400 }, durationS: 2400 } }, 'halves-single');
    assert.equal(goalText(), '0 of 11 players who played are linked');
    assert.deepEqual(el('cv-clusters').querySelectorAll('.link-half-head'), [], 'a one-half match got half headings');
    // The same half with no clock to place it: nothing says who played, so no target (not "0 of 11").
    await openFigures(figuresOf('joined'), {
        ours: 'team_a', mapping: {}, squad, matchFields: { secondHalfVideoS: null, halfTimeClockS: null },
        summary: { halves: undefined, window: { start_s: 0, end_s: 2400 }, durationS: 2400 },
    }, 'halves-single-noclock');
    assert.equal(goalText(), '0 players linked');
    assert.equal(el('cv-link-goal').querySelector('[role=progressbar]'), null);
    assert.equal(noteText(),
        'Link each player who played once. More links to the same player are optional. '
        + 'A figure left unmatched is simply not counted.');
    // The report holds no length: the chips say the minutes and nothing about what they are out of.
    await openFigures(figuresOf('joined'), {
        ours: 'team_a', mapping: Object.fromEntries(figuresOf('joined').clusters.filter((c) => c.team === 'team_a').slice(0, 3).map((c, i) => [String(c.cluster_id), `p${i}`])),
        squad, matchFields, summary: { halves: undefined, window: {}, durationS: null },
    }, 'halves-nolength');
    assert.ok(chipTexts().length && chipTexts().every((c) => / · \d+ min$/.test(c)), chipTexts().join('|'));
    // A one-half match is never asked for a second-half kick-off, tablet tag or not.
    await openFigures(figuresOf('joined'), {
        ours: 'team_a', mapping: {}, squad, matchFields: { secondHalfVideoS: null, halfTimeClockS: 2400 },
        summary: { halves: undefined, window: { start_s: 0, end_s: 2400 }, durationS: 2400 },
    }, 'halves-single-tagged');
    assert.ok(!/kicks off|kick-off/.test(noteText()), noteText());
});

test('linking rows: minutes followed, and with no kick-off saved the half and the time into it', async () => {
    const game = twoHalves();
    const squad = squadDocs(12, 11);
    const summary = {
        halves: [{ start_s: 0, end_s: 2400 }, { start_s: 3000, end_s: 5400 }],
        window: { start_s: 0, end_s: 5400 }, durationS: 4800,
    };
    const matchFields = { videoOffsetS: 0, secondHalfVideoS: null, halfTimeClockS: null };
    await openFigures(game, { ours: 'team_a', mapping: {}, squad, matchFields, summary }, 'rows-nokick');

    const rows = listedRows();
    const idOf = (r) => Number(r.querySelector('.title').textContent.replace('Figure ', '')) - 1;
    const second = rows.filter((r) => idOf(r) >= 1000);
    const first = rows.filter((r) => idOf(r) < 1000);
    assert.ok(first.length && second.length);
    for (const r of second) {
        assert.match(r.querySelector('.sub').textContent, / · 2nd half, \d\d:\d\d–\d\d:\d\d in$/);
    }
    for (const r of first) {
        assert.match(r.querySelector('.sub').textContent, / · \d\d:\d\d–\d\d:\d\d$/);
    }
    // Minutes, from the same track rows as the chips and totals; no frame counts, no fragments.
    for (const r of rows) {
        const c = game.clusters.find((x) => x.cluster_id === idOf(r));
        const t = game.tracks.find((x) => x.cluster_id === idOf(r));
        const want = t.minutes_tracked < 1 ? '<1' : String(Math.round(t.minutes_tracked));
        assert.equal(r.querySelector('.figures').textContent, `${want}min followed`, `figure ${c.cluster_id}`);
        assert.ok(!/fragment|frames/i.test(r.textContent), r.textContent);
    }

    // The same game with the kick-off saved: minutes of the match, as before.
    await openFigures(game, {
        ours: 'team_a', mapping: {}, squad, summary,
        matchFields: { videoOffsetS: 0, secondHalfVideoS: 3000, halfTimeClockS: 2400 },
    }, 'rows-kick');
    assert.ok(listedRows().every((r) => !/half,/.test(r.querySelector('.sub').textContent)));

    // An old report whose figures have no track rows: the frames and the rate give the time.
    await openFigures({ ...game, tracks: [] }, { ours: 'team_a', mapping: {}, squad, matchFields, summary }, 'rows-notracks');
    // ... but the frames seen and the report's frame rate still say it (30 a second here).
    assert.ok(listedRows().every((r) => {
        const frames = game.clusters.find((c) => c.cluster_id === idOf(r)).sightings;
        const minutes = frames / 30 / 60;
        return r.querySelector('.figures').textContent
            === `${minutes < 1 ? '<1' : Math.round(minutes)}min followed`;
    }));
    // ... and with no frame rate either, a dash rather than a guess.
    await openFigures({ ...game, tracks: [] }, {
        ours: 'team_a', mapping: {}, squad, matchFields, summary: { ...summary, quality: {} },
    }, 'rows-norate');
    assert.ok(listedRows().every((r) => r.querySelector('.figures').textContent === '–min followed'));
});

test('saving the second-half kick-off refreshes the linking note without a reload', async () => {
    const game = twoHalves();
    const own = game.clusters.filter((c) => c.team === 'team_a' && c.cluster_id < 1000);
    const squad = squadDocs(12, 11);
    const first = Object.fromEntries(own.slice(0, 11).map((c, i) => [String(c.cluster_id), `p${i}`]));
    await openFigures(game, {
        ours: 'team_a', mapping: first, squad,
        summary: { halves: undefined, window: {}, durationS: null },
    }, 'kickoff-refresh');
    assert.match(noteText(), /Save when the second half kicks off/);
    assert.equal(el('cv-clusters').querySelectorAll('.link-half-head').length, 0);

    el('input-second-half').value = '3000';
    el('btn-save-video').click();
    await settle();
    await settle();
    assert.ok(!/Save when the second half kicks off/.test(noteText()), noteText());
    assert.match(noteText(), /^A figure ends at half-time, so link each player once in each half they played\./);
    // The saved kick-off places the halves, so the list is split under them too.
    assert.deepEqual(
        el('cv-clusters').querySelectorAll('.link-half-head').map((n) => n.textContent),
        ['First half', 'Second half'].slice(0, 1 + (game.clusters.some((c) => c.team === 'team_a' && c.cluster_id >= 1000) ? 1 : 0)),
    );
});

const warningTexts = () => live.document.querySelectorAll('.cv-warnings li').map((n) => n.textContent);
const limitTexts = () => live.document.querySelectorAll('.cv-why li').map((n) => n.textContent);

test('a whole game names its halves in the warnings, and only where a tag starts the sentence', async () => {
    const game = twoHalves();
    const warnings = [
        'The video lost sight of the ball too often: possession came out as 594 separate pieces, too many to be real.',
        'ww1: the ball was not located for 34s from 3320s',
        'ww2: the ball was not located for 63s from 6606s',
        'ww1 and ww2 disagree about the second half',
        'not ww1: a sentence that only mentions a tag',
        'per-player rows: 199 of 695 track clusters kept',
    ];
    await openFigures(game, { ours: 'team_a', summary: { source: 'ww1+ww2', warnings } }, 'warn-halves');
    assert.deepEqual(warningTexts(), [
        'The video lost sight of the ball too often: possession came out as 594 separate pieces, too many to be real.',
        'First half: the ball was not located for 34s from 3320s',
        'Second half: the ball was not located for 63s from 6606s',
        'ww1 and ww2 disagree about the second half',
        'not ww1: a sentence that only mentions a tag',
        'per-player rows: 199 of 695 track clusters kept',
    ]);
    // One source: its own tag is left out and the sentence starts with a capital letter; another
    // half's tag, and a sentence that merely mentions the tag, stay as they are.
    await openFigures(game, { ours: 'team_a', summary: { source: 'ww1', warnings } }, 'warn-one');
    assert.deepEqual(warningTexts(), [
        warnings[0],
        'The ball was not located for 34s from 3320s',
        ...warnings.slice(2),
    ]);
    // No source (an older report): nothing is touched.
    await openFigures(game, { ours: 'team_a', summary: { source: undefined, warnings } }, 'warn-none');
    assert.deepEqual(warningTexts(), warnings);
});

test('the warnings say the few things that change a number, both halves together, the rest behind a fold', async () => {
    const game = twoHalves();
    const dash = '\u2014';
    const warnings = [
        'The video lost sight of the ball too often: possession came out as 594 separate pieces, too many to be real.',
        `ww1: no tagged log supplied, so stoppages count as possession ${dash} a throw-in reads as the taker holding the ball`,
        'ww1: the ball was not located for 34s from 600s, and 2 more like it, and with no tagged log there is nothing that could explain it. Nothing in that stretch reached possession, territory or the event list',
        `ww1: 3656 tracks for a match with ~22 players ${dash} per-player figures are fragments, not totals`,
        'ww1: Some players show up as several figures in the list, so link every figure that is the same player, or their minutes and distance will come out too low',
        `ww2: no tagged log supplied, so stoppages count as possession ${dash} a throw-in reads as the taker holding the ball`,
        'ww2: the ball was not located for 63s from 3010s, and 7 more like it, and with no tagged log there is nothing that could explain it. Nothing in that stretch reached possession, territory or the event list',
        `ww2: 3969 tracks for a match with ~22 players ${dash} per-player figures are fragments, not totals`,
        'ww2: Some players show up as several figures in the list, so link every figure that is the same player, or their minutes and distance will come out too low',
        'the camera moved during the first half',
    ];
    const summary = {
        source: 'ww1+ww2', warnings,
        halves: [{ start_s: 0, end_s: 2400 }, { start_s: 3000, end_s: 5400 }],
        window: { start_s: 0, end_s: 5400 }, durationS: 4800,
    };
    await openFigures(game, {
        ours: 'team_a', summary,
        matchFields: { videoOffsetS: 0, secondHalfVideoS: null, halfTimeClockS: null },
    }, 'warn-plain');

    const shown = warningTexts();
    assert.equal(shown.length, 5);
    assert.equal(live.document.querySelector('.cv-warnings strong').textContent, '5 things to know about this match');
    assert.match(shown[0], /^The video lost sight of the ball too often: possession came out as 594 separate pieces, too many to be real\.$/);
    assert.equal(shown[1], 'Nobody tagged this match, so pauses in play count as possession: a throw-in reads as the taker holding the ball.');
    // Minutes: the first half's minute, and the second half's time into its video (no kick-off saved).
    assert.match(shown[2], /^The video lost the ball for long stretches: 3 in the first half \(the longest 34 s, from 10:00\) and 8 in the second half \(the longest 1 min 3 s, from 00:10 into the second half\)\./);
    assert.match(shown[3], /^Players show up as several figures/);
    assert.equal(shown[4], 'the camera moved during the first half');
    assert.ok(!/ww[12]:|tracks for a match|\d+s from/.test(shown.join(' ')), shown.join(' '));
    // Every original line is still there, behind the fold.
    const fold = live.document.querySelector('.cv-warnings .cv-warn-lines');
    assert.ok(fold, 'no fold');
    assert.equal(fold.querySelectorAll('div').length, warnings.length);
    assert.match(fold.textContent, /First half: the ball was not located for 34s from 600s/);

    // A run whose lines nothing here knows shows them as before, with no fold.
    await openFigures(game, { ours: 'team_a', summary: { source: 'ww1+ww2', warnings: ['ww1: something new', 'plain'] } }, 'warn-unknown');
    assert.deepEqual(warningTexts(), ['First half: something new', 'plain']);
    assert.equal(live.document.querySelector('.cv-warnings .cv-warn-lines'), null);
});

test('figures matching neither kit: counted for the older way, referees on the map for a map report', async () => {
    const game = twoHalves();
    const note = (reason) => ({ trackId: 2, role: 'official', reason, screenTimeS: 16.5 });
    const quality = { flagged_officials: 272 };
    const mapped = [note('the map (referee)'), { ...note('the map (referee)'), trackId: 9 }];
    const older = [note('moves like a player but matches neither kit — a referee or a keeper')];
    const open = (participants, variant) => openFigures(
        game, { ours: 'team_a', summary: { quality, participants } }, variant,
    );

    await open(mapped, 'officials-map');
    assert.equal(text('cv-excluded-note'),
        '272 figures matching neither kit — marked as referees on the map. '
        + 'They belong to neither team and are in no player’s figures. Showing the 2 that were on screen longest.');
    assert.ok(!/counted/i.test(text('cv-excluded-note')), text('cv-excluded-note'));
    const badges = live.document.querySelectorAll('.excluded-badge').map((n) => n.textContent);
    assert.deepEqual(badges, ['Referee', 'Referee']);
    assert.ok(!/Counted in everything/.test(text('cv-excluded')));
    assert.match(text('cv-excluded'), /On the map only: in no team’s or player’s figures\./);
    assert.ok(limitTexts().includes(
        '272 figures matching neither kit, marked as referees on the map. They belong to neither team and are in no player’s figures.',
    ), limitTexts().join('|'));
    assert.ok(!limitTexts().some((t) => /still counted/.test(t)));

    await open(older, 'officials-older');
    assert.match(text('cv-excluded-note'), /272 figures moving like a player but matching neither kit — a referee, or your goalkeeper\. They are still counted/);
    assert.match(text('cv-excluded'), /Counted in everything above\./);
    assert.ok(limitTexts().includes('272 figures matching neither kit still counted — a referee, or your goalkeeper.'), limitTexts().join('|'));

    // A report with no notes at all (published before they were): the older sentence stands.
    await open(undefined, 'officials-none');
    assert.ok(limitTexts().includes('272 figures matching neither kit still counted — a referee, or your goalkeeper.'), limitTexts().join('|'));
});

test('the player table says small gaps in metres a minute between team-mates mean nothing', async () => {
    const figures = figuresOf('joined');
    const own = figures.clusters.filter((c) => c.team === 'team_a');
    // Two players followed for 30 minutes each, 100 m a minute apart by a few percent.
    const tracks = figures.tracks.map((t) => {
        if (t.cluster_id === own[0].cluster_id) return { ...t, minutes_tracked: 30, distance_m: 3300 };
        if (t.cluster_id === own[1].cluster_id) return { ...t, minutes_tracked: 30, distance_m: 3150 };
        return t;
    });
    const mapping = {
        [String(own[0].cluster_id)]: 'p-rae', [String(own[1].cluster_id)]: 'p-amir',
    };
    await openFigures({ clusters: figures.clusters, tracks }, { ours: 'team_a', mapping }, 'rates');
    const note = text('player-table-note');
    assert.match(note, /Metres a minute is measured over the time the video held each player/);
    assert.match(note, /Small differences in metres a minute between team-mates mean nothing: the video cannot tell them apart\./);
    assert.ok(!/compares within|read against each other/.test(note), 'the column is still called comparable');

    // No row shows a rate (under 20 tracked minutes, or nobody linked): nothing to caveat.
    await openFigures(figures, { ours: 'team_a', mapping: {} }, 'rates-none');
    assert.ok(!/Small differences in metres a minute/.test(text('player-table-note')));
});

test('suggestions of the same player come only from the figures on the list', async () => {
    const figures = figuresOf('joined');
    const own = figures.clusters.filter((c) => c.team === 'team_a');
    const mapping = { [String(own[0].cluster_id)]: 'p-rae' };
    await openFigures(figures, { ours: 'team_a', mapping }, 'same');

    const toggle = el('cv-clusters').querySelector('.same-as-toggle');
    assert.ok(toggle, 'a matched figure offered no suggestions');
    // Every figure here is on screen at once, so none can be the same player; they are
    // still shown, greyed, and the question is which ones are shown at all.
    assert.match(toggle.textContent, /could also be Rae Nkemelu$/);
    toggle.click();
    await settle();

    const offered = el('cv-clusters').querySelectorAll('.same-as-card')
        .map((c) => Number(/Figure (\d+)/.exec(c.querySelector('strong').textContent)[1]) - 1);
    assert.equal(offered.length, 43, 'the other team\'s figures were offered');
    const teamOf = new Map(figures.clusters.map((c) => [c.cluster_id, c.team]));
    assert.ok(offered.every((id) => teamOf.get(id) === 'team_a'), 'a figure from the hidden list was offered');

    // Matching a figure from the hidden list brings it onto the list, and into the suggestions.
    othersToggle().click();
    await settle();
    const stray = figures.clusters.find((c) => c.team === 'team_b');
    const row = el('cv-clusters-others').querySelectorAll('.cluster-row')
        .find((r) => r.querySelector('.title').textContent === `Figure ${stray.cluster_id + 1}`);
    const pick = row.querySelector('select');
    pick.value = 'p-rae';
    pick.dispatchEvent(new Event('change'));
    await settle();
    assert.ok(rowTitles().includes(`Figure ${stray.cluster_id + 1}`), 'the matched figure was not listed');
});

const afterSaveDelay = () => new Promise((resolve) => setTimeout(resolve, 750));

async function linkWhileRefused(mapping) {
    const figures = await openFigures('joined', { ours: 'team_a', mapping });
    const free = figures.clusters.filter((c) => c.team === 'team_a' && !(String(c.cluster_id) in mapping))[0];
    refuseWrites('permission denied');
    const row = listedRows().find((r) => r.querySelector('.title').textContent === `Figure ${free.cluster_id + 1}`);
    const pick = row.querySelector('select');
    pick.value = 'p-rae';
    pick.dispatchEvent(new Event('change'));
    await afterSaveDelay();
    await settle();
    acceptWrites();
    return free;
}

test('a link the server refuses goes back to what is stored, and says it was not saved', async () => {
    const { clusters } = figuresOf('joined');
    const own = clusters.filter((c) => c.team === 'team_a').slice(0, 2);
    const mapping = Object.fromEntries(own.map((c) => [String(c.cluster_id), 'p-amir']));
    await openFigures('joined', { ours: 'team_a', mapping });
    const before = snapshotOf(MAPPING_PATH);

    const free = await linkWhileRefused(mapping);
    const row = listedRows().find((r) => r.querySelector('.title').textContent === `Figure ${free.cluster_id + 1}`);
    assert.equal(row.querySelector('select').value, '', 'the row still shows a link the record does not have');
    assert.equal(text('cv-save-state'), '');
    assert.match(text('toast'), /^That link was not saved\. The row is back to what is stored\.$/);
    assert.ok(!/limit/.test(text('toast')), 'blamed a limit with two links');
    assert.deepEqual(snapshotOf(MAPPING_PATH), before);
});

test('a refused link in a match with 200 links says it may be at its limit', async () => {
    const mapping = Object.fromEntries(Array.from({ length: 200 }, (_, i) => [`${9000 + i}`, 'p-amir']));
    await linkWhileRefused(mapping);
    assert.match(text('toast'), /^That link was not saved\. The row is back to what is stored\. This match has 201 links, so it may be at its limit\.$/);
});

test('asking which shirts are yours, a coach with earlier links is told they are kept', async () => {
    const { clusters } = figuresOf('joined');
    const own = clusters.filter((c) => c.team === 'team_a').slice(0, 2);
    const other = clusters.filter((c) => c.team === 'team_b').slice(0, 2);
    const mapping = Object.fromEntries([...own, ...other].map((c) => [String(c.cluster_id), 'p-rae']));
    await openFigures('joined', { mapping });
    assert.match(text('cv-own-team'), /Which shirts are yours\?/);
    assert.match(text('cv-own-team'), /The links you made earlier are kept as they are\./);

    await openFigures('joined', {});
    assert.match(text('cv-own-team'), /Which shirts are yours\?/);
    assert.ok(!/earlier/.test(text('cv-own-team')), 'promised links that do not exist');
});

test('an answer the server refuses still works for now, and says it was not kept', async () => {
    await openFigures('joined');
    refuseWrites('no');
    choiceFor('team_a').click();
    await settle();
    acceptWrites();

    assert.equal(listedRows().length, 44, 'a refused save left the page without a list');
    assert.equal(text('cv-save-state'), '');
    assert.equal(snapshotOf(OURS_PATH), null);
});

// ------------------------------------------------ team shape
//
// `teams.team_a.team_shape` is written only by a run made with PIQ_TEAM_SHAPE=1. A report
// without it must not show the block at all; one with it draws a soft area per linked player.

const SHAPE_FIG = (id, minutes, depth_m, width_m, band) => ({ cluster_id: id, minutes, depth_m, width_m, band });

/** Open the filmed match with `team_shape` put on its team_a (undefined: the report has none). */
async function openShape(shape, linked) {
    const base = `teams/${TEAM_ID}/matches/${MATCH_ID}`;
    const teams = (await filmed())[`${base}/cvStats/summary`].teams;
    const figures = figuresOf('joined');
    const own = figures.clusters.filter((c) => c.team === 'team_a');
    const mapping = Object.fromEntries(linked.map(([i, pid]) => [String(own[i].cluster_id), pid]));
    const summary = shape === undefined
        ? { ...HALF_ONE.summary }
        : { ...HALF_ONE.summary, teams: { ...teams, team_a: { ...teams.team_a, team_shape: shape(own) } } };
    await openFigures(figures, {
        ours: 'team_a', mapping, squad: squadDocs(12), matchFields: HALF_ONE.matchFields, summary,
    }, 'teamshape');
    return own;
}

const shapeHalves = () => el('cv-teamshape-halves').querySelectorAll('.teamshape-half');

test('a report with no team shape has no Team shape block', async () => {
    await openShape(undefined, [[0, 'p0'], [1, 'p1'], [2, 'p2'], [3, 'p3']]);
    assert.ok(!shown('cv-teamshape-block'), 'the block came up on a report with no such field');
    assert.equal(shapeHalves().length, 0);
});

test('team shape: a soft area per linked player in a half with four, a sentence in one with two', async () => {
    const own = await openShape((o) => ({
        halves: [
            {
                half: 1, direction_known: true, attacking_end: 'right',
                figures: [
                    SHAPE_FIG(o[0].cluster_id, 14, -9, 6, 'back'), SHAPE_FIG(o[1].cluster_id, 12, -2, -6, 'middle'),
                    SHAPE_FIG(o[2].cluster_id, 9, 6, 8, 'front'), SHAPE_FIG(o[3].cluster_id, 8, 10, -9, 'front'),
                    SHAPE_FIG(o[4].cluster_id, 7, 1, 1, null),
                ],
                cluster_ids: o.slice(0, 5).map((c) => c.cluster_id),
            },
            {
                half: 2, direction_known: true, attacking_end: 'left',
                figures: [SHAPE_FIG(o[5].cluster_id, 11, -3, 2, null), SHAPE_FIG(o[6].cluster_id, 9, 4, -3, null)],
                cluster_ids: [o[5].cluster_id, o[6].cluster_id, o[7].cluster_id],
            },
        ],
    }), [[0, 'p0'], [1, 'p1'], [2, 'p2'], [3, 'p3'], [5, 'p5'], [6, 'p6'], [7, 'p8']]);
    assert.ok(own.length >= 8);
    assert.ok(shown('cv-teamshape-block'), 'the block did not come up');
    assert.equal(text('cv-teamshape-lede'),
        'About where each player usually was in the team, from the minutes the camera followed them.');
    const [first, second] = shapeHalves();

    assert.equal(first.querySelector('.teamshape-title').textContent, 'First half');
    assert.equal(first.querySelectorAll('.teamshape-area').length, 4, 'one soft area per linked player');
    assert.deepEqual(first.querySelectorAll('.teamshape-label').map((t) => t.textContent), ['4', '3', '2', '1']);
    assert.match(first.querySelector('.teamshape-axis').textContent, /attacks this way/);
    assert.match(first.querySelector('svg').getAttribute('aria-label'), /From the front of the team to the back: Jo Dunn/);
    assert.deepEqual(first.querySelectorAll('.teamshape-where').map((t) => t.textContent),
        ['mostly at the front', 'mostly at the front', 'mostly in the middle', 'mostly at the back']);
    assert.match(first.textContent, /Not linked yet: up to \d+ more players? with a figure followed for 5 minutes or more\./);

    assert.equal(second.querySelector('.teamshape-title').textContent, 'Second half');
    assert.equal(second.querySelector('svg'), null, 'a picture of two players');
    assert.match(second.textContent, /Too few players were followed long enough in this half to draw it\./);
    assert.doesNotMatch(first.textContent, /^\s*1\./, 'the list is numbered like a ranking');
    assert.equal(first.querySelectorAll('ol').length, 0);
    assert.match(second.textContent, /Followed for under 5 minutes: Ola Ives\./);

    const body = el('cv-teamshape-block').textContent;
    assert.doesNotMatch(body, /NaN|undefined|Infinity/);
    assert.match(text('cv-teamshape-note'), /soft on purpose/);
});

test('no kick-off saved: the page says once what its times count from, and the first half reads from its start', async () => {
    const game = twoHalves();
    const warnings = [
        'ww1: the ball was not located for 34s from 600s, and 2 more like it, and with no tagged log there is nothing that could explain it. Nothing in that stretch reached possession, territory or the event list',
    ];
    const summary = {
        source: 'ww1+ww2', warnings, quality: { no_ball_s: 2400 },
        halves: [{ start_s: 0, end_s: 2400 }, { start_s: 3000, end_s: 5400 }],
        window: { start_s: 0, end_s: 5400 }, durationS: 4800,
    };
    // Nothing saved: the offset is missing, which is not the same as saved as 0.
    await openFigures(game, { ours: 'team_a', summary, matchFields: { videoOffsetS: null } }, 'clock-none');
    assert.equal(live.document.querySelectorAll('.cv-clock-basis').length, 1);
    assert.match(live.document.querySelector('.cv-clock-basis').textContent, /^No kick-off time is saved for this match, so times count from the start of each half in the video/);
    assert.match(warningTexts()[0], /^The video did not see the ball for about half of the match, including long stretches: 3 in the first half \(the longest 34 s, from 10:00 into the first half\)/);

    // Offset saved as 0 (a kick-off at the start of the file): minutes of the match, second half still from its start.
    await openFigures(game, { ours: 'team_a', summary, matchFields: { videoOffsetS: 0 } }, 'clock-zero');
    assert.match(warningTexts()[0], /from 10:00\)/);
    assert.match(live.document.querySelector('.cv-clock-basis').textContent, /^No second-half kick-off is saved/);
});

test('"Use the video\u2019s time" never writes a video position into the box as a match minute', async () => {
    const game = twoHalves();
    const summary = {
        source: 'ww1+ww2', warnings: [],
        halves: [{ start_s: 0, end_s: 2400 }, { start_s: 3000, end_s: 5400 }],
        window: { start_s: 0, end_s: 5400 }, durationS: 4800,
    };
    const stamp = /\.\/review\.js\?v=(\d+)/.exec(readFileSync(new URL('../coach/coach.js', import.meta.url), 'utf8'))[1];
    const press = async (matchFields, atS) => {
        await openFigures(game, { ours: 'team_a', summary, matchFields }, 'missed-here');
        const { reviewState } = await import(`../coach/review.js?v=${stamp}`);
        el('input-missed-clock').value = '';
        reviewState.atS = atS;
        el('btn-missed-here').click();
        await settle();
        reviewState.atS = null;
        return { box: el('input-missed-clock').value, toast: text('toast') };
    };

    // No kick-off saved: 20:03 into the video is not a minute of the match; the box stays the coach's.
    let out = await press({ videoOffsetS: null }, 1203);
    assert.equal(out.box, '');
    assert.match(out.toast, /^No kick-off time is saved, so the video\u2019s time is not a minute of the match\. Type the minute, or save the kick-off under Video link\.$/);
    // A second-half position with only the first-half kick-off saved: the same, said for that half.
    out = await press({ videoOffsetS: 120 }, 3300);
    assert.equal(out.box, '');
    assert.match(out.toast, /^No second-half kick-off is saved/);
    // The first half with its kick-off saved is a real minute: 20:03 of footage is 18:03 of football.
    out = await press({ videoOffsetS: 120 }, 1203);
    assert.equal(out.box, '18:03');
});

// ------------------------------------------------- what nobody entered is not shown
//
// Each of these was on a coach's or a player's screen as a fact: a match nobody tagged
// read as a 0–0 draw, and a missing number as a nought.

const openEmpty = async (over, { html, entry, url, variant, user }) => openPage({
    html, entry, url, variant, user, documents: { ...fixture(), ...over },
});
const UNTAGGED = {
    opponentName: 'Harbor', date: '2026-08-10', status: 'scheduled', finalized: true,
    scoreUs: 0, scoreThem: 0, createdBy: COACH.uid,
};
const matchPath = (id) => `teams/${TEAM_ID}/matches/${id}`;
const titled = (words) => live.document.querySelectorAll('.title')
    .find((t) => t.textContent.includes(words))?.closest('div');

test('a published match nobody tagged is in no record; a tagged 0–0 is a draw', async () => {
    const { seasonSummary } = await import('../shared/db.js');
    const played = [
        { ...UNTAGGED, id: 'a' },
        { id: 'b', finalized: true, status: 'full_time', scoreUs: 0, scoreThem: 0 },
    ];
    const summary = seasonSummary(played);
    assert.equal(summary.record, '0-1-0');
    assert.equal(summary.unscored, 1);
    assert.deepEqual(formGuide(played).map((m) => m.id), ['b']);

    const none = seasonSummary([played[0]]);
    assert.equal(none.record, '—');
    assert.deepEqual([none.scored, none.conceded, none.goalDifference], [null, null, null]);
});

test('a player is told no result for a match nobody tagged, and Drew for a tagged 0–0', () => {
    const report = {
        scoreUs: 0, scoreThem: 0, minutesKnown: false, stints: [{ inS: 0, outS: null }],
        timeline: [], teamCounts: { us: { goal: 0 }, them: { goal: 0 } },
    };
    assert.equal(matchLine(report), 'You played, but nobody kept the clock.');
    const tagged = { ...report, timeline: [{ type: 'kickoff_1st', clockS: 0 }] };
    assert.equal(matchLine(tagged), 'Drew. You played, but nobody kept the clock.');
});

test('the match list and the season header show no score nobody entered', async () => {
    await openPage({
        html: 'coach/index.html', entry: 'coach/coach.js',
        url: `http://localhost:5000/coach/?team=${TEAM_ID}`, variant: 'no-score',
        documents: {
            ...Object.fromEntries(Object.entries(fixture())
                .filter(([path]) => !/matches\/match-00?(\/|$)/.test(path))),
            [matchPath('match-9')]: UNTAGGED,
        },
    });
    const row = titled('Harbor').parentElement.parentElement;
    assert.ok(row.textContent.includes('no score: nobody tagged it'), row.textContent);
    assert.ok(!row.textContent.includes('0–0'), row.textContent);
    assert.equal(text('hero-record'), '—');
    assert.equal(text('hero-gd'), '—');
    assert.match(text('hero-unscored'), /^1 published match has no score, because nobody tagged it\./);
});

test('a player\'s page for a match nobody tagged has no score, goals or fouls', async () => {
    await openEmpty({
        [`${matchPath('match-0')}/playerReports/p-rae`]: {
            published: true, linkedUid: STUDENT.uid, playerName: 'Rae Nkemelu', jerseyNumber: 7,
            minutesPlayed: 0, minutesKnown: false, goals: 0, assists: 0, yellowCards: 0,
            redCards: 0, fouls: 0, stints: [{ inS: 0, outS: null }], matchDate: '2026-08-07',
            opponentName: 'Westbrook', teamName: 'Riverside High', scoreUs: 0, scoreThem: 0,
            teamCounts: { us: { goal: 0 }, them: { goal: 0 } }, timeline: [], matchId: 'match-0',
        },
    }, {
        html: 'player/index.html', entry: 'player/player.js',
        url: 'http://localhost:5000/player/', user: STUDENT, variant: 'untagged-player',
    });
    assert.ok(!text('latest-title').includes('0–0'), text('latest-title'));
    assert.equal(text('season-tagged-note'),
        'Nobody tagged these matches, so goals, assists, fouls and cards are not known.');
    live.document.querySelectorAll('#match-list .match-row')[0].click();
    await settle();
    assert.ok(el('md-score-us').parentElement.classList.contains('hidden'));
    assert.match(text('md-line'), /Nobody tagged this match, so there is no score\.$/);
    assert.ok(!/Drew/.test(text('md-line')));
    const values = el('md-stats').querySelectorAll('.value').map((n) => n.textContent);
    assert.deepEqual(values, ['—', '—', '—', '—']);
});

test('goals a minute are not worked out over matches nobody tagged', () => {
    const untagged = { minutesPlayed: 90, minutesKnown: true, timeline: [], teamCounts: null };
    const tagged = {
        minutesPlayed: 80, minutesKnown: true, goals: 1,
        timeline: [{ type: 'goal' }], teamCounts: null,
    };
    const rate = (reports) => seasonGroups(reports, seasonTotals(reports))
        .find((g) => g.id === 'tagged').rows.find((r) => r.label.startsWith('G+A per'))?.value;
    assert.equal(rate([untagged]), undefined);
    assert.equal(rate([untagged, tagged]), '1.00');
});

test('with no end of the match known, nobody is said to have been off the pitch', async () => {
    const documents = withFigures(await filmed(), {
        ...figuresOf('joined'), ours: 'team_a', mapping: { 0: 'p-rae' }, squad: squadDocs(3),
    });
    documents[`${matchPath(MATCH_ID)}/cvMapping/players`] = { byCluster: { 0: 'p0' } };
    for (const path of Object.keys(documents)) {
        if (path.startsWith(`${matchPath(MATCH_ID)}/log/`)) delete documents[path];
    }
    await openPage({
        html: 'coach/index.html', entry: 'coach/coach.js',
        url: `http://localhost:5000/coach/?team=${TEAM_ID}`, variant: 'no-end', documents,
    });
    titled('Northgate').click();
    await settle();

    el('cv-clusters').querySelector('.same-as-toggle').click();
    await settle();
    const offered = el('cv-clusters').querySelectorAll('.same-as-card').map((n) => n.textContent);
    assert.ok(offered.length, 'no suggestions');
    assert.ok(!offered.some((t) => t.includes('off the pitch')), offered[0]);
    const groups = el('cv-clusters').querySelector('select').querySelectorAll('optgroup')
        .map((g) => g.getAttribute('label') || g.label);
    assert.ok(groups.includes('On the pitch then'), groups.join(', '));
});

test('a saved kick-off is not asked for again, and no half-time tap is not a dead end', () => {
    const halves = { halves: [{ start_s: 780, end_s: 3360 }, { start_s: 4020, end_s: 6700 }] };
    const note = (match) => clockBasisNote(clockFromMatch({ cv: halves, ...match }));
    const untapped = note({ videoOffsetS: 780, secondHalfVideoS: 4020 });
    assert.ok(!/Save the/.test(untapped), untapped);
    assert.match(untapped, /^Nobody tapped half-time on the tablet/);
    assert.match(note({ videoOffsetS: 780, secondHalfVideoS: 900, halfTimeClockS: 2580 }),
        /^The saved second-half kick-off is before the first half ended/);
    const video = clockMapNote({ videoOffsetS: 780, secondHalfVideoS: 4020, halfTimeClockS: null }).text;
    assert.ok(!/until there is one/.test(video), video);
});

test('the narrow linking row names the area its picture is placed in', () => {
    const css = read('shared/styles/panels.css');
    const placed = /\.cluster-row \.cluster-thumb \{ grid-area: (\w+)/.exec(css)[1];
    const templates = [...css.matchAll(/\.cluster-row \{[^}]*?grid-template-areas:([^;]+);/g)];
    assert.ok(templates.length >= 2, 'the two layouts');
    for (const [, areas] of templates) assert.ok(areas.split(/[\s"]+/).includes(placed), areas);
});

test('saving a kick-off redraws the warnings and clock note; a blank one stays unsaved', async () => {
    const game = twoHalves();
    const summary = {
        source: 'ww1+ww2', warnings: [],
        halves: [{ start_s: 0, end_s: 2400 }, { start_s: 3000, end_s: 5400 }],
        window: { start_s: 0, end_s: 5400 }, durationS: 4800,
    };
    await openFigures(game, { ours: 'team_a', summary, matchFields: { videoOffsetS: null } }, 'redraw');
    assert.equal(el('input-video-offset').value, '', 'an unsaved kick-off shown as 0');
    const basis = () => live.document.querySelector('.cv-clock-basis')?.textContent ?? '';
    assert.match(basis(), /^No kick-off time is saved/);

    el('btn-save-video').click();
    await settle();
    assert.equal(snapshotOf(matchPath(MATCH_ID)).videoOffsetS, null, 'a blank box was saved as 0');

    el('input-video-offset').value = '120';
    el('input-second-half').value = '3000';
    el('btn-save-video').click();
    await settle();
    await settle();
    assert.equal(basis(), '', 'the old clock note stayed until a reload');
});

test('the picture count is our own players\', and says whose the others are', async () => {
    const figures = figuresOf('joined');
    for (const cluster of figures.clusters) cluster.thumb = 'data:image/jpeg;base64,AA==';
    await openFigures(figures, { ours: 'team_a', mapping: {} }, 'pictures');
    assert.match(el('cv-thumb-control').textContent,
        /^44 pictures of your players, .* 42 more are of the other team/);
});

test('the half-time page claims no full time and nobody on the field for an untagged match', async () => {
    const roster = {
        playerName: 'Rae Nkemelu', jerseyNumber: 7, isStarter: true, isActive: true,
        stints: [{ inS: 0, outS: null }], version: 0,
    };
    await openEmpty({
        [matchPath('match-9')]: { ...UNTAGGED, status: 'full_time' },
        [`${matchPath('match-9')}/roster/p-rae`]: roster,
    }, {
        html: 'halftime/index.html', entry: 'halftime/halftime.js',
        url: `http://localhost:5000/halftime/?team=${TEAM_ID}&match=match-9`, variant: 'untagged-over',
    });
    assert.equal(text('ht-period'), 'Not tagged');
    assert.ok(!/on the field\./.test(text('bench-note')), text('bench-note'));
    assert.match(text('bench-note'), /^Nothing is tagged, so who was on the field/);
});

// ------------------------------------------------- publishing and the score

/** The coach page open on the Northgate match, with `over` laid on its document. */
async function openNorthgate(over, { tagged = true, variant }) {
    const documents = fixture();
    const path = matchPath(MATCH_ID);
    Object.assign(documents[path], over);
    if (!tagged) {
        for (const key of Object.keys(documents)) {
            if (key.startsWith(`${path}/log/`)) delete documents[key];
        }
    }
    await openPage({
        html: 'coach/index.html', entry: 'coach/coach.js',
        url: `http://localhost:5000/coach/?team=${TEAM_ID}`, variant, documents,
    });
    titled('Northgate').click();
    await settle();
    return path;
}

async function publish(answer) {
    const asked = [];
    globalThis.confirm = (words) => { asked.push(words); return answer; };
    el('btn-publish').click();
    await settle(40);
    return asked;
}

const reportsOf = (path) => pathsUnder(`${path}/playerReports/`).map(snapshotOf);

test('publishing an untagged match keeps the stored score', async () => {
    const path = await openNorthgate(
        { status: 'full_time', finalized: true, scoreUs: 3, scoreThem: 2, videoOffsetS: null },
        { tagged: false, variant: 'keep-score' },
    );
    assert.equal(text('score-us'), '3');
    assert.ok(el('match-stale').classList.contains('hidden'), text('match-stale-text'));
    assert.deepEqual(await publish(false), []);

    assert.equal(snapshotOf(path).scoreUs, 3);
    assert.equal(snapshotOf(path).scoreThem, 2);
    assert.equal(text('score-us'), '3');
    for (const r of reportsOf(path)) {
        assert.deepEqual([r.scoreUs, r.scoreThem, r.tagged], [3, 2, false]);
        assert.equal(r.videoOffsetS, null);
    }
});

test('publishing an untagged match with no score writes none', async () => {
    const path = await openNorthgate(
        { status: 'scheduled', scoreUs: 0, scoreThem: 0 },
        { tagged: false, variant: 'no-score-publish' },
    );
    await publish(false);
    assert.equal(snapshotOf(path).finalized, true);
    assert.equal(snapshotOf(path).scoreUs, 0);
    assert.ok(reportsOf(path).length);
    for (const r of reportsOf(path)) {
        assert.deepEqual([r.scoreUs, r.scoreThem], [null, null]);
    }
});

test('a match never ended is published only once the coach says the score is final', async () => {
    const path = await openNorthgate({ status: 'halftime' }, { variant: 'never-ended-no' });
    let asked = await publish(false);
    assert.equal(asked.length, 1);
    assert.equal(asked[0],
        'This match was never ended on the tablet. Is 1\u20130 the final score?\n\n'
        + 'OK: yes, publish 1\u20130 as the final score.\n'
        + 'Once published, the match leaves Live tagging and cannot be ended there.\n'
        + 'Cancel: publish nothing, so it can still be ended in Live tagging.');
    assert.equal(snapshotOf(path).finalized, false);
    assert.deepEqual(reportsOf(path), []);

    asked = await publish(true);
    assert.equal(snapshotOf(path).finalized, true);
    assert.equal(snapshotOf(path).scoreUs, 1);
    assert.equal(snapshotOf(path).status, 'halftime');
});

test('the pictures sentence counts one as one', async () => {
    const figures = figuresOf('joined');
    let others = 0;
    for (const cluster of figures.clusters) {
        if (cluster.team !== 'team_a' && others++) continue;
        cluster.thumb = 'data:image/jpeg;base64,AA==';
    }
    await openFigures(figures, { ours: 'team_a', mapping: {} }, 'one-picture');
    assert.match(el('cv-thumb-control').textContent,
        / 1 more is of the other team or of a figure whose team is unclear; the button deletes that one too\./);
});

test('a tagged moment does not jump into a video whose kick-off was never saved', async () => {
    await openEmpty({
        [`${matchPath('match-0')}/playerReports/p-rae`]: {
            published: true, linkedUid: STUDENT.uid, playerName: 'Rae Nkemelu', jerseyNumber: 7,
            minutesPlayed: 80, minutesKnown: true, goals: 1, assists: 0, yellowCards: 0,
            redCards: 0, fouls: 0, stints: [{ inS: 0, outS: 4800 }], matchDate: '2026-08-07',
            opponentName: 'Westbrook', teamName: 'Riverside High', scoreUs: 1, scoreThem: 0,
            tagged: true, videoUrl: 'https://youtu.be/dQw4w9WgXcQ', videoOffsetS: null,
            timeline: [{ type: 'goal', clockS: 600, mine: true, label: 'You scored' }],
            matchId: 'match-0',
        },
    }, {
        html: 'player/index.html', entry: 'player/player.js',
        url: 'http://localhost:5000/player/', user: STUDENT, variant: 'no-kickoff',
    });
    live.document.querySelectorAll('#match-list .match-row')[0].click();
    await settle();
    assert.equal(text('md-video-note'),
        'Your coach has not saved when the kick-off is in this video, so a tagged moment '
        + 'cannot be jumped to. Its time is the match clock.');
});

// ------------------------------------------------- where a tap sends the video

/** A player's page on one match with a video file, and the video element on it. */
async function openTouches(over, variant) {
    await openEmpty({
        [`${matchPath('match-0')}/playerReports/p-rae`]: {
            published: true, linkedUid: STUDENT.uid, playerName: 'Rae Nkemelu', jerseyNumber: 7,
            minutesPlayed: 80, minutesKnown: true, goals: 1, assists: 0, yellowCards: 0,
            redCards: 0, fouls: 0, stints: [{ inS: 0, outS: 4800 }], matchDate: '2026-08-07',
            opponentName: 'Westbrook', teamName: 'Riverside High', scoreUs: 1, scoreThem: 0,
            tagged: true, videoUrl: 'https://example.org/match.mp4', videoOffsetS: 778,
            secondHalfVideoS: 3965, halfTimeClockS: 2500, matchId: 'match-0',
            cvTouchTimes: [1378, 4565],
            timeline: [{ type: 'goal', clockS: 700, mine: true, label: 'You scored' }],
            ...over,
        },
    }, {
        html: 'player/index.html', entry: 'player/player.js',
        url: 'http://localhost:5000/player/', user: STUDENT, variant,
    });
    live.document.querySelectorAll('#match-list .match-row')[0].click();
    await settle();
    const video = el('md-video').querySelector('video');
    video.readyState = 1;
    return video;
}

const momentRows = () => live.document.querySelectorAll('#md-moments .moment')
    .map((b) => `${b.querySelector('.m-clock').textContent} ${b.querySelector('.m-label').textContent}`);

function tap(video, text) {
    video.currentTime = -1;
    live.document.querySelectorAll('#md-moments .moment')
        .find((b) => b.querySelector('.m-clock').textContent === text).click();
    return video.currentTime;
}

test('a touch sends the video to the second it happened, in both halves', async () => {
    const video = await openTouches({}, 'touch-both');
    assert.deepEqual(momentRows(), ['10:00 Touch', '11:40 You scored', '51:40 Touch']);
    assert.equal(tap(video, '10:00'), 1378);
    assert.equal(tap(video, '51:40'), 4565);
    assert.equal(tap(video, '11:40'), 778 + 700);
    // The bar's marks go to the same seconds.
    video.currentTime = -1;
    live.document.querySelectorAll('#md-scrubber .tick.is-touch')[1].click();
    assert.equal(video.currentTime, 4565);
});

test('with no kick-off saved a touch still jumps, and is called a time in the video', async () => {
    const video = await openTouches({
        videoOffsetS: null, secondHalfVideoS: null, halfTimeClockS: null,
    }, 'touch-unsaved');
    assert.equal(tap(video, '22:58 into the video'), 1378);
    assert.equal(tap(video, '76:05 into the video'), 4565);
    assert.match(text('md-video-note'),
        /^2 touches found in the video\. Tap a touch to jump there\. Your coach has not saved/);
});

test('with the report\u2019s halves on the player\u2019s copy a second-half touch is named by its half', async () => {
    const video = await openTouches({
        secondHalfVideoS: null, halfTimeClockS: null,
        videoHalves: [{ start_s: 630, end_s: 3385 }, { start_s: 3905, end_s: 6810 }],
    }, 'touch-halves');
    assert.equal(tap(video, '10:00'), 1378);
    assert.equal(tap(video, '2nd half, 11:00 in'), 4565);
});

test('a tapped shot sends the video to its own second', async () => {
    const video = await openTouches({
        cvShotMap: [{ x_m: 96, y_m: 34, xg: 0.4, outcome: 'goal', on_target: true, video_s: 4565 }],
    }, 'touch-shot');
    video.currentTime = -1;
    live.document.querySelector('#md-shots .shot-mark').dispatchEvent(new Event('click', { bubbles: true }));
    assert.equal(video.currentTime, 4565);
});

test('an impossible second-half kick-off is not saved, and the coach is told why', async () => {
    const summary = {
        source: 'ww1+ww2', warnings: [],
        halves: [{ start_s: 780, end_s: 3360 }, { start_s: 4020, end_s: 7005 }],
        window: { start_s: 780, end_s: 7005 }, durationS: 5565,
    };
    await openFigures(twoHalves(), {
        ours: 'team_a', summary, matchFields: { videoOffsetS: 780, secondHalfVideoS: null },
    }, 'impossible-kickoff');
    el('input-second-half').value = '1780';
    el('btn-save-video').click();
    await settle();
    assert.match(text('toast'), /^Not saved: the second-half kick-off cannot be right, because the video shows the first half still being played then/);
    assert.equal(snapshotOf(matchPath(MATCH_ID)).secondHalfVideoS, null);
});

const ESTIMATED = /The start of a half is estimated from the video, so a time can be a minute or more off the match clock\./;
const COPIED = [{ start_s: 630, end_s: 3385 }, { start_s: 3905, end_s: 6810 }];

test('a player is told when a half\u2019s time rests on an estimate', async () => {
    await openTouches({ secondHalfVideoS: null, halfTimeClockS: null, videoHalves: COPIED }, 'est-embed');
    assert.match(text('md-video-note'), ESTIMATED);
    await openTouches({
        videoUrl: 'https://drive.google.com/file/d/abc/view',
        secondHalfVideoS: null, halfTimeClockS: null, videoHalves: COPIED,
    }, 'est-link').catch(() => {});
    assert.match(text('md-video-note'), /unless they say they are into the video or into a half\./);
    assert.match(text('md-video-note'), ESTIMATED);
});

test('a player is told of no estimate where both kick-offs and the tap place the halves', async () => {
    await openTouches({}, 'est-none');
    assert.doesNotMatch(text('md-video-note'), ESTIMATED);
});

test('an old report with a zero kick-off and a half-time tap shows video times', async () => {
    const video = await openTouches({ videoOffsetS: 0, secondHalfVideoS: null }, 'old-zero');
    assert.equal(tap(video, '22:58 into the video'), 1378);
});

test('a kick-off saved for the match but not for the player reports says which', async () => {
    const path = await openNorthgate({
        status: 'full_time', videoOffsetS: 100, secondHalfVideoS: 3600, halfTimeClockS: null,
    }, { variant: 'copy-fails' });
    await publish(true);
    const reportPaths = () => reportsOf(path);
    assert.ok(reportPaths().length, 'no published report to copy to');
    el('input-second-half').value = '3650';
    el('input-second-half').dispatchEvent(new Event('input'));

    refuseUpdatesOf(/\/playerReports\//);
    try {
        el('btn-save-video').click();
        await settle(40);
    } finally {
        acceptUpdates();
    }
    assert.equal(snapshotOf(path).secondHalfVideoS, 3650);
    assert.equal(text('toast'), 'Saved for this match, but the player reports were not updated. '
        + 'Press Save again.');
    assert.doesNotMatch(text('clock-map-note'), /^Not saved yet/);

    el('btn-save-video').click();
    await settle(40);
    assert.match(text('toast'), /^Video link saved, and added to \d+ published reports?$/);
});

test('a log that differs from the stored score is published only once the coach agrees', async () => {
    const path = await openNorthgate(
        { status: 'full_time', finalized: true, scoreUs: 3, scoreThem: 2 },
        { variant: 'score-differs' },
    );
    let asked = await publish(false);
    assert.deepEqual(asked, ['The tablet log says 1\u20130, but the saved score is 3\u20132. Publish 1\u20130?']);
    assert.equal(snapshotOf(path).scoreUs, 3);
    assert.equal(snapshotOf(path).scoreThem, 2);
    assert.deepEqual(reportsOf(path), []);
    asked = await publish(true);
    assert.equal(asked.length, 1);
    assert.equal(snapshotOf(path).scoreUs, 1);
    assert.deepEqual(await publish(false), []);
});

test('the video note does not say Saved for a kick-off only typed', async () => {
    await openNorthgate({
        status: 'full_time', videoOffsetS: 100, secondHalfVideoS: 3600, halfTimeClockS: null,
    }, { variant: 'typed-kickoff' });
    const note = () => text('clock-map-note');
    assert.match(note(), /^Saved/);
    el('input-second-half').value = '3650';
    el('input-second-half').dispatchEvent(new Event('input'));
    assert.match(note(), /^Not saved yet/);
});
