// Small DOM helpers shared by every page.
//
// Each of these existed as a near-identical private copy in landing.js,
// coach.js, player.js, the old calibrate page and live-tagging — five toast functions,
// five `$` shorthands, three "big number over a small label" builders. Having
// one copy means a change to how the app talks (or looks) happens once.

import { comparePair, verdict, COUNT, knownMinutes, FULL_MATCH_MIN } from './report.js?v=190';
import { svgEl } from './svg.js?v=190';
import { floorLines, hiddenLines } from './report-bar.js?v=190';
import { HOUSE_KIT, KIT_PRESETS, kitWarnings, normaliseHex } from './kit.js?v=190';

export const byId = (id) => document.getElementById(id);

/** Set text content by element id, tolerating a missing element. */
export function setText(id, value) {
    const el = byId(id);
    if (el) el.textContent = value;
}

// ---------------------------------------------------------------- toast

let toastTimer;

/**
 * Brief message at the bottom of the screen. Every page has a <div id="toast">.
 * The default 2.6s is a reading speed, not a round number: long enough for a
 * sentence, short enough not to sit over the thing you just tapped.
 */
export function toast(message, isError = false, ms = 2600) {
    const el = byId('toast');
    if (!el) return;
    el.textContent = message;
    el.classList.toggle('error', isError);
    el.classList.add('show');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.remove('show'), ms);
}

// ---------------------------------------------------------------- views

/**
 * Show one of a set of sibling sections and hide the rest.
 *
 * Pages that load data also carry a spinner; hiding it here means no caller
 * has to remember to, which was a recurring source of a dashboard stuck on
 * "Loading" after an error.
 */
export function showOnly(visibleId, allIds) {
    for (const id of allIds) {
        byId(id)?.classList.toggle('hidden', id !== visibleId);
    }
    byId('loading')?.classList.add('hidden');
}

// ---------------------------------------------------------------- formatting

/** Seconds as mm:ss, for a match clock. */
export function clockText(seconds) {
    const total = Math.max(0, Math.floor(seconds));
    const mm = String(Math.floor(total / 60)).padStart(2, '0');
    const ss = String(total % 60).padStart(2, '0');
    return `${mm}:${ss}`;
}

/**
 * Today where this browser is, as the YYYY-MM-DD a match document holds.
 *
 * Local rather than UTC, and both callers lean on that: a coach in New
 * Jersey opening this at eight in the evening should not be told a match
 * tomorrow is already late.
 */
export function localDate() {
    const now = new Date();
    const pad = (n) => String(n).padStart(2, '0');
    return `${now.getFullYear()}-${pad(now.getMonth() + 1)}-${pad(now.getDate())}`;
}

/** Goal difference and the like, where the sign is the point. */
export const signed = (n) => (n > 0 ? `+${n}` : String(n));

/**
 * "3 points" / "1 point" — pluralisation that reads as a sentence rather than
 * as "1 point(s)". Pass the plural form for anything the -s default gets wrong.
 */
export function plural(count, singular, pluralForm = `${singular}s`) {
    return `${count} ${count === 1 ? singular : pluralForm}`;
}

// ---------------------------------------------------------------- components

/**
 * A headline figure in a bordered box, for the stat grids. `tone` is one of the
 * `.stat` modifiers in shared/styles/components.css: is-good, is-warn, is-muted.
 *
 * `confidence` marks a figure the video pipeline estimated rather than one a
 * human tapped. Numbers from tagging and numbers from footage sit in the same
 * grids, and a coach has no way to tell them apart otherwise — a pass count
 * derived from a half-seen ball looks exactly like a goal somebody pressed a
 * button for.
 */
export function statCard(value, label, tone = '', confidence = null) {
    const el = document.createElement('div');
    el.className = `stat ${tone}`.trim();
    el.innerHTML = '<div class="value"></div><div class="label"></div>';
    el.querySelector('.value').textContent = value ?? '—';
    el.querySelector('.label').textContent = label;
    if (confidence) el.append(confidenceMark(confidence));
    return el;
}

/**
 * The heading over one kind of statistic.
 *
 * Its own element rather than a bare `<h4>` because both shapes of stat list
 * need it — the coach's grid of boxes and the half-time page's column of
 * us-against-them bars — and they should not drift into looking like two
 * different ideas. `note` is for what the figures underneath are a share *of*;
 * putting that once above six boxes beats repeating it in six labels.
 */
export function groupHead(title, note = '') {
    const head = document.createElement('div');
    head.className = 'group-head';
    head.innerHTML = '<h4></h4><p class="group-note"></p>';
    head.querySelector('h4').textContent = title;

    const caption = head.querySelector('.group-note');
    if (note) caption.textContent = note;
    else caption.remove();

    return head;
}

/**
 * One titled block of stat boxes, from a group out of `groupStats`.
 *
 * Anything carrying a confidence mark is muted unless the caller says
 * otherwise: a figure a machine estimated should not sit in the same visual
 * register as a goal somebody pressed a button for, and the mark alone is easy
 * to miss at arm's length.
 */
/**
 * A titled group of figures, as bars where there are two sides and cards where
 * there is one.
 *
 * A row carrying a `kind` is a comparison — the pipeline measured the same
 * thing for both teams — and gets a bar, because the interesting fact about 58%
 * possession is their 42%. A row without one is ours alone (goals we scored,
 * fouls we conceded) and stays a card.
 *
 * The two forms are deliberately different shapes rather than the same box with
 * an extra number in it: a reader should be able to tell at a glance which
 * figures have something to be compared against.
 */
export function statGroup({ title, note = '', rows = [], hidden = [] }, { folded = null } = {}) {
    // `folded` true or false makes the group a disclosure, closed or open; left
    // null it is the plain section every other page draws.
    const foldable = folded != null;
    const section = document.createElement(foldable ? 'details' : 'section');
    section.className = foldable ? 'stat-group fold' : 'stat-group';
    if (foldable) {
        section.open = !folded;
        const summary = document.createElement('summary');
        const peek = document.createElement('span');
        peek.className = 'fold-peek';
        peek.textContent = rows.slice(0, 3)
            .filter((row) => row.value != null)
            .map((row) => (row.kind && row.themValue != null
                ? `${row.label} ${row.value}–${row.themValue}`
                : `${row.label} ${row.value}`))
            .join(' · ');
        summary.append(groupHead(title, note), peek);
        section.append(summary);
    } else {
        section.append(groupHead(title, note));
    }

    const cards = rows.filter((row) => !row.kind);
    const bars = rows.filter((row) => row.kind);

    if (cards.length) {
        const grid = document.createElement('div');
        grid.className = 'stat-grid';
        for (const row of cards) {
            grid.append(statCard(
                row.value,
                row.label,
                row.tone ?? (row.confidence ? 'is-muted' : ''),
                row.confidence,
            ));
        }
        section.append(grid);
    }

    if (bars.length) {
        const list = document.createElement('div');
        list.className = 'tally-list';
        for (const row of bars) {
            list.append(tally(row.label, row.usN, row.themN, row.better, row.confidence, {
                kind: row.kind,
                // The already-formatted figures — '58%', '1.42', '38m'. The raw
                // numbers drive the bar and these drive the text, so a bar can
                // never disagree with the number printed beside it.
                usText: row.value,
                themText: row.themValue,
            }));
        }
        section.append(list);
    }

    // What the stat bar floored or kept off this group, and why (session step
    // 4.6): one line per reason, so a gap is never left for the coach to explain.
    for (const line of [...floorLines(rows), ...hiddenLines(hidden)]) {
        const p = document.createElement('p');
        p.className = 'stat-hidden';
        p.textContent = line;
        section.append(p);
    }

    return section;
}

/**
 * One prepared group into a block the page already ships, and the block
 * off when the group is not there.
 *
 * The counterpart to `statGroup`, which builds a section out of nothing.
 * This one fills markup that is already in the HTML, which is how the
 * coach's view of a player and the player's own season page show the same
 * four blocks without sharing a template.
 *
 * Both pages had written it identically, down to the `row.tone` fallback,
 * and only one of them had given `noteId` a default — the same
 * drift recorded in svg.js. tests/test_duplicate_bodies.py holds the
 * count of repeated function bodies at zero.
 */
export function fillStatGroup(blockId, gridId, group, noteId = null) {
    const block = byId(blockId);
    const grid = byId(gridId);
    if (!block || !grid) return;

    grid.innerHTML = '';
    block.classList.toggle('hidden', !group);
    if (!group) return;

    for (const row of group.rows) {
        grid.append(statCard(row.value, row.label, row.tone || '', row.confidence));
    }
    if (noteId) setText(noteId, group.note);
}

/** Confidence levels, worst first, so a caller can compare them. */
const CONFIDENCE_LEVELS = ['low', 'medium', 'high'];

const CONFIDENCE_TEXT = {
    high: 'Estimated from video. Good coverage — treat as reliable.',
    medium: 'Estimated from video. Patchy coverage — treat as indicative.',
    low: 'Estimated from video. Poor coverage — treat as a rough hint only.',
};

/**
 * The little bar that says "a machine worked this out".
 *
 * Three filled segments rather than a percentage: the underlying uncertainty is
 * not calibrated well enough to justify a number, and printing "67% confident"
 * would claim a precision this pipeline does not have.
 */
export function confidenceMark(level = 'low', note = '') {
    const filled = Math.max(1, CONFIDENCE_LEVELS.indexOf(level) + 1);
    const el = document.createElement('span');
    el.className = `cv-mark is-${level}`;
    el.title = note || CONFIDENCE_TEXT[level] || CONFIDENCE_TEXT.low;
    el.setAttribute('aria-label', el.title);
    for (let i = 0; i < 3; i += 1) {
        const pip = document.createElement('i');
        if (i < filled) pip.className = 'on';
        el.append(pip);
    }
    return el;
}

/**
 * One paired us/them row, drawn as the kind of comparison it actually is.
 *
 * Shared by the half-time view and the coach's match view. The bar matters more
 * than the numbers: at arm's length across a changing room, the gap is visible
 * before either figure is read. Which is exactly why its geometry has to be
 * right — a bar that is easy to read at a glance is a bar that is believed at a
 * glance.
 *
 * Two geometries, chosen by `kind` (see `comparePair` in report.js):
 *
 *   split    — the boundary moves and the track is always full. Correct when
 *              their figure is the rest of ours: possession of the ball, and
 *              counts, where the total is however many there were.
 *   opposed  — each side grows from a fixed centre against its own full of
 *              100%. For a rate, where the two are shares of different
 *              denominators and do not add up at all.
 *
 * Every row was drawn as a split until now, which is how 84% pass accuracy
 * against 71% has been showing as a near dead heat.
 *
 * A count whose lead is smaller than chance would hand out is drawn hollow —
 * see `insideNoise`. Three shots to one is three quarters of the shots and it
 * is also four shots, and the bar is the part a coach reads first.
 *
 * `better` says which direction is good ('high' or 'low'), so fouls conceded
 * and corners won can sit in the same list without one of them being coloured
 * backwards. Null leaves both sides uncoloured, which is the honest answer for
 * a figure like compactness that is not good or bad on its own.
 */
export function tally(label, ours, theirs, better = 'high', confidence = null,
                      options = {}) {
    const { kind = COUNT, usText = null, themText = null } = options;

    const row = document.createElement('div');
    row.className = 'tally';
    row.innerHTML = `
        <span class="t-us num"></span>
        <div class="t-bar">
            <span class="t-half us"><i></i></span>
            <span class="t-half them"><i></i></span>
        </div>
        <span class="t-them num"></span>
        <div class="t-label"></div>`;

    // An em dash rather than a zero for a figure nobody measured. This is the
    // one place the two sides can disagree about whether they exist: the
    // opposition's copy is missing from every report published before both
    // sides were carried.
    const text = (raw, formatted) => (
        formatted != null ? formatted : (raw == null ? '—' : String(raw))
    );
    row.querySelector('.t-us').textContent = text(ours, usText);
    row.querySelector('.t-them').textContent = text(theirs, themText);

    const caption = row.querySelector('.t-label');
    caption.textContent = label;
    if (confidence) caption.append(confidenceMark(confidence));

    const bars = comparePair(ours, theirs, kind);
    const bar = row.querySelector('.t-bar');
    if (!bars) {
        // Nothing honest to draw. The numbers stay; the bar goes, rather than
        // showing a dead heat or an empty track that reads as two zeroes.
        bar.remove();
        row.classList.add('is-flat');
        return row;
    }

    bar.classList.add(`is-${bars.mode}`);
    // Hollow rather than hidden. The split is still the best estimate and
    // removing it would be its own kind of lie; what it must not do is look as
    // solid as a lead that was actually measured.
    row.classList.toggle('is-tentative', Boolean(bars.tentative));
    const [us, them] = bar.querySelectorAll('.t-half');
    if (bars.mode === 'split') {
        // The halves themselves are sized, and each fill is the whole of its
        // half — that is what makes the boundary move.
        us.style.flexGrow = String(bars.us);
        them.style.flexGrow = String(bars.them);
    } else {
        // Equal halves, each filled from the centre outward.
        us.querySelector('i').style.width = `${bars.us}%`;
        them.querySelector('i').style.width = `${bars.them}%`;
    }

    // Colour the side that is ahead where being ahead is good, and the side
    // that is ahead where it is not — but only where that has been earned. The
    // rule is in report.js, where it can be tested without a DOM.
    const called = verdict({
        ours, theirs, usText, themText, better, tentative: bars.tentative,
    });
    if (called) row.classList.add(called);

    return row;
}

/**
 * One track cut into named pieces, with a key underneath.
 *
 * The fourth shape of bar on these pages, and the first that is not about two
 * teams. `tally` draws a claim about a match; this draws the composition of a
 * single quantity — where a whole went, when the whole is the interesting thing
 * and the parts are what it turned out to be made of.
 *
 * Segments arrive already carrying their shares, because deciding what the
 * denominator is is a judgement and belongs in report.js where it can be tested
 * without a DOM. This only draws them.
 *
 * A segment below a couple of percent still gets a visible sliver rather than
 * being rounded out of existence: the key beside it names a real number of
 * seconds, and a key entry with no mark against it is worse than a mark that is
 * slightly too wide.
 */
export function stackBar(segments, options = {}) {
    const { label = '', tone = '' } = options;
    const parts = (segments || []).filter((part) => part && part.share > 0);

    const el = document.createElement('div');
    el.className = 'stack';
    if (tone) el.classList.add(tone);
    if (!parts.length) return el;

    const bar = document.createElement('div');
    bar.className = 's-bar';
    const key = document.createElement('ul');
    key.className = 's-key';

    for (const part of parts) {
        const seg = document.createElement('span');
        seg.className = `s-seg is-${part.key}`;
        seg.style.flexGrow = String(part.share);
        bar.append(seg);

        // The one figure this piece is worth, used twice: once in the key
        // below, and once on the piece itself. Computed here rather than in
        // both places so the track and the key can never disagree.
        const amount = part.text ?? (part.seconds == null ? '' : String(part.seconds));

        // The piece names itself. Everywhere else on these pages a length has
        // its figure printed beside it; here they are in a key underneath, so
        // reading the track means carrying a colour in your head down to the
        // list. The stylesheet dims the other pieces when this one is pointed
        // at, and this is the half that says what the lit one is.
        seg.title = amount ? `${part.label} — ${amount}` : part.label;

        const item = document.createElement('li');
        const swatch = document.createElement('i');
        swatch.className = `is-${part.key}`;
        const text = document.createElement('span');
        text.textContent = part.label;
        const value = document.createElement('b');
        value.textContent = amount;
        item.append(swatch, text, value);
        key.append(item);
    }

    if (label) {
        const caption = document.createElement('div');
        caption.className = 's-label';
        caption.textContent = label;
        el.append(caption);
    }
    el.append(bar, key);
    return el;
}

/**
 * A compact number over a caption, for figures that sit inside a row rather
 * than in their own box. A zero is dimmed so the numbers that mean something
 * carry the eye down a column of matches.
 */
export function figure(value, label, tone = '') {
    const el = document.createElement('div');
    el.className = 'figure';
    el.innerHTML = '<div class="n"></div><div class="k"></div>';

    const n = el.querySelector('.n');
    n.textContent = value;
    if (tone) n.classList.add(tone);
    else if (!value || value === '0') n.classList.add('zero');

    el.querySelector('.k').textContent = label;
    return el;
}

/**
 * One row of a match timeline: clock, a dot on a rail, what happened, and which
 * team it belongs to.
 *
 * Takes finished strings rather than a log entry so this module stays purely
 * about the DOM — deciding what an event *means* is events.js's job.
 * `tone` is '', 'good', 'warn' or 'period'.
 */
export function timelineRow({ clock, text, sideLabel = '', tone = '', onSeek }) {
    // A button only when there is somewhere to go. A row that looks tappable
    // and does nothing is worse than a row that looks like text, and the
    // half-time view renders this list with no video behind it.
    const row = document.createElement(onSeek ? 'button' : 'div');
    row.className = onSeek ? 'tl-row is-seek' : 'tl-row';
    if (onSeek) {
        row.type = 'button';
        row.addEventListener('click', onSeek);
    }
    row.innerHTML = `
        <span class="tl-clock"></span>
        <span class="tl-marker"><span class="tl-dot"></span></span>
        <span class="tl-text"></span>
        <span class="tl-side"></span>`;

    row.querySelector('.tl-clock').textContent = clock;
    row.querySelector('.tl-text').textContent = text;
    row.querySelector('.tl-side').textContent = sideLabel;
    if (tone) row.querySelector('.tl-dot').classList.add(tone);

    return row;
}

/** Yellow/red marks for a set of cards. Never a summed count — a yellow and a
 *  red mean completely different things. */
export function cardChips(yellowCards = 0, redCards = 0, labels = {}) {
    const chips = [
        ...Array(yellowCards).fill('yellow'),
        ...Array(redCards).fill('red'),
    ];
    return chips.map((colour) => {
        const chip = document.createElement('span');
        chip.className = `card-chip ${colour}`;
        chip.title = labels[colour]?.label ?? colour;
        return chip;
    });
}

// ---------------------------------------------------------------- charts

/**
 * Minutes played per match, oldest on the left.
 *
 * Lives here because two pages want the same picture: a player looking at their
 * own season, and a coach looking at one of theirs. A shape answers "are the
 * minutes climbing?" in a way a column of numbers does not, and bars from
 * matches with a goal or an assist are picked out so the good days are
 * findable without reading.
 *
 * Takes report documents — anything with minutesPlayed, goals, assists,
 * matchDate and opponentName. Drawn with a viewBox so one piece of markup
 * scales from a phone to a monitor with no redraw on resize.
 */
export function minutesChart(reports, { fullMatchMinutes = FULL_MATCH_MIN } = {}) {
    const season = reports.slice().reverse();          // oldest first
    const involved = (r) => (r.goals || 0) + (r.assists || 0);
    const minutesOf = (r) => (knownMinutes(r) ? (r.minutesPlayed || 0) : null);
    const longest = Math.max(fullMatchMinutes, ...season.map((r) => minutesOf(r) || 0));

    const W = 100;
    const H = 34;
    const gap = season.length > 1 ? 1.2 : 0;
    const barW = Math.max(1.2, (W - gap * (season.length - 1)) / season.length);

    const svg = svgEl('svg', {
        viewBox: `0 0 ${W} ${H}`,
        preserveAspectRatio: 'none',
        role: 'img',
        'aria-label': `Minutes played in each of ${season.length} matches`,
    });

    // A full-match reference line, so bar heights mean something absolute
    // rather than only relative to each other.
    const fullY = H - (fullMatchMinutes / longest) * H;
    svg.append(svgEl('line', {
        x1: 0, y1: fullY, x2: W, y2: fullY,
        class: 'chart-full-line',
        'vector-effect': 'non-scaling-stroke',
    }));

    season.forEach((report, i) => {
        // A match nobody kept the clock for gets the floor bar and says so,
        // rather than a zero-height one that reads as a match they sat out.
        const minutes = minutesOf(report);
        const height = Math.max(0.6, ((minutes || 0) / longest) * H);

        const classes = ['chart-bar'];
        if (involved(report)) classes.push('scored');
        if (minutes == null) classes.push('unknown');

        const bar = svgEl('rect', {
            x: i * (barW + gap),
            y: H - height,
            width: barW,
            height,
            rx: 0.5,
            class: classes.join(' '),
        });

        const label = svgEl('title');
        label.textContent =
            `${report.matchDate || ''} vs ${report.opponentName || '—'}: `
            + (minutes == null ? 'minutes not recorded' : `${minutes}′`)
            + (involved(report) ? `, ${involved(report)} G+A` : '');
        bar.append(label);

        svg.append(bar);
    });

    return svg;
}

/**
 * A bar per match: how much of it the tracker actually followed one player for.
 *
 * `formNote` says "5 of 8 matches were filmed and tracked long enough to place
 * on a line", which is true and leaves the reader knowing neither which five
 * nor how near the other three came. This is the answer to both.
 *
 * The bar is against the match rather than against the player's own minutes: a
 * substitute followed for all twenty of their twenty minutes has been measured
 * completely, and a full bar beside a starter's would say the two had the same
 * evidence behind them. A match nobody filmed is an empty track rather than a
 * bar of zero length — absent is not zero here either.
 *
 * `thinBelow` is `MIN_POINT_MINUTES` from season.js, passed in rather than
 * imported so this module keeps drawing and stops deciding.
 */
export function coverageStrip(reports, { thinBelow = 10, fullMatchMinutes = FULL_MATCH_MIN } = {}) {
    const host = document.createElement('div');
    host.className = 'coverage-strip';

    for (const report of [...(reports || [])].reverse()) {   // oldest first
        const played = knownMinutes(report) ? (report.minutesPlayed ?? 0) : null;
        const tracked = typeof report?.cvMinutesTracked === 'number'
            ? report.cvMinutesTracked : null;

        const row = document.createElement('div');
        row.className = 'coverage-row';

        const name = document.createElement('span');
        name.className = 'coverage-opp';
        name.textContent = report?.opponentName || 'opponent';

        const track = document.createElement('span');
        track.className = 'coverage-track';
        const bar = document.createElement('span');
        bar.className = `coverage-bar${tracked != null && tracked < thinBelow ? ' is-thin' : ''}`;
        bar.style.width = tracked == null
            ? '0%'
            : `${Math.round(Math.min(1, tracked / fullMatchMinutes) * 100)}%`;
        track.append(bar);

        const value = document.createElement('span');
        value.className = `coverage-value${tracked == null ? ' is-faint' : ''}`;
        value.textContent = tracked == null
            ? 'not filmed'
            : `${Math.round(tracked)}′ of ${played == null ? '—' : `${played}′`}`;

        row.append(name, track, value);
        host.append(row);
    }

    return host;
}

// ---------------------------------------------------------------- team colours

/**
 * Two colours for a squad: a row of common pairings to pick from, and a
 * colour well for each of the shirt and the trim for anything else. Every
 * change calls `onChange` with the new pair, so the page can wear it while
 * the coach is still choosing. A small shirt shows the pair as it will
 * appear, and a line under it says when the two are too close to tell apart.
 */
export function kitPicker({ kit = HOUSE_KIT, onChange = () => {} } = {}) {
    let current = { primary: kit.primary, secondary: kit.secondary };

    const host = document.createElement('div');
    host.className = 'kit-picker';

    const presets = document.createElement('div');
    presets.className = 'kit-presets';
    presets.setAttribute('role', 'group');
    presets.setAttribute('aria-label', 'Common school colours');

    const swatches = KIT_PRESETS.map((preset) => {
        const button = document.createElement('button');
        button.type = 'button';
        button.className = 'kit-swatch';
        button.title = preset.name;
        button.setAttribute('aria-label', preset.name);
        button.style.setProperty('--sw-a', preset.primary);
        button.style.setProperty('--sw-b', preset.secondary);
        button.addEventListener('click', () => set(preset));
        presets.append(button);
        return { button, preset };
    });

    const wells = document.createElement('div');
    wells.className = 'kit-wells';
    const well = (label, key) => {
        const wrap = document.createElement('label');
        wrap.className = 'kit-well';
        const input = document.createElement('input');
        input.type = 'color';
        input.addEventListener('input', () => set({ ...current, [key]: input.value }));
        const span = document.createElement('span');
        span.textContent = label;
        wrap.append(input, span);
        wells.append(wrap);
        return input;
    };
    const shirt = well('Shirt', 'primary');
    const trim = well('Trim', 'secondary');

    const preview = document.createElement('div');
    preview.className = 'player-badge kit-shirt';
    preview.setAttribute('aria-hidden', 'true');
    preview.textContent = '10';
    wells.prepend(preview);

    const warning = document.createElement('p');
    warning.className = 'kit-warning';
    warning.setAttribute('role', 'status');

    function set(next) {
        const primary = normaliseHex(next.primary);
        const secondary = normaliseHex(next.secondary);
        if (!primary || !secondary) return;
        current = { primary, secondary };
        shirt.value = primary;
        trim.value = secondary;
        for (const { button, preset } of swatches) {
            button.setAttribute('aria-pressed',
                String(preset.primary === primary && preset.secondary === secondary));
        }
        warning.textContent = kitWarnings(current).join(' ');
        onChange(current);
    }

    host.append(presets, wells, warning);
    host.value = () => ({ ...current });
    // The first paint is the team's own kit, not a change.
    const quiet = onChange;
    onChange = () => {};
    set(current);
    onChange = quiet;
    return host;
}
