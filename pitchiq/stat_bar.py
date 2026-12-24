"""The bar for showing a stat: on every match, each video stat is shown, a floor, or hidden.

Session step 4.6 (docs/stat-bar.md; the owner's B1-B7, answered 30 Nov 2026). Two layers:

- **The stat's bar** (`BARS`), measured once on tagged halves the rules were not tuned on.
  It is the most a stat can be on any match. A count is shown when it finds 2 in 3 of the
  real ones with 9 in 10 of its finds real (a floor when only the second holds); a share is
  shown within 10 points of the tags; a stat with no tagged check is hidden (B1).
- **The match's gate** (`stat_bar`), checked on every run from the self-checks
  (`run_checks`) and the coverage shares already in the report. A stat that passed its bar
  is still hidden on a match whose gate fails, with the check's own sentence as the reason
  (B7). Two checks that say a game was odd rather than wrong (halves, air) put a label on
  the match's video stats instead.

`process_match.self_check` writes the result into the report as `stat_bar`:
`{version, stats: {key: {state, text}}, label}`. `text` is the reason a stat is hidden,
the label a floor carries, or a note on a shown one ('' when there is nothing to say). The
coach's pages (`shared/report-bar.js`) hide, floor or label from it, and treat a report
without it as before.

The per-player rules of B6 (a named player, distance at 70% of their minutes tracked,
m/min from 20 tracked minutes) need the sub log, which only the site has, so they live
there (`shared/report-bar.js`, `shared/report-clock.js`).

When a check lands (the 180 pass clips, the Shot Clip Lab's held-out halves, the D8
possession model on wbr2), its stats' entries in `BARS` change here and in
docs/stat-bar.md together.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

VERSION = 1
SHOWN, FLOOR, HIDDEN = 'shown', 'floor', 'hidden'

# Players seen at least this share of the time, each side, for team shape and positions
# (B5; `field_position.seen_share`, from the map). Woodbridge: 87% and 84%.
SEEN_SHARE = 0.7
# A side's PPDA outside this range says the actions counted are not the standard's (B4).
# Professional sides usually sit about 6-15; the range is wide on purpose, as the
# self-checks' are. Woodbridge: 1.95 and 2.24.
PPDA_RANGE = (4.0, 25.0)

UNCHECKED = 'Not checked against a tagged game yet.'
PASSES = 'Built on passes, which are not checked against a tagged game yet.'
POSSESSION = ('The video’s possession is not checked yet: it can be more than 10 points '
              'off the tagged share.')  # fmt: skip
SHOTS = 'The video finds only some of the shots: 3 of 23 on a tagged game.'
XG = 'Shown only when the video finds the shots: 3 of 23 on a tagged game.'
SHOT_MAP = 'Shots the video saw. It misses most.'


@dataclass(frozen=True)
class Bar:
    state: str
    text: str = ''
    placed: bool = False  # stands on where things are on the pitch: the camera check gates it
    family: str = ''  # 'possession', 'goals', 'passes' or 'shape': the gate it shares


# Every video stat on the coach's pages, by the key the pages use. The 23 the owner picked
# (D10, docs/stat-dictionary.md) are first; the ten not picked follow. The evidence behind
# each line is in docs/stat-bar.md, "The 23 stats on Woodbridge".
BARS: dict[str, Bar] = {
    # On the ball (B2): hidden until the D8 model is within 10 points on wbr2.
    'possession': Bar(HIDDEN, POSSESSION, family='possession'),
    'touches': Bar(HIDDEN, UNCHECKED, family='possession'),
    'possessions': Bar(HIDDEN, POSSESSION, placed=True, family='possession'),
    # Passing (B4): the 180 pass clips are the next check.
    'passes': Bar(HIDDEN, UNCHECKED, family='passes'),
    'pass_accuracy': Bar(HIDDEN, PASSES, family='passes'),
    'progressive': Bar(HIDDEN, PASSES, placed=True, family='passes'),
    'forward_long': Bar(HIDDEN, PASSES, placed=True, family='passes'),
    'switches': Bar(HIDDEN, PASSES, placed=True, family='passes'),
    'network': Bar(HIDDEN, PASSES, placed=True, family='passes'),
    'crosses': Bar(HIDDEN, UNCHECKED, placed=True),
    # Attacking (B3): the counts are hidden and the seen shots stay on the map, labelled.
    'shots': Bar(HIDDEN, SHOTS, placed=True, family='goals'),
    'on_target': Bar(HIDDEN, SHOTS, family='goals'),
    'xg': Bar(HIDDEN, XG, placed=True, family='goals'),
    'shot_map': Bar(FLOOR, SHOT_MAP, placed=True, family='goals'),
    # Defending (B4).
    'interceptions': Bar(HIDDEN, UNCHECKED),
    'ppda': Bar(HIDDEN, UNCHECKED, placed=True),
    'lost_own_third': Bar(HIDDEN, PASSES, placed=True, family='passes'),
    # Shape and position (B5, B6): 1,193 of 1,321 solid rings right (90%) on Woodbridge.
    'shape': Bar(SHOWN, placed=True, family='shape'),
    'team_position': Bar(SHOWN, placed=True, family='shape'),
    'player_position': Bar(SHOWN, placed=True, family='shape'),
    # Keepers (B3, B4).
    'saves': Bar(HIDDEN, SHOTS, family='goals'),
    'distribution': Bar(HIDDEN, PASSES, placed=True, family='passes'),
    'claims': Bar(HIDDEN, UNCHECKED, placed=True),
    # Running (B6): per named player, on the site.
    'running': Bar(SHOWN, placed=True),
    # Not picked in D10: no check is planned, so hidden (B1).
    'carries': Bar(HIDDEN, UNCHECKED, placed=True),
    'territory': Bar(HIDDEN, POSSESSION, placed=True, family='possession'),
    'entries': Bar(HIDDEN, PASSES, placed=True, family='passes'),
    'tackles': Bar(HIDDEN, UNCHECKED),
    'recoveries': Bar(HIDDEN, UNCHECKED),
    'duels': Bar(HIDDEN, UNCHECKED),
    'top_speed': Bar(HIDDEN, UNCHECKED, placed=True),
    'sprints': Bar(HIDDEN, UNCHECKED, placed=True),
    'bursts': Bar(HIDDEN, UNCHECKED, placed=True),
    # The video's goals, from kick-offs. Not among the 23 (the coach tags goals), but on the
    # page where no score was tagged, so they stand on the goals check like the shots.
    'goals': Bar(SHOWN, family='goals'),
}

# The 23 the owner picked (D10), in the order of docs/stat-bar.md.
PICKED = (
    'possession', 'touches', 'possessions', 'passes', 'pass_accuracy', 'progressive',
    'forward_long', 'switches', 'network', 'crosses', 'shots', 'on_target', 'xg',
    'interceptions', 'ppda', 'lost_own_third', 'shape', 'team_position', 'player_position',
    'saves', 'distribution', 'claims', 'running',
)  # fmt: skip

# Shown per player, and then only for a player the video held for 70% of their filmed
# minutes (B6). The run can't tell who that is, since the minutes on the pitch come from
# the sub log on the site, so the site applies it (`shared/report-bar.js`).
PER_PLAYER = ('player_position', 'running')


def _sentence(text: str) -> str:
    text = text.strip()
    return text[:1].upper() + text[1:] + ('' if text.endswith('.') else '.')


def _possession_reason(text: str) -> str:
    """The possession check's sentence (`run_checks.possession`) in a coach's words, with its
    numbers: '594 spells, 4.5 s each on average: under 5 s, the ball is lost too often ...'."""
    m = re.match(r'(\d+) spells, ([\d.]+) s each on average: (under|over) ', text)
    if not m:  # a sentence this does not know: the check's own, said plainly
        return 'Possession is not trusted here: ' + text.replace(': ', ' - ', 1)
    n, secs, which = m.groups()
    if which == 'under':
        return (f'The video lost sight of the ball so often that possession came out as {n} '
                f'very short stretches of about {secs} seconds')  # fmt: skip
    return (f'The video kept a player on the ball through stoppages, so possession came out as '
            f'{n} stretches of about {secs} seconds')  # fmt: skip


def _gates(report: dict, checks: dict) -> dict[str, str]:
    """This match's gates: what fails, by family or key, with the sentence that says why."""
    out: dict[str, str] = {}
    goals, poss, cam = (checks.get(k) for k in ('goals', 'possession', 'camera'))
    if goals and goals.get('ok') is False:
        out['family:goals'] = _sentence(goals['text'])
    if poss and poss.get('ok') is False:
        out['family:possession'] = _sentence(_possession_reason(poss['text']))
    if cam and cam.get('ok') is False:
        out['placed'] = _sentence('the camera check failed: ' + cam['text'])
    teams = [(report.get('teams') or {}).get(t) or {} for t in ('team_a', 'team_b')]

    seen = [(t.get('field_position') or {}).get('seen_share') for t in teams]
    if any(s is None for s in seen):
        out['family:shape'] = 'How often the players were seen was not measured.'
    elif min(seen) < SEEN_SHARE:
        out['family:shape'] = (f'Players were seen only {100 * min(seen):.0f}% of the time; '
                               f'this needs {100 * SEEN_SHARE:.0f}%.')  # fmt: skip

    # The 24 Nov rule: no rate, and nothing built on completed passes, when over half a
    # side's passes have no seen result.
    for t in teams:
        tried, unknown = t.get('passes_attempted') or 0, t.get('passes_unknown') or 0
        if tried and unknown > tried / 2:
            out['family:passes'] = 'Over half of a side’s passes had no visible result.'
            break

    lo, hi = PPDA_RANGE
    odd = [t['ppda'] for t in teams if t.get('ppda') is not None and not lo <= t['ppda'] <= hi]
    if odd:
        out['ppda'] = (f'PPDA of {min(odd, key=lambda v: abs(v - 10)):.1f} is outside a football '
                       f'range ({lo:.0f}-{hi:.0f}): the actions counted are not the standard’s.')  # fmt: skip
    return out


def stat_bar(report: dict, self_checks: list[dict] | None = None) -> dict:
    """Every stat's state on this match: its bar, then this match's gates.

    `self_checks` is `run_checks.as_json(...)`. A stat's own bar decides first, since no
    match can bring back a stat that has not been checked; a gate that fails hides a stat
    its bar would show, and its sentence becomes the reason. A stat of the possession family
    that its bar already hides takes the possession gate's sentence too when it fails: that
    is the reason the coach can act on (the video lost the ball), and it is true as well as
    "not checked yet"."""
    checks = {c['key']: c for c in self_checks or []}
    gates = _gates(report, checks)
    stats = {}
    for key, bar in BARS.items():
        state, text = bar.state, bar.text
        if state == HIDDEN and bar.family == 'possession' and gates.get('family:possession'):
            text = gates['family:possession']
        if state != HIDDEN:
            why = (gates.get(key) or (bar.family and gates.get(f'family:{bar.family}'))
                   or (bar.placed and gates.get('placed')))  # fmt: skip
            if why:
                state, text = HIDDEN, why
        stats[key] = {'state': state, 'text': text}

    goals = checks.get('goals')
    if stats['goals']['state'] == SHOWN and (goals is None or goals.get('ok') is None):
        stats['goals']['text'] = 'Not checked: no score was logged to check them against.'

    odd = [c['text'] for k in ('halves', 'air') if (c := checks.get(k)) and c.get('ok') is False]
    label = None
    if odd:
        label = ('This match’s video stats look unusual, so read them with care: '
                 + '; '.join(odd) + '.')  # fmt: skip
    return {'version': VERSION, 'stats': stats, 'label': label}


# The per-player fields (`publish_to_firestore.player_report_fields`, after the `cv` prefix)
# and the stat each stands on. A player never reads the team document, so a hidden stat's
# fields go out as null. `shared/report-bar.js::PLAYER_FIELDS` is the twin, for the site's
# own publish; `tests/test_stat_bar.py` holds the two together.
PLAYER_FIELDS = {
    'Touches': 'touches',
    'TouchTimes': 'touches',
    'PassesAttempted': 'passes',
    'PassesCompleted': 'pass_accuracy',
    'PassesUnknown': 'pass_accuracy',
    'Carries': 'carries',
    'Tackles': 'tackles',
    'Interceptions': 'interceptions',
    'Recoveries': 'recoveries',
    'Shots': 'shots',
    'Xg': 'xg',
    'ShotMap': 'shot_map',
    'DistanceM': 'running',
    'TopSpeedKmh': 'top_speed',
    'SprintCount': 'sprints',
    'Accelerations': 'bursts',
    'TopAcceleration': 'bursts',
    'Heatmap': 'player_position',
}


def hidden(bar: dict | None, key: str) -> bool:
    return bool(bar) and (bar['stats'].get(key) or {}).get('state') == HIDDEN


def barred_fields(prefix: str, bar: dict | None, fields: dict) -> dict:
    """A player's fields with each hidden stat's fields nulled; the seen shots lose
    their xG when xG is hidden, so the player's map draws them one size."""
    if not bar:
        return fields
    out = dict(fields)
    for suffix, key in PLAYER_FIELDS.items():
        if prefix + suffix in out and hidden(bar, key):
            out[prefix + suffix] = None
    shots = out.get(prefix + 'ShotMap')
    if shots and hidden(bar, 'xg'):
        out[prefix + 'ShotMap'] = [s | {'xg': None, 'xg_header': None} for s in shots]
    return out


def shown(bar: dict, keys: list[str] | None = None) -> list[str]:
    """The keys shown in full (`keys` defaults to the 23 picked)."""
    return [k for k in keys or PICKED if bar['stats'][k]['state'] == SHOWN]
