# The bar for showing a stat

Session step 4.6, 30 Nov 2026. The owner answered B1-B7 on the Stat Bar Review
page (https://claude.ai/artifact/Rn7rNSjNJfVbxriK5YDrY6) the same evening, all
seven as recommended. It was built into the run and the coach's pages that night:
see [How it's built](#how-its-built).

Every video stat on a coach's match page ends up in one of three states:

- **Shown**: as a number.
- **Floor**: "the video saw at least N". Used when what the video finds is
  real but it misses some.
- **Hidden**: with a one-line reason in its place.

The run picks the state on every match from its own measures, so a number
that misses the bar is never shown as fact and nobody has to watch.

The 23 stats are the ones picked in D10 ([stat-dictionary.md](stat-dictionary.md)).
The Woodbridge figures are from the schema 19 run (`PitchIQ-data/s4-4/after/wbt_report.json`).
In it, ours (team_a) is the lighter kit: white, SB, the side that scored 3.

## Two layers

1. **The stat's bar.** This is measured once, on tagged halves: how close to
   the tagged truth a stat must come before it's shown on any match. Only
   halves the rule was not tuned on count. Those are the held-out halves
   (nb2, pi1, wh1, co1, wb2 = wbt2, wbr2), or tagging made after the rule was
   fixed, such as the 180 pass clips.
   - **A count** (shots, passes, crosses, ...):
     - It must find at least 2 in 3 of the real ones (recall).
     - At least 9 in 10 of what it finds must be real and given to the
       right team (precision).
     - If it meets precision but not recall, it's shown as a floor.
     - If it fails precision, it's hidden.
     - This needs at least 30 checked finds. With fewer, the stat counts as
       unchecked.
   - **A share or rate** (possession, pass accuracy): within 10 points of the
     tagged figure on each held-out half, measured on enough moments that the
     tagged figure itself is pinned to about 10 points.
   - **A stat with no tagged check yet:** hidden until it has one (B1).
2. **The match's gate.** This is checked on every run, from the 3.8
   self-checks (`pitchiq/run_checks.py`) and the coverage shares already in the
   report. A stat that passed its bar is still hidden on a match whose gate
   fails, and the check's own sentence is the reason (B7).

Both layers are needed. On Woodbridge the halves self-check passes: the page's
possession is 52% then 51.5%. But the tagged possession swung from 71% to
about a third. A self-check sees a run that went wrong. It can't see a stat
that's wrong in a steady way.

## What there is to check against

- **The Shot and Pass Lab on Woodbridge** (answered 27-29 Nov):
  - 23 shots tapped: white 12, red 11. Results: 5 goals, 8 saved, 4 over,
    4 wide, 2 blocked.
  - 131 pause checks: where the ball is, who has it, and on every third
    check the map's player rings (1,321 solid rings marked).
- **The 180 pass clips** (every pass the pipeline found in minutes 10-20 of
  each half): not answered yet. They would give the precision of passes (real,
  right team) and whether the seen result is right. They can't give recall.
- **The Shot Clip Lab** (pi1, pi2, wh1 live; 330 more clips on disk): 8 clips
  answered so far.
- **The Possession Lab:** wbr1 is answered (El Chato matched the half's 63%).
  wbr2 (held out) is not answered.
- **Nothing tagged** for touches, crosses, interceptions, pressing, the
  keepers' distribution or claims, or running.

## The 23 stats on Woodbridge

| Stat | Tagged | The run | Bar | Gate on each match | Woodbridge under it |
|---|---|---|---|---|---|
| **Possession** | White had it at 22 of 31 held moments in the first half (53-84%) and 4 of 11 in the second (15-65%). Too few moments for a 10-point check. | 52% / 51.5%. A team is named at only 10 of 42 held moments, never the wrong one. | Share, within 10 points per held-out half. Checked on the D8 model (El Chato or Playmakers) on wbr2. | Possession spells average 5-40 s. | **Hidden.** Spells average 3.6 s (524 spells). |
| **Touches** | Not tagged. The ball's ring was missing at 43 of 107 moments the ball was in view. | 547 / 536 | Count | Ball seen share no lower than on the halves that set the bar. | **Hidden** (unchecked) |
| **Possessions and how far they got** | Not tagged | 257 / 267 spells | With possession | Possession spells | **Hidden.** Spells 3.6 s. |
| **Passes** | Not tagged (180 clips waiting) | 335 / 333, 53% / 57% with no seen result | Count, on the pass clips. A floor until recall can be measured. | None beyond the bar | **Hidden** (unchecked) |
| **Pass accuracy** | Not tagged | No rate: 47% / 43% of results seen | Seen results right on 9 in 10 of the pass clips | At least half a side's passes have a seen result (24 Nov rule) | **Hidden**, as today |
| **Progressive passes** | Not tagged | 4 / 4 | Follows passes (completed passes only, D2) | As pass accuracy | **Hidden**, as today |
| **Played forward / long** | Not tagged | by direction and length | Follows passes | As pass accuracy | **Hidden** |
| **Switches of play** | Not tagged | 5 / 9 | Follows passes | As pass accuracy | **Hidden** |
| **Passing network** | Not tagged | from completed passes | Follows passes | As pass accuracy | **Hidden** |
| **Crosses** | Not tagged | 5 / 7 | Count. The pass clips hold a few. | Camera check | **Hidden** (unchecked) |
| **Shots** | 23 (12 / 11) | 3 (2 / 1), all 3 real: 13% found | Count, on the Shot Clip Lab's held-out halves | Goals check | **Hidden.** 13% found. |
| **Shots on target** | 13 (5 goals, 8 saved) | 3 | Count, plus the result right on 8 in 10 found | Goals check | **Hidden**, as today (D7) |
| **xG** | 5 goals | 0.17 / 0.03 = 0.20, on 3 of 23 shots | Only when shots are **shown** (recall met). xG of missed shots is simply absent. | Goals check | **Hidden** |
| **Interceptions** | Not tagged | 48 / 48 | Count. The pass clips check part of it: a pass that went to the other side. | None beyond the bar | **Hidden** (unchecked) |
| **PPDA** | Not tagged | 1.95 / 2.24 | Both sides of the ratio must pass as counts | A value in a football range. Pro sides usually sit about 6-15. | **Hidden.** About 2 says the actions counted aren't the standard's. |
| **Lost in own third** | Not tagged | 16 / 25 | Count | Camera check | **Hidden** (unchecked) |
| **Compactness and defensive line** | Rings: 1,193 of 1,321 solid rings right (90%) | Compactness 13.0 / 12.1 m, line at 46.7 / 39.1 m | Solid rings at least 85% right on the lab checks | Players seen at least 70% of the time, and the camera check | **Shown.** Seen 87% / 84%. |
| **Where each team stood** | As above | Heatmaps and thirds | As above | As above | **Shown** |
| **Where each player played** | Not tagged per player | 774 player rows. The longest covers 9.5 of 94 minutes. | Only for a player whose rows player ID joined to a name, tracked for at least 70% of their minutes | As compactness | **Hidden** for every player |
| **Saves and save %** | 8 saved | 1 save found | As shots on target. Save % only when shots on target are shown. | Goals check | **Hidden**, as today (D7) |
| **Distribution accuracy** | Not tagged | No rate (few seen) | Follows pass accuracy | As pass accuracy | **Hidden** |
| **Claims and sweeping** | Not tagged | from crosses and keeper events | Count | Camera check | **Hidden** (unchecked) |
| **Distance and m/min** | Not tagged | Fragments, as above | Distance: a named player tracked for at least 70% of their minutes. Before 4.6 that rule (`TRACKED_SHARE_FLOOR`) only added a note. m/min: at least 20 tracked minutes. | Camera check | **Hidden** for every player |

The goals are the coach's tags, so they're not among the 23. The video also
finds them from kick-offs: 5 of 5 on Woodbridge, each given to the right team.
The goals self-check (3-2 against the logged score) agrees.

**Woodbridge under these bars: 2 of the 23 shown** (team shape, and where each
team stood), plus the score. The other 21 are hidden. Each one says why, and
what would bring it back:

| Brings back | Stats |
|---|---|
| The 180 pass clips answered | Passes, as a floor. Pass accuracy if the seen results hold up. Part of interceptions and crosses. |
| The D8 possession model passing on wbr2 | Possession, possessions and how far they got |
| The Shot Clip Lab's held-out halves | Shots, on target, saves, as floors if precision holds |
| Player ID joining rows to names in the pipeline | Where each player played, distance, m/min |

## Decisions

Each had a recommendation. The owner answered all seven on 30 Nov (21:54-22:06),
all as recommended, with no notes.

| # | Question | Recommendation | Answer (30 Nov) |
|---|---|---|---|
| B1 | **The shape of the bar** | Three states (shown, floor, hidden), picked by the run. Counts: at least 9 in 10 real for a floor, plus 2 in 3 found to show the number. Shares: within 10 points. Measured on halves the rule wasn't tuned on, from 30 checked finds. A stat with no check yet is hidden. The alternative is "shown, labelled not checked". That would put 6 more Woodbridge stats on the page: touches, passes, crosses, interceptions, lost in own third and claims. | As recommended. |
| B2 | **Possession, touches, possessions** | Hidden until the D8 model passes within 10 points on wbr2. After that, hidden on any match whose possession-spell check flags. | As recommended. |
| B3 | **Shots, on target, xG, saves** | Hide the counts. Keep the shots the video saw on the shot map, labelled "shots the video saw; it misses most". Floors once the Shot Clip Lab's held-out halves show 9 in 10 real. xG only when shots are shown in full. | As recommended. |
| B4 | **Passing and defending** (passes, accuracy, progressive, forward / long, switches, network, crosses, interceptions, PPDA, lost in own third, keeper distribution, claims) | Hidden until checked. The 180 pass clips are the next check: answer them, and passes come back as a floor if 9 in 10 are real. Keep the 24 Nov half-seen rule for accuracy and everything built on completed passes. | As recommended. |
| B5 | **Team shape** (compactness and line, where each team stood) | Shown when players are seen at least 70% of the time and the camera check doesn't flag. Woodbridge: shown. | As recommended. |
| B6 | **Per player** (where each player played, distance, m/min) | Only for a player whose rows player ID has joined to a name. Distance at 70% of their minutes tracked (hidden below, where today it only gets a note). m/min from 20 tracked minutes. Woodbridge: none. | As recommended. |
| B7 | **The self-checks as gates** | A flag hides what stands on it. Goals vs the logged score: the video's goals, shots, on target, xG and saves, with the coach's score shown. Possession spells: the possession family. Camera vs venue: everything placed on the pitch. Halves unlike each other or the air share out of range: a label on the match's video stats, since a game can be odd. No logged score means "not checked", which is said beside the goals. | As recommended. |

## How it's built

Built 30 Nov, after the answers.

**The run.** `pitchiq/stat_bar.py` holds each stat's bar (`BARS`) and the match's
gates. `process_match` writes the result into the report as `stat_bar`, right
after the self-checks:

- `stats`: each stat's `state` (`shown`, `floor` or `hidden`) and its `text`.
- `label`: the odd-match sentence, or null.

A stat its bar hides keeps the bar's reason even when a gate fails too. The run's
log says how many of the 23 are shown.

The gates:

| Gate | What it hides |
|---|---|
| Goals check flags | The goals family |
| Possession check flags | The possession family |
| Camera check flags | Every stat placed on the pitch |
| Players seen under 70% on either side (unknown counts as under) | Shape, where each team stood, where each player played |
| Over half a side's passes have no seen result | Everything built on passes |
| PPDA outside 4-25 | PPDA |
| Halves or air share out of range | Nothing: they label the match instead |

The pass and PPDA gates are coded and tested, but their stats are hidden by
their bar until the pass clips check them.

**Publish.**
- The summary carries the bar as `statBar`.
- A report from before the bar gets one worked out at publish from its
  self-checks. An old report has none, so no gate fails and the goals say "not
  checked".
- Each player's report goes out with a hidden stat's fields set to null. A
  player never reads the team document, and this keeps their page from showing
  what the coach's hides.

**The coach's pages** read the bar through `shared/report-bar.js`:
- **Team stats.** A hidden row loses its figures. Its group ends with a line
  saying "Not shown:", the stats, and the reason. A floor row reads "at least N".
  The odd-match label sits above the stats.
- **Match play.** Each block is hidden when its stat is:
  - the team map, by where each team stood;
  - the positions, by touches;
  - the shape, by where each player played;
  - the passing network;
  - pressing, by PPDA;
  - the subs' possession, by possession.
- **Shot map.** As a floor it draws the shots the video saw, one size, with
  "Shots the video saw. It misses most." It shows no xG, and the xG check block
  is hidden while xG is.
- **Reads.** The written reads and the half-time tallies skip hidden stats.
- **Old reports.** A report with no `statBar` draws as it always did.

**Per player (B6), on the site.** Only the site has the sub log, so these rules
live there:
- **Distance:** only for a player tracked for at least 70% of their filmed
  minutes. An unknown share hides it too. This applies on the player's page and
  in the season total.
- **m/min:** from 20 tracked minutes (`MPM_MIN_MINUTES`), which is also the
  season chart's floor.
- **Where each player played:** only for players tracked for 70% of their
  minutes.

**Not drawn yet.** No page draws the video's own goals. So the goals' state, and
the "not checked" note when no score was logged, have no place on a page until
one does.

**Woodbridge under the build** (schema 19 report, the self-checks as the run
makes them):
- All five self-checks ran:
  - goals 3-2, as given;
  - halves alike;
  - air 16.5% / 19.6%;
  - camera where wb1 and wbr1 stood;
  - possession flags (524 spells of 3.6 s), which hides what its bar already
    hides.
- The run shows 4 of 23: shape, where each team stood, where each player
  played, and running. The shot map is a floor.
- The last two of those four are per player. No Woodbridge player was tracked
  for 70% of their minutes, so the coach's page shows 2 of 23, as planned.
