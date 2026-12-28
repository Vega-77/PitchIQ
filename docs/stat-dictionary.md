# Stat dictionary

What every number on the coach, player and half-time pages claims, the rule
that makes it, what it is built from, and how the data providers define the
same thing. Where one camera can't support the standard definition, it says so.

Written for session step 4.1, the first step of goal 4 ("correct stats"). Rows
marked **Decide** need the owner's call before 4.2 changes any code. They are
gathered at the end under [Decisions](#decisions).

**Standard definitions** are paraphrased from two sources:
- **Opta**: "Opta Football Stats Definitions", Opta Analyst (Stats Perform),
  theanalyst.com/articles/opta-football-stats-definitions, read 24 Nov 2026.
- **StatsBomb**: "StatsBomb Open Events Structure and Data Specification
  v4.0.0", the hudl/open-data repository, doc/.

Neither source defines everything, and a gap is noted as "not defined".

## Verdicts

| Verdict | Meaning |
|---|---|
| **Same** | Our rule is the standard one, up to how well we measure it. |
| **Close** | The same idea, approximated from what one camera sees. The approximation is named. |
| **Differs** | The rule itself departs from the standard in a way code can fix. The fix goes to 4.2, or to 4.4 for shots. |
| **Can't** | The standard needs something our footage doesn't record, such as the ball's height, the referee's whistle or a shirt number. |
| **Ours** | No provider defines it. It's our own measure, and the rule is the definition. |
| **Tagged** | Typed by a coach on the touchline, not measured from video. |

## What every video stat stands on

Each video figure on the pages comes from this chain, and each step's
limits pass to everything after it. Since step 2.10 (`4d4e65f`) the chain
reads the map, not the video: `pitchiq/map_table.py` builds the frame table
from the map's players and the v17 ball.

1. **Players.** Each player's position in metres at every frame, with the
   team from kit colour and keepers and referees marked (`map_table.py`).
   Players who leave the camera's view are missing for that time.
2. **Ball.** The v17 ball on the ground plane (`ball17`). Ground the 3D fit
   can't vouch for is "unsure" and carries no stats. The ball is missing for
   a large share of frames, mostly because the detector misses it, and a
   missing ball is unknown, never dead.
3. **Touches** (`pitchiq/touches.py`). A player is within 1.2 player heights
   of the ball (about 2.2 m; `TOUCH_RADIUS_PH`, line 32) as the ball's motion
   changes:
   - it turns at least 30° (`TURN_THRESHOLD_DEG`), or
   - its speed changes by at least 3 player heights a second (`ACCEL_THRESHOLD_PH_S`).

   Detections closer than 0.25 s apart are merged. A ball gap of more than 12
   frames (`MAX_GAP_FRAMES`, 0.4 s) breaks the chain.
4. **Events** (`pitchiq/events.py`, `derive_events`, line 561). Each pair of
   consecutive touches becomes a pass, a defensive action, or nothing. A run
   of touches by one player is a carry. A struck touch whose ball heads into
   the goal mouth is a shot. A kick-off in the middle of a half is a goal for
   the other team (`pitchiq/kickoffs.py`, since 4.4). Who counts as "the same
   player" comes from the identity clusters, so wrong joins in player ID move
   events between people.
5. **Rollups** (`pitchiq/report_export.py`: `team_stats` line 407,
   `track_stats` line 615). These are counts and ratios of those events,
   published in `cvStats/summary` (see [report-schema.md](report-schema.md)).

The things one fixed or panning camera can never give us decide most of the
**Can't** rows:
- the ball's height: headers, aerial duels, over the bar, lofted passes,
  claims against punches;
- the referee's decisions: fouls, offside, cards, restarts (these are tagged
  instead);
- dead time, unless the coach tagged the log;
- who a player is, beyond what player ID joins from look and numbers.

## Possession and territory (Team block, "Possession")

| Stat | Our rule and inputs | Standard | Verdict |
|---|---|---|---|
| **Possession** / **Possession, ball in play** — share of the time each side had the ball. | `pitchiq/possession.py`. The holder is the player nearest the ball, within 1.0 player height (`POSSESSION_RADIUS_PLAYER_HEIGHTS`, line 39) and at least 0.5 player heights closer than the nearest opponent (line 110). Spells of 0.6 s or more (line 43). Share = team seconds / both teams' seconds (`live_s`, line 83). Contested time and time with no ball drop out of both. Each half publishes the seconds as `possession_s`, and the **match** figure is each team's seconds over both teams' seconds across the two halves (`cached_report._possession`, schema 23), not a mean of the halves' shares by length; when a half had no ball to follow (no share) the match figure is a dash, not the other half's. Dead time drops out only with a tagged log, and the label then says "ball in play". | Opta: a possession is a run of one team's sequences, ending when the opponent gains control. The page doesn't say how possession % is worked out. StatsBomb: a possession is a stretch with the ball in play and one team in control. | **Differs.** Our rule only names a holder while someone is on the ball, but people count a team as in possession through its passes. On wbr1's 120 Possession Lab answers (step 3.4), the answers give white 63% of team time and 44% of the half dead. Our rule gives 52% and says "nobody" at 107 of 117 moments. El Chato's model matches the split, at 63%, and Playmakers' is also being weighed. **Decide** D8. |
| **Touches** — times a side's players touched the ball. | Count of touches (above). | Opta: the sum of every event where a player touches the ball. Losing events, such as aerial lost, don't count. | **Close.** Different unit: we count every change of the ball's motion near a player, so a dribble is several touches where Opta has one carry. A missing ball loses touches. It reads high in dribbles and low where the ball is lost. |
| **Carries** | A run of 2 or more consecutive touches by one player that moved the ball 5 m or more, ending wherever the ball was unseen between two touches (`touches.gap_between`; `_carries`, line 941; `MIN_CARRY_M`, line 196). Null without a calibration, since nothing measures the run. | Opta: a player moves the ball 5 m or more. StatsBomb: a player controls the ball at their feet, moving or standing still. | **Same** since 4.2 (D3), up to the ball's position. |
| **Possession in own / middle / opposition third** — where the ball was while each side had it (shown as "Possession in own third" and so on, to tell them from the players' "Time in own third" below; "Own third" until 2026-12-23). | `pitchiq/territory.py`: the ball's third while the side holds it, as a share of that side's own possession. Needs a calibration and a known direction of play. The **match** figure weights each half's shares by the seconds they are shares of (`territory.seconds`, `cached_report._territory`, schema 25), so it is third seconds over seconds, not a mean weighted by possession share times the half's length; when a half has no territory seconds it is a dash, not the other half's. | Not defined by either. "Territory" and "field tilt" in the trade use touches or passes by third. | **Ours.** It inherits possession's moment errors. |

## Phases of play (Team block, "Phases")

From `pitchiq/possession_sequences.py`.

| Stat | Our rule and inputs | Standard | Verdict |
|---|---|---|---|
| **Possessions** | A side's consecutive events with no gap over 5 s (`MAX_GAP_S`, line 28). | Opta: consecutive sequences of one team until the opponent gains control. StatsBomb: a new possession also starts after a stoppage, even for the same team. | **Differs.** A 5 s gap is often the tracker or the ball going missing, which splits one possession in two. We don't split at stoppages unless they're tagged. The count is not comparable to a provider's. |
| **Reached midfield / Reached the final third** | Share of possessions whose furthest point reached that third. | Not defined. | **Ours.** |
| **Ended in a shot** | Share of possessions whose last event was a shot. | Not defined. | **Ours.** It is only as good as Shots, which undercount (see below). |
| **Out from the back** | Of the possessions that started in the side's own third, the share that reached midfield. | Not defined. | **Ours.** |
| **Passing at the back / in midfield / up front** | Completed passes / passes with a seen result, by the third each pass started in; no rate when more than half went unseen (`known_rate`, `events.py` line 72). | See Pass accuracy. | **Close** since 4.2 (D1), as Pass accuracy. |

## Passing (Team block, Players table, half-time)

| Stat | Our rule and inputs | Standard | Verdict |
|---|---|---|---|
| **Passes attempted** | Consecutive touches by two different players (`_between`, line 748), where the ball moved at least 1 player height and no faster than 12 player heights a second (lines 117, 136). A burst of claims within 0.7 s and 5 player heights is one pass (line 674). Restarts count too, because nothing tells them apart without a tagged log. | Opta: any attempted ball to a teammate, including goal kicks and set pieces played as passes. Crosses, keeper throws and throw-ins are excluded. StatsBomb counts throw-ins and keeper throws as passes, by pass type. | **Close.** Throw-ins and throws count, as in StatsBomb. Deflections, clearances and blocked shots that reach someone also count as passes. |
| **Pass accuracy** (Team, half-time, player season, form chart) | Completed / passes with a seen result (`known_rate`, `events.py` line 72; `passRate` in `shared/report-format.js`). A pass is completed when the next touch is a teammate's, incomplete when it is an opponent's, and unknown when the ball was lost in between or either team is unknown. No rate when more than half are unknown. The page shows "Passes with no visible result" under it. | Opta: successful passes / attempts, where a successful pass reaches a teammate without an opponent touching it. StatsBomb records "Unknown" as its own outcome (for example, a foul given while the ball is in the air). | **Close** since 4.2 (D1). Leaving unknowns out assumes they complete as often as the rest. They probably don't, since long balls are lost more often, so 4.5 checks it against ground truth. On Woodbridge more than half are unknown, so no rate shows. |
| **Progressive passes** | A completed pass that starts in the attacking two thirds and ends at least 25% closer to the centre of the goal (`is_progressive`, `zones.py` line 301; `PROGRESSIVE_CLOSER_SHARE`, line 35). | Opta: a **completed** pass in the attacking two-thirds that moves the ball at least 25% closer to goal. | **Same** since 4.2 (D2), up to the ball's position. Hidden on the pages while over half the side's passes have no visible result. |
| **Played forward** | Share of each side's attempts whose angle from the touchline is under 60° (`_direction`, line 445; a 30° dead zone counts as sideways). | Not defined. | **Ours.** |
| **Played long** | Share of attempts that are 30 m or more (`LONG_PASS_M`, line 160). Short is under 15 m. | Opta splits passes into short, medium and long but gives no thresholds. Its "launch" is a long high ball into space. | **Close.** No height, so a long ground pass counts as long. |
| **Switches of play** | Lateral movement of at least half the measured pitch width (`is_switch`, `zones.py` line 325; `SWITCH_WIDTH_SHARE`, line 40). Any result. | StatsBomb: the ball crosses at least half the pitch's width (40 yards on its 80-yard-wide pitch). Opta: not defined. | **Same** as StatsBomb since 4.2 (D9). |
| **Crosses** | Starts in the final third and a wide channel, ends in the penalty area (`is_cross`, `zones.py` line 330). Any result. | Opta: from a wide position, aimed at teammates centrally near goal, with some movement toward the middle. StatsBomb: from set wide attacking zones into a central zone (its Appendix 6). | **Close.** No height, so a low ball across the box counts. |
| **Passes** (Players table), **Passes completed** (player season) | The same rule, per player. | As above. | Same verdicts as above. It also depends on player ID joins. |
| **Passing network** ("How the ball moved") | Completed passes between named players; each player's node is the average start point of their passes, each pass turned to the end its own half attacked (`shared/passing.js`; a pass whose half's end is unknown is left off the map, counted apart). Passes by unnamed figures are counted apart, not guessed. | Not defined. | **Ours.** Uses completed passes only, so the unknowns bug doesn't touch it, but it is thin when the ball is often lost. |

## Attacking (Team block, shot maps, half-time)

| Stat | Our rule and inputs | Standard | Verdict |
|---|---|---|---|
| **Final-third entries** | A completed pass that ends in the final third and started outside it (`_tags`, line 485). | Opta: not defined as a term. | **Close** since 4.2 (D2): completed passes only, as usually counted. Hidden like progressive passes. |
| **Entries into the box** | A completed pass that ends in the penalty area, from anywhere (`_tags`, line 485). | Not defined by either. | **Close** since 4.2 (D2). Hidden like progressive passes. |
| **Shots** | A touch whose ball, followed for 2.5 s, has a straight ground path that crosses the goal line between the posts, or is last seen within 3 m of the line heading between them (`_as_shot`, line 997; `reaches_goal_mouth`, `zones.py` line 234). It must be struck at 3 player heights a second or more, from no more than 35 m out (`SHOT_SPEED_PH_S`, `SHOT_MAX_DISTANCE_M`, lines 174–180). A shot followed within 2.5 s by a teammate's shot is one strike read twice, and only the second counts (`_struck_again`, line 1067). | Opta and StatsBomb: any deliberate attempt to score with a legal part of the body: on target, off target, blocked and wayward. | **Differs**, less since 4.4. A shot wide is never counted, and a shot over the bar is, because we can't see height. Most shots are lost: around Woodbridge's goals the ball is placed in only 9–26% of frames. Woodbridge (wbt) went from 0 shots to 3, all real; the eight dev halves gained one, also real. |
| **Shots on target** | Shots saved or scored (`_shot_outcome`, line 1111; a goal's shot comes from its kick-off). **Hidden on the pages since 4.2** (D7, `SHOT_RESULTS_SHOWN`); still published. | Opta: goals, saves, and blocks by the last defender. Hitting the woodwork without scoring is off target. | **Close** since 4.4, but undercounts: a save shows only when the keeper is seen touching the ball within 2.5 s. |
| Shot outcome (shot log; drives keeper Saves) | Within 2.5 s: a keeper touch is saved, on target; an opponent within 5 m of the shooter is blocked; anyone else, or nobody, is unknown (line 1111). The scorer's last shot before a goal's kick-off becomes the goal (`link_goals`, `kickoffs.py` line 223). | StatsBomb: goal, saved, blocked, off target, post, wayward. | **Close** since 4.4. Until then an untouched shot was a goal and a teammate's touch was off target. Unknown is common, because the ball is lost near the goal. Where the bar hides on target, saves or goals, no page prints the video's reading of a shot: not the shot log, the review strip's marks, nor the viewer's moment list (`videoResultsShown`, `shownOutcome`). |
| **Expected goals** | The xG model trained on StatsBomb shots (foot and header models, `attach_xg`, line 1382), from shot place, angle and pressure. Hidden when the calibration error is too large (`xgTrust`). | Opta: how likely a chance is to be scored, 0 to 1, from similar past shots. | **Close** as a model. It is only as good as Shots, and headers need the coach's tag because we can't see height. The "Are the chance ratings right for your pitch?" check measures it against shots the coach marks. |
| **Goals** (scoreline, Players table) | **Tagged** where the coach tagged a score (`cvReads` uses it). On video since 4.4, from kick-offs, because the ball is rarely seen going in: after a goal the team that conceded kicks off (Law 8). A kick-off is the ball still within 1.5 m of the centre spot for 2 s or more, at least 3 players a side with each team in its own half, and a player within 3 m of the ball (`find_kickoffs`, `kickoffs.py` line 115). The first one within 300 s of the half's first frame is taken for the half's own, and warns when it is later than 180 s in (`OWN_KICKOFF_LATEST_S`: a half's start is placed within 2.6 min = 156 s of the whistle, a half's own has been found 8 s and 139 s in, never later, and a restart after an early goal looks the same; Woodbridge's earliest goal is 356 s into its half; the count does not change). Each later one is a goal for the other team (`goals_from_kickoffs`, line 198). It is linked to the scorer's last shot in the 60 s before. If no shot was seen, the goal still counts, with no place and no xG. | Opta: credited to the scorer, or to the defender for an own goal. | **Close.** All five Woodbridge goals in each of its three runs (wb, wbr, wbt), and nothing else. Only Woodbridge has the v17 ball this needs, so it is checked on one game. No scorer, and an own goal reads as a goal for the right team. |
| **Assists** | **Tagged.** | Opta: the final touch by a teammate that leads to the goal. None for own goals, direct free kicks or penalties. | **Tagged.** The coach's call. |

## Defending (Team block, Players table, half-time, player season)

All four come from `_defensive_action` (line 868). It runs when the ball
passes between the two teams on consecutive touches. It is always credited as
won to the side that ended up with the ball.

| Stat | Our rule and inputs | Standard | Verdict |
|---|---|---|---|
| **Tackles** / **Tackles won** | The loser had touched the ball twice running at under 4 player heights a second, and the ball then moved slowly to the opponent (line 906). | Opta: a ground challenge that takes the ball from an opponent in controlled possession. It is won if the tackler's side keeps the ball or it goes out safely, and lost if it goes to the opponent. StatsBomb: a duel of type Tackle, won or lost. | **Close.** Every tackle we find is "won"; lost and missed tackles aren't seen. |
| **Interceptions** | Any other change of team that isn't a recovery or a duel. It is the catch-all (line 911). | Opta: a player reads a pass and moves into its line. StatsBomb: stopping a pass reaching its target by moving into the lane or reacting to it. | **Differs.** It also collects blocks, clearances and deflections, because one camera can't tell them apart. Clearance exists as a type but only a person can set it (`HUMAN_ONLY_TYPES`, line 59). **Decide** D5. |
| **Recoveries** | Change of team after the ball went untouched for 1.5 s or more (`LOOSE_BALL_S`, line 96). | Opta: winning a ball neither side had, or one an opponent played straight to the player. StatsBomb: an attempt to recover a loose ball. | **Close.** A ball the detector lost for 1.5 s also looks loose. |
| **Ground duels won** | Change of team within 0.5 s and 1.5 player heights (`_is_duel`, line 928), one for the winner. Ground only. | Opta: a 50–50 contest between two opponents; every duel won has a matching duel lost. Aerial duels are a separate kind. | **Close** since 4.2 (D6): named for what it counts. **Can't** for aerial duels, which need height. |
| **Passes allowed per defensive action (PPDA)** and the press chart | Opponent passes (in play, known result) divided by our tackles, interceptions and duels, both counted outside our own defensive third (`count_pressing`, line 1215; `PPDA_ZONE_FRACTION` 2/3, line 188; `PPDA_ACTIONS`, line 192). The match figure adds the two halves' whole-half counts (`ppda_allowed`, `ppda_actions`, schema 24) and divides, with the five-action minimum (`MIN_PRESSING_ACTIONS`), so a half under 30 minutes still counts; it is a dash when either half has no counts. Press blocks are 15 minutes long, and "Your press faded" shows when the last block is at least 1.8 times the first (`shared/report-press.js`). | Opta: opponent passes allowed **outside the pressing team's own defensive third**, divided by its defensive actions there: fouls, tackles, interceptions, challenges and blocked passes. | **Close** since 4.2 (D4): the zone is the right end, recoveries are out, and the label says what it measures. Fouls are out because we can't see them (noted on the page). |
| **Lost in own third** and "N giveaways in your own third" | Incomplete passes that started in the side's own third (`turnovers_by_third`, line 1151). Unknown results are left out. The half-time remark shows at 5 or more. | Not defined. Opta's nearest is "high turnovers", which goes the other way: possessions won within 40 m of the opponent's goal. | **Ours.** Undercounts, because unknowns are left out. |

## Team shape ("Where each team stood", Team block)

From `pitchiq/map_stats.py` and `pitchiq/metrics.py` (`shape_samples`, line
721). The map is sampled every half second, with keepers, referees and grey
figures left out.

The confidence mark on these rows (and on the position and keeper-shape rows) is `shapeConfidence` of the calibration error: 0.5 m or less is high, 1.5 m or less medium, else low, and no error at all is low. A match put together from two halves has no one error, so it carries the worse half's as `shape_calibration_error_m` (schema 22; null when either half has none) and the pages grade the shape by that. xG is graded by `calibration_error_m` only, which a merged report leaves null, so merging changes nothing about xG or the shot sizes.

| Stat | Our rule | Standard | Verdict |
|---|---|---|---|
| **Average width**, **Average depth** | Range across or along the pitch (outermost outfielder minus innermost), averaged. **Null on map runs on purpose** (`map_stats.py` line 431). One stray ring sets a max-minus-min on its own, and the figure leans 3–5 m on where the map guesses unseen players. | Not defined by event providers; it's a tracking-data measure. | **Ours.** Not shown for map runs. |
| **Compactness** | Mean distance of the outfielders from their centre. | Not defined. | **Ours.** |
| **Defensive line** | Mean distance from their own goal line of the deepest 35% of tracked outfielders, at least two (`metrics.line_players`, line 694). Needs at least 6 outfielders tracked. | Not defined. | **Ours.** |
| **Average position**, **Time in own / middle / final third**, **Game in their final third** ("Where each team stood", position rows) | From the players, not the ball (`map_stats.py` `field_position`). Height is the outfield centre from their own goal; third shares are the outfielders' time in each third; "game" is where the centre of all players was. | Not defined. | **Ours.** The page shows the seen share beside it. |
| "Your shape changed during the half" | Any of the four moved 3 m or more from start to end (`SHAPE_MOVE_M`, `report-press.js`; `MIN_DRIFT_M`, `metrics.py` line 685). | Not defined. | **Ours.** |
| **Heatmaps** ("Where each team stood") | Time each side spent in each 5 m cell (a 21×14 grid). | Not defined. | **Ours.** |

## Keepers ("Stats by position", keeper rows)

From `pitchiq/keeper.py`. `identify_keepers` (line 172) takes a track as a
keeper when at least 75% of its sightings are within 25 m of the goal its team
defends (lines 28–36), unless a person named the keepers.

A two-half report has one keeper entry per half for each team. The page puts a team's
entries together (`combineKeepers`, `shared/report-teams.js`): counts add, save percentage is
recomputed from the summed saves and goals conceded, "Furthest from goal" is the larger of the
halves, and each accuracy and average kick or punt is rebuilt from the halves' counts
(`distribution_counts`, schema 21), the average weighted by how many each half had. A figure
one half could not measure, or a report with no counts to rebuild a rate from, shows a dash for
the match, not the first half's number.

| Stat | Our rule | Standard | Verdict |
|---|---|---|---|
| **Saves** | Opponent shots with outcome saved (`_count_shots`, line 259). **Hidden on the pages since 4.2** (D7). | Opta and StatsBomb: a keeper stops a shot that was on target. | **Close** since 4.4, but undercounts: the strike and the keeper's touch must both be seen. |
| **Save percentage** | Saves / (saves + goals conceded), goals conceded from the kick-offs since 4.4 (`keeper_reports`, line 248). **Hidden on the pages since 4.2** (D7). | The usual saves / shots on target faced. | **Differs.** Saves undercount and goals conceded don't, so it reads low. |
| **Claims** | Any cross followed by a keeper event within 2 s (line 290). | StatsBomb: "Collected", the keeper catches the ball. A punch is a separate type. | **Close.** No height, so a punch or a fumble also counts as a claim. |
| **Sweeper actions**, **Furthest from goal** | Any keeper event outside the penalty area, and the furthest of them (line 276). | StatsBomb: "Keeper Sweeper", the keeper comes off the line to collect or clear. | **Close.** Routine passes outside the box count. |
| **Distributions**, **Kick / Punt / Throw accuracy**, **Average kick / punt** | Keeper passes. A throw is 25 m or less with no hold. A punt is 40 m or more after a hold of at least 1.5 s; the hold is the keeper's touches in the 4 s before the ball left, / 10 (`_hold_s`, `keeper.py` line 304), a proxy. Completed = the next touch is a teammate's; an unseen result is left out of the accuracy, by the Pass accuracy rule (line 339). | Opta: keeper throws are not passes. StatsBomb: passes by body part (keeper throw, drop kick). | **Close** since 4.2 (D1). The hold proxy decides throw against punt. |

## Running (Players table, player page, season tiles, form chart)

From `pitchiq/metrics.py`, per tracked fragment, summed over the player's
identity cluster.

| Stat | Our rule | Standard | Verdict |
|---|---|---|---|
| **m/min**, **Metres a minute** | Distance / minutes tracked (`metresPerMinute`, `shared/report-clock.js`). A report with the seen pair (on by default, `PIQ_RUN_RATE=0` switches it off; linked camera only) instead divides the metres run while the player was seen by the minutes they were seen, leaving the gaps out of both; it is still shown only from 20 tracked minutes. | No event definition. Tracking providers publish distance and rates. | **Ours.** One player's own rate over the time the video followed them, not a way to rank team-mates: their rates differ by less than the figure wobbles from one stretch of a player's own minutes to the next (57-67% of team-mate pairs stay in the same order; the match page says so beside the column). It reads low because the tracker loses players in fast, crowded play. |
| **km covered** | Smoothed distance over tracked time only, with speeds over 12 m/s dropped (`MAX_PLAUSIBLE_SPEED_MS`, line 28). | Distance covered, from tracking. | **Close.** A total for the tracked share only. The note under it shows when that share is under 70% (`TRACKED_SHARE_FLOOR`). |
| **Top speed km/h** | The best 1 s average speed (`TOP_SPEED_WINDOW_S`, line 41). | Peak speed over a short window, from tracking. | **Reads high, not low.** The only ceiling is `MAX_PLAUSIBLE_SPEED_MS` (12 m/s, 43.2 km/h), the fastest a person has run, and the numbers sit just under it: Woodbridge's report (wbt, 774 clusters with a figure) has a top of 42.1 km/h, a 99th percentile of 38.5, and 17 clusters at 36 km/h or more, each tracked for only 1 to 4 minutes. A high school player does not run 42 km/h; these are tracker steps beside a gap or a jump (step 3.7 found 40-43 km/h for every player seen five minutes or more, and the clean-track fix left the same values). A short stretch of footage cannot push the maximum down the way it would for a true top speed, so the old "biased low" does not describe what the data shows. The season page's top-speed chart says it reads high too. The number and the ceiling are unchanged unless `PIQ_TOP_FULL_WINDOW=1` (off by default): then only windows of a full second count, a player with none has no figure, and one above 36 km/h is withheld; it is hidden on the match page (`top_speed`, `sprints`), and `cvTopSpeedKmh` is still published. The season form chart's caption (`shared/season.js`, `biased: 'low'`) still says the opposite and has not been changed. |
| **Sprints** | At least 7.0 m/s (25.2 km/h) held for 0.5 s or more (lines 31–34). | No published event definition. 25.2 km/h is a common tracking threshold. | **Close.** |
| **Bursts**, **Hardest burst m/s²** | A speed gain of at least 2.0 m/s² held over 1 s, with no overlap (`MIN_ACCEL_MS2`, line 59). Withheld when position noise is over 0.30 m. | No standard. | **Ours.** |
| **Followed for**, **Filmed**, "The video measured N of the M minutes" | Minutes tracked, against minutes on the pitch from the tagged stints, inside the processed footage (`trackedCoverage`, `coverageNote`). | — | **Ours.** |

## Tagged figures (scoreline, Players table, season tiles)

**Tagged**: Minutes (from stints; `minutesFrom` in `report-clock.js`), Goals,
Assists, Fouls, Cards, Corners won, Free kicks won, Fouls committed,
Offside, Substitutions, Matches, Full matches, G+A per 80 min (shown from 45
minutes). These follow the coach's log, and their meaning is whatever the
coach tags. Opta's rules are the sensible default to give coaches:
- **Offside** is not a foul.
- **A foul won** is a free kick or penalty won.
- **Corners won** credit the side awarded them.

## Other blocks

| Block | Numbers | Verdict |
|---|---|---|
| **In brief** (`report-brief.js`) | Lines are picked from team rows where one side leads by 25% or more and the counts are at least 4. | Inherits every row's verdict above. |
| **Stats by position** (`shared/positions.js`) | The same counts, added up by the place on the pitch, plus "Distance per **90** minutes there". | **Differs**: everything else uses an 80-minute match (`FULL_MATCH_MIN`, `report-season.js`). A 4.2 fix. |
| **Where each player played** (`report-positions.js`) | Average position (each half's grid turned to attack right before they are added; a half whose end is unknown is left out) with a band, 2 SD × spread × √(2τ/time), τ = 60 s. A remark shows only when a player is past a whole line by at least 5 m, and the camera's view was even enough (third-to-third spread up to 0.2). | **Ours**, with its own self-checks. |
| **Around each change** (`report-substitutions.js`) | Shares before and after a substitution, with a two-proportion test at 2 SE. | **Ours.** |
| **What actually happened** (shot log, xG check, `report-shots.js`) | The coach marks each shot's result. The tally sets goals against total xG, with a ±2 SD band, and gives no verdict until at least 4 goals are expected. | **Ours**, the check on xG. |
| **Check what the video found** (`report-review.js`) | Precision and recall by event type, from the coach's confirm, reject and edit verdicts, over the events reviewed. | **Ours**, the check on events. |
| **Warnings** | Written for a fixed camera. Since 4.2 the camera-moved warning is not written for the panning camera, whose calibration is fitted to every frame (`camera_warnings`, `pitchiq/camera.py` line 206). It fired 38 times on Woodbridge's first half. | **Ours.** |

## Found while writing this

These go to the steps named:
- **4.2, plain bugs** (all fixed in 4.2, with the D1-D9 answers):
  - Pass accuracy, the three passing-by-third rates and keeper distribution
    accuracy count unknown results as failures.
  - PPDA counts the wrong end of the pitch, and its label says "per tackle".
  - The positions block uses per 90, against 80 everywhere else.
  - The camera-moved warning fires on the panning camera.
- **4.4, shots** (fixed in 4.4):
  - Only shots seen crossing the line between the posts counted. Now a ball
    last seen within 3 m of the line, heading between the posts, counts too.
  - Every shot was on target. Now only saves and goals are.
  - An untouched shot was a goal. Now it is unknown, and goals come from
    kick-offs.
  - Saves and save percentage rested on the same rule.
- **Can't, whatever we code:**
  - Aerial duels, headers (they need the coach's tag), over the bar, claims
    against punches, fouls, offside and restarts. The last four are tagged.

## 4.2 on Woodbridge, before and after

The wbt stats step run again with the 4.2 rules, from the same cached ball, players
and map (`PitchIQ-data/s4-2`: `run_after.sh`, `compare.py`, `compare.json`). The
before is `stats/wbt/run/wbt_report.json` (schema 17); nothing under `stats/` was
rewritten.

| Figure | Ours (lighter) | Theirs |
|---|---|---|
| Passes, of which no visible result | 337, 180 (53%) | 334, 193 (58%) |
| Pass accuracy | 23% -> no rate (78 of 157 seen, 50%) | 19% -> no rate (62 of 141 seen, 44%) |
| Passing up front | 24% -> 47% | 13% -> no rate |
| Progressive passes | 62 -> 4 | 62 -> 4 |
| Final-third entries | 32 -> 1 | 30 -> 0 |
| Entries into the box | 23 -> 2 | 17 -> 1 |
| Switches of play | 0 -> 5 | 0 -> 9 |
| Carries | 81 -> 25 | 69 -> 22 |
| PPDA | 1.55 -> 1.93 | 1.58 -> 2.24 |
| Keeper kick / throw accuracy | 0% / 8% -> no rate | 0% / 0% -> no rate |

Progressive passes and the entries now count completed passes only (D2), and on
this footage the completed passes are short: the median forward gain is about 1 m
and the longest is 23 m. The long balls are the ones whose result is never seen,
because the ball is lost in flight. Recomputed from the events by hand, the counts
match (8 progressive passes, 1 entry). These figures are floors until the ball's
landing is seen more often (4.4, 4.5). On 24 Nov you chose to hide them while more
than half a side's passes have no visible result, the pass-accuracy rule
(`passResultsSeen`, `shared/report-format.js`); the report still carries them.

## 4.4 on Woodbridge, before and after

The wbt stats step run again with goals from kick-offs and the shot fixes
(`PitchIQ-data/s4-4`: `run_after.sh`, `compare.py`, `compare.json`). The before is
the 4.2 run (`s4-2/after/wbt_report.json`, schema 18).

| Figure | Ours (lighter, SB) | Theirs (WB) |
|---|---|---|
| Goals | 0 -> 3 | 0 -> 2 |
| Shots, all on target | 0 -> 2 | 0 -> 1 |
| Expected goals | none -> 0.17 | none -> 0.03 |
| Keeper, first half | 0 shots faced | 1 faced, 1 save, 1 conceded |
| Keeper, second half | 1 faced, 0 saves, 2 conceded | 1 faced, 0 saves, 2 conceded |

The score now reads 3-2, the real one, so the pipeline's own score check
(`run_checks.goals`) agrees with the scoreboard where it read 0-0. Each goal is
the kick-off after it, named for the right team all five times. The three shots
were checked on the video: a save at 31:54, and the strikes behind the goals at
71:56 and 106:13, which are linked to them. The other three goals have no shot
seen, so they have no place and no xG.

On the eight dev halves (the older hybrid ball, which blanks dead balls, so no
kick-offs there) shots went from 2 to 3. The new one, eb2 123:55, is a real strike
the keeper dived at. The only other new find, co2 104:48, was a long ball from
39 m that rolled to the keeper, and the 35 m cap drops it. The speed gate of 3 was
set while looking at wbt's second-half goals, and that half is the held-out wb2
video, so the wbt shot count is not a clean score.

## Decisions

Each had a recommendation. The owner answered all ten on 24 Nov on the Stat
Definitions Review page (https://claude.ai/artifact/VXSno5He5eFk1dL1ykpvDv);
the page changes in 4.2 follow the answers.

| # | Question | Recommendation | Answer (24 Nov) |
|---|---|---|---|
| D1 | **Pass accuracy:** what's the denominator? | Completed / (completed + incomplete), and say beside it how many passes had no visible result. Hide the rate when more than half are unknown, until 4.5 shows whether the known ones are a fair sample. | As recommended. |
| D2 | **Progressive passes and entries:** whose definition? | Opta's progressive pass: completed, in the attacking two-thirds, at least 25% closer to goal. Count final-third and box entries on completed passes only. One published definition beats our own bands. | As recommended. |
| D3 | **Carries:** add a minimum distance? | Yes, Opta's 5 m. Two touches on the spot aren't a carry. | As recommended. |
| D4 | **PPDA:** fix the zone and the label? | Fix the zone to Opta's: outside the pressing side's own defensive third. Take recoveries out of the denominator. Rename it "Passes allowed per defensive action (PPDA)", and keep the note about fouls. | As recommended. |
| D5 | **Interceptions:** keep the catch-all? | Keep counting them, but say on the page that they include blocks and clearances, which one camera can't tell apart. | **Keep it as it is:** keep counting them, no note on the page. |
| D6 | **Duels:** what does the number mean? | Rename it "Ground duels won" (which is what we count). Leave out aerial duels. | As recommended. |
| D7 | **Shots on target and saves:** show them before 4.4 lands? | Hide Shots on target, Saves and Save percentage until 4.4 fixes the outcomes and 4.6 sets their bar. Over the bar will still count as on target, so say so. | As recommended. |
| D8 | **Possession:** what counts as having the ball? | Count possession as a team in control through its passes, as people do, measured over time rather than by share of passes, which are half unknown. That's the model chosen in 3.4 from your lab answers (El Chato or Playmakers), not today's nearest-player rule. Leave out dead time, using the model's dead class or the tagged log. | As recommended. Which model waits on the held-out wbr2 lab answers. |
| D9 | **Switches of play:** fixed 40 m or half the width? | Half the measured pitch width, StatsBomb's rule. Our pitches vary from 55 to 68 m wide. | As recommended. |
| D10 | **Which stats matter most to coaches?** | Your call. 4.6 sets a bar per stat, and that's where to spend the checking. | See below. |

**D10, the stats that matter most to coaches (23 of 33):**
- On the ball: possession, touches, possessions and how far they got.
- Passing: passes, pass accuracy, progressive passes, played forward / long,
  switches of play, passing network.
- Attacking: crosses, shots, shots on target, xG.
- Defending: interceptions, PPDA, lost in own third.
- Shape and position: compactness and defensive line, where each team stood,
  where each player played.
- Keepers: saves and save %, distribution accuracy, claims and sweeping.
- Running: distance and metres a minute.

Not picked: carries, own / middle / opposition third, final-third entries,
box entries, tackles, recoveries, ground duels, top speed, sprints and bursts.
They keep their fixes but get the least checking in 4.5 and 4.6.

**Asked for, not yet on the pages:** "Players beaten with a through ball".
The nearest published measure is Impect's packing: the number of opponents
a pass takes out of play, counting those goal-side of the ball when the pass
is played and behind it when it arrives. It needs player positions at both
ends of the pass, which the map gives, and a pass whose result is seen.
