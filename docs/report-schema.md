# Report schema

The contract between the pipeline and the site. A match report is built once in
Python, written as a JSON file, and published to Firestore as a few documents
that the browser reads. Nothing on the browser side sees the JSON file itself.

```
pitchiq/pipeline.py  MatchReport.to_json()  ->  report_export.build_report_json()
        |                                            (the report JSON file)
        v
pitchiq/publish_to_firestore.py  summary / events / identity / thumbs payloads,
        |                        cv* fields merged onto player reports
        v
Firestore  teams/{t}/matches/{m}/cvStats/{summary,events,identity,thumbs}
           teams/{t}/matches/{m}/playerReports/{p}   (cv* fields)
        |
        v
shared/db.js (reads)  ->  shared/report*.js (derives)  ->  coach/, player/, halftime/
```

Rules that hold across all of it:

- **Keys are never renamed.** Fields can be added. A change of meaning bumps
  `SCHEMA_VERSION` in `pitchiq/report_export.py`, whose comment block lists every
  version and why it changed. The current version is 25.
- **Absent is not zero.** A figure nothing could measure is `null`, never `0`.
  Every page renders `null` as a dash. A key that is spelt wrong also reads as
  `undefined`, which is why the seam tests below exist.
- **Units are in the key**: `_m` metres, `_s` seconds, `_kmh`, `_ms2`, `_share`
  (0-1), `_ph` player heights. `possession_pct` is also a 0-1 share; the name
  predates the convention and keys are not renamed. Positions are pitch metres,
  origin at the bottom-left corner of the broadcast view, x along the touchline
  and y along the goal line (`pitchiq/pitch.py`). Shot maps and published event positions are drawn on
  the standard 105 x 68 pitch (`report_export.drawn`), so every page plots into
  one frame whatever the measured pitch was.
- **JSON is snake_case and Firestore is camelCase.** `publish_to_firestore.py` does
  the renaming, field by field. The `cv` prefix on player-report fields marks a
  figure the pipeline estimated, as opposed to one a human tagged.

## The report JSON

Top level, from `report_export.build_report_json` (written by
`python -m pitchiq event_report --video <file> --json <path>`, read by `publish_report` and
`compare_reports`):

| key | type | meaning |
|---|---|---|
| `schema_version` | int | `SCHEMA_VERSION` of the code that wrote it |
| `source` | str | file name of the video the report came from |
| `window` | dict | the stretch analysed (`start_s`, `end_s`), empty when none was given |
| `duration_s` | float | footage seconds covered |
| `period`, `period_source` | str | which half, and whether a tag or the clock said so |
| `calibrated` | bool | false: nothing in metres was computed, and those keys are null |
| `calibration_error_m` | float or null | landmark residual of the calibration. Null on a report put together from two halves, which has no one fit; xG's gate (`xgTrust`) reads this and nothing else |
| `shape_calibration_error_m` | float or null | version 22, merged reports only: the worse half's `calibration_error_m`, null when either half has none. Published as `shapeCalibrationErrorM`; the shape, position and keeper-shape confidence marks read it (`shapeError`), falling back to `calibrationErrorM` where the key is absent |
| `pitch` | dict or null | `length_m`, `width_m` of the measured pitch (null uncalibrated) |
| `trustworthy` | bool | false when `warnings` says a number should not be shown as fact |
| `warnings` | list of str | plain-language reasons, shown to the coach as written |
| `ours_team` | str | `team_a` when the run was told which shirts are the coach's (`--ours`; `team_a` is then ours in the player list and the team block alike), absent otherwise and in every report made before. Written by `map_report`. Published on `cvStats/identity` as `ours_team`; the linking page uses it after the coach's own answer and before guessing from links |
| `self_checks` | list | the run's checks of the finished report (`pitchiq/run_checks.py`): `key`, `ok` (true, false, or null when not checked), `text`. Written by `process_match`, not `build_report_json` |
| `stat_bar` | dict | what each stat may show on this match (session step 4.6, `pitchiq/stat_bar.py`, `docs/stat-bar.md`): `version`, `stats` (each stat's `state`, `shown`, `floor` or `hidden`, and `text`, the reason or label), `label` (a sentence for an odd match, or null). Written by `process_match` right after `self_checks` |
| `quality` | dict | how much was seen: ball seen / filled share, tracks per cluster, position noise, blind spells, pitch coverage, realtime factor, ... |
| `timing` | dict or null | where the run's seconds went, and whether it keeps up with a live half (not published; null when the run was not timed) |
| `teams` | dict | `team_a`, `team_b`: possession (`possession_pct`, and `possession_s` from version 23, the live seconds it is a share of: a merged report's share is seconds over seconds, null when a half had none), passes, shots, xG, territory (a merged report's third shares are weighted by each half's own `territory.seconds`, version 25: third seconds over seconds, null when a half has none), shape, pressing, `field_position`, ... per team |
| `tracks` | list | per track: `track_ids`, `cluster_id`, `team`, touches, passes, distance, speed, heatmap, shot map, ... |
| `clusters` | list | per figure a reviewer maps to a name: `cluster_id`, `track_ids`, `colour`, first / last seen, `thumb` (base64 JPEG) |
| `participants` | list | per track the pipeline decided about: `role` (`player`, `offfield`, `official`, `unsure`), the `reason`, and the evidence (`screen_time_s`, `off_pitch_share`, `spread_ph`, ...) |
| `keepers` | list | per keeper: saves, shots faced, claims, distributions, sweeper actions, ... A merged report has one entry per half for each team; the page adds a team's entries up (`combineKeepers`). `distribution_counts` (version 21) is each kind's `n`, `completed` and `unknown`, what the accuracies and means are rebuilt from |
| `events` | list | `event_id`, `type`, `timestamp_s`, `frame_index`, `track_id`, `team`, `start_m`, `end_m`, `distance_m`, `confidence`, `in_play`, `tags` |
| `touches` | list | `timestamp_s`, `track_id`, `team`, `confidence`, `observed` |
| `kickoffs` | list or null | every kick-off found: `timestamp_s`, `end_s`, `kicking_team` (null without a calibration, and in a map-only report) |
| `goals` | list or null | each goal read from a kick-off: `team` (the scorers), `kickoff_s`, and `shot_event_id` with `timestamp_s` of the shot it came from, both null when no shot was found |
| `reconciliation` | dict or null | where the tag log and the pipeline disagree (needs a tag log) |
| `processing_s` | float | wall-clock seconds of the run |

`field_position` (version 16) comes from the top-down map, not the event log:
`height_m` (outfield centre from own goal), `third_share` and `play_third_share`
(each third, the team's own direction), `heatmap` (`cols`, `rows`, `values`,
`seen`, 21 x 14 cells turned to attack right, flat in the `values[x * rows + y]`
layout of every other grid), `seen_share` and `kept_share`. A report written by
`python -m pitchiq map_report` from the map alone has it, plus `shape` with
`width_m` and `depth_m` null, and every event figure null with a warning saying
why. See `pitchiq/map_stats.py::report_block` and `docs/design/map_stats.md`.

`team_shape` (optional, no version bump) is on `teams.team_a` only, and only when
`map_report` ran with `--halves` and `PIQ_TEAM_SHAPE=1`; without the switch the report is
byte for byte what it was, and the key is absent (not null) so the pages draw nothing.
`method`, `min_minutes` (5), `min_others` (5), `band_cut_m` (4) and `halves`, one per map
in order: `half` (1 or 2; `--period` names it), `direction_known`, `attacking_end`
(`'right'` or `'left'`, null when unknown), `cluster_ids` (every one of our figures seen in
the half, as published) and `figures`: per figure with at least 5 usable minutes its
`cluster_id`, `minutes` (moments with 5 or more team-mates in view), `depth_m` and `width_m`
(median metres from the centre of the team-mates in view, depth turned to the team's own
attack, so a change of ends reads the same) and `band` (`back`, `middle`, `front`, or null
within 1.5 m of a cut). A half with no known direction has no figures. The pages read it
through `shared/team-shape.js`; see `docs/design/team_shape.md` for what it supports.

The stat definitions (version 18) follow the owner's answers in
`docs/stat-dictionary.md`. `passes_unknown` (per team, track, phase third and
position) counts passes whose result was never seen. Every pass accuracy is
completed over the passes with a seen result, and null when more than half went
unseen: `pitchiq/events.py::known_rate` in Python, `passRate` in
`shared/report-format.js` on the pages. `carries` needs 5 m of ball movement and
is null without a calibration. `progressive_passes`, `final_third_entries` and
`box_entries` count completed passes. `ppda` counts the zone outside the pressing
team's own defensive third; `ppda_allowed` and `ppda_actions` (version 24) are the whole-half counts it is made of, which a merged report adds across halves. Shots on target, saves and save percentage are still
published but hidden on the pages (`SHOT_RESULTS_SHOWN`). Session step 4.6 set
their bar: hidden until the video finds 2 in 3 shots (`stat_bar`).

Version 19 (session step 4.4) reads goals from kick-offs (`pitchiq/kickoffs.py`): a
kick-off in the middle of a half is a goal for the team that did not take it. A team's
`goals` and a keeper's `goals_conceded` count those, not shots whose ball went in. A
shot nobody is seen touching has outcome `unknown`, not `goal`; only saves and goals are
on target. A ball last seen within 3 m of the line heading between the posts counts as
a shot, struck at 3 player heights a second or more, from no more than 35 m out. A
shot followed within 2.5 s by a teammate's shot is kept once. A team's
`goals_shot_unseen` counts its goals with no shot found, whose xG is in no `xg`; the
coach page's goals-against-chances read (`cvReads`) says nothing while it is above 0.

Version 20 (stats audit F1) says which way each half went, for a match put together
from two. The teams change ends at half time, so a merged report's team `attacking_end`
stays null unless the halves agree (`pitchiq/map_stats.py` does the same), and what
turns a half's figures to one direction rides on the figures instead. Each track and
each event of a merged report carries `attacking_end`, `'left'` or `'right'`: the end
its team attacked in the half it came from, null when that half did not know. Nothing is
defaulted. Published, the events carry it as `attackingEnd` (a one-half report has no
per-event stamp, so it comes from the team), and the identity document's tracks keep
`attacking_end`. A player's heat map put together from several tracks has each one turned
half way round (both axes) when its end is `'left'`, tracks with no end left out, and is
published with `cvAttackingEnd` `'right'`: it is already turned, so the field means "this
grid attacks right". A single track's grid goes out as it is, with its own end.
The pages turn each pass in the passing network by its own `attackingEnd`, and each
cluster's heat map in "Where each player played" by its `attacking_end`; a pass or cluster
with no end is left out, and a player page draws the heat map only when `cvAttackingEnd`
is `'left'` or `'right'`. A report published before version 20 has neither stamp and a
null team end for two halves, so those blocks draw nothing for it until it is rebuilt and
published again.

`tests/test_quality_seam.py`, `test_teams_seam.py`, `test_keepers_seam.py`,
`test_events_seam.py`, `test_identity_seam.py` and `test_reconcile_seam.py` each
pin one block: every key the pipeline writes is read somewhere (or listed with a
reason), and every key a page reads is written.

## Firestore documents

All under `teams/{t}/matches/{m}/`. `publish_to_firestore.py` writes only these
paths (`_check_path` refuses anything else) and never creates a player report.

| document | built by | holds |
|---|---|---|
| `cvStats/summary` | `summary_payload` | `schemaVersion`, `source`, `window`, `durationS`, `calibrated`, `period`, `periodSource`, `calibrationErrorM`, `shapeCalibrationErrorM` (merged reports), `quality`, `warnings`, `trustworthy`, `teams`, `keepers`, `participants` (capped notes), `reconciliation`, `statBar` (the report's `stat_bar`, worked out at publish from its self-checks when a report has none). Not events, touches or timing. |
| `cvStats/events` | `events_payload` | up to `MAX_EVENTS` (1500) events, trimmed to what the review tool and passing network need (`startM` drawn on 105 x 68), plus `truncated`, `droppedBelowConfidence`, `counts` |
| `cvStats/identity` | `identity_payload` | `clusters`, `tracks`, `playerByCluster` (the reviewer's mapping) |
| `cvStats/thumbs` | `thumbs_payload` | `byCluster`: the cropped pictures, apart so a coach can delete them alone |
| `playerReports/{p}` | `player_report_fields` | the `cv*` fields below, merged onto a report a human created |

The service account writes through the Admin SDK, which bypasses
`firestore.rules`, so these limits are enforced by the code. `MAX_EVENTS` matches
the rules' cap on a review's `byEvent` map (`cvReview/decisions`, 1500), so every
published event can be reviewed. On `playerReports` the rules cap the key count
rather than list the keys, because the coach's merge write carries the pipeline's
`cv` fields too.

## Player-report fields

The pipeline writes 21 `cv` fields per player (`player_report_fields`):

`cvTouches`, `cvPassesAttempted`, `cvPassesCompleted`, `cvCarries`, `cvTackles`,
`cvInterceptions`, `cvRecoveries`, `cvShots`, `cvXg`, `cvDistanceM`,
`cvTopSpeedKmh`, `cvSprintCount`, `cvAccelerations`, `cvTopAcceleration`,
`cvPositionNoiseM`, `cvMinutesTracked`, `cvTouchTimes`, `cvHeatmap`,
`cvAttackingEnd`, `cvShotMap`, `cvCalibrationErrorM`.

The browser writes the same report from the coach's match view
(`cvReportFields` in `shared/report-player.js`), adding the roster-derived
`cvMinutesOnPitch`, `cvMinutesFilmed`, `cvTrackedShare`, `cvClusterCount` and
`cvReviewed`, and `cvMatchMinutes` (how long the footage the report covers is, from the report's own
duration; null when it does not say, which is how "followed for 45 of 93 minutes" stays silent about the
length on an older report). `CV_REPORT_KEYS` beside it is the clearing list: the 26 names
nulled when a coach un-maps a cluster, so last week's numbers cannot stay behind.

Both writers send a stat the match's bar hides as null (`stat_bar.barred_fields` in
Python, `barPlayerFields` in `shared/report-bar.js`; `PLAYER_FIELDS` in each says which
fields stand on which stat, and `tests/test_stat_bar.py` holds the two equal). A
player never reads the team document, so this is how their page hides what the
coach's hides. With xG hidden, each `cvShotMap` mark keeps its place and loses `xg`
and `xg_header`.

The field names are assembled from `CV_FIELD_PREFIX` in Python, so no text
search connects the two sides. `tests/test_cv_field_seam.py` does: the union of
what the two writers send is exactly the clearing list, and exactly what the
pages read. `tests/test_player_merge_parity.py` checks that the two writers
compute the same numbers. `tests/test_write_seam.py` covers the rules side.
