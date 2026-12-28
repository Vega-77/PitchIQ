# The full pipeline: video to published stats

What `python -m pitchiq process_match` does: each step, the files it reads and writes,
and why. Traced from the code at `de4a918` (2026-11-21) and kept current since, with sizes
and times from the Woodbridge run (game `wb`, halves `wb1` and `wb2`, 18-19 Nov 2026).

**The order.** Halves, camera, both halves' passes, then the ball step with both maps
running beside it, then both halves' stats, then publish:

    halves -> camera (coach's pins) -> pass wb1, pass wb2 -> ball17 wb ---------> stats wb1, wb2 -> publish
                                                            map wb1, map wb2 -/

The first half's pass starts before the camera is done: it starts beside the panoramas,
detects while the coach pins, and only its last stage waits for the calibration (section 3a,
"Started while the coach pins").

The maps need the pass's players and camera but not the ball, and the ball step is mostly
the GPU while the map is the CPU, so the two share the machine (`step_ball_and_maps`).
Woodbridge's measured steps add up to about 8 h 40 min in this order, against 10 h 52 min
one after another with the stats read from the video. The timing run of 2026-11-23 (game wbt), with
the first pass beside the panoramas, 60-frame bridges and fast cores, took 6 h 00. The coach page says
4 to 8 hours.
[architecture.md](architecture.md) covers the analysis modules inside the stats step.

## The command

    python -m pitchiq process_match <video> --game wb --team T --match M [--ours lighter|darker]

`--game` is 2-8 lowercase letters. The halves become `<game>1` and `<game>2`, and every
file below is named by one of these. In this doc, `<g>` is the game code, `<tag>` is a half,
and `<ptag>` is a 5-minute piece of a half (`wb1_q003`).

| Flag | Effect |
|---|---|
| `--ours` | Which shirts are the coach's. Read from the coach's request on the site when left out. |
| `--h1 12:58-55:15 --h2 66:05-111:00` | Gives the halves on the video clock instead of guessing them. |
| `--lines white` | Colour of the pitch paint (default gold, the home field). |
| `--attacks-first left\|right` | The end ours attack in the first half. The default reads it from the map. |
| `--tag-log <file>` | The coach page's tag log. Reruns stats and publish with it. |
| `--no-pins` | Calibrates without the coach's pins (autocal). Only for a field it can read alone. |
| `--no-wait` | Stops instead of waiting while pins are missing. |
| `--no-early` | Passes each half only after the calibration, not while the coach pins (as before 2026-11-23). |
| `--pins-from wb` | Carries an earlier game's pins instead of asking the coach: the same field, with the camera in the same place. Checked like the carry from one half to the other, and the run stops if they don't carry or don't fit. |
| `--trust-cal` | Carries on when the calibration check fails. |
| `--trust-halves` | Carries on when the halves' lengths or the break look wrong. |
| `--final` | Allows the map of a held-out half (nb2, pi1, wh1, co1, wb2), which is scored once. |
| `--stop-crossed-teams` | Off by default (also `PIQ_STOP_CROSSED_TEAMS=1`). When the halves' kit colours say `--ours` picked the other team in one half, the merge normally joins them and prints a loud warning in the log; with this it stops (exit code 3, card "The two halves seem to disagree about which team is ours"). |
| `--no-publish` | Writes the report file but not to the site. With `--team` and `--match` it still reads the match and the coach's request, sends the pitch panorama (`cvPano`) and reads the coach's pins (`cvPins`), because the run needs the pins; it sends no report. If every half's `pins.json` is already on this PC, no site client is made for the pins step. |
| `--plan` | Says what is done and what would run, and runs nothing. |
| `--list-matches`, `--requests` | Print the site's team and match ids, or the matches coaches asked for, and stop. |

Environment it reads:
- `PITCHIQ_SA_KEY`: path to the Firebase key, outside the repo.
- `PIQ_DOWNLOADS`: where videos are expected (default `~/Downloads`).
- `PIQ_MAP_PROCS`: the most map processes (default 8; fewer when free RAM or free commit is short).
- `PIQ_BALL_GB`: the RAM and the commit the maps leave free for the ball step running beside them
  when its own use cannot be read (default 6 GB each; normally its measured peak less what it holds).
- `PIQ_MAP_PIECES=1`: the map also saves the joiner's fragments (`<tag>_frags.npz`, section 4). Off by default.
- `PIQ_LOOK_JOIN=0`: switches the player joiner off (the people step, section 4b, and the stats and
  report built on its entries). On by default (the owner's decision, 2026-12-25); on, it also turns
  `PIQ_MAP_PIECES` on for the run. `PIQ_LOOK_MODEL`: the look model's weights
  (default `PitchIQ-data/models/own1.pt`, not in git, never copied by a run).
- `PIQ_BALL_FAST=0`: switches off the ball step's four shortcuts: rounds 1 and 3 only, 8 epochs with their own score scale, faster card settings in the fits, and a straight line (no TAPNext) over gaps of 1-2 frames between slow picks (`balltrack/ball_fast.py`, section 3b). On by default (the owner's decision, 2026-12-27).
  A game's ball step must finish the way it began: changed midway, it stops and names the files to move aside (crop caches stay). A finished ball is kept as made; a resumed run keeps the setting it began with.
- `PIQ_MAP_REL_ALIGN`: how the map's 3-minute windows agree on which team is which (section 4).
  Unset, automatic: dark halves use lightness against the grass; `1` every half, `0` none.
- `PIQ_RUN_RATE=0`: switches off the seen pair. On by default, metres a minute is made from the
  steps where the player was seen: each player also gets `seen_distance_m` (the dots averaged over
  0.7 s, no line across a gap) and `seen_s` (the seconds those steps cover), and the site divides
  the one by the other. Only for a half whose camera file is linked and whose map is not older than
  it (`camera.seen_pair`); else the old rate, and the run says so. A match with one such half gets
  no pair at all. A finished game on the averaged camera is not counted again. Distance covered
  (km) and every other figure stay the same.
- `PIQ_CAM_LINK=0`: goes back to the averaged camera. On by default, the camera file the map places players with (`<tag>_camera.npz`) keeps each
  half-second registration on its own frame and blends the two either side, carried by the pan, on
  the frames between (`smooth_ball.link_H`), where it otherwise averages about ten of them. A
  finished game keeps the camera and map it has and the run warns; a run resumed after a restart
  keeps the setting it began with. A single
  registration far from both neighbours is left out, and the pass says how many. The ground ball is
  placed with the same camera (`smooth_ball.main`, both the pass's 3D and the ball step's); flights
  and picks do not change. A ball already made keeps its old places until `smooth_ball` and
  `merge_air_and_ground` run on it again (the ball step skips a half that has its `_ball3dd.npz`).
  The camera file is read when the pass stitches the half: a half already passed keeps its
  file until it is stitched again (`python -m pitchiq.balltrack.half <tag> <lo> <hi> --stitch-only`
  with the pass's own numbers), and its map and stats must then be made again: a rerun of
  `process_match` keeps a map that is there, so delete `stats/map/<tag>.npz` and the run's
  `pipe_<tag>.json` first. Off by default: the
  files are byte for byte what they were. A linked camera file or ball camera has a `linked` field.
  `--stitch-only` does not remake the ground ball: a half already passed can end up with players and
  ball on different cameras, and `process_match` says so (after the pass it skips and after the ball
  step). To move a finished ball, delete `h3d_v17/<tag>_smooth2.npz` and `<tag>_ball3dd.npz`, its
  map and stats, and run again.
- `PIQ_TOP_FULL_WINDOW=1`: a top speed comes only from clean pieces of a second or more (the stats
  step; `metrics.track_movement`), an entry with none shows no top speed (`null`, never 0), and one
  still above 36 km/h is withheld with `top_speed_flag`, the same rule the joiner's entries have.
  Sprints, distance and everything else are unchanged. Off by default; on, the stats key gains
  `top_full_window` and each half's report `top_full_window: true`, so a finished game's stats run
  again (about 70 min) only when the switch is turned on. Works the same with the joiner on or off.
- `PIQ_MAP_DYNAMIC=1`: one pool of map processes for both halves that follows free commit
  (section 4). Off by default.
- `PIQ_BALL_PEAK_GB`: the ball step's peak commit the dynamic pool keeps free while it runs
  (default 12.5, measured on wbt and wbr). It is the most the pool ever keeps; the ball's stage
  can make it less (section 4).
- `PIQ_SITE`: site URL for pin links.
- `PIQ_HALF_WORKERS`: ball detector processes in the pass (default 12).

It sets these for every step:
- `PIQ_VIDEO` (the video)
- `PIQ_LINES`
- `PIQ_GIANT=50000` (the pale-surface finder rule the v17 ball needs)
- `PYTHONPATH` (the repo)

**Before anything long** (about 10 s), it checks:
- The video is 1920x1080 at 30 fps and decodes to its last two seconds.
- Every fixed input below is on disk, `pipeline/ballfit` included (`pitchiq/cli/preflight.py`).
- No other pipeline process is running.
- The disk has 45 GB free (5 GB once both passes are done).
- While steps that need them remain, 12 GB of memory is free and the GPU has under 3 GB in use.
- While a pass is still to run, 22.5 GB of commit (memory plus page file) is free. With less, the
  run prints a `WARNING` and goes on, since Windows can grow a page file it manages; it stops only
  if the page file has a fixed size or there is none (below).
- An existing `halves.json` entry looks like a game: halves 35-55 min, a break of 4-25 min,
  inside the video (`--trust-halves` skips this).
- With `--pins-from`, the earlier game's first half has its pins, panorama and keyframes.
- The Firestore key works, and the team and match exist.

`python -m pitchiq preflight` runs the machine checks alone.

## Where files live

| Root | What is there |
|---|---|
| `PitchIQ/pitchiq/balltrack/` | Code, **and** the pass's and ball step's outputs, all gitignored (`*.npz`, `h3d_*/`, `half/`, `plab/out/`, `evaluation/p2d/`). About 8.4 GB a game. |
| `PitchIQ-data/` | Calibration work, the ball step's work folder, maps, stats and run logs (about 1.5 GB a game). Also `pipeline/ballfit/`, the ball fit's shared inputs (40.6 GB, never delete). |
| `~/Downloads/` | The match videos (4-6 GB each). |
| Firestore `teams/{t}/matches/{m}/` | The coach's request, progress, panorama, pins and the published report. |

## Resuming

Every step is skipped when its output exists, so after a crash or a fix you run the same
command again.

| Step | Counted as done when |
|---|---|
| halves | `balltrack/halves.json` has the game (with the same video name) |
| camera | `pitch_registration/<tag>_reg.npz` and `<tag>_venue.npz` exist; the check when `stats/<g>/run/cal_health_<tag>.json` exists |
| pass | `half/<tag>/log.txt` says `HALF DONE`, and `pitch_registration/<tag>_camera.npz` (or, for a half passed before 2026-11-21, `h3d_hyb90/<tag>_smooth2.npz`) and `plab/out/<tag>_dets.npz` exist. Inside a half, every stage of every piece leaves `half/<tag>/<ptag>.<stage>.done`. A pass started early and cut off resumes from those marks; each run first deletes the go files `stats/<g>/run/ship_<tag>` and `half/<tag>/early.done`, so only its own camera and passes let a shipped chain start. |
| ball | `ball17.version(tag) == 'v17'` (its `p2d/v17` and `h3d_v17` files exist) |
| map | `PitchIQ-data/stats/map/<tag>.npz` exists |
| people (unless `PIQ_LOOK_JOIN=0`) | `stats/<g>/run/people_<tag>.key.json` matches the map, pieces, model and settings, and the cut map exists |
| stats | `pipe_<tag>.json` exists and `pipe_<tag>.key.json` matches this run's ours, attacking end and tag log, and says `source: table` and `pictures: true` (a report from the old video path, or from the table before it had pictures, is counted again) |
| publish | never skipped: the merge, map report and publish rerun every time |

**Switches and finished steps.** Only the stats step compares settings (its key, plus `team_veto` while
`PIQ_TEAM_VETO=1` and `look_join` with the people step); the pass, ball and map steps are counted as done
by their files alone, so a switch changed on a finished game does nothing to them. Of the six switches
once listed as missing from the keys, none reaches the stats: `PIQ_GIANT` is set to 50000 for every step
by `Run.env`; `PIQ_BALL_VER`, `PIQ_HOMOG` and `PIQ_P2D` leave the ball step's shipped v17 files absent
(it runs again and then stops with "left no v17 ball"), and the stats read the v17 ball by name. `PIQ_KEEP`
(other than 40) and `PIQ_TRUNC` change the pass's candidate files, so `check_inputs` (`switch_problems`)
stops the run before anything long when one is set and a pass is already finished that was made with
another setting. A non-default setting is saved as `half/<tag>/switches.json` when the pass starts
(`stamp_pass`; only before the pass has a `log.txt`), and a finished pass with nothing saved counts as made
with the defaults, so a run begun with `PIQ_KEEP=63` can be resumed with it. With both unset, nothing about
any key, stamp or file changes.

Each step logs to `PitchIQ-data/stats/<g>/run/logs/<step>.log`, and the run as a whole logs
to `run.log` beside it. Each step's end line in `run.log` gives its peak memory, for the
step's whole process tree, sampled every 30 s: in use (working set) and committed (what the
paging file has to back).

**After a reboot.** While it runs, `process_match` keeps `stats/<g>/run/active.json`. That
file holds the command, the folder, the PIQ_* settings, the key's path and the PID. A run
that ends clears it, whether it finished or stopped. A run the machine killed leaves it.
Two minutes after logon, the Task Scheduler task `\PitchIQ\Resume run` runs
`pythonw -m pitchiq.cli.resume`. That relaunches the newest cut-off run with no window, its
output in `run/resume.log`, and notes it in `run.log`. After 3 resumes in a row it gives up
and leaves a note instead. A resumed run whose machine checks fail (memory, the GPU, another
run) waits up to 30 min for them to pass, rechecking every 2 min: the desktop may still be
starting, and nobody is there to run it again.
- `python -m pitchiq resume --list` shows the marks.
- `--install` and `--uninstall` add and remove the task.

While it runs, the run also asks Windows not to sleep. That is the request a video player
makes, not a power setting.

**When a step fails.** A failed step is tried once more before the run stops, since every
step resumes from what it finished. When the end of its log says it ran out of memory
(`MemoryError`, `Unable to allocate`, the paging file, CUDA out of memory), the second try
runs fewer processes: the map with half its `--procs`, the pass with half its detector
workers and one ball lane. The ball step's second try waits for the maps beside it to
finish. Failing twice stops the run with the end of the step's log.

**Who hears about it.** A run that stops, crashes, waits for the coach's pins (once a wait),
is resumed after a reboot, or finishes writes a line to `run/notify.log` (`pitchiq/cli/notify.py`).
Once `python -m pitchiq notify --setup` has been run, the same line goes to the phone of whoever
runs the PC as an ntfy push (https://ntfy.sh: a free app, no account). Setup makes a long random
topic, keeps it in `PitchIQ-data/notify.json` and sends a test; subscribe to that topic in the app.
Stops and crashes are high priority, the end is low. Nothing is sent before setup, and a push
that fails never stops a run. The coach's card shows the step that stopped and, where it can say
it in plain words (the video, the halves, the machine not ready, the calibration, a step failing
twice), why (`Stop(..., coach=...)` in process_match). An email to the coach is for later.

## Fixed inputs (the same for every game)

| File | Size | Read by | What it is for |
|---|---|---|---|
| The video (`PIQ_VIDEO`) | 4-6 GB | nearly every step | Decoded frames |
| `balltrack/halves.json` | 3 KB | every step | Each game's half frame ranges, video name and overlay mask. Step 1 adds to it. |
| `pitchiq/weights/yolov8n.pt` | 6 MB | halves, pass (players) | Person detector |
| `balltrack/rank7.model.json` (+ `.affine.json`), `still4.npz` | 0.5 MB | pass (`detect_candidates`) | Ball candidate ranker and its settings |
| `balltrack/cls_C.pt` | 237 KB | pass (`score_candidates`) | Crop classifier scoring each ball candidate |
| `balltrack/tapnext_bridge/tapnextpp_512.ckpt` | 2 GB | ball | TAPNext++, which tracks the ball through gaps ("bridges") |
| `pitch_registration/vpitch.npz`, `vtop.npz` | 2 KB | 3D chain, stats | Default pitch template (used when a half has no venue file of its own) |
| `pitchiq/xg_model8.onnx` | 4 MB | stats | xG for shots |
| `botsort.yaml` (ships with Ultralytics) | - | stats `--video` only | Player tracker settings (the old stats path) |
| `balltrack/crop_labels/crops.jsonl` | 171 KB | ball | Hand crop labels the ball fit trains on |
| `PitchIQ-data/pipeline/ballfit/` | 40.6 GB | ball | The fit's dev data. Its README lists every file: `cache/` 17 GB and `tcache/` 22 GB crop caches, `devpass/` 712 MB frozen dev pass pieces, `crops/` 533 MB, `labels/`, `oof_cls/`, `prop/`, `clicks/`, `ckLlabels.json`, `models/` (ResNet-18 weights). |
| `shared/run-steps.json` | 2 KB | progress | Expected minutes per step, for the coach's progress bar |

## 1. Halves (5-15 min)

`pitchiq.experiments.halves <g>` samples one frame every 5 s. For each sample it records
how many people YOLO sees, how far apart they stand, and how far the camera panned (ORB).
Activity is the least of three shares over the minute around each sample: busy head
count, spread out, panning. A half may start only where activity rises after a quiet
minute (kickoff follows the lineup and the huddles) and end only where it falls into one.
Of those edges, `fit` keeps the two halves of 40-52 min, with a 4-25 min break, that hold
the most activity. Warm-ups, a senior-night ceremony and overtime fall outside.

On the 7 games with known halves (21 Nov 2026), every edge was within 2.6 min and 77%
within a minute. The old to-the-minute runs were 8-14 min off on eb (warm-ups), wb and wh
(a lone team warming up across the pitch). When a fitted half is quiet (activity under
0.4), the break is busy (over 0.35), or no two halves fit, the run stops and asks for
`--h1/--h2`, naming the plot. `--h1/--h2` skips the finder.

- Reads: the video and YOLO.
- Writes:
  - `plab/out/<g>_halves.npz` + `.png`: the signals and the activity, with the halves drawn on.
  - the game's entry in `halves.json`, to the 5 s sample. Every later step takes its frame range from here.

## 2. Camera (15-25 min a half, then the coach's pins, then 10-15 min)

1. **Panorama** (`pitchiq.experiments.pincal prep <tag> <lo> <hi>`), for each half:
   - It runs autocal's gather and prep: SIFT links between sampled frames, and paint masks. These go to `PitchIQ-data/autocal/<tag>/` (`gather.pkl`, `prep.pkl`, `spec.pkl`; about 420 MB a half).
   - Its worker processes run one OpenBLAS thread each (`autocal_run.spawn_pool`). With this PC's 28 threads, each worker's numpy and scipy otherwise reserve about 1.5 GB of commit as they load, so 12 workers committed 24 GB; now the step commits about 7 GB, with the same files byte for byte (session step 3.11, wbr1 and wbr2).
   - A loop closure then solves every frame's aim and zoom together, since the camera never moves.
   - Finally a colour panorama is built. The files go to `PitchIQ-data/pincal/<tag>/` (`keys/`, `keys.pkl`, `match.pkl`, `solve.pkl`, `pano_rgb.jpg/json`; about 50 MB).
2. **To the coach**: `upload_pano` writes the panorama to Firestore `cvPano/h1` (plus chunk documents `h1_<i>`). The coach pins it on `calibrate/?team&match&half`. The run polls `cvPins/h1` every minute and saves what it finds as `pincal/<tag>/pins.json`.
3. **Transfer** (`pincal transfer <h1> <h2>`): writes `pincal/<h2>/transfer_from_<h1>.json`. If the tripod stayed put, the first half's pins carry over to the second, so the coach pins once. Otherwise the second half gets its own panorama upload.
   - Only the position and the field are the same in both halves. The aim differs, and so does each half's **zoom** (its loop closure knows it only to about 1%), so the transfer also measures the ratio of the two zooms (`zoom`), and the carried pins are scaled by it. Without that, ww2's carried pins were off by a median of 15 px and feet moved 4.7 m (2026-12-24). Against pins placed on each half, the measured ratio differed by 0.2% on the two matches tested (the pins themselves fix it to 0.1-0.14%), so a ratio within 0.1% of 1 is taken as 1.
   - A zoom that can't be told (under 30 agreeing keyframe pairs, the two directions of the fit disagreeing by over 0.5%, or a ratio over 3% from 1) is not guessed: the second half gets its own panorama upload and pins.
   - **Pins set for the second half always win over carried ones**: a `pins.json` that was not carried from the first half, `cvPins/h2`, or new pins after a set was turned down. Carried pins are marked `carried` (older files name a half in `from`); they give way to the coach's saved pins for that half, `--no-publish` included.
   - A bad pin on either half bends the joint fit, so when the joint check fails `pincal.blame` turns down the half with the pin whose removal lets all the other pins fit best; when the other half's best removal does nearly as well (within 1.25x), or either half has 5 pins or fewer (naming one was then wrong in about 4 of 10 trials), or the half to blame was turned down before, both halves are, naming the pin to look at in each. The coach's saved pins stay on the pin page; both halves must be saved again.
4. **Pin check**: the second half gets the first's pins here, unless it has its own. `fit_pins` then checks every pin against the rest. A set that doesn't fit is renamed `pins_rejected.json`, the coach is told why (`mark_problem` on `cvPano`), and the run waits for new pins.

   The first half's pass starts with this step, beside the panoramas (section 3a, "Started while the coach pins"). It does not start when the run will stop for pins (`--no-wait`, or no `--team`/`--match` to poll and no pins yet), nor with `--no-early`, nor when free commit is too short even for a lean start (section 3a).

   With `--pins-from <game>`, nothing goes to the coach. Step 3's check runs between `<game>1` and this game's first half (`transfer_from_<game>1.json`), and if the camera stood in the same place, `<game>1`'s pins are carried over (`pins.json` with `"from": "<game>1"`). The second half then follows the usual rule, taking `<game>2`'s pins only if the camera moved or its zoom against the first half can't be measured. A camera that stood elsewhere, or carried pins that don't fit, stop the run: leave out `--pins-from` and have the field pinned.
5. **Calibration** (`pincal cal <tag> --with <other> --install`): pins give camera position, aim and pitch size, and the paint polishes the aim. It writes `pincal/<tag>/cal/` and `pin_pose.json`, and installs:
   - `balltrack/pitch_registration/<tag>_reg.npz`: per frame, the image-to-pitch mapping (about 1 MB)
   - `balltrack/pitch_registration/<tag>_venue.npz`: the camera's reference view, its fit error and the pitch size

   **Every later step uses these two files to put pixels on the pitch.**
6. **Check** (`pitchiq.experiments.cal_health <tag>`): reads the video, reg and venue, and measures paint on the lines, far and near player height, and feet on the pitch. It writes `stats/<g>/run/cal_health_<tag>.json`. If `checks.cal_flags` finds a problem, the run stops unless `--trust-cal` is given.
7. **Against earlier games** (`pitchiq.experiments.venue_check check <h1> <h2> --out stats/<g>/run`, under a minute): the first half (and the second, if the camera stood elsewhere for it) is compared with every other game's keyframes on disk. A game filmed from the same tripod spot shows it: its keyframe pairs fit a pure turn of the camera (3 pairs within 5 px). The two calibrations of that spot must then agree. It writes `stats/<g>/run/venue_<tag>.json`, and the self-checks (section 6) flag calibrations more than 5 m apart. Nothing stops here.
   - At the same point the two halves' paint fit is compared (`err_p90` of the venue files): a second half over 2x the first is warned about in the log, and flagged by the self-check `paint`. The limit rests on two matches only (good 0.86 and 1.08, bad 3.9; 1.47, slightly wrong, passes).
   - The pitch paint alone matches between different fields (a plane maps to a plane), so a camera set up somewhere else at a field is not compared. Woodbridge's away field "matched" the home field's games on 6-21 keyframe pairs, but none came within 24 px of a turn.
   - Keyframes come from `pincal/<tag>/keys`. A half calibrated another way gets a 5-16 MB copy in `PitchIQ-data/venues/<tag>/` (`venue_check book <tag>`, from its autocal samples). On 2026-11-22 that was done for ww1, eb1, co2, pi2, wh2 and nb1: the home field's four games stood within 0.3 m of each other, while wh (the stadium) and nb share no spot with any other game.

With `--no-pins`, `pitchiq.experiments.autocal_run` replaces steps 1-5. It first calibrates one minute
(`autocal/<g>cam<k>/full.pkl`), then each half.

## 3a. Pass (`pitchiq.balltrack.half <tag> <lo> <hi>`, 50-110 min a half)

The half is cut into 5-minute pieces (9,000 frames, plus 300 frames of overlap each side;
Woodbridge had 9 and 10). The stages run in parallel lanes:
- the ball detector on the CPU (it sets the pace: a piece can start only once its chunks are detected)
- players on the GPU
- the classifier on the GPU
- two lanes of CPU ball jobs

Until 2026-11-21 each piece also got TAPNext bridges and the Hybrid 90 ball with its own 3D.
Nothing read them once v17 shipped, so they were dropped. On Woodbridge they finished 10 and 13
minutes after each half's last shipped piece, so a pass is about that much shorter (estimated
from the logs, not yet measured on a run).

| Stage | Reads | Writes |
|---|---|---|
| Ball candidates (`detect_candidates`, 12 processes) | video, ranker | `balltrack/<tag>.npz` (every candidate blob, about 28 MB), `<tag>pan.npz` (camera pan), `<tag>_timing.json` |
| Players (`player_lab`, GPU) | video, YOLO | `plab/out/parts/*`, merged into `plab/out/<tag>_dets.npz` (boxes, confidence, kit colour, colour descriptors; about 95 MB) and `plab/out/<tag>_feat.npz` (appearance features the map's linker uses; **4.2-7.4 GB kept, depending on the half** (stored uncompressed); written through a file-backed copy, see section 4) |
| Build a piece | the above | `balltrack/<ptag>.npz`, `<ptag>pan.npz`, `<ptag>ppl.npz` |
| Classify (`score_candidates cls_C.pt`) | video crops | `balltrack/<ptag>cls.npz` (each candidate's ball score) |
| Shipped chain (first the reg cut to the piece's window and a copy of the venue, then `mkpicks_one`, `ball_on_pitch`, `image_track`, `flight_scan`, `roll_speed_cache`, `flight_chain`, `smooth_ball`, `merge_air_and_ground`) | picks, reg, venue | `pitch_registration/<ptag>_reg.npz`, `<ptag>_venue.npz`, `evaluation/p2d/cls_B/<ptag>.npz` (the older tracker's 2D picks), `pitch_registration/<ptag>_*` (scan, chains, smooth, `ball3dd` = ball in 3D) |
| Stitch | every piece | whole-half `p2d/cls_B/<tag>.npz`, `pitch_registration/<tag>_ball3dd.npz`, `pitch_registration/<tag>_camera.npz` (the per-frame camera `H`, from the shipped chain's pieces: `balltrack/camera.py`), `half/<tag>/seams.json`, `log.txt` |

Each seam is cut at the frame nearest the chunk edge where both pieces' shipped balls agree
for 5 frames each side (1 px in 2D, 0.5 StatsBomb units in 3D). The old rule also needed the
Hybrid 90 balls to agree. Re-cut on the shipped ball alone, 2 of the 126 seams of the 14
passed game halves move: 7 frames in all, with the same 2D picks and camera and a 3D ball
within the tolerance.

**Started while the coach pins** (session step 3.12, 2026-11-23). Only the shipped chain
reads the camera (reg and venue). So `process_match` starts the first half's pass with the
camera step, beside the panoramas, with `--after stats/<g>/run/ship_<tag>`. Every other stage
runs while the panoramas are made and the coach pins, and the shipped chain waits for that file:
- **Beside the panoramas.** A panorama commits about 7 GB (its workers run one OpenBLAS thread each, section 2) and a pass 20 GB. The commit limit is RAM plus whatever the page file holds (39.8 GB on this PC on 2026-12-24, 31.8 + 8; it was 51 GB earlier), and other programs hold part of it. The panoramas still run one after the other, so the coach's comes first.
- **Only with room for both (2026-12-24).** A run of eb held 22.5 GB in the early pass and the first panorama beside 14.8 GB held by other programs, and free commit fell to about 0.9 GB (`PitchIQ-data/s4-3/timing24`), with the RAM check passed. Windows can grow a page file it manages, but not always in time: in one run (the ball step on eb, 22 Dec) the commit limit rose from 36.7 to 45.7 GB within 20 s, and at about 1 GB free in the eb run of 24 Dec it did not rise for more than a minute. So a pass starts early only if free commit covers the pass, a panorama if one is still to be made, and a reserve (`preflight.early_pass_room`): 29.5 GB, or 22.5 with the panoramas made (27 for the second half's pass while the first's shipped chain runs). Otherwise, unless the first half can start lean, `run.log` says `pass <tag>: not started early, it runs in its usual place:` with the figures, and it runs after the camera as with `--no-early`. The second half's early pass asks the same way, and counts the first half's shipped chain if it has started. With this PC's 39.8 GB limit, 25.0 GB was free just after a restart with the usual programs open (24 Dec 02:38), so about 14.8 GB was held by others. A whole first pass therefore starts early only on a rerun with the panoramas made (22.5 GB); beside the panoramas (29.5 GB) it needs a limit of about 44.3 GB, and below that it starts lean ("A lean start" below). The second half's does not start here even then: the first pass still holds about 4.6 GB when it asks, so it needs a limit of about 42 GB, or about 46 while the first's shipped chain runs.
- **The sizes** are constants in `pitchiq/cli/preflight.py`, measured on a whole match (eb, 24 Dec, `PitchIQ-data/s4-3/timing24/r2`: `stats/eb/run/run.log` and `logs/procs.csv`):
  - `PASS_COMMIT_GB` 20.0: the passes peaked at 19.8 and 19.9 GB. Without its shipped chain a pass holds 16.8 GB from its first minute, goes up to about 19 off and on from about minute 6 (19 itself first at about minute 9) and peaks near minutes 30 and 34, while the two panoramas take 35 minutes, so their peaks can meet and the start needs the sum.
  - `PANO_COMMIT_GB` 7.0: 6.6 and 6.8 GB.
  - `CHAIN_COMMIT_GB` 4.5: both lanes in a flight search, 4.25 GB, beside a pass that is already running.
  - `CHAIN_LEFT_COMMIT_GB` 9.0: the same with its pass process, for a resumed pass with nothing else left (8.7 and 8.85 GB; not measured on a resumed one).
  - `START_KEEP_GB` 2.5: with nobody at the PC, what the rest of it took still rose by up to 2.5 GB within an hour.
- **A pass in its usual place, when commit is short (2026-12-25).** A pass not started early takes fewer detector processes than `PIQ_HALF_WORKERS` if free commit at its launch is under `preflight.PASS_ROOM_GB` 22.6 (`preflight.pass_workers`: one fewer for each 0.9 GB short, never under 5; 21.8 GB free gives 11), and `run.log` says `pass <tag>: N detector processes, not 12: ...`. Measured draws of a 12-process pass were 19.2, 19.9 and 20.0 GB (eb1, eb2, ww2, 24 Dec) and 21.3 (ww2, 25 Dec, with 1.5 GB of other programs' growth; free commit fell to 0.51 GB); 21.3 + 1.3 kept = 22.6. On a repeat of 25 Dec that leaves about 1.4 GB at the lowest and costs that pass at most about 4 min (an estimate, not measured). A retry after running out of memory never takes more detector processes than the first try. The output is the same whatever the count. It is asked once, at the launch: programs that grow later than the draw above allows for are not covered. A half whose pass is done but for the shipped chain is not asked.
- **Waiting.** Before the first half's shipped chain may start beside the second pass, and before a failed pass is tried again beside another, the run waits for the commit that step needs, at most 15 min (`PASS_WAIT_S`), then goes on with a `WARNING`.
- **The check at the start** (`preflight.commit_problems`, `commit_warnings`). While a pass is still to run and free commit is under 22.5 GB, the run says so in one `WARNING` line and goes on. It stops only if the page file has a fixed size or there is none, read from the registry and never changed: then the limit cannot grow (close programs or restart the PC). A resumed pass is asked what it still needs: with only the shipped chain left (`half/<tag>/early.done`), that chain with the pass process around it, and the reserve; cut off anywhere else, what is left cannot be told and it only warns. Once both passes are done nothing is asked, since the later steps size themselves to the commit free.
- **A lean start (on by default, the owner's OK, 24 Dec 2026; `PIQ_EARLY_LEAN=0` switches it off).** Where a whole early pass has no room and a panorama is still to be made, the first half's pass may start with fewer detector processes and with its classifier held back (`preflight.early_lean`, from the commit free at the start: 9 processes with 25 GB, 7 with 23, 5 with 21.2; under 21.2 GB it waits as usual, since fewer would save under 15 minutes by a model, not measured). When the last panorama is made `process_match` writes `stats/<g>/run/panos_done`, the classifier starts and the detector goes up (`detect_candidates.detector_results`), as far as the commit free then allows and never past the count settled at the start (12 at 24.7 GB or more, 9 at 22.3, 8 at 21.2), which `process_match` passes as `--workers`. Both counts leave the pin calibration's 2.2 GB (`PINCAL_COMMIT_GB`), which starts as the pass goes up, and the classifier waits while there is no room for it (at most until the detector ends). By calculation at least 2 GB of commit stays free at every start it allows. The merged result is the same as a whole pass's; the part files are not (the chunks are cut over fewer processes), and the pass itself is slower, having started earlier. It gains about 22 minutes on a whole match (range 17 to 28; an estimate from one match; on eb1 it was 26 and 22 minutes ahead up to the end of the first pass). Switch it off with `PIQ_EARLY_LEAN=0` in the run's environment (any value but `1` is off), and the run goes as it did before there was a lean start; `--no-early` switches off every early start. `run.log` says at the start which way the run goes and why.
- **A lost worker ends the step (`balltrack/watched.py`).** Every step of a run that has worker processes uses pools that break when a process dies or cannot start; `multiprocessing.Pool` waits for ever. The detector also watches its shared matcher. The step writes one line, `DETECTOR STOPPED: ...` (`STOPPED: ...` elsewhere), ends with an error, and `process_match` tries it once more: the pass keeps its finished chunks, the camera steps and the ball step their finished stages, and a half's map starts over. A step that fails twice stops the run, and the same command resumes it. A killed pass's detector ends by itself, and a killed detector's workers and shared matcher do too. (The dynamic map pool, `mapsched.py`, replaces a lost process itself.)
- **Priority.** The early pass runs below normal priority, so the panoramas, the upload and the calibration keep the processor. Its children inherit that priority.
- **The go file.** The camera step writes `ship_<h1>` once the camera passes its checks (`go`). That also lifts the pass and its children back to normal priority.
- **The second half.** When everything but the shipped chain is done, the pass writes `half/<tag>/early.done`. By then its detector, players and classifier have finished, and the players' networks are freed from the GPU. The second half's pass then starts with `--after ship_<h2>`. That file is written only when the first half's pass ends, because two halves' shipped chains at once ran Windows out of commit (`flight_scan`). If the first pass ends before writing `early.done`, the second starts in `step_pass` as before.
- **Following and retrying.** `step_pass` follows each early pass like a step it launched, progress bar included. A pass that fails, or ends without `HALF DONE`, gets the usual one retry without `--after`.
- **When the run stops.** Any early pass still running is ended (`stop_early`), since preflight would refuse the next run beside it. That run resumes it from its marks.

This is not yet timed on a full game; step 3.15's run measures it. With `--no-early`, or once
the camera exists before the passes (a rerun), each pass runs after the calibration as before.

**Fast cores** (session step 3.14; on since 2026-11-23, with the owner's OK). Windows runs
the pipeline's processes in efficiency mode (EcoQoS), which on this PC's i7-14700F keeps them on
its 12 E-cores while the 16 P-core threads sit idle. `process_match` takes every process a step
starts out of efficiency mode within 2 s (`pitchiq/fast_cores.py`; a child doesn't inherit it,
so each one is switched), and tells its steps so through `PIQ_FAST_CORES=1` in their
environment: the ball step's 3D then uses 16 flight-search workers instead of 6. Set
`PIQ_FAST_CORES=0` before a run to keep it off; a step run by hand has it off. It is a
per-process hint, like a priority; no system setting changes. The catch: a run uses the fast
cores too, so the PC feels busier while one is going. Outputs are byte-identical. Measured one
piece at a time on a quiet PC: the pass's ball detector 1.6x faster (347 -> 212 s a chunk), the
player detector 2.3x (254 -> 111 s), the ball 3D's flight search 4.0x (574 -> 144 s), the
TAPNext bridges 4% (they keep the GPU busy). Half precision for the player detector was only 3%
faster again and moved boxes, so it was not taken.

**The detector inside the pass** (session step 3.17, 2026-11-23/24). The ball detector is the
pass's critical path: on wbt2 it finished at 62 min of 68, the players at 47. Its workers run
about a fifth slower inside the pass than alone on the same chunk (a worker's mean: k015 362 s
against 302 s, k016 411 against 333), and how much depends on what overlaps them: in a 4-chunk
test pass, 340 s beside player detection, 418 s beside player features, the classifier and a
shipped chain. Each worker used to commit 1.65 GB for 0.75 GB in use, because a spawned worker
loads numpy (through `import pitchiq`) before `worker()` asks for one BLAS thread, so OpenBLAS
reserved buffers for all 28. `detect_candidates.one_blas` now has the workers start with one
thread: 12 workers peak at 14.7 GB instead of 23.4 GB, at the same speed, every part
byte-identical. Tried and not kept, on wbt2 k014-k017 (PitchIQ-data/s3-17/ab.py, ab16.py):
the shipped chain below normal priority (detector 1527 -> 1530 s, so the slowdown is sharing,
not scheduling), and 16 workers instead of 12 (1527 -> 1448 s, every output after the
detector's own parts identical, but RAM fell to 3.2 GB free: a pass beside the panoramas would
page). 20 workers alone are only 12% faster than 12.

## 3b. Ball (`pitchiq.balltrack.ball17 <g> <tag1>,<tag2>`, 150-270 min a game)

This is the shipped ball since 2026-11-18. It runs once per game, after both passes, with
both halves' maps running beside it (section 4). It keeps the coach's progress bar.

**Reads:**
- the game's pieces (`<ptag>.npz`, `cls`, `pan`, `ppl`)
- `pitch_registration/<tag>_ball3dd.npz` (used as the air mask)
- the video
- all of `pipeline/ballfit` and `crop_labels/crops.jsonl`

The fit reads the dev halves' pieces from the frozen `ballfit/devpass`, never from the live
ones in `balltrack/`.

**How it works:**
1. Crop caches of this game's candidates.
2. Three rounds; with the shortcuts (`PIQ_BALL_FAST`, on by default since 2026-12-27) only rounds 1 and 3, 8 epochs instead of 12. On eight games' Ball Clicker answers they score 397 right / 14 wrong against 396 / 15; on a whole West Windsor run 101 / 2 against 104 / 2, with the ball step at 96 min against 126 (PitchIQ-data/s4-3/fastww_result). Each round mines the game's own confident tracks under the last round's scores, trains a ResNet-18 crop classifier on those tracks plus the dev rows (two seeds, about 5 min each), and maps the scores onto `cls_C`'s scale. The dev rows are loaded once, kept in `ball17/<game>/fit_rows_*.pkl` (~2.3 GB) for the later rounds' fits and removed after round 3 (since 2026-12-25; the same arrays; 75 s loading becomes 1 s in rounds 2 and 3).
3. Two tracking runs, on the round 1 and round 3 scores (`skip:2+enter:1+kin:4`, a lost-ball gate, TAPNext bridges over gaps up to 60 frames). Until 2026-11-23 the bridges went up to 180 frames. Session step 3.13 measured 60 against 180 on eight games' Ball Clicker answers: 5 fewer right and 1 fewer wrong of 541 right / 13 wrong, with wbr's events and team stats almost unchanged. It saves about 77 minutes a game. Games run before then keep their 180-frame bridges; the shorter tracks are saved under new names (`_g60`), so nothing old is overwritten.
   TAPNext's window has been 256 px since 2026-11-24 (384 before). Session step 3.16 measured it on the same eight games: the same score (535 right / 12 wrong), tracks about 1.3 px from 384's at the median, and about 70 minutes less a game. wbr's events moved a little more than a random 1.5 px nudge of the bridged frames moves them (906 of 1035 kept, against 939). Bridges at 256 px are saved under new names (`_s256`), so a game's 384 px tracks are never mixed in. Two changes of 2026-12-25 save bridge time with the same output: a second thread decodes the next tracks' frames while the card works (`read_ahead.py`, at most 64 frames or 0.4 GB ahead; `PIQ_BRIDGE_READ_AHEAD=0` turns it off), and a backward track stops once every gap using it is rejected (its unrun frames are saved as 1e6 px, so a rejected gap's saved track is not a full one; 3.5-4.6% of the frames).
4. A merge: a frame keeps a ring where either run has one, and none where they disagree by more than 15 px.
5. The 3D chain (`evaluation.mk3d v17`).

**Overlap or wait (2026-12-23):** the first half's 3D runs beside the second half's bridges only when there is room for `OVERLAP_MIN_PROCS` = 8 flight-search processes (`Game.overlap`, read from free commit at the moment of the decision, i.e. 0.3 + 8 x 0.15 + 8.4 for the bridges + 1.5 kept = 11.4 GB); with less it waits: bridges of half 2 first, then the 3D of half 1 with nothing beside it (free commit read again then, normally 16 processes). One line in `ball17/log.txt` says which and why (`3D eb1: overlaps the bridges of eb2: room for 16 processes (>= 8): ...` or `3D eb1: waits for the bridges of eb2: room for 1 processes beside them (< 8, slower than waiting): ...`; `starts now` when the next half's bridges are already done or there is no next half). The limit is derived, not guessed (`overlap_min_procs`): overlapped the pair takes max(B, T(n)), waiting B + T(16), B the bridges, T(n) the 3D with n processes. Bridges and 3D times of the real runs (`ball17/*/log.txt`, `fullmatch2/.../eb`): eb B 1877 / 2277 s, T(16) 1172 / 1102 s; wbt 4076 / 4646, 1001 / 822; wbr 6146 / 7297, 1521 / 1438; pi 2239 / 2127, 1222 / 879; co 2380 / 2086, 2189 / 1829; ww 1881 / 2192, 1684 / 1825; wh 867 / 758, 238 / 233: the 3D is 0.25 to 0.92 of the bridges, so with enough processes it is hidden in them and overlapping saves all of T(16) (17 to 37 min a game, 20 min on eb). T(n) follows the measured speed-up of the flight search (eb1, 300 starts: 315 / 76 / 32 s at 1 / 4 / 16 processes, i.e. x1 / x4.1 / x9.8, log-log between); with the worst real ratio (co1, 0.92) and a 20 % margin overlapping beats waiting from 8 processes up. Per game, eb (B 2277, T(16) 1172) and wbt (B 4646, T(16) 1001), seconds from the start of the second half's bridges to the end of both: at 11.4 GB free and more it overlaps (2277 and 4646, the 3D hidden; 12 processes at 12 GB); under that it waits (3449 and 5647), where one process beside the bridges would take 11 537 (3.2 h) and 9854. The bridges' own slowdown beside a 3D (0 to 19 % longer than the first half's, the halves differ in length) is inside the margin. The same output either way: the 3D of half t reads only half t's files (`evaluation/p2d/<ver>/<t>.npz` from `merge(t)`, the registrations and venue of t, its own `<t>_*` files in `h3d_<ver>`), the bridges of the next half read its replay caches and write `tn/`, `export_r*/<next>.npz` and `p2d/<next>.npz`, so neither reads or writes the other's files (they already ran side by side before); the order changes only when each starts, and the scan is cut into 32 pieces whatever the process count. Never a deadlock: a waiting 3D starts when the next half's bridges end, and also when they fail (the failure is raised after it is started, as before); a resumed run skips finished steps as before. Pools found with the same fault (very few processes where waiting would be faster): none that is small to change. The last half's 3D (nothing beside it; 16 processes from 4.2 GB free, 1 under 2 GB) and the caches (cache 184 s and tcache 217 s on eb at 6 processes, so 20 to 40 min at 1) are bounded; replay (8 s) and mine (17 s) are seconds. The fits are one training process each (`ball17 _fit`), not a pool; the map scheduler (`mapsched.BallModel`) covers what runs beside the map.

**Memory (2026-12-23):** the ball step's pools take as many processes as the commit free when they start allows (`preflight.pool_procs`: n with parent + n x each + the step beside + 1.5 GB kept <= free commit, at most the old number (16, or 6 in efficiency mode, for the flight search `FS_WORKERS`; `ST_PROCS` 6 for cache and tcache; `RP_PROCS` 6 for replay, 4 for mine), never under 1; with no reading of commit, the old number) and say how many and why in one line (`3D eb1: 11 flight-search processes (at most 16): 8.0 GB commit free, ...` in `ball17/log.txt`; `cache: ...` in the step's own log). Measured on eb1 (PitchIQ-data/s4-3/balltest): the flight search with 16 workers holds 2.6 GB of private bytes (0.15 GB a worker + 0.3 GB parents; peak 2.88 GB with the sampler), and its output (403 481 windows) is byte-identical to the one the real run made, because the scan is cut into 32 pieces whatever the count and `roll_speed_cache` rows are independent. The 3D of the first half runs beside the other half's TAPNext bridges, so it keeps `BRIDGE_BESIDE_GB` = 8.0 GB free for them. With 0.3 GB parent, 8.0 GB beside and 1.5 GB kept, 16 / 12 / 8 / 5 GB of free commit give 16 / 14 / 1 / 1 flight-search processes (the last half's 3D, nothing beside: 16 / 16 / 16 / 16). `POOL_EACH_GB` for cache, tcache, mine and replay (1.0 / 1.0 / 0.8 / 0.8) are above what eb1 needed (2026-12-24, one half: 0.40 / 0.44 / 0.05 / 0.08 GB a process) and stay as the safe side. Every child of the step gets `OPENBLAS_NUM_THREADS=1` unless set by hand (numpy+scipy commit 1.5 GB a process at 28 threads, numpy alone half that: cache on eb1 peaked at 7.75 GB without the setting and 2.73 GB with it, the same output in the same 97 s); the eb run of 2026-12-23 already had it from its env.sh. `flight_chain` in the last 3D takes up to `FS_WORKERS` processes by the same rule (0.3 GB parent + 0.15 each), one for each chain's candidate fit; chains share nothing a fit changes, so its output is the same whatever the count (ww2: 419 s in one process in the run of 25 Dec). The shipped chain of a pass runs it in one. A `MemoryError` in a fit is never dropped as a failed start: on several processes the fit starts over on one, and on one the step fails. The dip to 0.27 GB free in that run was the first half's 3D (16 workers, 2.6 GB) starting together with the second half's bridges (CUDA, about 8 GB) on 1.4 GB of base, with about 24 GB of commit held by other programs.

**Writes:**
- `PitchIQ-data/ball17/<g>/` (about 510 MB of working files and `log.txt`)
- `evaluation/p2d/v17/<tag>.npz`
- `h3d_v17/<tag>_ball3dd.npz` + `_smooth2.npz`: the ball everything after this reads. Each
  frame's state is 'air', 'ground', 'unsure' (seen, but neither a flight nor the ground path
  vouches for it; the stats treat it as no ball) or 'none' (`merge_air_and_ground`, step 3.3)

## 4. Map (`pitchiq.experiments.wholemap <tag> --procs 8`, 15-40 min a half)

The map links players in back-to-back 3-minute windows and puts them on the pitch. It lines
teams up across windows by shirt colour, and keeps which side each team stands on.

**Dark halves (the owner's decision, 2026-12-25).** At night or under a low sun a white kit and a
dark one can both read near-white, and whole windows got each other's team names. A half is dark
when, over 32 frames spread through it, the median share of the picture with HSV value under 50
is 9% or more; its windows are then named by which team's shirts are lighter than the grass
beside them, and the map has `kit_rel`. Dev halves: dark wb1 19%, co2 13%, pi2 47% (windows that
change: co2 12; pi2 4, 5, 6; wb1 none); day ww, eb, nb1 1-5%. wh2 (6%, floodlit and bright)
reads as not dark; the rule changes none of its windows. A video that cannot be read keeps the
colour rule. A finished map is kept as it was made; a run resumed from before this change keeps
the rule off.

Each map process used to unpack the whole half's features (4.7 GB) for itself, and 8 of them
ran this PC out of memory on wb1. Now the map unpacks them once to `plab/out/<tag>_feat.npy`
and every process reads that one copy through the OS cache (`player_lab.feature_cache`);
`process_match` removes the copy after the map. It also starts only as many processes
(at most 8) as fit in the memory free then, and says how many and why in `run.log` (`preflight.map_procs`, 2026-12-23): the fewer of what free RAM allows (`MAP_GB` = 3 GB each, 3 GB left over, plus what the ball may still ask for in RAM when it runs beside) and what free commit allows: the most workers n for which parent 2 GB + 2.3 GB x n + 1 GB kept free (+ what the ball may still ask for in commit) fits into free commit, never under 1. What the ball may still ask for is its measured peak less what its process tree holds now (`preflight.ball_left`, never under 0; the whole peak while its process is not there; `PIQ_BALL_GB`, 6 GB of each, when its use cannot be read): `BALL_RAM_PEAK_GB` 6.6 GB of RAM in use (the sampled peaks of `end ball17` in run.log: wbr 6.3, wbt 6.6, eb 6.5) and `BALL_COMMIT_PEAK_GB` 12.5 GB of commit (wbr 11.8, wbt 12.5, eb 10.6). So 33 minutes into eb's ball step, which then held 5.3 GB of commit, the maps kept 7.2 GB of commit free, not 6 on top of a figure that already lacked the ball's 5.3. `PIQ_MAP_PROCS` is the most, under both rules. Measured private bytes of the whole map tree (run.log, `PitchIQ-data/s4-3/fullmatch/RESULT.md`): wbr 3 workers 8.8 GB, 2 workers 6.5; wbt 2 workers 6.1, 1 worker 4.3; ww1/ww2 2 workers 3.9/4.3; ww 3 workers 6.88; that is 1.8-2.3 GB a worker and a parent of 0.3 GB (ww) to 2.5 (wb). The parent holds every window's result, so it grows with the half; nothing cheap before the start predicts it, so 2 GB is used (a test checks the estimate covers every case above). On this PC commit, not RAM, runs out first: the ww run was given 3 workers by free RAM, needed 6.9 GB with about 7 GB free, and was stopped. With a 2 GB parent, 8 / 7 / 5 / 3 GB of free commit give 2 / 1 / 1 / 1 workers (a 0.3 GB parent: 2 / 2 / 1 / 1). If free commit cannot be read, or the system is not Windows, only RAM counts. The wait before a 1-worker map no longer counts the ball's reserve (a ball step of hours does not give memory back): the map waits only if free commit is under `MAP_WAIT_FREE_GB` = 4.5 GB (measured 1-worker maps peaked at 2.2 and 2.8 GB committed on eb and 4.3 GB on wbt), checking every 30 s for at most 5 minutes before its first start, then starts with a WARNING in `run.log`; before a retry after the map died (at 1 worker) it waits up to 15 minutes the same way. The choice between 1 and more workers is as strict as before. Real cases (`tests/test_retry.py::test_the_rule_on_the_real_games`): eb1, just before the ball starts (15 GB RAM, about 3.0 GB commit free) 1 worker and a wait of up to 5 min; eb2, 33 min into the ball (11 GB RAM, 5.2 GB commit free) 1 worker and no wait (the old rule waited up to 15 min for 11.3 GB); ww without a ball step, 7 GB commit free: 1 worker, no wait; plenty of memory: 8. The worker count does not change the map: each window is linked and mapped on its own in `wholemap._one` (no random numbers, nothing shared between windows) and `Pool.imap` returns them in window order. A worker holds one 3-minute window and the features are one shared memory-mapped file, so a longer half costs the parent, not the workers.
When `<tag>_feat.npz` is missing, it rebuilds it first (`player_lab features`, about 13 min).

**How `player_lab.features` writes `<tag>_feat.npz` (2026-12-23).** It used to gather every detection's 1024 float16 features in one array (9 GB on ww1, which passed the free commit three times) and compress that. Now each 5-minute piece (itself saved uncompressed since 2026-12-24: deflating it held the pass's players thread; a deflated piece from an earlier run is reused) goes into a file-backed `.npy` (`<tag>_feat.npz.raw.part.npy`, 6.7 GB on ww1, pages the OS can drop, not committed memory), and that file is copied into `<tag>_feat.npz.part.npz` 16 MB at a time, so memory does not grow with the length of the half. The result is an ordinary `.npz` (`feat`, `layer`; same rows, order and values), stored uncompressed since 2026-12-24 (ZIP_STORED: deflating took one core about 4 minutes a half while the next step waited, and saved a tenth; older deflated files load as before), so every reader, the resume rule (`<tag>_feat.npz` exists), the clean-up is unchanged, the map's unpacking to `_feat.npy` (`player_lab.feature_cache`, like `wholemap.build_feature_cache`) copies the zip's `feat.npy` member 16 MB at a time to `.part.npy` and renames it (the same bytes `np.save` would write; read to the end, so a cut-off or damaged `.npz` raises and leaves no `.npy`), and a folder with only an old `_feat.npz` loads as before. The `.npz` takes its real name by a rename after it is whole, so a stop leaves no file that passes as finished (the raw copy and the `.part` files are removed, also after an error). Cost: up to 9 GB more disk while the step runs (the raw copy, beside the finished pieces), so the pre-run disk check is 45 GB, not 35; kept size is about a tenth more than deflated (4.2-7.4 GB a half: ww1, 3,263,574 rows, 6.7 GB against 6.0; ww2 7.4 against 6.7). Measured on ww1: the output folder peaked at 17.6 GB during the step (the 5-minute pieces are there too), the step took 15 minutes, and its memory peaked at 4.3 GB. The 45 GB check still covers it: with pieces stored (that measurement had them deflated) the step holds at most the pieces, the raw copy and the file being written, 3 x 7.4 = 22 GB on the largest half seen (ww2), so the second half of a game, with the first half's 7 GB kept, peaks about 30 GB above the start, with room for the 10 GB pagefile and the other outputs.

**Pieces for the joiner (`PIQ_MAP_PIECES=1`, off by default).** The map links each window with the call `idlink frags` would make again later (15.8 min and 6 GB a half), so with the switch on each window's linker pieces are kept too (`experiments/fragpieces.py`) and saved beside the map as `<tag>_frags.npz` (about 70 MB), stamped with a hash of the map's arrays. `idlink frags` uses them when the stamp matches its map, stops if they are another build's, and links again when there are none; off, the map writes what it always wrote. A half whose map is already complete is skipped by `process_match` and by `--dynamic` alike, except that `--dynamic` with the switch on maps it again for its pieces alone and leaves the map file untouched. So **a half that already has its map gets pieces only by hand**: `PIQ_MAP_PIECES=1 python -m pitchiq.experiments.wholemap <tag> --dynamic --procs N` (the half is linked and mapped again in full; the pieces are saved only if the windows give back the map on disk, else it says so and writes nothing). Switching `PIQ_MAP_PIECES` on for a `process_match` run does not do this: it skips a half whose map exists. Pieces left beside a map that was then made again (switch off, or other inputs) do not match it: `idlink frags` stops and names the file; delete it to link again. A window whose pieces fail is mapped as usual and the half gets no pieces file, so `idlink frags` links again. The pieces file also holds `dot_frag` (version 2): for each dot of the map, in the map's row order, the row of the fragment it is drawn for (the same rows as `frags_<tag>.npz`), or -1 for a guess or an identity seen on fewer than 3 frames; `fragpieces.dot_pieces(map_path)` reads it after the stamp check and answers 'incomplete' for a version-1 file (written before 2026-12-22), which `--dynamic` with the switch on maps again for its pieces. The map file is the same with the switch on or off. A dot's position is smoothed over the whole segment of the slot it sits on, which can chain several identities, so it lies near its fragment's own samples but not on them. `idlink frags` also reads the camera from `pitch_registration/<tag>_camera.npz` now, and only where that is missing from the old `h3d_hyb90` file.

**One pool that follows memory (`PIQ_MAP_DYNAMIC=1`, off by default).** `python -m
pitchiq.experiments.wholemap <tag1> <tag2> --dynamic --procs 8 --ball-reserve-gb 12.5`
(`pitchiq/mapsched.py`). Both halves' windows go into one pool, the first half's first, and
each half's file is written as soon as its last window is in, to `<tag>.part.npz` and then
renamed, so a stop or a full disk never leaves a half-written `<tag>.npz`. A half whose file is
already complete (it opens and holds the same windows) is not mapped again, so a stopped run
resumes with the half that is not done. A finished map is also not taken when it is older than
the half's detections, features or camera file. Before any process starts, each half's unpacked
feature copy (`<tag>_feat.npy`, if it is missing or old) is built one half at a time. The copy is
needed before the first process: without it every process decompresses the whole 4.7 GB itself
(the 2026-11-19 out-of-memory). It is built by copying `feat.npy` out of `<tag>_feat.npz` 16 MB
at a time (`wholemap.build_feature_cache`; same float16s, written to `.part.npy` and renamed),
which needs about 0.5 GB (assumed) and not the 4.9 GB the old build held, so it waits only for
4.5 GB of room (1.5 GB after 30 min), the reserve counted. A copy that is current is reused (the
map step deletes it only after the maps). A file without the member falls back to the old build
and its 9 GB (6 GB after 30 min). Every 3 s the scheduler reads the system's free commit
(`GlobalMemoryStatusEx`, the `FreeVirtualMemory` of `Win32_OperatingSystem`; not free RAM)
and:
- starts one more process only if free commit less the ball's reserve and less 2.3 GB for each
  process started in the last 90 s covers 2.3 GB more plus 4 GB left over (2.3 GB is the
  largest measured commit of one added process: 1.8-2.3 GB, wbt and wbr run.log; the old
  `MAP_GB` assumed 3.0);
- keeps the ball's reserve only while the ball runs: what the `pitchiq.balltrack.ball17` process
  tree holds now (each process counted once; ball17's `_fit` and `_bridge` children name ball17
  in their own command line) is taken off the reserve, which is the whole peak until that process
  is first seen (at most 3 min) and nothing once it is gone. While it runs, the reserve follows the
  ball's stage (`mapsched.BallModel`, table `BALL_STAGES`): the most the ball can hold within
  30 min, plus 1 GB, less what it holds now. The stage is read from the command lines of the
  ball's tree: `cache.py` / `tcache.py` (crop caches), `ball17 _fit`, `hko.py`, `replay.py`
  (fits), `ball17 _bridge` (bridges), `mk3d` (3D); bridges and 3D together are the 12.5 GB
  stage. The table holds only the *measured* 12.5 GB peak, the stage lengths from wbt's
  `ball17/log.txt` (bridges' length is an estimate) and *assumed* holds for the others (cache 6,
  tcache 6, fits 9.5, bridges 9, 3D 9 GB: nobody logged commit by stage on wbt). So it is used only
  as far as it can be trusted: a stage can start no sooner than 0.6 of its predecessors' typical
  lengths (scaled by the game's frames against wbt's 169 802), a stage whose beginning was not seen
  counts as ending at once; and the whole peak less what is held is kept when the stage cannot be
  told (its own process alone, an unknown command line), or when the ball holds more than its
  stage's assumed hold (10 % + 0.5 GB), after which the table is distrusted for the run (said once
  in `run.log`). Only lower bounds on time are used, so a stage that runs longer than expected
  cannot make the reserve small;
- lets a process that has finished a window go, instead of giving it the next, when less than
  4 GB is free (one process always stays; 2 GB until 2026-12-22, which left ~2 GB when a ball
  stage jumped by 5);
- puts a window back if its process dies (a `MemoryError` in a window makes its process exit,
  so it counts as a death), starts nothing for 5 min, a pool with no process left included,
  stops the run if one window kills 3 processes, and fails at once on a Python error in a window;
- lets the first process start after 30 min with less room than usual, as the fixed pool did,
  but once, and only when free commit less the reserve covers 2.3 GB plus 1 GB (a worker adds
  up to 2.3 GB; under that the PC would be left at zero). With less it keeps waiting and says
  so in `run.log` every 10 min (`--run-log`), until room comes.
It logs every start and retirement (to `run.log` too) and, at the end, the most processes and
the least free commit seen. With `--run-log` it also writes `memtrace.csv` next to it, a line
every 30 s: time, free commit, free RAM, whether the ball step runs, its stage and commit, the
map processes, and the ball reserve last used. `PitchIQ-data/orchestrator/speed/memtrace.py` writes
the same columns beside any run (normal or dynamic, reads only, ends with the run). The first
real run's trace replaces the assumed holds in `BALL_STAGES`. Same arrays as the fixed pool; process_match passes `--procs` as the most, so a
map that ran out of memory still retries with half. Off, `map_one` runs one half at a time
as before.

**Beside the ball.** The two halves' maps run one after the other in a thread of their own
while the ball step runs (`step_ball_and_maps`, `map_one`):
- They leave free, on top of the usual 3 GB, what the ball may still ask for (its measured
  peak, 6.6 GB of RAM and 12.5 GB of commit, less what its process tree holds now), so they may
  start fewer processes than they would alone. With the ball already done they get it all.
- A missing feature file is rebuilt first, before the ball starts, because it needs the GPU.
- The progress bar stays on the ball. A map still running when the ball finishes takes the
  bar over; the maps add no time to the estimate (`"beside": "ball"` in `run-steps.json`).
- A failed map is told at once (`run.log` and the phone), and the run stops once the ball
  finishes. A failed ball waits for the maps to finish before the run stops, so no map is
  cut off halfway.

**Reads:**
- `plab/out/<tag>_dets.npz` and `_feat.npz` (unpacked to `_feat.npy` while it runs)
- `pitch_registration/<tag>_camera.npz` + `_venue.npz`: the per-frame camera and the venue
  (`balltrack/camera.py`, `PannedCamera.from_camera`). No ball file. A half passed before
  2026-11-21 gets its camera file from its pass's pieces the first time it is mapped.
- `halves.json` (for the video)

**Writes:** `PitchIQ-data/stats/map/<tag>.npz` (about 12 MB). It holds every dot on every frame: x and y in metres, track, team, role (player, keeper, referee, other) and formation slot, plus per-window kit colour and side.

## 4b. People (`pitchiq.people step <tag>`, unless `PIQ_LOOK_JOIN=0`, about 4-6 min a half)

Part of every normal run: `process_match` runs it after the maps and before the stats (`STEPS_PEOPLE`), and
`PIQ_LOOK_JOIN=0` runs without it (the old `"clusters"` report). One function decides
(`map_table.look_join_on`), and every step's process gets the parent's answer. The run stops at the start if
the look model is missing, or if a reused map has no pieces, and says how to run without the joiner. It also
stops when a coach has already named figures or reviewed events on a report made without the joiner, and
checks that again before it publishes; names saved on a report the joiner made are kept. A run cut off while
the joiner was off by default is resumed with it off (its mark has no `PIQ_LOOK_JOIN`); one run again by hand
is made with the joiner, both halves' stats counted again. Per half the step makes the look file
(crops from the video, one embedding each, GPU for under a minute), joins the map's pieces into persons
(`idlink.Half`, LOOK at 1.25, no shirt numbers), cuts each map track where the person changes, applies rule R-g
to give every stretch an entry, **refuses** any stretch that would put its entry in two places at once or join
two places nobody could run between (12 m/s less 1 m), and writes the cut map `stats/map_people/<tag>.npz` (the
map with `trk` renumbered: a track's first piece keeps its number and each later piece takes the next unused one above the map's largest, so numbers stay small, because the stats' frame rows hold them in float32, exact only to 16,777,216 and checked; `stats/map/` is never touched)
with the entries. Needs a map made with the pieces (`PIQ_MAP_PIECES=1`, section 4: a half already mapped without
them gets them by hand, and the step stops and says so). The step resumes while its key (map and pieces files,
model hash, settings) holds; the stats key gets `look_join`, so stats made without it, or with another model or
setting, are made again. The stats then read the cut map and make one report entry per person in place of the 2 s
clusters: `minutes_tracked` is seen time (the span is `span_s`), each cut piece is measured on its own (no line
across a join), a top speed comes only from pieces of a second or more and is withheld above 36 km/h, residual
and un-personed entries are rows only when seen a minute, and the half's distance is printed beside what the uncut
tracks would have shown (a warning past a 25% fall). A failing look step stops the run; nothing falls back.
The publish reads the cut map too, and the viewer reads the map that matches the report's
`identity_mode`. Whole matches run with it are in `PitchIQ-data/s4-3/fullmatch/RESULT.md`; the first proof is in
`PitchIQ-data/s4-3/build2/CONNECT2.md`.

**Names and the identity mode.** A report made from entries says `identity_mode: "people"` (the half's report,
the merged one, the identity document and the viewer index); every other report carries no mark and counts as
`"clusters"`, so with the joiner off a report is exactly what it was. `merge` refuses halves of two modes, and halves made with and without `PIQ_TOP_FULL_WINDOW=1` (a report with no `top_full_window` mark counts as off). A step's card judges only the text its latest try wrote to the (appended) step log.
`publish_to_firestore.publish` and `publish_viewer` (so `process_match`, `publish_report`, `publish_viewer` by
hand) call `check_names_match_mode` right before their first write: when a coach has named figures
(`cvMapping/players.byCluster`) or reviewed events (`cvReview/decisions`) and the published identity document's
mode differs from the new report's, it refuses and writes nothing. Names but no published identity document are
refused too, whichever kind the report is (2026-12-22; before, a `"clusters"` report went): nothing shows which kind
the names belong to, and an ordinary game cannot get there, since a coach can only name figures that document lists
and the site cannot delete it. The refusal is a `NamesRefused`, written in plain words (what was protected, that
nothing on the site changed, the choices: the same kind as before first, clearing names second). `publish_report`
and `publish_viewer` exit 3 for it (other refusals 1); `process_match` stops at once on that code, without the
second try, and its card says a coach has already named players and nothing was published or changed. Every other
failed step is still tried twice. A read that fails refuses too (retried as any failure). With no names, or the same mode,
the publish is as it was. With the joiner on, `process_match`'s own `check_names` asks this at the start. With it off, a run
that is going to publish (not `--plan`, not `--no-publish`, which touch no site) asks the same question at the
start (`check_names_early`, before the first step), so a refusal comes before the hours of work and not after;
a site that cannot be read then is a warning in `run.log` only, and the check right before publishing stays.
On the coach's card a refusal for a match with no published report says the report "could" put the names on the
wrong players (unknown, not wrong), and a publish that failed twice because the names could not be read says
they could not be checked (found by the words in the step's log; exit codes are unchanged). The check for the pieces
(`PIQ_MAP_PIECES`) of a finished map is in `check_inputs`, before anything long. The stats print `listing:`: seen
minutes and distance in the entries shown (seen a minute) and in the ones left out. The progress card shows
`people_<tag>` as its own step, "Telling the players apart" (`shared/run-steps.json`, 4-6 min a half; not
counted in the time left with `PIQ_LOOK_JOIN=0`). Fixes after the review: `PitchIQ-data/s4-3/connectfix/FIX.md`.

## 5. Stats (`pitchiq.experiments.cached_report half <tag>`, 2-5 min a half)

First, `process_match` reads both halves' maps to decide which end ours attack. They must
disagree between halves, or the run stops. Then the stats step counts on the half's
players-and-ball table (`pitchiq/map_table.py`, `pipeline.analyse_table`). The map has already
found, linked, placed and split the players, so the video is not read again. Nothing is
detected, tracked (BoT-SORT) or split by team a second time, and there are no
fixed-camera warnings. The counting code is the same code `analyse_match` runs: possession,
territory, touches, passes, shots, xG, phase of play, keepers, the identity merge and team
shape.

- **Frames in metres.** Each seen dot is a box `PLAYER_HEIGHT_M` (1.8 m) tall standing on it, so
  the distances the stats measure in player heights are fixed lengths: 1.2 player heights is
  2.16 m. The map's guesses (dots nobody saw on that frame) are left out.
- **The ball.** The ball is the v17 ball in metres, observed where it is a detector pick. A ring
  the 3D chain could not place counts as no ball: 15% of wb1's rings, two thirds of them off the
  pitch.
- **Teams and roles.** These come from the map. Ours is the lighter or darker kit by the map's
  kit colours; a grey stretch belongs to neither team. Referees are flagged and kept, with no
  team (as on the video path). Only figures off the field are left out.

- **Pictures.** The coach's who's-who shows a picture of each figure. After the counts, the
  160 figures seen longest get one from a short read (`pitchiq/table_pictures.py`). Each map
  dot is put back on its detector box through the half's camera (on wb1, 2.6 px from the
  box's feet at the median). The tallest boxes nobody else stands over make the shortlist,
  three moments per figure at least 2 s apart. Only those frames are decoded, and the
  sharpest of the three is kept unless it is much shorter. They are then cut to the 400 KB
  budget as before (`player_thumbnails.fit_budget`). On wb1: 426 frames, 13 s, 160 pictures
  kept (the video path had 165). `--no-pictures` skips this. A missing video, or an error
  while cutting them (printed in the step's log as `pictures: FAILED`), only loses the pictures.

Woodbridge took 129 s (wb1) and 132 s (wb2) before the pictures, against 34-36 min a half on
the video path. `--video` still runs the old path (video, cached detections, BoT-SORT, kit
colours), for setting the two side by side.

**Reads:**
- `PitchIQ-data/stats/map/<tag>.npz` (the map's dots, teams, roles and kit colours)
- the v17 ball: `h3d_v17/<tag>_ball3dd.npz` and `p2d/v17/<tag>.npz`. There is no fallback: the
  run stops at the ball step when v17 is missing
- `pitch_registration/<tag>_venue.npz` (only for its fit error, which the report carries)
- the xG model
- the tag log, if one was given
- for the pictures: `plab/out/<tag>_dets.npz` (the boxes), `pitch_registration/<tag>_camera.npz`
  and the video (a few hundred frames)

**Writes:** `stats/<g>/run/pipe_<tag>.json`, the half's report with its pictures, and
`pipe_<tag>.key.json`.

## 6. Publish (3-10 min)

1. `cached_report merge pipe_<g>1.json pipe_<g>2.json --min-minutes 1` writes `pipe_<g>.json`. Counts are summed and shares weighted by half length. Player rows under a minute are dropped, to keep Firestore documents under 1 MB. Before joining, each later half's team colours are compared with the half before: if its team_a is clearly nearer the other half's team_b (and the reverse) by more than 40 Lab units, the merge prints a loud warning in its log and joins anyway (`--stop-crossed-teams` or `PIQ_STOP_CROSSED_TEAMS=1` makes it stop instead); a gap over 10 prints a milder one.
2. `pitchiq map_report <g>1.npz <g>2.npz --ours ... --into pipe_<g>.json --halves pipe_<g>1.json pipe_<g>2.json` writes `<g>_report.json`: the report plus the map's figures (team shape, field position) and the stats per position (`pitchiq/positions.py`, schema 17; seconds). With `PIQ_TEAM_SHAPE=1` (off by default) the same command adds `teams.team_a.team_shape`, each figure's usual place in the team per half (`pitchiq/team_shape.py`, `docs/report-schema.md`); it reads the maps and half reports already there, so it can be added to a finished match by running this step again.
   - Each outfielder gets one of nine positions every half second: the back, middle or front line crossed with left, centre or right, from where they stood in their own team's shape over 6 s. This is not the formation video's fitted formation, which flips between near-ties (session step 3.6).
   - Per position and team it counts minutes, touches, passes, carries, shots, defensive actions, distance (equal to the stats' own) and a heat map. For our side it also lists who held each position each minute, as flat lists, because Firestore takes no arrays inside arrays.
   - `--halves` is needed because the half reports keep the maps' own track ids; the merged report has moved the second half's. Clusters are renumbered as `merge` renumbers them (`cached_report.id_shifts`).
   - On Woodbridge the summary document grows from 22 KB to 68 KB. Positions cover 96-97% of each team's passes and touches; the rest happened while the map had under seven of that team's outfielders.
3. Self-checks (`pitchiq/run_checks.py`, in process_match; seconds). They check:
   - the goals found against the score: `--score`, else the goals in the coach's log (`--tag-log`, else the match's `log` on the site);
   - that the two halves are alike, within 1.5x on rates and shares and 15 points on possession;
   - that possession spells average 5-40 s;
   - that the ball is in the air 3-35% of the time;
   - that the calibration puts the camera within 5 m of earlier games filmed from the same spot (step 2.7's comparison).

   They write `self_checks` into `<g>_report.json` and put each flag at the top of its `warnings`, which the coach's match page shows. A flag also goes to run.log and notify.log, and sets `trustworthy` to false. Nothing stops.
4. `pitchiq publish_report <g>_report.json --team T --match M` writes Firestore `cvStats/{summary,events,identity,thumbs}`. Per-player stats publish only once a coach confirms who each cluster is (`cvMapping`).

## Firestore documents it touches

All under `teams/{t}/matches/{m}/`:

| Document | Read or write | When |
|---|---|---|
| the match document | read | the start-up check |
| `cvRun/request` | read | `--ours`, when left out |
| `cvRun/progress` | write | the whole run: step, fraction done, time left, waiting for pins, stopped or finished |
| `cvPano/h1`, `h2` (+ `h<n>_<i>` chunks) | write | step 2: the panorama to pin, and problems with the pins |
| `cvPins/h1`, `h2` | read | step 2: the coach's pins |
| `cvStats/*` | write | step 6 |

## One game on disk (Woodbridge)

| Where | Size |
|---|---|
| `plab/out/<tag>_feat.npz` (both halves) | 8.4-14.8 GB (4.2-7.4 GB a half) |
| `balltrack/` root (candidates and pieces) | 217 MB |
| `plab/out/<tag>_dets.npz` (both) | 191 MB |
| `h3d_hyb90/` (not written since 2026-11-21) | 174 MB |
| `h3d_v17/` | 154 MB |
| `pitch_registration/` | 122 MB |
| `evaluation/p2d/*`, `evaluation/tn/` | 22 MB |
| `PitchIQ-data/autocal/<tag>/` (both) | 837 MB |
| `PitchIQ-data/ball17/<g>/` | 513 MB |
| `PitchIQ-data/pincal/<tag>/` (both) | about 100 MB |
| `PitchIQ-data/stats/<g>/run/` + `stats/map/` | 63 MB |

## Known gaps (2026-11-21)

- **A new video's burned-in scoreboard is not masked.** The panorama's SIFT skips `halves.json`'s
  `"overlay"` boxes, found by video name (`autocal.overlay_boxes`). Only Woodbridge has one,
  added by hand. On Woodbridge the scoreboard bent short links' zoom by up to 2%. A new game
  with a scoreboard gets no mask, and nothing finds one.
- **The guessed halves run wide.** On Woodbridge the finder gives 10:30-56:25 and 65:05-113:30
  against 12:50-55:15 and 66:00-111:00. That is about 7 min from before the kickoffs and after the
  whistles, passed and counted as play. It is within the finder's 2.6 min an edge.
- **A reboot is resumed only at logon.** The Task Scheduler task runs at logon, so a restart
  with nobody to log in waits for them. Windows updates are paused until 2026-12-01.

- **Re-mapping an old game outside `process_match` runs without player features.** The feature files of all 21 earlier halves were deleted on 2026-11-21 (79 GB). `process_match` rebuilds a missing one before the map, and `wholemap` now warns, but `player_lab.load_detections` alone still carries on without. Rebuild a half's features by hand with
  `PIQ_VIDEO=<video> python -m pitchiq.experiments.player_lab features --tag <tag>` (about 13 min a half).
- **The lab tools still draw the Hybrid 90 ball** (`match_video`, `maplab`, `spotlab`, `formation_video`,
  `flight_model.Track`). They work on halves passed before 2026-11-21 and not on new ones. The
  shipped steps no longer read it: the map's camera comes from the shipped chain's pieces
  (`<tag>_camera.npz`, byte-identical to the Hybrid 90 one on all 14 game halves) and the pass
  no longer builds it.

- **Stats from the table: the counts are not yet checked.** On
  Woodbridge, team possession moved 4 points on wb1 and 13 on wb2 against the video path. The
  kits are not swapped: each team's territory and event positions agree between the two paths.
  On wb1, interceptions fell by a third to a half, and team A's duels from 23 to 5. Neither choice the step left open explains
  the move: keeping the map's guesses changes wb2 possession by 1 point, and a 2.2 m player
  height by 1 point. Goal 4 checks the counts against a tagged game.

## Keeping this current

The steps are the `step_*` functions in `pitchiq/cli/process_match.py`. Each one launches a
module through `Run.py`, with the module name as the first argument. From there, follow each
module's `np.load` and `open` paths. `half.py` launches its stages through `self.run(<cwd>, <module>, ...)`
and `ball17.py` through `self.run(<name>, [<script>, ...], ...)`. The scripts used for the
2026-11-21 trace, a reachability trace rooted at `process_match` and a size measure over one
game, are in `PitchIQ-data/session-2026-11-20/pipeline-map/`.
