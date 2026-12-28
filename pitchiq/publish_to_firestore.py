"""Getting CV stats out of Python and into the app.

`publish` writes a report JSON's stats under `teams/{t}/matches/{m}/cvStats/*`
and adds `cv*` fields to player reports that already exist. `publish_viewer`
writes the match viewer's map and moments under `.../cvViewer/*`. It uses a
service-account key that bypasses every Firestore rule, so it refuses to:

* read the key from anywhere but `PITCHIQ_SA_KEY`, or from inside the repo;
* write outside that allowlist (never `players`, `users`, `invites`, `teams`; the one write
  beside `cvStats` and `playerReports` is a re-published match's `cvMapping/ours` moved to the other
  team when the report's teams are certainly flipped, see `_land_with_answer`);
* create a player report, rather than update one;
* write per-player stats from clusters a human has not confirmed.

Setup, once: `setx PITCHIQ_SA_KEY "<path outside the repo>\\pitchiq.sa.json"`, with
the key from the Firebase console (Project settings, Service accounts).

Design notes, measurements and history: `docs/design/publish_to_firestore.md`.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import TYPE_CHECKING

from .events import known_rate
from .pitch import Pitch
from .report_export import (
    IDENTITY_MODE_FIELD,
    MODE_CLUSTERS,
    MODE_PEOPLE,
    OURS_TEAM_FIELD,
    drawn,
    identity_mode_of,
    ours_team_of,
)
from .run_progress import MatchDeleted, match_gone
from .stat_bar import barred_fields, stat_bar

if TYPE_CHECKING:
    from google.cloud.firestore import Client as FirestoreClient

# Everything this module is allowed to write, as a path shape. Anything else is
# a bug, and `_check_path` turns it into an exception rather than a silent
# write to somewhere it should not reach.
CV_STATS_COLLECTION = 'cvStats'
SUMMARY_DOC = 'summary'
IDENTITY_DOC = 'identity'
EVENTS_DOC = 'events'

# The cropped pictures get their own document so a coach can delete them and
# keep the match: they are photographs of minors, and firestore.rules grants
# delete on this path alone. docs/design/publish_to_firestore.md, "Thumbnails apart".
THUMBS_DOC = 'thumbs'

# The track heatmaps go to documents of their own, `heatmaps-<hash>-<n>`, which `identity`
# names. A full game's are ~600 KB and put `identity` over Firestore's 1 MiB (2026-12-01,
# session step 4.7). docs/design/publish_to_firestore.md, "Heatmaps apart".
HEATMAP_DOC_PREFIX = 'heatmaps-'
HEATMAP_FIELD = 'heatmap'

# Firestore refuses a document over 1 MiB (1,048,576 bytes) as it counts them
# (`_firestore_bytes`); the rest of the MiB covers the document's name and overhead.
MAX_STATS_DOC_BYTES = 1_000_000

# How full one heatmap document is packed. Below the limit so the count cannot be the
# thing that fails: one 12x8 grid is ~800 bytes, so this is ~1000 players a part.
HEATMAP_DOC_BYTES = 800_000

# Events written for the coach review tool, capped rather than paginated.
# Lowering this is safe, raising it is not; why: docs/design/publish_to_firestore.md,
# "Event cap". Fits under `byEvent.size() <= 1500` in firestore.rules.
MAX_EVENTS = 1500

# Why the pipeline left figures out, for the tracks something was decided about.
# Capped; the counts in `quality` stay exact.
# docs/design/publish_to_firestore.md, "Participant notes".
MAX_PARTICIPANT_NOTES = 40

# CV fields added to a playerReports document. All prefixed, so a coach's
# tagged figures and the pipeline's estimates can never be confused for one
# another, and so removing them later is a single filter.
CV_FIELD_PREFIX = 'cv'

# Touch timestamps written per player report. A full match is thousands, and
# both the document size limit and the readability of a timeline strip run out
# well before that.
MAX_TOUCH_TIMES = 400

# Kept in step with NOT_A_PLAYER in shared/report.js, which is where it is
# explained. Duplicated rather than shared because there is no build step and
# nothing carries a constant across the two languages.
NOT_A_PLAYER = '__not_a_player'

REPO_ROOT = Path(__file__).resolve().parents[1]


class PublishError(RuntimeError):
    """Publishing could not start: no project, no key, or a refused write."""


class NamesRefused(PublishError):
    """A coach's names would land on the wrong players, so nothing was written. Trying again
    cannot change that, which is why callers tell it apart from other refusals."""


# `publish_report` and `publish_viewer` exit with this when they raise NamesRefused (other
# refusals exit 1), so `process_match` can stop at once instead of retrying.
NAMES_REFUSED_RC = 3
# and with this when the match was deleted on the site (run_progress.MatchDeleted)
MATCH_DELETED_RC = 4
DELETED_NOTE = (
    'the match was deleted on the site (or there is no match with this id), so it was not '
    'published. The results on this computer are kept.'
)


def _check_key(path: str | None) -> Path:
    """Where the service-account key is, or a refusal explaining why not."""
    if not path:
        raise PublishError(
            'PITCHIQ_SA_KEY is not set. It must point to a Firebase service '
            'account JSON kept OUTSIDE this repository.'
        )

    key = Path(path).expanduser().resolve()
    if not key.is_file():
        raise PublishError(f'no service account key at {key}')

    # The check that matters. A service account key committed to the repo that
    # publishes this site is a complete compromise of every team's data, and
    # nothing downstream would notice.
    try:
        key.relative_to(REPO_ROOT)
    except ValueError:
        return key
    raise PublishError(
        f'the service account key at {key} is inside the repository. Move it '
        'somewhere outside the working tree — a key committed here would give '
        'anyone who reads the repo full access to every team, including '
        "players' names and email addresses."
    )


def _client(key_path: str | None = None) -> FirestoreClient:
    """A Firestore client from the service account, imported lazily.

    Lazily because `firebase-admin` is a publishing dependency, and importing
    `pitchiq.publish_to_firestore` for its constants should not require it to be installed.
    """
    key = _check_key(key_path or os.environ.get('PITCHIQ_SA_KEY'))

    try:
        import firebase_admin
        from firebase_admin import credentials, firestore
    except ImportError as exc:  # pragma: no cover
        raise PublishError('firebase-admin is not installed. pip install firebase-admin') from exc

    if not firebase_admin._apps:
        firebase_admin.initialize_app(credentials.Certificate(str(key)))
    return firestore.client()


def _check_path(team_id: str, match_id: str) -> None:
    """Reject anything that is not a plain document id.

    A slash here would silently retarget the write at a different collection,
    which is how an allowlist stops being one.
    """
    for name, value in (('team', team_id), ('match', match_id)):
        if not value or '/' in value or value in ('.', '..'):
            raise PublishError(f'{name} id is not a valid document id: {value!r}')


def summary_payload(report_json: dict) -> dict:
    """The team-level document. Deliberately not the whole report.

    The per-event list and per-touch list are left out: a half of football is
    tens of thousands of touches, Firestore documents cap at a megabyte, and
    nothing in the app reads individual events. They stay in the JSON file for
    anyone doing analysis.

    `reconciliation` does travel, whole. It is a rate, three counts and the
    handful of goals the two records disagree about — a few hundred bytes, and
    the one part of the report that tells a reviewer where to start.

    The `timing` block does not travel, and `quality.realtime_factor` does. The
    split is deliberate: which stage to shorten is a question for whoever runs
    the pipeline, and whether the half-time report would have been late is a
    question for the coach waiting on it. Only the second one belongs in a
    document every client reads.
    """
    return {
        # No page branches on the version, and none should — a client that
        # renders differently per version is two clients. It is here so a
        # document found in the console can be dated against
        # `pitchiq/report_export.py::SCHEMA_VERSION`, which is the only way to know
        # which pipeline wrote a number that looks wrong.
        'schemaVersion': report_json.get('schema_version'),
        'source': report_json.get('source'),
        'window': report_json.get('window') or {},
        'durationS': report_json.get('duration_s'),
        # Each half's start and end in the video (a merged report only): which half a figure is in.
        **({'halves': report_json['halves']} if report_json.get('halves') else {}),
        'calibrated': report_json.get('calibrated', False),
        'period': report_json.get('period'),
        'periodSource': report_json.get('period_source'),
        'calibrationErrorM': report_json.get('calibration_error_m'),
        # What the team-shape figures are graded by. A match put together from two halves has no
        # one fit (`calibrationErrorM` is null, which is also what keeps xG as it was) and says
        # the worse half's here. A report without the key was graded by `calibrationErrorM`,
        # which the pages fall back to when this is absent.
        **(
            {'shapeCalibrationErrorM': report_json['shape_calibration_error_m']}
            if 'shape_calibration_error_m' in report_json
            else {}
        ),
        'quality': report_json.get('quality') or {},
        'warnings': report_json.get('warnings') or [],
        'trustworthy': report_json.get('trustworthy', False),
        'teams': report_json.get('teams') or {},
        # A full stat block per keeper, drawn on the coach's match view; its track ids
        # are what the outfield shape figures exclude.
        # docs/design/publish_to_firestore.md, "Keepers".
        'keepers': report_json.get('keepers') or [],
        'participants': participant_notes(report_json),
        'reconciliation': report_json.get('reconciliation'),
        # What each stat may show on this match (session step 4.6, docs/stat-bar.md;
        # `shared/report-bar.js` reads it). `process_match` writes it after the self-checks;
        # a report from another path gets its bars with no gates checked, never none.
        'statBar': report_bar(report_json),
    }


def report_bar(report_json: dict) -> dict:
    """The report's stat bar, worked out from its self-checks when it has none."""
    return report_json.get('stat_bar') or stat_bar(report_json, report_json.get('self_checks'))


def participant_notes(
    report_json: dict,
    limit: int = MAX_PARTICIPANT_NOTES,
) -> list[dict]:
    """The tracks the classifier acted on, and what it said about each.

    An exclusion a coach cannot see is indistinguishable from a bug, and one
    they can see but cannot question is worse — it looks like the pipeline knows
    something it does not. Every threshold in `pitchiq/participants.py` is a guess,
    so the sentence that guess produced travels with the count all the way to
    the screen.

    Longest on screen first: a figure the pipeline watched for forty minutes and
    then dropped is a bigger claim than one it saw for twenty-five seconds.
    """
    # Named rather than "everything that is not a player". `unsure` is a real
    # role and it is *kept* — a track seen for fifteen seconds is treated as a
    # player, because the alternative is deleting someone for being brief. It is
    # not news, and listing it here would read as a third kind of rejection.
    acted_on = [
        p
        for p in report_json.get('participants') or []
        if p.get('role') in ('offfield', 'official')
    ]
    acted_on.sort(key=lambda p: p.get('screen_time_s') or 0.0, reverse=True)

    return [
        {
            'trackId': p.get('track_id'),
            'role': p.get('role'),
            'reason': p.get('reason'),
            'screenTimeS': p.get('screen_time_s'),
        }
        for p in acted_on[:limit]
    ]


def _round_pair(point) -> list[float] | None:
    """An (x, y) in metres to one decimal place, or None.

    A tenth of a metre is already far finer than the homography behind it — the
    trust ladder starts writing figures off at half a metre — so the extra
    digits are only bytes, and there are up to 1500 of these in one document.
    """
    if point is None:
        return None
    return [round(float(point[0]), 1), round(float(point[1]), 1)]


def _event_end(event: dict, report_json: dict) -> str | None:
    """'left' or 'right': the way the event's team was attacking when it happened, or None."""
    end = event.get('attacking_end')
    if end not in ('left', 'right'):
        # A one-half report says it on the team; a merged one has the team's null, so a
        # figure whose own half is unknown stays unknown there.
        team = (report_json.get('teams') or {}).get(event.get('team')) or {}
        end = team.get('attacking_end')
    return end if end in ('left', 'right') else None


def events_payload(report_json: dict, limit: int = MAX_EVENTS) -> dict:
    """The individual events, for a human to check one at a time.

    `summary_payload` deliberately leaves these out, and that was right for what
    it is: nothing renders a team total from an event list. The review tool is
    the opposite job — it exists to put each candidate in front of a coach with
    the video beside it — and it has no other source for them.

    Trimmed to what that tool needs, plus `start_m` — where the ball was when
    the event happened. That was dropped originally because it is null without a
    calibration and nothing plotted a pitch; both halves of that reason have
    since stopped being true, and the passing network is built from these
    positions. `end_m` stays out: the network aggregates by player, so the
    receiver's id says everything the far end of the line would. `tags` stay out
    for the reason `start_m` used to.

    Roughly 140 bytes an event, so a full cap is about 210KB against
    Firestore's 1MB.
    """
    events = report_json.get('events') or []
    floor = None
    # Positions go out on the standard drawing the pages plot into; see
    # `report_export.drawn`. A report with no `pitch` was measured on the
    # default one, where the two frames are the same.
    measured = report_json.get('pitch')
    pitch = Pitch(measured['length_m'], measured['width_m']) if measured else None

    if len(events) > limit:
        # Keep the most confident, but hand them back in clock order: a
        # reviewer works down a timeline, not a ranking. And say what was
        # dropped — a list that silently stops is indistinguishable from a
        # pipeline that stopped finding things.
        ranked = sorted(events, key=lambda e: e.get('confidence') or 0.0, reverse=True)
        kept = ranked[:limit]
        floor = min((e.get('confidence') or 0.0) for e in kept)
        events = sorted(kept, key=lambda e: e.get('timestamp_s') or 0.0)

    counts: dict[str, int] = {}
    for event in events:
        kind = event.get('type') or 'unknown'
        counts[kind] = counts.get(kind, 0) + 1

    return {
        'schemaVersion': report_json.get('schema_version'),
        'events': [
            {
                'id': event.get('event_id'),
                'type': event.get('type'),
                'timestampS': event.get('timestamp_s'),
                'trackId': event.get('track_id'),
                'team': event.get('team'),
                'confidence': event.get('confidence'),
                'inPlay': event.get('in_play', True),
                'outcome': event.get('outcome'),
                'xg': event.get('xg'),
                # The same shot scored as a header, so the shot log can apply a
                # coach's body-part tag without a model in the browser.
                'xgHeader': event.get('xg_header'),
                'receiverTrackId': event.get('receiver_track_id'),
                # Where the ball was, in pitch metres, at the moment of the
                # event. Null on an uncalibrated run, which is the whole reason
                # every consumer of it has to handle absent rather than zero.
                'startM': _round_pair(
                    drawn(event['start_m'], pitch) if event.get('start_m') else None
                ),
                # The end the event's team attacked in, in the half it happened in, so a
                # page can turn each position to one direction. A merged report stamps
                # it on each event; a one-half report has it on the team. Null when
                # unknown, and absent from events published before this field.
                'attackingEnd': _event_end(event, report_json),
            }
            for event in events
        ],
        'truncated': floor is not None,
        # Nothing in the browser reads the floor, deliberately: every note
        # that mentions the trim says it in words instead, and `confidence`
        # is a model-internal scale no page explains, so a coach reading
        # "dropped below 0.45" learns nothing they can act on. It travels
        # for whoever is tuning the detector, who is the only reader it
        # could help — and it is the difference between a list that was
        # trimmed hard and one that barely was.
        'droppedBelowConfidence': floor,
        'counts': counts,
    }


def identity_payload(report_json: dict, mapping: dict[str, str] | None = None) -> dict:
    """The clusters, and whichever of them a human has put a name to.

    The heatmaps come out here and go to `heatmap_docs` instead, which `heatmapDocs`
    names: a full game's put this document over Firestore's 1 MiB. `readCvStats`
    in shared/db.js puts them back on the track rows, so no page knows they moved.

    The pictures come out here and go to `thumbs_payload` instead, so that
    deleting them cannot take a statistic with it. See `THUMBS_DOC`.

    Four more figures come out here and go nowhere — see `DROPPED_TRACK_FIELDS`
    and `DROPPED_CLUSTER_FIELDS`. They stay in the report JSON, which is a
    document a person reads end to end and where a repeated figure is a
    convenience. This one is read by a browser that already has the other copy
    in the same payload, and every byte of it is paid for on every page load.
    """
    tracks = [
        {k: v for k, v in track.items() if k not in DROPPED_TRACK_FIELDS and k != HEATMAP_FIELD}
        for track in report_json.get('tracks') or []
    ]

    clusters = [
        {
            k: v
            for k, v in cluster.items()
            if k not in THUMB_FIELDS and k not in DROPPED_CLUSTER_FIELDS
        }
        for cluster in (report_json.get('clusters') or [])
    ]

    mode = identity_mode_of(report_json)
    doc = {
        'clusters': clusters,
        'tracks': tracks,
        # Only a report of the people step's entries says so; the others keep the document
        # they always had (and a missing mark reads as 'clusters').
        **({IDENTITY_MODE_FIELD: mode} if mode != MODE_CLUSTERS else {}),
        # Which team the run was told is the coach's (`ours_team_of`): 'team_a' or 'team_b'.
        # Dropped just below when the report does not say, so an older report's document is
        # what it always was.
        'ours_team': ours_team_of(report_json),
        # cluster_id -> playerId, as it stood when this run was published.
        # Provenance, not authority, and read by nothing: the browser's copy
        # at `cvMapping/players.byCluster` is what every page joins on, and
        # a coach can change it long after this document is written. What
        # this one answers is which naming produced the per-player figures
        # sitting beside it. Empty when the run was published without one.
        'playerByCluster': mapping or {},
        # The documents holding the track heatmaps, which `readCvStats` reads
        # back onto the rows above. Written before this one, so every part it
        # names is there by the time a page can find it.
        'heatmapDocs': list(heatmap_docs(report_json)),
    }
    if doc[OURS_TEAM_FIELD] is None:
        del doc[OURS_TEAM_FIELD]
    return doc


# What `pitchiq/identity.py` puts on a cluster to describe its picture. Named once so
# that stripping them out and writing them back cannot drift apart.
THUMB_FIELDS = ('thumb', 'thumb_height_px')

# Track-row figures the report JSON carries and this document does not: `team`
# and `track_ids` repeat the cluster row, and every page derives `pass_accuracy`.
# docs/design/publish_to_firestore.md, "Dropped track fields".
DROPPED_TRACK_FIELDS = ('team', 'track_ids', 'pass_accuracy')

# And the cluster row's `minutes_tracked`, for the same reason as `team`: it is
# `TrackStats.minutes_tracked` under a second name, on the row next door, keyed
# by the same `cluster_id`. The track copy is the one every page reads.
DROPPED_CLUSTER_FIELDS = ('minutes_tracked',)


def thumbs_payload(report_json: dict, limit: int = MAX_STATS_DOC_BYTES) -> dict:
    """The pictures, keyed by cluster, in a document of their own.

    Keyed rather than a list so a reader can join without caring about order,
    and so a cluster with no clear view of it is simply absent — which the
    picker already draws as "no clear view", the same thing it draws once a
    coach has deleted the lot. That the two look identical is deliberate: a
    figure whose picture was never captured and one whose picture has been
    removed are both figures you cannot see, and neither is a fault.

    More pictures than fit in one document lose the figures seen least until
    the rest fit, which is the same "no clear view": the figures a coach most
    needs to name are the ones on screen longest. A full game's are ~790 KB.
    """
    by_cluster = {}
    minutes = {}
    for cluster in report_json.get('clusters') or []:
        if not cluster.get('thumb'):
            continue
        cid = str(cluster['cluster_id'])
        by_cluster[cid] = {
            'thumb': cluster['thumb'],
            'thumb_height_px': cluster.get('thumb_height_px'),
        }
        minutes[cid] = cluster.get('minutes_tracked') or 0.0
    payload = {
        'byCluster': by_cluster,
    }
    size = _firestore_bytes(payload)
    for cid in sorted(by_cluster, key=lambda c: (minutes[c], c)):
        if size <= limit:
            break
        size -= len(cid.encode('utf-8')) + 1 + _firestore_bytes(by_cluster.pop(cid))
    return payload


def heatmap_docs(report_json: dict, part_bytes: int = HEATMAP_DOC_BYTES) -> dict[str, dict]:
    """The track heatmaps, flattened, in as many documents as they need, by document id.

    Each is `{byCluster: {cluster_id: {cols, rows, values}}}`, the shape the track
    rows used to carry inline. The ids end in a hash of the contents, so a page
    that read the old `identity` while this run was being written still finds the
    old run's parts, and publishing the same report twice writes the same ids.

    Flattened because Firestore refuses nested arrays outright: a list of lists
    cannot be written at all.
    """
    parts: list[dict] = []
    size = 0
    for track in report_json.get('tracks') or []:
        flat = _flat_heatmap(track.get(HEATMAP_FIELD))
        if flat is None or track.get('cluster_id') is None:
            continue
        cid = str(track['cluster_id'])
        cost = len(cid.encode('utf-8')) + 1 + _firestore_bytes(flat)
        if not parts or size + cost > part_bytes:
            parts.append({})
            size = 0
        parts[-1][cid] = flat
        size += cost
    if not parts:
        return {}
    text = json.dumps(parts, sort_keys=True, separators=(',', ':'))
    tag = hashlib.sha1(text.encode('utf-8')).hexdigest()[:8]
    return {f'{HEATMAP_DOC_PREFIX}{tag}-{n}': {'byCluster': part} for n, part in enumerate(parts)}


def player_report_fields(
    track_stats: dict,
    attacking_end: str | None = None,
    calibration_error_m: float | None = None,
    bar: dict | None = None,
) -> dict:
    """CV fields for one player's match report, all prefixed.

    Prefixed so a coach looking at a report can always tell which numbers a
    human tapped and which the pipeline estimated. Nothing here overwrites a
    tagged field, and no tagged field is read.

    `bar` is the match's stat bar: a stat hidden on the match goes out as null
    (`stat_bar.barred_fields`), since a player never reads the team document.
    """
    fields = {
        f'{CV_FIELD_PREFIX}Touches': track_stats.get('touches'),
        f'{CV_FIELD_PREFIX}PassesAttempted': track_stats.get('passes_attempted'),
        f'{CV_FIELD_PREFIX}PassesCompleted': track_stats.get('passes_completed'),
        # The passes whose result was never seen, so a page can leave them out of the
        # rate (the owner's D1, docs/stat-dictionary.md).
        f'{CV_FIELD_PREFIX}PassesUnknown': track_stats.get('passes_unknown'),
        # No `cvPassAccuracy`: every page divides the two fields above, and a
        # derived copy is one `cvReportFields` would not clear on re-publish
        # (docs/design/publish_to_firestore.md).
        f'{CV_FIELD_PREFIX}Carries': track_stats.get('carries'),
        f'{CV_FIELD_PREFIX}Tackles': track_stats.get('tackles'),
        f'{CV_FIELD_PREFIX}Interceptions': track_stats.get('interceptions'),
        f'{CV_FIELD_PREFIX}Recoveries': track_stats.get('recoveries'),
        f'{CV_FIELD_PREFIX}Shots': track_stats.get('shots'),
        f'{CV_FIELD_PREFIX}Xg': track_stats.get('xg'),
        f'{CV_FIELD_PREFIX}DistanceM': track_stats.get('distance_m'),
        f'{CV_FIELD_PREFIX}TopSpeedKmh': track_stats.get('top_speed_kmh'),
        f'{CV_FIELD_PREFIX}SprintCount': track_stats.get('sprint_count'),
        # Bursts, and the wobble that decides whether they were worth counting.
        # Both may be null, and null is not zero here: a fragment shorter than a
        # burst window, or a track too noisy to read one off, is a question that
        # went unanswered rather than a player who never accelerated.
        f'{CV_FIELD_PREFIX}Accelerations': track_stats.get('accelerations'),
        f'{CV_FIELD_PREFIX}TopAcceleration': track_stats.get('top_acceleration_ms2'),
        f'{CV_FIELD_PREFIX}PositionNoiseM': track_stats.get('position_noise_m'),
        f'{CV_FIELD_PREFIX}MinutesTracked': track_stats.get('minutes_tracked'),
        # Every touch, in seconds, so the player portal can mark them on the
        # match video. Capped because a full match of touches is thousands of
        # numbers and a Firestore document stops at a megabyte — and a strip
        # with two thousand ticks on it is unreadable anyway.
        f'{CV_FIELD_PREFIX}TouchTimes': (track_stats.get('touch_times_s') or [])[:MAX_TOUCH_TIMES],
        # Where they spent the match, as a 12x8 occupancy grid. Stored as a flat
        # list with its shape beside it, because Firestore refuses nested arrays
        # — a list of lists cannot be written at all, which is a rule that
        # produces a runtime error rather than a lint failure.
        #
        # ~96 floats, so it costs less than the touch times next to it.
        f'{CV_FIELD_PREFIX}Heatmap': _flat_heatmap(track_stats.get('heatmap')),
        # Which way they were playing, so the heatmap above can be read.
        f'{CV_FIELD_PREFIX}AttackingEnd': attacking_end,
        # Their own shots as points, already mirrored to attack right. A dozen
        # a half at most, and each one is a flat dict of numbers — no nested
        # arrays, which Firestore would refuse.
        f'{CV_FIELD_PREFIX}ShotMap': track_stats.get('shot_map'),
        # How good the homography was, carried per report because a player never
        # reads the team document. Without it the player portal would have no
        # way to apply `xgTrust` and would size its shot map by an xG the
        # coach's own page had already decided was too loose to size by — the
        # same match, told two different ways, on the page with less context to
        # spot it.
        f'{CV_FIELD_PREFIX}CalibrationErrorM': calibration_error_m,
    }
    # Only a half placed by the linked camera has these (metres a minute, `camera.seen_pair`).
    if track_stats.get('seen_s') is not None:
        fields[f'{CV_FIELD_PREFIX}SeenDistanceM'] = track_stats.get('seen_distance_m')
        fields[f'{CV_FIELD_PREFIX}SeenS'] = track_stats.get('seen_s')
    return barred_fields(CV_FIELD_PREFIX, bar, fields)


def _flat_heatmap(grid) -> dict | None:
    """A 2-D grid as `{cols, rows, values}`, or None if there is nothing.

    None rather than an empty grid: a player with no heatmap was not tracked in
    metres, and a grid of zeroes would draw as a pitch somebody stood still on.
    """
    if not grid:
        return None
    rows = len(grid[0]) if grid[0] else 0
    if not rows:
        return None
    return {
        'cols': len(grid),
        'rows': rows,
        'values': [round(float(v), 5) for column in grid for v in column],
    }


def _firestore_bytes(value) -> int:
    """A value's size as Firestore counts it against a document's 1 MiB.

    Not JSON's length: a number is 8 bytes however it prints (`0.0` is four
    bytes of JSON), a string one more than its UTF-8 length, and a map's field
    names one more than theirs. https://firebase.google.com/docs/firestore/storage-size
    """
    if value is None or isinstance(value, bool):
        return 1
    if isinstance(value, (int, float)):
        return 8
    if isinstance(value, str):
        return len(value.encode('utf-8')) + 1
    if isinstance(value, bytes):
        return len(value)
    if isinstance(value, dict):
        return sum(len(str(k).encode('utf-8')) + 1 + _firestore_bytes(v) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return sum(_firestore_bytes(v) for v in value)
    return len(str(value).encode('utf-8')) + 1


# How each figure's numbers combine when a coach names two of them as the same
# person. Kept identical to `SUMMED` and `MAXED` in shared/report.js — the two
# sides publish the same player's match to two different screens, and a stat
# that adds on one and replaces on the other is one match told two ways.
SUMMED_FIELDS = (
    'touches',
    'passes_attempted',
    'passes_completed',
    'passes_unknown',
    'carries',
    'tackles',
    'interceptions',
    'recoveries',
    'shots',
    'goals',
    'xg',
    'distance_m',
    'sprint_count',
    'sprint_distance_m',
    'minutes_tracked',
    'accelerations',
)
# Taken at the worst fragment rather than averaged. A player assembled from a
# clean track and a jittery one is only as trustworthy as the jittery one, and
# an average would hide that behind the clean half.
MAXED_FIELDS = ('top_speed_kmh', 'position_noise_m', 'top_acceleration_ms2')


def merge_track_stats(tracks: list[dict]) -> dict:
    """Several tracked fragments of one person, added up as one person.

    A player is legitimately several clusters. The tracker loses people when
    they leave frame and `pitchiq/identity.py` only rejoins fragments seconds apart,
    so anyone who went off and came back stays split — and the picker lets a
    coach say so on purpose, because a wrong automatic merge would credit one
    student with another's work and could not be undone.

    One write per *player*, not per cluster: per-cluster writes to one report
    let the last fragment silently replace the others, and the student's report
    disagreed with the coach's screen (docs/design/publish_to_firestore.md).

    None is not zero anywhere here. A fragment too short to answer a question
    contributes nothing to it rather than pulling the total towards none, and a
    player whose fragments all declined to answer ends with no figure at all.
    """
    if len(tracks) == 1:
        return tracks[0]

    # Longest first, so the fields that cannot be combined — which team this
    # figure was on — come from the fragment with the most evidence behind them.
    ordered = sorted(tracks, key=lambda t: t.get('minutes_tracked') or 0, reverse=True)
    merged = dict(ordered[0])

    for field in SUMMED_FIELDS:
        values = [t.get(field) for t in ordered if t.get(field) is not None]
        merged[field] = sum(values) if values else None
    # The pair metres a minute is made from (PIQ_RUN_RATE): added up, never averaged, and
    # dropped unless every fragment with a distance has it.
    merged.pop('seen_distance_m', None)
    merged.pop('seen_s', None)
    run = [t for t in ordered if t.get('distance_m') is not None]
    if run and all(t.get('seen_s') is not None for t in run):
        merged['seen_distance_m'] = sum(t['seen_distance_m'] for t in run)
        merged['seen_s'] = sum(t['seen_s'] for t in run)
    for field in MAXED_FIELDS:
        values = [t.get(field) for t in ordered if t.get(field) is not None]
        merged[field] = max(values) if values else None

    # Recomputed, never averaged: the accuracy of two fragments is the accuracy
    # of everything they attempted between them, by the one rule (`known_rate`).
    merged['pass_accuracy'] = known_rate(
        merged.get('passes_completed') or 0,
        merged.get('passes_attempted') or 0,
        merged.get('passes_unknown') or 0,
    )

    touches: list[float] = []
    shots: list[dict] = []
    for track in ordered:
        touches.extend(track.get('touch_times_s') or [])
        shots.extend(track.get('shot_map') or [])
    # Sorted, because the fragments arrive in mapping order and a touch strip in
    # mapping order is not a timeline.
    merged['touch_times_s'] = sorted(touches)
    merged['shot_map'] = sorted(shots, key=lambda s: s.get('video_s') or 0)

    # Each fragment's grid is in the pitch's own frame, and a player's two halves face
    # opposite ways in it. So every grid is turned to attack right by its own end before
    # they are added, and a fragment whose end is unknown is left out rather than guessed.
    merged['heatmap'] = _sum_occupancy_grids(
        [_attack_right(t.get('heatmap'), t.get('attacking_end')) for t in ordered]
    )
    merged['attacking_end'] = 'right' if merged['heatmap'] else None
    merged['cluster_ids'] = sorted(t.get('cluster_id') for t in ordered)
    return merged


def _attack_right(grid, attacking_end):
    """The grid as seen by a side attacking right: as it is, or turned half way round.

    Half way round is both axes, the same mirror `report_export.shot_marks` makes; flipping
    only the length would put a left winger on the right. None for an end that is not
    'left' or 'right', so the caller leaves that grid out."""
    if not grid or attacking_end not in ('left', 'right'):
        return None
    if attacking_end == 'right':
        return grid
    return [list(reversed(column)) for column in reversed(grid)]


def _sum_occupancy_grids(grids) -> list[list[float]] | None:
    """Occupancy grids added cell by cell, or None if nobody had one.

    Cell-wise because a heatmap counts time spent, and where a player stood
    before they left the frame is as much part of their match as where they
    stood after. Grids of different shapes are a bug rather than a case to
    handle: every one comes from the same `Pitch`, so a mismatch means two runs
    got mixed and the honest answer is no heatmap at all.

    The caller turns them to one direction first (`_attack_right`).
    """
    present = [g for g in grids if g]
    if not present:
        return None
    shape = (len(present[0]), len(present[0][0]) if present[0][0] else 0)
    if any((len(g), len(g[0]) if g[0] else 0) != shape for g in present):
        return None
    return [
        [sum(g[col][row] for g in present) for row in range(shape[1])] for col in range(shape[0])
    ]


def stats_docs(report_json: dict, mapping: dict[str, str] | None = None) -> dict[str, dict]:
    """The `cvStats` documents by id, in the order `publish` writes them, each measured.

    Every one is measured against Firestore's limit before any is written, so a
    report too big to publish changes nothing. On 2026-12-01 a full game's
    `identity` was refused after the summary had been written, and the site
    showed the new summary over the previous run's clusters.

    The heatmap parts first, so an `identity` naming them never lands before
    them; the summary last, because `readCvStats` in shared/db.js shows nothing
    until it exists: a first publish that stops part-way stays invisible.
    """
    docs = dict(heatmap_docs(report_json))
    docs[IDENTITY_DOC] = identity_payload(report_json, mapping)
    docs[EVENTS_DOC] = events_payload(report_json)
    docs[THUMBS_DOC] = thumbs_payload(report_json)
    docs[SUMMARY_DOC] = summary_payload(report_json)
    for did, data in docs.items():
        size = _firestore_bytes(data)
        if size > MAX_STATS_DOC_BYTES:
            raise PublishError(
                f"cvStats/{did} would be {size:,} bytes, over Firestore's 1 MiB a "
                'document; nothing was written'
            )
    return docs


def _read_names(match_ref) -> list[str]:
    """What a coach has already put on this match that is keyed by figure: how many names in
    `cvMapping/players.byCluster`, how many event verdicts and missed events in
    `cvReview/decisions`. Counts only, never the names. Raises on a failed read."""
    found = []
    snap = match_ref.collection('cvMapping').document('players').get()
    named = ((snap.to_dict() or {}).get('byCluster') or {}) if snap.exists else {}
    if named:
        found.append(f'{len(named)} figure(s) named')
    snap = match_ref.collection('cvReview').document('decisions').get()
    review = (snap.to_dict() or {}) if snap.exists else {}
    if review.get('byEvent') or review.get('missed'):
        found.append(
            f'{len(review.get("byEvent") or {})} event(s) judged and '
            f'{len(review.get("missed") or [])} missed event(s) added'
        )
    return found


_KIND_WORDS = {MODE_CLUSTERS: 'older', MODE_PEOPLE: 'newer'}

# Two phrases of the messages below that `process_match` looks for in a publish step's log, to say
# the right thing on the coach's card (exit codes are unchanged).
NO_REPORT_MARK = 'The site has no published report for this match'
UNREAD_MARK = 'could not read what a coach has named'


def _names_refusal(found: list[str], published: str | None, new_mode: str) -> str:
    """The refusal in plain words: what was protected, that the site is unchanged, the choices."""
    new = _KIND_WORDS[new_mode]
    other = _KIND_WORDS[MODE_PEOPLE if new_mode == MODE_CLUSTERS else MODE_CLUSTERS]
    what = (
        f'A coach has already worked on this match ({"; ".join(found)}). Those names and '
        'judgements belong to the way the figures were numbered in the report on the site. '
    )
    if published is None:
        return (
            what + f'{NO_REPORT_MARK} any more, so there is '
            'nothing to show which numbering they belong to, and putting this report there '
            'could put every name on the wrong player. Nothing was changed on the site. '
            'Choices: (1) ask whoever looks after the site why the report is missing, and '
            'have it put back, then publish again; (2) if the coach agrees to name the '
            'players again, they can clear the names and judgements on the site, and then '
            'this report can be published.'
        )
    return (
        what + f'The report on the site is the {other} kind and this new one is the {new} kind, '
        'which number the figures differently, so every saved name would end up on a different '
        'player. Nothing was changed on the site. Choices: (1) make the same kind of report as '
        f'before (the {other} kind; "newer" is what a run makes by default, and '
        'PIQ_LOOK_JOIN=0 makes the older one) and '
        'publish that; (2) if the coach agrees to name the players again, they can clear the '
        'names and judgements on the site, and then this report can be published.'
    )


def check_names_match_mode(match_ref, new_mode: str) -> None:
    """Refuse, right before anything is written, to put a report of one identity mode over names
    or review decisions a coach made on the other (the one place every publish goes through).

    The two kinds of figure ('clusters': today's; 'people': the people step's entries,
    the default unless PIQ_LOOK_JOIN=0) number their figures differently, so a name saved
    on figure 7 of one kind would sit on another player under the other. A report with no mark is 'clusters'.

    - no names and no decisions on the match: nothing to protect, publish.
    - names, and the published identity document has the same mode as the new report: publish.
    - names and no identity document: refuse, whatever the new mode. Nothing shows which kind
      the names belong to, and an ordinary game cannot get there: a coach can only name figures
      the published identity document lists, the site cannot delete that document (the rules
      allow only the thumbs to go), and no code here removes it. Only an administrator's delete
      leaves names without it.
    - names and another mode: refuse.
    - a read that fails: refuse (nothing is known, so nothing is overwritten)."""
    if new_mode not in (MODE_CLUSTERS, MODE_PEOPLE):
        raise PublishError(
            f'the report says identity_mode {new_mode!r}, which is not "clusters" or "people" '
            '(halves made both ways were put together?); nothing was written'
        )
    try:
        found = _read_names(match_ref)
        if not found:
            return
        snap = match_ref.collection(CV_STATS_COLLECTION).document(IDENTITY_DOC).get()
        published = identity_mode_of(snap.to_dict()) if snap.exists else None
    except Exception as e:  # a read that fails says nothing about the names
        raise PublishError(
            f'{UNREAD_MARK} on this match ({type(e).__name__}); '
            'nothing was written, because names might be overwritten'
        ) from e
    if published == new_mode:
        return
    raise NamesRefused(_names_refusal(found, published, new_mode))


# How far apart (Lab, lightness included) the two teams' kits must be in the report on the site
# before a swap of team_a and team_b can be told from noise: wb1's are 42 apart, eb2's ~90 in
# lightness alone, and two kits closer than this say nothing either way.
TEAMS_FLIP_MIN_KIT_GAP = 20.0


def _team_kits(clusters) -> dict[str, list[float]] | None:
    """Each team's kit, the median Lab colour of its clusters in an identity document or report
    (`{'team_a': [L, a, b], 'team_b': ...}`), or None unless both teams have a coloured cluster."""
    import numpy as np

    kits = {}
    for team in ('team_a', 'team_b'):
        seen = [
            c['colour'][:3]
            for c in clusters or []
            if c.get('team') == team and c.get('colour') and len(c['colour']) >= 3
        ]
        if not seen:
            return None
        kits[team] = np.nanmedian(np.array(seen, float), axis=0)
    return kits


def teams_flip_state(published_clusters, new_clusters) -> str:
    """How the new report's teams stand against the published one's, by the kit colours on their
    clusters: 'flipped' (team_a here wears the shirts the published one called team_b, and the
    reverse), 'same', 'alike' (the published kits are under `TEAMS_FLIP_MIN_KIT_GAP` apart, so
    nothing can be told) or 'unknown' (either has no colours)."""
    import numpy as np

    old, new = _team_kits(published_clusters), _team_kits(new_clusters)
    if old is None or new is None:
        return 'unknown'
    if np.linalg.norm(old['team_a'] - old['team_b']) < TEAMS_FLIP_MIN_KIT_GAP:
        return 'alike'
    same = np.linalg.norm(old['team_a'] - new['team_a']) + np.linalg.norm(
        old['team_b'] - new['team_b']
    )
    flipped = np.linalg.norm(old['team_a'] - new['team_b']) + np.linalg.norm(
        old['team_b'] - new['team_a']
    )
    return 'flipped' if flipped < same else 'same'


MAPPING_COLLECTION = 'cvMapping'
OURS_DOC = (
    'ours'  # the coach's saved "Which shirts are yours?": {byCluster: {team: 'team_a'|'team_b'}}
)

FLIPPED_WARNING = (
    'WARNING: this report has the two teams the other way round from the one on the site '
    '(team_a here wears the shirts team_b wore there). {what} Their links stay on the figures '
    'they were made on.'
)
FLIPPED_CHANGED = (
    "The coach's saved answer was {saved}; it was changed to {other} in the same write as the "
    'report, so they keep seeing the shirts they chose.'
)
FLIPPED_LINKS_ONLY = (
    'There is no saved answer to change: the page works out its guess from their links. After '
    'publishing, ask the coach to open "Who the video tracked" and check "Which shirts are '
    'yours?".'
)
ALIKE_WARNING = (
    "WARNING: the two teams' kits on the site are under {gap:.0f} Lab apart, too alike to tell "
    'whether this report has team_a and team_b the other way round. {what} If the teams did '
    'swap, it now shows the other shirts: ask the coach to open "Who the video tracked" and tap '
    '"Change which shirts are yours". Their links stay on the figures they were made on.'
)
ALIKE_LEFT = "The coach's saved answer ({saved}) was left as it was."
ALIKE_LINKS_ONLY = "Nothing was changed; the page's guess from their links may be the other team."
CHECK_FAILED = (
    'WARNING: could not check whether the teams are the other way round from the '
    'report on the site ({why}); the coach should look at "Which shirts '
    'are yours?" after this is published.'
)


def _saved_team(snap) -> str | None:
    """The team a saved `cvMapping/ours` names, or None."""
    if not snap.exists:
        return None
    team = ((snap.to_dict() or {}).get('byCluster') or {}).get('team')
    return team if team in ('team_a', 'team_b') else None


def _other(team: str) -> str:
    return 'team_b' if team == 'team_a' else 'team_a'


def _flip_lines(state, saved, linked, changed=False) -> list[str]:
    """The warning, as a list of one line or none, for what `teams_flip_state` found. `changed`:
    the saved answer was moved to the other team in the same write."""
    if state == 'flipped':
        if saved and changed:
            what = FLIPPED_CHANGED.format(saved=saved, other=_other(saved))
        elif (
            saved
        ):  # not reached by publish; kept so the words never claim a change that did not happen
            what = f"The coach's saved answer ({saved}) was left as it was."
        else:
            what = FLIPPED_LINKS_ONLY
        return [FLIPPED_WARNING.format(what=what)]
    if state == 'alike':
        what = ALIKE_LEFT.format(saved=saved) if saved else ALIKE_LINKS_ONLY
        return [ALIKE_WARNING.format(gap=TEAMS_FLIP_MIN_KIT_GAP, what=what)]
    return []


def _flip_facts(match_ref):
    """What a coach has already said on the match and what is published: (saved answer or None,
    whether any figure is linked, the published identity's clusters or None). Reads only."""
    ours = match_ref.collection(MAPPING_COLLECTION).document(OURS_DOC).get()
    saved = _saved_team(ours)
    snap = match_ref.collection(MAPPING_COLLECTION).document('players').get()
    linked = ((snap.to_dict() or {}).get('byCluster') or {}) if snap.exists else {}
    linked = any(v != NOT_A_PLAYER for v in linked.values())
    if not saved and not linked:
        return None, False, None
    found = match_ref.collection(CV_STATS_COLLECTION).document(IDENTITY_DOC).get()
    published = (found.to_dict() or {}).get('clusters') if found.exists else None
    return saved, linked, published


def _run_in_transaction(db, fn):
    """Run `fn(transaction)` as a Firestore transaction: its reads see one moment and its writes
    land together or not at all; contention retries `fn` from the top. A seam for the tests."""
    from google.cloud import firestore

    return firestore.transactional(fn)(db.transaction())


def _land_with_answer(db, match_ref, held: dict, new_clusters, linked: bool) -> list[str]:
    """Write the report's `identity` and `summary` and, when this report has the teams the other
    way round, the coach's saved answer moved to the other team, in one transaction.

    The saved answer is read again inside it, with the published identity it was made against,
    so a coach who changes it meanwhile is neither overwritten nor missed (the transaction
    starts again with what they wrote), and the move is decided against the identity that this
    very write replaces: publishing the same report twice finds the teams the same the second
    time and moves nothing. Only `byCluster.team` of the answer is touched. Returns the warning."""
    stats = match_ref.collection(CV_STATS_COLLECTION)
    ours_ref = match_ref.collection(MAPPING_COLLECTION).document(OURS_DOC)
    identity_ref = stats.document(IDENTITY_DOC)

    def body(transaction):
        saved = _saved_team(ours_ref.get(transaction=transaction))
        found = identity_ref.get(transaction=transaction)
        published = (found.to_dict() or {}).get('clusters') if found.exists else None
        state = teams_flip_state(published, new_clusters) if saved and published else 'same'
        changed = state == 'flipped'
        transaction.set(identity_ref, held[IDENTITY_DOC])
        transaction.set(stats.document(SUMMARY_DOC), held[SUMMARY_DOC])
        if changed:
            transaction.update(ours_ref, {'byCluster.team': _other(saved)})
        return _flip_lines(state, saved, linked, changed)

    return _run_in_transaction(db, body)


def _stop_if_deleted(client, team: str, match: str, collection, written) -> None:
    """Raise MatchDeleted when the match is gone, taking back what this publish had written."""
    if not match_gone(client, team, match):
        return
    for did in written:
        try:
            collection.document(did).delete()
        except Exception:  # the stop is what matters
            pass
    raise MatchDeleted('the match was deleted on the site')


def publish(
    report_json: dict,
    team_id: str,
    match_id: str,
    mapping: dict[str, str] | None = None,
    key_path: str | None = None,
    client=None,
) -> dict:
    """Write a report to Firestore. Returns what was written, for the caller to print.

    `mapping` is cluster_id -> playerId, and comes from a coach confirming the
    clusters. Without it the team-level stats still publish and the per-player
    ones do not — which is the right default, because an unconfirmed cluster is
    a guess about who somebody is.
    """
    _check_path(team_id, match_id)
    docs = stats_docs(report_json, mapping)
    db = client or _client(key_path)

    match_ref = db.collection('teams').document(team_id).collection('matches').document(match_id)
    stats = match_ref.collection(CV_STATS_COLLECTION)
    _stop_if_deleted(db, team_id, match_id, stats, ())
    check_names_match_mode(match_ref, identity_mode_of(report_json))  # right before any write

    written = {
        'summary': True,
        'identity': True,
        'heatmaps': sum(1 for did in docs if did.startswith(HEATMAP_DOC_PREFIX)),
        'thumbs': len(docs[THUMBS_DOC]['byCluster']),
        'events': len(docs[EVENTS_DOC]['events']),
        'playerReports': 0,
        'removed': [],
        'skipped': [],
        'warnings': [],
    }
    # A coach's saved answer to "Which shirts are yours?" on a match that has a published report
    # (every other match is written as it always was): the report's `identity` and `summary`
    # then land in one transaction with the answer, which moves to the other team when the
    # report has the teams the other way round.
    atomic = False
    try:
        saved, linked, published = _flip_facts(match_ref)
        atomic = bool(saved and published)
    except Exception as e:  # not knowing is worth a line, not a stop
        written['warnings'] = [CHECK_FAILED.format(why=type(e).__name__)]
        saved = linked = published = None
    if not atomic and not written['warnings']:
        written['warnings'] = (
            _flip_lines(teams_flip_state(published, report_json.get('clusters')), saved, linked)
            if published
            else []
        )
    pictured = sum(1 for c in report_json.get('clusters') or [] if c.get('thumb'))
    if written['thumbs'] < pictured:
        written['skipped'].append(
            f'pictures of the {pictured - written["thumbs"]} figures seen least: '
            "over Firestore's 1 MiB a document"
        )

    before = [ref.id for ref in stats.list_documents()]
    # Thumbs are written with `set`, so re-publishing a match restores pictures a
    # coach deleted. That is the right way round: the deletion is about not keeping
    # them lying about, and someone who re-runs the pipeline has asked for them
    # back. It is also why the control says the pipeline can produce them again.
    held = {}
    sent = []
    last = list(docs)[-1]
    for did, data in docs.items():
        if atomic and did in (IDENTITY_DOC, SUMMARY_DOC):
            held[did] = data
            continue
        if did == last:  # again before the last write: it may have been deleted meanwhile
            _stop_if_deleted(db, team_id, match_id, stats, sent)
        stats.document(did).set(data)
        sent.append(did)
    if held:
        _stop_if_deleted(db, team_id, match_id, stats, sent)
        written['warnings'] = _land_with_answer(
            db, match_ref, held, report_json.get('clusters'), linked
        )
    # Heatmap parts an earlier run wrote and this one does not name. Removed after the
    # summary, so a page that read the old identity finds its parts until then.
    written['removed'] = sorted(
        did for did in before if did.startswith(HEATMAP_DOC_PREFIX) and did not in docs
    )
    for did in written['removed']:
        stats.document(did).delete()

    if not mapping:
        written['skipped'].append('per-player stats: no cluster-to-player mapping confirmed yet')
        return written

    by_cluster = {str(track['cluster_id']): track for track in report_json.get('tracks') or []}

    # Grouped by player before anything is written, so a student named as two
    # tracked figures gets one document holding both of them rather than two
    # writes where the last one wins. See `merge_track_stats`.
    tracks_for: dict[str, list[dict]] = {}
    for cluster_id, player_id in mapping.items():
        # The coach's way of saying a tracked figure is nobody — a referee, or
        # somebody on the bench. It shares the map with real player ids because
        # the cvMapping rules pin that document to three keys; see NOT_A_PLAYER
        # in shared/report.js. Both readers of the map have to skip it, and this
        # is the second.
        if player_id == NOT_A_PLAYER:
            continue

        track = by_cluster.get(str(cluster_id))
        if track is None:
            written['skipped'].append(f'cluster {cluster_id}: no stats for it')
            continue
        # Which way the figure's team attacked, in the half it was tracked in. A merged
        # report has said so on each track; a one-half report says it on the team.
        # A track that has the key with no value (a report passed through `map_report --into`
        # with no orientation pass) takes the team's end as well, where the team has one.
        if track.get('attacking_end') not in ('left', 'right'):
            team = (report_json.get('teams') or {}).get(track.get('team')) or {}
            track = {**track, 'attacking_end': team.get('attacking_end')}
        tracks_for.setdefault(player_id, []).append(track)

    for player_id, player_tracks in tracks_for.items():
        track = merge_track_stats(player_tracks)

        report_ref = match_ref.collection('playerReports').document(player_id)
        # Update, never create: a report exists because a coach published the
        # match. A missing one is a mismatch worth seeing, not something to
        # invent a document for.
        snapshot = report_ref.get()
        if not snapshot.exists:
            written['skipped'].append(f'player {player_id}: no published report to add CV stats to')
            continue

        # The attacking end travels with the player, since it is what makes their
        # heatmap readable and they never see the team document. A heat map put
        # together from two halves has been turned to attack right, and says so.
        end = track.get('attacking_end')
        fields = player_report_fields(
            track,
            attacking_end=end,
            calibration_error_m=report_json.get('calibration_error_m'),
            bar=report_bar(report_json),
        )
        # A pair left by an earlier run would outlive the figures it went with.
        stored = snapshot.to_dict() or {}
        stale = [
            key
            for key in (f'{CV_FIELD_PREFIX}SeenDistanceM', f'{CV_FIELD_PREFIX}SeenS')
            if key in stored and key not in fields
        ]
        if stale:
            from google.cloud.firestore import DELETE_FIELD

            fields.update(dict.fromkeys(stale, DELETE_FIELD))
        report_ref.update(fields)
        written['playerReports'] += 1

    return written


# ---------------------------------------------------------------- the match viewer
#
# What the coach's match viewer draws beside the video (pitchiq/viewer_data.py): the index
# (halves, kits, possession), the moments with their why, and the map in chunks of five
# minutes. Its own collection, so a match page's reads of cvStats never pull the 8 MB of
# map with them, and so the page reads the small index first and the rest only when a coach
# opens the viewer. Read-only to every client, like cvStats: firestore.rules, cvViewer.
VIEWER_COLLECTION = 'cvViewer'
VIEWER_INDEX_DOC = 'index'
VIEWER_MOMENTS_DOC = 'moments'

# Firestore refuses a document over 1 MiB, field names and all. JSON's length is close to
# Firestore's own count for these documents (a few long strings), and this leaves room.
MAX_VIEWER_DOC_BYTES = 1_000_000


def _json_bytes(data: dict) -> int:
    return len(json.dumps(data, separators=(',', ':')).encode('utf-8'))


def viewer_docs(index: dict, chunks: list[dict]) -> dict[str, dict]:
    """The viewer's documents by id, in the order they are written: chunks, moments, index.

    The index goes last, so a reader who finds it finds every chunk it names. It loses its
    moments to their own document, which the page reads only when the viewer opens, and
    gains `chunks` and `moments` counts so the match page can say what is there without
    reading either.
    """
    docs: dict[str, dict] = {}
    for c in chunks:
        cid = str(c.get('id') or '')
        if not cid or '/' in cid or cid in (VIEWER_INDEX_DOC, VIEWER_MOMENTS_DOC, '.', '..'):
            raise PublishError(f'viewer chunk id is not a valid document id: {cid!r}')
        if cid in docs:
            raise PublishError(f'viewer chunk {cid} appears twice')
        docs[cid] = c
    named = {cid for h in index.get('halves') or [] for cid in h.get('chunks') or []}
    if named != set(docs):
        raise PublishError(
            f'the viewer index names {len(named)} chunks and {len(docs)} were given: '
            f'missing {sorted(named - set(docs))[:3]}, extra {sorted(set(docs) - named)[:3]}'
        )
    moments = list(index.get('moments') or [])
    docs[VIEWER_MOMENTS_DOC] = {'schema': index.get('schema'), 'moments': moments}
    head = {k: v for k, v in index.items() if k != 'moments'}
    head['counts'] = {'chunks': len(chunks), 'moments': len(moments)}
    docs[VIEWER_INDEX_DOC] = head
    for did, data in docs.items():
        size = _json_bytes(data)
        if size > MAX_VIEWER_DOC_BYTES:
            raise PublishError(
                f"viewer document {did} is {size / 1e6:.2f} MB, over Firestore's 1 MB a document"
            )
    return docs


def publish_viewer(
    index: dict,
    chunks: list[dict],
    team_id: str,
    match_id: str,
    key_path: str | None = None,
    client=None,
) -> dict:
    """Write the match viewer's documents under `cvViewer`, and remove chunks a re-run dropped.

    Every document is checked before any is written, so a refusal leaves the match's
    viewer as it was. Returns what was written, for the caller to print.
    """
    _check_path(team_id, match_id)
    docs = viewer_docs(index, chunks)
    db = client or _client(key_path)
    match_ref = db.collection('teams').document(team_id).collection('matches').document(match_id)
    check_names_match_mode(match_ref, identity_mode_of(index))  # right before any write
    viewer = match_ref.collection(VIEWER_COLLECTION)
    _stop_if_deleted(db, team_id, match_id, viewer, ())
    before = [d.id for d in viewer.list_documents()]
    sent = []
    for did, data in docs.items():
        if did == VIEWER_INDEX_DOC:  # the last write
            _stop_if_deleted(db, team_id, match_id, viewer, sent)
        viewer.document(did).set(data)
        sent.append(did)
    stale = sorted(d for d in before if d not in docs)
    for did in stale:
        viewer.document(did).delete()
    return {
        'documents': len(docs),
        'chunks': len(chunks),
        'moments': len(docs[VIEWER_MOMENTS_DOC]['moments']),
        'bytes': sum(_json_bytes(d) for d in docs.values()),
        'removed': stale,
    }
