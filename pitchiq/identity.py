"""Turning fragments back into players.

`merge_tracks` clusters track fragments into `PlayerCluster`s for a coach to
confirm and name; `track_spans`, `cluster_of_track` and `fragmentation` describe
the result. Two tracks seen in the same frame are never merged (two people);
everything else (shirt colour, distance and time across the gap) is evidence.

Nothing here guesses a name. A player who left and came back much later stays
two clusters, which is the right failure: two clusters mapped to one player
still sum correctly, while a wrong merge cannot be undone downstream.

Design notes, measurements and history: `docs/design/identity.md`.
"""

from __future__ import annotations

import math
import os
import warnings
from dataclasses import dataclass, field

import numpy as np

from .frame_table import FrameTable
from .teams import TEAM_A, TEAM_B, UNKNOWN

# Tracks separated by more than this in time are not merged on proximity alone —
# a player can cross a lot of ground in two seconds.
MAX_BRIDGE_S = 2.0

# How far apart the end of one track and the start of the next may be, in player
# heights, to read as the same person continuing.
MAX_BRIDGE_PH = 6.0

# Lab chroma distance beyond which two tracks are wearing different shirts.
# Deliberately looser than teams.assign_teams uses: that separates two kits,
# this asks whether two sightings are the same player, and lighting changes
# across a pitch more than kits differ.
MAX_CHROMA_DISTANCE = 30.0

# The same question asked of grass-relative lightness, when the samples carry
# it. Chroma alone cannot referee a dark kit against a white one -- both are
# achromatic, so every pair on the pitch sits inside the 30 above and the check
# never objects to anything. Relative lightness separated those two kits by 115
# on the footage this was measured against, with each kit about 30 wide, so a
# pair more than 55 apart is two different shirts and not one shirt in changing
# light.
#
# This can only ever reject. A fixture where both kits sit at the same relative
# lightness -- red against blue, say -- simply never trips it, so adding it
# cannot cost anything on the fixtures chroma already handles.
MAX_RELATIVE_L = 55.0

# A cluster of fragments from both kits whose fragment majority and sightings majority are
# different teams takes the sightings' team only when it holds this share of the known
# sightings. Across four dev halves (wbt1, wbt2, wb1, pi2: 51 such clusters) the shares fall in
# two groups with nothing between 0.72 and 0.77; below the line the figures are near even.
CLEAR_SIGHTINGS_SHARE = 0.75

# Clusters holding fewer sightings than this are noise, not people.
MIN_CLUSTER_SIGHTINGS = 20

# The team veto (`merge_tracks(confident_sightings=...)`, switched on by PIQ_TEAM_VETO=1):
# a track is "confident" about its team from this many sightings (one second at the map's
# 30 fps). Chosen on two dev halves, wb1 and pi2, and not tuned elsewhere.
CONFIDENT_SIGHTINGS = 30


def team_veto_sightings() -> int | None:
    """`CONFIDENT_SIGHTINGS` when PIQ_TEAM_VETO=1, else None (the veto is off, as it always was)."""
    return CONFIDENT_SIGHTINGS if os.environ.get('PIQ_TEAM_VETO', '0') == '1' else None


def _confident_team(counts: list[int]) -> str | None:
    """The team of a cluster's confident sightings [team_a, team_b], or None when it has none.

    Under the veto a cluster never holds confident sightings of both teams (a single track is
    one team's, and a join of two clusters that both have a confident team is refused unless
    it is the same team), so at most one of the two counts is above zero."""
    if counts[0] > 0:
        return TEAM_A
    if counts[1] > 0:
        return TEAM_B
    return None


@dataclass
class PlayerCluster:
    """A group of tracks believed to be one person."""

    cluster_id: int
    track_ids: set[int] = field(default_factory=set)
    team: str = UNKNOWN
    first_seen_s: float = 0.0
    last_seen_s: float = 0.0
    sightings: int = 0
    colour: tuple[float, float, float] | None = None
    # No `heatmap` here on purpose. One was declared for two years, published on
    # every cluster of every run, and never once assigned — the grid is computed
    # per track in the pipeline and merged onto `TrackStats.heatmap` instead,
    # which is the copy every page reads. It was also a loaded gun: Firestore
    # refuses nested arrays outright, and `identity_payload` flattens the track
    # copy but never flattened this one, so the day anybody filled it in the
    # whole publish would have failed. See `pitchiq/report_export.py::track_stats`.
    # A `data:` URI cut from the footage by pitchiq/player_thumbnails.py, so a coach can match a
    # figure to a teenager by looking at it rather than by reading a time span.
    # None whenever the tracker never saw this person cleanly and whole, which
    # is a real answer and not a failure — the kit swatch stays either way.
    thumb: str | None = None
    thumb_height_px: float | None = None
    # Seconds the person was actually seen (frames seen / fps), set only on the entries the
    # people step makes (PIQ_LOOK_JOIN, `clusters_from_entries`). A person spans a whole half
    # while seen for a fraction of it, so there `minutes_tracked` is seen time and the span is
    # `span_s`. None (every cluster `merge_tracks` makes): the span, as it always was.
    seen_s: float | None = None

    @property
    def span_s(self) -> float:
        return max(0.0, self.last_seen_s - self.first_seen_s)

    @property
    def minutes_tracked(self) -> float:
        if self.seen_s is not None:
            return max(0.0, self.seen_s) / 60.0
        return max(0.0, self.last_seen_s - self.first_seen_s) / 60.0

    def to_json(self) -> dict:
        """This cluster as a JSON-ready dict, times in seconds and minutes."""
        out = {
            'cluster_id': self.cluster_id,
            'track_ids': sorted(self.track_ids),
            'team': self.team,
            'first_seen_s': round(self.first_seen_s, 2),
            'last_seen_s': round(self.last_seen_s, 2),
            'minutes_tracked': round(self.minutes_tracked, 2),
            'sightings': self.sightings,
            'colour': list(self.colour) if self.colour else None,
            'thumb': self.thumb,
            # How tall the crop was in the footage. Carried so the picker can
            # say "this is all there was" rather than silently drawing a 30px
            # portrait at the same size as a 120px one.
            'thumb_height_px': self.thumb_height_px,
        }
        if self.seen_s is not None:  # only a people entry: its seen time and its span
            out['seen_s'] = round(self.seen_s, 2)
            out['span_s'] = round(self.span_s, 2)
        return out


@dataclass
class TrackSpan:
    """One track's footprint in time and space."""

    track_id: int
    first_s: float
    last_s: float
    first_xy: tuple[float, float]
    last_xy: tuple[float, float]
    scale_px: float
    sightings: int
    frames: set[int]
    colour: np.ndarray | None = None

    def overlaps(self, other: 'TrackSpan') -> bool:
        """Whether both tracks were visible in the same frame.

        Frame-exact rather than interval-based. Two tracks whose time ranges
        overlap but which never appear together can still be one player seen
        either side of an occlusion; two that share even one frame cannot be.
        """
        return not self.frames.isdisjoint(other.frames)


def track_spans(table: FrameTable, colours: dict[int, list] | None = None) -> dict[int, TrackSpan]:
    """Summarise every track down to what merging needs."""
    spans: dict[int, TrackSpan] = {}

    for record in table.records:
        scale = record.scale_px
        for box in record.player_boxes():
            point = box.ground_point
            span = spans.get(box.track_id)
            if span is None:
                spans[box.track_id] = TrackSpan(
                    track_id=box.track_id,
                    first_s=record.timestamp_s,
                    last_s=record.timestamp_s,
                    first_xy=point,
                    last_xy=point,
                    scale_px=scale,
                    sightings=1,
                    frames={record.frame_index},
                )
            else:
                span.last_s = record.timestamp_s
                span.last_xy = point
                span.sightings += 1
                span.frames.add(record.frame_index)
                if scale > 0:
                    span.scale_px = scale

    for track_id, span in spans.items():
        samples = (colours or {}).get(track_id)
        if samples:
            # nanmedian: a sample can be missing its grass reference while its
            # Lab is fine, and one edge-of-frame sighting should not cost the
            # whole track the axis that tells the two kits apart.
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                span.colour = np.nanmedian(np.array(samples), axis=0)

    return spans


def _chroma_distance(a, b) -> float:
    """Lab distance ignoring lightness, matching teams.assign_teams.

    Lightness is dropped for the same reason it is dropped there: the sunlit
    half of a pitch and the shaded half turn one kit into two, and chroma
    survives that where brightness does not.
    """
    if a is None or b is None:
        return 0.0  # no evidence either way, so no objection
    return float(math.dist(a[1:3], b[1:3]))


def _relative_l_distance(a, b) -> float:
    """How far apart two sightings are on the grass-relative lightness axis.

    Zero whenever the answer is not known -- a three-number sample from before
    `teams.kit_sample`, or a detection that had no readable turf beside it.
    Zero is "no objection", which is the right default for a check that exists
    only to reject.
    """
    if a is None or b is None or len(a) < 4 or len(b) < 4:
        return 0.0
    if not (math.isfinite(a[3]) and math.isfinite(b[3])):
        return 0.0
    return abs(float(a[3]) - float(b[3]))


def _can_merge(a: TrackSpan, b: TrackSpan) -> bool:
    """Whether two tracks could be one player, in the order a-then-b."""
    if a.overlaps(b):
        return False  # seen together: definitively two people

    gap_s = b.first_s - a.last_s
    if gap_s < 0 or gap_s > MAX_BRIDGE_S:
        return False

    scale = a.scale_px or b.scale_px
    if scale <= 0:
        return False
    if math.dist(a.last_xy, b.first_xy) / scale > MAX_BRIDGE_PH:
        return False

    if _relative_l_distance(a.colour, b.colour) > MAX_RELATIVE_L:
        return False  # one dark shirt and one white one

    return _chroma_distance(a.colour, b.colour) <= MAX_CHROMA_DISTANCE


def merge_tracks(
    table: FrameTable,
    colours: dict[int, list] | None = None,
    min_sightings: int = MIN_CLUSTER_SIGHTINGS,
    is_player=None,
    confident_sightings: int | None = None,
) -> list[PlayerCluster]:
    """Group tracks into clusters that are probably one player each.

    Greedy agglomeration in time order, which suits the shape of the problem:
    fragments arrive in sequence, and the question is always "does this
    continue something?" rather than "which of these hundred pairs is most
    similar?". A greedy pass is also easy to explain to the person confirming
    the result, which matters more here than optimality.

    `is_player` drops anyone `pitchiq/participants.py` decided is not playing, before
    they can become a cluster. A cluster is a question put to a coach — "who is
    this?" — and the referee is not one of the answers.

    A cluster's team is not a plain vote of its fragments (`_majority_team`). When the team
    with most fragments is also the one with most sightings, it is that team. When the two
    differ, the cluster joined figures of both kits, and the team with most sightings takes
    it only when it holds at least `CLEAR_SIGHTINGS_SHARE` (75%) of the known sightings;
    otherwise the team is UNKNOWN. The 75% was fitted on the 51 such clusters of four
    halves, wbt1, wbt2 and wb1 (Woodbridge) and pi2 (Piscataway, 31 of the 51); no other
    set has checked it.

    `confident_sightings` (None: off, the behaviour before it existed) refuses a join of two
    clusters that each already have a confident team when the teams differ, so a short track
    of no known team cannot bridge two teams. A track is confident from that many sightings;
    a cluster's confident team is the team of its confident tracks (the veto keeps
    those to one team). Then a cluster's team is also taken from its confident tracks only, so a
    brief wrong label does not count. Only whole clusters are compared, never just the two
    tracks that touch. Measured on wb1 and pi2 only (`PIQ_TEAM_VETO`, `team_veto_sightings`).
    """
    spans = track_spans(table, colours)
    if is_player is not None:
        spans = {t: s for t, s in spans.items() if is_player(t)}
    if not spans:
        return []

    ordered = sorted(spans.values(), key=lambda s: (s.first_s, s.track_id))

    # Union-find over track ids, so a chain of three fragments ends up as one
    # cluster rather than two overlapping pairs.
    parent = {span.track_id: span.track_id for span in ordered}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    members: dict[int, list[TrackSpan]] = {s.track_id: [s] for s in ordered}
    # The union of every frame a cluster's members appear in, kept as one set so
    # the overlap test stays a single set operation. Checking member against
    # member instead is quadratic in cluster size on top of the quadratic pass
    # below, which cost about eight seconds on a fifteen-second clip.
    seen_frames: dict[int, set[int]] = {s.track_id: set(s.frames) for s in ordered}

    def is_confident(span: TrackSpan) -> bool:
        return (
            confident_sightings is not None
            and span.sightings >= confident_sightings
            and table.team_of(span.track_id) in (TEAM_A, TEAM_B)
        )

    # Per cluster: sightings of its confident tracks, [team_a, team_b]. Unused when off.
    confident: dict[int, list[int]] = {s.track_id: [0, 0] for s in ordered}
    if confident_sightings is not None:
        for s in ordered:
            if is_confident(s):
                confident[s.track_id][0 if table.team_of(s.track_id) == TEAM_A else 1] = s.sightings

    for index, span in enumerate(ordered):
        for other in ordered[index + 1 :]:
            if other.first_s - span.last_s > MAX_BRIDGE_S:
                break  # ordered by start, so nothing later is closer
            root_a, root_b = find(span.track_id), find(other.track_id)
            if root_a == root_b:
                continue
            # Compare whole clusters, not just the two tracks: a merge is only
            # safe if no member of either cluster was ever on screen with a
            # member of the other.
            if not seen_frames[root_a].isdisjoint(seen_frames[root_b]):
                continue
            if not _can_merge(span, other):
                continue
            if confident_sightings is not None:
                team_a, team_b = (
                    _confident_team(confident[root_a]),
                    _confident_team(confident[root_b]),
                )
                if team_a is not None and team_b is not None and team_a != team_b:
                    continue  # two people of opposite teams, however short the link between
            parent[root_b] = root_a
            members[root_a].extend(members.pop(root_b))
            seen_frames[root_a] |= seen_frames.pop(root_b)
            gone = confident.pop(root_b)
            confident[root_a][0] += gone[0]
            confident[root_a][1] += gone[1]

    clusters: list[PlayerCluster] = []
    for cluster_id, (root, group) in enumerate(sorted(members.items())):
        sightings = sum(s.sightings for s in group)
        if sightings < min_sightings:
            continue

        colours_seen = [s.colour for s in group if s.colour is not None]
        known = [(table.team_of(s.track_id), s.sightings) for s in group]
        known = [(t, n) for t, n in known if t != UNKNOWN]
        if confident_sightings is not None:
            known = [(table.team_of(s.track_id), s.sightings) for s in group if is_confident(s)]

        clusters.append(
            PlayerCluster(
                cluster_id=cluster_id,
                track_ids={s.track_id for s in group},
                # Not a plain fragment vote: the fragments' majority, unless the sightings
                # clearly (75%, CLEAR_SIGHTINGS_SHARE, fitted on wbt1, wbt2, wb1 and pi2, no
                # other set checked) say the other team, else UNKNOWN. A fragment
                # mislabelled by one bad colour sample should not decide the whole player's
                # team.
                team=_majority_team(known),
                first_seen_s=min(s.first_s for s in group),
                last_seen_s=max(s.last_s for s in group),
                sightings=sightings,
                colour=tuple(np.median(np.array(colours_seen), axis=0)) if colours_seen else None,
            )
        )

    clusters.sort(key=lambda c: c.sightings, reverse=True)
    for index, cluster in enumerate(clusters):
        cluster.cluster_id = index
    return clusters


def clusters_from_entries(
    table: FrameTable,
    colours: dict[int, list] | None,
    entry_of_tid: dict[int, int],
    is_player=None,
    min_sightings: int = MIN_CLUSTER_SIGHTINGS,
    weak_entries=frozenset(),
    weak_min_seen_s: float = 60.0,
) -> list[PlayerCluster]:
    """One `PlayerCluster` per people-step entry (PIQ_LOOK_JOIN), in place of `merge_tracks`.

    `entry_of_tid` maps each stats track (a cut piece of a map track, `pitchiq/people.py`) to its
    entry. Entries are never merged here: the joiner and rule R-g already decided, and refused any
    two pieces that share a frame or could not have been run between. A cluster's `seen_s` is its
    sightings over the frame rate, so `minutes_tracked` is time seen, not the span. Entries in
    `weak_entries` (residual and un-personed: no joiner person behind them) are listed only when
    seen `weak_min_seen_s` or more. Team and colour as in `merge_tracks`; ids renumbered by
    sightings."""
    spans = track_spans(table, colours)
    if is_player is not None:
        spans = {t: s for t, s in spans.items() if is_player(t)}
    groups: dict[int, list[TrackSpan]] = {}
    for tid, span in spans.items():
        entry = entry_of_tid.get(tid)
        if entry is not None:
            groups.setdefault(int(entry), []).append(span)
    fps = float(table.fps)
    clusters: list[tuple[int, PlayerCluster]] = []
    for entry, group in groups.items():
        sightings = sum(s.sightings for s in group)
        seen_s = sightings / fps
        if sightings < min_sightings or (entry in weak_entries and seen_s < weak_min_seen_s):
            continue
        colours_seen = [s.colour for s in group if s.colour is not None]
        known = [(table.team_of(s.track_id), s.sightings) for s in group]
        known = [(t, n) for t, n in known if t != UNKNOWN]
        clusters.append(
            (
                entry,
                PlayerCluster(
                    cluster_id=0,
                    track_ids={s.track_id for s in group},
                    team=_majority_team(known),
                    first_seen_s=min(s.first_s for s in group),
                    last_seen_s=max(s.last_s for s in group),
                    sightings=sightings,
                    colour=tuple(np.median(np.array(colours_seen), axis=0))
                    if colours_seen
                    else None,
                    seen_s=seen_s,
                ),
            )
        )
    clusters.sort(key=lambda ec: (-ec[1].sightings, ec[0]))
    out = [c for _, c in clusters]
    for index, cluster in enumerate(out):
        cluster.cluster_id = index
    return out


def _majority_team(known: list[tuple[str, int]]) -> str:
    """The team most of a cluster's fragments belong to, or UNKNOWN when none is known.

    `known` is (team, sightings) for each fragment with a team. A tie in the number of
    fragments goes to the team with more sightings, and a tie in both is UNKNOWN: nothing
    here may depend on the order a set of team names happens to iterate in, which changes
    with every process (string hashes are randomised) and gave the same half different team
    labels on different runs for 22 of 1776 clusters (wbt1).

    When the fragment majority and the sightings majority are different teams, the cluster
    joined figures of both kits. A fragment's team is a vote of its own frames, so a
    one-frame fragment is not the evidence a thousand-frame one is, and a player the
    tracker split into many pieces is not more of a team for it. The team holding at least
    `CLEAR_SIGHTINGS_SHARE` of the known sightings takes it; below that the evidence is
    mixed (probably two players, one of each team, joined) and the cluster is UNKNOWN."""
    tally: dict[str, list[int]] = {}
    for team, sightings in known:
        entry = tally.setdefault(team, [0, 0])
        entry[0] += 1
        entry[1] += sightings
    if not tally:
        return UNKNOWN
    ranked = sorted(tally.items(), key=lambda item: (-item[1][0], -item[1][1], item[0]))
    if len(ranked) == 1:
        return ranked[0][0]
    if ranked[0][1] == ranked[1][1]:
        return UNKNOWN
    by_sightings = sorted(tally.items(), key=lambda item: (-item[1][1], item[0]))
    if by_sightings[0][1][1] == by_sightings[1][1][1]:  # even sightings: no team has the evidence
        return UNKNOWN
    if by_sightings[0][0] == ranked[0][0]:
        return ranked[0][0]
    share = by_sightings[0][1][1] / sum(entry[1] for entry in tally.values())
    return by_sightings[0][0] if share >= CLEAR_SIGHTINGS_SHARE else UNKNOWN


def cluster_of_track(clusters: list[PlayerCluster]) -> dict[int, int]:
    """Reverse index: track id -> cluster id."""
    return {track_id: cluster.cluster_id for cluster in clusters for track_id in cluster.track_ids}


def fragmentation(clusters: list[PlayerCluster]) -> float:
    """Average tracks per cluster — how badly identity was breaking up.

    Reported rather than hidden, because it is the number that says how much to
    trust anything per-player. A one means tracking held; a ten means each
    "player" below is a tenth of one.
    """
    if not clusters:
        return 0.0
    return sum(len(c.track_ids) for c in clusters) / len(clusters)
