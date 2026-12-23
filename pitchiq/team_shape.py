"""A figure's usual place in its team, from the map: order, a soft spot, a line.

For each figure of the coach's own team in a half, the median offset of its position from
the centre of its team-mates in view, along the way the team attacks (depth) and across
(width), in metres. A moment counts only when at least `MIN_OTHERS` other team-mates are in
view; two figures closer than `MERGE_M` count once (a second ring on one player); keepers
never enter a centre and a figure that was mostly a keeper gets no place. A figure is
listed when it has at least `MIN_USABLE_MIN` usable minutes in the half.

Inputs: a half's `MapTable` (metres, seen dots only), the half report's clusters (which
dots are one figure), which map team is ours. Output: one small dict per half, the
`team_shape` block of `teams.team_a` (see docs/report-schema.md), with the depth turned to
the team's own attack so both halves and a change of ends read the same way. Width keeps
the side (a half turn, not a mirror) but is never named left or right.

What it supports: the order of team-mates front to back and side to side, a soft place of
about 6 m, and "mostly back, middle or front". What it does not: an exact spot, a formation,
left / centre / right words, a distance between two players, anyone under the minutes, one
spot for a player who changed position (a figure is a time average, so a swap shows as a
point in between). It gets wrong a half whose attack direction was guessed, and a figure
that is really two people (its two halves average to a place nobody stood).

The block is written only when `PIQ_TEAM_SHAPE=1`; without it the report is as before.
Method and checks: docs/design/team_shape.md.
"""

from __future__ import annotations

import os

import numpy as np

from .map_stats import KEEPER, OUTFIELD, MapTable, bad_split_frames, defends_left

SWITCH = 'PIQ_TEAM_SHAPE'
MIN_USABLE_MIN = 5.0  # usable minutes a figure needs in a half
MIN_OTHERS = 5  # team-mates in view for a moment to count
MERGE_M = 1.5  # two figures closer than this are one ring
SAMPLE_S = 0.1  # one sample every tenth of a second
BAND_CUT_M = 4.0  # back below -4 m of the team's centre, front above +4 m
BAND_CLEAR_M = 1.5  # a band is named only when this far from a cut
KEEPER_SHARE = 0.5  # a figure with at least this share of keeper dots is a keeper
TEAMS_PER_TRACK = 3  # the stats' track id is map trk * 3 + map team (map_table)
BANDS = ('back', 'middle', 'front')


def enabled() -> bool:
    """True when `PIQ_TEAM_SHAPE=1` asks for the block."""
    return os.environ.get(SWITCH) == '1'


def direction_known(t: MapTable) -> bool:
    """Whether the half's attack direction rests on evidence, not on a coin toss.

    Both keepers seen for ten seconds at opposite ends, or the windows' side means
    agreeing in at least seven of ten windows. Anything else is unknown."""
    gk = [t.x[(t.role == KEEPER) & (t.team == team) & t.seen] for team in (0, 1)]
    if min(len(g) for g in gk) >= 10 * t.fps:
        mid = t.length_m / 2
        if (float(np.median(gk[0])) - mid) * (float(np.median(gk[1])) - mid) < 0:
            return True
    if t.side_x is not None:
        d = t.side_x[:, 0] - t.side_x[:, 1]
        d = d[np.isfinite(d) & (d != 0)]
        if len(d) and max((d < 0).mean(), (d > 0).mean()) >= 0.7:
            return True
    return False


def band_of(depth_m: float) -> str | None:
    """'back', 'middle' or 'front' for an offset in metres, None when too near a cut."""
    if abs(depth_m - BAND_CUT_M) < BAND_CLEAR_M or abs(depth_m + BAND_CUT_M) < BAND_CLEAR_M:
        return None
    if depth_m < -BAND_CUT_M:
        return BANDS[0]
    return BANDS[2] if depth_m > BAND_CUT_M else BANDS[1]


def _rings(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Ring number per figure: figures closer than `MERGE_M` share one (first come first)."""
    n = len(x)
    ring = np.full(n, -1, np.int64)
    dist = np.hypot(x[:, None] - x[None, :], y[:, None] - y[None, :])
    k = 0
    for i in range(n):
        if ring[i] >= 0:
            continue
        ring[(dist[i] < MERGE_M) & (ring < 0)] = k
        k += 1
    return ring


def offsets(
    t: MapTable, ours: int, figure_of_track: dict[int, int], left: dict[int, bool]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every counted moment's offset: (figure, depth_m, width_m) arrays, one row each.

    `figure_of_track` maps a stats track id (trk * 3 + team) to its figure; a track in no
    figure is its own (a negative id). Depth and width are turned so our team attacks right."""
    step = max(1, round(t.fps * SAMPLE_S))
    f0 = int(t.f.min())
    pick = (t.team == ours) & t.seen & ((t.f - f0) % step == 0)
    pick &= t.role == OUTFIELD
    idx = np.flatnonzero(pick)
    idx = idx[~bad_split_frames(t, t.f[idx])]  # windows whose team split failed have no teams
    idx = idx[np.argsort(t.f[idx], kind='stable')]
    sid = t.trk[idx].astype(np.int64) * TEAMS_PER_TRACK + ours
    fig = np.array([figure_of_track.get(int(s), -int(s) - 1) for s in sid], np.int64)
    turn = not left[ours]
    x = t.x[idx].astype(np.float64)
    y = t.y[idx].astype(np.float64)
    if turn:
        x, y = t.length_m - x, t.width_m - y
    out_f, out_d, out_w = [], [], []
    cut = np.flatnonzero(np.diff(t.f[idx])) + 1
    for a, b in zip(np.r_[0, cut], np.r_[cut, len(idx)]):
        if b - a < MIN_OTHERS + 1:
            continue
        fg, first = np.unique(fig[a:b], return_index=True)  # one position per figure per moment
        xg, yg = x[a:b][first], y[a:b][first]
        ring = _rings(xg, yg)
        n_ring = int(ring.max()) + 1
        if n_ring < MIN_OTHERS + 1:
            continue
        cx = np.bincount(ring, weights=xg) / np.bincount(ring)
        cy = np.bincount(ring, weights=yg) / np.bincount(ring)
        sx, sy = cx.sum(), cy.sum()
        mx = (sx - cx[ring]) / (n_ring - 1)
        my = (sy - cy[ring]) / (n_ring - 1)
        out_f.append(fg)
        out_d.append(xg - mx)
        out_w.append(yg - my)
    if not out_f:
        empty = np.zeros(0)
        return np.zeros(0, np.int64), empty, empty
    return np.concatenate(out_f), np.concatenate(out_d), np.concatenate(out_w)


def keeper_figures(t: MapTable, ours: int, figure_of_track: dict[int, int]) -> set[int]:
    """Figures whose dots were mostly the keeper's."""
    m = (t.team == ours) & t.seen & ((t.role == OUTFIELD) | (t.role == KEEPER))
    sid = t.trk[m].astype(np.int64) * TEAMS_PER_TRACK + ours
    fig = np.array([figure_of_track.get(int(s), -int(s) - 1) for s in sid], np.int64)
    gk = t.role[m] == KEEPER
    out = set()
    for f in np.unique(fig[gk]):
        sel = fig == f
        if gk[sel].mean() >= KEEPER_SHARE:
            out.add(int(f))
    return out


def half_places(
    t: MapTable,
    clusters: list[dict],
    ours: int,
    *,
    half: int,
    cluster_shift: int = 0,
    named: set[int] | None = None,
    left: dict[int, bool] | None = None,
) -> dict:
    """One half's block: its figures' usual places, or why there are none.

    `clusters` is the half's report clusters (`cluster_id`, `track_ids`). `cluster_shift`
    is added to every id as `cached_report.merge` does for a second half; `named`, when
    given, is the shifted ids the published identity keeps, and only those are listed."""
    known = direction_known(t)
    left = left if left is not None else defends_left(t)
    base = {
        'half': half,
        'direction_known': known,
        'attacking_end': ('right' if left[ours] else 'left') if known else None,
        'figures': [],
        'cluster_ids': [],
    }
    fig_of = {int(s): int(c['cluster_id']) for c in clusters for s in c.get('track_ids') or []}

    def kept(c: int) -> bool:
        return named is None or c + cluster_shift in named

    seen_fig = {fig_of[int(s)] for s in _our_tracks(t, ours) if int(s) in fig_of}
    base['cluster_ids'] = sorted(c + cluster_shift for c in seen_fig if kept(c))
    if not known:
        return base
    fig, depth, width = offsets(t, ours, fig_of, left)
    keepers = keeper_figures(t, ours, fig_of)
    per_min = max(1, round(t.fps * SAMPLE_S)) / t.fps / 60.0  # minutes one sample stands for
    rows = []
    for c in np.unique(fig):
        if c < 0 or int(c) in keepers or not kept(int(c)):
            continue
        sel = fig == c
        minutes = float(sel.sum()) * per_min
        if minutes < MIN_USABLE_MIN:
            continue
        d, w = float(np.median(depth[sel])), float(np.median(width[sel]))
        rows.append(
            {
                'cluster_id': int(c) + cluster_shift,
                'minutes': round(minutes, 1),
                'depth_m': round(d, 1),
                'width_m': round(w, 1),
                'band': band_of(d),
            }
        )
    rows.sort(key=lambda r: (-r['minutes'], r['cluster_id']))
    base['figures'] = rows
    return base


def _our_tracks(t: MapTable, ours: int) -> np.ndarray:
    """The stats track ids of our team's outfield dots seen in this half."""
    m = (t.team == ours) & t.seen & (t.role == OUTFIELD)
    return np.unique(t.trk[m].astype(np.int64) * TEAMS_PER_TRACK + ours)


def match_block(halves: list[dict]) -> dict:
    """The `team_shape` block for the match: the method's settings and each half's places."""
    return {
        'method': 'median offset from the centre of the team-mates in view',
        'min_minutes': MIN_USABLE_MIN,
        'min_others': MIN_OTHERS,
        'band_cut_m': BAND_CUT_M,
        'halves': halves,
    }
