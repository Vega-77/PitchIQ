"""Write a report JSON from a match's top-down maps: team shape and where each team stood.

    python -m pitchiq map_report <h1.npz> <h2.npz> --ours lighter --out report.json
    python -m pitchiq map_report <map.npz> --ours lighter --period 1 --out report.json
    python -m pitchiq map_report <map.npz> --ours darker --into pipeline.json --out report.json

The map table comes from `pitchiq/experiments/wholemap.py`. Without `--into`
the report carries the map's figures only and every event figure is null
(`report_export.map_report_json`); with it, the map's figures are put into an
existing pipeline report (`report_export.attach_map`). Either way the result
publishes with `python -m pitchiq publish_report`.

The site keeps one report per match, so given both halves' maps it writes one
report for the whole match (`map_stats.match_block`); `--period` is for a
report of one half only.

`--ours` says which side is the coach's: the lighter or darker shirts, or map
team 0 or 1. The map cannot know which side is "us", so there is no default.
Shirt shade is read per half, as each half's map numbers its teams on its own.

`--halves` gives each map's own half report (`cached_report half`, in the maps' order),
for the stats per position (`pitchiq/positions.py`): their events, clusters and touches
use the maps' own track ids, which the merged report has moved for the second half. The
clusters are renumbered as `cached_report.merge` renumbers them (`id_shifts`), and with
`--into`, only the clusters it kept are named. With `PIQ_TEAM_SHAPE=1` and `--halves`, the
coach's team also gets `team_shape` (`pitchiq/team_shape.py`): each figure's usual place in
the team, per half. Without the switch the report is as it was.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pitchiq import map_stats, positions, team_shape
from pitchiq.experiments.cached_report import id_shifts
from pitchiq.report_export import OURS_TEAM_FIELD, attach_map, map_report_json

OURS = ('lighter', 'darker', '0', '1')


def which_team(path: Path, ours: str) -> int:
    """The map team (0 or 1) that `--ours` names."""
    if ours in ('0', '1'):
        return int(ours)
    light = map_stats.lighter_team(path)
    return light if ours == 'lighter' else 1 - light


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='python -m pitchiq map_report',
        description="Write a report JSON from a half's top-down map.",
    )
    parser.add_argument(
        'maps',
        type=Path,
        nargs='+',
        help='map tables (.npz) from experiments/wholemap.py, a half each',
    )
    parser.add_argument(
        '--ours', required=True, choices=OURS, help="the coach's side: shirt shade or map team"
    )
    parser.add_argument('--period', type=int, choices=(1, 2), help='which half (one map only)')
    parser.add_argument('--into', type=Path, help='pipeline report JSON to put the figures in')
    parser.add_argument(
        '--halves',
        type=Path,
        nargs='+',
        help="each map's own half report, in the same order, for the stats per position",
    )
    parser.add_argument('--out', type=Path, help='where to write; default prints it')
    return parser


def position_block(
    tables: list, ours: list[int], halves: list[dict], into: dict | None
) -> dict[str, dict]:
    """The stats per position for the match (or one half), by `positions.py`."""
    named = None
    if into is not None:
        named = {int(c['cluster_id']) for c in into.get('clusters') or []}
    blocks = []
    for t, k, rep, (shift_c, _) in zip(tables, ours, halves, id_shifts(halves)):
        left = map_stats.defends_left(t)
        placed = positions.place(t, left=left)
        blocks.append(positions.half_block(t, placed, rep, k, cluster_shift=shift_c, named=named))
    return positions.match_block(blocks)


def team_shape_block(
    tables: list, ours: list[int], halves: list[dict], into: dict | None, period: int | None
) -> dict:
    """Each figure's usual place in our team, per half, by `team_shape.py`."""
    named = None
    if into is not None:
        named = {int(c['cluster_id']) for c in into.get('clusters') or []}
    out = []
    for i, (t, k, rep, (shift_c, _)) in enumerate(zip(tables, ours, halves, id_shifts(halves))):
        out.append(
            team_shape.half_places(
                t,
                rep.get('clusters') or [],
                k,
                half=period or i + 1,
                cluster_shift=shift_c,
                named=named,
            )
        )
    return team_shape.match_block(out)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    for path in args.maps:
        if not path.is_file():
            print(f'no such map: {path}', file=sys.stderr)
            return 2
    if args.period is not None and len(args.maps) > 1:
        print('--period names one half; give one map with it', file=sys.stderr)
        return 2
    if args.halves is not None:
        if len(args.halves) != len(args.maps):
            print('--halves needs one half report per map, in the same order', file=sys.stderr)
            return 2
        for path in args.halves:
            if not path.is_file():
                print(f'no such half report: {path}', file=sys.stderr)
                return 2
    if args.into is not None and not args.into.is_file():
        print(f'no such report: {args.into}', file=sys.stderr)
        return 2
    into = json.loads(args.into.read_text(encoding='utf-8')) if args.into is not None else None
    tables = [map_stats.MapTable.load(p) for p in args.maps]
    ours = [which_team(p, args.ours) for p in args.maps]
    blocks = [map_stats.report_block(t, k) for t, k in zip(tables, ours)]
    spans = [(int(t.f.min()), int(t.f.max())) for t in tables]
    durations = [(hi - lo + 1) / t.fps for (lo, hi), t in zip(spans, tables)]
    block = blocks[0] if len(blocks) == 1 else map_stats.match_block(blocks, durations)
    if args.halves is not None:
        halves = [json.loads(p.read_text(encoding='utf-8')) for p in args.halves]
        by_role = position_block(tables, ours, halves, into)
        for team in ('team_a', 'team_b'):
            block[team]['positions'] = by_role[team]
        if team_shape.enabled():
            block['team_a']['team_shape'] = team_shape_block(
                tables, ours, halves, into, args.period
            )
    elif team_shape.enabled():
        print(f'{team_shape.SWITCH}=1 needs --halves; no team shape written', file=sys.stderr)
    if into is not None:
        report = attach_map(into, block)
    else:
        first, last = tables[0], tables[-1]
        report = map_report_json(
            block,
            source='+'.join(p.stem for p in args.maps),
            length_m=first.length_m,
            width_m=first.width_m,
            duration_s=sum(durations),
            period=args.period,
            window={
                'start_s': round(spans[0][0] / first.fps, 1),
                'end_s': round(spans[-1][1] / last.fps, 1),
            },
        )
    report[OURS_TEAM_FIELD] = 'team_a'  # `--ours` is required: team_a is the coach's side
    text = json.dumps(report, indent=1, allow_nan=False)
    if args.out is None:
        print(text)
    else:
        args.out.write_text(text + '\n', encoding='utf-8')
        print(f'wrote {args.out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
