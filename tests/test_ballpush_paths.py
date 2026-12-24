"""The ball push's scripts read and write beside their own code, not this PC's checkout.

They find the pass outputs and the data folder from where their code lies, as ball17 and
preflight do, so a copy of the code with its own data beside it reads and writes only there
(until 2026-12-24 they named this PC's checkout)."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

PUSH = Path(__file__).resolve().parents[1] / 'pitchiq' / 'experiments' / 'ballpush'


@pytest.fixture
def copy(tmp_path):
    """The two files in a checkout of their own, with the data folder beside it."""
    repo = tmp_path / 'repo'
    push = repo / 'pitchiq' / 'experiments' / 'ballpush'
    push.mkdir(parents=True)
    for name in ('common.py', 'tnclick.py'):
        shutil.copy2(PUSH / name, push / name)
    fit = tmp_path / 'PitchIQ-data' / 'pipeline' / 'ballfit'
    fit.mkdir(parents=True)
    videos = {t: [t] for t in ('nb1', 'pi2', 'wh2', 'co2', 'wb1')}
    (fit / 'halfvideo.json').write_text(json.dumps(videos))
    return repo, push


def values(push: Path, module: str, names: tuple[str, ...]) -> list[Path]:
    """The module's paths, imported in a process of its own from `push`."""
    code = (
        f'import sys, json; sys.path.insert(0, {str(push)!r}); import {module} as m; '
        f'print(json.dumps([getattr(m, n) for n in {names!r}]))'
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith(('BP_', 'TN_'))}
    out = subprocess.run(
        [sys.executable, '-B', '-c', code], env=env, capture_output=True, text=True, check=True
    )
    return [Path(p) for p in json.loads(out.stdout)]


def test_the_pass_outputs_and_the_data_folder_lie_by_the_code(copy):
    repo, push = copy
    data = repo.parent / 'PitchIQ-data'
    assert values(push, 'common', ('BT', 'DATA', 'OUT', 'PIPE')) == [
        repo / 'pitchiq' / 'balltrack',
        data,
        data / 'ball-push',
        data / 'pipeline',
    ]


def test_tnclick_reads_and_writes_beside_its_own_code(copy):
    repo, push = copy
    assert values(push, 'tnclick', ('MAIN', 'BP')) == [
        repo / 'pitchiq' / 'balltrack',
        repo.parent / 'PitchIQ-data' / 'ball-push',
    ]
