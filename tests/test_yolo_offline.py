"""`process_match` keeps ultralytics from looking up two internet addresses.

Importing ultralytics asks DNS for `one.one.one.one` and `dns.google` to learn whether it is
online (update checks, usage reports). Every weights file here is read from disk, so a run sets
`YOLO_OFFLINE=1` for every step it starts (`Run.env`), which the library reads before it looks.
"""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from pitchiq.cli import process_match as pm

# Counts the lookups ultralytics makes on import, and answers none of them (nothing leaves).
PROBE = """
import socket, sys
asked = []
def refuse(host, *a, **k):
    asked.append(host)
    raise OSError('no network in this probe')
socket.getaddrinfo = refuse
import ultralytics.utils as U
print(sorted(set(asked)), U.ONLINE)
"""


def run_a():
    return pm.Run(SimpleNamespace(game='zz', video=Path('v.mp4'), lines='white'))


def test_every_step_a_run_starts_is_told_to_stay_offline():
    assert run_a().env['YOLO_OFFLINE'] == '1'
    assert run_a().env['PIQ_VIDEO'] == 'v.mp4'  # the rest of the environment is as it was


@pytest.mark.skipif(importlib.util.find_spec('ultralytics') is None, reason='no ultralytics')
def test_the_library_makes_no_lookup_with_it_and_two_without():
    def lookups(env):
        out = subprocess.run(
            [sys.executable, '-I', '-c', PROBE],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        return out.strip().splitlines()[-1]

    base = {k: v for k, v in os.environ.items() if k != 'YOLO_OFFLINE'}
    assert lookups(base) == "['dns.google', 'one.one.one.one'] False"  # asked, and refused here
    assert lookups(run_a().env) == '[] False'  # not asked at all
