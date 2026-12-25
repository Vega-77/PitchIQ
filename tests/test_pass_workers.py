"""preflight.pass_workers: a pass run in its usual place takes fewer detector processes when
commit is short, so that about 1.3 GB stays free at its lowest."""

from __future__ import annotations

import pytest

from pitchiq.cli import preflight


@pytest.mark.parametrize(
    'free, procs',
    [
        (30.0, 12),
        (23.6, 12),  # the 24 Dec run's ww2 pass (timing24/ww): nothing may change
        (23.3, 12),  # and its commit free at the start of the run
        (22.6, 12),
        (22.5, 11),
        (21.8, 11),  # the 25 Dec run's ww2 pass, which fell to 0.51
        (18.0, 6),
        (8.0, 5),  # never under preflight.LEAN_MIN_WORKERS
    ],
)
def test_the_detector_processes_for_the_commit_free(free, procs):
    n, why = preflight.pass_workers(12, free_commit=lambda: free)
    assert n == procs
    assert (why is None) == (procs == 12)


def test_the_25_december_pass_would_have_kept_1_gb_free():
    n, _ = preflight.pass_workers(12, free_commit=lambda: 21.77)
    assert 0.51 + (12 - n) * preflight.WORKER_COMMIT_GB >= preflight.PASS_KEEP_GB


def test_the_line_says_the_figures():
    _, why = preflight.pass_workers(12, free_commit=lambda: 21.8)
    assert why == (
        '11 detector processes, not 12: 21.8 GB of commit free, 22.6 GB wanted so that '
        'about 1.3 GB stays free'
    )


def test_no_reading_of_free_commit_changes_nothing():
    assert preflight.pass_workers(12, free_commit=lambda: None) == (12, None)


@pytest.mark.parametrize('full, free, procs', [(8, 20.0, 8), (8, 17.0, 5), (3, 8.0, 3)])
def test_a_smaller_setting_needs_less_room_and_is_never_raised(full, free, procs):
    assert preflight.pass_workers(full, free_commit=lambda: free)[0] == procs


def test_a_larger_setting_is_left_alone_with_room():
    assert preflight.pass_workers(16, free_commit=lambda: 40.0) == (16, None)
