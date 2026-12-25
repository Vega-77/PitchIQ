"""A backward bridge track stops only when every gap using it is decided, and decides the same."""

import numpy as np
import pytest

from pitchiq.balltrack import ball17

ANC, AGR = 20.0, 24.0


def rule(f, g, start, end):
    """tnclick.py score's test of one gap: forward f, backward g (from the far end), both picks."""
    if np.hypot(*(g[-1] - start)) > ANC or np.hypot(*(f[-1] - end)) > ANC:
        return False
    return not np.hypot(*(f[1:-1] - g[::-1][1:-1]).T).max() > AGR


def run(full, forwards):
    """_track on a stored track, stepping through it."""
    return ball17._track(lambda s: full[s], len(full), forwards, AGR)


def line(n, off=()):
    """A forward track along x over n frames and the matching full backward one, moved where off says."""
    f = np.stack([np.arange(n) * 3.0, np.full(n, 100.0)], 1)
    g = f[::-1].copy()
    for s, d in off:
        g[s, 1] += d
    return f, g


def test_it_stops_at_the_first_inner_frame_too_far_and_pads_far():
    f, g = line(10, [(3, 30), (4, 1)])
    xy, steps = run(g, [f])
    assert steps == 4
    assert np.array_equal(xy[:4], g[:4])
    assert (xy[4:] == ball17.FAR).all() and not np.isnan(xy).any()
    assert not rule(f, xy, f[0], f[-1])


def test_the_padding_alone_rejects():
    f, g = line(5)
    g[1:] = ball17.FAR
    assert not rule(f, g, f[0], f[-1])


@pytest.mark.parametrize('s, d', [(0, 30), (9, 30), (4, 24.0)])
def test_the_ends_and_exactly_24_px_do_not_stop_it(s, d):
    f, g = line(10, [(s, d)])
    xy, steps = run(g, [f])
    assert steps == 10
    assert xy.tobytes() == g.tobytes() and xy.dtype == g.dtype


def test_it_runs_on_while_any_gap_using_it_is_open():
    long_f, g = line(20)
    short_f = long_f[11:].copy()  # a shorter gap ending at the same pick
    short_f[4, 1] += 40  # that one disagrees 4 frames from the end
    xy, steps = run(g, [short_f, long_f])
    assert steps == 20 and np.array_equal(xy, g)
    long_f[18, 1] += 40  # the longer one fails 1 frame in, the shorter needs all its frames
    short_f = long_f[11:].copy()
    short_f[-2, 1] = 100.0
    xy, steps = run(g, [long_f, short_f])
    assert steps == len(short_f) and np.array_equal(xy[:steps], g[:steps])
    assert rule(short_f, xy[: len(short_f)], short_f[0], short_f[-1])


def test_random_tracks_decide_as_the_full_ones():
    rng = np.random.default_rng(3)
    cut = accepted = 0
    for _ in range(400):
        lengths = rng.integers(3, 30, rng.integers(1, 4))
        n = int(lengths.max())
        g = np.cumsum(rng.normal(0, rng.choice([2, 6, 12]), (n, 2)), 0)
        fs = [g[:m][::-1] + rng.normal(0, rng.choice([3, 11]), (m, 2)) for m in lengths]
        xy, steps = run(g, fs)
        cut += steps < n
        for f in fs:
            m = len(f)
            start, end = f[0], f[-1]
            want = rule(f, g[:m], start, end)
            assert rule(f, xy[:m], start, end) == want
            if want:
                accepted += 1
                assert xy[:m].tobytes() == g[:m].tobytes()
    assert cut > 50 and accepted > 50


def test_a_forward_track_runs_its_whole_length():
    _, g = line(7)
    xy, steps = run(g, ())
    assert steps == 7 and np.array_equal(xy, g)
