"""topdown._steps_inside counts a path's samples exactly as `_inside` does one at a time."""

import numpy as np

from pitchiq import topdown

STEP = 10


def _one_at_a_time(polys, first, count, p0, p1, gap, margin) -> list:
    """The old way: every sample of every path through `_inside`."""
    out = []
    for i in range(len(count)):
        n = 0
        for k in range(count[i]):
            w = (int(gap[i, 0]) + k * STEP) / int(gap[i, 1])
            p = p0[i] * (1 - w) + p1[i] * w
            n += topdown._inside(polys[first[i] + k * STEP], p, margin)
        out.append(n)
    return out


def _paths(rng, frames, n):
    count = rng.integers(0, 30, n)
    first = rng.integers(0, frames - 30 * STEP, n)
    p0, p1 = rng.uniform(-20, 120, (2, n, 2))
    ahead = rng.integers(1, 40, n)
    gap = np.stack([ahead, ahead + count * STEP + rng.integers(1, 40, n)], 1)
    return first, count, p0, p1, gap


def _same(polys, paths, margin):
    first, count, p0, p1, gap = paths
    for chunk in (7, 1 << 16):
        got = topdown._steps_inside(polys, first, count, STEP, p0, p1, gap, margin, chunk)
        assert got.tolist() == _one_at_a_time(polys, first, count, p0, p1, gap, margin)


def test_pictures_of_any_shape_and_none():
    rng = np.random.default_rng(1)
    base = np.array([[0.0, 0.0], [105.0, 0.0], [80.0, 68.0], [20.0, 68.0]])
    polys = [base + rng.normal(0, 25, (4, 2)) for _ in range(400)]  # some cross themselves
    polys[::17] = [None] * len(polys[::17])
    polys[5] = polys[5] * 1e7  # a corner near the horizon lands far away
    polys[6] = np.full((4, 2), np.nan)
    polys[8] = np.repeat(polys[8][:2], 2, axis=0)  # edges of no length
    for margin in (1.5, 0.0, -2.0):
        _same(polys, _paths(rng, len(polys), 60), margin)


def test_samples_on_the_margin_itself():
    square = np.array([[0.0, 0.0], [40.0, 0.0], [40.0, 30.0], [0.0, 30.0]])
    polys = [square] * 400
    count = np.full(6, 25)
    first = np.arange(6)
    ys = [1.5, 1.5 + 1e-9, 1.5 - 1e-6, 28.5, 0.0, 30.0]  # along the margin and the edges
    p0 = np.array([[-5.0, y] for y in ys])
    p1 = np.array([[45.0, y] for y in ys])
    gap = np.tile([1, 1 + 25 * STEP], (6, 1))
    _same(polys, (first, count, p0, p1, gap), 1.5)


def test_no_samples():
    empty = np.zeros(0, int)
    got = topdown._steps_inside(
        [None], empty, empty, STEP, np.zeros((0, 2)), np.zeros((0, 2)), np.zeros((0, 2)), 1.5
    )
    assert len(got) == 0
