"""flight_chain fits its chains on several processes with the same result as one, falls back
to one when commit is short, and stops with a line when a process fails or dies."""

from __future__ import annotations

import os

import numpy as np
import pytest

from pitchiq.balltrack import watched
from pitchiq.balltrack.pitch_registration import drag_flight, flight_chain, flight_model

# a camera 9.15 / R_CH m up looking along +v, pixel ~ K (u, v, 1 - z)
K = np.array([[1400.0, 960.0, 0.0], [0.0, 540.0, 1400.0], [0.0, 1.0, 0.0]])
R_CH = 9.15 / 6.0


@pytest.fixture(autouse=True)
def _units():
    flight_model.set_camera(R_CH)
    yield
    flight_model.set_camera(flight_model.R_CH0)


def track(n=240):
    tr = flight_model.Track.__new__(flight_model.Track)
    tr.A = np.array([[10.0, 0, 60], [0, 10.0, 0], [0, 0, 1]])
    tr.abs = np.arange(n)
    tr.M = np.tile(np.linalg.inv(K), (n, 1, 1))
    tr.Mi = np.tile(K, (n, 1, 1))
    tr.px = np.full((n, 2), np.nan)
    tr.has = np.zeros(n, bool)
    return tr


def chains_of(tr):
    """Three chains, their pixels drawn into the track: one flight, two flights met in the
    air (a header, so that node has to be lifted), and one flight."""
    out = []
    rng = np.random.default_rng(1)
    for a, heights in [(5, [0, 0]), (60, [0, 0.35, 0]), (150, [0, 0])]:
        nodes = [np.array([-0.8 + 1.1 * j, 4.0 + 0.4 * (j % 2), z]) for j, z in enumerate(heights)]
        flights = []
        for j, (P0, P1) in enumerate(zip(nodes, nodes[1:])):
            lo = a + 30 * j
            idx = np.arange(lo, lo + 31)
            tr.px[idx] = tr.project(idx, flight_chain.seg_pos(P0, P1, 1.0, 0.1, (idx - lo) / 30.0))
            tr.px[idx] += rng.normal(0, 1.0, (len(idx), 2))
            tr.has[idx] = True
            v = flight_chain.seg_vel(P0, P1, 1.0, 0.1, 0.0)
            th = np.array([P0[0], P0[1], v[0], v[1], 0.0, 1.0, 0.1])
            flights.append(dict(a=lo, b=lo + 30, th=th, err=1.0))
        out.append(flights)
    return out


def _die(i, free):
    os._exit(1)


def same(one, many):
    assert len(one) == len(many)
    for (c, s, free), (c2, s2, free2) in zip(one, many):
        assert c.m == c2.m and np.array_equal(c.idx, c2.idx)
        assert np.array_equal(free, free2)
        assert s.x.tobytes() == s2.x.tobytes() and s.cost == s2.cost


def test_the_fits_on_processes_are_those_of_one_process(monkeypatch):
    monkeypatch.setenv('OPENBLAS_NUM_THREADS', '7')
    tr = track()
    chains = chains_of(tr)
    one = flight_chain.fit_all(tr, chains, (40.0, 10.0), 1)
    many = flight_chain.fit_all(tr, chains, (40.0, 10.0), 3)
    assert any(free.any() for _, _, free in one)  # a node was lifted: rounds were run
    same(one, many)
    assert os.environ['OPENBLAS_NUM_THREADS'] == '7'  # the workers' setting stayed theirs


def test_fits_are_asked_for_a_round_at_a_time_and_give_the_same_chain():
    tr = track()
    cf = chains_of(tr)[1]
    c = flight_chain.Chain(tr, cf, (40.0, 10.0))
    rounds = []

    def fits(frees):
        rounds.append(len(frees))
        return [c.fit(f) for f in frees]

    a = flight_chain.fit_chain(tr, cf, (40.0, 10.0))
    b = flight_chain.fit_chain(tr, cf, (40.0, 10.0), fits)
    same([a], [b])
    assert rounds[:2] == [1, 3]


@pytest.mark.parametrize('free, procs', [(20.0, 16), (2.25, 3), (1.0, 1), (None, 16)])
def test_the_processes_follow_the_free_commit(free, procs, capsys):
    assert flight_chain.processes(16, free_commit=lambda: free) == procs
    assert f'flight chain: {procs} processes (at most 16)' in capsys.readouterr().out


def test_one_process_wanted_reads_nothing():
    assert flight_chain.processes(1, free_commit=lambda: pytest.fail('read')) == 1


def test_with_one_process_no_pool_is_made(monkeypatch):
    monkeypatch.setattr(watched, 'new', lambda *a: pytest.fail('a pool'))
    tr = track()
    assert len(flight_chain.fit_all(tr, chains_of(tr), (40.0, 10.0), 1)) == 3


def test_a_process_that_dies_stops_the_step_with_one_line(monkeypatch):
    monkeypatch.setattr(flight_chain, '_fit', _die)  # spawned workers look it up by name
    tr = track()
    with pytest.raises(SystemExit, match='STOPPED: a worker process died'):
        flight_chain.fit_all(tr, chains_of(tr), (40.0, 10.0), 2)


def test_an_error_in_a_process_is_raised_and_does_not_hang():
    tr = track()
    chains = chains_of(tr)
    del chains[1][0]['th']  # the fit of this chain raises in its process
    with pytest.raises(KeyError):
        flight_chain.fit_all(tr, chains, (40.0, 10.0), 2)


def test_a_fit_out_of_memory_is_raised_not_dropped(monkeypatch):
    def full(self, x, free):
        raise MemoryError('no commit')

    monkeypatch.setattr(flight_chain.Chain, 'residuals', full)
    tr = track()
    with pytest.raises(MemoryError):
        flight_chain.fit_all(tr, chains_of(tr), (40.0, 10.0), 1)


def _full(i, free):
    raise MemoryError('no commit')


def test_processes_out_of_memory_are_tried_once_more_as_one(monkeypatch, capsys):
    tr = track()
    chains = chains_of(tr)
    one = flight_chain.fit_all(tr, chains, (40.0, 10.0), 1)
    monkeypatch.setattr(flight_chain, '_fit', _full)  # spawned workers look it up by name
    same(one, flight_chain.fit_all(tr, chains, (40.0, 10.0), 2))
    assert 'out of memory on 2 processes, once more on one' in capsys.readouterr().out


def test_scan_rows_that_cannot_pass_the_gates_are_not_worked_out(monkeypatch):
    tr = track()
    C = {c: i for i, c in enumerate(['a', 'b', 'n', 'd_trim', 'd_apex', 'r_trim'])}
    S = np.array([[0, 30, 30, 1.0, 1.0, 20.0], [40, 70, 30, 9.0, 1.0, 20.0]])
    TH = np.tile([0.0, 4.0, 0.1, 0.1, 0.0, 1.0, 0.1], (2, 1))
    seen = []
    real = drag_flight.drag
    monkeypatch.setattr(drag_flight, 'drag', lambda th, t: seen.append(1) or real(th, t))
    assert flight_chain.on_pitch(tr, S, C, TH).tolist() == [True, False]
    assert len(seen) == 2  # the passing row's two ends only
    assert flight_chain.on_pitch(tr, S[1:], C, TH[1:]).tolist() == [False]
