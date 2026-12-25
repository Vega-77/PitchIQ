"""The bridges' frame reader: same spans in the same order, bounded, and it never hangs."""

import contextlib
import threading
import time

import pytest

from pitchiq.balltrack.read_ahead import read_ahead

SPANS = [(10, 12), (5, 5), (100, 170), (20, 49), (20, 49), (7, 9)]


def frames(a, b):
    return list(range(a, b + 1))


def no_reader_left():
    return not any(t.name == 'read-ahead' and t.is_alive() for t in threading.enumerate())


@pytest.mark.parametrize('on', [True, False])
def test_same_spans_in_the_same_order(on):
    calls = []

    def read(a, b):
        calls.append((a, b))
        return frames(a, b)

    got = list(read_ahead(SPANS, read, budget=16, on=on))
    assert got == [frames(*s) for s in SPANS]
    assert calls == SPANS
    assert no_reader_left()


def test_off_reads_on_the_callers_thread_only_when_asked():
    calls = []

    def read(a, b):
        calls.append(threading.current_thread())
        return frames(a, b)

    it = read_ahead(SPANS, read, on=False)
    assert not calls
    next(it)
    assert calls == [threading.current_thread()]


def test_it_reads_ahead_and_no_further_than_the_budget():
    spans = [(i * 10, i * 10 + 9) for i in range(8)]
    calls = []

    def read(a, b):
        calls.append(a)
        return frames(a, b)

    with contextlib.closing(read_ahead(spans, read, budget=30)) as it:
        next(it)
        end = time.time() + 5
        while len(calls) < 4 and time.time() < end:
            time.sleep(0.005)
        time.sleep(0.05)
        assert len(calls) == 4  # the one in use and 30 frames ahead
    assert no_reader_left()


def test_a_span_longer_than_the_budget_still_comes():
    assert list(read_ahead([(0, 99), (0, 99)], frames, budget=8)) == [frames(0, 99)] * 2


@pytest.mark.parametrize('on', [True, False])
def test_an_error_in_the_reader_reaches_the_caller_after_the_good_spans(on):
    def read(a, b):
        if a == 100:
            raise AssertionError('read failed 100')
        return frames(a, b)

    got = []
    with pytest.raises((RuntimeError, AssertionError), match='read failed 100') as e:
        for x in read_ahead(SPANS, read, on=on):
            got.append(x)
    assert got == [frames(*s) for s in SPANS[:2]]
    if on:
        assert 'frames 100..170' in str(e.value)
    assert no_reader_left()


def test_an_error_in_the_caller_stops_the_reader():
    calls = []

    def read(a, b):
        calls.append(a)
        return frames(a, b)

    with pytest.raises(ValueError, match='card'):
        with contextlib.closing(read_ahead([(i, i) for i in range(1000)], read, budget=4)) as it:
            for _ in it:
                raise ValueError('card')
    assert no_reader_left()
    assert len(calls) < 10


def test_no_spans():
    assert list(read_ahead([], frames)) == []
    assert no_reader_left()
