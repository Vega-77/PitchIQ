"""The fits' shared rows are read once a game and come back the same in later rounds."""

import os
import sys
import types

import numpy as np

import pytest

from pitchiq.balltrack import ball17


def rows(*args):
    rows.calls += 1
    rng = np.random.default_rng(1)
    crop = rng.integers(0, 256, (6, 40, 40, 7), np.uint8)
    return {'tr00': dict(crop=crop, lab=(np.arange(3), np.float32([1, 2]))), 'args': args}, ['s']


def same(a, b):
    assert type(a) is type(b)
    if isinstance(a, np.ndarray):
        assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
    elif isinstance(a, dict):
        assert list(a) == list(b)
        [same(a[k], b[k]) for k in a]
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        [same(x, y) for x, y in zip(a, b)]
    else:
        assert a == b


def test_the_second_process_reads_what_the_first_loaded(tmp_path):
    rows.calls = 0
    p = str(tmp_path / 'r.pkl')
    a = ball17._saved(rows, p)(None, 1)
    b = ball17._saved(rows, p)(None, 1)
    assert rows.calls == 1 and len(os.listdir(tmp_path)) == 1
    same(a, b)


def test_other_arguments_are_loaded_afresh(tmp_path):
    rows.calls = 0
    p = str(tmp_path / 'r.pkl')
    a, b = ball17._saved(rows, p)(None, 1), ball17._saved(rows, p)(None, 2)
    assert rows.calls == 2 and a[0]['args'] != b[0]['args']


def test_a_write_that_fails_only_loses_the_saving(tmp_path, capsys):
    rows.calls = 0
    p = str(tmp_path / 'no such folder' / 'r.pkl')
    same(ball17._saved(rows, p)(), ball17._saved(rows, p)())
    assert rows.calls == 2 and 'not kept' in capsys.readouterr().out


def test_later_rounds_of_fit_do_not_load_again(tmp_path, monkeypatch):
    rows.calls = 0
    seen = []
    held = types.ModuleType('held')
    held.T1 = types.SimpleNamespace(base_data=rows)
    held.T2 = types.SimpleNamespace(click_rows=rows, pseudo_rows=rows)
    held.HGAMES = ['nb']

    def fit(a):
        got = held.T1.base_data(), held.T2.click_rows(None, 1), held.T2.pseudo_rows('k3', None, 1)
        seen.append((a.run, a.seed_offset, got))

    held.fit = fit
    monkeypatch.setitem(sys.modules, 'held', held)
    for r in (1, 2):
        held.T1.base_data, held.T2.click_rows, held.T2.pseudo_rows = rows, rows, rows
        ball17._fit('zz', 'zz1', str(tmp_path), str(tmp_path), 'r%ds0,r%ds10' % (r, r), '0,10')
    assert rows.calls == 3
    assert [s[:2] for s in seen] == [('r1s0', 0), ('r1s10', 10), ('r2s0', 0), ('r2s10', 10)]
    same(seen[0][2], seen[3][2])


def test_the_files_are_dropped_and_nothing_else(tmp_path):
    g = ball17.Game('zz', ['zz1'], str(tmp_path), work=str(tmp_path / 'w'))
    for n in (ball17.FIT_ROWS % 'click_rows', ball17.FIT_ROWS % 'base_data' + '.tmp', 'keep.npz'):
        open(os.path.join(g.W, n), 'w').close()
    g.drop_fit_rows()
    assert sorted(os.listdir(g.W)) == ['keep.npz', 'log.txt']


def test_a_failed_round_leaves_no_rows_behind(tmp_path, monkeypatch):
    g = ball17.Game('zz', ['zz1'], str(tmp_path), work=str(tmp_path / 'w'))
    rows = os.path.join(g.W, ball17.FIT_ROWS % 'click_rows')

    def fail(r):
        open(rows, 'w').close()
        raise RuntimeError('fit failed')

    monkeypatch.setattr(g, 'caches', lambda: None)
    monkeypatch.setattr(g, 'round', fail)
    with pytest.raises(RuntimeError, match='fit failed'):
        g.go()
    assert not os.path.exists(rows)


def test_a_file_that_cannot_be_removed(tmp_path, monkeypatch):
    g = ball17.Game('zz', ['zz1'], str(tmp_path), work=str(tmp_path / 'w'))
    open(os.path.join(g.W, ball17.FIT_ROWS % 'base_data'), 'w').close()

    def held(p):
        raise PermissionError('in use')

    monkeypatch.setattr(ball17.os, 'remove', held)
    with pytest.raises(PermissionError):
        g.drop_fit_rows()  # before the rounds: an old file must never be read
    g.drop_fit_rows(must=False)  # after them: only said
