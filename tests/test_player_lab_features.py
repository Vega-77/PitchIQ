"""player_lab.features(): the half's features are written without holding them whole.

A stand-in extractor (no GPU, no video) makes each piece's rows from the box alone, so the old
way (one big array, np.savez_compressed) and the new one can be compared row for row."""

import tracemalloc
import zipfile

import numpy as np
import pytest

from pitchiq.experiments import player_lab as pl

CHUNK = 100  # frames a piece


class FakeExtractor(pl.Extractor):  # the real feat_part, without the video and the detector
    def __init__(self):
        pass

    def _features_for(self, det, a, b):
        feat = np.zeros((len(det), 1024), np.float16)
        for k in range(len(det)):  # a pure function of the row's frame and box
            rng = np.random.default_rng(int(det.frame[k]) * 100003 + int(det.box[k][0]))
            feat[k] = rng.standard_normal(1024).astype(np.float16)
        return feat


def make_dets(path, frames, per_frame, h=1000):
    frame = np.repeat(np.arange(frames), per_frame)
    k = np.tile(np.arange(per_frame), frames)
    x = (k * 40 + 5).astype(float)  # side by side, none inside another
    box = np.c_[x, np.full(len(k), 100.0), x + 20, np.full(len(k), 160.0)]
    np.savez(
        path,
        frame=frame,
        box=box,
        conf=np.full(len(k), 0.9),
        desc=np.zeros((len(k), 4)),
        h=h,
    )


@pytest.fixture
def lab(tmp_path, monkeypatch):
    monkeypatch.setattr(pl, 'PLAB', tmp_path)
    monkeypatch.setattr(pl, 'CHUNK', CHUNK)
    monkeypatch.setattr(pl, 'Extractor', FakeExtractor)
    (tmp_path / 'out').mkdir()
    return tmp_path


def old_features(tag):
    """What features() did before: every row in memory, then np.savez_compressed."""
    z = np.load(pl._paths(tag)['dets'])
    det = pl.drop_contained(
        pl.drop_clipped(
            pl.Detections(
                frame=z['frame'],
                box=z['box'],
                conf=z['conf'],
                team=np.full(len(z['frame']), -1),
                desc=z['desc'],
            ),
            int(z['h']),
        )
    )
    ex, out = FakeExtractor(), np.zeros((len(det), 1024), np.float16)
    for a, b in pl._chunks(int(det.frame.min()), int(det.frame.max())):
        rows = np.flatnonzero((det.frame >= a) & (det.frame <= b))
        sub = pl.Detections(
            frame=det.frame[rows],
            box=det.box[rows],
            conf=det.conf[rows],
            team=det.team[rows],
            desc=det.desc[rows],
        )
        with np.load(ex.feat_part(tag, a, b, rows, sub)) as p:
            out[rows] = p['feat']
    return out


def test_same_rows_order_and_values_as_the_old_way(lab, monkeypatch):
    make_dets(lab / 'out' / 'zz1_dets.npz', frames=450, per_frame=6)
    want = old_features('zz1')
    # a few pieces' rows per write, so more than one write happens
    monkeypatch.setattr(pl, 'FEATURE_ROWS_PER_WRITE', 700)
    pl.features('zz1')
    path = pl._paths('zz1')['feat']
    with np.load(path) as z:
        assert sorted(z.files) == ['feat', 'layer']
        assert z['feat'].dtype == np.float16 and z['feat'].shape == want.shape
        assert z['feat'].tobytes() == want.tobytes()
        assert int(z['layer']) == pl.FEATURE_LAYER
    with zipfile.ZipFile(path) as zf:  # deflating cost minutes a half and saved a tenth
        assert {i.compress_type for i in zf.infolist()} == {zipfile.ZIP_STORED}
    # nothing else is left beside the file: no raw copy, no temporary name, no pieces
    assert sorted(p.name for p in (lab / 'out').iterdir() if p.is_file()) == [
        'zz1_dets.npz',
        'zz1_feat.npz',
    ]
    assert not any((lab / 'out' / 'parts').iterdir())


def _kinds(path):
    with zipfile.ZipFile(path) as zf:
        return {i.compress_type for i in zf.infolist()}


def test_a_resumed_run_takes_deflated_and_stored_pieces(lab, monkeypatch):
    """A run stopped under the old code left deflated pieces; the rest are made stored."""
    make_dets(lab / 'out' / 'zz9_dets.npz', frames=450, per_frame=6)
    want = old_features('zz9')  # leaves all five pieces, stored
    parts = sorted((lab / 'out' / 'parts').glob('zz9*'))
    assert len(parts) == 5 and all(_kinds(p) == {zipfile.ZIP_STORED} for p in parts)
    for p in parts[:2]:  # as the old code wrote them
        with np.load(p) as z:
            np.savez_compressed(p, rows=z['rows'], feat=z['feat'])
        assert _kinds(p) == {zipfile.ZIP_DEFLATED}
    for p in parts[3:]:  # not reached before the stop
        p.unlink()
    made = []
    real = FakeExtractor._features_for

    def counted(self, det, a, b):
        made.append(a)
        return real(self, det, a, b)

    monkeypatch.setattr(FakeExtractor, '_features_for', counted)
    pl.features('zz9')
    assert made == [300, 400]  # the three pieces on disk were reused
    with np.load(pl._paths('zz9')['feat']) as z:
        assert z['feat'].dtype == np.float16 and z['feat'].shape == want.shape
        assert z['feat'].tobytes() == want.tobytes()


def test_an_old_format_folder_still_loads(lab):
    """A finished folder with only a `_feat.npz` made by np.savez_compressed: feature_cache
    unpacks it and the same rows come back."""
    arr = np.random.default_rng(1).standard_normal((50, 1024)).astype(np.float16)
    np.savez_compressed(pl._paths('zz2')['feat'], feat=arr, layer=pl.FEATURE_LAYER)
    raw = pl.feature_cache('zz2')
    assert raw == pl.feature_map_path('zz2')
    assert np.load(raw, mmap_mode='r').tobytes() == arr.tobytes()
    # and one written the new way gives the same through the same reader
    pl._store_features(raw, lab / 'out' / 'again.npz', pl.FEATURE_LAYER)
    with np.load(lab / 'out' / 'again.npz') as z:
        assert z['feat'].tobytes() == arr.tobytes()


def test_an_interrupted_write_is_not_finished(lab, monkeypatch):
    make_dets(lab / 'out' / 'zz3_dets.npz', frames=450, per_frame=3)
    path = pl._paths('zz3')['feat']

    def die(*a, **k):
        raise RuntimeError('power cut')

    # stopped while the pieces are made (third piece)
    calls = []
    real = FakeExtractor.feat_part

    def third_dies(self, *a):
        calls.append(1)
        if len(calls) == 3:
            die()
        return real(self, *a)

    monkeypatch.setattr(FakeExtractor, 'feat_part', third_dies)
    with pytest.raises(RuntimeError):
        pl.features('zz3')
    assert not path.exists() and not list((lab / 'out').glob('*.part*'))
    monkeypatch.setattr(FakeExtractor, 'feat_part', real)

    # stopped while the file is being written
    monkeypatch.setattr(
        pl, '_store_features', lambda raw, dest, layer: (dest.write_bytes(b'PK half'), die())
    )
    with pytest.raises(RuntimeError):
        pl.features('zz3')
    assert not path.exists() and not list((lab / 'out').glob('*.part*'))
    monkeypatch.undo()

    # the rerun resumes from the finished pieces and finishes
    monkeypatch.setattr(pl, 'PLAB', lab)
    monkeypatch.setattr(pl, 'CHUNK', CHUNK)
    monkeypatch.setattr(pl, 'Extractor', FakeExtractor)
    pl.features('zz3')
    assert np.load(path)['feat'].shape == (450 * 3, 1024)


def _peak(lab, tag, frames):
    make_dets(lab / 'out' / f'{tag}_dets.npz', frames=frames, per_frame=5)
    tracemalloc.start()
    pl.features(tag)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return peak


def test_memory_stays_flat_when_the_rows_double(lab):
    small = _peak(lab, 'zz4', 2000)  # 10 k rows, 20 MB of features
    big = _peak(lab, 'zz5', 4000)  # 20 k rows, 40 MB
    whole_array_growth = (4000 - 2000) * 5 * 1024 * 2
    assert big - small < 0.25 * whole_array_growth, (small, big)


def _old_unpack(npz, dest):
    np.save(dest, np.load(npz)['feat'])


def test_unpack_gives_the_bytes_np_save_would_for_old_and_new_files(lab):
    arr = np.random.default_rng(2).standard_normal((3000, 1024)).astype(np.float16)
    old = pl._paths('zz6')['feat']
    np.savez_compressed(old, feat=arr, layer=pl.FEATURE_LAYER)  # an old file
    new = lab / 'out' / 'new.npz'
    raw = lab / 'out' / 'raw.npy'
    np.save(raw, arr)
    pl._store_features(raw, new, pl.FEATURE_LAYER)  # one written by features()
    for k, npz in enumerate((old, new)):
        want = lab / 'out' / f'want{k}.npy'
        _old_unpack(npz, want)
        got = lab / 'out' / f'got{k}.npy'
        assert pl._copy_member(npz, 'feat.npy', got, piece=5000)  # many small blocks
        assert got.read_bytes() == want.read_bytes()
    assert pl.feature_cache('zz6') == pl.feature_map_path('zz6')
    assert pl.feature_map_path('zz6').read_bytes() == (lab / 'out' / 'want0.npy').read_bytes()
    assert not list((lab / 'out').glob('*.part*'))


@pytest.mark.parametrize('stored', [True, False])
def test_a_damaged_npz_leaves_no_npy(lab, stored):
    arr = np.random.default_rng(3).standard_normal((3000, 1024)).astype(np.float16)
    good = lab / 'out' / 'good.npz'
    if stored:  # as features() writes it; else as older runs did
        np.save(lab / 'out' / 'src.npy', arr)
        pl._store_features(lab / 'out' / 'src.npy', good, pl.FEATURE_LAYER)
    else:
        np.savez_compressed(good, feat=arr, layer=pl.FEATURE_LAYER)
    data = good.read_bytes()
    path, raw = pl._paths('zz7')['feat'], pl.feature_map_path('zz7')
    cut = data[: len(data) // 2]  # cut off: no directory at the end
    flipped = bytearray(data)  # a byte changed inside the data: the checksum fails
    flipped[len(data) // 3] ^= 0xFF
    for bad in (cut, bytes(flipped)):
        path.write_bytes(bad)
        with pytest.raises(Exception):
            pl.feature_cache('zz7')
        assert not raw.exists() and not list((lab / 'out').glob('*.part*'))


def test_unpack_memory_stays_flat_when_the_rows_double(lab):
    def peak(rows):
        arr = np.random.default_rng(4).standard_normal((rows, 1024)).astype(np.float16)
        path = pl._paths('zz8')['feat']
        np.savez_compressed(path, feat=arr, layer=pl.FEATURE_LAYER)
        pl.feature_map_path('zz8').unlink(missing_ok=True)
        del arr
        tracemalloc.start()
        pl.feature_cache('zz8')
        p = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        return p

    small, big = peak(30000), peak(60000)  # both longer than one 16 MB block
    assert big - small < 0.25 * (30000 * 2048), (small, big)
