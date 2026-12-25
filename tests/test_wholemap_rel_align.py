"""On a dark half the map names the windows' teams by lightness against the grass
(PIQ_MAP_REL_ALIGN forces it on or off)."""

import numpy as np
import pytest

from pitchiq.experiments import wholemap

# pi2 (a night game, white against dark), its first eight 3-minute windows: the median shirt
# Lab (OpenCV scale) of each raw team as the map saved it, and the median lightness against
# the grass beside the player. Windows 3-6 are the ones whose kits both read near-white.
KIT = np.array(
    [
        [[82, 126, 131], [60.5, 129, 133]],
        [[71.5, 125, 130], [57, 128, 133]],
        [[71, 124, 132], [35, 126, 133]],
        [[69, 129, 134], [71, 124, 131]],
        [[63.5, 124, 131], [66, 129, 135]],
        [[70, 129, 138], [65, 127, 130]],
        [[71.5, 129, 139], [56, 126, 131]],
        [[58, 124, 128], [42, 127, 133]],
    ]
)
REL = np.array(
    [[-3, -33], [10, -32], [11, -28], [-26, -2.5], [14, -24], [-24, -6], [-18, -8], [26, -15]]
)
SIDE = np.full((8, 2), np.nan)
# which windows' team_a is the darker kit (so the half's team_a, the white one, is raw team_b)
DARK_A = [False, False, False, True, False, True, True, False]


def test_the_switch_forces_on_or_off_and_is_otherwise_automatic(monkeypatch):
    for value, want in (('1', '1'), ('0', '0'), ('', 'auto'), ('auto', 'auto')):
        monkeypatch.setenv('PIQ_MAP_REL_ALIGN', value)
        assert wholemap.rel_setting() == want
    monkeypatch.delenv('PIQ_MAP_REL_ALIGN')
    assert wholemap.rel_setting() == 'auto' and wholemap.rel_align()
    monkeypatch.setenv('PIQ_MAP_REL_ALIGN', '0')
    assert not wholemap.rel_align()


def test_the_colour_distance_alone_flips_a_window_whose_two_kits_both_read_white():
    swap, _ = wholemap.align(KIT, SIDE)
    # window 4 (kits 63.5 and 66 in L) is swapped though its team_a is the lighter kit
    assert swap[4] and not DARK_A[4]
    # windows 5 and 6 are left alone though their team_a is the darker one
    assert not swap[5] and not swap[6]


def test_lightness_against_the_grass_names_every_window_by_its_lighter_kit():
    swap, _ = wholemap.align(KIT, SIDE, REL)
    assert swap.tolist() == DARK_A


def test_no_rel_is_the_old_rule_exactly():
    assert wholemap.align(KIT, SIDE, None)[0].tolist() == wholemap.align(KIT, SIDE)[0].tolist()
    assert all(
        np.array_equal(a, b)
        for a, b in zip(wholemap.align(KIT, SIDE), wholemap.align(KIT, SIDE, None))
    )


def test_a_window_with_nearly_equal_lightness_keeps_the_colour_rule():
    rel = REL.copy()
    rel[6] = [-9, -8]  # a gap of 1, under REL_GAP_MIN
    plain, _ = wholemap.align(KIT, SIDE)
    swap, _ = wholemap.align(KIT, SIDE, rel)
    assert swap[6] == plain[6]
    assert swap[5] and not swap[4]  # the trusted windows are still set by lightness


def test_a_window_with_no_lightness_keeps_the_colour_rule():
    rel = REL.copy()
    rel[4] = np.nan
    plain, _ = wholemap.align(KIT, SIDE)
    assert wholemap.align(KIT, SIDE, rel)[0][4] == plain[4]


def test_the_first_trusted_window_names_the_teams_whichever_kit_it_calls_team_a():
    # the order is the first window's own: reading every lightness the other way round names the
    # teams the other way round everywhere, and the first window is still never swapped
    swap, _ = wholemap.align(KIT, SIDE, -REL)
    assert not swap[0]
    assert swap.tolist() == DARK_A


def _parts(extra):
    parts = []
    for w in range(2):
        cols = dict(
            f=np.arange(3, dtype=np.int32) + 10 * w,
            trk=np.array([1, 1, 2], np.int32),
            x=np.zeros(3, np.float32),
            y=np.zeros(3, np.float32),
            seen=np.ones(3, bool),
            alpha=np.ones(3, np.float16),
            team=np.array([0, 1, 2], np.int8),
            role=np.zeros(3, np.int8),
            slot=np.zeros(3, np.int16),
        )
        part = (10 * w, 10 * w + 10, cols, KIT[w], SIDE[w], np.array([1, 1]), (0.0, 0.0))
        parts.append(part + ((REL[w],) if extra else ()))
    return parts


def _write(monkeypatch, tmp_path, name, extra):
    monkeypatch.setattr(wholemap, '_pitch_size', lambda tag: (105.0, 68.0))
    return wholemap._write(
        'zz1', _parts(extra), 0, 20, 30.0, 0, 20, 0.0, out=tmp_path / name, atomic=True
    )


def test_off_the_table_is_the_same_file_whatever_the_windows_carry(monkeypatch, tmp_path):
    monkeypatch.setenv('PIQ_MAP_REL_ALIGN', '0')
    a = _write(monkeypatch, tmp_path, 'a', extra=False)
    b = _write(monkeypatch, tmp_path, 'b', extra=True)
    with np.load(a) as za, np.load(b) as zb:
        assert sorted(za.files) == sorted(zb.files)
        assert 'kit_rel' not in za.files
        for k in za.files:
            assert np.array_equal(za[k], zb[k], equal_nan=za[k].dtype.kind == 'f'), k


def test_on_the_table_keeps_the_lightness_it_named_the_windows_by(monkeypatch, tmp_path):
    monkeypatch.setenv('PIQ_MAP_REL_ALIGN', '1')
    path = _write(monkeypatch, tmp_path, 'c', extra=True)
    with np.load(path) as z:
        assert np.array_equal(z['kit_rel'], REL[:2])


@pytest.mark.parametrize('on', [False, True])
def test_a_window_result_stays_a_seven_tuple_unless_the_switch_is_on(on):
    # _show reads the first seven fields only, so the eighth (rel) never reaches a caller that
    # does not know it
    r = (0, 10, {}, KIT[0], SIDE[0], np.array([1, 1]), (1.0, 2.0)) + ((REL[0],) if on else ())
    wholemap._show(r, 0.0)


def _eight(monkeypatch, tmp_path, name, share):
    """The eight pi2 windows written with a half seen to be `share` dark."""
    monkeypatch.setattr(wholemap, '_pitch_size', lambda tag: (105.0, 68.0))
    monkeypatch.setattr(wholemap, 'video_of', lambda tag: 'v.mp4')
    monkeypatch.setattr(wholemap, 'dark_share', lambda v, f0, f1: share)
    parts = []
    for w in range(8):
        p = _parts(False)[0]
        parts.append((10 * w, 10 * w + 10, p[2], KIT[w], SIDE[w], p[5], p[6], REL[w]))
    path = wholemap._write('zz1', parts, 0, 80, 30.0, 0, 80, 0.0, out=tmp_path / name, atomic=True)
    with np.load(path) as z:
        return z['swap'].tolist(), 'kit_rel' in z.files


OLD = wholemap.align(KIT, SIDE)[0].tolist()


@pytest.mark.parametrize(
    'setting, share, on',
    [
        (None, 0.47, True),  # night or low sun
        (None, 0.06, False),  # day
        (None, None, False),  # video not read: unsure keeps the old names
        ('1', 0.01, True),
        ('0', 0.47, False),
    ],
)
def test_which_halves_are_named_by_the_grass(monkeypatch, tmp_path, setting, share, on):
    monkeypatch.delenv('PIQ_MAP_REL_ALIGN', raising=False)
    if setting:
        monkeypatch.setenv('PIQ_MAP_REL_ALIGN', setting)
    assert _eight(monkeypatch, tmp_path, 'm', share) == (DARK_A if on else OLD, on)


@pytest.mark.parametrize('value, dark', [(20, True), (150, False)])
def test_the_share_of_dark_pixels_is_read_from_the_video(tmp_path, value, dark):
    import cv2

    path = str(tmp_path / 'v.avi')
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'MJPG'), 30, (64, 36))
    for _ in range(60):
        out.write(np.full((36, 64, 3), value, np.uint8))
    out.release()
    assert (wholemap.dark_share(path, 0, 60) >= wholemap.DARK_MIN) is dark
    assert wholemap.dark_share(str(tmp_path / 'none.avi'), 0, 60) is None
