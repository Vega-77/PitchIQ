"""Small helpers shared by more than one module, with no pipeline knowledge."""

from __future__ import annotations

import numpy as np

FLOAT32_EXACT_MAX = 1 << 24  # float32 holds every whole number up to here and skips some above


def round_or_none(value, places: int) -> float | None:
    """`value` as a plain float rounded to `places`, or None when it is None.

    No default for `places` on purpose: the four copies this replaced each had a
    different one (1, 2, 3 and none), so every caller says which it means.
    """
    return None if value is None else round(float(value), places)


def check_float32_ids(ids, what: str = 'track id') -> None:
    """Stop when a whole number cannot be held exactly in a float32 array.

    `ids`: any integers (the stats' track ids). The frame rows keep the id in a float32 column,
    which rounds above `FLOAT32_EXACT_MAX`; two ids could then become one number and two tracks
    one player, with no error. Raises `ValueError` naming the first number that does not survive."""
    ids = np.asarray(ids)
    if not ids.size:
        return
    ids = ids.astype(np.int64)
    bad = (ids < 0) | (ids.astype(np.float32).astype(np.int64) != ids)
    if bad.any():
        raise ValueError(
            f'{what} {int(ids[bad][0])} cannot be held exactly in a float32 frame row (exact only '
            f'from 0 to {FLOAT32_EXACT_MAX}); it would be rounded and could merge two tracks. '
            f'Number the tracks smaller.'
        )
