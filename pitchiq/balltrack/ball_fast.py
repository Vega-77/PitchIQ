"""PIQ_BALL_FAST: four shortcuts in the ball step (ball17.py), each passed on its own test
(PitchIQ-data/s4-3/balllabel).  On by default since 2026-12-27, the owner's decision: eight games level
(397 clicks right / 14 wrong against 396 / 15), West Windsor whole 101 / 2 against 104 / 2, ball step 96 min
against 126.  PIQ_BALL_FAST=0 switches them off.

  no round 2      rounds 1 and 3 only; round 3 mines its own-game rows under round 1's scores
  8 epochs        instead of 12, with their own score scale (ball17.FAST_CAL)
  card settings   channels-last, cuDNN benchmark and fused AdamW in the fits (train3.fit_net)
  straight line   a gap of 1-2 frames between slow picks gets a line, not a TAPNext track (slow)

Every reader asks on(); DEFAULT is what a run without the setting does.
"""

import math
import os

ENV = 'PIQ_BALL_FAST'
DEFAULT = '1'

LINE_GAP = 2  # missing frames, at most
LINE_SPEED = 12.0  # px a frame between the two picks, at most


def on(env=None):
    return ((os.environ if env is None else env).get(ENV) or DEFAULT) == '1'


def slow(i, j, X, Y):
    """Whether the gap between picks i and j is short and slow enough for the straight line."""
    return j - i - 1 <= LINE_GAP and math.hypot(X[j] - X[i], Y[j] - Y[i]) / (j - i) <= LINE_SPEED
