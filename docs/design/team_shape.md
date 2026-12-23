# team_shape

`pitchiq/team_shape.py`: a figure's usual place in its team, per half, from the top-down map.
Behind `PIQ_TEAM_SHAPE=1` (off by default; with it off the report is unchanged).

## What it is for

A coach links about one figure per player per half, and one figure covers only some minutes.
What that one link can honestly give back is where the player usually stood against their own
team-mates. The page (`shared/team-shape.js`, `coach/match-shape.js`) draws one soft area per
linked player, a half at a time, with the team attacking one way and no pitch under it.

## Method (frozen from the shape test)

Per half, per figure of our team (the half report's clusters, one position per figure per
moment, seen dots only, ten samples a second):

0. Moments in a window whose team split failed are dropped.
1. A moment counts for a figure when at least 5 other outfield figures of the team are in view.
2. Two figures closer than 1.5 m count once (a second ring on one player); the player's own
   ring is left out of the centre.
3. Offset = the figure's position minus the mean of the other rings' positions, depth along the
   team's attack (the half is turned so the team attacks right, a half turn, not a mirror) and
   width across.
4. The place is the median offset over the counted moments. Usable minutes are the counted
   moments' time. Under 5 usable minutes the figure is not listed.
5. Keepers: a figure whose dots were at least half the keeper's gets no place, and no keeper
   dot is ever in a centre.
6. Band: back below -4 m, front above +4 m, middle between; no word within 1.5 m of a cut.
7. Direction: the half's attack direction must rest on evidence (both keepers seen 10 s at
   opposite ends, or the window means agreeing in 7 of 10 windows). Otherwise the half has no
   figures and says so.

The checks behind it (a second mark on two games that were not used to choose the method, and
an independent re-run) supported: the order of team-mates front to back and side to side from
5 or more tracked minutes; a soft place of about 6 m; and "mostly" back, middle or front. They
did not support: an exact spot, a formation name, left / centre / right words, the distance
between two players, a ranking, a player under 5 minutes, or one spot for a player who changed
position (a figure is a time average, so a swap shows as a point between two places). The page
therefore says none of those things.

## What the page does with it

- One area per linked player (the coach's own mapping), the soft area 6 m across.
- A player with two figures in one half: one area when the two agree within 6 m on both axes
  (weighted by minutes); otherwise left out, and the page says their two figures were in
  different places.
- Fewer than 4 placed players in a half: no picture, one sentence with how many more links would
  show it.
- Who is missing, in words: figures not linked yet, linked players followed under 5 minutes, a
  half with no known direction.
- Only the coach's own team. A report without the field gets no block.

## Not tested

A change of ends within one half (the map has one direction per half). Windows whose team
split failed (`map_stats.split_checks`) are left out of every centre, as the team figures leave
them out.
