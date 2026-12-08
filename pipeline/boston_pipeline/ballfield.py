"""The playing surface of a ballpark beyond the diamond: bullpens, dugouts and on-deck circles (see extras.py for the hooks).

`sports.py` draws a diamond; this module draws what stands round it, from the map and from files in fixes/:

* Bullpens: a pitch with `description=bullpen` (Fenway Park's two, behind the right-field wall) is a strip of grass with a
  dirt pad at each end. Each pad is 6.5 m long (the photographs show 5 to 7 m) and as wide as the strip less 0.3 m. One pad has
  a pitcher's mound (a lighter dirt disc 2 m in radius with a white rubber), the other a home plate facing it. Which end is
  which is the tag `bullpen:mound` (a compass point, N, S, E or W: the end that has the mound; S if absent) and is generic: no
  photograph shows it. Flat paint in the `markings` layer, like the diamond's dirt, so a walker passes over it.
* Dugouts: a point tagged `baseball=dugout` with `direction` (the way it faces, toward the field), `length` (along the front)
  and optionally `depth` (4.5 m) and `height` (the roof's top above the field: 0.9 m, measured in the USGS lidar of 2021 at
  both of Fenway Park's). Drawn as a low roof, a dark open front, a bench and a rail (about 130 triangles). The shape is
  the generic kind of thing, not a survey of either dugout.
* On-deck circles: a point tagged `baseball=on_deck_circle` (`diameter`, 3.8 m by default): a dirt disc, flat paint.

The dirt and paint go through extras.py's `paint` hook: `sports.plan` adds them to the pitches' own paint, which
`tiles.add_sports_marks` draws.
"""

from __future__ import annotations

import numpy as np
from shapely.geometry import Point, Polygon

from .features import parse_length
from .furniture import _frame, cuboid
from .mesh import colour_bytes

PAD_LENGTH = 6.5  # a bullpen's dirt pad along the strip (metres; MassGIS 2023 and NAIP 2023 show 5 to 7)
PAD_MARGIN = 0.15  # the pad stops this far from the strip's long edges
MOUND_RADIUS = 2.0
MOUND_DIRT = "#b09a76"  # a little lighter than the pad, so the mound reads as a mound from above
MOUND_LIFT = 0.05
RUBBER = (0.61, 0.15)  # pitching rubber, metres (a standard dimension)
ON_DECK_DIAMETER = 3.8  # the dirt patches beside home plate measure 3.75 to 4 m in the MassGIS photograph of 2023

DUGOUT_ROOF_TOP = 0.9  # above the field, measured in the USGS lidar of 2021 on both dugouts
DUGOUT_DEPTH = 4.5
DUGOUT_ROOF = "#4d5a52"  # dark green-grey, as the roofs look in the aerial photographs
DUGOUT_DARK = "#17191a"
DUGOUT_BENCH = "#b59868"
DUGOUT_RAIL = "#d8d8d2"
DUGOUT_WALL = "#7a756c"

COMPASS = {"N": (0.0, 1.0), "S": (0.0, -1.0), "E": (1.0, 0.0), "W": (-1.0, 0.0)}


# --- Objects ----------------------------------------------------------------------------------------------------------
def _dugout(p, x, y, d, o) -> None:
    """A dugout: (x, y) is the middle of its front edge, it faces `d` (toward the field) and runs back `depth` metres. A low flat
    roof with a lip, a dark open front under it, a dark floor and back wall, a bench along the back and a rail on posts a
    little in front of the roof's edge (the generic things a dugout has; the dimensions are tags, the rest is not measured)."""
    tags = o.tags or {}
    length = min(max(o.size if o.size is not None else 15.0, 4.0), 40.0)
    depth = min(max(parse_length(tags.get("depth")) or DUGOUT_DEPTH, 2.0), 9.0)
    top = o.tall(DUGOUT_ROOF_TOP, 0.4, 3.0)
    W = _frame(x, y, d)
    half = length / 2
    roof, dark, wood, rail, wall = (colour_bytes(c) for c in (DUGOUT_ROOF, DUGOUT_DARK, DUGOUT_BENCH, DUGOUT_RAIL, DUGOUT_WALL))
    slab = 0.18
    cuboid(p, roof, W, -half, half, -depth, 0.12, top - slab, top, "tfrlRb")  # the roof, with a lip toward the field
    cuboid(p, wall, W, -half, half, -depth, -depth + 0.1, 0.0, top - slab, "f")  # the back wall
    cuboid(p, wall, W, -half, -half + 0.1, -depth, 0.0, 0.0, top - slab, "R")  # the two ends
    cuboid(p, wall, W, half - 0.1, half, -depth, 0.0, 0.0, top - slab, "l")
    cuboid(p, dark, W, -half, half, -depth, 0.0, 0.02, 0.02, "t")  # the floor
    cuboid(p, dark, W, -half, half, 0.0, 0.0, 0.0, top - slab, "f")  # the dark open front
    seat = min(length - 1.0, length * 0.9)
    cuboid(p, wood, W, -seat / 2, seat / 2, -depth + 0.15, -depth + 0.65, 0.0, 0.4, "tf")  # the bench along the back wall
    posts = max(2, int(length / 3.0) + 1)
    for k in range(posts):
        u = -half + 0.2 + k * (length - 0.4) / (posts - 1)
        cuboid(p, rail, W, u - 0.025, u + 0.025, 0.28, 0.33, 0.0, top + 0.12, "tfrlR")
    cuboid(p, rail, W, -half + 0.2, half - 0.2, 0.28, 0.33, top + 0.08, top + 0.12, "tfrlR")  # the top rail


def _no_shape(p, x, y, d, o) -> None:
    """An on-deck circle is paint (added to the sports plan), not an object: the point only carries the position."""


SHAPES = {"dugout": _dugout, "on_deck_circle": _no_shape}


def interpret(tags: dict) -> tuple | None:
    """`features._object`'s hook: a point tagged `baseball=dugout` or `baseball=on_deck_circle`."""
    kind = tags.get("baseball")
    if kind == "dugout":
        return "dugout", None, parse_length(tags.get("length"))
    if kind == "on_deck_circle":
        return "on_deck_circle", None, parse_length(tags.get("diameter"))
    return None


# --- Paint ------------------------------------------------------------------------------------------------------------
def _disc(x: float, y: float, r: float, quad: int = 8) -> Polygon:
    return Point(x, y).buffer(r, quad_segs=quad)


def bullpen_paint(polygon: Polygon, tags: dict) -> list[tuple[Polygon, str, float]]:
    """(polygon, colour, lift) paint for one bullpen: a pad at each end of the strip, a mound and rubber on one, a plate on the
    other. `polygon` is the strip (its long axis runs from pad to pad)."""
    from .sports import BASE_LIFT, DIRT, DIRT_LIFT, LINE_COLOUR, _rect_of

    (cx, cy), ux, uy, length, width = _rect_of(polygon)
    if length < 2 * PAD_LENGTH * 0.8 or width < 2.5:
        return []
    wanted = COMPASS.get(str(tags.get("bullpen:mound", "S")).strip().upper()[:1], COMPASS["S"])
    along = np.array([ux, uy])
    side = np.array([-uy, ux])
    toward_mound = along if float(along @ np.array(wanted)) >= 0 else -along  # from the plate's pad to the mound's
    centre = np.array([cx, cy])
    pad = min(PAD_LENGTH, 0.4 * length)
    half_w = width / 2 - PAD_MARGIN
    out: list[tuple[Polygon, str, float]] = []
    pads = {}
    for sign, name in ((1, "mound"), (-1, "plate")):
        end = centre + sign * toward_mound * length / 2
        mid = end - sign * toward_mound * pad / 2
        pads[name] = mid
        corners = [mid + a * toward_mound * pad / 2 + b * side * half_w for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        shape = Polygon(corners).intersection(polygon.buffer(0.2))
        if not shape.is_empty:
            out.append((shape, DIRT, DIRT_LIFT))
    m = pads["mound"]
    r = min(MOUND_RADIUS, half_w - 0.2, pad / 2 - 0.2)
    out.append((_disc(m[0], m[1], r, 8), MOUND_DIRT, MOUND_LIFT))
    ru, rw = RUBBER
    out.append((Polygon([m + a * toward_mound * rw / 2 + b * side * ru / 2 for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]), LINE_COLOUR, BASE_LIFT))
    h = pads["plate"]
    # Home plate: the point is the catcher's side (away from the mound), the flat edge faces the mound: 43 cm wide, 21.6 cm square sides.
    toward = toward_mound
    tip = h - toward * 0.216
    plate = [tip, tip + toward * 0.216 + side * 0.216, tip + toward * 0.432 + side * 0.216, tip + toward * 0.432 - side * 0.216, tip + toward * 0.216 - side * 0.216]
    out.append((Polygon([tuple(q) for q in plate]), LINE_COLOUR, BASE_LIFT))
    return out


def _is_bullpen(area) -> bool:
    return area.tags.get("description") == "bullpen" and area.tags.get("leisure") == "pitch"


def paint(scene) -> list[tuple[Polygon, str, float]]:
    """extras.py's hook: everything this module paints on the ground of a scene, the bullpens and the on-deck circles."""
    if not hasattr(scene, "areas"):  # extras.py's own tests hand its modules a bare object
        return []
    from .sports import DIRT, DIRT_LIFT

    out: list = []
    for area in scene.areas.get("green", []):
        if _is_bullpen(area):
            out.extend(bullpen_paint(area.polygon, area.tags))
    for thing in scene.objects:
        if thing.kind == "on_deck_circle":
            d = thing.size if thing.size else ON_DECK_DIAMETER
            out.append((_disc(thing.x, thing.y, min(max(d, 1.5), 8.0) / 2, 8), DIRT, DIRT_LIFT))
    return out
