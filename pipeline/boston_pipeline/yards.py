"""What the ground beside the streets is: sidewalk, yard, or a paved lot.

Whatever is no road, path, water, bed or mapped green is `ground`, and all of it used to be drawn as sidewalk: back yards, front
gardens, alleys and car parks were one field of paving slabs. `divide` splits it:

- *pavement*: a strip along every street, and paved ground in front of the buildings that face one.
- *yard* (drawn in the `green` layer): ground away from that strip where the aerial survey sees plants (landcover.py).
- *lot*: the rest, worn asphalt: behind the buildings, along alleys and driveways. (The stalls of a car park are carriageway, like their aisle: carparks.py.)

The strip comes first because a street tree's crown hides the sidewalk under it: the survey sees leaves there, a walker stands on
concrete. Which ground is green is data; how wide a strip is and that the rest of a block is asphalt are the usual case here.
"""

from __future__ import annotations

import numpy as np
import shapely
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

from .carparks import bays
from .features import Scene, polygons_of

PAVEMENT, LOT, YARD = "pavement", "lot", "yard"

KERBSIDE = 3.6  # metres from the kerb that are sidewalk whatever grows above them
WALK_SIDE = 0.4  # and this far beside a mapped sidewalk
FRONTAGE = 11.0  # paved ground this close to a street is the pavement or a forecourt; further back it is a lot
SERVICE_REACH = 2.5  # beside an alley or a driveway, though, it is a lot
SERVICE_KINDS = {"service", "track", "busway"}
PLAZA_KINDS = {"pedestrian"}  # a street for walkers is paved to the walls

MARGIN = 8.0  # the survey is read this far round a tile, so that two tiles agree on their shared edge
MIN_PATCH = 9.0  # square metres: a smaller patch of green, or hole in one, is left out
ROUND = 1.1  # metres: how far the corners of the survey's cells are rounded


class Streets:
    """The strips of an area that are sidewalk, forecourt or beside an alley."""

    def __init__(self, scene: Scene) -> None:
        kerbside, frontage, service = [], [], []
        for way in scene.ways:
            half = way.width / 2
            if way.surface == "road" and way.kind not in SERVICE_KINDS or way.kind in PLAZA_KINDS:
                kerbside.append(way.line.buffer(half + KERBSIDE, quad_segs=2))
                frontage.append(way.line.buffer(half + FRONTAGE, quad_segs=2))
            elif way.surface == "road":
                service.append(way.line.buffer(half + SERVICE_REACH, quad_segs=2))
            elif way.surface == "path" and way.tags.get("footway") in ("sidewalk", "crossing"):
                kerbside.append(way.line.buffer(half + WALK_SIDE, quad_segs=2))
        for area in scene.areas["road"]:
            kerbside.append(area.polygon.buffer(KERBSIDE, quad_segs=2))
        self._sets = {name: (shapely.STRtree(shapes), np.array(shapes, dtype=object)) for name, shapes in
                      (("kerbside", kerbside), ("frontage", frontage), ("service", service), ("bays", list(bays(scene)))) if shapes}

    def near(self, name: str, area):
        if name not in self._sets:
            return Polygon()
        tree, shapes = self._sets[name]
        return unary_union(shapes[tree.query(area, predicate="intersects")])


def green_patches(green, bounds) -> Polygon:
    """The survey's green cells over a box as rounded patches (a polygon, possibly of many parts)."""
    x0, y0, x1, y1 = bounds
    cells, ox, oy = green.block((x0 - MARGIN, y0 - MARGIN, x1 + MARGIN, y1 + MARGIN))
    if not cells.any():
        return Polygon()
    size = green.cell
    padded = np.pad(cells, ((0, 0), (1, 1))).astype(np.int8)
    rows, starts = np.nonzero(np.diff(padded, axis=1) == 1)
    _, ends = np.nonzero(np.diff(padded, axis=1) == -1)  # nonzero runs row by row, so the starts and the ends pair up
    runs = shapely.box(ox + starts * size, oy + rows * size, ox + ends * size, oy + (rows + 1) * size)
    # Out, in and out again: joins cells that touch at a corner, drops lone cells, rounds the staircase of the grid.
    shape = shapely.union_all(runs).buffer(ROUND, quad_segs=2).buffer(-2 * ROUND, quad_segs=2).buffer(ROUND, quad_segs=2).simplify(0.45)
    return unary_union([Polygon(p.exterior, [h for h in p.interiors if Polygon(h).area >= MIN_PATCH]) for p in polygons_of(shape)])


def divide(ground, streets: Streets | None, green, tile_box: Polygon) -> tuple[list[tuple[Polygon, str]], list[Polygon]]:
    """Split a tile's plain ground: (the pieces that stay ground, each with its cover; the pieces that are yard)."""
    if streets is None or ground.is_empty:
        return [(p, PAVEMENT) for p in polygons_of(ground)], []
    behind = ground.difference(streets.near("kerbside", tile_box))
    yards = [p for p in polygons_of(behind.intersection(green_patches(green, tile_box.bounds))) if p.area >= MIN_PATCH] if green is not None else []
    hard = ground.difference(unary_union(yards)) if yards else ground
    front = streets.near("frontage", tile_box).difference(streets.near("service", tile_box))
    lots = [p for p in polygons_of(hard.intersection(behind).difference(front)) if p.area >= MIN_PATCH]
    pavement = hard.difference(unary_union(lots)) if lots else hard
    return [(p, PAVEMENT) for p in polygons_of(pavement)] + [(p, LOT) for p in lots], yards
