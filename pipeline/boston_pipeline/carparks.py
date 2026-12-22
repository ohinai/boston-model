"""The painted stalls of car parks: the lines between the spaces on both sides of a parking aisle.

Where a car park is and how its aisles run is data (`service=parking_aisle`). The map does not draw the stalls, so they are the
standard size, square to the aisle, on whatever ground beside it is free: not a building, a path, a road, a lawn or trees.
"""

from __future__ import annotations

import math

import numpy as np
import shapely
from shapely.geometry import LineString

from .features import Scene

STALL_WIDTH, STALL_LENGTH = 2.7, 5.2
AISLE_HALF = 3.2  # from the middle of an aisle to the near end of its stalls
SIDEWALK = 1.8  # metres from a street's kerb that no stall comes into
BEHIND = 0.4  # metres of asphalt between the end of a stall and the kerb
LINE_WIDTH = 0.1
LINE_COLOUR = "#d5d3cb"


def _boxes(x, y, heading, width: float, length: float) -> np.ndarray:
    """Rectangles round points: `heading` in radians clockwise from north is the way their long side runs."""
    along = np.column_stack([np.sin(heading), np.cos(heading)]) * length / 2
    across = np.column_stack([np.cos(heading), -np.sin(heading)]) * width / 2
    middle = np.column_stack([x, y])
    corners = np.stack([middle + along + across, middle - along + across, middle - along - across, middle + along - across], axis=1)
    return shapely.polygons(corners)


def _hits(boxes: np.ndarray, shapes: list) -> np.ndarray:
    """Which of the boxes any of the shapes touches."""
    out = np.zeros(len(boxes), dtype=bool)
    if len(boxes) and len(shapes):
        out[shapely.STRtree(shapes).query(boxes, predicate="intersects")[0]] = True
    return out


def _apart(boxes: np.ndarray) -> np.ndarray:
    """Which boxes to keep so that none overlaps an earlier one."""
    keep = np.ones(len(boxes), dtype=bool)
    if len(boxes):
        a, b = shapely.STRtree(boxes).query(boxes, predicate="intersects")
        order = np.lexsort((b, a))
        for i, j in zip(a[order], b[order]):
            if j < i and keep[i] and keep[j]:
                keep[i] = False
    return keep


def _bearing(line: LineString, at: float) -> float:
    a, b = line.interpolate(max(0.0, at - 0.5)), line.interpolate(min(line.length, at + 0.5))
    return math.atan2(b.x - a.x, b.y - a.y)


def stalls(scene: Scene) -> np.ndarray:
    """The middle of each stall and the way it points (x, y, radians clockwise from north), on both sides of every aisle of a car park
    where the ground is free."""
    green = getattr(scene, "green", None)
    found = []
    for way in scene.ways:
        if way.surface != "road" or way.tags.get("service") != "parking_aisle" or way.bridge or way.line.length < STALL_WIDTH * 2:
            continue
        count = int((way.line.length - 1.0) // STALL_WIDTH)
        slack = (way.line.length - count * STALL_WIDTH) / 2
        for k in range(count):
            at = slack + (k + 0.5) * STALL_WIDTH
            middle, bearing = way.line.interpolate(at), _bearing(way.line, at)
            for sign in (-1, 1):
                facing = bearing + sign * math.pi / 2  # away from the aisle
                reach = AISLE_HALF + STALL_LENGTH / 2
                found.append((middle.x + math.sin(facing) * reach, middle.y + math.cos(facing) * reach, facing))
    if not found:
        return np.zeros((0, 3))
    rows = np.array(found)
    x, y, heading = rows.T
    boxes = _boxes(x, y, heading, STALL_WIDTH - 0.1, STALL_LENGTH)
    taken = _hits(boxes, [b.polygon for b in scene.buildings if b.min_height < 2.0])
    # A car park stops short of the street: there is a sidewalk between.
    taken |= _hits(boxes, [way.line.buffer(way.width / 2 + SIDEWALK, quad_segs=1) for way in scene.ways if way.surface == "road" and way.kind != "service"])
    taken |= _hits(boxes, [way.line.buffer(way.width / 2, quad_segs=1) for way in scene.ways if way.surface in ("road", "path", "rail")])
    for layer in ("water", "green", "bed", "path"):
        taken |= _hits(boxes, [area.polygon for area in scene.areas[layer]])
    if green is not None:
        for index in np.nonzero(~taken)[0]:
            cells, _, _ = green.block((x[index] - 2.0, y[index] - 2.0, x[index] + 2.0, y[index] + 2.0))
            taken[index] = cells.mean() > 0.45
    free = np.nonzero(~taken)[0]
    return rows[free[_apart(boxes[free])]]


def _planned(scene: Scene) -> np.ndarray:
    """The stalls of a scene, worked out once."""
    if scene.stalls is None:
        scene.stalls = stalls(scene)
    return scene.stalls


def bays(scene: Scene) -> np.ndarray:
    """The ground of every stall as a rectangle, from the middle of its aisle to a little beyond its far end: the carriageway a car
    park adds to the aisle (tiles._partition), so that no kerb runs between the two."""
    x, y, heading = _planned(scene).T
    length = AISLE_HALF + STALL_LENGTH + BEHIND
    back = (length - STALL_LENGTH) / 2 - BEHIND  # from the middle of the stall toward the aisle
    return _boxes(x - np.sin(heading) * back, y - np.cos(heading) * back, heading, STALL_WIDTH + 0.3, length)


def lines(scene: Scene) -> np.ndarray:
    """The lines along the two sides of every stall, each drawn once (markings.plan)."""
    rows = _planned(scene)
    if not len(rows):
        return np.zeros(0, dtype=object)
    x, y, heading = rows.T
    across = np.column_stack([np.cos(heading), -np.sin(heading)]) * STALL_WIDTH / 2
    ends = np.vstack([rows[:, :2] - across, rows[:, :2] + across])
    _, first = np.unique(np.round(ends, 1), axis=0, return_index=True)  # neighbours share a line
    first.sort()
    turned = np.concatenate([heading, heading])[first]
    return _boxes(ends[first, 0], ends[first, 1], turned, LINE_WIDTH, STALL_LENGTH)
