"""A classical portico on the front of a building: an arcade below, a colonnade above, an entablature and a flat roof.

A building part with the project's own tag `portico=classical` (set through a fix: OpenStreetMap has no tag that says a part
is a colonnade, so one is mapped as a solid block) is drawn open, as what it is. The first is the front of the Massachusetts
State House (fixes/beacon-hill/state-house.geojson), whose levels are read from the USGS lidar of 2021.

What the data gives:

* the footprint: its enclosing rectangle is the portico's plan, the long side its front;
* `height`: the roof, which is the top of the entablature;
* `portico:floor`: the height of the colonnade's floor, the top of the arcade (half the height if absent);
* `portico:base`: the height of the podium the arcade stands on (none if absent);
* `portico:parapet`: the height of a parapet round the roof, above `height` (none if absent);
* `direction`: the way it faces, degrees clockwise from north (else away from the buildings it stands against);
* the wall colour (the arcade and the wall behind, from `building:colour` or `building:material`) and `colour` for the
  columns, the entablature and the floor's edge (a warm white if absent).

Everything else is the standard of the kind, not measured: an arch about every 4.2 m with piers a third of a bay wide, a column
about every 2.6 m, a tenth of its height through, on a plinth and under a flared capital, and an entablature a fifth of the
colonnade's height with a projecting cornice. The wall behind carries the facade shader's windows on the colonnade's level
only; behind the arcade it is plain. A walker cannot go in: like any building's, the footprint is solid.
"""

from __future__ import annotations

import math

import mapbox_earcut as earcut
import numpy as np

from .features import parse_colour, parse_length, parse_number
from .furniture import _Parts, box, face, prism
from .mesh import MeshBuilder, add_wall_edges, colour_bytes

TRIM = "#ebe7dc"  # painted wood and stone: columns, entablature, the floor's edge
PODIUM = "#aaa69c"  # granite
BAY = 4.2  # metres: an arch about this often
PIER = 0.36  # of a bay
ARCH_WALL = 0.9  # metres: how thick the arcade's wall is
COLUMN_SPACING = 2.6  # metres between column centres, about
COLUMN_SLENDER = 10.0  # a column's height over its diameter (Corinthian)
ENTABLATURE = 0.2  # of the colonnade's height (floor to roof)
SLAB = 0.45  # metres: the floor's edge, a band between the arcade and the colonnade
ARCH_STEPS = 8


def is_portico(tags: dict) -> bool:
    """Whether a building or building part is drawn as a classical portico: the project tag `portico=classical`."""
    return str(tags.get("portico", "")).strip().lower() == "classical"


def frame(polygon, direction: float | None, against=()) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """The portico's plan from its footprint: (centre, across, out, width, depth). `out` is the unit vector the front faces:
    the side of the enclosing rectangle nearest the compass bearing `direction`, or without one the long side that looks
    away from the middle of the outlines in `against`. `across` is to the left of someone looking out; world metres."""
    corners = np.asarray(polygon.minimum_rotated_rectangle.exterior.coords)[:4, :2]
    centre = corners.mean(axis=0)
    sides = [corners[(k + 1) % 4] - corners[k] for k in range(2)]
    normals = []
    for side in sides:
        unit = side / max(np.hypot(*side), 1e-9)
        normals += [np.array([unit[1], -unit[0]]), np.array([-unit[1], unit[0]])]
    if direction is not None:
        want = np.array([math.sin(math.radians(direction)), math.cos(math.radians(direction))])
        out = max(normals, key=lambda n: float(n @ want))
    else:
        long_side = max(sides, key=lambda s: float(np.hypot(*s)))
        unit = long_side / max(np.hypot(*long_side), 1e-9)
        out = np.array([unit[1], -unit[0]])
        others = [np.asarray(p.centroid.coords[0]) for p in against]
        away = centre - np.mean(others, axis=0) if others else np.array([0.0, -1.0])
        if out @ away < 0:
            out = -out
    across = np.array([-out[1], out[0]])
    offsets = corners - centre
    return centre, across, out, float(np.ptp(offsets @ across)), float(np.ptp(offsets @ out))


def _triangles(parts: _Parts, colour, points: np.ndarray, triangles: np.ndarray, toward) -> None:
    """Flat triangles of one plane, wound to face `toward`."""
    corners = points[triangles]
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    flip = normal @ np.asarray(toward, dtype=np.float64) < 0
    corners[flip] = corners[flip][:, ::-1]
    unit = np.asarray(toward, dtype=np.float64) / np.linalg.norm(toward)
    parts.add(corners.reshape(-1, 3), unit, np.arange(len(corners) * 3), colour)


def arcade(parts: _Parts, colour, start, end, out, z0: float, z1: float, bays: int, shade=0.55) -> None:
    """A wall of arches from `start` to `end` (tile metres, 2-D), facing `out`, between two heights: piers, round arches that
    spring from the piers and a band of wall over them; ARCH_WALL thick, with the insides of the openings in shade."""
    start, end, out = (np.asarray(v, dtype=np.float64) for v in (start, end, out))
    length = float(np.hypot(*(end - start)))
    along = (end - start) / max(length, 1e-9)
    bay = length / bays
    width = (1 - PIER) * bay
    radius = width / 2
    spring = max(z1 - 0.7 - radius, z0 + 0.4 * (z1 - z0))
    radius = min(radius, z1 - 0.3 - spring)
    outline, openings = [(0.0, z0)], []
    for k in range(bays):
        a, b = (k + 0.5) * bay - width / 2, (k + 0.5) * bay + width / 2
        middle = (a + b) / 2
        curve = [(a, z0), (a, spring)]
        curve += [(middle - width / 2 * math.cos(math.pi * i / ARCH_STEPS), spring + radius * math.sin(math.pi * i / ARCH_STEPS)) for i in range(1, ARCH_STEPS)]
        curve += [(b, spring), (b, z0)]
        outline += curve
        openings.append((curve, (middle, spring)))
    outline += [(length, z0), (length, z1), (0.0, z1)]
    flat = np.asarray(outline, dtype=np.float64)
    triangles = earcut.triangulate_float64(flat, np.array([len(flat)], dtype=np.uint32)).reshape(-1, 3).astype(np.int64)

    def stand(points, back: float = 0.0) -> np.ndarray:
        points = np.asarray(points, dtype=np.float64)
        xy = start + points[:, :1] * along - back * out
        return np.column_stack([xy, points[:, 1]])

    out3 = np.array([out[0], out[1], 0.0])
    _triangles(parts, colour, stand(flat), triangles, out3)
    _triangles(parts, colour, stand(flat, ARCH_WALL), triangles, -out3)
    inside = colour_bytes(_hex(colour), shade)
    for curve, (middle, height) in openings:  # the jambs and the underside of each arch
        front, back = stand(curve), stand(curve, ARCH_WALL)
        heart = stand([(middle, max(height, z0 + 0.1))], ARCH_WALL / 2)[0]
        for k in range(len(curve) - 1):
            quad = [front[k], front[k + 1], back[k + 1], back[k]]
            face(parts, inside, quad, heart - (front[k] + back[k + 1]) / 2)


def _hex(colour) -> str:
    r, g, b = (int(v) for v in np.asarray(colour).ravel()[:3])
    return f"#{r:02x}{g:02x}{b:02x}"


def column(parts: _Parts, colour, x: float, y: float, z0: float, z1: float, yaw: float) -> None:
    """A column between two heights: a plinth, a tapering shaft, a flared capital and an abacus."""
    r = (z1 - z0) / COLUMN_SLENDER / 2
    plinth, capital, abacus = 0.9 * r, 2.2 * r, 0.35 * r
    box(parts, colour_bytes(_hex(colour), 0.94), x, y, z0, z0 + plinth, 2.7 * r, 2.7 * r, yaw)
    prism(parts, colour, x, y, z0 + plinth, z1 - capital - abacus, r, 0.85 * r, 12)
    prism(parts, colour_bytes(_hex(colour), 1.04), x, y, z1 - capital - abacus, z1 - abacus, 0.85 * r, 1.3 * r, 12)
    box(parts, colour_bytes(_hex(colour), 1.06), x, y, z1 - abacus, z1, 2.9 * r, 2.9 * r, yaw)


def levels(building) -> tuple[float, float, float, float]:
    """(podium top, colonnade floor, roof, parapet top) of a portico, metres above the ground."""
    tags = building.tags
    roof = building.height
    base = min(max(parse_length(tags.get("portico:base")) or 0.0, 0.0), 0.3 * roof)
    floor = parse_length(tags.get("portico:floor"))
    floor = min(max(floor if floor is not None else 0.5 * roof, base + 2.5), roof - 3.0)
    parapet = min(max(parse_length(tags.get("portico:parapet")) or 0.0, 0.0), 1.5)
    return base, floor, roof, roof + parapet


def add_portico(walls: MeshBuilder, roofs: MeshBuilder, building, origin, feature: int = 0, against=()) -> None:
    """Draw a building tagged `portico=classical` (see the module docstring) into the tile's walls and roofs."""
    tags = building.tags
    centre, across, out, width, depth = frame(building.polygon, parse_number(tags.get("direction")), against)
    base, floor, roof, parapet = levels(building)
    origin = np.asarray(origin, dtype=np.float64)[:2]
    middle = centre - origin
    yaw = math.degrees(math.atan2(out[0], out[1]))  # the bearing the front faces
    brick = colour_bytes(building.wall_colour)
    trim_hex = parse_colour(tags.get("colour")) or TRIM
    trim = colour_bytes(trim_hex)
    body, top = _Parts(), _Parts()

    def at(s: float, d: float) -> np.ndarray:
        return middle + across * s + out * d

    def block(colour, s0, s1, d0, d1, z0, z1) -> None:
        x, y = at((s0 + s1) / 2, (d0 + d1) / 2)
        box(body, colour, x, y, z0, z1, abs(s1 - s0), abs(d1 - d0), yaw)

    half_w, half_d = width / 2, depth / 2
    entablature = ENTABLATURE * (roof - floor)
    soffit = roof - entablature
    # The podium, and the arcade on it.
    if base > 0.05:
        block(colour_bytes(PODIUM), -half_w, half_w, -half_d, half_d, 0.0, base)
    arcade_top = floor - SLAB
    front_bays = max(1, round(width / BAY) // 2 * 2 + 1)  # an odd number: an arch in the middle
    arcade(body, brick, at(half_w, half_d), at(-half_w, half_d), out, base, arcade_top, front_bays)
    side_bays = max(1, round(depth / BAY))
    arcade(body, brick, at(-half_w, half_d), at(-half_w, -half_d), -across, base, arcade_top, side_bays)
    arcade(body, brick, at(half_w, -half_d), at(half_w, half_d), across, base, arcade_top, side_bays)
    # The wall behind: plain in the arcade's shade, with windows on the colonnade's level.
    back = [(*at(half_w, -half_d), 0.0), (*at(-half_w, -half_d), 0.0), (*at(-half_w, -half_d), floor), (*at(half_w, -half_d), floor)]
    face(body, colour_bytes(building.wall_colour, 0.8), back, (out[0], out[1], 0.0))
    left, right = centre + across * half_w - out * half_d, centre - across * half_w - out * half_d
    add_wall_edges(walls, [right], [left], [floor], [soffit], origin, brick, feature=feature)
    # The colonnade's floor: a band of stone that stands a little proud of the arcade, and the arcade's ceiling under it.
    block(colour_bytes(trim_hex, 0.93), -half_w - 0.2, half_w + 0.2, -half_d, half_d + 0.2, arcade_top, floor)
    # The columns: along the front, and down each side to the wall.
    height = soffit - floor
    radius = height / COLUMN_SLENDER / 2
    inset = 1.6 * radius  # the column's axis behind the entablature's face
    count = max(2, round((width - 2 * inset) / COLUMN_SPACING) + 1)
    spots = [(-half_w + inset + (width - 2 * inset) * k / (count - 1), half_d - inset) for k in range(count)]
    run = depth - 2 * inset
    extra = max(0, round(run / COLUMN_SPACING) - 1)
    for k in range(1, extra + 1):
        d = half_d - inset - run * k / (extra + 1)
        spots += [(-half_w + inset, d), (half_w - inset, d)]
    for s, d in spots:
        column(body, trim, *at(s, d), floor, soffit, yaw)
    # The entablature and the roof on it: architrave and frieze as one block, the cornice proud of it.
    block(trim, -half_w, half_w, -half_d, half_d, soffit, roof - 0.3 * entablature)
    block(colour_bytes(trim_hex, 1.05), -half_w - 0.35, half_w + 0.35, -half_d, half_d + 0.35, roof - 0.3 * entablature, roof)
    if parapet - roof > 0.05:
        thick = 0.25
        block(trim, -half_w, half_w, half_d - thick, half_d, roof, parapet)
        block(trim, -half_w, -half_w + thick, -half_d, half_d - thick, roof, parapet)
        block(trim, half_w - thick, half_w, -half_d, half_d - thick, roof, parapet)
    lid = [(*at(-half_w, -half_d), roof + 0.02), (*at(half_w, -half_d), roof + 0.02), (*at(half_w, half_d), roof + 0.02), (*at(-half_w, half_d), roof + 0.02)]
    face(top, colour_bytes(building.roof_colour), lid, (0.0, 0.0, 1.0))
    body.flush(walls, feature)
    top.flush(roofs, feature)
