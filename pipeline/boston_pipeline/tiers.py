"""Buildings whose roof steps: a tower on a podium, a tall block with a low wing, set-backs.

The City of Boston's survey splits a building into parts wherever the roof changes height (cityheights.py). Where the parts of one
OpenStreetMap building differ in height, the building is drawn as tiers: its footprint is cut along the parts' outlines into faces,
each face stands at its own roof height, and a wall runs along every edge between two faces from the lower roof up to the higher one
(from the ground along an outside edge). That is the building's roof line without any wall hidden inside it.

`plan` makes the faces. It keeps the stepping honest: roofs closer than STEP_MIN are one roof, and a box on a roof smaller than
STEP_AREA is not drawn (it joins the roof it touches most), so a survey with noise or a rooftop bulkhead does not split a plain block.
`add_tiered` draws the walls and roofs, `prisms` gives the far-view copy (lod.py) one block per roof height.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from shapely.errors import GEOSException
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient
from shapely.ops import polygonize, unary_union

from .mesh import MeshBuilder, add_flat, add_wall_edges

STEP_MIN = 1.5  # metres: roofs this close in height are one roof (a parapet, a survey's rounding)
STEP_AREA = 30.0  # m²: a box on a roof, or a low wing, smaller than this is not drawn as a step
MIN_PIECE = 0.5  # m²: a part's overlap with the building smaller than this is a sliver
AREA_TOLERANCE = 0.02  # the faces must cover the footprint to within this share of its area, or the footprint stays one block
KEY = 1000  # an edge end is keyed by its position in millimetres, so two faces that share an edge find each other

Tiers = tuple[tuple[Polygon, float], ...]  # the faces of a footprint and each one's roof height above the ground, metres


def _key(x: float, y: float) -> tuple[int, int]:
    return round(x * KEY), round(y * KEY)


def _weighted_median(pairs: list[tuple[float, float]]) -> float:
    """The value half of the weight lies at or below."""
    ordered = sorted(pairs)
    half = sum(weight for _, weight in ordered) / 2
    seen = 0.0
    for value, weight in ordered:
        seen += weight
        if seen >= half:
            return value
    return ordered[-1][0]


def _pieces(shape) -> list[Polygon]:
    return [g for g in getattr(shape, "geoms", [shape]) if isinstance(g, Polygon) and not g.is_empty]


def _edges(polygon: Polygon) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """The directed edges of a face, its inside on the left (outer ring counter-clockwise, holes clockwise)."""
    out = []
    for ring in [orient(polygon, 1.0).exterior, *orient(polygon, 1.0).interiors]:
        coords = list(ring.coords)
        out += list(zip(coords[:-1], coords[1:]))
    return out


def _neighbours(faces: list[Polygon]) -> tuple[list[dict[int, float]], dict]:
    """For each face, the faces that share an edge with it and how long that shared edge is; and the owner of each directed edge."""
    owner: dict[tuple, int] = {}
    for i, face in enumerate(faces):
        for a, b in _edges(face):
            owner[(_key(*a), _key(*b))] = i
    near: list[dict[int, float]] = [defaultdict(float) for _ in faces]
    for i, face in enumerate(faces):
        for a, b in _edges(face):
            j = owner.get((_key(*b), _key(*a)))
            if j is not None and j != i:
                near[i][j] += float(np.hypot(b[0] - a[0], b[1] - a[1]))
    # Two faces that meet are neighbours from both sides, even where an edge key is shared by more than one face (a sliver, two
    # corners a millimetre apart) and `owner` remembers only one of them.
    for i, row in enumerate(near):
        for j, length in list(row.items()):
            near[j][i] = max(near[j].get(i, 0.0), length)
    return near, owner


def _blobs(level: list[int], near: list[dict[int, float]]) -> list[list[int]]:
    """Faces at one level that touch along an edge, as groups: each group is one box on a roof, one wing."""
    seen: set[int] = set()
    groups = []
    for start in range(len(level)):
        if start in seen:
            continue
        group, stack = [], [start]
        seen.add(start)
        while stack:
            i = stack.pop()
            group.append(i)
            for j in near[i]:
                if j not in seen and level[j] == level[i]:
                    seen.add(j)
                    stack.append(j)
        groups.append(group)
    return groups


def plan(polygon: Polygon, base: float, parts: list[tuple[Polygon, float]]) -> Tiers | None:
    """The footprint cut into faces of one roof height each, or None if it is one roof.

    `base` is the height (metres) of any part of the footprint that no survey part covers; `parts` are the survey's parts, each
    with its height in metres. Where parts overlap, the taller one is the roof.
    """
    if not any(abs(height - base) >= STEP_MIN for _, height in parts):
        return None
    try:
        pieces = [(piece, height) for part, height in parts for piece in _pieces(part.intersection(polygon)) if piece.area >= MIN_PIECE]
        if not pieces:
            return None
        lines = unary_union([polygon.boundary] + [piece.boundary for piece, _ in pieces])
        faces = [f for f in polygonize(lines) if polygon.contains(f.representative_point())]
        if len(faces) < 2 or abs(sum(f.area for f in faces) - polygon.area) > AREA_TOLERANCE * polygon.area:
            return None
        heights = []
        for face in faces:
            point = face.representative_point()
            covering = [height for piece, height in pieces if piece.contains(point)]
            heights.append(max(covering) if covering else base)
    except GEOSException:
        return None
    # Roofs within STEP_MIN of each other are one roof, at the height most of its area stands at.
    order = sorted(range(len(faces)), key=lambda i: heights[i])
    cluster = [0] * len(faces)
    for rank, i in enumerate(order[1:], 1):
        cluster[i] = cluster[order[rank - 1]] + (heights[i] - heights[order[rank - 1]] > STEP_MIN)
    roof = {c: _weighted_median([(heights[i], faces[i].area) for i in range(len(faces)) if cluster[i] == c]) for c in set(cluster)}
    level = cluster[:]
    near, _ = _neighbours(faces)
    area = [f.area for f in faces]
    stuck: set[int] = set()  # a small box that touches nothing at another height stays as it is
    for _ in range(2 * len(faces) + 2):  # every pass merges two groups or sets one aside, so this is never reached
        groups = _blobs(level, near)
        small = [g for g in groups if sum(area[i] for i in g) < STEP_AREA and g[0] not in stuck]
        if not small or len(groups) < 2:
            break
        group = min(small, key=lambda g: sum(area[i] for i in g))
        members = set(group)
        touch: dict[int, float] = defaultdict(float)
        for i in group:
            for j, length in near[i].items():
                if j not in members and level[j] != level[i]:
                    touch[level[j]] += length
        if not touch:
            stuck.add(group[0])
            continue
        into = max(touch, key=touch.get)
        for i in group:
            level[i] = into
    if len(set(level)) < 2:
        return None
    return tuple((face, round(roof[level[i]], 1)) for i, face in enumerate(faces))


def height_of(tiers: Tiers) -> float:
    """The highest roof."""
    return max(height for _, height in tiers)


def prisms(tiers: Tiers) -> list[tuple[Polygon, float]]:
    """One polygon per roof height (the faces at that height joined) and that height: the block that stands on it from the ground."""
    by_height: dict[float, list[Polygon]] = defaultdict(list)
    for face, height in tiers:
        by_height[height].append(face)
    return [(piece, height) for height, group in sorted(by_height.items()) for piece in _pieces(unary_union(group))]


def walls(tiers: Tiers) -> list[list[tuple[tuple[float, float], tuple[float, float], float, float]]]:
    """The walls as rings of edges (a, b, foot, top): along an edge between two roofs from the lower one up to the higher
    one, along an outside edge from the ground. Each edge belongs to the face on its higher side."""
    faces = [face for face, _ in tiers]
    _, owner = _neighbours(faces)
    out = []
    for i, (face, height) in enumerate(tiers):
        shaped = orient(face, 1.0)
        for ring in [shaped.exterior, *shaped.interiors]:
            coords = list(ring.coords)
            run = []
            for a, b in zip(coords[:-1], coords[1:]):
                j = owner.get((_key(*b), _key(*a)))
                foot = 0.0 if j is None else tiers[j][1]
                if height - foot > 0.05:
                    run.append((a, b, foot, height))
            if run:
                out.append(run)
    return out


def add_tiered(wall_builder: MeshBuilder, roof_builder: MeshBuilder, tiers: Tiers, origin, wall_colour, roof_colour, feature: int = 0, shops: bool = True, storey: float | None = None, fronts=None) -> None:
    """The walls (in `wall_builder`, with facade UVs) and the flat roofs (in `roof_builder`) of a stepped building."""
    for run in walls(tiers):
        a = np.array([edge[0] for edge in run])
        b = np.array([edge[1] for edge in run])
        foot = np.array([edge[2] for edge in run])
        top = np.array([edge[3] for edge in run])
        add_wall_edges(wall_builder, a, b, foot, top, origin, wall_colour, feature, shops=shops, storey=storey, fronts=fronts)
    for polygon, height in prisms(tiers):
        add_flat(roof_builder, polygon, height, origin, roof_colour, feature=feature)
