"""Buildings whose roof steps: a tower on a podium, a tall block with a low wing, set-backs.

The City of Boston's survey splits a building into parts wherever the roof changes height (cityheights.py). Where the parts of one
OpenStreetMap building differ in height, the building is drawn as tiers: its footprint is cut along the parts' outlines into faces,
each face stands at its own roof height, and a wall runs along every edge between two faces from the lower roof up to the higher one
(from the ground along an outside edge). That is the building's roof line without any wall hidden inside it.

`plan` makes the faces. It keeps the stepping honest: roofs closer than STEP_MIN are one roof, and a box on a roof smaller than
STEP_AREA is not drawn (it joins the roof it touches most), so a survey with noise or a rooftop bulkhead does not split a plain block.
And a strip of one roof too narrow to be a roof, running along another roof, is part of that other roof (`_without_tongues`).
The survey's outlines and the map's never agree exactly: by millimetres almost everywhere, by a metre here and there. What
the survey's parts leave uncovered of a footprint has the building's own height, so a strip of that height was left between
a low part and the outline's edge, and drawn as a roof it stood up along the edge of the low roof as a wall as tall as the
building, with no thickness or with a metre of it. For the same reason the footprint is cut on a grid of a millimetre
(`_cut`): cut exactly, a needle a thousandth of a millimetre wide gave an edge the wrong neighbour, and the wall along it
rose from the wrong roof. (In `boston` 203 of 435 stepped buildings had 20,400 m² of wall with no roof behind it; 10 keep a
piece under 1.6 m long, 35 m² together. 25 more buildings step: cut exactly, their faces did not cover their footprint.)
`add_tiered` draws the walls and roofs, `prisms` gives the far-view copy (lod.py) one block per roof height.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import shapely
from shapely.errors import GEOSException
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient
from shapely.ops import polygonize, unary_union
from shapely.strtree import STRtree

from .mesh import MeshBuilder, add_flat, add_wall_edges

STEP_MIN = 1.5  # metres: roofs this close in height are one roof (a parapet, a survey's rounding)
STEP_AREA = 30.0  # m²: a box on a roof, or a low wing, smaller than this is not drawn as a step
MIN_PIECE = 0.5  # m²: a part's overlap with the building smaller than this is a sliver
AREA_TOLERANCE = 0.02  # the faces must cover the footprint to within this share of its area, or the footprint stays one block
KEY = 1000  # an edge end is keyed by its position in millimetres, so two faces that share an edge find each other
TONGUE = 0.4  # metres: a strip of roof narrower than this is not a roof of its own
MARGIN = 1.5  # metres: ground no part of the survey covers, narrower than this, is where its outline and the map's disagree (city3d.REMAINDER_OPEN says the same of a model's outline)
TONGUE_RUN = 0.5  # metres it must run along another roof to be given to that roof
GRAIN = 0.001  # metres: the grid the footprint is cut on, so that neighbours share their edges exactly and nothing thinner is a face
TONGUE_ROUNDS = 3  # a strip that has changed hands can leave the next one beside a roof: so many times over at most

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


def _cut(shapes) -> list[Polygon]:
    """The cells that the outlines of the shapes, put together on a grid of GRAIN, cut the plane into.

    On the grid, because the survey's outlines and the map's run a hair apart for metres: cut exactly, the hair is a face
    of its own or a needle on a face's corner, a thousandth of a millimetre wide, and a face's edge then has a
    different neighbour on paper than on the ground (the wall along it was drawn from the wrong roof, or not at all)."""
    return list(polygonize(shapely.union_all([shape for shape in shapes if not shape.is_empty], grid_size=GRAIN)))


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
        faces = [f for f in _cut([polygon.boundary] + [piece.boundary for piece, _ in pieces]) if polygon.contains(f.representative_point())]
        if len(faces) < 2 or abs(sum(f.area for f in faces) - polygon.area) > AREA_TOLERANCE * polygon.area:
            return None
        heights, bare = [], []
        for face in faces:
            point = face.representative_point()
            covering = [height for piece, height in pieces if piece.contains(point)]
            heights.append(max(covering) if covering else base)
            bare.append(not covering)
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
    try:
        for _ in range(TONGUE_ROUNDS):
            again = _without_tongues(polygon, faces, level, bare, roof)
            if again is None:
                break
            faces, level, bare = again
    except GEOSException:
        pass  # odd geometry: the faces stay as they were
    if len(set(level)) < 2:
        return None
    return tuple((face, round(roof[level[i]], 1)) for i, face in enumerate(faces))


def _opened(shape, width: float):
    """The shape less everything of it narrower than `width`."""
    return shape.buffer(-width / 2, join_style="mitre").buffer(width / 2, join_style="mitre")


def _without_tongues(polygon: Polygon, faces: list[Polygon], level: list[int], bare: list[bool], roof: dict) -> tuple[list[Polygon], list[int], list[bool]] | None:
    """The faces, their levels and which of them are bare, with every strip that is too narrow to be a roof given to the level
    it runs along (see the module docstring); None if there is no such strip. `bare` says which faces no part of the survey
    covers, `roof` how high each level's roof is.

    Too narrow is what opening a level's ground by TONGUE takes away (a hair along the outline's edge, a spike, a neck between
    two wide parts), and what opening the bare ground by MARGIN takes away (the strip round a part that the survey drew a
    little inside the map's outline). A strip that lies along another level's ground for TONGUE_RUN or more is shared out
    between the levels it lies along, its own among them: each has what is within MARGIN of its wide ground, the lowest roof
    first. So where two meet the lower has the last metre, and nothing thin is left standing over a roof. What lies along
    nothing else (a sharp corner, a thin wing of the building itself, the margin round the part that has the building's own
    height) stays. `plan` does this again while it finds a strip, TONGUE_ROUNDS times at most: a strip that has changed
    hands can leave the next one beside a roof.

    The strips are not cut out and glued on: the footprint is cut afresh (`_cut`) along the old faces' edges, each strip's
    root on its own level and the lines where a level's share of a strip ends, and each cell takes its level."""
    ground = {l: unary_union([face for face, at in zip(faces, level) if at == l]) for l in sorted(set(level))}
    if len(ground) < 2:
        return None
    uncovered = unary_union([face for face, is_bare in zip(faces, bare) if is_bare])
    margin = uncovered.difference(_opened(uncovered, MARGIN).buffer(GRAIN))
    wide = {l: _opened(g if margin.is_empty else g.difference(margin), TONGUE) for l, g in ground.items()}
    zone = {l: w.buffer(MARGIN, join_style="mitre") for l, w in wide.items()}  # mitred: where a share ends, it ends square
    strips = {l: [] for l in ground}  # level -> (the strip, the levels that share it, lowest roof first)
    cuts = []
    for l, g in ground.items():
        for thin in _pieces(g.difference(wide[l].buffer(GRAIN))):
            near = thin.buffer(5 * GRAIN)
            # (Along the other level's ground, wide or not: a needle beside a margin that the level has already taken is its too.)
            beside = [m for m in ground if m != l and ground[m].boundary.intersection(near).length >= TONGUE_RUN]
            if not beside:
                continue
            sharing = sorted(beside + [l], key=lambda m: roof[m])
            strip = thin.buffer(2 * GRAIN)  # with the hair that joins it to its own level
            strips[l].append((strip, sharing))
            cuts.append(wide[l].boundary.intersection(near))  # its root
            cuts += [zone[m].boundary.intersection(strip) for m in sharing]  # (a cut must reach both of the strip's sides)
    if not cuts:
        return None
    inside = polygon.buffer(GRAIN)
    cells = [cell for cell in _cut([polygon.boundary] + [face.boundary for face in faces] + cuts) if inside.contains(cell.representative_point())]
    if not cells or abs(sum(cell.area for cell in cells) - sum(face.area for face in faces)) > AREA_TOLERANCE * polygon.area:
        return None
    tree = STRtree(faces)
    body = {l: w.buffer(GRAIN) for l, w in wide.items()}
    levels, bares = [], []
    for cell in cells:
        point = cell.representative_point()
        found = tree.query(point, predicate="intersects")
        old = int(found[0]) if len(found) else int(tree.nearest(point))
        at = level[old]
        if not body[at].contains(point):
            for strip, sharing in strips[at]:
                if strip.contains(point):
                    at = next((m for m in sharing if zone[m].contains(point)), at)
                    break
        levels.append(at)
        bares.append(bare[old])  # (still bare: a margin that has changed hands does not widen the ground a share is measured from)
    return cells, levels, bares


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


def add_tiered(
    wall_builder: MeshBuilder, roof_builder: MeshBuilder, tiers: Tiers, origin, wall_colour, roof_colour, feature: int = 0, shops: bool = True,
    storey: float | None = None, fronts=None, style: int = 0, bay: float | None = None,
) -> None:
    """The walls (in `wall_builder`, with facade UVs) and the flat roofs (in `roof_builder`) of a stepped building."""
    for run in walls(tiers):
        a = np.array([edge[0] for edge in run])
        b = np.array([edge[1] for edge in run])
        foot = np.array([edge[2] for edge in run])
        top = np.array([edge[3] for edge in run])
        add_wall_edges(wall_builder, a, b, foot, top, origin, wall_colour, feature, shops=shops, storey=storey, fronts=fronts, style=style, bay=bay)
    for polygon, height in prisms(tiers):
        add_flat(roof_builder, polygon, height, origin, roof_colour, feature=feature)
