"""Buildings mapped through each other: each block keeps only what no taller block already fills.

The map draws a building as blocks: an outline, or its parts, each a footprint from a foot to a top. Blocks are meant to
stand beside or on each other, but many stand in each other: two parts of a laboratory mapped over the same ground, a
podium drawn under its tower and the tower drawn from the ground, a garage under an office block, a part mapped twice.
Drawn as they are, such blocks put two walls in one plane, or two roofs at one height, and no depth buffer can say which
is in front: the surface flickers between the two colours as the viewer moves (web/src/depth.ts). In the `boston` area 97
pairs of buildings shared 26,000 m² of wall and roof like that.

`carve` settles it before anything is drawn. Of two blocks that share ground and height, the taller keeps all of itself
(of two as tall, the larger; then the earlier in the data), and the other keeps what is left of it: its footprint outside
the taller one's, and what it has below the taller one's foot or above its top. What is left is again blocks, so it is
drawn as blocks are, and since no two of them share any room, two that touch face each other and never the same way. What
is seen is the same shape as before, the two blocks joined; what changes is that the surface they shared is drawn once,
as the taller block's.

Only blocks are carved, and only by blocks: a building drawn from the city's 3D model, one whose roof steps or is pitched,
a stand, a pavilion or a portico is not a footprint from a foot to a top, and taking its outline for one would cut holes
that show.

`settle` deals with those, and with everything else, once a tile's buildings are drawn: the city's model of one building
that reaches over its neighbour and has that neighbour's wall in it, a block mapped on the roof of a model that draws the
same walls, a hipped part mapped inside another, a ballpark's corner mapped once as a building and once as the seats on
its roof. It looks at the triangles themselves. Where a triangle of one building lies in the plane of a triangle of
another, facing the same way, and the two overlap, the overlap is cut out of the building that comes earlier in the data.
The later one keeps it, as it did by chance while the depth buffer could not tell the two apart (the later triangle of a
mesh was drawn over the earlier): the picture is the one the model always had, and it holds still. Nothing else of
either building changes. Buildings of the next tile are compared too (`reach` says which can touch), and since both tiles
go by the buildings' order in the data, each takes the same view of who keeps what.
"""

from __future__ import annotations

import numpy as np
import shapely
from shapely import STRtree
from shapely.errors import GEOSException
from shapely.geometry import Polygon

from . import stadium
from .features import Building, polygons_of
from .mesh import MeshBuilder, triangulate
from .pavilions import roof_shape
from .playgrounds import open_structure
from .porticos import is_portico

Piece = tuple[Polygon, float, float]  # a footprint, its foot and its top (metres)

MIN_SHARED = 1.0  # square metres of ground two blocks must share ...
MIN_WIDTH = 0.2  # ... and how wide that ground must be: outlines that only brush each other are left alone
MIN_RISE = 0.05  # metres of height they must share
SLIVER = 0.1  # a piece narrower than this is what two outlines drawn a few centimetres apart leave: not kept
MIN_PIECE = 0.3  # square metres

# For `settle`. Two surfaces are in one plane where the depth buffer cannot be relied on to say which is in front: the viewer
# keeps surfaces 3 cm apart in order from 9 km (web/src/depth.ts), so that is the distance, with half a degree between them.
TILT = 0.99995  # the cosine of the angle between the two planes
APART = 0.03  # metres between them
MIN_OVERLAP = 0.01  # square metres two triangles must share: less is two that only meet
DUST = 1e-4  # square metres: a piece of a cut triangle smaller than this, or thinner than a millimetre, is not kept
REACH = 3.0  # metres round a building's outline within which something of it may be drawn (a stand's back, a canopy, eaves)


def plain(building: Building) -> bool:
    """Whether the building is drawn as one block: its footprint from `min_height` to `height` under a flat roof."""
    return not (
        building.shells
        or building.absorbed_by
        or building.tiers
        or building.roof is not None
        or stadium.part_plan(building) is not None
        or roof_shape(building.tags)
        or is_portico(building.tags)
        or open_structure(building)
        or building.height - building.min_height < 0.2
    )


def _wide(shape) -> bool:
    return shape.area >= MIN_SHARED and not shape.buffer(-MIN_WIDTH / 2).is_empty


def _kept(shape, foot: float, top: float) -> list[Piece]:
    if top - foot <= MIN_RISE:
        return []
    return [(piece, foot, top) for piece in polygons_of(shape) if piece.area >= MIN_PIECE and not piece.buffer(-SLIVER / 2).is_empty]


def minus(pieces: list[Piece], footprint: Polygon, foot: float, top: float) -> list[Piece]:
    """`pieces` less the block that stands on `footprint` from `foot` to `top`."""
    out: list[Piece] = []
    for shape, low, high in pieces:
        if min(high, top) - max(low, foot) <= MIN_RISE:
            out.append((shape, low, high))
            continue
        shared = shape.intersection(footprint)
        if not _wide(shared):
            out.append((shape, low, high))
            continue
        out += _kept(shape.difference(footprint), low, high)  # beside the block
        out += _kept(shared, low, foot)  # under its foot
        out += _kept(shared, top, high)  # above its top
    return out


def carve(buildings: list[Building]) -> int:
    """Set `pieces` on every plain block that stands partly in a taller one (see the module docstring), and clear it on the
    rest. Returns how many were cut."""
    for building in buildings:
        building.pieces = None
    blocks = [b for b in buildings if plain(b)]
    if len(blocks) < 2:
        return 0
    # The one that keeps the room two blocks share: the taller, then the larger, then the earlier in the data.
    rank = {id(b): (b.height, b.polygon.area, -index) for index, b in enumerate(blocks)}
    tree = STRtree([b.polygon for b in blocks])
    first, second = tree.query([b.polygon for b in blocks], predicate="intersects")
    over: dict[int, list[Building]] = {}
    for i, j in zip(first.tolist(), second.tolist()):
        if i != j and rank[id(blocks[j])] > rank[id(blocks[i])]:
            over.setdefault(i, []).append(blocks[j])
    cut = 0
    for i, taller in over.items():
        building = blocks[i]
        whole = [(building.polygon, building.min_height, building.height)]
        pieces = whole
        try:
            for other in taller:
                pieces = minus(pieces, other.polygon, other.min_height, other.height)
        except GEOSException:  # an outline that crosses itself: the block is drawn whole, as before
            continue
        if pieces != whole:
            building.pieces = tuple(pieces)
            cut += 1
    return cut


def pieces_of(building: Building) -> tuple[Piece, ...]:
    """The blocks a plain building is drawn as: what `carve` left of it, or all of it."""
    if building.pieces is not None:
        return building.pieces
    return ((building.polygon, building.min_height, building.height),)


# --- surfaces in one plane, once everything is drawn ------------------------------------------------------------------


def reach(building: Building) -> tuple[float, float, float, float]:
    """The box (west, south, east, north; metres) outside which nothing of the building is drawn: its outline, the model
    it is drawn from (which may stand over its neighbours) and a stand's own footprint, with REACH to spare."""
    boxes = [building.polygon.bounds]
    for shell in building.shells:
        if len(shell.triangles):
            xy = shell.triangles[:, :, :2].reshape(-1, 2)
            boxes.append((*xy.min(axis=0), *xy.max(axis=0)))
    plan = stadium.part_plan(building)
    if plan is not None and plan.footprint is not None and not plan.footprint.is_empty:
        boxes.append(plan.footprint.bounds)
    west, south, east, north = (f(float(box[i]) for box in boxes) for i, f in enumerate((min, min, max, max)))
    return west - REACH, south - REACH, east + REACH, north + REACH


def _weights(points: np.ndarray, triangle: np.ndarray) -> np.ndarray:
    """The weights (n, 3) that give each of `points` (n, 2) as a mean of the corners of `triangle` (3, 2)."""
    a, b, c = triangle
    matrix = np.array([[b[0] - a[0], c[0] - a[0]], [b[1] - a[1], c[1] - a[1]]])
    second, third = np.linalg.solve(matrix, (points - a).T)
    weights = np.column_stack([1.0 - second - third, second, third])
    weights[np.abs(weights) < 1e-9] = 0.0  # a corner of the old triangle, or a point on one of its edges, exactly
    weights[np.abs(weights - 1.0) < 1e-9] = 1.0
    return weights / weights.sum(axis=1, keepdims=True)


def settle(builders: list[MeshBuilder], order, others: list[MeshBuilder] = (), other_order=()) -> int:
    """Cut out of the buildings drawn in `builders` what lies in one plane with a later building's surface, facing the
    same way (see the module docstring). `order[feature]` is the place in the data of the building the builders know by
    that feature number. `others` hold buildings of other tiles, drawn from the same origin, with their places in
    `other_order`: they cut and are not cut. Returns how many triangles were cut."""
    corners, place, source, number = [], [], [], []
    for s, (builder, places) in enumerate([(b, order) for b in builders] + [(b, other_order) for b in others]):
        tri, feature = builder.corners()
        if len(tri):
            corners.append(tri)
            place.append(np.asarray(places, dtype=np.int64)[feature])
            source.append(np.full(len(tri), s))
            number.append(np.arange(len(tri)))
    if not corners:
        return 0
    tri, place, source, number = np.concatenate(corners), np.concatenate(place), np.concatenate(source), np.concatenate(number)
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    size = np.linalg.norm(cross, axis=1)
    sound = size > 2e-6
    normal = cross / np.maximum(size, 1e-12)[:, None]
    low, high = tri.min(axis=1), tri.max(axis=1)
    mine = np.flatnonzero(sound & (source < len(builders)))
    every = np.flatnonzero(sound)
    if not len(mine) or len(every) < 2:
        return 0

    def boxes(rows):
        return shapely.box(low[rows, 0] - APART, low[rows, 1] - APART, high[rows, 0] + APART, high[rows, 1] + APART)

    first, second = STRtree(boxes(every)).query(boxes(mine), predicate="intersects")
    a, b = mine[first], every[second]
    keep = place[b] > place[a]  # only a later building's surface cuts
    a, b = a[keep], b[keep]
    keep = (low[a, 2] <= high[b, 2] + APART) & (low[b, 2] <= high[a, 2] + APART)
    a, b = a[keep], b[keep]
    keep = np.einsum("ij,ij->i", normal[a], normal[b]) > TILT
    a, b = a[keep], b[keep]
    # In one plane: the corners of one lie within APART of the other's plane, whichever of the two is measured from (a tall
    # wall of a model leans a little, and is in the plane of the short wall beside it though that one is not in its own).
    off = np.minimum(
        np.abs(np.einsum("ij,ikj->ik", normal[a], tri[b] - tri[a][:, :1])).max(axis=1),
        np.abs(np.einsum("ij,ikj->ik", normal[b], tri[a] - tri[b][:, :1])).max(axis=1),
    )
    a, b = a[off < APART], b[off < APART]
    if not len(a):
        return 0
    turn = np.argsort(a, kind="stable")
    a, b = a[turn], b[turn]
    starts = np.flatnonzero(np.r_[True, a[1:] != a[:-1]])
    cuts: list[dict[int, np.ndarray]] = [{} for _ in builders]
    for begin, end in zip(starts, np.r_[starts[1:], len(a)]):
        t = int(a[begin])
        p = tri[t]
        east = (p[1] - p[0]) / np.linalg.norm(p[1] - p[0])
        up = np.cross(normal[t], east)  # (east, up) seen from in front: the triangle keeps its winding

        def flat(points):
            return np.stack([(points - p[0]) @ east, (points - p[0]) @ up], axis=-1)

        try:
            whole = Polygon(flat(p))
            cover = shapely.union_all(shapely.polygons(flat(tri[b[begin:end]])))
            left = whole.difference(cover)
        except GEOSException:
            continue
        if whole.area - left.area < MIN_OVERLAP:
            continue
        pieces = []
        for piece in polygons_of(left):
            if piece.area < DUST or piece.buffer(-0.0005).is_empty:
                continue
            vertices, triangles = triangulate(piece)
            if len(triangles):
                pieces.append(_weights(vertices, flat(p))[triangles])
        cuts[int(source[t])][int(number[t])] = np.concatenate(pieces) if pieces else np.zeros((0, 3, 3))
    for builder, cut in zip(builders, cuts):
        builder.recut(cut)
    return sum(len(cut) for cut in cuts)
