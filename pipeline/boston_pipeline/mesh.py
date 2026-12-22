"""Triangle mesh generation from 2D footprints.

Everything here works in z-up metres relative to a tile origin, with
counter-clockwise front faces. MeshBuilder.finish converts to glTF's y-up axes.
"""

from __future__ import annotations

from dataclasses import dataclass

import mapbox_earcut as earcut
import numpy as np
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient

BAY_WIDTH = 3.0  # metres per facade bay (one window column)
FLOOR_HEIGHT = 3.5  # metres per facade floor (one window row)
# Whole numbers carried in a building wall's UVs (see add_walls). The shader reads them back as
# floor(u / SEED_STRIDE) and floor(v / STOREY_STRIDE), so the strides must exceed the largest u
# (bays in a wall: 255 is 765 m) and the largest v (MAX_STOREYS).
FACADE_SEEDS = 4  # a wall that starts above the ground adds FACADE_SEEDS to its seed, so seeds 4..7 mean "raised"
FACADE_STYLE_STRIDE = 8  # a wall of a special style (1: a ballpark's outside wall, see stadium.py) adds style * this to its seed
# A wall that says whether it has a shop front (`facade_u(shops=...)`) writes its seed as a NEGATIVE whole number in u, so
# every non-negative value keeps its old meaning (a tile built before the rule has them all, and the shader draws a shop front on
# some brick walls by chance). The whole part is -(1 + seed + FACADE_SEEDS * state): the state is SHOP_NONE (an ordinary ground
# floor), SHOP_FRONT (a shop front) or SHOP_RAISED (a wall that starts above the ground: no shop front, no base course).
SHOP_NONE, SHOP_FRONT, SHOP_RAISED = 0, 1, 2
# A wall of a style of its own that is not a ballpark's (features.facade_style) says so in the negative form as well: its state
# is SHOP_STYLED and its style's number, less STYLE_MIRROR, stands where the seed is. It has no shop front and no chance seed,
# and its whole part stays as small as any other wall's (a larger one would cost the shader precision in u). The wall of an
# arcade also carries, in the alpha byte of its colour, the width of one bay as a share of the wall's height (`bay_alpha`):
# the shader needs it to draw the arches round, and a wall's colour is the one thing it reads that is exact all over the wall.
# An arcade does not run to the corners of its wall: a plain pier of ARCADE_END bays stands at each end (`arcade_cells`), so
# its u runs from 0 to the arches plus twice ARCADE_END, and where another wall's v counts storeys an arcade's counts its
# arches plus one: the shader draws no storeys in it (the shares of the height are its own) and must know where the last arch is.
SHOP_STYLED = 3
ARCADE_END = 0.65  # web/src/facade.ts has the same number
STYLE_MIRROR, STYLE_ARCADE, STYLE_CLAPBOARD = 2, 3, 4  # 1 is a ballpark's outside wall (stadium.py), written the old way (FACADE_STYLE_STRIDE)
FRONT_TOLERANCE = 1.0  # metres: a place's anchor on the outline belongs to a wall that this near
MODEL_FRONT_TOLERANCE = 2.5  # the same for a face of the City's 3D model, which stands a little off the map's outline
SEED_STRIDE = 256.0
STOREY_STRIDE = 64.0
MAX_STOREYS = 62
CURVE_MIN = 4.5  # metres: a run of walls each too short for a bay, this long in all, is a curved front


def srgb_to_linear(hex_colour: str) -> tuple[float, float, float]:
    channels = [int(hex_colour[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    return tuple(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels)


def colour_bytes(hex_colour: str, shade: float = 1.0) -> np.ndarray:
    """A hex sRGB colour as linear RGBA bytes, optionally darkened or lightened."""
    rgb = np.clip(np.array(srgb_to_linear(hex_colour)) * shade, 0, 1)
    return np.array([*np.round(rgb * 255), 255], dtype=np.uint8)


@dataclass
class Mesh:
    """Finished geometry in glTF axes (x east, y up, z south)."""

    name: str
    positions: np.ndarray  # float32 (n, 3)
    normals: np.ndarray  # float32 (n, 3)
    indices: np.ndarray  # uint32 (m,)
    uvs: np.ndarray | None = None  # float32 (n, 2)
    colours: np.ndarray | None = None  # uint8 (n, 4), linear RGBA
    features: np.ndarray | None = None  # float32 (n,), index of the feature each vertex belongs to


class MeshBuilder:
    def __init__(self, name: str, uvs: bool = False, colours: bool = False, features: bool = False):
        self.name = name
        self._has_uvs, self._has_colours, self._has_features = uvs, colours, features
        self._features: list[np.ndarray] = []
        self._positions: list[np.ndarray] = []
        self._normals: list[np.ndarray] = []
        self._indices: list[np.ndarray] = []
        self._uvs: list[np.ndarray] = []
        self._colours: list[np.ndarray] = []
        self._count = 0

    @property
    def empty(self) -> bool:
        return self._count == 0

    def add(self, positions, normals, indices, uvs=None, colour=None, feature: int = 0) -> None:
        """Append vertices. `normals` may be one vector; `colour` one RGBA or per vertex."""
        positions = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
        count = len(positions)
        if count == 0:
            return
        self._positions.append(positions)
        self._normals.append(np.broadcast_to(np.asarray(normals, dtype=np.float64), (count, 3)))
        self._indices.append(np.asarray(indices, dtype=np.int64).ravel() + self._count)
        if self._has_uvs:
            self._uvs.append(np.zeros((count, 2)) if uvs is None else np.asarray(uvs, dtype=np.float64))
        if self._has_colours:
            self._colours.append(np.broadcast_to(np.asarray(colour, dtype=np.uint8), (count, 4)))
        if self._has_features:
            self._features.append(np.full(count, feature, dtype=np.float32))
        self._count += count

    def _join(self) -> None:
        """Everything added so far as one array of each kind."""
        for name in ("_positions", "_normals", "_indices", "_uvs", "_colours", "_features"):
            chunks = getattr(self, name)
            if len(chunks) > 1:
                setattr(self, name, [np.concatenate(chunks)])

    def corners(self) -> tuple[np.ndarray, np.ndarray]:
        """The triangles added so far: their corners (m, 3, 3), in metres east, north and up of the origin they were added
        with, and the feature each belongs to (m,). A triangle's number is its place here."""
        if self.empty:
            return np.zeros((0, 3, 3)), np.zeros(0, dtype=np.int64)
        self._join()
        index = self._indices[0].reshape(-1, 3)
        feature = self._features[0][index[:, 0]].astype(np.int64) if self._has_features else np.zeros(len(index), dtype=np.int64)
        return self._positions[0][index], feature

    def recut(self, pieces: dict[int, np.ndarray]) -> None:
        """Replace triangles by pieces of themselves. `pieces` is {a triangle's number: weights (k, 3, 3)}: the triangle
        becomes k triangles, and each of their corners is that weighted mean of the old triangle's three corners (the weights
        of a corner sum to 1). Position, UV and colour are mixed so; what the three old corners agree on is kept bit for bit
        (the whole numbers a wall's UVs carry, a colour's alpha), as is a corner whose weights name one old corner. With no
        weights (k = 0) the triangle is removed."""
        if not pieces:
            return
        self._join()
        index = self._indices[0].reshape(-1, 3)
        keep = np.ones(len(index), dtype=bool)
        keep[np.fromiter(pieces, dtype=np.int64, count=len(pieces))] = False
        kinds = [("_positions", True), ("_normals", True), ("_uvs", self._has_uvs), ("_colours", self._has_colours), ("_features", self._has_features)]
        old = {name: getattr(self, name)[0] for name, present in kinds if present}
        new: dict[str, list[np.ndarray]] = {name: [] for name in old}
        for number, weights in pieces.items():
            weights = np.asarray(weights, dtype=np.float64).reshape(-1, 3)
            if not len(weights):
                continue
            three = index[number]
            for name, values in old.items():
                at = values[three]
                if name in ("_normals", "_features"):  # one for the whole triangle
                    new[name].append(np.repeat(at[:1], len(weights), axis=0))
                    continue
                mixed = weights @ at.reshape(3, -1).astype(np.float64)
                same = (at.reshape(3, -1) == at.reshape(3, -1)[0]).all(axis=0)
                mixed[:, same] = at.reshape(3, -1)[0, same]
                new[name].append(np.round(mixed).astype(np.uint8) if name == "_colours" else mixed)
        used = np.zeros(len(old["_positions"]), dtype=bool)
        used[index[keep]] = True
        renumber = np.cumsum(used) - 1
        added = sum(len(chunk) for chunk in new["_positions"])
        for name, values in old.items():
            setattr(self, name, [np.concatenate([values[used], *new[name]])])
        self._indices = [np.concatenate([renumber[index[keep]].ravel(), int(used.sum()) + np.arange(added, dtype=np.int64)])]
        self._count = int(used.sum()) + added

    def finish(self) -> Mesh:
        positions = np.concatenate(self._positions)
        normals = np.concatenate(self._normals)

        def to_gltf(v: np.ndarray) -> np.ndarray:
            return np.column_stack([v[:, 0], v[:, 2], -v[:, 1]]).astype(np.float32)

        return Mesh(
            self.name,
            to_gltf(positions),
            to_gltf(normals),
            np.concatenate(self._indices).astype(np.uint32),
            np.concatenate(self._uvs).astype(np.float32) if self._has_uvs else None,
            np.concatenate(self._colours) if self._has_colours else None,
            np.concatenate(self._features) if self._has_features else None,
        )


def weld(mesh: Mesh) -> Mesh:
    """Merge vertices that agree in position, colour, UV and feature, so each is
    stored once. Normals are ignored: tiles are written without them."""
    count = len(mesh.positions)
    parts = [np.ascontiguousarray(mesh.positions, dtype=np.float32).view(np.uint8).reshape(count, -1)]
    for extra, kind in ((mesh.uvs, np.float32), (mesh.colours, np.uint8), (mesh.features, np.float32)):
        if extra is not None:
            parts.append(np.ascontiguousarray(extra, dtype=kind).view(np.uint8).reshape(count, -1))
    rows = np.ascontiguousarray(np.hstack(parts))
    keys = rows.view([("", np.void, rows.shape[1])]).ravel()
    _, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
    # Keep vertices in the order they first appeared.
    order = np.argsort(first)
    rank = np.empty(len(order), dtype=np.int64)
    rank[order] = np.arange(len(order))
    keep = first[order]

    def pick(array):
        return None if array is None else array[keep]

    return Mesh(
        mesh.name, mesh.positions[keep], mesh.normals[keep], rank[inverse.ravel()][mesh.indices].astype(np.uint32),
        pick(mesh.uvs), pick(mesh.colours), pick(mesh.features),
    )


def triangulate(polygon: Polygon) -> tuple[np.ndarray, np.ndarray]:
    """Ear-clip a polygon with holes. Returns (vertices (n, 2), ccw triangles (m, 3))."""
    rings = [np.asarray(polygon.exterior.coords)[:-1]]
    rings += [np.asarray(ring.coords)[:-1] for ring in polygon.interiors]
    vertices = np.concatenate(rings)[:, :2].astype(np.float64)
    ends = np.cumsum([len(r) for r in rings]).astype(np.uint32)
    triangles = earcut.triangulate_float64(vertices, ends).reshape(-1, 3).astype(np.int64)
    a, b, c = (vertices[triangles[:, i]] for i in range(3))
    cross = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    triangles[cross < 0] = triangles[cross < 0][:, ::-1]
    return vertices, triangles[np.abs(cross) > 1e-9]


def add_flat(
    builder: MeshBuilder, polygon: Polygon, z: float, origin, colour=None, up: bool = True, feature: int = 0
) -> None:
    """A horizontal face covering `polygon` at height z, facing up or down."""
    vertices, triangles = triangulate(polygon)
    if not len(triangles):
        return
    positions = np.column_stack([vertices - origin, np.full(len(vertices), z)])
    if not up:
        triangles = triangles[:, ::-1]
    builder.add(positions, (0, 0, 1 if up else -1), triangles, colour=colour, feature=feature)


def facade_seeds(starts: np.ndarray) -> np.ndarray:
    """A small integer (0..FACADE_SEEDS - 1) per wall, from where the wall starts (tile-local metres, n x 2).

    The viewer's facade shader uses it to vary details between walls (window style, shop fronts), so two
    neighbouring walls with the same colour do not repeat each other's pattern.
    """
    x = np.round(starts[:, 0] * 100).astype(np.int64)
    y = np.round(starts[:, 1] * 100).astype(np.int64)
    return ((x * 73856093) ^ (y * 19349663)) % FACADE_SEEDS


def shop_walls(a, b, fronts, tolerance: float = FRONT_TOLERANCE) -> np.ndarray:
    """Which walls (n edges a -> b in the same metres as `fronts`, outside on the right) carry a shop front.

    `fronts` is a building's `fronts`: rows (x, y, nx, ny), a point on the outline and the outward normal there. A wall has a shop
    front if one lies within `tolerance` of it (along it and across it) and faces the same way (normals within about 45 degrees).
    """
    a, b = np.asarray(a, float).reshape(-1, 2), np.asarray(b, float).reshape(-1, 2)
    result = np.zeros(len(a), dtype=bool)
    rows = np.asarray(fronts, float).reshape(-1, 4)
    if not len(a) or not len(rows):
        return result
    delta = b - a
    length = np.maximum(np.hypot(delta[:, 0], delta[:, 1]), 1e-9)
    along = delta / length[:, None]
    normal = np.column_stack([along[:, 1], -along[:, 0]])
    offset = rows[None, :, :2] - a[:, None, :]  # wall x front x 2
    t = np.einsum("wfk,wk->wf", offset, along)
    across = np.einsum("wfk,wk->wf", offset, normal)
    facing = np.einsum("wk,fk->wf", normal, rows[:, 2:4])
    near = (t >= -tolerance) & (t <= length[:, None] + tolerance) & (np.abs(across) <= tolerance) & (facing >= 0.7)
    return near.any(axis=1)


def blank_u(style: int) -> float:
    """The u of a wall with no bays: 0, or for a wall with a style of its own the number that says it (SHOP_STYLED)."""
    return -(1 + (style - STYLE_MIRROR) + FACADE_SEEDS * SHOP_STYLED) * SEED_STRIDE if style >= STYLE_MIRROR else 0.0


def facade_u(
    a: np.ndarray, length: np.ndarray, bays: np.ndarray, raised: bool = False, style: int = 0, shops=None
) -> tuple[np.ndarray, np.ndarray]:
    """u at the start and at the end of each wall of a ring, for `add_walls(facade=True)`.

    A wall with bays starts at its seed times SEED_STRIDE and runs `bays` units. A wall that starts
    above the ground (`raised`: the upper part of a building that stands on a podium) adds FACADE_SEEDS
    to its seed, so the shader draws no shop front or base course on its first storey. A wall too short for a
    bay is blank (u = 0 throughout), except in a run of such walls whose lengths add up to CURVE_MIN or
    more: that is a curved front drawn as many small facets, and u runs on from one facet to the next so
    the windows carry round the curve instead of the whole front being left bare. A `style` other than 0 asks the shader for a
    special facade (web/src/facade.ts): it adds style * FACADE_STYLE_STRIDE to the seed.

    With `shops` (one flag or one per wall: whether the wall has a shop front) the wall says so itself, and the shader draws a shop
    front on the walls that say so and on no others: the seed is written as a negative whole number (see SHOP_NONE). Without it
    the wall says nothing and the shader's chance rule applies, as in tiles built before.

    A wall of mirror glass or of an arcade (`style` STYLE_MIRROR or STYLE_ARCADE) is written in the negative form whatever
    `shops` says: state SHOP_STYLED, with the style where the seed is (see SHOP_STYLED).
    """
    if style >= STYLE_MIRROR:
        seeds = np.full(len(length), blank_u(style))
    elif shops is not None and style == 0:
        state = np.where(raised, SHOP_RAISED, np.where(shops, SHOP_FRONT, SHOP_NONE))
        seeds = -(1 + facade_seeds(a) + FACADE_SEEDS * state) * SEED_STRIDE
    else:
        seeds = (facade_seeds(a) + np.where(raised, FACADE_SEEDS, 0) + FACADE_STYLE_STRIDE * style) * SEED_STRIDE  # `raised` may be one flag or one per wall
    start = np.where((bays > 0) | (style >= STYLE_MIRROR), seeds, 0.0)  # a styled wall too short for a bay still says its style: mirror glass is mirror
    end = start + bays
    short = bays == 0
    count, i = len(length), 0
    while i < count:
        if not short[i]:
            i += 1
            continue
        j = i
        while j < count and short[j]:
            j += 1
        if length[i:j].sum() >= CURVE_MIN:
            along = np.concatenate([[0.0], np.cumsum(length[i:j])]) / BAY_WIDTH
            start[i:j] = seeds[i] + along[:-1]
            end[i:j] = seeds[i] + along[1:]
        i = j
    return start, end


def arcade_cells(length: np.ndarray, bay: float) -> tuple[np.ndarray, np.ndarray]:
    """For each wall of an arcade: how many bays its u runs over, and how many of them hold an arch. A wall has a plain pier
    of ARCADE_END bays at each end and whole bays between them, as many as fit at about `bay` metres each. A wall too short
    for an arch between two piers is plain throughout: it counts its length in bays of `bay` metres, so that its courses and
    its cornice run on from its neighbours'."""
    fit = length / bay - 2 * ARCADE_END
    arches = np.where(fit >= 0.5, np.maximum(1.0, np.round(fit)), 0.0)
    return np.maximum(np.where(arches > 0, arches + 2 * ARCADE_END, length / bay), 1e-6), arches


def bay_alpha(colour, style: int, length: np.ndarray, bays: np.ndarray, rise, corners: int):
    """The colour of the vertices of some walls: `colour` as it is, unless the walls are an arcade's (STYLE_ARCADE). Then each
    wall's vertices (`corners` of them) carry in their alpha byte the width of one of its bays as a share of the wall's height
    (`rise`, one number or one per wall), times 255 and kept within 1 to 254: 255 is a wall that says nothing."""
    if style != STYLE_ARCADE or colour is None:
        return colour
    share = length / np.maximum(bays, 1.0) / np.maximum(rise, 1e-6)
    out = np.repeat(np.asarray(colour, dtype=np.uint8).reshape(1, 4), len(length), axis=0)
    out[:, 3] = np.clip(np.round(share * 255.0), 1, 254)
    return np.repeat(out, corners, axis=0)


def add_walls(
    builder: MeshBuilder,
    polygon: Polygon,
    z0: float,
    z1: float,
    origin,
    colour=None,
    feature: int = 0,
    facade: bool = False,
    shops: bool = True,
    storey: float | None = None,
    fronts=None,
    blank: bool = False,
    style: int = 0,
    bay: float | None = None,
) -> None:
    """Outward-facing vertical walls around every ring of `polygon`.

    UVs count facade cells: u runs 0..bays along each wall and v runs 0..floors
    up it, so one UV unit is always one whole window bay by one whole storey.
    Walls too short for a bay get u = 0 throughout (no windows).

    With `facade=True` (building walls) the UVs also carry two whole numbers the viewer's facade
    shader reads, which leave the pattern unchanged because it repeats once per unit: u starts at
    a per-wall seed times SEED_STRIDE (see `facade_seeds`), and v starts at the number of storeys
    times STOREY_STRIDE, so the shader knows where the top of the wall is (for the cornice).
    Walls with no bays keep u = 0, so they stay blank, except along a curved front (see `facade_u`).
    A wall of more than MAX_STOREYS storeys carries no storey count (the shader then draws no cornice).
    `fronts` (a building's `Building.fronts`, possibly empty) makes each wall say whether it has a shop front (`shop_walls`, `facade_u`);
    without it (None) a wall says nothing, and a building with `shops=False` is marked as one that starts above the ground.
    `blank` writes UV (0, 0) throughout: a wall with no windows at all (a chimney, a tank: features.windowless), as the
    shader draws the wall under a gable.
    `style` is a style of the building's own (features.facade_style: mirror glass, an arcade) and `bay` the width of one of
    its bays where that is not BAY_WIDTH (features.facade_bay). An arcade is a front that stands on the ground: a wall of
    such a building that starts above it (over a lower roof, on a podium) is an ordinary raised wall.
    """
    if style == STYLE_ARCADE and z0 > 0.5:
        style, bay = 0, None
    polygon = orient(polygon, 1.0)
    floors = max(1, round((z1 - z0) / (storey or FLOOR_HEIGHT)))  # `storey`: one storey's height where the map counts them (features.storey_height)
    for ring in [polygon.exterior, *polygon.interiors]:
        coords = np.asarray(ring.coords)[:, :2] - origin
        a, b = coords[:-1], coords[1:]
        delta = b - a
        length = np.hypot(delta[:, 0], delta[:, 1])
        keep = length > 1e-3
        a, b, delta, length = a[keep], b[keep], delta[keep], length[keep]
        count = len(a)
        if not count:
            continue
        normal = np.column_stack([delta[:, 1], -delta[:, 0], np.zeros(count)]) / length[:, None]
        bays = np.where(length >= 1.5, np.maximum(1, np.round(length / (bay or BAY_WIDTH))), 0.0)
        storeys = np.full(count, float(floors))
        if facade and style == STYLE_ARCADE:  # piers at the ends, and v counts the arches (see ARCADE_END)
            bays, arches = arcade_cells(length, bay or BAY_WIDTH)
            storeys = arches + 1
        low, high = np.full(count, z0), np.full(count, z1)
        positions = np.stack(
            [
                np.column_stack([a, low]),
                np.column_stack([b, low]),
                np.column_stack([b, high]),
                np.column_stack([a, high]),
            ],
            axis=1,
        )
        start, end = np.zeros(count), bays
        bottom = np.zeros(count)
        if facade:
            if fronts is None:
                start, end = facade_u(a, length, bays, raised=z0 > 0.5 or not shops, style=style)  # no shop front on a building that has none (features.shopless)
            else:
                start, end = facade_u(a, length, bays, raised=z0 > 0.5, style=style, shops=shops & shop_walls(a, b, np.asarray(fronts, float).reshape(-1, 4) - np.array([*origin, 0, 0])))
            bottom = np.where(storeys <= MAX_STOREYS, storeys * STOREY_STRIDE, 0.0)
        tops = bottom + storeys
        uvs = np.stack(
            [
                np.column_stack([start, bottom]),
                np.column_stack([end, bottom]),
                np.column_stack([end, tops]),
                np.column_stack([start, tops]),
            ],
            axis=1,
        )
        if blank:
            uvs = np.zeros_like(uvs)
        base = np.arange(count)[:, None] * 4
        indices = base + np.array([0, 1, 2, 0, 2, 3])
        builder.add(
            positions.reshape(-1, 3),
            np.repeat(normal, 4, axis=0),
            indices,
            uvs=uvs.reshape(-1, 2),
            colour=bay_alpha(colour, style if facade else 0, length, bays, z1 - z0, 4),
            feature=feature,
        )


def add_wall_edges(
    builder: MeshBuilder, a, b, z0, z1, origin, colour=None, feature: int = 0, shops: bool = True, storey: float | None = None, fronts=None,
    style: int = 0, bay: float | None = None,
) -> None:
    """Facade walls along separate edges, as `add_walls(facade=True)` draws them, each edge with its own foot and top.

    `a` and `b` are (n, 2) arrays of the edge ends in world metres and `z0` and `z1` hold n heights. The front of
    each wall is on the right of a -> b, so a ring counter-clockwise round a building is walked with its outside on the
    right. A wall that starts above the ground (z0 over half a metre) is the upper part of a building on a podium or a
    lower roof: it gets no shop front. Used where a building's roof steps (tiers.py), so the wall between two
    roofs runs from the lower roof to the higher one and a wall on the outside from the ground. `style` and `bay` as in
    `add_walls`: of an arcade's walls only those that start on the ground are an arcade.
    """
    z0, z1 = np.asarray(z0, float), np.asarray(z1, float)
    if style == STYLE_ARCADE and (z0 > 0.5).any():
        a, b = np.asarray(a, float), np.asarray(b, float)
        for which, how, wide in ((z0 > 0.5, 0, None), (z0 <= 0.5, style, bay)):
            if which.any():
                add_wall_edges(builder, a[which], b[which], z0[which], z1[which], origin, colour, feature, shops, storey, fronts, how, wide)
        return
    a, b = np.asarray(a, float) - origin, np.asarray(b, float) - origin
    delta = b - a
    length = np.hypot(delta[:, 0], delta[:, 1])
    keep = (length > 1e-3) & (z1 - z0 > 0.05)
    a, b, delta, length, z0, z1 = a[keep], b[keep], delta[keep], length[keep], z0[keep], z1[keep]
    count = len(a)
    if not count:
        return
    normal = np.column_stack([delta[:, 1], -delta[:, 0], np.zeros(count)]) / length[:, None]
    bays = np.where(length >= 1.5, np.maximum(1, np.round(length / (bay or BAY_WIDTH))), 0.0)
    floors = np.maximum(1, np.round((z1 - z0) / (storey or FLOOR_HEIGHT)))
    if style == STYLE_ARCADE:  # piers at the ends, and v counts the arches (see ARCADE_END)
        bays, arches = arcade_cells(length, bay or BAY_WIDTH)
        floors = arches + 1
    if fronts is None:
        start, end = facade_u(a, length, bays, raised=(z0 > 0.5) | (not shops), style=style)
    else:
        start, end = facade_u(a, length, bays, raised=z0 > 0.5, style=style, shops=shops & shop_walls(a, b, np.asarray(fronts, float).reshape(-1, 4) - np.array([*origin, 0, 0])))
    colour = bay_alpha(colour, style, length, bays, z1 - z0, 4)
    bottom = np.where(floors <= MAX_STOREYS, floors * STOREY_STRIDE, 0.0)
    tops = bottom + floors
    positions = np.stack(
        [np.column_stack([a, z0]), np.column_stack([b, z0]), np.column_stack([b, z1]), np.column_stack([a, z1])], axis=1
    )
    uvs = np.stack(
        [
            np.column_stack([start, bottom]),
            np.column_stack([end, bottom]),
            np.column_stack([end, tops]),
            np.column_stack([start, tops]),
        ],
        axis=1,
    )
    indices = np.arange(count)[:, None] * 4 + np.array([0, 1, 2, 0, 2, 3])
    builder.add(
        positions.reshape(-1, 3), np.repeat(normal, 4, axis=0), indices, uvs=uvs.reshape(-1, 2), colour=colour, feature=feature
    )


def add_skirt(builder: MeshBuilder, polygon: Polygon, z0: float, z1: float, origin, tile_box) -> None:
    """Inward-facing walls from z0 up to z1 around a sunken area (curbs, banks).

    Edges lying on the tile boundary are skipped: the area continues next door.
    """
    polygon = orient(polygon, 1.0)
    x0, y0, x1, y1 = tile_box
    eps = 1e-3
    for ring in [polygon.exterior, *polygon.interiors]:
        coords = np.asarray(ring.coords)[:, :2]
        a, b = coords[:-1], coords[1:]
        delta = b - a
        length = np.hypot(delta[:, 0], delta[:, 1])
        on_edge = np.zeros(len(a), dtype=bool)
        for axis, value in ((0, x0), (0, x1), (1, y0), (1, y1)):
            on_edge |= (np.abs(a[:, axis] - value) < eps) & (np.abs(b[:, axis] - value) < eps)
        keep = (length > 1e-3) & ~on_edge
        a, b, delta, length = a[keep] - origin, b[keep] - origin, delta[keep], length[keep]
        count = len(a)
        if not count:
            continue
        normal = np.column_stack([-delta[:, 1], delta[:, 0], np.zeros(count)]) / length[:, None]
        low, high = np.full(count, z0), np.full(count, z1)
        positions = np.stack(
            [
                np.column_stack([b, low]),
                np.column_stack([a, low]),
                np.column_stack([a, high]),
                np.column_stack([b, high]),
            ],
            axis=1,
        )
        indices = np.arange(count)[:, None] * 4 + np.array([0, 1, 2, 0, 2, 3])
        builder.add(positions.reshape(-1, 3), np.repeat(normal, 4, axis=0), indices)
