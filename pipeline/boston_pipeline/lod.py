"""Levels of detail: a much simpler model of every tile, drawn where the full tile is not loaded.

The viewer loads full tiles only near the walker, so beyond them there would be nothing: a hard cut-off,
when the camera, the sky and the fog reach for kilometres. For every base tile this module builds a *cell*:
buildings as extruded footprints, the flat surfaces (ground, lawn, water, carriageways) as a few large
polygons, and every tree with a crown worth seeing as a card of two triangles that the viewer turns to face
whoever looks at it and draws as a round crown. Nothing else: no paths, rail, bridges, furniture,
barriers, road paint or monuments. A cell is hidden by the viewer once its full tile is loaded and shown
again if that tile is dropped, so the two are never drawn together (web/src/lod.ts).

Cells are grouped into *super tiles* of SUPER x SUPER base tiles, one file each (`lod1/<I>_<J>.glb`, with
I = floor(tx / SUPER)), because a city has thousands of tiles and thousands of tiny files would not
scale. Inside a file each cell is its own glTF node, `cell_<tx>_<ty>`, positioned relative to the super
tile's south-west corner, with its three meshes (`lod_land`: buildings and the ground, lawn and carriageway
polygons; `lod_water`; `lod_trees`: the cards) as its children. There is no data file, no feature ids and no object lists: a cell
cannot be picked, walked on or asked about. Every layer is vertex-coloured, and all but the trees flat-shaded. The land is all
at height 0 (the model is flat; the full tiles' 12 cm road step is invisible from where the cells are seen,
and would only add things for the depth buffer to fight over). The water lies at the full tiles' water level
(tiles.WATER_Z, 60 cm down): a river runs through full tiles and cells alike, and a cell's water at 0 beside
a tile's at -0.6 m left a step across the open water that showed as a pale line, with the land far below seen through it.

What is matched to the full tiles, so the swap is not conspicuous:
  * Footprints are simplified (about 1.5 m at most, and less for a small building, keeping the area within a few
    per cent), then extruded to the building's height. A building with a pitched roof (roofs.py) is drawn flat at
    its eaves plus ROOF_SHARE of the roof's rise. The part of a building on a podium has no wall below `min_height`.
  * A building that stands out keeps its real shape (`stands_out`): a tower, and any building of some height whose top
    is not the flat top of a box (a spire, a dome, a pyramid, a tower on a podium, a hipped roof). It is drawn from the
    City's 3D model, face for face, or with its pitched roof, as in the full tiles. These are the shapes a skyline is
    known by, from whichever side it is seen, and a box in their place changed shape where the full tile took over.
  * Walls are painted the colour the facade shader fades to at a distance (`far_wall_colour`, a copy of the
    far tint in web/src/facade.ts), roofs their own colour. A wall's colour also says how much of it is the sky in
    its glass, which the viewer sends out as light for the side the wall is seen from (facade.ts `farWalls`).
  * The flat surfaces are the full build's own non-overlapping partition (tiles._partition), merged by colour
    and simplified together as a polygonal coverage (shared edges simplified once), so nothing overlaps and nothing
    leaves a gap. Cells meet along the tile edges exactly where the full tiles do.
  * A tree is as wide as its crown and as tall as its foliage from whichever side it is seen, and a disc from above
    (`add_crown`): the one thing in a cell whose outline is not stored but worked out for where the viewer stands. As
    eight-triangle double pyramids the trees of a park were a field of green spikes until its full tiles arrived.
"""

from __future__ import annotations

import math
import shutil
import time
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import shapely
from shapely.errors import GEOSException
from shapely.geometry import Polygon
from shapely.ops import unary_union
from shapely.strtree import STRtree

from . import world
from . import stadium
from .city3d import wall_floors, wall_rise
from .features import MULCH_PARKS, Building, facade_bay, polygons_of, storey_height, wall_style, windowless
from .gltf import Material, write_glb_cells
from .markings import ASPHALT
from .mesh import FLOOR_HEIGHT, MAX_STOREYS, STYLE_ARCADE, STYLE_CLAPBOARD, STYLE_MIRROR, Mesh, MeshBuilder, add_walls, colour_bytes, srgb_to_linear, triangulate
from .pavilions import roof_shape
from .porticos import is_portico
from .roofs import _emit as _emit_roof, plan_roof
from .roofs import _plan as _roof_plan  # the eaves and the top of a pitched roof, without its triangles
from .tiers import prisms
from .tiles import ATTRIBUTION, COVERS, MATERIALS as TILE_MATERIALS, WATER_Z, Context, _partition
from .trees import TreeShape, _vary, describe
from .yards import LOT

LEVEL = 1
SUPER = 4  # base tiles along one side of a super tile: 1024 m
DIRECTORY = f"lod{LEVEL}"

# Buildings.
FOOTPRINT_TOLERANCE = (0.3, 1.5)  # metres: the simplification tolerance is 0.12 of the footprint's width, between these
FOOTPRINT_SHARE = 0.12
FOOTPRINT_AREA = 0.06  # a simplified footprint may differ from the original by this share of its area, else it is kept as it was
HOLE_MIN = 80.0  # square metres: a courtyard smaller than this is filled in
SHED_AREA, SHED_HEIGHT = 60.0, 6.0  # a building smaller than this and lower than this is left out
ROOF_SHARE = 0.4  # a pitched roof is drawn flat at its eaves plus this share of its rise
PAVILION_SLAB = 0.5  # an open roof on posts is a slab this thick
COVERED = 0.95  # a building whose footprint is this much under another one at least as tall adds nothing
# A building that keeps its real shape (`stands_out`): one whose top stands SKYLINE_TOP above the ground and SKYLINE_RELIEF
# above its eaves (from 1.2 km, where a cell is first seen, 4 m is three pixels), or a tower of TOWER metres whatever its top.
# In `boston` that is 1,406 buildings and 320,000 triangles, half as many again as the far copy had; from 20 m up it would be
# 2,957 buildings and twice the download, for roofs that stand below the skyline from the ground.
SKYLINE_TOP = 30.0
SKYLINE_RELIEF = 4.0
TOWER = 60.0

# Flat surfaces.
SURFACE_TOLERANCE = 3.0  # metres, for the coverage simplification
TRIANGULATION_ERROR = 1e-4  # share of a polygon's area its triangles may be out by before they are cut again (covering_triangles)
MIN_SURFACE = 12.0  # square metres: a smaller piece of any surface but the ground is folded into the ground
PLAZA_RADIUS = 2.0  # a path is drawn only where it is at least twice this wide; the rest is ground (it is under a pixel from afar)
def _walked(hex_colour: str) -> str:
    """The colour of concrete as the viewer draws it up close: walked on and rained on, a sixth darker (web/src/surfaces.ts)."""
    linear = [0.84 * c for c in srgb_to_linear(hex_colour)]
    return "#" + "".join(f"{round(255 * (12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055)):02x}" for c in linear)


GROUND = _walked(COVERS["ground"]["pavement"])
PATHS = {cover: _walked(c) if cover in ("sidewalk", "concrete", "paved", "paving_stones") else c for cover, c in COVERS["paths"].items()}
ROAD = ASPHALT
# Lawn in a named park or garden, which in the full model is half hidden by trees the cell does not have: a little greener and
# darker. The trees are drawn as crowns (below), so this is only what the smallest ones, and their shade, do.
PARK_LAWN = "#5f7f44"
PARK_MIN = 5_000.0  # square metres: a named park, garden or common at least this big

# Trees. A far tree is a card: two triangles that stand east and up through the middle of the crown, as wide as the crown and
# as tall as its foliage, with each corner's offset from that middle (metres east, metres up) as its texture coordinates.
# The viewer moves the corners so that the card faces whoever looks at it and draws the crown on it (web/src/crowns.ts): an
# ellipse from the side, a disc from above, lit as a ball. A client that does none of that still has a green card.
# A tree with a crown narrower than TREE_MIN_CROWN is left out: from 1.2 km, where a cell is first seen, 3 m is two or three
# pixels, which a row of young street trees still adds up to. In `boston` that is 30,375 of 36,162 trees, at two triangles
# each; as double pyramids only the 19,863 with a crown of 6 m were drawn, at eight, in as many bytes.
TREE_MIN_CROWN = 3.0
CONE_FORMS = {"conifer", "spire", "clipped", "pine"}
# A card's colour is the leaf colour times CROWN_SHADE: about the middle of the full tree's shade and sunlit colours
# (trees._palette), what the crown looks like as a whole. web/src/crowns.ts divides by these numbers to get the two back.
CROWN_SHADE = {"broad": (0.92, 0.94, 0.73), "cone": (1.12, 1.10, 0.96)}
CROWN_ROUND, CROWN_CONE = 255, 0  # the alpha of a card's colour: the shape the viewer draws on it, a round crown or a cone on its foot

# A cell has three meshes, not one per kind of thing: the viewer draws a cell as one call per mesh, and a few hundred cells
# are on screen at once. Everything but water is matte (roughness between the tiles' 0.85 for walls and 1.0 for lawn).
# The trees are a mesh of their own because their vertices say something else (texture coordinates) and are drawn otherwise.
MATERIALS = {
    "lod_land": Material("#ffffff", 0.95),  # buildings, ground, lawn and carriageways
    "lod_water": Material("#ffffff", 0.15),
    "lod_trees": Material("#ffffff", 1.0),  # the trees' cards
}
UVS = {"lod_trees"}  # the layers whose vertices carry texture coordinates
LAYER_ORDER = tuple(MATERIALS)


# --- colour ---------------------------------------------------------------------------------------------------


def _smoothstep(low: float, high: float, x: float) -> float:
    t = min(1.0, max(0.0, (x - low) / (high - low)))
    return t * t * (3.0 - 2.0 * t)


_far_cache: dict[tuple[str, int, int], np.ndarray] = {}
# What glass sends back when a wall is seen level from far off, in linear light. The viewer scales it by what the glass shows
# in the direction the wall is in fact seen from (facade.ts farWalls, which has the same three numbers): the view, mirrored,
# is taken to point 0.05 above the horizon. SKY_FAR is facade.ts's fSkyColour there, the sky a window shows with some of
# the street in it; MIRROR_SKY is fMirrorView there for a storey high up, the sky alone, and MIRROR_FAR how much of it mirror
# glass sends back, between a wall seen square on (0.55) and one seen along its length (0.92).
SKY_FAR = np.array([0.236, 0.287, 0.350])
MIRROR_SKY = np.array([0.444, 0.562, 0.718])
MIRROR_FAR = 0.58


def far_wall_colour(wall: str, floors: int, style: int = 0) -> np.ndarray:
    """The linear RGBA bytes a wall of colour `wall` and `floors` storeys is drawn in once its windows are too small to see.

    This is the far tint in web/src/facade.ts (`farColour`, from `farWall` and `share`), worked out the same way:
    brick (reddish) is brick and mortar, a cool tall wall is glass, other tall walls are ribbon windows, the rest is
    stone, and each is darkened by the dark share of its windows. Keep the two in step.
    The tint is of the wall above the shop fronts: a ground floor, with or without one, is a storey in the average of many, so
    whether a wall has a shop front (web/src/facade.ts `fShopFront`) changes nothing here.
    A wall of mirror glass (`style` mesh.STYLE_MIRROR) is the sky it shows, in the wall's tint (facade.ts `fMirrorSky`).

    The colour is the wall and the sky its glass sends back, added up, and its alpha says how much of it is the wall (255:
    all of it). The viewer lights that share as a wall and sends the rest out as light, as the facade shader does with a
    window's reflection (facade.ts `farWalls`): painted on as colour, the reflection went dark with the wall wherever the sun
    was not on it, and the far copy of a glass tower stood navy beside a tower of the full tiles.
    """
    floors = 0 if floors > MAX_STOREYS else floors  # the shader reads a wall of more storeys than the UVs can count as of unknown height
    if style == STYLE_ARCADE:  # cut stone with a row of arched windows, however many arches the wall counts where others count storeys
        floors, style = 1, 0
    key = (wall, floors, style)
    if key not in _far_cache and style == STYLE_MIRROR:
        base = np.array(srgb_to_linear(wall))
        tint = 0.75 + 0.25 * base / max(float(base.mean()), 1e-3)
        # The dark body of the glass, and the sky its panes mirror between their gaskets.
        _far_cache[key] = _wall_and_sky(base * 0.02, MIRROR_SKY * MIRROR_FAR * tint * 0.94)
    if key not in _far_cache:
        base = np.array(srgb_to_linear(wall))
        lap = style == STYLE_CLAPBOARD  # painted boards are painted boards, whatever their colour
        brick = 0.0 if lap else _smoothstep(1.4, 1.8, base[0] / max(base[1], 0.002))
        blue = base[2] / max(base[0], 0.002)
        cool = 0.0 if lap else _smoothstep(1.03, 1.22, blue) * (1.0 - brick)
        tint = np.ones(3)
        if max(cool * _smoothstep(6.5, 9.5, floors), cool * _smoothstep(1.45, 1.65, blue)) > 0.5:  # a glass curtain wall
            share, far_wall, reflectance = 0.72, base * 0.42, 0.24
            tint = 0.3 + 0.7 * base / max(float(base.mean()), 1e-3)
        elif brick < 0.5 and floors > 7.5 and not lap:  # ribbon windows between precast panels
            share, far_wall, reflectance = 0.50, base, 0.16
        else:
            share, reflectance = 0.21, 0.10
            far_wall = _masonry(base, brick > 0.5)
        dark = share * 0.85
        # The shader also adds the sky the windows reflect, as light the wall gives out.
        _far_cache[key] = _wall_and_sky(far_wall * (1.0 - dark) + 0.03 * dark, SKY_FAR * reflectance * dark * tint)
    return _far_cache[key]


def _masonry(base: np.ndarray, brick: bool) -> np.ndarray:
    """A wall with no window in it, from afar: brick and its mortar in their shares, or stone (facade.ts `farWall`)."""
    if not brick:
        return base * 0.98
    return 0.78 * base * 0.84 + 0.22 * (0.35 * base * 1.3 + 0.65 * np.array([0.36, 0.34, 0.31]))


def plain_wall_colour(wall: str, style: int = 0) -> np.ndarray:
    """The linear RGBA bytes of a wall the shader draws with no windows: one too short for a bay, a chimney, a tank."""
    base = np.array(srgb_to_linear(wall))
    if style in (STYLE_MIRROR, STYLE_CLAPBOARD) or base[0] / max(base[1], 0.002) < 1.6:
        return colour_bytes(wall)
    return _wall_and_sky(_masonry(base, True), np.zeros(3))


def _wall_and_sky(wall: np.ndarray, sky: np.ndarray) -> np.ndarray:
    """Linear RGBA bytes for a far wall: the wall's own colour and the sky its glass sends back, added up, with the wall's share
    of the sum in the alpha (see `far_wall_colour`)."""
    total = np.clip(wall + sky, 0.0, 1.0)
    share = float(np.clip(wall, 0.0, 1.0).sum()) / max(float(total.sum()), 1e-6)
    return np.array([*np.round(total * 255), np.clip(round(share * 255), 0, 255)], dtype=np.uint8)


# --- triangles ------------------------------------------------------------------------------------------------


def covering_triangles(polygon: Polygon) -> tuple[np.ndarray, np.ndarray]:
    """(vertices (n, 2), counter-clockwise triangles (m, 3)) that cover `polygon` exactly.

    Ear clipping (mesh.triangulate) is used unless it goes wrong. Simplified surfaces have slivers and vertices a
    hair apart (the coverage simplification leaves a polygon's rings touching and doubling back), and earcut then
    sometimes covers more than the polygon, so every result is checked against the polygon's area, and a polygon it
    fails on is cut by constrained Delaunay triangulation, which is slower but does not.
    """
    vertices, triangles = triangulate(polygon)
    if len(triangles) and abs(_area_of(vertices, triangles) - polygon.area) <= polygon.area * TRIANGULATION_ERROR + 1e-3:
        return vertices, triangles
    try:
        parts = shapely.get_parts(shapely.constrained_delaunay_triangles(polygon))
    except GEOSException:
        return vertices, triangles
    corners = np.array([np.asarray(part.exterior.coords)[:3, :2] for part in parts if not part.is_empty])
    if not len(corners):
        return vertices, triangles
    vertices = corners.reshape(-1, 2)
    triangles = np.arange(len(vertices)).reshape(-1, 3)
    a, b, c = (vertices[triangles[:, i]] for i in range(3))
    clockwise = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]) < 0
    triangles[clockwise] = triangles[clockwise][:, ::-1]
    return vertices, triangles


def _area_of(vertices: np.ndarray, triangles: np.ndarray) -> float:
    a, b, c = (vertices[triangles[:, i]] for i in range(3))
    return float(0.5 * np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])).sum())


def add_flat_checked(builder: MeshBuilder, polygon: Polygon, z: float, origin, colour) -> None:
    """mesh.add_flat, with the triangulation checked (covering_triangles)."""
    vertices, triangles = covering_triangles(polygon)
    if len(triangles):
        builder.add(np.column_stack([vertices - origin, np.full(len(vertices), z)]), (0, 0, 1), triangles, colour=colour)


# --- buildings ------------------------------------------------------------------------------------------------


def top_of(building: Building) -> float:
    """The height a building is drawn to: its roof, or for a pitched roof the eaves plus ROOF_SHARE of the rise."""
    if building.roof is not None:
        try:
            plan = _roof_plan(building, building.roof, building.polygon)
        except (GEOSException, ValueError):
            plan = None
        if plan is not None:
            return plan.eave + ROOF_SHARE * (plan.top - plan.eave)
    return building.height


def simplified_footprint(polygon: Polygon) -> Polygon:
    """The footprint with its small jogs smoothed away and small courtyards filled in; the area stays within a few per cent."""
    width = math.sqrt(polygon.area)
    tolerance = min(FOOTPRINT_TOLERANCE[1], max(FOOTPRINT_TOLERANCE[0], FOOTPRINT_SHARE * width))
    result = polygon
    for scale in (1.0, 0.5, 0.25):
        try:
            candidate = polygon.simplify(tolerance * scale, preserve_topology=True)
        except GEOSException:
            break
        if (
            isinstance(candidate, Polygon) and not candidate.is_empty and candidate.is_valid
            and abs(candidate.area - polygon.area) <= FOOTPRINT_AREA * polygon.area
        ):
            result = candidate
            break
    holes = [ring for ring in result.interiors if Polygon(ring).area >= HOLE_MIN]
    return result if len(holes) == len(result.interiors) else Polygon(result.exterior, holes)


def _covered(polygons: list[Polygon], tops: list[float], bases: list[float]) -> set[int]:
    """Which buildings lie (almost) wholly under another that is at least as tall and starts no higher: they add nothing but
    a second, coincident roof for the depth buffer to fight over."""
    if len(polygons) < 2:
        return set()
    shapes = np.array(polygons, dtype=object)
    first, second = STRtree(shapes).query(shapes, predicate="intersects")
    keep = first != second
    first, second = first[keep], second[keep]
    if not len(first):
        return set()
    try:
        shared = shapely.area(shapely.intersection(shapes[first], shapes[second]))
    except GEOSException:  # a footprint with a self-intersection: ask each pair alone and skip the ones that cannot be answered
        shared = np.zeros(len(first))
        for k, (i, j) in enumerate(zip(first.tolist(), second.tolist())):
            try:
                shared[k] = shapes[i].intersection(shapes[j]).area
            except GEOSException:
                pass
    areas = shapely.area(shapes)
    hidden: set[int] = set()
    for i, j, overlap in zip(first.tolist(), second.tolist(), shared.tolist()):
        # `i` is hidden by `j` when j covers it and is at least as tall; of two equal ones the earlier stays.
        if overlap >= COVERED * areas[i] and tops[j] >= tops[i] - 0.25 and bases[j] <= bases[i] + 0.25:
            if (tops[j], areas[j], -j) > (tops[i], areas[i], -i):
                hidden.add(i)
    return hidden


def roof_span(building: Building, footprints=None) -> tuple[float, float, object] | None:
    """(eaves, top, pitched roof or None) of a building whose shape the full tiles draw as more than a box: one drawn from
    the City's 3D model, or one with a pitched roof from its tags (`footprints`, the index of every building's footprint,
    finds the neighbours a mansard stands against). None for every other building, and for the kinds that have a shape of
    their own in the full tiles and a box here: a ballpark's parts, an open pavilion, a portico."""
    if building.shells:
        top = max(float(shell.triangles[:, :, 2].max()) for shell in building.shells)
        return wall_rise(building.shells) or top, top, None
    if building.roof is None or roof_shape(building.tags) or is_portico(building.tags) or stadium.part_plan(building) is not None:
        return None
    near = [] if footprints is None else [p for p in footprints.near(building.polygon.buffer(1.0)) if p is not building.polygon]
    plan = plan_roof(building, near)
    return None if plan is None else (plan.eave, plan.top, plan)


def stands_out(building: Building, footprints=None):
    """Whether a building keeps its real shape in the far copy, and if so its `roof_span`; else None. See SKYLINE_TOP."""
    span = roof_span(building, footprints)
    if span is None:
        return None
    eaves, top, _ = span
    return span if top >= TOWER or (top >= SKYLINE_TOP and top - eaves >= SKYLINE_RELIEF) else None


def add_model(builder: MeshBuilder, building: Building, origin) -> None:
    """A building drawn from the City's 3D model, as tiles.py draws it: every face of the model, the roofs in the roof colour
    and each wall face in the colour its facade fades to, and what the model leaves of the outline as a block."""
    style, bay = wall_style(building), facade_bay(building.tags)
    storey = storey_height(building.tags, wall_rise(building.shells) or building.height)
    roof = colour_bytes(building.roof_colour)
    for shell in building.shells:
        tri = shell.triangles.astype(np.float64)
        tri[:, :, 0] -= origin[0]
        tri[:, :, 1] -= origin[1]
        is_wall = shell.wall[shell.face]
        tops = tri[~is_wall]
        if len(tops):
            builder.add(tops.reshape(-1, 3), (0, 0, 1), np.arange(len(tops) * 3), colour=roof)
        sides = tri[is_wall]
        if not len(sides):
            continue
        floors, blank = wall_floors(sides, shell.face[is_wall], storey, style, bay)
        colours = np.empty((len(sides), 4), dtype=np.uint8)
        for count, plain in set(zip(floors.tolist(), blank.tolist())):
            # A face too short for a bay is left plain by the shader; every other fades to the tint of its kind of wall.
            colours[(floors == count) & (blank == plain)] = plain_wall_colour(building.wall_colour, wall_style(building)) if plain else far_wall_colour(building.wall_colour, int(count), style)
        builder.add(sides.reshape(-1, 3), (0, 0, 1), np.arange(len(sides) * 3), colour=np.repeat(colours, 3, axis=0))
    for piece in polygons_of(building.remainder) if building.remainder is not None else []:  # a wing the models do not cover
        floors = max(1, round(building.height / (storey or FLOOR_HEIGHT)))
        add_walls(builder, piece, 0.0, building.height, origin, far_wall_colour(building.wall_colour, floors, style))
        add_flat_checked(builder, piece, building.height, origin, roof)


def add_pitched(builder: MeshBuilder, building: Building, plan, origin) -> None:
    """A building under a pitched roof, as tiles.py draws it: its walls up to the eaves, the roof, and the wall between the two."""
    rise = plan.eave - building.min_height
    if rise > 0.05:  # a spire starts where the part below it ends
        floors = max(1, round(rise / (storey_height(building.tags, rise) or FLOOR_HEIGHT)))
        colour = plain_wall_colour(building.wall_colour, wall_style(building)) if windowless(building.tags) else far_wall_colour(building.wall_colour, floors, wall_style(building))
        add_walls(builder, building.polygon, building.min_height, plan.eave, origin, colour)
    shift = np.array([origin[0], origin[1], 0.0])
    _emit_roof(builder, plan.surface - shift, colour_bytes(building.roof_colour), 0, up=True)
    _emit_roof(builder, plan.fill - shift, plain_wall_colour(building.wall_colour, wall_style(building)), 0)


def add_buildings(builder: MeshBuilder, buildings: list[Building], origin, footprints=None, skyline: dict | None = None) -> None:
    """Every building of a tile as an extruded, simplified footprint with a flat roof, but for those that stand out, which
    keep their shape. See the module docstring. `skyline` is {id: `roof_span`} of the buildings that stand out, of every tile
    (a model drawn in one cell may cover a building of the next); without it, it is worked out for these buildings alone."""
    if skyline is None:
        skyline = {b.id: span for b in buildings if (span := stands_out(b, footprints)) is not None}
    kept: list[tuple[Building, float, float]] = []  # (building, bottom, top)
    for building in buildings:
        top = top_of(building)
        bottom = building.min_height
        if roof_shape(building.tags):  # an open roof on posts: a slab, not a block
            bottom = max(bottom, top - PAVILION_SLAB)
        if top - bottom < 0.2 or (building.polygon.area < SHED_AREA and top < SHED_HEIGHT):
            continue
        kept.append((building, bottom, top))
    hidden = _covered([b.polygon for b, _, _ in kept], [t for _, _, t in kept], [z for _, z, _ in kept])
    for index, (building, bottom, top) in enumerate(kept):
        if index in hidden or building.absorbed_by in skyline:  # ... or under a model that is drawn whole, here or in the next cell
            continue
        if building.id in skyline:
            plan = skyline[building.id][2]
            if plan is None:
                add_model(builder, building, origin)
            else:
                add_pitched(builder, building, plan, origin)
            continue
        # A building whose roof steps is one block per roof height, each from the ground (see tiers.py); one that stands partly
        # inside a taller block is what is left of it (see overlaps.py), so that the far copy has no two walls in one plane either.
        if building.tiers:
            blocks = [(polygon, bottom, block_top) for polygon, block_top in prisms(building.tiers)]
        elif building.pieces is not None:
            blocks = [(polygon, foot, block_top) for polygon, foot, block_top in building.pieces]
        else:
            blocks = [(building.polygon, bottom, top)]
        rise = (wall_rise(building.shells) if building.shells else None) or (building.height if building.tiers else top) - bottom
        storey = storey_height(building.tags, rise)  # as tiles.py counts the rows
        plain = windowless(building.tags) and not building.shells and not building.tiers  # no windows to darken it (tiles.py)
        for polygon, foot, block_top in blocks:
            footprint = simplified_footprint(polygon)
            floors = max(1, round((block_top - foot) / (storey or FLOOR_HEIGHT)))
            add_walls(builder, footprint, foot, block_top, origin, plain_wall_colour(building.wall_colour, wall_style(building)) if plain else far_wall_colour(building.wall_colour, floors, wall_style(building)))
            add_flat_checked(builder, footprint, block_top, origin, colour_bytes(building.roof_colour))


# --- trees ------------------------------------------------------------------------------------------------------


def add_crown(builder: MeshBuilder, shape: TreeShape, x: float, y: float, seed: int) -> None:
    """A tree as a card of two triangles, no trunk. (x, y) is relative to the cell's origin.

    The card stands east and up through the middle of the crown (it faces south), from the lowest foliage to the top and as
    wide as the crown. Its corners' texture coordinates are their offsets from that middle, in metres east and up: a corner
    less its offset is the middle, which is all the viewer needs to turn the card (web/src/crowns.ts). The colour's alpha says
    which shape to draw on it: CROWN_ROUND or CROWN_CONE."""
    cone = shape.form in CONE_FORMS
    radius = shape.crown_width / 2
    top, base = shape.height, min(shape.crown_base, shape.height * 0.8)
    middle, half = (top + base) / 2, (top - base) / 2
    tint = np.array([_vary(seed, 100, 0.06), _vary(seed, 101, 0.05), _vary(seed, 102, 0.07)])  # the tree's own, as in trees._finish
    colour = np.array(srgb_to_linear(shape.leaf)) * np.array(CROWN_SHADE["cone" if cone else "broad"]) * tint
    paint = np.array([*np.round(np.clip(colour, 0, 1) * 255), CROWN_CONE if cone else CROWN_ROUND], dtype=np.uint8)
    corners = np.array([(-radius, -half), (radius, -half), (radius, half), (-radius, half)])  # counter-clockwise seen from the south
    positions = np.column_stack([x + corners[:, 0], np.full(4, y), middle + corners[:, 1]])
    builder.add(positions, (0, -1, 0), [(0, 1, 2), (0, 2, 3)], uvs=corners, colour=paint)


def add_trees(builder: MeshBuilder, trees: list, origin) -> int:
    """The cards of the trees of a tile whose crown is wide enough, into a builder with texture coordinates; returns how many."""
    count = 0
    for tree in trees:
        seed = zlib.crc32(tree.id.encode())
        shape = describe(tree.tags, seed)
        if shape.crown_width >= TREE_MIN_CROWN:
            add_crown(builder, shape, tree.x - origin[0], tree.y - origin[1], seed)
            count += 1
    return count


# --- flat surfaces ----------------------------------------------------------------------------------------------


def _surface_pieces(ctx: Context, tile_box: Polygon, surfaces: dict) -> dict[tuple[str, str], list[Polygon]]:
    """The tile's partition regrouped into the cell's layers, each a list of polygons by colour: (layer, colour) -> polygons."""
    keyed: dict[tuple[str, str], list[Polygon]] = defaultdict(list)
    ground = keyed[("lod_ground", GROUND)]
    for polygon, cover in surfaces["ground"]:  # sidewalk (the ground's own colour) and paved lots (yards.py)
        keyed[("lod_ground", COVERS["ground"]["lot"] if cover == LOT else GROUND)].append(polygon)
    ground += [polygon for polygon, _ in surfaces["rail"]]
    for polygon, cover in surfaces["paths"]:
        # Only wide paved areas (plazas, wharves, big pedestrian streets) are worth their own colour from afar.
        wide = polygon.buffer(-PLAZA_RADIUS, quad_segs=2).buffer(PLAZA_RADIUS, quad_segs=2).intersection(polygon)
        if wide.is_empty:
            ground.append(polygon)
            continue
        keyed[("lod_ground", PATHS.get(cover) or PATHS["paved"])] += polygons_of(wide)
        ground += polygons_of(polygon.difference(wide))
    for polygon, _ in surfaces["roads"]:
        keyed[("lod_roads", ROAD)].append(polygon)
    for polygon, cover in surfaces["water"]:
        keyed[("lod_water", COVERS["water"].get(cover) or COVERS["water"]["open"])].append(polygon)
    for polygon, _ in surfaces["beds"]:
        keyed[("lod_green", COVERS["green"]["garden"])].append(polygon)

    parks = [
        area.polygon for area, kind, size in ctx.named
        if kind in MULCH_PARKS and size >= PARK_MIN and area.polygon.intersects(tile_box)
    ]
    parkland = unary_union(parks) if parks else None
    if parkland is not None:
        shapely.prepare(parkland)
    for polygon, cover in surfaces["green"]:
        colour = COVERS["green"].get(cover) or COVERS["green"]["lawn"]
        if parkland is not None and cover in ("lawn", "grass") and polygon.intersects(parkland):
            inside = polygon.intersection(parkland)
            keyed[("lod_green", PARK_LAWN)] += polygons_of(inside)
            keyed[("lod_green", colour)] += polygons_of(polygon.difference(parkland))
        else:
            keyed[("lod_green", colour)].append(polygon)
    return keyed


def simplify_coverage(pieces: list[tuple[Polygon, tuple[str, str]]]) -> list[tuple[Polygon, tuple[str, str]]]:
    """Simplify polygons that tile a square together, as a coverage: an edge two of them share is simplified once and stays
    shared, so no gap opens between them and none overlaps another. The square's own outline is kept."""
    if len(pieces) < 2:
        return pieces
    try:
        out = shapely.coverage_simplify(np.array([p for p, _ in pieces], dtype=object), SURFACE_TOLERANCE, simplify_boundary=False)
    except GEOSException:  # an odd coverage: simplify each alone, which can leave slivers but never fails
        out = [p.simplify(SURFACE_TOLERANCE * 0.5, preserve_topology=True) for p, _ in pieces]
    return [(piece, key) for piece, (_, key) in zip(out, pieces) if piece is not None and not piece.is_empty]


def add_surfaces(land: MeshBuilder, water: MeshBuilder, ctx: Context, tile_box: Polygon, origin) -> None:
    """The cell's flat surfaces (ground, lawn, carriageways, and water into `water`), none overlapping another."""
    surfaces = _partition(ctx, tile_box)
    keyed = _surface_pieces(ctx, tile_box, surfaces)
    ground_key = ("lod_ground", GROUND)
    # One polygon list per colour; a small piece of anything but the ground is folded into the ground.
    pieces: list[tuple[Polygon, tuple[str, str]]] = []
    folded = list(keyed[ground_key])
    for key, polygons in keyed.items():
        if key == ground_key or not polygons:
            continue
        for polygon in polygons_of(unary_union(polygons)):
            if polygon.area < MIN_SURFACE:
                folded.append(polygon)
            else:
                pieces.append((polygon, key))
    if folded:
        pieces += [(polygon, ground_key) for polygon in polygons_of(unary_union(folded))]
    for polygon, (layer, colour) in simplify_coverage(pieces):
        for part in polygons_of(polygon):
            if part.area >= 0.5:
                wet = layer == "lod_water"
                add_flat_checked(water if wet else land, part, WATER_Z if wet else 0.0, origin, colour_bytes(colour))


# --- cells and files --------------------------------------------------------------------------------------------


def skyline_of(ctx: Context) -> dict:
    """{id: `roof_span`} of every building of the area that keeps its real shape in the far copy (`stands_out`)."""
    return {b.id: span for cell in ctx.buildings.values() for b in cell if (span := stands_out(b, ctx.footprints)) is not None}


def build_cell(ctx: Context, tx: int, ty: int, skyline: dict | None = None) -> list[tuple[Mesh, Material]]:
    """The layers of the simplified cell of base tile (tx, ty), as meshes in the tile's own frame; empty if there is nothing.
    `skyline` is `skyline_of(ctx)`, worked out once for all the cells."""
    bounds = world.tile_bounds(tx, ty)
    origin = np.array(bounds[:2])
    builders = {name: MeshBuilder(name, uvs=name in UVS, colours=True) for name in LAYER_ORDER}
    add_surfaces(builders["lod_land"], builders["lod_water"], ctx, shapely.box(*bounds), origin)
    add_buildings(builders["lod_land"], ctx.buildings.get((tx, ty), []), origin, ctx.footprints, skyline)
    add_trees(builders["lod_trees"], ctx.trees.get((tx, ty), []), origin)
    if ctx.spans is not None:  # a raised bridge is a landmark from afar: its deck and sides, in one colour (see spans.py)
        ctx.spans.add(builders["lod_land"], (tx, ty), "far", origin)
    return [(builders[name].finish(), MATERIALS[name]) for name in LAYER_ORDER if not builders[name].empty]


def super_tile(tx: int, ty: int) -> tuple[int, int]:
    """The super tile a base tile belongs to."""
    return tx // SUPER, ty // SUPER


def build(ctx: Context, tiles: list[tuple[int, int]], out_dir: Path) -> dict:
    """Write the levels of detail of `tiles` into `<out_dir>/lod1/`. Returns the tileset's `extras["lod"]` and the totals."""
    started = time.perf_counter()
    target = out_dir / DIRECTORY
    shutil.rmtree(target, ignore_errors=True)
    target.mkdir(parents=True)
    size = world.TILE_SIZE
    files: dict[tuple[int, int], list] = defaultdict(list)
    triangles = 0
    skyline = skyline_of(ctx)
    for number, (tx, ty) in enumerate(sorted(tiles), 1):
        layers = build_cell(ctx, tx, ty, skyline)
        print(f"\r  lod cell {number}/{len(tiles)}", end="", flush=True)
        if not layers:  # nothing in the cell: no node
            continue
        sx, sy = super_tile(tx, ty)
        translation = ((tx - SUPER * sx) * size, 0.0, -((ty - SUPER * sy) * size))  # glTF axes: x east, y up, z south
        files[(sx, sy)].append(((tx, ty), (f"cell_{tx}_{ty}", translation, layers)))
        triangles += sum(len(mesh.indices) // 3 for mesh, _ in layers)
    print()
    entries = []
    for (sx, sy), cells in sorted(files.items()):
        uri = f"{DIRECTORY}/{sx}_{sy}.glb"
        write_glb_cells(
            out_dir / uri, [cell for _, cell in cells], ATTRIBUTION, extras={"lod": LEVEL, "super": [sx, sy]}
        )
        entries.append({"uri": uri, "super": [sx, sy], "cells": [list(key) for key, _ in cells]})
    megabytes = sum(f.stat().st_size for f in target.glob("*.glb")) / 1e6
    seconds = time.perf_counter() - started
    print(f"  levels of detail: {len(entries)} files, {triangles:,} triangles, {megabytes:.1f} MB, {seconds:.0f} s; {len(skyline):,} buildings keep their shape")
    return {
        "extras": {"levels": [{"level": LEVEL, "super": SUPER, "tiles": entries}]},
        "files": len(entries),
        "cells": sum(len(e["cells"]) for e in entries),
        "triangles": triangles,
        "skyline": len(skyline),
        "megabytes": round(megabytes, 1),
        "seconds": round(seconds, 1),
    }
