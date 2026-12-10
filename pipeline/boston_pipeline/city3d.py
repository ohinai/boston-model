"""The City of Boston's 3D building models: real roofs.

The Planning Department's 3D Smart Model (https://www.bostonplans.org/3d-data-maps/3d-smart-model/3d-data-download, PDDL) has one
OBJ file per building, 86% of them made by CyberCity 3D from aerial photographs with the roof's real shape: hips, gables, mansards,
a tower on a podium, set-backs. docs/CITY_3D_MODEL.md is the study of what the files hold and how they sit on OpenStreetMap;
this module reads them and `apply` (below) gives the OpenStreetMap buildings they match a `shell`: the model's roofs and walls
in world metres above the ground, which tiles.py draws in place of the building's extruded outline. It is switched on by
`extra_sources = ["city3d"]` in the area's table in areas.toml, and off by deleting that word.

A model's z is absolute (NAVD88-like feet), so its height above the ground needs the ground: the city publishes a 2011 terrain mesh
for each tile in the same frame (`Terrain`), and a model stands on the terrain's median round its outline. The survey of roof-break
parts has a ground elevation too (`GRND_ELEV_2010`) but covers no part of Allston or Brighton, where the models do.

The files are in State Plane feet (EPSG:2249) offset from a local origin, the world frame's own projection, so no reprojection is
needed, only the arithmetic in `to_world` and a shift of 0.11 m east and 0.68 m north that puts them where OpenStreetMap's
buildings sit in this project's frame (it reads WGS84 as NAD83; the study measured the shift on 392 matched buildings).

A model is a triangle soup: roofs and walls are not told apart, the walls run from the roof outline to well below the ground, there
is no floor, and neighbouring parts overlap. `faces` turns it into flat faces: triangles on one plane are joined, so two walls drawn
on top of each other become one, and each wall face can carry the facade shader's UVs as a whole.
"""

from __future__ import annotations

import io
import json
import math
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

import mapbox_earcut as earcut
import numpy as np
import shapely
from shapely.geometry import Polygon

from . import world

FT = 1200.0 / 3937.0  # metres in a US survey foot
LOCAL_FT = (731_100.0, 2_902_900.0)  # the OBJ frame's origin in State Plane feet (east, north)
SHIFT = (0.11, 0.68)  # metres: the model's frame to this project's (study section 5)
CREDIT = "City of Boston Planning Department 3D model"
FILE = "city3d.npz"

WALL_NZ = 0.1  # a triangle whose normal tilts less than this from the horizontal is a wall; steeper slopes up are roofs
PLANE_ANGLE = 1.0  # degrees: a triangle whose normal is within this of a plane's lies in the plane if its corners are also this close
PLANE_OFFSET = 0.1  # metres from the plane
SNAP = 0.001  # metres: corners closer than this are one corner
MIN_TRIANGLE = 1e-4  # m²
KEEP_STATUS = ("Current", "Approved Demo", "Complete")  # a building that stands (History is gone; the rest are proposals)
MIN_FOOTPRINT = 28.0  # m² (300 ft²): a stoop or a shed is not worth a model
PLAIN_NZ = 0.999  # a roof face flatter than this is flat
INVERTED_MAX = 0.05  # a model whose walls on its outline face inward over more than this share of its wall area is drawn nowhere


def to_world(x_ft, y_ft):
    """OBJ coordinates (feet from the local origin) to world metres, in this project's frame (east, north)."""
    return (
        (np.asarray(x_ft, float) + LOCAL_FT[0]) * FT - world.ORIGIN_E + SHIFT[0],
        (np.asarray(y_ft, float) + LOCAL_FT[1]) * FT - world.ORIGIN_N + SHIFT[1],
    )


def parse_obj(text: str) -> np.ndarray:
    """Triangles (n, 3, 3) from OBJ text, in world metres (x east, y north, z up and absolute: NAVD88-like, not above ground).
    A face with more than three corners is fanned."""
    vertices: list[list[float]] = []
    triangles: list[tuple[int, ...]] = []
    for line in text.splitlines():
        if line.startswith("v "):
            vertices.append([float(t) for t in line.split()[1:4]])
        elif line.startswith("f "):
            corners = [int(t.split("/")[0]) - 1 for t in line.split()[1:]]
            for k in range(1, len(corners) - 1):
                triangles.append((corners[0], corners[k], corners[k + 1]))
    if not vertices or not triangles:
        return np.zeros((0, 3, 3))
    v = np.asarray(vertices, float)
    x, y = to_world(v[:, 0], v[:, 1])
    metric = np.column_stack([x, y, v[:, 2] * FT])
    return metric[np.asarray(triangles, int)]


# ---------------------------------------------------------------------------------------------------- flat faces


@dataclass
class Faces:
    """A model as flat faces: triangles with the face each belongs to and what the face is."""

    triangles: np.ndarray  # (n, 3, 3) world metres, z absolute
    face: np.ndarray  # (n,) int32: the face's number in this model, from 0
    wall: np.ndarray  # (faces,) bool: whether the face is vertical (else a roof, flat or sloped)


def _normals(tri: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(cross, axis=1) / 2
    return cross / np.maximum(2 * area, 1e-12)[:, None], area


def _triangulated(polygon: Polygon) -> tuple[np.ndarray, np.ndarray]:
    """Vertices (n, 2) and counter-clockwise triangles (m, 3) of a polygon with holes, without the thin ones."""
    rings = [np.asarray(polygon.exterior.coords)[:-1]] + [np.asarray(r.coords)[:-1] for r in polygon.interiors]
    vertices = np.concatenate(rings)[:, :2].astype(np.float64)
    ends = np.cumsum([len(r) for r in rings]).astype(np.uint32)
    triangles = earcut.triangulate_float64(vertices, ends).reshape(-1, 3).astype(np.int64)
    if not len(triangles):
        return vertices, triangles
    a, b, c = (vertices[triangles[:, i]] for i in range(3))
    cross = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    triangles[cross < 0] = triangles[cross < 0][:, ::-1]
    return vertices, triangles[np.abs(cross) > 1e-9]


def _pieces(geometry) -> list[Polygon]:
    return [g for g in getattr(geometry, "geoms", [geometry]) if isinstance(g, Polygon) and not g.is_empty and g.area > 1e-6]


def _planes(normal: np.ndarray, corners: np.ndarray, area: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Which triangles lie in one plane: a number for each triangle (those with one number are one flat face), and for each
    number the triangle that gave the plane.

    `normal` is each triangle's unit normal and `corners` its three corners: in plan alone for walls (two numbers each: a
    wall's plane is vertical), in space for roofs. The largest triangle not yet placed gives the next plane, and every
    triangle not yet placed whose normal is within PLANE_ANGLE of that triangle's and whose corners all lie within
    PLANE_OFFSET of its plane is in it. So making a face flat moves no corner further than that.

    The distance is measured from the plane. It was first taken as each triangle's own offset from the world's origin,
    rounded: a hair between two normals is metres at 2 km, so the triangles of one wall fell into different faces, and
    triangles of walls metres apart into one, which was then flattened to their mean. Half of a tower's wall stood 5 m
    behind the other half, and the street showed through the gap."""
    group = np.full(len(area), -1, np.int64)
    seeds: list[int] = []
    left = np.argsort(-area, kind="stable")
    near = math.cos(math.radians(PLANE_ANGLE))
    while len(left):
        seed = int(left[0])
        depth = corners[left] @ normal[seed]  # (triangles left, 3): each corner's distance along the plane's normal
        inside = (normal[left] @ normal[seed] >= near) & (np.abs(depth - depth[0].mean()).max(axis=1) <= PLANE_OFFSET)
        inside[0] = True  # (a wall that leans is not in its own vertical plane)
        group[left[inside]] = len(seeds)
        seeds.append(seed)
        left = left[~inside]
    return group, seeds


def faces(tri: np.ndarray) -> tuple[Faces, list[Polygon]]:
    """Join the triangles that lie in one plane into faces (`_planes`) and triangulate each face again.

    Down-facing triangles (the underside of an eave) are dropped. A face is a wall when its normal is horizontal to within
    WALL_NZ; its triangles are made in the wall's own plane, so a wall is exactly vertical. A roof face is a plane fitted to
    its corners. Returns the faces and the roof's outline on the ground, one polygon per roof face (the model's footprint is their union).
    """
    normal, area = _normals(tri)
    keep = area >= MIN_TRIANGLE
    tri, normal, area = tri[keep], normal[keep], area[keep]
    up = normal[:, 2] >= WALL_NZ
    wall = np.abs(normal[:, 2]) < WALL_NZ
    out_tri: list[np.ndarray] = []
    out_face: list[np.ndarray] = []
    out_wall: list[bool] = []
    outline: list[Polygon] = []

    def emit(corners: np.ndarray, is_wall: bool) -> None:
        out_tri.append(corners)
        out_face.append(np.full(len(corners), len(out_wall), np.int32))
        out_wall.append(is_wall)

    # Roofs: group by plane, join in plan, fit the plane, triangulate.
    if up.any():
        t = tri[up]
        group, seeds = _planes(normal[up], t, area[up])
        for g in range(len(seeds)):
            members = t[group == g]
            joined = shapely.union_all(shapely.set_precision(shapely.polygons(members[:, :, :2]), SNAP))
            points = members.reshape(-1, 3)
            design = np.column_stack([points[:, 0], points[:, 1], np.ones(len(points))])
            coeff, *_ = np.linalg.lstsq(design, points[:, 2], rcond=None)
            for piece in _pieces(joined):
                outline.append(piece)
                vertices, triangles = _triangulated(piece)
                if not len(triangles):
                    continue
                z = vertices[:, 0] * coeff[0] + vertices[:, 1] * coeff[1] + coeff[2]
                emit(np.column_stack([vertices, z])[triangles], False)

    # Walls: group by vertical plane, join in the wall's own plane (along, up), triangulate there and stand it back up.
    # The wall faces the way its largest triangle does and stands at the mean of its triangles, weighted by their size.
    if wall.any():
        t, n = tri[wall], normal[wall]
        horizontal = n[:, :2] / np.maximum(np.linalg.norm(n[:, :2], axis=1), 1e-12)[:, None]
        group, seeds = _planes(horizontal, t[:, :, :2], area[wall])
        for g, seed in enumerate(seeds):
            members = t[group == g]
            nx, ny = horizontal[seed]
            tangent = np.array([-ny, nx])
            along = members[:, :, :2] @ tangent
            plane = float(np.average((members[:, :, 0] * nx + members[:, :, 1] * ny).mean(axis=1), weights=area[wall][group == g]))
            flat = np.stack([along, members[:, :, 2]], axis=2)  # (k, 3, 2): ccw seen from outside, since tangent x up = normal
            # Triangles may be wound either way in the file; the polygons do not care.
            joined = shapely.union_all(shapely.set_precision(shapely.polygons(flat), SNAP))
            for piece in _pieces(joined):
                vertices, triangles = _triangulated(piece)
                if not len(triangles):
                    continue
                x = vertices[:, 0] * tangent[0] + plane * nx
                y = vertices[:, 0] * tangent[1] + plane * ny
                emit(np.column_stack([x, y, vertices[:, 1]])[triangles], True)

    if not out_tri:
        return Faces(np.zeros((0, 3, 3)), np.zeros(0, np.int32), np.zeros(0, bool)), []
    return Faces(np.concatenate(out_tri), np.concatenate(out_face), np.asarray(out_wall)), outline


def shape_of(found: Faces) -> str:
    """"flat" for a single flat roof (a plain extrusion), "stepped" for several flat levels, "pitched" for any roof that slopes."""
    roofs = found.triangles[~found.wall[found.face]]
    if not len(roofs):
        return "flat"
    normal, area = _normals(roofs)
    sloped = normal[:, 2] < PLAIN_NZ
    if area[sloped].sum() >= 0.1 * area.sum():
        return "pitched"
    levels = np.round(roofs[:, :, 2].mean(axis=1) / 0.25) * 0.25
    heavy = {level for level in np.unique(levels) if area[levels == level].sum() >= 0.02 * area.sum()}
    return "stepped" if len(heavy) >= 2 else "flat"


# ------------------------------------------------------------------------------------------------------- the models


@dataclass
class Model:
    """One building's 3D model, as flat faces."""

    id: str  # the city's Model_ID: BOS- and 15 characters
    name: str | None
    cred: str  # who made it: "CyberCity 3D", "Planning Department Urban Design", ...
    lod: float | None
    status: str
    shape: str  # "stepped" or "pitched" (see shape_of); a single flat roof is not kept
    triangles: np.ndarray  # (n, 3, 3) float32, world metres, z absolute
    face: np.ndarray  # (n,) int32
    wall: np.ndarray  # (faces,) bool
    footprint: object  # shapely Polygon or MultiPolygon: the roofs' outline on the ground, world metres

    @property
    def found(self) -> Faces:
        return Faces(self.triangles, self.face, self.wall)


class Skip(Exception):
    """A model that is not worth drawing; the message says why."""


def inverted_share(found: Faces, footprint) -> float:
    """The share of the wall area whose outward side is inside the footprint. In a few models some walls are wound the wrong
    way round, and a wall seen from its back is not drawn: a hole in the building."""
    walls = found.triangles[found.wall[found.face]].astype(np.float64)
    if not len(walls):
        return 0.0
    normal, area = _normals(walls)
    middle = walls.mean(axis=1)
    ahead = shapely.points(middle[:, 0] + 0.3 * normal[:, 0], middle[:, 1] + 0.3 * normal[:, 1])
    behind = shapely.points(middle[:, 0] - 0.3 * normal[:, 0], middle[:, 1] - 0.3 * normal[:, 1])
    inward = shapely.contains(footprint, ahead) & ~shapely.contains(footprint, behind)
    return float(area[inward].sum() / max(area.sum(), 1e-9))


def read_model(obj_text: str, meta: dict) -> Model:
    """A Model from the OBJ text and the catalog row (or the JSON in the model's zip); raises Skip if it is not worth drawing:
    not a standing building, too small, a single flat roof (the extruded outline already draws that), or walls turned inside out."""
    if meta.get("StructType") != "Building" or meta.get("Status") not in KEEP_STATUS:
        raise Skip("not a standing building")
    tri = parse_obj(obj_text)
    if not len(tri):
        raise Skip("unreadable")
    found, outline = faces(tri)
    if not len(found.triangles) or not outline:
        raise Skip("no roof")
    footprint = shapely.union_all(outline)
    if footprint.area < MIN_FOOTPRINT:
        raise Skip("small")
    shape = shape_of(found)
    if shape == "flat":
        raise Skip("flat")
    if inverted_share(found, footprint) > INVERTED_MAX:
        raise Skip("walls inside out")
    try:
        lod = float(meta.get("Model_LOD"))
    except (TypeError, ValueError):
        lod = None
    return Model(
        str(meta["Model_ID"]), meta.get("Name") or None, str(meta.get("Model_Cred") or ""), lod, str(meta["Status"]), shape,
        found.triangles.astype(np.float32), found.face, found.wall, footprint,
    )


def read_tile(source, box: tuple[float, float, float, float] | None = None, progress=None) -> tuple[list[Model], dict]:
    """The models worth drawing in one tile's zip (`source`: a path or file object), and counts of what was set aside.

    `box` is (west, south, east, north) in world metres: models whose centre lies outside are skipped without being opened.
    The zip holds `catalog.csv` (one row per model) and `objz/<Model_ID>_OBJ.zip`, one nested zip per model.
    """
    import csv

    counts = {"models": 0, "not a standing building": 0, "outside": 0, "extruded": 0, "unreadable": 0, "small": 0, "flat": 0, "no roof": 0, "walls inside out": 0, "kept": 0}
    models: list[Model] = []
    with zipfile.ZipFile(source) as outer:
        names = set(outer.namelist())
        with outer.open("catalog.csv") as handle:
            rows = list(csv.DictReader(io.TextIOWrapper(handle, encoding="utf-8-sig")))
        for number, row in enumerate(rows):
            counts["models"] += 1
            if row.get("StructType") != "Building" or row.get("Status") not in KEEP_STATUS:
                counts["not a standing building"] += 1
                continue
            if "pbcGIS" in (row.get("Model_Cred") or ""):  # "Extruded from 2012 Photogrammetric Footprints": a plain block
                counts["extruded"] += 1
                continue
            try:
                x, y = (float(c) for c in to_world(float(row["Centr_X_Ft"]), float(row["Centr_Y_Ft"])))
            except (KeyError, TypeError, ValueError):
                counts["unreadable"] += 1
                continue
            if box is not None and not (box[0] <= x <= box[2] and box[1] <= y <= box[3]):
                counts["outside"] += 1
                continue
            entry = f"objz/{row['Model_ID']}_OBJ.zip"
            if entry not in names:
                counts["unreadable"] += 1
                continue
            try:
                with zipfile.ZipFile(io.BytesIO(outer.read(entry))) as inner:
                    obj = next(n for n in inner.namelist() if n.endswith(".obj"))
                    model = read_model(inner.read(obj).decode("utf-8", "replace"), row)
            except Skip as why:
                counts[str(why)] = counts.get(str(why), 0) + 1
                continue
            except (zipfile.BadZipFile, StopIteration, KeyError, ValueError):
                counts["unreadable"] += 1
                continue
            models.append(model)
            counts["kept"] += 1
            if progress and number % 200 == 0:
                progress(number, len(rows))
    return models, counts


def read_terrain_tile(source, rect: tuple[float, float, float, float]) -> np.ndarray:
    """The triangles (n, 3, 3) of a terrain tile's mesh that touch `rect` (west, south, east, north, world metres)."""
    with zipfile.ZipFile(source) as z:
        name = next(n for n in z.namelist() if n.lower().endswith(".obj"))
        tri = parse_obj(z.read(name).decode("utf-8", "replace"))
    keep = (
        (tri[:, :, 0].max(axis=1) >= rect[0]) & (tri[:, :, 0].min(axis=1) <= rect[2])
        & (tri[:, :, 1].max(axis=1) >= rect[1]) & (tri[:, :, 1].min(axis=1) <= rect[3])
    )
    return tri[keep].astype(np.float32)


def save(models: list[Model], dest: Path, release: str = "", terrain: np.ndarray | None = None) -> None:
    """Write the models, and the terrain's triangles, to one compressed file: the triangles of all the models one after another, with offsets."""
    meta = [{"id": m.id, "name": m.name, "cred": m.cred, "lod": m.lod, "status": m.status, "shape": m.shape} for m in models]
    t_start = np.cumsum([0] + [len(m.triangles) for m in models])
    f_start = np.cumsum([0] + [len(m.wall) for m in models])
    wkb = [shapely.to_wkb(m.footprint) for m in models]
    w_start = np.cumsum([0] + [len(b) for b in wkb])
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        dest,
        meta=np.frombuffer(json.dumps({"release": release, "models": meta}).encode("utf-8"), np.uint8),
        triangles=np.concatenate([m.triangles for m in models]) if models else np.zeros((0, 3, 3), np.float32),
        face=np.concatenate([m.face for m in models]) if models else np.zeros(0, np.int32),
        wall=np.concatenate([m.wall for m in models]) if models else np.zeros(0, bool),
        t_start=t_start, f_start=f_start, w_start=w_start,
        wkb=np.frombuffer(b"".join(wkb), np.uint8),
        terrain=np.zeros((0, 3, 3), np.float32) if terrain is None else np.asarray(terrain, np.float32),
    )


def load_terrain(path: Path) -> Terrain:
    """The terrain `save` wrote beside the models (empty if there is none)."""
    with np.load(path) as data:
        return Terrain(data["terrain"] if "terrain" in data.files else np.zeros((0, 3, 3), np.float32))


def load(path: Path) -> tuple[list[Model], str]:
    """The models `save` wrote, and the release the files came from."""
    with np.load(path) as data:
        header = json.loads(bytes(data["meta"]).decode("utf-8"))
        triangles, face, wall = data["triangles"], data["face"], data["wall"]
        t_start, f_start, w_start, wkb = data["t_start"], data["f_start"], data["w_start"], bytes(data["wkb"])
    models = []
    for i, row in enumerate(header["models"]):
        models.append(
            Model(
                row["id"], row["name"], row["cred"], row["lod"], row["status"], row["shape"],
                triangles[t_start[i] : t_start[i + 1]], face[t_start[i] : t_start[i + 1]], wall[f_start[i] : f_start[i + 1]],
                shapely.from_wkb(wkb[w_start[i] : w_start[i + 1]]),
            )
        )
    return models, header.get("release", "")


# ------------------------------------------------------------------------------------------------- matching to the map

MIN_SUPPORT = 0.5  # a model is drawn only where OpenStreetMap has buildings under at least this share of it
REMAINDER_OPEN = 0.75  # metres: what is left of an outline round its models narrower than twice this is a gap between two outlines, not a wing
REMAINDER_MIN = 25.0  # m²: a wing of an outline left uncovered smaller than this is not drawn
HIDE_COVER = 0.5  # an OpenStreetMap building the models cover this much is not drawn as an outline of its own
DUPLICATE = 0.5  # two models overlapping this share of the smaller are one building modelled twice
HEIGHT_SLACK = 2.5  # metres: a height the map or the survey gives must lie within this of the model's roof, eave to top
GROUND_STEP = 4.0  # metres between the points of a building's outline where the ground is read
GROUND_SAMPLES = 120  # at most
STATUS_RANK = {"Complete": 0, "Current": 1, "Approved Demo": 2}


@dataclass
class Shell:
    """A model placed on the ground: the triangles with z in metres above the ground (never below 0), as `faces` made them."""

    model: str
    triangles: np.ndarray  # (n, 3, 3) float32, world metres
    face: np.ndarray
    wall: np.ndarray


def clip_above(tri: np.ndarray, face: np.ndarray, z0: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """The part of each triangle at or above height z0, as triangles (a triangle cut by the plane becomes one or two)."""
    z = tri[:, :, 2] - z0
    below = z < 0
    count = below.sum(axis=1)
    out_t, out_f = [tri[count == 0]], [face[count == 0]]
    for n_below in (1, 2):
        idx = np.nonzero(count == n_below)[0]
        if not len(idx):
            continue
        t, zz, b = tri[idx], z[idx], below[idx]
        odd = np.argmax(b if n_below == 1 else ~b, axis=1)  # the one vertex on its own side of the plane
        order = (odd[:, None] + np.arange(3)) % 3
        t = np.take_along_axis(t, order[:, :, None], axis=1)
        zz = np.take_along_axis(zz, order, axis=1)
        a, b2, c = t[:, 0], t[:, 1], t[:, 2]
        ab = a + (zz[:, 0] / (zz[:, 0] - zz[:, 1]))[:, None] * (b2 - a)
        ac = a + (zz[:, 0] / (zz[:, 0] - zz[:, 2]))[:, None] * (c - a)
        ab[:, 2] = ac[:, 2] = z0
        if n_below == 2:  # a is above the plane: one triangle
            out_t.append(np.stack([a, ab, ac], axis=1))
            out_f.append(face[idx])
        else:  # a is below: the quad ab, b, c, ac
            out_t += [np.stack([ab, b2, c], axis=1), np.stack([ab, c, ac], axis=1)]
            out_f += [face[idx], face[idx]]
    return np.concatenate(out_t), np.concatenate(out_f)


def roof_levels(model: Model, ground: float) -> tuple[float, float, float]:
    """Heights above `ground` of the model's roof: its lowest eave (the level 5% of the roof area lies at or below), the level
    half the roof area lies at or below, and its highest point. Metres."""
    roofs = model.triangles[~model.wall[model.face]].astype(np.float64)
    _, area = _normals(roofs)
    z = roofs[:, :, 2].mean(axis=1) - ground
    order = np.argsort(z)
    cumulative = np.cumsum(area[order]) / max(area.sum(), 1e-9)

    def at(share: float) -> float:
        return float(z[order][min(int(np.searchsorted(cumulative, share)), len(z) - 1)])

    return at(0.05), at(0.5), float(roofs[:, :, 2].max() - ground)


class Terrain:
    """The ground: the city's 2011 terrain mesh, triangles in world metres with z in the models' own datum (a triangulated surface
    about 20 m between corners, made from the same survey as the models, so a model's z less the terrain's z is its height above
    the ground)."""

    def __init__(self, triangles: np.ndarray):
        self.triangles = np.asarray(triangles, np.float32)
        t = self.triangles.astype(np.float64)
        flat = t[:, :, :2]
        design = np.concatenate([flat, np.ones((len(t), 3, 1))], axis=2)  # z = a x + b y + c through the three corners
        usable = np.abs(np.linalg.det(design)) > 1e-6
        self._plane = np.zeros((len(t), 3))
        self._plane[usable] = np.linalg.solve(design[usable], t[usable][:, :, 2][:, :, None])[:, :, 0]
        polygons = shapely.polygons(flat)
        polygons[~usable] = None
        self._tree = shapely.STRtree(polygons)

    def at(self, x, y) -> np.ndarray:
        """The ground's z at each point, NaN where the mesh does not reach."""
        x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
        out = np.full(x.shape, np.nan)
        if not len(self.triangles) or not x.size:
            return out
        point, triangle = self._tree.query(shapely.points(x, y), predicate="intersects")
        out[point] = self._plane[triangle, 0] * x[point] + self._plane[triangle, 1] * y[point] + self._plane[triangle, 2]
        return out

    def under(self, footprint) -> float | None:
        """The ground at the foot of a building: the median over its outline, sampled every few metres, of the points the mesh reaches
        (the walls stand on the outline; a slope under a building is levelled to the middle of it, and the model's walls run
        some metres below ground, so they still reach it). None if the mesh does not reach the outline."""
        edge = np.unique(shapely.get_coordinates(shapely.segmentize(footprint.boundary, GROUND_STEP)), axis=0)  # a ring repeats its first point
        if len(edge) > GROUND_SAMPLES:
            edge = edge[np.linspace(0, len(edge) - 1, GROUND_SAMPLES).astype(int)]
        z = self.at(edge[:, 0], edge[:, 1])
        z = z[~np.isnan(z)]
        return float(np.median(z)) if len(z) else None


def eligible(building) -> bool:
    """Whether a model may replace this building's extruded outline: not one the pipeline draws by hand (a stadium's stand, an
    open pavilion, a bandstand), not one whose roof the map describes, not a fix's, not one that starts above the ground."""
    from . import pavilions, playgrounds, porticos, stadium

    return (
        building.roof is None and building.min_height < 0.5 and building.height_source != "override"
        and building.tags.get("building") != "roof" and stadium.part_plan(building) is None
        and pavilions.roof_shape(building.tags) is None and playgrounds.open_structure(building) is None
        and not porticos.is_portico(building.tags)
    )


# ---------------------------------------------------------------------------------- one model, several parts of the map

SHARE_INSET = 0.4  # metres in from a wall: where the part of the map that the wall belongs to is looked for
SHARE_NEAR = 3.0  # a piece of the model outside every outline goes to the nearest outline within this, else to the first
SHARE_MIN = 0.02  # m2: a smaller piece is a sliver between two outlines and is dropped
SHARE_STEP = 0.3  # metres: a face that starts this far under a raised part's foot is not that part's to replace


def share(tri: np.ndarray, face: np.ndarray, wall: np.ndarray, owners: list, blocked: list = ()) -> list[tuple[np.ndarray, np.ndarray]]:
    """Cut a placed model among the outlines it covers: for each of `owners` (polygons, world metres) the triangles of the
    model that stand over it and their face numbers. A roof face is cut in plan along the outlines; a wall face is cut by
    vertical lines where the wall, taken SHARE_INSET inside the building, passes from one outline to the next, so the wall
    of a tower belongs to the tower and not to the roof it rises from. `blocked` is (polygon, foot, top) triples: the parts
    of the map that draw their own shape there (a dome a fix describes, a portico), and the heights between which they
    stand in for the model. A face of the model over one that starts between those heights is dropped; one that starts
    lower is the building under a raised part, and one that starts at the part's top or above is what stands on it (the
    wall over a portico), and both stay. A wall that starts within them and rises past the top of a part on the ground is
    cut at that top, and what is above stays. Where outlines overlap, the smallest has the piece; a piece over none goes to the
    nearest. Face numbers are kept, so `Shell.wall` still says what each is."""
    zones = list(owners) + [polygon for polygon, _, _ in blocked]
    foot = [0.0] * len(owners) + [float(low) for _, low, _ in blocked]
    head = [math.inf] * len(owners) + [float(high) for _, _, high in blocked]
    tree = shapely.STRtree(zones)
    size = [zone.area for zone in zones]
    out_t: list[list[np.ndarray]] = [[] for _ in owners]
    out_f: list[list[np.ndarray]] = [[] for _ in owners]

    def takes(i: int, low: float) -> bool:
        """Whether zone i has a say over a face whose lowest point is `low`: an owner always, a blocked part between its foot and its top."""
        return i < len(owners) or foot[i] - SHARE_STEP <= low < head[i] - SHARE_STEP

    def zone_at(x: float, y: float, low: float) -> int:
        point = shapely.Point(x, y)
        inside = [int(i) for i in tree.query(point, predicate="intersects") if takes(int(i), low)]
        if inside:
            return min(inside, key=lambda i: size[i])
        near = [int(i) for i in tree.query(point.buffer(SHARE_NEAR), predicate="intersects") if takes(int(i), low)]
        return min(near, key=lambda i: zones[i].distance(point)) if near else 0

    def emit(zone: int, corners: np.ndarray, number: int) -> None:
        if zone < len(owners) and len(corners):
            out_t[zone].append(corners)
            out_f[zone].append(np.full(len(corners), number, np.int32))

    for number in np.unique(face):
        members = tri[face == number].astype(np.float64)
        if wall[number]:
            cross = np.cross(members[:, 1] - members[:, 0], members[:, 2] - members[:, 0])
            normal = cross[np.argmax(np.linalg.norm(cross, axis=1))][:2]
            normal = normal / max(np.hypot(*normal), 1e-12)  # outward: the face's triangles are wound counter-clockwise seen from outside
            tangent = np.array([-normal[1], normal[0]])
            along = members[:, :, :2] @ tangent
            plane = float((members[:, :, :2] @ normal).mean())
            s0, s1 = float(along.min()), float(along.max())
            low = float(members[:, :, 2].min())
            inside = normal * (plane - SHARE_INSET)
            line = shapely.LineString([inside + tangent * s0, inside + tangent * s1])
            cuts = {s0, s1}
            for i in tree.query(line, predicate="intersects"):
                for point in shapely.get_coordinates(line.intersection(zones[int(i)].boundary)):
                    cuts.add(float(np.clip((point - inside) @ tangent, s0, s1)))
            marks = sorted(cuts)
            spans: list[list] = []
            for a, b in zip(marks, marks[1:]):
                if b - a < 0.01:
                    continue
                zone = zone_at(*(inside + tangent * (a + b) / 2), low)
                if spans and spans[-1][0] == zone:
                    spans[-1][2] = b
                else:
                    spans.append([zone, a, b])
            high = float(members[:, :, 2].max())
            # A wall that rises past the top of a part on the ground that draws itself is cut there: above is the building's.
            rises = any(zone >= len(owners) and high > head[zone] + SHARE_STEP for zone, _, _ in spans)
            if len(spans) <= 1 and not rises:
                emit(spans[0][0] if spans else zone_at(*(inside + tangent * (s0 + s1) / 2), low), members, number)
                continue
            spans[0][1], spans[-1][2] = s0 - 1.0, s1 + 1.0
            flat = shapely.union_all(shapely.set_precision(shapely.polygons(np.stack([along, members[:, :, 2]], axis=2)), SNAP))
            z1 = high + 1.0
            for zone, a, b in spans:
                z0 = low - 1.0
                if zone >= len(owners):
                    if high <= head[zone] + SHARE_STEP:
                        continue
                    z0 = head[zone]
                    zone = zone_at(*(inside + tangent * (max(a, s0) + min(b, s1)) / 2), z0)
                    if zone >= len(owners):
                        continue
                for piece in _pieces(flat.intersection(shapely.box(a, z0, b, z1))):
                    vertices, triangles = _triangulated(piece)
                    if len(triangles) and piece.area >= SHARE_MIN:
                        xy = vertices[:, :1] * tangent + plane * normal
                        emit(zone, np.column_stack([xy, vertices[:, 1]])[triangles], number)
            continue
        low = float(members[:, :, 2].min())
        around = shapely.box(float(members[:, :, 0].min()), float(members[:, :, 1].min()), float(members[:, :, 0].max()), float(members[:, :, 1].max()))
        near = [int(i) for i in tree.query(around, predicate="intersects") if takes(int(i), low)]
        if len(near) == 1 and zones[near[0]].contains(around):  # the whole face lies over one outline: most faces do
            emit(near[0], members, number)
            continue
        plan = shapely.union_all(shapely.set_precision(shapely.polygons(members[:, :, :2]), SNAP))
        hit = sorted((i for i in near if zones[i].intersects(plan)), key=lambda i: size[i])
        if len(hit) == 1 and zones[hit[0]].contains(plan):
            emit(hit[0], members, number)
            continue
        points = members.reshape(-1, 3)
        coeff, *_ = np.linalg.lstsq(np.column_stack([points[:, 0], points[:, 1], np.ones(len(points))]), points[:, 2], rcond=None)

        def lift(zone: int, geometry) -> None:
            for piece in _pieces(geometry):
                if piece.area < SHARE_MIN:
                    continue
                vertices, triangles = _triangulated(piece)
                if len(triangles):
                    z = vertices[:, 0] * coeff[0] + vertices[:, 1] * coeff[1] + coeff[2]
                    emit(zone, np.column_stack([vertices, z])[triangles], number)

        rest = plan
        for i in hit:
            lift(i, rest.intersection(zones[i]))
            rest = rest.difference(zones[i])
        for piece in _pieces(rest):
            if piece.area >= SHARE_MIN:
                spot = piece.representative_point()
                lift(zone_at(spot.x, spot.y, low), piece)
    return [
        (np.concatenate(t), np.concatenate(f)) if t else (np.zeros((0, 3, 3)), np.zeros(0, np.int32))
        for t, f in zip(out_t, out_f)
    ]


# The model world is flat, and a model stands on the median of the city's terrain round its outline. On a slope that is the
# wrong ground for a building whose front matters: the State House's front lawn is 10 m above the street behind it, so the
# median put its front 4.4 m too tall. The project's own tag `model:ground`, set through a fix on the building or on the
# outline of a building mapped in parts, states the level the model stands on instead: metres in the models' datum (NAVD88,
# which is also the USGS lidar's). What the model has below that level is cut off.
GROUND_TAG = "model:ground"


def stated_ground(building, grounds: dict) -> float | None:
    """The level a fix says the model of this building stands on (see GROUND_TAG): its own tag, else its outline's; None if neither."""
    from .features import parse_number

    value = parse_number(building.tags.get(GROUND_TAG))
    if value is None and building.part_of is not None:
        value = parse_number(grounds.get(building.part_of))
    return value if value is not None and -50.0 < value < 500.0 else None


WALL_SAYS = ("building:colour", "building:material")  # tags that state a part's wall colour
ROOF_SAYS = ("roof:colour", "roof:material")


def _states(tags: dict, keys: tuple[str, ...]) -> bool:
    """Whether the map itself states one of these for a building part: a mapper's tag or a fix's, not a value another source
    gave the building (the assessment's `building:material` says where it came from in `building:material:source`)."""
    return any(tags.get(key) and not tags.get(key + ":source") for key in keys)


def _draws_itself(building) -> bool:
    """Whether a part of a building stands in place of the model there: one a fix describes, or a portico."""
    from . import porticos

    return building.height_source == "override" or porticos.is_portico(building.tags)


def _height_is_the_models(building, tri: np.ndarray, face: np.ndarray, wall: np.ndarray) -> bool:
    """Whether a building drawn from these faces of a model takes its height from them (for the far view's block and the
    figure notes quote): one whose height is a guess or a count of storeys, and one whose stated height lies outside the
    roof it is drawn with (a wrong height in the map, which the lidar settled in the model's favour, or the height of
    the whole of a building of which this is a part). A fix's height stays."""
    if building.height_source in ("default", "levels"):
        return True
    if building.height_source == "override":
        return False
    roofs = tri[~wall[face]]
    if not len(roofs):
        return False
    return not float(roofs[:, :, 2].min()) - HEIGHT_SLACK <= building.height <= float(roofs[:, :, 2].max()) + HEIGHT_SLACK


def _middle_roof(tri: np.ndarray, face: np.ndarray, wall: np.ndarray) -> float | None:
    """The height half of a shell's roof area lies at or below; None if it has no roof."""
    roofs = tri[~wall[face]].astype(np.float64)
    if not len(roofs):
        return None
    _, area = _normals(roofs)
    z = roofs[:, :, 2].mean(axis=1)
    order = np.argsort(z)
    cumulative = np.cumsum(area[order]) / max(area.sum(), 1e-9)
    return float(z[order][min(int(np.searchsorted(cumulative, 0.5)), len(z) - 1)])


def apply(scene, models: list[Model], terrain: Terrain, roofs: dict | None = None) -> dict:
    """Give the buildings the models match their `shells`, and mark the buildings those models also cover as absorbed.

    A model belongs to the OpenStreetMap building it overlaps most. It is drawn only where OpenStreetMap has buildings under at
    least MIN_SUPPORT of it (the city's survey is from 2011, so a building the map no longer has stays gone), where the terrain
    reaches it, and where the height the map or the survey states for the
    building lies within HEIGHT_SLACK of the model's roof (else the model is of another building: one rebuilt since). `roofs`
    settles a disagreement: {building id: its roof height in the USGS lidar of 2021} (lidar.py). Where the lidar's roof lies
    within the model's, the building stands as the model has it and the stated height is the one that is wrong (the State
    House's parts were mapped 4 to 7 m low); where the lidar disagrees with the model too, the building was rebuilt. Two models of
    one building (a Complete one over a Current one) are drawn once. An OpenStreetMap building the models cover by HIDE_COVER is
    drawn only as its model; the others around it keep their outlines.

    A model that covers several buildings of the map is shared out among them (`share`): each takes the faces of the
    model that stand over it, cut where the outlines meet, so each has its own entry in the tile data, its own colours,
    its own storeys and shop fronts. That is a row of houses the city modelled as one, each house in its own colours;
    and a building the map draws in parts (`building:part`, the parts of one outline), each part in the wall and roof
    colours the map states for it (a part with none stated takes the colours of the part the model belongs to, so that
    guessed colours do not make a patchwork of one building). A building the models cover that gets no face of them
    is marked `absorbed_by`. A part that a file in fixes/ describes (its height is the fix's:
    a dome, a lantern) and a portico draw themselves, and the model is cut away where they stand: up to its own height
    under a part that stands on the ground (what the model has above it, the wall over a portico, stays), and from its
    foot up under a part raised on `min_height`. A part whose roof OpenStreetMap describes is drawn over the model, as
    before. Returns counts."""
    from shapely import STRtree

    stats = {
        "models": len(models), "drawn": 0, "absorbed": 0, "no building under": 0, "no ground": 0, "height disagrees": 0,
        "duplicate": 0, "outline not covered": 0, "pitched": 0, "stepped": 0, "remainders": 0, "shared": 0,
        "settled by lidar": 0,
    }
    candidates = [b for b in scene.buildings if eligible(b)]
    if not models or not candidates or not len(terrain.triangles):
        return stats
    grounds = {o.id: o.tags.get(GROUND_TAG) for o in getattr(scene, "outlines", ()) if o.tags.get(GROUND_TAG)}
    tree_b = STRtree([b.polygon for b in candidates])
    accepted = []
    for model in sorted(models, key=lambda m: (STATUS_RANK.get(m.status, 9), -(m.lod or 0), m.id)):
        footprint = model.footprint
        overlaps = {}
        for i in tree_b.query(footprint, predicate="intersects"):
            area = footprint.intersection(candidates[int(i)].polygon).area
            if area > 0.5:
                overlaps[int(i)] = area
        if sum(overlaps.values()) < MIN_SUPPORT * footprint.area:
            stats["no building under"] += 1
            continue
        ground = terrain.under(footprint)
        if ground is None:
            stats["no ground"] += 1
            continue
        owner = max(overlaps, key=overlaps.get)
        said = stated_ground(candidates[owner], grounds)
        if said is not None:
            ground = said
        low, middle, top = roof_levels(model, ground)
        stated = candidates[owner]
        if stated.height_source in ("city", "height", "town", "lidar") and not low - HEIGHT_SLACK <= stated.height <= top + HEIGHT_SLACK:
            measured = (roofs or {}).get(stated.id)
            if measured is None or not low - HEIGHT_SLACK <= measured <= top + HEIGHT_SLACK:
                stats["height disagrees"] += 1
                continue
            stats["settled by lidar"] += 1
        accepted.append((model, overlaps, owner, ground, middle))
    # Two models of one building: the first (by status, then detail) stands.
    kept = []
    tree_m = STRtree([a[0].footprint for a in accepted])
    taken: set[int] = set()
    for n, entry in enumerate(accepted):
        model = entry[0]
        twin = False
        for k in tree_m.query(model.footprint, predicate="intersects"):
            k = int(k)
            other = accepted[k][0].footprint
            if k in taken and model.footprint.intersection(other).area >= DUPLICATE * min(model.footprint.area, other.area):
                twin = True
                break
        if twin:
            stats["duplicate"] += 1
            continue
        taken.add(n)
        kept.append(entry)
    # An outline the models do not cover half of keeps its extruded block and has no model of its own.
    cover: dict[int, float] = {}
    for _model, overlaps, *_ in kept:
        for i, area in overlaps.items():
            cover[i] = cover.get(i, 0.0) + area
    covered = {i for i, area in cover.items() if area >= HIDE_COVER * candidates[i].polygon.area}
    drawn = []
    for entry in kept:
        if entry[2] in covered:
            drawn.append(entry)
        else:
            stats["outline not covered"] += 1
    sharing: set[int] = set()
    for model, overlaps, owner, ground, middle in drawn:
        shifted = model.triangles.astype(np.float64)
        shifted[:, :, 2] -= ground
        tri, face = clip_above(shifted, model.face)
        building = candidates[owner]
        stats["drawn"] += 1
        stats[model.shape] += 1
        # Everything of the map this model covers shares it, the owner first: the parts of one mapped building, or the
        # houses of a row the city modelled as one. And the parts of the owner's building that draw themselves.
        outline = building.part_of
        parts = [owner] + [i for i in overlaps if i != owner and i in covered]
        # A part on the ground stands in for the model up to its own height; a raised one (a dome on its drum) from its foot up.
        own = [
            (b.polygon, b.min_height, math.inf) if b.min_height >= 0.5 else (b.polygon, 0.0, b.height) for b in scene.buildings
            if outline and b.part_of == outline and _draws_itself(b) and b.polygon.intersects(model.footprint)
        ]
        if len(parts) == 1 and not own:
            building.shells += (Shell(model.id, tri.astype(np.float32), face, model.wall),)
            if _height_is_the_models(building, tri, face, model.wall):
                building.height = round(middle, 1)  # the far view's block, and the figure notes quote
            continue
        stats["shared"] += 1
        for i, (t, f) in zip(parts, share(tri, face, model.wall, [candidates[i].polygon for i in parts], own)):
            if not len(t):
                continue
            part = candidates[i]
            part.shells += (Shell(model.id, t.astype(np.float32), f, model.wall),)
            sharing.add(i)
            # A house of a row keeps its own colours. A part of the owner's own building keeps a colour the map states for
            # it; a colour guessed for it gives way to the owner's, or one building would be a patchwork.
            together = i != owner and outline is not None and part.part_of == outline
            if together and not _states(part.tags, WALL_SAYS):
                part.wall_colour = building.wall_colour
            if together and not _states(part.tags, ROOF_SAYS):
                part.roof_colour = building.roof_colour
            level = _middle_roof(t, f, model.wall)
            if level is not None and _height_is_the_models(part, t, f, model.wall):
                part.height = round(level, 1)
    owners = {id(candidates[entry[2]]) for entry in drawn} | {id(candidates[i]) for i in sharing}
    touched: set[int] = set()
    for model, overlaps, owner, *_ in drawn:
        touched.add(owner)
        for i in overlaps:
            other = candidates[i]
            if i in covered and id(other) not in owners and other.absorbed_by is None:
                other.absorbed_by = candidates[owner].id
                stats["absorbed"] += 1
                touched.add(i)
    # What the models do not cover of an outline they replace stays a block: a wing the survey missed, the far half of a long
    # building. Slivers along the models' edges (two outlines that disagree by a metre) are not wings.
    covering = shapely.union_all([entry[0].footprint for entry in drawn]) if drawn else None
    for i in touched:
        building = candidates[i]
        rest = building.polygon.difference(covering).buffer(-REMAINDER_OPEN).buffer(REMAINDER_OPEN)
        pieces = [g for g in _pieces(rest) if g.area >= REMAINDER_MIN]
        if pieces:
            building.remainder = shapely.union_all(pieces)
            stats["remainders"] += 1
    return stats


# ------------------------------------------------------------------------------------------------------------ drawing


def wall_rise(shells) -> float | None:
    """How tall the walls of a building drawn from its model stand: its eaves, the level a twentieth of its roof's area
    starts at or below (so a dormer or a bulkhead does not count, and a gable's wall counts to where the roof begins, not to
    the ridge). None with no roof. It is what a count of storeys is divided into (features.storey_height): the model's
    walls, not a height the map states."""
    lows, areas = [], []
    for shell in shells:
        roofs = shell.triangles[~shell.wall[shell.face]].astype(np.float64)
        if len(roofs):
            _, area = _normals(roofs)
            lows.append(roofs[:, :, 2].min(axis=1))
            areas.append(area)
    if not lows:
        return None
    low, area = np.concatenate(lows), np.concatenate(areas)
    order = np.argsort(low)
    cumulative = np.cumsum(area[order]) / max(area.sum(), 1e-9)
    return float(low[order][min(int(np.searchsorted(cumulative, 0.05)), len(low) - 1)])


def _wall_uvs(
    tri: np.ndarray, fid: np.ndarray, shops: bool = True, storey: float | None = None, fronts=None, style: int = 0, bay: float | None = None,
    shares: list | None = None,
) -> np.ndarray:
    """Facade UVs (m, 3, 2) for wall triangles in tile-local metres, as `mesh.add_walls(facade=True)` makes them: u counts window
    bays along the wall and v storeys up it, with the per-wall seed and the storey count carried in their whole parts. A wall
    face is one unit: its bays and storeys are counted over the whole face, however many triangles it was cut into. With `fronts`
    (a building's `fronts`, tile-local, possibly empty) a face says whether it has a shop front (mesh.facade_u): the model's wall is
    where the map's is to within a few metres (FRONT_REACH), so the reach is wider than for an extruded outline (MODEL_FRONT_TOLERANCE).
    `style` and `bay` are a style of the building's own and the width of its bays (mesh.add_walls); of an arcade's faces only those
    that start on the ground are an arcade, the others ordinary raised walls. `shares`, a list, receives one array: for each
    triangle of an arcade, the width of one bay of its face as a share of the face's height (mesh.bay_alpha), and NaN for any other."""
    from .mesh import BAY_WIDTH, FACADE_SEEDS, FLOOR_HEIGHT, MAX_STOREYS, SEED_STRIDE, STOREY_STRIDE, facade_seeds, shop_walls
    from .mesh import MODEL_FRONT_TOLERANCE, SHOP_FRONT, SHOP_NONE, SHOP_RAISED, SHOP_STYLED, STYLE_ARCADE, STYLE_MIRROR, arcade_cells

    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    horizontal = cross[:, :2] / np.maximum(np.hypot(cross[:, 0], cross[:, 1]), 1e-12)[:, None]
    tangent = np.column_stack([-horizontal[:, 1], horizontal[:, 0]])  # the outward normal is tangent x up
    along = np.einsum("mvk,mk->mv", tri[:, :, :2], tangent)
    _, inverse = np.unique(fid, return_inverse=True)
    inverse = inverse.ravel()
    count = int(inverse.max()) + 1
    low, high = np.full(count, np.inf), np.full(count, -np.inf)
    foot, top = np.full(count, np.inf), np.full(count, -np.inf)
    np.minimum.at(low, inverse, along.min(axis=1))
    np.maximum.at(high, inverse, along.max(axis=1))
    np.minimum.at(foot, inverse, tri[:, :, 2].min(axis=1))
    np.maximum.at(top, inverse, tri[:, :, 2].max(axis=1))
    first = np.zeros(count, dtype=np.int64)
    first[inverse[::-1]] = np.arange(len(inverse))[::-1]
    length = high - low
    bays = np.where(length >= 1.5, np.maximum(1, np.round(length / (bay or BAY_WIDTH))), 0.0)
    rise = np.maximum(top - foot, 1e-6)
    floors = np.maximum(1, np.round(rise / (storey or FLOOR_HEIGHT)))
    styled = np.full(count, style >= STYLE_MIRROR)  # the faces that say their style, and nothing about shops (mesh.SHOP_STYLED)
    if style == STYLE_ARCADE:  # on the ground: piers at the ends of each face, and v counts the arches (mesh.ARCADE_END)
        styled = foot <= 0.5
        cells, arches = arcade_cells(length, bay or BAY_WIDTH)
        bays = np.where(styled, cells, np.where(length >= 1.5, np.maximum(1, np.round(length / BAY_WIDTH)), 0.0))
        floors = np.where(styled, arches + 1, floors)
    if shares is not None:
        shares.append(np.where(styled, length / np.maximum(bays, 1e-6) / rise, np.nan)[inverse])
    code = -(1 + (style - STYLE_MIRROR) + FACADE_SEEDS * SHOP_STYLED) * SEED_STRIDE
    if fronts is None:
        seed = (facade_seeds(tri[first, 0, :2]) + np.where((foot > 0.5) | (not shops), FACADE_SEEDS, 0)) * SEED_STRIDE
    else:
        # Each face as a segment on its own line: from `low` to `high` along the tangent, `offset` out along the normal.
        normal = np.column_stack([horizontal[first, 0], horizontal[first, 1]])
        tangent_f = np.column_stack([-normal[:, 1], normal[:, 0]])
        offset = np.einsum("fk,fk->f", tri[first, 0, :2], normal)
        centre = tangent_f * ((low + high) / 2)[:, None] + normal * offset[:, None]
        half = np.maximum((high - low) / 2, 0.0)
        a, b = centre - tangent_f * half[:, None], centre + tangent_f * half[:, None]
        walls = shop_walls(a, b, np.asarray(fronts, float).reshape(-1, 4), tolerance=MODEL_FRONT_TOLERANCE)  # the outside is on the right of a -> b, as shop_walls wants
        seed = -(1 + facade_seeds(tri[first, 0, :2]) + FACADE_SEEDS * np.where(foot > 0.5, SHOP_RAISED, np.where(shops & walls, SHOP_FRONT, SHOP_NONE))) * SEED_STRIDE
    seed = np.where(styled, code, seed)
    base = np.where((bays > 0) | styled, seed, 0.0)  # as mesh.facade_u: a styled wall too short for a bay still says its style
    span = np.maximum(length, 1e-6)
    u = base[inverse][:, None] + np.where(
        bays[inverse][:, None] > 0, (along - low[inverse][:, None]) / span[inverse][:, None] * bays[inverse][:, None], 0.0
    )
    bottom = np.where(floors <= MAX_STOREYS, floors * STOREY_STRIDE, 0.0)
    v = bottom[inverse][:, None] + (tri[:, :, 2] - foot[inverse][:, None]) / rise[inverse][:, None] * floors[inverse][:, None]
    return np.stack([u, v], axis=2)


def wall_floors(tri: np.ndarray, fid: np.ndarray, storey: float | None = None, style: int = 0, bay: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """For each wall triangle of a model (tile-local metres, with its face's number), what the facade shader reads from its face:
    the number of storeys (0 where the UVs cannot count them) and whether the face is too short for a bay, so that the shader
    leaves it plain. The far copy paints each face the colour its facade fades to (lod.py), and that depends on both."""
    from .mesh import STOREY_STRIDE

    uv = _wall_uvs(tri, fid, storey=storey, style=style, bay=bay)
    return np.floor(uv[:, 0, 1] / STOREY_STRIDE + 0.004), (uv[:, :, 0] == 0).all(axis=1)


def add_shell(
    walls, roofs, shell: Shell, origin, wall_colour, roof_colour, feature: int = 0, shops: bool = True, storey: float | None = None, fronts=None,
    style: int = 0, bay: float | None = None,
) -> None:
    """Draw a placed model: its roofs (flat or sloped) into `roofs` and its walls, with facade UVs, into `walls`. `style` and `bay`
    are a style of the building's own and the width of its bays (features.facade_style, features.facade_bay)."""
    from .mesh import STYLE_ARCADE

    tri = shell.triangles.astype(np.float64)
    tri[:, :, 0] -= origin[0]
    tri[:, :, 1] -= origin[1]
    is_wall = shell.wall[shell.face]
    for subset, builder, colour in ((~is_wall, roofs, roof_colour), (is_wall, walls, wall_colour)):
        part = tri[subset]
        if not len(part):
            continue
        cross = np.cross(part[:, 1] - part[:, 0], part[:, 2] - part[:, 0])
        normals = cross / np.maximum(np.linalg.norm(cross, axis=1), 1e-12)[:, None]
        indices = np.arange(len(part) * 3)
        uvs, shares = None, []
        if builder is walls:
            local = None if fronts is None else np.asarray(fronts, float).reshape(-1, 4) - np.array([origin[0], origin[1], 0.0, 0.0])
            uvs = _wall_uvs(part, shell.face[subset], shops, storey, local, style, bay, shares).reshape(-1, 2)
            if style == STYLE_ARCADE and colour is not None:  # each face says how wide its bays are (mesh.bay_alpha)
                colour = np.repeat(np.asarray(colour, dtype=np.uint8).reshape(1, 4), len(part) * 3, axis=0)
                colour[:, 3] = np.repeat(np.where(np.isnan(shares[0]), 255, np.clip(np.round(np.nan_to_num(shares[0]) * 255.0), 1, 254)), 3)
        builder.add(part.reshape(-1, 3), np.repeat(normals, 3, axis=0), indices, uvs=uvs, colour=colour, feature=feature)


# ------------------------------------------------------------------------------------------------------- download

USER_AGENT = "city-model-pipeline/0.1"
WEB_MAP = "https://www.arcgis.com/sharing/rest/content/items/cc79d1bd7bdd448c8cb891d344d015d9/data?f=json"  # the 3D data download map
TILE_URL = "https://maps.bostonplans.org/3d/Bos3d_BldgModels_{release}_OBJ/{tile}_BldgModels_OBJ.zip"
TERRAIN_URL = "https://maps.bostonplans.org/3d/Bos3d_Terrain_2011_OBJ/{tile}_TerrainMesh_2011_OBJ.zip"  # the 2011 terrain mesh: not dated by release
RELEASE = "20260624"  # the release this was written against; `newest_release` looks for a newer one
GRID = (736_100.0, 2_972_900.0, 5_000.0, "ABCDEFGHIJKLMNO")  # State Plane feet: column A's west edge, row 1's north edge, tile size


def tile_ids(rect: tuple[float, float, float, float]) -> list[str]:
    """The names of the city's tiles (5,000 feet square, BOS_<column letter>_<row from the north>) that a rectangle in world metres
    (west, south, east, north) touches. The tile grid is in the same State Plane frame as the world, so no projection is needed."""
    west, south, east, north = rect
    first_x, top_y, size, letters = GRID
    columns = range(math.floor(((west + world.ORIGIN_E) / FT - first_x) / size), math.floor(((east + world.ORIGIN_E) / FT - first_x) / size) + 1)
    rows = range(
        math.floor((top_y - (north + world.ORIGIN_N) / FT) / size) + 1, math.floor((top_y - (south + world.ORIGIN_N) / FT) / size) + 2
    )
    return [f"BOS_{letters[c]}_{r}" for r in rows for c in columns if 0 <= c < len(letters) and r >= 1]


def _open(url: str):
    import urllib.request

    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": USER_AGENT}), timeout=120)


def newest_release() -> str:
    """The date of the newest release of the models, as the 3D data download map names its tile-grid layers
    (`Bos3D_TileGrid_PopUps_<yyyymmdd>`); RELEASE if the map cannot be read."""
    try:
        with _open(WEB_MAP) as reply:
            dates = re.findall(r"Bos3D_TileGrid_PopUps_(\d{8})", reply.read().decode("utf-8", "replace"))
    except OSError:
        return RELEASE
    return max(dates) if dates else RELEASE


def _download(url: str, dest: Path) -> bool:
    """Download `url` to `dest` (through a temporary name, so an interrupted download leaves no file). False if the server has no such file."""
    import urllib.error

    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(dest.suffix + ".part")
    try:
        with _open(url) as reply, open(partial, "wb") as out:
            while chunk := reply.read(1 << 20):
                out.write(chunk)
    except urllib.error.HTTPError as error:
        partial.unlink(missing_ok=True)
        if error.code == 404:
            return False
        raise SystemExit(f"{url}: the server answered {error.code}") from error
    except OSError as error:
        partial.unlink(missing_ok=True)
        raise SystemExit(f"could not download {url}: {error}") from error
    partial.replace(dest)
    return True


def fetch(bbox_wsen: tuple[float, float, float, float], folder: Path, name: str, force: bool = False, margin: float = 60.0) -> Path:
    """Download the tiles of the models that cover an area's WGS84 box (and `margin` metres round it, so a building across its edge
    arrives whole) into `folder`/tiles, and write the models of the standing buildings in it to `folder`/<name>.npz. Reuses the file
    there unless forced (which also downloads the tiles again). A tile the city does not have (the grid has gaps over water) is skipped."""
    dest = folder / f"{name}.npz"
    if dest.exists() and not force:
        print(f"using cached {dest} (pass --force to refresh)")
        return dest
    west, south, east, north = bbox_wsen
    xs, ys = world.to_local(np.array([west, east, east, west]), np.array([south, south, north, north]))
    rect = (float(xs.min()) - margin, float(ys.min()) - margin, float(xs.max()) + margin, float(ys.max()) + margin)
    release = newest_release()
    models: list[Model] = []
    terrain: list[np.ndarray] = []
    counts: dict[str, int] = {}
    for tile in tile_ids(rect):
        ground = folder / "tiles" / f"{tile}_terrain.zip"
        if force or not ground.exists():
            print(f"downloading the terrain of {tile} ...")
            if _download(TERRAIN_URL.format(tile=tile), ground):
                terrain.append(read_terrain_tile(ground, rect))
        else:
            terrain.append(read_terrain_tile(ground, rect))
        zipped = folder / "tiles" / f"{tile}_{release}.zip"
        if force or not zipped.exists():
            print(f"downloading {tile} ({release}) ...")
            if not _download(TILE_URL.format(release=release, tile=tile), zipped):
                print(f"  the city has no {tile} (it is outside the model)")
                continue
        found, tile_counts = read_tile(zipped, rect, progress=lambda n, total, tile=tile: print(f"\r  reading {tile}: {n}/{total}", end="", flush=True))
        print(f"\r  {tile}: {tile_counts['kept']} models kept of {tile_counts['models']}" + " " * 12)
        models += found
        for key, value in tile_counts.items():
            counts[key] = counts.get(key, 0) + value
    mesh = np.concatenate(terrain) if terrain else np.zeros((0, 3, 3), np.float32)
    save(models, dest, release, mesh)
    print(f"wrote {dest} ({len(models)} models, {sum(len(m.triangles) for m in models):,} triangles, {len(mesh):,} terrain triangles, {dest.stat().st_size / 1e6:.1f} MB); set aside: " + ", ".join(f"{v} {k}" for k, v in counts.items() if k not in ("models", "kept") and v))
    return dest
