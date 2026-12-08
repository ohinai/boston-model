"""Heights measured from the USGS 3DEP lidar point cloud: every tree's, and the roofs of buildings whose height is a guess.

The survey is "MA_CentralEastern_2021_B21" (USGS 3D Elevation Program, quality level 2, collected 20 March to 24 April 2021 by NV5
Geospatial, published 13 October 2022), listed by the National Map API
(https://tnmaccess.nationalmap.gov/api/v1/products, dataset "Lidar Point Cloud (LPC)") and served as one LAZ file per 1.5 km tile from
rockyweb.usgs.gov. The points are in NAD83(2011) / UTM zone 19N (EPSG:6348, metres) with NAVD88 heights from GEOID18 (metres); the
files are LAS 1.4, point format 6, classified by the contractor (2 ground, 6 building, 17 bridge deck, 7 and 18 noise, 9 water, the
rest vegetation or unclassified). Density is about 13 returns per square metre (28.9 million points in a 2.25 km2 tile).
The data are a US Government work. Each tile's metadata record (for example
https://thor-f5.er.usgs.gov/ngtoc/metadata/waf/elevation/lidar_point_cloud/laz/MA_CentralEastern_1_2021/USGS_LPC_MA_CentralEastern_2021_B21_19TCG328690.xml,
read on 30 November 2026) states, as its access constraint, "None. Any downloading and use of these data signifies a user's agreement
to comprehension and compliance of the USGS Standard Disclaimer", and as its use constraint, among the disclaimers, "Acknowledgement
of the originating agencies would be appreciated in products derived from these data". The credit is "USGS 3D Elevation Program".

It was flown in March and April with the leaves OFF. Evergreens return in full, so their heights are right. A bare broadleaf crown
returns from its twigs, which are sparse near the top, so the highest return is a little below the real top (see TOP_RANK and the
checks in `measured/README.md`). What the pipeline stores is only the result: `measured/tree_heights.csv` and
`measured/building_heights.csv`, committed because a build (and the site's publish run) cannot download gigabytes of point cloud.
`boston-pipeline lidar <area>` writes them (it needs `pip install -e "./pipeline[lidar]"`: laspy and its lazrs backend). The build
reads them with no extra package (`apply_trees`, `apply_buildings`) when the area lists `lidar` in `extra_sources` in areas.toml,
and does nothing without the files, or for a tree or building they have no row for.

How a tree is measured (every constant is named below, with its reason):

* The ground is the classified ground returns, one cell of 1 m, the cell's mean, holes filled from their neighbours (under a
  building there are none). The ground beside a tree is the median of the measured cells within GROUND_RADIUS of its trunk, so a
  slope does not lift the tree.
* The top is the highest vegetation return within TREE_RADIUS of the mapped position (positions are good to a metre or two, a crown is
  wider than that, and a larger radius reaches the neighbour's crown), taking the TOP_RANK-th highest so that one stray return (a
  bird, a pole, a bit of noise) cannot make a tree.
* A tree is not measured when it has too few returns, stands under or against a roof or under a bridge, is hidden under a taller
  neighbour's crown (what the lidar sees there is the neighbour: the measured top exceeds what its trunk predicts by a wide margin
  and a neighbour at least as high stands within its crown), is taller than the trunk the inventory measured can carry (TRUNK_CARRIES:
  the contractor classed everything above the ground that is not a roof as vegetation, so beside a wall, under a crane or where an
  old tree stood in 2021 and a sapling stands now, the "canopy" is not this tree's), has no canopy at all (it was cut) or is taller
  than any tree here. `Survey.skipped` counts each reason.

A building's roof is the PERCENTILE-th percentile (the median) of the building-class returns inside its footprint (shrunk by ROOF_SHRINK, so walls
and trees leaning over the edge do not count), above the median ground in a ring round it.
"""

from __future__ import annotations

import csv
import json
import math
import time
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from shapely import contains_xy
from shapely.geometry import Polygon

from . import world
from .features import HEIGHT_FROM_LIDAR, building_height, parse_length

SURVEY = "MA_CentralEastern_2021_B21"
API = "https://tnmaccess.nationalmap.gov/api/v1/products"
USER_AGENT = "city-model-pipeline/0.1"
CREDIT = "USGS 3D Elevation Program"  # tiles.LIDAR_ATTRIBUTION says what for; the viewer's credit line looks for these words
LAS_CRS = "EPSG:26919"  # the files say NAD83(2011) / UTM 19N; the world frame treats longitude and latitude as NAD83 as well
KEY = "lidar"  # the word in `extra_sources`
# Registration: metres added to every point's world x (east) and y (north). The survey's returns lie about 0.31 m east and 0.83 m south
# of where the map and the inventory put things, the difference between the survey's datum (NAD83(2011)) and the WGS84 positions
# they use, which the world frame ignores (city3d.py has the same kind of constant for the City's models). Measured on 1,163 lone
# city-inventory trees of the pilot (the median offset of a crown's top from its mapped point: east +0.31, north -0.83, scatter about
# 1.2 m), 250 OpenStreetMap trees (+0.44, -0.49) and monuments measured by hand (about 1 m south). Building outlines show no consistent
# offset (best shift from -0.25 to +1.0 m north in six districts, gains under 1%). Applied once, in `read_tile`.
SHIFT = (-0.3, 0.85)

TREE_TABLE = "tree_heights.csv"
BUILDING_TABLE = "building_heights.csv"
TREE_COLUMNS = ("id", "x", "y", "height", "returns")
# built: how many of the roof's returns the contractor classed as building; top: the roof's 90th percentile (height is its median)
BUILDING_COLUMNS = ("id", "x", "y", "height", "returns", "built", "top")
TOP_PERCENTILE = 90
MATCH_DISTANCE = 2.0  # a table row belongs to a tree only if the tree stands within this of the row's position
BUILDING_MATCH_DISTANCE = 3.0  # ... and to a building only if the building's centroid is within this of the row's (a renumbered fix-added one is not)

# --- measuring ---------------------------------------------------------------------------------------------------
CELL = 1.0  # the ground model's cell, metres
TREE_RADIUS = 2.0  # how far from the mapped position to look for the crown's top
GROUND_RADIUS = 2.5  # the ground beside the trunk
RING_RADIUS = 6.0  # points beyond this from every tree are not kept
MIN_HEIGHT_ABOVE = 2.0  # a return lower than this above the ground is a shrub or the ground, not a crown
MIN_RETURNS = 6  # vegetation returns within TREE_RADIUS (a crown of 12 m2 gets about 150 in leaf-off, more in leaf)
TOP_RANK = 2  # the highest return is taken to be the 2nd highest, so one stray point is no tree
MAX_TREE = 50.0  # nothing taller grows in Boston
MIN_TREE = 1.5  # `trees.describe` reads a `height` tag from 1.5 m
ROOF_SHARE = 0.5  # a tree is "against a roof" when this share of the returns near it are building
BRIDGE_RETURNS = 3  # returns classed as bridge deck within TREE_RADIUS
HIDDEN_BY = 4.0  # a tree is hidden by a neighbour when the lidar exceeds its trunk's estimate by more than this ...
HIDDEN_RATIO = 0.5  # ... and by more than this share of the estimate, and a neighbour at least as high stands in reach
# A trunk the data measures (a `circumference`, from an inventory) limits the tree: d cm through at breast height carries at most
# TRUNK_CARRIES[0] + TRUNK_CARRIES[1] x d metres (8 m for a 5 cm sapling, 24 m for 25 cm; a street tree of that girth is about half
# as tall, so the limit only catches what cannot be). In the pilot 119 trees were over it, 101 of them with trunks under 6 cm that
# "measured" 13 to 27 m: checked on the MassGIS leaf-off aerials, they stand under a big neighbour, beside a wall or on a plaza.
TRUNK_CARRIES = (4.0, 0.8)
SPECIES_LIMIT = 1.6  # tallest = this x the genus's mature height + 2 m (a huge old tree is well above the typical mature one)
CROWN_LIMIT = 3.5  # tallest = this x the crown width measured from the aerial photograph + 3 m
NEIGHBOUR_REACH = 2.0  # metres beyond the neighbour's crown radius
SKIP_CLASSES = (2, 6, 7, 9, 17, 18, 20)  # ground, building, noise, water, bridge deck, high noise, ignored ground: never vegetation
GROUND, BUILDING, BRIDGE = 2, 6, 17

# The roof of a building: the median of its returns. Against the City of Boston's surveyed height (the main roof) of 2,508 buildings of
# the pilot, the median of the returns is 0.1 m above the survey in the median and within 1.5 m for 88%; the 90th percentile of the
# returns is 0.9 m above (chimneys, bulkheads, parapets) and the highest return 2.5 m.
PERCENTILE = 50.0
ROOF_SHRINK = 0.5  # metres in from the outline
RING = (0.5, 3.0)  # the ground round a building: from this far outside the wall to that far
MIN_ROOF_POINTS = 25
MIN_ROOF_DENSITY = 2.0  # returns per m2 of roof: the survey gives about 10, so fewer means a corner the tiles do not reach or a roof it could not see
MIN_BUILDING_AREA = 12.0  # m2
MAX_BUILDING = 250.0
# A roof whose returns are mostly not the contractor's building class and which stands above NOT_BUILT_TALL is a tree (or a crane) over
# a low building, not a roof: against a stated height such rows are within 1.5 m for 3% of the Town's footprints, 0% of OpenStreetMap's
# `height` and 65% of the City's survey, against 76%, 56% and 91% for rows that are mostly building class. Below it, a shed the contractor
# left unclassified is still measured (its returns are its roof).
NOT_BUILT_SHARE = 0.5
NOT_BUILT_TALL = 6.0
# A building with only a count of storeys takes the lidar's roof where the two agree within this ratio (lidar over storeys): outside it
# the roof is a tree or a crane over a shed, or the storeys are wrong by a wide margin: see the report of the run in measured/README.md.
LEVELS_AGREE = (0.5, 2.0)
# A building whose height is the City's survey of 2010 was rebuilt, or built on, where the lidar of 2021 finds its roof outside every
# roof the survey found there, by more than REBUILT[0] metres and REBUILT[1] of that roof: its median above the highest of them, or
# its 90th percentile (so nearly all of the roof, not half of it: a house's rear wing can be most of its outline) below the lowest.
# Between the two the roof only steps, which the survey's parts draw better than one median can (tiers.py). Of the 14,509 surveyed
# buildings of `boston` with a measured roof, 91% agree within 1.5 m; 437 (3%) differ by this much.
# The two are not held alike. Taller is what a city does (181 in `boston`, a third of them in South Boston, where two-storey houses
# gave way to four-storey ones in those years), and the lidar cannot find a roof where none stands: it decides. Lower is rarer and has
# another cause as well, a narrow outline drawn a little off its house, so that the returns are a lower neighbour's: among the 77
# found lower are houses on Beacon Hill, where nothing was rebuilt, whose 3D model of 2011 agrees with the survey. So a building
# found lower takes the lidar's roof only where no 3D model of it stands.
REBUILT = (3.0, 0.25)


@dataclass
class Tree:
    id: str
    x: float
    y: float
    estimate: float | None = None  # the height `trees.describe` gives from the trunk, for the checks above
    crown: float = 6.0  # diameter, metres, as drawn
    limit: float | None = None  # the tallest this tree can be (see `tallest`): more than that is a taller tree's crown seen over it
    trunk: float | None = None  # centimetres through at breast height, where the data measures it (not a default): see TRUNK_CARRIES


def tallest(mature: float | None, crown: float | None = None) -> float | None:
    """The tallest a tree of this kind plausibly stands: SPECIES_LIMIT times its mature height (the genus's, from `trees.GENERA`) plus
    a little; or, for a tree known only by a crown width measured on an aerial photograph, CROWN_LIMIT crowns plus a little. What
    the lidar finds above it beyond that is some other tree's top (a hawthorn does not reach 22 m)."""
    if mature is not None:
        return SPECIES_LIMIT * mature + 2.0
    if crown is not None:
        return CROWN_LIMIT * crown + 3.0
    return None


@dataclass
class Footprint:
    id: str
    polygon: Polygon  # world metres


@dataclass
class Result:
    id: str
    height: float
    returns: int
    x: float = 0.0
    y: float = 0.0
    details: dict = field(default_factory=dict)


class Survey:
    """Point clouds in, heights out. Feed every tile through `add_ground`, call `end_ground`, feed every tile through `add_surface`, call
    `end_surface`, then ask `trees()` and `buildings()`. The points are in world metres (x east, y north), z in the survey's datum."""

    def __init__(self, trees: list[Tree], footprints: list[Footprint] = ()):
        self.tree_targets = list(trees)
        self.footprints = list(footprints)
        xs = [t.x for t in trees] + [p.polygon.bounds[i] for p in footprints for i in (0, 2)]
        ys = [t.y for t in trees] + [p.polygon.bounds[i] for p in footprints for i in (1, 3)]
        if not xs:
            raise ValueError("nothing to measure")
        margin = RING_RADIUS + 30.0
        self.x0, self.y0 = math.floor(min(xs) - margin), math.floor(min(ys) - margin)
        self.nx = int(math.ceil((max(xs) + margin - self.x0) / CELL))
        self.ny = int(math.ceil((max(ys) + margin - self.y0) / CELL))
        self.extent = (self.x0, self.y0, self.x0 + self.nx * CELL, self.y0 + self.ny * CELL)
        self._sum = np.zeros(self.nx * self.ny)
        self._count = np.zeros(self.nx * self.ny, np.int32)
        self.dem: np.ndarray | None = None
        self.valid: np.ndarray | None = None
        self._keep = self._wanted()
        self._chunks: list[tuple[np.ndarray, ...]] = []
        self.skipped: Counter = Counter()
        self.points = 0

    # -- grids ------------------------------------------------------------------------------------------------

    def _cells(self, x, y):
        ix = np.floor((np.asarray(x) - self.x0) / CELL).astype(np.int64)
        iy = np.floor((np.asarray(y) - self.y0) / CELL).astype(np.int64)
        inside = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        return ix, iy, inside

    def _wanted(self) -> np.ndarray:
        """The cells whose surface returns are kept: round every tree, and in and just round every building."""
        keep = np.zeros((self.ny, self.nx), bool)
        reach = int(math.ceil(RING_RADIUS / CELL))
        offsets = [(dx, dy) for dx in range(-reach, reach + 1) for dy in range(-reach, reach + 1) if dx * dx + dy * dy <= (RING_RADIUS / CELL) ** 2]
        for t in self.tree_targets:
            cx, cy = int((t.x - self.x0) // CELL), int((t.y - self.y0) // CELL)
            for dx, dy in offsets:
                if 0 <= cx + dx < self.nx and 0 <= cy + dy < self.ny:
                    keep[cy + dy, cx + dx] = True
        for f in self.footprints:
            minx, miny, maxx, maxy = f.polygon.buffer(RING[1] + CELL).bounds
            x_lo, x_hi = max(0, int((minx - self.x0) // CELL)), min(self.nx, int((maxx - self.x0) // CELL) + 1)
            y_lo, y_hi = max(0, int((miny - self.y0) // CELL)), min(self.ny, int((maxy - self.y0) // CELL) + 1)
            gx, gy = np.meshgrid(self.x0 + (np.arange(x_lo, x_hi) + 0.5) * CELL, self.y0 + (np.arange(y_lo, y_hi) + 0.5) * CELL)
            keep[y_lo:y_hi, x_lo:x_hi] |= contains_xy(f.polygon.buffer(RING[1] + CELL), gx, gy)
        return keep

    # -- pass 1: the ground -----------------------------------------------------------------------------------

    def add_ground(self, x, y, z, cls) -> None:
        sel = np.asarray(cls) == GROUND
        ix, iy, inside = self._cells(np.asarray(x)[sel], np.asarray(y)[sel])
        flat = (iy * self.nx + ix)[inside]
        n = self.nx * self.ny
        self._sum += np.bincount(flat, weights=np.asarray(z, float)[sel][inside], minlength=n)
        self._count += np.bincount(flat, minlength=n).astype(np.int32)

    def end_ground(self) -> None:
        valid = (self._count > 0).reshape(self.ny, self.nx)
        dem = np.where(valid, self._sum.reshape(self.ny, self.nx) / np.maximum(self._count.reshape(self.ny, self.nx), 1), 0.0)
        self.valid = valid
        self.dem = _fill(dem, valid)

    def ground_near(self, x: float, y: float, radius: float) -> float | None:
        """Median of the measured ground cells within `radius` of (x, y); None when none is."""
        cx, cy = int((x - self.x0) // CELL), int((y - self.y0) // CELL)
        r = int(math.ceil(radius / CELL))
        window_y, window_x = slice(max(0, cy - r), cy + r + 1), slice(max(0, cx - r), cx + r + 1)
        gx, gy = np.meshgrid(np.arange(window_x.start, min(self.nx, cx + r + 1)), np.arange(window_y.start, min(self.ny, cy + r + 1)))
        near = (((gx + 0.5) * CELL + self.x0 - x) ** 2 + ((gy + 0.5) * CELL + self.y0 - y) ** 2 <= radius * radius) & self.valid[window_y, window_x]
        if not near.any():
            return None
        return float(np.median(self.dem[window_y, window_x][near]))

    # -- pass 2: what stands on it ----------------------------------------------------------------------------

    def add_surface(self, x, y, z, cls) -> None:
        x, y, z, cls = (np.asarray(a) for a in (x, y, z, cls))
        ix, iy, inside = self._cells(x, y)
        sel = inside & (cls != GROUND) & ~np.isin(cls, (7, 18))
        sel[sel] = self._keep[iy[sel], ix[sel]]
        self.points += int(sel.sum())
        if sel.any():
            self._chunks.append((x[sel].astype(np.float64), y[sel].astype(np.float64), z[sel].astype(np.float32), cls[sel].astype(np.uint8)))

    def end_surface(self) -> None:
        if self._chunks:
            self.x, self.y, self.z, self.c = (np.concatenate([chunk[i] for chunk in self._chunks]) for i in range(4))
        else:
            self.x, self.y, self.z, self.c = np.empty(0), np.empty(0), np.empty(0, np.float32), np.empty(0, np.uint8)
        self._chunks = []
        ix, iy, _ = self._cells(self.x, self.y)
        key = iy * self.nx + ix
        order = np.argsort(key, kind="stable")
        self.x, self.y, self.z, self.c, self._key = self.x[order], self.y[order], self.z[order], self.c[order], key[order]

    def _window(self, x: float, y: float, radius: float) -> np.ndarray:
        """Indices of the kept points within `radius` of (x, y)."""
        cx, cy = int((x - self.x0) // CELL), int((y - self.y0) // CELL)
        r = int(math.ceil(radius / CELL))
        parts = []
        for row in range(max(0, cy - r), min(self.ny, cy + r + 1)):
            lo = np.searchsorted(self._key, row * self.nx + max(0, cx - r), "left")
            hi = np.searchsorted(self._key, row * self.nx + min(self.nx - 1, cx + r), "right")
            if hi > lo:
                parts.append(np.arange(lo, hi))
        if not parts:
            return np.empty(0, np.int64)
        idx = np.concatenate(parts)
        return idx[(self.x[idx] - x) ** 2 + (self.y[idx] - y) ** 2 <= radius * radius]

    # -- trees ------------------------------------------------------------------------------------------------

    def trees(self) -> tuple[list[Result], list[Result]]:
        """(measured, set aside): a result for every tree, the set-aside ones with `details["reason"]`. The counts are in `skipped`."""
        raw: dict[str, Result] = {}
        aside: list[Result] = []

        def reject(tree: Tree, reason: str, **details) -> None:
            self.skipped[reason] += 1
            aside.append(Result(tree.id, 0.0, 0, tree.x, tree.y, {"reason": reason, **details}))

        for tree in self.tree_targets:
            ground = self.ground_near(tree.x, tree.y, GROUND_RADIUS) or self.ground_near(tree.x, tree.y, RING_RADIUS)
            if ground is None:
                reject(tree, "no ground returns beside it")
                continue
            idx = self._window(tree.x, tree.y, TREE_RADIUS)
            above = self.z[idx].astype(np.float64) - ground
            cls = self.c[idx]
            high = above >= MIN_HEIGHT_ABOVE
            bridge = int(((cls == BRIDGE) & high).sum())
            roof = int(((cls == BUILDING) & (above >= 1.0)).sum())
            veg_mask = high & ~np.isin(cls, SKIP_CLASSES)
            vegetation = np.sort(above[veg_mask])[::-1]
            if bridge >= BRIDGE_RETURNS:
                reject(tree, "under a bridge")
            elif roof >= max(3, ROOF_SHARE * (roof + len(vegetation))):
                reject(tree, "under or against a roof")
            elif len(vegetation) < MIN_RETURNS:
                reject(tree, "too few returns", returns=int(len(vegetation)))
            else:
                top = float(vegetation[min(TOP_RANK, len(vegetation)) - 1])
                raw[tree.id] = Result(tree.id, top, int(len(vegetation)), tree.x, tree.y, {"max": float(vegetation[0])})
        # Trees hidden under a neighbour's crown: the lidar shows the neighbour.
        cell = 8.0
        grid: dict[tuple[int, int], list[Tree]] = defaultdict(list)
        for tree in self.tree_targets:
            grid[(int(tree.x // cell), int(tree.y // cell))].append(tree)
        measured: list[Result] = []
        for tree in self.tree_targets:
            result = raw.get(tree.id)
            if result is None:
                continue
            if tree.estimate is not None and result.height - tree.estimate > max(HIDDEN_BY, HIDDEN_RATIO * tree.estimate):
                cx, cy = int(tree.x // cell), int(tree.y // cell)
                cover = None
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        for other in grid.get((cx + dx, cy + dy), ()):
                            if other.id == tree.id or other.id not in raw:
                                continue
                            reach = other.crown / 2 + NEIGHBOUR_REACH
                            if math.hypot(other.x - tree.x, other.y - tree.y) <= reach and raw[other.id].height >= result.height - 1.0:
                                cover = other.id
                if cover is not None:
                    reject(tree, "hidden under a taller neighbour", lidar=round(result.height, 1), estimate=round(tree.estimate, 1), neighbour=cover)
                    continue
            if tree.trunk is not None and result.height > TRUNK_CARRIES[0] + TRUNK_CARRIES[1] * tree.trunk:
                reject(tree, "taller than its trunk carries", lidar=round(result.height, 1), trunk_cm=round(tree.trunk, 1))
                continue
            if tree.limit is not None and result.height > tree.limit:
                reject(tree, "taller than its species grows (a taller tree's crown)", lidar=round(result.height, 1), limit=round(tree.limit, 1))
                continue
            if result.height < MIN_TREE:
                reject(tree, "no canopy at the tree (cut, or a shrub)", lidar=round(result.height, 1))
            elif result.height > MAX_TREE:
                reject(tree, "taller than any tree here", lidar=round(result.height, 1))
            else:
                result.height = round(result.height, 1)
                measured.append(result)
        return measured, aside

    # -- buildings --------------------------------------------------------------------------------------------

    def buildings(self, percentiles: tuple[float, ...] = ()) -> tuple[list[Result], list[Result]]:
        """Roof heights of the footprints. `percentiles` adds those percentiles of the roof to each result's details."""
        measured, aside = [], []
        for f in self.footprints:
            def reject(reason: str, **details):
                self.skipped["building: " + reason] += 1
                aside.append(Result(f.id, 0.0, 0, details={"reason": reason, **details}))

            if f.polygon.area < MIN_BUILDING_AREA:
                reject("too small")
                continue
            ground = self._ring_ground(f.polygon)
            if ground is None:
                reject("no ground round it")
                continue
            roof_area = f.polygon.buffer(-ROOF_SHRINK)
            if roof_area.is_empty or roof_area.area < 0.4 * f.polygon.area:
                roof_area = f.polygon
            minx, miny, maxx, maxy = roof_area.bounds
            cx, cy = (minx + maxx) / 2, (miny + maxy) / 2
            idx = self._window(cx, cy, math.hypot(maxx - minx, maxy - miny) / 2 + 1.0)
            inside = contains_xy(roof_area, self.x[idx], self.y[idx])
            idx = idx[inside]
            above = self.z[idx].astype(np.float64) - ground
            cls = self.c[idx]
            built = above[(cls == BUILDING) & (above >= 1.0)]
            used = built if len(built) >= MIN_ROOF_POINTS else above[(above >= MIN_HEIGHT_ABOVE) & ~np.isin(cls, SKIP_CLASSES[:1] + SKIP_CLASSES[3:])]
            if len(used) < max(MIN_ROOF_POINTS, MIN_ROOF_DENSITY * roof_area.area):
                reject("too few returns", returns=int(len(used)))
                continue
            roof = float(np.percentile(used, PERCENTILE))
            if not 2.0 <= roof <= MAX_BUILDING:
                reject("implausible", lidar=round(roof, 1))
                continue
            if len(built) < NOT_BUILT_SHARE * len(used) and roof > NOT_BUILT_TALL:
                reject("roof not classed as building (a tree?)", lidar=round(roof, 1), building_class=int(len(built)), returns=int(len(used)))
                continue
            details = {f"p{p:g}": round(float(np.percentile(used, p)), 1) for p in percentiles}
            details["building_class"] = int(len(built))
            details["area"] = round(f.polygon.area, 1)
            centre = f.polygon.centroid
            measured.append(Result(f.id, round(roof, 1), int(len(used)), round(centre.x, 2), round(centre.y, 2), details=details))
        return measured, aside

    def _ring_ground(self, polygon: Polygon) -> float | None:
        minx, miny, maxx, maxy = polygon.buffer(RING[1]).bounds
        x_lo, x_hi = max(0, int((minx - self.x0) // CELL)), min(self.nx, int((maxx - self.x0) // CELL) + 1)
        y_lo, y_hi = max(0, int((miny - self.y0) // CELL)), min(self.ny, int((maxy - self.y0) // CELL) + 1)
        gx, gy = np.meshgrid(self.x0 + (np.arange(x_lo, x_hi) + 0.5) * CELL, self.y0 + (np.arange(y_lo, y_hi) + 0.5) * CELL)
        ring = contains_xy(polygon.buffer(RING[1]), gx, gy) & ~contains_xy(polygon.buffer(RING[0]), gx, gy)
        ring &= self.valid[y_lo:y_hi, x_lo:x_hi]
        if not ring.any():
            return None
        return float(np.median(self.dem[y_lo:y_hi, x_lo:x_hi][ring]))


FILL_REACH = 150  # cells: ground further than this from any measured ground is left unknown


def _fill(dem: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """The ground where none was measured (under a building, a hole in the survey): the inverse-distance mean of the nearest measured
    cell along the row and the column, in both directions, within FILL_REACH cells."""
    ny, nx = dem.shape
    total, weight = np.zeros_like(dem), np.zeros_like(dem)

    def sweep(values, ok, axis, reverse):
        v, k = (np.flip(values, axis), np.flip(ok, axis)) if reverse else (values, ok)
        v, k = (v, k) if axis == 1 else (v.T, k.T)
        n = v.shape[1]
        position = np.where(k, np.arange(n)[None, :], -10**9)
        last = np.maximum.accumulate(position, axis=1)
        distance = np.arange(n)[None, :] - last
        found = np.take_along_axis(v, np.clip(last, 0, n - 1), axis=1)
        w = np.where((last >= 0) & (distance <= FILL_REACH), 1.0 / np.maximum(distance, 1), 0.0)
        found, w = (found, w) if axis == 1 else (found.T, w.T)
        if reverse:
            found, w = np.flip(found, axis), np.flip(w, axis)
        return found, w

    for axis in (0, 1):
        for reverse in (False, True):
            found, w = sweep(dem, valid, axis, reverse)
            total += found * w
            weight += w
    out = np.where(weight > 0, total / np.maximum(weight, 1e-12), np.nan)
    return np.where(valid, dem, out)


# --- the tables --------------------------------------------------------------------------------------------------


def write_trees(path: Path, results: list[Result]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        out = csv.writer(handle, lineterminator="\n")
        out.writerow(TREE_COLUMNS)
        for r in sorted(results, key=lambda r: r.id):
            out.writerow([r.id, f"{r.x:.2f}", f"{r.y:.2f}", f"{r.height:.1f}", r.returns])


def write_buildings(path: Path, results: list[Result]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        out = csv.writer(handle, lineterminator="\n")
        out.writerow(BUILDING_COLUMNS)
        for r in sorted(results, key=lambda r: r.id):
            top = r.details.get(f"p{TOP_PERCENTILE}")
            out.writerow([r.id, f"{r.x:.2f}", f"{r.y:.2f}", f"{r.height:.1f}", r.returns, r.details.get("building_class", ""), "" if top is None else f"{top:.1f}"])


def read_trees(path: Path) -> dict[str, tuple[float, float, float]]:
    """{id: (x, y, height)}; empty when there is no table."""
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as handle:
        return {row["id"]: (float(row["x"]), float(row["y"]), float(row["height"])) for row in csv.DictReader(handle)}


def read_buildings(path: Path) -> dict[str, tuple[float | None, float | None, float]]:
    """{id: (x, y, height)}; empty when there is no table. A table of the older form (`id,height,returns`, no position) is read too:
    its rows have x and y None and are applied with no position check, so the committed table and the code are never out of step."""
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as handle:
        return {
            row["id"]: (float(row["x"]) if row.get("x") else None, float(row["y"]) if row.get("y") else None, float(row["height"]))
            for row in csv.DictReader(handle)
        }


def read_tops(path: Path) -> dict[str, float]:
    """{id: the roof's 90th percentile, metres} for the table's roofs that were measured from returns the contractor classed as
    building (the `built` column holds at least MIN_ROOF_POINTS of them): a roof for certain, not a shed's or a yard's unclassified
    returns standing in for one. Empty for a table without the `built` and `top` columns."""
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as handle:
        return {
            row["id"]: float(row["top"]) for row in csv.DictReader(handle)
            if (row.get("built") or "").strip().isdigit() and int(row["built"]) >= MIN_ROOF_POINTS and (row.get("top") or "").strip()
        }


def keeps_height(tree, fixed=frozenset()) -> bool:
    """Whether a tree's own `height` stands against a measurement: only one a file in fixes/ gave it (a tree a fix added, or one
    whose id, or the id of the OpenStreetMap tree merged into it, is in `fixed`, the ids whose height a fix set). A `height` that
    came with the data does not: on a tree it is a mapper's round guess (10, 5, 4 on every one in the pilot, where the lidar finds
    4 to 16 m)."""
    if parse_length(tree.tags.get("height")) is None:
        return False
    return tree.id.startswith("fix:") or tree.id in fixed or tree.tags.get("osm") in fixed


def apply_trees(trees: list, table: dict[str, tuple[float, float, float]], fixed=frozenset()) -> int:
    """Give each tree (a features.Point) with a row in the table the measured height, tagged with its source, unless a fix gave it
    one (`keeps_height`). A row counts only for a tree within MATCH_DISTANCE of the row's position, so a tree a fix renumbered is
    never given another's. Returns how many trees took a height."""
    taken = 0
    for tree in trees:
        row = table.get(tree.id)
        if row is None or keeps_height(tree, fixed):
            continue
        if math.hypot(tree.x - row[0], tree.y - row[1]) > MATCH_DISTANCE:
            continue
        tree.tags = {**tree.tags, "height": f"{row[2]:.1f}", "height:source": HEIGHT_FROM_LIDAR}
        taken += 1
    return taken


def roof_rule(tags: dict, patched=()) -> str | None:
    """Which kind of height a building element has today, when a measured roof may replace it: "default" (no height, no storeys: a
    guess by type) or "levels" (a count of storeys and no height). None for everything else: a `height` of any origin (OpenStreetMap's,
    a fix's, the Town's or the City's survey, which carry the tag), a count of storeys a fix set (`patched` lists the tags a fix gave
    the element), a roof alone, a shelter, or a part that starts above the ground. `building:levels` stays in the tags either way."""
    if "building" not in tags and "building:part" not in tags:
        return None
    if (tags.get("building") or tags.get("building:part")) in ("no", "roof") or tags.get("amenity") == "shelter":
        return None
    if any(tags.get(k) for k in ("height", "building:height", "min_height", "building:min_level")):
        return None
    if tags.get("building:levels"):
        return None if "building:levels" in patched else "levels"
    return "default"


def wants_roof(tags: dict) -> bool:
    """Whether a building element has a guessed height (see `roof_rule`)."""
    return roof_rule(tags) == "default"


def storey_height(tags: dict) -> float | None:
    """The height the storeys alone give, as `features.building_height` computes it; None without a count."""
    if tags.get("building:levels") and not tags.get("height"):
        height, _, source = building_height(tags)
        return height if source == "levels" else None
    return None


def accepts(rule: str, lidar: float, tags: dict) -> str | None:
    """None when the measured roof may be used for a building whose height is `rule`; else the reason it is set aside."""
    if rule == "levels":
        stated = storey_height(tags)
        if stated is not None and not LEVELS_AGREE[0] <= lidar / stated <= LEVELS_AGREE[1]:
            return "far from its storeys"
    return None


def apply_buildings(elements: list[dict], table: dict[str, tuple[float, float, float]]) -> tuple[list[dict], dict]:
    """Elements with the measured roof height as `height` (and `height:source`) on the buildings whose height is a guess or only a
    count of storeys (`roof_rule`); the input is not changed. A row counts only for a building whose centroid is within
    BUILDING_MATCH_DISTANCE of the row's position (a fix-added building that was renumbered never takes another's). Returns the new
    list and counts: `given` by rule, `set_aside` by reason."""
    from .brookline import _building_shape
    from .features import element_id

    out = list(elements)
    counts = {"given": {"default": 0, "levels": 0}, "set_aside": {}}
    for i, element in enumerate(elements):
        if element.get("type") not in ("way", "relation"):
            continue
        row = table.get(element_id(element))
        if row is None:
            continue
        tags = element.get("tags") or {}
        rule = roof_rule(tags, element.get("patched", ()))
        if rule is None:
            continue
        shape = _building_shape(element)
        if row[0] is not None and (shape is None or math.hypot(shape.centroid.x - row[0], shape.centroid.y - row[1]) > BUILDING_MATCH_DISTANCE):
            counts["set_aside"]["moved"] = counts["set_aside"].get("moved", 0) + 1
            continue
        if (reason := accepts(rule, row[2], tags)) is not None:
            counts["set_aside"][reason] = counts["set_aside"].get(reason, 0) + 1
            continue
        out[i] = {**element, "tags": {**tags, "height": f"{row[2]:.1f}", "height:source": HEIGHT_FROM_LIDAR}}
        counts["given"][rule] += 1
    return out, counts


def matched(buildings: list, table: dict[str, tuple[float | None, float | None, float]]) -> dict[str, float]:
    """{id: measured roof height} for the buildings of a scene (features.Building) that have a row of their own in the table: the
    centroid of the building's flat-roofed polygons on the ground, taken together as the command measured them, lies within
    BUILDING_MATCH_DISTANCE of the row's position (a row of the older form, with no position, counts as it is)."""
    shapes: dict[str, list] = {}
    for b in buildings:
        if b.id in table and b.min_height < 0.5 and b.roof is None and b.polygon.geom_type == "Polygon":
            shapes.setdefault(b.id, []).append(b.polygon)
    out = {}
    for ident, polygons in shapes.items():
        x, y, height = table[ident][:3]
        if x is not None:
            area = sum(p.area for p in polygons)
            if area <= 0:
                continue
            cx = sum(p.centroid.x * p.area for p in polygons) / area
            cy = sum(p.centroid.y * p.area for p in polygons) / area
            if math.hypot(cx - x, cy - y) > BUILDING_MATCH_DISTANCE:
                continue
        out[ident] = height
    return out


def apply_rebuilt(buildings: list, roofs: dict[str, float], tops: dict[str, float], lower: bool = False) -> dict:
    """Give the buildings rebuilt since the City's survey the lidar's roof (see REBUILT). `buildings` are a scene's, after the survey's
    heights and tiers are on them; `roofs` is `matched(buildings, table)` and `tops` the 90th percentile of the roofs that are of
    building-class returns (`read_tops`). Looked at: a whole building (not a part) on the ground with a flat roof whose height is
    the survey's. It takes the lidar's median roof as its `height` (source "lidar", one roof: its tiers were of the building that
    stood there) where that lies above its highest surveyed roof by more than REBUILT; call this before the 3D models are matched,
    which then hold the model against the new height. With `lower` it looks for the other kind, after the models are matched: a
    building no model is drawn for whose roof's 90th percentile lies below its lowest surveyed roof by more than REBUILT. Either
    way not where the building's own count of storeys says the lidar is the one that is wrong (LEVELS_AGREE). Returns counts:
    `taller` or `lower`, and `far from its storeys` set aside."""
    wanted = "lower" if lower else "taller"
    counts = {wanted: 0, "far from its storeys": 0}
    seen = set()
    for b in buildings:
        if b.height_source != "city" or b.part or b.part_of or b.roof is not None or b.min_height >= 0.5 or b.id not in tops:
            continue
        if lower and (b.shells or b.absorbed_by):
            continue
        measured = roofs.get(b.id)
        if measured is None:
            continue
        high = b.height
        low = min((height for _, height in b.tiers), default=high) if b.tiers else high
        if measured > high + max(REBUILT[0], REBUILT[1] * high):
            kind = "taller"
        elif max(measured, tops[b.id]) < low - max(REBUILT[0], REBUILT[1] * low):
            kind = "lower"
        else:
            continue
        if kind != wanted:
            continue
        own = {k: v for k, v in b.tags.items() if k not in ("height", "height:source")}  # what the map itself says of the building
        if accepts("levels", measured, own) is not None:
            kind = "far from its storeys"
        else:
            b.height, b.height_source, b.tiers = measured, "lidar", None
            b.tags = {**b.tags, "height": f"{measured:.1f}", "height:source": HEIGHT_FROM_LIDAR}
        if b.id not in seen:
            seen.add(b.id)
            counts[kind] += 1
    return counts


# --- the survey's files ------------------------------------------------------------------------------------------


def tile_list(bbox_wsen: tuple[float, float, float, float]) -> list[dict]:
    """The survey's tiles that cover the box, from the National Map API: [{name, url, size}]."""
    w, s, e, n = bbox_wsen
    query = f"{API}?datasets=Lidar%20Point%20Cloud%20(LPC)&bbox={w},{s},{e},{n}&max=200&outputFormat=JSON"
    request = urllib.request.Request(query, headers={"User-Agent": USER_AGENT})
    for attempt in range(5):  # the service answers 504 now and then
        try:
            with urllib.request.urlopen(request, timeout=60) as reply:
                items = json.load(reply)["items"]
            break
        except Exception as error:
            if attempt == 4:
                raise SystemExit(f"the National Map did not answer: {error}") from error
            time.sleep(10)
    tiles = [
        {"name": item["downloadURL"].rsplit("/", 1)[-1], "url": item["downloadURL"], "size": int(item["sizeInBytes"])}
        for item in items if SURVEY in item.get("title", "") and item.get("downloadURL")
    ]
    return sorted(tiles, key=lambda t: t["name"])


def fetch(bbox_wsen: tuple[float, float, float, float], folder: Path) -> list[Path]:
    """Download the tiles for the box into `folder`, one at a time (the server answers 429 to a second connection), resuming a part
    file and reusing a complete one."""
    folder.mkdir(parents=True, exist_ok=True)
    tiles = tile_list(bbox_wsen)
    if not tiles:
        raise SystemExit(f"the National Map lists no tiles of {SURVEY} for {bbox_wsen}")
    paths = []
    for tile in tiles:
        dest = folder / tile["name"]
        paths.append(dest)
        if dest.exists() and dest.stat().st_size == tile["size"]:
            print(f"using {dest.name}")
            continue
        print(f"downloading {tile['name']} ({tile['size'] / 1e6:.0f} MB) ...")
        attempts = 0
        while not dest.exists() or dest.stat().st_size < tile["size"]:
            have = dest.stat().st_size if dest.exists() else 0
            if have and dest.read_bytes()[:4] != b"LASF":
                dest.unlink()
                have = 0
            request = urllib.request.Request(tile["url"], headers={"User-Agent": USER_AGENT, **({"Range": f"bytes={have}-"} if have else {})})
            try:
                with urllib.request.urlopen(request, timeout=120) as reply, dest.open("ab" if have and reply.status == 206 else "wb") as out:
                    while block := reply.read(1 << 20):
                        out.write(block)
            except Exception as error:  # 429 while another request runs, a dropped connection: wait and resume
                attempts += 1
                if attempts > 60:
                    raise SystemExit(f"could not download {tile['url']}: {error}") from error
                time.sleep(15)
        if dest.read_bytes()[:4] != b"LASF":
            raise SystemExit(f"{dest} is not a LAS file")
    return paths


def read_tile(path: Path, extent: tuple[float, float, float, float], chunk: int = 4_000_000):
    """Yield (x, y, z, classification) in world metres for the points of one LAZ file inside `extent`. Needs laspy with lazrs."""
    try:
        import laspy
    except ImportError as error:
        raise SystemExit('reading lidar needs laspy: pip install -e "./pipeline[lidar]"') from error
    from pyproj import Transformer

    to_world = Transformer.from_crs(LAS_CRS, world.WORLD_PROJ4, always_xy=True)
    with laspy.open(path) as reader:
        header = reader.header
        e, n = to_world.transform([header.mins[0], header.maxs[0], header.mins[0], header.maxs[0]], [header.mins[1], header.mins[1], header.maxs[1], header.maxs[1]])
        if (
            max(e) - world.ORIGIN_E + SHIFT[0] < extent[0] or min(e) - world.ORIGIN_E + SHIFT[0] > extent[2]
            or max(n) - world.ORIGIN_N + SHIFT[1] < extent[1] or min(n) - world.ORIGIN_N + SHIFT[1] > extent[3]
        ):
            return
        for points in reader.chunk_iterator(chunk):
            e, n = to_world.transform(np.asarray(points.x), np.asarray(points.y))
            x, y = np.asarray(e) - world.ORIGIN_E + SHIFT[0], np.asarray(n) - world.ORIGIN_N + SHIFT[1]
            inside = (x >= extent[0]) & (x <= extent[2]) & (y >= extent[1]) & (y <= extent[3])
            if inside.any():
                yield x[inside], y[inside], np.asarray(points.z)[inside], np.asarray(points.classification)[inside]


def measure(survey: Survey, paths: list[Path]) -> None:
    """Two passes over the tiles (the ground, then what stands on it)."""
    for number, step in ((1, survey.add_ground), (2, survey.add_surface)):
        for path in paths:
            print(f"pass {number}: {path.name}")
            for x, y, z, cls in read_tile(path, survey.extent):
                step(x, y, z, cls)
        (survey.end_ground if number == 1 else survey.end_surface)()
