"""Crown widths measured from the USGS lidar point cloud (the same survey as `lidar.py`: MA_CentralEastern_2021_B21, collected
20 March to 24 April 2021, leaves off; credit "USGS 3D Elevation Program").

A tree's height is measured from the lidar (`lidar.py`); its crown width was still a guess from height and trunk (`trees.describe`).
The same returns say how wide the crown is: a bare broadleaf crown returns from its branches and twigs, sparse but present out to
near the edge of the crown, and an evergreen returns in full.

How a crown is measured (every constant is named below, with its reason; `measured/README.md` has the checks):

* The returns are the vegetation returns (anything the contractor classed above the ground that is not a roof, bridge, water or
  noise) at least `max(MIN_ABOVE, BASE_SHARE x height)` above the ground, within `REACH` of the tree. Lower returns are shrubs, cars,
  people, and the trunk.
* Round the tree the returns are cut into `SECTORS` equal sectors. In each, they are taken in order of distance from the tree, and
  the crown reaches as far out as they continue without a gap of more than `GAP`: past a gap it is air, or another tree's crown.
  Crowns are open when bare, so the gap is wide (1.5 m: a bare crown of 20 m2 of foliage still has several returns per metre of
  branch run), and the walk must start within `START` of the tree.
* Neighbours: every other tree of the scene and every unmapped top (a crown no tree is mapped at) has a share of the returns. A return
  belongs to the tree whose power distance to it is least (distance squared less the square of `NEIGHBOUR_RADIUS` x its height), so a
  tall tree has a larger share than a small one beside it. Returns of another share are not this tree's. A sector whose crown
  runs on into another tree's share (or against a building's returns: a crown stops at a wall) is "clipped": its reach is only a
  lower bound, and it is left out of the diameter; the diameter is that of the circle whose area is the mean of the squared reach
  of the free sectors. A crown with fewer than `MIN_FREE` free sectors is not measured.
* "Sure enough" (a row in the table): the tree has a lidar height (so it passed every check of `lidar.py`: not under a roof, not
  hidden, not a sapling beside a wall), the crown has at least `MIN_RETURNS` returns, `MIN_FREE` free sectors, and its
  free sectors agree with each other (`MAX_SPREAD`: a crown that is much longer one way than the others has an unmapped neighbour
  or a wall in it).

The measurement is of the bare crown. See `calibrate` for what it was compared with, and the table `measured/crown_widths.csv`.
"""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import lidar, world  # noqa: F401  (world: the same frame as the point cloud)

KEY = "crowns"
TABLE = "crown_widths.csv"
COLUMNS = ("id", "x", "y", "diameter", "returns")
MATCH_DISTANCE = lidar.MATCH_DISTANCE  # a table row belongs to a tree only if the tree stands within this of the row's position
SOURCE = "USGS lidar 2021"  # `diameter_crown:source`

# --- measuring ---------------------------------------------------------------------------------------------------
SECTORS = 24
REACH = 14.0  # metres: no crown here is wider than this from its trunk
MIN_ABOVE = 1.5  # metres above the ground: lower returns are people, cars at the kerb, the lawn
BASE_SHARE = 0.25  # ... and returns lower than this share of the tree's height are its trunk and the shrubs under it
GAP = 1.5  # metres without a return that ends a crown
START = 3.0  # the nearest return of a sector must be this close to the tree, else the sector holds no crown
NEIGHBOUR_RADIUS = 0.4  # a neighbour's crown radius is taken to be this x its height, to share returns by power distance
CLEAR = 3.0  # metres of open air beyond a crown's edge, or the sector is clipped (a neighbour's crown or a wall is too near to say where this one ends)
BIN = 1.0  # metres: the radial bins of the highest returns
VALLEY = 3.0  # metres: the highest returns fall this far below the crown's own, then rise this far: the next tree's crown
CEILING = 2.5  # metres above the tree's own top: returns higher than that are a taller tree's
VALLEY_FROM = 2.0  # metres from the trunk: the middle of a limbed crown is open
MIN_RETURNS = 30
MIN_FREE = 16  # of SECTORS: two thirds of the crown's edge must be in open air
MAX_SPREAD = 0.35  # the free sectors' reach, standard deviation over mean
MIN_DIAMETER = 1.0
MAX_DIAMETER = 28.0

SKIP = set(lidar.SKIP_CLASSES)
BUILDING = lidar.BUILDING


@dataclass
class Tree:
    """A tree of the scene: where it stands, how tall it is, and whether that height is the lidar's. Only a tree with a lidar height
    is measured (it has passed every check of `lidar.py`: not under a roof, not hidden under a taller tree, not a sapling where an old
    tree stood); the others only share the returns round them."""

    id: str
    x: float
    y: float
    height: float
    lidar: bool = True
    evergreen: bool = False


Seed = Tree  # what `measure_crown` needs of a neighbour: where and how tall


@dataclass
class Crown:
    id: str
    x: float
    y: float
    diameter: float  # the circle of the free sectors' mean area, metres
    returns: int  # vegetation returns in the crown
    free: int = 0  # sectors that end in open air
    spread: float = 0.0  # standard deviation of the free sectors' reach over its mean
    reach: list = field(default_factory=list)  # per sector, metres
    clipped: list = field(default_factory=list)  # per sector: True where the crown runs into a neighbour or a wall
    reason: str | None = None  # why it is not a measurement


def walk(radii: np.ndarray, heights: np.ndarray | None = None, ceiling: float = math.inf, gap: float | None = None, start: float | None = None) -> tuple[float, bool]:
    """How far out a crown reaches along one sector: the radii of its returns (any order) and their heights; the farthest of the run
    that starts within `start` and has no gap wider than `gap`, and that stops at a valley (the highest returns, bin by bin outward,
    fall by `VALLEY` and then rise by `VALLEY`: another tree's crown begins). Returns (reach, valley): 0 when the nearest return is
    farther than `start`; `valley` is whether the walk ended at one."""
    gap, start = GAP if gap is None else gap, START if start is None else start
    if len(radii) == 0:
        return 0.0, False
    order = np.argsort(radii)
    r = np.asarray(radii)[order]
    if r[0] > start:
        return 0.0, False
    breaks = np.nonzero(np.diff(r) > gap)[0]
    end = float(r[breaks[0]] if len(breaks) else r[-1])
    if heights is None or VALLEY is None:
        return end, False
    h = np.asarray(heights)[order]
    keep = r <= end
    r, h = r[keep], h[keep]
    bins = np.minimum((r / BIN).astype(int), int(end / BIN))
    top = np.full(bins.max() + 1, -np.inf)
    np.maximum.at(top, bins, h)
    over = np.nonzero(top > ceiling)[0]
    if len(over):  # returns above the tree's own top: a taller tree's crown begins here
        end, top = float(over[0] * BIN), top[: over[0]]
        if len(top) == 0 or end <= 0:
            return 0.0, True
        valley = True
    else:
        valley = False
    peak, low, dipped = -np.inf, np.inf, False
    for b, v in enumerate(top):
        if not np.isfinite(v):
            continue
        if b * BIN < VALLEY_FROM:
            peak = max(peak, v)
            continue
        if dipped and v >= low + VALLEY:
            return b * BIN, True
        if v <= peak - VALLEY:
            dipped, low = True, min(low, v)
        elif v > peak:
            peak = v
            dipped, low = False, np.inf
        if dipped:
            low = min(low, v)
    return end, valley


def measure_crown(
    seed: Seed,
    x: np.ndarray,
    y: np.ndarray,
    h: np.ndarray,
    cls: np.ndarray,
    others: list[Seed],
    wall: np.ndarray | None = None,
) -> Crown:
    """The crown of one tree. `x`, `y`, `h`, `cls` are the returns round it (world metres, metres above the ground, the
    contractor's class), `others` the trees (mapped or not) that may share them, `wall` which of the returns stand in or against a
    building of the map (the contractor classed some walls as vegetation)."""
    dx, dy = x - seed.x, y - seed.y
    r = np.hypot(dx, dy)
    near = r <= REACH
    wall = np.zeros(len(x), bool) if wall is None else np.asarray(wall, bool)
    dx, dy, r, h, cls, wall = dx[near], dy[near], r[near], h[near], cls[near], wall[near]
    building = (cls == BUILDING) | wall
    veg = ~np.isin(cls, tuple(SKIP)) & ~wall & (h >= max(MIN_ABOVE, BASE_SHARE * seed.height))
    # Whose returns are they? Power distance to each tree: d^2 - (NEIGHBOUR_RADIUS x height)^2.
    own = r * r - (NEIGHBOUR_RADIUS * seed.height) ** 2
    mine = np.ones(len(r), bool)
    for o in others:
        if math.hypot(o.x - seed.x, o.y - seed.y) > 2 * REACH:
            continue
        theirs = (dx - (o.x - seed.x)) ** 2 + (dy - (o.y - seed.y)) ** 2 - (NEIGHBOUR_RADIUS * o.height) ** 2
        mine &= own <= theirs
    angle = (np.arctan2(dy, dx) % (2 * math.pi)) / (2 * math.pi) * SECTORS
    sector = np.minimum(angle.astype(int), SECTORS - 1)
    reach, clipped = [], []
    used = 0
    for k in range(SECTORS):
        in_k = sector == k
        pick = in_k & veg & mine
        own_r = r[pick]
        e, valley = walk(own_r, h[pick], seed.height + CEILING)
        reach.append(e)
        used += int((own_r <= max(e, 1e-9)).sum()) if e > 0 else 0
        # Is the crown's edge in open air? Nothing (another tree's crown, a wall) within CLEAR beyond it.
        stop = valley or e > REACH - CLEAR  # a walk that reaches the edge of what is looked at is not over
        if not stop:
            ahead = r[in_k & (veg | building)]
            ahead = ahead[ahead > e + 1e-9] if e > 0 else ahead[ahead > START + 1e-9]
            stop = bool(len(ahead) and ahead.min() - (e if e > 0 else START) < CLEAR)
        clipped.append(stop)
    reach_a, clip_a = np.array(reach), np.array(clipped)
    free = (~clip_a) & (reach_a > 0)
    # A sector that holds no crown at all (open air at once) is free with a reach of 0; a tree that is a bare column has none.
    free_all = ~clip_a
    crown = Crown(seed.id, seed.x, seed.y, 0.0, used, int(free_all.sum()), 0.0, [round(float(v), 2) for v in reach_a], [bool(c) for c in clip_a])
    if used < MIN_RETURNS:
        crown.reason = "too few returns"
        return crown
    if free_all.sum() < MIN_FREE:
        crown.reason = "runs into neighbours or walls on too many sides"
        return crown
    f = reach_a[free_all]
    mean = float(f.mean())
    if mean <= 0:
        crown.reason = "no crown"
        return crown
    crown.spread = float(f.std() / mean)
    crown.diameter = 2.0 * math.sqrt(float((f * f).mean()))
    return crown


# --- the survey --------------------------------------------------------------------------------------------------

WALL_MARGIN = 1.0  # metres: returns this close to a building of the map, or inside it, are the building's (some walls are classed vegetation)
NEIGHBOUR_WINDOW = 2 * REACH  # trees farther than this from a tree do not share its returns
ALLOWANCE = {"broadleaf": 0.0, "evergreen": 0.0}  # metres added to a measured diameter, by leaf type (see `measured/README.md`)


class Canopy(lidar.Survey):
    """Point clouds in, crown widths out. Used as `lidar.Survey` is: feed every tile through `add_ground`, call `end_ground`, feed
    every tile through `add_surface`, call `end_surface`, then ask `crowns()`. (`lidar.measure(canopy, paths)` does it.) It keeps the
    returns within REACH of a tree, so it holds far more than a `Survey` does: run the pilot's four tiles in about a gigabyte."""

    def __init__(self, trees: list[Tree], footprints: list[lidar.Footprint] = ()):
        super().__init__([lidar.Tree(t.id, t.x, t.y) for t in trees], list(footprints))
        self.canopy_trees = list(trees)
        self.h = np.empty(0, np.float32)

    def _wanted(self) -> np.ndarray:
        """The cells whose returns are kept: every cell within REACH of a tree."""
        cx = np.floor((np.array([t.x for t in self.tree_targets]) - self.x0) / lidar.CELL).astype(int)
        cy = np.floor((np.array([t.y for t in self.tree_targets]) - self.y0) / lidar.CELL).astype(int)
        seeds = np.zeros((self.ny, self.nx), bool)
        inside = (cx >= 0) & (cx < self.nx) & (cy >= 0) & (cy < self.ny)
        seeds[cy[inside], cx[inside]] = True
        keep = np.zeros_like(seeds)
        reach = int(math.ceil((REACH + 1.0) / lidar.CELL))
        for dy in range(-reach, reach + 1):
            for dx in range(-reach, reach + 1):
                if dx * dx + dy * dy > ((REACH + 1.0) / lidar.CELL) ** 2:
                    continue
                keep[max(0, dy): self.ny + min(0, dy), max(0, dx): self.nx + min(0, dx)] |= seeds[max(0, -dy): self.ny - max(0, dy), max(0, -dx): self.nx - max(0, dx)]
        return keep

    def end_surface(self) -> None:
        super().end_surface()
        self.h = (self.z - self.dem.ravel()[self._key]).astype(np.float32)  # above the ground of its own 1 m cell

    def crowns(self) -> tuple[list[Crown], list[Crown]]:
        """(measured, set aside): a `Crown` for every tree with a lidar height; the set-aside ones have `reason`."""
        import shapely
        from shapely.geometry import box

        footprints = [f.polygon for f in self.footprints]
        index = shapely.STRtree(footprints) if footprints else None
        cell = NEIGHBOUR_WINDOW
        grid: dict[tuple[int, int], list[Tree]] = defaultdict(list)
        for t in self.canopy_trees:
            grid[(int(t.x // cell), int(t.y // cell))].append(t)
        measured, aside = [], []
        for tree in self.canopy_trees:
            if not tree.lidar:
                continue
            idx = self._window(tree.x, tree.y, REACH)
            ok = np.isfinite(self.h[idx])
            idx = idx[ok]
            x, y, h, c = self.x[idx], self.y[idx], self.h[idx], self.c[idx]
            wall = np.zeros(len(idx), bool)
            if index is not None and len(idx):
                near = index.query(box(tree.x - REACH - WALL_MARGIN, tree.y - REACH - WALL_MARGIN, tree.x + REACH + WALL_MARGIN, tree.y + REACH + WALL_MARGIN))
                if len(near):
                    wall = shapely.contains_xy(shapely.union_all([footprints[i] for i in near]).buffer(WALL_MARGIN), x, y)
            cx, cy = int(tree.x // cell), int(tree.y // cell)
            others = [o for dx in (-1, 0, 1) for dy in (-1, 0, 1) for o in grid.get((cx + dx, cy + dy), ()) if o.id != tree.id]
            crown = measure_crown(tree, x, y, h, c, others, wall)
            if crown.reason is None:
                crown.diameter = round(crown.diameter + ALLOWANCE["evergreen" if tree.evergreen else "broadleaf"], 1)
                if not MIN_DIAMETER <= crown.diameter <= MAX_DIAMETER:
                    crown.reason = "implausible"
            (aside if crown.reason else measured).append(crown)
            if crown.reason:
                self.skipped["crown: " + crown.reason] += 1
        return measured, aside


# --- the table ---------------------------------------------------------------------------------------------------


def write(path: Path, crowns: list[Crown]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        out = csv.writer(handle, lineterminator="\n")
        out.writerow(COLUMNS)
        for c in sorted(crowns, key=lambda c: c.id):
            out.writerow([c.id, f"{c.x:.2f}", f"{c.y:.2f}", f"{c.diameter:.1f}", c.returns])


def read(path: Path) -> dict[str, tuple[float, float, float]]:
    """{id: (x, y, diameter)}; empty when there is no table."""
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as handle:
        return {row["id"]: (float(row["x"]), float(row["y"]), float(row["diameter"])) for row in csv.DictReader(handle)}


def seeds(trees: list, heights: dict[str, tuple[float, float, float]], bounds: tuple[float, float, float, float]) -> list[Tree]:
    """The trees of a scene (features.Point) inside `bounds` (x0, y0, x1, y1) as `Canopy` wants them. `heights` is the table of
    measured tree heights, {id: (x, y, height)} (`lidar.read_trees`): a tree with a row there (within MATCH_DISTANCE of it) is
    measured, the others stand at their estimated height and only share the returns round them."""
    import zlib

    from . import trees as tree_module

    x0, y0, x1, y1 = bounds
    out = []
    for tree in trees:
        if not (x0 <= tree.x < x1 and y0 <= tree.y < y1):
            continue
        shape = tree_module.describe(tree.tags, zlib.crc32(tree.id.encode()))
        row = heights.get(tree.id)
        has = row is not None and math.hypot(tree.x - row[0], tree.y - row[1]) <= MATCH_DISTANCE
        out.append(Tree(tree.id, tree.x, tree.y, row[2] if has else shape.height, has, shape.form in tree_module.EVERGREEN_FORMS))
    return out


def survey(scene, heights: dict[str, tuple[float, float, float]], bounds: tuple[float, float, float, float], files: list) -> Canopy:
    """Read the point cloud tiles `files` round the trees of `scene` inside `bounds` and return the `Canopy`, ready for `crowns()`.
    `heights` is the table of measured tree heights (see `seeds`). The buildings that stand on the ground are the walls a crown
    stops at."""
    footprints = [lidar.Footprint(b.id, b.polygon) for b in scene.buildings if b.min_height < 0.5 and b.polygon.geom_type == "Polygon"]
    canopy = Canopy(seeds(scene.trees, heights, bounds), footprints)
    lidar.measure(canopy, files)
    return canopy


# --- what the build takes ----------------------------------------------------------------------------------------
# Against the 77 crowns of the pilot that were measured in the aerial photograph of July 2023, the lidar's crown is off by 1.0 m
# (median; the estimate from species and trunk it replaces, by 1.6 m). The crowns it gets badly wrong are of two kinds, and both
# show in the crown's width against the tree's height:
NARROWEST = 0.3  # x the height. Narrower: a young tree whose bare twigs returned almost nothing (a 5 m maple "1 m wide")
WIDEST = 1.5  # x the height. Wider: a sapling under or beside a big tree, measured with its neighbour's crown (3 m tall, "7 m wide")
# And a weeping tree is drawn as a mound with a hanging skirt as wide as the tree is tall: bare, the lidar finds only the frame
# the skirt hangs from (2.5 m narrower, median), so a weeping tree keeps its drawn width.


def apply(trees: list, table: dict[str, tuple[float, float, float]], fixed=frozenset()) -> int:
    """Give each tree (a features.Point) with a row in the table the measured crown width as `diameter_crown`, tagged with its source.
    A tree that has a `diameter_crown` already (the aerial photograph's, a fix's, a mapper's) keeps it, and so does one whose id (or
    the id of the OpenStreetMap tree merged into it) is in `fixed`. A row counts only for a tree within MATCH_DISTANCE of the row's
    position, so a tree a fix renumbered is never given another's. Not taken either: a crown for a tree with no `height` (the
    table is of trees with a measured height; a tree known by its crown alone would take its height from it), a crown outside
    NARROWEST to WIDEST of the tree's height, and a weeping tree's. Call it after the measured heights are applied. Returns how
    many trees took a crown."""
    from . import trees as tree_module

    taken = 0
    for tree in trees:
        row = table.get(tree.id)
        if row is None or tree.tags.get("diameter_crown") or tree.id in fixed or tree.tags.get("osm") in fixed:
            continue
        if math.hypot(tree.x - row[0], tree.y - row[1]) > MATCH_DISTANCE:
            continue
        height = tree_module._number(tree.tags.get("height"))
        if height is None or not NARROWEST * height <= row[2] <= WIDEST * height:
            continue
        if tree_module.describe(tree.tags).form == "weeping":
            continue
        tree.tags = {**tree.tags, "diameter_crown": f"{row[2]:.1f}", "diameter_crown:source": SOURCE}
        taken += 1
    return taken
