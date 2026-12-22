"""Road and rail bridges over water: a raised deck on piers, with parapets, that a walker can cross.

The map has such a bridge as a bundle of ways tagged `bridge` (carriageways, tracks, sidewalks), each drawn until
now as a strip lying on the water. Here the bundle becomes one *span*: the stretch from just before the water to just
after it is a deck that rises from the bank, runs level and comes down again, with the carriageway, the tracks and the
sidewalks on it, the road's paint, a fascia and an underside, piers in the water and a parapet along each edge. What
is left of the ways on the banks stays ordinary road, so everything that meets the bridge there still does.

What comes from data, and what is the generic shape:

* Which ways are one bridge, and the deck's outline: the ways' own lines and widths, or a `man_made=bridge` area
  where the map (or a fix) has one round the carriageway.
* How high the deck is: the project tags `bridge:deck` and `bridge:water`, both metres NAVD88 from the same survey
  (the roadway at mid-span and the water under it), on the outline or on any of the bridge's ways. The model's
  ground is flat, so the deck stands that far above the model's water. A bridge with no such tags rises a little
  (DEFAULT_RISE), enough to read as one.
* `bridge:depth` (roadway to the lowest edge of the structure), `bridge:structure` (`arch` draws arches between the
  piers; anything else flat-bottomed beams), `bridge:parapet` (`railing`, `wall` or `none`) with
  `bridge:parapet:height`, `material` (`steel` or stone: the structure's colour) and `colour` (its paint).
* Piers: points tagged `bridge:support=pier` on the deck (`width` across the bridge from tip to tip, `length` along it); a bridge
  with none gets piers at a generic spacing. A point with no `width` that lies to one side of the deck is a pier
  under that half of it (two girder lines on staggered piers).
* Ribs above the roadway (a through truss or arch): `bridge:truss:profile`, the level of each rib's top (metres
  NAVD88, like `bridge:deck`) at distances along the axis that `bridge:origin` ("lon,lat") and `bridge:heading`
  (degrees) give, and `bridge:truss:t`, how far either side of that axis the two ribs stand. The ribs, a hanger
  under each stated point and the bracing across the top are the generic shape.
* Which of two bridges that cross is on top: their measured levels. The lower keeps under the upper one. Where
  the levels of both were not measured the two meet on the ground, as two streets do: each is raised only as far as
  the crossing if that is near one of its ends, and a bridge crossed in its middle is not raised at all (a deck
  across a street would be a wall across it: the model's ground has one level).
* The ramps are not data. Until the model has terrain a deck has to come down to flat ground at both banks, so it
  rises no steeper than MAX_SLOPE and a short bridge stays lower than it was measured.

Everything is worked out once (`Spans`), in world metres, and handed to the tiles piece by piece: each slice of a deck
belongs to the tile its middle lies in.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import unary_union
from shapely.strtree import STRtree

from . import world
from .features import parse_colour, polygons_of
from .markings import ASPHALT, MARK_LIFT, PATCH_DARK, PATCH_LIFT, PATCH_LIGHT, asphalt_at
from .mesh import MeshBuilder, colour_bytes, triangulate

# --- which ways are a bridge --------------------------------------------------------------------------------
MIN_WET = 4.0  # a way must run this far over water to be a bridge over it
MIN_SPAN = 8.0  # and the raised stretch must be this long: less is a culvert
JOIN = 12.0  # two stretches over water whose ends are this close, in line, are one bridge (a pier island, a split way)
ALONGSIDE = 12.0  # two carriageways with no more than this between their edges are one bridge (a median, tracks)
LEVELS_APART = 1.4  # two measured bridges that cross are at one level unless one deck is this much higher
UNDER = 0.4  # a bridge that passes under another keeps this far below its structure
END_SHARE = 0.35  # a crossing within this share of a bridge's length from one end leaves the rest of it raised
PARALLEL = math.cos(math.radians(30))
SIDE_REACH = 6.0  # a sidewalk or cycle track this close to the bridge's carriageways is on it
LANDING = 0.3  # the deck starts and ends this far back from the water's edge
GAP = 4.0  # a gap this wide between two strips of one bridge is deck too (a median, a kerb)
EDGE = 0.35  # the deck reaches this far beyond its outermost strip: where the parapet stands

# --- how high ---------------------------------------------------------------------------------------------------
MAX_SLOPE = 0.07  # the steepest a deck rises
DEFAULT_RISE, RISE_LIMITS = 0.02, (0.3, 2.0)  # a bridge of no stated height: a share of its length, within limits
MIN_TOP = 0.2
LOW = 0.6  # where the deck is lower than this, the ground under it is left out (the deck is the ground there)

# --- the structure ----------------------------------------------------------------------------------------------
BEAM, ARCH = "beam", "arch"
DEPTH = {BEAM: 1.3, ARCH: 0.8}  # roadway to the lowest edge of the structure (an arch: at its crown)
DEPTH_SHARE = 0.45  # but no more than this share of the deck's height above the water
CLEAR = 0.5  # the structure is open underneath where it clears the water by this much; lower, it is a solid abutment
SINK = 0.4  # how far below the water's surface abutments and piers are drawn
PIER_SPACING = {BEAM: 28.0, ARCH: 32.0}  # between generic piers
PIER_LENGTH = {BEAM: 1.8, ARCH: 2.6}  # along the bridge, where the data gives none
PIER_OUT = 0.5  # a pier is this much wider than the deck on each side, where the data gives no width
NOSE = 0.65  # a pier's pointed end up and down the river: this share of its length, beyond its width
PIER_REACH = 2.5  # a `bridge:support` point this far outside the deck still belongs to it
ARCH_RISE = 0.22  # an arch rises this share of its span, if the deck is high enough
ARCH_SPRING = 0.4  # and springs from this far above the water
ARCH_STEPS = 10
STEEL_MADE = ("steel", "iron", "metal")
RIB = (0.5, 0.6)  # a rib above the roadway: its size across and its depth
HANGER = 0.2  # the posts between a rib and the deck
BRACE = (0.3, 0.4)  # the bracing between the two ribs
BRACE_CLEAR = 5.0  # only where the ribs stand this far above the roadway

# --- the parapet ------------------------------------------------------------------------------------------------
RAILING, WALL, NONE = "railing", "wall", "none"
PARAPET_HEIGHT = {RAILING: 1.1, WALL: 1.0}
PARAPET_LIMITS = (0.4, 2.5)
POST_SPACING, POST = 2.4, 0.11
BAR_SPACING, BAR = 0.3, 0.03
RAIL = (0.07, 0.06)  # a rail's size across and its height
RAIL_FOOT = 0.12  # the lower rail's height above the sidewalk
WALL_THICK = 0.32

# --- cross-sections ---------------------------------------------------------------------------------------------
RAMP_STEP, LEVEL_STEP = 3.0, 14.0  # spacing of the cross-sections on the ramps and on the level
MIN_STEP = 0.4
MIN_PIECE = 0.01  # square metres; a smaller scrap is dropped

STEEL = "#6e7b7b"  # painted girders
STONE = "#a9a59b"  # granite piers, abutments and small arches
RAILS = "#3a4648"
SIDEWALK = "#bdb9b0"  # concrete: tiles.COVERS["paths"]["concrete"]
BALLAST = "#6b6259"  # tiles.MATERIALS["rail"]
UNDERSIDE = 0.55  # how dark the underside is against the structure's colour
FAR_DECK = "#77736b"  # the far-view copy: one colour for the whole deck

# Colours of the path covers a sidewalk on a bridge may have (tiles.COVERS["paths"]; kept here because tiles.py imports this module).
PATH_COLOURS = {
    "wood": "#8b7f6b", "brick": "#946f5f", "sett": "#94908a", "metal": "#7f8386", "paving_stones": "#b3ada3",
    "concrete": "#bdb9b0", "gravel": "#b3a688", "sand": "#cdbb93", "dirt": "#9c8566", "asphalt": "#857d70", "paved": "#b9b4a8", "sidewalk": "#a8a49c",
}


def _number(value) -> float | None:
    """A plain number from a tag (levels may be negative, which features.parse_length does not read)."""
    try:
        return float(str(value).strip().split()[0].replace(",", "."))
    except (TypeError, ValueError, IndexError):
        return None


def _lines(geom) -> list[LineString]:
    if geom is None or geom.is_empty:
        return []
    if geom.geom_type == "LineString":
        return [geom]
    return [line for part in getattr(geom, "geoms", []) for line in _lines(part)]


def _direction(line: LineString) -> np.ndarray:
    a, b = np.asarray(line.coords[0])[:2], np.asarray(line.coords[-1])[:2]
    d = b - a
    n = float(np.hypot(*d))
    return d / n if n > 1e-9 else np.array([1.0, 0.0])


@dataclass
class Frame:
    """A bridge's own axes: `s` metres along it from the start of the raised stretch, `t` metres to the left."""

    origin: np.ndarray
    along: np.ndarray

    @property
    def across(self) -> np.ndarray:
        return np.array([-self.along[1], self.along[0]])

    def st(self, xy) -> tuple[np.ndarray, np.ndarray]:
        d = np.asarray(xy, dtype=float).reshape(-1, 2) - self.origin
        return d @ self.along, d @ self.across

    def xy(self, s, t) -> np.ndarray:
        s, t = np.asarray(s, dtype=float), np.asarray(t, dtype=float)
        return self.origin + s[..., None] * self.along + t[..., None] * self.across

    def band(self, s0: float, s1: float, t0: float, t1: float) -> Polygon:
        return Polygon(self.xy(np.array([s0, s1, s1, s0]), np.array([t0, t0, t1, t1])))


@dataclass
class Pier:
    s: float  # along the bridge
    t: float  # its middle, across
    width: float  # across the bridge, without its two pointed ends
    length: float  # along it
    id: str | None = None


@dataclass
class Span:
    id: str
    name: str | None
    tags: dict
    frame: Frame
    length: float
    deck: object  # the raised deck's footprint (a polygon or several)
    top: float  # the level part's height above the model's ground
    ramp: float  # the length of the rise at each end
    depth: float
    structure: str
    parapet: str
    parapet_height: float
    colour: str  # of the structure
    roads: object = None  # the carriageways on the deck
    rails: object = None  # the tracks
    paths: list = field(default_factory=list)  # (geometry, cover) of each kind of sidewalk
    piers: list[Pier] = field(default_factory=list)
    ribs: list = field(default_factory=list)  # ribs above the roadway: rows of (x, y, height above the roadway), in pairs
    reach: tuple[float, float] = (-30.0, 30.0)  # how far the deck goes to the right and to the left of the axis
    stations: np.ndarray = None  # where its cross-sections are, metres along it
    _tops: np.ndarray = None  # the roadway's height at each
    _soffits: np.ndarray = None  # and the underside's
    _open: tuple[float, float] | None = None

    def rise(self, s) -> np.ndarray:
        """The smooth profile: the roadway's height above the banks' pavement, `s` metres along."""
        s = np.asarray(s, dtype=float)
        t = np.clip(np.minimum(s, self.length - s) / self.ramp, 0.0, 1.0)
        return self.top * t * t * (3.0 - 2.0 * t)

    def height(self, s) -> np.ndarray:
        """The deck as drawn: straight between cross-sections, so every piece of it is flat."""
        return np.interp(np.asarray(s, dtype=float), self.stations, self._tops)

    def soffit(self, s) -> np.ndarray:
        """The underside of the structure as drawn; below the water where the bridge is a solid abutment."""
        return np.interp(np.asarray(s, dtype=float), self.stations, self._soffits)

    def height_at(self, x: float, y: float) -> float:
        s, _ = self.frame.st((x, y))
        return float(self.height(s)[0])

    @property
    def open(self) -> tuple[float, float] | None:
        """The stretch where the structure clears the water and stands on piers, or None for a bridge that never does."""
        return self._open


def _measured(tags: dict) -> float | None:
    """How far the roadway stands above the water, where both levels were measured."""
    deck, level = _number(tags.get("bridge:deck")), _number(tags.get("bridge:water"))
    return deck - level if deck is not None and level is not None and deck > level else None


def _top(tags: dict, length: float, water_z: float, ceiling: float | None = None) -> float:
    measured = _measured(tags)
    if measured is not None:
        top = max(MIN_TOP, water_z + measured)
    else:
        top = min(max(length * DEFAULT_RISE, RISE_LIMITS[0]), RISE_LIMITS[1])
    if ceiling is not None:
        top = min(top, max(MIN_TOP, ceiling))
    return min(top, MAX_SLOPE * length / 3.0)  # the steepest point of the rise is 1.5 times its mean slope


def _over(a: "Span", b: "Span") -> int:
    """1 where bridge a passes over bridge b, -1 where it passes under, 0 where the two are at one level or nothing
    measured says which is on top (the map's `layer` says which, not how far apart: not enough to fit one under the other)."""
    high, low = _measured(a.tags), _measured(b.tags)
    if high is None or low is None or abs(high - low) < LEVELS_APART:
        return 0
    return 1 if high > low else -1


def _lowest_open(water_z: float) -> float:
    """The lowest deck that still stands open on piers over the water."""
    return water_z + CLEAR / (1.0 - DEPTH_SHARE) + 0.05


def _along(span: "Span", geom) -> np.ndarray:
    """How far along a bridge the corners of a geometry lie."""
    return span.frame.st(np.concatenate([np.asarray(p.exterior.coords)[:, :2] for p in polygons_of(geom)]))[0]


def _ribs(tags: dict) -> list:
    """The ribs above the roadway that a bridge's tags describe: rows of (x, y, height above the roadway), in pairs."""
    origin, heading = str(tags.get("bridge:origin", "")).split(","), _number(tags.get("bridge:heading"))
    offset, deck = _number(tags.get("bridge:truss:t")), _number(tags.get("bridge:deck"))
    profile = []
    for item in str(tags.get("bridge:truss:profile", "")).split(";"):
        s, _, level = item.partition(":")
        if _number(s) is not None and _number(level) is not None:
            profile.append((_number(s), _number(level)))
    if len(origin) != 2 or None in (heading, offset, deck, _number(origin[0]), _number(origin[1])) or len(profile) < 2:
        return []
    x0, y0 = world.to_local(_number(origin[0]), _number(origin[1]))
    along = np.array([math.sin(math.radians(heading)), math.cos(math.radians(heading))])
    left = np.array([-along[1], along[0]])
    profile.sort()
    ribs = []
    for side in (offset, -offset):
        ribs.append([(*(np.array([x0, y0]) + s * along + side * left), max(0.0, level - deck)) for s, level in profile])
    return ribs


def _close(geom):
    """Close the gaps between the strips of one bridge, and add the edge the parapet stands on."""
    closed = geom.buffer(GAP / 2, join_style="mitre", mitre_limit=2.0).buffer(-GAP / 2, join_style="mitre", mitre_limit=2.0)
    return closed.buffer(EDGE, join_style="mitre", mitre_limit=2.0)


class _Sets:
    """Union-find over indices."""

    def __init__(self, count: int):
        self.parent = list(range(count))

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def join(self, i: int, j: int) -> None:
        self.parent[self.find(i)] = self.find(j)


def _clusters(pieces: list[tuple]) -> list[list[tuple]]:
    """Group the stretches over water that are one bridge: side by side, or one after another."""
    if not pieces:
        return []
    lines = [line for _, line in pieces]
    tree = STRtree(lines)
    sets = _Sets(len(pieces))
    for i, (way, line) in enumerate(pieces):
        ends = [Point(line.coords[0]), Point(line.coords[-1])]
        for j in tree.query(line.buffer(way.width / 2 + ALONGSIDE + 15.0)):
            j = int(j)
            if j <= i:
                continue
            other_way, other = pieces[j]
            if abs(float(_direction(line) @ _direction(other))) < PARALLEL:
                continue
            reach = (way.width + other_way.width) / 2 + ALONGSIDE
            shorter = min(line.length, other.length)
            beside = other.intersection(line.buffer(reach, cap_style="flat")).length >= 0.5 * shorter
            follows = any(end.distance(Point(c)) <= JOIN for end in ends for c in (other.coords[0], other.coords[-1]))
            if beside or follows:
                sets.join(i, j)
    groups = defaultdict(list)
    for i, piece in enumerate(pieces):
        groups[sets.find(i)].append(piece)
    return list(groups.values())


def find(scene, water, water_z: float) -> list[Span]:
    """Every road or rail bridge over water in the scene. `water` is the index of the water polygons (tiles.PolygonIndex)."""
    carriers = [w for w in scene.ways if w.bridge and w.surface in ("road", "rail") and w.line.length >= MIN_WET]
    pieces = []
    for way in carriers:
        near = water.near(way.line)
        if not near:
            continue
        for part in _lines(way.line.intersection(unary_union(near))):
            if part.length >= MIN_WET:
                pieces.append((way, part))
    outlines = list(getattr(scene, "spans", ()))
    bridge_ways = [w for w in scene.ways if w.bridge and w.surface in ("road", "rail", "path")]
    ways_tree = STRtree([w.line for w in bridge_ways]) if bridge_ways else None
    supports = list(getattr(scene, "piers", ()))
    clusters = _clusters(pieces)
    carried = {id(way): k for k, cluster in enumerate(clusters) for way, _ in cluster}
    drafts = []
    for k, cluster in enumerate(clusters):
        others = {key for key, owner in carried.items() if owner != k}
        span = _span(cluster, outlines, bridge_ways, ways_tree, supports, water, water_z, others)
        if span is not None:
            drafts.append((span, cluster, others))
    # Two bridges that cross at one level meet on the ground: each is raised as far as the crossing, or not at all.
    found: list[list] = []
    for span, cluster, others in drafts:
        remove, crossed = [], False
        wide = (span.reach[0] - 200.0, span.reach[1] + 200.0)
        for other, *_ in drafts:
            if other is span or _over(span, other) != 0:
                continue
            crossing = span.deck.intersection(other.deck)
            if crossing.area <= 0.5:
                continue
            s = _along(span, crossing)
            if s.max() <= END_SHARE * span.length:
                remove.append(span.frame.band(-5000.0, float(s.max()) + LANDING, *wide))
            elif s.min() >= (1.0 - END_SHARE) * span.length:
                remove.append(span.frame.band(float(s.min()) - LANDING, span.length + 5000.0, *wide))
            else:
                crossed = True
        if crossed:
            continue
        cut = unary_union(remove) if remove else None
        if cut is not None:
            span = _span(cluster, outlines, bridge_ways, ways_tree, supports, water, water_z, others, cut)
            if span is None:
                continue
        found.append([span, cluster, others, cut])
    # Where one passes over another, the lower keeps under the upper one's structure. If no bridge fits there (the
    # upper one could not rise to its height) the lower is as low as a bridge stands open, and stops at the upper
    # one's flank: it is not drawn under it. Highest first, so that a bridge is final before anything is fitted under it.
    for entry in sorted(found, key=lambda entry: -(_measured(entry[0].tags) or 0.0)):
        span, cluster, others, cut = entry
        ceiling, above = None, []
        for upper, *_ in found:
            if upper is span or _over(upper, span) != 1:
                continue
            crossing = upper.deck.intersection(span.deck)
            if crossing.area <= 0.5:
                continue
            s = _along(upper, crossing)
            under = float(np.min(upper.rise(np.linspace(s.min(), s.max(), 24)))) - upper.depth - UNDER
            ceiling = under if ceiling is None else min(ceiling, under)
            above.append(upper.deck)
        if ceiling is None:
            continue
        lowest = _lowest_open(water_z)
        if ceiling < lowest:
            ceiling, cut = lowest, unary_union([*above, *([cut] if cut is not None else [])]).buffer(0.05)
        elif ceiling >= span.top:
            continue
        lower = _span(cluster, outlines, bridge_ways, ways_tree, supports, water, water_z, others, cut, ceiling)
        if lower is not None:
            entry[0] = lower
    return sorted((entry[0] for entry in found), key=lambda span: span.id)


def _span(cluster, outlines, bridge_ways, ways_tree, supports, water, water_z: float, others=frozenset(), cut=None, ceiling=None) -> Span | None:
    """The bridge made of one group of stretches over water, or None if nothing of it can be raised. `others` are the
    ways that carry another bridge, `cut` what another bridge's deck already covers, and `ceiling` the height it
    must keep under where it passes below another."""
    main_way, main = max(cluster, key=lambda piece: (piece[0].surface == "road", piece[1].length))
    frame = Frame(np.asarray(main.coords[0])[:2].astype(float), _direction(main))
    coords = np.concatenate([np.asarray(line.coords)[:, :2] for _, line in cluster])
    s, t = frame.st(coords)
    half = max(way.width for way, _ in cluster) / 2
    rough = frame.band(s.min() - 15.0, s.max() + 15.0, t.min() - half - 40.0, t.max() + half + 40.0)

    # The bridge's ways: its carriageways and tracks, and the sidewalks and cycle tracks that run along them.
    core = unary_union([line.buffer(way.width / 2 + SIDE_REACH, cap_style="flat") for way, line in cluster])
    mine = {id(way) for way, _ in cluster}
    members = []
    for index in ways_tree.query(rough, predicate="intersects"):
        way = bridge_ways[int(index)]
        for part in _lines(way.line.intersection(rough)):
            if part.length < 2.0:
                continue
            if id(way) in others or (id(way) not in mine and part.intersection(core).length < 0.5 * part.length):
                continue
            members.append((way, part))
    if not members:
        return None

    outline = next((o for o in outlines if main.intersection(o.polygon).length >= 0.5 * main.length), None)
    strips = [(way, part.buffer(way.width / 2, cap_style="flat")) for way, part in members]
    full = outline.polygon if outline is not None else _close(unary_union([strip for _, strip in strips]))
    if cut is not None:
        full = full.difference(cut)
    wet = full.intersection(unary_union(water.near(full)))
    if wet.is_empty:
        return None
    wet_s = np.concatenate([frame.st(np.asarray(p.exterior.coords)[:, :2])[0] for p in polygons_of(wet)])
    s0, s1 = float(wet_s.min()) - LANDING, float(wet_s.max()) + LANDING
    length = s1 - s0
    if length < MIN_SPAN:
        return None
    reach = (float(t.min()) - half - 60.0, float(t.max()) + half + 60.0)
    lines = unary_union([line for _, line in cluster])
    deck = unary_union([p for p in polygons_of(full.intersection(frame.band(s0, s1, *reach))) if p.intersects(lines)])
    if deck.is_empty:
        return None
    frame = Frame(frame.origin + frame.along * s0, frame.along)

    tags = dict(main_way.tags)
    for way, _ in members:  # the bridge's own tags may sit on any of its ways
        if way.tags.get("bridge:deck") is not None:
            tags = {**tags, **{k: v for k, v in way.tags.items() if k.startswith("bridge:") or k == "colour"}}
            break
    if outline is not None:
        tags = {**tags, **outline.tags}
    top = _top(tags, length, water_z, ceiling)
    structure = ARCH if str(tags.get("bridge:structure", "")).strip().lower() == ARCH else BEAM
    depth = min(_number(tags.get("bridge:depth")) or DEPTH[structure], DEPTH_SHARE * (top - water_z))
    kinds = {way.surface for way, _ in members}
    parapet = str(tags.get("bridge:parapet", "")).strip().lower()
    if parapet not in (RAILING, WALL, NONE):
        parapet = NONE if kinds == {"rail"} else WALL if structure == ARCH else RAILING
    stated = _number(tags.get("bridge:parapet:height"))
    parapet_height = min(max(stated, PARAPET_LIMITS[0]), PARAPET_LIMITS[1]) if stated else PARAPET_HEIGHT.get(parapet, 0.0)
    material = str(tags.get("material", "")).strip().lower()
    colour = parse_colour(tags.get("colour")) or (STEEL if material in STEEL_MADE else STONE if material or structure == ARCH else STEEL)
    name = (outline.tags.get("name") if outline is not None else None) or main_way.tags.get("bridge:name") or main_way.name

    span = Span(
        outline.id if outline is not None else main_way.id, name, tags, frame, length, deck, top,
        min(length / 2, 1.5 * top / MAX_SLOPE), depth, structure, parapet, parapet_height, colour,
    )
    deck_s, deck_t = frame.st(np.concatenate([np.asarray(p.exterior.coords)[:, :2] for p in polygons_of(deck)]))
    span.reach = (float(deck_t.min()) - 1.0, float(deck_t.max()) + 1.0)

    def on_deck(surface: str):
        return unary_union([strip for way, strip in strips if way.surface == surface]).intersection(deck)

    span.roads = on_deck("road")
    span.rails = on_deck("rail").difference(span.roads)
    taken = unary_union([span.roads, span.rails])
    for cover in PATH_COLOURS:
        geom = unary_union([strip for way, strip in strips if way.surface == "path" and way.cover == cover])
        geom = geom.intersection(deck).difference(taken)
        if not geom.is_empty:
            span.paths.append((geom, cover))
            taken = unary_union([taken, geom])
    rest = deck.difference(taken)
    if not rest.is_empty:  # sidewalks the map has no way for; beside tracks alone, the steel of the structure
        span.paths.append((rest, "metal" if kinds == {"rail"} else "concrete"))

    _shape(span, supports, wet, water_z)
    span.ribs = [rib for rib in _ribs(tags) if all(deck.buffer(1.0).contains(Point(x, y)) for x, y, _ in rib)]
    return span


def _across(span: Span, s: float) -> list[tuple[float, float]]:
    """The stretches of deck a line across the bridge meets at `s`, each as how far it reaches to the right and to
    the left of the axis: one, or one for each of two carriageways that cross with open water between them."""
    cut = LineString(span.frame.xy(np.array([s, s]), np.array(span.reach))).intersection(span.deck)
    found = sorted((float(t.min()), float(t.max())) for t in (span.frame.st(np.asarray(line.coords)[:, :2])[1] for line in _lines(cut)))
    stretches: list[tuple[float, float]] = []
    for low, high in found:
        if stretches and low - stretches[-1][1] <= GAP:
            stretches[-1] = (stretches[-1][0], max(high, stretches[-1][1]))
        else:
            stretches.append((low, high))
    return stretches


def _shape(span: Span, supports, wet, water_z: float) -> None:
    """Where the structure is open, where its piers stand, and its cross-sections."""
    length, ramp = span.length, span.ramp
    # Open where the structure clears the water: the same distance in from each end.
    probe = np.linspace(0.0, length / 2, 400)
    clear = span.rise(probe) - span.depth >= water_z + CLEAR
    span._open = None
    if clear.any():
        first = float(probe[np.argmax(clear)])
        if length - 2 * first >= 4.0:
            span._open = (first, length - first)

    piers: list[Pier] = []
    if span._open:
        a, b = span._open
        near = span.deck.buffer(PIER_REACH)
        for point in supports:
            if not near.contains(Point(point.x, point.y)):
                continue
            s, t = (float(v[0]) for v in span.frame.st((point.x, point.y)))
            if not a + 1.0 < s < b - 1.0:
                continue
            stretches = _across(span, s)
            if not stretches:
                continue
            low, high = min(stretches, key=lambda stretch: max(stretch[0] - t, t - stretch[1], 0.0))
            middle, stated = (low + high) / 2, _number(point.tags.get("width"))
            thick = _number(point.tags.get("length")) or PIER_LENGTH[span.structure]
            if stated:  # the whole pier, from tip to tip
                width = max(stated - 2 * NOSE * thick, 0.5 * stated)
            elif abs(t - middle) > (high - low) / 6:  # to one side: the pier under that half of the deck
                low, high = (middle, high + PIER_OUT) if t > middle else (low - PIER_OUT, middle)
                middle, width = (low + high) / 2, high - low
            else:
                width = high - low + 2 * PIER_OUT
            piers.append(Pier(s, middle, width, thick, point.id))
        if not piers:
            bays = max(1, round((b - a) / PIER_SPACING[span.structure]))
            for k in range(1, bays):
                s = a + (b - a) * k / bays
                for low, high in _across(span, s):
                    middle = (low + high) / 2
                    if not wet.contains(Point(span.frame.xy(np.array(s), np.array(middle)))):
                        continue  # no pier on an island
                    piers.append(Pier(s, middle, high - low + 2 * PIER_OUT, PIER_LENGTH[span.structure]))
    span.piers = sorted(piers, key=lambda pier: pier.s)

    # Cross-sections: close together on the ramps and under an arch, far apart on the level. The ends, the two
    # places where the structure opens and every pier are always one; no other comes closer to one than MIN_STEP.
    stations = [0.0, length]
    bays = []
    if span._open:
        a, b = span._open
        stations += [a - 0.05, a, b, b + 0.05]  # a step in the underside: the face of the abutment
        edges = [a, *[pier.s for pier in span.piers], b]
        stations += edges[1:-1]
        bays = list(zip(edges[:-1], edges[1:]))
    marks = list(np.arange(RAMP_STEP, ramp, RAMP_STEP)) + list(length - np.arange(RAMP_STEP, ramp, RAMP_STEP))
    marks += list(np.arange(ramp, length - ramp, LEVEL_STEP))
    if span.structure == ARCH:
        for p, q in bays:
            marks += list(np.linspace(p, q, ARCH_STEPS + 1)[1:-1])
    for m in sorted(float(m) for m in marks):
        if 0.0 < m < length and all(abs(m - other) >= MIN_STEP for other in stations):
            stations.append(m)
    span.stations = np.array(sorted(set(stations)))
    span._tops = span.rise(span.stations)

    soffits = np.full(len(span.stations), water_z - SINK)
    for p, q in bays:
        inside = (span.stations >= p - 1e-9) & (span.stations <= q + 1e-9)
        under = span.rise(span.stations[inside]) - span.depth
        if span.structure == ARCH:
            middle, half = (p + q) / 2, (q - p) / 2
            crown = float(span.rise(middle)) - span.depth
            rise = max(0.0, min(ARCH_RISE * (q - p), crown - (water_z + ARCH_SPRING)))
            under = under - rise * ((span.stations[inside] - middle) / half) ** 2
        soffits[inside] = np.maximum(soffits[inside], under)
    span._soffits = soffits


# --- drawing ----------------------------------------------------------------------------------------------------


class _Pieces:
    """Geometry in world metres, kept per tile and per layer until the tiles are built."""

    def __init__(self):
        self.store: dict[tuple, list] = defaultdict(list)
        self.tile = (0, 0)
        self.span = 0

    def add(self, layer: str, positions, triangles, colours) -> None:
        positions = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
        if len(positions) and len(triangles):
            colours = np.broadcast_to(np.asarray(colours, dtype=np.uint8), (len(positions), 4))
            self.store[(self.tile, layer)].append((self.span, positions, np.asarray(triangles, dtype=np.int64), colours))

    def quads(self, layer: str, quads, colour) -> None:
        """Flat quads (k, 4, 3), each counter-clockwise seen from its front."""
        quads = np.asarray(quads, dtype=np.float64).reshape(-1, 4, 3)
        if len(quads):
            base = np.arange(len(quads))[:, None] * 4
            self.add(layer, quads.reshape(-1, 3), (base + np.array([0, 1, 2, 0, 2, 3])).reshape(-1, 3), colour)

    def box(self, layer: str, a, b, right, up, colour, ends: bool = False, bottom: bool = False) -> None:
        """A bar from a to b (3-vectors): `right` is half its size across (a horizontal 3-vector), `up` its height."""
        a, b, right = (np.asarray(v, dtype=float) for v in (a, b, right))
        lift = np.array([0.0, 0.0, up])
        a0, a1, b0, b1 = a - right, a + right, b - right, b + right
        faces = [
            [a1, b1, b1 + lift, a1 + lift], [b0, a0, a0 + lift, b0 + lift],  # the two sides
            [a0 + lift, a1 + lift, b1 + lift, b0 + lift],  # the top
        ]
        if ends:
            faces += [[a0, a1, a1 + lift, a0 + lift], [b1, b0, b0 + lift, b1 + lift]]
        if bottom:
            faces.append([a1, a0, b0, b1])
        self.quads(layer, faces, colour)


def _surface(out: _Pieces, layer: str, geom, z, colour, up: bool = True) -> None:
    """The polygons of `geom` as a surface at height z(x, y)."""
    for polygon in polygons_of(geom):
        if polygon.area < MIN_PIECE:
            continue
        vertices, triangles = triangulate(polygon)
        if not len(triangles):
            continue
        colours = colour(vertices[:, 0], vertices[:, 1]) if callable(colour) else colour
        out.add(layer, np.column_stack([vertices, z(vertices)]), triangles if up else triangles[:, ::-1], colours)


def _edges(polygon: Polygon):
    """(p, q) of every edge of a polygon, with the polygon's inside on the left."""
    polygon = orient(polygon, 1.0)
    for ring in (polygon.exterior, *polygon.interiors):
        coords = np.asarray(ring.coords)[:, :2]
        for p, q in zip(coords[:-1], coords[1:]):
            if float(np.hypot(*(q - p))) > 1e-6:
                yield p, q


def _marks(a: float, b: float, spacing: float) -> np.ndarray:
    """The multiples of `spacing` from a to b: where posts and bars stand, whatever the pieces are."""
    low, high = min(a, b), max(a, b)
    return np.arange(math.ceil(low / spacing - 1e-9), math.floor(high / spacing - 1e-9) + 1) * spacing


def _parapet(out: _Pieces, span: Span, p, q, zp: float, zq: float) -> None:
    """The parapet along one edge of the deck, from p to q (the deck is on the left)."""
    d = q - p
    run = float(np.hypot(*d))
    along = d / run
    inward = np.array([-along[1], along[0]])
    height = span.parapet_height
    if span.parapet == WALL:
        a, b = np.array([*p, zp]), np.array([*q, zq])
        shift = np.array([*(inward * WALL_THICK), 0.0])
        lift = np.array([0.0, 0.0, height])
        stone = colour_bytes(STONE)
        out.quads("bridges", [
            [a, b, b + lift, a + lift],  # the outer face, flush with the fascia
            [b + shift, a + shift, a + shift + lift, b + shift + lift],  # the inner face
            [a + lift, b + lift, b + shift + lift, a + shift + lift],  # the top
        ], stone)
        return
    if span.parapet != RAILING:
        return
    iron = colour_bytes(RAILS)
    centre = inward * (POST / 2 + 0.02)
    a, b = np.array([*(p + centre), zp]), np.array([*(q + centre), zq])
    half = np.array([*(inward * RAIL[0] / 2), 0.0])
    for foot in (RAIL_FOOT, height - RAIL[1]):
        lift = np.array([0.0, 0.0, foot])
        out.box("bridges", a + lift, b + lift, half, RAIL[1], iron)
    # Posts and bars stand at fixed distances along the bridge, so they do not bunch where two pieces meet.
    sp, sq = (float(v) for v in span.frame.st(np.array([p, q]))[0])
    tp, tq = (float(v) for v in span.frame.st(np.array([p, q]))[1])
    u0, u1 = (sp, sq) if abs(sq - sp) >= abs(tq - tp) else (tp, tq)
    if abs(u1 - u0) < 1e-6:
        return

    def at(u):
        f = (np.asarray(u) - u0) / (u1 - u0)
        return a[None, :] + f[:, None] * (b - a)[None, :]

    posts = at(_marks(u0, u1, POST_SPACING))
    side = np.array([*(along * POST / 2), 0.0])
    for foot in posts:
        out.box("bridges", foot - np.array([*(inward * POST / 2), 0.0]), foot + np.array([*(inward * POST / 2), 0.0]), side, height, iron, ends=True)
    bars = at(_marks(u0, u1, BAR_SPACING))
    if len(bars):
        w = np.array([*(along * BAR / 2), 0.0])
        low, high = np.array([0.0, 0.0, RAIL_FOOT]), np.array([0.0, 0.0, height - RAIL[1]])
        front = np.stack([bars - w + low, bars + w + low, bars + w + high, bars - w + high], axis=1)
        out.quads("bridges", front, iron)
        out.quads("bridges", front[:, ::-1], iron)  # and its back: a bar is seen from both sides


def _pier(out: _Pieces, span: Span, pier: Pier, road_z: float, water_z: float) -> None:
    """A pier: a wall under the deck with a pointed end up and down the river. Under beams it stops at their
    underside; an arch bridge's rises beside the deck to just under the roadway, a platform at each end."""
    half_l, half_w = pier.length / 2, pier.width / 2
    if span.structure == BEAM:
        top = float(span.soffit(pier.s))
    else:
        top = float(np.min(span.height([pier.s - half_l, pier.s, pier.s + half_l]))) + road_z - 0.05
    if top <= water_z + 0.2:
        return
    nose = pier.length * NOSE
    s = pier.s + np.array([-half_l, half_l, half_l, 0.0, -half_l, 0.0])
    t = pier.t + np.array([-half_w, -half_w, half_w, half_w + nose, half_w, -half_w - nose])
    order = [0, 5, 1, 2, 3, 4]  # counter-clockwise round the pier
    ring = span.frame.xy(s[order], t[order])
    stone = colour_bytes(STONE)
    bed = water_z - SINK
    walls = []
    for k in range(len(ring)):
        p, q = ring[k], ring[(k + 1) % len(ring)]
        walls.append([[*p, bed], [*q, bed], [*q, top], [*p, top]])
    out.quads("bridges", walls, stone)
    out.quads("far", walls, colour_bytes(FAR_DECK, 0.9))
    _surface(out, "bridges", Polygon(ring), lambda v: np.full(len(v), top), stone)


def _rib_pair(out: _Pieces, span: Span, left: list, right: list) -> None:
    """Two ribs above the roadway: each a bar through its stated points, a hanger under every point, and bracing
    from rib to rib where a lorry passes under it."""
    colour = colour_bytes(span.colour)

    def points(rib):
        return [np.array([x, y, span.height_at(x, y) + h]) for x, y, h in rib]

    rows = [points(left), points(right)]
    for row, rib in zip(rows, (left, right)):
        for k, (a, b) in enumerate(zip(row[:-1], row[1:])):
            d = (b - a)[:2]
            run = float(np.hypot(*d))
            if run < 1e-6:
                continue
            along = np.array([*(d / run), 0.0])
            across = np.array([-along[1], along[0], 0.0])
            sink = np.array([0.0, 0.0, RIB[1]])
            middle = (a + b) / 2
            out.tile = world.tile_of(float(middle[0]), float(middle[1]))
            out.box("bridges", a - sink, b - sink, across * RIB[0] / 2, RIB[1], colour, ends=True, bottom=True)
            for top, (_, _, h) in ((a, rib[k]), (b, rib[k + 1])) if k == 0 else ((b, rib[k + 1]),):
                if h - RIB[1] > 0.3:  # the hanger, from the roadway up to the rib
                    foot = top - np.array([0.0, 0.0, h])
                    out.box("bridges", foot - across * HANGER / 2, foot + across * HANGER / 2, along * HANGER / 2, h - RIB[1], colour, ends=True)
    for (a, (_, _, ha)), (b, (_, _, hb)) in zip(zip(rows[0], left), zip(rows[1], right)):
        if min(ha, hb) - RIB[1] - BRACE[1] < BRACE_CLEAR:
            continue
        d = (b - a)[:2]
        run = float(np.hypot(*d))
        if run < 1e-6:
            continue
        side = np.array([-d[1] / run, d[0] / run, 0.0])
        sink = np.array([0.0, 0.0, RIB[1] + BRACE[1]])
        middle = (a + b) / 2
        out.tile = world.tile_of(float(middle[0]), float(middle[1]))
        out.box("bridges", a - sink, b - sink, side * BRACE[0] / 2, BRACE[1], colour, bottom=True)


def _draw(out: _Pieces, span: Span, paint, road_z: float, water_z: float) -> None:
    """All of one bridge, cross-section by cross-section."""
    frame, deck = span.frame, span.deck
    structure, stone = colour_bytes(span.colour), colour_bytes(STONE)
    under = colour_bytes(span.colour, UNDERSIDE)
    edge = unary_union([polygon.boundary for polygon in polygons_of(deck)])
    shapely.prepare(edge)

    def z(offset: float = 0.0):
        return lambda vertices: span.height(frame.st(vertices)[0]) + offset

    painted = []
    if paint is not None and paint.tree is not None and not span.roads.is_empty:
        for index in sorted(int(i) for i in paint.tree.query(span.roads, predicate="intersects")):
            colour = paint.colours[index]
            lift = PATCH_LIFT if colour in (PATCH_DARK, PATCH_LIGHT) else MARK_LIFT
            piece = paint.polygons[index].intersection(span.roads)
            if not piece.is_empty:
                bounds = frame.st(np.concatenate([np.asarray(p.exterior.coords)[:, :2] for p in polygons_of(piece)] or [np.zeros((0, 2))]))[0]
                if len(bounds):
                    painted.append((piece, colour_bytes(colour), lift, float(bounds.min()), float(bounds.max())))

    for a, b in zip(span.stations[:-1], span.stations[1:]):
        band = frame.band(a, b, *span.reach)
        piece = deck.intersection(band)
        if piece.is_empty or piece.area < MIN_PIECE:
            continue
        middle = piece.representative_point()
        out.tile = world.tile_of(middle.x, middle.y)
        solid = float(span.soffit((a + b) / 2)) <= water_z

        # What lies on the deck: the carriageway a kerb lower than the sidewalks, as on the banks.
        _surface(out, "bridges", span.roads.intersection(band), z(road_z), asphalt_at)
        _surface(out, "bridges", span.rails.intersection(band), z(), colour_bytes(BALLAST))
        for geom, cover in span.paths:
            _surface(out, "bridges", geom.intersection(band), z(), colour_bytes(PATH_COLOURS[cover]))
        for geom, colour, lift, low, high in painted:
            if high >= a and low <= b:
                _surface(out, "markings", geom.intersection(band), z(road_z + lift), colour)
        _surface(out, "far", piece, z(), colour_bytes(FAR_DECK))

        # The kerb: the face between the carriageway and whatever is beside it on the deck.
        kerbs = []
        for polygon in polygons_of(span.roads.intersection(band)):
            for p, q in _edges(polygon):
                if _cut_edge(frame, p, q, a, b) or edge.distance(Point((p + q) / 2)) < 0.02:
                    continue
                zp, zq = (float(v) for v in span.height(frame.st(np.array([p, q]))[0]))
                kerbs.append([[*q, zq + road_z], [*p, zp + road_z], [*p, zp], [*q, zq]])
        out.quads("bridges", kerbs, colour_bytes(SIDEWALK, 0.85))

        # The sides, the underside and the parapet.
        if not solid:
            _surface(out, "bridges", piece, lambda v: span.soffit(frame.st(v)[0]), under, up=False)
        sides = []
        for polygon in polygons_of(piece):
            for p, q in _edges(polygon):
                if _cut_edge(frame, p, q, a, b):
                    continue
                sp, sq = frame.st(np.array([p, q]))[0]
                zp, zq = (float(v) for v in span.height([sp, sq]))
                bp, bq = (float(v) for v in span.soffit([sp, sq]))
                sides.append([[*p, bp], [*q, bq], [*q, zq], [*p, zp]])
                _parapet(out, span, p, q, zp, zq)
        out.quads("bridges", sides, stone if solid else structure)
        out.quads("far", sides, colour_bytes(FAR_DECK, 0.8))

    for pier in span.piers:
        centre = frame.xy(np.array(pier.s), np.array(pier.t))
        out.tile = world.tile_of(float(centre[0]), float(centre[1]))
        _pier(out, span, pier, road_z, water_z)
    for left, right in zip(span.ribs[0::2], span.ribs[1::2]):
        _rib_pair(out, span, left, right)


def _cut_edge(frame: Frame, p, q, a: float, b: float) -> bool:
    """Whether an edge of a slice is one of the two cuts across the bridge, not an edge of the thing itself."""
    sp, sq = frame.st(np.array([p, q]))[0]
    return (abs(sp - a) < 1e-4 and abs(sq - a) < 1e-4) or (abs(sp - b) < 1e-4 and abs(sq - b) < 1e-4)


class Spans:
    """Every raised bridge of a scene, and its geometry by tile."""

    def __init__(self, spans: list[Span], paint=None, road_z: float = -0.12, water_z: float = -0.6):
        self.spans = spans
        self.tree = STRtree([span.deck for span in spans]) if spans else None
        self._low = []
        pieces = _Pieces()
        for index, span in enumerate(spans):
            pieces.span = index
            _draw(pieces, span, paint, road_z, water_z)
            # Near its ends a deck is the ground: what the map has on the bank under it is left out.
            edge = float(np.interp(LOW, span.rise(np.linspace(0, span.length / 2, 200)), np.linspace(0, span.length / 2, 200))) if span.top > LOW else span.length / 2
            ends = unary_union([span.frame.band(0.0, edge, *span.reach), span.frame.band(span.length - edge, span.length, *span.reach)])
            self._low.append(span.deck.intersection(ends))
        self._pieces = pieces.store

    def __len__(self) -> int:
        return len(self.spans)

    def near(self, area) -> list[Span]:
        if self.tree is None:
            return []
        return [self.spans[int(i)] for i in sorted(self.tree.query(area, predicate="intersects"))]

    def footprint(self, area):
        """The decks in `area`, as one geometry (empty if there are none): no carriageway, track or path is drawn on the ground there."""
        return unary_union([span.deck for span in self.near(area)])

    def low(self, area):
        """Where a deck in `area` lies so low that it is the ground."""
        if self.tree is None:
            return Polygon()
        return unary_union([self._low[int(i)] for i in self.tree.query(area, predicate="intersects")])

    def height_at(self, x: float, y: float) -> float | None:
        """The level of the sidewalk of the bridge at a point, or None where there is no bridge."""
        if self.tree is None:
            return None
        point = Point(x, y)
        for index in self.tree.query(point, predicate="intersects"):
            return self.spans[int(index)].height_at(x, y)
        return None

    def in_tile(self, tile: tuple[int, int]) -> list[int]:
        """Which bridges have a piece in a tile (indices into `spans`)."""
        return sorted({span for (key, layer), items in self._pieces.items() if key == tile and layer != "far" for span, *_ in items})

    def add(self, builder: MeshBuilder, tile: tuple[int, int], layer: str, origin, features: dict[int, int] | None = None) -> None:
        """Add a tile's pieces of one layer (`bridges`, `markings` or the far view's `far`) to a builder."""
        shift = np.array([origin[0], origin[1], 0.0])
        for span, positions, triangles, colours in self._pieces.get((tile, layer), ()):
            builder.add(positions - shift, (0.0, 0.0, 1.0), triangles, colour=colours, feature=(features or {}).get(span, 0))
