"""Turn raw OSM elements into typed features in world coordinates.

This is where tagging conventions are interpreted (what counts as a road, how
tall an untagged building is). Geometry generation lives in tiles.py.
"""

from __future__ import annotations

import re
import zlib
from dataclasses import dataclass, field

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon
from shapely.ops import polygonize, unary_union
from shapely.strtree import STRtree

from . import extras, world

LEVEL_HEIGHT = 3.4  # metres per storey when only building:levels is known

DEFAULT_HEIGHTS = {
    "house": 9.0, "detached": 9.0, "semidetached_house": 9.0, "terrace": 11.0,
    "residential": 12.0, "apartments": 15.0, "dormitory": 15.0, "hotel": 25.0,
    "commercial": 16.0, "office": 20.0, "retail": 8.0, "industrial": 9.0,
    "warehouse": 9.0, "church": 18.0, "cathedral": 25.0, "chapel": 10.0,
    "school": 13.0, "university": 16.0, "college": 16.0, "hospital": 22.0,
    "public": 15.0, "civic": 15.0, "government": 18.0, "train_station": 12.0,
    "parking": 14.0, "garage": 3.0, "garages": 3.0, "shed": 2.8, "hut": 2.8,
    "kiosk": 3.0, "roof": 4.5, "service": 3.5, "toilets": 3.2,
}
FALLBACK_HEIGHT = 12.0
# The `height:source` of a `height` that came from the Town of Brookline's building footprints (brookline.py), not from
# OpenStreetMap: such a building's height_source is "town".
HEIGHT_FROM_TOWN = "Town of Brookline building footprints"
# The same for a `height` from the City of Boston's building survey, the roof-break parts (cityheights.py): "city".
HEIGHT_FROM_CITY = "City of Boston building roof breaks (2010 survey)"
# A `height` measured from the USGS lidar point cloud of 2021 (lidar.py), on a tree or a building: such a building's height_source is "lidar".
HEIGHT_FROM_LIDAR = "USGS lidar 2021"
# A building tagged `amenity=shelter` (a bus shelter, a sun or weather shelter, a picnic gazebo; 15 in the pilot, 7 to 85 m²)
# with no height is a small structure, not a 12 m block.
SHELTER_HEIGHT = 3.0

# Carriageway width in metres by highway class, used when no width or lanes tag exists.
ROAD_WIDTHS = {
    "motorway": 14.0, "trunk": 12.0, "primary": 11.0, "secondary": 9.5,
    "tertiary": 8.5, "unclassified": 7.0, "residential": 6.5, "living_street": 5.5,
    "service": 4.0, "motorway_link": 6.5, "trunk_link": 6.5, "primary_link": 6.0,
    "secondary_link": 6.0, "tertiary_link": 6.0, "busway": 7.0, "road": 6.5, "track": 3.0,
}
PATH_WIDTHS = {
    "pedestrian": 6.0, "footway": 2.2, "path": 1.8, "steps": 2.4,
    "cycleway": 2.2, "bridleway": 2.0, "platform": 3.0,
}
RAIL_WIDTH = 3.2
PIER_WIDTH = 4.0

GREEN_LEISURE = {"park", "garden", "pitch", "playground", "common", "dog_park", "golf_course"}
GREEN_LANDUSE = {"grass", "forest", "meadow", "cemetery", "recreation_ground", "village_green", "flowerbed"}
GREEN_NATURAL = {"wood", "scrub", "grassland"}

# What a path is made of, from its `surface` tag. Each cover is drawn in its own
# colour; anything not listed is "paved", a neutral light grey.
PATH_COVERS = {
    "asphalt": "asphalt", "concrete": "concrete", "concrete:plates": "concrete", "concrete:lanes": "concrete",
    "paving_stones": "paving_stones", "brick": "brick", "bricks": "brick", "sett": "sett",
    "cobblestone": "sett", "unhewn_cobblestone": "sett", "wood": "wood", "metal": "metal",
    "gravel": "gravel", "fine_gravel": "gravel", "compacted": "gravel", "pebblestone": "gravel",
    "dirt": "dirt", "ground": "dirt", "earth": "dirt", "unpaved": "dirt", "woodchips": "dirt", "sand": "sand",
}
# Water that is a pond or lagoon, by its `water` tag, and water that is open and large. Water
# with no `water` tag (or "yes") is a pond when it is smaller than SMALL_POND square metres.
POND_WATER = {"pond", "lagoon", "basin", "reservoir", "pool", "fountain", "stream_pool", "wastewater"}
OPEN_WATER = {"river", "canal", "lake", "harbour", "bay", "oxbow", "stream", "ditch", "tidal_channel"}
SMALL_POND = 20_000.0
# A tree that stands on the lawn of a named park or garden of at least MULCH_MIN_PARK square
# metres is drawn with a ring of mulch round its foot, as Boston's maintained parks do (the
# Public Garden and the Common above all). Not a tag in the data: the tree's own
# `tree_surround=none` (set through a file in fixes/) switches it off for that tree.
MULCH_PARKS = {"park", "garden", "common"}
MULCH_MIN_PARK = 20_000.0
# Sports and play surfaces that are not grass, by `surface` tag.
HARD_COURTS = {"asphalt", "concrete", "acrylic", "tartan", "hard", "paved", "rubber"}
BARE_GROUND = {"dirt", "clay", "sand", "earth", "ground", "gravel", "fine_gravel", "woodchips"}
# A playground whose `surface` is one of these is paving (6 of the 121 in the `boston` area are "paved"); drawn grey.
PLAYGROUND_PAVING = {"asphalt", "concrete", "paved", "paving_stones", "tiles"}
# Games played on a hard court: a pitch for one of these and no `surface` is drawn as a hard court (see green_cover).
HARD_COURT_SPORTS = {"tennis", "basketball", "pickleball", "futsal", "street_hockey", "roller_skating", "skateboard", "racquet", "handball", "netball"}

# A footbridge with no stated height rises this share of its length at mid-span,
# within these limits (metres): enough to read as a bridge, gentle enough to walk.
BRIDGE_RISE = 0.025
BRIDGE_RISE_LIMITS = (0.3, 0.8)

# A bench with no `direction` is turned to look at the nearest path, if one is
# within BENCH_REACH metres (see facing.py). Farther than that the guess is no
# better than chance, so the bench is left facing north. A bench with water within
# BENCH_WATERSIDE metres on the side away from that path looks at the water.
BENCH_REACH = 20.0
BENCH_WATERSIDE = 10.0

# A street lamp is drawn as a park lamp (a globe on a post) unless it is on a bracket arm: a `lamp_mount` of bent_mast
# or any arm, or a stated height above this many metres, taller than the park lamps (4 to 5 m; the pilot's tall ones are 7).
LAMP_ARM_MIN_HEIGHT = 5.5

# Barriers along a line, by their `barrier` tag: (kind, default height, default
# width) in metres. A `height` or `width` tag wins when it is within BARRIER_LIMITS.
# A `barrier=gate` way is the opening in a fence or wall. It is drawn open, so nobody is
# walled in: a stone pier at each end and the iron leaves swung back (see barriers.py).
# Nodes (bollard, block) are objects.
BARRIERS = {
    "fence": ("fence", 1.2, 0.06),  # a railing or paling, mostly 1 to 1.5 m in the parks
    "chain": ("chain", 0.6, 0.05),  # low posts joined by a hanging chain, along paths
    "wall": ("wall", 1.0, 0.4),  # a low masonry wall
    "city_wall": ("wall", 1.0, 0.4),
    "retaining_wall": ("retaining_wall", 1.0, 0.4),
    "hedge": ("hedge", 1.2, 0.8),
    "guard_rail": ("guard_rail", 0.7, 0.1),  # a steel beam on posts
    "kerb": ("kerb", 0.15, 0.3),  # a stone edge, not a full-height curb
    "bollard": ("bollards", 0.9, 0.0),  # a row of bollards; no width of its own
    "gate": ("gate", 1.5, 0.06),  # the way is the opening; its height is the leaves' (the parks' railings are 1.5 m)
}
BARRIER_LIMITS = {"height": (0.05, 6.0), "width": (0.01, 3.0)}
# `gate=*` values that are not a swing gate in a fence: a turnstile or ticket gate stands indoors, in a station.
NOT_SWING_GATES = {"ticket_barrier", "turnstile", "kissing", "full-height_turnstile", "lift"}
# A fence whose `fence_type` says it is wire is drawn as a plain post-and-rail fence even when
# its `material` is metal: railings (barriers.py draws those for metal, iron and steel) are bars.
# The Public Garden's historic street fence: heavy cast balusters with fleur-de-lis heads, a band at the foot and
# posts on granite blocks. OpenStreetMap has no agreed tag for it, so this repository uses `fence:style=cast_iron_ornate`
# on the fence way (set through a file in fixes/); it reaches barriers.py as the fence's `material`.
ORNATE_FENCE_STYLE = "cast_iron_ornate"
WIRE_FENCE_TYPES = {"chain_link", "wire_mesh", "wire", "mesh", "net", "netting"}
# A stone edge round water. OpenStreetMap has no agreed tag for the masonry edge
# of a pond, so this repository uses `edge=kerb` on the water area (set through
# a file in fixes/), with `edge:width` and `edge:height` in metres.
EDGE_WIDTH, EDGE_HEIGHT = 0.4, 0.15
EDGE_MATERIAL = "granite"

COMPASS = {
    name: index * 22.5
    for index, name in enumerate(
        ["n", "nne", "ne", "ene", "e", "ese", "se", "sse", "s", "ssw", "sw", "wsw", "w", "wnw", "nw", "nnw"]
    )
}

POI_AMENITIES = {
    "restaurant", "cafe", "bar", "pub", "fast_food", "bank", "pharmacy", "library",
    "theatre", "cinema", "place_of_worship", "school", "university", "college",
    "post_office", "police", "fire_station", "hospital", "townhall", "courthouse",
    "marketplace", "ferry_terminal", "ice_cream", "food_court", "clinic", "arts_centre",
}
POI_TOURISM = {"museum", "attraction", "hotel", "artwork", "gallery", "viewpoint", "aquarium"}

BRICK = ["#8a4b3c", "#93543f", "#7d4436", "#9a5b47", "#a3644c", "#86503f", "#74402f"]
STONE = ["#b8b0a2", "#a9a296", "#c2b9a8", "#9d978c", "#cfc6b4"]
CONCRETE = ["#a7a7a3", "#b5b4ae", "#96969a", "#bcbab2"]
# Painted clapboard and wood shingle, and vinyl or other cladding (the assessment records give a finish for most houses, see assessor.py):
# muted, and never reddish or a strong blue, which the facade shader takes for brick and for glass where a wall does not state its style.
WOOD = ["#c9bfa6", "#a39a83", "#b9b29a", "#86937f", "#d9c795", "#96a0a5", "#cfccc2"]
VINYL = ["#d8d3c4", "#b9bcb8", "#a9b5b4", "#d3c69f", "#97a4aa", "#dcd8cc"]
GLASS = ["#6f8796", "#5f7888", "#7b93a1", "#8097a8", "#62737f"]
ROOFS = ["#5a5a5c", "#6b6a68", "#4f5052", "#65625e"]

# Roofs (see roofs.py). `roof:shape` values that are drawn as a roof, and the shape roofs.py builds for each; `flat`,
# and any value not listed here, keeps the flat slab. A value with several (`hipped;pyramidal`) takes its first one
# that is listed. `pitched` is OpenStreetMap's word for a roof of two slopes with no more said; `cone` is drawn as a
# pyramid over the footprint (a conical roof on a round tower has a many-sided footprint, so it comes out smooth).
ROOF_SHAPES = {
    "gabled": "gable", "gable": "gable", "pitched": "gable", "hipped": "hip", "hip": "hip",
    "half-hipped": "half_hip", "half_hipped": "half_hip", "pyramidal": "pyramid", "cone": "pyramid",
    "skillion": "skillion", "gambrel": "gambrel", "mansard": "mansard",
    # Mappers use quadruple_saltbox (four slopes round a raised middle) for the mansard roofs of rowhouses.
    "quadruple_saltbox": "mansard", "round": "barrel", "dome": "dome",
}
# `building:levels` counts storeys below the roof; a roof's `roof:levels` are the storeys inside it, about this tall each.
ROOF_LEVEL_HEIGHT = 2.5
# A building known only by `building:levels` is given its levels x LEVEL_HEIGHT plus this much for a parapet or a
# flat roof's thickness (see building_height). A pitched roof stands on the walls without it.
ROOF_ALLOWANCE = 1.0
# What a roof is covered in, by `roof:material`; the colour is used when there is no `roof:colour`.
ROOF_MATERIAL_COLOURS = {
    "slate": "#4a535c", "copper": "#5d9a85", "roof_tiles": "#a0523a", "tile": "#a0523a", "tiles": "#a0523a",
    "clay_tiles": "#a0523a", "metal": "#8b9095", "steel": "#8b9095", "zinc": "#8b9095", "tin": "#8b9095",
    "aluminium": "#9a9fa4", "metal_sheet": "#8b9095", "asphalt": "#3e3f42", "shingle": "#3e3f42",
    "asphalt_shingle": "#3e3f42", "tar_paper": "#3e3f42", "bitumen": "#3e3f42", "roofing_felt": "#3e3f42",
    "concrete": "#8f8f8b", "gravel": "#7d7a74", "stone": "#9a948a", "glass": "#86a9ba", "gold": "#d3a22b",
    "grass": "#6b8f4a", "green_roof": "#6b8f4a", "wood": "#6e5742", "wood_shingle": "#6e5742", "thatch": "#8a7550",
    "plastic": "#7b7e80", "fibre_cement": "#7b7e80", "eternit": "#7b7e80",
}
# A pitched roof with no colour or material is slate on a church, a public building or a mansard, and on brick
# generally, and dark asphalt shingle on a house.
SLATE_ROOFS = ["#46505a", "#3f4a54", "#525c66", "#4a525c"]
SHINGLE_ROOFS = ["#414143", "#4a4849", "#3b3c3f", "#53504d"]
SLATE_BUILDINGS = {
    "church", "cathedral", "chapel", "synagogue", "mosque", "temple", "civic", "public", "government", "school",
    "university", "college", "hospital", "train_station",
}
SHINGLE_BUILDINGS = {"house", "detached", "semidetached_house", "terrace", "residential", "apartments", "dormitory", "garage", "garages", "shed", "hut"}
MATERIAL_PALETTES = {
    "brick": BRICK, "stone": STONE, "sandstone": STONE, "limestone": STONE, "granite": STONE,
    "concrete": CONCRETE, "plaster": STONE, "wood": WOOD, "vinyl": VINYL, "glass": GLASS, "metal": CONCRETE, "steel": GLASS,
    "mirror": GLASS,
}
NAMED_COLOURS = {
    "white": "#f2f0ea", "black": "#2b2b2d", "grey": "#8f8f8f", "gray": "#8f8f8f",
    "red": "#9c3b30", "brown": "#7a5236", "beige": "#d6c7a1", "yellow": "#d9bf5b",
    "tan": "#c4a77d", "green": "#557a55", "blue": "#52718f", "orange": "#c97a3d",
    "cream": "#e8dcc0", "silver": "#b9bcc0", "maroon": "#6e2b2b", "pink": "#d9a5a5",
}


@dataclass
class RoofTags:
    """What the `roof:*` tags say about a roof of a shape we draw (see roof_tags)."""

    shape: str  # a value of ROOF_SHAPES
    height: float | None = None  # `roof:height`: the roof's own height, metres
    levels: float | None = None  # `roof:levels`: storeys inside the roof
    direction: float | None = None  # `roof:direction`: degrees clockwise from north the roof slopes down toward
    orientation: str | None = None  # `roof:orientation`: "along" or "across" the footprint's long side (the ridge)


@dataclass
class Building:
    id: str
    polygon: Polygon
    height: float
    min_height: float
    height_source: str  # "height", "levels", "default", "override", "town" (the Town of Brookline's footprints), "city" (the City of Boston's survey) or "lidar" (a roof measured from the 2021 lidar)
    wall_colour: str
    roof_colour: str
    tags: dict
    part: bool = False
    # For a part: the building it belongs to, whose own outline is not drawn.
    part_of: str | None = None
    part_of_name: str | None = None
    roof: RoofTags | None = None  # set where the tags describe a pitched roof; None is a flat slab
    # Set where the City of Boston's survey shows the roof stepping: the footprint cut into faces, each with its own roof
    # height in metres (tiers.py); `height` is then the highest of them. None is one roof at `height`.
    tiers: tuple[tuple[Polygon, float], ...] | None = None
    # Set where the City of Boston's 3D model of the building was matched to it (city3d.py): the model's roofs and walls, which
    # tiles.py draws in place of the extruded outline. `absorbed_by` is the id of the building whose model also covers this one
    # (a row the city modelled as one), which is then not drawn.
    shells: tuple = ()
    absorbed_by: str | None = None
    # Where a model replaces the outline, the part of the outline the models do not cover (a wing the survey missed), drawn as a block.
    remainder: object = None
    # False where the map says the building is no place for a shop (see `shopless`): its walls carry no shop fronts.
    shops: bool = True
    # Where the map has shops on the ground floor (see `assign_shop_fronts`): one (x, y, nx, ny) per place, the point on the outline
    # (world metres) nearest the place and the outward normal there. mesh.shop_walls turns them into the walls that carry a shop front.
    fronts: tuple = ()
    # Set where the building, drawn as one block, stands partly inside a taller block (overlaps.py): what is left of it, each
    # piece a footprint with its foot and its top in metres. An empty tuple: all of it is inside, and nothing of it is drawn.
    # None is the whole footprint from `min_height` to `height`.
    pieces: tuple | None = None


@dataclass
class Way:
    id: str
    line: LineString
    kind: str
    surface: str  # "road", "path" or "rail"
    width: float
    name: str | None
    tags: dict = field(default_factory=dict)
    cover: str = "paved"  # for paths: what the surface is made of (see PATH_COVERS)
    bridge: bool = False


@dataclass
class Area:
    id: str
    polygon: Polygon
    tags: dict = field(default_factory=dict)
    cover: str = ""  # which kind of path or green surface this is; picks its colour


@dataclass
class Barrier:
    """A fence, wall, hedge, chain, kerb, row of bollards or gate along a line (a gate's line is its opening)."""

    id: str
    line: LineString
    kind: str  # one of the kinds in BARRIERS (the first item of each entry)
    height: float  # metres
    width: float  # metres across; 0 for a row of bollards
    colour: str | None = None
    material: str | None = None
    tags: dict = field(default_factory=dict)


@dataclass
class Object:
    """Something standing at a point: a bench, a lamp post, a statue, a fountain."""

    id: str
    x: float
    y: float
    kind: str  # one of furniture.KINDS
    name: str | None = None
    direction: float | None = None  # degrees clockwise from north that it faces; None where the data does not say
    height: float | None = None  # metres, where the data states it
    size: float | None = None  # length of a bench or width of a fountain basin or of an animal statue, where stated; capacity of a bicycle rack
    colour: str | None = None
    material: str | None = None
    # bench "backless"; lamp "arm"/"post"; fountain "nozzle"; statue "equestrian"/"animal"/"ground"; signal "post"/"mast"/
    # "pedestrian"; post_box "ups"; bicycle_parking the `bicycle_parking` tag; bus_stop "shelter"/"shelter+bench" (see streetfurniture.py)
    variant: str | None = None
    tags: dict = field(default_factory=dict)


@dataclass
class Point:
    id: str
    x: float
    y: float
    name: str | None = None
    kind: str | None = None
    tags: dict = field(default_factory=dict)


@dataclass
class Scene:
    buildings: list[Building] = field(default_factory=list)
    ways: list[Way] = field(default_factory=list)
    areas: dict[str, list[Area]] = field(
        default_factory=lambda: {"road": [], "path": [], "water": [], "bed": [], "green": []}
    )
    objects: list[Object] = field(default_factory=list)
    barriers: list[Barrier] = field(default_factory=list)
    coastlines: list[LineString] = field(default_factory=list)
    trees: list[Point] = field(default_factory=list)
    signals: list[Point] = field(default_factory=list)
    roadnodes: list[Point] = field(default_factory=list)  # `highway=crossing` and `highway=stop` nodes: paint on the road (markings.py)
    pois: list[Point] = field(default_factory=list)
    places: list[Point] = field(default_factory=list)  # every shop and eating place with a shop front, named or not (see `shop_place`)
    outlines: list[Building] = field(default_factory=list)  # building outlines not drawn because they contain parts (stadium.py reads a stadium's)
    spans: list[Area] = field(default_factory=list)  # `man_made=bridge` areas: the outline of a bridge's deck (spans.py)
    piers: list[Point] = field(default_factory=list)  # `bridge:support=pier` points: where a bridge's piers stand (spans.py)
    green: object = None  # where the aerial survey sees plants (landcover.Green); None leaves all plain ground sidewalk (yards.py)
    stalls: object = None  # the stalls of the car parks, once worked out (carparks.py)


def parse_length(value) -> float | None:
    """Parse an OSM length ("12", "12.5 m", "40 ft", "12'6\\"") into metres."""
    if value is None:
        return None
    text = str(value).strip().lower().replace(",", ".")
    match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*'\s*(?:(\d+(?:\.\d+)?)\s*\")?", text)
    if match:
        return float(match.group(1)) * 0.3048 + float(match.group(2) or 0) * 0.0254
    match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(m|metres?|meters?|ft|feet)?", text)
    if not match:
        return None
    metres = float(match.group(1))
    return metres * 0.3048 if match.group(2) in ("ft", "feet") else metres


def parse_number(value) -> float | None:
    try:
        return float(str(value).strip().replace(",", "."))
    except (TypeError, ValueError):
        return None


def parse_colour(value) -> str | None:
    if not value:
        return None
    text = str(value).strip().lower()
    if re.fullmatch(r"#[0-9a-f]{6}", text):
        return text
    if re.fullmatch(r"#[0-9a-f]{3}", text):
        return "#" + "".join(c * 2 for c in text[1:])
    return NAMED_COLOURS.get(text)


def building_height(tags: dict) -> tuple[float, float, str]:
    """(height, min_height, source) in metres for a building or building part."""
    kind = tags.get("building") or tags.get("building:part") or "yes"
    height = parse_length(tags.get("height") or tags.get("building:height"))
    source = "height"
    if height is None or height <= 0:
        levels = parse_number(tags.get("building:levels"))
        if levels and levels > 0:
            height = levels * LEVEL_HEIGHT + ROOF_ALLOWANCE
            source = "levels"
        else:
            height = SHELTER_HEIGHT if tags.get("amenity") == "shelter" else DEFAULT_HEIGHTS.get(kind, FALLBACK_HEIGHT)
            source = "default"
    if source == "height" and tags.get("height:source") == HEIGHT_FROM_TOWN:
        source = "town"
    elif source == "height" and tags.get("height:source") == HEIGHT_FROM_CITY:
        source = "city"
    elif source == "height" and tags.get("height:source") == HEIGHT_FROM_LIDAR:
        source = "lidar"
    base = parse_length(tags.get("min_height"))
    if base is None:
        min_level = parse_number(tags.get("building:min_level"))
        base = min_level * LEVEL_HEIGHT if min_level else 0.0
    if kind == "roof":
        base = max(base, height - 0.4)
    if base >= height:
        base = max(0.0, height - 0.5)
    return height, base, source


def _pick(palette: list[str], seed: int) -> str:
    return palette[seed % len(palette)]


def roof_tags(tags: dict) -> RoofTags | None:
    """The roof of a building, when its `roof:shape` is one we draw as a pitched roof (ROOF_SHAPES); else None.

    A `building=roof` is not a building with a roof but a roof alone (pavilions.py draws it on posts, or it is a slab).
    """
    if tags.get("building") == "roof":
        return None
    shape = next((ROOF_SHAPES[w.strip().lower()] for w in str(tags.get("roof:shape", "")).split(";") if w.strip().lower() in ROOF_SHAPES), None)
    if shape is None:
        return None
    height, levels = parse_length(tags.get("roof:height")), parse_number(tags.get("roof:levels"))
    orientation = str(tags.get("roof:orientation", "")).strip().lower()
    return RoofTags(
        shape, height if height and height > 0 else None, levels if levels and levels > 0 else None,
        parse_direction(tags.get("roof:direction")), orientation if orientation in ("along", "across") else None,
    )


def _default_roof_colour(tags: dict, wall: str, seed: int) -> str:
    """A roof with no `roof:colour` or `roof:material`. A flat roof is one of the dark greys in ROOFS; a pitched roof
    is slate or asphalt shingle (see SLATE_BUILDINGS)."""
    pitched = roof_tags(tags)
    if pitched is None:
        return _pick(ROOFS, seed >> 16)
    kind = tags.get("building") or tags.get("building:part") or "yes"
    red, green = (int(wall[i : i + 2], 16) for i in (1, 3))
    brick = red > 1.4 * green
    slate = kind in SLATE_BUILDINGS or tags.get("amenity") == "place_of_worship" or pitched.shape == "mansard"
    return _pick(SLATE_ROOFS if slate or (brick and kind not in SHINGLE_BUILDINGS) else SHINGLE_ROOFS, seed >> 16)


def building_colours(ident: str, tags: dict, height: float) -> tuple[str, str]:
    """Wall and roof colours: tagged where possible, otherwise a stable guess."""
    seed = zlib.crc32(ident.encode())
    wall = parse_colour(tags.get("building:colour"))
    if wall is None:
        palette = MATERIAL_PALETTES.get(tags.get("building:material", ""))
        if palette is None:
            roll = seed % 100
            if height > 70:
                palette = GLASS if roll < 70 else CONCRETE
            elif height > 25:
                palette = STONE if roll < 45 else CONCRETE if roll < 75 else BRICK
            else:
                palette = BRICK if roll < 65 else STONE if roll < 90 else CONCRETE
        wall = _pick(palette, seed >> 8)
    material = ROOF_MATERIAL_COLOURS.get(str(tags.get("roof:material", "")).split(";")[0].strip().lower())
    roof = parse_colour(tags.get("roof:colour")) or material or _default_roof_colour(tags, wall, seed)
    return wall, roof


def _coords(geometry: list[dict]) -> np.ndarray:
    points = [p for p in geometry if p]
    lon = np.fromiter((p["lon"] for p in points), float, len(points))
    lat = np.fromiter((p["lat"] for p in points), float, len(points))
    x, y = world.to_local(lon, lat)
    return np.column_stack([x, y])


def polygons_of(geom) -> list[Polygon]:
    """Flatten any geometry into its valid, non-empty polygons."""
    if geom is None or geom.is_empty:
        return []
    if not geom.is_valid:
        geom = shapely.make_valid(geom)
    if geom.geom_type == "Polygon":
        return [geom]
    return [g for part in getattr(geom, "geoms", []) for g in polygons_of(part)]


def _way_polygons(coords: np.ndarray) -> list[Polygon]:
    if len(coords) < 4 or not np.allclose(coords[0], coords[-1]):
        return []
    return polygons_of(Polygon(coords))


def _relation_polygons(element: dict) -> list[Polygon]:
    outers, inners = [], []
    for member in element.get("members", []):
        if member.get("type") != "way" or not member.get("geometry"):
            continue
        coords = _coords(member["geometry"])
        if len(coords) >= 2:
            (inners if member.get("role") == "inner" else outers).append(LineString(coords))
    if not outers:
        return []
    shell = unary_union(list(polygonize(unary_union(outers))))
    if inners:
        shell = shell.difference(unary_union(list(polygonize(unary_union(inners)))))
    return polygons_of(shell)


def _is_underground(tags: dict) -> bool:
    if tags.get("tunnel", "no") != "no" or tags.get("location") == "underground":
        return True
    if tags.get("indoor", "no") != "no":
        return True
    layer = parse_number(tags.get("layer"))
    return layer is not None and layer < 0


def _parking_sides(tags: dict, kind: str) -> int:
    """How many sides of the carriageway have a parking lane."""
    if tags.get("parking:both", "no") != "no":
        return 2
    sides = sum(tags.get(f"parking:{side}", "no") != "no" for side in ("left", "right"))
    tagged = any(key.startswith("parking:") for key in tags)
    if not tagged and kind in ("residential", "unclassified", "tertiary", "living_street"):
        return 1  # the usual case on Boston side streets
    return sides


def _road_width(tags: dict, kind: str) -> float:
    """Curb-to-curb width in metres."""
    # Widths from the 2007 MassGIS import are right-of-way widths (building line
    # to building line), not carriageways, so they are ignored here.
    imported = "massgis:way_id" in tags or tags.get("source", "").startswith("massgis")
    width = None if imported else parse_length(tags.get("width"))
    if width and 1.5 <= width <= 40:
        return width
    lanes = parse_number(tags.get("lanes"))
    if lanes and 1 <= lanes <= 10:
        return lanes * 3.2 + _parking_sides(tags, kind) * 2.2 + 0.6
    if kind == "service" and tags.get("service") in ("alley", "driveway", "parking_aisle"):
        return 3.5
    return ROAD_WIDTHS.get(kind, 6.5)


def path_cover(tags: dict) -> str:
    cover = PATH_COVERS.get(tags.get("surface", ""), "wood" if tags.get("man_made") == "pier" else "paved")
    # A mapped sidewalk is a line down the middle of a pavement that runs from the kerb to the walls. The rest of that pavement is
    # plain ground (yards.py), so unless the map says it is brick or the like the strip is drawn as what it is part of.
    return "sidewalk" if tags.get("footway") == "sidewalk" and cover in ("paved", "concrete") else cover


def green_cover(tags: dict) -> tuple[str, str]:
    """(surface, cover) for a park or planting area: which layer it joins and how it looks."""
    leisure, landuse, natural = tags.get("leisure"), tags.get("landuse"), tags.get("natural")
    surface = tags.get("surface", "")
    if landuse == "flowerbed" or (leisure == "garden" and tags.get("garden:type") == "flowerbed"):
        return "bed", "flowers"
    if leisure == "playground" and surface in PLAYGROUND_PAVING:
        return "green", "playground_hard"  # a paved play area is grey paving, not the dark green of a court
    if leisure == "playground" and surface == "sand":
        return "green", "playground_sand"
    if leisure in ("pitch", "playground", "dog_park"):
        # A pitch for a game that is played on a hard court, with no surface stated, is a hard court: a mapped tennis or basketball
        # court is almost never grass (USGS NAIP, 7 July 2023: painted green or red hard courts all over Boston).
        if leisure == "pitch" and not surface and (sports := {s.strip() for s in str(tags.get("sport", "")).split(";")}) and sports <= HARD_COURT_SPORTS:
            return "green", "court"
        if surface == "artificial_turf":
            return "green", "turf"
        if surface in HARD_COURTS:
            return "green", "court"
        if surface in BARE_GROUND:
            return "green", "dirt"
        if leisure == "playground" and surface != "grass":
            return "green", "playground"  # a soft play surface unless the data says otherwise
        return "green", "pitch" if leisure == "pitch" else "grass"
    if landuse in ("grass", "meadow") or natural == "grassland":
        return "green", "meadow" if landuse == "meadow" else "grass"
    if natural == "wood" or landuse == "forest":
        return "green", "wood"
    if natural == "scrub":
        return "green", "scrub"
    if leisure == "garden":
        return "green", "garden"
    # Parks, commons, cemeteries and the like: the lawn everything else sits on.
    return "green", "lawn"


def water_cover(tags: dict, area: float) -> str:
    """How a body of water looks: "pond" for a pond, lagoon, basin, pool or any small water of no stated kind
    (dark olive: it reflects the trees round it), "open" for rivers, canals, docks, the harbour and the sea."""
    kind = tags.get("water", "")
    if kind in POND_WATER:
        return "pond"
    if kind in OPEN_WATER or tags.get("waterway") in ("dock", "riverbank"):
        return "open"
    return "pond" if area < SMALL_POND else "open"


def bridge_rise(length: float) -> float:
    """How far a footbridge of this length arches above its ends, in metres."""
    low, high = BRIDGE_RISE_LIMITS
    return min(high, max(low, length * BRIDGE_RISE))


def parse_direction(value) -> float | None:
    """An OSM direction ("165", "NE", "10;190") as degrees clockwise from north."""
    if value is None:
        return None
    first = str(value).split(";")[0].strip().lower()
    if first in COMPASS:
        return COMPASS[first]
    number = parse_number(first)
    return number % 360 if number is not None else None


# How a memorial or artwork is drawn, by its `memorial` or `artwork_type` tag.
MEMORIAL_FORMS = {
    "statue": "statue", "bust": "statue", "plaque": "plaque", "blue_plaque": "plaque",
    "obelisk": "obelisk", "column": "column", "stele": "stele", "stone": "stele", "tablet": "stele",
    "war_memorial": "monument", "lantern": "lantern",
}


def flies_us_flag(tags: dict) -> bool:
    """Whether a flagpole carries the national flag of the United States: Wikidata's Q42537 in `flag:wikidata`, or
    the name in `flag:name`, or `country=US` on a `flag:type` pole. Other flags are not drawn (a pole stays bare)."""
    return (
        tags.get("flag:wikidata") == "Q42537"
        or str(tags.get("flag:name", "")).split(";")[0].strip().lower() == "united states"
        or (str(tags.get("country", "")).strip().lower() == "us" and "flag:type" in tags)
    )


def _object(ident: str, tags: dict, x: float, y: float) -> Object | None:
    """Interpret a point as park or street furniture, or as a monument."""
    if _is_underground(tags) or tags.get("location") == "indoor":
        return None
    kind = variant = size = None
    height = parse_length(tags.get("height"))
    colour = parse_colour(tags.get("colour"))
    if tags.get("amenity") == "fountain":
        kind, variant = "fountain", "nozzle" if tags.get("fountain") in ("nozzle", "jet_water") else None  # both throw jets
        size = parse_length(tags.get("diameter") or tags.get("width"))
    elif tags.get("historic") in ("monument", "memorial") or tags.get("tourism") == "artwork":
        form = tags.get("memorial") or tags.get("artwork_type") or ""
        if tags.get("historic") == "monument":
            # A monument that is a statue (a rider on a tall pedestal, say) is drawn as one.
            kind = MEMORIAL_FORMS.get(form, "monument")
        else:
            kind = MEMORIAL_FORMS.get(form, "sculpture" if "tourism" in tags or form else "stele")
        if kind == "plaque" and height is None and tags.get("support") in ("wall", "fence", "building"):
            return None  # fixed to something else, with nothing of its own to draw
        # What kind of figure: `statue=equestrian` (a rider on a horse; a standard OpenStreetMap tag), `animal=*` (a
        # duck, a turtle: drawn low and sized by `length`), `support=ground` (no pedestal). Else a person on a pedestal.
        if tags.get("statue") == "equestrian" and kind != "plaque":
            kind, variant = "statue", "equestrian"
        elif tags.get("animal") and kind in ("statue", "sculpture"):
            kind, variant, size = "statue", "animal", parse_length(tags.get("length"))
        elif tags.get("support") == "ground" and kind == "statue":
            variant = "ground"
        if kind == "column" and flies_us_flag(tags):
            variant = "flag"  # a memorial column that is a flagpole carrying the national flag (a `man_made=flagpole` too)
    elif tags.get("amenity") == "bench":
        kind, variant = "bench", "backless" if tags.get("backrest") == "no" else None
        seats = parse_number(tags.get("seats"))
        size = parse_length(tags.get("length")) or (seats * 0.6 if seats else None)
        height = None  # a bench's height tag is its seat height, which the shape already has
    elif tags.get("highway") == "street_lamp":
        mount = tags.get("lamp_mount", "")
        if mount in ("ground", "wall") or tags.get("support") in ("wall", "ceiling", "ground"):
            return None
        if height is not None and height < 1.5:
            return None  # a light set into the ground
        # A lamp on a bracket arm: a bent mast, or any lamp too tall to be a park lamp (a globe on a post).
        arm = "bent" in mount or "arm" in mount or (height is not None and height > LAMP_ARM_MIN_HEIGHT)
        kind, variant = "lamp", "arm" if arm else "post"
    # Street furniture beside a carriageway (drawn by streetfurniture.py, which also works out which way each faces).
    elif tags.get("highway") == "stop":
        kind = "stop_sign"
    elif tags.get("amenity") == "post_box":
        kind = "post_box"
        owner = f"{tags.get('operator', '')} {tags.get('brand', '')}".lower()
        variant = "ups" if "ups" in owner.split() or "united parcel" in owner else None
        if tags.get("colour") == "blue":
            colour = None  # "blue" is the Postal Service's own blue, the default; the NAMED_COLOURS blue is paler
    elif tags.get("amenity") == "bicycle_parking":
        kind, variant = "bicycle_parking", tags.get("bicycle_parking")
        size = parse_number(tags.get("capacity"))
    elif tags.get("highway") == "bus_stop":
        kind = "bus_stop"
        if tags.get("shelter") == "yes":  # a bench is only drawn inside a shelter
            variant = "shelter+bench" if tags.get("bench") == "yes" else "shelter"
    elif tags.get("amenity") == "waste_basket":
        kind = "waste_basket"
    elif tags.get("amenity") == "drinking_water":
        kind = "drinking_water"
    elif tags.get("man_made") == "flagpole":
        kind = "flagpole"
    elif tags.get("barrier") in ("bollard", "block"):
        kind = tags["barrier"]
    if kind is None:
        found = extras.interpret(tags)  # sports.py, playgrounds.py, stadium.py: kinds of their own (see extras.py)
        if found is None:
            return None
        kind, variant, size = found
    material = (tags.get("material") or "").split(";")[0] or None
    return Object(
        ident, x, y, kind, tags.get("name"), parse_direction(tags.get("direction")),
        height if height and height > 0 else None, size, colour, material, variant, tags,
    )


def _poi_kind(tags: dict) -> str | None:
    if "shop" in tags:
        return f"shop={tags['shop']}"
    if tags.get("amenity") in POI_AMENITIES:
        return f"amenity={tags['amenity']}"
    if tags.get("tourism") in POI_TOURISM:
        return f"tourism={tags['tourism']}"
    if tags.get("railway") in ("station", "subway_entrance", "tram_stop", "halt"):
        return f"railway={tags['railway']}"
    if "historic" in tags:
        return f"historic={tags['historic']}"
    return None


# Which walls have a shop front (web/src/facade.ts draws it, mesh.facade_u says it per wall). Only a wall the map puts a shop
# or an eating place on does (`assign_shop_fronts`); a tile built before that rule, whose walls say nothing, is still drawn with
# shop fronts by chance on brick. A building the map says is a seat of government, a church, a school, a hospital or the like has
# none whatever is mapped in it. A building mapped in parts takes this from its outline.
SHOPLESS_BUILDINGS = {
    "government", "civic", "public", "church", "cathedral", "chapel", "temple", "synagogue", "mosque", "monastery", "school",
    "university", "college", "kindergarten", "hospital", "fire_station", "courthouse", "museum",
}
SHOPLESS_AMENITIES = {
    "place_of_worship", "townhall", "courthouse", "school", "university", "college", "kindergarten", "library", "fire_station",
    "police", "hospital",
}


# The facade shader draws one row of windows per storey, and a storey is 3.5 m (mesh.FLOOR_HEIGHT) unless the map counts the
# building's storeys: then a storey is the wall's height over `building:levels` (less `building:min_level` for a part that
# starts above the ground), so a front of three tall storeys shows three rows and a five-storey house of 15 m five. A count
# that does not fit the wall is not used: a storey under 2.5 m (a basement counted), over 8 m (a hall, a mistake), or over
# 5 m in a building of more than four storeys (only a hall, a church or a monumental front has storeys taller than that;
# on a tower it means the count is of some other part: in the pilot 51 buildings, with counts a third of their height's).
# The project's own tag `facade:storeys`, set through a fix, states the rows of windows directly. It is for a building whose
# `building:levels` is wrong or absent but whose height should stay what it is: a fix that sets `building:levels` restates
# the height (the building then stands at that many storeys and no 3D model replaces it), and this does not.
STOREY_RANGE = (2.5, 8.0)
STOREY_TALL = (4, 5.0)  # more than this many storeys: none taller than this
STOREYS_TAG = "facade:storeys"


def storey_height(tags: dict, rise: float) -> float | None:
    """The height of one storey of a wall `rise` metres tall, where the map's count of storeys fits it (see STOREY_RANGE); else None."""
    levels = parse_number(tags.get(STOREYS_TAG))
    if levels is None:
        levels = parse_number(tags.get("building:levels"))
        if levels is None:
            return None
        levels -= parse_number(tags.get("building:min_level")) or 0.0
    if levels < 1 or rise <= 0:
        return None
    storey = rise / levels
    highest = STOREY_RANGE[1] if levels <= STOREY_TALL[0] else STOREY_TALL[1]
    return storey if STOREY_RANGE[0] <= storey <= highest else None


# Walls the facade shader draws in a style of their own (web/src/facade.ts), whatever their colour:
# - mirror glass, `building:material=mirror` (OpenStreetMap's value for it): a curtain wall that is all mirror, one tall pane
#   to a storey and no spandrel to be seen, showing the sky. 200 Clarendon (the Hancock tower) is tagged so;
# - an arcade, the project's own tag `facade:style=arcade`, set through a fix: a plain ground storey with small windows, a belt
#   course, a row of tall round-arched windows between piers, a frieze and a cornice (the Boston Public Library's McKim
#   Building). The wall's length and height are data; the shares of its height that the storeys take and the arches, one about
#   every ARCADE_BAY metres, are the generic shape. `facade:bay` (metres) states another width for a bay.
# - clapboard, `building:material=wood` or `vinyl` (most of them from the assessment records, see assessor.py): boards lapped down
#   the wall, painted casings round the windows, a corner board and a low foundation.
CLAPBOARD = {"wood", "vinyl", "clapboard", "timber_framing"}
FACADE_STYLE_TAG = "facade:style"
FACADE_BAY_TAG = "facade:bay"
ARCADE_BAY = 5.2


def facade_style(tags: dict) -> int:
    """The style of its own a building's walls are drawn in (mesh.STYLE_MIRROR, STYLE_ARCADE, STYLE_CLAPBOARD), or 0 for the ordinary kinds."""
    from .mesh import STYLE_ARCADE, STYLE_CLAPBOARD, STYLE_MIRROR

    if str(tags.get(FACADE_STYLE_TAG, "")).strip().lower() == "arcade":
        return STYLE_ARCADE
    if str(tags.get("building:material", "")).strip().lower() == "mirror":
        return STYLE_MIRROR
    if str(tags.get("building:material", "")).strip().lower() in CLAPBOARD:
        return STYLE_CLAPBOARD
    return 0


def wall_style(building: Building) -> int:
    """`facade_style` of a building as it is drawn: a wall with a style of its own cannot also say that it has a shop front, so a
    timber house with a shop in it (39 in `boston`) keeps the ordinary walls and its shop."""
    from .mesh import STYLE_CLAPBOARD

    style = facade_style(building.tags)
    return 0 if style == STYLE_CLAPBOARD and building.fronts else style


def facade_bay(tags: dict) -> float | None:
    """The width of one bay of a building's walls where it is not the ordinary one: an arcade's (ARCADE_BAY, or `facade:bay`)."""
    from .mesh import STYLE_ARCADE

    if facade_style(tags) != STYLE_ARCADE:
        return None
    stated = parse_length(tags.get(FACADE_BAY_TAG))
    return stated if stated and 2.0 <= stated <= 15.0 else ARCADE_BAY


# A structure with no windows. The map has a chimney, a stack, a tank, a silo or a bridge's tower as a building
# (`building=yes` with `man_made=*`), and drawn like one it got rows of office windows up its shaft. Its walls are plain,
# unless the map counts storeys in it (`building:levels`, or the project's `facade:storeys`): a tower with storeys is a building.
WINDOWLESS = {"tower", "chimney", "stack", "smokestack", "storage_tank", "silo", "cooling", "cooling_tower", "water_tower"}


def windowless(tags: dict) -> bool:
    """Whether the tags say a building is a structure with plain walls (see WINDOWLESS)."""
    return (
        str(tags.get("man_made", "")).strip().lower() in WINDOWLESS
        and not tags.get("building:levels")
        and not tags.get(STOREYS_TAG)
    )


def shopless(tags: dict) -> bool:
    """Whether the tags say a building is no place for a shop front (see SHOPLESS_BUILDINGS)."""
    return (
        str(tags.get("building", "")).strip().lower() in SHOPLESS_BUILDINGS
        or str(tags.get("amenity", "")).strip().lower() in SHOPLESS_AMENITIES
        or bool(tags.get("government"))
    )


# What makes a place a shop front: a thing with a window on the street where a passer-by looks in or walks in off the pavement.
# `shop=*` (but `shop=no`), and these under `amenity=`, `tourism=` and `craft=`. Not an office, an ATM, a vending machine, a
# clinic, a school: the ground floor of those is an ordinary door. A place on an upper floor (`level` over 0, or `layer`
# under 0) or underground is not one.
SHOP_AMENITIES = {
    "restaurant", "cafe", "bar", "pub", "fast_food", "food_court", "ice_cream", "biergarten", "bank", "pharmacy",
    "bureau_de_change", "nightclub", "marketplace",
}
SHOP_TOURISM = {"gallery"}
SHOP_BUILDINGS = {"retail", "supermarket", "kiosk"}  # a building that is a shop whole: its walls on a street have shop fronts
SHOP_REACH = 6.0  # metres: a place mapped on the pavement belongs to a building this near
SHOP_STREET = 20.0  # metres: a wall whose outside looks to a road this near (and its front is toward it) faces a street
SHOP_NOT_STREET = 20.0  # metres added to a wall's distance when it does not face a street, so a shop in the middle of a block takes a street wall
SHOP_WALL_MIN = 1.5  # metres: a shorter wall has no bays and no shop front


def shop_place(tags: dict) -> bool:
    """Whether the tags make a place a shop front, on the ground floor (see SHOP_AMENITIES)."""
    if tags.get("location") == "underground" or _is_underground(tags):
        return False
    level = str(tags.get("level", "0")).split(";")[0].strip()
    try:
        if float(level) > 0.5:
            return False
    except ValueError:
        pass
    shop = str(tags.get("shop", "")).strip().lower()
    return (
        (shop not in ("", "no") and not tags.get("disused:shop"))
        or str(tags.get("amenity", "")).strip().lower() in SHOP_AMENITIES
        or str(tags.get("tourism", "")).strip().lower() in SHOP_TOURISM
    )


def _outline_edges(polygon: Polygon) -> np.ndarray:
    """The outer ring's edges, counter-clockwise, as rows (x0, y0, x1, y1)."""
    ring = np.asarray(shapely.geometry.polygon.orient(polygon, 1.0).exterior.coords)[:, :2]
    return np.hstack([ring[:-1], ring[1:]])


def _faces_street(edges: np.ndarray, roads: STRtree | None, lines: list) -> np.ndarray:
    """For each edge, whether a road within SHOP_STREET lies in front of it (within 60 degrees of its outward normal)."""
    result = np.zeros(len(edges), dtype=bool)
    if roads is None:
        return result
    for i, (x0, y0, x1, y1) in enumerate(edges):
        length = float(np.hypot(x1 - x0, y1 - y0))
        if length < 1e-6:
            continue
        mid = shapely.geometry.Point((x0 + x1) / 2, (y0 + y1) / 2)
        normal = np.array([y1 - y0, -(x1 - x0)]) / length
        for index in roads.query(mid.buffer(SHOP_STREET)):
            line = lines[index]
            if line.distance(mid) > SHOP_STREET:
                continue
            at = line.interpolate(line.project(mid))
            ahead = (at.x - mid.x) * normal[0] + (at.y - mid.y) * normal[1]
            if ahead > 0.5 * max(line.distance(mid), 1e-6):  # the road is on the wall's outside, within 60 degrees of straight out
                result[i] = True
                break
    return result


def _anchor(edge, x: float, y: float) -> tuple[float, float, float, float, float]:
    """The point on an edge nearest (x, y), the edge's outward normal there, and the distance."""
    x0, y0, x1, y1 = edge
    dx, dy = x1 - x0, y1 - y0
    length = float(np.hypot(dx, dy))
    t = min(1.0, max(0.0, ((x - x0) * dx + (y - y0) * dy) / (length * length)))
    ax, ay = x0 + t * dx, y0 + t * dy
    return ax, ay, dy / length, -dx / length, float(np.hypot(x - ax, y - ay))


def assign_shop_fronts(scene: Scene) -> dict:
    """Work out which walls of each building have shops, and store them as `Building.fronts` (see that field).

    A place (`scene.places`: a node, or the middle of a closed way, that `shop_place` accepts) belongs to the building whose outline
    holds it, or if none does to the nearest one within SHOP_REACH (a place mapped on the pavement). Of buildings mapped in
    parts the part that holds it and stands on the ground. It takes that building's nearest wall that faces a street (a wall that
    does not counts SHOP_NOT_STREET metres farther: a cafe in the middle of a block opens on the nearer street), and if the point is
    outside, simply the wall it is outside of. A building that is itself a shop (`shop=*`, an eating place, or a `building` of
    SHOP_BUILDINGS), or a part of an outline that is one, has a shop front on every wall that faces a street. A wall shorter than
    SHOP_WALL_MIN has no bays and takes none. A building the map says is no place for a shop (`shopless`) gets none, whatever is
    mapped in it. Returns counts: places, places that found a wall, buildings with shops, and shopless places skipped.
    """
    ground = [b for b in scene.buildings if b.min_height <= 0.5 and b.shops]
    stats = {"places": len(scene.places), "placed": 0, "shopless": 0, "unplaced": 0, "buildings_tagged": 0}
    road_lines = [w.line for w in scene.ways if w.surface == "road"]
    roads = STRtree(road_lines) if road_lines else None
    outline_shop = {o.id for o in scene.outlines if o.shops and _shop_building(o.tags)}
    fronts: dict[int, list] = {}
    edges_of: dict[int, np.ndarray] = {}
    street_of: dict[int, np.ndarray] = {}

    def edges(building: Building):
        key = id(building)
        if key not in edges_of:
            e = _outline_edges(building.polygon)
            keep = np.hypot(e[:, 2] - e[:, 0], e[:, 3] - e[:, 1]) >= SHOP_WALL_MIN
            edges_of[key] = e[keep]
            street_of[key] = _faces_street(e[keep], roads, road_lines)
        return edges_of[key], street_of[key]

    for building in ground:
        if _shop_building(building.tags) or building.part_of in outline_shop:
            e, street = edges(building)
            for edge, faces in zip(e, street):
                if faces:
                    x0, y0, x1, y1 = edge
                    ax, ay, nx, ny, _ = _anchor(edge, (x0 + x1) / 2, (y0 + y1) / 2)
                    fronts.setdefault(id(building), []).append((ax, ay, nx, ny))
            if id(building) in fronts:
                stats["buildings_tagged"] += 1

    tree = STRtree([b.polygon for b in ground]) if ground else None
    shopless_tree = STRtree([b.polygon for b in scene.buildings if not b.shops]) if any(not b.shops for b in scene.buildings) else None
    for place in scene.places:
        point = shapely.geometry.Point(place.x, place.y)
        if shopless_tree is not None and len(shopless_tree.query(point, predicate="within")):
            stats["shopless"] += 1
            continue
        owner, inside = None, False
        if tree is not None:
            for index in sorted(tree.query(point, predicate="within"), key=lambda i: ground[i].polygon.area):
                owner, inside = ground[index], True
                break
            if owner is None:
                near = [(ground[i].polygon.distance(point), int(i)) for i in tree.query(point.buffer(SHOP_REACH))]
                near = [n for n in near if n[0] <= SHOP_REACH]
                if near:
                    owner = ground[min(near)[1]]
        if owner is None:
            stats["unplaced"] += 1
            continue
        e, street = edges(owner)
        if not len(e):
            stats["unplaced"] += 1
            continue
        best = None
        for edge, faces in zip(e, street):
            a = _anchor(edge, place.x, place.y)
            if not inside and (place.x - a[0]) * a[2] + (place.y - a[1]) * a[3] < -0.05:
                continue  # outside, a wall is the one the place is in front of
            cost = a[4] + (0.0 if faces or not inside else SHOP_NOT_STREET)
            if best is None or cost < best[0]:
                best = (cost, a)
        if best is None:
            stats["unplaced"] += 1
            continue
        fronts.setdefault(id(owner), []).append(best[1][:4])
        stats["placed"] += 1
    for building in scene.buildings:
        building.fronts = tuple(fronts.get(id(building), ()))
    return stats


def _shop_building(tags: dict) -> bool:
    """Whether a building is itself a shop, from its own tags."""
    return shop_place(tags) or str(tags.get("building", "")).strip().lower() in SHOP_BUILDINGS


def _add_building(scene: Scene, ident: str, tags: dict, polygons: list[Polygon], patched: set) -> None:
    if tags.get("building") == "no" or tags.get("location") == "underground":
        return
    height, base, source = building_height(tags)
    if {"height": "height", "levels": "building:levels"}.get(source) in patched:
        source = "override"  # the figure comes from a fix in this repository
    wall, roof = building_colours(ident, tags, height)
    for polygon in polygons:
        if polygon.area >= 2.0:
            scene.buildings.append(
                Building(ident, polygon, height, base, source, wall, roof, tags, part="building:part" in tags, roof=roof_tags(tags), shops=not shopless(tags))
            )


def _sized(tags: dict, key: str, default: float, prefix: str = "") -> float:
    """A length from a tag when it is a sensible figure, else the default."""
    low, high = BARRIER_LIMITS[key]
    value = parse_length(tags.get(prefix + key))
    return value if value is not None and low <= value <= high else default


def _add_barrier(scene: Scene, ident: str, tags: dict, coords: np.ndarray) -> None:
    """A way tagged `barrier` becomes a Barrier along its line; a closed way is its outline, not an area."""
    entry = BARRIERS.get(tags.get("barrier", ""))
    if entry is None or len(coords) < 2 or _is_underground(tags):
        return
    kind, height, width = entry
    if kind == "gate" and (tags.get("gate") or "").strip().lower() in NOT_SWING_GATES:
        return
    material = ((tags.get("material") or tags.get("wall") or "").split(";")[0].strip().lower()) or None
    if kind == "fence" and (tags.get("fence_type") or "").strip().lower() in WIRE_FENCE_TYPES:
        material = "wire"
    if kind == "fence" and (tags.get("fence:style") or "").strip().lower() == ORNATE_FENCE_STYLE:
        material = ORNATE_FENCE_STYLE  # the Public Garden's cast-iron street fence; barriers.py draws it
    scene.barriers.append(
        Barrier(
            ident, LineString(coords), kind, _sized(tags, "height", height), _sized(tags, "width", width) if width else 0.0,
            parse_colour(tags.get("colour")), material, tags,
        )
    )


def _add_edge(scene: Scene, ident: str, tags: dict, polygons: list[Polygon]) -> None:
    """A stone kerb along the outer boundary of each water polygon (not round islands), on the land side."""
    width = _sized(tags, "width", EDGE_WIDTH, "edge:")
    height = _sized(tags, "height", EDGE_HEIGHT, "edge:")
    for polygon in polygons:
        # Offset by half the width so the strip lies on land, from the shoreline outward.
        for ring in polygons_of(Polygon(polygon.exterior).buffer(width / 2, quad_segs=2)):
            scene.barriers.append(
                Barrier(ident, LineString(ring.exterior.coords), "kerb", height, width, None, EDGE_MATERIAL, tags)
            )


def _add_way(scene: Scene, ident: str, tags: dict, coords: np.ndarray) -> None:
    """Classify one OSM way. A way has exactly one role; the first match wins."""
    closed_polygons = _way_polygons(coords)
    if "barrier" in tags and "highway" not in tags and "railway" not in tags:
        _add_barrier(scene, ident, tags, coords)

    def areas(polygons: list[Polygon]) -> list[Area]:
        return [Area(ident, polygon, tags, path_cover(tags)) for polygon in polygons]

    if "highway" in tags:
        kind = tags["highway"]
        if _is_underground(tags) or kind in ("proposed", "construction", "corridor", "elevator", "razed"):
            return
        surface = "path" if kind in PATH_WIDTHS else "road"
        if tags.get("area") == "yes" and closed_polygons:
            scene.areas[surface].extend(areas(closed_polygons))
            return
        width = PATH_WIDTHS[kind] if surface == "path" else _road_width(tags, kind)
        if surface == "path":
            width = parse_length(tags.get("width")) or width
        if len(coords) >= 2:
            cover = path_cover(tags) if surface == "path" else ""
            bridge = tags.get("bridge", "no") != "no"
            scene.ways.append(Way(ident, LineString(coords), kind, surface, width, tags.get("name"), tags, cover, bridge))
    elif "railway" in tags:
        if _is_underground(tags):
            return
        if tags["railway"] == "platform":
            if closed_polygons:
                scene.areas["path"].extend(areas(closed_polygons))
            elif len(coords) >= 2:
                scene.ways.append(
                    Way(ident, LineString(coords), "platform", "path", 3.0, tags.get("name"), tags, path_cover(tags))
                )
        elif len(coords) >= 2:
            scene.ways.append(Way(ident, LineString(coords), tags["railway"], "rail", RAIL_WIDTH, tags.get("name"), tags, bridge=tags.get("bridge", "no") != "no"))
    elif tags.get("natural") == "coastline":
        if len(coords) >= 2:
            scene.coastlines.append(LineString(coords))
    elif tags.get("man_made") in ("pier", "breakwater", "groyne"):
        if closed_polygons:
            scene.areas["path"].extend(areas(closed_polygons))
        elif len(coords) >= 2:
            width = parse_length(tags.get("width")) or PIER_WIDTH
            scene.areas["path"].extend(areas(polygons_of(LineString(coords).buffer(width / 2, cap_style="flat"))))
    else:
        _add_area(scene, ident, tags, closed_polygons)


def _add_area(scene: Scene, ident: str, tags: dict, polygons: list[Polygon]) -> None:
    if not polygons or _is_underground(tags):
        return
    cover = ""
    if tags.get("man_made") == "bridge":  # the outline of a bridge: spans.py raises the ways on it
        scene.spans.extend(Area(ident, polygon, tags) for polygon in polygons)
        return
    if tags.get("natural") == "water" or tags.get("waterway") in ("dock", "riverbank"):
        surface = "water"
        if tags.get("edge") == "kerb":
            _add_edge(scene, ident, tags, polygons)
    elif (
        tags.get("leisure") in GREEN_LEISURE
        or tags.get("landuse") in GREEN_LANDUSE
        or tags.get("natural") in GREEN_NATURAL
    ):
        surface, cover = green_cover(tags)
    elif tags.get("man_made") == "pier":
        surface, cover = "path", path_cover(tags)
    else:
        return
    scene.areas[surface].extend(
        Area(ident, polygon, tags, water_cover(tags, polygon.area) if surface == "water" else cover) for polygon in polygons
    )


def element_id(element: dict) -> str:
    """The id used everywhere for a source element: n, w or r plus the OpenStreetMap
    id, or the name a fix in this repository gave the feature it added."""
    return element.get("ident") or f"{element['type'][0]}{element['id']}"


def classify(elements: list[dict]) -> Scene:
    """Interpret source elements: OpenStreetMap data with this repository's fixes applied."""
    scene = Scene()
    outlines: dict[str, set[str]] = {}  # a building mapped as a relation: the ways that are its outline
    for element in elements:
        tags = element.get("tags") or {}
        kind = element["type"]
        ident = element_id(element)
        patched = set(element.get("patched", ()))
        if kind == "node":
            x, y = (float(v) for v in world.to_local(element["lon"], element["lat"]))
            if tags.get("highway") in ("crossing", "stop"):  # kept as well as, not instead of, whatever else the node is
                scene.roadnodes.append(Point(ident, x, y, kind=tags["highway"], tags=tags))
            if tags.get("bridge:support") == "pier":  # a bridge's pier (spans.py); the node may also be on the bridge's way
                scene.piers.append(Point(ident, x, y, tags=tags))
            if tags.get("natural") == "tree":
                scene.trees.append(Point(ident, x, y, tags=tags))
            elif tags.get("highway") == "traffic_signals":
                scene.signals.append(Point(ident, x, y, tags=tags))
            else:
                # A statue is both something to draw and a named place to be near.
                thing = _object(ident, tags, x, y)
                if thing:
                    scene.objects.append(thing)
                if tags.get("name") and _poi_kind(tags):
                    scene.pois.append(Point(ident, x, y, tags["name"], _poi_kind(tags), tags))
                if shop_place(tags):
                    scene.places.append(Point(ident, x, y, tags.get("name"), _poi_kind(tags), tags))
        elif kind == "way":
            if not element.get("geometry"):
                continue
            coords = _coords(element["geometry"])
            if "building" in tags or "building:part" in tags:
                _add_building(scene, ident, tags, _way_polygons(coords), patched)
            else:
                _add_way(scene, ident, tags, coords)
                if len(coords) >= 4 and shop_place(tags) and np.allclose(coords[0], coords[-1]):  # a shop drawn as an area of its own
                    scene.places.append(Point(ident, float(coords[:-1, 0].mean()), float(coords[:-1, 1].mean()), tags.get("name"), _poi_kind(tags), tags))
        elif kind == "relation" and tags.get("type") == "multipolygon":
            polygons = _relation_polygons(element)
            if "building" in tags or "building:part" in tags:
                _add_building(scene, ident, tags, polygons, patched)
                if "building" in tags:
                    outlines[ident] = {f"w{m['ref']}" for m in element.get("members", ()) if m.get("type") == "way" and m.get("role") != "inner" and "ref" in m}
            else:
                _add_area(scene, ident, tags, polygons)
    _drop_doubled_outlines(scene, outlines)
    _drop_outlines_with_parts(scene)
    from . import stadium  # stands, field walls and stadium parts (stadium.py); imported here because it imports this module

    stadium.augment(scene)
    assign_shop_fronts(scene)  # which walls have shop fronts (drawn by web/src/facade.ts)
    return scene


def _drop_doubled_outlines(scene: Scene, outlines: dict[str, set[str]]) -> None:
    """A building mapped twice, as a relation and as that relation's own outline, is drawn once.

    Mappers sometimes tag both (500 Kendall Street, the Little Building, the Farnsworth Garage: seven relations in the
    `boston` area). Drawn twice, the two stand in each other's walls, and which wall shows changes from pixel to pixel
    and from frame to frame. The relation stays: it has the courtyards, and in each of the seven the fuller tags. An
    outline tagged as a part of the building is not a second building and stays."""
    drawn = {building.id for building in scene.buildings}
    doubled = {way for relation, ways in outlines.items() if relation in drawn for way in ways}
    if doubled:
        scene.buildings = [building for building in scene.buildings if building.part or building.id not in doubled]


def _drop_outlines_with_parts(scene: Scene) -> None:
    """Simple 3D Buildings rule: an outline that contains parts is not drawn."""
    parts = [b for b in scene.buildings if b.part]
    if not parts:
        return
    tree = STRtree([p.polygon.representative_point() for p in parts])
    kept = []
    for building in scene.buildings:
        if not building.part:
            inside = tree.query(building.polygon, predicate="contains")
            if len(inside):
                # The outline goes, but its parts remember whose they are.
                scene.outlines.append(building)
                for index in inside:
                    parts[index].part_of = building.id
                    parts[index].part_of_name = building.tags.get("name")
                    parts[index].shops = parts[index].shops and building.shops
                continue
        kept.append(building)
    scene.buildings = kept
