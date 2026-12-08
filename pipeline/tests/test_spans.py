"""Road and rail bridges over water (spans.py): which ways are one bridge, how high its deck is, what is drawn."""

import json
import struct

import numpy as np
import pytest
from shapely.geometry import LineString, Point as ShapelyPoint, Polygon, box

from boston_pipeline import spans, world
from boston_pipeline.features import Area, Object, Point, Scene, Way, classify
from boston_pipeline.markings import MARK_LIFT, Plan
from boston_pipeline.mesh import MeshBuilder
from boston_pipeline.spans import ARCH, BEAM, LANDING, MAX_SLOPE, NONE, RAILING, WALL, Spans, find
from boston_pipeline.tiles import ROAD_Z, WATER_Z, PolygonIndex, _partition, build, prepare

RIVER = box(0, 100, 250, 160)  # 60 m of water across the tile
WIDE = box(0, 20, 250, 230)  # 210 m of it


def _road(ident="w1", x=125.0, y0=0.0, y1=250.0, width=10.0, tags=None, surface="road", kind="primary"):
    tags = {"bridge": "yes", **(tags or {})}
    return Way(ident, LineString([(x, y0), (x, y1)]), kind, surface, width, "Bridge Street", tags, bridge=True)


def _sidewalk(ident, x, y0=0.0, y1=250.0):
    tags = {"bridge": "yes", "footway": "sidewalk"}
    return Way(ident, LineString([(x, y0), (x, y1)]), "footway", "path", 2.0, None, tags, "concrete", bridge=True)


def _scene(river=RIVER, ways=None):
    scene = Scene()
    scene.areas["water"].append(Area("w100", river, {"natural": "water"}, "open"))
    scene.ways.extend(ways if ways is not None else [_road(), _sidewalk("w2", 118.5), _sidewalk("w3", 131.5)])
    return scene


def _find(scene):
    return find(scene, PolygonIndex([a.polygon for a in scene.areas["water"]]), WATER_Z)


def _triangles(collection: Spans, layer: str):
    """Every triangle of a layer, as (n, 3, 3) world positions, with each triangle's colour."""
    out, colours = [], []
    for (tile, name), items in collection._pieces.items():
        if name == layer:
            for _, positions, triangles, colour in items:
                out.append(positions[triangles])
                colours.append(colour[triangles[:, 0]])
    return (np.concatenate(out), np.concatenate(colours)) if out else (np.zeros((0, 3, 3)), np.zeros((0, 4)))


def _normals(triangles):
    return np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])


def test_a_road_with_its_sidewalks_over_water_is_one_bridge_from_bank_to_bank():
    (span,) = _find(_scene())
    assert span.id == "w1" and span.name == "Bridge Street"
    assert span.length == pytest.approx(60.0 + 2 * LANDING, abs=0.01)
    x0, y0, x1, y1 = span.deck.bounds
    assert (y0, y1) == pytest.approx((100.0 - LANDING, 160.0 + LANDING), abs=0.01)
    # The carriageway, the two sidewalks, the gaps between them and an edge for the parapet.
    assert (x0, x1) == pytest.approx((117.5 - spans.EDGE, 132.5 + spans.EDGE), abs=0.01)
    assert span.roads.area == pytest.approx(10.0 * span.length, rel=0.01)
    assert sum(geom.area for geom, _ in span.paths) == pytest.approx(span.deck.area - span.roads.area, rel=0.01)


def test_a_bridge_not_over_water_and_a_culvert_stay_on_the_ground():
    over_land = _scene(ways=[_road(y0=170.0, y1=240.0)])
    assert _find(over_land) == []
    culvert = _scene(river=box(0, 100, 250, 105))
    assert _find(culvert) == []


def test_the_deck_starts_on_the_bank_rises_no_steeper_than_allowed_and_runs_level():
    (span,) = _find(_scene(river=WIDE))
    s = np.linspace(0.0, span.length, 2000)
    rise = span.rise(s)
    assert rise[0] == 0.0 and rise[-1] == pytest.approx(0.0, abs=1e-9)
    assert rise.max() == pytest.approx(span.top)
    assert np.abs(np.diff(rise) / np.diff(s)).max() <= MAX_SLOPE * 1.001
    level = s[(s > span.ramp) & (s < span.length - span.ramp)]
    assert len(level) and np.allclose(span.rise(level), span.top)
    # As drawn it is straight between cross-sections, and never off the smooth profile by half the lift of the paint on it.
    assert np.abs(span.height(s) - rise).max() < MARK_LIFT / 2


def test_an_unmeasured_bridge_rises_a_little_and_a_measured_one_to_its_height_above_the_water():
    (plain,) = _find(_scene(river=WIDE))
    assert spans.RISE_LIMITS[0] <= plain.top <= spans.RISE_LIMITS[1]
    measured = _scene(river=WIDE, ways=[_road(tags={"bridge:deck": "6.0", "bridge:water": "1.0"})])
    (span,) = _find(measured)
    assert span.top == pytest.approx(WATER_Z + 5.0)  # the model's water lies 0.6 m under its ground
    # A short bridge cannot come down to flat ground from that height: it stays as low as the slope allows.
    (short,) = _find(_scene(ways=[_road(tags={"bridge:deck": "6.0", "bridge:water": "1.0"})]))
    assert short.top == pytest.approx(MAX_SLOPE * short.length / 3.0)
    assert short.ramp == pytest.approx(short.length / 2)


def test_a_water_level_may_be_negative():
    (span,) = _find(_scene(river=WIDE, ways=[_road(tags={"bridge:deck": "3.5", "bridge:water": "-0.5"})]))
    assert span.top == pytest.approx(WATER_Z + 4.0)


def test_carriageways_side_by_side_and_one_after_another_are_one_bridge_and_a_far_one_is_its_own():
    north = Way("w1", LineString([(125, 60), (125, 130)]), "primary", "road", 8.0, None, {"bridge": "yes"}, bridge=True)
    south = Way("w2", LineString([(125, 130), (125, 200)]), "primary", "road", 8.0, None, {"bridge": "yes"}, bridge=True)
    beside = _road("w3", x=140.0, width=8.0)  # 7 m of median between the two
    far = _road("w4", x=200.0, width=8.0)
    found = _find(_scene(ways=[north, south, beside, far]))
    assert [span.id for span in found] == ["w3", "w4"] or [span.id for span in found] == ["w1", "w4"] or len(found) == 2
    one = max(found, key=lambda span: span.deck.area)
    assert one.deck.bounds[0] == pytest.approx(121.0 - spans.EDGE, abs=0.01) and one.deck.bounds[2] == pytest.approx(144.0 + spans.EDGE, abs=0.01)
    other = min(found, key=lambda span: span.deck.area)
    assert other.deck.bounds[0] == pytest.approx(196.0 - spans.EDGE, abs=0.01)


def test_tracks_make_a_bridge_with_no_parapet_and_a_road_bridge_has_a_railing():
    track = _road("w1", width=3.2, surface="rail", kind="rail")
    (rail,) = _find(_scene(ways=[track]))
    assert rail.parapet == NONE and rail.rails.area > 0 and rail.roads.is_empty
    (road,) = _find(_scene())
    assert road.parapet == RAILING and road.parapet_height == spans.PARAPET_HEIGHT[RAILING]
    (walled,) = _find(_scene(ways=[_road(tags={"bridge:parapet": "wall", "bridge:parapet:height": "1.4"})]))
    assert walled.parapet == WALL and walled.parapet_height == 1.4


def test_the_structure_is_solid_at_the_banks_and_open_on_piers_where_it_clears_the_water():
    measured = _scene(river=WIDE, ways=[_road(tags={"bridge:deck": "6.0", "bridge:water": "1.0"})])
    (span,) = _find(measured)
    a, b = span.open
    assert 0 < a < span.ramp and b == pytest.approx(span.length - a)
    assert float(span.soffit(a - 1.0)) < WATER_Z  # an abutment: its foot is under the water
    assert float(span.soffit(span.length / 2)) == pytest.approx(span.top - span.depth)
    assert span.piers and all(a < pier.s < b for pier in span.piers)
    gaps = np.diff([a, *[pier.s for pier in span.piers], b])
    assert gaps.max() <= spans.PIER_SPACING[BEAM] * 1.5 and gaps.min() == pytest.approx(gaps.max())  # evenly spaced
    assert all(pier.width == pytest.approx(10.0 + 2 * spans.EDGE + 2 * spans.PIER_OUT, abs=0.05) for pier in span.piers)
    # A short low bridge never clears the water: no piers, no underside.
    (low,) = _find(_scene(river=box(0, 100, 250, 112)))
    assert low.open is None and low.piers == []


def test_two_carriageways_with_open_water_between_them_stand_on_their_own_piers():
    tags = {"bridge:deck": "6.0", "bridge:water": "1.0"}
    west, east = _road("w1", x=125.0, width=8.0, tags=tags), _road("w2", x=144.0, width=8.0)  # 11 m of water between
    (span,) = _find(_scene(river=WIDE, ways=[west, east]))
    assert len(list(span.deck.geoms)) == 2
    assert len(span.piers) >= 4 and len(span.piers) % 2 == 0
    assert all(pier.width == pytest.approx(8.0 + 2 * spans.EDGE + 2 * spans.PIER_OUT, abs=0.05) for pier in span.piers)
    middles = {round(float(span.frame.xy(np.array(pier.s), np.array(pier.t))[0]), 1) for pier in span.piers}
    assert middles == {125.0, 144.0}


def test_mapped_piers_are_used_where_the_map_has_them():
    scene = _scene(river=WIDE, ways=[_road(tags={"bridge:deck": "6.0", "bridge:water": "1.0"})])
    scene.piers += [
        Point("n1", 125.0, 90.0, tags={"bridge:support": "pier", "width": "14", "length": "3"}),
        Point("n2", 125.0, 150.0, tags={"bridge:support": "pier"}),
        Point("n3", 60.0, 150.0, tags={"bridge:support": "pier"}),  # another bridge's
    ]
    (span,) = _find(scene)
    assert [pier.id for pier in span.piers] == ["n1", "n2"]
    assert span.piers[0].length == 3.0
    assert span.piers[0].width == pytest.approx(14.0 - 2 * spans.NOSE * 3.0)  # 14 m from tip to tip
    assert span.piers[1].length == spans.PIER_LENGTH[BEAM]
    # The deck has all its cross-sections, from one bank to the other, and a pier is one of them.
    assert span.stations[0] == 0.0 and span.stations[-1] == pytest.approx(span.length)
    assert np.diff(span.stations).max() <= spans.LEVEL_STEP + spans.RAMP_STEP
    assert all(np.abs(span.stations - pier.s).min() < 1e-9 for pier in span.piers)
    collection = Spans([span], None, ROAD_Z, WATER_Z)
    deck, _ = _triangles(collection, "far")
    assert deck[..., 1].min() == pytest.approx(20.0 - LANDING, abs=0.01) and deck[..., 1].max() == pytest.approx(230.0 + LANDING, abs=0.01)


def test_a_pier_of_no_stated_width_to_one_side_of_the_deck_stands_under_that_half():
    scene = _scene(river=WIDE, ways=[_road(tags={"bridge:deck": "6.0", "bridge:water": "1.0"})])
    scene.piers += [
        Point("n1", 128.5, 100.0, tags={"bridge:support": "pier"}),  # under the east girders
        Point("n2", 125.4, 150.0, tags={"bridge:support": "pier"}),  # about the middle: the whole width
    ]
    (span,) = _find(scene)
    half, whole = span.piers
    x, _ = span.frame.xy(np.array(half.s), np.array(half.t))
    assert x == pytest.approx(125.0 + half.width / 2, abs=0.05)  # from the middle of the deck out past its east edge
    assert half.width == pytest.approx(5.0 + spans.EDGE + spans.PIER_OUT, abs=0.05)
    assert whole.width == pytest.approx(10.0 + 2 * spans.EDGE + 2 * spans.PIER_OUT, abs=0.05)


def test_an_arch_bridge_springs_low_at_its_piers_and_is_highest_between_them():
    tags = {"bridge:deck": "6.0", "bridge:water": "1.0", "bridge:structure": "arch"}
    (span,) = _find(_scene(river=WIDE, ways=[_road(tags=tags)]))
    assert span.structure == ARCH and span.parapet == WALL
    p, q = span.piers[0].s, span.piers[1].s
    crown = float(span.soffit((p + q) / 2))
    assert crown == pytest.approx(float(span.rise((p + q) / 2)) - span.depth, abs=0.05)  # the deck's own thickness at the crown
    assert float(span.soffit(p + 0.01)) < crown - 1.0
    assert float(span.soffit(p + 0.01)) >= WATER_Z + spans.ARCH_SPRING - 0.3
    # Stone unless the map says what it is made of.
    assert span.colour == spans.STONE
    (steel,) = _find(_scene(river=WIDE, ways=[_road(tags={**tags, "material": "steel"})]))
    assert steel.colour == spans.STEEL and steel.structure == ARCH


def test_ribs_above_the_roadway_follow_their_stated_levels():
    lon, lat = world.to_lonlat(125.0, 125.0)
    tags = {
        "bridge:deck": "6.0", "bridge:water": "1.0", "bridge:origin": f"{float(lon):.7f},{float(lat):.7f}", "bridge:heading": "0",
        "bridge:truss:t": "4", "bridge:truss:profile": "-20:10;-10:14;0:15;10:14;20:10",
    }
    scene = _scene(river=WIDE, ways=[_road(tags=tags)])
    (span,) = _find(scene)
    assert len(span.ribs) == 2 and [round(h, 2) for _, _, h in span.ribs[0]] == [4.0, 8.0, 9.0, 8.0, 4.0]
    assert sorted(round(rib[0][0], 1) for rib in span.ribs) == [121.0, 129.0]
    triangles, _ = _triangles(_collection(scene), "bridges")
    deck = span.height_at(125.0, 125.0)
    assert triangles[..., 2].max() == pytest.approx(deck + 9.0, abs=0.01)
    # Bracing from rib to rib where it clears the traffic, and none over the low ends.
    across = (triangles[..., 0].min(axis=1) < 122.0) & (triangles[..., 0].max(axis=1) > 128.0) & (triangles[..., 2].min(axis=1) > deck + 2.0)
    assert across.any() and triangles[across][..., 2].min() >= deck + spans.BRACE_CLEAR
    assert set(np.round(triangles[across][..., 1].mean(axis=1), 0)) == {115.0, 125.0, 135.0}
    # A bridge that says nothing of ribs has none.
    (plain,) = _find(_scene(river=WIDE))
    assert plain.ribs == []


def test_the_maps_outline_of_a_bridge_is_its_deck():
    scene = _scene(river=WIDE)
    outline = box(110, 0, 140, 250)
    scene.spans.append(Area("w50", outline, {"man_made": "bridge", "name": "Long Bridge", "bridge:deck": "6", "bridge:water": "1"}))
    (span,) = _find(scene)
    assert span.id == "w50" and span.name == "Long Bridge" and span.top == pytest.approx(WATER_Z + 5.0)
    assert span.deck.bounds == pytest.approx((110.0, 20.0 - LANDING, 140.0, 230.0 + LANDING), abs=0.01)


def test_classify_reads_outlines_piers_and_tracks_on_bridges():
    def node(ident, x, y, tags):
        lon, lat = world.to_lonlat(x, y)
        return {"type": "node", "id": ident, "lon": float(lon), "lat": float(lat), "tags": tags}

    def way(ident, points, tags):
        geometry = [dict(zip(("lon", "lat"), map(float, world.to_lonlat(x, y)))) for x, y in points]
        return {"type": "way", "id": ident, "geometry": geometry, "tags": tags}

    scene = classify([
        way(1, [(0, 0), (30, 0), (30, 200), (0, 200), (0, 0)], {"man_made": "bridge", "name": "Long Bridge"}),
        node(2, 15.0, 100.0, {"bridge:support": "pier", "width": "12"}),
        way(3, [(15, 0), (15, 200)], {"railway": "rail", "bridge": "yes"}),
        way(4, [(40, 0), (40, 200)], {"railway": "rail"}),
    ])
    assert [(area.id, area.tags["name"]) for area in scene.spans] == [("w1", "Long Bridge")]
    assert [(point.id, point.tags["width"]) for point in scene.piers] == [("n2", "12")]
    assert {w.id: w.bridge for w in scene.ways} == {"w3": True, "w4": False}


def test_two_bridges_that_cross_at_one_level_meet_on_the_ground():
    # Crossed in the middle, neither is raised: a deck across a street would be a wall across it.
    across = Way("w9", LineString([(40, 130), (210, 130.5)]), "primary", "road", 8.0, None, {"bridge": "yes"}, bridge=True)
    assert _find(_scene(ways=[_road(), across])) == []
    # Crossed near one end, a bridge is raised from the crossing on.
    side = Way("w9", LineString([(112, 130), (250, 130.5)]), "primary", "road", 8.0, None, {"bridge": "yes"}, bridge=True)
    (span,) = _find(_scene(ways=[_road(), side]))
    assert span.id == "w9"
    street = _road().line.buffer(5.0, cap_style="flat")
    assert span.deck.intersection(street).area < 0.01 and span.deck.bounds[0] == pytest.approx(130.0 + spans.EDGE + LANDING, abs=0.05)
    assert float(span.rise(0.0)) == 0.0  # it starts on the ground, where the street crosses
    # The map's layers say which is on top but not how far apart the two are: the same.
    layered = Way("w9", LineString([(40, 130), (210, 130.5)]), "primary", "road", 8.0, None, {"bridge": "yes", "layer": "2"}, bridge=True)
    assert _find(_scene(ways=[_road(tags={"layer": "1"}), layered])) == []


def _crossing(high_tags, low_tags):
    high = _road(tags=high_tags)
    low = Way("w9", LineString([(40, 120), (210, 125)]), "rail", "rail", 3.2, None, {"bridge": "yes", **low_tags}, bridge=True)
    found = {span.id: span for span in _find(_scene(river=WIDE, ways=[high, low]))}
    return found["w1"], found["w9"]


def test_a_bridge_that_passes_under_another_keeps_below_its_structure():
    # By the measured levels: a road 8 m above the water over tracks 3 m above it.
    upper, lower = _crossing({"bridge:deck": "9.0", "bridge:water": "1.0"}, {"bridge:deck": "4.0", "bridge:water": "1.0"})
    assert upper.deck.intersection(lower.deck).area > 20.0  # both decks are whole
    assert lower.top == pytest.approx(WATER_Z + 3.0)  # and the tracks fit under the road as measured
    assert lower.top <= upper.top - upper.depth - spans.UNDER + 1e-6
    # A road that cannot rise to its measured height (a short bridge) still has the tracks under it.
    high = _road(tags={"bridge:deck": "13.0", "bridge:water": "1.0"})
    low = Way("w9", LineString([(40, 128), (210, 132)]), "rail", "rail", 3.2, None, {"bridge": "yes", "bridge:deck": "5.5", "bridge:water": "1.0"}, bridge=True)
    found = {span.id: span for span in _find(_scene(river=box(0, 80, 250, 180), ways=[high, low]))}
    upper, lower = found["w1"], found["w9"]
    assert upper.top == pytest.approx(MAX_SLOPE * upper.length / 3.0)
    assert lower.top == pytest.approx(upper.top - upper.depth - spans.UNDER, abs=0.05) and lower.top < WATER_Z + 4.5
    assert lower.open is not None and lower.top >= spans._lowest_open(WATER_Z)  # it stands open on piers
    # Where the tracks cross at the foot of the road's ramp no bridge fits under it: they are as low as a bridge
    # stands open, and stop at the road bridge's flank.
    low = Way("w9", LineString([(40, 86), (210, 90)]), "rail", "rail", 3.2, None, {"bridge": "yes", "bridge:deck": "5.5", "bridge:water": "1.0"}, bridge=True)
    found = {span.id: span for span in _find(_scene(river=box(0, 80, 250, 180), ways=[high, low]))}
    upper, lower = found["w1"], found["w9"]
    assert lower.top == pytest.approx(spans._lowest_open(WATER_Z)) and lower.open is not None
    assert lower.deck.intersection(upper.deck).area < 0.01 and len(list(lower.deck.geoms)) == 2
    assert upper.deck.area == pytest.approx((10.0 + 2 * spans.EDGE) * upper.length, rel=0.01)  # the road bridge is whole


def _collection(scene, paint=None):
    return Spans(_find(scene), paint, ROAD_Z, WATER_Z)


def test_the_far_view_has_the_deck_and_the_piers():
    scene = _scene(river=WIDE, ways=[_road(tags={"bridge:deck": "6.0", "bridge:water": "1.0"})])
    collection = _collection(scene)
    (span,) = collection.spans
    far, _ = _triangles(collection, "far")
    assert far[..., 2].max() == pytest.approx(span.top)
    assert far[..., 2].min() == pytest.approx(WATER_Z - spans.SINK)  # a pier's foot


def test_the_carriageway_lies_a_kerb_below_the_sidewalks_and_everything_faces_the_right_way():
    scene = _scene(river=WIDE, ways=[_road(tags={"bridge:deck": "6.0", "bridge:water": "1.0"}), _sidewalk("w2", 118.5, 0, 250), _sidewalk("w3", 131.5, 0, 250)])
    collection = _collection(scene)
    (span,) = collection.spans
    triangles, _ = _triangles(collection, "bridges")
    normals = _normals(triangles)
    centres = triangles.mean(axis=1)
    flat = np.abs(normals[:, 2]) > 0.9 * np.linalg.norm(normals, axis=1)
    level = np.abs(centres[:, 1] - 125.0) < 8.0  # the middle of the river, where the deck runs level
    middle = level & flat
    on_road = middle & (np.abs(centres[:, 0] - 125.0) < 4.5) & (normals[:, 2] > 0)
    on_walk = middle & (np.abs(centres[:, 0] - 131.5) < 0.9) & (normals[:, 2] > 0)
    assert on_road.any() and np.allclose(centres[on_road, 2], span.top + ROAD_Z, atol=0.01)
    assert on_walk.any() and np.allclose(centres[on_walk, 2], span.top, atol=0.01)
    under = middle & (normals[:, 2] < 0) & (centres[:, 2] < span.top - 0.5)
    assert under.any() and np.allclose(centres[under, 2], span.top - span.depth, atol=0.01)
    # The fascia faces away from the bridge on both sides.
    upright = ~flat & level & (np.abs(np.abs(centres[:, 0] - 125.0) - (7.5 + spans.EDGE)) < 0.01)
    upright &= centres[:, 2] < span.top  # the fascia, not the railing on it
    assert upright.any() and (np.sign(normals[upright, 0]) == np.sign(centres[upright, 0] - 125.0)).all()
    # Nothing of the bridge is higher than its railing or lower than its foot under the water.
    assert triangles[..., 2].max() == pytest.approx(span.top + span.parapet_height, abs=0.02)
    assert triangles[..., 2].min() == pytest.approx(WATER_Z - spans.SINK)


def test_the_roads_paint_is_carried_up_onto_the_deck():
    scene = _scene(river=WIDE, ways=[_road(tags={"bridge:deck": "6.0", "bridge:water": "1.0"})])
    paint = Plan()
    paint.add(box(124.9, 0, 125.1, 250), "#d8b42c", "centre")  # a yellow line all along the road
    collection = _collection(scene, paint.finish())
    (span,) = collection.spans
    triangles, _ = _triangles(collection, "markings")
    assert len(triangles)
    ys, zs = triangles[..., 1].ravel(), triangles[..., 2].ravel()
    assert ys.min() == pytest.approx(20.0 - LANDING, abs=0.01) and ys.max() == pytest.approx(230.0 + LANDING, abs=0.01)
    assert np.allclose(zs, span.height(ys - (20.0 - LANDING)) + ROAD_Z + MARK_LIFT, atol=1e-6)


def test_every_piece_belongs_to_the_tile_it_lies_in_and_the_far_view_has_the_deck():
    river = box(0, -200, 250, 700)  # the bridge crosses three tiles going north
    road = _road(y0=-250.0, y1=760.0, tags={"bridge:deck": "6.0", "bridge:water": "1.0"})
    collection = _collection(_scene(river=river, ways=[road]))
    tiles = {tile for tile, layer in collection._pieces}
    assert tiles == {world.tile_of(125.0, y) for y in (-100.0, 100.0, 300.0, 600.0)}
    for (tile, layer), items in collection._pieces.items():
        x0, y0, x1, y1 = world.tile_bounds(*tile)
        for _, positions, triangles, _ in items:
            if layer == "far":
                centre = positions[triangles].mean(axis=(0, 1))
                assert y0 - spans.LEVEL_STEP <= centre[1] <= y1 + spans.LEVEL_STEP
    far = MeshBuilder("lod_land", colours=True)
    collection.add(far, world.tile_of(125.0, 100.0), "far", (0.0, 0.0))
    assert not far.empty
    assert collection.in_tile(world.tile_of(125.0, 100.0)) == [0] and collection.in_tile((7, 7)) == []


def test_the_height_of_a_bridge_can_be_asked_at_a_point():
    collection = _collection(_scene(river=WIDE, ways=[_road(tags={"bridge:deck": "6.0", "bridge:water": "1.0"})]))
    (span,) = collection.spans
    assert collection.height_at(125.0, 125.0) == pytest.approx(span.top)
    assert collection.height_at(125.0, 20.0) == pytest.approx(0.0, abs=0.05)  # where it meets the bank
    assert collection.height_at(60.0, 125.0) is None and collection.height_at(125.0, 10.0) is None


def _read(path):
    data = path.read_bytes()
    json_length = struct.unpack_from("<I", data, 12)[0]
    document = json.loads(data[20 : 20 + json_length])
    return {mesh["name"]: document["accessors"][mesh["primitives"][0]["attributes"]["POSITION"]] for mesh in document["meshes"]}


def test_a_tile_draws_the_bridge_leaves_the_water_open_under_it_and_stands_a_lamp_on_its_deck(tmp_path):
    scene = _scene(river=WIDE, ways=[_road(y0=0.0, y1=250.0, tags={"bridge:deck": "6.0", "bridge:water": "1.0"})])
    scene.objects.append(Object("n7", 129.0, 125.0, "lamp", height=5.0))
    ctx = prepare(scene, [(0, 0)])
    (span,) = ctx.spans.spans
    surfaces = _partition(ctx, box(*world.tile_bounds(0, 0)))
    roads = [polygon for polygon, _ in surfaces["roads"]]
    assert roads and all(polygon.intersection(span.deck).area < 0.01 for polygon in roads)  # the road on the banks only
    water = [polygon for polygon, _ in surfaces["water"]]
    assert any(polygon.contains(ShapelyPoint(125.0, 125.0)) for polygon in water)  # the river runs under the bridge
    ground = [polygon for layer in ("ground", "green") for polygon, _ in surfaces[layer]]
    assert not any(polygon.contains(ShapelyPoint(125.0, 20.0 - LANDING / 2)) for polygon in ground)  # the deck is the ground there

    stats = build(scene, [(0, 0)], tmp_path, {"name": "Test", "places": []}, None)
    assert stats["spans"] == 1
    layers = _read(tmp_path / "tiles" / "0_0.glb")
    assert layers["bridges"]["max"][1] == pytest.approx(span.top + span.parapet_height, abs=0.02)
    assert layers["furniture"]["min"][1] == pytest.approx(span.top, abs=0.02)  # the lamp's foot
    assert layers["furniture"]["max"][1] > span.top + 4.0
    objects = json.loads((tmp_path / "tiles" / "0_0.json").read_text(encoding="utf-8"))["objects"]
    assert [(o["id"], o["kind"], o.get("name")) for o in objects if o["kind"] == "bridge"] == [("w1", "bridge", "Bridge Street")]
