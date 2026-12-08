"""Bullpens, dugouts and on-deck circles, and the warning-track fix (ballfield.py)."""

import json
import math
from pathlib import Path

import numpy as np
import pytest
from shapely.affinity import rotate
from shapely.geometry import Point, Polygon, box, shape

from boston_pipeline import ballfield, extras, sports, world
from boston_pipeline.features import Area, Object, Scene, green_cover
from boston_pipeline.furniture import add_object
from boston_pipeline.mesh import MeshBuilder
from boston_pipeline.sports import BASE_LIFT, DIRT, DIRT_LIFT, LINE_COLOUR

FIELD_FIX = Path(__file__).resolve().parents[2] / "fixes" / "fenway" / "field.geojson"


def _strip(angle=0.0, cx=100.0, cy=50.0, length=21.0, width=6.0, **tags):
    """A bullpen's grass strip, long side along x before it is turned `angle` degrees counter-clockwise."""
    polygon = rotate(box(cx - length / 2, cy - width / 2, cx + length / 2, cy + width / 2), angle, origin=(cx, cy))
    return Area("w1", polygon, {"leisure": "pitch", "sport": "baseball", "surface": "grass", "description": "bullpen", **tags}, "pitch")


def _mesh(kind, x=10.0, y=20.0, **kw):
    builder = MeshBuilder("furniture", colours=True, features=True)
    add_object(builder, kind, x, y, **kw)
    mesh = builder.finish()
    return np.column_stack([mesh.positions[:, 0], -mesh.positions[:, 2], mesh.positions[:, 1]]), mesh.indices.reshape(-1, 3)


# --- the hooks ---------------------------------------------------------------------------------------------------
def test_the_hooks_are_found_by_extras():
    assert extras.shape("dugout") is ballfield.SHAPES["dugout"]
    assert {"dugout", "on_deck_circle"} <= set(extras.kinds())
    assert extras.interpret({"baseball": "dugout", "length": "16"}) == ("dugout", None, 16.0)
    assert extras.interpret({"baseball": "on_deck_circle"}) == ("on_deck_circle", None, None)
    assert extras.interpret({"baseball": "foul_pole"})[0] == "foul_pole"  # stadium.py's kinds are still found


# --- dugouts -----------------------------------------------------------------------------------------------------
def test_a_dugout_is_a_low_roof_a_dark_front_a_bench_and_a_rail_in_few_triangles():
    points, triangles = _mesh("dugout", direction=0.0, size=15.0, height=0.9, tags={"depth": "4.3"})
    assert len(triangles) <= 150
    assert points[:, 2].min() >= 0.0 and points[:, 2].max() == pytest.approx(0.9 + 0.12)  # the roof is 0.9 m up; the rail 12 cm above it
    assert points[:, 0].min() == pytest.approx(10.0 - 7.5, abs=0.01) and points[:, 0].max() == pytest.approx(10.0 + 7.5, abs=0.01)
    assert points[:, 1].min() == pytest.approx(20.0 - 4.3, abs=0.01)  # it runs back from the front edge, away from the field
    assert points[:, 1].max() <= 20.0 + 0.4  # the rail stands a little in front of the roof's edge


def test_a_dugout_faces_the_way_direction_says():
    for heading in (0.0, 90.0, 93.0, 354.0):
        points, _ = _mesh("dugout", direction=heading, size=12.0)
        t = math.radians(heading)
        ahead = (points[:, 0] - 10.0) * math.sin(t) + (points[:, 1] - 20.0) * math.cos(t)
        assert ahead.max() < 0.5 and ahead.min() == pytest.approx(-ballfield.DUGOUT_DEPTH, abs=0.01)  # the body is behind the point


def test_a_dugouts_dimensions_are_clamped_to_sensible_ones():
    points, _ = _mesh("dugout", direction=0.0, size=500.0)
    assert points[:, 0].max() - points[:, 0].min() <= 40.0 + 0.01


# --- bullpens ----------------------------------------------------------------------------------------------------
def _by_colour(paint, colour):
    return [p for p, c, _ in paint if c == colour]


def test_a_bullpen_has_a_dirt_pad_at_each_end_a_mound_on_one_and_a_plate_on_the_other():
    area = _strip()
    paint = ballfield.bullpen_paint(area.polygon, {"bullpen:mound": "E"})
    pads = _by_colour(paint, DIRT)
    assert len(pads) == 2
    assert all(p.area == pytest.approx(ballfield.PAD_LENGTH * (6.0 - 2 * ballfield.PAD_MARGIN), rel=0.02) for p in pads)
    assert {round(p.centroid.x) for p in pads} == {round(100 - 10.5 + 3.25), round(100 + 10.5 - 3.25)}
    mound = _by_colour(paint, ballfield.MOUND_DIRT)[0]
    assert mound.centroid.x > 100 and mound.centroid.distance(Point(100 + 10.5 - 3.25, 50)) < 0.05  # east, as asked
    assert mound.area == pytest.approx(math.pi * ballfield.MOUND_RADIUS**2, rel=0.05)
    rubber, plate = (p for p in _by_colour(paint, LINE_COLOUR))
    assert rubber.centroid.distance(mound.centroid) < 0.05
    assert plate.centroid.x < 100 and plate.area == pytest.approx(0.216 * 0.432 + 0.5 * 0.432 * 0.216, rel=0.02)  # a plate of 17 inches


def test_the_mound_end_follows_the_compass_tag_and_defaults_to_south():
    area = _strip(angle=90.0)  # now the strip runs north to south
    default = ballfield.bullpen_paint(area.polygon, {})
    assert _by_colour(default, ballfield.MOUND_DIRT)[0].centroid.y < 50
    north = ballfield.bullpen_paint(area.polygon, {"bullpen:mound": "n"})
    assert _by_colour(north, ballfield.MOUND_DIRT)[0].centroid.y > 50


def test_a_bullpen_turned_off_the_axes_is_painted_along_its_own_axis():
    area = _strip(angle=-20.0)  # like Fenway's, running a little west of south
    paint = ballfield.bullpen_paint(area.polygon, {"bullpen:mound": "S"})
    mound, plate = _by_colour(paint, ballfield.MOUND_DIRT)[0].centroid, _by_colour(paint, LINE_COLOUR)[1].centroid
    along = math.degrees(math.atan2(mound.x - plate.x, mound.y - plate.y)) % 360
    assert along == pytest.approx(110.0, abs=1.0)  # a strip turned 20 degrees clockwise from east, its southern end the mound's
    assert math.hypot(mound.x - plate.x, mound.y - plate.y) == pytest.approx(21.0 - ballfield.PAD_LENGTH, abs=0.1)


def test_a_patch_too_small_to_be_a_bullpen_gets_nothing():
    small = _strip(length=8.0, width=4.0)
    assert ballfield.bullpen_paint(small.polygon, {}) == []


def test_paint_stays_on_the_strip_and_lies_at_the_diamonds_heights():
    area = _strip()
    for polygon, colour, lift in ballfield.bullpen_paint(area.polygon, {}):
        assert area.polygon.buffer(0.25).contains(polygon)
        assert lift in (DIRT_LIFT, ballfield.MOUND_LIFT, BASE_LIFT)


# --- the scene ---------------------------------------------------------------------------------------------------
def _scene(*areas, objects=()):
    scene = Scene()
    scene.areas["green"].extend(areas)
    scene.objects.extend(objects)
    return scene


def test_the_bullpens_paint_is_in_the_sports_plan_once_whoever_asks_first():
    scene = _scene(_strip())
    made = ballfield.paint(scene)
    assert len(made) == 5  # two pads, the mound, the rubber, the plate
    plan = sports.plan(scene)  # a scene with no pitch to draw lines on still gets the paint
    assert len(plan.polygons) == len(plan.colours) == len(plan.lifts) == 5 and plan.tree is not None
    assert extras.objects(scene) == [] and sports.plan(scene) is plan and len(plan.polygons) == 5  # asked again: nothing twice


def test_a_pitch_that_is_not_a_bullpen_is_left_alone():
    ordinary = _strip()
    ordinary.tags.pop("description")
    scene = _scene(ordinary)
    assert ballfield.paint(scene) == []


def test_an_on_deck_circle_is_a_disc_of_dirt():
    circle = Object("n1", 30.0, 40.0, "on_deck_circle", size=3.9)
    scene = _scene(objects=[circle])
    paint = ballfield.paint(scene)
    assert len(paint) == 1
    assert len(sports.plan(scene).polygons) == 1  # and it reaches the plan the tiles draw
    disc, colour, lift = paint[0]
    assert colour == DIRT and lift == DIRT_LIFT
    assert disc.area == pytest.approx(math.pi * 1.95**2, rel=0.03) and disc.centroid.distance(Point(30, 40)) < 0.01
    builder = MeshBuilder("furniture", colours=True, features=True)
    add_object(builder, "on_deck_circle", 1.0, 2.0)
    assert builder.empty  # and no mesh of its own


def test_a_bare_stand_in_for_a_scene_is_tolerated():
    assert ballfield.paint(object()) == [] and extras.paint(object()) == []


# --- the warning-track fix ---------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def fix():
    return json.loads(FIELD_FIX.read_text(encoding="utf-8"))


def test_the_warning_track_is_bare_dirt_with_no_sport_so_no_diamond_is_fitted_to_it(fix):
    track = next(f for f in fix["features"] if f["properties"].get("description") == "warning track")
    tags = {k: v for k, v in track["properties"].items() if k != "why"}
    assert green_cover(tags) == ("green", "dirt")
    assert "sport" not in tags and sports.pitch_sports(tags) == []


def test_the_warning_track_surrounds_the_grass_pitch_and_the_plate(fix):
    track = next(f for f in fix["features"] if f["properties"].get("description") == "warning track")
    ring = [world.to_local(lon, lat) for lon, lat in track["geometry"]["coordinates"][0]]
    polygon = Polygon(ring)
    assert polygon.is_valid and 10000 < polygon.area < 13500
    for x, y in ((-2856.0, -1396.0), (-2830.0, -1340.0), (-2790.0, -1380.0)):  # home plate, the middle of the field, right field
        assert polygon.contains(Point(x, y))
    assert not polygon.contains(Point(-2900.0, -1340.0))  # the stands behind the third-base line are outside


def test_every_entry_of_the_field_fix_says_why_and_the_dugouts_have_what_the_shape_reads(fix):
    for feature in fix["features"]:
        assert len(feature["properties"]["why"]) > 60
        shape(feature["geometry"])  # a valid geometry
    dugouts = [f["properties"] for f in fix["features"] if f["properties"].get("baseball") == "dugout"]
    assert len(dugouts) == 2
    for tags in dugouts:
        assert extras.interpret(tags)[0] == "dugout" and 0 <= float(tags["direction"]) < 360 and float(tags["length"]) > 10
    assert sum(f["properties"].get("baseball") == "on_deck_circle" for f in fix["features"]) == 2
