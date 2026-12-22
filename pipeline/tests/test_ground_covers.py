"""What the plain ground is (yards.py), from the aerial survey's green (landcover.py), and the stalls of car parks (carparks.py)."""

import numpy as np
import pytest
from shapely.geometry import LineString, box
from shapely.ops import unary_union

from boston_pipeline import carparks, landcover, tiles, yards
from boston_pipeline.features import Area, Building, Point as Feature, Scene, Way, path_cover
from boston_pipeline.groundlook import PIT
from boston_pipeline.mesh import MeshBuilder


def street(y=0.0, kind="residential", width=10.0, **tags):
    return Way(f"w{y}", LineString([(0, y), (200, y)]), kind, "road", width, "Main Street", tags)


def green_everywhere(size=200):
    return landcover.Green(np.ones((size, size), dtype=bool), (-100.0, -100.0))


def test_a_plant_is_told_from_paving_and_from_deep_shade():
    # near-infrared, red, green
    lawn, asphalt, shade = (180, 80, 100), (90, 95, 95), (20, 8, 8)
    assert landcover.green_pixels(np.array([[lawn, asphalt, shade]], dtype=np.uint8)).tolist() == [[True, False, False]]


def test_a_cell_is_green_when_half_of_it_is():
    pixels = np.array([[1, 1, 0, 0], [0, 0, 1, 0]], dtype=bool)
    assert landcover.cells(pixels).tolist() == [[True, False]]


def test_the_table_comes_back_as_written_and_is_not_green_outside(tmp_path):
    table = np.zeros((5, 11), dtype=bool)
    table[1, 9] = True  # 18 to 20 m east and 2 to 4 m north of the corner
    landcover.write(tmp_path / landcover.TABLE, table, (100.0, 200.0, 122.0, 210.0))
    green = landcover.Green.read(tmp_path / landcover.TABLE)
    assert (green.table == table).all()
    block, x, y = green.block((117.0, 201.0, 130.0, 207.0))
    assert (x, y) == (116.0, 200.0) and block.shape == (4, 7)
    assert np.argwhere(block).tolist() == [[1, 1]]
    assert landcover.Green.read(tmp_path / "absent.npz") is None


def test_ground_is_sidewalk_by_the_street_and_a_yard_or_a_lot_behind():
    scene = Scene()
    scene.ways.append(street())
    ground = box(0, 5, 100, 60)
    streets = yards.Streets(scene)

    hard, grass = yards.divide(ground, streets, green_everywhere(), box(0, 0, 100, 100))
    kerb = 5 + yards.KERBSIDE
    assert unary_union(grass).bounds[1] == pytest.approx(kerb, abs=0.05)  # a tree over the sidewalk does not turn it into a lawn
    assert {cover for _, cover in hard} == {yards.PAVEMENT}

    hard, grass = yards.divide(ground, streets, landcover.Green(np.zeros((9, 9), dtype=bool), (0, 0)), box(0, 0, 100, 100))
    lots = unary_union([p for p, cover in hard if cover == yards.LOT])
    assert not grass and lots.bounds[1] == pytest.approx(5 + yards.FRONTAGE, abs=0.05)
    # Nothing is lost and nothing is drawn twice.
    assert sum(p.area for p, _ in hard) == pytest.approx(ground.area)
    assert unary_union([p for p, _ in hard]).symmetric_difference(ground).area < 1e-6


def test_without_streets_all_of_the_ground_is_pavement():
    hard, grass = yards.divide(box(0, 0, 10, 10), None, None, box(0, 0, 10, 10))
    assert [cover for _, cover in hard] == [yards.PAVEMENT] and not grass


def car_park():
    scene = Scene()
    scene.ways.append(Way("w1", LineString([(0, 50), (40, 50)]), "service", "road", 6.0, None, {"service": "parking_aisle"}))
    return scene


def test_stalls_line_both_sides_of_an_aisle_and_keep_off_what_is_there():
    scene = car_park()
    free = carparks.stalls(scene)
    assert len(free) == 28 and {round(abs(y - 50), 1) for _, y, _ in free} == {5.8}
    scene.buildings.append(Building("w2", box(0, 53, 40, 70), 10.0, 0.0, "tag", "#8a4b3c", "#5a5a5c", {}))
    scene.areas["green"].append(Area("w3", box(20, 30, 40, 47), {}, "grass"))
    left = carparks.stalls(scene)
    assert 0 < len(left) < 15 and (left[:, 1] < 50).all() and (left[:, 0] < 20).all()
    # A stall never lies across the sidewalk of a street.
    crossed = car_park()
    crossed.ways.append(Way("w4", LineString([(20, 0), (20, 100)]), "residential", "road", 8.0, "Main Street", {}))
    assert (np.abs(carparks.stalls(crossed)[:, 0] - 20) > 4 + carparks.SIDEWALK).all()


def test_neighbouring_stalls_share_a_line():
    scene = car_park()
    assert len(carparks.lines(scene)) == 2 * (14 + 1)
    assert not len(carparks.lines(Scene())) and not len(carparks.bays(Scene()))


def test_stalls_are_level_with_their_aisle_and_their_lines_are_painted_on_it():
    scene = car_park()
    scene.green = landcover.Green(np.zeros((9, 9), dtype=bool), (0, 0))  # without the survey the ground is not told apart
    ctx = tiles.prepare(scene, [(0, 0)])
    surfaces = tiles._partition(ctx, box(0, 0, 256, 256))
    roads = unary_union([p for p, _ in surfaces["roads"]])
    row = box(2, 50 - 8.4, 38, 50 + 8.4)  # the aisle and the stalls on both sides of it, with no gap for a kerb between them
    assert roads.contains(row) and roads.intersection(unary_union([p for p, _ in surfaces["ground"]])).area < 1e-6
    assert ctx.markings.counts["stall"] == 30 and all(roads.contains(p) for p in ctx.markings.polygons)


def test_a_mapped_sidewalk_is_the_colour_of_the_pavement_it_is_part_of():
    assert path_cover({"footway": "sidewalk"}) == path_cover({"footway": "sidewalk", "surface": "concrete"}) == "sidewalk"
    assert path_cover({"footway": "sidewalk", "surface": "brick"}) == "brick"
    assert path_cover({"surface": "concrete"}) == "concrete"
    assert tiles.COVERS["paths"]["sidewalk"] == tiles.COVERS["ground"]["pavement"]


def test_a_street_tree_stands_in_a_pit_square_to_its_street_and_a_tree_on_a_lawn_does_not(tmp_path):
    scene = Scene()
    scene.ways.append(Way("w1", LineString([(0, 0), (256, 256)]), "residential", "road", 10.0, "Main Street", {}))
    scene.areas["green"].append(Area("w2", box(0, 200, 60, 256), {}, "grass"))
    surfaces = tiles._partition(ctx := tiles.prepare(scene, [(0, 0)]), box(0, 0, 256, 256))
    street, lawn = (Feature(ident, x, y, tags={}) for ident, x, y in (("n1", 100.0, 109.0), ("n2", 20.0, 230.0)))
    builder = MeshBuilder("beds", colours=True)
    tiles._add_pits(ctx, surfaces, builder, [street, lawn], np.zeros(2))
    mesh = builder.finish()
    corners = np.column_stack([mesh.positions[:, 0], -mesh.positions[:, 2]]) - (100.0, 109.0)
    along = corners @ np.array([1, 1]) / np.sqrt(2)
    across = corners @ np.array([1, -1]) / np.sqrt(2)
    assert np.ptp(along) == pytest.approx(PIT[1], abs=0.01) and np.ptp(across) == pytest.approx(PIT[0], abs=0.01)
