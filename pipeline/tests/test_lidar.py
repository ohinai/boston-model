"""Heights measured from lidar (lidar.py), on small synthetic point clouds. No network, no laspy.

The clouds are made here: a ground plane of class 2 returns, crowns as cones of class 5 returns, a roof as a flat slab of class 6.
"""

import tomllib
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import box

from boston_pipeline import cli, lidar
from boston_pipeline.features import HEIGHT_FROM_LIDAR, Point, building_height, classify

ROOT = Path(__file__).resolve().parents[2]
RNG = np.random.default_rng(7)


def ground(x0, y0, x1, y1, slope=0.0, step=0.5):
    xs, ys = np.meshgrid(np.arange(x0, x1, step), np.arange(y0, y1, step))
    x, y = xs.ravel(), ys.ravel()
    return x, y, 10.0 + slope * x, np.full(len(x), 2)


def crown(cx, cy, top, radius=3.0, base=None, n=300, slope=0.0, cls=5):
    """Returns on a cone: the highest at the centre, `top` metres above the ground there."""
    base = top * 0.4 if base is None else base
    r = radius * np.sqrt(RNG.random(n))
    a = RNG.random(n) * 2 * np.pi
    x, y = cx + r * np.cos(a), cy + r * np.sin(a)
    z = 10.0 + slope * x + base + (top - base) * (1 - r / radius)
    return x, y, z, np.full(n, cls)


def stack(*clouds):
    return tuple(np.concatenate([c[i] for c in clouds]) for i in range(4))


def survey_of(cloud, trees, footprints=()):
    survey = lidar.Survey(trees, footprints)
    survey.add_ground(*cloud)
    survey.end_ground()
    survey.add_surface(*cloud)
    survey.end_surface()
    return survey


def test_a_tree_on_sloping_ground_is_measured_above_the_ground_beside_it():
    cloud = stack(ground(-20, -20, 20, 20, slope=0.15), crown(0, 0, 12.0, slope=0.15))
    survey = survey_of(cloud, [lidar.Tree("n1", 0.0, 0.0, estimate=11.0)])
    measured, aside = survey.trees()
    assert not aside
    assert measured[0].id == "n1"
    assert measured[0].height == pytest.approx(12.0, abs=0.7)  # the 2nd highest return, a little under the true top
    assert measured[0].returns > 100


def test_the_measurement_does_not_follow_the_slope():
    flat = survey_of(stack(ground(-20, -20, 20, 20), crown(0, 0, 9.0)), [lidar.Tree("n1", 0.0, 0.0)]).trees()[0]
    steep = survey_of(stack(ground(-20, -20, 20, 20, slope=0.3), crown(0, 0, 9.0, slope=0.3)), [lidar.Tree("n1", 0.0, 0.0)]).trees()[0]
    assert abs(flat[0].height - steep[0].height) < 0.8


def test_a_tree_under_a_taller_neighbours_crown_is_set_aside():
    # A 20 m tree beside a small tree whose trunk says 6 m: the returns over the small one are the big one's.
    cloud = stack(ground(-30, -30, 30, 30), crown(0, 0, 20.0, radius=6.0, base=8.0, n=900), crown(3.0, 0.0, 6.0, radius=2.0, n=200))
    trees = [lidar.Tree("big", 0.0, 0.0, estimate=19.0, crown=12.0), lidar.Tree("small", 3.0, 0.0, estimate=6.0, crown=4.0)]
    measured, aside = survey_of(cloud, trees).trees()
    assert [r.id for r in measured] == ["big"]
    assert [(r.id, r.details["reason"]) for r in aside] == [("small", "hidden under a taller neighbour")]


def test_a_tall_tree_with_no_neighbour_is_kept_even_if_a_default_trunk_says_otherwise():
    cloud = stack(ground(-20, -20, 20, 20), crown(0, 0, 18.0))
    measured, aside = survey_of(cloud, [lidar.Tree("n1", 0.0, 0.0, estimate=8.0)]).trees()  # no trunk in the data: the estimate is a guess
    assert measured and not aside
    assert measured[0].height == pytest.approx(18.0, abs=0.8)


def test_a_tree_cannot_be_taller_than_the_trunk_the_data_measures_can_carry():
    # A sapling 5 cm through, planted where the lidar of 2021 saw an 18 m crown (an old tree since cut, a neighbour, a wall).
    cloud = stack(ground(-20, -20, 40, 20), crown(0, 0, 18.0), crown(20.0, 0, 18.0), crown(30.0, 0.0, 7.0, radius=2.0))
    trees = [lidar.Tree("sapling", 0.0, 0.0, estimate=3.5, trunk=5.0), lidar.Tree("old", 20.0, 0.0, estimate=14.0, trunk=45.0), lidar.Tree("young", 30.0, 0.0, estimate=3.5, trunk=5.0)]
    survey = survey_of(cloud, trees)
    measured, aside = survey.trees()
    assert sorted(r.id for r in measured) == ["old", "young"]  # 7 m on a 5 cm trunk can be (4 m + 0.8 m per cm is 8 m)
    assert [(r.id, r.details["reason"], r.details["trunk_cm"]) for r in aside] == [("sapling", "taller than its trunk carries", 5.0)]
    assert lidar.TRUNK_CARRIES == (4.0, 0.8) and survey.skipped["taller than its trunk carries"] == 1


def test_too_few_returns_and_no_canopy():
    cloud = stack(ground(-20, -20, 20, 20), crown(0, 0, 10.0, n=3), crown(10.0, 0, 1.0, radius=1.0, base=0.4, n=100))
    survey = survey_of(cloud, [lidar.Tree("sparse", 0.0, 0.0), lidar.Tree("lawn", 10.0, 0.0)])
    measured, aside = survey.trees()
    assert not measured
    assert {r.id: r.details["reason"] for r in aside} == {"sparse": "too few returns", "lawn": "too few returns"}
    assert survey.skipped["too few returns"] == 2


def test_a_tree_that_is_only_a_shrub_has_no_canopy():
    cloud = stack(ground(-20, -20, 20, 20), crown(0, 0, 1.2, radius=2.0, base=0.5, n=200))
    survey = survey_of(cloud, [lidar.Tree("shrub", 0.0, 0.0)])
    assert survey.trees()[1][0].details["reason"] == "too few returns"  # nothing stands 2 m above the ground to count


def test_a_tree_against_a_roof_or_under_a_bridge_is_set_aside():
    roof = crown(0, 0, 14.0, radius=2.5, base=14.0, cls=6)
    deck = crown(12.0, 0, 8.0, radius=2.5, base=8.0, cls=17)
    cloud = stack(ground(-20, -20, 30, 20), roof, deck)
    measured, aside = survey_of(cloud, [lidar.Tree("roof", 0.0, 0.0), lidar.Tree("bridge", 12.0, 0.0)]).trees()
    assert not measured
    assert {r.id: r.details["reason"] for r in aside} == {"roof": "under or against a roof", "bridge": "under a bridge"}


def test_a_building_roof_is_measured_above_the_ground_round_it():
    footprint = box(0, 0, 20, 12)
    slab = np.meshgrid(np.arange(0.2, 20, 0.5), np.arange(0.2, 12, 0.5))
    x, y = slab[0].ravel(), slab[1].ravel()
    roof = (x, y, np.full(len(x), 10.0 + 7.4), np.full(len(x), 6))
    # A tree leaning over the roof's edge, in the vegetation classes, must not count.
    cloud = stack(ground(-10, -10, 30, 22), roof, crown(18, 6, 15.0, radius=3.0, base=12.0, cls=5))
    survey = survey_of(cloud, [lidar.Tree("t", -8.0, -8.0)], [lidar.Footprint("w1", footprint), lidar.Footprint("tiny", box(40, 40, 42, 42))])
    measured, aside = survey.buildings()
    assert [(r.id, r.height) for r in measured] == [("w1", 7.4)]
    assert aside[0].id == "tiny" and aside[0].details["reason"] == "too small"


def test_a_roof_with_too_few_returns_is_not_given_a_height():
    cloud = stack(ground(-10, -10, 30, 22), crown(10, 6, 8.0, radius=0.5, base=8.0, n=5, cls=6))
    survey = survey_of(cloud, [lidar.Tree("t", -8.0, -8.0)], [lidar.Footprint("w1", box(0, 0, 20, 12))])
    assert survey.buildings()[1][0].details["reason"] == "too few returns"


# --- the tables --------------------------------------------------------------------------------------------------


def test_the_tree_table_round_trips_sorted_by_id(tmp_path):
    results = [lidar.Result("n9", 12.34, 80, 5.0, 6.0), lidar.Result("bprd:100", 7.0, 31, -1.234, 2.0)]
    path = tmp_path / "t.csv"
    lidar.write_trees(path, results)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "id,x,y,height,returns"
    assert lines[1].startswith("bprd:100,") and lines[2] == "n9,5.00,6.00,12.3,80"
    assert lidar.read_trees(path)["bprd:100"] == (-1.23, 2.0, 7.0)
    assert lidar.read_trees(tmp_path / "missing.csv") == {}


def test_a_measured_height_goes_to_a_tree_at_the_same_id_and_place_only():
    table = {"a": (10.0, 10.0, 14.2), "b": (0.0, 0.0, 9.0), "c": (5.0, 5.0, 8.0)}
    trees = [Point("a", 10.5, 10.0, tags={"natural": "tree"}), Point("b", 4.0, 0.0, tags={"natural": "tree"}), Point("d", 5.0, 5.0, tags={"natural": "tree"})]
    assert lidar.apply_trees(trees, table) == 1
    assert trees[0].tags["height"] == "14.2" and trees[0].tags["height:source"] == HEIGHT_FROM_LIDAR
    assert "height" not in trees[1].tags  # the id matches but the tree stands 4 m from where the row was measured
    assert "height" not in trees[2].tags  # no row


def test_a_height_from_a_fix_wins_and_one_that_came_with_the_data_does_not():
    table = {"fix:garden/trees#3": (0.0, 0.0, 20.0), "bprd:7": (0.0, 0.0, 20.0), "bprd:8": (0.0, 0.0, 20.0), "bprd:9": (0.0, 0.0, 20.0), "n5": (0.0, 0.0, 7.3)}
    added = Point("fix:garden/trees#3", 0.0, 0.0, tags={"natural": "tree", "height": "11"})  # a tree a fix added, with its height
    patched = Point("bprd:7", 0.0, 0.0, tags={"natural": "tree", "height": "11"})  # a fix set this inventory tree's height
    merged = Point("bprd:8", 0.0, 0.0, tags={"natural": "tree", "height": "11", "osm": "n44"})  # or that of the OpenStreetMap tree merged into it
    mapped = Point("bprd:9", 0.0, 0.0, tags={"natural": "tree", "height": "10", "osm": "n45"})  # a mapper's round number
    plain = Point("n5", 0.0, 0.0, tags={"natural": "tree", "height": "5"})
    trees = [added, patched, merged, mapped, plain]
    assert lidar.apply_trees(trees, table, fixed=["bprd:7", "n44"]) == 2
    for tree in (added, patched, merged):
        assert tree.tags["height"] == "11" and "height:source" not in tree.tags
    assert mapped.tags["height"] == "20.0" and mapped.tags["height:source"] == HEIGHT_FROM_LIDAR
    assert plain.tags["height"] == "7.3" and plain.tags["height:source"] == HEIGHT_FROM_LIDAR
    assert lidar.keeps_height(added) and not lidar.keeps_height(Point("fix:garden/trees#4", 0.0, 0.0, tags={"natural": "tree"}))


def test_no_table_changes_nothing():
    tree = Point("a", 0.0, 0.0, tags={"natural": "tree"})
    assert lidar.apply_trees([tree], {}) == 0
    assert tree.tags == {"natural": "tree"}


def way(ident, size=1.0, **tags):
    """A building way of `size` degrees-ish: a square about 11 m x 8 m near the origin of the frame, so it has a centroid."""
    lon, lat = -71.0700, 42.3550
    return {"type": "way", "id": ident, "tags": {"building": "yes", **tags}, "geometry": [
        {"lon": lon, "lat": lat}, {"lon": lon + 0.0001 * size, "lat": lat}, {"lon": lon + 0.0001 * size, "lat": lat + 0.0001 * size},
        {"lon": lon, "lat": lat + 0.0001 * size}, {"lon": lon, "lat": lat}]}


def row_for(element, height):
    from boston_pipeline.brookline import _building_shape

    centre = _building_shape(element).centroid
    return (round(centre.x, 2), round(centre.y, 2), height)


def test_the_building_table_holds_a_position_and_round_trips_sorted_by_id(tmp_path):
    footprint = box(0, 0, 20, 12)
    slab = np.meshgrid(np.arange(0.2, 20, 0.5), np.arange(0.2, 12, 0.5))
    x, y = slab[0].ravel(), slab[1].ravel()
    cloud = stack(ground(-10, -10, 30, 22), (x, y, np.full(len(x), 17.4), np.full(len(x), 6)))
    survey = survey_of(cloud, [lidar.Tree("t", -8.0, -8.0)], [lidar.Footprint("w9", footprint), lidar.Footprint("w10", box(2, 2, 12, 10))])
    measured, _ = survey.buildings()
    assert {r.id: (r.x, r.y) for r in measured} == {"w9": (10.0, 6.0), "w10": (7.0, 6.0)}
    path = tmp_path / "b.csv"
    lidar.write_buildings(path, measured)
    assert b"\r" not in path.read_bytes()
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "id,x,y,height,returns,built,top" and lines[1].startswith("w10,7.00,6.00,7.4,") and lines[2].startswith("w9,10.00,6.00,7.4,")
    assert lidar.read_buildings(path)["w9"] == (10.0, 6.0, 7.4)
    assert lidar.read_tops(path) == {}  # no percentiles were asked for: the table has no tops
    measured, _ = survey.buildings((50, lidar.TOP_PERCENTILE))
    lidar.write_buildings(path, measured)
    assert lidar.read_tops(path) == {"w9": 7.4, "w10": 7.4}  # both roofs are of building-class returns, and flat
    path.write_text("\n".join(["id,x,y,height,returns,built,top", "w1,0,0,3.1,509,0,3.4", "w2,0,0,9.0,400,400,11.5", ""]), encoding="utf-8")
    assert lidar.read_tops(path) == {"w2": 11.5}  # w1: a yard's returns standing in for a roof
    path.write_text("\n".join(["id,height,returns", "w1,8.5,40", ""]), encoding="utf-8")
    assert lidar.read_tops(path) == {} and lidar.read_tops(tmp_path / "absent.csv") == {}


def test_every_building_on_the_ground_is_measured_not_only_a_guessed_one(tmp_path):
    # The command measures what the scene holds: a surveyed or mapped height is no reason to leave a building out.
    scene = classify([way(1, height="30"), way(2, **{"building:levels": "4"}), way(3), way(4, min_height="6", height="9"), way(5, **{"roof:shape": "gabled"})])
    on_ground = [b for b in scene.buildings if b.min_height < 0.5 and b.roof is None]
    assert {b.id for b in on_ground} == {"w1", "w2", "w3"}
    assert {b.height_source for b in on_ground} == {"height", "levels", "default"}


def test_a_measured_roof_replaces_a_guess_or_a_count_of_storeys_and_nothing_else():
    elements = [
        way(1), way(2, **{"building:levels": "3"}), way(3, height="30"), way(4, min_height="3"), way(5, **{"building:levels": "3", "height": "40", "height:source": "City of Boston building roof breaks (2010 survey)"}),
        way(6, **{"building:levels": "3"}), way(7), {"type": "node", "id": 8, "tags": {}},
    ]
    elements[5]["patched"] = ["building:levels"]  # a fix gave this building its storeys
    elements[6]["patched"] = ["building:colour"]  # a fix that only coloured it does not stop the measurement
    table = {f"w{i}": row_for(elements[i - 1], 11.0) for i in range(1, 8)} | {"n8": (0.0, 0.0, 3.0)}
    out, counts = lidar.apply_buildings(elements, table)
    assert counts["given"] == {"default": 2, "levels": 1} and counts["set_aside"] == {}
    assert [o["tags"].get("height") for o in out[:7]] == ["11.0", "11.0", "30", None, "40", None, "11.0"]
    assert out[0]["tags"]["height:source"] == HEIGHT_FROM_LIDAR and out[1]["tags"]["building:levels"] == "3"  # the storeys stay: the windows count them
    assert elements[0]["tags"].get("height") is None  # the input is not changed


def test_a_row_for_a_building_that_has_moved_is_ignored():
    element = way(1)
    x, y, height = row_for(element, 9.0)
    out, counts = lidar.apply_buildings([element], {"w1": (x + 2.5, y, height)})
    assert counts["given"]["default"] == 1 and out[0]["tags"]["height"] == "9.0"
    out, counts = lidar.apply_buildings([element], {"w1": (x + 3.5, y, height)})
    assert counts["given"]["default"] == 0 and counts["set_aside"] == {"moved": 1} and "height" not in out[0]["tags"]


def test_a_table_of_the_older_form_without_positions_still_applies(tmp_path):
    path = tmp_path / "b.csv"
    path.write_text("\n".join(["id,height,returns", "w1,8.5,40", ""]), encoding="utf-8")
    table = lidar.read_buildings(path)
    assert table == {"w1": (None, None, 8.5)}
    out, counts = lidar.apply_buildings([way(1)], table)
    assert out[0]["tags"]["height"] == "8.5" and counts["given"]["default"] == 1


def test_the_committed_building_table_is_read_by_the_code():
    table = lidar.read_buildings(ROOT / "measured" / lidar.BUILDING_TABLE)
    assert table and all(len(row) == 3 and row[2] > 0 for row in table.values())
    first = next(iter(table.values()))
    assert (first[0] is None) == (first[1] is None)  # either form, never half a position


def test_a_roof_far_from_the_storeys_is_set_aside():
    storeys = {"building:levels": "3"}  # 3 x 3.4 m + 0.6 m of roof = 10.8 m
    low, ok, high = way(1, **storeys), way(2, **storeys), way(3, **storeys)
    table = {"w1": row_for(low, 3.0), "w2": row_for(ok, 14.0), "w3": row_for(high, 40.0)}
    out, counts = lidar.apply_buildings([low, ok, high], table)
    assert [o["tags"].get("height") for o in out] == [None, "14.0", None]
    assert counts["set_aside"] == {"far from its storeys": 2} and counts["given"]["levels"] == 1
    # A guess by type has nothing to be compared with: any measured roof stands.
    guess, counts = lidar.apply_buildings([way(4)], {"w4": row_for(way(4), 40.0)})
    assert guess[0]["tags"]["height"] == "40.0"


def test_a_lidar_height_is_reported_as_its_own_source():
    height, _, source = building_height({"building": "yes", "height": "6.5", "height:source": HEIGHT_FROM_LIDAR})
    assert (height, source) == (6.5, "lidar")


def test_the_lidar_roof_reaches_the_scene_as_a_height():
    element = way(7)
    out, counts = lidar.apply_buildings([element], {"w7": row_for(element, 5.5)})
    scene = classify(out)
    assert sum(counts["given"].values()) == 1 and scene.buildings[0].height == 5.5 and scene.buildings[0].height_source == "lidar"


def test_a_count_of_storeys_taken_from_the_lidar_keeps_its_levels_in_the_scene():
    element = way(7, **{"building:levels": "3"})
    out, _ = lidar.apply_buildings([element], {"w7": row_for(element, 12.5)})
    building = classify(out).buildings[0]
    assert (building.height, building.height_source, building.tags["building:levels"]) == (12.5, "lidar", "3")


# --- the areas ----------------------------------------------------------------------------------------------------


def test_both_areas_list_lidar_and_the_same_sources_beside_the_town():
    areas = tomllib.loads((ROOT / "areas.toml").read_text(encoding="utf-8"))
    pilot, boston = set(areas["pilot"]["extra_sources"]), set(areas["boston"]["extra_sources"])
    assert "lidar" in pilot and "lidar" in boston
    assert pilot == boston - {"brookline"}  # the pilot's tiles must come out the same as the same tiles of boston
    assert set(areas["boston"]["extra_sources"]) <= set(cli.EXTRA_SOURCES)


def test_a_scene_without_the_tables_is_unchanged(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "MEASURED", tmp_path)
    assert lidar.read_trees(tmp_path / lidar.TREE_TABLE) == {} and lidar.read_buildings(tmp_path / lidar.BUILDING_TABLE) == {}


def test_ground_under_a_building_is_filled_from_the_ground_round_it():
    dem = np.full((40, 40), 10.0)
    valid = np.ones((40, 40), bool)
    valid[10:30, 10:30] = False
    dem[~valid] = 0.0
    filled = lidar._fill(dem, valid)
    assert np.allclose(filled, 10.0)


def test_a_tree_cannot_be_taller_than_its_species_grows():
    # A hawthorn (mature 7 m) with a 25 m crown over it: what the lidar sees is the other tree's.
    cloud = stack(ground(-20, -20, 20, 20), crown(0, 0, 25.0, radius=5.0, base=10.0, n=600))
    limit = lidar.tallest(7.0)
    assert limit == pytest.approx(13.2)
    measured, aside = survey_of(cloud, [lidar.Tree("haw", 0.0, 0.0, estimate=6.0, limit=limit)]).trees()
    assert not measured and aside[0].details["reason"].startswith("taller than its species grows")
    assert lidar.tallest(None, 5.0) == pytest.approx(20.5) and lidar.tallest(None, None) is None


def test_a_roof_the_survey_barely_reaches_is_not_given_a_height():
    sparse = np.meshgrid(np.arange(0.5, 40, 4.0), np.arange(0.5, 30, 4.0))  # about 0.06 returns per m2 over a 40 x 30 m roof
    x, y = sparse[0].ravel(), sparse[1].ravel()
    cloud = stack(ground(-10, -10, 50, 40), (x, y, np.full(len(x), 18.0), np.full(len(x), 6)))
    survey = survey_of(cloud, [lidar.Tree("t", -8.0, -8.0)], [lidar.Footprint("w1", box(0, 0, 40, 30))])
    assert survey.buildings()[1][0].details["reason"] == "too few returns"


def test_a_building_whose_roof_is_mostly_not_building_class_and_tall_is_set_aside():
    footprint = box(0, 0, 8, 6)
    slab = np.meshgrid(np.arange(0.2, 8, 0.5), np.arange(0.2, 6, 0.5))
    x, y = slab[0].ravel(), slab[1].ravel()
    tree_over_shed = (x, y, np.full(len(x), 10.0 + 9.0), np.full(len(x), 5))  # vegetation class, 9 m up
    shed = (x, y, np.full(len(x), 10.0 + 3.0), np.full(len(x), 5))  # the same, 3 m up: an unclassified shed is still measured
    tall, low = survey_of(stack(ground(-10, -10, 20, 20), tree_over_shed), [], [lidar.Footprint("t", footprint)]), survey_of(stack(ground(-10, -10, 20, 20), shed), [], [lidar.Footprint("s", footprint)])
    assert tall.buildings()[1][0].details["reason"].startswith("roof not classed as building")
    assert [(r.id, r.height) for r in low.buildings()[0]] == [("s", 3.0)]


def test_read_tile_applies_the_registration_shift_once(tmp_path, monkeypatch):
    import sys
    import types

    from pyproj import Transformer

    from boston_pipeline import world

    class Points:
        x, y, z, classification = np.array([327000.0]), np.array([4690000.0]), np.array([12.0]), np.array([2])

    class Header:
        mins, maxs = (326990.0, 4689990.0, 0.0), (327010.0, 4690010.0, 20.0)

    class Reader:
        header = Header()

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def chunk_iterator(self, size):
            yield Points()

    monkeypatch.setitem(sys.modules, "laspy", types.SimpleNamespace(open=lambda path: Reader()))
    e, n = Transformer.from_crs(lidar.LAS_CRS, world.WORLD_PROJ4, always_xy=True).transform(327000.0, 4690000.0)
    x0, y0 = e - world.ORIGIN_E, n - world.ORIGIN_N
    wide = (x0 - 50, y0 - 50, x0 + 50, y0 + 50)
    (x, y, z, cls), = list(lidar.read_tile(tmp_path / "a.laz", wide))
    assert (x[0] - x0, y[0] - y0) == pytest.approx(lidar.SHIFT, abs=1e-6)
    # The extent is tested against the shifted points: a box that ends just short of the shifted point gets nothing.
    assert not list(lidar.read_tile(tmp_path / "a.laz", (x0 - 50, y0 - 50, x0 + lidar.SHIFT[0] - 0.01, y0 + 50)))


CITY = "City of Boston building roof breaks (2010 survey)"


def surveyed(ident, height, **tags):
    """A scene building whose height is the City's survey."""
    (b,) = classify([way(ident, height=str(height), **{"height:source": CITY}, **tags)]).buildings
    assert b.height_source == "city"
    return b


def test_a_building_rebuilt_since_the_citys_survey_takes_the_lidars_roof():
    grown, razed, same, stepped, yard = (surveyed(i, h) for i, h in ((1, 5.9), (2, 16.7), (3, 10.0), (4, 20.0), (5, 12.0)))
    stepped.tiers = ((stepped.polygon, 20.0), (stepped.polygon, 9.0))  # the survey found two roofs: the lidar's median is the lower one
    storeys = surveyed(6, 10.5, **{"building:levels": "3"})  # three storeys the survey bears out: a lidar roof of 2.9 m is not this building's
    wing = surveyed(7, 12.7)  # a house whose low rear wing is most of its outline: the median is the wing's, the front still stands
    buildings = [grown, razed, same, stepped, yard, storeys, wing]
    table = {
        "w1": (None, None, 45.2), "w2": (None, None, 9.7), "w3": (None, None, 12.4), "w4": (None, None, 9.9), "w5": (None, None, 3.1),
        "w6": (None, None, 2.9), "w7": (None, None, 6.6),
    }
    roofs = lidar.matched(buildings, table)
    tops = {"w1": 46.0, "w2": 10.0, "w3": 12.9, "w4": 20.4, "w6": 3.0, "w7": 11.8}  # w5: no building-class returns
    assert lidar.apply_rebuilt(buildings, roofs, tops) == {"taller": 1, "far from its storeys": 0}  # before the 3D models: taller only
    assert (razed.height, razed.height_source) == (16.7, "city")
    modelled = surveyed(8, 16.6)  # a house the City's 3D model is drawn for: the model bears the survey out against a low reading
    modelled.shells = ("a shell",)
    buildings.append(modelled)
    roofs["w8"], tops["w8"] = 9.7, 10.0
    assert lidar.apply_rebuilt(buildings, roofs, tops, lower=True) == {"lower": 1, "far from its storeys": 1}
    assert (wing.height, wing.height_source) == (12.7, "city") and (modelled.height, modelled.height_source) == (16.6, "city")
    assert (grown.height, grown.height_source, grown.tags["height"], grown.tags["height:source"]) == (45.2, "lidar", "45.2", HEIGHT_FROM_LIDAR)
    assert (razed.height, razed.height_source) == (9.7, "lidar")
    assert (same.height, same.height_source) == (10.0, "city")  # 2.4 m over: within what two surveys differ by
    assert (stepped.height, stepped.height_source) == (20.0, "city") and stepped.tiers  # between its roofs: it only steps
    assert (yard.height, yard.height_source) == (12.0, "city") and (storeys.height, storeys.height_source) == (10.5, "city")


def test_only_a_whole_surveyed_building_is_held_against_the_lidar():
    mapped = classify([way(1, height="6")]).buildings[0]  # a mapper's height may be newer than the lidar
    part = surveyed(2, 6.0)
    part.part = True
    counts = lidar.apply_rebuilt([mapped, part], {"w1": 40.0, "w2": 40.0}, {"w1": 41.0, "w2": 41.0})
    assert lidar.apply_rebuilt([mapped, part], {"w1": 2.0, "w2": 2.0}, {"w1": 2.1, "w2": 2.1}, lower=True)["lower"] == 0
    assert counts["taller"] == 0 and mapped.height == 6.0 and part.height == 6.0


def test_a_row_is_matched_to_a_scenes_building_by_where_it_stands():
    b = surveyed(1, 6.0)
    c = b.polygon.centroid
    assert lidar.matched([b], {"w1": (c.x + 1.0, c.y, 9.0)}) == {"w1": 9.0}
    assert lidar.matched([b], {"w1": (c.x + 5.0, c.y, 9.0)}) == {}  # another building now carries the id
    assert lidar.matched([b], {"w1": (None, None, 9.0), "w7": (0.0, 0.0, 4.0)}) == {"w1": 9.0}


def test_the_tiles_credit_the_usgs_where_an_area_uses_the_lidar():
    from boston_pipeline import tiles

    assert tiles.LIDAR_ATTRIBUTION.startswith(lidar.CREDIT)  # the words the viewer's credit line looks for (web/src/main.ts)
    assert tiles.attribution({"extra_sources": ["city_heights", lidar.KEY]}).endswith(f"; {tiles.LIDAR_ATTRIBUTION}")
    assert lidar.CREDIT not in tiles.attribution({"extra_sources": ["city_heights", "city3d"]})
    for name in ("pilot", "boston"):
        assert lidar.CREDIT in tiles.attribution(cli._areas()[name])
