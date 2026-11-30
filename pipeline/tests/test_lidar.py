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


def way(ident, **tags):
    return {"type": "way", "id": ident, "tags": {"building": "yes", **tags}, "geometry": []}


def test_a_measured_roof_goes_only_to_a_building_with_no_height_of_its_own():
    elements = [way(1), way(2, height="30"), way(3, **{"building:levels": "4"}), way(4, min_height="3"), way(5), {"type": "node", "id": 6, "tags": {}}]
    out, given = lidar.apply_buildings(elements, {"w1": 6.5, "w2": 9.0, "w3": 9.0, "w4": 9.0, "n6": 3.0})
    assert given == 1
    assert out[0]["tags"]["height"] == "6.5" and out[0]["tags"]["height:source"] == HEIGHT_FROM_LIDAR
    assert [o["tags"].get("height") for o in out[1:5]] == ["30", None, None, None]
    assert elements[0]["tags"].get("height") is None  # the input is not changed


def test_a_lidar_height_is_reported_as_its_own_source():
    height, _, source = building_height({"building": "yes", "height": "6.5", "height:source": HEIGHT_FROM_LIDAR})
    assert (height, source) == (6.5, "lidar")


def test_the_lidar_roof_reaches_the_scene_as_a_height():
    element = {"type": "way", "id": 7, "tags": {"building": "yes"}, "geometry": [
        {"lon": -71.0700, "lat": 42.3550}, {"lon": -71.0699, "lat": 42.3550}, {"lon": -71.0699, "lat": 42.3551}, {"lon": -71.0700, "lat": 42.3551}, {"lon": -71.0700, "lat": 42.3550}]}
    out, given = lidar.apply_buildings([element], {"w7": 5.5})
    scene = classify(out)
    assert given == 1 and scene.buildings[0].height == 5.5 and scene.buildings[0].height_source == "lidar"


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
