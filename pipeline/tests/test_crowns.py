"""Crown widths measured from lidar (crowns.py), on small synthetic point clouds. No network, no laspy.

The clouds are made here: a ground plane of class 2 returns, a crown as a dome of class 5 returns, a wall as a slab of class 6.
"""

import numpy as np
import pytest
from shapely.geometry import box

from boston_pipeline import crowns, lidar
from boston_pipeline.features import Point

RNG = np.random.default_rng(11)


def ground(x0, y0, x1, y1, step=0.5):
    xs, ys = np.meshgrid(np.arange(x0, x1, step), np.arange(y0, y1, step))
    return xs.ravel(), ys.ravel(), np.full(xs.size, 10.0), np.full(xs.size, 2)


def dome(cx, cy, radius, top=12.0, base=4.0, n=1200, hollow=0.0):
    """Returns on a dome (class 5): `n` of them in a disc, the highest at the centre. `hollow` drops that share of them (a bare crown)."""
    n = int(n * (1 - hollow))
    r = radius * np.sqrt(RNG.random(n))
    a = RNG.random(n) * 2 * np.pi
    z = 10.0 + base + (top - base) * (1 - (r / radius) ** 2)
    return cx + r * np.cos(a), cy + r * np.sin(a), z, np.full(n, 5)


def wall(x0, y0, x1, y1, height=15.0, n=3000):
    x, y = RNG.uniform(x0, x1, n), RNG.uniform(y0, y1, n)
    return x, y, 10.0 + RNG.uniform(1.0, height, n), np.full(n, 6)


def stack(*clouds):
    return tuple(np.concatenate([c[i] for c in clouds]) for i in range(4))


def canopy_of(cloud, trees, footprints=()):
    canopy = crowns.Canopy(trees, list(footprints))
    canopy.add_ground(*cloud)
    canopy.end_ground()
    canopy.add_surface(*cloud)
    canopy.end_surface()
    return canopy


def only(canopy):
    measured, aside = canopy.crowns()
    return measured, aside


def test_a_lone_crown_is_measured_at_its_width():
    cloud = stack(ground(-30, -30, 30, 30), dome(0, 0, 4.0))
    measured, aside = only(canopy_of(cloud, [crowns.Tree("n1", 0.0, 0.0, 12.0)]))
    assert not aside
    assert measured[0].diameter == pytest.approx(8.0, abs=1.0)
    assert measured[0].free == crowns.SECTORS
    assert measured[0].returns > 500


def test_two_crowns_side_by_side_are_measured_apart_when_clear_and_not_when_one_runs_into_the_other():
    clear = stack(ground(-30, -30, 30, 30), dome(-8, 0, 3.0), dome(8, 0, 3.0))
    trees = [crowns.Tree("a", -8.0, 0.0, 12.0), crowns.Tree("b", 8.0, 0.0, 12.0)]
    measured, aside = only(canopy_of(clear, trees))
    assert not aside and sorted(round(c.diameter) for c in measured) == [6, 6]
    # touching: the free side of each still measures it (the sides facing each other are left out) ...
    touching = stack(ground(-30, -30, 30, 30), dome(-3.2, 0, 3.2), dome(3.2, 0, 3.2))
    trees = [crowns.Tree("a", -3.2, 0.0, 12.0), crowns.Tree("b", 3.2, 0.0, 12.0)]
    measured, aside = only(canopy_of(touching, trees))
    assert len(measured) == 2 and all(c.diameter == pytest.approx(6.4, abs=1.3) and sum(c.clipped) >= 3 for c in measured)
    # ... but a crown with a neighbour on half its edge is not measured: the shared edge cannot be told
    merged = stack(ground(-30, -30, 30, 30), dome(-1.0, 0, 3.2), dome(1.0, 0, 3.2))
    trees = [crowns.Tree("a", -1.0, 0.0, 12.0), crowns.Tree("b", 1.0, 0.0, 12.0)]
    measured, aside = only(canopy_of(merged, trees))
    assert len(aside) == 2 and all("neighbours" in c.reason for c in aside)


def test_a_crown_against_a_wall_is_set_aside_and_the_wall_is_not_a_crown():
    cloud = stack(ground(-30, -30, 30, 30), dome(0, 0, 4.0), wall(4.5, -12, 5.5, 12))
    footprint = lidar.Footprint("b1", box(4.5, -12, 14, 12))
    measured, aside = only(canopy_of(cloud, [crowns.Tree("n1", 0.0, 0.0, 12.0)], [footprint]))
    assert measured[0].diameter == pytest.approx(8.0, abs=1.0) and sum(measured[0].clipped) >= 3  # the wall's side is left out, not taken as crown
    # the same wall classed as vegetation (the contractor did that) is told by the map's outline
    veg_wall = list(wall(4.5, -12, 5.5, 12))
    veg_wall[3] = np.full(len(veg_wall[3]), 5)
    cloud = stack(ground(-30, -30, 30, 30), dome(0, 0, 4.0), tuple(veg_wall))
    measured, aside = only(canopy_of(cloud, [crowns.Tree("n1", 0.0, 0.0, 12.0)], [footprint]))
    assert measured[0].diameter == pytest.approx(8.0, abs=1.0)
    # a crown wedged against walls on more than a third of its edge is not measured
    footprints = [footprint, lidar.Footprint("b2", box(-14, -12, -4.5, 12))]
    cloud = stack(ground(-30, -30, 30, 30), dome(0, 0, 4.0), wall(4.5, -12, 5.5, 12), wall(-5.5, -12, -4.5, 12))
    measured, aside = only(canopy_of(cloud, [crowns.Tree("n1", 0.0, 0.0, 12.0)], footprints))
    assert not measured and "walls" in aside[0].reason


def test_a_sparse_bare_crown_still_measures_to_its_edge():
    cloud = stack(ground(-30, -30, 30, 30), dome(0, 0, 5.0, n=1200, hollow=0.8))
    measured, aside = only(canopy_of(cloud, [crowns.Tree("n1", 0.0, 0.0, 12.0)]))
    assert not aside
    assert measured[0].diameter == pytest.approx(10.0, abs=1.5)


def test_too_few_returns_is_not_a_measurement():
    cloud = stack(ground(-30, -30, 30, 30), dome(0, 0, 4.0, n=15))
    measured, aside = only(canopy_of(cloud, [crowns.Tree("n1", 0.0, 0.0, 12.0)]))
    assert not measured and aside[0].reason == "too few returns"


def test_a_taller_neighbours_crown_is_not_this_trees():
    cloud = stack(ground(-30, -30, 30, 30), dome(0, 0, 3.0, top=8.0), dome(5.5, 0, 4.0, top=16.0))
    trees = [crowns.Tree("small", 0.0, 0.0, 8.0), crowns.Tree("tall", 5.5, 0.0, 16.0, lidar=False)]
    measured, aside = only(canopy_of(cloud, trees))
    # the neighbour's returns are not the small tree's: it is set aside or measured by its free side, never as the pair
    assert not measured or measured[0].diameter < 7.0


def test_a_tree_without_a_lidar_height_is_not_measured():
    cloud = stack(ground(-30, -30, 30, 30), dome(0, 0, 4.0))
    measured, aside = only(canopy_of(cloud, [crowns.Tree("n1", 0.0, 0.0, 12.0, lidar=False)]))
    assert not measured and not aside


def test_the_table_round_trips(tmp_path):
    rows = [crowns.Crown("n9", 3.456, -7.891, 8.04, 321), crowns.Crown("bprd:2", 1.0, 2.0, 5.0, 40)]
    path = tmp_path / "t" / "crown_widths.csv"
    crowns.write(path, rows)
    assert path.read_text().splitlines()[0] == "id,x,y,diameter,returns"
    assert "\r" not in path.read_text()
    assert [line.split(",")[0] for line in path.read_text().splitlines()[1:]] == ["bprd:2", "n9"]  # sorted by id
    assert crowns.read(path) == {"n9": (3.46, -7.89, 8.0), "bprd:2": (1.0, 2.0, 5.0)}
    assert crowns.read(tmp_path / "absent.csv") == {}


def test_apply_matches_by_id_and_position_and_an_existing_crown_wins():
    table = {"a": (10.0, 10.0, 7.3), "b": (0.0, 0.0, 5.0), "c": (5.0, 5.0, 9.0), "d": (1.0, 1.0, 4.0)}
    trees = [
        Point("a", 10.5, 10.0, tags={"height": "11.2"}),  # taken
        Point("b", 5.0, 0.0, tags={"height": "9"}),  # moved 5 m: another tree now
        Point("c", 5.0, 5.0, tags={"height": "12", "diameter_crown": "6.5"}),  # the aerial's wins
        Point("zz", 1.0, 1.0, tags={"height": "9"}),  # no row
        Point("d", 1.0, 1.0, tags={"height": "9", "osm": "n7"}),
    ]
    assert crowns.apply(trees, table, fixed=frozenset({"n7"})) == 1
    assert trees[0].tags == {"height": "11.2", "diameter_crown": "7.3", "diameter_crown:source": crowns.SOURCE}
    assert "diameter_crown" not in trees[1].tags and "diameter_crown" not in trees[3].tags and "diameter_crown" not in trees[4].tags
    assert trees[2].tags == {"height": "12", "diameter_crown": "6.5"}


def test_a_crown_the_trees_height_cannot_bear_out_is_not_taken():
    table = {k: (0.0, 0.0, d) for k, d in {"sapling": 1.1, "under": 7.0, "wide": 9.6, "slim": 3.3, "bare": 6.0, "willow": 8.0}.items()}
    trees = [
        Point("sapling", 0, 0, tags={"height": "5.1", "species": "Acer rubrum"}),  # bare twigs: 1.1 m across at 5 m tall
        Point("under", 0, 0, tags={"height": "3.0", "species": "Quercus palustris"}),  # its neighbour's crown
        Point("wide", 0, 0, tags={"height": "6.7", "species:en": "Crabapple"}),  # an old crabapple is wider than tall
        Point("slim", 0, 0, tags={"height": "11.0", "species": "Tilia cordata"}),
        Point("bare", 0, 0, tags={"species": "Acer rubrum"}),  # no height: the crown would decide how tall it is
        Point("willow", 0, 0, tags={"height": "14.0", "species": "Salix babylonica"}),  # the skirt hangs wider than the bare frame
    ]
    assert crowns.apply(trees, table) == 2
    assert [t.id for t in trees if "diameter_crown" in t.tags] == ["wide", "slim"]
    assert crowns.NARROWEST * 5.1 > 1.1 and crowns.WIDEST * 3.0 < 7.0


def test_seeds_are_the_trees_inside_the_bounds_with_the_measured_height_where_there_is_one():
    trees = [
        Point("a", 1.0, 1.0, tags={"species": "Acer rubrum"}),
        Point("b", 5.0, 5.0, tags={"species": "Picea pungens"}),
        Point("moved", 8.0, 8.0),
        Point("out", 50.0, 0.0),
    ]
    seeds = crowns.seeds(trees, {"a": (1.2, 1.0, 13.4), "moved": (20.0, 20.0, 9.0)}, (0.0, 0.0, 10.0, 10.0))
    assert [s.id for s in seeds] == ["a", "b", "moved"]
    assert seeds[0].height == 13.4 and seeds[0].lidar and not seeds[0].evergreen
    assert not seeds[1].lidar and seeds[1].evergreen and seeds[1].height > 2  # stands at its estimate, shares returns, is not measured
    assert not seeds[2].lidar  # the row is of a tree 17 m away
