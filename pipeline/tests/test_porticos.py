"""A classical portico (porticos.py): the frame from the footprint, the levels from the tags, and what is drawn."""

import math

import numpy as np
import pytest
from shapely.geometry import box

from boston_pipeline import porticos
from boston_pipeline.features import Building, shopless, storey_height
from boston_pipeline.mesh import STOREY_STRIDE, add_walls, colour_bytes
from boston_pipeline.mesh import FACADE_SEEDS, SEED_STRIDE, MeshBuilder


def portico(polygon=None, height=19.1, **tags):
    tags = {"building:part": "yes", "portico": "classical", "portico:base": "2.7", "portico:floor": "9.75", "portico:parapet": "0.9", **tags}
    return Building("fix:state-house#6", polygon or box(0, 0, 29, 6), height, 0.0, "override", "#a3644c", "#8f8f8f", tags, part=True)


def draw(building, against=()):
    walls, roofs = MeshBuilder("building_walls", uvs=True, colours=True, features=True), MeshBuilder("building_roofs", colours=True, features=True)
    porticos.add_portico(walls, roofs, building, np.array([0.0, 0.0]), feature=4, against=against)
    return walls.finish(), roofs.finish()


def enu(mesh):
    p = mesh.positions
    return np.column_stack([p[:, 0], -p[:, 2], p[:, 1]])


def test_the_tag_says_what_is_a_portico():
    assert porticos.is_portico({"portico": "classical"}) and porticos.is_portico({"portico": " Classical "})
    assert not porticos.is_portico({"building:part": "yes"}) and not porticos.is_portico({"portico": "no"})


def test_the_front_is_the_side_the_direction_names_or_the_long_side_away_from_the_building():
    centre, across, out, width, depth = porticos.frame(box(0, 0, 29, 6), 180.0)
    assert out == pytest.approx([0.0, -1.0], abs=1e-6) and (width, depth) == pytest.approx((29.0, 6.0))
    assert centre == pytest.approx([14.5, 3.0])
    assert porticos.frame(box(0, 0, 29, 6), 10.0)[2] == pytest.approx([0.0, 1.0], abs=1e-6)  # the side nearest the bearing
    assert porticos.frame(box(0, 0, 29, 6), 95.0)[2] == pytest.approx([1.0, 0.0], abs=1e-6)  # a short side, if that is what it faces
    behind = box(0, 6, 29, 30)  # the building it stands against, to the north
    assert porticos.frame(box(0, 0, 29, 6), None, [behind])[2] == pytest.approx([0.0, -1.0], abs=1e-6)
    assert porticos.frame(box(0, 0, 29, 6), None, [box(0, -30, 29, 0)])[2] == pytest.approx([0.0, 1.0], abs=1e-6)


def test_the_levels_come_from_the_tags_and_stay_sensible():
    assert porticos.levels(portico()) == pytest.approx((2.7, 9.75, 19.1, 20.0))
    base, floor, roof, parapet = porticos.levels(portico(**{"portico:base": None, "portico:floor": None, "portico:parapet": None}))
    assert (base, floor, roof, parapet) == pytest.approx((0.0, 9.55, 19.1, 19.1))  # no podium, the floor half way up, no parapet
    assert porticos.levels(portico(**{"portico:floor": "18.9"}))[1] == pytest.approx(16.1)  # room for columns under the roof


def test_a_portico_is_an_arcade_under_a_colonnade_not_a_block():
    walls, roofs = draw(portico(direction="180"))
    w, r = enu(walls), enu(roofs)
    assert w[:, 2].min() >= -1e-6 and w[:, 2].max() == pytest.approx(20.0, abs=1e-3)  # the parapet's top
    assert r[:, 2].max() == pytest.approx(19.12, abs=0.01)  # the roof, just over the entablature
    # Columns: shafts between the floor and the entablature, a row along the front and one more down each side.
    soffit = 19.1 - porticos.ENTABLATURE * (19.1 - 9.75)
    radius = (soffit - 9.75) / porticos.COLUMN_SLENDER / 2
    shafts = w[(w[:, 2] > 9.75 + 0.9 * radius + 0.01) & (w[:, 2] < soffit - 2.6 * radius)]
    assert len(shafts) == 0  # a shaft's corners are at its two ends only
    tops = w[np.isclose(w[:, 2], soffit - 2.55 * radius, atol=1e-3)]  # the top ring of each shaft, under its capital
    centres = {(round(float(x), 1), round(float(y), 1)) for x, y in tops[:, :2].reshape(-1, 2)}
    front = sorted({round(float(x) / 0.6) for x, y in tops[:, :2] if y < 1.5})
    assert 11 <= len({round(x / 2.5) for x in np.unique(np.round(tops[tops[:, 1] < 1.5][:, 0], 0))}) <= 13  # about twelve columns along a front of 29 m
    assert tops[:, 1].max() > 2.0  # and some down the sides
    # The arcade: nothing solid in the middle of an opening, brick at a pier.
    low = w[(w[:, 2] > 2.8) & (w[:, 2] < 5.0) & (w[:, 1] < 0.05)]  # the front wall between the podium and the springing
    bay = 29.0 / 7
    xs = np.unique(np.round(low[:, 0], 2))
    for k in range(7):
        middle = (k + 0.5) * bay
        assert not ((xs > middle - 0.3 * bay) & (xs < middle + 0.3 * bay)).any()  # an opening: no corner of the wall inside it
    assert len(walls.indices) // 3 + len(roofs.indices) // 3 < 3000


def test_the_wall_behind_has_windows_on_the_colonnades_level_only_and_no_shop_front():
    walls, _ = draw(portico(direction="180"))
    w = enu(walls)
    u, v = walls.uvs[:, 0], walls.uvs[:, 1]
    lit = u > 0  # facade walls carry a seed in u; everything else is zero
    assert lit.any() and w[lit][:, 2].min() == pytest.approx(9.75, abs=1e-3)  # from the colonnade's floor up
    assert w[lit][:, 1].min() == pytest.approx(6.0, abs=1e-3) and w[lit][:, 1].max() == pytest.approx(6.0, abs=1e-3)  # the back wall
    assert (np.floor(u[lit] / SEED_STRIDE) >= FACADE_SEEDS).all()  # marked as a wall that starts above the ground: no shop front


def test_it_turns_with_its_direction():
    south, _ = draw(portico(direction="180"))
    east, _ = draw(portico(polygon=box(0, 0, 6, 29), direction="90"))
    a, b = enu(south), enu(east)
    assert a[:, 1].min() < 0.0 and a[:, 1].min() > -0.6  # the cornice stands a little proud of the south side
    assert b[:, 0].max() > 6.0 and b[:, 0].max() < 6.6  # and of the east side when it faces east


def test_government_buildings_churches_and_schools_have_no_shops():
    assert shopless({"building": "government"}) and shopless({"building": "yes", "amenity": "place_of_worship"})
    assert shopless({"building": "yes", "government": "legislative"}) and shopless({"building": "school"})
    assert not shopless({"building": "yes"}) and not shopless({"building": "apartments"}) and not shopless({"building": "retail"})


def test_a_storey_is_the_walls_height_over_the_maps_count_where_that_fits():
    assert storey_height({"building:levels": "3"}, 20.0) == pytest.approx(20.0 / 3)  # three tall storeys
    assert storey_height({"building:levels": "5"}, 15.0) == pytest.approx(3.0)
    assert storey_height({"building:levels": "6", "building:min_level": "2"}, 14.0) == pytest.approx(3.5)  # a part that starts on the third floor
    assert storey_height({}, 20.0) is None and storey_height({"building:levels": "x"}, 20.0) is None
    assert storey_height({"building:levels": "1"}, 12.0) is None  # a hall, or a mistake: 12 m is no storey
    assert storey_height({"building:levels": "9"}, 20.0) is None  # nor is 2.2 m
    assert storey_height({"building:levels": "14"}, 100.0) is None  # a tower has no storeys of 7 m: the count is of something else
    assert storey_height({"building:levels": "4"}, 28.0) == pytest.approx(7.0)  # a monumental front may
    assert storey_height({"facade:storeys": "3", "building:levels": "2"}, 20.0) == pytest.approx(20.0 / 3)  # a fix's own count of the rows wins
    assert storey_height({"facade:storeys": "3"}, 20.0) == pytest.approx(20.0 / 3) and storey_height({"facade:storeys": "1"}, 20.0) is None
    assert storey_height({"building:levels": "2", "building:min_level": "2"}, 10.0) is None


def test_walls_show_a_row_of_windows_for_each_storey_the_map_counts():
    def rows(storey):
        walls = MeshBuilder("building_walls", uvs=True, colours=True, features=True)
        add_walls(walls, box(0, 0, 20, 10), 0.0, 20.0, np.array([0.0, 0.0]), colour_bytes("#a05a44"), facade=True, storey=storey)
        v = walls.finish().uvs[:, 1]
        return int(round(float(v.max() - v.min()))), int(v.min() // STOREY_STRIDE)

    assert rows(None) == (6, 6)  # 20 m at 3.5 m a storey
    assert rows(20.0 / 3) == (3, 3)  # the count the map gives: the rows, and the number the shader reads for the cornice
