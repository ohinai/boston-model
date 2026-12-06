"""Which walls have a shop front: the rule (features.assign_shop_fronts), how a wall says so in its UVs (mesh.facade_u) and that
tiles built before the rule, whose UVs are non-negative, keep their meaning."""

import numpy as np
import pytest
from shapely.geometry import LineString, Polygon, box

from boston_pipeline import city3d
from boston_pipeline.features import Building, Point, Scene, Way, assign_shop_fronts, shop_place, shopless
from boston_pipeline.mesh import (
    FACADE_SEEDS,
    SEED_STRIDE,
    SHOP_FRONT,
    SHOP_NONE,
    SHOP_RAISED,
    MeshBuilder,
    add_walls,
    colour_bytes,
    facade_u,
    shop_walls,
)

WALL = colour_bytes("#8a4b3c")


def building(ident, polygon, tags=None, min_height=0.0, part=False, shops=True, part_of=None):
    b = Building(ident, polygon, 12.0, min_height, "height", "#8a4b3c", "#555555", tags or {"building": "yes"}, part=part, shops=shops)
    b.part_of = part_of
    return b


def street(y=-12.0):
    return Way("r1", LineString([(-50, y), (150, y)]), "residential", "road", 7.0, "Main Street")


def scene_of(buildings, places=(), ways=None, outlines=()):
    scene = Scene()
    scene.buildings = list(buildings)
    scene.places = [Point(f"n{i}", x, y, None, None, tags) for i, (x, y, tags) in enumerate(places)]
    scene.ways = [street()] if ways is None else ways
    scene.outlines = list(outlines)
    return scene


def decode(u):
    """(seed, state) of a wall that says whether it has shops, as web/src/facade.ts reads them."""
    whole = np.floor((np.asarray(u) + 0.5) / SEED_STRIDE)
    assert (whole < 0).all()
    code = -whole - 1
    return code % FACADE_SEEDS, code // FACADE_SEEDS


# --- which places are shop fronts -----------------------------------------------------------------------------------------

def test_shops_and_eating_places_are_shop_fronts_and_offices_and_machines_are_not():
    for tags in ({"shop": "clothes"}, {"shop": "vacant"}, {"amenity": "cafe"}, {"amenity": "bank"}, {"amenity": "pub"}, {"tourism": "gallery"}):
        assert shop_place(tags), tags
    for tags in ({"office": "lawyer"}, {"amenity": "atm"}, {"amenity": "bench"}, {"shop": "no"}, {"amenity": "school"}, {"tourism": "hotel"}):
        assert not shop_place(tags), tags


def test_a_place_on_an_upper_floor_or_underground_is_not_a_shop_front():
    assert shop_place({"shop": "books", "level": "0"})
    assert not shop_place({"shop": "books", "level": "2"})
    assert not shop_place({"amenity": "cafe", "location": "underground"})


# --- which wall a place takes -----------------------------------------------------------------------------------------------

def test_a_place_in_a_building_takes_the_wall_on_the_street_not_the_nearest():
    # 30 m deep, a street along its south side. The cafe is mapped nearer the north (back) wall.
    house = building("w1", box(0, 0, 10, 30))
    scene = scene_of([house], [(5, 20, {"amenity": "cafe"})])
    stats = assign_shop_fronts(scene)
    assert stats["placed"] == 1 and len(house.fronts) == 1
    x, y, nx, ny = house.fronts[0]
    assert (round(y), round(ny)) == (0, -1)  # the south wall, facing south


def test_a_place_mapped_on_the_pavement_takes_the_wall_it_stands_in_front_of():
    house = building("w1", box(0, 0, 10, 10))
    scene = scene_of([house], [(5, -3, {"shop": "bakery"})])
    assign_shop_fronts(scene)
    assert len(house.fronts) == 1 and round(house.fronts[0][1]) == 0 and round(house.fronts[0][3]) == -1


def test_a_place_far_from_every_building_finds_no_wall():
    house = building("w1", box(0, 0, 10, 10))
    scene = scene_of([house], [(5, -30, {"shop": "bakery"})])
    stats = assign_shop_fronts(scene)
    assert stats["unplaced"] == 1 and house.fronts == ()


def test_a_building_with_no_place_has_no_fronts():
    house = building("w1", box(0, 0, 10, 10))
    assign_shop_fronts(scene_of([house]))
    assert house.fronts == ()


def test_a_shopless_building_has_none_whatever_is_mapped_in_it():
    church = building("w1", box(0, 0, 10, 10), {"building": "church"}, shops=not shopless({"building": "church"}))
    stats = assign_shop_fronts(scene_of([church], [(5, 5, {"amenity": "cafe"})]))
    assert church.fronts == () and stats["shopless"] == 1 and stats["placed"] == 0


def test_a_building_that_is_a_shop_has_fronts_on_the_walls_that_face_a_street_only():
    shop = building("w1", box(0, 0, 10, 10), {"building": "retail"})
    stats = assign_shop_fronts(scene_of([shop]))
    assert stats["buildings_tagged"] == 1
    assert len(shop.fronts) == 1 and shop.fronts[0][3] == pytest.approx(-1)  # the south wall; the others look at no road within reach


def test_a_building_tagged_as_a_cafe_is_a_shop_too():
    cafe = building("w1", box(0, 0, 10, 10), {"building": "yes", "amenity": "cafe"})
    assign_shop_fronts(scene_of([cafe]))
    assert len(cafe.fronts) == 1


def test_a_building_in_parts_puts_the_shop_on_the_part_that_stands_on_the_ground():
    outline = building("w9", box(0, 0, 20, 10))
    base = building("w1", box(0, 0, 20, 10), part=True, part_of="w9")
    upper = building("w2", box(0, 0, 20, 10), part=True, min_height=9.0, part_of="w9")
    assign_shop_fronts(scene_of([base, upper], [(10, 5, {"shop": "shoes"})], outlines=[outline]))
    assert len(base.fronts) == 1 and upper.fronts == ()


def test_parts_of_an_outline_that_is_a_shop_have_fronts_and_a_shopless_outline_gives_none():
    outline = building("w9", box(0, 0, 20, 10), {"building": "retail"})
    part = building("w1", box(0, 0, 20, 10), part=True, part_of="w9")
    assign_shop_fronts(scene_of([part], outlines=[outline]))
    assert len(part.fronts) == 1
    church = building("w9", box(0, 0, 20, 10), {"building": "church"}, shops=False)
    part = building("w1", box(0, 0, 20, 10), part=True, part_of="w9", shops=False)
    assign_shop_fronts(scene_of([part], [(10, 5, {"shop": "x"})], outlines=[church]))
    assert part.fronts == ()


# --- which wall carries it -----------------------------------------------------------------------------------------------

def test_walls_with_a_front_on_them_are_found_and_the_others_not():
    # A counter-clockwise square; its south wall is the first edge.
    a = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float)
    b = np.roll(a, -1, axis=0)
    flags = shop_walls(a, b, [(5.0, 0.0, 0.0, -1.0)])
    assert flags.tolist() == [True, False, False, False]
    assert not shop_walls(a, b, []).any()
    assert not shop_walls(a, b, [(5.0, 0.0, 0.0, 1.0)]).any()  # facing the other way: the wall of another building


def test_an_extruded_building_says_which_of_its_walls_have_shops_and_none_is_raised():
    builder = MeshBuilder("walls", uvs=True, colours=True)
    add_walls(builder, box(0, 0, 9, 6), 0.0, 7.0, np.zeros(2), WALL, facade=True, fronts=[(4.5, 0.0, 0.0, -1.0)])
    uvs = builder.finish().uvs.reshape(-1, 4, 2)
    states = [int(decode(wall[:, 0])[1][0]) for wall in uvs]
    assert sorted(states) == [SHOP_NONE, SHOP_NONE, SHOP_NONE, SHOP_FRONT]
    assert (uvs[:, :, 0] < 0).all()


def test_a_building_with_no_fronts_still_says_so():
    builder = MeshBuilder("walls", uvs=True, colours=True)
    add_walls(builder, box(0, 0, 9, 6), 0.0, 7.0, np.zeros(2), WALL, facade=True, fronts=())
    states = {int(s) for s in decode(builder.finish().uvs[:, 0])[1]}
    assert states == {SHOP_NONE}


def test_a_shopless_building_and_a_raised_wall_never_have_a_front():
    builder = MeshBuilder("walls", uvs=True, colours=True)
    add_walls(builder, box(0, 0, 9, 6), 0.0, 7.0, np.zeros(2), WALL, facade=True, shops=False, fronts=[(4.5, 0.0, 0.0, -1.0)])
    assert {int(s) for s in decode(builder.finish().uvs[:, 0])[1]} == {SHOP_NONE}
    builder = MeshBuilder("walls", uvs=True, colours=True)
    add_walls(builder, box(0, 0, 9, 6), 10.0, 20.0, np.zeros(2), WALL, facade=True, fronts=[(4.5, 0.0, 0.0, -1.0)])
    assert {int(s) for s in decode(builder.finish().uvs[:, 0])[1]} == {SHOP_RAISED}


def test_the_fronts_are_in_world_metres_and_the_walls_in_the_tiles():
    builder = MeshBuilder("walls", uvs=True, colours=True)
    origin = np.array([1000.0, 2000.0])
    add_walls(builder, box(1000, 2000, 1009, 2006), 0.0, 7.0, origin, WALL, facade=True, fronts=[(1004.5, 2000.0, 0.0, -1.0)])
    states = [int(decode(w[:, 0])[1][0]) for w in builder.finish().uvs.reshape(-1, 4, 2)]
    assert states.count(SHOP_FRONT) == 1


def test_without_fronts_the_uvs_are_what_they_were_so_old_tiles_still_draw():
    builder = MeshBuilder("walls", uvs=True, colours=True)
    add_walls(builder, box(0, 0, 9, 6), 0.0, 7.0, np.zeros(2), WALL, facade=True)
    assert (builder.finish().uvs[:, 0] >= 0).all()
    start, end = facade_u(np.zeros((1, 2)), np.array([9.0]), np.array([3.0]), raised=True, style=1)
    assert start[0] == (FACADE_SEEDS + 8) * SEED_STRIDE and end[0] == start[0] + 3  # raised and a ballpark: as ever


def test_the_whole_part_of_u_gives_the_seed_and_state_back_over_the_whole_wall():
    a = np.array([[0.0, 0.0]])
    for state_shops in (True, False):
        start, end = facade_u(a, np.array([30.0]), np.array([10.0]), shops=np.array([state_shops]))
        seed, state = decode(np.linspace(start[0], end[0], 11))
        assert (state == (SHOP_FRONT if state_shops else SHOP_NONE)).all() and len(set(seed)) == 1 and seed[0] < FACADE_SEEDS
    start, end = facade_u(a, np.array([30.0]), np.array([10.0]), raised=True, shops=np.array([True]))
    assert (decode(np.linspace(start[0], end[0], 11))[1] == SHOP_RAISED).all()  # a raised wall has none, whatever the map says


def test_a_wall_too_short_for_a_bay_stays_blank():
    start, end = facade_u(np.zeros((1, 2)), np.array([1.0]), np.array([0.0]), shops=np.array([True]))
    assert start[0] == 0 and end[0] == 0


# --- the City's model walls ------------------------------------------------------------------------------------------------

def _model_wall(y=0.0, z0=0.0, z1=6.0):
    """A wall 6 m wide along y = `y` facing south (building at larger y), two triangles."""
    return np.array(
        [[[0, y, z0], [6, y, z0], [6, y, z1]], [[0, y, z0], [6, y, z1], [0, y, z1]]], float
    )


def test_a_wall_of_a_model_has_a_front_where_the_map_has_one_to_within_the_models_offset():
    tri, fid = _model_wall(y=1.2), np.array([0, 0])  # the model's wall stands 1.2 m inside the map's outline
    u = city3d._wall_uvs(tri, fid, True, None, fronts=[(3.0, 0.0, 0.0, -1.0)])[:, :, 0]
    assert (decode(u)[1] == SHOP_FRONT).all()
    far = city3d._wall_uvs(tri, fid, True, None, fronts=[(3.0, -6.0, 0.0, -1.0)])[:, :, 0]
    assert (decode(far)[1] == SHOP_NONE).all()


def test_a_model_wall_that_starts_above_the_ground_or_whose_building_is_shopless_has_none():
    raised = city3d._wall_uvs(_model_wall(z0=4.0, z1=10.0), np.array([0, 0]), True, None, fronts=[(3.0, 0.0, 0.0, -1.0)])[:, :, 0]
    assert (decode(raised)[1] == SHOP_RAISED).all()
    nope = city3d._wall_uvs(_model_wall(), np.array([0, 0]), False, None, fronts=[(3.0, 0.0, 0.0, -1.0)])[:, :, 0]
    assert (decode(nope)[1] == SHOP_NONE).all()


def test_model_walls_without_fronts_keep_the_old_numbers():
    u = city3d._wall_uvs(_model_wall(), np.array([0, 0]), True, None)[:, :, 0]
    assert (u >= 0).all()
