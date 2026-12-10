"""What the viewer's facade shader (web/src/facade.ts) reads from the UVs of a building's walls.

`add_walls(facade=True)` keeps u running 0..bays and v running 0..floors, as always, but adds two whole
numbers the shader reads back and the repeating pattern does not notice: a per-wall seed in u and the
number of storeys in v.
"""

import json
import math
import struct

import numpy as np
import pytest
from shapely.geometry import Point, box

from boston_pipeline import city3d
from boston_pipeline.features import ARCADE_BAY, Building, Scene, facade_bay, facade_style
from boston_pipeline.mesh import (
    CURVE_MIN,
    FACADE_SEEDS,
    MAX_STOREYS,
    ARCADE_END,
    SEED_STRIDE,
    SHOP_STYLED,
    STOREY_STRIDE,
    STYLE_ARCADE,
    STYLE_MIRROR,
    MeshBuilder,
    add_wall_edges,
    add_walls,
    arcade_cells,
    colour_bytes,
    facade_seeds,
)
from boston_pipeline.tiles import build


def _walls(polygon, z1=7.0, z0=0.0, facade=True, origin=(0.0, 0.0)):
    builder = MeshBuilder("walls", uvs=True, colours=True)
    add_walls(builder, polygon, z0, z1, np.asarray(origin), colour_bytes("#ffffff"), facade=facade)
    mesh = builder.finish()
    return mesh.uvs.reshape(-1, 4, 2)  # one row per wall: its four corners (bottom start, bottom end, top end, top start)


def _decode(uv):
    """What the shader recovers: (seed, storeys, u along the wall, v up the wall), as in facade.ts.

    The seed is 0..FACADE_SEEDS - 1; a raised wall adds FACADE_SEEDS (the shader subtracts it again and
    keeps it as a flag), which `_raised` reads.
    """
    seed = np.floor((uv[..., 0] + 0.5) / SEED_STRIDE)
    storeys = np.floor(uv[..., 1] / STOREY_STRIDE + 0.004)
    return seed % FACADE_SEEDS, storeys, uv[..., 0] - seed * SEED_STRIDE, uv[..., 1] - storeys * STOREY_STRIDE


def _raised(uv):
    return np.floor((uv[..., 0] + 0.5) / SEED_STRIDE) >= FACADE_SEEDS


def test_without_the_flag_the_uvs_are_plain_facade_cells():
    walls = _walls(box(0, 0, 9, 6), facade=False)
    assert walls[:, :, 0].min() == 0 and walls[:, :, 0].max() == 3  # 9 m is 3 bays
    assert walls[:, :, 1].min() == 0 and walls[:, :, 1].max() == 2  # 7 m is 2 storeys


def test_a_wall_carries_its_seed_and_its_storeys_and_the_pattern_is_unchanged():
    plain = _walls(box(0, 0, 9, 6), facade=False)
    walls = _walls(box(0, 0, 9, 6), facade=True)
    seed, storeys, u, v = _decode(walls)
    assert (storeys == 2).all()  # 7 m tall: two storeys
    assert ((seed >= 0) & (seed < FACADE_SEEDS)).all()
    assert (seed == np.floor(seed)).all()
    assert not _raised(walls).any()  # it starts on the ground
    # Take away the whole numbers and the cells are exactly what they were.
    assert np.allclose(u, plain[:, :, 0]) and np.allclose(v, plain[:, :, 1])
    # And they are whole numbers: the fractional part of u and v is the same with or without them.
    assert np.allclose(np.mod(walls, 1.0), np.mod(plain, 1.0))


def test_the_storey_count_survives_float32_for_the_tallest_wall_and_a_wall_with_no_bays():
    for floors in (1, 2, 17, 60, MAX_STOREYS):
        walls = _walls(box(0, 0, 9, 6), z1=floors * 3.5)
        assert (_decode(walls)[1] == floors).all(), floors
        # the top of the wall is exactly `floors` storeys above its bottom
        assert np.allclose(walls[:, 2, 1] - walls[:, 0, 1], floors)
    # More storeys than the encoding holds: no storey count, and v is the plain count.
    walls = _walls(box(0, 0, 9, 6), z1=(MAX_STOREYS + 5) * 3.5)
    assert (walls[:, 0, 1] == 0).all() and (walls[:, 2, 1] == MAX_STOREYS + 5).all()


def test_a_short_wall_stays_blank_and_has_u_of_exactly_zero():
    # A 1 m wall between two long ones: too short for a bay, and not part of a curve.
    from shapely.geometry import Polygon

    notch = Polygon([(0, 0), (12, 0), (12, 5), (11, 5), (11, 5.4), (0, 5.4)])
    builder = MeshBuilder("walls", uvs=True)
    add_walls(builder, notch, 0.0, 7.0, np.zeros(2), facade=True)
    walls = builder.finish().uvs.reshape(-1, 4, 2)
    blank = (walls[:, :, 0] == 0).all(axis=1)
    assert blank.sum() == 2  # the 0.4 m and the 1.0 m walls
    assert (walls[~blank][:, :, 0] > 0).any()
    # exactly zero: the shader tells a blank wall by u not changing at all
    assert (walls[blank][:, :, 0] == 0.0).all()


def test_the_seed_comes_from_where_a_wall_starts_and_is_the_same_each_time():
    starts = np.array([[0.0, 0.0], [10.0, 3.0], [-4.2, 7.7], [100.0, 100.0]])
    first, second = facade_seeds(starts), facade_seeds(starts.copy())
    assert (first == second).all()
    assert ((first >= 0) & (first < FACADE_SEEDS)).all()
    many = facade_seeds(np.random.default_rng(1).uniform(0, 256, size=(500, 2)))
    assert set(many.tolist()) == set(range(FACADE_SEEDS))  # all of them get used
    # the same wall, built twice, gets the same numbers
    assert np.array_equal(_walls(box(3, 4, 15, 9)), _walls(box(3, 4, 15, 9)))


def test_a_wall_that_starts_above_the_ground_is_marked_raised_and_keeps_its_pattern():
    low = _walls(box(0, 0, 9, 6), z0=0.0, z1=14.0)
    high = _walls(box(0, 0, 9, 6), z0=10.0, z1=24.0)  # the tower on a podium
    assert not _raised(low).any() and _raised(high).all()
    for walls in (low, high):
        seed, storeys, u, v = _decode(walls)
        assert (storeys == 4).all() and u.min() == 0 and u.max() == 3 and v.min() == 0 and v.max() == 4
    assert (_decode(low)[0] == _decode(high)[0]).all()  # the same seed, flagged
    # blank walls stay exactly blank whether or not they are raised
    from shapely.geometry import Polygon

    builder = MeshBuilder("walls", uvs=True)
    add_walls(builder, Polygon([(0, 0), (12, 0), (12, 5), (11, 5), (11, 5.4), (0, 5.4)]), 10.0, 20.0, np.zeros(2), facade=True)
    walls = builder.finish().uvs.reshape(-1, 4, 2)
    assert (walls[(walls[:, :, 0].max(axis=1) == 0)][:, :, 0] == 0).all()


def test_windows_carry_on_round_a_curved_front_made_of_short_facets():
    circle = Point(0, 0).buffer(10.0, quad_segs=16)  # 64 facets of about 1 m
    plain = _walls(circle, facade=False)
    assert (plain[:, :, 0] == 0).all()  # without the flag a curve is blank, as before
    walls = _walls(circle)
    seed, _, u, _ = _decode(walls)
    assert len(walls) == 64
    # u runs on from each facet into the next, so the cells flow round the curve
    for a, b in zip(walls[:-1], walls[1:]):
        assert a[1, 0] == pytest.approx(b[0, 0], abs=1e-4)
    perimeter = 2 * math.pi * 10.0
    assert walls[-1][1, 0] - walls[0][0, 0] == pytest.approx(perimeter / 3.0, rel=0.02)
    assert (seed == seed[0]).all()  # one seed for the whole curve


def test_a_few_short_facets_are_not_a_curve():
    from shapely.geometry import Polygon

    # A corner cut off by a 1 m diagonal: 1 m in all, under CURVE_MIN, so it stays blank.
    chamfered = Polygon([(0, 0), (12, 0), (12, 9.3), (11.3, 10.0), (0, 10)])
    builder = MeshBuilder("walls", uvs=True)
    add_walls(builder, chamfered, 0.0, 7.0, np.zeros(2), facade=True)
    walls = builder.finish().uvs.reshape(-1, 4, 2)
    lengths_blank = (walls[:, :, 0] == 0).all(axis=1)
    assert lengths_blank.sum() == 1
    assert CURVE_MIN > 1.0


def test_a_chimney_a_tank_or_a_bridge_tower_has_plain_walls(tmp_path):
    from boston_pipeline.features import windowless

    assert windowless({"building": "yes", "man_made": "chimney"}) and windowless({"man_made": "tower", "tower:type": "fortification"})
    assert not windowless({"building": "yes"}) and not windowless({"man_made": "bridge"})
    assert not windowless({"man_made": "tower", "building:levels": "9"})  # a tower with storeys is a building
    assert not windowless({"man_made": "tower", "facade:storeys": "4"})
    # A blank wall carries UV (0, 0) throughout, like the wall under a gable.
    builder = MeshBuilder("walls", uvs=True, colours=True)
    add_walls(builder, box(0, 0, 9, 6), 0.0, 14.0, np.zeros(2), colour_bytes("#ffffff"), facade=True, blank=True)
    assert not builder.finish().uvs.any()
    # In a tile: the chimney's walls are blank, the house's beside it are not.
    scene = Scene()
    scene.buildings.append(Building("w1", box(100, 100, 104, 104), 30.0, 0.0, "height", "#9a948a", "#5a5a5c", {"building": "yes", "man_made": "chimney"}))
    scene.buildings.append(Building("w2", box(150, 100, 159, 106), 14.0, 0.0, "height", "#8a4b3c", "#5a5a5c", {"building": "yes"}))
    build(scene, [(0, 0)], tmp_path, {"name": "Test"}, None)
    data = (tmp_path / "tiles" / "0_0.glb").read_bytes()
    json_length, _ = struct.unpack_from("<I4s", data, 12)
    document = json.loads(data[20 : 20 + json_length])
    binary = data[28 + json_length :]
    walls = [m for m in document["meshes"] if m["name"] == "building_walls"][0]["primitives"][0]

    def read(name, kind, width):
        accessor = document["accessors"][walls["attributes"][name]]
        view = document["bufferViews"][accessor["bufferView"]]
        return np.frombuffer(binary, kind, accessor["count"] * width, view["byteOffset"]).reshape(-1, width)

    uv, position = read("TEXCOORD_0", np.float32, 2), read("POSITION", np.float32, 3)
    chimney = position[:, 0] < 120.0
    assert chimney.any() and not uv[chimney].any()
    assert uv[~chimney].any()


def test_the_tile_writes_the_encoded_uvs_for_buildings(tmp_path):
    scene = Scene()
    scene.buildings.append(Building("w1", box(100, 100, 109, 106), 14.0, 0.0, "height", "#8a4b3c", "#5a5a5c", {"building": "yes"}))
    build(scene, [(0, 0)], tmp_path, {"name": "Test"}, None)
    data = (tmp_path / "tiles" / "0_0.glb").read_bytes()
    json_length, _ = struct.unpack_from("<I4s", data, 12)
    document = json.loads(data[20 : 20 + json_length])
    binary = data[28 + json_length :]
    walls = [m for m in document["meshes"] if m["name"] == "building_walls"][0]["primitives"][0]
    accessor = document["accessors"][walls["attributes"]["TEXCOORD_0"]]
    view = document["bufferViews"][accessor["bufferView"]]
    uv = np.frombuffer(binary, np.float32, accessor["count"] * 2, view["byteOffset"]).reshape(-1, 2)
    _, storeys, u, v = _decode(uv)
    assert (storeys == 4).all()  # 14 m: four storeys
    assert u.min() == 0 and u.max() == 3  # the 9 m walls are three bays, the 6 m walls two
    assert v.min() == 0 and v.max() == 4


# --- walls of a style of their own: mirror glass and an arcade --------------------------------------------------------------

def _styled(polygon, style, z1=21.0, bay=None):
    builder = MeshBuilder("walls", uvs=True, colours=True)
    add_walls(builder, polygon, 0.0, z1, np.zeros(2), colour_bytes("#c8c0b0"), facade=True, style=style, bay=bay)
    mesh = builder.finish()
    return mesh.uvs.reshape(-1, 4, 2), mesh.colours.reshape(-1, 4, 4)


def _style_of(uv):
    """(state, style) as web/src/facade.ts reads them from a wall written in the negative form."""
    whole = np.floor((uv[..., 0] + 0.5) / SEED_STRIDE)
    assert (whole < 0).all()
    code = -whole - 1
    return code // FACADE_SEEDS, code % FACADE_SEEDS + STYLE_MIRROR


def test_the_map_says_which_walls_are_mirror_glass_and_a_fix_which_are_an_arcade():
    assert facade_style({"building": "yes", "building:material": "mirror"}) == STYLE_MIRROR
    assert facade_style({"building": "yes", "building:material": "glass"}) == 0  # glass is the curtain wall the colour rule draws
    assert facade_style({"building": "yes", "facade:style": "arcade"}) == STYLE_ARCADE
    assert facade_style({"building": "yes", "facade:style": "arcade", "building:material": "mirror"}) == STYLE_ARCADE  # the project's tag wins
    assert facade_style({"building": "yes", "facade:style": "something else"}) == 0
    assert facade_bay({"building": "yes"}) is None and facade_bay({"building:material": "mirror"}) is None
    assert facade_bay({"facade:style": "arcade"}) == ARCADE_BAY
    assert facade_bay({"facade:style": "arcade", "facade:bay": "4.6"}) == 4.6
    assert facade_bay({"facade:style": "arcade", "facade:bay": "40"}) == ARCADE_BAY  # not a bay: the default


def test_a_wall_of_mirror_glass_says_so_on_every_wall_and_keeps_its_cells():
    from shapely.geometry import Polygon

    notch = Polygon([(0, 0), (12, 0), (12, 5), (11, 5), (11, 5.4), (0, 5.4)])  # with a 0.4 m and a 1 m wall
    plain = _walls(notch, z1=60 * 3.5, facade=False)
    uv, colours = _styled(notch, STYLE_MIRROR, z1=60 * 3.5)
    state, style = _style_of(uv)
    assert (state == SHOP_STYLED).all() and (style == STYLE_MIRROR).all()  # the short walls too: a mirror has no blank wall
    whole = np.floor((uv[..., 0] + 0.5) / SEED_STRIDE)
    assert np.allclose(uv[..., 0] - whole * SEED_STRIDE, plain[..., 0])  # the cells along the wall are what they were
    assert (_decode(uv)[1] == 60).all()  # and the tower's 60 storeys are counted
    # A tower of more storeys than the UVs can count is mirror glass all the same: the style does not depend on the count.
    tall, _ = _styled(notch, STYLE_MIRROR, z1=(MAX_STOREYS + 5) * 3.5)
    assert (_style_of(tall)[1] == STYLE_MIRROR).all() and (tall[:, 0, 1] == 0).all()
    assert (colours[..., 3] == 255).all()  # nothing in the alpha: only an arcade writes there
    assert np.abs(uv[..., 0]).max() < 16 * SEED_STRIDE  # the whole part stays small: u keeps its precision in the shader


def test_an_arcade_has_wide_bays_and_tells_the_shader_how_wide_in_its_alpha():
    uv, colours = _styled(box(0, 0, 52, 26), STYLE_ARCADE, z1=21.0, bay=ARCADE_BAY)
    state, style = _style_of(uv)
    assert (state == SHOP_STYLED).all() and (style == STYLE_ARCADE).all()
    whole = np.floor((uv[..., 0] + 0.5) / SEED_STRIDE)
    along = uv[..., 0] - whole * SEED_STRIDE
    cells = along.max(axis=1) - along.min(axis=1)
    # 52 m is nine arches of about 5.2 m between two plain piers of ARCADE_END bays, 26 m four: not 17 and 9 bays of 3 m.
    assert np.allclose(sorted(cells.tolist()), [4 + 2 * ARCADE_END] * 2 + [9 + 2 * ARCADE_END] * 2) and (along.min(axis=1) == 0).all()
    # Where another wall counts its storeys, an arcade counts its arches and one more: the shader has to know where the last one is.
    assert sorted(_decode(uv)[1][:, 0].tolist()) == [5, 5, 10, 10]
    # The alpha of a wall's colour is the width of one bay over the wall's height, as a byte: 52 m / 10.3 bays / 21 m.
    assert sorted(colours[:, 0, 3].tolist()) == sorted([round(26 / 5.3 / 21 * 255)] * 2 + [round(52 / 10.3 / 21 * 255)] * 2)
    assert (colours[..., :3] == colour_bytes("#c8c0b0")[:3]).all()
    # An ordinary wall, and the far view's copy of any wall (no facade), keep an alpha of 255.
    assert (_styled(box(0, 0, 52, 26), 0)[1][..., 3] == 255).all()
    builder = MeshBuilder("walls", uvs=True, colours=True)
    add_walls(builder, box(0, 0, 52, 26), 0.0, 21.0, np.zeros(2), colour_bytes("#c8c0b0"), style=STYLE_ARCADE, bay=ARCADE_BAY)
    assert (builder.finish().colours[:, 3] == 255).all()


def test_the_walls_of_a_stepped_building_carry_a_style_as_well():
    builder = MeshBuilder("walls", uvs=True, colours=True)
    a, b = np.array([[0.0, 0.0], [26.0, 0.0]]), np.array([[26.0, 0.0], [26.0, 10.4]])
    add_wall_edges(builder, a, b, np.array([0.0, 0.0]), np.array([13.0, 26.0]), np.zeros(2), colour_bytes("#c8c0b0"), style=STYLE_ARCADE, bay=ARCADE_BAY)
    mesh = builder.finish()
    uv, colours = mesh.uvs.reshape(-1, 4, 2), mesh.colours.reshape(-1, 4, 4)
    assert (_style_of(uv)[1] == STYLE_ARCADE).all()
    assert colours[0, 0, 3] == round(26 / 5.3 / 13.0 * 255) and colours[1, 0, 3] == round(10.4 / 2.3 / 26.0 * 255)  # each wall by its own height
    assert _decode(uv)[1][:, 0].tolist() == [5, 2]  # four arches in 26 m, one in 10.4 m


def test_an_arcade_stops_short_of_the_corners_and_a_short_wall_has_no_arch():
    cells, arches = arcade_cells(np.array([70.4, 26.0, 10.4, 9.0, 5.0, 0.8]), 5.2)
    assert arches.tolist() == [12, 4, 1, 0, 0, 0]  # an arch needs its bay and a pier of ARCADE_END bays on either side
    assert np.allclose(cells[:3], arches[:3] + 2 * ARCADE_END)  # u: the piers and the arches between them
    assert np.allclose(cells[3:], np.array([9.0, 5.0, 0.8]) / 5.2)  # a plain wall counts bays of the stated width, so its courses match
    # Such a wall is still an arcade's: it says so, runs in u (so the shader draws its courses and cornice) and counts no arch.
    uv, _ = _styled(box(0, 0, 9, 5), STYLE_ARCADE, bay=5.2)
    assert (_style_of(uv)[1] == STYLE_ARCADE).all() and (_decode(uv)[1] == 1).all() and (uv[:, 1, 0] > uv[:, 0, 0]).all()


def test_a_wall_of_a_model_carries_a_style_and_each_face_its_own_bay():
    def wall(x0, x1, z1):
        return [[[x0, 0, 0], [x1, 0, 0], [x1, 0, z1]], [[x0, 0, 0], [x1, 0, z1], [x0, 0, z1]]]

    tri, fid = np.array(wall(0, 52, 20.8) + wall(52, 62.4, 10.4), float), np.array([0, 0, 1, 1])
    shares = []
    uv = city3d._wall_uvs(tri, fid, True, None, None, STYLE_ARCADE, ARCADE_BAY, shares)
    state, style = _style_of(uv)
    assert (state == SHOP_STYLED).all() and (style == STYLE_ARCADE).all()
    assert np.allclose(shares[0], [52 / 10.3 / 20.8] * 2 + [10.4 / 2.3 / 10.4] * 2)  # nine arches and two piers in 52 m, one arch in 10.4 m
    assert _decode(uv)[1][:, 0].tolist() == [10, 10, 2, 2]  # the arches and one more, where another wall counts storeys
    mirror = city3d._wall_uvs(tri, fid, True, None, [(3.0, 0.0, 0.0, -1.0)], STYLE_MIRROR)  # a shop mapped there changes nothing
    assert (_style_of(mirror)[1] == STYLE_MIRROR).all()
    # Drawn: the walls' colours carry the share in their alpha, the roofs' do not.
    shell = city3d.Shell("M", np.array(wall(0, 52, 20.8) + [[[0, 0, 20.8], [52, 0, 20.8], [52, 30, 20.8]]], np.float32), np.array([0, 0, 1]), np.array([True, False]))
    walls = MeshBuilder("building_walls", uvs=True, colours=True, features=True)
    roofs = MeshBuilder("building_roofs", colours=True, features=True)
    city3d.add_shell(walls, roofs, shell, (0.0, 0.0), colour_bytes("#c8c0b0"), colour_bytes("#555555"), style=STYLE_ARCADE, bay=ARCADE_BAY)
    assert (walls.finish().colours[:, 3] == round(52 / 10.3 / 20.8 * 255)).all() and (roofs.finish().colours[:, 3] == 255).all()


def test_the_tile_draws_a_mirror_tower_and_an_arcade_from_their_tags(tmp_path):
    scene = Scene()
    scene.buildings.append(Building("w1", box(100, 100, 130, 118), 240.0, 0.0, "height", "#ccffff", "#5a5a5c", {"building": "yes", "building:material": "mirror", "facade:storeys": "60"}))
    scene.buildings.append(Building("w2", box(10, 10, 62, 36), 21.0, 0.0, "height", "#c8c0b0", "#5a5a5c", {"building": "yes", "facade:style": "arcade"}))
    build(scene, [(0, 0)], tmp_path, {"name": "Test"}, None)
    data = (tmp_path / "tiles" / "0_0.glb").read_bytes()
    json_length, _ = struct.unpack_from("<I4s", data, 12)
    document = json.loads(data[20 : 20 + json_length])
    binary = data[28 + json_length :]
    walls = [m for m in document["meshes"] if m["name"] == "building_walls"][0]["primitives"][0]

    def read(name, kind, width):
        accessor = document["accessors"][walls["attributes"][name]]
        view = document["bufferViews"][accessor["bufferView"]]
        return np.frombuffer(binary, kind, accessor["count"] * width, view["byteOffset"]).reshape(-1, width)

    uv, position, colour = read("TEXCOORD_0", np.float32, 2), read("POSITION", np.float32, 3), read("COLOR_0", np.uint8, 4)
    tower = position[:, 0] > 90.0
    assert (_style_of(uv[tower])[1] == STYLE_MIRROR).all() and (_decode(uv[tower])[1] == 60).all()  # 4 m a storey, as the fix states
    assert (_style_of(uv[~tower])[1] == STYLE_ARCADE).all()
    assert (colour[tower, 3] == 255).all() and set(colour[~tower, 3].tolist()) == {round(26 / 5.3 / 21 * 255), round(52 / 10.3 / 21 * 255)}


def test_of_an_arcades_walls_only_those_on_the_ground_are_an_arcade():
    # Extruded: the upper part of such a building, on a podium, is an ordinary raised wall with an alpha of 255.
    builder = MeshBuilder("walls", uvs=True, colours=True)
    add_walls(builder, box(0, 0, 52, 26), 12.0, 27.0, np.zeros(2), colour_bytes("#c8c0b0"), facade=True, style=STYLE_ARCADE, bay=ARCADE_BAY)
    mesh = builder.finish()
    assert _raised(mesh.uvs.reshape(-1, 4, 2)).all() and (mesh.colours[:, 3] == 255).all()
    # Stepped: the wall from the ground is the arcade, the wall above the lower roof is not.
    builder = MeshBuilder("walls", uvs=True, colours=True)
    a, b = np.array([[0.0, 0.0], [0.0, 10.0]]), np.array([[26.0, 0.0], [26.0, 10.0]])
    add_wall_edges(builder, a, b, np.array([0.0, 12.0]), np.array([21.0, 27.0]), np.zeros(2), colour_bytes("#c8c0b0"), style=STYLE_ARCADE, bay=ARCADE_BAY)
    mesh = builder.finish()
    uv, alpha = mesh.uvs.reshape(-1, 4, 2), mesh.colours.reshape(-1, 4, 4)[:, 0, 3]
    whole = np.floor((uv[:, 0, 0] + 0.5) / SEED_STRIDE)
    assert sorted(alpha.tolist()) == [round(26 / 5.3 / 21 * 255), 255] and sorted((whole < 0).tolist()) == [False, True]
    # A model: the same, face by face.
    def wall(y, z0, z1):
        return [[[0, y, z0], [26, y, z0], [26, y, z1]], [[0, y, z0], [26, y, z1], [0, y, z1]]]

    shares = []
    uv = city3d._wall_uvs(np.array(wall(0, 0, 21) + wall(10, 12, 27), float), np.array([0, 0, 1, 1]), True, None, None, STYLE_ARCADE, ARCADE_BAY, shares)
    whole = np.floor((uv[:, 0, 0] + 0.5) / SEED_STRIDE)
    assert (whole[:2] < 0).all() and (whole[2:] >= FACADE_SEEDS).all()  # the upper wall: raised, in the old form
    assert np.allclose(shares[0][:2], 26 / 5.3 / 21) and np.isnan(shares[0][2:]).all()
    assert (_decode(uv)[1][2:, 0] == round(15 / 3.5)).all()  # and it counts storeys again, not arches
