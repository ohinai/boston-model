"""Buildings mapped through each other (overlaps.py), offline. The footprints are rectangles in metres."""

import json
import struct

import numpy as np
import pytest
from shapely.geometry import box
from shapely.ops import unary_union

from boston_pipeline import lod
from boston_pipeline.features import Building, Scene
from boston_pipeline.mesh import MeshBuilder
from boston_pipeline.overlaps import carve, pieces_of, plain
from boston_pipeline.tiles import build


def block(ident, shape, top, foot=0.0, **more):
    return Building(ident, shape, top, foot, "height", "#a05a44", "#555555", {"building:part": "yes"}, **more)


def ground(pieces):
    return unary_union([shape for shape, _, _ in pieces])


def test_of_two_blocks_as_tall_the_larger_keeps_all_and_the_other_what_is_beside_it():
    large, small = block("a", box(0, 0, 30, 10), 20), block("b", box(20, 0, 40, 10), 20)
    assert carve([small, large]) == 1
    assert large.pieces is None
    assert [(shape.bounds, foot, top) for shape, foot, top in small.pieces] == [((30, 0, 40, 10), 0, 20)]
    # Together they stand on the ground they stood on, and no two of them on the same ground.
    assert ground(pieces_of(large) + pieces_of(small)).equals(box(0, 0, 40, 10))
    assert ground(pieces_of(large)).intersection(ground(pieces_of(small))).area == pytest.approx(0)


def test_a_podium_under_a_tower_drawn_from_the_ground_is_left_as_a_ring():
    podium, tower = block("podium", box(0, 0, 40, 40), 12), block("tower", box(10, 10, 30, 30), 60)
    carve([podium, tower])
    assert tower.pieces is None
    (ring, foot, top), = podium.pieces
    assert (foot, top) == (0, 12) and ring.area == pytest.approx(1600 - 400) and len(ring.interiors) == 1


def test_a_block_keeps_what_it_has_under_the_foot_of_a_taller_one():
    hall, bridge = block("hall", box(0, 0, 20, 20), 30), block("bridge", box(5, 0, 15, 20), 40, foot=20)
    carve([hall, bridge])
    assert bridge.pieces is None
    by_range = {}
    for shape, foot, top in hall.pieces:
        by_range[(foot, top)] = by_range.get((foot, top), 0) + shape.area
    assert by_range == {(0, 30): pytest.approx(200), (0, 20): pytest.approx(200)}  # beside the bridge, and under it


def test_a_block_wholly_inside_a_taller_one_is_not_drawn():
    inner, outer = block("inner", box(5, 5, 15, 15), 10), block("outer", box(0, 0, 20, 20), 25)
    twin = block("twin", box(0, 0, 20, 20), 25)  # the same block mapped twice: the earlier one stays
    assert carve([outer, inner, twin]) == 2
    assert outer.pieces is None and inner.pieces == () and twin.pieces == ()


def test_blocks_that_stand_on_or_beside_each_other_are_left_alone():
    base, upper, neighbour = block("base", box(0, 0, 10, 10), 10), block("upper", box(0, 0, 10, 10), 20, foot=10), block("next", box(10, 0, 20, 10), 15)
    brushing = block("brushing", box(19.95, 0, 30, 10), 15)  # outlines drawn 5 cm into each other
    assert carve([base, upper, neighbour, brushing]) == 0
    assert all(b.pieces is None for b in (base, upper, neighbour, brushing))


def test_only_blocks_are_cut_and_only_by_blocks():
    stepped = block("stepped", box(0, 0, 20, 20), 30, tiers=((box(0, 0, 20, 20), 30.0),))  # drawn from the survey's roofs, not as one block
    low = block("low", box(10, 0, 30, 20), 10)
    assert not plain(stepped) and plain(low)
    assert carve([stepped, low]) == 0 and low.pieces is None
    low.pieces = ()
    carve([low])  # a second run starts afresh
    assert low.pieces is None


def test_the_far_copy_draws_what_is_left_too():
    large, small = block("a", box(0, 0, 30, 10), 20), block("b", box(20, 0, 40, 10), 20)
    carve([large, small])
    builder = MeshBuilder("lod_land", colours=True)
    lod.add_buildings(builder, [large, small], (0.0, 0.0))
    mesh = builder.finish()
    corners = mesh.positions[mesh.indices.reshape(-1, 3)].astype(np.float64)
    up = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])[:, 1] / 2  # y is up
    assert up[up > 1e-6].sum() == pytest.approx(400, rel=0.02)  # one roof over the 40 m x 10 m, not 300 + 200


TYPES = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def read_layer(path, layer):
    """A tile's layer as (corners of its triangles (n, 3, 3), each triangle's feature); y is up and z is south."""
    raw = path.read_bytes()
    length = struct.unpack_from("<I", raw, 12)[0]
    document, binary = json.loads(raw[20 : 20 + length]), raw[20 + length + 8 :]

    def accessor(index):
        a = document["accessors"][index]
        view = document["bufferViews"][a["bufferView"]]
        dtype, width = TYPES[a["componentType"]], WIDTH[a["type"]]
        assert "byteStride" not in view
        return np.frombuffer(binary, dtype=dtype, count=a["count"] * width, offset=view.get("byteOffset", 0) + a.get("byteOffset", 0)).reshape(a["count"], width)

    primitive = next(mesh for mesh in document["meshes"] if mesh["name"] == layer)["primitives"][0]
    index = accessor(primitive["indices"]).reshape(-1, 3).astype(np.int64)
    feature = accessor(primitive["attributes"]["_FEATURE_ID_0"]).reshape(-1)[index[:, 0]]
    return accessor(primitive["attributes"]["POSITION"]).astype(np.float64)[index], feature


def test_a_tile_has_one_roof_and_one_wall_where_two_blocks_stood_in_each_other(tmp_path):
    scene = Scene()
    scene.buildings.append(block("w1", box(100, 100, 120, 110), 20))
    scene.buildings.append(block("w2", box(110, 100, 130, 110), 20))  # the same height, 10 m into the first
    build(scene, [(0, 0)], tmp_path, {"name": "Test", "places": []}, None)

    roofs, _ = read_layer(tmp_path / "tiles" / "0_0.glb", "building_roofs")
    up = np.cross(roofs[:, 1] - roofs[:, 0], roofs[:, 2] - roofs[:, 0])[:, 1] / 2
    assert up.sum() == pytest.approx(300)  # 30 m x 10 m; drawn as mapped it was 400, with 100 of it twice

    walls, feature = read_layer(tmp_path / "tiles" / "0_0.glb", "building_walls")
    normal = np.cross(walls[:, 1] - walls[:, 0], walls[:, 2] - walls[:, 0]) / 2
    south = normal[:, 2] > 1e-6  # the walls that face south stand in one plane
    assert normal[south, 2].sum() == pytest.approx(30 * 20)  # drawn as mapped: 40 m of wall on 30 m of street
    assert {int(f): round(float(normal[south & (feature == f), 2].sum())) for f in np.unique(feature)} == {0: 400, 1: 200}


# --------------------------------------------------------------------------- surfaces in one plane, once drawn (settle)

from boston_pipeline import world  # noqa: E402
from boston_pipeline.mesh import add_flat, add_walls, colour_bytes  # noqa: E402
from boston_pipeline.overlaps import reach, settle  # noqa: E402

RED, GREY = colour_bytes("#a05a44"), colour_bytes("#555555")


def drawn(*blocks):
    """Blocks (footprint, top, feature) drawn as they are, each whole, into a tile's two builders."""
    walls = MeshBuilder("building_walls", uvs=True, colours=True, features=True)
    roofs = MeshBuilder("building_roofs", colours=True, features=True)
    for shape, top, feature in blocks:
        add_walls(walls, shape, 0.0, top, (0.0, 0.0), RED, feature=feature, facade=True)
        add_flat(roofs, shape, top, (0.0, 0.0), GREY, feature=feature)
    return walls, roofs


def facing(builder, direction):
    """The area of the builder's triangles that face `direction` (east, north, up), by feature."""
    corners, feature = builder.corners()
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]) / 2
    along = normal @ np.asarray(direction, dtype=float)
    return {int(f): round(float(along[(feature == f) & (along > 1e-9)].sum()), 6) for f in np.unique(feature)}


def test_the_later_of_two_buildings_keeps_the_wall_and_the_roof_they_share():
    walls, roofs = drawn((box(0, 0, 30, 10), 20.0, 0), (box(20, 0, 40, 10), 20.0, 1))
    assert facing(walls, (0, -1, 0)) == {0: 600, 1: 400} and facing(roofs, (0, 0, 1)) == {0: 300, 1: 200}  # 10 m of each twice
    assert settle([walls, roofs], [0, 1]) > 0
    assert facing(walls, (0, -1, 0)) == {0: 400, 1: 400}  # 40 m of street, 20 m high, once
    assert facing(walls, (0, 1, 0)) == {0: 400, 1: 400}
    assert facing(roofs, (0, 0, 1)) == {0: 200, 1: 200}
    assert facing(walls, (1, 0, 0)) == {0: 200, 1: 200}  # the walls that cross the other building are nobody else's: left alone
    assert settle([walls, roofs], [0, 1]) == 0  # nothing is left to settle


def test_what_is_left_of_a_cut_wall_keeps_its_windows_where_they_were():
    walls, roofs = drawn((box(0, 0, 30, 10), 20.0, 0), (box(20, 0, 40, 10), 20.0, 1))
    before = walls.finish()
    settle([walls, roofs], [0, 1])
    after = walls.finish()

    def south(mesh):  # the corners of the first building's south wall: x, height, u, v (glTF: y is up, z is south)
        three = mesh.indices.reshape(-1, 3)
        on_it = (mesh.features[three[:, 0]] == 0) & (np.abs(mesh.positions[three][:, :, 2]) < 1e-6).all(axis=1)
        rows = three[on_it].ravel()
        return np.column_stack([mesh.positions[rows, 0], mesh.positions[rows, 1], mesh.uvs[rows]])

    was, now = south(before), south(after)
    assert now[:, 0].max() == pytest.approx(20) and was[:, 0].max() == pytest.approx(30)
    # u runs evenly along the wall and v up it: the new corners at x = 20 carry what the wall had there.
    slope = np.polyfit(was[:, 0], was[:, 2], 1)
    assert np.allclose(now[:, 2], np.polyval(slope, now[:, 0]), atol=1e-4)
    rise = np.polyfit(was[:, 1], was[:, 3], 1)
    assert np.allclose(now[:, 3], np.polyval(rise, now[:, 1]), atol=1e-4)
    assert (after.colours == RED).all() and set(after.features.tolist()) == {0.0, 1.0}


def test_a_building_of_the_next_tile_cuts_and_is_not_cut():
    walls, roofs = drawn((box(0, 0, 30, 10), 20.0, 0))
    next_walls, next_roofs = drawn((box(20, 0, 40, 10), 20.0, 0))
    assert settle([walls, roofs], [7], [next_walls, next_roofs], [3]) == 0  # this tile's building is the later one: it keeps all
    assert facing(walls, (0, -1, 0)) == {0: 600}
    assert settle([walls, roofs], [2], [next_walls, next_roofs], [3]) > 0
    assert facing(walls, (0, -1, 0)) == {0: 400} and facing(roofs, (0, 0, 1)) == {0: 200}
    assert facing(next_walls, (0, -1, 0)) == {0: 400} and facing(next_roofs, (0, 0, 1)) == {0: 200}


def test_surfaces_that_only_meet_or_face_each_other_are_left_alone():
    # Two houses of a row: their party walls lie in one plane and face each other, their fronts meet at a corner.
    walls, roofs = drawn((box(0, 0, 10, 10), 12.0, 0), (box(10, 0, 20, 10), 12.0, 1))
    assert settle([walls, roofs], [0, 1]) == 0
    # A lower roof inside a taller building's outline is in no plane of that building's.
    walls, roofs = drawn((box(0, 0, 10, 10), 12.0, 0), (box(2, 2, 8, 8), 6.0, 1))
    assert settle([walls, roofs], [0, 1]) == 0


def test_recut_keeps_what_the_corners_agree_on_bit_for_bit():
    builder = MeshBuilder("building_walls", uvs=True, colours=True, features=True)
    u = 3 * 256.0 + 0.1  # a whole number carried in u, as a wall's UVs do
    builder.add([[0, 0, 0], [4, 0, 0], [0, 0, 4]], [0, -1, 0], [0, 1, 2], uvs=[[u, 0.0], [u, 0.0], [u, 2.0]], colour=[10, 20, 30, 77], feature=5)
    builder.add([[9, 0, 0], [9, 1, 0], [9, 0, 1]], [1, 0, 0], [0, 1, 2], colour=[1, 2, 3, 255], feature=6)
    half = np.array([[[1, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5]]])  # the corner at the first vertex, half as long
    builder.recut({0: half})
    mesh = builder.finish()
    assert len(mesh.indices) == 6 and sorted(set(mesh.features.tolist())) == [5.0, 6.0]
    cut = mesh.features == 5
    assert (mesh.uvs[cut, 0] == np.float32(u)).all() and sorted(mesh.uvs[cut, 1].tolist()) == [0.0, 0.0, 1.0]
    assert (mesh.colours[cut] == [10, 20, 30, 77]).all()
    assert sorted(mesh.positions[cut, 0].tolist()) == [0.0, 0.0, 2.0]
    builder.recut({0: np.zeros((0, 3, 3))})  # triangles are numbered afresh after a cut: the other building's is first now
    assert builder.finish().features.tolist() == [5.0, 5.0, 5.0]


def test_two_tiles_agree_on_who_keeps_a_wall_they_both_draw(tmp_path):
    # A block in one tile and, later in the data, a stepped building in the next that stands 12 m into it.
    stepped = block("w2", box(250, 100, 290, 120), 30, tiers=((box(250, 100, 270, 120), 20.0), (box(270, 100, 290, 120), 30.0)))
    scene = Scene()
    scene.buildings += [block("w1", box(240, 100, 262, 120), 20), stepped]
    homes = [world.tile_of(b.polygon.representative_point().x, b.polygon.representative_point().y) for b in scene.buildings]
    assert homes == [(0, 0), (1, 0)]
    build(scene, [(0, 0), (1, 0)], tmp_path, {"name": "Test", "places": []}, None)

    def south_and_up(tile, folder=tmp_path):
        out = []
        for layer in ("building_walls", "building_roofs"):
            corners, _ = read_layer(folder / "tiles" / f"{tile}.glb", layer)
            normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]) / 2
            out.append(round(float(normal[normal[:, 2] > 1e-6, 2].sum())) if layer == "building_walls" else round(float(normal[normal[:, 1] > 1e-6, 1].sum())))
        return out

    assert south_and_up("0_0") == [10 * 20, 10 * 20]  # the block's wall and roof, less the 12 m the stepped building stands in
    assert south_and_up("1_0") == [20 * 20 + 20 * 30, 40 * 20]  # the stepped building whole

    # A build of the first tile alone draws nothing of the stepped building: the block keeps all of itself.
    alone = tmp_path / "alone"
    build(scene, [(0, 0)], alone, {"name": "Test", "places": []}, None)
    assert south_and_up("0_0", alone) == [22 * 20, 22 * 20]


def test_a_leaning_wall_and_a_short_one_beside_it_are_in_one_plane():
    # A wall 100 m tall that leans 5 cm over its height, and a wall 10 m tall in the plane of its foot.
    walls = MeshBuilder("building_walls", uvs=True, colours=True, features=True)
    walls.add([[0, 0, 0], [10, 0, 0], [10, 0, 10], [0, 0, 10]], [0, -1, 0], [0, 1, 2, 0, 2, 3], colour=RED, feature=0)
    walls.add([[0, 0, 0], [10, 0, 0], [10, 0.05, 100], [0, 0.05, 100]], [0, -1, 0], [0, 1, 2, 0, 2, 3], colour=RED, feature=1)
    assert settle([walls], [0, 1]) == 2 and set(walls.corners()[1].tolist()) == {1}  # the short wall is all behind the tall one's


def test_reach_takes_in_the_model_a_building_is_drawn_from():
    from boston_pipeline.city3d import Shell

    plain_block = block("a", box(0, 0, 10, 10), 12)
    assert reach(plain_block) == (-3, -3, 13, 13)
    over = np.array([[[0, 0, 0], [25, 0, 0], [25, -8, 9]]], dtype=np.float32)  # a model that stands over the neighbour
    modelled = block("b", box(0, 0, 10, 10), 12, shells=(Shell("m", over, np.zeros(1, np.int32), np.ones(1, bool)),))
    assert reach(modelled) == (-3, -11, 28, 13)
