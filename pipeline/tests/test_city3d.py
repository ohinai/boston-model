"""The City of Boston's 3D building models (city3d.py), offline: synthetic models in world metres, and a tile zip made in memory."""

import csv
import io
import zipfile

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon, box

from boston_pipeline import city3d, world
from boston_pipeline.city3d import FT, Faces, Model, Shell
from boston_pipeline.features import Building, RoofTags, Scene
from boston_pipeline.mesh import STOREY_STRIDE, MeshBuilder, colour_bytes

WALL, ROOF = colour_bytes("#a05a44"), colour_bytes("#555555")
GROUND = 3.0  # metres above the datum, where the synthetic models stand


# ------------------------------------------------------------------------------------------------- synthetic shapes


def quad(a, b, c, d):
    """Two triangles for the corners a, b, c, d, counter-clockwise seen from the side the normal faces."""
    return [[a, b, c], [a, c, d]]


def walls_of(x0, y0, x1, y1, z0, z1):
    """The four outside walls of a box, from z0 to z1, facing outwards."""
    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    out = []
    for (ax, ay), (bx, by) in zip(corners, corners[1:] + corners[:1]):
        out += quad((ax, ay, z0), (bx, by, z0), (bx, by, z1), (ax, ay, z1))
    return out


def flat_roof(x0, y0, x1, y1, z):
    return quad((x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z))


def house(x0=0.0, y0=0.0, width=12.0, depth=10.0, eave=GROUND + 6.0, ridge=GROUND + 10.0, floor=GROUND - 3.0):
    """A gabled house, ridge along x: walls from below the ground to the eaves, two roof slopes, two triangular gable ends."""
    x1, y1, ym = x0 + width, y0 + depth, y0 + depth / 2
    t = walls_of(x0, y0, x1, y1, floor, eave)
    t += quad((x0, y0, eave), (x1, y0, eave), (x1, ym, ridge), (x0, ym, ridge))  # the south slope, facing south and up
    t += quad((x1, y1, eave), (x0, y1, eave), (x0, ym, ridge), (x1, ym, ridge))  # the north slope
    t += [[(x0, y1, eave), (x0, y0, eave), (x0, ym, ridge)], [(x1, y0, eave), (x1, y1, eave), (x1, ym, ridge)]]  # gable ends
    return np.array(t, float)


def podium_and_tower():
    """A 30 x 20 m podium 9 m up with a 12 x 20 m tower to 30 m on its west end."""
    t = walls_of(0, 0, 12, 20, GROUND - 3, GROUND + 30)  # the tower's walls from below the ground
    t += walls_of(12, 0, 30, 20, GROUND - 3, GROUND + 9)  # the rest of the podium's
    t += flat_roof(0, 0, 12, 20, GROUND + 30) + flat_roof(12, 0, 30, 20, GROUND + 9)
    return np.array(t, float)


def as_model(triangles, name="a house", status="Current", lod=1.5, cred="CyberCity 3D", ident="BOS-AAAAA-AAAAA-AAAAA", shift=(0.0, 0.0)):
    triangles = np.array(triangles, float)
    triangles[:, :, 0] += shift[0]
    triangles[:, :, 1] += shift[1]
    found, outline = city3d.faces(triangles)
    return Model(
        ident, name, cred, lod, status, city3d.shape_of(found), found.triangles.astype(np.float32), found.face, found.wall,
        shapely.union_all(outline),
    )


def to_ft(x, y, z):
    """The OBJ text's coordinates (feet from the local origin) of world metres: the inverse of city3d.to_world."""
    return (
        (x - city3d.SHIFT[0] + world.ORIGIN_E) / FT - city3d.LOCAL_FT[0],
        (y - city3d.SHIFT[1] + world.ORIGIN_N) / FT - city3d.LOCAL_FT[1],
        z / FT,
    )


def obj_text(triangles):
    lines = []
    for n, t in enumerate(triangles):
        for corner in t:
            lines.append("v %.5f %.5f %.5f" % to_ft(*corner))
        lines.append(f"f {3 * n + 1}//1 {3 * n + 2}//1 {3 * n + 3}//1")
    return "\n".join(lines)


def areas(found: Faces):
    cross = np.cross(found.triangles[:, 1] - found.triangles[:, 0], found.triangles[:, 2] - found.triangles[:, 0])
    area = np.linalg.norm(cross, axis=1) / 2
    wall = found.wall[found.face]
    return float(area[wall].sum()), float(area[~wall].sum())


# --------------------------------------------------------------------------------------------------------- the files


def test_the_obj_frame_is_the_world_frame_less_a_local_origin():
    x, y = city3d.to_world(0.0, 0.0)
    assert x == pytest.approx(731_100 * 1200 / 3937 - world.ORIGIN_E + city3d.SHIFT[0])
    assert y == pytest.approx(2_902_900 * 1200 / 3937 - world.ORIGIN_N + city3d.SHIFT[1])
    back = to_ft(-300.0, 400.0, 10.0)
    assert tuple(float(v) for v in city3d.to_world(back[0], back[1])) == pytest.approx((-300.0, 400.0))


def test_an_obj_is_read_into_triangles_in_world_metres_and_a_quad_is_fanned():
    text = "\n".join(["v %.4f %.4f %.4f" % to_ft(x, y, z) for x, y, z in ((0, 0, 3), (10, 0, 3), (10, 10, 3), (0, 10, 3))] + ["f 1//1 2//1 3//1 4//1"])
    tri = city3d.parse_obj(text)
    assert tri.shape == (2, 3, 3)
    assert tri[:, :, 2] == pytest.approx(3.0, abs=1e-3)
    assert np.ptp(tri[:, :, 0]) == pytest.approx(10.0, abs=1e-3)


# ------------------------------------------------------------------------------------------------------ flat faces


def test_a_box_is_four_walls_and_a_roof_and_keeps_its_areas():
    box_tri = np.array(walls_of(0, 0, 10, 8, 0, 6) + flat_roof(0, 0, 10, 8, 6), float)
    found, outline = city3d.faces(box_tri)
    wall_area, roof_area = areas(found)
    assert wall_area == pytest.approx(2 * (10 + 8) * 6) and roof_area == pytest.approx(80)
    assert found.wall.sum() == 4 and (~found.wall).sum() == 1
    assert shapely.union_all(outline).area == pytest.approx(80)


def test_walls_face_outwards_and_roofs_up():
    found, _ = city3d.faces(house())
    cross = np.cross(found.triangles[:, 1] - found.triangles[:, 0], found.triangles[:, 2] - found.triangles[:, 0])
    normal = cross / np.linalg.norm(cross, axis=1)[:, None]
    middle = found.triangles.mean(axis=1)
    wall = found.wall[found.face]
    assert (normal[~wall][:, 2] > 0).all()
    assert (np.abs(normal[wall][:, 2]) < 1e-6).all()
    outward = (middle[wall][:, :2] - np.array([6.0, 5.0])) * normal[wall][:, :2]
    assert (outward.sum(axis=1) > 0).all()


def test_coplanar_triangles_are_joined_and_walls_drawn_twice_are_drawn_once():
    one = np.array(walls_of(0, 0, 10, 8, 0, 6) + walls_of(0, 0, 10, 8, 0, 6) + flat_roof(0, 0, 10, 8, 6), float)  # every wall twice
    found, _ = city3d.faces(one)
    assert areas(found)[0] == pytest.approx(2 * (10 + 8) * 6)
    assert found.wall.sum() == 4


def test_a_tower_on_a_podium_gets_a_wall_between_its_roofs():
    found, outline = city3d.faces(podium_and_tower())
    assert city3d.shape_of(found) == "stepped"
    roofs = {round(float(found.triangles[found.face == f][:, :, 2].mean()), 1) for f in range(len(found.wall)) if not found.wall[f]}
    assert roofs == {GROUND + 30, GROUND + 9}
    assert shapely.union_all(outline).area == pytest.approx(30 * 20)


def test_what_is_a_plain_block_a_stepped_roof_and_a_pitched_one():
    assert city3d.shape_of(city3d.faces(np.array(walls_of(0, 0, 10, 8, 0, 6) + flat_roof(0, 0, 10, 8, 6), float))[0]) == "flat"
    assert city3d.shape_of(city3d.faces(house())[0]) == "pitched"
    assert city3d.shape_of(city3d.faces(podium_and_tower())[0]) == "stepped"


def test_a_roof_slope_is_a_plane_through_the_corners():
    found, _ = city3d.faces(house(eave=GROUND + 6, ridge=GROUND + 10))
    roofs = found.triangles[~found.wall[found.face]]
    assert roofs[:, :, 2].min() == pytest.approx(GROUND + 6) and roofs[:, :, 2].max() == pytest.approx(GROUND + 10)


def test_walls_wound_the_wrong_way_round_are_noticed():
    triangles = house()
    found, outline = city3d.faces(triangles)
    assert city3d.inverted_share(found, shapely.union_all(outline)) == pytest.approx(0.0)
    flipped = triangles.copy()
    walls = np.abs(np.cross(flipped[:, 1] - flipped[:, 0], flipped[:, 2] - flipped[:, 0])[:, 2]) < 1e-6
    flipped[walls] = flipped[walls][:, ::-1]
    found, outline = city3d.faces(flipped)
    assert city3d.inverted_share(found, shapely.union_all(outline)) > 0.9


# The City's models stand a kilometre or two from the world's origin, and the reader first told planes apart by their
# distance from it. These shapes stand as far out, where that went wrong.
FAR = 1700.0  # metres along a plane from the point of it nearest the origin


def wall_at(angle, offset, width=16.0, z0=0.0, z1=30.0, along=FAR):
    """A wall in the vertical plane that faces `angle` degrees round from east and passes `offset` metres from the origin,
    `width` wide about the point `along` metres along the plane."""
    n = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
    t = np.array([-n[1], n[0]])
    a, b = offset * n + (along - width / 2) * t, offset * n + (along + width / 2) * t
    return quad((*a, z0), (*b, z0), (*b, z1), (*a, z1))


def slope_at(tilt, offset, along=1500.0):
    """A roof slope 8 x 10 m that falls to the east by `tilt` degrees, in the plane that passes `offset` metres from the origin."""
    n = np.array([np.sin(np.radians(tilt)), 0.0, np.cos(np.radians(tilt))])
    u, v = np.array([np.cos(np.radians(tilt)), 0.0, -np.sin(np.radians(tilt))]), np.array([0.0, 1.0, 0.0])
    p = offset * n + along * u
    return quad(tuple(p - 4 * u - 5 * v), tuple(p + 4 * u - 5 * v), tuple(p + 4 * u + 5 * v), tuple(p - 4 * u + 5 * v))


def planes_of(found: Faces, wall: bool):
    """For each face made, how far its corners stand from the origin along its own normal: (least, most)."""
    out = []
    for f in np.nonzero(found.wall == wall)[0]:
        t = found.triangles[found.face == f].astype(float)
        cross = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        n = cross[np.argmax(np.linalg.norm(cross, axis=1))]
        depth = t.reshape(-1, 3) @ (n / np.linalg.norm(n))
        out.append((float(depth.min()), float(depth.max())))
    return sorted(out)


def test_two_walls_metres_apart_are_two_walls_however_far_from_the_origin_they_stand():
    # A fifth of a degree between them: 6 m apart out here, and each as far from the origin as the other, which is all the
    # first reader compared. It drew them as one wall, half way between the two.
    front, back = wall_at(100.1, 300.02), wall_at(100.3, 300.02)
    assert np.array(front)[:, :, :2].mean(axis=(0, 1)) @ [np.cos(np.radians(100.3)), np.sin(np.radians(100.3))] == pytest.approx(300.02 + 5.93, abs=0.01)
    found, _ = city3d.faces(np.array(front + back, float))
    assert found.wall.sum() == 2 and areas(found)[0] == pytest.approx(2 * 16 * 30)
    assert planes_of(found, True) == [pytest.approx((300.02, 300.02), abs=1e-3)] * 2  # each in its own plane, where it was


def test_a_wall_whose_triangles_are_a_hair_out_of_line_is_one_wall():
    a, b, c, d = wall_at(100.1, 300.02, width=12.0)[0] + wall_at(100.1, 300.02, width=12.0)[1][2:]
    n = np.array([np.cos(np.radians(100.1)), np.sin(np.radians(100.1)), 0.0])
    d = tuple(np.array(d) + 0.02 * n)  # one corner 2 cm out: a tenth of a degree between the two triangles
    found, _ = city3d.faces(np.array(quad(a, b, c, d), float))
    assert found.wall.sum() == 1 and areas(found)[0] == pytest.approx(12 * 30, abs=0.1)
    least, most = planes_of(found, True)[0]
    assert most - least < 1e-3  # flat
    assert found.triangles.reshape(-1, 3).astype(float) @ n == pytest.approx(300.02, abs=0.03)  # and within the hair of where it was


def test_a_wall_that_leans_is_stood_up_where_it_is():
    lean = np.array(wall_at(100.1, 300.02, width=12.0, z1=10.0), float)
    lean[:, :, :2] += (lean[:, :, 2:3] - 5.0) * np.tan(np.radians(3)) * np.array([np.cos(np.radians(100.1)), np.sin(np.radians(100.1))])
    found, _ = city3d.faces(lean)  # each triangle is its own vertical face, at its own middle: nothing joins them, nothing is lost
    assert found.wall.all() and areas(found)[0] == pytest.approx(12 * 10, abs=0.1)
    assert all(abs(least - 300.02) < 0.3 and most - least < 1e-3 for least, most in planes_of(found, True))


def test_two_roof_slopes_one_above_the_other_are_two_roofs_however_far_from_the_origin():
    upper, lower = slope_at(30.0, 889.03), slope_at(30.2, 889.03)  # a fifth of a degree: the lower lies 6 m under the upper
    assert np.array(upper)[:, :, 2].mean() - np.array(lower)[:, :, 2].mean() == pytest.approx(6.1, abs=0.1)
    found, outline = city3d.faces(np.array(upper + lower, float))
    assert (~found.wall).sum() == 2 and areas(found)[1] == pytest.approx(2 * 8 * 10, abs=0.01)
    assert planes_of(found, False) == [pytest.approx((889.03, 889.03), abs=1e-3)] * 2
    assert len(outline) == 2


# -------------------------------------------------------------------------------------------------- below the ground


def test_clip_above_keeps_what_is_above_the_plane_and_cuts_triangles_across_it():
    face = np.arange(3, dtype=np.int32)
    whole = np.array([[[0, 0, 1], [1, 0, 1], [0, 1, 1]], [[0, 0, -2], [1, 0, -2], [0, 1, -1]], [[0, 0, -1], [4, 0, 3], [0, 4, 3]]], float)
    out, kept = city3d.clip_above(whole, face)
    assert (out[:, :, 2] >= -1e-9).all()
    cross = np.cross(out[:, 1] - out[:, 0], out[:, 2] - out[:, 0])
    # the first stays whole (0.5), the second is gone, the third (corners at heights -1, 3, 3; area 8 root 3) loses the 1/16 that is below 0
    assert np.linalg.norm(cross, axis=1).sum() / 2 == pytest.approx(0.5 + 8 * np.sqrt(3) * (15 / 16), rel=1e-6)
    assert set(kept.tolist()) == {0, 2}


def test_a_triangle_with_two_corners_below_keeps_a_small_triangle_at_the_top():
    tri = np.array([[[0, 0, 4], [4, 0, -4], [0, 4, -4]]], float)
    out, _ = city3d.clip_above(tri, np.zeros(1, np.int32))
    assert len(out) == 1 and out[0][:, 2].max() == pytest.approx(4) and out[0][:, 2].min() == pytest.approx(0)
    cross = np.cross(out[0, 1] - out[0, 0], out[0, 2] - out[0, 0])
    assert np.linalg.norm(cross) / 2 == pytest.approx(24 * 0.25, rel=1e-6)  # the whole triangle is 24; the plane cuts the top quarter-scale one


# ---------------------------------------------------------------------------------------------------- tile zips


def model_zip(triangles, meta):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        z.writestr(f"{meta['Model_ID']}.obj", obj_text(triangles))
        z.writestr("materials.mtl", "newmtl m\nKd 1 1 1\n")
        z.writestr(f"{meta['Model_ID']}.json", "[" + str(meta).replace("'", '"') + "]")
    return buffer.getvalue()


def tile_zip(rows):
    """A tile zip: catalog.csv with one row per model and objz/<id>_OBJ.zip for each. `rows` is a list of (meta, triangles)."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        text = io.StringIO()
        columns = ["Model_ID", "StructType", "Status", "Model_Cred", "Model_LOD", "Name", "Centr_X_Ft", "Centr_Y_Ft"]
        writer = csv.DictWriter(text, fieldnames=columns)
        writer.writeheader()
        for meta, triangles in rows:
            x, y, _ = to_ft(*triangles.reshape(-1, 3).mean(axis=0))
            writer.writerow({**{k: meta.get(k, "") for k in columns}, "Centr_X_Ft": x, "Centr_Y_Ft": y})
            z.writestr(f"objz/{meta['Model_ID']}_OBJ.zip", model_zip(triangles, meta))
        z.writestr("catalog.csv", "﻿" + text.getvalue())
    buffer.seek(0)
    return buffer


def meta(ident, status="Current", struct="Building", cred="CyberCity 3D"):
    return {"Model_ID": ident, "StructType": struct, "Status": status, "Model_Cred": cred, "Model_LOD": 1.5, "Name": ident}


def test_a_tile_gives_the_standing_buildings_with_a_roof_worth_drawing():
    plain = np.array(walls_of(0, 0, 10, 8, 0, 6) + flat_roof(0, 0, 10, 8, 6), float) + [100, 100, 0]
    rows = [
        (meta("BOS-HOUSE"), house() + [20, 0, 0]),
        (meta("BOS-GONE", status="History"), house() + [40, 0, 0]),
        (meta("BOS-WALL", struct="Wall"), house() + [60, 0, 0]),
        (meta("BOS-BLOCK", cred="Extruded from 2012 Photogrammetric Footprints and DTM by pbcGIS"), house() + [80, 0, 0]),
        (meta("BOS-PLAIN"), plain),
        (meta("BOS-SHED"), house(width=3, depth=3) + [120, 0, 0]),
        (meta("BOS-FAR"), house() + [5000, 5000, 0]),
    ]
    models, counts = city3d.read_tile(tile_zip(rows), box=(-500.0, -500.0, 500.0, 500.0))
    assert [m.id for m in models] == ["BOS-HOUSE"]
    assert models[0].shape == "pitched" and models[0].footprint.area == pytest.approx(120, rel=1e-3)
    assert counts["not a standing building"] == 2 and counts["extruded"] == 1 and counts["flat"] == 1 and counts["small"] == 1
    assert counts["outside"] == 1 and counts["kept"] == 1 and counts["models"] == 7


def test_models_survive_being_saved_and_loaded(tmp_path):
    models = [as_model(house(), ident="BOS-ONE"), as_model(podium_and_tower(), ident="BOS-TWO", shift=(100.0, 0.0))]
    city3d.save(models, tmp_path / "city3d.npz", release="20260624")
    back, release = city3d.load(tmp_path / "city3d.npz")
    assert release == "20260624" and [m.id for m in back] == ["BOS-ONE", "BOS-TWO"]
    for before, after in zip(models, back):
        assert np.array_equal(before.triangles, after.triangles) and np.array_equal(before.face, after.face)
        assert np.array_equal(before.wall, after.wall)
        assert before.footprint.equals(after.footprint) and (before.shape, before.status) == (after.shape, after.status)


# ------------------------------------------------------------------------------------------------ the map and the terrain


def building(ident, polygon, height=10.0, source="city", **more):
    return Building(ident, polygon, height, more.pop("min_height", 0.0), source, "#a05a44", "#555555", {"building": "yes"}, **more)


def terrain_over(x0, y0, x1, y1, slope=(0.0, 0.0), z=GROUND):
    """A terrain of two triangles over a rectangle, rising by `slope` metres of height per metre east and north from z at the origin."""
    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    c = [(x, y, z + slope[0] * x + slope[1] * y) for x, y in corners]
    return city3d.Terrain(np.array([[c[0], c[1], c[2]], [c[0], c[2], c[3]]], np.float32))


HOUSE = box(0, 0, 12, 10)
FLAT = terrain_over(-30, -30, 60, 40)  # level ground under everything near


def apply(buildings, models, terrain=FLAT):
    scene = Scene(buildings=list(buildings))
    return scene, city3d.apply(scene, models, terrain)


def test_a_model_gives_the_building_under_it_its_shell_standing_on_the_ground():
    b = building("w1", HOUSE, height=8.0)
    _, stats = apply([b], [as_model(house())])
    assert stats["drawn"] == 1 and stats["pitched"] == 1 and len(b.shells) == 1 and b.absorbed_by is None
    shell = b.shells[0]
    assert shell.triangles[:, :, 2].min() == pytest.approx(0.0, abs=1e-5)  # clipped at the ground
    assert shell.triangles[:, :, 2].max() == pytest.approx(10.0, abs=1e-4)  # the ridge stands 7 m above the ground at 3 m... plus the eave 3
    assert b.height == 8.0  # a height the survey gave is kept


def test_a_model_of_a_row_is_shared_among_the_houses_the_map_splits_it_into():
    row = [building(f"w{i}", box(4 * i, 0, 4 * i + 4, 10), height=9.0) for i in range(3)]
    for b, colour in zip(row, ("#a05a44", "#8a4b3c", "#c2b9a8")):
        b.wall_colour = colour
    scene, stats = apply(row, [as_model(house())])
    assert stats["drawn"] == 1 and stats["shared"] == 1 and stats["absorbed"] == 0
    assert all(len(b.shells) == 1 and b.absorbed_by is None for b in row)
    for i, b in enumerate(row):  # each house has the model over its own outline, and nothing of its neighbours'
        x = b.shells[0].triangles[:, :, 0]
        assert x.min() == pytest.approx(4.0 * i, abs=1e-3) and x.max() == pytest.approx(4.0 * i + 4, abs=1e-3)
    assert [b.wall_colour for b in row] == ["#a05a44", "#8a4b3c", "#c2b9a8"]  # and its own colour: houses of a row differ


def test_a_model_with_no_building_of_the_map_under_it_is_not_drawn():
    b = building("w1", box(100, 100, 112, 110))
    _, stats = apply([b], [as_model(house())])
    assert stats["drawn"] == 0 and stats["no building under"] == 1 and not b.shells


def test_a_model_is_not_drawn_where_the_terrain_does_not_reach():
    b = building("w1", HOUSE)
    _, stats = apply([b], [as_model(house())], terrain=terrain_over(900, 900, 910, 910))
    assert stats["no ground"] == 1 and not b.shells
    _, stats = apply([building("w2", HOUSE)], [as_model(house())], terrain=city3d.Terrain(np.zeros((0, 3, 3))))
    assert stats["drawn"] == 0


def test_the_ground_is_the_terrain_at_the_foot_of_the_building_so_a_slope_is_levelled_to_the_middle():
    b = building("w1", HOUSE)
    sloped = terrain_over(-30, -30, 60, 40, slope=(0.1, 0.0))  # 0.1 m up per metre east: 3 m at the origin, 3.6 m at the middle of the house
    _, stats = apply([b], [as_model(house())], terrain=sloped)
    assert stats["drawn"] == 1
    assert b.shells[0].triangles[:, :, 2].max() == pytest.approx(10.0 - 0.6, abs=0.3)  # the ridge, 10 m above the ground at 3 m, less what the ground rose to the middle of the outline (0.6 m)


def test_the_terrain_answers_at_points_and_is_silent_off_the_mesh():
    ground = terrain_over(0, 0, 10, 10, slope=(0.2, 0.1), z=5.0)
    z = ground.at(np.array([0.0, 5.0, 10.0, 20.0]), np.array([0.0, 5.0, 10.0, 5.0]))
    assert z[:3] == pytest.approx([5.0, 6.5, 8.0]) and np.isnan(z[3])
    assert ground.under(box(2, 2, 6, 6)) == pytest.approx(5.0 + 0.2 * 4 + 0.1 * 4, abs=0.1)  # the median of the outline
    assert ground.under(box(100, 100, 110, 110)) is None


def test_a_building_rebuilt_since_the_model_was_made_keeps_its_outline():
    tall = building("w1", HOUSE, height=40.0, source="city")  # the survey says 40 m; the model's roofs are at 6 to 10 m
    _, stats = apply([tall], [as_model(house())])
    assert stats["height disagrees"] == 1 and not tall.shells
    measured = building("w3", HOUSE, height=40.0, source="lidar")  # so does a roof measured from the 2021 lidar (lidar.py)
    _, stats = apply([measured], [as_model(house())])
    assert stats["height disagrees"] == 1 and not measured.shells
    guessed = building("w2", HOUSE, height=40.0, source="default")  # a guess is no reason to doubt the model
    _, stats = apply([guessed], [as_model(house())])
    assert stats["drawn"] == 1 and 6.0 < guessed.height < 10.0  # the middle of the roof (6 m at the eaves, 10 m at the ridge), not the guess


def test_two_models_of_one_building_are_drawn_once_and_the_newer_status_wins():
    b = building("w1", HOUSE, height=8.0)
    current, newer = as_model(house(), ident="BOS-OLD", status="Current"), as_model(house(), ident="BOS-NEW", status="Complete")
    _, stats = apply([b], [current, newer])
    assert stats["drawn"] == 1 and stats["duplicate"] == 1 and [s.model for s in b.shells] == ["BOS-NEW"]


def test_buildings_the_pipeline_draws_by_hand_keep_their_own_shape():
    kept = [
        building("w1", HOUSE, roof=RoofTags("gabled")),
        building("w2", HOUSE, source="override"),
        building("w3", HOUSE, min_height=4.0),
    ]
    pavilion = building("w4", HOUSE)
    pavilion.tags = {"building": "roof", "roof:shape": "hip"}
    for b in kept + [pavilion]:
        _, stats = apply([b], [as_model(house())])
        assert stats["drawn"] == 0 and not b.shells and b.absorbed_by is None


def test_a_wing_the_model_does_not_cover_stays_a_block_and_slivers_do_not():
    wide = building("w1", box(0, 0, 12, 30), height=9.0)  # the map's building is three times the model
    _, stats = apply([wide], [as_model(house())])
    assert stats["drawn"] == 0 and stats["outline not covered"] == 1 and wide.remainder is None  # the model covers a third: not drawn
    near = building("w2", box(-0.4, -0.4, 12.4, 10.4), height=9.0)  # a little bigger all round: a sliver, not a wing
    apply([near], [as_model(house())])
    assert near.shells and near.remainder is None
    wing = building("w3", box(0, 0, 22, 10), height=9.0)  # the model covers 120 of its 220 m²; a 10 x 10 m wing is left
    _, stats = apply([wing], [as_model(house())])
    assert stats["drawn"] == 1 and stats["remainders"] == 1 and wing.remainder is not None
    assert wing.remainder.area == pytest.approx(100.0, rel=0.02) and wing.remainder.bounds[0] == pytest.approx(12.0, abs=0.1)


# ------------------------------------------------------------------------------------------------------ the mesh


def drawn(shell):
    walls = MeshBuilder("building_walls", uvs=True, colours=True, features=True)
    roofs = MeshBuilder("building_roofs", colours=True, features=True)
    city3d.add_shell(walls, roofs, shell, (0.0, 0.0), WALL, ROOF, feature=7)
    return walls.finish(), roofs.finish()


def shell_of(triangles):
    model = as_model(triangles)
    out = model.triangles.astype(np.float64)
    out[:, :, 2] -= GROUND
    tri, face = city3d.clip_above(out, model.face)
    return Shell(model.id, tri.astype(np.float32), face, model.wall)


def test_a_shell_is_drawn_as_roofs_and_facade_walls_marked_with_its_building():
    walls, roofs = drawn(shell_of(house()))
    assert set(walls.features.tolist()) == {7} and set(roofs.features.tolist()) == {7}
    assert walls.uvs is not None and walls.colours is not None and roofs.uvs is None
    # y is up in the mesh: the walls reach the eaves at 6 m and the gable ends the ridge at 10 m; the roofs start at the eaves
    assert walls.positions[:, 1].min() == pytest.approx(0.0, abs=1e-5) and walls.positions[:, 1].max() == pytest.approx(10.0, abs=1e-4)
    assert roofs.positions[:, 1].min() == pytest.approx(6.0, abs=1e-4)
    assert (roofs.normals[:, 1] > 0).all()


def test_a_wall_is_a_facade_counted_in_bays_and_storeys_over_the_whole_face():
    walls, _ = drawn(shell_of(np.array(walls_of(0, 0, 12, 10, GROUND - 3, GROUND + 9) + flat_roof(0, 0, 12, 10, GROUND + 9), float)))
    u, v = walls.uvs[:, 0], walls.uvs[:, 1]
    storeys = np.round(9.0 / 3.5)  # 3 storeys on every wall
    stride = STOREY_STRIDE
    assert (np.floor(v / stride) == storeys).all() and v.min() == pytest.approx(storeys * stride) and v.max() == pytest.approx(storeys * stride + storeys)
    seed, along = np.floor(u / 256), u % 256
    assert set(seed.tolist()) <= {0.0, 1.0, 2.0, 3.0}  # a seed from 0 to 3: a wall on the ground
    assert along.min() == pytest.approx(0.0) and along.max() == pytest.approx(4.0)  # the 12 m walls hold 4 bays of 3 m, the 10 m ones 3


def test_a_wall_that_starts_above_the_ground_is_marked_as_the_upper_part_of_a_building():
    block = walls_of(0, 0, 20, 14, GROUND - 3, GROUND + 6) + flat_roof(0, 0, 20, 14, GROUND + 6)
    penthouse = walls_of(6, 4, 14, 10, GROUND + 6, GROUND + 9) + flat_roof(6, 4, 14, 10, GROUND + 9)  # stands on the roof
    walls, _ = drawn(shell_of(np.array(block + penthouse, float)))
    seeds = np.floor(walls.uvs[:, 0] / 256)
    height = walls.positions[:, 1]
    raised = seeds >= 4
    assert raised.any() and not raised.all()
    assert height[raised].min() >= 6.0 - 1e-5  # only the penthouse's walls, which start at the roof, carry the raised seeds
    assert height[~raised].min() == pytest.approx(0.0, abs=1e-5)


# ------------------------------------------------------------------------------------------------------- download


def test_the_city_tiles_are_found_from_the_state_plane_grid():
    assert city3d.tile_ids((-1.0, -1.0, 1.0, 1.0)) == ["BOS_H_4"]  # the world's origin is on Beacon Hill, in the H column, row 4
    # Tile H_4 runs 1,524 m east and 1,524 m south (row 5 is the next one down); a rectangle across both edges touches four.
    x0 = (city3d.GRID[0] + 7 * 5000.0) * FT - world.ORIGIN_E  # H's west edge, world metres
    y_edge = (city3d.GRID[1] - 4 * 5000.0) * FT - world.ORIGIN_N  # the line between rows 4 and 5
    assert y_edge < 0 < y_edge + 1524.0  # the origin is in row 4, above its southern edge
    assert city3d.tile_ids((x0 - 10, y_edge - 10, x0 + 10, y_edge + 10)) == ["BOS_G_4", "BOS_H_4", "BOS_G_5", "BOS_H_5"]
    assert city3d.tile_ids((-1e7, -1e7, -9e6, -9e6)) == []  # off the grid


def test_the_newest_release_is_read_from_the_download_map_and_falls_back_to_the_known_one(monkeypatch):
    class Reply:
        def __init__(self, text):
            self.text = text

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return self.text.encode()

    monkeypatch.setattr(city3d, "_open", lambda url: Reply('{"layers": ["Bos3D_TileGrid_PopUps_20251204", "Bos3D_TileGrid_PopUps_20270105"]}'))
    assert city3d.newest_release() == "20270105"
    monkeypatch.setattr(city3d, "_open", lambda url: Reply("{}"))
    assert city3d.newest_release() == city3d.RELEASE

    def unreachable(url):
        raise OSError("offline")

    monkeypatch.setattr(city3d, "_open", unreachable)
    assert city3d.newest_release() == city3d.RELEASE


def terrain_zip(x0, y0, x1, y1, z=GROUND):
    """A terrain tile: one OBJ of two triangles over the rectangle (world metres), with a texture beside it, as the city's are."""
    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    lines = ["v %.4f %.4f %.4f" % to_ft(x, y, z) for x, y in corners] + ["f 1/1 2/2 3/3", "f 1/1 3/3 4/4"]
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zipped:
        zipped.writestr("BOS_X_1_TerrainMesh_2011.obj", "\n".join(lines))
        zipped.writestr("materials_textures/BOS_X_1_Groundplan_2011.JPG", b"not a picture")
    return buffer.getvalue()


def test_a_terrain_tile_gives_the_triangles_that_touch_the_area():
    mesh = city3d.read_terrain_tile(io.BytesIO(terrain_zip(-500, -500, 500, 500)), (-50.0, -50.0, 50.0, 50.0))
    assert mesh.shape == (2, 3, 3) and mesh[:, :, 2] == pytest.approx(GROUND, abs=1e-3)
    assert len(city3d.read_terrain_tile(io.BytesIO(terrain_zip(-500, -500, -400, -400)), (-50.0, -50.0, 50.0, 50.0))) == 0


def test_fetch_downloads_the_tiles_of_an_area_once_and_keeps_the_models_inside_it(tmp_path, monkeypatch):
    here = house() + [20, 20, 0]
    far = house() + [900, 900, 0]  # in the tile but outside the area and its margin
    rows = [(meta("BOS-HERE"), here), (meta("BOS-FAR"), far)]
    asked = []

    def fake_download(url, dest):
        asked.append(url)
        if "BOS_H_5" in url:
            return False  # a tile the city does not have
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(terrain_zip(-300, -300, 500, 500) if "Terrain" in url else tile_zip(rows).getvalue())
        return True

    monkeypatch.setattr(city3d, "_download", fake_download)
    monkeypatch.setattr(city3d, "newest_release", lambda: "20270105")
    lon, lat = world.to_lonlat(np.array([-100.0, 300.0]), np.array([-100.0, 300.0]))
    bbox = (float(lon[0]), float(lat[0]), float(lon[1]), float(lat[1]))
    path = city3d.fetch(bbox, tmp_path, "test")
    assert path == tmp_path / "test.npz" and (tmp_path / "tiles" / "BOS_H_4_20270105.zip").exists()
    assert any("TerrainMesh" in url for url in asked) and all("20270105" in url for url in asked if "TerrainMesh" not in url)
    models, release = city3d.load(path)
    assert [m.id for m in models] == ["BOS-HERE"] and release == "20270105"
    assert city3d.load_terrain(path).under(box(0, 0, 10, 10)) == pytest.approx(GROUND, abs=1e-2)
    before = len(asked)
    assert city3d.fetch(bbox, tmp_path, "test") == path and len(asked) == before  # cached: nothing is downloaded again
    city3d.fetch(bbox, tmp_path, "test", force=True)
    assert len(asked) > before


# ------------------------------------------------------------------------------------------------- what is reported


def test_inspect_says_which_model_draws_a_building_and_which_buildings_it_covers():
    from boston_pipeline import lookup

    row = [building(f"w{i}", box(4 * i, 0, 4 * i + 4, 10), height=9.0) for i in range(3)]
    scene, _ = apply(row, [as_model(house(), ident="BOS-HOUSE")])
    owner = next(b for b in row if b.shells)
    report = lookup.inspect(scene, owner.polygon.centroid.x, owner.polygon.centroid.y, radius=1.0)
    entry = next(e for e in report["here"] if e["id"] == owner.id)
    assert entry["models"] == ["BOS-HOUSE"] and "city's 3D model BOS-HOUSE" in lookup.format_report(report, 1.0)
    for house_ in row:  # every house of the row is drawn from its share of the same model
        here = lookup.inspect(scene, house_.polygon.centroid.x, house_.polygon.centroid.y, radius=1.0)["here"][0]
        assert here["id"] == house_.id and here["models"] == ["BOS-HOUSE"] and "absorbed_by" not in here
    # A building the model covers but gives no face to is still reported as part of the other's model.
    row[2].shells, row[2].absorbed_by = (), row[0].id
    covered = lookup.inspect(scene, row[2].polygon.centroid.x, row[2].polygon.centroid.y, radius=1.0)
    assert covered["here"][0]["absorbed_by"] == row[0].id
    assert f"part of the city's 3D model of {row[0].id}" in lookup.format_report(covered, 1.0)


def test_the_credit_names_the_city_models_where_an_area_uses_them():
    from boston_pipeline import cli, tiles

    assert tiles.CITY3D_ATTRIBUTION in tiles.attribution({"extra_sources": ["city_heights", "city3d"]})
    assert tiles.CITY3D_ATTRIBUTION not in tiles.attribution({"extra_sources": ["city_heights"]})
    assert cli._extra_sources({"extra_sources": ["city3d"]}) == ["city3d"]


# ------------------------------------------------------------------------------- one model, several parts of the map


def part(ident, polygon, outline="w100", source="levels", tags=None, **more):
    """A part of the mapped building `outline`, as features.classify leaves one."""
    b = Building(ident, polygon, more.pop("height", 10.0), more.pop("min_height", 0.0), source, more.pop("wall", "#a05a44"), more.pop("roof_colour", "#555555"), {"building:part": "yes", **(tags or {})}, part=True, **more)
    b.part_of = outline
    return b


def roof_area(shell):
    t = shell.triangles[~shell.wall[shell.face]].astype(float)
    e, f = t[:, 1, :2] - t[:, 0, :2], t[:, 2, :2] - t[:, 0, :2]
    return float(np.abs(e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0]).sum() / 2)  # in plan


def wall_area(shell):
    t = shell.triangles[shell.wall[shell.face]].astype(float)
    return float(np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum() / 2)


def test_a_model_of_a_building_mapped_in_parts_is_shared_out_among_the_parts():
    tower, podium = part("w1", box(0, 0, 12, 20), tags={"building:colour": "#223344"}, wall="#223344"), part("w2", box(12, 0, 30, 20))
    scene, stats = apply([tower, podium], [as_model(podium_and_tower())])
    assert stats["drawn"] == 1 and stats["shared"] == 1 and stats["absorbed"] == 0
    assert len(tower.shells) == 1 and len(podium.shells) == 1 and tower.absorbed_by is None and podium.absorbed_by is None
    assert roof_area(tower.shells[0]) == pytest.approx(12 * 20, rel=0.01) and roof_area(podium.shells[0]) == pytest.approx(18 * 20, rel=0.01)
    assert tower.shells[0].triangles[:, :, 2].max() == pytest.approx(30.0, abs=1e-3) and podium.shells[0].triangles[:, :, 2].max() == pytest.approx(9.0, abs=1e-3)
    # The tower's walls are the tower's all the way down, the podium's the podium's: 3 outer walls each, and the tower's east wall above the podium.
    assert wall_area(tower.shells[0]) == pytest.approx((12 + 20 + 12 + 20) * 30, rel=0.02)
    assert wall_area(podium.shells[0]) == pytest.approx((18 + 20 + 18 + 20) * 9, rel=0.02)
    assert tower.height == pytest.approx(30.0) and podium.height == pytest.approx(9.0)  # each part's own roof, for the far view
    assert tower.wall_colour == "#223344"  # a colour the map states for a part is the part's


def test_a_wall_and_a_roof_that_span_two_parts_are_cut_where_the_parts_meet():
    west, east = part("w1", box(0, 0, 5, 10)), part("w2", box(5, 0, 12, 10))
    scene, stats = apply([west, east], [as_model(house())])  # one gabled house, its ridge along x, over both
    assert stats["shared"] == 1
    for b, width in ((west, 5.0), (east, 7.0)):
        shell = b.shells[0]
        x = shell.triangles[:, :, 0]
        assert x.min() == pytest.approx(b.polygon.bounds[0], abs=1e-3) and x.max() == pytest.approx(b.polygon.bounds[2], abs=1e-3)
        assert roof_area(shell) == pytest.approx(width * 10, rel=0.01)  # in plan: the two slopes over this part
        assert wall_area(shell) == pytest.approx(2 * width * 6 + 10 * 6 + 10 * 4 / 2, rel=0.02)  # two long walls, an end wall and its gable
    whole = building("w9", HOUSE, height=8.0)
    apply([whole], [as_model(house())])
    assert roof_area(west.shells[0]) + roof_area(east.shells[0]) == pytest.approx(roof_area(whole.shells[0]), rel=0.001)  # nothing lost


def test_a_part_with_no_stated_colour_takes_the_colours_of_the_part_the_model_belongs_to():
    big = part("w1", box(12, 0, 30, 20), wall="#aa5544", roof_colour="#333333")
    guessed = part("w2", box(0, 0, 6, 20), wall="#00ff00", roof_colour="#00ff00")
    assessed = part("w3", box(6, 0, 12, 20), wall="#0000ff", tags={"building:material": "glass", "building:material:source": "City of Boston property assessment (FY2026)", "roof:colour": "teal"}, roof_colour="#5d9a85")
    apply([big, guessed, assessed], [as_model(podium_and_tower())])
    assert (guessed.wall_colour, guessed.roof_colour) == ("#aa5544", "#333333")  # a guess gives way: no patchwork
    assert assessed.wall_colour == "#aa5544" and assessed.roof_colour == "#5d9a85"  # the assessment's material is no mapper's tag; the roof colour is


def test_only_the_parts_of_one_mapped_building_take_its_colours():
    mixed = [part("w1", box(12, 0, 30, 20), wall="#aa5544"), part("w2", box(0, 0, 12, 20), outline="w200", wall="#00ff00")]  # parts of two different buildings
    _, stats = apply(mixed, [as_model(podium_and_tower())])
    assert stats["shared"] == 1 and stats["absorbed"] == 0 and all(b.shells for b in mixed)
    assert mixed[1].wall_colour == "#00ff00"  # another building's part keeps its own, stated or not
    whole = [building("w1", box(12, 0, 30, 20)), building("w2", box(0, 0, 12, 20))]
    whole[1].wall_colour = "#00ff00"
    apply(whole, [as_model(podium_and_tower())])
    assert whole[1].wall_colour == "#00ff00"


def test_a_building_the_model_gives_no_face_is_marked_absorbed():
    big = building("w1", box(0, 0, 12, 10), height=8.0)
    speck = building("w2", box(5.0, 4.0, 5.6, 4.4), height=8.0)  # 0.24 m2: under the smallest piece worth drawing... a kiosk inside the house
    speck.polygon = box(5.0, 4.0, 6.5, 5.5)  # 2.25 m2, wholly under the model
    _, stats = apply([big, speck], [as_model(house())])
    assert big.shells and (speck.shells or speck.absorbed_by == "w1")


def test_a_part_a_fix_describes_stands_in_place_of_the_model_there():
    base = part("w1", box(0, 0, 30, 20))
    # A fix describes the tower from the ground: the model's tower is cut away, walls and roof.
    fixed = part("fix:a#0", box(0, 0, 12, 20), source="override", height=31.0)
    _, stats = apply([base, fixed], [as_model(podium_and_tower())])
    assert stats["shared"] == 1 and not fixed.shells
    x = base.shells[0].triangles[:, :, 0]
    assert x.min() == pytest.approx(12.0, abs=1e-3) and base.shells[0].triangles[:, :, 2].max() == pytest.approx(9.0, abs=1e-3)
    # A fix describes only what stands above 20 m (a lantern on the tower): the tower below it is the model's.
    base = part("w1", box(0, 0, 30, 20))
    raised = part("fix:a#1", box(0, 0, 12, 20), source="override", height=31.0, min_height=20.0)
    apply([base, raised], [as_model(podium_and_tower())])
    assert wall_area(base.shells[0]) == pytest.approx((12 + 20 + 12 + 20) * 30 + (18 + 20 + 18 + 20) * 9, rel=0.02)  # every wall stays: each starts at the ground
    assert roof_area(base.shells[0]) == pytest.approx(18 * 20, rel=0.01)  # its roof, at 30 m, is the fix's to draw


def test_what_the_model_has_above_a_ground_part_a_fix_describes_stays():
    # A fix describes the foot of the tower, to 9 m (a portico under a pediment): the tower's walls go up to 9 m and stay above.
    base = part("w1", box(0, 0, 30, 20))
    low = part("fix:a#2", box(0, 0, 12, 20), source="override", height=9.0)
    apply([base, low], [as_model(podium_and_tower())])
    shell = base.shells[0]
    assert roof_area(shell) == pytest.approx(30 * 20, rel=0.01)  # the tower's roof at 30 m starts above the part's 9 m: it stays, with the podium's
    assert wall_area(shell) == pytest.approx((12 + 20 + 12 + 20) * 21 + (18 + 20 + 18 + 20) * 9, rel=0.02)  # the tower's walls from 9 m up, and the podium's
    tower_walls = shell.triangles[shell.wall[shell.face] & (shell.triangles[:, :, 0].max(axis=1) <= 12.0 + 1e-3) & (shell.triangles[:, :, 0].min(axis=1) < 12.0 - 1e-3)]
    assert tower_walls[:, :, 2].min() == pytest.approx(9.0, abs=1e-3)


def test_a_fix_can_state_the_ground_a_model_stands_on():
    b = building("w1", HOUSE, height=8.0, source="levels")
    b.tags = {"building": "yes", city3d.GROUND_TAG: str(GROUND + 2.0)}
    apply([b], [as_model(house())])
    assert b.shells[0].triangles[:, :, 2].max() == pytest.approx(8.0, abs=1e-3)  # the ridge at 13 m, above a ground said to be at 5 m
    # On the outline of a building mapped in parts it holds for the parts.
    one, two = part("w1", box(0, 0, 5, 10)), part("w2", box(5, 0, 12, 10))
    scene = Scene(buildings=[one, two])
    scene.outlines.append(Building("w100", HOUSE, 10.0, 0.0, "levels", "#a05a44", "#555555", {"building": "yes", city3d.GROUND_TAG: str(GROUND + 2.0)}))
    city3d.apply(scene, [as_model(house())], FLAT)
    assert max(float(s.triangles[:, :, 2].max()) for b in (one, two) for s in b.shells) == pytest.approx(8.0, abs=1e-3)
    assert city3d.stated_ground(building("w3", HOUSE), {}) is None


def test_a_building_with_no_shops_marks_its_model_walls_as_it_does_raised_ones():
    from boston_pipeline.mesh import FACADE_SEEDS, SEED_STRIDE

    b = building("w1", HOUSE, height=8.0)
    apply([b], [as_model(house())])
    seeds = []
    for shops in (True, False):
        walls, roofs = MeshBuilder("building_walls", uvs=True, colours=True, features=True), MeshBuilder("building_roofs", colours=True, features=True)
        city3d.add_shell(walls, roofs, b.shells[0], np.array([0.0, 0.0]), WALL, ROOF, shops=shops)
        u = walls.finish().uvs[:, 0]
        seeds.append(np.floor(u[u > 0] / SEED_STRIDE))
    assert (seeds[0] < FACADE_SEEDS).all() and (seeds[1] >= FACADE_SEEDS).all()


def test_the_walls_of_a_model_have_a_height_of_their_own_for_counting_storeys():
    b = building("w1", HOUSE, height=40.0, source="default")
    apply([b], [as_model(house())])
    assert city3d.wall_rise(b.shells) == pytest.approx(6.0, abs=0.01)  # the eaves: the gables above them start higher up
    tower, podium = part("w1", box(0, 0, 12, 20)), part("w2", box(12, 0, 30, 20))
    apply([tower, podium], [as_model(podium_and_tower())])
    assert city3d.wall_rise(tower.shells) == pytest.approx(30.0, abs=0.01) and city3d.wall_rise(podium.shells) == pytest.approx(9.0, abs=0.01)
    assert city3d.wall_rise(()) is None


def test_the_lidar_settles_a_height_the_map_and_the_model_disagree_about():
    tall = building("w1", HOUSE, height=40.0, source="height")  # the map says 40 m; the model's roofs are at 6 to 10 m
    _, stats = apply([tall], [as_model(house())])
    assert stats["height disagrees"] == 1 and not tall.shells  # nothing to settle it: the building keeps its outline
    scene = Scene(buildings=[tall])
    stats = city3d.apply(scene, [as_model(house())], FLAT, roofs={"w1": 8.0})  # the 2021 lidar finds the roof where the model has it
    assert stats["settled by lidar"] == 1 and stats["height disagrees"] == 0 and len(tall.shells) == 1
    assert 6.0 < tall.height < 10.0  # and the building stands at the model's height, not the map's
    rebuilt = building("w2", HOUSE, height=40.0, source="city")
    stats = city3d.apply(Scene(buildings=[rebuilt]), [as_model(house())], FLAT, roofs={"w2": 39.0})  # the lidar agrees with the survey: rebuilt
    assert stats["height disagrees"] == 1 and not rebuilt.shells and rebuilt.height == 40.0
    fixed = building("w3", HOUSE, height=8.0, source="height")  # a stated height the model bears out is kept as stated
    city3d.apply(Scene(buildings=[fixed]), [as_model(house())], FLAT)
    assert fixed.shells and fixed.height == 8.0
