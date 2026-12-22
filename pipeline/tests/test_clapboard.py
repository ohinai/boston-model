"""Timber walls (mesh.STYLE_CLAPBOARD), walls with no window in them, and the granite kerb."""

import numpy as np
import pytest
from shapely.geometry import LineString, box
from shapely.ops import unary_union

from boston_pipeline import lod, tiles
from boston_pipeline.features import Building, Scene, Way, facade_style, wall_style
from boston_pipeline.mesh import STYLE_CLAPBOARD, colour_bytes


@pytest.mark.parametrize("material", ["wood", "vinyl", "Clapboard", "timber_framing"])
def test_a_timber_house_is_clad_in_boards(material):
    assert facade_style({"building:material": material}) == STYLE_CLAPBOARD


def test_other_materials_and_an_arcade_are_not():
    assert facade_style({"building:material": "brick"}) != STYLE_CLAPBOARD and facade_style({}) != STYLE_CLAPBOARD
    assert facade_style({"building:material": "wood", "facade:style": "arcade"}) != STYLE_CLAPBOARD


def test_a_timber_building_with_shops_keeps_its_shop_fronts():
    # The code of a wall's style takes the place of the code of a shop front, so it cannot say both.
    house = Building("w1", box(0, 0, 8, 12), 9.0, 0.0, "tag", "#8a4b3c", "#5a5a5c", tags={"building:material": "wood"})
    assert wall_style(house) == STYLE_CLAPBOARD
    house.fronts = (((0, 0), (8, 0)),)
    assert wall_style(house) == 0


def test_boards_are_never_brick_or_glass_from_afar():
    red, blue = "#8a4b3c", "#5f86a8"
    for colour in (red, blue):
        assert (lod.far_wall_colour(colour, 3, STYLE_CLAPBOARD) != lod.far_wall_colour(colour, 3)).any()
        assert (lod.plain_wall_colour(colour, STYLE_CLAPBOARD) == colour_bytes(colour)).all()
    assert (lod.plain_wall_colour(red) != colour_bytes(red)).any()  # brick has its mortar
    assert (lod.plain_wall_colour("#b8b2a4") == colour_bytes("#b8b2a4")).all()


def test_the_kerb_is_a_strip_of_stone_beside_the_carriageway(tmp_path):
    scene = Scene()
    scene.ways.append(Way("w1", LineString([(-50, 128), (400, 128)]), "residential", "road", 10.0, "Main Street", {}))
    ctx = tiles.prepare(scene, [(0, 0)])
    tile = box(0, 0, 256, 256)
    surfaces = tiles._partition(ctx, tile)
    tops = unary_union(tiles._curb_tops(ctx, surfaces, tile))
    road = unary_union([p for p, _ in surfaces["roads"]])
    assert tops.area == pytest.approx(2 * 256 * tiles.CURB_WIDTH, rel=0.01)
    assert tops.intersection(road).area < 1e-6 and tops.distance(road) < 1e-9
    assert np.allclose(tops.bounds, (0, 123 - tiles.CURB_WIDTH, 256, 133 + tiles.CURB_WIDTH))
