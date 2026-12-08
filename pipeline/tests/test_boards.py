"""Ballpark boards (boards.py): plain boards on steel frames, from the project's own tags."""

import numpy as np
import pytest

from boston_pipeline import boards, extras, furniture
from boston_pipeline.features import _object
from boston_pipeline.mesh import MeshBuilder

TAGS = {"ballpark:board": "video", "direction": "180", "width": "29.2", "height": "22.4", "min_height": "15.15", "board:base": "12"}


def _board(tags=None, x=50.0, y=50.0, direction=180.0, height=22.4):
    builder = MeshBuilder("furniture", colours=True, features=True)
    furniture.add_object(builder, "ballpark_board", x, y, direction=direction, height=height, tags={**TAGS, **(tags or {})})
    return builder.finish()


def _extent(mesh):
    return mesh.positions.min(axis=0), mesh.positions.max(axis=0)


def test_a_point_tagged_as_a_board_is_one_and_others_are_not():
    assert boards.interpret(TAGS)[0] == "ballpark_board"
    assert boards.interpret({"man_made": "floodlight"}) is None
    assert boards.interpret({"advertising": "billboard"}) is None
    assert "ballpark_board" in extras.kinds()
    found = _object("n1", TAGS, 4.0, 5.0)
    assert found.kind == "ballpark_board" and found.direction == 180.0 and found.height == 22.4


def test_the_boards_extent_is_the_measured_one():
    low, high = _extent(_board())
    assert high[1] == pytest.approx(22.4, abs=0.02)  # the top edge (up is y in glTF)
    assert low[1] == pytest.approx(12.0, abs=0.02)  # the legs end on the base
    along = high[0] - low[0]
    assert along == pytest.approx(29.2, abs=0.05)  # as wide as its `width`, along x for a face turned south


def test_the_face_turns_with_direction_and_the_frame_stands_behind_it():
    south = _board(direction=180.0)
    low, high = _extent(south)
    depth = high[2] - low[2]
    assert 2.0 < depth < 4.0  # a thin board with its frame and walkway behind
    # glTF z is minus north: a board looking south has its frame to the north, so its front is the greater z and sits at the point.
    assert high[2] == pytest.approx(-50.0 + 0.2, abs=0.05)
    east = _board(direction=90.0)
    low, high = _extent(east)
    assert high[2] - low[2] == pytest.approx(29.2, abs=0.05)  # turned east, it runs north to south
    assert low[0] < 50.0 - 2.0 and high[0] == pytest.approx(50.0 + 0.2, abs=0.05)  # and its frame is to the west


def test_a_board_with_no_base_stands_on_the_ground_and_one_on_a_roof_has_no_legs_under_it():
    ground = _board({"board:base": "0"})
    assert _extent(ground)[0][1] == pytest.approx(0.0, abs=0.02)
    flat = _board({"board:base": "15.15"})
    assert _extent(flat)[0][1] == pytest.approx(14.95, abs=0.05)  # only the walkway under the foot
    assert len(ground.indices) > len(flat.indices)


def test_defaults_make_a_sane_board_from_a_bare_tag():
    mesh = _board({"width": None, "min_height": None, "board:base": "4", "direction": None}, height=10.0)
    low, high = _extent(mesh)
    assert high[1] == pytest.approx(10.0, abs=0.02)
    assert low[1] == pytest.approx(3.8, abs=0.05)  # the bottom edge at 0.4 of the top, less the walkway
    assert high[0] - low[0] == pytest.approx(boards.BOARD_WIDTH, abs=0.05)


def test_a_board_is_cheap_and_has_no_lettering():
    mesh = _board()
    triangles = len(mesh.indices) // 3
    assert 60 < triangles < 250
    colours = {tuple(c[:3]) for c in mesh.colours}
    assert len(colours) <= 6  # a panel, a rim, a frame, legs, a walkway: flat colours, no picture
    dark = [c for c in mesh.colours if int(c[0]) + int(c[1]) + int(c[2]) < 150]
    assert dark, "the face is dark"


def test_the_face_takes_a_colour_tag():
    plain, painted = _board(), None
    builder = MeshBuilder("furniture", colours=True, features=True)
    furniture.add_object(builder, "ballpark_board", 50.0, 50.0, direction=180.0, height=22.4, colour="#204080", tags=TAGS)
    painted = builder.finish()
    assert {tuple(c[:3]) for c in painted.colours} != {tuple(c[:3]) for c in plain.colours}


def test_the_fixes_file_loads_and_builds():
    import json
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "fixes" / "fenway" / "boards.geojson"
    data = json.loads(path.read_text())
    assert data["features"], "the file lists its boards"
    for feature in data["features"]:
        tags = feature["properties"]
        assert tags["why"] and boards.interpret(tags)
        for key in ("direction", "width", "height", "min_height"):
            assert float(tags[key]) > 0
        assert float(tags["min_height"]) < float(tags["height"])
