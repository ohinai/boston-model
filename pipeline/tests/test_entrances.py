"""Front doors estimated from the address and the street (entrances.py)."""

import pytest
from shapely.geometry import LineString, box

from boston_pipeline import entrances, world
from boston_pipeline.features import Building, Scene, Way


def street(name="Main Street", y=0.0):
    return Way("w9", LineString([(-100, y), (300, y)]), "residential", "road", 10.0, name, {})


def house(ident="w1", x=100.0, y=8.0, wide=7.0, deep=12.0, **tags):
    tags = {"building": "house", "addr:housenumber": "8", "addr:street": "Main Street", **tags}
    return Building(ident, box(x, y, x + wide, y + deep), 12.0, 0.0, "tag", "#8a4b3c", "#5a5a5c", tags=tags)


def doors(*buildings, ways=None):
    scene = Scene()
    scene.ways += ways if ways is not None else [street()]
    scene.buildings += buildings
    return {ident: rows[0] for tile in entrances.plan(scene).values() for ident, rows in tile.items()}


def test_a_house_has_its_door_near_one_end_of_the_wall_that_faces_its_street():
    door = doors(house())["w1"]
    x, south = door["at"]
    assert south == -8.0  # the wall 3 m behind the kerb (the kerb is at 5 m north of the middle of the street)
    assert min(x - 100.0, 107.0 - x) == pytest.approx(entrances.CORNER)
    assert door["space"] == 3.0 and door["yard"] == 1.5 and "large" not in door


def test_an_apartment_house_has_one_door_in_the_middle():
    door = doors(house(wide=30.0, deep=20.0, building="apartments"))["w1"]
    assert door["large"] and door["at"] == [115.0, -8.0] and "yard" not in door


def test_no_door_without_an_address_a_street_or_room():
    assert not doors(house(**{"addr:housenumber": ""}))
    assert not doors(house(**{"addr:street": "Elsewhere"}))
    assert not doors(house(shop="books")) and not doors(house(building="garage"))
    assert not doors(house(y=40.0))  # far behind the street
    assert not doors(house(y=14.0), house("w2", y=7.0, deep=5.0, **{"addr:housenumber": ""}))  # another building stands before it


def test_a_mapped_sidewalk_takes_its_room_from_the_stoop_and_the_garden():
    walk = Way("w8", LineString([(-100, 6.5), (300, 6.5)]), "footway", "path", 2.0, None, {"footway": "sidewalk"})
    door = doors(house(), ways=[street(), walk])["w1"]
    assert door["space"] < 3.0 and "yard" not in door


def test_the_door_is_listed_in_the_tile_of_its_building():
    scene = Scene()
    scene.ways.append(street())
    scene.buildings.append(house())
    assert list(entrances.plan(scene)) == [world.tile_of(103.5, 14.0)]
