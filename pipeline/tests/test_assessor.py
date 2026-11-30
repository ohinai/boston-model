"""The City of Boston's property assessment as wall materials (assessor.py), offline.

Rows are shaped like the real replies of the datastore's SQL endpoint, asked on 30 November 2026 (`GIS_ID`, `EXT_FNISHED`,
`STRUCTURE_CLASS` and a count, grouped in the database); outlines like the Parcels (2025) layer's GeoJSON.
"""

import json
import tomllib

import pytest

from boston_pipeline import assessor, cli, world
from boston_pipeline.features import BRICK, MATERIAL_PALETTES, WOOD, building_colours

ORIGIN = (-1500.0, -800.0)


def _lonlat(x, y):
    return [float(v) for v in world.to_lonlat(x, y)]


def rect(x, y, w, h):
    return [_lonlat(x, y), _lonlat(x + w, y), _lonlat(x + w, y + h), _lonlat(x, y + h), _lonlat(x, y)]


def parcel(ident, x, y, w=20.0, h=30.0):
    return {"id": ident, "geometry": {"type": "Polygon", "coordinates": [rect(ORIGIN[0] + x, ORIGIN[1] + y, w, h)]}}


def row(ident, finish=None, structure=None, n=1):
    return {"id": ident, "finish": finish, "structure": structure, "n": n}


def way(ident, x, y, w=10.0, h=12.0, **tags):
    return {
        "type": "way", "id": ident, "tags": {"building": "yes", **tags},
        "geometry": [{"lon": lon, "lat": lat} for lon, lat in rect(ORIGIN[0] + x, ORIGIN[1] + y, w, h)],
    }


def run(elements, parcels, records):
    outlines, materials, _ = assessor.parcels({"parcels": parcels, "records": records})
    return assessor.apply_materials(elements, outlines, materials)


# ---------------------------------------------------------------------------------------------- codes


@pytest.mark.parametrize("finish, expected", [
    ("B - Brick/Stone", "brick"), ("01 - Brick", "brick"), ("V - Brck/Stn Venr", "brick"), ("02 - Stone", "stone"),
    ("07 - Stone/Marble", "stone"), ("03 - Poured Concr", "concrete"), ("K - Concrete", "concrete"), ("G - Glass", "glass"),
    ("06 - Metal/Glass", "glass"), ("W - Wood Shake", "wood"), ("F - Frame/Clapbrd", "wood"), ("09 - Wood Siding", "wood"),
    ("M - Vinyl", "vinyl"), ("A - Asbestos", "vinyl"), ("S - Stucco", "plaster"), ("11 - Metal Siding", "metal"),
])
def test_finish_codes_of_both_schemes_map_to_materials(finish, expected):
    assert assessor.material_of(finish, None) == (expected, "finish")


def test_every_material_the_codes_give_has_a_palette():
    produced = set(assessor.FINISH_MATERIALS.values()) | set(assessor.STRUCTURE_MATERIALS.values())
    assert produced <= set(MATERIAL_PALETTES)


def test_a_finish_that_says_nothing_is_set_aside_and_structure_class_is_the_second_source():
    assert assessor.material_of("O - Other", None) == (None, None)
    assert assessor.material_of("P - Asphalt", None) == (None, None)
    assert assessor.material_of(None, None) == (None, None)
    assert assessor.material_of(None, "C - Brick/Concr") == ("brick", "structure")
    assert assessor.material_of(None, "A - Struct Steel") == (None, None)  # a steel frame says nothing about its skin
    assert assessor.material_of("O - Other", "D - Wood/Frame") == ("wood", "structure")
    assert assessor.material_of("G - Glass", "C - Brick/Concr") == ("glass", "finish")  # the finish wins


def test_a_condominium_takes_the_commonest_finish_among_its_units():
    rows = [row("1", "B - Brick/Stone", n=5), row("1", "M - Vinyl", n=2), row("1", None, n=3)]
    assert assessor.parcel_materials(rows) == {"1": ("brick", "finish")}


def test_structure_class_counts_only_where_no_row_has_a_finish():
    rows = [row("1", None, "C - Brick/Concr"), row("2", "M - Vinyl", "C - Brick/Concr"), row("3", None, None)]
    assert assessor.parcel_materials(rows) == {"1": ("brick", "structure"), "2": ("vinyl", "finish")}


# ---------------------------------------------------------------------------------------------- matching


def test_a_building_takes_the_material_of_its_parcel_and_says_where_it_came_from():
    out, stats = run([way(1, 5, 5)], [parcel("A", 0, 0)], [row("A", "01 - Brick")])
    assert out[0]["tags"]["building:material"] == "brick"
    assert out[0]["tags"]["building:material:source"] == assessor.SOURCE_TAG
    assert stats["given"] == 1 and stats["by_material"] == {"brick": 1} and stats["by_rule"] == {"finish": 1}


def test_the_input_is_not_changed():
    elements = [way(1, 5, 5)]
    run(elements, [parcel("A", 0, 0)], [row("A", "01 - Brick")])
    assert "building:material" not in elements[0]["tags"]


def test_a_mappers_or_fixs_colour_or_material_always_wins():
    elements = [way(1, 5, 5, **{"building:colour": "white"}), way(2, 5, 15, **{"building:material": "stone"})]
    out, stats = run(elements, [parcel("A", 0, 0)], [row("A", "01 - Brick")])
    assert out == elements and stats["given"] == 0 and stats["buildings"] == 0


def test_small_structures_roofs_shelters_and_underground_buildings_are_left_alone():
    elements = [way(1, 2, 2, w=4, h=4, building="garage"), way(2, 8, 2, building="roof"), way(3, 2, 20, amenity="shelter"), way(4, 8, 20, layer="-1")]
    _, stats = run(elements, [parcel("A", 0, 0)], [row("A", "01 - Brick")])
    assert stats["given"] == 0


def test_a_building_over_two_parcels_takes_the_material_over_most_of_its_footprint():
    parcels = [parcel("A", 0, 0, w=8.0), parcel("B", 8, 0, w=12.0)]  # the building spans x 5 to 15: 3 m on A, 7 m on B
    out, _ = run([way(1, 5, 5)], parcels, [row("A", "01 - Brick"), row("B", "M - Vinyl")])
    assert out[0]["tags"]["building:material"] == "vinyl"


def test_two_buildings_on_one_parcel_take_the_same_material():
    out, stats = run([way(1, 2, 2, w=6, h=8), way(2, 12, 2, w=6, h=8)], [parcel("A", 0, 0)], [row("A", "09 - Wood Siding")])
    assert [e["tags"]["building:material"] for e in out] == ["wood", "wood"] and stats["given"] == 2


def test_a_building_on_a_parcel_with_no_material_or_on_none_keeps_its_guess():
    parcels = [parcel("A", 0, 0), parcel("B", 100, 0)]
    elements = [way(1, 105, 5), way(2, 300, 5)]
    out, stats = run(elements, parcels, [row("A", "01 - Brick"), row("B", "O - Other")])
    assert out == elements and stats["given"] == 0 and stats["no_parcel"] == 2


def test_a_building_with_under_half_its_footprint_on_parcels_is_set_aside():
    elements = [way(1, 16, 5, w=10)]  # 4 of its 10 m lie on the parcel
    out, stats = run(elements, [parcel("A", 0, 0, w=20, h=30)], [row("A", "01 - Brick")])
    assert out == elements and stats["off_parcels"] == 1


def test_a_building_part_is_given_a_material_too():
    part = {**way(1, 5, 5), "tags": {"building:part": "yes"}}
    out, _ = run([part], [parcel("A", 0, 0)], [row("A", "B - Brick/Stone")])
    assert out[0]["tags"]["building:material"] == "brick"


def test_the_material_decides_the_wall_colour():
    wall, _ = building_colours("w1", {"building": "yes", "building:material": "brick"}, 12.0)
    assert wall in BRICK
    wall, _ = building_colours("w1", {"building": "yes", "building:material": "wood"}, 12.0)
    assert wall in WOOD


def test_no_palette_colour_for_wood_or_vinyl_is_reddish_so_the_facade_is_never_brick():
    for material in ("wood", "vinyl"):
        for colour in MATERIAL_PALETTES[material]:
            red, green = int(colour[1:3], 16), int(colour[3:5], 16)
            assert red <= 1.4 * green


# ---------------------------------------------------------------------------------------------- the file, privacy


def test_rows_hold_only_the_three_building_fields(monkeypatch):
    reply = {"success": True, "result": {"records": [
        {"id": "A", "finish": "01 - Brick", "structure": None, "n": "3", "OWNER": "A NAME", "MAIL_STREET_ADDRESS": "1 SOME ST"},
    ]}}
    monkeypatch.setattr(assessor, "_get_json", lambda request, what: reply)
    rows = assessor.assessment_rows(["A"])
    assert rows == [{"id": "A", "finish": "01 - Brick", "structure": None, "n": 3}]
    assert set(rows[0]) - {"id"} == set(assessor.RECORD_KEYS)


def test_the_query_names_only_the_building_columns(monkeypatch):
    seen = {}

    def fake(request, what):
        seen["sql"] = json.loads(request.data)["sql"]
        return {"success": True, "result": {"records": []}}

    monkeypatch.setattr(assessor, "_get_json", fake)
    assessor.assessment_rows(["A"])
    for column in ("OWNER", "MAIL", "ST_NUM", "ST_NAME", "VALUE", "SELECT *"):
        assert column not in seen["sql"]
    assert '"EXT_FNISHED"' in seen["sql"] and '"GIS_ID"' in seen["sql"]


def test_areas_list_the_same_sources_so_their_shared_tiles_match():
    areas = tomllib.loads((cli.ROOT / "areas.toml").read_text(encoding="utf-8"))
    assert "assessor" in areas["pilot"]["extra_sources"] and "assessor" in areas["boston"]["extra_sources"]
    assert set(areas["pilot"]["extra_sources"]) == set(areas["boston"]["extra_sources"]) - {"brookline"}


def test_the_assessing_department_is_credited_where_its_data_is_used():
    from boston_pipeline import tiles

    assert tiles.ASSESSOR_ATTRIBUTION in tiles.attribution({"extra_sources": ["assessor"]})
    assert tiles.ASSESSOR_ATTRIBUTION not in tiles.attribution({"extra_sources": ["city_heights", "city3d"]})
