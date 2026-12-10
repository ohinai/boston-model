"""Buildings whose roof steps (tiers.py and cityheights.step_buildings), offline.

The footprints are rectangles in metres. The survey's parts are `brookline.Footprint` records with a height in feet, as
cityheights.footprints makes them.
"""

import numpy as np
import pytest
from shapely.geometry import Polygon, box
from shapely.ops import polygonize, unary_union

from boston_pipeline import cityheights, tiers
from boston_pipeline.brookline import Footprint
from boston_pipeline.features import Building
from boston_pipeline.mesh import MeshBuilder, colour_bytes

FOOT = 0.3048
WALL, ROOF = colour_bytes("#a05a44"), colour_bytes("#555555")


def heights_of(plan):
    return sorted({height for _, height in plan})


def draw(plan):
    walls = MeshBuilder("building_walls", uvs=True, colours=True, features=True)
    roofs = MeshBuilder("building_roofs", colours=True, features=True)
    tiers.add_tiered(walls, roofs, plan, (0.0, 0.0), WALL, ROOF, feature=3)
    return walls, roofs


def triangles(mesh):
    corners = mesh.positions[mesh.indices.reshape(-1, 3)].astype(np.float64)
    return corners, np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]) / 2


def roof_area(builder):
    """The upward-facing area, by height, in a finished glTF mesh (y is up)."""
    corners, cross = triangles(builder.finish())
    out = {}
    for tri, c in zip(corners, cross):
        if c[1] > 1e-6 and np.ptp(tri[:, 1]) < 1e-6:
            height = round(float(tri[0][1]), 1)
            out[height] = out.get(height, 0.0) + float(c[1])
    return out


def wall_area(builder):
    corners, cross = triangles(builder.finish())
    return float(np.hypot(cross[:, 0], cross[:, 2]).sum())


# A 40 m x 20 m block, a podium 12 m high with a tower 40 m high on its west half.
BLOCK = box(0, 0, 40, 20)
PODIUM = (box(0, 0, 40, 20), 12.0)
TOWER = (box(0, 0, 20, 20), 40.0)


# ------------------------------------------------------------------------------------------------------- the faces


def test_a_building_of_one_roof_height_is_not_stepped():
    assert tiers.plan(BLOCK, 12.0, [PODIUM]) is None
    assert tiers.plan(BLOCK, 12.0, [(box(0, 0, 20, 20), 12.0), (box(20, 0, 40, 20), 12.8)]) is None  # under STEP_MIN apart


def test_a_tower_on_a_podium_is_two_roofs():
    plan = tiers.plan(BLOCK, 12.0, [PODIUM, TOWER])
    assert heights_of(plan) == [12.0, 40.0]
    assert sum(face.area for face, _ in plan) == pytest.approx(BLOCK.area)
    assert sum(face.area for face, height in plan if height == 40.0) == pytest.approx(400.0)
    assert tiers.height_of(plan) == 40.0


def test_where_parts_overlap_the_taller_is_the_roof_and_a_gap_is_the_base_height():
    plan = tiers.plan(BLOCK, 12.0, [TOWER, (box(10, 0, 30, 20), 20.0)])  # nothing covers x from 30 to 40
    by_height = {h: sum(f.area for f, hh in plan if hh == h) for h in heights_of(plan)}
    assert by_height == pytest.approx({12.0: 200.0, 20.0: 200.0, 40.0: 400.0})


def test_roofs_a_little_apart_are_one_roof_at_the_height_most_of_them_stand():
    plan = tiers.plan(BLOCK, 12.0, [(box(0, 0, 30, 20), 12.0), (box(30, 0, 40, 20), 13.0), (box(0, 0, 10, 20), 30.0)])
    assert heights_of(plan) == [12.0, 30.0]  # the 13 m wing joins the 12 m roof


def test_a_box_on_the_roof_smaller_than_a_step_is_not_drawn():
    bulkhead = (box(5, 5, 9, 9), 18.0)  # 16 m² of the 800
    assert tiers.plan(BLOCK, 12.0, [PODIUM, bulkhead]) is None
    big = (box(5, 5, 11, 10), 18.0)  # 30 m²
    plan = tiers.plan(BLOCK, 12.0, [PODIUM, big])
    assert heights_of(plan) == [12.0, 18.0]
    assert sum(face.area for face, height in plan if height == 18.0) == pytest.approx(30.0)


def test_a_small_step_joins_the_roof_it_touches_most():
    # A low 5 m² nook on the east edge of a tall block, beside a 12 m wing along most of its length.
    parts = [(box(0, 0, 30, 20), 40.0), (box(30, 0, 40, 20), 12.0), (box(30, 0, 40, 1), 4.0)]
    plan = tiers.plan(BLOCK, 12.0, parts)
    assert heights_of(plan) == [12.0, 40.0]  # the 10 m² strip joined the wing it shares most edge with


def test_a_box_inside_a_roof_makes_a_hole_and_the_faces_still_cover_the_footprint():
    plan = tiers.plan(BLOCK, 12.0, [PODIUM, (box(10, 5, 20, 15), 30.0)])
    assert heights_of(plan) == [12.0, 30.0]
    assert sum(face.area for face, _ in plan) == pytest.approx(BLOCK.area)
    assert any(face.interiors for face, height in plan if height == 12.0)


def test_a_courtyard_in_the_footprint_stays_open():
    ring = Polygon(box(0, 0, 40, 40).exterior.coords, [box(15, 15, 25, 25).exterior.coords])
    plan = tiers.plan(ring, 12.0, [(box(0, 0, 40, 40), 12.0), (box(0, 0, 40, 10), 30.0)])
    assert sum(face.area for face, _ in plan) == pytest.approx(ring.area)


def test_a_footprint_the_parts_do_not_cover_is_stepped_only_where_they_are():
    assert tiers.plan(BLOCK, 12.0, [(box(100, 100, 120, 120), 40.0)]) is None


# A building in the survey whose two parts hug its outline to within a fraction of a millimetre. Cutting the footprint exactly
# along them leaves zero-area slivers, and two faces that share an edge key then see each other from one side only. The first
# version of `plan` looped for ever on it (a full `build boston` ran for 30 hours); the coordinates are the real ones, to full
# precision, because rounding them to a millimetre makes the slivers go away. `plan` cuts on a grid of a millimetre now
# (`tiers._cut`), so it no longer makes them itself: `cut_exactly` is how it used to cut.
HUGGED = Polygon([
    (-347.31046098293155, -2253.025738874683), (-332.1237791799649, -2238.164253374678), (-329.43344023730606, -2238.917036875966),
    (-322.9353966508352, -2246.2485073249554), (-316.374791102804, -2239.9282079820987), (-324.0249367049837, -2231.29187460721),
    (-308.31202343662153, -2216.216617994709), (-287.98311642350745, -2238.684346432565), (-310.36191182915354, -2260.4470496522263),
    (-326.8073920813622, -2275.7148498290917),
])
HUGGED_PARTS = [
    (Polygon([
        (-289.2220999703277, -2239.470554018626), (-309.16310459011584, -2217.229550464428), (-325.0491071039578, -2231.8221538378857),
        (-317.3579053307185, -2240.1950551704504), (-323.35700627890765, -2245.70575644332), (-310.9509033934446, -2259.9248587244656),
    ]), 18.744834206472),
    (Polygon([
        (-310.9509033934446, -2259.9248587244656), (-330.8962080318015, -2237.0646550551755), (-333.9387085188355, -2239.7924556907965),
        (-333.56170842872234, -2240.2129557570443), (-344.77831020974554, -2250.2695580918808), (-346.9856105642393, -2252.248658554163),
        (-347.31921061646426, -2252.54775862128), (-347.3536106221436, -2252.5785586284474), (-346.352710388368, -2253.693058804376),
        (-327.1022059338284, -2275.1287622292293),
    ]), 14.828123872776),
]


def as_cut(monkeypatch):
    """Leave the faces as the survey's parts cut them: no strip changes hands."""
    monkeypatch.setattr(tiers, "_without_tongues", lambda polygon, faces, level, bare, roof: None)


def cut_exactly(monkeypatch):
    """Cut the footprint as `plan` did at first: exactly, slivers and all, and leave them."""
    monkeypatch.setattr(tiers, "_cut", lambda shapes: list(polygonize(unary_union(shapes))))
    as_cut(monkeypatch)


def test_parts_that_hug_the_outline_leave_slivers_and_the_planning_still_ends(monkeypatch):
    cut_exactly(monkeypatch)
    plan = tiers.plan(HUGGED, 18.7, HUGGED_PARTS)
    assert plan is not None and heights_of(plan) == [14.8, 18.7]  # the 15 m wing beside the 19 m block; the slivers join the block
    assert sum(face.area for face, _ in plan) == pytest.approx(HUGGED.area, rel=1e-3)
    wing = sum(face.area for face, height in plan if height == 14.8)
    assert 650 < wing < 690


def test_two_faces_that_meet_are_neighbours_from_both_sides_even_when_slivers_share_an_edge_key(monkeypatch):
    cut_exactly(monkeypatch)
    faces = [f for f, _ in tiers.plan(HUGGED, 18.7, HUGGED_PARTS)]
    near, _ = tiers._neighbours(faces)
    assert any(area < 1e-3 for area in (f.area for f in faces))  # the slivers are there
    assert all(i in near[j] for i, row in enumerate(near) for j in row)


def test_cut_on_the_grid_the_same_building_has_no_sliver_and_no_wall_with_nothing_behind_it():
    plan = tiers.plan(HUGGED, 18.7, HUGGED_PARTS)
    assert heights_of(plan) == [14.8, 18.7]
    assert sum(face.area for face, _ in plan) == pytest.approx(HUGGED.area, rel=1e-4)
    # The wing meets the block along 18 m. Cut exactly, hairs of the block's height ran on round the wing's other sides, and
    # 74 m of wall stood between the two roofs. (The 2 m more than 18 are where the wing has the end of the block's margin.)
    assert 18 < steps(plan, 14.8, 18.7) < 21


# ------------------------------------------------------------------- strips too narrow to be a roof (_without_tongues)


def steps(plan, foot, top):
    """How many metres of wall run from the roof at `foot` up to the roof at `top`."""
    return sum(float(np.hypot(b[0] - a[0], b[1] - a[1])) for run in tiers.walls(plan) for a, b, low, high in run if (low, high) == (foot, top))


def test_a_hair_of_the_buildings_height_along_a_low_part_is_part_of_the_low_roof(monkeypatch):
    # The survey drew the low part 4 mm inside the map's south edge: nothing covers that hair, so it has the building's 40 m.
    parts = [TOWER, (box(20, 0.004, 40, 20), 12.0)]
    plan = tiers.plan(BLOCK, 40.0, parts)
    assert heights_of(plan) == [12.0, 40.0]
    assert steps(plan, 12.0, 40.0) == pytest.approx(20, abs=0.01)  # the tower's side, and no wall along the south edge
    assert steps(plan, 0.0, 12.0) == pytest.approx(20 + 20 + 20, abs=0.01)  # the low part's three outside walls start at the ground
    assert sum(face.area for face, height in plan if height == 12.0) == pytest.approx(400, abs=0.01)
    as_cut(monkeypatch)  # as it was: a wall 20 m long and 28 m tall, with no thickness, on the south edge of the low roof
    assert steps(tiers.plan(BLOCK, 40.0, parts), 12.0, 40.0) == pytest.approx(40, abs=0.01)


def test_a_margin_the_survey_leaves_round_a_low_part_is_part_of_the_low_roof():
    # The low part drawn 0.8 m inside the south and east edges: an L of bare ground, too narrow to be a roof of 40 m.
    plan = tiers.plan(BLOCK, 40.0, [TOWER, (box(20, 0.8, 39.2, 20), 12.0)])
    assert steps(plan, 12.0, 40.0) == pytest.approx(20, abs=0.01)
    assert sum(face.area for face, height in plan if height == 12.0) == pytest.approx(400, abs=0.01)
    # 3 m of bare ground is a wing the survey missed: it keeps the building's height.
    plan = tiers.plan(BLOCK, 40.0, [TOWER, (box(20, 3, 40, 20), 12.0)])
    assert sum(face.area for face, height in plan if height == 40.0) == pytest.approx(400 + 60, abs=0.01)


def test_where_a_strip_lies_along_two_roofs_the_lower_has_the_last_of_it():
    # The margin runs on round the tower, which has the building's height. Along the tower it stays; along the low part it is
    # the low part's, with the last MARGIN of the tower's: a notch in the tower's foot, never a wall on the low roof.
    plan = tiers.plan(BLOCK, 40.0, [(box(0.8, 0.8, 20, 20), 40.0), (box(20, 0.8, 40, 20), 12.0)])
    low = unary_union([face for face, height in plan if height == 12.0])
    assert low.contains(box(20, 0, 40, 20).buffer(-0.01)) and low.area == pytest.approx(400 + tiers.MARGIN * 0.8, abs=0.01)
    assert steps(plan, 12.0, 40.0) == pytest.approx(19.2 + tiers.MARGIN + 0.8, abs=0.01)  # the tower's side, and round the notch


def test_the_faces_still_share_their_edges_after_strips_have_changed_hands():
    plan = tiers.plan(BLOCK, 40.0, [TOWER, (box(20, 0.004, 40, 20), 12.0)])
    assert sum(face.area for face, _ in plan) == pytest.approx(BLOCK.area, abs=0.01)
    walls = [edge for run in tiers.walls(plan) for edge in run]
    # Every outside edge has its wall from the ground, and only the step has one that starts higher: no edge lost its neighbour.
    assert sum(float(np.hypot(b[0] - a[0], b[1] - a[1])) for a, b, low, _ in walls if low == 0.0) == pytest.approx(BLOCK.length, abs=0.01)
    assert sum(float(np.hypot(b[0] - a[0], b[1] - a[1])) for a, b, low, _ in walls if low > 0.0) == pytest.approx(20, abs=0.01)


def test_faces_with_no_narrow_strip_are_left_exactly_as_they_were(monkeypatch):
    plain = tiers.plan(BLOCK, 12.0, [PODIUM, TOWER])
    as_cut(monkeypatch)
    assert [(face.wkb, height) for face, height in plain] == [(face.wkb, height) for face, height in tiers.plan(BLOCK, 12.0, [PODIUM, TOWER])]


# ------------------------------------------------------------------------------------------------------- the walls


def test_every_wall_runs_from_the_lower_roof_to_the_higher_or_from_the_ground():
    plan = tiers.plan(BLOCK, 12.0, [PODIUM, TOWER])
    edges = [edge for run in tiers.walls(plan) for edge in run]
    # Outside the tower: 60 m from the ground to 40 m. Outside the podium: 60 m to 12 m. The step: 20 m from 12 m to 40 m.
    area = sum(np.hypot(b[0] - a[0], b[1] - a[1]) * (top - foot) for a, b, foot, top in edges)
    assert area == pytest.approx(60 * 40 + 60 * 12 + 20 * (40 - 12))
    step = [e for e in edges if e[2] == 12.0]
    assert step and {e[3] for e in step} == {40.0}
    assert all(e[2] == 0.0 for e in edges if e[2] != 12.0)


def test_no_wall_is_drawn_between_two_faces_of_one_height():
    plan = tiers.plan(BLOCK, 12.0, [TOWER, (box(0, 0, 10, 20), 40.0), (box(10, 0, 20, 20), 40.0)])  # the tower in two parts
    edges = [edge for run in tiers.walls(plan) for edge in run]
    assert not [e for e in edges if e[2] == 40.0]


def test_the_mesh_has_the_walls_and_a_roof_at_each_height_and_is_marked_with_its_building():
    plan = tiers.plan(BLOCK, 12.0, [PODIUM, TOWER])
    walls, roofs = draw(plan)
    assert wall_area(walls) == pytest.approx(60 * 40 + 60 * 12 + 20 * 28, rel=1e-4)
    assert roof_area(roofs) == pytest.approx({12.0: 400.0, 40.0: 400.0}, rel=1e-4)
    assert set(walls.finish().features.tolist()) == {3} and set(roofs.finish().features.tolist()) == {3}


def test_a_wall_above_a_roof_is_the_raised_part_of_the_building_and_a_wall_from_the_ground_is_not():
    plan = tiers.plan(BLOCK, 12.0, [PODIUM, TOWER])
    mesh = draw(plan)[0].finish()
    quads = mesh.positions.reshape(-1, 4, 3)  # four vertices a wall
    seeds = np.floor(mesh.uvs.reshape(-1, 4, 2)[:, 0, 0] / 256.0)  # a wall that starts above the ground carries seed 4 to 7 (mesh.FACADE_SEEDS)
    foot = quads[:, :, 1].min(axis=1)
    raised, grounded = np.isclose(foot, 12.0), np.isclose(foot, 0.0)
    assert raised.sum() == 1 and grounded.sum() == len(quads) - 1  # the one wall along the step; the rest stand on the ground
    assert (seeds[raised] >= 4).all() and (seeds[grounded] < 4).all()


# ------------------------------------------------------------------------------------------------- the far-view copy


def test_the_far_view_has_one_block_per_roof_height():
    plan = tiers.plan(BLOCK, 12.0, [PODIUM, TOWER])
    blocks = tiers.prisms(plan)
    assert sorted((round(p.area), h) for p, h in blocks) == [(400, 12.0), (400, 40.0)]


# ------------------------------------------------------------------------------------------- from the survey to a scene


class Scene:
    def __init__(self, *buildings):
        self.buildings = list(buildings)


def building(polygon, height, source="city", min_height=0.0, **more):
    return Building("w1", polygon, height, min_height, source, "#a05a44", "#555555", {"building": "yes"}, **more)


def parts(*pairs):
    return [Footprint(polygon, feet, False) for polygon, feet in pairs]


def test_a_building_the_survey_gave_a_height_takes_its_steps_and_its_tallest_roof():
    b = building(BLOCK, 12.0)
    stats = cityheights.step_buildings(Scene(b), parts((PODIUM[0], 12.0 / FOOT), (TOWER[0], 40.0 / FOOT)))
    assert b.tiers and b.height == pytest.approx(40.0, abs=0.05)
    assert stats["stepped"] == 1 and stats["looked_at"] == 1 and stats["levels"] == {2: 1}


def test_a_height_the_map_states_is_not_second_guessed():
    for source in ("height", "levels", "override", "default", "town"):
        b = building(BLOCK, 12.0, source=source)
        stats = cityheights.step_buildings(Scene(b), parts((PODIUM[0], 12.0 / FOOT), (TOWER[0], 40.0 / FOOT)))
        assert b.tiers is None and b.height == 12.0 and stats["looked_at"] == 0


def test_a_part_of_a_building_a_pitched_roof_and_a_raised_building_keep_their_own_shape():
    plain = parts((PODIUM[0], 12.0 / FOOT), (TOWER[0], 40.0 / FOOT))
    for more in ({"part": True}, {"min_height": 4.0}):
        b = building(BLOCK, 12.0, **more)
        cityheights.step_buildings(Scene(b), plain)
        assert b.tiers is None
    from boston_pipeline.features import RoofTags

    pitched = building(BLOCK, 12.0, roof=RoofTags("gabled"))
    cityheights.step_buildings(Scene(pitched), plain)
    assert pitched.tiers is None


def test_parts_that_cover_too_little_of_the_building_do_nothing():
    b = building(BLOCK, 12.0)
    cityheights.step_buildings(Scene(b), parts((box(0, 0, 4, 4), 40.0 / FOOT)))  # a sixteenth of it, and under the overlap rule
    assert b.tiers is None


def test_a_shed_beside_the_building_does_not_step_it():
    shed = Footprint(box(0, 0, 20, 20), 40.0 / FOOT, True)  # an outbuilding
    b = building(BLOCK, 12.0)
    cityheights.step_buildings(Scene(b), [Footprint(PODIUM[0], 12.0 / FOOT, False), shed])
    assert b.tiers is None


def test_inspect_says_where_a_stepped_buildings_roofs_stand():
    from boston_pipeline import lookup
    from boston_pipeline.features import Scene as RealScene

    b = building(BLOCK, 12.0)
    cityheights.step_buildings(RealScene(buildings=[b]), parts((PODIUM[0], 12.0 / FOOT), (TOWER[0], 40.0 / FOOT)))
    scene = RealScene(buildings=[b])
    report = lookup.inspect(scene, 10.0, 10.0, radius=5.0)
    (entry,) = report["here"]
    assert entry["roofs"] == [12.0, 40.0]
    assert "roofs at 12.0, 40.0 m" in lookup.format_report(report, 5.0)
