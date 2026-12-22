"""Front doors for the houses of every district, estimated from the address and the street.

`frontages.py` does this for Beacon Hill, where the map has entrance nodes and steps to go by, and stores the result in
`measured/frontages.json`. Everywhere else the map says only which street a house is addressed to. That settles which wall is
the front, and the kerb's distance settles how much room there is for a stoop and a front garden. The rest (which end of the
front the door is at, how many steps) is the usual case for a Boston row house, and the viewer makes it up from the building's id.

A tile's data file carries them as `fronts`: {building id: [{at: [x, south], source, space, yard}]}, the shape
`frontages.json` has, so the viewer (web/src/frontages.ts) treats both alike. A house on Beacon Hill is left to that file.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import shapely
from shapely import LineString
from shapely.affinity import scale

from . import world
from .features import Scene
from .frontages import BOUNDS, front

HOUSES = {"yes", "apartments", "house", "residential", "semidetached_house", "terrace", "detached", "dormitory"}
AREA = (28.0, 330.0)  # square metres: a house, or one house of a row
LARGE = 2600.0  # up to this an apartment house: one door in the middle of its front
ROOM = 15.0  # metres from the wall to the kerb: more than this and the building does not stand on the street
NARROW = 18.0  # a longer front is an apartment house's
CORNER = 1.42  # metres from the end of a row house's front to the middle of its door


def _south(geometry):
    """World metres (east, north) as the viewer's plane (east, south)."""
    return scale(geometry, 1.0, -1.0, origin=(0, 0))


def _on_the_hill(polygon) -> bool:
    lon, lat = world.to_lonlat(polygon.centroid.x, polygon.centroid.y)
    west, south, east, north = BOUNDS
    return west <= lon <= east and south <= lat <= north


def plan(scene: Scene) -> dict[tuple[int, int], dict[str, list[dict]]]:
    """The estimated entrances of an area, by the tile each building is drawn in and the building's id."""
    streets = [way for way in scene.ways if way.surface == "road" and way.name and way.kind != "service"]
    if not streets:
        return {}
    street_lines = [_south(way.line) for way in streets]
    street_tree = shapely.STRtree(street_lines)
    standing = [b for b in scene.buildings if b.min_height < 1.0]
    outlines = [_south(b.polygon) for b in standing]
    outline_tree = shapely.STRtree(outlines)
    in_the_way = [_south(way.line).buffer(way.width / 2, quad_segs=1) for way in scene.ways if way.surface == "path"]
    in_the_way += [_south(b.line).buffer(0.3, quad_segs=1) for b in scene.barriers if b.kind != "kerb"]
    way_tree = shapely.STRtree(in_the_way)
    shapes = np.array(in_the_way, dtype=object)

    found: dict[tuple[int, int], dict[str, list[dict]]] = defaultdict(dict)
    for index, (building, outline) in enumerate(zip(standing, outlines)):
        tags = building.tags
        if building.part or building.fronts or tags.get("building") not in HOUSES or not tags.get("addr:housenumber"):
            continue
        if tags.get("amenity") or tags.get("shop") or outline.geom_type != "Polygon" or not AREA[0] < outline.area < LARGE:
            continue
        if _on_the_hill(building.polygon):
            continue
        near = street_tree.query(outline.buffer(ROOM + 8.0, quad_segs=1), predicate="intersects")
        roads = [(street_lines[i], streets[i].width) for i in near if streets[i].name == tags.get("addr:street")]
        choice = front(outline, roads, reach=ROOM + 8.0) if roads else None
        if not choice:
            continue
        _, edge, target, clearance = choice
        house = outline.area <= AREA[1]
        if not 0 <= clearance <= ROOM or (house and edge.length > NARROW):
            continue
        # A row house's door stands toward one end of its front, an apartment house's in the middle.
        at = edge.interpolate(min(CORNER, edge.length / 2) if house else edge.length / 2)
        path = LineString([at, target])
        if any(j != index and outlines[j].intersection(path).length > 0.1 for j in outline_tree.query(path)):
            continue  # another building stands between the door and the street
        entry = {"at": [round(at.x, 2), round(at.y, 2)], "source": "inferred", "space": round(clearance, 2)}
        if not house:
            entry["large"] = True
        room = clearance - 1.5
        beside = way_tree.query(edge.buffer(3.2, quad_segs=1), predicate="intersects")
        if len(beside):
            room = min(room, float(shapely.distance(edge, shapes[beside]).min()) - 0.15)
            entry["space"] = round(min(clearance, max(room + 0.6, 0.0)), 2)  # a stoop never stands on the sidewalk that is mapped
        if house and room >= 0.72:
            entry["yard"] = round(min(3.2, room), 2)
        middle = building.polygon.representative_point()
        found[world.tile_of(middle.x, middle.y)][building.id] = [entry]
    return dict(found)
