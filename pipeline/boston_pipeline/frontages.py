"""Beacon Hill street details from OpenStreetMap (ODbL).

Run python -m boston_pipeline.frontages from the project root after fetching
boston. Older caches omit entrance nodes, so also accept the node subset from
the OSM map API for bbox -71.072,42.3569,-71.062,42.362. No address numbers
or occupant information are exported. All coordinates are east and south.
"""
from collections import defaultdict
import json
from pathlib import Path

from shapely import LineString, Point, Polygon, STRtree
from shapely.ops import nearest_points

from .features import ROAD_WIDTHS, _road_width, parse_length
from .world import to_local

BOUNDS = (-71.072, 42.3569, -71.062, 42.362)


def inside(p):
    w, s, e, n = BOUNDS
    return w <= p["lon"] <= e and s <= p["lat"] <= n


def xy(p):
    x, y = to_local(p["lon"], p["lat"])
    return round(float(x), 2), round(-float(y), 2)


def front(poly, roads, reach=16):
    """Find a street-facing edge and the distance to the kerb."""
    best = None
    coords = list(poly.simplify(0.14).exterior.coords)
    for a, b in zip(coords, coords[1:]):
        edge = LineString([a, b])
        if edge.length < 2.2:
            continue
        mid = edge.interpolate(0.5, normalized=True)
        for road, width in roads:
            if road.distance(mid) > reach:
                continue
            target = nearest_points(mid, road)[1]
            dist = target.distance(mid)
            if dist < 1 or poly.contains(LineString([mid, target]).interpolate(0.25)):
                continue
            dx, dz = (target.x-mid.x)/dist, (target.y-mid.y)/dist
            skew = abs(dx*(b[0]-a[0]) + dz*(b[1]-a[1])) / edge.length
            if skew > 0.42:
                continue
            score = dist + skew * 4 - min(edge.length, 8)*0.45
            if best is None or score < best[0]:
                best = score, edge, target, dist - width/2
    return best


def curb_lamps(streets, pavement, blocked, lamps, entries):
    """Estimate missing posts along residential kerbs, alternating sides."""
    clear = STRtree([*pavement, *blocked] +
                    [Point(d["at"]).buffer(2.8) for ds in entries.values() for d in ds])
    occupied = [Point(p) for p in lamps]
    posts = []
    for line, width in streets:
        for i, distance in enumerate(range(12, int(line.length)-8, 24)):
            mid = line.interpolate(distance)
            a, b = line.interpolate(distance-1), line.interpolate(distance+1)
            for sign in ((1,-1) if i%2 else (-1,1)):
                offset = sign*(width/2+0.42)/max(0.1,a.distance(b))
                p = Point(mid.x+(a.y-b.y)*offset,mid.y+(b.x-a.x)*offset)
                if clear.query(p,predicate="intersects").size or any(p.distance(q)<16 for q in occupied):
                    continue
                posts.append([round(p.x,2),round(p.y,2)])
                occupied.append(p)
                break
    return posts


def build(elements):
    ways, doors, ends = [], {}, {}
    roads = defaultdict(list)
    stairs, stone, sidewalks, obstructions = [], [], [], []
    gas, lamps, streets, pavement, blocked = [], [], [], [], []
    for e in elements:
        t = e.get("tags", {})
        if e["type"] == "node" and inside(e):
            if t.get("highway") == "street_lamp":
                lamps.append(xy(e))
                if t.get("lamp_type") == "gaslight":
                    gas.append("n"+str(e["id"]))
            if t.get("natural") == "tree" or t.get("highway") == "crossing":
                blocked.append(Point(xy(e)).buffer(1.6))
        if e["type"] == "node" and t.get("entrance") in ("main", "yes", "home") and inside(e):
            doors[e["id"]] = xy(e)
        geom = e.get("geometry", [])
        if e["type"] != "way" or len(geom) < 2 or not any(inside(p) for p in geom):
            continue
        road = t.get("highway")
        if "building" in t and len(geom) >= 4:
            ways.append(e)
        if t.get("indoor") == "yes" or t.get("layer", "0") != "0" or t.get("tunnel") == "yes":
            continue
        if t.get("barrier") in ("wall", "retaining_wall", "fence", "gate", "hedge"):
            obstructions.append(LineString(list(map(xy,geom))).buffer(0.3))
            blocked.append(obstructions[-1])
        if not road:
            continue
        points = list(map(xy, geom))
        line = LineString(points)
        if road in ("steps", "footway", "path"):
            width = parse_length(t.get("width")) or 2.2
            obstructions.append(line.buffer(width/2))
            if t.get("footway") != "sidewalk":
                blocked.append(line.buffer(width/2+0.4))
            if t.get("footway") == "sidewalk" and t.get("surface") in ("brick", "bricks", "paving_stones"):
                sidewalks.append(points)
        if road in ROAD_WIDTHS and t.get("name"):
            width = _road_width(t, road)
            roads[t["name"]].append((line, width))
            pavement.append(line.buffer(width/2+0.2))
            if road == "residential" and all(inside(p) for p in geom):
                streets.append((line,width))
            if t.get("surface") == "unhewn_cobblestone":
                stone.append([*points[0], *points[-1], width])
        if road not in ("steps", "footway") or t.get("footway") in ("sidewalk", "crossing"):
            continue
        if line.length < 0.7:
            continue
        for i in (0, -1):
            ends[e["nodes"][i]] = points[i]
        if road == "steps" and t.get("covered") != "yes" and t.get("incline") != "0%":
            if t.get("incline") == "down":
                points.reverse()
            count = t.get("step_count", "")
            stairs.append(dict(id="w"+str(e["id"]), start=points[0], end=points[-1],
                               width=parse_length(t.get("width")) or 2.4,
                               steps=int(count) if count.isdigit() else 0,
                               rail=t.get("handrail") == "yes", centre=t.get("handrail:center") == "yes"))
    polys = [Polygon(list(map(xy, w["geometry"]))).buffer(0) for w in ways]
    tree = STRtree(polys)
    obstacles = STRtree(obstructions)
    entries = {}
    for i, (w, poly) in enumerate(zip(ways, polys)):
        t = w["tags"]
        if poly.geom_type != "Polygon" or poly.is_empty:
            continue
        key = "w"+str(w["id"])
        # Prefer explicit entrances, then the ends of approach paths. Only
        # infer doors on small, addressed residential buildings.
        for label, candidates in (("node", doors), ("path", ends)):
            for node in w["nodes"][:-1]:
                if node in candidates:
                    entries.setdefault(key, []).append(dict(at=candidates[node], source=label, node=node))
            if key in entries:
                break
        if key in entries or t.get("building") not in ("yes", "apartments", "house", "residential", "semidetached_house"):
            continue
        if not t.get("addr:housenumber") or t.get("amenity") or t.get("shop") or not 28 < poly.area < 330:
            continue
        choice = front(poly, roads.get(t.get("addr:street"), []))
        if not choice:
            continue
        _, edge, target, clearance = choice
        if clearance < 0 or clearance > 9 or edge.length > 18:
            continue
        # Offset toward an end of the rowhouse. Never cross a neighbour.
        at = edge.interpolate(min(1.42, edge.length/2))
        path = LineString([at, target])
        if any(j != i and polys[j].intersection(path).length > 0.1 for j in tree.query(path)):
            continue
        entry = dict(at=[round(at.x,2),round(at.y,2)], source="inferred", space=round(clearance,2))
        # Leave the mapped footway and at least 1.5 m beside the kerb free.
        # A fence is only a rendering suggestion. Never duplicate a mapped one.
        room = clearance - 1.5
        if len(obstacles):
            room = min(room, edge.distance(obstructions[obstacles.nearest(edge)]) - 0.15)
        if room >= 0.72:
            entry["yard"] = round(min(1.45, room), 2)
        entries[key] = [entry]
    blocked.extend(poly.buffer(1.05) for poly in polys)
    posts = curb_lamps(streets, pavement, blocked, lamps, entries)
    return dict(entries=entries, stairs=stairs, stone=stone, sidewalks=sidewalks, gas=gas, posts=posts)


if __name__ == "__main__":
    raw = Path("data/raw/boston")
    elements = json.loads((raw/"osm.json").read_text(encoding="utf-8"))["elements"]
    supplement = raw/"hill-entrances.json"
    if supplement.exists() and not any("entrance" in e.get("tags", {}) and e["type"] == "node"
                                       and inside(e) and e["tags"]["entrance"] == "main" for e in elements):
        elements += [dict(e, type="node") for e in json.loads(supplement.read_text())["elements"]]
    result = build(elements)
    Path("measured/frontages.json").write_text(json.dumps(result, separators=(",", ":"))+"\n", encoding="utf-8")
