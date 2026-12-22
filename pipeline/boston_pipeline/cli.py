"""Command line entry point: `boston-pipeline fetch|build|inspect|info`."""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import tomllib
from pathlib import Path

from shapely.geometry import box

from . import assessor, brookline, city3d, cityheights, crowns, fixes, inventory, landcover, lidar, lookup, osm, world
from .features import Scene, building_height, classify
from .tiles import build, sea_polygons

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "web" / "public" / "tiles"
FIXES = ROOT / "fixes"
MEASURED = ROOT / "measured"  # the committed tables of heights measured from lidar (lidar.py)


def _areas() -> dict:
    return tomllib.loads((ROOT / "areas.toml").read_text(encoding="utf-8"))


def _area(name: str) -> dict:
    areas = _areas()
    if name not in areas:
        raise SystemExit(f"unknown area '{name}'; areas.toml defines: {', '.join(areas)}")
    return areas[name]


def _city3d_dir() -> Path:
    """Where the City of Boston's 3D model tiles and the models read from them are kept (shared by the areas)."""
    return ROOT / "data" / "city3d"


def _raw_path(name: str) -> Path:
    return ROOT / "data" / "raw" / name / "osm.json"


def _trees_path(name: str) -> Path:
    return ROOT / "data" / "raw" / name / "trees.json"


EXTRA_SOURCES = ("brookline", "city_heights", "city3d", "assessor", "lidar", "landcover")  # what an area's `extra_sources` in areas.toml may list


def _extra_sources(area: dict) -> list[str]:
    """The optional data sources an area asks for in areas.toml (`extra_sources = ["brookline"]`); none by default."""
    names = list(area.get("extra_sources", []))
    if unknown := [n for n in names if n not in EXTRA_SOURCES]:
        raise SystemExit(f"areas.toml: unknown extra_sources {unknown}; known: {', '.join(EXTRA_SOURCES)}")
    return names


def _scene(name: str, measured: bool = True) -> tuple[Scene, dict, fixes.Applied]:
    """Source data for an area with this repository's fixes applied, interpreted. `measured=False` leaves out the lidar heights
    (`boston-pipeline lidar` measures against the scene as it is without them)."""
    raw = _raw_path(name)
    if not raw.exists():
        raise SystemExit(f"{raw} not found; run `boston-pipeline fetch {name}` first")
    payload = osm.load(raw)
    elements = list(payload["elements"])
    trees = _trees_path(name)
    if trees.exists():
        elements += inventory.elements(json.loads(trees.read_text(encoding="utf-8")))
    else:
        print(f"{trees} not found; using OpenStreetMap trees only (run `boston-pipeline fetch {name}` for the city inventory)")
    # The Town of Brookline's layers, for an area that asks for them.
    town = False
    if "brookline" in _extra_sources(_area(name)):
        trees_file, buildings_file = (_raw_path(name).parent / f for f in (brookline.TREES_FILE, brookline.BUILDINGS_FILE))
        if trees_file.exists() and buildings_file.exists():
            elements += brookline.tree_elements(json.loads(trees_file.read_text(encoding="utf-8")))
            town_footprints = brookline.footprints(json.loads(buildings_file.read_text(encoding="utf-8")))
            town = True
        else:
            print(f"{trees_file.parent} has no Brookline files; run `boston-pipeline fetch {name}` to download the Town of Brookline's layers")
    # The City of Boston's building survey, for an area that asks for it.
    city = None
    if "city_heights" in _extra_sources(_area(name)):
        city_file = _raw_path(name).parent / cityheights.FILE
        if city_file.exists():
            city = cityheights.footprints(json.loads(city_file.read_text(encoding="utf-8")))
        else:
            print(f"{city_file} not found; run `boston-pipeline fetch {name}` to download the City of Boston's building heights")
    # The City of Boston's property assessment: what the walls are made of.
    parcels = None
    if "assessor" in _extra_sources(_area(name)):
        parcels_file = _raw_path(name).parent / assessor.FILE
        if parcels_file.exists():
            parcels = assessor.parcels(json.loads(parcels_file.read_text(encoding="utf-8")))
        else:
            print(f"{parcels_file} not found; run `boston-pipeline fetch {name}` to download the City of Boston's property assessment")
    try:
        loaded = fixes.load(FIXES)
        applied = fixes.apply(elements, loaded)
    except fixes.FixError as error:
        raise SystemExit(f"error in a fix file:\n  {error}") from error
    elements = applied.elements
    # The ids whose `height` a fix set or removed: on a tree, the only height that stands against a measured one (lidar.keeps_height).
    payload["fixed_heights"] = sorted(ident for ident, patch in loaded.patches.items() if "height" in patch["set"] or "height" in patch["unset"])
    fixed_crowns = frozenset(ident for ident, patch in loaded.patches.items() if "diameter_crown" in patch["set"] or "diameter_crown" in patch["unset"])
    if town:
        # After the fixes, so that a fix's `height` or `building:levels` is never overruled.
        elements, payload["brookline_heights"] = brookline.apply_heights(elements, town_footprints[0])
        payload["brookline_heights"]["set_aside"] = town_footprints[1]
    if city is not None:
        # After the fixes, so that a fix's `height` or `building:levels` is never overruled; before the Town's, which covers other buildings.
        elements, payload["city_heights"] = cityheights.apply_heights(elements, city[0])
        payload["city_heights"]["set_aside"] = city[1]
    if parcels is not None:
        # After the fixes, so that a fix's `building:colour` or `building:material` is never overruled; before classify, which reads it.
        elements, payload["assessor"] = assessor.apply_materials(elements, parcels[0], parcels[1])
        payload["assessor"]["set_aside"] = parcels[2]
    roof_table: dict = {}
    if measured and "lidar" in _extra_sources(_area(name)):
        # After everything else that states a height, and only for a building with none of its own, one that is still a guess.
        roof_table = lidar.read_buildings(MEASURED / lidar.BUILDING_TABLE)
        elements, payload["lidar_roofs"] = lidar.apply_buildings(elements, roof_table)
        payload["lidar_buildings"] = sum(payload["lidar_roofs"]["given"].values())
    scene = classify(elements)
    roofs = lidar.matched(scene.buildings, roof_table) if roof_table else {}  # {building id: its roof in the lidar of 2021}
    if city is not None:
        payload["city_steps"] = cityheights.step_buildings(scene, city[0])  # roofs that step, from the same parts (see tiers.py)
        if roofs:
            # A building rebuilt taller since the survey of 2010: after the tiers (the lidar is held against every roof the survey
            # found), before the 3D models (a model of 2011 is of the building that stood there before).
            tops = lidar.read_tops(MEASURED / lidar.BUILDING_TABLE)
            payload["lidar_rebuilt"] = lidar.apply_rebuilt(scene.buildings, roofs, tops)
    if "city3d" in _extra_sources(_area(name)):
        # The city's 3D models of its buildings: their real roofs (city3d.py), standing on the city's terrain mesh.
        models_file = _city3d_dir() / f"{name}.npz"
        if models_file.exists():
            models, payload["city3d_release"] = city3d.load(models_file)
            # Where the height the map states and the model disagree, the lidar's roof says which of them is of today's building.
            payload["city3d"] = city3d.apply(scene, models, city3d.load_terrain(models_file), roofs=roofs)
        else:
            print(f"{models_file} not found; run `boston-pipeline fetch {name}` to download the City of Boston's 3D models")
    if "lidar_rebuilt" in payload:
        # ... and one found lower, where no 3D model stands to bear the survey out: after the models are matched.
        payload["lidar_rebuilt"] = lidar.apply_rebuilt(scene.buildings, roofs, tops, lower=True) | {
            "taller": payload["lidar_rebuilt"]["taller"],
            "far from its storeys": payload["lidar_rebuilt"]["far from its storeys"],
        }
    # The tree counts travel with the source payload, for the build summary.
    payload["tree_counts"] = inventory.reconcile(scene, other=(brookline.TREE_PREFIX,) if town else ())
    if town:
        payload["brookline_tree_counts"] = inventory.reconcile(scene, brookline.TREE_PREFIX, other=("bprd:",), drop_in_parks=False)
    payload["trees_in_buildings"] = inventory.drop_trees_in_buildings(scene)  # after every inventory is in
    if measured and "lidar" in _extra_sources(_area(name)):
        # After the fixes, the inventories and the drops: a tree's own `height` (data or fix) wins, and only a surviving tree is looked up.
        table = lidar.read_trees(MEASURED / lidar.TREE_TABLE)
        payload["lidar_trees"] = lidar.apply_trees(scene.trees, table, payload["fixed_heights"])
        payload["lidar_rows"] = len(table)
        # Crown widths, after the heights: a crown is held against the tree's height (crowns.apply).
        payload["lidar_crowns"] = crowns.apply(scene.trees, crowns.read(MEASURED / crowns.TABLE), fixed_crowns)
    if "landcover" in _extra_sources(_area(name)):
        scene.green = landcover.Green.read(MEASURED / landcover.TABLE)  # which of the ground between the buildings is green (yards.py)
    return scene, payload, applied


def cmd_fetch(args) -> None:
    tiles = world.tiles_covering(tuple(_area(args.area)["bbox"]))
    # A margin so features straddling the outermost tiles arrive whole.
    bounds = world.lonlat_bounds(tiles, margin=60.0)
    osm.fetch_area(bounds, _raw_path(args.area), force=args.force)
    inventory.fetch(bounds, _trees_path(args.area), force=args.force)
    if "brookline" in _extra_sources(_area(args.area)):
        brookline.fetch(bounds, _raw_path(args.area).parent, force=args.force)
    if "city_heights" in _extra_sources(_area(args.area)):
        cityheights.fetch(bounds, _raw_path(args.area).parent, force=args.force)
    if "assessor" in _extra_sources(_area(args.area)):
        assessor.fetch(bounds, _raw_path(args.area).parent, force=args.force)
    if "city3d" in _extra_sources(_area(args.area)):
        city3d.fetch(tuple(_area(args.area)["bbox"]), _city3d_dir(), args.area, force=args.force)  # the area's own box, not the tiles' rounded one


def cmd_landcover(args) -> None:
    tiles = world.tiles_covering(tuple(_area(args.area)["bbox"]))
    bounds = landcover.area_bounds(tiles)
    print(f"measuring what grows between the buildings of {args.area} from {landcover.SURVEY} ...")
    table = landcover.measure(bounds, Path(args.folder), force=args.force)
    landcover.write(MEASURED / landcover.TABLE, table, bounds)
    print(f"{table.mean():.0%} of the area is green; written to measured/{landcover.TABLE}")


def _tiles_around(tiles: list[tuple[int, int]], lat: float, lon: float, size: float) -> list[tuple[int, int]]:
    """The tiles a square of `size` metres centred on a position touches: a part of an area, for looking at one place without building all of it."""
    x, y = world.to_local(lon, lat)
    half = size / 2.0
    near = []
    for tx, ty in tiles:
        x0, y0, x1, y1 = world.tile_bounds(tx, ty)
        if x0 < x + half and x1 > x - half and y0 < y + half and y1 > y - half:
            near.append((tx, ty))
    return near


def cmd_build(args) -> None:
    area = _area(args.area)
    scene, payload, applied = _scene(args.area)
    tiles = world.tiles_covering(tuple(area["bbox"]))
    if args.around:
        whole = len(tiles)
        tiles = _tiles_around(tiles, *_parse_position([args.around]), args.size)
        if not tiles:
            raise SystemExit(f"--around {args.around} is outside the {args.area} area")
        print(f"part of the area only: the {len(tiles)} of its {whole} tiles within {args.size:g} m of {args.around} (a full build leaves --around out)")
    out_dir = Path(args.out).resolve()
    if (out_dir / "tiles").exists():
        shutil.rmtree(out_dir / "tiles")
    print(f"building {len(tiles)} tiles into {out_dir} ...")
    stats = build(scene, tiles, out_dir, area, payload.get("osm3s", {}).get("timestamp_osm_base"))
    sources = stats["height_sources"]
    total = max(1, stats["buildings"])
    print(
        f"done: {stats['tiles']} tiles, {stats['triangles']:,} triangles, {stats['megabytes']} MB\n"
        f"  {stats['buildings']:,} buildings, {stats['trees']:,} trees, {stats['objects']:,} benches, lamps and monuments,"
        f" {stats['bridges']} raised footbridges, {stats.get('spans', 0)} raised road and rail bridges, {stats.get('barriers', 0):,} fences and walls,"
        f" {stats['streets']:,} street and path segments\n"
        "  building heights: "
        + ", ".join(
            f"{sources.get(k, 0) * 100 // total}% from {k}" for k in ("height", "levels", "default", "override", "town", "city", "lidar") if k not in ("town", "city", "lidar") or sources.get(k)
        )
        + f"\n  fixes applied: {applied.patched} changed, {applied.removed} removed, {applied.added} added"
    )
    if steps := payload.get("city_steps"):
        print(
            f"  Stepped roofs from the City of Boston's parts: {steps['stepped']:,} of {steps['looked_at']:,} buildings drawn as tiers"
            f" (roofs per building: {steps['levels']})"
        )
    if models := payload.get("city3d"):
        print(
            f"  City of Boston 3D models: {models['drawn']:,} of {models['models']:,} buildings drawn from their model ({models['pitched']:,} with pitched roofs,"
            f" {models['stepped']:,} stepped), {models['absorbed']:,} more covered by them, {models['remainders']:,} with a wing the models leave drawn as a block; set aside: {models['no building under']:,} with no building of the map under them,"
            f" {models['height disagrees']:,} whose height disagrees, {models['no ground']:,} with no ground, {models['duplicate']:,} twins, {models['outline not covered']:,} with the outline not covered)"
        )
    if materials := payload.get("assessor"):
        print(
            f"  City of Boston property assessment: {materials['given']:,} of {materials['buildings']:,} buildings given a wall material from their parcel"
            f" ({', '.join(f'{n:,} {m}' for m, n in materials['by_material'].items())}; by rule: {materials['by_rule']};"
            f" set aside: {materials['off_parcels']:,} mostly off the parcels, {materials['no_parcel']:,} on none, {materials['set_aside']})"
        )
    if survey := payload.get("city_heights"):
        print(
            f"  City of Boston survey: {survey['given']:,} building heights from the roof-break parts ({survey['over_levels']:,} replace a count of levels;"
            f" {survey['kept_levels']:,} keep their levels because the survey disagrees by more than a third; {survey['parts']:,} usable parts, set aside: {survey['set_aside']})"
        )
    if heights := payload.get("brookline_heights"):
        print(
            f"  Brookline: {heights['given']:,} building heights from the Town's footprints"
            f" ({heights['from_outbuilding']:,} outbuildings; {heights['footprints']:,} usable footprints, set aside: {heights['set_aside']})"
        )
    if "lidar_trees" in payload:
        print(
            f"  USGS lidar 2021: {payload['lidar_trees']:,} of {stats['trees']:,} trees took a measured height ({payload['lidar_rows']:,} rows in measured/{lidar.TREE_TABLE})"
            f" and {payload.get('lidar_crowns', 0):,} a measured crown width,"
            f" {payload.get('lidar_buildings', 0):,} buildings a measured roof"
            + (
                f" ({roofs['given']['default']:,} from a guess by type, {roofs['given']['levels']:,} from a count of storeys; set aside: {roofs['set_aside'] or 'none'})"
                if (roofs := payload.get("lidar_roofs")) else ""
            )
            + (
                f"; {rebuilt['taller'] + rebuilt['lower']:,} surveyed buildings rebuilt since 2010 took the lidar's roof ({rebuilt['taller']:,} taller, {rebuilt['lower']:,} lower;"
                f" {rebuilt['far from its storeys']:,} left as surveyed because their storeys disagree with the lidar)"
                if (rebuilt := payload.get("lidar_rebuilt")) else ""
            )
            + (f"; {models['settled by lidar']:,} 3D models kept where the lidar bears out the model against the height the map states" if (models := payload.get("city3d")) else "")
        )
    counts = payload["tree_counts"]
    if counts["inventory"]:
        print(
            f"  trees: {counts['inventory']:,} from the city inventory, {counts['kept_osm']:,} from OpenStreetMap only"
            f" ({counts['merged']:,} duplicates merged, {counts['dropped']:,} dropped)"
            + (f", {counts['added']:,} added by fixes" if counts.get("added") else "")
        )
    if town := payload.get("brookline_tree_counts"):
        print(f"  Brookline trees: {town['inventory']:,} from the Town's inventory, {town['merged']:,} merged with OpenStreetMap trees (the rest of OpenStreetMap's are kept)")
    if payload.get("trees_in_buildings"):
        print(f"  {payload['trees_in_buildings']:,} trees dropped because they stand inside a building's outline")
    if applied.unmatched:
        print(
            f"  {len(applied.unmatched)} fixes name features this area does not contain "
            f"(outside the area, or the id has changed): {', '.join(applied.unmatched[:12])}"
        )


def _parse_position(words: list[str]) -> tuple[float, float]:
    numbers = [float(n) for n in re.findall(r"-?\d+(?:\.\d+)?", " ".join(words))]
    if len(numbers) != 2:
        raise SystemExit("give a position as latitude and longitude, for example: inspect 42.35606,-71.06262")
    lat, lon = numbers
    if lat < 0 < lon:  # given as lon, lat
        lat, lon = lon, lat
    return lat, lon


def cmd_lidar(args) -> None:
    """Measure every tree's height, and the roof of every building that stands on the ground, from the USGS lidar point cloud."""
    import zlib

    from collections import defaultdict

    from shapely.ops import unary_union

    from . import trees as tree_module

    area = _area(args.area)
    scene, payload, _ = _scene(args.area, measured=False)
    fixed = payload["fixed_heights"]
    folder = Path(args.folder)
    bbox = tuple(area["bbox"])
    files = lidar.fetch(bbox, folder) if not args.no_fetch else sorted(folder.glob(f"*{lidar.SURVEY}*.laz"))
    if not files:
        raise SystemExit(f"no tiles in {folder}")
    tiles = world.tiles_covering(bbox)  # a scene holds every fix in the repository, whatever the area: only what the area's tiles hold is measured
    x0, y0 = min(t[0] for t in tiles) * world.TILE_SIZE, min(t[1] for t in tiles) * world.TILE_SIZE
    x1, y1 = (max(t[0] for t in tiles) + 1) * world.TILE_SIZE, (max(t[1] for t in tiles) + 1) * world.TILE_SIZE
    targets = []
    for tree in scene.trees:
        if not (x0 <= tree.x < x1 and y0 <= tree.y < y1):
            continue
        # What the tree would be without a height the data came with (a fix's height stands: see lidar.keeps_height).
        tags = tree.tags if lidar.keeps_height(tree, fixed) else {k: v for k, v in tree.tags.items() if k != "height"}
        shape = tree_module.describe(tags, zlib.crc32(tree.id.encode()))
        girth = tree_module._number(tree.tags.get("circumference"))
        trunk = girth / math.pi * 100 if girth is not None and 0.05 <= girth <= 8 else None  # as trees.describe reads it
        botanical = (tree.tags.get("species") or tree.tags.get("taxon") or "").strip().lower()
        row = tree_module.GENERA.get((botanical.split(" ")[0] if botanical else (tree.tags.get("genus") or "")).strip().capitalize())
        special = next((v for k, v in sorted(tree_module.SPECIES.items(), key=lambda kv: -len(kv[0])) if botanical.startswith(k)), None)
        mature = (special or row or (None, None))[1]
        crown = tree_module._number(tree.tags.get("diameter_crown")) if mature is None else None
        targets.append(
            lidar.Tree(tree.id, tree.x, tree.y, None if shape.measured else shape.height, shape.crown_width, lidar.tallest(mature, crown), trunk)
        )
    # Every building and part that stands on the ground and is drawn as a flat roof: a pitched roof's median is not the height its tags mean.
    # A building of several polygons (a multipolygon) is one footprint.
    shapes: dict[str, list] = defaultdict(list)
    for b in scene.buildings:
        if b.min_height < 0.5 and b.roof is None and b.polygon.geom_type == "Polygon" and x0 <= b.polygon.centroid.x < x1 and y0 <= b.polygon.centroid.y < y1:
            shapes[b.id].append(b.polygon)
    footprints = [
        lidar.Footprint(ident, polygons[0] if len(polygons) == 1 else unary_union(polygons))
        for ident, polygons in shapes.items() if sum(p.area for p in polygons) >= lidar.MIN_BUILDING_AREA
    ]
    survey = lidar.Survey(targets, footprints)
    print(f"{len(targets):,} trees and {len(footprints):,} buildings to measure on {len(files)} tiles")
    lidar.measure(survey, files)
    results, aside = survey.trees()
    roofs, roofs_aside = survey.buildings((50, lidar.TOP_PERCENTILE, 100))
    out = Path(args.out)
    lidar.write_trees(out / lidar.TREE_TABLE, results)
    lidar.write_buildings(out / lidar.BUILDING_TABLE, roofs)
    report = {
        "trees": len(targets), "measured": len(results), "buildings_measured": len(roofs), "skipped": dict(survey.skipped),
        "points_kept": survey.points,
    }
    del survey  # the points of every roof: the crowns need the room
    if not args.no_crowns:
        # The crown widths of the trees just measured (crowns.py): the tiles are read again, keeping the returns round the trees.
        heights = {r.id: (r.x, r.y, r.height) for r in results}
        canopy = crowns.survey(scene, heights, (x0, y0, x1, y1), files)
        widths, widths_aside = canopy.crowns()
        crowns.write(out / crowns.TABLE, widths)
        report["crowns_measured"] = len(widths)
        report["crowns_skipped"] = {k: v for k, v in canopy.skipped.items() if k.startswith("crown: ")}
        del canopy
    print(json.dumps(report, indent=1))
    if args.details:
        # What each building's own sources say, for the comparison with the lidar (the stated height is the tag, whatever the tiers or a model did to it).
        stated = {}
        for b in scene.buildings:
            stated[b.id] = {"stated": round(building_height(b.tags)[0], 1), "source": b.height_source, "name": b.tags.get("name"), "part": b.part}
        detail = Path(args.details)
        detail.parent.mkdir(parents=True, exist_ok=True)
        detail.write_text(json.dumps({
            "report": report,
            "trees": [{"id": r.id, "x": r.x, "y": r.y, "height": r.height, "returns": r.returns, **r.details} for r in results],
            "trees_aside": [{"id": r.id, "x": r.x, "y": r.y, **r.details} for r in aside],
            "buildings": [{"id": r.id, "x": r.x, "y": r.y, "height": r.height, "returns": r.returns, **r.details, **stated[r.id]} for r in roofs],
            "buildings_aside": [{"id": r.id, **r.details} for r in roofs_aside],
            "estimates": {t.id: t.estimate for t in targets},
        }), encoding="utf-8")
        print(f"details in {detail}")


def cmd_inspect(args) -> None:
    lat, lon = _parse_position(args.position)
    names = [args.area] if args.area else [
        name for name, area in _areas().items() if area["bbox"][0] <= lon <= area["bbox"][2] and area["bbox"][1] <= lat <= area["bbox"][3]
    ]
    if not names:
        raise SystemExit(f"{lat}, {lon} is outside every area in areas.toml")
    scene, _, _ = _scene(names[0])
    tiles = world.tiles_covering(tuple(_area(names[0])["bbox"]))
    extent = box(
        min(t[0] for t in tiles) * world.TILE_SIZE,
        min(t[1] for t in tiles) * world.TILE_SIZE,
        (max(t[0] for t in tiles) + 1) * world.TILE_SIZE,
        (max(t[1] for t in tiles) + 1) * world.TILE_SIZE,
    )
    x, y = (float(v) for v in world.to_local(lon, lat))
    report = lookup.inspect(scene, x, y, args.radius, sea_polygons(scene.coastlines, extent))
    print(json.dumps(report, indent=1) if args.json else lookup.format_report(report, args.radius))


def cmd_audit(args) -> None:
    from . import audit
    from .tiles import prepare

    if bool(args.park) == bool(args.around):
        raise SystemExit("give exactly one of --park NAME or --around LAT,LON")
    area = _area(args.area)
    scene, _, _ = _scene(args.area)
    if args.park:
        geometry = audit.park_geometry(scene, args.park)
    else:
        lat, lon = _parse_position([args.around])
        geometry = audit.square_around(lat, lon, args.size)
    # Which footbridges are raised is decided while preparing tiles, so ask the same code.
    ctx = prepare(scene, world.tiles_covering(tuple(area["bbox"])))
    decks = [pair for pairs in ctx.decks.values() for pair in pairs]
    audit.run(
        args.area, scene, geometry, decks, ROOT / "data" / "raw" / args.area, Path(args.out), args.cell, args.pixels, args.force,
        canopy=not args.no_canopy,
    )


def cmd_ground(args) -> None:
    from . import audit, ground

    _area(args.area)
    scene, _, _ = _scene(args.area)
    geometry = audit.park_geometry(scene, args.park)
    ground.run(
        args.area, args.park, geometry, ROOT / "data" / "raw" / args.area, Path(args.out), ROOT / "web" / "dist",
        limit=args.limit, force=args.force, do_capture=not args.no_capture,
    )


def cmd_info(_args) -> None:
    lon, lat = (float(v) for v in world.to_lonlat(0.0, 0.0))
    print(f"world CRS      {world.WORLD_CRS}")
    print(f"origin         E {world.ORIGIN_E:.0f}  N {world.ORIGIN_N:.0f}  (lat {lat:.6f}, lon {lon:.6f})")
    print(f"tile size      {world.TILE_SIZE:.0f} m")
    for name, area in _areas().items():
        tiles = world.tiles_covering(tuple(area["bbox"]))
        print(f"area {name:<10}{len(tiles)} tiles, x {tiles[0][0]}..{tiles[-1][0]}, y {tiles[0][1]}..{tiles[-1][1]}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="boston-pipeline", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    fetch = commands.add_parser("fetch", help="download source data for an area")
    fetch.add_argument("area")
    fetch.add_argument("--force", action="store_true", help="re-download even if cached")
    fetch.set_defaults(run=cmd_fetch)

    build_cmd = commands.add_parser("build", help="build 3D tiles for an area")
    build_cmd.add_argument("area")
    build_cmd.add_argument("--out", default=DEFAULT_OUT, help="output directory (default: web/public/tiles)")
    build_cmd.add_argument("--around", help="build only the tiles round LAT,LON (for looking at one place quickly; the published site needs a full build)")
    build_cmd.add_argument("--size", type=float, default=800.0, help="side of the --around square, in metres")
    build_cmd.set_defaults(run=cmd_build)

    inspect = commands.add_parser(
        "inspect", help="list the source features at a position, with ids and tags (start here when fixing a note)"
    )
    inspect.add_argument("position", nargs="+", help="latitude and longitude, e.g. 42.35606,-71.06262")
    inspect.add_argument("--radius", type=float, default=10.0, help="how far around the point to look, in metres")
    inspect.add_argument("--area", help="area name (default: the area containing the point)")
    inspect.add_argument("--json", action="store_true", help="print machine-readable JSON")
    inspect.set_defaults(run=cmd_inspect)

    audit = commands.add_parser(
        "audit", help="draw the model over an aerial photograph, cell by cell, to spot where it is wrong"
    )
    audit.add_argument("area")
    audit.add_argument("--park", help="audit every cell overlapping the park with this name")
    audit.add_argument("--around", help="audit a square centred on LAT,LON")
    audit.add_argument("--size", type=float, default=240.0, help="side of the --around square, in metres")
    audit.add_argument("--cell", type=float, default=120.0, help="side of a cell, in metres")
    audit.add_argument("--pixels", type=int, default=1000, help="width and height of each picture")
    audit.add_argument("--out", default=ROOT / "data" / "audit", help="output directory (default: data/audit)")
    audit.add_argument("--force", action="store_true", help="download the photographs again")
    audit.add_argument("--no-canopy", action="store_true", help="skip the canopy picture (proposed trees, measured crowns)")
    audit.set_defaults(run=cmd_audit)

    ground = commands.add_parser(
        "ground", help="lay ground-level photographs of a park beside the model's views from the same spots"
    )
    ground.add_argument("area")
    ground.add_argument("--park", required=True, help="name of the park, as in the data")
    ground.add_argument("--limit", type=int, default=40, help="most photographs to use (default: 40)")
    ground.add_argument("--out", default=ROOT / "data" / "ground", help="output directory (default: data/ground)")
    ground.add_argument("--force", action="store_true", help="query and download again, and capture every view again")
    ground.add_argument("--no-capture", action="store_true", help="write the photographs and sheets without the model's pictures")
    ground.set_defaults(run=cmd_ground)

    measure = commands.add_parser(
        "lidar", help="measure tree heights and crown widths and every building's roof height from the USGS lidar survey into measured/ (needs the lidar extra)"
    )
    measure.add_argument("area")
    measure.add_argument("--folder", default=ROOT / "data" / "lidar", help="where the survey's tiles are kept (default: data/lidar)")
    measure.add_argument("--out", default=MEASURED, help="where the tables are written (default: measured/)")
    measure.add_argument("--no-fetch", action="store_true", help="use the tiles already in the folder; ask the National Map for nothing")
    measure.add_argument("--no-crowns", action="store_true", help="measure heights only: leave the crown widths (a second reading of the tiles) and their table alone")
    measure.add_argument("--details", help="also write every measurement, and every reason for setting one aside, to this JSON file")
    measure.set_defaults(run=cmd_lidar)

    cover = commands.add_parser("landcover", help="measure which ground is green from the USGS NAIP aerial survey into measured/ (needs Pillow, in the dev extra)")
    cover.add_argument("area")
    cover.add_argument("--folder", default=ROOT / "data" / "landcover", help="where the pictures are kept (default: data/landcover)")
    cover.add_argument("--force", action="store_true", help="download the pictures again")
    cover.set_defaults(run=cmd_landcover)

    commands.add_parser("info", help="print the world frame and areas").set_defaults(run=cmd_info)
    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
