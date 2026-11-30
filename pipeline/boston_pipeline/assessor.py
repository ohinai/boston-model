"""What buildings are made of, from the City of Boston's property assessment records.

Few OpenStreetMap buildings carry `building:colour` or `building:material`, so a wall's colour was a random pick by height
(`building_colours` in features.py): brick Beacon Hill and Back Bay came out as a mix of brick, stone and concrete. The City's
Assessing Department records the exterior finish (and, for larger buildings, the structure class) of every taxed parcel. This
module gives a building the finish of the parcel it stands on, as a `building:material` tag, so the same palettes and facade
shader that already exist draw it. It is switched on by `extra_sources = ["assessor"]` in the area's table in areas.toml and off
by deleting that word.

Sources, both on data.boston.gov under the Open Data Commons Public Domain Dedication and License (PDDL; the dataset pages state
"License: Open Data Commons Public Domain Dedication and License (PDDL)", and the CKAN records say `license_id` `odc-pddl`,
http://www.opendefinition.org/licenses/odc-pddl; read 30 November 2026), so there is no condition on use and the credit is a courtesy:

* "Property Assessment" (https://data.boston.gov/dataset/property-assessment), fiscal year 2026 file, one row per parcel and, for a
  condominium, one per unit. Joined to the outlines by `GIS_ID`. Read through the datastore's SQL endpoint
  (https://data.boston.gov/api/3/action/datastore_search_sql).
* "Parcels (2025)" (https://data.boston.gov/dataset/parcels-2025, which links to the service
  https://gisportal.boston.gov/arcgis/rest/services/Parcels/Parcels25/MapServer/0), the outlines, `map_par_id` being the same
  ten-character id as `GIS_ID`. The 2026 layer is on the same server but had no dataset page, and so no stated licence, when this
  was written; the 2025 one differs from it by four parcels in three thousand in the pilot area.

What the records hold, as checked on 30 November 2026:

* `EXT_FNISHED` (sic) is the exterior finish. Two coding schemes sit in one column, the old letters (`B - Brick/Stone`, `M - Vinyl`,
  `W - Wood Shake`, `F - Frame/Clapbrd`) and the newer numbers (`01 - Brick`, `02 - Stone`, `09 - Wood Siding`); both are read, by
  the code before the dash (`FINISH_MATERIALS`). 22,598 of 184,552 rows are empty. `STRUCTURE_CLASS` (`C - Brick/Concr`, `D -
  Wood/Frame`, `B - Reinf Concr`, `A - Struct Steel`, `E - Metal`) is filled only for larger and commercial buildings; it is the
  second source where a parcel has no finish.
* A condominium has one row per unit and a master row, all with the master parcel's `GIS_ID`. The parcel's finish is therefore the
  commonest among its rows.
* The table also holds owner names, mailing addresses and values. NONE of that is requested (see "Privacy" below).

Privacy. The query names its columns and groups the rows in the database, so only `GIS_ID`, `STRUCTURE_CLASS`, `EXT_FNISHED` and a
count per combination ever arrive; `assessment_rows` builds each row from `RECORD_KEYS` alone, and the cached file
(`assessor.json`) holds parcel ids, outlines and those three fields. No owner, address, value or date is read, stored or logged.

Rules (`apply_materials`): a building or building part with neither `building:colour` nor `building:material` (a fix or a mapper's
tag always wins), that is not a small structure (a garage or shed would take the house's finish), a roof alone, underground or an
open shelter, takes the material that covers most of its footprint, counting each parcel it overlaps by the area of overlap. At
least half of the building must lie on parcels with a known material (a street is not a parcel, so a building drawn across
the pavement keeps its guess). A parcel with several buildings gives each the same finish.
"""

from __future__ import annotations

import datetime
import http.client
import json
import time
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from shapely import STRtree
from shapely.geometry import Polygon

from . import brookline, world
from .features import DEFAULT_HEIGHTS, _is_underground, polygons_of

PARCELS_ENDPOINT = "https://gisportal.boston.gov/arcgis/rest/services/Parcels/Parcels25/MapServer/0/query"
ASSESSMENT_SQL = "https://data.boston.gov/api/3/action/datastore_search_sql"
ASSESSMENT_RESOURCE = "ee73430d-96c0-423e-ad21-c4cfb54c8961"  # "FY2026 Property Assessment Data"
FILE = "assessor.json"
CREDIT = "City of Boston Assessing Department"  # tiles.ASSESSOR_ATTRIBUTION says what for
SOURCE_TAG = "City of Boston property assessment (FY2026)"  # `building:material:source`
PAGE_SIZE = 2000
CHUNK = 250  # parcel ids per query of the assessment table
ATTEMPTS = 3
RETRY_PAUSE = 5
POLITE = 0.25  # seconds between requests
USER_AGENT = "city-model-pipeline/0.1"
MIN_COVER = 0.5  # the share of a building's footprint that must lie on parcels whose material is known
SMALL_KINDS = brookline.SMALL_KINDS
# The only keys a stored assessment row may have (besides its parcel `id`). Owner, address and value columns are never asked for,
# and `assessment_rows` builds each row from these three alone, so nothing else can reach the file.
RECORD_KEYS = ("finish", "structure", "n")

# Exterior finish: the code before the dash of `EXT_FNISHED` (old letters and new numbers) to a `building:material` value that
# MATERIAL_PALETTES in features.py understands. Siding is split into painted wood and vinyl-like cladding, which have a palette of
# their own: neither is red, so the facade shader draws them as plain walls, never as brick. A finish that says nothing about the
# wall ("O - Other", "P - Asphalt") is set aside.
FINISH_MATERIALS = {
    "01": "brick", "B": "brick", "V": "brick", "13": "brick",  # "B - Brick/Stone" is brick in practice; "V - Brck/Stn Venr" a veneer of it
    "02": "stone", "07": "stone",
    "03": "concrete", "04": "concrete", "05": "concrete", "12": "concrete", "14": "concrete", "K": "concrete",
    "G": "glass", "06": "glass",
    "08": "plaster", "S": "plaster",
    "09": "wood", "W": "wood", "F": "wood",
    "10": "vinyl", "M": "vinyl", "U": "vinyl", "A": "vinyl", "C": "vinyl", "16": "vinyl",
    "11": "metal", "15": "metal",
}
# Structure class, the second source for a parcel with no finish. Steel frame (A) says nothing about the skin.
STRUCTURE_MATERIALS = {"C": "brick", "B": "concrete", "D": "wood", "E": "metal"}


def _code(text) -> str | None:
    """The code of a value such as "01 - Brick" or "B - Brick/Stone"."""
    if not text:
        return None
    return str(text).split(" - ")[0].strip().upper() or None


def material_of(finish, structure) -> tuple[str | None, str | None]:
    """(material, rule) for one finish and one structure class: the finish if it says something, else the structure class."""
    if (found := FINISH_MATERIALS.get(_code(finish) or "")) is not None:
        return found, "finish"
    if (found := STRUCTURE_MATERIALS.get(_code(structure) or "")) is not None:
        return found, "structure"
    return None, None


def parcel_materials(records: list[dict]) -> dict[str, tuple[str, str]]:
    """{parcel id: (material, rule)} from stored rows `{id, finish, structure, n}`. The commonest finish among a parcel's rows
    (a condominium has a row per unit) decides; where none of its rows has a usable finish, the commonest structure class."""
    by_finish: dict[str, Counter] = defaultdict(Counter)
    by_structure: dict[str, Counter] = defaultdict(Counter)
    for row in records:
        count = int(row.get("n") or 1)
        finish, _ = material_of(row.get("finish"), None)
        structure, _ = material_of(None, row.get("structure"))
        if finish:
            by_finish[row["id"]][finish] += count
        if structure:
            by_structure[row["id"]][structure] += count
    out: dict[str, tuple[str, str]] = {}
    for ident in set(by_finish) | set(by_structure):
        if by_finish.get(ident):
            out[ident] = (by_finish[ident].most_common(1)[0][0], "finish")
        else:
            out[ident] = (by_structure[ident].most_common(1)[0][0], "structure")
    return out


# --------------------------------------------------------------------------------------------------- matching


def parcels(payload: dict) -> tuple[list[tuple[str, Polygon]], dict[str, tuple[str, str]], dict]:
    """The stored file as outlines in world metres, the material of each parcel that has one, and counts of what was set aside."""
    outlines: list[tuple[str, Polygon]] = []
    skipped: dict[str, int] = defaultdict(int)
    materials = parcel_materials(payload.get("records", []))
    for feature in payload.get("parcels", []):
        ident = feature.get("id")
        geometry = feature.get("geometry") or {}
        polygons = [geometry["coordinates"]] if geometry.get("type") == "Polygon" else geometry.get("coordinates", []) if geometry.get("type") == "MultiPolygon" else []
        if ident not in materials:
            skipped["parcel with no usable finish or structure class"] += 1
            continue
        for rings in polygons:
            projected = []
            for ring in rings:
                x, y = world.to_local(np.array([c[0] for c in ring], float), np.array([c[1] for c in ring], float))
                projected.append(list(zip(x.tolist(), y.tolist())))
            if projected and len(projected[0]) >= 4:
                outlines.extend((ident, polygon) for polygon in polygons_of(Polygon(projected[0], projected[1:])))
    return outlines, materials, dict(skipped)


def wants_material(tags: dict) -> bool:
    """Whether the records may give this building a material: it states no colour or material of its own, and is not a small
    structure whose type already says what it is, a roof alone, a shelter, or underground."""
    if "building" not in tags and "building:part" not in tags:
        return False
    kind = tags.get("building") or tags.get("building:part")
    if kind in ("no", "roof") or tags.get("amenity") == "shelter" or _is_underground(tags):
        return False
    if tags.get("building:colour") or tags.get("building:material"):
        return False  # a mapper's or a fix's word wins
    return DEFAULT_HEIGHTS.get(kind, SMALL_KINDS) >= SMALL_KINDS


def apply_materials(elements: list[dict], outlines: list[tuple[str, Polygon]], materials: dict[str, tuple[str, str]]) -> tuple[list[dict], dict]:
    """Elements with `building:material` and `building:material:source` added to the buildings that stand on parcels with a known
    material; the input is not changed. Returns the new list and counts: `buildings` looked at, `given`, `by_material`, `by_rule`
    (finish or structure), `kept_guess` (too little of the building on parcels with a material: `off_parcels`) and `unclear` (no
    parcel touches it)."""
    wanted = []
    for index, element in enumerate(elements):
        if element["type"] in ("way", "relation") and wants_material(element.get("tags") or {}):
            shape = brookline._building_shape(element)
            if shape is not None and shape.area >= 2.0:
                wanted.append((index, shape))
    stats = {
        "parcels": len(outlines), "buildings": len(wanted), "given": 0, "by_material": {}, "by_rule": {},
        "off_parcels": 0, "no_parcel": 0,
    }
    if not wanted or not outlines:
        stats["no_parcel"] = len(wanted)
        return elements, stats
    tree = STRtree([polygon for _, polygon in outlines])
    out = list(elements)
    by_material: Counter = Counter()
    by_rule: Counter = Counter()
    for index, shape in wanted:
        votes: Counter = Counter()
        rules: dict[str, Counter] = defaultdict(Counter)
        for j in tree.query(shape, predicate="intersects"):
            ident, polygon = outlines[int(j)]
            overlap = polygon.intersection(shape).area
            if overlap <= 0:
                continue
            material, rule = materials[ident]
            votes[material] += overlap
            rules[material][rule] += overlap
        if not votes:
            stats["no_parcel"] += 1
            continue
        if sum(votes.values()) < MIN_COVER * shape.area:
            stats["off_parcels"] += 1
            continue
        material = votes.most_common(1)[0][0]
        rule = rules[material].most_common(1)[0][0]
        tags = elements[index]["tags"]
        out[index] = {**elements[index], "tags": {**tags, "building:material": material, "building:material:source": SOURCE_TAG}}
        by_material[material] += 1
        by_rule[rule] += 1
        stats["given"] += 1
    stats["by_material"] = dict(by_material.most_common())
    stats["by_rule"] = dict(by_rule)
    return out, stats


# ------------------------------------------------------------------------------------------------- download


def _get_json(request: urllib.request.Request, what: str) -> dict:
    last_error: Exception | None = None
    for attempt in range(ATTEMPTS):
        if attempt:
            time.sleep(RETRY_PAUSE)
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return json.loads(response.read())
        except (OSError, http.client.HTTPException, ValueError) as error:
            print(f"  failed: {error}")
            last_error = error
    raise RuntimeError(f"{what} failed {ATTEMPTS} times; the last error was: {last_error}")


def _parcel_page(bbox_wsen, offset: int) -> tuple[list[dict], bool]:
    query = urllib.parse.urlencode({
        "where": "1=1", "geometry": ",".join(str(v) for v in bbox_wsen), "geometryType": "esriGeometryEnvelope", "inSR": 4326,
        "spatialRel": "esriSpatialRelIntersects", "outFields": "map_par_id", "outSR": 4326, "orderByFields": "objectid",
        "f": "geojson", "resultOffset": offset, "resultRecordCount": PAGE_SIZE,
    })
    print(f"querying the parcel outlines from record {offset} ...")
    reply = _get_json(urllib.request.Request(f"{PARCELS_ENDPOINT}?{query}", headers={"User-Agent": USER_AGENT}), "the City of Boston parcel layer")
    if "features" not in reply:
        raise RuntimeError(f"the City of Boston parcel layer: unexpected reply: {str(reply.get('error', reply))[:200]}")
    exceeded = reply.get("exceededTransferLimit") or (reply.get("properties") or {}).get("exceededTransferLimit")
    return reply["features"], bool(exceeded) or len(reply["features"]) >= PAGE_SIZE


def _round(coords, places=7):
    if isinstance(coords[0], (int, float)):
        return [round(coords[0], places), round(coords[1], places)]
    return [_round(c, places) for c in coords]


def assessment_rows(ids: list[str]) -> list[dict]:
    """Rows `{id, finish, structure, n}` for these parcel ids: the finish and structure class of the assessment, counted per
    combination in the database. Only those columns are named, so nothing else leaves the server."""
    inlist = ",".join("'" + i.replace("'", "") + "'" for i in ids)
    sql = (
        f'SELECT "GIS_ID" AS id, "EXT_FNISHED" AS finish, "STRUCTURE_CLASS" AS structure, count(*) AS n '
        f'FROM "{ASSESSMENT_RESOURCE}" WHERE "GIS_ID" IN ({inlist}) GROUP BY 1, 2, 3'
    )
    request = urllib.request.Request(
        ASSESSMENT_SQL, data=json.dumps({"sql": sql}).encode(), headers={"Content-Type": "application/json", "User-Agent": USER_AGENT}
    )
    reply = _get_json(request, "the City of Boston property assessment")
    if not reply.get("success"):
        raise RuntimeError(f"the City of Boston property assessment: unexpected reply: {str(reply)[:200]}")
    return [{"id": row["id"], "finish": row.get("finish"), "structure": row.get("structure"), "n": int(row["n"])} for row in reply["result"]["records"]]


def fetch(bbox_wsen: tuple[float, float, float, float], folder: Path, force: bool = False) -> Path:
    """Download the parcels for the box and their assessed finish into `folder`/assessor.json. Reuses the file unless forced."""
    dest = folder / FILE
    if dest.exists() and not force:
        print(f"using cached {dest} (pass --force to refresh)")
        return dest
    features: list[dict] = []
    while True:
        page, more = _parcel_page(bbox_wsen, len(features))
        features.extend(page)
        time.sleep(POLITE)
        if not page or not more:
            break
    kept = []
    for feature in features:
        ident = (feature.get("properties") or {}).get("map_par_id")
        geometry = feature.get("geometry")
        if ident and geometry:
            kept.append({"id": ident, "geometry": {"type": geometry["type"], "coordinates": _round(geometry["coordinates"])}})
    ids = sorted({f["id"] for f in kept})
    records: list[dict] = []
    for start in range(0, len(ids), CHUNK):
        print(f"querying the property assessment for parcels {start + 1} to {min(start + CHUNK, len(ids))} of {len(ids)} ...")
        records.extend(assessment_rows(ids[start : start + CHUNK]))
        time.sleep(POLITE)
    payload = {
        "source": {"parcels": PARCELS_ENDPOINT, "assessment": f"https://data.boston.gov/dataset/property-assessment (resource {ASSESSMENT_RESOURCE})"},
        "credit": CREDIT,
        "licence": "Open Data Commons Public Domain Dedication and License (PDDL), stated on data.boston.gov for both datasets",
        "fetched": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "bbox_wsen": list(bbox_wsen),
        "parcels": kept,
        "records": records,
    }
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {dest} ({len(kept)} parcels, {len(records)} assessment rows, {dest.stat().st_size / 1e6:.1f} MB)")
    return dest
