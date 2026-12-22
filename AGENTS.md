# Working on Boston Model with an AI assistant

This file is for coding assistants (and the people directing them). It explains
how to turn a note about something wrong in the model into a fix.

## What this project is

A walkable 3D model of Boston that should feel realistic at eye level. It is
generated: a Python pipeline turns downloaded map data plus the files in
`fixes/` into 3D tiles, and a browser viewer shows them. Nobody edits 3D scenes
by hand.

**All corrections go through this repository**, as files in `fixes/` or as
changes to the pipeline. Do not send contributors to edit OpenStreetMap.

The current priority is parks and gardens: Boston Common and the Public Garden
first. See [docs/ROADMAP.md](docs/ROADMAP.md).

## Setup and commands

```sh
python -m venv .venv
.venv\Scripts\activate               # Windows; elsewhere: source .venv/bin/activate
pip install -e "./pipeline[dev]"      # the dev extra includes Pillow, which audit needs
boston-pipeline fetch pilot          # download source data once (cached in data/)
boston-pipeline build pilot          # build tiles into web/public/tiles
boston-pipeline fetch boston         # the published area, Back Bay to the Brookline Reservoir and Coolidge Corner: 495 tiles, fetched in strips (a few minutes); also downloads the Town of Brookline's two layers, the City of Boston's building survey and the City's 3D building models and terrain mesh (22 tiles of the city's grid, about 300 MB, kept once in data/city3d/ whatever the area; reading them into one cache takes a few minutes). After changing an area's bbox fetch with --force: the cache does not know the box
boston-pipeline build boston         # writes the same web/public/tiles; the pilot's tiles come out identical
boston-pipeline build boston --around 42.3467,-71.0972 --size 700 --out DIR   # only the tiles round one place (16 here, two minutes), for looking at a change quickly; give it its own --out, never the published tiles
boston-pipeline inspect LAT,LON      # what is at a spot, with ids and tags
boston-pipeline audit pilot --park "Boston Public Garden"   # model drawn on aerial photographs (see below)
boston-pipeline ground pilot --park "Boston Public Garden"  # photographs beside the model's views from the same spots (see below)
boston-pipeline lidar boston         # measure tree heights, crown widths and every flat roof from the USGS lidar into measured/ (needs pip install -e "./pipeline[lidar]"; downloads 3.2 GB of point cloud into data/lidar/, slowly, then takes about 25 minutes and 16 GB of memory). The build needs neither: it reads measured/*.csv
boston-pipeline landcover boston     # which ground is green, from the USGS NAIP aerial survey's near-infrared band, into measured/ground_green.npz (about 60 MB of pictures into data/landcover/). The build reads the committed table
pytest pipeline                      # pipeline tests

cd web && npm install
npm run dev                          # viewer at http://localhost:5173
npm run build                        # type-check and build the viewer
node --test tests/*.test.mjs         # viewer tests
```

## Notes and tickets

People walking the model press `N` to leave a note. It becomes a GitHub issue
labelled `note`. List them with `gh issue list --label note`.

Each ticket ends with a JSON block (it contains `"boston_note": 1`):

| Field | Meaning |
|---|---|
| `standing` | Where the author stood. `lat`, `lon`; `x`, `y`, `z` in world metres (east, north, up); `heading` in degrees clockwise from north; `pitch` in degrees above the horizon; `flying`. |
| `looking_at` | The first thing straight ahead of them: its position, `distance`, the `layer` it is drawn in, and for buildings the `building` id, name and height. For a tree, bench, lamp post, statue, bridge and the like it also has `object`: `id`, `kind`, and `name` and `species` where known. Absent if they were looking at the sky. |
| `park` | The named park, garden or playground the author stood in, if any. |
| `tile` | The tile they stood in, as `[i, j]`; its files are `web/public/tiles/tiles/i_j.glb` and `.json`. |
| `street`, `near` | Human-readable place names. |
| `link` | Opens the viewer at the same position and view. |
| `data`, `build` | Source-data timestamp and viewer commit the author was seeing. |

The note is usually about `looking_at`, not about where the author stood.

## Fixing a note

1. **Read it.** `gh issue view <number>`. Read the text, then the JSON block.
2. **Look at the data there.**
   `boston-pipeline inspect <looking_at.lat>,<looking_at.lon>` (fall back to
   `standing`; widen with `--radius 30`; add `--json` for full tags). This lists
   every source feature at and near the spot with its id, its tags, and which
   layer it is drawn in. That includes trees (OpenStreetMap or city inventory),
   benches, lamps and statues.
3. **Decide what kind of problem it is.** This matters more than anything else:

   | What is wrong | Where the fix goes |
   |---|---|
   | The data is wrong or missing for one place: a wrong height, a missing path, a pond with the wrong outline, a tree that is gone | A file in `fixes/` |
   | The data is right but drawn wrongly everywhere: all paths too wide, lawns the wrong colour | `pipeline/boston_pipeline/features.py` (interpretation) or `tiles.py` (geometry) |
   | The data has it but nothing draws it: signs, kiosks, steps as steps | New interpretation in `features.py` and geometry in `tiles.py` (or a module like `furniture.py` or `barriers.py`), with a test |
   | It is about look or behaviour in the browser: lighting, shading, controls | `web/src/` |

   If a note needs a pipeline change, say so on the ticket rather than faking it
   with a one-off fix file.

   Trees are a data problem, so they go in `fixes/` by id (see "Fixing a tree"
   below). Fences, walls, hedges, chains, guard rails, kerbs and bollards are
   downloaded and drawn, so a wrong or missing one is a fix file with ordinary
   `barrier=` tags. Gates are drawn open; a wrong or missing one is a fix with
   ordinary `barrier=gate` tags (a `.geojson` line across the opening).

   A bench that faces the wrong way is a data problem too. Which way an
   unmarked bench faces is a guess (see the table of what is drawn), so set
   `direction` on it by id in a `.toml` file: degrees clockwise from north, or
   a compass point such as `NE`, the way a person sitting on it looks.
4. **Write the fix.** [fixes/README.md](fixes/README.md) has both formats:
   `.toml` to change or delete an existing feature by id, `.geojson` to add or
   redraw one. Every entry needs a `why`.
5. **Rebuild and check.** `boston-pipeline build pilot` prints how many fixes
   applied and warns about any that matched nothing. Run `inspect` again at the
   same spot. Then open the note's `link` against the local viewer: keep
   everything from `#` onward and put `http://localhost:5173/` in front.
6. **Test.** `pytest pipeline`, and `npm run build` in `web/` if you touched it.
7. **Open a pull request** whose description says `Fixes #<number>` and where
   the correct information came from.

## Checking the model against photographs

Notes are not the only way to find mistakes. `boston-pipeline audit` draws the
model on top of an aerial photograph so that a person or an assistant can see
where the two disagree.

```sh
boston-pipeline audit pilot --park "Boston Public Garden"     # or: --around LAT,LON --size METRES
```

It writes one folder per 120 m cell under `data/audit/pilot/`:

| File | What it is |
|---|---|
| `aerial.jpg` | The photograph, north up, in the model's own projection |
| `overlay.jpg` | The photograph with the model drawn on it: numbered tree crowns, path edges, planted beds, water, raised footbridges, buildings, furniture |
| `canopy.jpg` | The photograph with the detected tree canopy outlined (not written with `--no-canopy`) |
| `features.json` | What each number and outline is, and the cell's bounds and `metres_per_pixel` |

The audit also finds tree canopy in the survey's near-infrared band. It
proposes a tree (`C1`, `C2`, ...) where a compact crown stands with no tree in
the data, and measures the crown width of trees that stand alone. It cannot
separate trees inside dense canopy, reads deep shade as canopy and very light
foliage as lawn, so treat every proposal and measurement as a suggestion.

In Claude Code, `/audit "Boston Public Garden"` checks each cell and writes a
`findings.json` beside it, with a verdict on every proposal and measurement.
[.claude/commands/audit.md](.claude/commands/audit.md) is the procedure and the
format of that file. It is written so that a cheaper model can do the checking.

Checking and fixing are separate steps. The audit never changes the model. Look
again at each confident finding, then write it up as a file in `fixes/` as
described above. Cite the photograph in `why`, with its source and date (see
below), and say how it was measured.

### From the ground

The aerial audit cannot show what a walker sees. `boston-pipeline ground` finds
openly licensed, geotagged photographs taken inside a park on Wikimedia
Commons (JPEG, 2015 or later, thinned so the park is covered evenly) and
gets pictures of the model from each photograph's position, standing on the
ground.

```sh
boston-pipeline build pilot                 # the tiles must be current
cd web && npm run build && cd ..            # the pictures are taken with the built viewer (web/dist)
boston-pipeline ground pilot --park "Boston Public Garden"   # options: --limit 40, --no-capture, --force
```

It writes one folder per photograph under `data/ground/pilot/`:

| File | What it is |
|---|---|
| `photo.jpg` | The photograph |
| `model_<heading>.jpg` | The model from the same spot, looking that way (degrees clockwise from north). Three views around the camera's direction if the photograph recorded one, otherwise six all round |
| `sheet.jpg` | The photograph above the model's views |
| `info.json` | Author, licence, date, position, and the camera direction if recorded |

The viewer pictures need a Chrome, Edge or Chromium already installed on the
machine (set `BOSTON_BROWSER` to its path if it is not found). Nothing else is
installed. `--no-capture` writes the photographs and sheets alone. Every park's
sheets land in the same folder and the last run's `index.json` wins, so give a
second park its own folder (`--out data/ground-common`). Wikimedia answers a
fast client with "429 Too Many Requests": the search waits and tries again,
and a search that still fails carries on from where it stopped the next time.

In Claude Code, `/ground "Boston Public Garden"` checks each sheet and writes a
`findings.json` beside it. [.claude/commands/ground.md](.claude/commands/ground.md)
is the procedure and the format of that file.

Most findings point at something the pipeline does not draw yet (fences,
railings, gates, the look of a bench or a bridge), not at one wrong fact. They
never become fixes by themselves. The photographs are visual reference only, so
a finding shows what to look into, and the fix needs a source the project may
use as data (see below). `info.json` keeps each photograph's licence and author.

### Working out coordinates

Fix files use longitude and latitude. To place something relative to a note,
work in world metres and convert:

```sh
python -c "from boston_pipeline import world; print(world.to_lonlat(-595.5, -491.7))"   # (lon, lat)
python -c "from boston_pipeline import world; print(world.to_local(-71.0702, 42.3544))" # (x, y)
```

Heading 0 is north (+y), 90 is east (+x). A point `d` metres ahead of someone
at `(x, y)` facing `heading` is `(x + d·sin(heading), y + d·cos(heading))`.

The geometry of existing features is in `data/raw/pilot/osm.json` (Overpass
JSON: each element has `type`, `id`, `tags` and `geometry`).

### Where correct information may come from

The contributor's own observation and photos, and the open sources listed in
[docs/DATA_SOURCES.md](docs/DATA_SOURCES.md), including the City of Boston tree
inventory (ids like `bprd:1416`) and, in the `boston` area, the Town of Brookline's
tree inventory and building footprints (ids like `brk:8838`; used on the project
owner's decision although they state no licence: docs/DATA_SOURCES.md) and the City of Boston
Planning Department's building survey (heights; PDDL) and 3D building models (roofs; PDDL). The USGS lidar point cloud of spring 2021
(MA_CentralEastern_2021_B21; public domain, credit the USGS 3D Elevation Program) may be used as data for heights and crown widths: of trees, roofs and
monuments (`boston-pipeline lidar`, and by hand for a single monument or a bridge: say which returns in `why`). Wikidata (CC0) may be used for what kind of thing a named structure is (an arch bridge, a girder bridge): give the item's id in `why`. Two aerial surveys may be used as data:
USGS NAIP, 7 July 2023, leaf-on (what `audit` draws on), and MassGIS aerial
imagery, 15 cm, leaf-off, spring 2019 to 2025. Name the survey and date in
`why`, and credit MassGIS when using its imagery. Ground photographs, including openly licensed ones,
are visual reference only: look at them, but do not use them as textures or as
data. Never Google Maps, Street View or Google Earth. If the note does not say
how the author knows, ask on the ticket before inventing detail.

### Fixing a tree

Trees come from the city inventory (`bprd:<n>`), the Town of Brookline's inventory
(`brk:<n>`, Brookline only) and from OpenStreetMap (`n<n>`);
`inspect` shows both. A tree's height is measured from the USGS lidar where
`measured/tree_heights.csv` has a row for it (three trees in four), and its
crown width where the tree stands clear enough of its neighbours to measure
(`measured/crown_widths.csv`, one tree in six); other heights and crown widths
are estimated from species and trunk size, so they are often a little off.

- A tree that is gone: delete it by id in a `.toml` file.
- A wrong species: set `species` (botanical, for example `Quercus palustris`)
  and `species:en` (the common name, `Pin oak`). The species decides the shape.
- A measured size: set `height` or `diameter_crown` (metres) on the tree. A
  tree with a `diameter_crown` and neither `height` nor a trunk size gets its
  height from the crown, so a tree seen only in a photograph looks right. Tree
  heights cannot be read from aerial photographs. A `height` set in a fix
  overrules the lidar's measurement (a `height` that came with OpenStreetMap
  does not: it is a mapper's round number), so set one where the lidar is wrong:
  a tree planted or cut since spring 2021, or one that stands under another. A
  `diameter_crown` on the tree (a fix's, or one that came with the data) stands
  against the lidar's crown width in the same way.
- A missing tree: add a `.geojson` point tagged `natural=tree`, with `species`
  and `circumference` if known.

## What the pipeline draws today

Tags not listed here are kept in the data and ignored when drawing.

| Thing | Tags read |
|---|---|
| Buildings | `building`, `building:part`, `height`, `building:levels`, `min_height`, `building:min_level`, `building:colour`, `roof:colour`, `building:material`. A building mapped twice, as a multipolygon relation and as that relation's own outline way tagged `building` too, is drawn once, as the relation (`features._drop_doubled_outlines`; seven in `boston`, 500 Kendall Street among them): drawn twice, its walls stand in each other and flicker. Buildings mapped through each other are drawn once where they meet (`overlaps.py`). A block (an outline or a part drawn as its footprint from its foot to its top) that stands partly inside a taller block keeps only what the taller one does not fill (`carve`, before anything is drawn: `pieces` on the building, which the far copy draws too). And once a tile's buildings are drawn, wherever a triangle of one building lies in one plane with a triangle of another and faces the same way, the overlap is cut out of the building that comes earlier in the data (`settle`; the buildings of the next tiles are compared too, and the later one keeps the surface, as it did by chance before the viewer's depth buffer could tell them apart). In `boston` 97 pairs of buildings shared 26,000 m² of wall and roof that way and flickered there: the parts of the Koch Institute and of 100 Memorial Drive, the City's model of a building that reaches over its neighbour, Fenway Park's right-field corner mapped as a building and again as the seats on its roof. None does now. `building=roof` with `roof:shape` hipped, gabled or pyramidal and no `min_height` is an open pavilion: posts (`colour` or `building:colour`) and a shaped roof (`height` to the ridge, `roof:height`); other roofs stay slabs. The viewer paints each wall's facade in a shader (`web/src/facade.ts`) from the wall's colour and its UVs: reddish is brick (coursing, recessed sash windows, stone sills and lintels, a cornice), cool grey-blue on 8 or more storeys is a glass curtain wall, a strong blue is a glass front however low the building is, other buildings of 8 or more storeys get ribbon windows between precast panels, and the rest is ashlar stone with moulded window surrounds. A wall too short for a window (a pier, a gable, a chimney) has the same courses. Nothing is tagged for this: the wall colour decides (`building:colour`, or `building:material` through the palettes in `features.py`). Three kinds of wall are stated instead (`features.facade_style`): `building:material` wood, vinyl, clapboard or timber_framing is lapped boards with flat painted trim, corner boards and a low foundation (4,700 houses, nearly all by the assessor's record; one with a shop front keeps the shop front and is drawn as before: `features.wall_style`); `building:material=mirror` is mirror glass (one tall pane to a storey and two to a bay between thin dark gaskets, showing the sky, and the town in its lowest storeys and from above; 200 Clarendon, the Hancock tower), and the project tag `facade:style=arcade`, set through a fix, is a Renaissance front (a base course, a plain ground storey with one small window to a bay, a belt course, a tall round-arched window in every bay with a panel under its glass and a roundel over every pier, a frieze, a cornice and copper cresting; one arch about every 5.2 m, or every `facade:bay` metres, between plain corner piers; only on walls that stand on the ground). The wall's length and height are data, the shares of its height and the number of arches the generic shape: the Boston Public Library's McKim Building (`fixes/copley/`, which also hands the library's 19 mapped parts to the City's 3D model). A `roof:shape` of gabled, hipped, half-hipped, pyramidal, skillion, gambrel, mansard (and `quadruple_saltbox`), round or dome is drawn as a roof (`roofs.py`) from `roof:height` (else `roof:levels` x 2.5 m, else about 30 degrees), `roof:direction` (a skillion slopes down toward it), `roof:orientation`, `roof:colour` and `roof:material`, and the walls stop at the eaves. A footprint that fills under 80% of its enclosing rectangle stays flat. A mansard omits the slope toward a neighbour, so a row is one roof. Buildings tagged `amenity=shelter` default to 3 m. In an area with `extra_sources = ["brookline"]` (the `boston` area), a building with no `height`, `building:levels` or `min_height` that a Town of Brookline footprint covers gets that footprint's height (`height` plus `height:source=Town of Brookline building footprints`; `height_source` is `town`). In an area with `extra_sources` listing `city_heights` (`pilot` and `boston`), a building with no `height`, `min_height` or `building:min_level`, not built after 2010 by its `start_date`, that the City of Boston's roof-break survey covers gets that survey's height (the part that covers most of its area; `height:source=City of Boston building roof breaks (2010 survey)`; `height_source` is `city`). A building with only `building:levels` takes it too where it is within 0.7 to 1.4 times what its levels give: a building the survey contradicts has been rebuilt and keeps its levels. Where the survey's parts of such a building differ in roof height by 1.5 m or more, it is drawn as tiers (`tiers.py`): the footprint is cut along the parts' outlines, each face stands at its own roof height, a wall runs along every step from the lower roof up to the higher (from the ground along an outside edge, so nothing is hidden inside), and a box on a roof or a wing under 30 m² is not drawn (it joins the roof it touches most), and neither is a strip of one roof under 0.4 m wide, or of ground under 1.5 m wide that no part of the survey covers, where it runs along another roof (it joins the roofs it lies along, the lowest first: the survey's outlines and the map's never agree exactly, and such a strip stood up as a paper-thin wall round a low wing). The tile data's `height` for such a building is its tallest roof and `inspect` lists the roofs. Only a height that came from the survey is stepped: not one from OpenStreetMap, a fix or the Town, not a `building:part`, a pitched roof or a building that stands on something. In an area with `extra_sources` listing `city3d` (`pilot` and `boston`), a building the City of Boston's 3D model matches is drawn from the model, not extruded (`city3d.py`): its real roofs (hips, gables, mansards, dormers, chimneys, towers on podiums) in `building_roofs` and every wall, with the facade shader's UVs, in `building_walls`, clipped at the ground. A model belongs to the building it overlaps most and is drawn only where buildings of the map lie under at least half of it, the city's terrain mesh reaches it (the ground is its median round the building's outline; the models and the mesh share a datum) and the height the map or survey states for the building lies within 2.5 m of the model's roof (else the building was rebuilt since the model's 2011 survey: it keeps its outline). Buildings the city modelled as one (a row of houses) share the model (`city3d.share`): each building of the map it covers by half or more takes the faces of the model over it, cut where the outlines meet, so each house has its own entry in the tile data, its own wall and roof colours, its own storeys and shop fronts. A building a model covers that gets no face of it is not drawn as an outline (`absorbed_by` in the tile data); what a model leaves of an outline is drawn as an extruded block. In an area with `extra_sources` listing `assessor` (`pilot` and `boston`), a building or building part with no `building:colour` or `building:material` (not a garage, shed, roof alone, shelter or underground building) that stands on parcels of the City of Boston's property assessment takes the wall material that covers most of its footprint (`building:material` plus `building:material:source`; the exterior finish of the parcel, commonest among a condominium's units, else its structure class; brick, stone, concrete, glass, plaster, wood, vinyl, metal; `assessor.py`), so the palettes and the facade shader draw real brick and clapboard instead of a random guess by height. A mapper's colour or material and a fix's always win, and a building drawn from a 3D model takes its wall colour the same way. Left as they are: buildings with `roof:shape` tags, a fix's heights, a `min_height`, open pavilions and bandstands, a stadium's parts, and every model that is a single flat roof (a plain block: the outline and survey already draw it). The tile data's `model` is the city's model id; `inspect` lists it. In an area with `extra_sources` listing `lidar` (`pilot` and `boston`), a building whose height is still only a guess by type (no `height`, levels, survey or Town height) or only a count of storeys (`building:levels` and no `height`, including a building the City's 2010 survey contradicted) and that has a row in `measured/building_heights.csv` takes that roof height (`height` plus `height:source=USGS lidar 2021`; `height_source` is `lidar`; `building:levels` stays, so the windows are still counted from it): the median of the roof's returns in the USGS lidar of 2021 above the ground round the building (`lidar.py`; within 1.5 m of the City's survey for 91% of the 14,509 buildings that have both). The table holds every flat-roofed building or part on the ground of 12 m² or more that could be measured (23,532 in `boston`); 3,463 buildings take their roof from it (353 in the pilot, among them the park kiosks and pavilions that stood 12 m tall). Not taken: a row whose building has moved more than 3 m, a roof under half or over twice what the building's storeys give, and never over a height a mapper or a fix stated or the Town gave, or storeys a fix set. A whole building whose height is the City's survey of 2010 takes the lidar's roof where it was rebuilt since (`lidar.apply_rebuilt`): its roof stands more than 3 m and a quarter above the highest roof the survey found there (165 buildings in `boston`, many of them in South Boston), or, where no 3D model is drawn for it, nearly all of its roof (the 90th percentile) lies that far below the lowest (19 buildings). A 3D model is checked against a lidar height as against the survey's, and where a model and the height stated for its building disagree, the lidar's roof says which is of today's building: where it lies within the model's roofs the model is drawn (78 buildings in `boston`). A building the map draws in parts (`building:part`, the parts of one outline) that the city modelled as one is shared out (`city3d.share`): each part the model covers takes the faces of the model over it, cut where the parts meet, so each has its own entry in the tile data and the wall and roof colours the map states for it (a part with none stated takes those of the part the model belongs to; 63 buildings in the pilot, South Station and City Hall among them). A part a fix describes (its height is the fix's) and a portico draw themselves, and the model is cut away where they stand: up to its own height under a part on the ground, from its foot up under a part raised on `min_height`. The project tag `model:ground` on a building, or on the outline of one mapped in parts, is the level (metres NAVD88) its model stands on where the median of the ground round it is the wrong one. The Massachusetts State House is drawn this way (`fixes/beacon-hill/`): the City's model for its roofs and wings, standing on its front lawn; the dome, its drum, lantern and finial as parts measured in the USGS lidar; and its portico. A building part with the project tag `portico=classical` is drawn open (`porticos.py`): a podium (`portico:base`), a brick arcade up to `portico:floor`, a colonnade to the entablature whose top is `height`, a parapet (`portico:parapet`), facing `direction`; the levels are data, the arches (one about every 4.2 m) and columns (one about every 2.6 m) the generic shape. A wall has a shop front only where the map has a shop (`features.assign_shop_fronts`): a `shop=*`, a place to eat or drink, a bank, a pharmacy or a gallery (`features.shop_place`; not an office, a clinic or an ATM, and nothing on an upper floor or underground), mapped inside a building or within 6 m of it, gives that building's nearest wall that faces a street a shop front (on brick a glazed front under a fascia board, on a tower a large pane between piers); a building that is itself a shop (`shop=*`, `building=retail`, `supermarket` or `kiosk`) has one on every wall that faces a street (a road within 20 m in front of it). No other wall has one: 1,041 places in the pilot put shop fronts on 1,028 walls. The upper part of a building on a podium (`min_height` above 0.5 m) never has one, and neither does a building the map says is a seat of government, a church, a school, a hospital or the like (`features.shopless`; a part takes it from its outline), whatever is mapped in it. The shader draws one row of windows per storey: a storey is 3.5 m unless the map counts the building's storeys, when it is the wall's height (for a building drawn from a model, its model's walls) over `building:levels` less `building:min_level` (`features.storey_height`), so a five-storey house of 15 m shows five rows. A count that does not fit the wall is not used (a storey under 2.5 m or over 8 m, or over 5 m in a building of more than four storeys). The project tag `facade:storeys`, set through a fix, states the rows directly where `building:levels` is wrong or absent: a fix that sets `building:levels` restates the building's height, which keeps a 3D model off it, and `facade:storeys` does not (the State House's Bulfinch front, three). A building that is a structure with no windows (`man_made=tower`, `chimney`, `stack`, `smokestack`, `storage_tank`, `silo`, `cooling`, `water_tower`) and counts no storeys (`building:levels`, `facade:storeys`) has plain walls (`features.windowless`): about 40 in `boston`, among them the Longfellow Bridge's towers, which stood as office towers |
| Ground beside the streets | Nothing is tagged: whatever is no road, path, water, bed or mapped green is told apart by `yards.py`. Within 3.6 m of a kerb, or on paved ground up to 11 m from a street, it is sidewalk (slabs); further back it is a yard where the USGS aerial survey of July 2023 sees plants (`measured/ground_green.npz`, `landcover.py`; drawn in the `green` layer, a rougher green) and otherwise a lot (worn asphalt), as beside a `service` road. A wrong yard or lot is a fix: map the ground there as what it is (`landuse=grass`, `highway=footway` with `area=yes`...). A mapped `footway=sidewalk` with no `surface`, or concrete, is the same colour as the pavement it lies in. Every carriageway has a granite kerb 15 cm wide (`tiles.CURB_WIDTH`). A `service=parking_aisle` gets painted stalls on both sides where the ground is free (`carparks.py`: 2.7 x 5.2 m, not a building, path, lawn, trees, or within 1.8 m of a street), level with the aisle and inside one kerb. No cars are drawn, or any other thing that moves: the project owner's decision of 21 December 2026 |
| Front doors | `addr:street` and `addr:housenumber` on a building with `building` yes, house, apartments, residential, terrace, detached, semidetached_house or dormitory, outside Beacon Hill (which has `measured/frontages.json`). `entrances.py` finds the wall that faces the named street and the room before it, and writes `fronts` into the tile's data; the viewer (`web/src/frontages.ts`) draws a door, a stoop, bays, a fence and shutters there. Which wall is data; where on it the door is and how it looks is a guess from the building's id. None where another building stands between, a shop is mapped in the building, or the street is over 15 m away |
| Roads | `highway` (vehicle classes), `lanes`, `width`, `parking:left/right/both`, `area=yes`, `name`. Asphalt is a dark warm grey with slow variation and a few repair patches. Paint is drawn in the `markings` layer by `markings.py`: crosswalks from `footway=crossing` ways and `highway=crossing` nodes (`crossing:markings` ladder, zebra or lines, two plain lines if a marked crossing says nothing more; `unmarked` or `surface` gets none), double yellow centre lines on two-way roads, dashed white lane lines, and stop lines before signalised or stop-sign crosswalks. Nothing on service roads or roads under 5 m wide. Lines stop at junctions. The viewer adds the wear (`web/src/surfaces.ts`): cracks and joints filled with tar, dirt in the gutter, wheel tracks, and paint worn thin on carriageways |
| Paths | `highway=footway/path/pedestrian/steps/cycleway`, `width`, `area=yes`; `railway=platform`; `man_made=pier`. Coloured by `surface`: `asphalt`, `concrete`, `paving_stones`, `brick`, `sett`, `wood`, `gravel`, `dirt`, `sand`, `metal` (and common synonyms). No `surface` is plain "paved"; a pier is wood. A pier area with a `colour` tag has its sides painted that colour (the Swan Boat landing). A `highway=cycleway` or `path` way tagged `lane_markings=yes` (at least 2 m wide, not on a bridge) gets a dashed yellow centre line in the `markings` layer (1 m dashes, 2.5 m gaps); the project tags `lane_markings:from` and `lane_markings:to` (metres along the way from its first node) limit it to a stretch. The Boston bank of the Charles has one from the Marsh Chapel footbridge to the Harvard Bridge (`fixes/river-parks/bike-path-centre-line.toml`). |
| Footbridges | A `highway=footway/path/cycleway/pedestrian` way with `bridge` set, at least 4 m long, that crosses water and is not a road bridge's sidewalk (`footway=sidewalk` or `crossing`, or running beside a carriageway). Drawn as a raised deck with railings over the water only: the ends on the banks stay ordinary path, so paths along the bank still cross. A lamp mapped in the water beside it stands on a stone pier. `bridge:structure=suspension` (set by a fix) draws lattice railings, granite pylons with globe lamps, cables and stone piers and abutments; the pylons stand at the lamps mapped in the water beside the deck, and those lamps are drawn as part of the bridge. The pylon is `assets/bridge-pylon.glb` when it exists (scaled to the lamp's height within 0.8 to 1.25), otherwise a procedural one. Road and rail bridges over water are the next row; a bridge over a road or a railway is still drawn at ground level |
| Road and rail bridges over water | A `highway` carriageway or `railway` track tagged `bridge` that runs 4 m or more over water (`spans.py`). The carriageways, tracks, sidewalks and cycle tracks that cross together are one bridge (side by side with up to 12 m between them, or one after another). From water's edge to water's edge it is a raised deck that a walker can cross: the carriageway a kerb below the sidewalks, the road's paint on it (`markings`), a fascia and an underside, piers in the water, a solid abutment wherever it does not clear the water by 0.5 m, and a parapet along each edge. What is left of the ways on the banks stays ordinary road, so everything that meets the bridge there still does. The deck is the ways' own strips with the gaps between them closed, or a `man_made=bridge` outline round them (the map's, or a fix's). Project tags, set through a fix on the outline or on any of the bridge's ways: `bridge:deck` and `bridge:water` (metres NAVD88 from one survey: the roadway at mid-span and the water under it; the deck stands that far above the model's water), `bridge:depth` (roadway to the lowest edge of the structure), `bridge:structure` (`arch` draws arches between the piers; anything else beams), `material` (`steel`; an arch is stone otherwise), `colour`, `bridge:parapet` (`railing`, `wall` or `none`: a railing unless stated, a wall on an arch, nothing on a bridge of tracks alone) and `bridge:parapet:height`. Points tagged `bridge:support=pier` are its piers (`width` across the bridge from tip to tip, `length` along it; a point with no `width` that lies to one side of the deck is a pier under that half); a bridge with none has one about every 28 m. `bridge:truss:profile` (`metres along the axis:level of the rib's top` pairs, the axis from `bridge:origin`, a `lon,lat`, along `bridge:heading`) and `bridge:truss:t` (how far either side of the axis) draw two ribs above the roadway with hangers and bracing between them: the levels are data, the ribs' size, the hangers and the bracing the generic shape. `bridge:deck:profile` (the roadway's level along the same axis) is kept for the day the ground has its real levels and is not drawn. A bridge with no measured levels rises 2% of its length (0.3 to 2 m). The model's ground is flat, so every deck has to come down to the banks: the ramps are not data, a deck rises no steeper than 7%, and a short bridge stays lower than it was measured (the BU Bridge reaches 2.4 m where the roadway is 12 m above the water). Where two bridges cross, their measured levels say which is on top, and the lower keeps under the upper one's structure (where none fits, it is as low as a bridge stands open and stops at the upper one's flank: the railway at the BU Bridge). Two whose levels were not both measured meet on the ground, as two streets do: each is raised only as far as the crossing if that is near one of its ends, and a bridge crossed in its middle is not raised (the overpass and Beacon Street at Charlesgate), because a deck across a street would be a wall across it. A lamp or a signal mapped on a deck stands on it. In the tile data a bridge is an object of kind `bridge`; its geometry is in the `bridges` layer, solid, and a one-colour copy is in the far view. `fixes/bridges/` holds the Harvard, Longfellow and Boston University bridges and the railway bridge under the last, each measured in the USGS lidar of 2021 and checked on the MassGIS photograph of 2023: outlines, levels, parapets, the Longfellow's seven piers and the caps of its four towers, the BU Bridge's ribs; what kind of bridge each is comes from Wikidata. 23 bridges in `boston` |
| Rail | `railway=rail/light_rail/subway/tram` |
| Water | `natural=water`, `waterway=dock/riverbank`, `natural=coastline`. A pond, lagoon or basin (`water=pond/lagoon/basin`, or water of no stated kind under 20,000 m²) is dark olive; rivers, canals, docks, the harbour and the sea stay blue. The viewer draws all of it with a water shader (`web/src/water.ts`): small ripples near the walker that fade out with distance, the sky reflected more strongly toward the far bank, and glints under the sun; no textures and no second render of the scene, so trees and buildings are not mirrored. A water area with `edge=kerb` also gets a low stone kerb along its outer shore (`edge:width`, `edge:height`; 0.4 m wide and 0.15 m high if absent). This is the project's own tag, set through a fix file: OpenStreetMap has no agreed tag for a pond's masonry edge |
| Grass and planting | `leisure=park/garden/pitch/playground/common/dog_park/golf_course`, `landuse=grass/forest/meadow/cemetery/recreation_ground/village_green/flowerbed`, `natural=wood/scrub/grassland`. Told apart as lawn, pitch, artificial turf, hard court, playground surface, bare dirt, garden, scrub, wood and meadow, using `surface`, `leisure`, `landuse` and `natural`. Lawn, garden and woodland floor vary slowly in colour from place to place (vertex colours keyed to world position, so tiles agree at their edges) |
| Planted beds | `leisure=garden` with `garden:type=flowerbed`, or `landuse=flowerbed`. A polygon with holes gives ring beds round lawns (the Kelleher Rose Garden). Drawn in the `beds` layer: soil at the edge, planting 0.35 m high, mottled foliage with bare mulch and a few patches of bloom picked per bed |
| Trees | a point tagged `natural=tree`, from OpenStreetMap, the city inventory or a fix. `species`, `genus`, `species:en`, `leaf_type` (shape and colour); `height`, `diameter_crown`; `circumference`, `denotation` (trunk size). Drawn in a form chosen by species: round, oval, vase, columnar, small (a lumpy skin with leaf-clump lobes and a flared, forking trunk, smooth-shaded; a round, oval or vase tree of 10 m or more with a crown of 6.5 m or more is drawn limbed: the trunk forks 2.2 to 4.2 m up into three to five limbs that carry the foliage in clumps, and the foliage starts at 0.36 to 0.42 of the tree's height, so a walker sees under the crown), weeping (a low mound of narrow hanging strands in three tiers, on a short thick trunk that forks low into heavy limbs), conifer (tiers), pine (pads on a bare trunk), spire (a column), clipped (a dome). An unnamed `leaf_type=needleleaved` tree whose `diameter_crown` and `height` give a crown/height ratio of 0.65 or more is a clipped dome. A tree on the lawn of a named park, garden or common of 20,000 m² or more stands in a mulch ring, and a tree in a sidewalk or a plaza in a pit of open soil 1.2 x 1.9 m (wider round a trunk over 0.4 m thick), square to its street (`tree_surround=none` removes either). Trunks are solid in the viewer: each tree's tile entry lists `trunk`, the drawn trunk's radius in metres at 1.3 m (absent for a clipped evergreen, which draws no trunk). Crowns and a willow's skirt stay passable. `brk:<ID>` trees come from the Town of Brookline inventory (DBH in inches, aged for trees planted after 1994); they merge with OpenStreetMap trees within 4 m, and OpenStreetMap trees are never dropped in a Brookline park. In an area with `extra_sources` listing `lidar` (`pilot` and `boston`), a tree with a row in `measured/tree_heights.csv` (the same id, within 2 m of the row's position) takes that height (`height` plus `height:source=USGS lidar 2021`): the second-highest return within 2 m of the tree in the USGS lidar of spring 2021 (leaves off), above the ground beside the trunk (`lidar.py`). It replaces a `height` that came with OpenStreetMap, never one a fix set. Not measured, so still estimated: a tree with too few returns, under or against a roof, under a taller neighbour's crown, taller than its measured trunk can carry (4 m + 0.8 m per cm of trunk: a sapling where an old tree stood in 2021, or a wall the survey classed as vegetation) or than its genus grows. The table holds 27,179 of the 35,161 trees of `boston`. A tree that stands clear of its neighbours also has a row in `measured/crown_widths.csv` (6,208 trees) and takes that crown width (`diameter_crown` plus `diameter_crown:source=USGS lidar 2021`; `crowns.py`): how far the bare crown's returns reach from the trunk, sector by sector, where they end in open air. Not taken: a crown for a tree that has a `diameter_crown` of its own (a fix's, the aerial photograph's), one under 0.3 or over 1.5 of the tree's height (bare twigs that returned almost nothing, or a neighbour's crown) and a weeping tree's (its drawn skirt is wider than the bare frame); 5,716 trees take one. Never edit a table by hand (re-run `boston-pipeline lidar boston`). A tree known only by its crown keeps a trunk sized from the crown when it takes a measured height. Beyond the full tiles a tree with a crown of 3 m or more is drawn as a round crown of the same width, height and colour, with no trunk, on a card turned to the viewer (`lod.add_crown`, `web/src/crowns.ts`): a far tree that looks wrong is wrong in the data, or in that shader |
| Park furniture | Points: `amenity=bench` (`backrest`, `seats`, `length`), `highway=street_lamp` (`lamp_mount`, `support`, `height`), `amenity=waste_basket`, `amenity=drinking_water`, `man_made=flagpole`, `barrier=bollard`, `barrier=block`. Also `direction`, `colour`, `material`. A bench with no `direction` is turned to face the nearest path within 20 m; inside a paved area (a plaza, a wharf) it looks in from the nearest edge; with water within 10 m on the side away from the path it looks at the water. With none of these it faces north. A street lamp that is not `lamp_mount=arm` is drawn from `assets/park-lamp.glb` (a slim black post carrying a white globe, 94 triangles) when it exists, otherwise procedurally. A lamp with `lamp_mount` bent_mast or arm, or taller than 5.5 m, is a street lamp: a tall pole with a bracket arm and a cobra head, turned to the nearest road if it has no `direction`. A bench is a slatted seat and back on cast-iron ends with armrests (backless if `backrest=no`). A bench whose point lies on lawn (`grass`, `lawn` or `meadow`; not paving, a bed or a bridge pier) stands on a concrete pad, flush with the ground, a little larger than the bench and turned with it |
| Street furniture | `streetfurniture.py` places each thing on the verge beside the road it serves, off every carriageway and clear of walls, and draws nothing for a node on no road. `highway=traffic_signals`: a pole to the right of each approach, facing it (`traffic_signals:direction` picks the approach, else every inbound approach, one-way respected), a post head, or a mast arm (heads above 4.6 m) on carriageways of 9 m or more; none on cycleways or roads under 5 m. Footway crossings with `crossing=traffic_signals` or `crossing:signals=yes`: a pedestrian head at each end. `highway=stop` with `direction` forward or backward: a red octagon (none without a direction). `amenity=post_box`: blue (UPS brown), door facing away from the road. `amenity=bicycle_parking`: `capacity` gives up to 6 hoops; `bicycle_parking=bollard` a post and ring, `shed` or `lockers` a box. `highway=bus_stop`: a sign facing the buses; `shelter=yes` a glass shelter and `bench=yes` a bench, narrowed to clear walls, none if the map has the shelter as a building. Lenses are static: the signals of one axis show green and those across it red (`streetfurniture.goes`), a pedestrian head the walker or the hand to match. In the `furniture` layer; an object's `pos` is the pole, not the map node |
| Barriers | Lines: `barrier=fence`, `chain`, `wall`, `city_wall`, `retaining_wall`, `hedge`, `guard_rail`, `kerb`, `bollard` (a row of bollards). `height`, `width`, `colour`, `material` or `wall` (stone, granite, dry_stone, concrete, brick). Default heights and widths are in `BARRIERS` in `features.py`. `barrier=gate` ways are the opening in a fence or wall and are drawn open: a granite pier outside each end (panelled shaft, projecting cap, a pyramid, ball or urn) and iron leaves hinged on the piers and swung back, so the whole opening stays clear. One leaf up to 1.3 m wide, else two of at most 2.6 m. `height` (0.9 to 3 m), `colour` and `material` (`wood`, `wire`) are read. Ways that meet end to end are one gate. The leaves swing to the side with less path, road, water or building in the way, then to the lawn. `gate=ticket_barrier` and `turnstile` are skipped. A `fence` with `material` iron, steel or metal (and not a `fence_type` of chain_link, wire_mesh or similar) up to 1.8 m high is drawn as railings: pointed bars every 0.25 m between two rails on capped posts; a chain has ball-topped posts and a sagging chain. A fence with the project's own tag `fence:style=cast_iron_ornate` (set through a fix; the Public Garden's street fence, `fixes/public-garden/street-fence.toml`) is drawn as that cast-iron fence instead: balusters 13 cm apart with four-sided heads above a thick top rail, tall and short alternating (the tall tips 5 cm under the posts' tips, which are the `height`), a solid band at the foot, and a post every 2.3 m on a light granite block (about 80 triangles a metre). Drawn in the `barriers` layer. A barrier is opened where a path crosses it and cut where it lies in a carriageway, inside a building or under a raised footbridge deck; a path that only runs beside it does not cut it |
| Monuments | Points: `historic=monument` (drawn as a statue when `memorial` or `artwork_type` says it is one); `historic=memorial` or `tourism=artwork` with `memorial` or `artwork_type` (`statue`, `bust`, `plaque`, `obelisk`, `column`, `stele`, `war_memorial`; anything else becomes a sculpture or memorial stone); `amenity=fountain` (`fountain=nozzle`, `diameter`). `height` and `name` are used. `statue=equestrian` (set by a fix) is drawn as a horse and rider, `animal=*` as a low animal sized by `length`, `support=ground` as a statue with no pedestal; other statues stand on a stepped granite pedestal (base, die, cap). A `statue=equestrian` with bronze (or no) material and no `colour` is drawn from `assets/equestrian-figure.glb` (a hand-made horse and rider, 3,224 triangles) in the `figures` layer, on the procedural pedestal; marble, granite, a `colour` tag or `BOSTON_NO_ASSETS` give the procedural figure. A `memorial=column` of 15 m or more is a monument column (`monuments.grand_column`; the Soldiers and Sailors Monument, 25.2 m in the USGS lidar): five steps, a square pedestal with a projecting block and two bronze figures on each face, a banded round shaft, a capital and a bronze figure on top, every size a share of the height, the main levels following that monument's profile in the lidar. The project tag `column=plain`, set through a fix, keeps a column that tall a plain shaft (the Beacon Hill Eagle Monument, 17.4 m: no figures). These are placeholders of the right kind and size, not likenesses. Project tags (set by `fixes/`; `monuments.py` draws them): `pedestal=bell` or `shaft`, `figures=2` or `3`, `figure=child`, `animal=duck`, `dog`, `lion`, `panther`, `turtle`, a fountain with `figure` or `animal` carries a bronze figure, `fountain=nozzle` or `jet_water` throws jets, `artwork_type=lantern` is a Japanese stone lantern, and a `memorial=column` with `man_made=flagpole` and `flag:wikidata=Q42537` flies the US flag, and a fountain with `fountain=tiered` (the Brewer Fountain) is a tiered cast fountain (`monuments.tiered_fountain`, about 470 triangles): an octagonal stone pool (`diameter` across its corners, a corner at `direction`), a pedestal, a wide shallow lower basin, a stem, a smaller upper basin and a finial, in the figure colour, every size a share of `height` and the pool's radius, set from the 2021 lidar; its figures are not drawn. A statue 1.6 m or taller gets a full figure (about 330 triangles) |
| Pitches and courts | `leisure=pitch` with `sport` (the first of tennis, basketball, soccer, american_football, volleyball, beachvolleyball, baseball, softball that fits; nothing for `multi`, no sport, more than three sports, a covered, indoor or rooftop pitch, or one mostly hidden). `sports.py` fits the sport's standard layout to the pitch's outline (standard sizes are interpretation, like a tree's size from its species): white lines in the `markings` layer (5 cm above the surface, not solid), nets as a mesh band and tape (a walker passes through), and objects `hoop`, `goal`, `goalpost`, `net` (the posts) and `backstop` in `furniture`. A diamond is drawn only where home plate can be placed: from an infield polygon (Fenway Park's `surface=dirt`/grass pair) or from the project tags `home_plate` (`"lat,lon"`), `direction` (home to second base, degrees), `base_distance` (60, 70 or 90 ft) and `infield=dirt`, set in `fixes/sports/` (25 diamonds, fitted to the infield dirt in the NAIP photograph of 7 July 2023): infield dirt, base paths, bases, plate, mound, a backstop. Where pitches overlap the smaller shows; paint stops at roads, paths, water, beds and buildings. A pitch for hard-court games (tennis, basketball...) with no `surface` is a hard court |
| Playgrounds and small park things | `leisure=playground` areas get seeded generic equipment (`playgrounds.py`: swings, slides, climbing towers, seesaws, spring riders, sandpits; the pieces say `generic=yes`, are never surveyed, and keep 1.5 m inside the outline and clear of buildings, paths, water and fences). A `playground=*` point is drawn instead and wins. A playground with a paving `surface` is grey, one of sand is sand. `landuse=allotments` and community gardens get plots in the `beds` layer (soil, rows of planting, sheds, bean poles) except where plots are already mapped. `leisure=bandstand` and gazebo shelters of 8 to 150 m² are open structures (round ones octagonal with a conical roof). A bandstand with `building=temple` or the project tag `bandstand=classical` is a classical one (the Parkman Bandstand): a round stone podium (the footprint's equal-area circle; a wall a fifth of the height, too tall to step onto), solid columns on a ring at 0.9 of the podium's radius (one every 2.4 m), an entablature and a low dome; height is the `height` tag (the dome's top), else 9 m. One stair, on the side `direction` names (degrees clockwise from north; else toward the nearest path): a landing two steps under the platform with a flight down along the podium to either side, every riser under 0.2 m. The proportions are the Parkman Bandstand's, measured in the USGS lidar of 2021 (`fixes/boston-common/parkman-bandstand.geojson`). A building with `attraction=carousel` is a round pavilion under a striped conical canopy (5.9 m, or `height`). A `leisure=bleachers` building that `stadium.py` has not made a stand of is rows of seats (up to 6, 0.4 m high) with a back rail, facing the nearest pitch within 80 m, else the nearest path. Points: `amenity=bbq`, `leisure=picnic_table` or `amenity=picnic_table`, `amenity=table` with `sport=chess`, `amenity=toilets` (a hut, only where no building covers it) |
| Stadiums and ballparks | `stadium.py`, for any `leisure=stadium`, grandstand or bleacher part with a pitch within 30 m: raked stands built from the outline minus its parts (0.9 m rows, 0.4 m risers, stairs every 8 m; `stand=terrace\|wall\|deck\|none`, `seat:colour`, `seat:tread` override), and a ballpark outside wall (brick, pilasters, arched gate openings and windows, a dark base, no shop fronts: the shader's wall style 1). A deck part is drawn in levels on its field side, from project tags a fix sets from the lidar (`fixes/fenway/ballpark.toml`; heights above the field): the rows in front of it rise to `stand:lower_top` (which gives their rake; no row rises under 0.2 m), then a shaded face of more rows up to the upper level's rail at `stand:upper_front`, an opening with seat backs and a column every 6 m, the roof's fascia at `stand:roof_front`, a canopy sloping back over `stand:canopy` metres to the mapped outline, and a glazed block (dark glass, mullions) from there up to `height`. The levels are data; the columns, mullions and what stands in the opening are the generic shape. A part's `stand:rake` sets the slope of its own rows (the bleachers), its rows run along every wall that faces the field, and a wall that bounds the playing surface is a dark field wall, never an arched facade. A thin bleachers part with a `height` is a field wall (Fenway's Green Monster): `stand:seat_top` is the top of the seats on it, `stand:back` how far its street face stands behind the mapped outline; the street face (a brick base, the painted structure with ribs, a handrail) and the scoreboard of `stand:scoreboard=yes` (a long low board with a grid of lines, no lettering) are generic. Points: `baseball=foul_pole`; `man_made=floodlight` or a floodlight mast (`height` to the top of the lamps, `min_height` the roof it stands on, `direction`, and the lamp bank's `width` and `bank:height`, 7 m and 3.6 m if absent; the lattice is generic); `ballpark:board` (`boards.py`: a plain dark panel on a steel frame with a walkway and legs, from `direction`, `width`, `height` to its top, `min_height` its bottom edge and `board:base` what its legs stand on; never lettering or a picture); and landmark signs (`advertising=sign` or `billboard` with `tourism=attraction` and a `height` of 15 m or more; `size`, `colour`, `sign:face=triangle`: the Citgo sign, as a board with no lettering). Round a diamond (`ballfield.py`): a `leisure=pitch` with `surface=dirt` and no `sport` is bare dirt with no diamond (Fenway's warning track, traced on the MassGIS photograph of 2023); a pitch with `description=bullpen` gets a dirt pad at each end, a mound and rubber on the end the project tag `bullpen:mound` names (a compass point, S if absent) and a plate on the other; a point `baseball=dugout` (`direction` toward the field, `length`, `depth`, `height` of the roof, 0.9 m) is a low roof over a dark open front with a bench and a rail; a point `baseball=on_deck_circle` (`diameter`) is a disc of dirt. `fixes/fenway/` holds Fenway Park's colours and levels, its field, both foul poles, eight light towers and a board (each measured in the USGS lidar of 2021 and checked in the MassGIS photographs), and the sign. At Fenway the USGS NAIP photograph lies about 1.9 m south of the lidar and the MassGIS photographs, which agree with each other and with the map's diamond: place things there by those two |
| Named places (data only) | `shop`, `amenity`, `tourism`, `historic`, stations, with a `name` |
| Traffic signals (data only) | `highway=traffic_signals` |

Tree height and crown width are estimates from species and trunk size unless
`height` or `diameter_crown` is set, or the lidar measured them (the Trees row). Willows, and any tree whose common name
says "weeping" or whose botanical name has the cultivar 'Pendula', are drawn as
a broad dome with a hanging skirt that a walker can stand under (`Betula
pendula`, silver birch, is not one). Tree crowns are not solid; a tree's trunk is. Everything else is solid. A tree standing inside a building's outline (a building of 2.5 m or more that starts at the ground, not an open roof) is dropped when the scene is built unless a fix put it there (`inventory.drop_trees_in_buildings`): in the `boston` area that was 190 inventory points on roofs and in yards a footprint covers. A park the city inventory does not cover (Columbus Park, the Greenway, the Cambridge parks) has no data trees: fixes add trees by their canopy in the NAIP photograph (`fixes/*/*-trees-*.geojson`: `natural=tree` with `diameter_crown`, no species, so they are drawn as round broadleaf trees; about 3,800 so far, found by a detector and checked by eye, with roughly half of the crowns caught). The Town of Brookline's records can outlive their trees (a rebuilt school, an emptied tree pit): check the leaf-off MassGIS photograph before trusting a trunk size.

Anything with `tunnel`, `indoor`, `location=underground` or a negative `layer`
is skipped. Where ground layers overlap, the order is roads, rail, paths,
water, planted beds, grass, plain ground. Where grass areas overlap, the
smaller one shows (a pitch inside a lawn inside a park).

## Rules

- Never commit `data/` or `web/public/tiles/`. Both are generated.
- Never change the origin, projection or tile size in `world.py`.
- Tile layer names (`ground`, `green`, `paths`, ...) are a contract with
  clients; add layers, do not rename them. Document new ones in
  [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
- Defaults and tag interpretation belong in `features.py`, with a comment.
- A pipeline change needs a test in `pipeline/tests/`.
- Look at the result in the viewer before calling a visible change done.
- Hand-made models live in `assets/` (see [assets/README.md](assets/README.md)): vertex colours only, inside their
  triangle budget. The pipeline falls back to the procedural shape without them, and `BOSTON_NO_ASSETS=1` turns them
  off. Tests run procedurally unless the test module is named `test_asset*` (`pipeline/tests/conftest.py`).
  Assets are tabled (26 November 2026): the three that exist stay, but make new shapes procedurally, in code.
- The far-view copy of a wall takes its colour from the far tint in `web/src/facade.ts`; `far_wall_colour` in `lod.py`
  must stay in step with it, or distant buildings change colour where the copy swaps for the full tile. The alpha of
  that colour is the wall's own share of it; the rest is the sky in its glass, which `farWalls` in `facade.ts` sends out
  as light for the direction the wall is seen from, with the same three numbers as `lod.py` (`SKY_FAR`, `MIRROR_SKY`,
  `MIRROR_FAR`).

## Where things are

| Path | Contents |
|---|---|
| `fixes/` | Corrections applied on top of the source data |
| `areas.toml` | Areas that can be built (`pilot`, the downtown district; `boston`, the published area from Back Bay to Coolidge Corner), and their landmarks |
| `pipeline/boston_pipeline/features.py` | Tags to typed features: what is a road, how tall is a building |
| `pipeline/boston_pipeline/tiles.py` | Features to tile geometry and data files |
| `pipeline/boston_pipeline/fixes.py` | Loads and applies `fixes/` |
| `pipeline/boston_pipeline/trees.py` | Tree species and trunk size to shape, size and colour |
| `pipeline/boston_pipeline/inventory.py` | Downloads the city tree inventory and merges it with OpenStreetMap trees |
| `pipeline/boston_pipeline/brookline.py` | The Town of Brookline's trees and building heights: download, field mapping, matching footprints to buildings |
| `pipeline/boston_pipeline/furniture.py` | Shapes for benches, lamps, bins, statues, fountains and the rest |
| `pipeline/boston_pipeline/monuments.py` | People, animals, pedestals, fountain figures, the lantern and the flag |
| `pipeline/boston_pipeline/extras.py` | The hook through which `sports.py`, `playgrounds.py`, `ballfield.py`, `boards.py` and `stadium.py` add kinds of object (`SHAPES`, `interpret(tags)`, `objects(scene)`) and flat paint on the ground (`paint(scene)`, which `sports.plan` draws with the pitches' lines) without editing the shared modules |
| `pipeline/boston_pipeline/sports.py` | Lines, nets, hoops, goals, backstops and baseball diamonds on pitches |
| `pipeline/boston_pipeline/playgrounds.py` | Playground equipment, allotment plots, bandstands and gazebos, grills, picnic and chess tables, toilet huts |
| `pipeline/boston_pipeline/stadium.py` | Raked stands, a deck's upper levels (rail, opening, canopy, glazed block), field walls, foul poles, light towers, landmark signs and the ballpark wall |
| `pipeline/boston_pipeline/ballfield.py` | Round a diamond: a bullpen's pads, mound and plate, dugouts, on-deck circles |
| `pipeline/boston_pipeline/boards.py` | A ballpark's large boards: a plain dark panel on a steel frame (`ballpark:board`) |
| `pipeline/boston_pipeline/yards.py` | What the plain ground is: sidewalk, paved lot or green yard |
| `pipeline/boston_pipeline/landcover.py` | The `landcover` command: which ground is green, from the aerial survey's near-infrared band; the table the build reads |
| `pipeline/boston_pipeline/carparks.py` | The stalls of car parks along their mapped aisles: carriageway level with the aisle (`tiles._partition`) and painted lines (`markings.plan`) |
| `pipeline/boston_pipeline/entrances.py` | Front doors estimated from a house's address and its street, into each tile's `fronts` |
| `pipeline/boston_pipeline/frontages.py`, `relief.py` | Beacon Hill's doors, steps and gas lamps (`measured/frontages.json`) and the relief of the Common and Beacon Hill (`measured/relief.json`) |
| `pipeline/boston_pipeline/assessor.py` | The City of Boston's property assessment (PDDL): parcel outlines and each parcel's exterior finish and structure class (only those fields are downloaded or stored: no owners or addresses), matching to buildings, `building:material` |
| `pipeline/boston_pipeline/cityheights.py` | The City of Boston's surveyed building heights (roof-break parts, 2010): download, matching, `height_source` "city"; `step_buildings` gives a building its tiers where the parts show the roof stepping |
| `pipeline/boston_pipeline/city3d.py` | The City of Boston's 3D building models (PDDL): find and download the tile files, read the OBJ models into flat faces (coplanar triangles joined, so a wall drawn twice is one wall; a triangle lies in a face's plane when its normal is within 1° of the plane's and its corners within 0.1 m of it, measured at the plane and never from the world's origin, so no wall or roof is moved further than that), matching to map buildings, ground from the city's terrain mesh, clipping at the ground, facade UVs, and the mesh a building is drawn from; `data/city3d/` holds the tile zips and one `<area>.npz` of models. The `.npz` is the reader's output: after changing how a model is read, delete it and run `fetch` again (the tile zips are read again, and downloaded again only if the City has a newer release) |
| `pipeline/boston_pipeline/overlaps.py` | Buildings mapped through each other, so that no two of their surfaces are drawn in one plane (which flickers): `carve` leaves a block that stands partly in a taller one only what the taller does not fill; `settle` cuts out of a tile's drawn buildings what lies in one plane with a surface of a building later in the data, the next tiles' buildings included |
| `pipeline/boston_pipeline/tiers.py` | Buildings whose roof steps: the footprint cut (on a grid of a millimetre) into faces of one roof height each, strips too narrow to be a roof given to the roof they run along, the wall along every step, and the far-view blocks |
| `pipeline/boston_pipeline/streetfurniture.py` | Shapes and placement of traffic signals, stop signs, post boxes, bicycle racks and bus stops |
| `pipeline/boston_pipeline/markings.py` | Road paint (crosswalks, centre and lane lines, stop lines) and the asphalt colour |
| `pipeline/boston_pipeline/roofs.py` | Pitched roofs from the roof tags |
| `pipeline/boston_pipeline/assets.py` | Reads the hand-made models in `assets/` and places them |
| `assets/` | Blender models (`.glb`, their sidecars and the scripts that make them), `build.py`, `preview.py`; see its README |
| `pipeline/boston_pipeline/facing.py` | Which way a bench with no `direction` faces |
| `pipeline/boston_pipeline/bridges.py` | Raised footbridge decks and railings, and the suspension footbridge's pylons and cables |
| `pipeline/boston_pipeline/spans.py` | Road and rail bridges over water: which ways are one bridge, how high its deck stands and how it comes down to the banks, which of two that cross is on top, and the deck, piers, arches, parapets and ribs drawn tile by tile |
| `pipeline/boston_pipeline/porticos.py` | A classical portico (`portico=classical`): podium, arcade, colonnade, entablature and parapet from the footprint and four levels |
| `pipeline/boston_pipeline/pavilions.py` | Open pavilions on posts and the painted edge of a dock |
| `pipeline/boston_pipeline/barriers.py` | Shapes for fences, iron railings, walls, hedges, chains, guard rails, kerbs, rows of bollards and gates |
| `pipeline/boston_pipeline/groundlook.py` | Slow colour variation in lawns, planted beds' foliage and mulch, and tree mulch rings |
| `pipeline/boston_pipeline/lookup.py` | The `inspect` command |
| `pipeline/boston_pipeline/audit.py` | The `audit` command: aerial photographs, overlays, canopy detection |
| `.claude/commands/audit.md` | How to check an audit and write `findings.json` |
| `pipeline/boston_pipeline/ground.py` | The `ground` command: Commons photographs, sheets |
| `pipeline/boston_pipeline/capture.py` | Serves the built viewer locally and gets pictures from it through a headless browser |
| `web/src/capture.ts` | The viewer's capture mode (`?capture=`) |
| `.claude/commands/ground.md` | How to check a ground sheet and write `findings.json` |
| `web/src/city.ts` | Tile loading, collision, picking |
| `pipeline/boston_pipeline/lod.py` | The simplified far-view copy of each tile (`lod1/` super-tile files): boxes, but for the buildings that stand out (`stands_out`: a top 30 m up and 4 m above the eaves, or a tower of 60 m), which keep the shape of their 3D model or pitched roof, so the skyline is the same from afar as from near. A tree with a crown of 3 m or more is a card of two triangles in the cell's `lod_trees` mesh (`add_crown`): it stands east and up through the crown's middle, and its texture coordinates are each corner's offset from that middle in metres, so the viewer can turn it |
| `web/src/lod.ts` | Loads the far copy and shows a cell only while its full tile is not loaded. Its walls send back the sky in their glass as the facades do (`farWalls` in `facade.ts`). A cell's mesh is told apart by its material's name (`lod_land`, `lod_water`, `lod_trees`), not its own: the loader renames repeated objects in a file. Address switches: `?lod=0`, `?lod=tint`, `?radius=`, `?fog=` |
| `pipeline/boston_pipeline/lidar.py` | Heights measured from the USGS lidar point cloud of 2021: the tile download, the registration shift, how a tree and a roof are measured and when one is set aside, the tables in `measured/` and how the build applies them (a guessed height, a count of storeys, a building rebuilt since the City's survey) |
| `pipeline/boston_pipeline/crowns.py` | Crown widths from the same point cloud: how a crown is measured in sectors and shared with its neighbours, which crowns are sure enough for the table, and which of those the build takes |
| `measured/` | The results of `boston-pipeline lidar`, committed because a build cannot download the point cloud: `tree_heights.csv`, `crown_widths.csv`, `building_heights.csv`, and a README with the method |
| `web/src/depth.ts` | How a frame is drawn (`Frame.draw`; the live viewer and capture mode both use it): into a picture of its own with a reversed 32-bit floating-point depth buffer, then copied to the canvas, so surfaces a few centimetres apart do not flicker through each other kilometres away; the picture has 8 samples a pixel (4 above 4.2 million pixels), which steadies everything thinner than a pixel. Falls back to the canvas's own buffer where the browser lacks `EXT_clip_control`. Address switches: `?depth=plain`, `?samples=<n>`. On the way to the canvas it adds contact shading from the depth buffer (`?contact=0` leaves it out). Two surfaces in exactly one plane would still flicker, more than before: the pipeline leaves none between buildings (`overlaps.py`), and a new kind of geometry that draws two has to be settled there, not in the viewer |
| `web/src/quality.ts` | The viewer's one performance setting and its frame counter. `LEVELS` has what each level (`best`, what capture mode always uses; `balanced`; `fast`) sets together: the most device pixels a CSS pixel (2, 1.5, 1), the samples a pixel (8, 4, 2; `Frame.setSamples`), the side of the sun's shadow map (4096, 2048, 0 for no shadows), how far grass grows round the walker (15, 9, 0 m), contact shading (on, on, off) and how far full tiles load (1,200, 1,000, 800 m; `City.setReach`, which drops what lies beyond at once). The default choice is `auto` (`Governor`): each visit starts at `best` and steps down while the frame rate over three seconds stays under the level's `slow` (40 a second at `best`, 28 at `balanced`), a step that brings under 15% more frames is taken back and nothing is tried for a minute (then two, four), and it never steps up by itself; readings taken while a tile loads (`City.busy`) or under 2 frames a second are left out. The menu is `#quality` beside the Walk button, the choice is kept in `localStorage` (`boston-quality`), and `?quality=<auto or a level>` in the address overrules it; `?samples=` and `?radius=` still decide theirs. `FrameRate` gives the footer's `#fps` a reading twice a second. `main.ts` draws the shadow map only when the shadow box has moved, a full tile has come or gone (`City.onChange`) or the level has changed (`renderer.shadowMap.autoUpdate` is off): something new that moves and casts a shadow has to set `renderer.shadowMap.needsUpdate` |
| `web/src/surfaces.ts` | The detail of the flat layers and of bark and leaves, in the shader, told from their colours: slabs, courses, cracks, worn paint, grain. It knows a surface by its exact colour in `COVERS` (`tiles.py`), so a change there has to be made here too (and in `grass.ts` for greens). `matte` keeps the sky's sheen off plants; `LAWN_LIGHT` is the shift the far copy's lawns share (`facade.ts`), and concrete is drawn a sixth darker than its colour, which `lod._walked` follows |
| `web/src/paving.ts` | The map round the walker of which way the nearest street runs and how far in from the kerb a spot is, for that shader |
| `web/src/grass.ts` | Blades of grass on lawns, meadows and yards within a few metres of the walker, made from the `green` layer's triangles |
| `web/src/sprays.ts` | Leaf cards round near crowns, and twigs in young trees |
| `web/src/frontages.ts` | Doors, stoops, railings, bays, shutters, fences and gas lamps, from `measured/frontages.json` and each tile's `fronts` |
| `web/src/terrain.ts` | Lifts the loaded tiles onto the relief of the Common and Beacon Hill |
| `web/src/trunks.ts` | Solid tree trunks: cylinders from each tile's per-tree trunk radius, tested in `City.collide`; not drawn, not pickable |
| `web/src/crowns.ts` | Far trees: turns each card of `lod_trees` to face the viewer, as large as the crown looks from there (its width and its foliage's height from the side, a disc from above), and draws the crown on it: a lumpy round outline shaded as a ball, or a cone on its foot for a conifer (the alpha of the card's colour says which); no textures. The one thing in the far copy whose shape depends on where it is seen from |
| `web/src/water.ts` | Water shader: ripples, sky reflection by angle and sun glints on the `water` and `lod_water` layers; no textures |
| `web/src/facade.ts` | Facade shader: brick, stone, ribbon-window and curtain-wall facades from a wall's UVs and colour; no textures |
| `web/src/notes.ts`, `notepad.ts` | Notes: data format, tickets, on-screen form |
| `docs/ARCHITECTURE.md` | Coordinate system and file formats |
