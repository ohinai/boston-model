# Architecture

This is the reference for how the model is put together. Read it before changing
the pipeline's output or writing a new client.

## The idea

Source data and the corrections in `fixes/` go in, tiles come out, and clients
only read tiles.

```
OpenStreetMap ───────┐
City tree inventory ─┤
fixes/ ──────────────┼─► pipeline ─► tileset.json + tiles/*.glb + tiles/*.json ─► viewers
(more sources) ──────┘
```

Three consequences follow from this:

- **Nothing built is committed.** Tiles are reproducible from the recipe, so git
  holds text that can be reviewed and merged.
- **Clients stay thin.** The browser viewer and any game-engine project load the
  same files and add only what is specific to them: rendering, controls, physics.
- **Accuracy improves in one place.** A fix added to `fixes/` reaches every
  client on the next build, and survives every later data update.

## World frame

Every tool and client shares one coordinate system, defined in
[`pipeline/boston_pipeline/world.py`](../pipeline/boston_pipeline/world.py).

| | |
|---|---|
| Projection | NAD83 / Massachusetts Mainland, metres (EPSG:26986) |
| Origin | State Plane E 236 000, N 901 000, which is on Beacon Hill at 42.358669° N, 71.063006° W |
| Axes | x east, y north, z up, all in metres |
| Heights | metres above NAVD88; the model is flat at z = 0 |

A state plane projection was chosen over latitude and longitude or a
tangent-plane frame because Massachusetts publishes its data in it, distances
are true metres across the whole city, and "up" stays vertical everywhere.

WGS84 coordinates from OpenStreetMap are read as NAD83. The two differ by about
a metre here, which is below the accuracy of the source data, and skipping the
datum shift makes the Python pipeline and the browser agree to the millimetre.

Changing the origin or the projection moves everything ever built, including
the positions recorded in notes. Treat these constants as permanent.

## Tiles

The world is cut into 256 m squares. Tile `(i, j)` covers
`[256·i, 256·(i+1))` east and `[256·j, 256·(j+1))` north of the origin. A tile
is named `i_j`, for example `-2_1`.

A building belongs to the one tile that contains its centre point and is never
cut at tile edges. Ground surfaces are cut exactly at tile edges.

`areas.toml` lists named areas as latitude and longitude boxes. A build rounds
the box outward to whole tiles.

### Output files

```
tileset.json        3D Tiles 1.1 tileset: one entry per tile
tiles/-2_1.glb      geometry for tile (-2, 1), binary glTF 2.0
tiles/-2_1.json     what is in that tile, as data
```

**`tileset.json`** follows the [3D Tiles 1.1](https://docs.ogc.org/cs/22-025r4/22-025r4.html)
specification. The root transform places the world frame on the globe for
Cesium-based clients. Each child tile has a translation to its south-west
corner. Project-specific facts live under `extras`: the projection string, the
origin, the tile size, the attribution text and the landmarks from `areas.toml`.

**Tile `.glb` files** are in glTF's axes (x east, y up, z south) relative to the
tile's south-west corner. Each layer is one node, one mesh and one material, all
with the same name:

| Layer | Contents | Height |
|---|---|---|
| `ground` | Paved ground not covered by anything else, told apart by per-vertex colour: sidewalk near a street, worn asphalt (a lot, an alley) behind the buildings (`yards.py`) | 0 |
| `green` | Parks, lawns, pitches, playgrounds, cemeteries, and the yards the aerial survey sees plants in (`yards.py`), with per-vertex colour by kind of surface | 0 |
| `beds` | Planted beds: soil under the whole bed, bare at the edge, and a low mass of planting in from it, with per-vertex colour. Also the mulch round a park's trees and the soil pit of a tree in a sidewalk. Solid | 0, planting 0.35 m |
| `paths` | Footpaths, plazas, piers, platforms, with per-vertex colour by surface (asphalt, brick, gravel and so on) | 0 |
| `roads` | Carriageways and the stalls beside a car park's aisles (`carparks.py`), with per-vertex colour (worn asphalt) | −0.12 m |
| `markings` | Road paint (crosswalks, centre lines, lane lines, stop lines), the stalls of car parks (`carparks.py`) and the lines and nets of pitches and courts (`sports.py`), with per-vertex colour. Not solid, no feature ids | 4 cm above the road, 5 cm above a pitch |
| `rail` | Surface track | 0 |
| `water` | Rivers, ponds, harbour | −0.6 m |
| `curbs` | Vertical faces around roads and water, and the top of the granite kerb: a strip 15 cm wide along every carriageway | up to 0, a kerb's top 1 cm |
| `building_walls` | Walls, with per-vertex colour and facade UVs. A building whose roof steps (`tiers.py`) has a wall along every step, from the lower roof up to the higher one. A building drawn from the City of Boston's 3D model (`city3d.py`) has the model's walls here, from the ground: one UV span for each flat wall face of the model, whatever its triangles | |
| `building_roofs` | Flat and pitched roofs (from `roof:shape`: gabled, hipped, pyramidal, skillion, mansard, gambrel, barrel, dome) and undersides, with per-vertex colour. The wall between the eaves and the ridge is in `building_walls` with UV (0, 0). A building drawn from the City of Boston's 3D model has all the model's roof faces here, flat or sloped, which are also the faces of its dormers, chimneys and rooftop boxes | |
| `trees` | Trees as low-poly shapes whose form, size and colour follow species and trunk size, with per-vertex colour | |
| `furniture` | Benches, lamp posts, litter bins, drinking fountains, flagpoles, traffic signals, stop signs, post boxes, bicycle racks and bus stops, with per-vertex colour | |
| `monuments` | Statues, sculptures, memorials, monuments, plaques and fountains. Placeholders of the right kind and size in the right place, not likenesses | |
| `figures` | Hand-made statue figures from `assets/` (today the equestrian statues), with per-vertex colour. Solid, casts shadows, and is shaded smooth by the viewer, so its parts need welded shared vertices. The pedestal stays in `monuments` | |
| `bridges` | Raised footbridge decks with railings, and the stone piers of things standing in the water beside them. Road and rail bridges over water (`spans.py`): the deck with its carriageway, tracks and sidewalks, kerbs, fascia, underside, piers, abutments, parapets and any ribs above the roadway, with per-vertex colour. Solid: a walker crosses on the deck. Each slice of a deck is in the tile its middle lies in | footbridges up to about 2 m; road bridges to their measured height above the water |
| `barriers` | Fences, walls, retaining walls, hedges, post-and-chain fences, guard rails, kerbs and rows of bollards, with per-vertex colour. Solid. Bollards on their own and stone blocks are in `furniture` | up to about 1.2 m by default |

Clients may rely on these names. The browser viewer uses them to decide what is
solid (everything except the crowns in `trees`; it makes trunks solid from each tree's `trunk`, see below) and to swap in its own materials.

Vertices in `building_walls` and `building_roofs` carry a `_FEATURE_ID_0`
attribute (declared with the `EXT_mesh_features` extension): the building's
position in the `buildings` list of the tile's data file. Vertices in `trees`,
`furniture`, `monuments`, `figures`, `bridges` and `barriers` carry it too, as a position in the
`objects` list. That is how a client tells what a click or a line of sight has
hit.

Meshes are written without normals. Every surface is flat-shaded, and glTF
requires a client to shade a mesh with no normals by each face's own normal.
Vertices are shared where position, colour, UV and feature id agree, and
indices are 16-bit wherever a mesh is small enough.

No two buildings have a surface in one plane facing the same way: drawn twice
there, a wall or a roof flickers between the two (see `depth.ts` below).
`overlaps.py` sees to it in two steps. Before anything is drawn, a building
drawn as a block (its footprint from its foot to its top) that stands partly
inside a taller block keeps only what the taller one does not fill: beside it,
under its foot, above its top. After a tile's buildings are drawn, every
triangle that lies within 3 cm and half a degree of the plane of another
building's triangle, facing the same way and overlapping it, has the overlap
cut out of it if its building comes earlier in the data; its UVs and colours
are carried over, so the windows on what is left stay where they were. That
covers what is not a block: the City's model of one building that reaches over
its neighbour, a part with a pitched roof mapped inside another. Buildings of
the neighbouring tiles are drawn aside and compared too, so both tiles agree
on who keeps a surface; a build of only some tiles does not let a building of
a tile it does not write cut anything.

Ground layers never overlap. Where two meet, the higher priority one wins:
roads, then rail, paths, water, beds, green, ground. Where two kinds of path
overlap, the first kind in `COVERS` in `tiles.py` shows. Where two green areas
overlap, the smaller one shows, so a pitch inside a lawn inside a park is a
pitch. Carriageways are also kept at
least a metre away from building footprints, so a street estimated too wide
cannot run into a house.

Wall UVs count facade cells rather than metres. Along each wall `u` runs from 0
to the number of window bays, and `v` from 0 to the number of storeys, so one UV
unit is always one whole bay by one whole storey. A client draws windows by
repeating a pattern or texture once per unit. Walls too short for a bay have
`u = 0` (blank), except a run of such walls adding to 4.5 m or more (a curved
front), where `u` runs on from facet to facet. Building walls also carry two
whole numbers that leave a repeating pattern unchanged: `u` starts at
`256 × n` and `v` starts at `64 × storeys` (0 above 62). Read them as
`floor((u + 0.5) / 256)` and `floor(v / 64 + 0.004)` and subtract them before
counting cells. A wall that says whether it has a shop front has a negative
`n`: `-(1 + seed + 4 × state)`, seed 0 to 3, state 0 for an ordinary ground
floor, 1 for a shop front (the map has a shop behind this wall), 2 for a wall
that starts above the ground (no shop front, no base course), 3 for a wall
of a style of its own, whose `seed` is then the style: 0 mirror glass, 1 an
arcade, 2 lapped boards (a timber house). A styled wall has its whole part even where it is too short for a
bay. An arcade's `u` runs over its arches plus 0.65 of a bay of plain wall
at each end (a wall too short for an arch counts its length in bays and has
none), its `v` carries the number of arches plus one where another wall's
carries its storeys, and the alpha of its vertex colour is the width of one
bay over the wall's height, times 255 (255 on every other wall). The walls of
buildings drawn from the map's outlines, from stepped roofs and from the
City's models say so. A `n` of 0 or more is the older form, still read (a
ballpark's outside wall and the wall behind a portico are written this way):
`seed 0 to 3, +4 if the wall starts above the ground, +8 × style` (style 1 is
a ballpark's outside wall), and on such a wall that starts at the ground the
viewer puts shop fronts on some brick walls by chance.
The browser viewer's facade shader uses these numbers for the seed (which
varies the facade from wall to wall), the shop front and to know where the
wall's top is.

**Tile `.json` files** describe the same square as data, in world metres:

```json
{
  "tile": [0, 0],
  "streets":   [{"id": "w426472927", "name": "Tremont Street", "kind": "primary",
                 "surface": "road", "width": 10.2, "path": [[256.0, 10.73], [251.62, 0.0]]}],
  "buildings": [{"id": "w29808921", "name": "Frank Sawyer Building", "pos": [92.8, 32.42],
                 "height": 37.0, "height_source": "height"}],
  "objects":   [{"id": "bprd:1416", "kind": "tree", "species": "English elm",
                 "height": 21.4, "pos": [120.1, 64.8]},
                {"id": "n123456789", "kind": "statue", "name": "George Washington Statue",
                 "pos": [130.2, 40.6]}],
  "areas":     [{"id": "w123456", "name": "Boston Public Garden", "kind": "park", "area": 96000,
                 "rings": [[[0.0, 0.0], [256.0, 0.0], [256.0, 90.5], [0.0, 80.2], [0.0, 0.0]]]}],
  "pois":      [{"id": "n257535860", "name": "Mildred F. Sawyer Library",
                 "kind": "amenity=library", "pos": [101.44, 34.85]}],
  "signals":   [[120.5, 80.25]],
  "fronts":    {"w29808921": [{"at": [92.8, -21.4], "source": "inferred", "space": 3.1, "yard": 1.6}]}
}
```

`fronts` lists the front doors the build estimated (`entrances.py`), by building:
`at` is where the door is, in metres east and *south* (the form
`measured/frontages.json` has), `space` the metres between the wall and the
nearest thing a stoop must not stand on, `yard` the depth of the front garden
where there is room for one, and `large` marks an apartment house, whose door
is in the middle of its front. Beacon Hill's are not here: they are in
`measured/frontages.json`. Absent where a tile has none.

Ids are OpenStreetMap ids with a type prefix (`n` node, `w` way, `r` relation),
`bprd:<n>` for a tree from the City of Boston inventory, or `fix:<file>#<n>`
for a feature added by a file in `fixes/`. A building part also has `part_of`,
the id of the building it belongs to, and takes that building's name.

`objects` lists everything drawn as a thing standing in the tile: each tree,
piece of furniture, monument, raised bridge, fence and wall. Each entry has `id`, `kind`
(`tree`, `bench`, `lamp`, `waste_basket`, `drinking_water`, `flagpole`,
`signal`, `stop_sign`, `post_box`, `bicycle_parking`, `bus_stop`, `lantern`,
`bollard`, `block`, `plaque`, `stele`, `obelisk`, `column`, `statue`,
`sculpture`, `monument`, `fountain`, `bridge`, or a barrier: `fence`, `chain`,
`wall`, `retaining_wall`, `hedge`, `guard_rail`, `kerb`, `bollards` or `gate`), `pos`,
and where known `name`. A barrier is listed once per tile, at the middle of its
longest piece. The modules behind `extras.py` add kinds of their own: on a pitch
`hoop`, `goal`, `goalpost`, `net` and `backstop`; in a playground or a park `play_swing`,
`play_slide`, `play_frame`, `play_seesaw`, `play_spring`, `play_sandpit`, `picnic_table`,
`chess_table`, `bbq`, `toilets` and `open_gazebo`; at a ballpark `foul_pole`, `light_tower`,
`landmark_sign`, `dugout`, `ballpark_board` and `on_deck_circle` (a position only: the
circle is paint on the ground). A tree also has
`species` (a common name) and `height` in metres. The height is an estimate
unless the data gave one. It also has `trunk`, the radius in metres of its drawn
trunk at 1.3 m (absent when no trunk is drawn). `areas` lists the named parks, gardens, pitches and
playgrounds that overlap the tile: `id`, `name`, `kind`, `area` in square metres
of the whole feature, and `rings`, the outlines of the part inside this tile.
A client uses them to say which park someone is standing in.
`height_source` is `height` (a measured height tag), `levels` (storey count),
`default` (a guess by building type), `override` or `town` (a height from the Town
of Brookline's footprints), `city` (the City of Boston's survey) or `lidar` (a roof measured from the USGS lidar point cloud of
2021, from `measured/building_heights.csv`; a tree whose height or crown width was measured the same way has `height:source` or `diameter_crown:source` "USGS lidar 2021" in the
source data and is drawn at that height). A building drawn from the City of Boston's
3D model has `model`, the city's model id. The buildings one model covers share it (the houses of a row the city modelled
as one, the parts of a building mapped in parts): each has `model` and is drawn from the faces of the model over it. One that
gets no face of the model that covers it has `absorbed_by`, the id of the building the model belongs to, and is not drawn as
an outline (only as a block, for any part of it the model leaves uncovered). This file is where
simulation will hang: signals, shop fronts and transit stops are positions and
facts here long before they are models.

### Levels of detail

Beyond the tiles a viewer has loaded in full, it draws a much simpler copy of the model, so a skyline is visible for
kilometres without loading every tile. The build writes it after the tiles (`lod.py`):

- **Files.** One glTF per super tile of 4 x 4 base tiles (1,024 m): `lod1/<I>_<J>.glb`, with `I = floor(tx / 4)` and
  `J = floor(ty / 4)`. `boston` has 36 of them, about 31 MB (a tenth of the full tiles' size).
- **Nodes.** Each base tile is its own node, `cell_<tx>_<ty>`, translated from the super tile's south-west corner (glTF axes,
  like a tile's own file), so a client can hide one cell at a time. A cell with nothing in it has no node. Each node has up to
  three meshes: `lod_land` (buildings, ground, lawn, roads: vertex colours, flat shaded), `lod_water` and `lod_trees` (the
  trees, as cards: below). The names repeat in every cell of a file and loaders make object names unique (three.js turns
  the second `lod_water` into `lod_water_1`), so a client tells the layers apart by the mesh's material, which has the
  layer's name too.
- **Content.** Buildings are extruded from simplified footprints (sheds under 60 m2 and 6 m tall are dropped, a pitched roof is
  flat at the eaves plus 40% of its rise, a building whose roof steps is one block per roof height, wall colour is the far tint the facade shader fades to).
  A building that stands out keeps its real shape instead (`lod.stands_out`): one the full tiles draw from the City's 3D model
  or with a pitched roof, whose top is 30 m or more above the ground and 4 m or more above its eaves (a spire, a dome, a
  tower on a podium, a hipped roof), and any such tower of 60 m: 1,406 buildings in `boston`. It is drawn face for face from its
  model, or with its roof, each wall face in its own far tint; a building the same model covers is then left out. The flat surfaces are the
  full tiles' own cut, non-overlapping, the land at z = 0 and the water at the full tiles' water level (z = -0.6, so open water has no step where a cell meets a full tile), cut at tile edges, simplified to 3 m as one coverage so shared edges stay
  shared. A tree with a crown of 3 m or more is a card in `lod_trees` (below). Paths narrower than 4 m, rail, furniture, barriers, paint
  and monuments are left out. There is no semantics file, no feature ids and nothing to collide with or pick.
- **The alpha of a colour in `lod_land`** is the share of the colour that is the surface itself: 255 on everything but a
  building's wall, and on a wall less by the share that is the sky in its glass (about 250 on brick and stone, 144 on a
  glass curtain wall, 13 on mirror glass). The colour is the two added up, so a client may ignore the alpha and draw the
  colour as it is. The browser viewer lights the wall's share and sends the rest out as light, as the facade shader does
  with a window's reflection, scaled by what glass shows in the direction the wall is seen from (`farWalls` in
  `web/src/facade.ts`): a deeper sky looked up at, the street looked down on from the air, and on mirror glass (an alpha
  under 0.12) the town in the lowest storeys. Painted on as colour, the reflection went dark wherever the sun was not on
  the wall, and the far copy of a glass tower stood navy beside the same tower in a full tile.
- **A tree in `lod_trees`** is a card: two triangles that stand east and up through the middle of the crown (the card
  faces south), from the lowest foliage to the top of the tree and as wide as the crown. There is no trunk. `TEXCOORD_0` is
  each corner's offset from the middle of the crown, in metres east and metres up, so in glTF axes `POSITION - (u, v, 0)` is
  that middle, `|u|` half the crown's width and `|v|` half the height of its foliage. `COLOR_0` is the colour of the crown
  as a whole (the leaf colour, between its shade and its sunlit tone, with the tree's own tint), and its alpha the shape: 255
  a round crown, 0 a cone standing on its foot (a conifer). A client that does nothing with this has a green card where
  each tree stands. The browser viewer turns every card to face the camera and draws the crown on it
  (`web/src/crowns.ts`): as wide as the crown and as tall as its foliage from the side, a disc from straight above and the
  outline of the same ellipsoid in between; a lumpy edge that differs from side to side; and the surface of a ball, lit by
  the sun and painted as the full tree is, in shade low down and underneath and sunlit on top. The drawn crown fills what
  the full trees' foliage fills, measured on 700 of them: 0.93 of the width and 0.77 of the ellipse. A tree is the one
  thing in the far copy whose outline is worked out for where the viewer stands: a solid that looks round needs hundreds of
  triangles, and with eight a far tree was a double pyramid. `boston` has 30,375 cards (of 36,162 trees).
- **In `tileset.json`.** `extras.lod = {"levels": [{"level": 1, "super": 4, "tiles": [{"uri": "lod1/I_J.glb", "super":
  [I, J], "cells": [[tx, ty], ...]}]}]}`. `levels` is a list so a coarser level 2 (16 x 16) can be added for a whole city.
- **Clients** show a cell only while its full tile is not loaded: the district is visible at once, each cell swaps out as its
  full tile arrives, and swaps back when it is unloaded. The browser viewer fetches the files by distance (out to 9 km),
  keeps full tiles within 1.2 km when LOD is present (1.8 km otherwise; 1 km or 800 m at a lower performance setting), thins the fog (0.00018) and draws no shadows on
  the far copy. Address switches: `?lod=0` turns it off, `?lod=tint` colours the far cells pink to show the seam, `?radius=`
  sets the full-tile radius and `?fog=` the fog density. Capture views take an `altitude` (above 2 m is flying).

## Pipeline

`boston-pipeline fetch <area>` downloads OpenStreetMap data through the Overpass
API into `data/raw/<area>/osm.json`, and the City of Boston tree inventory
([`inventory.py`](../pipeline/boston_pipeline/inventory.py)) into
`data/raw/<area>/trees.json`. `boston-pipeline build <area>` then runs four
stages:

0. **Apply fixes** ([`fixes.py`](../pipeline/boston_pipeline/fixes.py)). Turn
   each inventory record into an element shaped like an OpenStreetMap node,
   with the id `bprd:<n>`. Then read every file under [`fixes/`](../fixes) and
   apply it to all the downloaded elements: change tags, delete features, add
   new ones. Fixes use the same tag vocabulary as the source data, so
   everything after this point treats corrected and original data alike.
1. **Classify** ([`features.py`](../pipeline/boston_pipeline/features.py)).
   Interpret tags: what is a road, how wide, how tall is a building with no
   height, what a path is made of, which kind of green area, and which piece of
   furniture or monument a point is. All tagging conventions and default values
   live here. Then reconcile the trees: an inventory tree and an OpenStreetMap
   tree within 4 m of each other are one tree, and the inventory's is kept. In a
   park the inventory covers, OpenStreetMap trees it does not list are dropped.
   Elsewhere OpenStreetMap trees are kept.
2. **Prepare** ([`tiles.py`](../pipeline/boston_pipeline/tiles.py)). Buffer
   street centre lines into surfaces, derive the sea from coastline ways, pick
   out the footbridges that will be raised, and index everything spatially.
3. **Build tiles.** For each tile, look up what touches it, split the ground
   into layers, extrude buildings, place trees, furniture, monuments,
   bridges and barriers, and write the `.glb` and `.json`.

Each tile is built from index lookups alone, so build time grows with the
number of tiles rather than the size of the city, and tiles can later be built
in parallel or one at a time.

`boston-pipeline inspect <lat>,<lon>`
([`lookup.py`](../pipeline/boston_pipeline/lookup.py)) runs the first two stages
and reports what is at a position: each source feature's id and tags, and the
layer the spot is drawn in, including trees and objects. It is the starting
point for fixing anything.

Tree size and shape come from [`trees.py`](../pipeline/boston_pipeline/trees.py):
a table of genera gives each a form, a typical mature height and spread, and
leaf and bark colours. Height is the `height` tag if there is one, otherwise it
is estimated from trunk diameter along a curve that levels off at the genus's
mature height. Crown width is `diameter_crown` or the genus's spread. A tree
with a `diameter_crown` and neither a `height` nor a trunk size is sized from
the crown instead: its height is the crown width over the genus's spread. Except
where `height` or `diameter_crown` is set, these are estimates, not
measurements. Shapes for furniture and monuments are in
[`furniture.py`](../pipeline/boston_pipeline/furniture.py), and footbridge decks
in [`bridges.py`](../pipeline/boston_pipeline/bridges.py). Most benches in the
data state no `direction`, so [`facing.py`](../pipeline/boston_pipeline/facing.py)
turns each of those to look at the nearest path within 20 m. A bench inside a
paved area looks in from its nearest edge, and one with water within 10 m on
the side away from the path looks at the water. Against the 368 benches in the
pilot area that state a direction, 312 come out within 45 degrees of it. A
stated `direction` always wins. A footbridge that
crosses water on its own is raised in a gentle arch over the water (2.5% of the
raised length, between 0.3 and 0.8 m), and the water continues beneath it. The
parts of the bridge way that lie on the banks stay ordinary path, so paths that
run along the bank can still cross.

Road and rail bridges over water are raised by [`spans.py`](../pipeline/boston_pipeline/spans.py). The ways that
cross together (carriageways, tracks, sidewalks) are one *span*, worked out once for the whole scene in world metres:
its deck from the water's edge to the water's edge, its height (`bridge:deck` less `bridge:water`, or 2% of its
length), a profile that rises from the bank no steeper than 7%, runs level and comes down again, piers, and where
the structure is open. The deck is cut into slices across the bridge (every 3 m on the ramps), flat between one
cross-section and the next, and each slice is drawn in the tile its middle lies in, so a bridge that crosses many
tiles has no seam and no tile draws another's part. The ground layers leave out the carriageway, track and paths
under a deck, the road's paint is draped on it in `markings`, and `lod.py` adds a one-colour copy of the deck and
piers to the far view's land. Because the ground is flat, the ramps stand in for banks that really lie several
metres above the water: with terrain the deck keeps its measured level and the ramps go. Bridges over roads and
rail stay at ground level until the model has levels.

Barriers come from `barrier` ways in the OpenStreetMap download (fence, wall,
retaining wall, hedge, chain, guard rail, kerb, bollard and city wall), with
shapes in [`barriers.py`](../pipeline/boston_pipeline/barriers.py). A single
bollard or stone block is a point and goes in `furniture`. A gate way is the
opening in a fence or wall and is drawn open, with a stone pier at each end and
iron leaves swung back, in the tile of its middle (kind `gate`). Each barrier is opened where it would block a
walker. A path that crosses it cuts a gap as wide as the path plus 0.4 m, and no
barrier is drawn within 0.5 m of a path's centre line. It is also cut where it
lies in a carriageway, inside a building or under a raised footbridge deck, and
where it runs through the inside of a paved area such as a plaza (but not along
its edge). A path that only runs beside a fence does not cut it, because fences
usually stand right at a path's edge. A kerb is not opened by paths. A water
area tagged `edge=kerb` (a tag this project made up, set through `fixes/`) gets
a low stone kerb along its outer shore, on the land side.

Trees whose form is weeping (willows, and any tree whose common name says
"weeping" or whose botanical name has the cultivar 'Pendula') are drawn as a
broad dome with a hanging skirt that a walker can stand under, at least as wide
as they are tall. The species name *Betula pendula* does not count.

[`mesh.py`](../pipeline/boston_pipeline/mesh.py) holds the geometry helpers and
[`gltf.py`](../pipeline/boston_pipeline/gltf.py) a small glTF writer. The
pipeline depends only on numpy, shapely, pyproj and mapbox-earcut.

## Auditing

`boston-pipeline audit <area>` ([`audit.py`](../pipeline/boston_pipeline/audit.py))
checks the model against an aerial photograph. It runs the same first two stages
as `inspect`, then cuts the part of the area it was asked for (`--park` or
`--around`) into a grid of 120 m cells aligned to the world frame. For each cell
it writes, under `data/audit/<area>/c_<i>_<j>/`:

```
aerial.jpg      the photograph
overlay.jpg     the photograph with the model drawn on it
canopy.jpg      the photograph with the detected canopy outlined
features.json   what every number and outline on the overlay is
```

The photograph is the USGS NAIP survey of 7 July 2023, requested from the
service in EPSG:26986. That is the world frame's own projection, so a north-up
picture lines up with the model with no reprojection. Photographs are cached in
`data/raw/<area>/aerial/`. The overlay shows trees as numbered crowns, path
edges, beds, water, raised footbridges, buildings and furniture.

Canopy comes from the same survey's near-infrared band, read through the
service's vegetation-index picture. A pixel is canopy when it is clearly green
and dark in red; the constants are at the top of `audit.py`. Compact canopy blobs
with no tree under them become proposed trees (`C1`, `C2`, ...), and blobs that
belong to exactly one tree give that tree's measured crown width. Blobs touching
the picture's edge are skipped.

The audit never changes the model. Proposals and measurements are suggestions
to be checked by eye (the `/audit` command in
[`.claude/commands/audit.md`](../.claude/commands/audit.md) is the procedure)
and only then become files in `fixes/`.

### From the ground

`boston-pipeline ground <area> --park <name>`
([`ground.py`](../pipeline/boston_pipeline/ground.py)) is the audit's sibling at
eye level. It finds openly licensed, geotagged photographs inside the park on
Wikimedia Commons and, for each, writes under `data/ground/<area>/<id>/` the
photograph, pictures of the model from the same position, a `sheet.jpg` that
puts them together, and an `info.json` with the author, licence, date and
position.

The model pictures come from the viewer itself, so they show the same tiles a
visitor sees. [`capture.py`](../pipeline/boston_pipeline/capture.py) serves the
built viewer (`web/dist`) from a small local server and opens it in a headless
browser at `/?capture=/__capture/views.json`. That file lists each view (id,
latitude, longitude, heading, pitch). The viewer
([`capture.ts`](../web/src/capture.ts)) stands the walker on the ground at each
one, renders, and sends one POST per picture, then a final POST to say it is
done. This needs a Chromium-based browser (Chrome, Edge or Chromium) already
installed on the machine, and a viewer built after the tiles. As with the
audit, nothing here changes the model; the `/ground` command in
[`.claude/commands/ground.md`](../.claude/commands/ground.md) is the procedure
for checking a sheet.

## Browser viewer

[`web/`](../web) is a static site: TypeScript, three.js and Vite, with no
server-side part. It reads `tiles/tileset.json` from beside the page, or from
any address given as `?tileset=<url>`.

- [`city.ts`](../web/src/city.ts) loads tiles near the player, builds a
  collision structure for each, and answers "what street is this" and "what
  did that ray hit".
- [`player.ts`](../web/src/player.ts) is a capsule-shaped walker with gravity,
  plus a fly mode. A walker who arrives on foot starts a metre up and drops onto
  whatever is there, since a bridge deck or a bed stands above the ground around it. Collision is against the real tile geometry, so anything a
  future build adds (terrain, steps, bridges) is walkable without viewer changes.
- [`main.ts`](../web/src/main.ts) sets up lighting, sky and the on-screen text.
  The box the sun's shadows are drawn in follows the walker in steps, and each
  step is a whole number of the shadow map's texels, so the shadows do not
  twitch when it moves. The plain land plane under the model sits well below
  the water.
- [`depth.ts`](../web/src/depth.ts) draws each frame. The scene goes into a
  picture of its own, not straight to the canvas: 8 bits a channel, tone-mapped
  and in sRGB as the canvas was, with 8 samples a pixel (4 where the picture has
  more than 4.2 million pixels) and a 32-bit floating-point depth buffer that
  three.js fills in reverse (`reversedDepthBuffer`: 1 at the near plane, 0 far
  away). The picture is then copied to the canvas. The canvas's own depth
  buffer is 24 bits of fixed point, which with a near plane at 20 cm cannot
  tell two surfaces 40 cm apart from each other at 1.2 km, or 7 m apart at
  5 km: they flickered through each other as the camera moved. The reversed
  floating-point buffer tells 3 cm apart at 9 km. Where the browser lacks
  `EXT_clip_control` the frame is drawn straight to the canvas as before, and
  only then does the camera's near plane move out as the camera climbs
  (`fitNearPlane`), which is what kept the water from breaking into stripes
  seen from high up. `?depth=plain` asks for that path and `?samples=<n>` sets
  the samples, for comparing. What no depth buffer can settle is two surfaces
  in exactly the same plane, and the finer buffer shows those up more: the
  pipeline leaves none between buildings (`overlaps.py`, above).
  On its way to the canvas the picture gets *contact shading*: from the depth
  buffer alone, at half the width and height, how much of the sky each spot
  cannot see for what stands within 1.1 m of it, so that a wall meets the
  ground, a stoop its wall and a bush the soil with a soft dark edge. Sunlit
  ground is darkened less than shade. `?contact=0` leaves it out.
- [`surfaces.ts`](../web/src/surfaces.ts) gives the flat layers their detail in
  the shader, told from their colours: grain and wear, slabs, brick courses,
  tar-filled cracks and joints, dirt in the gutter, worn road paint, bark and
  leaves. Plants reflect no sky (`matte`): the standard material gives every
  surface seen edge on a sheen, which bleached the rims of crowns and laid a
  blue film on the lawns.
- [`paving.ts`](../web/src/paving.ts) tells that shader where in its street a
  spot lies: a 256 m map round the walker, a metre to a texel, of the direction
  of the nearest street (the slabs of a sidewalk lie along it) and the distance
  in from the kerb (gutters, seams, and which paint traffic wears).
- [`grass.ts`](../web/src/grass.ts) grows blades on the lawns, meadows and yards
  round the walker, 8 m squares at a time, from the triangles of the `green`
  layer; what they are is told from their colour (`grassHeight`), so courts,
  turf and dirt have none. They shorten to nothing at the edge of the circle.
- [`quality.ts`](../web/src/quality.ts) is the one performance setting (the
  menu beside the Walk button; `?quality=auto`, `best`, `balanced` or `fast`
  in the address; the choice is kept in `localStorage`) and the frame counter in the
  footer, whose tooltip has the frame's time, triangles, draws and picture
  size. A level sets these things together: the most device pixels drawn per
  CSS pixel (2, 1.5, 1), the samples a pixel holds (8, 4, 2), the side of the
  sun's shadow map (4096, 2048, no shadows), how far full tiles are loaded
  (1,200 m, 1,000 m, 800 m), how far grass grows round the walker (15 m, 9 m,
  none) and contact shading (on, on, off). Capture mode always uses `best`. `?samples=`
  and `?radius=` in the address still decide theirs. The default is `auto`
  (`Governor`): every visit starts at `best`, and while the frame rate over
  three seconds stays under 40 a second it goes to `balanced`, and from
  there under 28 a second to `fast`. A step that does not bring 15% more
  frames in the next three seconds is taken back (the drawing is not what is
  slow), and no step is tried for a minute after that, then two, then four.
  It never steps up by itself: under the screen's own limit the frame rate
  cannot say whether a better picture would still be smooth. Readings taken
  while a tile is loading, or under 2 frames a second (a window out of
  view), are left out.
  The shadow map is not drawn every frame: only when the shadow box has
  moved, a full tile has come or gone, or the setting has changed
  (`updateShadows` in `main.ts`), because the sun stands still and nothing
  that casts a shadow moves. Something new that moves and casts a shadow has
  to ask for it (`renderer.shadowMap.needsUpdate = true`).
- [`notes.ts`](../web/src/notes.ts) and [`notepad.ts`](../web/src/notepad.ts)
  handle notes, described next.
- [`lod.ts`](../web/src/lod.ts) loads the far copy and shows each of its cells
  only while the matching full tile is not loaded.
- [`capture.ts`](../web/src/capture.ts) is the capture mode (`?capture=<url>`)
  that takes pictures for the ground check, described above.

The page address carries `#lat,lon,heading` (and altitude and pitch when
flying). Positions are latitude and longitude so links survive any future
change to the world frame.

## Notes

A note is how someone walking the model reports a problem. Pressing `N`
records the position and view at that instant, then asks for a sentence or
two. The viewer has no server, so a note is kept in the browser's local
storage and filed by opening GitHub's new-issue page with the title and text
already filled in.

The ticket ends with a JSON block that tools read:

```json
{
 "boston_note": 1,
 "id": "n-mwuwi5s5-npqu",
 "standing": {"lat": 42.3544, "lon": -71.0702, "x": -590.29, "y": -477.24, "z": 0,
              "heading": 200, "pitch": -6, "flying": false},
 "looking_at": {"lat": 42.3542698, "lon": -71.0702649, "x": -595.56, "y": -491.73, "z": 0,
                "distance": 15.5, "layer": "monuments",
                "object": {"id": "n123456789", "kind": "statue", "name": "George Washington Statue"}},
 "tile": [-3, -2],
 "street": "Lagoon Path",
 "park": "Boston Public Garden",
 "near": "Japanese Lantern",
 "link": "https://ohinai.github.io/boston-model/#42.354400,-71.070200,200,0,-6",
 "data": "2026-11-24T14:25:35Z"
}
```

`standing` is where the author stood; `heading` is degrees clockwise from north
and `pitch` degrees above the horizon. `looking_at` is the first thing straight
ahead: its position, the tile layer it belongs to, for a building its id, name
and height, and for a tree, bench, lamp post, statue, bridge and the like its
`object` (`id`, `kind`, and `name` and `species` where known). `park` is the
named park or garden the author stood in. `data` is the timestamp of the source data the author saw.
These field names are a contract with [AGENTS.md](../AGENTS.md); add fields
rather than renaming them, and raise `boston_note` if the meaning changes.

A workflow labels such tickets `note`. On load the viewer reads the
repository's open issues through GitHub's public API and shows each note as a
marker where it was left.

## Desktop engines

Unreal Engine and Unity can load 3D Tiles through the open-source Cesium
plugins, which also generate collision for the tiles. See [UNREAL.md](UNREAL.md).
The engine project should stay a thin client like the browser viewer: it loads
tiles and adds engine-specific behaviour, and does not become a second place
where the city is edited.

## Known limits of the current design

- **One level of detail.** Far away, the viewer draws a simplified copy of each
  tile (see Levels of detail). A whole city needs a second, coarser level, and
  the far copy has flat roofs and no paths narrower than 4 m.
- **Flat-earth placement.** The whole tileset is placed on the globe as one
  plane, which drifts from the curved surface by about 8 m at 10 km from the
  origin. Per-tile placement fixes this when the area grows.
- **Uncompressed geometry.** The `boston` area is 495 tiles, about 7.8 million
  triangles and 195 MB, plus 20 MB of far-view files (the downtown pilot inside it
  is 70 tiles and about 1.5 million triangles). The viewer loads the tiles within
  1.2 km of you, about 70, and draws the far copy beyond. Tiles are already written without normals, with shared vertices and
  16-bit indices where they fit. Quantisation and mesh compression are standard
  glTF extensions and are not applied yet.
- **Tree crowns are not solid** (trunks are) and tree sizes are estimates.
  Bridges over roads and rail, and tunnels, are not modelled. A road bridge over water comes down to flat banks on
  ramps that are not there in the city.
- **Overpass for downloads.** Fine for a district. A whole-city build should
  read a regional extract instead.
