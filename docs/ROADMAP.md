# Roadmap

The aim is a city that feels real to walk through. Work is ordered by what a
person on foot notices most. Sources named here are described in
[DATA_SOURCES.md](DATA_SOURCES.md).

## Now: parks and gardens

Boston Common and the Public Garden first, then the other parks in the pilot
district. Done means someone who knows these places walks through and
recognises them at eye level.

### Done so far

- **Trees from the city inventory**, merged with OpenStreetMap's. The pilot has
  5,791 trees, 4,728 of them from the inventory. Each is drawn by species and
  trunk size. Heights and crown widths are estimates, not measurements.
- **Ground by surface.** Paths are coloured by what they are made of. Lawns,
  sports pitches, artificial turf, hard courts, playgrounds, bare dirt,
  gardens, scrub, woods and meadows are told apart. 100 planted beds are drawn
  as beds, not lawn.
- **Park furniture.** 1,191 lamp posts, 988 benches, 394 litter bins and 30
  drinking fountains.
- **Statues, sculptures, memorials, monuments and fountains** (48 statues, 36
  sculptures, 33 plaques, 17 fountains, 15 monuments), as placeholders of the
  right kind and size in the right place.
- **Footbridges over water** raised as arched decks with railings, with the
  water continuing beneath them. 35 are raised in the pilot, including the
  Public Garden's.
- **Checking against aerial photographs.** `boston-pipeline audit` draws the
  model on a leaf-on photograph, finds tree canopy from its infrared band, and
  proposes missing trees and measures crowns. A person or an assistant checks
  each cell before anything becomes a fix. The first audit of the Public Garden
  showed the footbridge was 4.9 m wide, not 3.2 m, and that roads and asphalt
  paths were drawn far too dark, so the palette was lightened. It also found
  rows of small clipped evergreens along the walks that are in neither the city
  inventory nor OpenStreetMap. These are being added as fixes, and crown
  widths of free-standing trees set from measurements, all from the photograph.
- **Checking from the ground.** `boston-pipeline ground` collects openly
  licensed photographs taken inside a park and shows the model from the same
  spots, standing on the ground, so what a walker would notice can be compared.
  The first run covered the Public Garden. It also found a bug: planted beds had
  no ground under the planting, so a walker who arrived inside one fell through
  the world. Beds now have soil under all of them, and a walker arriving on foot
  starts a metre up and drops onto whatever is there, such as a bridge deck or a
  bed.
- **Fences, walls and hedges.** The pipeline had never asked OpenStreetMap for
  `barrier` features. It does now, and draws them in a `barriers` layer: 227
  fences (12.0 km), 90 walls (4.2 km), 52 retaining walls (4.9 km), 51
  post-and-chain fences (2.2 km), 19 guard rails (3.8 km) and rows of bollards
  (8 rows and 58 single bollards), plus 11 stone blocks. They are opened where
  paths cross them and cut where they lie in a carriageway, a building or under
  a footbridge deck.
- **The lagoon's stone edge.** The Public Garden lagoon has a low stone kerb
  along its shore, set in `fixes/` with the project's own `edge=kerb` tag. It
  comes from MassGIS spring 2023 imagery, where a light band about 0.45 m wide
  sits on the shoreline at 64 of 100 places sampled.
- **Weeping trees.** Willows and other weeping trees are drawn as a broad dome
  with a hanging skirt a walker can stand under.
- **Water seen from the air.** Water used to break into stripes from high up
  because the depth buffer ran out of precision. The camera's near plane now
  moves out as it climbs.

  The fences, the lagoon's edge and the willows came out of the first ground
  check of the Public Garden (23 usable photographs of 29), where they were
  among the gaps seen most often.
- **Know where you are.** The viewer shows the name of the park you are in, and
  notes record it and what you were looking at, down to the tree or statue.
- **Statues on pedestals, and park lamps.** Statues stand on stepped granite
  pedestals. Washington and Hooker are a horse and rider (`statue=equestrian`,
  set by a fix), the Make Way for Ducklings ducks are low animals rather than
  nine statues, and a park lamp is a black post with a white globe.
- **Iron railings and chain fences.** Metal fences are pointed iron railings;
  chains have ball-topped posts and a sagging chain. The first ground check
  called the Garden's fences missing: they were in the data, and only looked
  missing from model pictures taken at the wrong spots.
- **The suspension footbridge and the Swan Boat landing.** The bridge has
  lattice railings, granite pylons with globe lamps, cables and stone piers
  (`bridge:structure=suspension`, set by a fix). The landing is an open hip-roofed
  pavilion on a dock with a painted edge. The first ground check said the bridge
  was missing: it was in the model, but the photograph's recorded position was
  65 m out and from there it was a grey sliver.
- **Trees that read as trees.** Crowns are lumpy skins with leaf-clump lobes,
  smooth-shaded, on flared and forking trunks. Conifers, pines, spires and
  clipped domes are told apart, and willows are domes with hanging strands.
  Trees cost about 18% more triangles.
- **Ground that looks like a park.** Ponds and lagoons are dark olive, asphalt
  is a neutral grey, lawns and beds vary in colour, and trees on a park's lawn
  stand in mulch rings.
- **More of the aerial audit applied.** Three inventory trees standing on bare
  lawn were removed and nine small trees added, checked against NAIP and the
  MassGIS leaf-off photographs of 2023 and 2025. Leaf-off is much clearer than
  NAIP for deciding whether a tree is there, and NAIP leans tall crowns to the
  north-north-east, so a shift under about 4 m is not evidence. Not yet checked
  on site.
- **Hand-made assets (a pilot).** `assets/` holds Blender models, made by
  scripts in headless Blender, that the pipeline places where it would draw a
  procedural shape; a missing asset falls back to the procedural one. Three were
  made: a park lamp (94 triangles, about 860 copies), a bridge pylon (746, four
  copies) and an equestrian figure (3,224, two copies, in a smooth-shaded
  `figures` layer). The horse and rider is clearly better than the procedural
  bars. The lamp and the pylon are only modestly better (the lamp is
  indistinguishable from 40 m) and a procedural lathe could do much the same. So
  assets pay where the shape is organic, not where it is a solid of revolution
  or a block. The three together add about 29,000 triangles (+2.2%). Tabled on
  26 November 2026: the three stay, and new shapes are drawn procedurally.
- **Gates.** Every `barrier=gate` (29 in the pilot) has a granite pier at each
  end, with an urn, ball or pyramid on top, and open iron leaves, clear for a
  walker. About 380 triangles each. The first ground check found the Garden's
  entrances bare.
- **Trunks you can bump into.** A tree's trunk is solid; the walker still
  passes under crowns and through a willow's skirt. Each tree's tile entry
  carries the trunk radius, so no triangles were added.
- **Facades.** Brick with coursing, recessed sash windows, stone sills,
  lintels, cornices and shop fronts; ashlar stone; ribbon-window slabs; and glass
  curtain walls, all drawn by one shader with no textures, from each wall's
  colour and storeys (not from each building's real face). Curved fronts now
  have windows. Style choices are hashed per wall, not data.
- **Road paint.** Crosswalks, double yellow centre lines, dashed lane lines and
  stop lines, in a new `markings` layer 4 cm above a darker, warmer asphalt.
  About 4% more triangles. Bike lanes, edge lines and turn arrows have no data.
- **Pitched roofs.** 353 buildings in the pilot with a `roof:shape` of gabled,
  hipped, pyramidal, skillion, mansard, gambrel, barrel or dome have a roof, and a
  row of mansards is one roof. Most buildings still have a flat roof, because
  they carry no roof tag. No eave overhang, dormers or chimneys yet.
- **Street furniture from the data.** Traffic signals with mast arms and
  pedestrian heads, stop signs, post boxes, bicycle racks, bus stops and shelters,
  slatted benches and bracket-arm street lamps. About 1,500 things in the pilot
  that were in the data and never drawn.
- **Garden landmarks.** Make Way for Ducklings as a mother and eight ducklings,
  detailed standing statues on bell and shaft pedestals, Washington's horse fitted
  to a warm-grey pedestal, fountain figures, the Japanese lantern and a flag at
  the Goody memorial.
- **Far view.** Simplified copies of every tile (36 files, 17 MB) show the skyline out to
  7 km, and the viewer loads full tiles only within 1.2 km, so a walker sees Back Bay and
  downtown from Coolidge Corner and the whole area from the air. The full tiles are
  untouched. Pitched roofs are flat in the far copy.
- **The west.** A second area, `boston`, adds Back Bay, Kenmore, Fenway, the
  Longwood edge and North Brookline out to Coolidge Corner and Washington Square
  and the Brookline Reservoir (495 tiles). The map is downloaded in strips. Brookline's street and park trees
  (7,336) and the heights of 4,095 buildings come from the Town of Brookline's
  public layers, which state no licence and are used on the owner's judgement.
  Boston's side takes its building heights from the city's own roof-break survey
  (2010, PDDL): 56% of the buildings in the area, so "from default" fell from
  52% to 9%. Buildings put up since 2010 still guess.
- **Parks, round 5.** Sports pitches (lines, nets, hoops, goals, 25 baseball diamonds),
  playgrounds (generic equipment), allotment plots, bandstands, Fenway Park
  (raked stands, the Green Monster, foul poles, three light towers, the Citgo
  sign), the Frog Pond, a rebuilt rose garden, fountains and plazas in the South End
  squares, and about 3,800 trees found in the aerial photograph in parks the
  inventories do not cover (the Fens, the Esplanade, the Riverway, the Greenway,
  Columbus Park, the Southwest Corridor, Cambridge). 190 trees that stood inside
  buildings were dropped, and 81 Brookline records of trees that are gone.
  Still open: running tracks, batting cages, dugouts and bleachers at the other
  fields, Fenway's netting, pergolas, the Mall's missing statues,
  species for the trees found from above, trees in private yards (the inventories
  cover street and park trees only), and parks outside the area (Cambridge's
  Science Park, Cypress Street Playground's west side).
- **Stepped buildings.** Where the city's roof-break parts show a building's roof
  stepping (a tower on a podium, a low wing, set-backs), the building is drawn as
  tiers: each face at its own roof height with a wall along every step
  (`tiers.py`). 435 of the 15,259 buildings with a survey height in the `boston`
  area, for +0.4% triangles and +1.3 MB. Brookline's footprints carry one height
  each, so its buildings stay one block. Still open: the wall colour and facade
  style come from the height the survey gave most of the building, not the tallest
  tier, so a glass tower on a brick podium can keep the podium's look.
- **Real roofs.** The City of Boston's 3D models (CyberCity 3D and the Planning Department, from aerial photographs; PDDL) give
  7,170 buildings of the `boston` area their own roofs and walls instead of an extruded outline: hips, gables, mansards,
  dormers, chimneys, towers on podiums and set-backs, with the facade shader's windows on every wall. Each model stands on the
  city's terrain mesh (the roof-break survey has no ground in Allston and Brighton), is matched to the building of the map it
  overlaps most, is skipped where the map and the survey say the building has been rebuilt, and covers the buildings the map
  splits a row into (9,266 more). What the models leave of an outline is drawn as a block. The tiles grow from 196 MB to 281 MB
  and from 7.8 to 9.3 million triangles. Still open: the roof colour (every roof takes the building's palette colour, not
  slate or copper), dormer and chimney colours, the 58 models with walls wound inside out, and Brookline.
- **Second ground check, and the owner's photographs (30 November 2026).** The Public Garden's 30 photographs were
  compared again with today's model, and Boston Common's 40 for the first time (45 usable in all). Of about 100 things
  the first Garden check found, a third are fixed, over a quarter partly, a quarter still stand. What this round drew
  from the checks and from 35 photographs the project owner took on the Esplanade and at the Garden's fence:
  - Willows are a low mound of narrow strands in three tiers on a short trunk that forks into heavy limbs (they were a
    dome with a fringe of metre-wide triangles). Mature round, oval and vase trees stand on a forking trunk and limbs
    that carry the foliage in clumps, so a walker looks under the crowns (`trees.py`). Triangles in the pilot: +9.9%
    for the whole round, most of it trees and the fence.
  - Water has ripples, reflects the sky by angle and glints under the sun; a pond mirrors its dark banks
    (`web/src/water.ts`).
  - Wall materials come from the City of Boston's assessment records (PDDL; `assessor.py`): 4,190 of the pilot's 5,048
    buildings, brick 56% to 72%, so Beacon Hill and Back Bay are brick and not a random mix.
  - The Garden's street fence is drawn as the cast-iron fence it is (`fence:style=cast_iron_ornate`), with 575 m of
    hedge behind it and 1,152 m of brick sidewalk outside it traced from the MassGIS leaf-off photographs of 2023 and
    2025 (`fixes/public-garden/street-*`).
  - Asphalt park paths are darker and warm, which reads neutral in shade (they came out pale blue-grey).
  - `ground` waits out Wikimedia's rate limit and carries on an interrupted search.
- **Measured heights, and the Common's landmarks (third round, 30 November 2026).**
  - Tree heights are measured from the USGS lidar point cloud of spring 2021 (`lidar.py`, `measured/`): 4,146 of the
    pilot's 5,609 trees, with the trees the lidar cannot see properly set aside by rule (under a roof or a neighbour, or a
    sapling where the lidar saw an old tree). The Public Garden's 51 clipped evergreens, guessed at 3.5 m, measure 2.2 to
    3.1 m and are drawn as the broad low domes the photographs show. 71 buildings that stood at a guessed 12 m (kiosks,
    pavilions, the two carousels) take a measured roof.
  - The same lidar corrects three landmarks: the Soldiers and Sailors Monument is 25.2 m (it was 21 m from a shadow),
    the Washington statue 8.5 m (tagged 11.6 m), and the Parkman Bandstand is redrawn to its measured podium, colonnade,
    dome and stair.
  - On the Common: the bandstand is a domed colonnade on a podium, the monument a stepped base, a pedestal with bronze
    figure groups, a banded column and a statue; the Frog Pond carousel is a round striped pavilion and a lone stand of
    bleachers is rows of seats (`playgrounds.py`, `monuments.py`). Flagstaff Hill's ring and spokes are brick, 20 paths
    have their measured widths, and the Frog Pond's deck is its real outline (MassGIS aerials of 2023 and 2025).
  - Along the river, from the owner's photographs: the bike path's dashed yellow centre line (one stretch, from the Marsh
    Chapel footbridge to the Harvard Bridge, tagged `lane_markings=yes`), 140 m of green fence between the path and Storrow Drive, and a concrete pad
    under every bench that stands on lawn.
  - Brick paving is a duller, browner red, measured against asphalt in the MassGIS aerial (it came out pink).
  - The State House is drawn from the City's 3D model, which it could not use before (the map's heights for its parts
    were 4 to 7 m low, and the building stands on a 10 m slope): real roofs for the Bulfinch front, the marble wings and
    the annex, each part in its own colours; a gold dome, drum, lantern and finial sized from the lidar (46.8 m to the
    finial's tip above the front lawn); and its portico as an arcade under twelve columns (`porticos.py`,
    `fixes/beacon-hill/`). Its rear annex is yellow brick and its front has three storeys of windows, both on the
    owner's word. Buildings mapped in parts now share their model part by part (63 in the pilot), government
    buildings, churches and schools get no shop fronts, and every building shows a row of windows for each storey the
    map counts (2,046 buildings in the pilot have a usable count; about half of them change by a row or more).
  - The Brewer Fountain is a tiered fountain, its pool, basins and height from the lidar and the aerial.
- **The lidar for the whole area, shop fronts from the map (fourth round, 5 December 2026).**
  - `boston-pipeline lidar boston` measures the whole published area (24 tiles): 27,179 of its 35,161 trees have a
    measured height, where only the pilot's had one. Every return is first moved 0.3 m west and 0.85 m north, the
    survey's offset from the map, found on 1,163 lone trees.
  - Crown widths from the same point cloud for the trees that stand alone (`crowns.py`): 5,716 trees are drawn at a
    measured width. Against crowns measured in the aerial photograph they are closer than the estimates they replace
    (1.0 m against 1.6 m in the pilot).
  - Every flat roof is measured (23,532 buildings). 3,463 buildings that stood at a guess or at a count of storeys
    take a measured roof, 184 the City surveyed in 2010 take the roof of the building that has been built there
    since, and where the City's 3D model and the map's height disagree the lidar says which to draw (79 models kept).
  - A wall has a shop front only where the map has a shop, a cafe, a bank or the like behind it: 1,028 walls in the
    pilot, where the shader used to put one on some 11,600 brick walls by chance.
  - A row of houses the City modelled as one is drawn house by house from the model, each in its own colours, with
    its own storeys and shop fronts.
  - Ten more monuments have heights from the lidar (the Hooker and Sumner statues, the Ether Monument, the Japanese
    Lantern, the Hamilton statue, and on the Common and the State House grounds); the Beacon Hill Eagle Monument is
    a plain column of 17.4 m (`column=plain`), not a block.
- **Far water, and Fenway Park (fifth round, 8 December 2026).**
  - Water no longer changes colour as a walker comes near it. The viewer told the far copy's water by its mesh's name,
    and the loader renames names that repeat within a file, so all but one cell of each far file was drawn in a plain
    dark blue with no sky in it. It is told by its material now (`web/src/lod.ts`). The far copy's water also lies at
    the full tiles' level, 0.6 m down, where it stood above them and left a pale line across open water (`lod.py`).
  - `boston-pipeline build boston --around LAT,LON --size METRES --out DIR` builds only the tiles round one place
    (16 tiles in two minutes), for looking at a change before the full build.
  - Fenway Park's field (`ballfield.py`, `fixes/fenway/field.*`): the warning track, where the map's pitch stopped at
    the grass and left grey ground (traced on the MassGIS photograph of 2023), both dugouts, the two bullpens with
    their dirt pads, mound, plate and the fence along them, and the on-deck circles. The diamond was checked against
    the pitcher's mound in the lidar: within half a metre.
  - Its stands (`stadium.py`, `fixes/fenway/ballpark.toml`): the three grandstands are drawn in levels measured in the
    lidar, where each was a blank dark box: the uncovered rows at their real, gentler rake, the upper level's rail, an
    opening with columns, the roof's edge and canopy, and a glazed block up to the roof. The bleachers rise to their
    measured 11.1 m, the arched brick wall that faced the field at centre field is gone, and the Green Monster has
    seats on top (to 13.4 m), a rail, a street face and a long low scoreboard.
  - Eight light towers where there were three guessed ones about 30 m out of place: each lamp bank's position, length,
    height and top are from the lidar, and each was checked in the MassGIS photographs. The board above the
    centre-field bleachers is a plain dark panel on a steel frame (`boards.py`), and both foul poles moved to where
    the lidar has them (23.6 m and 19.6 m tall).
  - Still open at Fenway: the covered grandstand under the upper level is a striped face, not rows going back under a
    roof; what stands between a stand's measured levels (seats or glass) is the generic shape, as are the scoreboard
    and the Monster's street face; the board's lower edge is the lowest catwalk the lidar saw behind it, not its
    measured foot; the right-field roof bank is a truss and is drawn on a short mast; which end of a bullpen has the
    mound is a guess; netting and the bullpens' benches are not drawn; the low concourse buildings between the
    first-base stand and Van Ness Street (8.8 m and 17 m in the lidar) are not in the map, so the stand's 25 m back
    wall stands bare a few metres from the street; and the streets round the park lie 1 to 3 m above the field, so on
    flat ground the outside walls stand that much too tall.
- **Road and rail bridges over water (sixth round, 8 December 2026).**
  - Every road or railway bridge over water stands on its own deck (`spans.py`): 23 in the published area, where
    each was a strip of asphalt lying on the water. The ways that cross together (carriageways, tracks, sidewalks)
    are one bridge. From the water's edge to the water's edge it rises, runs level and comes down again, with piers in
    the water and the water running on underneath, kerbs and the road's paint on the deck, and a railing or a wall
    along each edge. A walker crosses on it, and the lamps mapped on it stand on it.
  - The Harvard, Longfellow and Boston University bridges and the railway bridge under the last are measured in the
    USGS lidar and checked on the MassGIS photograph of 2023 (`fixes/bridges/`). The Harvard Bridge's roadway is
    7.1 m NAVD88 over water at 0.25 m and 22.7 m wide, behind a railing 1.0 m high. The Longfellow crests at 12.6 m
    between stone parapets 1.4 m high; its seven piers have their measured sizes, steel arches spring between them,
    and its four towers are stone under low domes, 29 m above the water (they were one brick tower and three with
    ribbon windows, at the map's 31.3 m). The BU Bridge has the two steel ribs that stand 7.6 m above its roadway,
    with hangers and bracing, and the railway comes out from under it. What kind of bridge each is (girders, steel
    arches, a steel truss) is from Wikidata.
  - A chimney, a stack, a tank, a silo or a tower the map has as a building has plain walls (about 40 structures,
    the Longfellow's towers among them): each had rows of windows up its shaft.
  - Where two bridges cross, their measured levels say which is on top. Where nothing was measured the two meet
    on the ground as before, so no deck stands as a wall across a street (Charlesgate, where the overpass and
    Beacon Street cross over the Muddy River, is unchanged).
  - Still open: the ground is flat, so every deck comes down to the banks on ramps that are not there in the city.
    The Harvard Bridge climbs 6.3 m in 134 m where the real roadway is almost level with Back Bay; the Longfellow
    reaches 9.9 m of its 11.7; the BU Bridge, 100 m long, reaches 2.4 m of 11.5, and the railway under it is a low
    trestle 1 m above the water (4.4 m measured) that stops at the road bridge's flank. With terrain the decks keep
    their measured levels (`bridge:deck:profile` is in the fixes for that day) and the ramps go. The Harvard
    Bridge's piers stand at a generic spacing (the lidar and the photographs see a bridge from above); an arch's
    rise and its solid spandrels are generic; the Longfellow's piers have pointed ends where the real ones are
    round with a bay, and its towers are plain shafts with no finial; the railway bridge has no lattice girders;
    the other 19 bridges stand at a guessed height (2% of their length, at most 2 m); and bridges over roads and
    railways, with the roads and paths that pass under a bridge on its bank, are still on the ground.
- **Copley Square: the Public Library and the Hancock tower (seventh round, 8 December 2026).**
  - 200 Clarendon is mirror glass (`building:material=mirror` in the map, `features.facade_style`, `fMirror` in
    `web/src/facade.ts`): one tall pane to a storey between thin dark gaskets, showing the sky at the height the
    sight line is mirrored to, the town in its lowest storeys and from above, and each pane a slightly different
    piece of sky. It was a pale stone house 241 m tall with sash windows: the map counts 63 storeys, one more than a
    wall's UVs can carry, so the wall said nothing about its height and the colour rule took it for a low building.
    It counts 60 now (Wikidata, and the map's own outline). In the USGS lidar its roof is 239.9 m above the pavement
    and its outline, notches included, is the map's to 0.3 m; neither needed changing.
  - The Boston Public Library is drawn from the City's 3D model, which the map's 19 parts kept off it: each was
    given an estimated 24 m and a skillion roof (`fixes/copley/public-library.toml`). Against the lidar at 88 points
    the model is right to 0.36 m at the median. So the McKim Building has its hipped tile roofs round the
    courtyard, the courtyard itself with its low roofs, and eaves at 21 m where the walls stood 24 m under 6 m of
    roof; the Johnson Building has its bays, its sloping roof edge and its white flat roof. Roof colours are from
    the MassGIS aerial of 2023.
  - The McKim Building's three street fronts are an arcade (`facade:style=arcade`, `fArcade`): a base course, a
    plain ground storey with small windows, a belt course, a row of tall round-arched windows with a panel under
    each and a roundel over every pier, a frieze, a cornice and a line of copper cresting, between plain corner
    piers. What kind of front it is comes from Wikidata (Renaissance Revival); the base, the belt course and the
    cornice lie where the lidar's returns against the wall put them.
  - Still open: the number of arches is not data (12 to a front, one about every 5.2 m: they cannot be counted from
    the air, and a count seen on site would go in `facade:bay`); the wall colour of both buildings is a stone from
    the palette, not a measured one; the terrace, steps, doors, lamps and seated figures before the Dartmouth
    Street front are not drawn, nor the inscriptions; the courtyard's walls and the Johnson Building's are ordinary
    stone walls with sash windows; the plant on the roofs is missing, as it is from the model. The tower mirrors a
    sky and a town of one colour each, not the buildings round it, and its lower block is drawn as the map has it.
- **The far view from whichever side it is seen (8 December 2026).** The far copy and the full tiles were photographed
  from the same nine places, on the ground and in the air. Two things made the far copy look like another town:
  - *Tops.* Every building was a box with a flat top, so a spire, a dome, a pyramid or a tower on a podium changed shape
    where its full tile took over. A building that stands out now keeps its real shape in the far copy (`lod.stands_out`:
    drawn from the City's model or with a pitched roof, its top 30 m or more up and 4 m or more above its eaves, or a
    tower of 60 m): 1,406 buildings, face for face. The far files grew from 20 to 30 MB. From across the Charles the skyline
    of the far copy and of the full tiles are now hard to tell apart.
  - *Glass.* The far copy painted the sky a window reflects onto the wall as colour, so it went dark with the wall on
    the side the sun was not on: glass towers stood navy from the north and medium blue once their tile loaded, and
    200 Clarendon slate grey. A far wall's colour now says how much of it is sky (its alpha), and the viewer sends that
    part out as light for the direction the wall is seen from (`farWalls`), with the numbers of the facade shader.
  - Also: an arcade (the Public Library) faded to the tint of ribbon windows at a distance, because its wall counts
    arches where others count storeys; it fades to cut stone now, in the shader and in the far copy.
  - Not done: buildings under 30 m keep flat tops, which shows from the air. Nothing was stored per direction: the far
    copy is solid geometry, right from every side as far as it goes, and what depended on the side it was seen from
    was its shading. (The trees were still eight-triangle double pyramids: next entry.)
- **Far trees turned to the viewer (9 December 2026).** A far tree was a double pyramid of eight triangles, a diamond
  from the side and a square from above, and only trees with a crown of 6 m had one: until its full tiles arrived, a
  park was a field of green spikes. A far tree is now a card of two triangles in a mesh of its own (`lod_trees`), and
  the viewer turns each card to face the camera and draws the crown on it (`web/src/crowns.ts`): the outline of an
  ellipsoid as wide as the crown and as tall as its foliage, which is an ellipse from the side and a disc from above,
  with a lumpy edge that changes as one goes round the tree, shaded as a ball and painted by the full tree's own
  rule (shade below, sunlit on top). A conifer is a cone on a round foot. It is the one thing in the far copy whose
  shape is worked out for where the viewer stands.
  - The first crowns were too fat beside the full trees. Measured on 700 full trees of `boston`, the foliage reaches
    0.93 of the crown's width and covers 0.77 of the ellipse that wide and that tall, from the side and from above; the
    drawn crown is fitted to both. A far tree also keeps the tint of its own full tree now.
  - At two triangles a tree, every tree with a crown of 3 m or more has a card: 30,375 of the 36,162 trees of `boston`,
    where 19,863 had a pyramid. The far copy went from 1,187,058 to 1,092,388 triangles and from 30.3 to 31.1 MB.
  - Not done: a far tree has no trunk, so from close by (at the start, before the full tiles arrive) a crown hangs in
    the air; a weeping tree is a round crown like any other; the cards cast no shadow, as nothing in the far copy
    does, so a far park is lighter than the same park in full detail.
- **Less flicker: depth to spare, 8 samples a pixel, a steady shadow box (9 December 2026).** Things flickered as they
  came into view. Measured, not guessed: the camera was moved 3 mm a frame for 16 frames at seven views, and the pixels
  whose brightness went up and came down again by more than 8% were counted. Over the seven views 2,035 did; 158 do now.
  - *Depth.* The viewer drew into the canvas's own depth buffer, 24 bits of fixed point, with the near plane at 20 cm:
    that cannot tell two surfaces 40 cm apart from each other at 1.2 km. Each frame is now drawn into a picture with a
    reversed 32-bit floating-point depth buffer and copied to the canvas (`web/src/depth.ts`). Tried with pairs of
    squares in the sky, 30 cm apart: the old buffer mixed them from 1.2 km out, the new one keeps squares 3 cm apart in
    order at 9 km. The near plane no longer has to move out as the camera climbs. The picture is tone-mapped and
    in sRGB like the canvas, so nothing else about the image changed (the mean colour of eight test pictures is the
    same to a tenth of a level).
  - *Samples.* Most of what still flickered was not depth: lamp posts, railings, signal poles, road paint and tree
    limbs, all thinner than a pixel from 100 m away, covered now one sample of their pixel and now two out of four. The
    picture has 8 samples a pixel (4 where it has more than 4.2 million pixels). On five views that took the count from
    about 250 a view to about 20.
  - *Shadows.* The box the sun's shadows are drawn in follows the walker in steps. It now moves by whole texels of the
    shadow map: moved by a fraction of one, every shadow edge was cut along other texels and all the shadows twitched
    at once (seen from the air, 1,111 pixels changed on one step; 2 do now).
  - *A building drawn twice.* The finer buffer showed up a wall that flickered as a whole: 500 Kendall Street is mapped
    as a relation and again as that relation's own outline, so it was built twice, in the same walls. Seven buildings
    of `boston` are mapped so; each is now drawn once (`features._drop_doubled_outlines`).
  - Already in place, and checked: a full tile and its far cell change places in one step, never both and never
    neither; a tile is dropped 400 m further out than it is loaded, so it does not come and go at the edge; the facade
    and water shaders fade their detail by its size on screen.
  - *Buildings mapped through each other.* The finer buffer also showed up every place where two buildings are
    drawn in one plane. Counted in the finished tiles (triangles of different buildings within 3 cm and half a degree
    of one plane, facing the same way, overlapping): 97 pairs of buildings shared 26,086 m² of wall and roof. Most are
    parts of one building mapped through each other (the Koch Institute's, 100 Memorial Drive's, the Prudential
    Tower's two roofs at one height); the rest are the City's model of one building reaching over its neighbour,
    a block mapped on the roof of a model that has the same walls, and Fenway Park's right-field corner, mapped as a
    building and again as the seats on its roof. `overlaps.py` settles them in the pipeline. A block that stands
    partly inside a taller block keeps only what the taller one does not fill (51 pairs and 7,423 m² were left after
    that). Then, in each finished tile, what lies in one plane with a surface of a building later in the data is cut
    out, the neighbouring tiles' buildings included: no pair is left. The later building keeps the surface, which is
    what was seen before the depth buffer could tell the two apart, so the model looks as it did and holds still. Round
    Kendall Square, built both ways and measured as above at twelve views: 5,009 pixels flickered, 124 do now (100
    Memorial Drive alone: 4,360 to 31). The seven views above went from 158 to 73. The build takes no longer.
  - *Paper walls on stepped roofs.* The City's survey and the map's outline never agree exactly, and what the
    survey's parts leave uncovered of a footprint has the building's own height. So a strip of that height, a hair or
    a metre wide, ran between a low wing and the outline's edge and stood up round the wing as a wall as tall as the
    building with nothing behind it: 203 of the 435 buildings whose roof steps had one, 20,400 m² of wall. `tiers.py`
    now cuts the footprint on a grid of a millimetre, and a strip of one roof under 40 cm wide (or uncovered ground
    under 1.5 m wide) that runs along another roof is shared out between the roofs it lies along, the lowest first.
    Ten buildings keep a piece under 1.6 m long, 35 m² together. 25 more buildings step (460): cut exactly, their
    faces did not cover their footprint and they stayed one block. 54 buildings are drawn as stepped roofs up close
    (21 had a paper wall; one keeps 3 m²); about 400 are drawn from the City's 3D model there and use their steps
    only in the far copy, which loses its paper-thin blocks the same way. No two surfaces share a plane afterwards
    either.
  - *Walls of the City's models out of place.* The reader (`city3d.faces`) joins the triangles of a model that lie
    in one plane into flat faces. It told planes apart by their distance from the world's origin, each taken along
    the triangle's own normal and rounded to 10 cm: a tenth of a degree between two normals is 3 m at 1.7 km. So
    triangles of one wall fell into different faces, and triangles of walls metres apart into one face, which was
    then flattened to their mean. Measured against the City's own triangles in all 7,813 models of `boston`:
    181,800 m² of wall stood more than 25 cm from where the City drew it (866 models), 105,600 m² more than a metre
    (468 models; worst the Prudential complex, where half of the north wall of Avalon Exeter stood 5.4 m behind the
    other half and the street showed through the gap), and 2,300 m² of roof lay more than 25 cm too high or too low.
    A triangle is now in a face's plane when its normal is within 1° of the normal of the face's largest triangle and
    its corners are within 10 cm of that plane, measured at the plane. No wall stands more than 25 cm from the City's
    now, and 2 m² of roof does. One wall is one face more often (505,000 faces, from 630,000), so its windows are
    counted over the whole wall: facades that broke along a diagonal, or were stone at one end and glass at the
    other (the New Balance headquarters), are whole. Four models turned out to be plain blocks, which the outline
    draws, and two more are drawn; 7,255 buildings are drawn from a model. The build takes no longer.
  - *Frames per second, and one performance setting.* The footer shows the frames per second (its tooltip: the
    frame's time, the slowest frame, triangles, draws, the picture's size and samples). A menu beside the Walk button
    sets how much is drawn (`web/src/quality.ts`): Best picture (the viewer as it was), Balanced
    (at most 1.5 device pixels a CSS pixel, 4 samples, a 2048 shadow map, full tiles to 1 km) and Fastest (1 device
    pixel, 2 samples, no shadows, full tiles to 800 m). The default is Automatic: every visit starts at Best, goes
    to Balanced while the frame rate over three seconds stays under 40 a second and from there to Fastest under 28,
    and takes a step back that did not bring 15% more frames (then nothing is tried for a minute, two, four). It
    does not step up again by itself, so a slow half minute costs the rest of the visit its best picture: under
    the screen's own limit the frame rate cannot say whether a better picture would still be smooth. Tried only
    with made-up frame rates, on a machine that never drops a frame. The choice is kept for the next visit;
    `?quality=fast` in the address sets it for one. At every level the shadow map is now drawn only when the
    shadow box has moved or a tile has come or gone, not every frame: it was a second drawing of everything that
    casts a shadow, 2.2 of the 3.0 million triangles of a frame from the air over Back Bay. Measured on one fast
    graphics card (an RTX 4070, a picture of 1024 x 768), the card's time for a frame: from the air 5.0 ms before, now 3.6 ms at Best, 2.2 ms
    at Balanced and 1.8 ms at Fastest; in Boylston Street 4.1 ms before, now 3.7, 3.4 and 3.1 ms. Not measured on
    a slow machine or a large screen, where the pixels and samples a level saves count for more. Capture mode
    always draws at Best, and its pictures are the same pixel for pixel as before.
  - Not done. The far copy is not settled in the same way beyond its blocks (a model that keeps its shape there can
    still share a wall with a block). A full tile replaces its far cell at once at
    1.2 km, with no fade between the two. Shadows end at the edge of their box (280 m from a walker, 900 m from the
    air) with no fade, and are coarser above 60 m. What is thinner than a pixel still shimmers a little: 8 samples
    halve it, and only smoothing over several frames would end it. `?depth=plain` and `?samples=4` show the viewer as
    it was, for comparing.

### Still to do

**Draw what the data has, and what it does not**

- Gates are plain: no arched overthrow or scrollwork, and a gate between two
  buildings shows only its leaves. The Garden's fence has no pierced band at its
  foot, plain pyramids for its fleur-de-lis heads, and no hedge on the Charles
  Street side or along half of Arlington Street, where the aerial was unclear.
- Lamps. Both parks' checks (11 photographs) call the park lamp a thin plain post
  where the real ones are heavy cast iron with a fluted base; the Esplanade's are
  tall plain poles with a box head. The park lamp is one of the three hand-made
  assets, which are tabled, so this needs the owner's word.
- Park buildings and monuments on the Common still drawn as stand-ins: the Frog
  Pond pavilion, the two garage entrance pavilions (granite and iron lattice; the
  facade shader has no such wall) and the Embrace memorial. The Brewer Fountain
  has no figures and a generic pedestal. The bandstand's stair is the measured
  plan with generic steps, and the lawn shows between its podium and the paved
  ring round it.
- The State House: whether the block between the Bulfinch front and the yellow
  annex is red or yellow brick has not been checked (it is drawn red); the
  wings' and the annex's rows of windows follow the map's count of three, which
  nobody has checked; the windows behind the columns are two plain rows; the
  pediment over the columns is the City model's block, not a triangle; the front lawn's terraces are flat, and from Derne Street the rear is
  10 m short, until there is terrain.
- Kerbs along the Common's brick paths, and tall fences round its ball fields.
  (The ground checks' other claims about its ground, wide grey plazas at the
  garage pavilions and a dirt infield on the baseball field, did not hold up
  against the aerials.)
- Along the river: the railing on the sea wall by the Harvard Bridge (the data's
  green railing way lies along Storrow Drive, mostly inside the carriageway, and
  is cut away), the centre line on the rest of the bike path, the Esplanade's
  lamps, the natural banks with shrubs.
- Two monument heights the lidar leaves in doubt: the Ether Monument (7.7 m in
  the returns, 12 m in the map) and the Washington statue (8.5 m; its shadow in
  the 2025 photograph suggests up to a metre more). Either wants a measurement
  on the ground.
- Heights the lidar contradicts and the build leaves as stated: some 150
  buildings with a mapper's `height` and 300 with the Town of Brookline's
  (`boston-pipeline lidar boston --details FILE` lists them). Each wants a look
  at the photographs and then a fix, or a rule like the one for the City's
  survey once the Town's survey date is known.
- The skyline and landmark buildings, such as the Arlington Street Church
  spire. The data has no tower parts or heights for it or for Emmanuel Church,
  so this needs part outlines from a source we may use.
- Likenesses for statues: the figures are plausible but blocky up close, and
  the Ether Monument's shaft is plain. The hand-made horse's arm is held out
  like a salute from the front.

**Checking against photographs**

- Audit Boston Common and the rest of the pilot's parks, and turn what the
  checks confirm into fixes.
- The ground checks' findings are in `data/ground/pilot/*/findings.json` and
  `data/ground-common/pilot/*/findings.json` on the machine that ran them (not
  committed). Run the check again after the next round to see what moved.
- Build the MassGIS leaf-off imagery into the audit. With the leaves off, path
  widths, beds, benches and trunk positions can be checked, which the leaf-on
  photograph cannot show.

**Trees that read as trees**

- Crown widths inside rows and groves: the lidar's crowns are taken only for
  trees that stand alone (one in six), because touching crowns cannot be told
  apart sector by sector. The leaf-off shortfall of a bare crown's top is not
  quantified, and a tree under an unmapped neighbour takes the neighbour's height.
- Pitched roofs from the lidar: buildings with a `roof:shape` are not measured,
  and a house the map draws flat takes the median of its pitched roof.
- Foliage that reaches the ground (spruce, thuja) can still be entered up to
  the trunk, and the 43 clipped domes have no trunk to bump into.
- Crown undersides are dark and featureless.

**Water**

- Frog Pond on the Common, which is not mapped as water.

**Ground**

- Done December 2026: yards, lots and sidewalks told apart from the aerial
  survey, granite kerbs, tree pits, slabs that follow their street, and grass
  round the walker. Still to do: front gardens are bare lawn (they want hedges
  and shrubs), and brick sidewalks are drawn only where the map says brick,
  though many in the South End and on Beacon Hill are.
- The viewer now raises Boston Common and Beacon Hill from the City's 2011
  terrain mesh (`web/src/terrain.ts`). Extend terrain across the rest of the
  city, refine steep edges with USGS elevation and check building entrances
  against the grade, especially where a row of houses shares one model.

After that, parks improve through notes: walk, press N, fix.

## Next: the rest of the pilot district

- **Roof shapes where the city has no model.** The city's 3D models give real roofs to most of Boston (see "Real roofs" under
  "Done so far"). Brookline has none: its buildings are blocks, and `roof:shape` is read only where a mapper set it. Detail the
  models leave out: a hip or gable on the 1,108 models that are a single flat roof is not needed, but the walls of the 58 models
  wound inside out are lost, and so are chimneys and dormers on the buildings the models do not match.
- **Bridges and tunnels.** Footbridges, road bridges and railway bridges over
  water are raised already (on ramps, until there is terrain). Raise bridges
  over roads and rail and elevated roads to their real level and let walkers
  pass under them. Open up building passages.
- **Sidewalks.** Use mapped sidewalks and the city's sidewalk inventory instead
  of treating everything beside a road as pavement.
- **Street furniture.** Lamp posts, benches and bins are drawn from
  OpenStreetMap. Traffic signals, the city's street lights and hydrants are not,
  and should come from the city inventories.
- **Facades.** Storey counts and materials from data; then a way to contribute
  a hand-made facade or a whole landmark model.

## Then: the whole city

- **Pinned source data.** Build from a dated snapshot rather than a fresh
  download, so feature ids cannot shift under the fixes that refer to them.
- **Regional extract.** Read OpenStreetMap from the Geofabrik extract rather
  than the Overpass API.
- **A second level of detail.** A coarser 16 x 16 level for the whole city, and
  simplified silhouettes for landmark buildings.
- **Smaller tiles.** glTF quantisation and mesh compression.
- **Hosting.** Somewhere that can hold a whole city of tiles, since they do not
  belong in git.
- **Globe placement.** Place each tile on the globe individually so the model
  follows the Earth's curve.

## Later: a living city

- **Transit.** MBTA trains and buses running to the schedule, then to the live
  feed.
- **Traffic signals** that cycle, then vehicles that obey them.
- **Places you can enter or use.** Shops and stations as interactive points.
- **Time of day and weather.**

## Alongside

- **Notes without a GitHub account.** A small relay service that files tickets
  on a visitor's behalf.
- **Touch controls** so the viewer works on phones.
- **Unreal Engine project** that loads the published tiles through Cesium for
  Unreal, with a walking character. See [UNREAL.md](UNREAL.md).
