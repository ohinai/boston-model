# Data sources

Every source the model uses or plans to use, with its terms. Facts here were
checked against the publishers' pages on 24 November 2026. Before adding a new
source, confirm its licence allows redistribution of derived work and add it to
this page in the same pull request.

## In use

### OpenStreetMap

- **Used for:** building footprints and heights, streets, paths, parks, water,
  coastline, trees, fences, walls, hedges, chains, guard rails, kerbs and
  bollards (`barrier` features), shops and other named places, traffic signals.
- **Licence:** [Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/).
- **Credit required:** "© OpenStreetMap contributors", linked to
  <https://www.openstreetmap.org/copyright>. For games and simulations a
  credits screen is acceptable
  ([attribution guidelines](https://osmfoundation.org/wiki/Licence/Attribution_Guidelines)).
- **Share-alike:** the built tiles are distributed under ODbL as well. Whether a
  3D mesh counts as a "produced work" or a "derivative database" is not settled
  by any OSM Foundation guideline, so this project takes the cautious reading.
  The pipeline being public satisfies the requirement to share the method.
- **Corrections:** errors and gaps are fixed in this repository's `fixes/`
  folder, not upstream, and those files are ODbL as well.
- **How it is fetched:** the [Overpass API](https://wiki.openstreetmap.org/wiki/Overpass_API)
  for single districts. Its usage policy asks for fewer than 10 000 queries and
  1 GB per day, and no parallel requests. For the whole city, use the
  [Geofabrik Massachusetts extract](https://download.geofabrik.de/north-america/us/massachusetts-latest.osm.pbf)
  (about 300 MB) instead. Three public Overpass servers are tried in turn. A
  server whose copy of the map is more than 3 days old is passed over, and
  the download fails if none has a current copy.

### City of Boston tree inventory

- **Used for:** the position, species and trunk size of street and park trees.
  Drawn by species and trunk size; see [ARCHITECTURE.md](ARCHITECTURE.md).
- **Licence:** Open Data Commons Public Domain Dedication and License (PDDL).
- **What it gives:** position, botanical and common name, and trunk diameter at
  breast height in inches. It has no height and no crown width.
- **How it is fetched:** `boston-pipeline fetch <area>` pages through the
  Parks and Recreation (BPRD Trees)
  [feature service](https://services.arcgis.com/sFnw0xNflSi8J0uh/arcgis/rest/services/BPRD_Trees/FeatureServer/0)
  for the area's box and saves it as `data/raw/<area>/trees.json`. The same
  data is listed on data.boston.gov as `bprd-trees`.
- **Ids:** `bprd:<n>`, so fixes can change or delete a tree like any other
  feature.
- **Merging with OpenStreetMap:** an inventory tree and an OpenStreetMap tree
  within 4 m are one tree, and the inventory's is kept. In a park the inventory
  covers, OpenStreetMap trees it does not list are dropped. Elsewhere they are
  kept. In the pilot this gives 5,791 trees: 4,728 from the inventory and 1,063
  from OpenStreetMap only (1,480 duplicates merged, 267 dropped).
- **Caveats:** positions are good to about a metre. Species names are
  inconsistent between records, and some records are only a genus. Records for
  empty planting sites and stumps are ignored. It is a living dataset edited
  continuously, so a fresh download can differ from the one a build used. Trees
  missing from it or removed since are corrected in `fixes/`.

### Town of Brookline: tree inventory and building footprints

- **Used for:** the `boston` area only (the line `extra_sources = ["brookline"]` in its table in `areas.toml`). Trees: position,
  species and trunk size of Brookline's street and park trees, which the city's inventory does not cover. Buildings: the height
  of OpenStreetMap buildings that have no `height` or `building:levels` of their own. Code: `pipeline/boston_pipeline/brookline.py`.
- **Licence: none stated.** Neither ArcGIS layer carries a licence, terms of use or copyright text (checked 26 November 2026).
  They are used on the project owner's judgement of 26 November 2026, knowing there is no explicit grant. This is the one
  exception to "Anything with no stated licence" below. Credit: "Town of Brookline" (written into every tile and into
  `tileset.json` as "Town of Brookline tree inventory and building footprints"). To remove the data, delete the
  `extra_sources` line from `[boston]` in `areas.toml` and rebuild: nothing else changes and the pilot never used it.
- **Services (public, no key):**
  - Trees: https://services1.arcgis.com/Oknk0tvfHOElpgGU/arcgis/rest/services/Brookline_Tree_Viewer_Web_WFL1/FeatureServer/0
    (16,348 records in the whole town; 7,383 in the area's box).
  - Buildings: https://services1.arcgis.com/Oknk0tvfHOElpgGU/arcgis/rest/services/BuildingFootprint/FeatureServer/0
    (13,708 in the whole town; 7,218 in the box).
  `boston-pipeline fetch boston` pages through both (2,000 records a page) into `data/raw/boston/brookline_trees.json` and
  `brookline_buildings.json`.
- **Fields used.** Trees: ID, OBJECTID, ScientificName, CommonName, Cultivar, DBH, YR_PLANT, IsStump, CONDITION, PARKTREE,
  CG_NOTES. Buildings: TYPE, NUMSTORIES, BLDGHEIGHT, TOP_GL, COMMENT, COMMENTS.
- **Units, as checked.** DBH is in inches (trees planted in 2007 to 2009 read 1.5 to 2, a planting caliper; per-species medians
  match Boston's inventory, which is inches). BLDGHEIGHT is in feet and is the Town's storey count times 13 ft (2.55 storeys is
  33.15 ft): an assessed figure, not a survey. TOP_GL is a LiDAR top above ground in feet.
- **Trees.** Ids `brk:<ID>` (the 109 usable records with no ID get `brk:<1,000,000 + OBJECTID>`), so fixes can change or delete
  one like any tree. Stumps, dead trees (CONDITION 4) and records with neither species nor size are left out (47 of 7,383), and a
  DBH above 100 inches is a typing error (455 and 1,721 occur) and gives no size. For trees planted after the 1994 baseline
  the DBH is the caliper at planting and was never updated, so 0.3 inch a year since planting is added (this makes the median 3
  inches into 11, close to the 12 of the 1994 baseline trees). The 122 newest records have no ScientificName: it is taken from the same common name elsewhere in the layer.
  Records whose species is "Unknown" take it from the Town's own free-text note where that is one of 24 exact notes ("pine",
  "european beech"). Merging with OpenStreetMap: within 4 m is one tree and the Town's is kept (42 merges); unlike Boston's
  inventory it does not drop OpenStreetMap trees in parks (the Town's inventory is not a survey of every park tree, and 112 of the
  123 OpenStreetMap-only trees there are more than 15 m from any Town tree). The result is 7,336 trees.
- **Buildings.** BLDGHEIGHT in feet times 0.3048, or NUMSTORIES times the Town's typical height for that many storeys when the
  height is blank; a footprint marked "DEMOLISHED 2021" (526), a covered walkway or foundation is ignored; an outbuilding (TYPE
  OUTBLDG, whose figure is copied from the house) takes its LiDAR top when that is 7 to 20 ft; a claim above 60 ft is dropped
  where the LiDAR top is under 55% of it (32 of the 37 are Village Way rowhouses). A footprint matches a building when it overlaps
  half of the smaller of the two; several footprints give the figure that covers most of the building's area. OpenStreetMap's own
  `height`, `building:levels` and `min_height` win; fixes win over everything. The built tile entry says `"height_source": "town"`.
  In the `boston` build 4,095 of 24,946 buildings (16%) get a height this way: "from default" falls from 68% to 52%.
- **Cannot tell:** when a DBH was measured (every record is stamped 6 March 2026, a migration), whether the 1994 baseline trees
  have been remeasured, which stems a multi-trunk tree's DBH counts, or what is under the 183 footprints with no height.

### City of Boston building survey: roof-break parts

- **Used for:** the `pilot` and `boston` areas (the word `city_heights` in `extra_sources` in `areas.toml`). The height of OpenStreetMap buildings that have no `height` of their own, and a measured height in place of a count of `building:levels` where the two agree. Code: `pipeline/boston_pipeline/cityheights.py`.
- **Licence:** Open Data Commons Public Domain Dedication and License (PDDL), stated on the Planning Department's [3D data download page](https://www.bostonplans.org/3d-data-maps/3d-smart-model/3d-data-download) (read 27 November 2026), and on data.boston.gov for this dataset. No condition on use; the credit "City of Boston Planning Department building heights" is a courtesy, written into every tile and into `tileset.json`.
- **Service (public, no key):** https://gis.bostonplans.org/hosting/rest/services/Boston_Buildings/FeatureServer/9 (128,608 parts citywide; 22,920 in the `boston` box). `boston-pipeline fetch` pages through it (2,000 a page) into `data/raw/<area>/city_heights.json`.
- **Fields used:** IEL_TYPE (BLDG, OUTBLDG; others are ignored), BLDG_HGT_2010.
- **Units, as checked.** BLDG_HGT_2010 is in FEET above the ground (`ROOF_ELEV_2010` minus `GRND_ELEV_2010`): against the 451 OpenStreetMap buildings of the box with a metric `height` the ratio is 3.29 (74% within 15% of 3.2808), the tallest part is 788 ft (the John Hancock Tower) and a level is 11.8 ft (3.6 m) in the median. It is a 2010 LiDAR survey: a newer building is missing, a demolished one is still there.
- **How it is used.** A part belongs to an OpenStreetMap building when it overlaps at least half of the smaller of the two; the parts together cover 30% of the building; the height that covers most of the building's area (the area-weighted median) is its height, so a rooftop bulkhead does not make a house a tower. OpenStreetMap's own `height`, `min_height` and `building:min_level` win, so do fixes, and so does a `start_date` after 2010. A count of levels is replaced only when the survey is within 0.7 to 1.4 times what the levels give. In the `boston` build 16,134 buildings get a height this way (3,362 of them had only a count of levels; 643 kept theirs because the survey disagrees): "from default" falls from 52% to 9%. The built tile entry says `"height_source": "city"`.
- **Stepped roofs.** The same parts say where a building's roof changes height. A building that took its height from the survey (`height_source` "city"; not a `building:part`, not raised on `min_height`, no pitched `roof:shape`) whose parts, by the same overlap rule, differ in height by 1.5 m or more is drawn as tiers (`pipeline/boston_pipeline/tiers.py`): the footprint is cut along the parts' outlines, each face stands at its own roof height, and a wall runs along every step. Roofs within 1.5 m of each other are one roof, and a box on a roof or a wing under 30 m² is not drawn, so rooftop bulkheads and survey noise do not split a plain block. The building's `height` in the tile data becomes its tallest roof, and `inspect` lists the roofs. In the `boston` build 435 of the 15,259 buildings with a survey height (2.9%) are tiers: 337 with two roof heights, 67 with three, 31 with four or more. That adds 30,291 triangles (+0.4%) and 1.3 MB to the 495 tiles. A part whose outline hugs the building's by less than a millimetre leaves zero-area slivers when the footprint is cut; they join the neighbouring roof (the first version looped for ever on one, so the loop is bounded and the neighbour lists are mutual). The Town of Brookline's footprints carry one height each, so Brookline buildings do not step.
- **Not used yet:** the detailed roof models (see "Building shapes" below).

### City of Boston property assessment: what the walls are made of

- **Used for:** the `pilot` and `boston` areas (the word `assessor` in `extra_sources` in `areas.toml`). The wall material of OpenStreetMap buildings that carry neither `building:colour` nor `building:material`, which the pipeline otherwise guesses at random by height. Code: `pipeline/boston_pipeline/assessor.py`.
- **Licence:** Open Data Commons Public Domain Dedication and License (PDDL). data.boston.gov states "License: Open Data Commons Public Domain Dedication and License (PDDL)" on the [Property Assessment](https://data.boston.gov/dataset/property-assessment) page (CKAN `license_id` `odc-pddl`, http://www.opendefinition.org/licenses/odc-pddl) and on the [Parcels (2025)](https://data.boston.gov/dataset/parcels-2025) page (read 30 November 2026). No condition on use; the credit "City of Boston Assessing Department" is a courtesy (in the cached file and the module).
- **Datasets (public, no key):** "Property Assessment", the FY2026 file (resource `ee73430d-96c0-423e-ad21-c4cfb54c8961`, updated 22 May 2026, 184,552 rows), read through https://data.boston.gov/api/3/action/datastore_search_sql; and the outlines, "Parcels (2025)", https://gisportal.boston.gov/arcgis/rest/services/Parcels/Parcels25/MapServer/0 (`map_par_id` is the assessment's `GIS_ID`). The 2026 parcel layer is on the same server but has no dataset page, and so no stated licence, yet; the two differ by four parcels in three thousand in the pilot area. `boston-pipeline fetch` pages the outlines for the area's box, then asks for the assessment of those parcels 250 at a time into `data/raw/<area>/assessor.json` (4,157 parcels, 12.6 MB for the `pilot`; the `boston` box is about five times the area, so expect some 60 MB and several minutes).
- **Fields used:** `GIS_ID`; `EXT_FNISHED` (sic), the exterior finish; `STRUCTURE_CLASS`. Nothing else is requested: the table also holds owners, mailing addresses, values and dates, and the query names its three columns and groups the rows in the database, so none of it reaches this machine, the cache or a log.
- **Codes, as checked.** `EXT_FNISHED` mixes two schemes: letters (`B - Brick/Stone` 53,045 rows, `M - Vinyl` 42,986, `W - Wood Shake`, `F - Frame/Clapbrd`, `C - Cement Board`, `A - Asbestos`, `G - Glass`, `S - Stucco`, `V - Brck/Stn Venr`) and numbers (`01 - Brick`, `09 - Wood Siding`, `03 - Poured Concr`, `10 - Alum/Vinyl`, `12 - Conc Block`, `02 - Stone`...); 22,598 rows are empty. Both are read by the code before the dash (`FINISH_MATERIALS`): brick, stone, concrete, glass, plaster, wood (shake, clapboard, siding), vinyl (vinyl, aluminium, asbestos and cement-board cladding) and metal; "O - Other" and "P - Asphalt" say nothing and are set aside. `STRUCTURE_CLASS` (`C - Brick/Concr`, `D - Wood/Frame`, `B - Reinf Concr`, `A - Struct Steel`, `E - Metal`) is filled for 17,000 of 184,000 rows (larger and commercial buildings) and is the second source where a parcel has no finish (brick, concrete, wood or metal; steel frame says nothing about the skin).
- **How it is used.** A condominium has a row per unit under the master parcel's id: the commonest finish among a parcel's rows is the parcel's. A building takes the material that covers most of its footprint, counting each parcel it overlaps by the area of overlap; at least half of the building must lie on parcels with a known material. A parcel with several buildings gives each the same finish, except small structures (garages and sheds), roofs alone, shelters and underground buildings, which keep their guess. Parts of a mapped building (`building:part`) are matched one by one. A mapper's `building:colour` or `building:material`, and a fix's, always win. The tag written is `building:material` with `building:material:source` naming the dataset, so the existing palettes (and the facade shader, which draws reddish walls as brick) do the rest; wood and vinyl have palettes of their own, never reddish. Buildings drawn from the city's 3D models take their wall colour the same way.
- **What is wrong with it.** A "brick/stone" finish is drawn as brick: brownstone is a veneer of sandstone and comes out as brick red. The finish is one value per parcel, so a shop front or a modern addition on a brick row is brick too. It is an assessor's field record, not a survey, and a rebuilt building may keep its old class until the next visit.
- **Also in the records, not used yet:** `YR_BUILT` and `YR_REMODEL` (a better `start_date` than OpenStreetMap has), `LIVING_AREA` and `GROSS_AREA` (floor area, a check on storeys), `ROOF_STRUCTURE` and `ROOF_COVER` (flat, gable, hip; slate, asphalt, tar and gravel), and `LUC`/`LU_DESC` (the use of the parcel, which would tell shops from houses on a ground floor).

### USGS NAIP aerial imagery

- **Used for:** checking the model against a leaf-on photograph: whether a tree
  crown exists and how wide it is, and the colour of surfaces. The `audit`
  command draws the model on it and finds tree canopy from its near-infrared
  band (see [ARCHITECTURE.md](ARCHITECTURE.md)). And, since December 2026,
  telling green ground from paving wherever the map has nothing: `boston-pipeline
  landcover boston` reads the near-infrared and red bands at one pixel a metre and
  writes one bit for every 2 m square to `measured/ground_green.npz`, from which
  the build draws back yards and front gardens (`landcover.py`, `yards.py`).
- **What:** National Agriculture Imagery Program, 0.3 m, acquired 7 July 2023,
  four bands. The service gives natural colour, false colour and a vegetation
  index through its `renderingRule`. Only this one acquisition is served for
  Boston.
- **Licence:** public domain.
- **Access:** the
  [USGS NAIP ImageServer](https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPImagery/ImageServer),
  `exportImage`. The audit asks for EPSG:26986, so the picture lines up with the
  model with no reprojection.
- **Caveats:** tall things lean a few metres away from the camera. Shadows can
  be mistaken for crowns, so work out which way they fall in each picture
  before judging. A crown over a paved yard reads as green ground. A tree planted since 2023 is not in it. Tree heights cannot
  be read from it.

### MassGIS aerial imagery

- **Used for:** measuring things that are clear with the leaves off, such as the
  width of the Public Garden footbridge and of paths, and telling evergreen
  trees from bare ones in early spring (a dense evergreen is solid, with a sharp
  shadow). It is not yet built into the `audit` command; that is on the
  [roadmap](ROADMAP.md).
- **What:** 15 cm, leaf-off, spring 2019, 2021, 2023 and 2025. Services
  `USGS_Orthos_2019`, `orthos2021`, `orthos2023` and
  `Massachusetts_Aerial_Imagery_2025` under
  `https://tiles.arcgis.com/tiles/hGdibHYSPO59RG1h/arcgis/rest/services/`.
- **Licence:** the ArcGIS items say "No restrictions apply to these data", and
  that acknowledgement of MassGIS is appreciated. Credit MassGIS.
- **Access:** Web Mercator map tiles only, with no token. Level 20 is the native
  resolution.

### USGS 3DEP lidar point cloud, 2021: measured heights

- **Used for:** the `pilot` and `boston` areas (the word `lidar` in `extra_sources` in `areas.toml`). The height of every tree
  it can measure, the crown width of every tree that stands clear of its neighbours, and the roof height of buildings: those
  no other source gives a height (the park kiosks, pavilions and sheds that stood 12 m tall), those known only by a count of
  storeys, and those rebuilt since the City's survey of 2010. It also settles which is right where the City's 3D model of a
  building and the height stated for it disagree. Read once by `boston-pipeline lidar boston`
  (`pipeline/boston_pipeline/lidar.py` and `crowns.py`; `pip install -e "./pipeline[lidar]"` for the LAZ reader) into three
  tables, `measured/tree_heights.csv`, `measured/crown_widths.csv` and `measured/building_heights.csv`, which are
  committed: a build, and the site's publish run, cannot download the point cloud, so they read the tables. Measured by hand
  from the same returns, with the numbers in each fix's `why`: the Soldiers and Sailors Monument (25.2 m), the Parkman
  Bandstand (podium, colonnade, dome and stair), the Washington statue in the Public Garden (8.5 m, not the 11.6 m it is
  tagged), the Brewer Fountain (6.7 m, its two basins and its pool), the Massachusetts State House: its dome (a sphere of
  7.2 m radius on a drum, 37.9 m to its top where OpenStreetMap had 32 m), lantern and finial (46.8 m), the levels of its
  portico, and the ground its front stands on; and ten more monuments of the Common, the Public Garden and the State House
  grounds (`fixes/*/monument-heights.toml` and the entries beside them: the Hooker statue 8.7 m, the Beacon Hill Eagle
  Monument 17.4 m, the Ether Monument 7.7 m where it is tagged 12 m, and others); and four bridges over the Charles
  (`fixes/bridges/`): the deck's outline from the returns classed as bridge deck (17), the roadway's level at mid-span and
  along the bridge, the water's level under it from the returns classed as water (9), the parapet's height, the
  Longfellow Bridge's piers where they stand out beyond the deck and the tops of its four towers, and the ribs above the
  Boston University Bridge's roadway.
- **What:** "MA_CentralEastern_2021_B21", USGS 3D Elevation Program, quality level 2, collected 20 March to 24 April 2021
  (leaves off), published 13 October 2022. One LAZ file per 1.5 km tile (LAS 1.4, point format 6; about 13 returns per m2),
  NAD83(2011) / UTM zone 19N, heights NAVD88 (GEOID18), metres. Classified by the contractor: ground (2), building (6), bridge
  deck (17), water, noise, and everything else above the ground as vegetation (3, 4, 5), which includes walls, poles, cranes
  and monuments.
- **Licence:** a US Government work in the public domain
  ([USGS terms](https://www.usgs.gov/faqs/what-are-terms-uselicensing-map-services-and-data-national-map)). Each tile's metadata
  record gives its access constraint as "None. Any downloading and use of these data signifies a user's agreement to
  comprehension and compliance of the USGS Standard Disclaimer" and asks that "Acknowledgement of the originating agencies
  would be appreciated in products derived from these data". Credit: USGS 3D Elevation Program, written into the tiles'
  attribution where an area uses the lidar (`tiles.LIDAR_ATTRIBUTION`) and shown in the viewer's credit line.
- **Access:** tiles are listed by the [TNM Access API](https://tnmaccess.nationalmap.gov/api/v1/products) (dataset "Lidar Point
  Cloud (LPC)") and served from rockyweb.usgs.gov. Four tiles cover the pilot (572 MB) and 24 the `boston` area (3.2 GB),
  kept in `data/lidar/`. The server refuses a second connection and gives about 100 KB/s, so the command downloads one tile
  at a time and resumes.
- **Registration.** The survey's returns lie about 0.3 m east and 0.85 m south of where the map and the tree inventories put
  things (NAD83(2011) against the WGS84 positions they use, which the world frame treats as one): the median offset of the
  crown's top from the mapped point of 1,163 lone inventory trees, borne out by 250 OpenStreetMap trees and the monuments
  measured by hand. Every return is moved by that much before anything is measured.
- **How a tree is measured.** The ground is the ground returns in 1 m cells; a tree's height is the second-highest
  vegetation return within 2 m of its mapped position above the median ground within 2.5 m of the trunk. Set aside, and so
  still estimated: fewer than 6 returns above 2 m (574 in the pilot), under or against a roof (455), no ground returns (170),
  hidden under a taller mapped neighbour (116), taller than the trunk the inventory measured can carry (4 m + 0.8 m per
  centimetre: 127), taller than its genus grows (19), under a bridge (2). 27,179 of the 35,161 trees of `boston` are
  measured. Against the estimates they replace, the pilot's measured heights are 0.2 m lower in the median, 3.9 m lower at
  the 10th percentile and 4.2 m higher at the 90th.
- **How a crown is measured.** Only for a tree with a measured height. Its returns above a quarter of its height are cut
  into 24 sectors round the trunk; in each the crown reaches as far as the returns go on without a gap of 1.5 m, and stops
  where another tree's share of the returns begins (mapped or not), where the canopy dips and rises again, or at a wall. The
  width is that of the circle the sectors that end in open air make. Only a crown with two thirds of its edge in open air
  is kept: 6,208 trees, the ones that stand alone. Against the 286 crowns of `boston` that were measured in the aerial
  photograph of July 2023, the lidar's crown differs by 1.8 m in the median and the estimate from species and trunk by
  2.0 m (in the pilot, 77 trees: 1.0 m against 1.6 m). The build does not take a crown under 0.3 or over 1.5 of the tree's
  height, or a weeping tree's: 5,716 trees take one.
- **How a roof is measured.** A roof's height is the median of the contractor's building-class returns inside the footprint
  shrunk by 0.5 m, above the median measured ground in a ring 0.5 to 3 m outside the wall; at least 2 returns per m2. Where
  under 25 building-class returns exist, the other returns above 2 m stand in (an unclassified shed); a roof above 6 m made
  mostly of non-building returns is a tree or a crane and is set aside. Buildings with a pitched `roof:shape` are not
  measured. Every flat-roofed building or part on the ground of 12 m2 or more is measured, 23,532 in `boston`. Against the
  City's 2010 survey the median is within 1.5 m for 91% of 14,509 buildings, against the Town of Brookline's footprints for
  76% of 4,512, against OpenStreetMap `height` for 56% of 951.
- **Which roofs the build takes.** A building at a guessed height or with only a count of storeys (3,463 in `boston`;
  not where the roof is under half or over twice what the storeys give). A whole building the City surveyed in 2010 whose
  roof now stands more than 3 m and a quarter above the highest roof the survey found (165: rebuilt or built on; looked at
  on the MassGIS photograph of 2021 for ten of them, each a new row or a building as tall as its neighbours by its shadow),
  or, where no 3D model is drawn for it, nearly all of whose roof lies that far below the lowest (19). Never a height a
  mapper or a fix states, or the Town's: where those and the lidar differ widely (some 450 buildings) the lidar is usually
  the newer or the better measurement, but not always (a tower still a podium in 2021, a mapped height that is newer than
  the survey), so they are left as stated; `boston-pipeline lidar boston --details FILE` lists them.
- **What is wrong with it.** It is leaf-off: a bare broadleaf crown returns from its twigs, so its top can read a little
  low. No tree in the data carries an independently surveyed height to measure that against, so it is not quantified; treat
  heights as good to about a metre, low if anything. It is 2021: a tree planted or cut since is wrong (the trunk rule catches
  the saplings; a fix's `height` overrules a measurement). A tree under another's crown that the data does not map is given
  the taller tree's height. A crown is measured bare, so it reads about half a metre narrower than in leaf, and only for
  a tree that stands alone: in a row or a grove the crowns run into each other and the width stays an estimate.
- **Also in the cloud, not used yet:** the ground itself (terrain), pitched roofs (eaves and ridges), and the heights
  of lamps, flagpoles and other monuments.

### Wikidata: what kind of thing a named structure is

- **Used for:** the kind of three bridges (`fixes/bridges/`): the Longfellow Bridge an arch bridge of steel
  ([Q1479078](https://www.wikidata.org/wiki/Q1479078)), the Harvard Bridge a girder bridge (Q1587840), the Boston
  University Bridge a steel truss bridge (Q894601). The lidar and the aerial photographs see a bridge from above
  and cannot tell.
  Also the style of the Boston Public Library's McKim Building, Renaissance Revival architecture
  (Q4948040, `architectural style`), which is why its fronts are drawn as an arcade, and the 60 storeys of
  200 Clarendon (Q798416, `floors above ground`), which its outline in OpenStreetMap states as well
  (`fixes/copley/`).
- **What:** the `instance of` statements of the bridge's item. Nothing is measured from it.
- **Licence:** CC0. Give the item's id in the fix's `why`.
- **Access:** `https://www.wikidata.org/w/api.php` (`wbsearchentities`, `wbgetentities`); it answers a fast client
  with 429, so wait between requests.

## Planned

These are open, verified and not yet wired into the pipeline. They are listed
roughly in the order they would improve accuracy.

### Terrain: USGS 3DEP elevation

- **Would fix:** the flat ground.
- **What:** 1 m elevation model from 2021 lidar, heights in metres above NAVD88.
- **Licence:** public domain
  ([USGS terms](https://www.usgs.gov/faqs/what-are-terms-uselicensing-map-services-and-data-national-map)).
- **Access:** the [3DEP ImageServer](https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer)
  `exportImage` endpoint returns a GeoTIFF for a bounding box (up to
  8000 × 8000 pixels, 32-bit float). 1 m source tiles are listed by the
  [TNM Access API](https://tnmaccess.nationalmap.gov/api/v1/products).
- **Alternative:** [MassGIS lidar terrain](https://www.mass.gov/info-details/massgis-data-lidar-terrain-data),
  0.5 m, public domain.

### Building shapes: Boston Planning Department 3D model

- **Used for:** the `pilot` and `boston` areas (the word `city3d` in `extra_sources` in `areas.toml`): the roofs and walls of the buildings the models match, drawn in place of an extruded outline. Code: `pipeline/boston_pipeline/city3d.py`. The study this was built from, with the tile grid, the file structure, the placement formula and the traps, is [CITY_3D_MODEL.md](CITY_3D_MODEL.md).
- **Licence:** PDDL, stated on the [download page](https://www.bostonplans.org/3d-data-maps/3d-smart-model/3d-data-download) (read again 27 November 2026; the project owner has said to use it). The credit "City of Boston Planning Department 3D building models (CyberCity 3D and the Planning Department)" is written into every tile and into `tileset.json`; each model names its maker (CyberCity 3D, pbcGIS or the Planning Department) in `Model_Cred`.
- **Files:** for each tile of the city's grid (5,000 ft, `BOS_<column A to O>_<row 1 to 13>`, State Plane feet, the same frame as the world) `https://maps.bostonplans.org/3d/Bos3d_BldgModels_<release>_OBJ/<tile>_BldgModels_OBJ.zip` (one nested zip a model: an OBJ in feet, triangles only, no colours or UVs, and a JSON of attributes; plus `catalog.csv`) and `https://maps.bostonplans.org/3d/Bos3d_Terrain_2011_OBJ/<tile>_TerrainMesh_2011_OBJ.zip` (the 2011 ground as a triangle mesh about 20 m between corners, with a ground photograph the pipeline ignores). `boston-pipeline fetch` works the tile names out from the grid, reads the current release from the 3D data download map (`newest_release`, which falls back to 20260624 if the map cannot be read), downloads 22 building tiles (208 MB; the grid has gaps over the river) and 22 terrain tiles (106 MB) into `data/city3d/tiles/`, and writes the models of standing buildings and the terrain of the area into one 36 MB `data/city3d/<area>.npz`. Both areas share the tiles.
- **What is kept:** `StructType` Building with status Current, Approved Demo or Complete (not `History`, which is gone, nor proposals), made by anyone but pbcGIS (those "Extruded from 2012 Photogrammetric Footprints" are plain blocks), at least 28 m² (300 ft²), and not a single flat roof. A model is read into flat faces: coplanar triangles are joined (a wall drawn twice is one wall), down-facing triangles are dropped, and a model whose walls on its outline face inward over more than 5% of their area is dropped (the file is wound wrongly and the walls would not show). In the `boston` fetch, of 34,058 models in the tiles: 14,069 are not standing buildings (walls, docks, History), 4,648 stand outside the area, 4,803 are pbcGIS blocks, 1,549 are small, 1,108 are one flat roof, 58 have walls inside out and 8 have no roof: 7,815 are kept (1,339,514 triangles).
- **Registration:** the OBJ frame is the project's own (world metres = (feet + origin) x 1200/3937 - world origin, to 0.1 mm), shifted by 0.11 m east and 0.68 m north to sit on OpenStreetMap's buildings, which this project reads as NAD83 (measured on 392 matched buildings in the study).
- **Height above ground:** a model's z is absolute (NAVD88-like). It stands on the terrain mesh, whose z is in the same datum: the ground is the median of the mesh at points every 4 m round the building's outline. The roof-break survey (`GRND_ELEV_2010`) was tried first and rejected: it has no parts in Allston and Brighton, where a fifth of the models are.
- **Matching:** there is no key shared with OpenStreetMap, so by geometry. A model belongs to the OpenStreetMap building it overlaps most (not a pavilion, a stadium part, a building with `roof:shape`, a fix's height or a `min_height`) and is drawn only if buildings of the map lie under at least half of it; two models of one building are drawn once (Complete over Current); and if the height the map or the survey states for the building lies more than 2.5 m outside the model's roof range, the building has been rebuilt since the model was made and keeps its outline. An OpenStreetMap building the models cover by half or more is not drawn as an outline (a row the city modelled as one, the map split into houses); what a model leaves of an outline, apart from slivers narrower than 1.5 m and wings under 25 m², is drawn as an extruded block.
- **In the `boston` build:** 7,170 of the 7,815 models are drawn (5,079 with pitched roofs, 2,091 stepped); they replace the outlines of the buildings of the map they match and cover 9,266 further buildings. Set aside: 443 with no building of the map under them, 136 whose height disagrees, 29 twins and 37 whose outline the models do not cover. The tiles grow from 7,842,602 triangles and 196.4 MB to 9,284,326 triangles and 280.8 MB (+18% and +43%); the far-view copy does not change. Brookline's buildings stay as they were: the city has no models there.
- **Traps:** `Height_Ft` and `Gnd_El_Ft` run about 22 ft high (the geometry's z against the terrain is used, not the attributes); `History` buildings are gone and are skipped; the model does not cover Brookline proper; a model of a building put up or pulled down since 2011 will not match the map, and the height check catches the first kind.
- **Not used:** the `Wall` models (the city's measured walls, 7,462 in the area; possibly for fences later), docks and bridges, the SketchUp scene, the ground plan and its photograph.

### Street detail: Analyze Boston

All PDDL, at `https://data.boston.gov/dataset/<name>`. The tree dataset,
`bprd-trees`, is already in use (see above).

| Dataset | Use |
|---|---|
| `traffic-signals` | Signal locations |
| `streetlight-locations` | About 74 000 street lights |
| `sidewalk-inventory`, `sidewalk-centerline` | Sidewalk geometry (2014) |
| `pedestrian-ramp-inventory` | Curb ramps |
| `fire-hydrants` | Hydrants (2019) |
| `parking-meters` | Meters |
| `2011-contours-1ft` | One-foot contours |

No open curb-line dataset was found.

### Transit: MBTA

- **What:** [GTFS schedule feed](https://cdn.mbta.com/MBTA_GTFS.zip) with route
  shapes, stops, station entrances and in-station pathways. Line and station
  geometry is also in the MassGIS
  [MBTA Rapid Transit shapefile](https://s3.us-east-1.amazonaws.com/download.massgis.digital.mass.gov/shapefiles/state/mbta_rapid_transit.zip).
- **Licence:** the [MassDOT Developers License Agreement](https://cdn.mbta.com/sites/default/files/2023-08/mbta-massdot-develop-license-agreement.pdf).
  It allows use and redistribution with credit to MassDOT and no use of logos.
  The grant is revocable and does not mention derived works, so keep MBTA data
  as a separately built layer that can be removed, rather than merging it into
  other files.

### Other

- **MassGIS Building Structures (2-D):** statewide roof outlines, public
  domain, but with no height attribute, so of limited use here.
  <https://www.mass.gov/info-details/massgis-data-building-structures-2-d>
- **Overture Maps buildings:** ODbL, combines OSM with other footprints.
  Height fields exist but are optional and their coverage in Boston has not
  been measured. <https://docs.overturemaps.org/attribution/>

## Reference only

### Photographs

Ground photographs are for looking at, to see what a tree, statue or fence is
like. Openly licensed ones, such as those on Wikimedia Commons (mostly
CC BY-SA), are fine as visual reference. Do not use a photograph as a texture
or as data.

### Wikimedia Commons

- **Used for:** the ground check. `boston-pipeline ground` collects geotagged
  photographs taken inside a park and lays them beside the model's view from the
  same spot (see [ARCHITECTURE.md](ARCHITECTURE.md)). They are looked at, never
  used as data. Each sheet records the photograph's author and licence.
- **Access:** the Commons API, which needs no key. The pipeline keeps JPEG files
  from 2015 or later, inside the park's outline, and thins them so the park is
  covered evenly.
- **Licences:** mostly CC BY-SA and CC BY, a few public domain or CC0.
- **Coverage (24 November 2026):** 250 geotagged files within 230 m of the
  Public Garden's centre, and at least 500 around Boston Common (the query caps
  at 500). Of 325 geotagged files found over the Public Garden, 89 passed the
  filters.
- **Caveats:** positions are often tens of metres out, and most files do not
  record which way the camera faced.

Looked at the same day and not used: iNaturalist has thousands of plant
observations with photographs in the two parks, but almost all carry a
non-commercial licence. KartaView's API answers without a token, but its
coverage in the parks was not established.

### Mapillary

Mapillary has street-level photographs along most paths of the Public Garden
and across parts of Boston Common (seen on its public coverage map, November
2026). The photographs are CC BY-SA 4.0, so they may be looked at like any
other openly licensed photograph. They may not be used as data here: Mapillary's
terms (effective 15 February 2024) allow deriving data from its images for
OpenStreetMap and the Overture Maps Foundation only, and reserve its own
detected objects (benches, street lights and so on). Do not copy positions,
measurements or detected objects from Mapillary into `fixes/` without written
permission from Mapillary. Its API needs an access token from a registered
application.

Panoramax has a single image in the parks. For data, the aerial surveys above
are the practical check.

## Not usable

- **Google Maps, Street View, Google Earth and Photorealistic 3D Tiles.** Their
  terms forbid deriving data from them. Do not trace, measure or copy from them.
- **Anything with no stated licence.** Ask the publisher or leave it out. Two
  Analyze Boston datasets fall here today: `tree-canopy-change-assessment` and
  `2016-land-cover`. The one exception, by the project owner's decision of
  26 November 2026, is the Town of Brookline's tree inventory and building
  footprints (see above); it can be removed with one line in `areas.toml`.
