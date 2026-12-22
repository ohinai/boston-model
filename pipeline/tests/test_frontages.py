from boston_pipeline.frontages import build


def way(ident, tags, coords, nodes):
    return dict(id=ident, type="way", tags=tags, nodes=nodes,
                geometry=[dict(lon=x, lat=y) for x, y in coords])


def house():
    a, b = -71.069, 42.359
    return way(1, {"building": "house", "addr:street": "Example", "addr:housenumber": "8"},
               [(a,b),(a+0.00005,b),(a+0.0001,b),(a+0.0001,b+0.0001),(a,b+0.0001),(a,b)],
               [1,2,3,4,5,1])


def test_mapped_entrance_precedes_path_and_street_guess():
    home = house()
    approach = way(2, {"highway":"footway"}, [(-71.069,42.35896),(-71.069,42.359)], [6,1])
    door = dict(type="node", id=2, tags={"entrance":"main"}, **home["geometry"][1])
    result = build([home, approach, door])
    assert [(d["node"],d["source"]) for d in result["entries"]["w1"]] == [(2,"node")]
    assert build([home, approach])["entries"]["w1"][0]["source"] == "path"


def test_inferred_front_requires_addressed_street():
    road = way(3, {"highway":"residential","surface":"unhewn_cobblestone","width":"4.9","name":"Example"},
               [(-71.0691,42.35892),(-71.0688,42.35892)], [8,9])
    result = build([house(),road])
    assert result["entries"]["w1"][0]["source"] == "inferred"
    assert result["stone"][0][-1] == 4.9
    road["tags"]["name"] = "Other"
    assert not build([house(),road])["entries"]


def test_downward_stairs_preserve_no_rail_and_count():
    way_down = way(4, {"highway":"steps","incline":"down","step_count":"5","handrail":"no"},
                   [(-71.069,42.359),(-71.069,42.35897)], [1,8])
    stairs = build([way_down])["stairs"][0]
    assert stairs["steps"] == 5 and not stairs["rail"]
    assert stairs["start"][1] > stairs["end"][1]
    way_down["tags"]["indoor"] = "yes"
    assert not build([way_down])["stairs"]


def test_brick_finish_is_limited_to_sidewalks_with_compatible_paving():
    path = way(5, {"highway":"footway","footway":"sidewalk"},
               [(-71.069,42.35897),(-71.0689,42.35897)], [6,7])
    for surface in ("brick", "bricks", "paving_stones", "sett", "asphalt", "concrete"):
        path["tags"]["surface"] = surface
        assert bool(build([path])["sidewalks"]) == (surface in ("brick", "bricks", "paving_stones"))
    path["tags"].update(surface="brick", footway="crossing")
    assert not build([path])["sidewalks"]


def test_mapped_fence_or_footway_prevents_an_extra_fence():
    road = way(3, {"highway":"residential","name":"Example","width":"5"},
               [(-71.0691,42.35892),(-71.0688,42.35892)], [8,9])
    assert build([house(),road])["entries"]["w1"][0]["yard"] > 0
    for tags in ({"barrier":"fence"}, {"highway":"footway","footway":"sidewalk"}):
        obstacle = way(5, tags, [(-71.069,42.358995),(-71.0689,42.358995)], [6,7])
        assert "yard" not in build([house(),road,obstacle])["entries"]["w1"][0]


def test_gas_lamps_replace_only_tagged_fixtures_and_avoid_existing_posts():
    road = way(3, {"highway":"residential","name":"Example","width":"5"},
               [(-71.069,42.359),(-71.068,42.359)], [8,9])
    assert len(build([road])["posts"]) == 3
    lamps = [dict(type="node", id=i, tags={"highway":"street_lamp","lamp_type":kind},
                  lat=42.359, lon=-71.069+offset)
             for i,kind,offset in [(1,"gaslight",0.00015),(2,"electric",0.00044)]]
    result = build([road,*lamps])
    assert result["gas"] == ["n1"]
    assert len(result["posts"]) == 1
