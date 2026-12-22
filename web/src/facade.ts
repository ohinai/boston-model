import type { MeshStandardMaterial } from 'three';
import { LAWN_LIGHT, noiseMap, surfaceDetail } from './surfaces';

/*
 * Building facades, drawn by one fragment shader. Walls carry no textures: their UVs count facade
 * cells (one bay by one storey, see pipeline/boston_pipeline/mesh.py), and every window, brick and
 * cornice here is computed from the cell coordinates, so it costs no extra triangles or downloads.
 *
 * What the shader reads from a wall:
 *   vUv.x  = (per-wall seed, 0 to 3, plus 4 if the wall starts above the ground, plus 8 times the wall's style) * 256
 *            + the bay number along the wall. Style 1 is a ballpark's outside wall (pipeline/boston_pipeline/stadium.py).
 *            A wall that says whether it has a shop front (mesh.py facade_u(shops=...); every building wall of a tile built
 *            since the pipeline reads the map's shops) has a NEGATIVE whole part: -(1 + seed + 4 * state) * 256 + the bay number,
 *            the state 0 an ordinary ground floor, 1 a shop front, 2 a wall that starts above the ground. A wall with a
 *            whole part of 0 or more says nothing about shops: on brick the ground floor has a shop front by chance, as it
 *            did before the pipeline knew where the shops are, so tiles built before still draw.
 *            State 3 is a wall of a style of its own (mesh.py SHOP_STYLED), and its seed is then the style: 0 mirror glass
 *            (fMirror), 1 an arcade (fArcade). Such a wall keeps its whole part even where it is too short for a bay.
 *   vUv.y  = (number of storeys) * 64 + the storey number up the wall, so the top of the wall is known
 *            (for the cornice). Both offsets are whole numbers; the cell pattern repeats once per unit
 *            and does not notice them. mesh.py (`add_walls(facade=True)`) writes them.
 *   colour = the wall colour (a palette guess, or a building:colour tag). That decides the kind of
 *            facade: reddish is brick, cool grey-blue on a tall building is a glass curtain wall,
 *            other tall buildings get ribbon windows between precast panels, the rest is cut stone.
 *   alpha  = on the wall of an arcade, the width of one bay as a share of the wall's height (mesh.py bay_alpha); 1 (a byte of
 *            255) on every other wall. The tiles' walls are opaque, so nothing else reads it.
 * A wall too short for a bay has u == 0 and stays blank (but a curved front made of many short facets
 * has u running on from one facet to the next, so its windows carry round the curve).
 *
 * Nothing flickers at a distance because every pattern is filtered by its own size on screen:
 *   - rectangles (window openings, trim, cornice) are integrated over the pixel's footprint
 *     (fCover), so an edge is smooth and a feature narrower than a pixel keeps its share of the
 *     colour instead of aliasing;
 *   - repeating patterns (brick courses, block joints) fade to their average colour once a course
 *     is under about two pixels, separately along and across the wall;
 *   - the whole cell (windows against wall) fades to its average tint once a cell is a few pixels
 *     across (`detail`), and the fine structure inside a window (sash bars, the recess) fades first
 *     (`fine`).
 */

/* What glass shows of the sky and the town: for the facades, and for the walls of the far copy (farWalls). */
const FACADE_SKY = /* glsl */ `
  // The sky in web/src/main.ts (HORIZON, ZENITH) in linear light, for glass to reflect.
  const vec3 SKY_HORIZON = vec3(0.558, 0.672, 0.775);
  const vec3 SKY_ZENITH = vec3(0.047, 0.181, 0.521);

  // What a window shows when the view, mirrored in it, points 'y' above the horizon (-1 to 1).
  vec3 fSkyColour(float y) {
    vec3 sky = mix(SKY_HORIZON, SKY_ZENITH, pow(clamp(y, 0.0, 1.0), 0.5));
    vec3 street = vec3(0.14, 0.16, 0.18); // below the horizon, glass shows the street and the buildings opposite
    return mix(street, sky, smoothstep(-0.1, 0.3, y));
  }

  // What a wall of mirror glass shows 'up' storeys above the ground when the view, mirrored in it, points 'y' above the
  // horizon. A sight line that, mirrored, does not clear the town round the tower shows the town: the lower storeys seen
  // from the street, and every storey seen from above, where the mirror shows sunlit roofs and pavement. The model renders
  // no mirror image, so the town is one colour.
  vec3 fMirrorView(float y, float up) {
    vec3 sky = mix(SKY_HORIZON, SKY_ZENITH, pow(clamp(y, 0.0, 1.0), 0.5));
    vec3 town = mix(vec3(0.21, 0.20, 0.185), vec3(0.36, 0.35, 0.32), smoothstep(-0.05, -0.45, y));
    float clear = up * 3.5 + 45.0 * y / sqrt(max(1.0 - y * y, 0.04));   // metres up, 45 m out from the wall along the mirrored line
    return mix(town, sky, smoothstep(8.0, 34.0, clear));
  }
`;

const FACADE_FUNCTIONS = /* glsl */ `${FACADE_SKY}
  uniform sampler2D uMasonry;
  varying vec2 vEntryBay;
  uniform bool uSurfaceDetail;
  const float BAY = 3.0;     // metres per u (mesh.py BAY_WIDTH)
  const float STOREY = 3.5;  // metres per v (mesh.py FLOOR_HEIGHT)

  vec3 fEmit;       // light the facade sends out: the sky reflected in glass
  float fGlass;     // how much of this pixel is glass (smoother, so it glints)
  float fVary;      // how much the random differences between panes and windows show: none once they are a few pixels across
  bool fRaised;     // the wall starts above the ground, on a podium: no shop front, no base course
  bool fSaid;       // the wall says whether it has a shop front (the whole part of u is negative)
  bool fShops;      // ... and it has one
  bool fLap;        // the wall says it is clapboard (mesh.py STYLE_CLAPBOARD)
  bool fLow;        // this pixel is at the foot of the building, not of a wall that stands on a lower roof
  vec3 fView;       // the view direction in the wall's axes: along the wall, up, out of the wall
  float fSky;       // how far above the horizon the view reflects (-1 to 1)

  float fHash(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
  }

  // The share of the pixel interval [x - w/2, x + w/2] that lies inside [lo, hi].
  float fCover(float x, float lo, float hi, float w) {
    w = max(w, 1e-5);
    return clamp(min(hi, x + 0.5 * w) - max(lo, x - 0.5 * w), 0.0, w) / w;
  }
  float fBox(vec2 p, vec2 lo, vec2 hi, vec2 w) {
    return fCover(p.x, lo.x, hi.x, w.x) * fCover(p.y, lo.y, hi.y, w.y);
  }
  // The same for an interval repeated every unit.
  float fBand(float x, float lo, float hi, float w) {
    return fCover(x, lo, hi, w) + fCover(x, lo + 1.0, hi + 1.0, w) + fCover(x, lo - 1.0, hi - 1.0, w);
  }

  // What glass reflects: more at a grazing angle, a little different from pane to pane.
  vec3 fReflection(float f0, vec2 id, vec3 tint) {
    float fresnel = mix(f0, 0.85, pow(1.0 - clamp(fView.z, 0.0, 1.0), 4.0));
    return fSkyColour(fSky) * fresnel * mix(1.0, mix(0.75, 1.25, fHash(id + 5.5)), fVary) * tint;
  }

  // The room behind a pane: mostly dark, now and then a lit room or a drawn blind.
  vec3 fInterior(vec2 id, float lit) {
    float roll = fHash(id + 9.2);
    vec3 dark = vec3(0.016, 0.022, 0.032) * mix(0.6, 2.2, fHash(id + 3.7));
    vec3 room = vec3(0.24, 0.16, 0.08) * mix(0.5, 1.0, fHash(id + 1.3));
    vec3 blind = vec3(0.17, 0.16, 0.13);
    float roomOdds = mix(0.04, 0.28, lit);       // lit: 0 an ordinary window, 1 a shop, below 0 fewer lit rooms
    float blindOdds = roomOdds + mix(0.10, 0.02, lit);
    vec3 picked = roll < roomOdds ? room : (roll < blindOdds ? blind : dark);
    return mix(vec3(0.022, 0.03, 0.044), picked, fVary);
  }

  // A recessed, glazed opening in a wall. lo and hi bound it in cell fractions. sash: 0 two over
  // two, 1 six over six, 2 one pane, 3 a shop window. 'detail' and 'fine' say how much of the
  // structure to draw (see the top of this file).
  vec3 fWindow(vec3 wall, vec3 jamb, vec3 frame, vec2 f, vec2 id, vec2 fw, vec2 lo, vec2 hi,
               float depth, float sash, float fine, float f0, float lit) {
    float opening = fBox(f, lo, hi, fw);
    if (opening < 0.003) return wall;
    // Where the sight line through this point meets the glass, set back by 'depth' metres: it moves with the viewing angle.
    vec2 off = -fView.xy / max(fView.z, 0.25) * depth / vec2(BAY, STOREY);
    vec2 g = f + clamp(off, vec2(-0.25), vec2(0.25)) * fine;
    float seen = min(fBox(g, lo, hi, fw), opening);
    float onGlass = seen / opening;
    // A sight line that misses the glass meets the soffit (dark), a jamb or the sill (lit).
    vec3 side = jamb * (g.y > hi.y ? 0.3 : (g.y < lo.y ? 0.9 : 0.55));
    vec2 size = hi - lo;
    vec2 q = (g - lo) / size;
    vec2 qw = fw / size;
    float bars = 1.0 - fBox(q, vec2(0.06, 0.04), vec2(0.94, 0.96), qw);   // the frame all round
    if (sash < 1.5) {
      bars += fBox(q, vec2(0.0, 0.47), vec2(1.0, 0.53), qw);               // the meeting rail between the sashes
      bars += fBox(q, vec2(0.488, 0.0), vec2(0.512, 1.0), qw);             // the centre muntin
      if (sash > 0.5) {
        bars += fBox(q, vec2(0.0, 0.150), vec2(1.0, 0.168), qw) + fBox(q, vec2(0.0, 0.305), vec2(1.0, 0.323), qw);
        bars += fBox(q, vec2(0.0, 0.677), vec2(1.0, 0.695), qw) + fBox(q, vec2(0.0, 0.832), vec2(1.0, 0.850), qw);
      }
    } else if (sash > 2.5) {
      bars += fBox(q, vec2(0.49, 0.0), vec2(0.51, 1.0), qw) + fBox(q, vec2(0.0, 0.80), vec2(1.0, 0.84), qw);
    }
    bars = mix(0.12, clamp(bars, 0.0, 1.0), fine);
    vec3 pane = fInterior(id, lit);
    // Partly lowered shades behind the sash, with a narrow shadow at the rail.
    if (sash < 2.5) {
      float drop = fHash(id * 1.79 + 7.2);
      float edge = 1.0 - 0.64 * smoothstep(0.54, 1.0, drop);
      float blind = fCover(q.y, edge, 1.0, qw.y) * fine;
      pane = mix(pane, vec3(0.24,0.216,0.174), blind * 0.73);
      pane *= 1.0 - 0.38 * fCover(q.y, edge - 0.028, edge, qw.y) * fine;
    }
    float glass = opening * onGlass * (1.0 - bars);
    fGlass = glass;
    fEmit = fReflection(f0, id, vec3(1.0)) * glass;
    vec3 inside = mix(side, mix(pane, frame, bars), onGlass);
    return mix(wall, inside, opening);
  }

  // Mortar between bricks: lighter and greyer than the brick.
  vec3 fMortar(vec3 base) {
    return mix(base * 1.3, vec3(0.36, 0.34, 0.31), 0.65);
  }

  // The wall itself: courses of brick, or blocks of stone (with a heavier bed joint on a ground floor of stone).
  // Painted boards lapped down the wall, a hand's breadth of each showing: the lower edge of one throws a line of shade on the next.
  vec3 fBoards(vec3 base, vec2 f, vec2 id, vec2 fw, float seed) {
    float boards = 28.0;
    float y = f.y * boards;
    float w = fw.y * boards;
    float seen = 1.0 - smoothstep(0.35, 0.8, w);
    float row = floor(y) + id.y * boards;
    float at = fract(y);
    float shade = fBand(at, 0.88, 1.0, w);          // under the lap of the board above
    float face = mix(0.90, 1.05, at) * mix(0.965, 1.03, fHash(vec2(row, seed * 9.1)));
    float butt = fBand(fract(f.x * 0.75 + fHash(vec2(row, 3.7))), 0.0, 0.004, fw.x) * 0.3;   // where two lengths meet
    return base * mix(0.93, face * (1.0 - 0.50 * shade) * (1.0 - butt), seen);
  }

  vec3 fCourses(vec3 base, vec2 f, vec2 id, vec2 fw, float seed, bool brick, bool ground) {
    if (fLap) return fBoards(base, f, id, fw, seed);
    bool hill = brick && vEntryBay.y > 0.99;
    float kiln = hill ? fHash(vec2(seed*23.0, 3.2)) : 0.5;
    float courses = brick ? 46.0 : 9.0;
    float perBay = brick ? 15.0 : 3.0;
    float bed = brick ? 0.16 : (ground ? 0.16 : 0.07);
    if (hill) {
      courses = kiln < 0.32 ? 42.0 : (kiln > 0.73 ? 50.0 : 46.0);
      bed = mix(0.115,0.188,seed);
    }
    float head = brick ? 0.07 : 0.025;
    float cy = f.y * courses;
    float rowIndex = floor(cy);
    // Common bond has a course of short headers every sixth row.
    bool headers = hill && kiln < 0.58 && mod(rowIndex+id.y*courses,6.0)<1.0;
    if (headers) perBay *= 2.0;
    float cx = f.x * perBay + 0.5 * mod(rowIndex, 2.0);
    vec2 blockId = vec2(floor(cx), rowIndex) + id * vec2(perBay, courses);
    vec2 bf = vec2(fract(cx), fract(cy));
    vec2 bw = fw * vec2(perBay, courses);
    float visY = 1.0 - smoothstep(0.35, 0.75, bw.y);
    float visX = visY * (1.0 - smoothstep(0.35, 0.75, bw.x));
    float jy = fBand(bf.y, 0.0, bed, bw.y);
    float jx = fBand(bf.x, 0.0, head, bw.x);
    float joints = mix(bed + head - bed * head, jy + (1.0 - jy) * mix(head, jx, visX), visY);
    float hA = fHash(blockId + seed * 7.0);
    float hB = fHash(blockId * 1.37 + 3.1);
    vec3 tone = brick
      ? vec3(mix(0.78, 1.22, hA)) * vec3(1.0, mix(0.93, 1.07, hB), mix(0.90, 1.10, hB))
      : vec3(mix(0.93, 1.07, hA));
    if (brick && hB < 0.04) tone *= 0.6; // the odd dark, hard-fired brick
    tone = mix(vec3(1.0), tone, visX);
    vec3 block = base * (brick ? 0.84 : 1.0) * tone;
    vec3 mortar = brick ? fMortar(base) : base * 0.78;
    if (hill) {
      vec3 fired = mix(vec3(0.76,0.69,0.78),vec3(1.21,1.06,0.91),kiln);
      float batchTone = fHash(floor(blockId/vec2(perBay*0.6,9.0))+seed);
      block *= mix(vec3(1.0),fired*mix(0.91,1.09,batchTone),fVary);
      if (headers) block *= mix(1.0,0.77,visX);
      mortar *= mix(1.0,mix(0.58,1.16,seed),fVary);
    }
    vec3 wall = mix(block, mortar, joints);
    // A cell's tone drifts a little from one bay to the next.
    wall *= mix(1.0, mix(0.95, 1.05, fHash(id + seed)), fVary);
    // Rain streaks below projecting sills, fading out before the next opening.
    float run = abs(abs(f.x - 0.5) - 0.205);
    float stain = (1.0 - smoothstep(0.0, 0.052 + fw.x, run)) * visY * fVary;
    wall *= 1.0 - stain * smoothstep(0.78, 1.0, f.y) * 0.18;
    return wall;
  }

  // Whether the ground floor of this wall has a shop front: where the wall says so, the map's shops; else (a tile built before the
  // pipeline read the shops, see the top of this file) by chance on brick.
  bool fShopFront(bool ground, bool brick, float seed) {
    return ground && (fSaid ? fShops : (brick && seed > 0.42));
  }

  // The colour of a shop's fascia board, one per wall.
  vec3 fFasciaColour(float seed) {
    float pick = fHash(vec2(seed * 3.9, 4.4));
    return pick < 0.25 ? vec3(0.02, 0.075, 0.04)
         : pick < 0.5 ? vec3(0.015, 0.03, 0.10)
         : pick < 0.72 ? vec3(0.035, 0.035, 0.04)
         : pick < 0.88 ? vec3(0.12, 0.025, 0.025) : vec3(0.5, 0.45, 0.35);
  }

  // Walls of brick or cut stone with punched windows.
  vec3 fPunched(vec3 base, vec2 f, vec2 id, vec2 fw, float floors, float v, float topDist,
                float seed, bool brick, float detail, float fine) {
    bool ground = id.y < 0.5 && !fRaised;
    bool topRow = floors > 0.5 && id.y > floors - 1.5;
    float seed2 = fHash(vec2(seed * 13.7, 2.1));
    float seed3 = fHash(vec2(seed * 5.3, 8.7));

    vec3 wall = fCourses(base, f, id, fw, seed, brick, ground);
    if (ground && vEntryBay.y > 0.99 && abs(id.x + 0.5 - vEntryBay.x) < 0.56) return wall;

    // Trim: pale limestone round brick, a moulded surround on stone.
    vec3 trim = brick ? vec3(0.46, 0.44, 0.40) : base * 1.14;
    if (fLap) trim = seed3 < 0.72 ? vec3(0.66, 0.655, 0.63) : mix(base * 0.42, vec3(0.05, 0.075, 0.065), 0.45);   // white, or a dark paint
    float trimVis = 1.0 - smoothstep(0.08, 0.22, max(fw.x, fw.y));

    vec2 lo = vec2(0.31, ground ? 0.14 : 0.24);
    vec2 hi = vec2(0.69, 0.80);
    float sash = seed2 < 0.45 ? 0.0 : (seed2 < 0.85 ? 1.0 : 2.0);
    float lit = 0.0;
    vec3 frame = seed3 < 0.7 ? vec3(0.50, 0.49, 0.46) : vec3(0.05, 0.055, 0.05);
    if (topRow) hi.y = 0.74;
    if (fLap) {
      sash = 0.0;
      frame = vec3(0.62, 0.62, 0.60);
      float corner = fBox(vec2(id.x + f.x, f.y), vec2(0.0, -0.1), vec2(0.045, 1.1), fw) * step(0.0, id.x);
      wall = mix(wall, trim * 0.96, corner * trimVis);
    }
    bool shop = fShopFront(ground, brick, seed);
    float fascia = 0.0;
    vec3 fasciaColour = vec3(0.0);
    if (shop) {
      lo = vec2(0.07, 0.13);
      hi = vec2(0.93, 0.70);
      sash = 3.0;
      lit = 1.0;
      frame = seed3 < 0.5 ? vec3(0.04, 0.04, 0.045) : vec3(0.45, 0.44, 0.40);
      fascia = fBox(f, vec2(0.0, 0.72), vec2(1.0, 0.95), fw) * step(seed2, 0.72);
      fasciaColour = fFasciaColour(seed);
      wall = mix(wall, fasciaColour, fascia * trimVis);
      if (!brick) {
        // Stone: the same large pane, between dressed piers and under a moulded band below the fascia.
        float piers = fBox(f, vec2(0.0, 0.0), vec2(0.07, 0.72), fw) + fBox(f, vec2(0.93, 0.0), vec2(1.0, 0.72), fw);
        float band = fBox(f, vec2(0.0, 0.70), vec2(1.0, 0.725), fw);
        wall = mix(wall, trim, clamp(piers * 0.8 + band, 0.0, 1.0) * trimVis);
      }
    } else {
      float lintel = fBox(f, vec2(lo.x - 0.05, hi.y), vec2(hi.x + 0.05, hi.y + 0.055), fw);
      float sill = fBox(f, vec2(lo.x - 0.045, lo.y - 0.04), vec2(hi.x + 0.045, lo.y), fw);
      float shadow = fBox(f, vec2(lo.x - 0.03, lo.y - 0.10), vec2(hi.x + 0.03, lo.y - 0.04), fw);
      wall *= 1.0 - 0.42 * shadow * trimVis;
      wall = mix(wall, trim, clamp(lintel + sill, 0.0, 1.0) * trimVis);
      if (!brick) {
        float around = fBox(f, lo - vec2(0.045, 0.035), hi + vec2(0.045, 0.0), fw);
        wall = mix(wall, trim, around * trimVis);
      }
    }
    vec3 jamb = brick ? base * 0.9 : trim * 0.9;
    // A recessed, glazed door in the first bay of a mapped shop front and
    // every fourth bay thereafter. This is decorative, like the shop windows.
    bool door = shop && fShops && mod(id.x, 4.0) < 0.5;
    if (door) {
      lo = vec2(0.19, 0.018);
      hi = vec2(0.81, 0.70);
      frame = vec3(0.054,0.047,0.037);
      jamb = trim * 0.54;
    }
    float recess = door ? 0.38 : ((brick || shop) ? 0.11 : (fLap ? 0.05 : 0.22));
    vec3 colour = fWindow(wall, jamb, frame, f, id, fw, lo, hi, recess, sash, fine, 0.10, lit);
    if (door) {
      vec2 g = f - clamp(fView.xy / max(fView.z, 0.25) * recess / vec2(BAY, STOREY), -0.25, 0.25) * fine;
      float pull = fCover(abs(g.x - 0.5), 0.028, 0.044, fw.x) * fCover(g.y, 0.22, 0.36, fw.y);
      colour = mix(colour, vec3(0.59,0.42,0.19), pull * fine * fBox(f,lo,hi,fw));
    }

    // The base course and the cornice.
    if (ground && !door && (!fLap || fLow)) {
      float plinth = fCover(f.y, 0.0, 0.085, fw.y);
      vec3 stone = mix(base, vec3(dot(base, vec3(0.333))), 0.55);
      stone *= 0.58 + 0.38 * smoothstep(0.0, 0.082, f.y);
      stone += vec3(0.055) * fCover(f.y, 0.072, 0.085, fw.y);
      if (fLap) stone = vec3(0.21, 0.20, 0.185) * (0.7 + 0.3 * smoothstep(0.0, 0.08, f.y));
      colour = mix(colour, stone, plinth * trimVis);
    }
    float cornice = fCover(topDist, 0.0, brick ? 0.10 : 0.14, fw.y) * step(0.0, 8.0 - topDist);
    float eaves = fCover(topDist, brick ? 0.10 : 0.14, brick ? 0.16 : 0.22, fw.y) * step(0.0, 8.0 - topDist);
    colour *= 1.0 - 0.45 * eaves * trimVis;
    colour = mix(colour, trim, cornice * trimVis);

    return colour;
  }

  // Mirror glass (a wall that says so: mesh.py STYLE_MIRROR, the map's building:material=mirror): what a pane sends back. The
  // coating mirrors at every angle, more at a grazing one, and only faintly in the tint of the wall's colour: in the MassGIS
  // photographs of 2021 and 2023 the walls of 200 Clarendon are the colour of what they mirror, a twentieth bluer. 'tilt'
  // moves the height of sky a pane shows and 'up' is how far up the wall it is, in storeys (fMirrorView).
  // pipeline/boston_pipeline/lod.py (far_wall_colour) and farWalls below draw the far copy of such a wall from the same numbers.
  vec3 fMirrorSky(vec3 base, float tilt, float up) {
    vec3 tint = mix(vec3(1.0), base / max(dot(base, vec3(0.3333)), 1e-3), 0.25);
    float fresnel = mix(0.55, 0.92, pow(1.0 - clamp(fView.z, 0.0, 1.0), 4.0));
    return fMirrorView(clamp(fSky + tilt, -1.0, 1.0), up) * fresnel * tint;
  }

  // A wall of mirror glass: one tall pane to a storey, two to a bay, a dark gasket of a few centimetres between them and nothing
  // else: no spandrel, no sill, no cornice. A wall too short for a bay ('narrow') has the storey lines alone.
  vec3 fMirror(vec3 base, vec2 f, vec2 id, vec2 fw, bool narrow) {
    float column = floor(f.x * 2.0);
    vec2 pf = vec2(fract(f.x * 2.0), f.y);
    vec2 pw = vec2(fw.x * 2.0, fw.y);
    vec2 pid = vec2(id.x * 2.0 + column, id.y);
    float joint = 1.0 - fCover(pf.y, 0.008, 0.992, pw.y) * (narrow ? 1.0 : fCover(pf.x, 0.02, 0.98, pw.x));
    // No two panes lie quite in one plane, so each shows a slightly different height of sky: the quilted look of such a wall.
    float tilt = (fHash(pid + 2.3) - 0.5) * 0.08 * fVary;
    float tone = mix(1.0, mix(0.94, 1.06, fHash(pid + 5.5)), fVary);
    fGlass = 1.0 - joint;
    fEmit = fMirrorSky(base, tilt, id.y + f.y) * tone * fGlass;
    return mix(base * 0.02, vec3(0.016, 0.018, 0.022), joint);   // next to no colour of its own: a mirror is seen by what it shows
  }

  // The width of one bay of this wall as a share of the wall's height, where the wall says (the alpha of its colour: mesh.py
  // bay_alpha); else from the usual bay and storey.
  float fBayShare(float floors) {
    #ifdef USE_COLOR_ALPHA
      if (vColor.a < 0.998) return max(vColor.a, 0.004);
    #endif
    return BAY / (STOREY * max(floors, 1.0));
  }

  // Inside an upright opening with a round head, 'halfW' wide each side of x = 0, from y0 up to yTop: 1 inside, 0 outside, smooth
  // over a pixel of size px. Every length in one unit, so the head is a true half circle.
  float fRoundHead(vec2 p, float halfW, float y0, float yTop, float px) {
    float yc = yTop - halfW;
    float dBox = max(abs(p.x) - halfW, max(y0 - p.y, p.y - yc));
    float dCirc = length(p - vec2(0.0, yc)) - halfW;
    return clamp(0.5 - min(dBox, dCirc) / max(px, 1e-5), 0.0, 1.0);
  }

  // An arcade (mesh.py STYLE_ARCADE, the project's facade:style=arcade): a wall of cut stone in the manner of a Renaissance
  // palace. From the ground: a base course; a plain storey with one small window to a bay; a belt course; then to every bay a tall
  // round-arched window between piers, a panel of stone under its glass and a roundel over every pier; an architrave, a plain
  // frieze, a cornice on dentils and a line of copper cresting. Heights are shares of the wall's height ('t', 0 at the foot and
  // 1 at the top; 'tw' is a pixel's size in it), widths are shares of the bay (f.x), and 'share' is the bay's width over the
  // wall's height, so that lengths across and up compare and the arches are round. These shares are the generic shape.
  // 'pier' is a cell at an end of the wall, where the arcade stops short of the corner (mesh.py ARCADE_END): plain wall under
  // the same courses and cornice. 'arches' is how many arches the wall has.
  vec3 fArcade(vec3 base, vec2 f, vec2 id, vec2 fw, float t, float tw, float share, float seed, bool pier, float arches) {
    vec2 p = vec2((f.x - 0.5) * share, t);          // across from the middle of the bay, and up: both in wall heights
    vec2 pw = vec2(fw.x * share, tw);
    float px = max(pw.x, pw.y);
    float fineVis = 1.0 - smoothstep(0.003, 0.010, px);   // things a hand wide: glazing bars, dentils, joints
    float trimVis = 1.0 - smoothstep(0.010, 0.030, px);   // bands, mouldings and openings
    vec3 trim = base * 1.13;
    vec3 bronze = vec3(0.030, 0.034, 0.030);
    bool ground = t < 0.385;

    // Ashlar: courses of cut stone that run on from bay to bay, deeper and with heavier joints in the ground storey.
    float courseH = ground ? 0.0225 : 0.0185;
    float blockW = courseH * 2.7;
    float row = floor(t / courseH);
    float along = (id.x + f.x) * share / blockW + 0.5 * mod(row, 2.0);
    vec2 bf = vec2(fract(along), fract(t / courseH));
    vec2 bw = vec2(pw.x / blockW, tw / courseH);
    float visY = 1.0 - smoothstep(0.35, 0.75, bw.y);
    float visX = visY * (1.0 - smoothstep(0.35, 0.75, bw.x));
    float bed = ground ? 0.13 : 0.06;
    float head = 0.03;
    float jy = fBand(bf.y, 0.0, bed, bw.y);
    float jx = fBand(bf.x, 0.0, head, bw.x);
    float joints = mix(bed + head - bed * head, jy + (1.0 - jy) * mix(head, jx, visX), visY);
    vec3 block = base * mix(1.0, mix(0.93, 1.07, fHash(vec2(floor(along), row) + seed * 7.0)), visX);
    vec3 colour = mix(block, base * 0.74, joints);
    fGlass = 0.0;
    fEmit = vec3(0.0);

    colour = mix(colour, base * 0.62, fCover(t, 0.0, 0.04, tw) * trimVis);   // the base course

    if (ground && !pier) {
      // One small window to a bay, in a plain raised surround.
      float hw = 0.105 * share;
      float surround = fBox(p, vec2(-hw - 0.006, 0.142), vec2(hw + 0.006, 0.288), pw);
      float opening = fBox(p, vec2(-hw, 0.15), vec2(hw, 0.28), pw);
      colour = mix(colour, trim, surround * trimVis);
      float bars = fCover(p.x, -0.0025, 0.0025, pw.x) + fCover(t, 0.2125, 0.2175, tw);
      bars = mix(0.10, clamp(bars, 0.0, 1.0), fineVis);
      vec2 wid = id + vec2(3.0, 31.0);
      colour = mix(colour, mix(fInterior(wid, 0.0), bronze, bars), opening);
      fGlass = opening * (1.0 - bars);
      fEmit = fReflection(0.10, wid, vec3(1.0)) * fGlass;
    }

    // The belt course under the arcade, and the shadow it casts.
    colour *= 1.0 - 0.30 * fCover(t, 0.370, 0.385, tw) * trimVis;
    colour = mix(colour, trim, fCover(t, 0.385, 0.415, tw) * trimVis);

    // The arcade: an opening with a round head in every bay, its moulding, the imposts on the piers and a roundel over each.
    float hw = 0.30 * share;
    float y0 = 0.415;
    float yTop = 0.795;
    float yc = yTop - hw;
    float opening = pier ? 0.0 : fRoundHead(p, hw, y0, yTop, px);
    float ring = pier ? 0.0 : fRoundHead(p, hw + 0.011, y0, yTop + 0.011, px) - opening;
    colour = mix(colour, trim, clamp(ring, 0.0, 1.0) * trimVis);
    float impost = fCover(t, yc - 0.009, yc + 0.004, tw) * (pier ? 1.0 : 1.0 - fCover(p.x, -hw - 0.011, hw + 0.011, pw.x));
    colour = mix(colour, trim, impost * trimVis);
    if (arches > 0.5) {   // a roundel over every pier of the arcade, the end ones too
      vec2 q = vec2(0.5 * share - abs(p.x), t - (yc + 0.66 * hw));   // from the nearer bay line, where a pier's middle is
      colour = mix(colour, trim, clamp(0.5 - (length(q) - 0.017) / max(px, 1e-5), 0.0, 1.0) * trimVis);
      colour = mix(colour, base * 0.80, clamp(0.5 - (length(q) - 0.008) / max(px, 1e-5), 0.0, 1.0) * fineVis);
    }

    if (opening > 0.003) {
      // The window stands back in the wall: where the sight line meets it moves with the viewing angle (as in fWindow).
      float depth = 0.115 * share;   // about 0.6 m in a bay of 5.2 m
      vec2 g = p + clamp(-fView.xy / max(fView.z, 0.3) * depth, vec2(-0.6 * hw), vec2(0.6 * hw)) * trimVis;
      float onGlass = min(fRoundHead(g, hw, y0, yTop, px), opening) / opening;
      // A sight line that misses the window meets the sill (lit), a jamb, or the soffit of the arch (dark).
      vec3 reveal = trim * (g.y < y0 ? 0.95 : (g.y > yc ? 0.38 : 0.62));
      // Under the glass a panel of stone, then a sill, then a bronze lattice of small square panes up into the head.
      float panelTop = 0.535;
      float panel = fCover(g.y, y0 - 1.0, panelTop, tw);
      float sill = fCover(g.y, panelTop, panelTop + 0.012, tw);
      float pane = 2.0 * hw / 6.0;   // six panes across
      vec2 cell = vec2((g.x + hw) / pane, (g.y - panelTop) / pane);
      float bars = fBand(fract(cell.x), -0.08, 0.08, pw.x / pane) + fBand(fract(cell.y), -0.08, 0.08, tw / pane);
      bars = mix(0.28, clamp(bars, 0.0, 1.0), fineVis);
      vec2 wid = vec2(id.x * 8.0 + floor(cell.x), floor(cell.y) + 40.0);
      vec3 inside = mix(fInterior(wid, -0.5), bronze, bars);
      inside = mix(inside, trim * 0.93, panel);
      inside = mix(inside, trim, sill);
      float glass = opening * onGlass * (1.0 - panel) * (1.0 - sill) * (1.0 - bars);
      fGlass = glass;
      fEmit = fReflection(0.10, wid, vec3(1.0)) * glass;
      colour = mix(colour, mix(reveal, inside, onGlass), opening);
    }

    // Over the arches: an architrave, a plain frieze (its inscription is not drawn), dentils, the cornice and its shadow, and the
    // cresting of weathered copper along the eaves.
    colour = mix(colour, trim, fCover(t, 0.835, 0.847, tw) * trimVis);
    colour = mix(colour, base * 1.05, fCover(t, 0.847, 0.905, tw) * trimVis);
    float teeth = fBand(fract((id.x + f.x) * share / 0.012), 0.0, 0.55, pw.x / 0.012);
    colour = mix(colour, mix(base * 0.55, trim, mix(0.55, teeth, fineVis)), fCover(t, 0.905, 0.925, tw) * trimVis);
    colour *= 1.0 - 0.35 * fCover(t, 0.925, 0.936, tw) * trimVis;
    colour = mix(colour, trim * 1.04, fCover(t, 0.936, 0.978, tw) * trimVis);
    colour = mix(colour, vec3(0.115, 0.30, 0.24), fCover(t, 0.978, 1.0, tw) * trimVis);
    return colour;
  }

  // Whether a point of a cell lies inside an arch (metres, so that the semicircle is round): a box from y0 to the springing line
  // and a semicircle over it up to y1, centred on cx and halfW wide each side, all in cell fractions. 1 inside, 0 outside, smooth at the edge.
  float fArch(vec2 f, vec2 fw, float cx, float halfW, float y0, float y1) {
    float r = halfW * BAY;
    vec2 p = vec2((f.x - cx) * BAY, f.y * STOREY);
    float yc = y1 * STOREY - r;
    float dBox = max(abs(p.x) - r, max(y0 * STOREY - p.y, p.y - yc));
    float dCirc = length(p - vec2(0.0, yc)) - r;
    float px = max(max(fw.x * BAY, fw.y * STOREY), 1e-4);
    return clamp(0.5 - min(dBox, dCirc) / px, 0.0, 1.0);
  }

  // The outside of a ballpark: brick with lighter pilasters at the bay lines, an arched steel gate in every third bay of the ground
  // storey (a recessed brick panel in the others), tall arched windows above, a dark base course, a band under the cornice.
  vec3 fBallpark(vec3 base, vec2 f, vec2 id, vec2 fw, float floors, float topDist, float seed, float fine) {
    bool ground = id.y < 0.5 && !fRaised;
    bool topRow = floors > 0.5 && id.y > floors - 1.5;
    vec3 wall = fCourses(base, f, id, fw, seed, true, ground);
    float trimVis = 1.0 - smoothstep(0.08, 0.22, max(fw.x, fw.y));
    float pilaster = clamp(fBand(f.x, -0.07, 0.07, fw.x), 0.0, 1.0) * trimVis;
    wall = mix(wall, base * 0.95 + vec3(0.02), pilaster * 0.55);
    vec3 trim = vec3(0.46, 0.44, 0.40);
    vec3 colour = wall;
    fGlass = 0.0;
    fEmit = vec3(0.0);
    bool gate = ground && mod(id.x + floor(seed * 3.0), 3.0) < 0.5;
    if (gate) {
      float hole = fArch(f, fw, 0.5, 0.31, 0.0, 0.82);
      float ring = fArch(f, fw, 0.5, 0.35, 0.0, 0.88) - hole;
      float bars = fBand(f.x * 6.0 + 0.5, -0.07, 0.07, fw.x * 6.0);
      vec3 steel = mix(vec3(0.012, 0.055, 0.035), vec3(0.035, 0.11, 0.07), clamp(bars, 0.0, 1.0) * trimVis);
      colour = mix(colour, trim, clamp(ring, 0.0, 1.0) * trimVis);
      colour = mix(colour, steel, hole);
    } else if (ground) {
      float panel = fBox(f, vec2(0.17, 0.12), vec2(0.83, 0.74), fw);
      colour *= 1.0 - 0.22 * panel * trimVis;
    } else {
      float hole = fArch(f, fw, 0.5, 0.19, 0.20, topRow ? 0.74 : 0.80);
      float ring = fArch(f, fw, 0.5, 0.225, 0.17, topRow ? 0.775 : 0.835) - hole;
      colour = mix(colour, trim, clamp(ring, 0.0, 1.0) * trimVis);
      vec3 pane = fInterior(id, 0.0);
      float mullion = fBox(f, vec2(0.485, 0.0), vec2(0.515, 1.0), fw) * fine;
      colour = mix(colour, mix(pane, vec3(0.05, 0.055, 0.05), mullion), hole);
      fGlass = hole * (1.0 - mullion);
      fEmit = fReflection(0.10, id, vec3(1.0)) * fGlass;
    }
    if (ground) {
      float plinth = fCover(f.y, 0.0, 0.10, fw.y);
      colour = mix(colour, base * 0.35 + vec3(0.012), plinth * trimVis);
    }
    if (topRow) {
      float band = fBox(f, vec2(-1.0, 0.85), vec2(2.0, 0.97), fw);
      colour = mix(colour, base * 0.45 + vec3(0.0, 0.012, 0.006), band * trimVis);
    }
    float cornice = fCover(topDist, 0.0, 0.10, fw.y) * step(0.0, 8.0 - topDist);
    float eaves = fCover(topDist, 0.10, 0.16, fw.y) * step(0.0, 8.0 - topDist);
    colour *= 1.0 - 0.45 * eaves * trimVis;
    return mix(colour, trim, cornice * trimVis);
  }

  // Concrete and stone towers: bands of glass between precast spandrels.
  vec3 fRibbon(vec3 base, vec2 f, vec2 id, vec2 fw, float floors, float topDist, float seed, float detail, float fine) {
    bool ground = id.y < 0.5 && !fRaised;
    vec3 wall = base;
    // Panel joints at the bay and the storey line.
    float joints = fBox(f, vec2(-1.0, 0.0), vec2(0.012, 1.0), fw) + fBox(f, vec2(0.0, -1.0), vec2(1.0, 0.012), fw) * 0.6;
    wall *= 1.0 - 0.22 * clamp(joints, 0.0, 1.0) * (1.0 - smoothstep(0.08, 0.22, max(fw.x, fw.y)));
    wall *= mix(1.0, mix(0.95, 1.05, fHash(id + seed)), fVary);
    bool shop = fShopFront(ground, false, seed);
    bool lobby = ground && !fSaid;   // a wall that says it has no shops has an ordinary storey at its foot, not a glazed lobby
    vec2 lo = vec2(0.0, lobby ? 0.04 : 0.27);
    vec2 hi = vec2(1.0, lobby ? 0.94 : 0.77);
    vec3 frame = vec3(0.05, 0.055, 0.06);
    float sash = 2.0;
    if (shop) {
      // A shop at the foot of a tower: a large pane between piers of the panel, a fascia board above it.
      lo = vec2(0.07, 0.10);
      hi = vec2(0.93, 0.70);
      sash = 3.0;
      float fascia = fBox(f, vec2(-1.0, 0.72), vec2(2.0, 0.95), fw);
      wall = mix(wall, fFasciaColour(seed), fascia * (1.0 - smoothstep(0.08, 0.22, max(fw.x, fw.y))));
    }
    vec3 colour = fWindow(wall, base * 0.7, frame, f, id, fw, lo, hi, 0.12, sash, fine, 0.16, (lobby || shop) ? 1.0 : 0.0);
    float cap = fCover(topDist, 0.0, 0.12, fw.y) * step(0.0, 8.0 - topDist);
    colour = mix(colour, base * 0.6, cap);
    return colour;
  }

  // Glass towers: a curtain wall of mullions and tinted panes, spandrel at every floor slab.
  vec3 fCurtain(vec3 base, vec2 f, vec2 id, vec2 fw, float floors, float topDist, float seed, float detail, float fine) {
    bool ground = id.y < 0.5 && !fRaised;
    bool plant = floors > 9.5 && id.y > floors - 1.5;       // the top storey of a tall tower houses plant, behind louvres
    float column = floor(f.x * 2.0);                         // two panes to a bay
    vec2 pf = vec2(fract(f.x * 2.0), f.y);
    vec2 pw = vec2(fw.x * 2.0, fw.y);
    vec2 pid = vec2(id.x * 2.0 + column, id.y);
    bool shop = fShopFront(ground, false, seed);
    bool lobby = ground && !fSaid;   // a wall that says it has no shops has an ordinary storey at its foot, not a glazed lobby
    float slab = (lobby || shop) ? 0.05 : 0.27;
    vec3 metal = seed > 0.5 ? vec3(0.38, 0.39, 0.41) : vec3(0.045, 0.05, 0.055);
    vec3 tint = mix(vec3(1.0), base / max(dot(base, vec3(0.3333)), 1e-3), 0.7);
    float spandrel = fBox(pf, vec2(-1.0, 0.0), vec2(2.0, slab - 0.012), pw);
    float mullion = 1.0 - fBox(pf, vec2(0.05, -1.0), vec2(0.95, 2.0), pw);
    float transom = fBox(pf, vec2(-1.0, slab - 0.012), vec2(2.0, slab + 0.012), pw);
    float frameShare = clamp(mullion + transom, 0.0, 1.0);
    // Whole floors are lit differently behind the glass, as blinds are drawn at different levels.
    float floorVary = mix(1.0, mix(0.88, 1.12, fHash(vec2(id.y, seed * 11.0 + 4.0))), fVary);
    vec3 pane = shop ? fInterior(pid, 1.0) * 0.8 : fInterior(pid, -0.5) * 0.5;
    float vision = (1.0 - spandrel) * (1.0 - frameShare);
    vec3 colour = mix(pane, base * 0.42, spandrel);
    colour = mix(colour, metal, frameShare);
    vec3 reflection = fReflection(0.24, pid, tint) * floorVary;
    vec3 emit = reflection * (vision + 0.35 * spandrel * (1.0 - frameShare));
    float glass = vision;
    if (plant) {
      float slats = fBand(f.y * 7.0, 0.0, 0.5, fw.y * 7.0);
      colour = mix(base * 0.5, base * 0.22, slats);
      emit = vec3(0.0);
      glass = 0.0;
    }
    if (shop) {
      // A fascia board across the top of the shop's glass.
      float fascia = fBox(f, vec2(-1.0, 0.76), vec2(2.0, 0.95), fw);
      colour = mix(colour, fFasciaColour(seed), fascia);
      emit *= 1.0 - fascia;
      glass *= 1.0 - fascia;
    }
    fGlass = glass;
    fEmit = emit;
    return colour;
  }

  // Rain, soot and patching: how much lighter or darker a wall is at a place.
  float fWeather(vec3 pos) {
    vec2 uv = vec2(dot(pos.xz, vec2(0.78, 0.63)), pos.y);
    float stone = texture2D(uMasonry, uv / 7.4).r - 0.5;
    float streak = texture2D(uMasonry, uv / vec2(82.0, 460.0)).g - 0.5;
    float damp = fRaised ? 0.0 : 1.0 - smoothstep(0.0, 1.1, pos.y);
    return (fLap ? 0.10 : 0.26) * stone + 0.15 * streak - 0.32 * damp;
  }

  // A wall with no windows: a flank too short for a bay, the triangle under a gable, a chimney. It has no u of its own, so its
  // courses are laid along whichever axis of the ground it runs nearer to, and they meet its neighbours' at the corner.
  vec3 fBare(vec3 base, vec3 pos, vec3 N, float floors, float v) {
    float ratio = base.r / max(base.g, 0.002);
    bool brick = !fLap && ratio > 1.6;
    vec3 far = brick ? mix(base * 0.84, fMortar(base), 0.22) : base * (fLap ? 0.93 : 1.0);
    if (!uSurfaceDetail || (!brick && !fLap && floors < 0.5)) return far;   // a concrete stack or a steel tank stays smooth
    vec3 n = N * mat3(viewMatrix);
    vec2 cell = vec2((abs(n.z) > abs(n.x) ? pos.x : pos.z) / BAY, floors > 0.5 ? v : pos.y / STOREY);
    vec2 fw = fwidth(cell) + 1e-5;
    float detail = 1.0 - smoothstep(0.10, 0.40, max(fw.x, fw.y));
    if (detail < 0.004) return far;
    vec3 near = fCourses(base, fract(cell), floor(cell), min(fw, vec2(1.0)), 0.5, brick, false);
    return mix(far, near, detail) * (1.0 + detail * fWeather(pos));
  }

  vec3 facadeColour(vec3 base) {
    vec2 raw = vUv;
    if (raw.y < -100.0) {
      // The exposed foundation has its own coursed stone and cap.
      vec2 stone = vec2(raw.x, -raw.y - 256.0);
      fEmit = vec3(0.0);
      fGlass = 0.0;
      vec2 grid = stone / vec2(0.72,0.27);
      vec2 w = max(fwidth(grid),vec2(0.0001));
      grid.x += 0.5 * mod(floor(grid.y),2.0);
      vec2 joint = smoothstep(vec2(0.0),w+vec2(0.015,0.038),abs(fract(grid+0.5)-0.5));
      float tone = fHash(floor(grid));
      vec3 granite = mix(vec3(0.165,0.146,0.132),base,0.25);
      granite *= 0.84 + 0.32*tone + 0.28*(texture2D(uMasonry,stone/5.0).r-0.5);
      return granite * (0.58+0.42*min(joint.x,joint.y)) * (stone.y < 0.11 ? 1.25 : 1.0);
    }
    vec2 fw = fwidth(raw) + 1e-5;
    float floors = floor(raw.y / 64.0 + 0.004);   // the number of storeys in this wall; 0 if not known
    float v = raw.y - 64.0 * floors;              // storeys up the wall
    float wallSeed = floor((raw.x + 0.5) / 256.0);
    fSaid = wallSeed < -0.5;                      // a negative whole part: the wall states whether it has shops (mesh.py SHOP_NONE)
    fShops = false;
    fLap = false;
    float special = 0.0;
    if (fSaid) {
      float code = -wallSeed - 1.0;               // seed + 4 * state
      float state = floor(code / 4.0);            // 0 no shop front, 1 a shop front, 2 starts above the ground, 3 a style of its own
      wallSeed = code - 4.0 * state;
      fShops = state > 0.5 && state < 1.5;
      fRaised = state > 1.5 && state < 2.5;
      if (state > 2.5) {                          // mesh.py SHOP_STYLED: the seed is the style, 0 mirror glass and 1 an arcade
        special = 2.0 + wallSeed;
        wallSeed = 0.0;
      }
    } else {
      special = floor(wallSeed / 8.0);            // 8 or more: a special style of wall (mesh.py FACADE_STYLE_STRIDE); 1 is a ballpark's outside
      wallSeed -= 8.0 * special;
      fRaised = wallSeed > 3.5;                   // seeds 4 to 7 mark a wall that starts above the ground (mesh.py FACADE_SEEDS)
      if (fRaised) wallSeed -= 4.0;
    }

    // The view in the wall's own axes (T along the wall, up, N out of it), from the screen-space derivatives of position.
    vec3 N = normalize(cross(dFdx(vViewPosition), dFdy(vViewPosition)));
    vec3 up = normalize(mat3(viewMatrix) * vec3(0.0, 1.0, 0.0));
    vec3 T = normalize(cross(up, N));
    vec3 V = normalize(vViewPosition);
    fView = vec3(dot(V, T), dot(V, up), dot(V, N));
    fSky = dot(reflect(-V, N), up);
    fGlass = 0.0;
    fEmit = vec3(0.0);
    fVary = 0.0;

    // Near the ground the street shades the wall.
    float shade = (fRaised || floors < 0.5) ? 1.0 : mix(0.84, 1.0, smoothstep(0.0, 1.6, v));

    bool mirror = special > 1.5 && special < 2.5;
    fLap = special > 3.5 && special < 4.5;
    vec3 pos = cameraPosition - vViewPosition * mat3(viewMatrix);
    fLow = pos.y < 0.6;
    bool arcade = special > 2.5 && special < 3.5 && floors > 0.5;   // an arcade's 'floors' is its arches plus one (mesh.py ARCADE_END)
    // A wall too short for a bay has one u all along it: no windows. (The u of a wall with a style of its own is a large number,
    // which the interpolation of a constant can miss by its last bit: hence the second test, against the metres a pixel spans.)
    float run = abs(dot(dFdx(vViewPosition), T)) + abs(dot(dFdy(vViewPosition), T));
    if (fw.x < 2e-5 || (fw.x < 6e-4 && fw.x * BAY < 0.25 * run)) {
      if (!mirror) return fBare(base, pos, N, floors, v) * shade;
      fVary = 0.0;
      return fMirror(base, vec2(0.5, fract(v)), vec2(0.0, floor(v)), vec2(1.0, fw.y), true);
    }

    vec2 cell = vec2(raw.x, v);
    vec2 id = floor(cell);
    vec2 f = fract(cell);
    // An arcade's v counts its arches, not storeys: what fades from sight is a bay across and about a third of the wall up.
    float span = arcade ? max(fw.x, 3.0 * fw.y / floors) : max(fw.x, fw.y);
    float detail = 1.0 - smoothstep(0.10, 0.40, span);
    float fine = 1.0 - smoothstep(0.03, 0.09, span);
    fVary = clamp((detail - 0.25) / 0.6, 0.0, 1.0);
    float topDist = floors > 0.5 ? floors - v : 99.0;
    // One number per wall, from its colour and its seed. The colour arrives interpolated, so it is rounded back to its
    // bytes first: the hash is chaotic, and a rounding error in a float would flip choices from pixel to pixel.
    float seed = fHash(floor(base.rg * 255.0 + 0.5) * 0.37 + wallSeed * 5.0);

    // What kind of wall is it? Reddish is brick; cool grey-blue and tall is glass; the rest is stone or concrete.
    float brick = fLap ? 0.0 : smoothstep(1.4, 1.8, base.r / max(base.g, 0.002));
    float blue = base.b / max(base.r, 0.002);
    float cool = fLap ? 0.0 : smoothstep(1.03, 1.22, blue) * (1.0 - brick);
    // A strong blue-grey is a building the records call glass (features.py GLASS), however low.
    float glassWall = arcade ? 0.0 : cool * max(smoothstep(6.5, 9.5, floors), smoothstep(1.45, 1.65, blue));   // an arcade is cut stone however many arches it counts

    // The average of each kind of wall, for when a cell is only a few pixels across: wall and window mixed by their share.
    vec3 tint = mix(vec3(1.0), base / max(dot(base, vec3(0.3333)), 1e-3), 0.7);
    float share = 0.21;
    vec3 farWall = brick > 0.5 ? mix(base * 0.84, fMortar(base), 0.22) : base * 0.98;   // brick and its mortar, in their shares
    float f0 = 0.10;
    int style = 0;
    if (glassWall > 0.5) {
      style = 2; share = 0.72; farWall = base * 0.42; f0 = 0.24;
    } else if (brick < 0.5 && floors > 7.5 && !arcade && !fLap) {
      style = 1; share = 0.50; farWall = base; f0 = 0.16;
    }
    vec3 farColour = mix(farWall, vec3(0.03), share * 0.85);
    vec3 farEmit = fSkyColour(fSky) * mix(f0, 0.85, pow(1.0 - clamp(fView.z, 0.0, 1.0), 4.0)) * share * 0.85 * (style == 2 ? tint : vec3(1.0));
    if (mirror) {   // all mirror, but for the gaskets
      farColour = base * 0.02;
      farEmit = fMirrorSky(base, 0.0, v) * 0.94;
      share = 0.94 / 0.85;
    }

    vec3 nearColour = farColour;
    if (detail > 0.004) {
      if (mirror) {
        nearColour = fMirror(base, f, id, fw, false);
      } else if (arcade) {
        float bayAlong = raw.x - 256.0 * floor((raw.x + 0.5) / 256.0) - 0.65;   // bays along from the first arch (mesh.py ARCADE_END)
        float bayId = floor(bayAlong);
        bool pier = bayId < -0.5 || bayId > floors - 1.5;
        nearColour = fArcade(base, vec2(bayAlong - bayId, f.y), vec2(bayId, id.y), fw, v / floors, fw.y / floors, fBayShare(floors), seed, pier, floors - 1.0);
      } else if (special > 0.5 && special < 1.5) {
        nearColour = fBallpark(base, f, id, fw, floors, topDist, seed, fine);
      } else if (style == 2) {
        nearColour = fCurtain(base, f, id, fw, floors, topDist, seed, detail, fine);
      } else if (style == 1) {
        nearColour = fRibbon(base, f, id, fw, floors, topDist, seed, detail, fine);
      } else {
        nearColour = fPunched(base, f, id, fw, floors, v, topDist, seed, brick > 0.5, detail, fine);
      }
    } else {
      fGlass = 0.0;
      fEmit = vec3(0.0);
    }
    vec3 colour = mix(farColour, nearColour, detail);
    fEmit = mix(farEmit, fEmit, detail);
    fGlass = mix(share * 0.85, fGlass, detail);
    if (uSurfaceDetail && !mirror && style == 0) {
      // Weathering stays fixed to the masonry, even across wall and tile boundaries.
      colour *= 1.0 + detail * (1.0 - fGlass) * fWeather(pos);
    }
    return colour * shade;
  }
`;

/** Draw windows, brick, trim and glass into the walls of a building, from the wall's UVs and colour. */
export function facade(material: MeshStandardMaterial): void {
  material.defines = { ...material.defines, USE_UV: '' };
  material.onBeforeCompile = (shader) => {
    shader.vertexShader = 'attribute vec2 entryBay; varying vec2 vEntryBay;\n' +
      shader.vertexShader.replace('#include <begin_vertex>', '#include <begin_vertex>\nvEntryBay = entryBay;');
    shader.uniforms.uMasonry = { value: noiseMap };
    shader.uniforms.uSurfaceDetail = surfaceDetail;
    shader.fragmentShader = shader.fragmentShader
      .replace('void main() {', `${FACADE_FUNCTIONS}\nvoid main() {`)
      .replace('#include <color_fragment>', '#include <color_fragment>\ndiffuseColor.rgb = facadeColour(diffuseColor.rgb);')
      .replace(
        '#include <roughnessmap_fragment>',
        '#include <roughnessmap_fragment>\nroughnessFactor = mix(roughnessFactor, 0.2, fGlass);',
      )
      .replace('#include <emissivemap_fragment>', '#include <emissivemap_fragment>\ntotalEmissiveRadiance += fEmit;');
  };
}

/*
 * A wall of the far copy (web/src/lod.ts) has no UVs and no windows: only the colour a facade fades to at a distance, and in
 * the alpha of that colour how much of it is the wall itself (pipeline/boston_pipeline/lod.py far_wall_colour: 1, a byte of
 * 255, on everything that is not a wall). The rest is the sky its glass sends back when the wall is seen level, and this
 * draws it as `facadeColour` draws it on a wall of the full tiles: as light the wall gives out, so it does not go dark on the
 * side of a tower the sun is not on, and for the direction the wall is seen from. Looked up at, glass shows a deeper sky;
 * looked down on from the air, the street; seen along its length, more of either; and mirror glass (hardly any of the colour
 * is the wall) shows the town in its lowest storeys and from above, as fMirrorSky has it.
 */
const FAR_WALL = /* glsl */ `
  // Grass is told from the rest by its colour, as in grass.ts, and drawn as the full tiles draw it (surfaces.ts).
  farPlant = step(vColor.r * 1.2, vColor.g) * step(vColor.b * 2.1, vColor.g);
  diffuseColor.rgb *= mix(vec3(1.0), ${LAWN_LIGHT}, farPlant);
  farGlow = vec3(0.0);
  farGlass = 0.0;
  #ifdef USE_COLOR_ALPHA
    if (vColor.a < 0.998) {
      float lit = vColor.a;
      vec3 sent = diffuseColor.rgb * (1.0 - lit);   // the sky the wall sends back when seen level (lod.py SKY_FAR)
      diffuseColor.rgb *= lit;
      vec3 farN = normalize(cross(dFdx(vViewPosition), dFdy(vViewPosition)));
      vec3 farUp = normalize(mat3(viewMatrix) * vec3(0.0, 1.0, 0.0));
      vec3 farV = normalize(vViewPosition);
      float y = dot(reflect(-farV, farN), farUp);
      float grazing = pow(1.0 - clamp(dot(farV, farN), 0.0, 1.0), 4.0);
      if (lit < 0.12) {   // mirror glass (lod.py MIRROR_FAR is the 0.58)
        float height = (cameraPosition - vViewPosition * mat3(viewMatrix)).y;   // metres above the ground: the cells' land is at 0
        farGlow = sent * fMirrorView(y, height / 3.5) / fMirrorView(0.05, 99.0) * mix(0.55, 0.92, grazing) / 0.58;
      } else {
        float f0 = mix(0.24, 0.10, smoothstep(0.6, 0.98, lit));   // a curtain wall of glass, down to the windows of a stone one
        farGlow = sent * fSkyColour(y) / fSkyColour(0.05) * mix(f0, 0.85, grazing) / f0;
      }
      farGlass = min(1.0, (1.0 - lit) * 1.4);
    }
    diffuseColor.a = 1.0;
  #endif
`;

/** Let the walls of the far copy send back the sky as the facades do, from the alpha of their colour. */
export function farWalls(material: MeshStandardMaterial): void {
  material.onBeforeCompile = (shader) => {
    shader.fragmentShader = shader.fragmentShader
      .replace('void main() {', `${FACADE_SKY}\nvec3 farGlow;\nfloat farGlass, farPlant;\nvoid main() {`)
      .replace('#include <color_fragment>', `#include <color_fragment>\n${FAR_WALL}`)
      .replace('#include <roughnessmap_fragment>', '#include <roughnessmap_fragment>\nroughnessFactor = mix(roughnessFactor, 0.2, farGlass);')
      .replace('#include <lights_physical_fragment>', '#include <lights_physical_fragment>\nmaterial.specularF90 *= 1.0 - farPlant;')
      .replace('#include <emissivemap_fragment>', '#include <emissivemap_fragment>\ntotalEmissiveRadiance += farGlow;');
  };
}
