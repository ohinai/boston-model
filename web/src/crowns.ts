import type { BufferGeometry, MeshStandardMaterial } from 'three';
import { matte } from './surfaces';

/*
 * Far trees. In the simplified model of a tile (lod.ts) a tree is a card: two triangles that stand east and up through
 * the middle of its crown, as wide as the crown and as tall as its foliage, with each corner's offset from that middle
 * (metres east, metres up) as its texture coordinates and the crown's colour as its vertex colour (pipeline/
 * boston_pipeline/lod.py, `add_crown`).
 *
 * A card seen from its end is a line, so the card is not drawn where the file has it. For every tree the vertex shader
 * works out where the viewer is and stands the card across the line of sight, as large as the crown looks from there:
 * its full width and the height of its foliage from the side, a disc of its width from straight above, and in between
 * the outline of the same rounded mass (an ellipsoid). The fragment shader then draws the crown on the card: the
 * outline, lumpy and different from each side, and the surface of a ball, lit by the sun and the sky as everything
 * else is and painted as the full tree is (shade low down and underneath, sunlit on top). A conifer is a cone on a
 * round foot, by the same means.
 *
 * How much of the card a crown fills is measured, not guessed: on 700 full trees of the `boston` area the foliage
 * reaches 0.93 of the crown's width (the lobes of a crown do not all reach its widest), from the lowest foliage to
 * the top, and covers 0.77 of the ellipse that wide and that tall, from the side and from above alike. REACH and
 * the depth of the lumps are set to give both.
 *
 * This is the one thing in the far copy whose shape depends on where it is seen from. Buildings there are solid, and
 * look right from every side as they are; a tree as a solid needs hundreds of triangles to look round (the full
 * tiles spend them), and with the eight a far tree had it was a double pyramid: the trees of a park were green spikes.
 *
 * No textures, no second pass. A crown's edge is smoothed with the canvas's own multisampling (alpha to coverage).
 * The cards cast and receive no shadow, as nothing in the far copy does.
 */

const VERTEX_PARS = /* glsl */ `
  varying vec3 vCrown; // where on the card: metres to the right of the crown's middle and up the card, and the side it is seen from (radians)
  varying vec4 vCrownShape; // half the crown's width, half its foliage's height, the sine of the height it is seen from, a number of its own
`;

// In place of <begin_vertex>. A cell is moved, never turned (lod.ts), so the file's east and up are the scene's.
const VERTEX = /* glsl */ `
  vec3 crownMiddle = position - vec3(uv, 0.0);
  vec3 crownWorld = (modelMatrix * vec4(crownMiddle, 1.0)).xyz;
  vec3 crownEye = normalize(cameraPosition - crownWorld);
  vec3 crownRight = cross(vec3(0.0, 1.0, 0.0), crownEye);
  crownRight = dot(crownRight, crownRight) > 1e-6 ? normalize(crownRight) : vec3(1.0, 0.0, 0.0); // from straight above: any way
  vec3 crownUp = cross(crownEye, crownRight);
  float crownWide = abs(uv.x);
  float crownHigh = abs(uv.y);
  float crownSin = crownEye.y;
  float crownCos = sqrt(max(0.0, 1.0 - crownSin * crownSin));
  #ifdef USE_COLOR_ALPHA
    bool crownCone = color.a < 0.5;
  #else
    bool crownCone = false;
  #endif
  // How far the crown reaches up and down the card: an ellipsoid's outline, or a cone's tip and the rim of its foot.
  float crownTall = crownCone
    ? crownHigh * crownCos + crownWide * abs(crownSin)
    : sqrt(crownHigh * crownHigh * crownCos * crownCos + crownWide * crownWide * crownSin * crownSin);
  // A sixth more card than crown: the edge is smoothed across a pixel, and a far crown is only a few pixels wide.
  vec2 crownAt = sign(uv) * vec2(crownWide, crownTall) * 1.17;
  vCrown = vec3(crownAt, atan(crownEye.x, crownEye.z));
  vCrownShape = vec4(crownWide, crownHigh, crownSin, fract(sin(dot(crownWorld.xz, vec2(12.9898, 78.233))) * 43758.5453) * 6.2832);
  vec3 transformed = crownMiddle + crownRight * crownAt.x + crownUp * crownAt.y;
`;

const FRAGMENT_PARS = /* glsl */ `
  const float CROWN_REACH = 0.93; // how far the foliage reaches, as a share of half the crown's width
  // The shade and the sunlit colour of a full tree's foliage as multiples of a card's colour: trees.py _palette over
  // lod.py CROWN_SHADE, for a broadleaf and for a conifer. Keep them in step with those two.
  const vec3 LEAF_SHADE = vec3(0.40, 0.50, 0.58) / vec3(0.92, 0.94, 0.73);
  const vec3 LEAF_SUNLIT = vec3(1.35, 1.30, 0.85) / vec3(0.92, 0.94, 0.73);
  const vec3 NEEDLE_SHADE = vec3(0.45, 0.55, 0.65) / vec3(1.12, 1.10, 0.96);
  const vec3 NEEDLE_SUNLIT = vec3(1.7, 1.55, 1.2) / vec3(1.12, 1.10, 0.96);
  varying vec3 vCrown;
  varying vec4 vCrownShape;
  vec3 crownNormal;

  // How much of a pixel lies inside an outline, from a measure that is 0 on it and grows inward.
  float crownCover(float inside) {
    return clamp(0.5 + inside / max(fwidth(inside), 1e-5), 0.0, 1.0);
  }
`;

// After <color_fragment>: the crown's outline (as the alpha) and its surface (crownNormal, and the light of top and underside).
const FRAGMENT = /* glsl */ `
  {
    float wide = vCrownShape.x * CROWN_REACH;
    float high = vCrownShape.y;
    float sinE = vCrownShape.z;
    float cosE = sqrt(max(0.0, 1.0 - sinE * sinE));
    #ifdef USE_COLOR_ALPHA
      bool cone = vColor.a < 0.5;
    #else
      bool cone = false;
    #endif

    // A round crown: the card holds the outline of an ellipsoid, a circle once its height is taken out.
    vec2 q = vCrown.xy / vec2(wide, sqrt(high * high * cosE * cosE + wide * wide * sinE * sinE));
    float around = atan(q.y, q.x + 1e-6);
    // Lumps round the outline, up to a sixth of the crown deep (a tenth on average, which leaves 0.83 of the ellipse);
    // they move as the viewer walks round the tree.
    float lump = 1.0 - 0.05 * (1.0 + sin(around * 5.0 + vCrownShape.w + 2.0 * vCrown.z)) - 0.04 * (1.0 + sin(around * 3.0 - 1.7 * vCrownShape.w - vCrown.z));
    float away = length(q) / lump; // 0 at the middle of the crown, 1 on its outline
    float roundCover = crownCover(1.0 - away);
    vec3 roundN = vec3(q / lump, sqrt(max(0.0, 1.0 - away * away)));

    // A cone: its foot is a circle seen at a slant, its tip stands over the middle of it, and its flanks run from the tip
    // to where they touch the foot. Up the card is stretched until the foot is a circle again.
    float slant = max(abs(sinE), 0.03);
    float y = (vCrown.y + high * cosE) / slant;
    float tip = 2.0 * high * cosE / slant;
    float footCover = crownCover(1.0 - length(vec2(vCrown.x, y)) / wide);
    float reach = sqrt(max(tip * tip - wide * wide, 1e-6));
    float flank = wide * max(tip - y, 0.0) / reach; // half the cone's width at this height
    float flankCover = crownCover(1.0 - abs(vCrown.x) / max(flank, 1e-5)) * step(wide * wide / max(tip, 1e-5), y) * step(y, tip) * step(wide, tip);
    float across = clamp(vCrown.x / max(flank, abs(vCrown.x) + 1e-5), -1.0, 1.0);
    vec3 coneN = normalize(vec3(across * 0.9, 0.35, sqrt(max(0.0, 1.0 - across * across))));

    float cover = cone ? max(footCover, flankCover) : roundCover;
    if (cover <= 0.0) discard;
    vec3 n = normalize(cone ? coneN : roundN); // in the card's frame: to the right, up the card, toward the eye

    // A full tree's foliage is painted by how high in the crown a point is (t) and how far it faces up: its light is
    // 0.20 + 0.50 t + 0.20 up, between the shade and the sunlit colour (trees.py _finish). On a ball the two go
    // together, t = (1 + up) / 2. The patches stand for that paint's noise and for the lobes that catch the light.
    float facingUp = n.y * cosE + n.z * sinE;
    float patches = sin(n.x * 6.0 + vCrownShape.w) * sin(n.y * 5.0 - 1.3 * vCrownShape.w + n.z * 4.0);
    float light = clamp(0.45 + 0.45 * facingUp + 0.10 * patches, 0.0, 1.0);
    diffuseColor.rgb *= cone ? mix(NEEDLE_SHADE, NEEDLE_SUNLIT, light) : mix(LEAF_SHADE, LEAF_SUNLIT, light);

    vec3 eye = normalize(vViewPosition);
    vec3 up = normalize(mat3(viewMatrix) * vec3(0.0, 1.0, 0.0));
    vec3 right = cross(up, eye);
    right = dot(right, right) > 1e-6 ? normalize(right) : vec3(1.0, 0.0, 0.0);
    crownNormal = normalize(right * n.x + cross(eye, right) * n.y + eye * n.z);
    diffuseColor.a = cover;
  }
`;

/**
 * Give a material the far trees' shader: each card turned to face the viewer and drawn as a crown. The material must use
 * vertex colours; it is drawn opaque, its alpha only smoothing the crowns' edges where the canvas is multisampled.
 */
export function farCrowns(material: MeshStandardMaterial): void {
  material.alphaToCoverage = true;
  material.onBeforeCompile = (shader) => {
    shader.vertexShader = shader.vertexShader
      .replace('void main() {', `${VERTEX_PARS}\nvoid main() {`)
      .replace('#include <begin_vertex>', VERTEX);
    shader.fragmentShader = shader.fragmentShader
      .replace('void main() {', `${FRAGMENT_PARS}\nvoid main() {`)
      .replace('#include <color_fragment>', `#include <color_fragment>\n${FRAGMENT}`)
      .replace('#include <normal_fragment_maps>', '#include <normal_fragment_maps>\nnormal = crownNormal;\nnonPerturbedNormal = crownNormal;');
    matte(shader);
  };
}

/**
 * The cards of a cell as the renderer should bound them: a card can turn about its tree, so it reaches as far north and
 * south of where the file has it as it is wide. Without this a cell's trees would vanish at the edge of the view a
 * little before they left it.
 */
export function boundCrowns(geometry: BufferGeometry): void {
  const offsets = geometry.getAttribute('uv');
  if (!offsets) return;
  let widest = 0;
  for (let index = 0; index < offsets.count; index++) widest = Math.max(widest, Math.abs(offsets.getX(index)), Math.abs(offsets.getY(index)));
  geometry.computeBoundingSphere();
  if (geometry.boundingSphere) geometry.boundingSphere.radius += widest * 1.7;
}
