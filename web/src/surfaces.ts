import {
  Data3DTexture, DataTexture, LinearFilter, LinearMipmapLinearFilter, MeshDepthMaterial,
  RepeatWrapping, RedFormat, RGBADepthPacking, type MeshStandardMaterial,
} from 'three';
import { INSIDE, streetCorner, streetMap } from './paving.ts';
import data from '../../measured/frontages.json' with { type: 'json' };

const { stone, sidewalks } = data;

// Each metre stores the nearest mapped sidewalk direction, modulo a half
// turn. This small lookup avoids a scan of every OSM segment per fragment.
// Zero leaves other districts and unrelated paths alone.
function courses(): DataTexture {
  const angles = new Uint8Array(1024*768);
  const best = new Float32Array(angles.length).fill(2.1**2);
  for (const line of sidewalks) for (let i=1; i<line.length; i++) {
    const [x,z] = line[i-1], [u,v] = line[i];
    const dx = u-x, dz = v-z, length = Math.hypot(dx,dz);
    if (length < 0.1) continue;
    const angle = Math.atan2(dz,dx);
    const code = 1 + Math.round(((angle+Math.PI)%Math.PI)*254/Math.PI);
    for (let j=0; j<=Math.ceil(length); j++) {
      const t = Math.min(j/length,1);
      const a = Math.floor(x+dx*t), b = Math.floor(z+dz*t);
      for (let p=a-2; p<=a+2; p++) for (let q=b-2; q<=b+2; q++) {
        if (p < -800 || p >= 224 || q < -410 || q >= 358) continue;
        const k = (q+410)*1024+p+800;
        const rx = p+0.5-x, rz = q+0.5-z;
        const s = Math.min(1,Math.max(0,(rx*dx+rz*dz)/(length*length)));
        const distance = (rx-s*dx)**2 + (rz-s*dz)**2;
        if (distance < best[k]) { best[k] = distance; angles[k] = code; }
      }
    }
  }
  const map = new DataTexture(angles,1024,768,RedFormat);
  map.needsUpdate = true;
  return map;
}
const courseMap = courses();

// One repeatable noise field, filtered down to its mean as a pixel covers more ground.
// Each channel is independent. Sample it at different scales in world metres across tile seams.
function randomBytes(size: number): Uint8Array<ArrayBuffer> {
  const data = new Uint8Array(size);
  let seed = 74329;
  for (let i = 0; i < data.length; ++i) {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    data[i] = seed >>> 24;
  }
  return data;
}

function grain(): DataTexture {
  const map = new DataTexture(randomBytes(256 * 256 * 4), 256, 256);
  map.wrapS = map.wrapT = RepeatWrapping;
  map.magFilter = LinearFilter;
  map.minFilter = LinearMipmapLinearFilter;
  map.generateMipmaps = map.needsUpdate = true;
  return map;
}

export const noiseMap = grain();
// A volume has no projection direction along which the leaf pattern stretches.
const canopy = new Data3DTexture(randomBytes(64 ** 3 * 4), 64, 64, 64);
canopy.wrapS = canopy.wrapT = canopy.wrapR = RepeatWrapping;
canopy.magFilter = LinearFilter;
canopy.minFilter = LinearMipmapLinearFilter;
canopy.generateMipmaps = canopy.needsUpdate = true;
export const surfaceDetail = { value: true };

// A mapped cobbled lane is a strip in world metres. Use jittered stone
// centres and the two nearest distances for the rounded edges and mortar.
const cobbles = stone.map(([x,z,u,v,width]) => `
  {
    vec2 start = vec2(${x},${z});
    vec2 span = vec2(${u},${v}) - start;
    vec2 axis = normalize(span);
    vec2 local = vec2(dot(detailPos.xz-start,axis),dot(detailPos.xz-start,vec2(-axis.y,axis.x)));
    vec2 cell = local / vec2(0.16,0.205);
    vec2 fw = fwidth(cell);
    if (local.x >= 0.0 && local.x < length(span) && abs(local.y) < ${width/2}) {
      float first = 10.0, second = 10.0, tone = 0.0;
      vec2 centre = vec2(0.0);
      for (int i=-1; i<=1; ++i) for (int j=-1; j<=1; ++j) {
        vec2 id = floor(cell) + vec2(float(i),float(j));
        vec3 seed = textureLod(uGrain,(id+0.5)/256.0,0.0).rgb;
        vec2 delta = cell-id-0.5-(seed.xy-0.5)*0.65;
        float r = length(delta);
        if (r < first) { second=first; first=r; centre=delta; tone=seed.z; }
        else second = min(second,r);
      }
      float bevel = smoothstep(0.018,0.18,second-first);
      vec3 rock = mix(vec3(0.105,0.094,0.086),vec3(0.32,0.30,0.27),tone);
      rock *= 1.08 - dot(centre,vec2(0.35,0.52)) - 0.45*first + 0.28*grit.r;
      c = mix(mix(vec3(0.078,0.066,0.054),rock,bevel),vec3(0.158,0.144,0.129),
              smoothstep(0.18,0.80,max(fw.x,fw.y)));
    }
  }
`).join('\n');

/** The light of the sky is blue enough to turn a lawn teal: this much is taken out of its colour, near and far (facade.ts). */
export const LAWN_LIGHT = 'vec3(1.10, 0.95, 0.76)';

/**
 * How the colour of a lawn drifts from place to place, for the lawn itself and for the blades that grow on it (grass.ts): `far` and
 * `near` are the noise at 1/385 and 1/67 of the position, less a half.
 */
export const LAWN_TONE = /* glsl */ `
  vec3 lawnTone(vec3 far, vec3 near) {
    // Between a drier, yellower green and a fresher one.
    vec3 tone = 1.0 + vec3(0.34, 0.06, -0.30) * (far.x + near.x * 0.6);
    return tone * ${LAWN_LIGHT};
  }
`;

const pavement = /* glsl */ `
  // Keep the existing vertex palette. Only score joints in concrete and pavers.
  vec2 p = detailPos.xz + detailPos.y * vec2(0.6, 0.8);
  vec3 grit = texture2D(uGrain, p / 4.7).rgb - 0.5;
  vec3 wear = texture2D(uGrain, p / 67.0).rgb - 0.5;
  vec3 patches = texture2D(uGrain, p / 385.0).rgb - 0.5;
  vec3 c = diffuseColor.rgb;
  #if defined(SURFACE_green) || defined(SURFACE_beds)
    float turf = smoothstep(0.0, 0.07, c.g - c.b);
    c *= 1.0 + 0.65 * grit.x + 0.46 * (texture2D(uGrain, p / 13.1).a - 0.5) + 0.24 * wear.y + 0.22 * patches.z;
    c *= mix(vec3(1.0), lawnTone(patches, wear), turf);
  #else
    c *= 1.0 + 0.46 * grit.x + 0.12 * wear.y + 0.10 * patches.x;
    #if defined(SURFACE_paths) || defined(SURFACE_ground)
      // Path colours are the linear equivalents of COVERS in tiles.py.
      vec3 paint = diffuseColor.rgb;
      bool brick = distance(paint, vec3(0.296,0.159,0.114)) < 0.012;
      #ifdef SURFACE_paths
        vec2 loc = detailPos.xz + vec2(800.0,410.0);
        float code = 0.0;
        if (all(greaterThanEqual(loc,vec2(0.0))) && all(lessThan(loc,vec2(1024.0,768.0)))) {
          code = texelFetch(uCourses,ivec2(loc),0).r*255.0;
        }
        // Only mapped brick and generic paving stones (#b3ada3).
        bool hillBrick = code > 0.5 && (brick || distance(paint,vec3(0.451,0.418,0.366))<0.012);
        if (hillBrick) {
          float angle = (code-1.0)*3.14159265/254.0;
          vec2 axis = vec2(cos(angle),sin(angle));
          vec2 bond = vec2(dot(detailPos.xz,axis),dot(detailPos.xz,vec2(-axis.y,axis.x))) / vec2(0.206,0.103);
          vec2 w = max(fwidth(bond),vec2(0.0001));
          bond.x += 0.5 * mod(floor(bond.y),2.0);
          vec2 border = abs(fract(bond+0.5)-0.5);
          vec2 bed = smoothstep(vec2(0.002,0.004),w+vec2(0.023,0.046),border);
          float vis = 1.0 - smoothstep(0.14,0.65,max(w.x,w.y));
          vec3 id = textureLod(uGrain,(floor(bond)+0.5)/256.0,0.0).rgb - 0.5;
          vec3 clay = vec3(0.283,0.124,0.082)*(1.0+0.34*grit.r+0.16*patches.x+0.12*wear.y);
          clay *= 1.0 + vis*(id.r*0.52 + vec3(id.g*0.12,id.b*0.28,id.b*0.32));
          c = mix(clay,vec3(0.087,0.070,0.054),vis*(1.0-min(bed.x,bed.y)));
        } else
      #endif
      {
      bool slab = (paint.r > 0.43 && paint.g > 0.40 && paint.b > 0.35) || distance(paint,vec3(0.392,0.371,0.332)) < 0.012;
      #ifdef SURFACE_ground
        // Sidewalk is scored in slabs. A paved lot (yards.py) is old asphalt: patched, cracked and stained.
        slab = paint.r > 0.25;
        if (!slab) {
          vec3 broad = texture2D(uGrain, p / 41.0).rgb - 0.5;
          // Cracks run along one level of a slow field, and only where another says the surface is old.
          float seam = abs(texture2D(uGrain, p / 163.0).g - 0.5) + abs(grit.g) * 0.02;
          float crack = (1.0 - smoothstep(0.002, 0.007 + fwidth(seam), seam)) * (1.0 - smoothstep(0.03, 0.2, fwidth(p.x)))
            * smoothstep(0.02, 0.12, patches.y);
          vec3 slow = texture2D(uGrain, p / 219.0).rgb - 0.5;
          c *= 1.0 + 0.10 * broad.x + 0.42 * slow.x - 0.16 * smoothstep(0.16, 0.24, broad.z) - 0.36 * crack;
        }
      #endif
      if (slab || brick) {
        // Along the street beside it (paving.ts), or at an angle of its own where there is none.
        float lay = 0.33;
        ivec2 texel = ivec2(floor(detailPos.xz - uStreetCorner));
        if (all(greaterThanEqual(texel,ivec2(0))) && all(lessThan(texel,textureSize(uStreets,0)))) {
          float way = texelFetch(uStreets,texel,0).r * 255.0;
          if (way > 0.5) lay = (floor(way + 0.5) - 1.0) * 3.14159265 / 254.0;
        }
        vec2 grid = mat2(cos(lay),-sin(lay),sin(lay),cos(lay)) * p / (brick ? vec2(0.21,0.102) : vec2(1.52));
        vec2 w = max(fwidth(grid), vec2(0.0001));
        if (brick) grid.x += 0.5 * mod(floor(grid.y), 2.0);
        vec2 edge = abs(fract(grid + 0.5) - 0.5);
        vec2 joint = 1.0 - smoothstep(vec2(0.0), w + (brick ? 0.032 : 0.006), edge);
        float visible = 1.0 - smoothstep(0.09,0.40,max(w.x,w.y));
        float tone = texture2D(uGrain, (floor(grid)+0.5)/256.0, -8.0).r - 0.5;
        if (!brick) c *= 0.84;   // walked on and rained on: poured concrete is only as pale as its tag in the first year
        c *= 1.0 + visible * ((brick ? 0.42 : 0.16) * tone - (brick ? 0.46 : 0.34) * max(joint.x,joint.y));
      }
      }
    #endif
  #endif
  #if defined(SURFACE_roads) || defined(SURFACE_markings)
    // Metres in from the kerb; well under 0 where the street has no name and so is not in the map.
    float inside = (texture2D(uStreets, (detailPos.xz - uStreetCorner) / vec2(textureSize(uStreets, 0))).g * 255.0 - 128.0) / ${INSIDE}.0;
    float close = 1.0 - smoothstep(0.03, 0.25, fwidth(p.x) + fwidth(p.y));
  #endif
  #ifdef SURFACE_markings
    // Paint on a carriageway is worn by the traffic: thin all over, and through to the asphalt in places.
    if (inside > 0.0) {
      vec3 flake = texture2D(uGrain, p / 2.1).rgb - 0.5;
      float worn = smoothstep(0.02, 0.20, flake.r * 0.6 + flake.g * 0.35 + wear.x * 0.55 + patches.y * 0.4);
      c = mix(c, vec3(0.16, 0.148, 0.13), 0.16 + 0.62 * worn * close);
    }
  #endif
  #ifdef SURFACE_roads
    {
      vec3 broad = texture2D(uGrain, p / 41.0).rgb - 0.5;
      c *= 1.0 + 0.20 * broad.x;
      // Cracks filled with tar: along one level of a slow field, on the stretches another field makes old.
      float seam = abs(texture2D(uGrain, p / 211.0).b - 0.5) + abs(grit.g) * 0.012;
      float tar = (1.0 - smoothstep(0.003, 0.006 + fwidth(seam), seam)) * smoothstep(0.01, 0.10, patches.z);
      if (inside > -0.5) {
        // The joint between two passes of the paver, a lane's width in from the kerb, sealed here and there.
        float joint = abs(inside - 3.15 - 0.10 * wear.z);
        tar = max(tar, (1.0 - smoothstep(0.012, 0.03 + fwidth(inside), joint)) * smoothstep(-0.02, 0.08, wear.x));
        // Wheels polish two tracks to a lane; sand and leaf dust lie dark in the gutter.
        c *= 1.0 + 0.045 * cos((inside - 3.15) * 3.59) * smoothstep(2.2, 3.0, inside);
        c *= 1.0 - (0.34 + 0.5 * broad.y) * (1.0 - smoothstep(0.05, 0.62 + 0.8 * broad.z, inside));
      }
      c *= 1.0 - 0.32 * tar * close;
    }
    ${cobbles}
  #endif
  #ifdef SURFACE_barriers
    if (vCap > 0.0) {
      vec3 n = normalize(cross(dFdx(detailPos),dFdy(detailPos)));
      float along = abs(n.x) > abs(n.z) ? detailPos.z : detailPos.x;
      vec2 grid = vec2(along/0.73,(vCap-0.12)/0.255);
      vec2 w = max(fwidth(grid),vec2(0.0001));
      grid.x += 0.5 * mod(floor(grid.y),2.0);
      vec2 mortar = smoothstep(vec2(0.0),w+vec2(0.013,0.035),abs(fract(grid+0.5)-0.5));
      float block = textureLod(uGrain,(floor(grid)+0.5)/256.0,0.0).r;
      c *= vCap < 0.12 ? 1.14 : (0.78+0.32*block)*(0.55+0.45*min(mortar.x,mortar.y));
    }
  #endif
  diffuseColor.rgb = c;
`;

const foliage = /* glsl */ `
  vec3 clump = texture(uCanopy, detailPos / 21.7).rgb;
  vec3 leaf = texture(uCanopy, detailPos / 3.45).rgb;
  // Single leaves, for a crown a few metres off. Filtered to its mean, it is gone by the time a leaf is smaller than a pixel.
  vec3 single = texture(uCanopy, detailPos / 0.93).rgb - 0.5;
  float density = clump.r * 0.42 + leaf.g * 0.58 + single.r * 0.34;
  if (isLeaf > 0.5) {
    // A grazing ray passes through fewer leaves. Break up straight polygon
    // edges with larger gaps while keeping the interiors of crowns dense.
    float edge = 1.0 - smoothstep(0.04, 0.55, abs(dot(normalize(crownNormal), normalize(cameraPosition - detailPos))));
    if (density < 0.345 + edge * (0.19 + (clump.b - 0.5) * 0.29)) discard;
    #ifndef TREE_DEPTH
      float light = (clump.g - 0.5) * 1.24 + (leaf.r - 0.5) * 1.18 + single.g * 1.05;
      float glint = smoothstep(0.56,0.81,leaf.b)*smoothstep(0.29,0.64,clump.b);
      diffuseColor.rgb *= max(vec3(0.28),vec3(1.10,0.89,1.08) +
        light * vec3(1.15,0.84,0.56) + glint*vec3(1.25,0.64,0.24));
    #endif
  } else {
    #ifndef TREE_DEPTH
      vec2 bark = detailPos.xz + (clump.rg-0.5)*0.045 + detailPos.y*vec2(0.016,0.027);
      float furrow = texture2D(uGrain, bark / 5.3).b;
      float ridge = smoothstep(0.20,0.42,furrow);
      diffuseColor.rgb *= (0.57+0.44*ridge+0.32*leaf.r)*(0.81+0.41*clump.b);
    #endif
  }
`;

/**
 * No sheen on plants. The standard material reflects the whole sky from any surface seen edge on, as varnish does. Leaves and blades
 * do not lie in one plane, so on them it only bleached the rim of every crown and laid a blue film on the lawns.
 */
export function matte(shader: { fragmentShader: string }): void {
  shader.fragmentShader = shader.fragmentShader.replace('#include <lights_physical_fragment>', `
    #include <lights_physical_fragment>
    material.specularColor = material.specularColorBlended = vec3(0.0);
    material.specularF90 = 0.0;
  `);
}

const layers = new Set(['trees', 'ground', 'green', 'beds', 'paths', 'roads', 'curbs', 'markings', 'barriers']);

export function surface(material: MeshStandardMaterial | MeshDepthMaterial, layer: string): void {
  if (!layers.has(layer)) return;
  const trees = layer === 'trees';
  const streets = ['paths', 'ground', 'roads', 'markings'].includes(layer); // what paving.ts has something to say about
  const depth = material instanceof MeshDepthMaterial;
  const vary = 'varying vec3 detailPos; varying float isLeaf;\n' + (trees ? 'varying vec3 crownNormal;\n' : '')
    + (layer === 'barriers' ? 'varying float vCap;\n' : '');
  material.customProgramCacheKey = () => layer + (depth ? '-depth' : '-surface');
  material.onBeforeCompile = (shader) => {
    shader.uniforms.uGrain = { value: noiseMap };
    if (layer === 'paths') shader.uniforms.uCourses = { value: courseMap };
    if (streets) {
      shader.uniforms.uStreets = streetMap;
      shader.uniforms.uStreetCorner = streetCorner;
    }
    if (trees) shader.uniforms.uCanopy = { value: canopy };
    shader.uniforms.uSurfaceDetail = surfaceDetail;
    shader.vertexShader = vary + (layer === 'barriers' ? 'attribute float capDepth;\n' : '') + shader.vertexShader.replace('#include <begin_vertex>', `
      #include <begin_vertex>
      ${layer === 'barriers' ? 'vCap = capDepth;' : ''}
      detailPos = (modelMatrix * vec4(transformed,1.0)).xyz;
      ${trees ? 'crownNormal = mat3(modelMatrix) * normal;' : ''}
      isLeaf = 0.0;
      #ifdef USE_COLOR
        isLeaf = step(color.r * 1.04, color.g);
      #endif
    `);
    const hook = depth ? '#include <alphatest_fragment>' : '#include <color_fragment>';
    shader.fragmentShader = vary + `
      uniform sampler2D uGrain;
      ${layer === 'paths' ? 'uniform sampler2D uCourses;' : ''}
      ${streets ? 'uniform sampler2D uStreets; uniform vec2 uStreetCorner;' : ''}
      ${trees ? 'uniform highp sampler3D uCanopy;' : ''}
      uniform bool uSurfaceDetail;
      #define SURFACE_${layer}
      ${layer === 'green' || layer === 'beds' ? LAWN_TONE : ''}
      ${depth ? '#define TREE_DEPTH' : ''}
    ` + shader.fragmentShader.replace(hook, `${hook}
      if (uSurfaceDetail) {
        ${trees ? foliage : pavement}
      }
    `);
    if (!depth && ['trees', 'green', 'beds'].includes(layer)) matte(shader);
    if (trees && !depth) {
      shader.fragmentShader = shader.fragmentShader.replace('#include <emissivemap_fragment>', `
        #include <emissivemap_fragment>
        if (uSurfaceDetail) totalEmissiveRadiance += diffuseColor.rgb * isLeaf * 0.22;
      `);
    }
  };
}

// The sun sees the same holes as a walker. The material is shared across all loaded tiles.
export const treeDepth = new MeshDepthMaterial({ depthPacking: RGBADepthPacking, vertexColors: true });
surface(treeDepth, 'trees');
