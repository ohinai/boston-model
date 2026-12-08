import type { MeshStandardMaterial } from 'three';

/*
 * Water, drawn by one fragment shader patched into a MeshStandardMaterial (the pattern of facade.ts):
 * no textures, no extra passes. The mesh keeps the water's own colour from its vertices (olive ponds,
 * blue rivers). On top of that:
 *   - ripples: a few sine waves in world space (so tiles agree at their edges) tilt the normal, and
 *     drift slowly. They fade out with distance, so from the air the water is calm and smooth;
 *   - sky by angle (Fresnel): the view reflected off the surface picks up the sky's colour. Near the
 *     walker's feet little is reflected and the water shows its own colour; toward the far shore the
 *     reflection takes over.
 *   - a glitter path under the sun, tight and sparkling up close, broad and soft far away.
 *   - a pond (olive, where a river is blue) lies among trees, so what it mirrors at a low angle is its banks, not
 *     open sky: there the reflection is a dark green. Without it the lagoon came out as pale as the river.
 * Time is a uniform: tickWater(seconds) once a frame. Without a tick the water is at time zero.
 */

/** Tunables. */
const RIPPLE_SLOPE = 0.06; // largest slope of the ripples, close up (0.09 with long waves as strong as short ones read as a heavy swell)
const RIPPLE_FADE_NEAR = 40; // metres: ripples start to fade
const RIPPLE_FADE_FAR = 450; // metres: gone
const FRESNEL_F0 = 0.04;
const BODY_LIFT = 1.0; // the water's own colour is brightened (vertex colours are dark)
const REFLECT_STRENGTH = 0.9;
const GLITTER = 0.7;
const SUN = [-0.5857, 0.6157, 0.5272]; // main.ts: azimuth 228, elevation 38, as a three.js direction (x east, y up, z south)

const time = { value: 0 };

/** Moves the ripples. Call once a frame with the elapsed time in seconds. */
export function tickWater(seconds: number): void {
  time.value = seconds;
}

const WATER_VERTEX_HEAD = /* glsl */ `
  varying vec3 vWaterPos;
`;

const WATER_FRAGMENT = /* glsl */ `
  uniform float waterTime;
  varying vec3 vWaterPos;
  const vec3 W_SKY_HORIZON = vec3(0.558, 0.672, 0.775);
  const vec3 W_SKY_ZENITH = vec3(0.047, 0.181, 0.521);
  const vec3 W_SUN = vec3(${SUN[0]}, ${SUN[1]}, ${SUN[2]});
  const vec3 W_BANK = vec3(0.035, 0.075, 0.03); // trees on the far bank, mirrored

  // Slope (d height / dx, d height / dz) of the ripples at a world position. Eight short waves whose
  // directions are turned by slow noise from place to place, so no straight crest outlives a few metres.
  vec2 waterSlope(vec2 p, float t, float dist) {
    vec2 s = vec2(0.0);
    for (int i = 0; i < 8; i++) {
      float fi = float(i);
      float wl = 0.4 + 0.45 * fi + 0.07 * fi * fi;           // metres, 0.4 to 7
      float k = 6.2831853 / wl;
      float a = fi * 2.39996 + 0.2 * sin(t * 0.05 + fi); // fixed spread directions: a place-dependent angle would bunch the phase
      vec2 d = vec2(cos(a), sin(a));
      // phase warped by low-frequency noise: bends the crests
      float ph = dot(p, d) * k + t * (0.7 + 0.25 * fi) + fi * 1.7
               + 0.9 * sin(dot(p, vec2(-d.y, d.x)) * k * 0.3 + 1.9 * fi)
               + 1.7 * sin(dot(p, vec2(0.37 - 0.04 * fi, 0.23 + 0.05 * fi)) + fi * 2.1)
               + 1.2 * sin(dot(p, vec2(-0.19 + 0.05 * fi, 0.41 - 0.03 * fi)) + fi * 0.7);
      // a wave only a few pixels long would shimmer: fade it out by its size on screen
      float seen = smoothstep(0.008 * dist, 0.02 * dist, wl);
      float spot = 0.45 + 0.55 * sin(dot(p, vec2(0.23 + 0.04 * fi, -0.17 + 0.03 * fi)) + fi * 2.3 + t * 0.03); // patchy, so no wave runs everywhere
      // The short ripples carry the slope and the long waves are a faint slow swell: a sheltered river basin, not open sea.
      // (Weighted the other way, the 5 to 7 m waves rolled the whole surface in dark and pale bands.)
      float weight = 1.0 / (1.0 + 0.22 * wl);
      s += d * cos(ph) * seen * weight * max(spot, 0.0) * 1.5;
    }
    return s * 0.35;
  }
`;

export function water(material: MeshStandardMaterial): void {
  material.metalness = 0;
  material.roughness = 1.0; // no specular lobe from the lights: sun glitter is done below, from the ripples
  material.onBeforeCompile = (shader) => {
    shader.uniforms.waterTime = time;
    shader.vertexShader = shader.vertexShader
      .replace('void main() {', `${WATER_VERTEX_HEAD}\nvoid main() {`)
      .replace('#include <project_vertex>', '#include <project_vertex>\nvWaterPos = (modelMatrix * vec4(transformed, 1.0)).xyz;');
    shader.fragmentShader = shader.fragmentShader
      .replace('void main() {', `${WATER_FRAGMENT}\nvoid main() {`)
      // A lighter body colour: the vertex colours are dark and the light model alone leaves it near black.
      .replace(
        '#include <color_fragment>',
        `#include <color_fragment>
        diffuseColor.rgb = diffuseColor.rgb * ${BODY_LIFT.toFixed(2)};
        // How much of a pond this is: the pipeline colours ponds and lagoons olive (green over blue) and open water blue.
        float wPond = smoothstep(-0.02, 0.03, diffuseColor.g - diffuseColor.b);`,
      )
      .replace(
        '#include <normal_fragment_maps>',
        `#include <normal_fragment_maps>
        vec3 wToEye = cameraPosition - vWaterPos;
        float wDist = length(wToEye);
        vec3 wView = wToEye / wDist;
        float wFade = 1.0 - smoothstep(${RIPPLE_FADE_NEAR.toFixed(1)}, ${RIPPLE_FADE_FAR.toFixed(1)}, wDist);
        vec2 wSlope = vec2(0.0);
        if (wFade > 0.0) wSlope = waterSlope(vWaterPos.xz, waterTime, wDist / max(wView.y, 0.06)) * ${RIPPLE_SLOPE.toFixed(3)} * wFade;
        // flat water is horizontal; tilt its normal by the ripple slope (world space), then to view space
        vec3 wNormal = normalize(vec3(-wSlope.x, 1.0, -wSlope.y));
        normal = normalize((viewMatrix * vec4(wNormal, 0.0)).xyz);`,
      )
      .replace(
        '#include <emissivemap_fragment>',
        `#include <emissivemap_fragment>
        {
          float cosV = clamp(dot(wNormal, wView), 0.0, 1.0);
          float fres = ${FRESNEL_F0.toFixed(3)} + (1.0 - ${FRESNEL_F0.toFixed(3)}) * pow(1.0 - cosV, 5.0);
          vec3 wNormalG = normalize(vec3(-wSlope.x * 2.6, 1.0, -wSlope.y * 2.6)); // glitter reads steeper facets than the shading
          vec3 refl = reflect(-wView, wNormalG);
          refl.y = abs(refl.y);
          float up = clamp(refl.y, 0.0, 1.0);
          vec3 skyCol = mix(W_SKY_HORIZON, W_SKY_ZENITH, pow(up, 0.5));
          // A pond mirrors its tree-lined banks up to about 20 degrees above the horizon, and sky above that.
          skyCol = mix(skyCol, W_BANK, wPond * (1.0 - smoothstep(0.12, 0.36, up)));
          totalEmissiveRadiance += skyCol * fres * ${REFLECT_STRENGTH.toFixed(2)};
          // sun glitter: tight and sparkling near, a soft broad path far away
          float sd = max(dot(refl, W_SUN), 0.0);
          float broad = 1.0 - wFade;
          float glint = pow(sd, mix(300.0, 60.0, broad)) * mix(1.0, 0.4, broad);
          glint = min(glint, 1.0);
          totalEmissiveRadiance += vec3(1.0, 0.93, 0.78) * glint * ${GLITTER.toFixed(2)} * (0.25 + 0.75 * fres * 4.0) * (1.0 - 0.0 * glint);
        }`,
      );
  };
}
