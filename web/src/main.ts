import './style.css';
import {
  ACESFilmicToneMapping,
  BackSide,
  CircleGeometry,
  Color,
  DirectionalLight,
  FogExp2,
  HemisphereLight,
  MathUtils,
  Mesh,
  MeshStandardMaterial,
  PerspectiveCamera,
  PMREMGenerator,
  Scene,
  ShaderMaterial,
  SphereGeometry,
  Vector3,
  WebGLRenderer,
} from 'three';
import { runCapture } from './capture';
import { City } from './city';
import { Frame, deepDepthAvailable, rendererOptions } from './depth';
import { Geo } from './geo';
import { Notepad } from './notepad';
import { type NoteContext, buildCommit, siteUrl } from './notes';
import { Input, Player, isTyping } from './player';
import { AUTO, type Choice, FrameRate, Governor, LEVELS, type Level, chosen, remember } from './quality';
import { tickWater } from './water';
import { noiseMap, surfaceDetail } from './surfaces';

const HORIZON = new Color('#c5d6e4');
const ZENITH = new Color('#3d76bf');
const SUN_AZIMUTH = 228; // degrees clockwise from north: a mid-afternoon sun
const SUN_ELEVATION = 38;
const SHADOW_RANGE = 280; // metres around a walker that receive shadows
const SHADOW_RANGE_AERIAL = 900; // and around the point below a flyer
const SUN_DISTANCE = 2000;

function element<T extends HTMLElement>(id: string): T {
  return document.getElementById(id) as T;
}

// Capture mode (?capture=<url>) fixes the picture size itself, and takes its pictures at the best setting whatever a visitor chose.
const captureUrl = new URLSearchParams(window.location.search).get('capture');
// How much is drawn, as one setting (quality.ts): the picture's pixels and samples, the sun's shadows, how far the full tiles reach.
// The visitor's choice is a level, or `auto`: then a governor finds the level from the frame rate, starting at the best picture.
let choice: Choice = captureUrl ? 'best' : chosen();
let governor = choice === 'auto' ? new Governor() : undefined;
let level: Level = choice === 'auto' ? 'best' : choice;
surfaceDetail.value = level !== 'fast';

const canvas = element<HTMLCanvasElement>('view');
// The scene is drawn with a reversed floating-point depth buffer where the browser can (depth.ts): `frame` draws it.
const deep = deepDepthAvailable();
const renderer = new WebGLRenderer({ canvas, ...rendererOptions(deep), powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, LEVELS[level].pixelRatio));
renderer.toneMapping = ACESFilmicToneMapping;
renderer.toneMappingExposure = 0.9;
renderer.shadowMap.enabled = true;
// The sun stands still and nothing that casts a shadow moves, so the shadow map is not drawn again every frame: only when
// the shadow box has moved, a tile has come or gone, or the setting has changed (`updateShadows`). It is a second drawing
// of every caster in the box: from the air over Back Bay, 2.2 of the 3.0 million triangles of a frame.
renderer.shadowMap.autoUpdate = false;
const frame = new Frame(renderer, deep);
frame.setSamples(LEVELS[level].samples);
frame.contact = LEVELS[level].contact;

const scene = new Scene();
// Exponential-squared fog leaves a surface exp(-(d * density)^2) of its own colour at distance d: with the simplified model drawing the whole
// district out to 7 km, 0.00018 leaves 44% of a building's own colour at 5 km and 31% at 6 km, so the skyline stays readable;
// the earlier 0.00028 (14% at 5 km) was chosen when nothing was drawn past 1.8 km. `?fog=<density>` overrides it, for comparing.
const FOG_DENSITY = 0.00018;
const fogOverride = Number(new URLSearchParams(window.location.search).get('fog'));
scene.fog = new FogExp2(HORIZON, fogOverride > 0 ? fogOverride : FOG_DENSITY);
const NEAR = 0.2; // metres: the closest thing drawn when on foot
const camera = new PerspectiveCamera(70, 1, NEAR, 16000);

/**
 * Push the near plane out as the camera climbs. Depth precision is spent between the
 * near and far planes, and from high up with a 20 cm near plane it runs out: surfaces
 * a few tens of centimetres apart, such as water and the land plane under it, flicker
 * in stripes. Nothing is ever closer than a few metres to a camera that high.
 * Only for the canvas's own depth buffer: the floating-point one has precision to spare (depth.ts).
 */
function fitNearPlane(): void {
  if (frame.deep) return;
  const wanted = MathUtils.clamp(camera.position.y * 0.02, NEAR, 40);
  if (Math.abs(wanted - camera.near) > camera.near * 0.1) {
    camera.near = wanted;
    camera.updateProjectionMatrix();
  }
}

const azimuth = MathUtils.degToRad(SUN_AZIMUTH);
const elevation = MathUtils.degToRad(SUN_ELEVATION);
const sunDirection = new Vector3(
  Math.sin(azimuth) * Math.cos(elevation),
  Math.sin(elevation),
  -Math.cos(azimuth) * Math.cos(elevation),
);

function makeSky(): Mesh {
  const material = new ShaderMaterial({
    side: BackSide,
    depthWrite: false,
    fog: false,
    uniforms: { zenith: { value: ZENITH }, horizon: { value: HORIZON }, sun: { value: sunDirection },
      skyNoise: { value: noiseMap } },
    vertexShader: /* glsl */ `
      varying vec3 vDirection;
      void main() {
        vDirection = position;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }`,
    fragmentShader: /* glsl */ `
      uniform vec3 zenith;
      uniform vec3 horizon;
      uniform vec3 sun;
      uniform sampler2D skyNoise;
      varying vec3 vDirection;
      void main() {
        vec3 direction = normalize(vDirection);
        vec3 colour = mix(horizon, zenith, pow(clamp(direction.y, 0.0, 1.0), 0.5));
        float towardSun = max(dot(direction, sun), 0.0);
        vec2 p = direction.xz / max(direction.y, 0.04);
        float cloud = texture2D(skyNoise, p / 73.0).r * 0.50
                    + texture2D(skyNoise, p / 32.0).g * 0.30
                    + texture2D(skyNoise, p / 13.0).b * 0.14
                    + texture2D(skyNoise, p / 5.0).a * 0.06;
        colour = mix(colour, vec3(1.3,1.32,1.33),
                     smoothstep(0.48,0.79,cloud) * smoothstep(0.06,0.32,direction.y) * 0.68);
        colour += vec3(1.0, 0.92, 0.78) * (pow(towardSun, 600.0) * 4.0 + pow(towardSun, 10.0) * 0.1);
        gl_FragColor = vec4(colour, 1.0);
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
      }`,
  });
  const sky = new Mesh(new SphereGeometry(1, 32, 16), material);
  sky.frustumCulled = false;
  return sky;
}

const sky = makeSky();
sky.scale.setScalar(14000);
sky.renderOrder = -1;
scene.add(sky);

// The same sky, small, rendered once into a reflection map for glass and water.
const reflectionScene = new Scene();
const reflectionSky = makeSky();
reflectionSky.scale.setScalar(50);
reflectionScene.add(reflectionSky);
scene.environment = new PMREMGenerator(renderer).fromScene(reflectionScene, 0, 0.1, 200).texture;
scene.environmentIntensity = 0.55;

scene.add(new HemisphereLight('#e2ebf8', '#9a9488', 1.5));
const sun = new DirectionalLight('#fff0dc', 3.0);
sun.castShadow = LEVELS[level].shadowMap > 0;
sun.shadow.mapSize.setScalar(LEVELS[level].shadowMap || LEVELS.best.shadowMap);
// Shadow casters are drawn back-face-only, and nothing lit by the sun is a back
// face, so no depth bias is needed; any bias would leak light under walls.
sun.shadow.bias = 0;
sun.shadow.normalBias = 0.02;
scene.add(sun, sun.target);
const shadowCentre = new Vector3(Infinity, 0, 0);
const shadowFocus = new Vector3();
let shadowRange = 0;
let shadowsStale = true; // something that casts a shadow has come or gone since the shadow map was drawn
// The shadow map's own axes on the ground: across and up the picture the sun's camera takes (it looks along the sun's rays, world up on top).
const shadowAcross = new Vector3(0, 1, 0).cross(sunDirection).normalize();
const shadowUp = new Vector3().crossVectors(sunDirection, shadowAcross);

/** Keep the shadow box on the ground around the player, wider when seen from the air, and have the shadow map drawn again when it is out of date. */
function updateShadows(position: Vector3): void {
  const range = position.y > 60 ? SHADOW_RANGE_AERIAL : SHADOW_RANGE;
  shadowFocus.set(position.x, 0, position.z);
  // Re-centre only now and then, so shadow edges do not swim.
  if (range === shadowRange && shadowCentre.distanceTo(shadowFocus) < range * 0.1) {
    if (shadowsStale) renderer.shadowMap.needsUpdate = true;
    shadowsStale = false;
    return;
  }
  renderer.shadowMap.needsUpdate = true;
  shadowsStale = false;
  if (range !== shadowRange) {
    shadowRange = range;
    const lens = sun.shadow.camera;
    lens.left = lens.bottom = -range;
    lens.right = lens.top = range;
    lens.near = SUN_DISTANCE - range * 1.2 - 250;
    lens.far = SUN_DISTANCE + range * 1.2;
    lens.updateProjectionMatrix();
  }
  shadowCentre.copy(shadowFocus);
  // Move the box by whole texels of the shadow map. Moved by a fraction of one, every shadow edge is cut along different
  // texels and the whole picture's shadows twitch each time the box follows the walker.
  const texel = (2 * range) / sun.shadow.mapSize.x;
  const across = shadowCentre.dot(shadowAcross);
  const up = shadowCentre.dot(shadowUp);
  shadowCentre
    .addScaledVector(shadowAcross, Math.round(across / texel) * texel - across)
    .addScaledVector(shadowUp, Math.round(up / texel) * texel - up);
  sun.target.position.copy(shadowCentre);
  sun.position.copy(shadowCentre).addScaledVector(sunDirection, SUN_DISTANCE);
}

// Featureless land out to the horizon, just below the lowest built surface.
const beyond = new Mesh(new CircleGeometry(15000, 48), new MeshStandardMaterial({ color: '#8c9086', roughness: 1 }));
beyond.rotation.x = -Math.PI / 2;
beyond.position.y = -3; // well under the water surface, so the two never fight for the same pixels
scene.add(beyond);

function resize(): void {
  if (captureUrl) return;
  renderer.setSize(window.innerWidth, window.innerHeight, false);
  frame.resize();
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
}
window.addEventListener('resize', resize);
resize();

/** Draw at another level from now on (quality.ts): the picture and the shadows. How far the tiles reach is the city's (`City.setReach`). */
function setLevel(next: Level): void {
  level = next;
  surfaceDetail.value = next !== 'fast';
  frame.contact = LEVELS[next].contact;
  const quality = LEVELS[next];
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, quality.pixelRatio));
  resize(); // the picture takes the new size
  frame.setSamples(quality.samples);
  sun.castShadow = quality.shadowMap > 0;
  if (quality.shadowMap > 0 && sun.shadow.mapSize.x !== quality.shadowMap) {
    sun.shadow.mapSize.setScalar(quality.shadowMap);
    sun.shadow.map?.dispose(); // made again at the new size the next time it is drawn
    sun.shadow.map = null;
  }
  shadowCentre.set(Infinity, 0, 0); // the box is placed afresh (it moves by texels) and the map drawn again
}

let noticeTimer = 0;
function notice(text: string): void {
  const box = element('notice');
  box.textContent = text;
  box.hidden = false;
  window.clearTimeout(noticeTimer);
  noticeTimer = window.setTimeout(() => (box.hidden = true), 2600);
}

interface View {
  lat: number;
  lon: number;
  heading: number;
  altitude: number;
  pitch: number;
}

/** A shared location: #lat,lon,heading[,altitude,pitch]. */
function readHash(): View | null {
  const parts = window.location.hash.slice(1).split(',').map(Number);
  if (parts.length < 2 || !Number.isFinite(parts[0]) || !Number.isFinite(parts[1])) return null;
  const [lat, lon, heading = 0, altitude = 0, pitch = 0] = parts;
  return { lat, lon, heading: heading || 0, altitude: altitude || 0, pitch: pitch || 0 };
}

async function boot(): Promise<void> {
  const query = new URLSearchParams(window.location.search);
  const tilesetUrl = new URL(query.get('tileset') ?? 'tiles/tileset.json', document.baseURI);
  const city = await City.open(tilesetUrl, scene);
  city.onChange = () => (shadowsStale = true);
  city.setReach(LEVELS[level].tileRadius);
  city.grassReach = LEVELS[level].grass;
  const geo = new Geo(city.frame);
  const player = new Player(city);
  if (captureUrl) {
    await runCapture(
      {
        renderer,
        scene,
        camera,
        sky,
        city,
        player,
        geo,
        resize: (width, height, fov) => {
          renderer.setPixelRatio(1);
          renderer.setSize(width, height, false);
          frame.resize();
          camera.aspect = width / height;
          camera.fov = fov;
          camera.updateProjectionMatrix();
        },
        fitNearPlane,
        draw: () => frame.draw(scene, camera),
        updateShadows,
        resetShadows: () => shadowCentre.set(Infinity, 0, 0),
      },
      captureUrl,
    );
    return;
  }
  const input = new Input(canvas);
  player.onRescue = () => notice('Splash. Back on dry land.');
  if (import.meta.env.DEV) Object.assign(window, { debug: { city, player, scene, renderer, camera, frame } });

  const modeButton = element<HTMLButtonElement>('mode');
  function setFlying(flying: boolean): void {
    player.flying = flying;
    modeButton.textContent = flying ? 'Fly' : 'Walk';
  }
  function go(view: View): void {
    const [x, y] = geo.toLocal(view.lon, view.lat);
    setFlying(view.altitude > 2);
    player.teleport(x, y, view.heading, view.altitude, view.pitch);
    shadowCentre.set(Infinity, 0, 0);
  }

  const places = element<HTMLSelectElement>('places');
  places.add(new Option('Jump to…', ''));
  city.places.forEach((place, index) => places.add(new Option(`${index + 1}  ${place.name}`, String(index))));
  function visit(index: number): void {
    const place = city.places[index];
    if (!place) return;
    go({ ...place, altitude: 0, pitch: 0 });
    notice(place.name);
  }
  places.addEventListener('change', () => {
    if (places.value) visit(Number(places.value));
    places.value = '';
    places.blur();
  });
  modeButton.addEventListener('click', () => {
    setFlying(!player.flying);
    modeButton.blur();
  });

  const qualities = element<HTMLSelectElement>('quality');
  qualities.add(new Option(AUTO.label, 'auto'));
  for (const [key, quality] of Object.entries(LEVELS)) qualities.add(new Option(quality.label, key));
  qualities.value = choice;
  /** Draw at a level from now on: the picture, the shadows and how far the full tiles reach. */
  function useLevel(next: Level): void {
    setLevel(next);
    city.setReach(LEVELS[next].tileRadius, player.position);
    city.grassReach = LEVELS[next].grass;
  }
  qualities.addEventListener('change', () => {
    choice = qualities.value as Choice;
    governor = choice === 'auto' ? new Governor() : undefined;
    useLevel(choice === 'auto' ? 'best' : choice);
    remember(choice);
    notice(choice === 'auto' ? AUTO.says : LEVELS[choice].says);
    qualities.blur();
  });
  /** `auto`: a reading of the frame rate, taken while nothing was loading, may move the level (the menu stays on Automatic). */
  function automatic(framesPerSecond: number, now: number): void {
    const step = governor?.feed(framesPerSecond, now);
    if (!step) return;
    useLevel(step.level);
    notice(
      step.why === 'slow'
        ? `Frames were slow: drawing at ${LEVELS[step.level].label} now. The menu beside ${modeButton.textContent} changes it.`
        : `${LEVELS[step.tried ?? step.level].label} was no faster: back to ${LEVELS[step.level].label}`,
    );
  }
  if (import.meta.env.DEV) Object.assign((window as unknown as { debug: object }).debug, { automatic, quality: () => ({ choice, level }) });

  const start = city.places[0];
  go(readHash() ?? (start ? { ...start, altitude: 0, pitch: 0 } : { lat: 42.3587, lon: -71.063, heading: 0, altitude: 0, pitch: 0 }));

  const lookDirection = new Vector3();
  const round = (value: number, digits: number): number => Number(value.toFixed(digits));
  const notepad = new Notepad({
    scene,
    notice,
    // Everything a person or a tool needs to find the spot again and see what the author saw.
    capture: () => {
      const x = player.position.x;
      const y = -player.position.z;
      const z = player.position.y;
      const [lon, lat] = geo.toLonLat(x, y);
      const { street, park, nearby } = city.describe(x, y);
      player.applyTo(camera);
      camera.updateMatrixWorld();
      const hit = city.pick(camera.position, camera.getWorldDirection(lookDirection));
      let lookingAt: NoteContext['looking_at'];
      if (hit) {
        const [hitLon, hitLat] = geo.toLonLat(hit.point.x, -hit.point.z);
        lookingAt = {
          lat: round(hitLat, 7),
          lon: round(hitLon, 7),
          x: round(hit.point.x, 2),
          y: round(-hit.point.z, 2),
          z: round(hit.point.y, 2),
          distance: round(hit.distance, 2),
          layer: hit.layer,
          building: hit.building && {
            id: hit.building.id,
            part_of: hit.building.part_of,
            name: hit.building.name,
            height: hit.building.height,
            height_source: hit.building.height_source,
          },
          object: hit.object && {
            id: hit.object.id,
            kind: hit.object.kind,
            name: hit.object.name,
            species: hit.object.species,
          },
        };
      }
      const altitude = player.flying ? z.toFixed(0) : '0';
      const view = [lat.toFixed(6), lon.toFixed(6), player.heading.toFixed(0), altitude, player.pitch.toFixed(0)];
      return {
        standing: {
          lat: round(lat, 7),
          lon: round(lon, 7),
          x: round(x, 2),
          y: round(y, 2),
          z: round(z, 2),
          heading: round(player.heading, 1),
          pitch: round(player.pitch, 1),
          flying: player.flying,
        },
        looking_at: lookingAt,
        tile: city.tileIndex(x, y),
        street,
        park,
        near: nearby,
        link: `${siteUrl()}#${view.join(',')}`,
        data: city.sourceDate,
        build: buildCommit,
      };
    },
    go: ({ standing }) =>
      go({
        lat: standing.lat,
        lon: standing.lon,
        heading: standing.heading,
        altitude: standing.flying ? standing.z : 0,
        pitch: standing.pitch,
      }),
    releaseInput: () => {
      input.release();
      if (document.pointerLockElement) document.exitPointerLock();
    },
  });

  // Pasting or editing a location link moves the player without a reload.
  window.addEventListener('hashchange', () => {
    const view = readHash();
    if (view) go(view);
  });

  let started = false;
  const enter = element<HTMLButtonElement>('enter');
  const lockPointer = (): void => {
    // Not every embedding allows pointer lock; dragging and arrow keys still work.
    void Promise.resolve(canvas.requestPointerLock()).catch(() => undefined);
  };
  enter.addEventListener('click', () => {
    started = true;
    element('start').hidden = true;
    element('where').hidden = false;
    lockPointer();
  });
  canvas.addEventListener('click', () => {
    if (started && !input.locked) lockPointer();
  });
  document.addEventListener('pointerlockchange', () => (element('crosshair').hidden = !input.locked));
  window.addEventListener('keydown', (event) => {
    if (!started || event.repeat || isTyping(event.target)) return;
    if (event.code === 'KeyN') {
      event.preventDefault(); // or the N would be typed into the note
      notepad.open();
    } else if (event.code === 'KeyF') {
      setFlying(!player.flying);
      notice(player.flying ? 'Flying: Space rises, C sinks, Shift is fast' : 'Walking');
    } else if (/^Digit[1-9]$/.test(event.code)) {
      visit(Number(event.code.slice(5)) - 1);
    }
  });

  const date = city.sourceDate ? new Date(city.sourceDate).toLocaleDateString(undefined, { dateStyle: 'medium' }) : '';
  const credit = document.createElement('a');
  credit.href = 'https://www.openstreetmap.org/copyright';
  credit.target = '_blank';
  credit.rel = 'noopener';
  credit.textContent = 'OpenStreetMap contributors';
  // The tileset's own credit names every source the area uses beyond OpenStreetMap (today: the Town of Brookline, the City of Boston,
  // the USGS lidar survey).
  const others = [
    ...(city.attribution.includes('Town of Brookline') ? ['Town of Brookline'] : []),
    ...(city.attribution.includes('City of Boston') ? ['City of Boston'] : []),
    ...(city.attribution.includes('USGS 3D Elevation Program') ? ['USGS 3D Elevation Program'] : []),
    ...(city.attribution.includes('NAIP') ? ['USGS NAIP'] : []),
  ].map((name) => `, ${name}`).join('');
  element('attribution').append('Map data © ', credit, others, date ? `, ${date}` : '');

  const rate = new FrameRate();
  const fps = element('fps');
  // Whether a tile was on its way at any time during the reading in progress: such a reading has the frames that were held
  // up while the tile was made into scene objects, and is not shown to `auto`.
  let loadingSeen = true;
  const count = (value: number): string =>
    value >= 1e6 ? `${(value / 1e6).toFixed(1)} million` : (Math.round(value / 1000) * 1000).toLocaleString('en-US');

  let last = performance.now();
  let slowTick = 0;
  let hashTick = 0;
  function tick(now: number): void {
    const dt = Math.min((now - last) / 1000, 0.1);
    last = now;
    if (started) player.update(dt, input);
    else input.takeLook();
    player.applyTo(camera);
    tickWater(now / 1000);
    fitNearPlane();
    sky.position.copy(camera.position);

    updateShadows(player.position);

    if (now - slowTick > 200) {
      slowTick = now;
      city.update(player.position);
      const x = player.position.x;
      const y = -player.position.z;
      const [lon, lat] = geo.toLonLat(x, y);
      element('coords').textContent = `${lat.toFixed(5)}, ${lon.toFixed(5)}`;
      const { street, park, nearby } = city.describe(x, y);
      element('street').textContent = street ?? park ?? city.name;
      // The park is on the second line only when the first line is showing a street.
      element('nearby').textContent = [street ? park : undefined, nearby && `near ${nearby}`].filter(Boolean).join(' · ');
      notepad.update(player.position);

      if (!started) {
        const { ready, wanted } = city.progress(player.position);
        const walkable = city.groundReady(player.position) && ready > 0;
        element('area').textContent =
          ready < wanted ? `${city.name} · loading ${ready} of ${wanted} tiles` : `${city.name} · open data, walkable`;
        enter.disabled = !walkable;
        enter.textContent = walkable ? 'Start walking' : 'Loading…';
      }
      if (started && now - hashTick > 1000) {
        hashTick = now;
        let hash = `#${lat.toFixed(5)},${lon.toFixed(5)},${player.heading.toFixed(0)}`;
        if (player.flying) hash += `,${player.position.y.toFixed(0)},${player.pitch.toFixed(0)}`;
        if (hash !== window.location.hash) window.history.replaceState(null, '', hash);
      }
    }
    if (city.busy) loadingSeen = true;
    frame.draw(scene, camera);
    const reading = rate.tick(now);
    if (reading) {
      if (!loadingSeen) automatic(reading.fps, now);
      loadingSeen = city.busy;
      fps.textContent = `${reading.fps.toFixed(0)} fps`;
      const { triangles, calls } = renderer.info.render; // of the frame just drawn (with the shadow map, when that was drawn too)
      const samples = frame.sampleCount;
      fps.title =
        `${reading.ms.toFixed(1)} ms a frame, the slowest ${reading.slowest.toFixed(0)} ms. ` +
        `${count(triangles)} triangles in ${calls} draws, ${canvas.width} x ${canvas.height} pixels` +
        (samples ? `, ${samples} samples each` : '') +
        `. Setting: ${choice === 'auto' ? `${AUTO.label}, now ${LEVELS[level].label}` : LEVELS[level].label}.`;
    }
    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
}

boot().catch((error: unknown) => {
  console.error(error);
  element('area').textContent =
    `Could not load the city: ${error instanceof Error ? error.message : String(error)}. ` +
    'Build tiles first with the pipeline (see the README).';
});
