import {
  BufferAttribute,
  type BufferGeometry,
  Float32BufferAttribute,
  Group,
  InstancedBufferAttribute,
  InstancedBufferGeometry,
  Mesh,
  MeshStandardMaterial,
  type Scene,
  Sphere,
  Vector3,
} from 'three';
import { LAWN_TONE, matte, noiseMap } from './surfaces.ts';

/*
 * Grass. A lawn in the tiles is a flat sheet of green, which is all it needs to be from across a park, but not at the feet of
 * someone standing on it. So round the walker the lawns, gardens and yards grow blades: tufts of five, on a jittered grid that is
 * fixed to the ground (they never move as the walker does), each in the colour of the lawn where it stands. They
 * shorten to nothing toward the edge of the circle, so none is seen to appear.
 *
 * It is made a square at a time from the triangles of the tile's `green` layer, and what is not mown or growing grass is told by
 * its colour (COVERS in pipeline/boston_pipeline/tiles.py): courts, artificial turf, bare dirt and playgrounds have none.
 */

const BLOCK = 8; // metres: a square of lawn made in one go; a whole number of them to a tile
const SPACING = 0.118; // metres between tufts
const SIDE = Math.round(BLOCK / SPACING);

/** How tall grass of a ground colour (linear) stands, in metres; 0 where none grows. */
export function grassHeight(r: number, g: number, b: number): number {
  if (g < r * 1.2 || g > r * 2.35 || g < b * 2.1) return 0; // dirt, paving; artificial turf; a painted court
  if (g < r * 1.47) return 0.24; // a meadow
  if (g < 0.175) return 0.11; // the floor of a wood, scrub
  if (g < r * 1.62) return 0.085; // a yard: not mown as often
  return 0.06;
}

/** A repeatable number from 0 to 1 for a point of the grid. */
function chance(i: number, j: number, salt: number): number {
  let h = Math.imul(i, 0x9e3779b1) ^ Math.imul(j, 0x85ebca6b) ^ Math.imul(salt, 0xc2b2ae35);
  h = Math.imul(h ^ (h >>> 15), 0x2c1b3c6d);
  h = Math.imul(h ^ (h >>> 12), 0x297a2d39);
  return ((h ^ (h >>> 15)) >>> 0) / 4294967296;
}

/**
 * The tufts of one square: [x, y, z, height] and [r, g, b, turn] for each, relative to the tile. `left` and `top` are the square's
 * corner (least x and least z) in the same metres.
 */
export function sow(lawn: BufferGeometry, left: number, top: number): { place: Float32Array; tint: Float32Array; count: number } {
  const p = lawn.getAttribute('position');
  const c = lawn.getAttribute('color');
  const index = lawn.getIndex();
  const place = new Float32Array(SIDE * SIDE * 4);
  const tint = new Float32Array(SIDE * SIDE * 4);
  const taken = new Uint8Array(SIDE * SIDE);
  const step = BLOCK / SIDE;
  let count = 0;
  for (let k = 0; k < (index?.count ?? p.count); k += 3) {
    const [a, b, d] = [0, 1, 2].map((n) => (index ? index.getX(k + n) : k + n));
    const [ax, az, bx, bz, dx, dz] = [p.getX(a) - left, p.getZ(a) - top, p.getX(b) - left, p.getZ(b) - top, p.getX(d) - left, p.getZ(d) - top];
    const [x0, x1] = [Math.min(ax, bx, dx), Math.max(ax, bx, dx)];
    const [z0, z1] = [Math.min(az, bz, dz), Math.max(az, bz, dz)];
    if (x1 <= 0 || z1 <= 0 || x0 >= BLOCK || z0 >= BLOCK) continue;
    const area = (bx - ax) * (dz - az) - (dx - ax) * (bz - az);
    if (Math.abs(area) < 1e-6) continue;
    const height = grassHeight(c.getX(a), c.getY(a), c.getZ(a));
    if (!height) continue;
    for (let j = Math.max(0, Math.floor(z0 / step)); j <= Math.min(SIDE - 1, Math.floor(z1 / step)); j++) {
      for (let i = Math.max(0, Math.floor(x0 / step)); i <= Math.min(SIDE - 1, Math.floor(x1 / step)); i++) {
        if (taken[j * SIDE + i]) continue;
        // The grid's own numbers, from the tile's corner: the same whichever triangle or square asks.
        const [gi, gj] = [Math.round(left / step) + i, Math.round(top / step) + j];
        const x = (i + chance(gi, gj, 1)) * step;
        const z = (j + chance(gi, gj, 2)) * step;
        const v = ((x - ax) * (dz - az) - (dx - ax) * (z - az)) / area;
        const w = ((bx - ax) * (z - az) - (x - ax) * (bz - az)) / area;
        const u = 1 - v - w;
        if (u < 0 || v < 0 || w < 0) continue;
        taken[j * SIDE + i] = 1;
        const mix = (attribute: typeof p, axis: number): number =>
          u * attribute.getComponent(a, axis) + v * attribute.getComponent(b, axis) + w * attribute.getComponent(d, axis);
        place.set([left + x, mix(p, 1), top + z, height * (0.6 + 0.75 * chance(gi, gj, 3))], count * 4);
        tint.set([mix(c, 0), mix(c, 1), mix(c, 2), chance(gi, gj, 4)], count * 4);
        count++;
      }
    }
  }
  return { place: place.slice(0, count * 4), tint: tint.slice(0, count * 4), count };
}

/** Five blades from one root, a triangle each: the shader places the corners, and only the tips' heights (y) are said here. */
function tuft(): { blade: BufferAttribute; index: number[] } {
  const xyz: number[] = [];
  for (let i = 0; i < 5; i++) xyz.push(0, 0, 0, 0, 0, 0, 0, 1 - 0.12 * i, 0);
  return { blade: new Float32BufferAttribute(xyz, 3), index: Array.from({ length: 15 }, (_, i) => i) };
}

const fade = { value: 20 };
let shared: MeshStandardMaterial | undefined;
function material(): MeshStandardMaterial {
  if (shared) return shared;
  shared = new MeshStandardMaterial({ roughness: 1, side: 2 });
  shared.onBeforeCompile = (shader) => {
    matte(shader);
    shader.uniforms.uGrain = { value: noiseMap };
    shader.uniforms.uReach = fade;
    shader.vertexShader = `
      attribute vec4 place;
      attribute vec4 tint;
      uniform sampler2D uGrain;
      uniform float uReach;
      varying vec3 vBlade;
      ${LAWN_TONE}
    ` + shader.vertexShader.replace('#include <begin_vertex>', `
        vec3 root = (modelMatrix * vec4(place.xyz, 1.0)).xyz;
        float off = distance(root, cameraPosition);
        float tall = place.w * (1.0 - smoothstep(uReach * 0.55, uReach, off));
        int corner = gl_VertexID % 3;       // two at the root, then the tip
        int number = gl_VertexID / 3;
        float turn = tint.w * 6.2831853;
        float angle = float(number) * 2.4 + turn;
        vec2 out2 = vec2(sin(angle), cos(angle));
        float wide = 0.0044 * (1.0 + off * 0.24);                       // a blade far off is drawn wider, or it falls between the samples
        vec2 flat2 = corner == 2 ? out2 * (0.028 + 0.35 * place.w * (0.5 + 0.28 * float(number)))
                                 : out2 * 0.028 + vec2(out2.y, -out2.x) * (corner == 0 ? -wide : wide);
        vec3 transformed = place.xyz + vec3(flat2.x, corner == 2 ? tall * position.y : -0.004, flat2.y);
        vec3 tone = lawnTone(textureLod(uGrain, root.xz / 385.0, 0.0).rgb - 0.5, textureLod(uGrain, root.xz / 67.0, 0.0).rgb - 0.5);
        float light = corner == 2 ? 1.26 : 0.74;
        vBlade = tint.rgb * tone * light * (0.80 + 0.40 * fract(tint.w * 7.0 + float(number) * 0.37));
        if (corner == 2) vBlade *= vec3(1.10, 1.02, 0.86);               // the tips are yellower
        if (tall < 0.004) transformed = vec3(0.0, -1000.0, 0.0);`);
    shader.fragmentShader = 'varying vec3 vBlade;\n' + shader.fragmentShader
      .replace('#include <color_fragment>', 'diffuseColor.rgb = vBlade;')
      // Both sides of a blade are lit as the lawn under it is.
      .replace('#include <normal_fragment_begin>', 'vec3 normal = normalize((viewMatrix * vec4(0.0, 1.0, 0.0, 0.0)).xyz); vec3 nonPerturbedNormal = normal; float faceDirection = 1.0;');
  };
  return shared;
}

/** A tile's lawn: the drawn `green` mesh, and where the tile's own origin stands in the scene. */
export interface Lawn {
  geometry: BufferGeometry;
  origin: Vector3;
}

/** The grass round the walker. */
export class Grass {
  readonly group = new Group();
  private readonly blocks = new Map<string, Mesh | null>(); // null: nothing grows there
  private readonly blade = tuft();

  constructor(scene: Scene) {
    this.group.name = 'grass';
    scene.add(this.group);
  }

  /**
   * Grow what has come within `reach` metres of `focus` (a scene position) and drop what has gone out of it. 0 drops everything.
   * `lawnAt` gives the lawn of the tile a scene position is in. One call grows one square, the nearest, so no frame waits
   * long; with `whole` it grows all of them (capture mode).
   */
  update(focus: Vector3, reach: number, lawnAt: (x: number, z: number) => Lawn | undefined, whole = false): void {
    fade.value = reach;
    const gap = (key: string): number => {
      const [i, j] = key.split('_').map(Number);
      const dx = Math.max(i * BLOCK - focus.x, 0, focus.x - (i + 1) * BLOCK);
      const dz = Math.max(j * BLOCK - focus.z, 0, focus.z - (j + 1) * BLOCK);
      return Math.hypot(dx, dz);
    };
    for (const [key, mesh] of this.blocks) {
      if (reach && gap(key) < reach + BLOCK) continue;
      this.remove(key, mesh);
    }
    if (!reach) return;
    const wanted: [number, string][] = [];
    const span = Math.ceil(reach / BLOCK);
    const [ci, cj] = [Math.floor(focus.x / BLOCK), Math.floor(focus.z / BLOCK)];
    for (let i = ci - span; i <= ci + span; i++) {
      for (let j = cj - span; j <= cj + span; j++) {
        const key = `${i}_${j}`;
        const distance = gap(key);
        if (distance < reach && !this.blocks.has(key)) wanted.push([distance, key]);
      }
    }
    wanted.sort((a, b) => a[0] - b[0]);
    let grown = 0;
    for (const [, key] of wanted) {
      const [i, j] = key.split('_').map(Number);
      const lawn = lawnAt((i + 0.5) * BLOCK, (j + 0.5) * BLOCK);
      if (!lawn) continue; // its tile is still on the way
      const mesh = this.grow(lawn, i * BLOCK - lawn.origin.x, j * BLOCK - lawn.origin.z);
      this.blocks.set(key, mesh);
      if (mesh && ++grown >= 2 && !whole) return;
    }
  }

  /** A tile has gone: so has the grass on it. `x` and `z` are its least corner in the scene and `size` its side. */
  drop(x: number, z: number, size: number): void {
    for (const [key, mesh] of this.blocks) {
      const [i, j] = key.split('_').map((n) => (Number(n) + 0.5) * BLOCK);
      if (i > x && i < x + size && j > z && j < z + size) this.remove(key, mesh);
    }
  }

  private remove(key: string, mesh: Mesh | null): void {
    if (mesh) {
      this.group.remove(mesh);
      mesh.geometry.dispose();
    }
    this.blocks.delete(key);
  }

  private grow(lawn: Lawn, left: number, top: number): Mesh | null {
    const { place, tint, count } = sow(lawn.geometry, left, top);
    if (!count) return null;
    const geometry = new InstancedBufferGeometry();
    geometry.setAttribute('position', this.blade.blade);
    geometry.setIndex(this.blade.index);
    geometry.setAttribute('place', new InstancedBufferAttribute(place, 4));
    geometry.setAttribute('tint', new InstancedBufferAttribute(tint, 4));
    geometry.instanceCount = count;
    // The renderer cannot tell how far instances reach, and a square behind the walker should cost nothing.
    let [low, high] = [Infinity, -Infinity];
    for (let k = 1; k < place.length; k += 4) [low, high] = [Math.min(low, place[k]), Math.max(high, place[k])];
    const middle = new Vector3(left + BLOCK / 2, (low + high) / 2, top + BLOCK / 2);
    geometry.boundingSphere = new Sphere(middle, BLOCK * Math.SQRT1_2 + (high - low) / 2 + 0.5);
    const mesh = new Mesh(geometry, material());
    mesh.position.copy(lawn.origin);
    mesh.receiveShadow = true;
    mesh.name = 'grass';
    this.group.add(mesh);
    mesh.updateMatrixWorld(true);
    return mesh;
  }
}
