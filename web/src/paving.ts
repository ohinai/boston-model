import { DataTexture, LinearFilter, RGFormat, Vector2, type Vector3 } from 'three';

/*
 * Where a spot lies in its street. The slabs of a sidewalk run along the street and square to it, dirt gathers in the gutter and
 * the seams of the asphalt follow the kerb, and the shader that draws them (surfaces.ts) knows only where on the ground it is.
 * So the streets round the walker are drawn into a small map, a metre to a texel. Red is the direction of the nearest street,
 * modulo a half turn (0 where none is near). Green is how far inside a carriageway the spot is, from the kerb: 128 at the kerb,
 * INSIDE more for every metre in, less outside.
 */

const SIDE = 256; // metres and texels: joints have faded from sight well inside half of this
const MOVED = 30; // metres the walker goes before the map is drawn again
const NEAR = 24; // metres from a street that its direction reaches
export const INSIDE = 16;

/** A street as the tile data lists it, in world metres (east, north). */
export interface Course {
  surface: string;
  width: number;
  path: [number, number][];
}

const data = new Uint8Array(SIDE * SIDE * 2);
const map = new DataTexture(data, SIDE, SIDE, RGFormat);
map.minFilter = map.magFilter = LinearFilter; // for the distance; the direction is read a texel at a time

/** What the shader reads: the map, and the scene position (x, z) of its first texel's corner. */
export const streetMap = { value: map };
export const streetCorner = { value: new Vector2(1e9, 1e9) };

/** Draw `streets` into `out`, two bytes a texel, a map whose corner is at the scene's (left, top). */
export function layCourses(out: Uint8Array, side: number, left: number, top: number, streets: Iterable<Course>): void {
  out.fill(0);
  const best = new Float32Array(side * side).fill(NEAR * NEAR);
  for (const { surface, width, path } of streets) {
    const half = surface === 'road' ? width / 2 : -Infinity;
    for (let k = 1; k < path.length; k++) {
      const [x, z] = [path[k - 1][0] - left, -path[k - 1][1] - top];
      const [dx, dz] = [path[k][0] - left - x, -path[k][1] - top - z];
      const square = dx * dx + dz * dz;
      if (square < 0.01) continue;
      const code = 1 + Math.round((((Math.atan2(dz, dx) + Math.PI) % Math.PI) * 254) / Math.PI);
      const i0 = Math.max(0, Math.floor(Math.min(x, x + dx) - NEAR));
      const i1 = Math.min(side - 1, Math.ceil(Math.max(x, x + dx) + NEAR));
      const j0 = Math.max(0, Math.floor(Math.min(z, z + dz) - NEAR));
      const j1 = Math.min(side - 1, Math.ceil(Math.max(z, z + dz) + NEAR));
      for (let j = j0; j <= j1; j++) {
        for (let i = i0; i <= i1; i++) {
          const [rx, rz] = [i + 0.5 - x, j + 0.5 - z];
          const t = Math.min(1, Math.max(0, (rx * dx + rz * dz) / square));
          const distance = (rx - t * dx) ** 2 + (rz - t * dz) ** 2;
          const at = j * side + i;
          if (distance < best[at]) {
            best[at] = distance;
            out[at * 2] = code;
          }
          // The deepest of the streets that cross here, so that no gutter runs through a junction.
          const inside = Math.min(255, Math.round(128 + INSIDE * (half - Math.sqrt(distance))));
          if (inside > out[at * 2 + 1]) out[at * 2 + 1] = inside;
        }
      }
    }
  }
}

/** Keeps the map round the walker. */
export class Courses {
  private stale = true;

  /** The streets that are loaded have changed. */
  changed(): void {
    this.stale = true;
  }

  update(focus: Vector3, streets: () => Iterable<Course>): void {
    const corner = streetCorner.value;
    const middle = SIDE / 2;
    if (!this.stale && Math.hypot(corner.x + middle - focus.x, corner.y + middle - focus.z) < MOVED) return;
    this.stale = false;
    corner.set(Math.round(focus.x) - middle, Math.round(focus.z) - middle);
    layCourses(data, SIDE, corner.x, corner.y, streets());
    map.needsUpdate = true;
  }
}
