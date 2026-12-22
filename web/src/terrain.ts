import { Float32BufferAttribute, type BufferGeometry, type Vector3 } from 'three';
import grid from '../../measured/relief.json' with { type: 'json' };
import type { BuildingInfo, ObjectInfo } from './city';

// Scene axes run east and south. Choose a low local datum beside Charles Street.
// Taper the perimeter over 160 m and leave the Public Garden lagoon and its
// bridge on the old plane. The two grids meet without a vertical step.
const datum = 2.5;
const { west, north, step, heights } = grid;
const cols = heights[0].length - 1;
const rows = heights.length - 1;
const relief = heights.map((row, j) => row.map((height, i) => {
  const margin = Math.min(i, cols - i, j, rows - j);
  const x = west + step*i, z = north + step*j;
  const garden = Math.max(x + 460, 360 - z);
  const weight = Math.min(1, margin / 8, Math.max(0, garden / 100));
  // Use the surveyed levels at the rink and the Soldiers and Sailors Monument
  // for their whole platforms, including the grid vertices around each edge.
  if (x >= -240 && x <= -160 && z >= 260 && z <= 320) height = 8.9;
  if (x >= -300 && x <= -260 && z >= 340 && z <= 380) height = 12.4;
  return weight * Math.max(0, height - datum);
}));

// Each square is split along the NW-SE diagonal. Use exactly the same planes
// for arrivals, object anchors and the mesh used for rendering and collision.
export function groundRise(x: number, z: number): number {
  const u = (x - west) / step, v = (z - north) / step;
  if (u <= 0 || v <= 0 || u >= cols || v >= rows) return 0;
  const i = Math.floor(u), j = Math.floor(v);
  const a = u - i, b = v - j;
  return relief[j][i] * (1 - Math.max(a, b)) + relief[j+1][i+1] * Math.min(a, b)
    + (a > b ? relief[j][i+1] * (a-b) : relief[j+1][i] * (b-a));
}

const surfaces = new Set(['green', 'paths', 'ground', 'roads', 'markings', 'curbs', 'beds', 'rail', 'lod_land']);
const anchored = new Set(['trees', 'monuments', 'figures', 'furniture']);

// Long triangles (particularly on paths) can cross the entire hill. Cut them
// at grid lines and diagonals before lifting them, interpolating vertex colours.
function drape(g: BufferGeometry, origin: Vector3, far: boolean): void {
  const pos = g.getAttribute('position'), color = g.getAttribute('color');
  const cap = g.getAttribute('capDepth'), ids = g.getAttribute('_feature_id_0');
  const positions: number[] = [], colours: number[] = [], indices: number[] = [];
  const points: number[][] = [];
  for (let i = 0; i < pos.count; i++) {
    const p = [pos.getX(i) + origin.x, pos.getY(i), pos.getZ(i) + origin.z];
    if (color) p.push(color.getX(i), color.getY(i), color.getZ(i));
    if (color?.itemSize === 4) p.push(color.getW(i));
    if (cap) p.push(cap.getX(i),ids.getX(i));
    points.push(p);
  }

  // Clip a convex polygon successively in the three grid directions.
  function split(poly: number[], axis: number): void {
    for (; axis < 3; ++axis) {
      const values = poly.map(k => {
        const p = points[k];
        const u = (p[0] - west) / step, v = (p[2] - north) / step;
        return axis === 0 ? u : axis === 1 ? v : u - v;
      });
      const first = Math.floor(Math.min(...values) + 1e-7) + 1;
      const last = Math.ceil(Math.max(...values) - 1e-7) - 1;
      if (first > last) continue;
      const cut = Math.floor((first + last) / 2);
      const low: number[] = [], high: number[] = [];
      for (let k = 0; k < poly.length; k++) {
        const next = (k + 1) % poly.length;
        const a = values[k] - cut, b = values[next] - cut;
        if (a <= 0) low.push(poly[k]);
        if (a >= 0) high.push(poly[k]);
        if (a * b < 0) {
          const end = points[poly[next]];
          const t = a / (a - b);
          const id = points.push(points[poly[k]].map((n, i) => n + (end[i] - n) * t)) - 1;
          low.push(id);
          high.push(id);
        }
      }
      split(low, axis);
      split(high, axis);
      return;
    }
    for (let i = 2; i < poly.length; i++) indices.push(poly[0], poly[i-1], poly[i]);
  }

  const index = g.getIndex();
  for (let k = 0; k < (index?.count ?? pos.count); k += 3) {
    const triangle = [k, k+1, k+2].map(n => index ? index.getX(n) : n);
    const pts = triangle.map(id => points[id]);
    if ((cap && pts[0].at(-2) === 0) || (far && pts.some(p => p[1] !== 0)) || pts.every(p => p[0] <= west) || pts.every(p => p[0] >= west + cols * step)
      || pts.every(p => p[2] <= north) || pts.every(p => p[2] >= north + rows * step)) {
      indices.push(...triangle);
    } else split(triangle, 0);
  }
  for (const p of points) {
    positions.push(p[0] - origin.x, p[1] + groundRise(p[0], p[2]), p[2] - origin.z);
    if (color) colours.push(p[3], p[4], p[5]);
    if (color?.itemSize === 4) colours.push(p[6]);
  }
  g.setIndex(indices);
  g.setAttribute('position', new Float32BufferAttribute(positions, 3));
  if (color) g.setAttribute('color', new Float32BufferAttribute(colours, color.itemSize));
  if (cap) {
    g.setAttribute('capDepth',new Float32BufferAttribute(points.map(p => p.at(-2)!),1));
    g.setAttribute('_feature_id_0',new Float32BufferAttribute(points.map(p => p.at(-1)!),1));
  }
  g.deleteAttribute('normal');
  g.computeVertexNormals();
}

// Extrude just the exposed lower edges. Moving the original foot vertices
// would stretch the window and brick coordinates diagonally on a slope.
function foundations(g: BufferGeometry, origin: Vector3, rises: number[]): void {
  const pos = g.getAttribute('position'), ids = g.getAttribute('_feature_id_0');
  const index = g.index;
  if (!index) return;
  const extra: number[] = [], source: number[] = [], levels: number[] = [];
  const count = pos.count;
  for (let k = 0; k < index.count; k += 3) {
    for (let j = 0; j < 3; j++) {
      const a = index.getX(k+j), b = index.getX(k+(j+1)%3);
      const rise = rises[ids.getX(a)] ?? 0;
      if (pos.getY(a) > rise + 0.05 || pos.getY(b) > rise + 0.05) continue;
      const ax = pos.getX(a)+origin.x, az = pos.getZ(a)+origin.z;
      const bx = pos.getX(b)+origin.x, bz = pos.getZ(b)+origin.z;
      const samples = Math.max(1, Math.ceil(Math.hypot(ax-bx, az-bz)/5));
      let low = Infinity;
      for (let n = 0; n <= samples; n++) {
        low = Math.min(low, groundRise(ax+(bx-ax)*n/samples, az+(bz-az)*n/samples));
      }
      if (low >= rise && (rise === 0 || low > rise + 0.2)) continue;
      const start = count + source.length;
      source.push(b,a,a,b);
      levels.push(pos.getY(b),pos.getY(a),low-0.45,low-0.45);
      extra.push(start,start+1,start+2, start,start+2,start+3);
    }
  }
  if (!extra.length) return;
  for (const [name, attr] of Object.entries(g.attributes)) {
    const width = attr.itemSize;
    const values = new Float32Array((count + source.length)*width);
    for (let i = 0; i < count; i++) {
      for (let d = 0; d < width; d++) values[i*width+d] = attr.getComponent(i,d);
    }
    source.forEach((id,i) => {
      const offset = (count+i)*width;
      if (name === 'uv') {
        const start = source[i-i%4];
        values[offset] = Math.hypot(pos.getX(id)-pos.getX(start),pos.getZ(id)-pos.getZ(start));
        values[offset+1] = -256 - (pos.getY(id)-levels[i]);
        return;
      }
      for (let d = 0; d < width; d++) values[offset+d] = values[id*width+d];
      if (name === 'position') values[offset+1] = levels[i];
      if (name === 'color') for (let d = 0; d < 3; d++) values[offset+d] *= 0.67;
    });
    g.setAttribute(name, new Float32BufferAttribute(values,width));
  }
  g.setIndex(Array.from(index.array).concat(extra));
}

// All parts of one model, including the trim fitted to it, share a datum.
// The State House uses its front lawn (fixes/beacon-hill/state-house.toml).
export function buildingRises(buildings: BuildingInfo[]) {
  const anchors = new Map<string, number>();
  return buildings.map(b => {
    const key = b.part_of ?? b.model ?? b.id;
    if (!anchors.has(key)) anchors.set(key, key === 'w29718019' ? 30.3 - datum : groundRise(b.pos[0], -b.pos[1]));
    return anchors.get(key)!;
  });
}

export function fitTerrain(g: BufferGeometry, layer: string, origin: Vector3, size: number,
  objects?: ObjectInfo[], buildings?: BuildingInfo[]): void {
  if (origin.x + size <= west || origin.x >= west + cols * step ||
      origin.z <= north || origin.z - size >= north + rows * step) return;
  if (surfaces.has(layer)) {
    drape(g, origin, layer === 'lod_land');
  } else if (layer === 'building_walls' || layer === 'building_roofs') {
    const ids = g.getAttribute('_feature_id_0'), pos = g.getAttribute('position');
    if (!ids || !buildings) return;
    const rises = buildingRises(buildings);
    for (let i = 0; i < pos.count; i++) {
      pos.setY(i, pos.getY(i) + (rises[ids.getX(i)] ?? 0));
    }
    if (layer === 'building_walls') foundations(g, origin, rises);
  } else if (['lod_trees','water','lod_water','barriers','bridges'].includes(layer)) {
    const pos = g.getAttribute('position');
    if (layer === 'barriers' && objects && g.hasAttribute('_feature_id_0')) {
      const ids = g.getAttribute('_feature_id_0');
      const tops = new Map<number,number>();
      for (let i = 0; i < pos.count; i++) {
        const id = ids.getX(i);
        if (objects[id]?.kind === 'retaining_wall') tops.set(id,Math.max(tops.get(id) ?? 0,pos.getY(i)));
      }
      const depth = new Float32Array(pos.count);
      for (let i = 0; i < pos.count; i++) {
        const top = tops.get(ids.getX(i));
        if (top) depth[i] = top - pos.getY(i) + 0.001;
      }
      g.setAttribute('capDepth',new Float32BufferAttribute(depth,1));
      if (tops.size) {
        // A long retaining wall must meet every fold of the surveyed street.
        drape(g,origin,false);
        g.computeBoundingBox();
        g.computeBoundingSphere();
        return;
      }
    }
    for (let i = 0; i < pos.count; i++) {
      pos.setY(i, pos.getY(i) + groundRise(origin.x + pos.getX(i), origin.z + pos.getZ(i)));
    }
  } else if (anchored.has(layer) && objects && g.hasAttribute('_feature_id_0')) {
    const ids = g.getAttribute('_feature_id_0'), pos = g.getAttribute('position');
    const rises = objects.map(o => groundRise(o.pos[0], -o.pos[1]));
    for (let i = 0; i < pos.count; i++) pos.setY(i, pos.getY(i) + (rises[ids.getX(i)] ?? 0));
  } else return;
  g.computeBoundingBox();
  g.computeBoundingSphere();
}
