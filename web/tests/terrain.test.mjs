// Run with node --test tests/terrain.test.mjs (Node 24).
import test from 'node:test';
import assert from 'node:assert/strict';
import { BufferGeometry, Float32BufferAttribute, Vector3 } from 'three';
import { fitTerrain, groundRise } from '../src/terrain.ts';

function close(actual, expected) {
  assert.ok(Math.abs(actual - expected) < 1e-4, `${actual} vs ${expected}`);
}

test('both sides of the tile boundary follow the same ground, including long path triangles', () => {
  for (const x of [-512, -256]) {
    const origin = new Vector3(x, 0, 512);
    const mesh = new BufferGeometry();
    mesh.setAttribute('position', new Float32BufferAttribute([
      0,0,-212, 0,0,-82, 256,0,-212, 256,0,-82,
    ], 3));
    mesh.setIndex([0,1,2, 1,3,2]);
    fitTerrain(mesh, 'paths', origin, 256);
    const vertices = mesh.getAttribute('position');
    const vertex = i => new Vector3().fromBufferAttribute(vertices, mesh.index.getX(i)).add(origin);
    let area = 0;
    for (let i = 0; i < mesh.index.count; i += 3) {
      const a = vertex(i), b = vertex(i+1), c = vertex(i+2);
      const centre = a.clone().add(b).add(c).divideScalar(3);
      close(centre.y, groundRise(centre.x, centre.z));
      area += b.sub(a).cross(c.sub(a)).y / 2;
    }
    close(area, 256 * 130);
    assert.ok(mesh.boundingBox.max.y > 3);
  }
});

test('the platform is level, the perimeter is flat and trees stay upright', () => {
  close(groundRise(-280, 357), 9.9);
  close(groundRise(-278, 355), 9.9);
  for (const [x,z] of [[-760,361],[420,361],[-270,-480],[-270,900]]) close(groundRise(x,z), 0);
  const tree = new BufferGeometry();
  tree.setAttribute('position', new Float32BufferAttribute([232,0,-155, 242,10,-150], 3));
  tree.setAttribute('_feature_id_0', new Float32BufferAttribute([0,0], 1));
  fitTerrain(tree, 'trees', new Vector3(-512,0,512), 256, [{pos:[-280,-357]}]);
  close(tree.getAttribute('position').getY(0), 9.9);
  close(tree.getAttribute('position').getY(1), 19.9);
});

test('the Common rises towards Beacon Street, Acorn Street slopes and both ponds stay level', () => {
  assert.ok(groundRise(-100, 135) > groundRise(-100, 500) + 12);
  assert.ok(groundRise(-450, 100) > groundRise(-540, 130) + 3);
  for (const [x,z] of [[-232,267],[-179,302],[-204,285]]) close(groundRise(x,z), 6.4);
  for (const [x,z] of [[-525,410],[-500,560],[-550,620]]) close(groundRise(x,z), 0);
});

test('a sloping street leaves the roof level and both ends of the wall below grade', () => {
  const walls = new BufferGeometry();
  walls.setAttribute('position', new Float32BufferAttribute([10,0,-145, 55,0,-145, 10,18,-145, 55,18,-145],3));
  walls.setAttribute('_feature_id_0', new Float32BufferAttribute([0,0,0,0],1));
  walls.setIndex([0,1,2, 1,3,2]);
  fitTerrain(walls,'building_walls',new Vector3(-512,0,256),256,[],[{id:'a',pos:[-480,-111]}]);
  const p = walls.getAttribute('position');
  close(p.getY(2), p.getY(3));
  close(p.getY(0),p.getY(1));
  assert.equal(p.count, 8);
  for (const i of [6,7]) assert.ok(p.getY(i) < groundRise(p.getX(i)-512,111));
});
