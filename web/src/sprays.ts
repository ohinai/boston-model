import {
  BufferGeometry, CanvasTexture, DoubleSide, Float32BufferAttribute, Mesh,
  MeshStandardMaterial, Vector3, BufferAttribute,
} from 'three';
import type { ObjectInfo } from './city';
import { matte } from './surfaces.ts';

// The pipeline's young broadleaf mesh has one small crown and a slender
// trunk. Join the top ring of that trunk to points inside the actual crown.
export function branchSaplings(g: BufferGeometry, trees: ObjectInfo[]) {
  const p = g.getAttribute('position'), ids = g.getAttribute('_feature_id_0');
  const c = g.getAttribute('color');
  if (!g.index || !p || !ids || !c) return;
  const groups = trees.map(t => t.kind==='tree' && t.trunk && t.trunk<0.08 && (t.height ?? 0)>2.5
    ? {wood:[] as number[], leaves:[] as number[]} : undefined);
  for (let i=0;i<p.count;i++) {
    const group = groups[ids.getX(i)];
    if (group) (c.getY(i)>c.getX(i)*1.04 ? group.leaves : group.wood).push(i);
  }
  const xyz: number[] = [], source: number[] = [], faces: number[] = [];
  const up = new Vector3(0,1,0);
  function limb(a: Vector3,b: Vector3,r: number,s: number,wood: number) {
    const axis = b.clone().sub(a).normalize();
    const u = axis.clone().cross(up).normalize(), v = axis.clone().cross(u);
    if (!u.lengthSq()) return;
    const base = p.count+source.length;
    const directions = [u,v,u.clone().negate(),v.clone().negate()];
    for (let i=0;i<4;i++) {
      const dir = directions[i];
      for (const vertex of [a.clone().addScaledVector(dir,r),b.clone().addScaledVector(dir,s)]) {
        xyz.push(vertex.x,vertex.y,vertex.z);
        source.push(wood);
      }
      const k = base+i*2, next = base+(i+1)%4*2;
      faces.push(k,next,k+1,next,next+1,k+1);
    }
  }
  for (const group of groups) {
    if (!group || group.leaves.length!==12 || !group.wood.length) continue;
    const {wood,leaves} = group;
    const top = Math.max(...wood.map(i=>p.getY(i)));
    const ring = wood.filter(i=>top-p.getY(i)<0.01);
    if (ring.length<3) continue;
    const at = (i: number) => new Vector3().fromBufferAttribute(p,i);
    const root = ring.reduce((sum,i)=>sum.add(at(i)),new Vector3()).divideScalar(ring.length);
    const radius = root.distanceTo(at(ring[0]));
    const centre = leaves.reduce((sum,i)=>sum.add(at(i)),new Vector3()).divideScalar(leaves.length);
    if (centre.y<=top || !radius) continue;
    const lower = wood.filter(i=>top-p.getY(i)>0.01);
    if (!lower.length) continue;
    const neck = Math.max(...lower.map(i=>p.getY(i)));
    const collar = lower.filter(i=>neck-p.getY(i)<0.01);
    const anchor = collar.reduce((sum,i)=>sum.add(at(i)),new Vector3()).divideScalar(collar.length);
    const tips = leaves.map(at).filter(q=>q.y>centre.y).sort((a,b)=>b.y-a.y);
    for (const [j,q] of tips.entries()) {
      const start = root.clone().lerp(anchor,0.08+(j%3)*0.085);
      const end = q.clone().lerp(centre,0.18);
      const elbow = start.clone().lerp(end,0.44);
      elbow.y -= (end.y-start.y)*0.16;
      elbow.x += 0.09*Math.sin(q.z*11);
      limb(start,elbow,radius*0.62,radius*0.38,ring[0]);
      limb(elbow,end,radius*0.4,radius*0.1,ring[0]);
    }
  }
  if (!faces.length) return;
  // Copy the bark color and picking ID in their original packed formats.
  for (const [key,attr] of Object.entries(g.attributes)) {
    if (!(attr instanceof BufferAttribute)) continue;
    const n = attr.itemSize, data = attr.array;
    const extended = new (data.constructor as new (size:number)=>typeof data)(data.length+source.length*n);
    extended.set(data);
    if (key==='position') extended.set(xyz,data.length);
    else source.forEach((i,k)=>extended.set(data.subarray(i*n,i*n+n),data.length+k*n));
    g.setAttribute(key,new BufferAttribute(extended,n,attr.normalized));
  }
  g.setIndex(Array.from(g.index.array).concat(faces));
}

// Draw one twig with alternating side shoots. The trunk and crown still come
// from the measured tree. Only its fine outer branching uses this cutout.
function twig(): CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = 512;
  const ctx = canvas.getContext('2d')!;
  ctx.scale(2,2);
  ctx.lineCap = 'round';
  function line(x: number, y: number, u: number, v: number, width: number) {
    ctx.strokeStyle = '#a28168';
    ctx.lineWidth = width;
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(u, v);
    ctx.stroke();
  }
  line(128, 256, 113, 130, 3.1);
  line(113, 130, 142, 25, 1.7);
  for (let i = 0; i < 12; i++) {
    const y = 233 - i * 17;
    const stem = y>130 ? 113+(y-130)*15/126 : 113+(130-y)*29/105;
    const dx = (i%2 ? -1 : 1) * (62 + 27 * Math.sin(i * 1.74)) * Math.min(1,y/100);
    const dy = -Math.min(y - 25, 60+28*Math.cos(i*3.8));
    line(stem, y, stem+dx, y+dy, 1.6);
    for (let j = 0; j < 10; j++) {
      const side = j%2 ? -1 : 1;
      const angle = Math.atan2(dy, dx) + side * (0.68 + 0.41 * Math.sin(j*21+i));
      const length = 20 + 8 * Math.cos(17*i + j*2);
      const x = stem + dx * (j+1)/10, v = y + dy * (j+1)/10;
      ctx.save();
      ctx.translate(x,v);
      ctx.rotate(angle);
      ctx.fillStyle = ['#fffde5','#e6eddc','#ffffde','#c9d6bf'][(i*3+j)%4];
      ctx.beginPath();
      ctx.moveTo(0,0);
      ctx.quadraticCurveTo(length*0.28,-length*0.54,length,0);
      ctx.quadraticCurveTo(length*0.4,length*0.67,0,0);
      ctx.fill();
      ctx.restore();
    }
  }
  return new CanvasTexture(canvas);
}

let material: MeshStandardMaterial | undefined;
function leaves(): MeshStandardMaterial {
  if (!material) {
    material = new MeshStandardMaterial({
      map: twig(), side: DoubleSide, alphaTest: 0.32, vertexColors: true, roughness: 1,
    });
    material.onBeforeCompile = shader => {
      matte(shader);
      // Both sides receive light from the surrounding crown, independent
      // of the orientation of the cutout.
      shader.fragmentShader = shader.fragmentShader.replace('#include <normal_fragment_begin>', `
        #include <normal_fragment_begin>
        normal *= faceDirection;
      `).replace('#include <emissivemap_fragment>', `
        #include <emissivemap_fragment>
        totalEmissiveRadiance += diffuseColor.rgb * 0.32;
      `).replace('#include <alphatest_fragment>', `
        diffuseColor.a *= 1.0 - smoothstep(22.0, 47.0, length(vViewPosition));
        #include <alphatest_fragment>
      `);
    };
  }
  return material;
}

// Scatter by surface area, with a seed per triangle so a moving camera never
// rearranges the branches. Each quad grows out of a crown along its normal.
export function makeSprays(g: BufferGeometry, eye: Vector3): Mesh {
  const p = g.getAttribute('position'), c = g.getAttribute('color'), index = g.index;
  const vertices: number[] = [], colours: number[] = [], uv: number[] = [], indices: number[] = [], normals: number[] = [];
  const a = new Vector3(), b = new Vector3(), d = new Vector3(), normal = new Vector3();
  const root = new Vector3(), side = new Vector3(), tip = new Vector3(), shoot = new Vector3();
  let seed = 0;
  function random() {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 4294967296;
  }
  for (let k = 0; k < (index?.count ?? p.count); k += 3) {
    const i = index ? index.getX(k) : k;
    if (c.getY(i) <= c.getX(i)*1.04 || a.fromBufferAttribute(p,i).distanceToSquared(eye) > 66**2) continue;
    b.fromBufferAttribute(p, index ? index.getX(k+1) : k+1).sub(a);
    d.fromBufferAttribute(p, index ? index.getX(k+2) : k+2).sub(a);
    normal.crossVectors(b,d);
    seed = Math.imul(k+1, 0x9e3779b1);
    const count = Math.min(12, Math.floor(normal.length() * 1.65 + random()));
    if (!count) continue;
    normal.normalize();
    for (let j = 0; j < count; j++) {
      const u = Math.sqrt(random()), v = random();
      root.copy(a).addScaledVector(b,u*(1-v)).addScaledVector(d,u*v);
      const length = 0.43 + random()*0.46;
      // Neighbouring shoots grow together in tufts of different lengths.
      const tuft = Math.sin(root.x*3.7+root.z*2.1)*Math.cos(root.y*3.1-root.z*2.3);
      // Out of the crown, leaning any way and a little upward. The card stands square to its shoot and is about as long as it is
      // wide, whichever way it leans: one that is squashed smears the twig drawn on it into straws.
      shoot.set(random()-0.5,random()-0.5,random()-0.5).multiplyScalar(1.7).addScaledVector(normal,0.75);
      shoot.y += 0.12;
      shoot.normalize();
      side.set(random()-0.5,random()-0.5,random()-0.5).cross(shoot).normalize();
      root.addScaledVector(normal,-0.19);
      tip.copy(root).addScaledVector(shoot,length*(1.02+0.2*tuft));
      side.multiplyScalar(length*(0.46+random()*0.16));
      const base = vertices.length / 3;
      for (const point of [root,tip]) {
        vertices.push(point.x-side.x,point.y-side.y,point.z-side.z,
                      point.x+side.x,point.y+side.y,point.z+side.z);
      }
      uv.push(0,0,1,0,0,1,1,1);
      indices.push(base,base+1,base+2,base+1,base+3,base+2);
      const light = 0.94 + 0.44*random();
      for (let n = 0; n < 4; n++) {
        const shade = light*(n<2 ? 0.58 : 1.22);
        colours.push(c.getX(i)*shade*1.21,c.getY(i)*shade,c.getZ(i)*shade*1.16);
        normals.push(normal.x,normal.y+0.42,normal.z);
      }
    }
  }
  const geo = new BufferGeometry();
  geo.setAttribute('position', new Float32BufferAttribute(vertices,3));
  geo.setAttribute('color', new Float32BufferAttribute(colours,3));
  geo.setAttribute('uv', new Float32BufferAttribute(uv,2));
  geo.setIndex(indices);
  geo.setAttribute('normal', new Float32BufferAttribute(normals,3));
  const mesh = new Mesh(geo, leaves());
  mesh.receiveShadow = true;
  mesh.raycast = () => {}; // pick the inventory tree behind the fine detail
  return mesh;
}
