import {
  BufferGeometry, Color, Float32BufferAttribute, Mesh, MeshStandardMaterial, type Vector3,
} from 'three';
import data from '../../measured/frontages.json' with { type: 'json' };
import type { BuildingInfo, ObjectInfo } from './city';
import { buildingRises, groundRise } from './terrain.ts';

type Entry = { at: number[]; source: string; space?: number; yard?: number; /** An apartment house: a wide door under a canopy. */ large?: boolean };
/** The front doors of a tile's buildings, by building id: the shape `measured/frontages.json` has for Beacon Hill. */
export type Fronts = Record<string, Entry[]>;
type Flight = (typeof data.stairs)[number];
const entries: Record<string, Entry[]> = data.entries;
const material = new MeshStandardMaterial({ vertexColors: true, flatShading: true, roughness: 0.82 });
// Each sash has its own plane. Draw the narrow meeting rail and glazing bars
// on it so that their cost is independent of the number of panes.
material.onBeforeCompile = shader => {
  shader.vertexShader = 'attribute vec3 sash; varying vec3 vSash;\n' +
    shader.vertexShader.replace('#include <begin_vertex>', '#include <begin_vertex>\nvSash = sash;');
  shader.fragmentShader = 'varying vec3 vSash;\n' + shader.fragmentShader.replace('#include <color_fragment>', `
    #include <color_fragment>
    float glazing = 0.0;
    if (vSash.z < -1.5) {
      vec2 p = vSash.xy;
      float t = p.y*30.0;
      float slat = mix(0.60+0.85*fract(t),1.0,smoothstep(0.28,0.85,fwidth(t)));
      bool stile = min(p.x,1.0-p.x)<0.10 || min(p.y,1.0-p.y)<0.035 || abs(p.y-0.5)<0.024;
      diffuseColor.rgb *= stile ? 1.28 : slat;
    } else if (vSash.z > 0.0) {
      vec2 p = vSash.xy;
      vec2 w = max(fwidth(p),vec2(0.0001));
      vec2 d = min(p,1.0-p);
      bool basement = vSash.z > 1.5;
      vec2 inset = basement ? vec2(0.07,0.12) : vec2(0.095,0.052);
      vec2 frame = smoothstep(inset-w*0.5,inset+w*0.5,d);
      vec2 bars = smoothstep(vec2(0.008,0.012), vec2(0.016,0.023)+w*0.5,abs(p-0.5));
      float muntin = basement ? smoothstep(0.01,0.025+w.x,abs(abs(p.x-0.5)-0.21)) : 1.0;
      glazing = frame.x*frame.y*bars.x*muntin*(basement ? 1.0 : bars.y);
      vec3 glass = mix(vec3(0.022,0.032,0.043),vec3(0.108,0.16,0.225),p.y);
      diffuseColor.rgb = mix(diffuseColor.rgb, glass*(basement ? 0.38 : 1.0),glazing);
    }
  `).replace('#include <roughnessmap_fragment>', '#include <roughnessmap_fragment>\nroughnessFactor = mix(roughnessFactor,0.21,glazing);')
    .replace('#include <emissivemap_fragment>', `
      #include <emissivemap_fragment>
      if (abs(vSash.z+1.0)<0.1) {
        vec2 d = (vSash.xy-0.5)*vec2(2.8,1.7);
        totalEmissiveRadiance += vec3(1.0,0.65,0.24)*(0.36+2.3*exp(-6.0*dot(d,d)));
      }
    `);
};
const iron = 0x242524, granite = 0x938a80, edge = 0xbcb1a0;
const paint = [0x283f39,0x642c27,0x202832,0x3e291e,0x252929];
const colours = new Map<number,Color>();

// Tile-local batches. Each frame looks out from a wall, with x along the
// frontage, y up and depth towards the pavement. Posts and rails are solids.
class Batch {
  xyz: number[] = [];
  rgb: number[] = [];
  index: number[] = [];
  ids: number[] = [];
  panes: number[] = [];
  ramp: number[] = [];
  rampIndex: number[] = [];
  x = 0; z = 0; nx = 0; nz = 0; id = 0;
  origin: Vector3;
  constructor(origin: Vector3) { this.origin = origin; }

  frame(x: number, z: number, nx: number, nz: number, id: number) {
    this.x = x - this.origin.x;
    this.z = z - this.origin.z;
    this.nx = nx;
    this.nz = nz;
    this.id = id;
  }

  point(dest: number[], x: number, y: number, depth: number) {
    dest.push(this.x + x*this.nz + depth*this.nx, y, this.z - x*this.nx + depth*this.nz);
  }

  box(x: number, y: number, d: number, w: number, h: number, depth: number, colour: number,
      rise = 0, taper = 0, crossRise = 0, shutter = false) {
    if (!colours.has(colour)) colours.set(colour, new Color(colour));
    const c = colours.get(colour)!;
    const base = this.ids.length;
    for (const k of [-0.5,0.5]) for (const j of [-0.5,0.5]) for (const i of [-0.5,0.5]) {
      this.point(this.xyz,x+i*(w-(k+0.5)*taper),y+j*h+k*rise+i*crossRise,d+k*depth);
      this.rgb.push(c.r,c.g,c.b);
      this.panes.push(i+0.5,j+0.5,shutter ? -2 : 0);
      this.ids.push(this.id);
    }
    for (const i of [0,2,1, 1,2,3, 4,5,6, 5,7,6, 0,4,2, 2,4,6, 1,3,5, 3,7,5,
                     2,6,3, 3,6,7, 0,1,4, 1,5,4]) this.index.push(base+i);
  }

  // Closed rings in the local horizontal plane, for turned ironwork and foliage.
  ring(x: number,y: number,d: number,r: number,top: number,h: number,c: number,n=8,glass=false) {
    const colour = new Color(c);
    for (let i=0;i<n;i++) {
      const k = this.ids.length;
      for (const v of [0,1]) for (const u of [0,1]) {
        const a = (i+u)*Math.PI*2/n, radius = v ? top : r;
        this.point(this.xyz,x+radius*Math.sin(a),y+v*h,d+radius*Math.cos(a));
        this.rgb.push(colour.r,colour.g,colour.b);
        this.panes.push(u,v,glass ? -1 : 0);
        this.ids.push(this.id);
      }
      if (r>0) this.index.push(k,k+1,k+2);
      if (top>0) this.index.push(k+1,k+3,k+2);
    }
  }

  pane(left: number, near: number, right: number, far: number, y: number, h: number, tint: number, basement = false) {
    const base = this.ids.length, c = new Color(tint);
    for (const v of [0,1]) for (const u of [0,1]) {
      this.point(this.xyz,u ? right : left,y+v*h,u ? far : near);
      this.rgb.push(c.r,c.g,c.b);
      this.ids.push(this.id);
      this.panes.push(u,v,basement ? 2 : 1);
    }
    this.index.push(base,base+1,base+2,base+1,base+3,base+2);
  }

  // The collision surface follows the tread noses. A capsule can climb it
  // without catching on the vertical face of every riser.
  walk(width: number, from: number, to: number, top: number, bottom: number) {
    const i = this.ramp.length/3;
    for (const x of [-width/2,width/2]) {
      this.point(this.ramp,x,top,from);
      this.point(this.ramp,x,bottom,to);
    }
    this.rampIndex.push(i,i+1,i+2,i+2,i+1,i+3);
  }

  guard(x: number, from: number, to: number, top: number, bottom: number) {
    const i = this.ramp.length/3;
    for (const h of [0,0.92]) {
      this.point(this.ramp,x,top+h,from);
      this.point(this.ramp,x,bottom+h,to);
    }
    this.rampIndex.push(i,i+1,i+2,i+2,i+1,i+3);
  }

  finish() {
    const geometry = new BufferGeometry();
    geometry.setAttribute('position',new Float32BufferAttribute(this.xyz,3));
    geometry.setAttribute('color',new Float32BufferAttribute(this.rgb,3));
    geometry.setAttribute('sash',new Float32BufferAttribute(this.panes,3));
    geometry.setAttribute('_feature_id_0',new Float32BufferAttribute(this.ids,1));
    geometry.setIndex(this.index);
    const mesh = new Mesh(geometry,material);
    mesh.name = 'entrances';
    mesh.castShadow = mesh.receiveShadow = true;
    const ramp = new BufferGeometry();
    ramp.setAttribute('position',new Float32BufferAttribute(this.ramp,3));
    ramp.setIndex(this.rampIndex);
    return { mesh, ramp };
  }
}

function flight(b: Batch, width: number, landing: number, run: number, count: number,
                top: number, bottom: number, rail: boolean, centre = false) {
  const tread = run/count, rise = (top-bottom)/count;
  if (landing > 0) {
    const height = top-bottom+0.28;
    b.box(0,top-height/2,landing/2,width,height,landing,granite);
    b.box(0,top-0.035,landing/2,width+0.06,0.07,landing,edge);
    b.walk(width,0,landing,top,top);
  }
  for (let j = 0; j < count; j++) {
    const y = top-j*rise, depth = landing+(j+0.5)*tread;
    const h = landing ? y-bottom+0.25 : 0.48;
    b.box(0,y-h/2-0.005,depth,width,h,tread,granite);
    b.box(0,y-0.027,depth+0.012,width+0.025,0.054,tread+0.024,edge);
  }
  b.walk(width,landing,landing+run,top,bottom);
  if (!rail) return;
  const side = width/2-0.065;
  for (const x of centre ? [-side,0,side] : [-side,side]) {
    b.guard(x,landing,landing+run,top,bottom);
    if (landing) b.guard(x,0,landing,top,top);
    const n = Math.ceil(run/0.16);
    for (let k = 0; k <= n; k++) {
      const end = !k || k === n, size = end ? 0.055 : 0.021;
      const y = top + (bottom-top)*k/n;
      b.box(x,y+0.41,landing+run*k/n,size,1.0,size,iron);
      if (end) b.box(x,y+0.94,landing+run*k/n,0.081,0.055,0.081,iron);
    }
    for (const h of [0.24,0.89]) {
      b.box(x,(top+bottom)/2+h,landing+run/2,0.05,0.05,run+0.025,iron,bottom-top);
      if (landing) b.box(x,top+h,landing/2,0.05,0.05,landing,iron);
    }
    for (let d = 0.12; d < landing-0.06; d += 0.16) b.box(x,top+0.44,d,0.025,0.89,0.025,iron);
  }
}

function door(b: Batch, y: number, seed: number) {
  const wood = paint[seed % paint.length], trim = seed%3 ? 0xe0d7c3 : 0xb6a48d;
  // Deep jamb shadows, panel mouldings, a brass knob and a divided transom.
  b.box(0,y+1.38,0.03,1.62,2.76,0.10,0x231e19);
  b.box(0,y+1.11,0.09,1.05,2.22,0.065,wood);
  for (const s of [-1,1]) {
    b.box(s*0.66,y+1.33,0.135,0.23,2.66,0.25,trim);
    b.box(s*0.66,y+1.32,0.267,0.12,2.27,0.028,0xb7ab99);
    for (const h of [0.1,2.55]) b.box(s*0.66,y+h,0.16,0.30,0.19,0.31,trim);
    for (const [h,height] of [[0.52,0.73],[1.38,0.76],[1.99,0.24]]) {
      b.box(s*0.248,y+h,0.126,0.39,height,0.025,0x171716);
      b.box(s*0.248,y+h,0.141,0.336,height-0.06,0.033,wood);
    }
  }
  b.box(0.436,y+1.02,0.179,0.068,0.13,0.083,0xd6a850);
  b.box(0,y+2.406,0.11,1.06,0.32,0.045,0x4b5b61);
  for (const x of [-0.27,0,0.27]) b.box(x,y+2.41,0.145,0.025,0.33,0.04,trim);
  b.box(0,y+2.22,0.165,1.16,0.085,0.19,trim);
  b.box(0,y+2.69,0.17,1.72,0.18,0.34,trim);
  b.box(0,y+2.81,0.21,1.86,0.085,0.44,edge);
  b.box(0,y+0.02,0.15,1.48,0.055,0.32,edge);
}

type Face = {
  x: number; z: number; nx: number; nz: number; id: number; distance: number; bay: number;
  left: number; right: number; height: number; floors: number; pitch: number;
  upper: [number,number][];
};

function cornice(b: Batch, f: Face, roof: number, trim: number) {
  const w = f.right-f.left-0.06, x = (f.left+f.right)/2;
  b.box(x,roof-0.36,0.068,w,0.35,0.17,trim);
  b.box(x,roof-0.54,0.12,w,0.065,0.26,edge);
  b.box(x,roof-0.17,0.16,w,0.13,0.34,trim);
  b.box(x,roof-0.07,0.205,w,0.07,0.42,0x584f45);
  const bays = Math.max(2,Math.round(w/1.05));
  for (let i=0;i<=bays;i++) {
    const centre = f.left+0.14+(w-0.22)*i/bays;
    b.box(centre,roof-0.37,0.22,0.13,0.28,0.17,trim);
    b.box(centre,roof-0.29,0.29,0.17,0.105,0.13,edge);
  }
}

// A canted oriel projects above the sidewalk. Its three sashes occupy
// separate planes, backed by a solid tapered skirt and capped at each floor.
function oriel(b: Batch, x: number, base: number, storey: number, floors: number, width: number, trim: number) {
  const half = width/2, flat = half*0.54, depth = 0.66;
  const band = (y: number, h: number, lip: number, colour: number) =>
    b.box(x,y,depth/2,width+lip*2,h,depth+lip*2,colour,0,2*(half-flat));
  band(base-0.08,0.17,0.075,edge);
  for (const side of [-1,1]) b.box(x+side*flat*0.8,base-0.31,0.2,0.15,0.32,0.40,trim);
  for (let i=0;i<floors;i++) {
    const y = base + i*storey;
    band(y+storey/2,storey,0,trim);
    band(y+0.15,0.28,0.014,0x63574a);
    band(y+0.34,0.105,0.065,edge);
    const sill = y+0.39, h = storey-0.87;
    b.pane(x-half,0.014,x-flat,depth+0.014,sill,h,trim);
    b.pane(x-flat,depth+0.014,x+flat,depth+0.014,sill,h,trim);
    b.pane(x+flat,depth+0.014,x+half,0.014,sill,h,trim);
    band(y+storey-0.45,0.09,0.048,edge);
  }
  band(base+storey*floors,0.14,0.086,0x434840);
}

function fence(b: Batch, left: number, right: number, depth: number) {
  const width = right-left;
  if (width < 0.88) return;
  const level = (x: number) => groundRise(b.origin.x+b.x+x*b.nz+depth*b.nx,b.origin.z+b.z-x*b.nx+depth*b.nz);
  const a = level(left), z = level(right);
  for (const h of [0.15,0.82]) b.box((left+right)/2,(a+z)/2+h,depth,width,0.04,0.048,iron,0,0,z-a);
  const n = Math.ceil(width/0.145);
  for (let i=0;i<=n;i++) {
    const t = i/n, x = left+width*t, y = a+(z-a)*t;
    const post = !i || i===n || i%10===0;
    if (post) {
      b.box(x,y+0.45,depth,0.062,1.04,0.062,iron);
      b.box(x,y+0.97,depth,0.10,0.067,0.10,iron);
    } else {
      // Thin triangular pickets with a pointed head.
      const k = b.ids.length;
      for (const [u,v,h] of [[-0.017,-0.012,0.14],[0.017,-0.012,0.14],[0,0.019,0.14],
                              [-0.017,-0.012,0.89],[0.017,-0.012,0.89],[0,0.019,0.89],[0,0,0.96]]) {
        b.point(b.xyz,x+u,y+h,depth+v);
        b.rgb.push(0.018,0.019,0.018);
        b.panes.push(0,0,0);
        b.ids.push(b.id);
      }
      for (let j=0;j<3;j++) {
        const u = k+j, v = k+(j+1)%3;
        b.index.push(u,u+3,v,v,u+3,v+3,u+3,k+6,v+3);
      }
    }
  }
  const i = b.ramp.length/3;
  for (const h of [0,0.96]) {
    b.point(b.ramp,left,a+h,depth);
    b.point(b.ramp,right,z+h,depth);
  }
  b.rampIndex.push(i,i+1,i+2,i+2,i+1,i+3);
}

function flowerBox(b: Batch, x: number, sill: number, width: number, seed: number) {
  const pot = [0x37493d,0x352f2a,0x8a4938][seed%3];
  b.box(x,sill-0.17,0.2,width,0.22,0.34,pot);
  b.box(x,sill-0.075,0.2,width+0.045,0.05,0.38,pot);
  b.box(x,sill-0.05,0.2,width-0.045,0.025,0.3,0x33251b);
  const petals = [0xe43f4a,0xffefe1,0xe76896,0xbb82ce,0xf3ac46];
  let state = seed;
  const rand = () => ((state = (Math.imul(state,1664525)+1013904223)>>>0)/4294967296);
  const count = Math.ceil(width/0.118);
  for (let i=0;i<count;i++) {
    const u = x+width*((i+0.5)/count-0.5), d = 0.14+rand()*0.19;
    const y = sill+rand()*0.12;
    const green = [0x47642b,0x315332,0x63853b,0x29422b][Math.floor(rand()*4)];
    b.ring(u,sill-0.05,d,0.072,0.112,y-sill+0.075,green,5);
    b.ring(u,y+0.025,d,0.112,0,0.086,green,5);
    if (rand()<0.44) {
      // Stagger small leaves on either side of a trailing stem.
      const leaves = 3+Math.floor(rand()*5);
      for (let l=0;l<leaves;l++) {
        const a = u+(l%2 ? 0.024 : -0.024)+0.025*Math.sin(i+l*0.6);
        const h = sill+0.035-l*0.037;
        b.ring(a,h-0.06,0.389,0,0.052,0.068,green,4);
        b.ring(a,h+0.008,0.389,0.052,0,0.025,green,4);
      }
    }
    for (let j=0;j<3;j++) {
      const hue = petals[rand()<0.72 ? seed%5 : 1];
      const a = u+rand()*0.13-0.065, z = d+rand()*0.12, h = y+0.056+rand()*0.072;
      b.ring(a,h-0.046,z,0,0.049,0.046,hue,4);
      b.ring(a,h,z,0.049,0,0.043,hue,4);
    }
  }
}

function dressHouse(b: Batch, f: Face, entry: Entry, base: number, seed: number) {
  if (entry.source !== 'inferred' || f.height < 6 || f.height > 23 || f.right-f.left > 17) return;
  const trim = [0xd7cbb6,0xb5a998,0x5c6258,0xc7bcaa,0x53473f][seed%5];
  cornice(b,f,base+f.height,trim);
  const storey = f.floors > 0 ? f.height/f.floors : 0;
  let projected = false;
  if (f.pitch >= 1.8 && f.pitch <= 4.6) {
    for (let j=-8;j<=8;j++) {
      const x = (j+0.5-f.bay+Math.floor(f.bay))*f.pitch;
      if (Math.abs(x)<1.86 || x<f.left+0.8 || x>f.right-0.8) continue;
      const grade = (u: number) => groundRise(f.x+u*f.nz,f.z-u*f.nx);
      const high = Math.max(grade(x-0.65),grade(x+0.65));
      const head = base+0.09*storey;
      if (head-high > 0.72) {
        const h = Math.min(0.76,head-high-0.16);
        b.box(x,head-h/2,0.045,1.36,h+0.105,0.12,granite);
        b.pane(x-0.61,0.112,x+0.61,0.112,head-h,h,iron,true);
        b.box(x,head-h,0.087,1.41,0.085,0.20,edge);
      }
      const width = Math.min(2.58,f.pitch*0.91);
      const bay = !projected && seed%3===0 && (entry.space ?? 0)>1.6 && storey>=2.55 && storey<=4.7 &&
          x-width/2>f.left+0.1 && x+width/2<f.right-0.1 && Math.abs(x)>width/2+1.05 &&
          base+storey-high>3.05 && f.floors>=3;
      if (bay) {
        oriel(b,x,base+storey,storey,Math.min(f.floors-1,3),width,trim);
        projected = true;
      }
      // Match the sash bounds in fPunched. Exclude shops and partial end bays.
      const shop = Math.floor((f.bay+0.5)/256);
      if (storey<2.5 || storey>4.8 || f.floors>6 || x-f.pitch*0.43<f.left || x+f.pitch*0.43>f.right) continue;
      const first = shop>=-8 && shop<=-5 ? 1 : 0;
      if (seed%7<3 && Math.abs(x)>f.pitch*0.41+0.94) {
        const finish = [0x254036,0x262a2a,0x36444a,0x3a4936][seed%4];
        for (let row=first;row<f.floors;row++) {
          if (bay && row>0 && row<=3) continue;
          const lo = base+storey*(row+(row ? 0.24 : 0.14));
          const hi = base+storey*(row+(row===f.floors-1 ? 0.74 : 0.80));
          if (lo<high+0.22) continue;
          for (const side of [-1,1]) {
            b.box(x+side*0.314*f.pitch,(lo+hi)/2,0.046,f.pitch*0.17,hi-lo,0.092,finish,0,0,0,true);
          }
        }
      }
      if (seed%11<4 && (entry.space ?? 0)>1.7) {
        const row = first || (!bay && seed%2 && f.floors>2 ? 1 : 0);
        const sill = base+storey*(row+(row ? 0.24 : 0.14));
        if (!(bay && row) && sill>high+0.42)
          flowerBox(b,x,Math.max(sill,head+0.36),Math.min(1.65,f.pitch*0.43),seed+Math.abs(j)*37);
      }
    }
  }
  // Leave the full stoop and an additional margin free on both sides.
  const depth = (entry.yard ?? 0)-f.distance;
  if (depth >= 0.62) {
    fence(b,f.left+0.12,-1.08,depth);
    fence(b,1.08,f.right-0.12,depth);
  }
}

function lantern(b: Batch,x: number,z: number,id: number) {
  b.frame(x,z,0,1,id);
  const y = groundRise(x,z);
  const metal = 0x27332f;
  const turn = (level: number,r: number,top: number,h: number,n=8) =>
    b.ring(0,y+level,0,r,top,h,metal,n);
  turn(-0.12,0.18,0.18,0.26);
  turn(0.14,0.18,0.116,0.1);
  turn(0.24,0.116,0.09,0.51);
  turn(0.75,0.114,0.056,0.12);
  turn(0.87,0.063,0.046,1.84);
  for (const h of [0.27,0.74,0.89,2.44,2.65]) turn(h, h<0.8 ? 0.13 : 0.077,0.08,0.045);
  b.box(0,y+2.53,0,0.58,0.045,0.05,metal);
  for (const s of [-1,1]) b.box(0.28*s,y+2.55,0,0.06,0.09,0.064,metal);
  turn(2.7,0.046,0.193,0.13,6);
  turn(2.83,0.193,0.193,0.04,6);
  b.ring(0,y+2.87,0,0.169,0.245,0.47,0xd5b77f,6,true);
  for (let i=0;i<6;i++) {
    const a = i*Math.PI/3;
    b.frame(x,z,Math.sin(a),Math.cos(a),id);
    b.box(0,y+3.105,0.21,0.025,0.48,0.03,metal);
    // Tilt the glazing bars to follow the flare of the six panes.
    for (let k=b.xyz.length-24;k<b.xyz.length;k+=3) {
      const offset = (b.xyz[k+1]-y-3.105)*0.162;
      b.xyz[k] += offset*b.nx;
      b.xyz[k+2] += offset*b.nz;
    }
  }
  b.frame(x,z,0,1,id);
  turn(3.34,0.285,0.285,0.046,6);
  turn(3.386,0.285,0.076,0.18,6);
  turn(3.566,0.076,0.076,0.074);
  turn(3.64,0.105,0.024,0.06);
  turn(3.70,0.038,0,0.106);
}

export function gasLamps(origin: Vector3,size: number,objects: ObjectInfo[],furniture?: BufferGeometry) {
  const batch = new Batch(origin);
  const replace = new Set<number>();
  for (const [i,o] of objects.entries()) {
    if (o.kind==='lamp' && data.gas.includes(o.id)) {
      lantern(batch,o.pos[0],-o.pos[1],i);
      replace.add(i);
    }
  }
  const ids = furniture?.getAttribute('_feature_id_0');
  if (replace.size && furniture?.index && ids) {
    const keep = [];
    for (let i=0;i<furniture.index.count;i+=3) {
      if (!replace.has(ids.getX(furniture.index.getX(i)))) {
        for (let j=0;j<3;j++) keep.push(furniture.index.getX(i+j));
      }
    }
    furniture.setIndex(keep);
  }
  for (const [x,z] of data.posts) {
    if (x<origin.x || x>=origin.x+size || z>origin.z || z<=origin.z-size) continue;
    if (objects.some(o=>o.kind==='tree' && Math.hypot(x-o.pos[0],z+o.pos[1])<1.5)) continue;
    lantern(batch,x,z,-1);
  }
  if (!batch.ids.length) return;
  const mesh = batch.finish().mesh;
  mesh.name = 'gas_lamps';
  return mesh;
}

// Fit to the actual base edges before terrain is applied. City's models often
// differ from the mapped footprint. Reject a door too far from the built wall.
function locate(g: BufferGeometry, origin: Vector3, buildings: BuildingInfo[], local: Fronts) {
  const pos = g.getAttribute('position'), ids = g.getAttribute('_feature_id_0'), index = g.index;
  const found = new Map<Entry,Face>();
  if (!index || !ids) return found;
  const candidates = buildings.map(b => entries[b.id] ?? entries[b.part_of ?? ''] ?? local[b.id]);
  if (!candidates.some(Boolean)) return found;
  for (let k=0; k<index.count; k+=3) {
    const id = ids.getX(index.getX(k)), wants = candidates[id];
    if (!wants) continue;
    for (let j=0; j<3; j++) {
      const a = index.getX(k+j), b = index.getX(k+(j+1)%3);
      if (Math.abs(pos.getY(a)) > 0.1 || Math.abs(pos.getY(b)) > 0.1) continue;
      const x = pos.getX(a)+origin.x, z = pos.getZ(a)+origin.z;
      const dx = pos.getX(b)-pos.getX(a), dz = pos.getZ(b)-pos.getZ(a);
      const length = Math.hypot(dx,dz);
      if (length < 1.65) continue;
      for (const want of wants) {
        const [px,pz] = want.at;
        let u = ((px-x)*dx+(pz-z)*dz)/(length*length);
        const uv = g.getAttribute('uv');
        if (want.source === 'inferred' && uv) {
          const start = uv.getX(a), span = uv.getX(b)-start;
          if (Math.abs(span)>0.5) u = (Math.floor(start+span*u)+0.5-start)/span;
        }
        u = Math.min(1-0.81/length,Math.max(0.81/length,u));
        const distance = Math.hypot(px-x-u*dx,pz-z-u*dz);
        if (distance > 2.3 || distance >= (found.get(want)?.distance ?? Infinity)) continue;
        const bay = uv ? uv.getX(a)+(uv.getX(b)-uv.getX(a))*u : 0;
        const span = uv ? uv.getX(b)-uv.getX(a) : 0;
        found.set(want,{x:x+u*dx,z:z+u*dz,nx:-dz/length,nz:dx/length,id,distance,bay,
          left:-u*length,right:(1-u)*length,height:0,floors:uv ? Math.round(uv.getY(a)/64) : 0,
          pitch:span ? length/span : 0,upper:[]});
      }
    }
  }
  return found;
}

export function frontages(walls: BufferGeometry, origin: Vector3, buildings: BuildingInfo[], size: number, local: Fronts = {}) {
  const batch = new Batch(origin);
  const flights = new Set<Flight>();
  const found = locate(walls,origin,buildings,local);
  // Reserve only the affected bays in the procedural window shader. Mapped
  // doors can fall between two windows. The rest of the masonry stays intact.
  const pos = walls.getAttribute('position'), ids = walls.getAttribute('_feature_id_0');
  const fronts = new Map<number,Face[]>();
  for (const face of found.values()) {
    const list = fronts.get(face.id) ?? [];
    list.push(face);
    fronts.set(face.id,list);
  }
  if (found.size) {
    const bays = new Float32Array(pos.count*2);
    const uv = walls.getAttribute('uv');
    for (let i=0; i<pos.count; i++) {
      const faces = fronts.get(ids.getX(i));
      if (!faces) continue;
      for (const face of faces) {
        const dx = pos.getX(i)+origin.x-face.x, dz = pos.getZ(i)+origin.z-face.z;
        if (Math.abs(dx*face.nx + dz*face.nz) > 0.12) continue;
        // City models may split a flat wall at several ground vertices.
        // Merge only those sharing its facade coordinates and plane.
        const along = dx*face.nz-dz*face.nx;
        if (uv && face.pitch>0 && Math.abs(uv.getX(i)-face.bay-along/face.pitch)<0.035) {
          if (pos.getY(i)<0.1) {
            face.left = Math.min(face.left,along);
            face.right = Math.max(face.right,along);
          } else face.upper.push([along,pos.getY(i)]);
        }
        bays[2*i] = face.bay;
        bays[2*i+1] = 1;
      }
    }
    walls.setAttribute('entryBay',new Float32BufferAttribute(bays,2));
  }
  const rises = found.size ? buildingRises(buildings) : [];
  for (const [entry, face] of found) {
    const {x,z,nx,nz,id} = face;
    // Chimneys and gables can share the facade plane. Only carry trim up
    // to the height supported at both outside corners of the ground wall.
    let leftTop = 0, rightTop = 0;
    for (const [along,h] of face.upper) {
      if (Math.abs(along-face.left)<0.15) leftTop = Math.max(leftTop,h);
      if (Math.abs(along-face.right)<0.15) rightTop = Math.max(rightTop,h);
    }
    face.height = Math.min(leftTop,rightTop);
    const seed = Number(buildings[id].id.slice(1)) || 0;
    batch.frame(x,z,nx,nz,id);
    const stairs = data.stairs.find(s => Math.hypot(s.end[0]-entry.at[0],s.end[1]-entry.at[1]) < 0.35);
    const space = entry.space ?? 0;
    const count = stairs?.steps || Math.max(0, Math.min(3+seed%3,Math.floor((space-1.44)/0.29)));
    let top = groundRise(x,z)+0.045;
    if (count > 0) {
      const run = count*0.29;
      const approach = stairs ? (stairs.start[0]-x)*nx+(stairs.start[1]-z)*nz : 0;
      const landing = Math.max(0.80, Math.min(2, approach-run));
      const bottom = groundRise(x+nx*(run+landing),z+nz*(run+landing));
      top = Math.max(top,bottom+count*0.166);
      flight(batch,stairs?.width ?? 1.69,landing,run,count,top,bottom,stairs?.rail ?? count>=3);
      if (stairs) flights.add(stairs);
    }
    door(batch,top,seed);
    dressHouse(batch,face,entry,rises[id],seed);
  }
  // Independent exterior stairs follow the existing mapped run. A 20 m
  // survey cannot resolve every staircase. Keep only rises visible in it.
  for (const stair of data.stairs) {
    if (flights.has(stair)) continue;
    const [x,z] = stair.end, [bx,bz] = stair.start;
    if (x<origin.x || x>=origin.x+size || z>origin.z || z<=origin.z-size) continue;
    const top = groundRise(x,z), bottom = groundRise(bx,bz), run = Math.hypot(x-bx,z-bz);
    if (top-bottom < 0.24 || run < 0.8 || run > 20) continue;
    const count = stair.steps || Math.max(2,Math.round((top-bottom)/0.16));
    batch.frame(x,z,(bx-x)/run,(bz-z)/run,-1);
    flight(batch,stair.width,0,run,count,top+0.04,bottom,stair.rail,stair.centre);
  }
  return batch.ids.length ? batch.finish() : undefined;
}
