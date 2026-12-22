import {test} from 'node:test';
import assert from 'node:assert/strict';
import {BufferGeometry,Float32BufferAttribute,Vector3} from 'three';
import {frontages,gasLamps} from '../src/frontages.ts';
import data from '../../measured/frontages.json' with {type:'json'};

// A flat test wall for each mapped Charles Street threshold. The real tiles
// are generated locally and are not required by CI.
function facingNorth(x,z) {
  const g = new BufferGeometry();
  const origin = new Vector3(-768,0,0);
  const u = x-origin.x;
  g.setAttribute('position',new Float32BufferAttribute([u+2,0,z,u-2,0,z,u+2,4,z,u-2,4,z],3));
  g.setAttribute('uv',new Float32BufferAttribute([0,64,1,64,0,65,1,65],2));
  g.setAttribute('_feature_id_0',new Float32BufferAttribute([0,0,0,0],1));
  g.setIndex([0,1,2,1,3,2]);
  return {g,origin};
}

test('each mapped approach gets its own count, handrail and continuous walking surface',()=>{
  for (const [id,count,rails] of [['w838867270',5,true],['w839087081',2,false]]) {
    const stair=data.stairs.find(s=>s.id===id);
    const {g,origin}=facingNorth(...stair.end);
    const result=frontages(g,origin,[{id:'w29742614',pos:[stair.end[0],-stair.end[1]]}],256);
    assert.equal(g.getAttribute('entryBay').getY(0),1);
    const ramp=result.ramp.getAttribute('position');
    // One level landing, one incline and, if present, guards on both sides.
    assert.equal(ramp.count,rails?24:8);
    assert.equal(ramp.getY(1),ramp.getY(4));
    assert.ok(Math.abs(ramp.getY(4)-ramp.getY(5)-count*0.166)<1e-5);
    const pos=result.mesh.geometry.getAttribute('position');
    let nosings=0;
    for(let i=0;i<pos.count;i+=8) {
      if(Math.abs(pos.getY(i+2)-pos.getY(i)-0.054)<1e-5) nosings++;
    }
    assert.equal(nosings,count);
  }
});

test('unrelated buildings receive no doorway',()=>{
  const {g,origin}=facingNorth(-699,-225);
  const result=frontages(g,origin,[{id:'unmapped'}],256);
  assert.equal(g.hasAttribute('entryBay'),false);
  if(result) assert.ok(result.mesh.geometry.getAttribute('_feature_id_0').array.every(id=>id===-1));
});

test('gas lantern replaces just the tagged fixture and retains its picking ID',()=>{
  const g=new BufferGeometry();
  g.setAttribute('_feature_id_0',new Float32BufferAttribute([0,0,0,1,1,1],1));
  g.setIndex([0,1,2,3,4,5]);
  const objects=[{kind:'lamp',id:'other',pos:[-465,-108]},
                 {kind:'lamp',id:'n7640938837',pos:[-460.72,-111.78]}];
  const mesh=gasLamps(new Vector3(-462,0,112),2,objects,g);
  assert.deepEqual([...g.index.array],[0,1,2]);
  assert.ok(mesh.geometry.getAttribute('_feature_id_0').array.every(id=>id===1));
  const sash=mesh.geometry.getAttribute('sash');
  let glass=0;
  for(let i=0;i<sash.count;i++) if(sash.getZ(i)===-1) glass++;
  assert.equal(glass,6*4);
});

test('an inferred post belongs to just one tile and yields to a tree',()=>{
  const [x,z]=data.posts[0];
  const origin=new Vector3(x,0,z);
  assert.ok(gasLamps(origin,1,[]));
  assert.equal(gasLamps(new Vector3(x-1,0,z),1,[]),undefined);
  assert.equal(gasLamps(origin,1,[{kind:'tree',pos:[x,-z]}]),undefined);
});

test('a sloping lot gets projecting bays, basement glazing and a clear stoop opening',()=>{
  const id='w405911697';
  const [x,z]=data.entries[id][0].at;
  const {g,origin}=facingNorth(x,z);
  const u=x-origin.x;
  g.setAttribute('position',new Float32BufferAttribute([
    u-1.5,0,z,u+4.5,0,z,u-1.5,12,z,u+4.5,12,z
  ],3));
  g.setAttribute('uv',new Float32BufferAttribute([0,256,2,256,0,260,2,260],2));
  const result=frontages(g,origin,[{id,pos:[x,-z+12]}],256);
  const sash=result.mesh.geometry.getAttribute('sash');
  const kinds=new Set(Array.from({length:sash.count},(_,i)=>sash.getZ(i)));
  assert.ok(kinds.has(1),'upper bay glazing');
  assert.ok(kinds.has(2),'exposed basement glazing');
  const ramp=result.ramp.getAttribute('position');
  let panels=0;
  for(let i=0;i<ramp.count;i+=4) {
    if(Math.abs(ramp.getY(i+2)-ramp.getY(i)-0.96)>0.001) continue;
    panels++;
    assert.ok(ramp.getX(i)>=u+1.079 && ramp.getX(i+1)>=u+1.079);
  }
  assert.equal(panels,1);

  // A coplanar chimney peak must not lift either the cornice or the bays.
  const before=result.mesh.geometry.getAttribute('position');
  const vertex=g.getAttribute('position');
  g.setAttribute('position',new Float32BufferAttribute([...vertex.array,u+1.5,17,z],3));
  g.setAttribute('uv',new Float32BufferAttribute([...g.getAttribute('uv').array,1,261],2));
  g.setAttribute('_feature_id_0',new Float32BufferAttribute([0,0,0,0,0],1));
  g.setIndex([0,1,2,1,3,2,2,3,4]);
  const peaked=frontages(g,origin,[{id,pos:[x,-z+12]}],256);
  assert.deepEqual(peaked.mesh.geometry.getAttribute('position').array,before.array);
});
