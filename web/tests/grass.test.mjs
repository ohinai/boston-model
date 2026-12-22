import test from 'node:test';
import assert from 'node:assert/strict';
import { BufferGeometry, Color, Float32BufferAttribute } from 'three';
import { grassHeight, sow } from '../src/grass.ts';
import { INSIDE, layCourses } from '../src/paving.ts';

const linear=(hex)=>new Color(hex).toArray();

test('grass grows on lawn and yard, taller in a meadow, and not on courts, turf, dirt or paving',()=>{
  const lawn=grassHeight(...linear('#7da65a')), meadow=grassHeight(...linear('#9aa964'));
  assert.ok(lawn>0.03&&lawn<0.12);
  assert.ok(meadow>lawn);
  for(const bare of ['#9c8566','#a8a49c','#5f8f7f','#4f7f5f']) assert.equal(grassHeight(...linear(bare)),0,bare);
});

function field(size,colour) {
  const g=new BufferGeometry();
  g.setAttribute('position',new Float32BufferAttribute([0,1,0,size,1,0,size,1,size,0,1,size],3));
  g.setAttribute('color',new Float32BufferAttribute([0,1,2,3].flatMap(()=>linear(colour)),3));
  g.setIndex([0,2,1,0,3,2]);
  return g;
}

test('a square of lawn is sown once, inside the square and on the surface',()=>{
  const {place,count}=sow(field(16,'#7da65a'),8,0);
  assert.ok(count>4000&&count<5000,`${count}`);
  for(let k=0;k<count;k++) {
    assert.ok(place[k*4]>=8&&place[k*4]<=16.001&&place[k*4+2]>=0&&place[k*4+2]<=8.001);
    assert.ok(Math.abs(place[k*4+1]-1)<1e-6);
  }
  assert.deepEqual(sow(field(16,'#7da65a'),8,0).place,place);
  assert.equal(sow(field(16,'#a8a49c'),8,0).count,0);
});

test('slabs take the direction of the nearest street, and none far from one',()=>{
  const side=64, out=new Uint8Array(side*side*2);
  // world metres are east and north, the map runs east and south from (0, -64 north)
  layCourses(out,side,0,0,[
    {surface:'road',width:10,path:[[0,-10],[64,-10]]},{surface:'path',width:4,path:[[60,-64],[60,-20]]}]);
  const angle=(x,z)=>(out[(z*side+x)*2]-1)*180/254;
  assert.equal(angle(10,12),0);
  assert.ok(Math.abs(angle(58,50)-90)<1);
  assert.equal(out[(60*side+5)*2],0);
  // Metres in from the kerb of the road, 5 m from its middle; a path has none.
  const inside=(x,z)=>(out[(z*side+x)*2+1]-128)/INSIDE;
  assert.equal(inside(10,10),4.5);
  assert.equal(inside(10,16),-1.5);
  assert.equal(inside(58,50),-8);
});
