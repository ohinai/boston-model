import test from 'node:test';
import assert from 'node:assert/strict';
import { BufferGeometry, Float32BufferAttribute, Uint8BufferAttribute } from 'three';
import { branchSaplings } from '../src/sprays.ts';

function youngTree() {
  const g=new BufferGeometry();
  const positions=[],colors=[],ids=[];
  for(const [height,radius,count] of [[0,0.05,5],[2,0.04,5],[2.2,1,6],[3.6,0.8,6]]) {
    for(let i=0;i<count;i++) {
      const a=2*Math.PI*i/count;
      positions.push(radius*Math.sin(a),height,radius*Math.cos(a));
      colors.push(...(height<=2 ? [28,14,8,255] : [32,70,21,255]));
      ids.push(1);
    }
  }
  g.setAttribute('position',new Float32BufferAttribute(positions,3));
  g.setAttribute('color',new Uint8BufferAttribute(colors,4,true));
  g.setAttribute('_feature_id_0',new Float32BufferAttribute(ids,1));
  g.setIndex([0,1,5,1,6,5,10,11,16]);
  return g;
}

test('fine branches stay inside the sapling and inherit its packed bark and picking ID',()=>{
  const g=youngTree();
  const original=g.attributes.position.array.slice();
  branchSaplings(g,[{}, {kind:'tree',height:3.6,trunk:0.04}]);
  const {position:p,color:c,_feature_id_0:id}=g.attributes;
  assert.deepEqual(p.array.slice(0,original.length),original);
  assert.ok(p.count>original.length/3);
  assert.ok(c.normalized && c.array instanceof Uint8Array);
  assert.ok(g.index.array.every(k=>k<p.count));
  for(let i=original.length/3;i<p.count;i++) {
    assert.equal(id.getX(i),1);
    assert.deepEqual(c.array.slice(4*i,4*i+4),c.array.slice(0,4));
    assert.ok(p.getY(i)>1 && p.getY(i)<3.6);
    assert.ok(Math.hypot(p.getX(i),p.getZ(i))<1);
  }
});

test('a larger tree keeps its original limbs',()=>{
  const g=youngTree();
  const index=g.index;
  branchSaplings(g,[{}, {kind:'tree',height:8,trunk:0.15}]);
  assert.equal(g.index,index);
});
