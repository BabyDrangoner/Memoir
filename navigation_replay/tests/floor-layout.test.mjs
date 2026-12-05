import test from 'node:test';
import assert from 'node:assert/strict';
import { layoutEpisode, localFootprint, registeredLayout } from '../floor-layout.mjs';

test('ID-only schematic locates both routes and retains a revisited viewpoint', () => {
  const episode = {
    steps: [{viewpoint:'A',position:[1,2,3]}, {viewpoint:'B'}, {viewpoint:'A'}],
    reference: ['A','C','D']
  };
  const layout = layoutEpisode(episode, 2);
  assert.equal(layout.mode, 'schematic');
  assert.deepEqual(layout.positions[0], layout.positions[2]);
  assert.deepEqual(layout.positions[0], layout.reference[0]);
  assert.equal(layout.nodes.size, 4);
});

test('footprint excludes a disconnected component, elevated nodes and unlinked triangle interiors', () => {
  const nodes = new Map(Object.entries({
    a:[0,0,1],b:[1,0,1],c:[1,2,1],d:[2,0,1],e:[0,0,4],f:[0,1,4],
    g:[1.5,0.5,1],h:[3,0.5,1], i:[10,0,1]
  }));
  const edges = [['a','b'],['b','c'],['a','c'],['c','d'],['a','e'],['e','f'],['g','h'],
    ['a','i'],['c','i']];
  const local = localFootprint(nodes,edges,'a');
  assert.deepEqual([...local.ids].sort(), ['a','b','c','d','i']);
  assert.equal(local.segments.length,6);
  assert.deepEqual(local.triangles,[[nodes.get('a'),nodes.get('b'),nodes.get('c')]]);
});

const plan = {floors:{
  '0':{url:'ground.png',width:600,height:400}, '1':{url:'upper.png',width:610,height:570}
}, nodes:{a:{floor:0,x:1,y:2}, b:{floor:1,x:3,y:4}, c:{floor:0,x:5,y:6}}};
const episode = {steps:['a','b','c'].map(viewpoint=>({viewpoint})), reference:['a','b'],registeredPlan:plan};

test('registration keeps pixel axes and breaks a path on exit/re-entry of a floor', () => {
  const ground = registeredLayout(episode,null,0,new Set());
  assert.equal(ground.activeFloor,'0');
  assert.deepEqual(ground.levels,['0','1']);
  assert.deepEqual(ground.positions,[[1,-2],null,[5,-6]]);
  assert.deepEqual(ground.reference,[[1,-2],null]);
  const upper = registeredLayout(episode,null,1,new Set());
  assert.equal(upper.activeFloor,'1');
  assert.deepEqual(upper.positions,[null,[3,-4],null]);
  assert.equal(registeredLayout(episode,'0',1,new Set()).activeFloor,'0');
});

test('partial reference registration or a failed required floor image selects fallback geometry', () => {
  assert.equal(registeredLayout(episode,null,0,new Set(['upper.png'])),null);
  assert.equal(registeredLayout({...episode,reference:['a','unknown']},null,0,new Set()),null);
});
