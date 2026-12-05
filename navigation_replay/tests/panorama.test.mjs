import test from 'node:test';
import assert from 'node:assert/strict';
import { cameraBasis, Panorama, projectCube } from '../panorama.mjs';

function buffer(width, height) {
  return { width, height, data: new Uint8ClampedArray(width*height*4) };
}

// Red identifies the face. The green and blue gradients identify the original
// image column and row, so mirrored or upside-down images fail independently.
const atlas = buffer(54, 9);
for (let y = 0; y < 9; y++) {
  for (let x = 0; x < 54; x++) {
    atlas.data.set([Math.floor(x/9)*40, (x%9)*24, y*24, 255], 4*(y*54 + x));
  }
}

function center(heading, elevation, pose) {
  const pixel = buffer(1, 1);
  projectCube(atlas, pixel, cameraBasis(heading, elevation, pose));
  return Array.from(pixel.data);
}

test('raw front, right, back, left, zenith and nadir match unposed skybox order', () => {
  for (const [heading, elevation, face] of [
    [0, 0, 1], [90, 0, 2], [180, 0, 3], [270, 0, 4], [0, 90, 0], [0, -90, 5]
  ]) {
    assert.deepEqual(center(heading*Math.PI/180, elevation*Math.PI/180), [face*40, 96, 96, 255]);
  }
});

test('row-major pose maps an asymmetric texel on each cube face into the correct view', () => {
  const theta = 0.713, c = Math.cos(theta), h = Math.sin(theta);
  const pose = [c, 0, h, 12, h, 0, -c, -4, 0, 1, 0, 6, 0, 0, 0, 1];
  // GL cubemap directions at the centre of column 2 and row 7 in each face.
  const s = 2*(2.5/9)-1, t = 2*(7.5/9)-1;
  const directions = [[s,1,t], [s,-t,1], [1,-t,-s], [-s,-t,-1], [-1,-t,s], [s,-1,-t]];
  directions.forEach(([x,y,z], face) => {
    const world = [0,4,8].map(i => -(pose[i]*x + pose[i+1]*y + pose[i+2]*z));
    const heading = Math.atan2(world[0],world[1]);
    const elevation = Math.atan2(world[2],Math.hypot(world[0],world[1]));
    assert.deepEqual(center(heading, elevation, pose), [face*40, 48, 168, 255]);
  });
});

test('screen coordinates preserve left/right and top/bottom texel orientation', () => {
  const view = buffer(5, 5);
  projectCube(atlas, view, cameraBasis());
  function channel(x,y,k) { return view.data[4*(y*5+x)+k]; }
  assert.ok(channel(0,2,1) < channel(4,2,1));
  assert.ok(channel(2,0,2) < channel(2,4,2));
  assert.deepEqual(Array.from(view.data.slice(48,52)), [40,96,96,255]);
});

test('clear cancels pending loads and malformed face sets reject before fetching', async t => {
  const noOp = () => {};
  t.mock.method(globalThis, 'fetch', (_url, {signal}) => new Promise((_resolve, reject) => {
    signal.addEventListener('abort', () => reject(signal.reason), {once:true});
  }));
  globalThis.ResizeObserver = class { observe() {} };
  t.after(() => { delete globalThis.ResizeObserver; });
  const viewer = new Panorama({
    style:{}, addEventListener:noOp, getContext:() => ({clearRect:noOp})
  });
  for (const asset of [{}, { faces:[] }, { faces:new Array(6) }]) {
    await assert.rejects(viewer.show(asset), /完整的六张/);
  }
  const old = viewer.show({strip:'old.jpg'});
  const next = viewer.show({strip:'next.jpg'});
  await assert.rejects(old, { name:'AbortError' });
  viewer.clear();
  await assert.rejects(next, { name:'AbortError' });
  assert.equal(viewer.atlas, null);
});

test('invalid camera angles and malformed connectivity rotations reject', () => {
  assert.throws(() => cameraBasis(Infinity), /角度/);
  assert.throws(() => cameraBasis(0, 0, [1,2,3]), /16/);
  assert.throws(() => cameraBasis(0, 0, Array(16).fill(0)), /旋转矩阵/);
});
