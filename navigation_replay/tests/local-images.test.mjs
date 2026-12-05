import assert from 'node:assert/strict';
import { resolveObjectURL } from 'node:buffer';
import test from 'node:test';
import { LocalImages } from '../local-images.mjs';

const scan = 'VFuaQ6m2Qom';
const vp = '163d61ac7edb43fb958c5d9e69ae11ad';
const dir = 'scans/' + scan + '/matterport_skybox_images/';

function file(path) {
  const blob = new Blob([path]);
  return Object.assign(blob, { name: path.split('/').at(-1), webkitRelativePath: path });
}

function faces(directory, suffix = 'sami') {
  return [0, 1, 2, 3, 4, 5].map(i => file(directory + vp + '_skybox' + i + '_' + suffix + '.jpg'));
}

test('indexes a nested scans tree, in raw numerical face order and scoped to scan', async () => {
  const lib = new LocalImages();
  const images = faces(dir);
  assert.deepEqual(lib.attach([...images].reverse(), 'other'), { viewpoints: 1 });
  assert.equal(lib.asset('other', vp), null);
  const first = lib.asset(scan, vp);
  assert.strictEqual(lib.asset(scan, vp), first);
  for (const [i, url] of first.faces.entries()) {
    assert.equal(await resolveObjectURL(url).text(), images[i].webkitRelativePath);
  }
  assert.equal(lib.asset(scan, 'missing'), null);
  assert(first.faces.every(url => !resolveObjectURL(url)));
});

test('binds a directly selected skybox directory to its active scan and retains other folders', async () => {
  const lib = new LocalImages();
  const direct = 'matterport_skybox_images/';
  lib.attach(faces(direct, 'small'), scan);
  const first = lib.asset(scan, vp);
  const packed = file('anotherScan/matterport_skybox_images/' + vp + '_skybox_small.jpg');
  lib.attach([packed], scan);
  const second = lib.asset('anotherScan', vp);
  assert.equal(await resolveObjectURL(second.strip).text(), packed.webkitRelativePath);
  assert(first.faces.every(url => !resolveObjectURL(url)));
  lib.release();
  assert.equal(resolveObjectURL(second.strip), undefined);
  assert.equal(lib.asset(scan, vp).faces.length, 6);
  lib.release();
});

test('fixed images retain their explicit viewpoint and numeric camera pose', () => {
  const lib = new LocalImages();
  const prefix = 'webgl_imgs/' + scan + '_' + vp + '_';
  assert.deepEqual(lib.attach([file(prefix + '2.8746465006968234_-0.0007063598518199811.png')]),
    { viewpoints: 1 });
  const fixed = lib.asset(scan, vp);
  assert.equal(fixed.heading, 2.8746465006968234);
  assert.equal(fixed.elevation, -0.0007063598518199811);
  assert(resolveObjectURL(fixed.image));
  assert.throws(() => lib.attach([file(prefix + '2.1.png'), file(prefix + '5_1.png.bak'),
    file(prefix + 'Infinity_0.png'), file('webgl_imgs/' + vp + '.png')]), /未找到/);
  assert.strictEqual(lib.asset(scan, vp), fixed);
  lib.release();
});

test('rejects incomplete or mixed-resolution sets and ignores unrelated files', () => {
  const lib = new LocalImages();
  const twoHalves = [...faces(dir).slice(0, 3), ...faces(dir, 'small').slice(3)];
  assert.throws(() => lib.attach([...twoHalves, file('unrelated/' + vp + '_skybox_small.jpg'),
    file('.hidden/' + dir + vp + '_skybox_small.jpg')]), /六张/);
  assert.equal(lib.asset(scan, vp), null);
  lib.attach([...faces(dir), ...twoHalves, file('noise.jpg')]);
  const before = lib.asset(scan, vp);
  lib.attach([file(scan + '_' + vp + '_0_0.png')], scan);
  assert.strictEqual(lib.asset(scan, vp), before);
  lib.release();
});
