import test from 'node:test';
import assert from 'node:assert/strict';
import { applyConnectivity, buildConnectivity, readMemoir, reconstructCameras } from '../adapter.mjs';

const path = [['A'], ['B', 'C'], ['B']];
const record = { instr_id: '123_0', scan: 'room', trajectory: path, gt_path: ['A', 'B'] };

test('flat submissions use the split in the source name and retain substeps', () => {
  for (const split of ['val_seen', 'val_unseen']) {
    const [ep] = readMemoir([record], { filename: `submit_${split}.json`, split: 'val_seen' });
    assert.equal(ep.split, split);
    assert.equal(ep.id, '123_0');
    assert.deepEqual(ep.reference, ['A', 'B']);
    assert.deepEqual(ep.steps.map(step => [step.viewpoint, step.segment]),
      [['A', 0], ['B', 1], ['C', 1], ['B', 2]]);
  }
});

test('full results keep tour/round/robot order, including repeated instruction IDs', () => {
  const row = { instr_id: record.instr_id, scan: record.scan, path, robot_id: '0' };
  const other = { ...row, instr_id: '456_1' };
  const payload = { metrics: {}, results: [[[row, other], [row]], [[other]]] };
  const episodes = readMemoir(payload, { filename: 'val_unseen.json' });
  assert.deepEqual(episodes.map(ep => [ep.id, ep.tour]), [
    ['123_0', '1'], ['456_1', '1'], ['123_0', '1'], ['456_1', '2'],
  ]);
  assert.equal(episodes[3].split, 'val_unseen');
  assert.deepEqual(episodes.map(ep => ep.round), [1, 1, 2, 1]);
  assert.equal(episodes[0].robot, '0');
});

test('ambiguous file names require a split; malformed or empty predictions fail', () => {
  assert.throws(() => readMemoir([record], { filename: 'predictions.json' }), /val_seen/);
  for (const trajectory of [[], ['A'], [['A'], []], [['A', null]]]) {
    assert.throws(() => readMemoir([{ ...record, trajectory }], { split: 'val_seen' }));
  }
});

const rows = [
  ['B', true, 7, [false, false, true, true]],
  ['X', false, 1, []],
  ['A', true, 2, [true, false, false, false]],
  ['C', true, 4, [true, false, false, false]],
].map(([image_id, included, x, unobstructed]) => ({
  image_id, included, unobstructed,
  pose: [1, 0, 0, x, 0, 1, 0, -x, 0, 0, 1, x / 2, 0, 0, 0, 1],
}));

test('connectivity joins by scan and viewpoint using original adjacency indices', () => {
  const episodes = readMemoir([record, record, { ...record, scan: 'other' }], { split: 'val_seen' });
  const mapped = applyConnectivity(episodes, rows, 'room');
  assert.deepEqual(mapped[0].steps.map(s => s.position[0]), [2, 7, 4, 7]);
  assert.deepEqual(mapped[0].graph.nodes[0], { id: 'B', position: [7, -7, 3.5] });
  assert.deepEqual(mapped[0].graph.edges, [['B', 'A'], ['B', 'C']]);
  assert.equal(mapped[0].graph, mapped[1].graph);
  assert.equal(mapped[0].steps[0].pose, rows[2].pose);
  assert.equal(mapped[2], episodes[2]);
  assert.equal(episodes[0].graph, undefined);
});

test('wrong scene and missing viewpoints fail without partial changes', () => {
  const episodes = readMemoir([record], { split: 'val_seen' });
  assert.throws(() => applyConnectivity(episodes, rows, 'other'), /没有场景/);
  assert.throws(() => applyConnectivity(episodes,
    rows.map(r => ({ ...r, included: r.included && r.image_id !== 'B' })), 'room'), /缺少视点/);
  assert.equal(episodes[0].steps[0].position, undefined);
});

test('reusable scene locator shares graph and coordinates across independent lookups', () => {
  const locate = buildConnectivity(rows, 'room');
  const [first, second] = readMemoir([record, record], { split: 'val_seen' });
  const a = locate(first);
  const b = locate(second);
  assert.equal(a.graph, b.graph);
  assert.equal(a.steps[0].position, b.steps[0].position);
  assert.equal(a.steps[0].position, a.graph.nodes.find(node => node.id === 'A').position);
  assert.throws(() => locate({ ...first, scan: 'wrong' }), /不匹配/);
});

test('initial camera uses MatterSim discrete heading, wraps and requires matching scan/start', () => {
  const [ep] = readMemoir([{ ...record, trajectory: [['A']] }], { split: 'val_seen' });
  const angle = Math.PI / 6;
  for (const [heading, bin] of [[angle / 2, 1], [-angle, 11], [2 * Math.PI - 0.01, 0], [0, 0]]) {
    const [step] = reconstructCameras(ep, { scan: 'room', viewpoint: 'A', heading }, null).steps;
    assert.equal(step.camera.heading, bin * angle);
    assert.equal(step.camera.elevation, 0);
    assert.equal(step.camera.source, 'annotation');
  }
  assert.equal(reconstructCameras(ep, { scan: 'other', viewpoint: 'A', heading: 1 }, {}).steps[0].camera, undefined);
  assert.equal(reconstructCameras(ep, { scan: 'room', viewpoint: 'B', heading: 1 }, {}).steps[0].camera, undefined);
});

test('camera is reconstructed per visit using last physical edge; transit nodes have no angle', () => {
  const [ep] = readMemoir([{ ...record, trajectory: [['A'], ['B', 'C'], ['B'], ['C'], ['D']] }], { split: 'val_seen' });
  const views = { A: { B: 15 }, B: { C: 34 }, C: { B: 1 } };
  const steps = reconstructCameras(ep, null, views).steps;
  assert.deepEqual(steps.map(s => s.camera?.source), [undefined, undefined, 'candidate', 'candidate', 'candidate', undefined]);
  assert.equal(steps[1].transit, true);
  assert.equal(steps[2].camera.heading, 10 * (Math.PI / 6));
  assert.equal(steps[2].camera.elevation, Math.PI / 6);
  assert.equal(steps[3].camera.elevation, -Math.PI / 6);
  assert.equal(steps[4].camera.terminalUnconfirmed, undefined);
  const withLast = reconstructCameras(ep, null, { ...views, C: { B: 1, D: 12 } }).steps;
  assert.equal(withLast.at(-1).camera.terminalUnconfirmed, true);
  assert.equal(ep.steps[1].transit, undefined);
});
