import test from 'node:test';
import assert from 'node:assert/strict';
import { assessArrival } from '../arrival.mjs';
import { LocalArchive } from '../archive.mjs';

const graph = {
  nodes: [
    { id: 'start', position: [0, 0, 0] },
    { id: 'next', position: [0, 2, 0] },
    { id: 'goal', position: [0, 2, 3] },
    { id: 'near', position: [0, 2, 1] },
    { id: 'island', position: [0, 2, 4] },
  ],
  edges: [['start', 'next'], ['next', 'goal'], ['near', 'goal']],
};

function route(stop, graphData = graph) {
  return { reference: ['start', 'next', 'goal'], graph: graphData,
    steps: [{ viewpoint: 'start' }, { viewpoint: 'goal' }, { viewpoint: stop }] };
}

test('uses the final visit and shortest graph distance in metres including height', () => {
  const { distances, goal, stop, exact, finalDistance, success } = assessArrival(route('start'));
  assert.equal(goal, 'goal');
  assert.equal(stop, 'start');
  assert.equal(finalDistance, 5);
  assert.equal(exact, false);
  assert.equal(success, false);
  assert.equal(distances.get('next'), 3);
  assert.equal(distances.get('near'), 2);
  assert.equal(distances.get('goal'), 0);
  assert.equal(distances.has('island'), false);
});

test('success boundary is strict, and nearby successes can end on a different viewpoint', () => {
  assert.equal(assessArrival(route('next')).success, false);
  const near = assessArrival(route('near'));
  assert.equal(near.success, true);
  assert.equal(near.exact, false);
  assert.equal(assessArrival(route('goal')).exact, true);
});

test('missing geometry and disconnected nonidentical endpoints produce an unknown score', () => {
  for (const ep of [route('near', null), route('near', {}), route('island'), route('missing')]) {
    const result = assessArrival(ep);
    assert.equal(result.finalDistance, null);
    assert.equal(result.success, null);
    assert.equal(result.exact, false);
  }
  const exact = assessArrival(route('goal', null));
  assert.equal(exact.finalDistance, 0);
  assert.equal(exact.success, true);
});

test('missing goal and incompatible reference starts do not produce an outcome', () => {
  for (const reference of [undefined, [], ['start'], ['other', 'goal']]) {
    const result = assessArrival({ ...route('goal'), reference });
    assert.equal(result.goal, null);
    assert.equal(result.exact, null);
    assert.equal(result.success, null);
    assert.equal(result.distances.size, 0);
  }
});

test('archive joins reference only by matching instruction, scene and start, retaining recorded GT', async t => {
  const rows = ['match', 'wrong-start', 'raw', 'wrong-scan', 'unknown'].map(instr_id => ({
    instr_id, scan: 'room', trajectory: [['s'], ['e']],
  }));
  rows[2].gt_path = ['s', 'raw-goal'];
  const annotation = { scan: 'room', path: ['s', 'annotated-goal'] };
  const annotations = { match: annotation, raw: annotation, 'wrong-start': { ...annotation, path: ['other', 'goal'] },
    'wrong-scan': { ...annotation, scan: 'other' } };
  t.mock.method(globalThis, 'fetch', async url => Response.json(url.includes('/annotations/') ? annotations : rows));
  const result = await new LocalArchive(['val_seen']).loadSplit('val_seen');
  assert.deepEqual(result.map(ep => ep.reference), [annotation.path, undefined, ['s', 'raw-goal'], undefined, undefined]);
});

test('archive geometry lookup fetches camera inputs only when requested', async t => {
  const URLs = [];
  t.mock.method(globalThis, 'fetch', async url => {
    URLs.push(url);
    return url.includes('/candidates/') ? Response.json({ s: { e: 14 } }) : new Response(null, { status: 404 });
  });
  const archive = new LocalArchive(['val_seen']);
  const ep = { split: 'val_seen', id: 'walk', scan: 'room', steps: [{ viewpoint: 's', segment: 0 }, { viewpoint: 'e', segment: 1 }] };
  assert.equal(await archive.locate(ep), ep);
  assert.deepEqual(URLs, ['/archive/graphs/room.json']);
  assert.equal((await archive.locate(ep, { cameras: true })).steps[1].camera.source, 'candidate');
  assert.deepEqual(URLs, ['/archive/graphs/room.json', '/archive/candidates/room.json']);
});

test('prefers a shorter route with more hops over a long two-edge detour', () => {
  const nodes = [
    { id: 's', position: [0, 0, 0] }, { id: 'x', position: [0, 10, 0] },
    { id: 'a', position: [1, 0, 0] }, { id: 'b', position: [2, 0, 0] },
    { id: 'g', position: [3, 0, 0] },
  ];
  const edges = [['s', 'x'], ['x', 'g'], ['s', 'a'], ['a', 'b'], ['b', 'g']];
  const episode = { steps: [{ viewpoint: 's' }], reference: ['s', 'a', 'b', 'g'], graph: { nodes, edges } };
  assert.equal(assessArrival(episode).finalDistance, 3);
});
