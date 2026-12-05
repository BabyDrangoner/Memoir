import test from 'node:test';
import assert from 'node:assert/strict';
import { LocalArchive } from '../archive.mjs';
import { failedCases } from '../failure-filter.mjs';

const ids = ['start', 'near', 'goal', 'island'];
const xyz = [0, 2, 3, 5];
const graph = {
  nodes: ids.map((id, i) => ({ id, position: [0, 0, xyz[i]] })),
  edges: [['start', 'near'], ['near', 'goal']],
};

function episode(stop, scan = 'room') {
  return { id: 'same-instruction', scan, reference: ['start', 'goal'],
    steps: [{ viewpoint: 'start' }, { viewpoint: stop }] };
}

function rows() {
  return ids.map((id, i) => ({
    image_id: id, included: true,
    pose: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, xyz[i], 0, 0, 0, 1],
    unobstructed: ids.map((_, j) => Math.abs(i - j) === 1 && Math.max(i, j) < 3),
  }));
}

test('returns only known failures in source order; inaccessible and malformed episodes are unknown', async () => {
  const cases = ['goal', 'start', 'near', 'island', 'start'].map(stop => ({ ...episode(stop), graph }));
  cases.splice(1, 0, null, { ...episode('start'), reference: [] });
  assert.deepEqual(await failedCases(cases), { indices: [3, 6], unknown: 3 });
  assert.deepEqual(await failedCases([]), { indices: [], unknown: 0 });
});

test('archive uses at most four simultaneous scene reads and shares the locator with ordinary playback', async t => {
  let active = 0, peak = 0;
  const calls = [];
  t.mock.method(globalThis, 'fetch', async url => {
    calls.push(url);
    active++;
    peak = Math.max(peak, active);
    await new Promise(resolve => setTimeout(resolve, 1));
    active--;
    return Response.json(rows());
  });
  const cases = Array.from({ length: 9 }, (_, i) => episode('start', String(i)));
  cases.unshift(episode('goal', 'skip-exact'), { ...episode('start', 'skip-no-gt'), reference: [] });
  cases.push(episode('near', '0'), episode('start', '0'), episode('missing-node', '0'));
  const archive = new LocalArchive(['val_seen']);
  assert.deepEqual(await failedCases(cases, archive), { indices: [2, 3, 4, 5, 6, 7, 8, 9, 10, 12], unknown: 2 });
  assert.ok(peak > 0 && peak <= 4);
  assert.equal(calls.length, 9);
  assert.ok(calls.every(url => /^\/archive\/graphs\/\d\.json$/.test(url)));
  await archive.locate(cases[2]);
  assert.equal(calls.length, 9);
});

test('404 and invalid graphs count as unknown; HTTP failure can be retried', async t => {
  let attempts = 0;
  t.mock.method(globalThis, 'fetch', async url => {
    if (url.endsWith('/404.json')) return new Response(null, { status: 404 });
    if (url.endsWith('/invalid.json')) return Response.json([{}]);
    if (url.endsWith('/broken.json')) return new Response('{bad');
    attempts++;
    return attempts === 1 ? new Response(null, { status: 503 }) : Response.json(rows());
  });
  const archive = new LocalArchive(['val_seen']);
  const input = ['404', 'invalid', 'broken', 'retry'].map(scan => episode('start', scan));
  await assert.rejects(() => failedCases(input, archive), /503/);
  assert.deepEqual(await failedCases(input, archive), { indices: [3], unknown: 3 });
  assert.equal(attempts, 2);
});

test('same goal ID on different scans uses each scan’s own coordinates', async () => {
  const shortGraph = { ...graph, nodes: graph.nodes.map(n => ({ ...n, position: n.position.map(v => v / 2) })) };
  assert.deepEqual(await failedCases([{ ...episode('start', 'a'), graph }, { ...episode('start', 'b'), graph: shortGraph }]),
    { indices: [0], unknown: 0 });
});
