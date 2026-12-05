import test from 'node:test';
import assert from 'node:assert/strict';
import { Playback } from '../playback.mjs';

function episode(...viewpoints) {
  return { steps: viewpoints.map(viewpoint => ({ viewpoint })) };
}

test('seek follows recorded visits, keeps repeated viewpoints and clamps at either end', () => {
  const player = new Playback();
  const changes = [];
  player.addEventListener('change', () => {
    changes.push([player.index, player.episode.steps[player.index].viewpoint]);
  });
  player.load(episode('A', 'B', 'A', 'C'));
  player.seek(1);
  player.seek(2);
  player.seek(200);
  player.seek(-5);
  assert.deepEqual(changes, [[0, 'A'], [1, 'B'], [2, 'A'], [3, 'C'], [0, 'A']]);
});

test('switching episodes cancels the old clock and a singleton stays at its first frame', t => {
  t.mock.timers.enable({ apis: ['setInterval'] });
  const player = new Playback();
  player.load(episode('old-0', 'old-1', 'old-2'));
  player.toggle();
  t.mock.timers.tick(1000);
  assert.equal(player.index, 1);
  const next = episode('new-0');
  player.load(next);
  assert.equal(player.episode, next);
  assert.equal(player.playing, false);
  player.toggle();
  t.mock.timers.tick(2500);
  assert.equal(player.index, 0);
  assert.equal(player.playing, false);
});

test('speed changes replace the running interval; seeking pauses it', t => {
  t.mock.timers.enable({ apis: ['setInterval'] });
  const player = new Playback();
  player.load(episode('A', 'B', 'C', 'D', 'E'));
  player.toggle();
  t.mock.timers.tick(700);
  player.setSpeed(2);
  t.mock.timers.tick(499); // Cross the old one-second deadline.
  assert.equal(player.index, 0);
  t.mock.timers.tick(1);
  assert.equal(player.index, 1);
  t.mock.timers.tick(500);
  assert.equal(player.index, 2);
  player.seek(1);
  t.mock.timers.tick(2000);
  assert.equal(player.playing, false);
  assert.equal(player.index, 1);
});

test('pause resumes from the same visit; playing from the end restarts the episode', t => {
  t.mock.timers.enable({ apis: ['setInterval'] });
  const player = new Playback();
  const states = [];
  player.addEventListener('change', () => states.push([player.index, player.playing]));
  player.load(episode('A', 'B', 'C'));
  player.toggle();
  t.mock.timers.tick(1000);
  player.toggle();
  t.mock.timers.tick(2000);
  player.toggle();
  t.mock.timers.tick(1000);
  t.mock.timers.tick(4000); // A completed interval must stay silent.
  player.toggle();
  t.mock.timers.tick(1000);
  assert.deepEqual(states, [
    [0, false], [0, true], [1, true], [1, false],
    [1, true], [2, false], [0, true], [1, true],
  ]);
});
