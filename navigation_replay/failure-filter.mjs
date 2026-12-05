import { assessArrival } from './arrival.mjs';

/** Keep source indices so identical instruction IDs in different tours stay distinct. */
export async function failedCases(episodes, archive) {
  const cache = new WeakMap();
  const pending = new Map();
  const outcomes = episodes.map((episode, index) => {
    try {
      const { success, goal, stop } = assessArrival(episode, cache);
      if (archive && success === null && goal && stop && !episode.graph && episode.scan) {
        if (!pending.has(episode.scan)) pending.set(episode.scan, []);
        pending.get(episode.scan).push(index);
      }
      return success;
    } catch {
      return null;
    }
  });

  // Missing/invalid geometry leaves only that scan unknown. A transport error
  // rejects the operation so callers can retry without caching a partial list.
  const groups = [...pending];
  for (let offset = 0; offset < groups.length; offset += 4) {
    await Promise.all(groups.slice(offset, offset + 4).map(async ([scan, indices]) => {
      const locate = await archive.graphLocator(scan, { ignoreInvalid: true });
      if (!locate) return;
      for (const i of indices) {
        try {
          outcomes[i] = assessArrival(locate(episodes[i]), cache).success;
        } catch {
          // A viewpoint missing from the scan can invalidate one route.
          outcomes[i] = null;
        }
      }
    }));
  }

  const indices = [];
  let unknown = 0;
  outcomes.forEach((success, i) => {
    if (success === false) indices.push(i);
    if (success === null) unknown++;
  });
  return { indices, unknown };
}
