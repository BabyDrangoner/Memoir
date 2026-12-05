import { buildConnectivity, readMemoir, reconstructCameras } from './adapter.mjs';

async function optionalJson(url) {
  const response = await fetch(url);
  if (response.status === 404) return null;
  if (!response.ok) throw new Error('读取失败（HTTP ' + response.status + '）');
  return response.json();
}

// Cache in-flight requests too. Switching away and back while a file is
// loading shares the same read; failed reads can be retried.
function cached(cache, key, load) {
  if (!cache.has(key)) {
    cache.set(key, load().catch(error => {
      cache.delete(key);
      throw error;
    }));
  }
  return cache.get(key);
}

class InvalidConnectivityError extends Error {}

export class LocalArchive {
  static async discover() {
    const index = await optionalJson('/archive/index.json');
    return index?.splits?.length ? new LocalArchive(index.splits) : null;
  }

  constructor(splits) {
    this.name = '本机归档';
    this.splits = splits;
    this.bySplit = {};
    this.pendingSplits = new Map();
    this.graphs = new Map();
    this.candidates = new Map();
    this.annotations = new Map();
  }

  get episodes() { return Object.values(this.bySplit).flat(); }

  loadSplit(split) {
    return cached(this.pendingSplits, split, async () => {
      const [payload, annotations] = await Promise.all([
        optionalJson('/archive/' + split + '.json'),
        optionalJson('/archive/annotations/' + split + '.json'),
      ]);
      const episodes = readMemoir(payload, { split });
      this.annotations.set(split, annotations);
      for (const episode of episodes) {
        const annotation = annotations?.[episode.id];
        if (typeof annotation?.instruction === 'string') episode.instruction = annotation.instruction;
        if (!episode.reference?.length && annotation?.scan === episode.scan
          && annotation.path?.[0] === episode.steps[0].viewpoint) {
          episode.reference = annotation.path;
        }
      }
      this.bySplit[split] = episodes;
      return episodes;
    });
  }

  async graphLocator(scan, { ignoreInvalid = false } = {}) {
    try {
      return await cached(this.graphs, scan, async () => {
        const rows = await optionalJson('/archive/graphs/' + encodeURIComponent(scan) + '.json');
        if (rows === null) return null;
        try {
          return buildConnectivity(rows, scan);
        } catch (error) {
          throw new InvalidConnectivityError(error.message);
        }
      });
    } catch (error) {
      if (ignoreInvalid && (error instanceof InvalidConnectivityError || error instanceof SyntaxError)) return null;
      throw error;
    }
  }

  async locate(episode, { cameras = false } = {}) {
    const scan = episode.scan;
    const file = encodeURIComponent(scan) + '.json';
    const [locate, candidates] = await Promise.all([
      this.graphLocator(scan),
      cameras ? cached(this.candidates, scan, () => optionalJson('/archive/candidates/' + file)) : null,
    ]);
    const located = locate ? locate(episode) : episode;
    return cameras ? reconstructCameras(located, this.annotations.get(episode.split)?.[episode.id], candidates) : located;
  }
}
