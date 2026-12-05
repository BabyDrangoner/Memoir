import { buildConnectivity, readMemoir } from './adapter.mjs';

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
  }

  get episodes() { return Object.values(this.bySplit).flat(); }

  loadSplit(split) {
    return cached(this.pendingSplits, split, async () => {
      const [payload, annotations] = await Promise.all([
        optionalJson('/archive/' + split + '.json'),
        optionalJson('/archive/instructions/' + split + '.json'),
      ]);
      const episodes = readMemoir(payload, { split });
      for (const episode of episodes) {
        if (typeof annotations?.[episode.id] === 'string') episode.instruction = annotations[episode.id];
      }
      this.bySplit[split] = episodes;
      return episodes;
    });
  }

  async locate(episode) {
    const scan = episode.scan;
    const locate = await cached(this.graphs, scan, async () => {
      const rows = await optionalJson('/archive/graphs/' + encodeURIComponent(scan) + '.json');
      return rows && buildConnectivity(rows, scan);
    });
    return locate ? locate(episode) : null;
  }
}
