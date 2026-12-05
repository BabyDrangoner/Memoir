export function hasXY(point) {
  return Array.isArray(point) && Number.isFinite(point[0]) && Number.isFinite(point[1]);
}

/** Use one coordinate system for both routes, even when only some IDs have poses. */
export function layoutEpisode(episode, aspect) {
  const nodes = new Map((episode.graph?.nodes ?? []).map(node => [node.id, node.position]));
  for (const step of episode.steps) {
    if (hasXY(step.position)) nodes.set(step.viewpoint, step.position);
  }
  const actual = episode.steps.map(step => step.viewpoint);
  const reference = episode.reference ?? [];
  const ids = [...new Set([...actual, ...reference])];
  const spatial = ids.every(id => hasXY(nodes.get(id)));
  if (!spatial) {
    nodes.clear();
    const columns = Math.max(1, Math.min(ids.length, Math.ceil(Math.sqrt(ids.length * aspect))));
    ids.forEach((id, i) => {
      const row = Math.floor(i / columns), col = i % columns;
      nodes.set(id, [row % 2 ? columns - col - 1 : col, -row]);
    });
  }
  return {
    nodes, mode: spatial ? 'spatial' : 'schematic',
    positions: actual.map(id => nodes.get(id)), reference: reference.map(id => nodes.get(id))
  };
}

function closeInHeight(a, b, limit) {
  return !Number.isFinite(a[2]) || !Number.isFinite(b[2]) || Math.abs(a[2] - b[2]) <= limit;
}

/**
 * A local footprint estimate from observed links. Limit it to the connected
 * neighbourhood at the current camera height. Fill compact triangles only if
 * all three links are present; never hull nearby points across a gap.
 */
export function localFootprint(nodes, edges, anchorId) {
  const anchor = nodes.get(anchorId);
  const adjacent = new Map();
  for (const [a, b] of edges) {
    const pa = nodes.get(a), pb = nodes.get(b);
    if (!hasXY(pa) || !hasXY(pb) || !closeInHeight(anchor, pa, 0.85) ||
        !closeInHeight(anchor, pb, 0.85) || !closeInHeight(pa, pb, 0.65)) continue;
    if (!adjacent.has(a)) adjacent.set(a, new Set());
    if (!adjacent.has(b)) adjacent.set(b, new Set());
    adjacent.get(a).add(b);
    adjacent.get(b).add(a);
  }
  const reached = new Set([anchorId]);
  for (const a of reached) {
    for (const b of adjacent.get(a) ?? []) reached.add(b);
  }
  const segments = [], triangles = [];
  const short = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]) <= 4;
  for (const a of reached) {
    const near = adjacent.get(a) ?? [];
    const pa = nodes.get(a);
    for (const b of near) {
      if (b <= a) continue;
      const pb = nodes.get(b);
      segments.push([pa, pb]);
      if (!short(pa, pb)) continue;
      for (const c of near) {
        if (c <= b || !adjacent.get(b).has(c)) continue;
        const pc = nodes.get(c);
        if (short(pa, pc) && short(pb, pc)) triangles.push([pa, pb, pc]);
      }
    }
  }
  return { ids: reached, segments, triangles };
}

/** All route positions must be registered to a valid level before comparing
 * them in image pixels. Unregistered or missing levels use scan XY instead. */
export function registeredLayout(episode, requestedFloor, index, failed) {
  const plan = episode.registeredPlan;
  if (!plan?.nodes || !plan.floors) return null;
  const usable = Object.entries(plan.floors).filter(([,f]) => f && typeof f.url === 'string' &&
    f.url && Number.isFinite(f.width) && f.width > 0 && Number.isFinite(f.height) && f.height > 0 && !failed.has(f.url));
  const floors = new Map(usable);
  const point = id => {
    const node = plan.nodes[id];
    const floor = node && floors.get(String(node.floor));
    if (!floor || !Number.isFinite(node.x) || !Number.isFinite(node.y) ||
        node.x < 0 || node.x > floor.width || node.y < 0 || node.y > floor.height) return null;
    return { floor: String(node.floor), xy: [node.x, -node.y] };
  };
  const actual = episode.steps.map(step => point(step.viewpoint));
  const reference = (episode.reference ?? []).map(point);
  if (actual.includes(null) || reference.includes(null)) return null;
  const levels = [...floors.keys()].sort((a,b) => a.localeCompare(b, undefined, { numeric:true }));
  const activeFloor = floors.has(requestedFloor) ? requestedFloor : actual[index].floor;
  const visible = node => node.floor === activeFloor ? node.xy : null;
  return {
    levels, activeFloor, image: floors.get(activeFloor),
    positions: actual.map(visible), reference: reference.map(visible)
  };
}
