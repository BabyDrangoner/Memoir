// Mirror IR2R's per-instruction nav_error and success (iter_env._eval_item).
// Edges use Matterport's 3D metre coordinates, including vertical separation.
function distancesToGoal(graph, goal) {
  const distances = new Map([[goal, 0]]);
  if (!Array.isArray(graph?.nodes) || !Array.isArray(graph?.edges)) return distances;

  const nodes = new Map(graph.nodes.map(node => [node.id, node.position]));
  const adjacency = new Map(graph.nodes.map(node => [node.id, []]));
  if (!nodes.has(goal)) return distances;
  for (const [a, b] of graph.edges) {
    const start = nodes.get(a), end = nodes.get(b);
    if (!start || !end) return new Map([[goal, 0]]);
    const weight = Math.hypot(end[0] - start[0], end[1] - start[1], end[2] - start[2]);
    if (!Number.isFinite(weight)) return new Map([[goal, 0]]);
    adjacency.get(a).push([b, weight]);
    adjacency.get(b).push([a, weight]);
  }

  // Run Dijkstra once from the goal to provide distances for every playback frame.
  const frontier = new Set([goal]);
  while (frontier.size) {
    let nearest;
    for (const id of frontier) {
      if (nearest === undefined || distances.get(id) < distances.get(nearest)) nearest = id;
    }
    frontier.delete(nearest);
    for (const [neighbor, weight] of adjacency.get(nearest)) {
      const proposed = distances.get(nearest) + weight;
      if (proposed < (distances.get(neighbor) ?? Infinity)) {
        distances.set(neighbor, proposed);
        frontier.add(neighbor);
      }
    }
  }
  return distances;
}

export function assessArrival(episode) {
  const reference = episode.reference;
  const start = episode.steps[0]?.viewpoint;
  const stop = episode.steps.at(-1)?.viewpoint ?? null;
  // IR2R registers annotated paths with at least two nodes and checks their start.
  const valid = Array.isArray(reference) && reference.length > 1
    && reference[0] === start && reference.every(id => typeof id === 'string' && id.trim());
  const goal = valid ? reference.at(-1) : null;
  const distances = goal === null ? new Map() : distancesToGoal(episode.graph, goal);
  const finalDistance = distances.get(stop) ?? null;
  const success = finalDistance === null ? null : finalDistance < 3;
  const exact = goal === null || stop === null ? null : goal === stop;
  return { goal, stop, finalDistance, success, exact, distances };
}
