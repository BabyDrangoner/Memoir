// Decode Memoir's saved outputs only. Rendering and playback consume the episode shape below.
const splits = new Set(['val_seen', 'val_unseen']);

function checkedList(value, field) {
  if (!Array.isArray(value)) throw new Error(`${field} 应为数组`);
  return value;
}

function identifier(value, field) {
  if (typeof value !== 'string' || !value.trim()) throw new Error(`${field} 缺少有效标识`);
  return value;
}

function readEpisode(row, pathKey, split, context = {}) {
  const id = identifier(row?.instr_id, 'instr_id');
  const scan = identifier(row.scan, `${id} · scan`);
  const path = checkedList(row[pathKey], `${id} · ${pathKey}`);
  if (!path.length) throw new Error(`${id} 的轨迹为空`);
  // A single policy action can traverse multiple viewpoints. Preserve intermediate
  // visits, repeated nodes and segment boundaries in the exact recorded order.
  const steps = path.flatMap((segment, index) => {
    checkedList(segment, `${id} · ${pathKey}[${index}]`);
    if (!segment.length) throw new Error(`${id} 的第 ${index + 1} 段轨迹为空`);
    return segment.map(viewpoint => ({
      viewpoint: identifier(viewpoint, `${id} · viewpoint`),
      segment: index,
    }));
  });
  const episode = { id, split, scan, steps, ...context };
  if (row.robot_id != null) episode.robot = String(row.robot_id);
  if (typeof row.instruction === 'string') episode.instruction = row.instruction;
  if (Array.isArray(row.gt_path)) {
    episode.reference = row.gt_path.map(vp => identifier(vp, `${id} · gt_path`));
  }
  return episode;
}

/** Accept submit/detail lists or train_ir2r's full {metrics, results} tour tree.
 * A named split in the source path takes precedence over the UI's fallback split.
 */
export function readMemoir(payload, { split, filename = '' } = {}) {
  const named = filename.match(/(?:^|[\/\\_.-])(val_(?:seen|unseen))(?=$|[\/\\_.-])/i);
  const dataset = named?.[1].toLowerCase() ?? split;
  if (!splits.has(dataset)) throw new Error('请指定 val_seen 或 val_unseen');
  let episodes;
  if (Array.isArray(payload)) {
    episodes = payload.map(row => readEpisode(row, 'trajectory', dataset));
  } else {
    const clusters = checkedList(payload?.results, 'results');
    episodes = clusters.flatMap((cluster, tourIndex) =>
      checkedList(cluster, 'tour').flatMap((round, roundIndex) =>
        checkedList(round, 'round').map(row =>
          readEpisode(row, 'path', dataset, { tour: String(tourIndex + 1), round: roundIndex + 1 })
        )
      )
    );
  }
  if (!episodes.length) throw new Error('文件中没有轨迹');
  return episodes;
}

/** Attach a Matterport scan's included viewpoints using the original row indices
 * for adjacency. Share one graph across every matching episode.
 */
export function buildConnectivity(rows, scan) {
  checkedList(rows, 'connectivity');
  const nodes = [];
  const edges = [];
  const positions = new Map();
  rows.forEach((row, index) => {
    if (typeof row?.included !== 'boolean') throw new Error(`connectivity[${index}] 缺少 included`);
    if (!row.included) return;
    const id = identifier(row.image_id, 'image_id');
    if (positions.has(id)) throw new Error(`连接图中视点重复 · ${id}`);
    if (!Array.isArray(row.pose) || row.pose.length !== 16) throw new Error(`${id} 缺少 4×4 位姿矩阵`);
    const position = [row.pose[3], row.pose[7], row.pose[11]];
    if (!position.every(Number.isFinite)) throw new Error(`${id} 的坐标无效`);
    if (!Array.isArray(row.unobstructed) || row.unobstructed.length !== rows.length
      || !row.unobstructed.every(value => typeof value === 'boolean')) {
      throw new Error(`${id} 的连接关系无效`);
    }
    positions.set(id, position);
    nodes.push({ id, position });
  });
  rows.forEach((row, i) => {
    if (!row.included) return;
    row.unobstructed.forEach((open, j) => {
      if (j <= i || !rows[j].included) return;
      if (open !== rows[j].unobstructed[i]) throw new Error(`${row.image_id} 的连接关系不对称`);
      if (open) edges.push([row.image_id, rows[j].image_id]);
    });
  });
  const graph = { nodes, edges };
  return function locate(episode) {
    if (episode.scan !== scan) throw new Error(`连接图 ${scan} 与轨迹场景 ${episode.scan} 不匹配`);
    const steps = episode.steps.map(step => {
      const position = positions.get(step.viewpoint);
      if (!position) throw new Error(`${scan} 的连接图缺少视点 ${step.viewpoint}`);
      return { ...step, position };
    });
    return { ...episode, steps, graph };
  };
}

export function applyConnectivity(episodes, rows, scan) {
  if (!episodes.some(ep => ep.scan === scan)) throw new Error(`当前轨迹中没有场景 ${scan}`);
  const locate = buildConnectivity(rows, scan);
  return episodes.map(ep => ep.scan === scan ? locate(ep) : ep);
}
