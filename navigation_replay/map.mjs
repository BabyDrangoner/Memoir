const NS = 'http://www.w3.org/2000/svg';
const ink = {
  paper: '#203932', grid: '#496257', wall: '#829289', wallCore: '#41584d',
  room: ['#2c453c', '#2a4139', '#30473e'], label: '#b1beb0', graph: '#758c7d',
  future: '#d1d7c8', visited: '#dfad89', marker: '#eac2a1'
};

function add(parent, name, attrs = {}, text) {
  const el = document.createElementNS(NS, name);
  for (const [key, value] of Object.entries(attrs)) el.setAttribute(key, value);
  if (text !== undefined) el.textContent = text;
  parent.append(el);
  return el;
}

function hasXY(point) {
  return Array.isArray(point) && Number.isFinite(point[0]) && Number.isFinite(point[1]);
}

// Matterport's ground plane is XY; elevation is Z. A partially located track
// uses the same topological view as a track without coordinates.
function layout(episode, aspect) {
  const nodes = new Map((episode.graph?.nodes ?? []).map(node => [node.id, node.position]));
  const positions = episode.steps.map(step => hasXY(step.position) ? step.position : nodes.get(step.viewpoint));
  if (positions.every(hasXY)) return { positions, nodes, mode: 'spatial' };

  // One location per viewpoint also preserves loops in ID-only predictions.
  const ids = [...new Set(episode.steps.map(step => step.viewpoint))];
  const columns = Math.min(ids.length, Math.ceil(Math.sqrt(ids.length * aspect)));
  const cells = new Map(ids.map((id, i) => {
    const row = Math.floor(i / columns);
    const col = i % columns;
    return [id, [row % 2 === 0 ? col : columns - col - 1, -row]];
  }));
  return { positions: episode.steps.map(step => cells.get(step.viewpoint)), nodes: cells, mode: 'schematic' };
}

function extent(points) {
  let xmin = Infinity, xmax = -Infinity, ymin = Infinity, ymax = -Infinity;
  for (const [x, y] of points) {
    xmin = Math.min(xmin, x);
    xmax = Math.max(xmax, x);
    ymin = Math.min(ymin, y);
    ymax = Math.max(ymax, y);
  }
  return { left: xmin, right: xmax, bottom: ymin, top: ymax };
}

function makeProjection(points, width, height) {
  const { left, right, top, bottom } = extent(points);
  const margin = Math.min(54, width * 0.12, height * 0.16);
  const w = right - left, h = top - bottom;
  const scale = Math.min(w ? (width - 2 * margin) / w : Infinity, h ? (height - 2 * margin) / h : Infinity);
  const s = Number.isFinite(scale) ? scale : 1;
  return ([x, y]) => [(x - left - w / 2) * s + width / 2, (top - y - h / 2) * s + height / 2];
}

function routePath(points) {
  return points.map(([x, y], i) => (i ? 'L' : 'M') + x + ' ' + y).join(' ');
}

function circle(parent, [cx, cy], r, attrs = {}) {
  return add(parent, 'circle', { cx, cy, r, ...attrs });
}

let nextMap = 0;

export class ReplayMap {
  constructor(svg) {
    this.svg = svg;
    this.id = 'replay-grid-' + ++nextMap;
    this.index = 0;
    this.scale = 1;
    this.offset = [0, 0];
    svg.setAttribute('role', 'img');
    svg.style.backgroundColor = ink.paper;
    svg.style.touchAction = 'none';
    svg.style.cursor = 'grab';

    const point = event => {
      const rect = svg.getBoundingClientRect();
      return [event.clientX - rect.left, event.clientY - rect.top];
    };
    svg.addEventListener('pointerdown', event => {
      if (!event.isPrimary || event.button !== 0 || !this.scene) return;
      this.drag = point(event);
      svg.setPointerCapture(event.pointerId);
      svg.style.cursor = 'grabbing';
    });
    svg.addEventListener('pointermove', event => {
      if (!this.drag || !event.isPrimary) return;
      const next = point(event);
      this.offset[0] += next[0] - this.drag[0];
      this.offset[1] += next[1] - this.drag[1];
      this.drag = next;
      this.transform();
    });
    svg.addEventListener('lostpointercapture', () => {
      this.drag = null;
      svg.style.cursor = 'grab';
    });
    svg.addEventListener('wheel', event => {
      // Ordinary wheel and touchpad scrolling still reach the surrounding page.
      if (!event.ctrlKey && !event.metaKey) return;
      event.preventDefault();
      this.zoom(event.deltaY < 0 ? 1.12 : 1 / 1.12, point(event));
    }, { passive: false });
    this.resizeObserver = new ResizeObserver(() => {
      const { width, height } = svg.getBoundingClientRect();
      if (width !== this.width || height !== this.height) this.draw();
    });
    this.resizeObserver.observe(svg);
  }

  setEpisode(episode) {
    this.episode = episode;
    this.index = 0;
    this.scale = 1;
    this.offset = [0, 0];
    this.draw();
  }

  zoom(factor, anchor = [this.width / 2, this.height / 2]) {
    if (!this.scene || !Number.isFinite(factor) || factor <= 0) return;
    const next = Math.min(5, Math.max(0.45, this.scale * factor));
    this.offset = anchor.map((value, i) => value - (value - this.offset[i]) * next / this.scale);
    this.scale = next;
    this.transform();
  }

  fit() {
    this.offset = [0, 0];
    this.scale = 1;
    this.transform();
  }

  transform() {
    this.scene?.setAttribute('transform', 'translate(' + this.offset.join(' ') + ') scale(' + this.scale + ')');
    this.placeMarker();
  }

  draw() {
    const { svg, episode } = this;
    if (!episode?.steps?.length) return;
    const bounds = svg.getBoundingClientRect();
    this.width = bounds.width;
    this.height = bounds.height;
    const width = bounds.width || 800, height = bounds.height || 420;
    svg.setAttribute('viewBox', '0 0 ' + width + ' ' + height);
    svg.replaceChildren();
    const defs = add(svg, 'defs');
    const grid = add(defs, 'pattern', { id: this.id, width: 18, height: 18, patternUnits: 'userSpaceOnUse' });
    circle(grid, [1, 1], 0.8, { fill: ink.grid });
    add(svg, 'rect', { width, height, fill: 'url(#' + this.id + ')' });
    this.scene = add(svg, 'g');
    const { positions, nodes, mode } = layout(episode, width / height);
    this.mode = mode;
    const plan = mode === 'spatial' ? episode.floorplan : null;
    const rooms = (plan?.rooms ?? []).filter(room => room.polygon?.length >= 3 && room.polygon.every(hasXY));
    const walls = (plan?.walls ?? []).filter(wall => wall?.length === 2 && wall.every(hasXY));
    const framing = positions.concat(rooms.flatMap(room => room.polygon), walls.flat());
    // For a short track in a large scan, frame its adjacent viewpoints. This
    // also gives a stationary, one-viewpoint episode a meaningful map scale.
    if (mode === 'spatial' && !rooms.length && !walls.length) {
      const visited = new Set(episode.steps.map(step => step.viewpoint));
      for (const [a, b] of episode.graph?.edges ?? []) {
        if (visited.has(a) && hasXY(nodes.get(b))) framing.push(nodes.get(b));
        if (visited.has(b) && hasXY(nodes.get(a))) framing.push(nodes.get(a));
      }
    }
    const project = makeProjection(framing, width, height);
    this.points = positions.map(project);
    this.drawRooms(rooms, walls, plan?.fixtures ?? [], project);
    const edges = [];
    for (const [a, b] of episode.graph?.edges ?? []) {
      const start = nodes.get(a), end = nodes.get(b);
      if (hasXY(start) && hasXY(end)) edges.push(routePath([project(start), project(end)]));
    }
    add(this.scene, 'path', { d: edges.join(' '), fill: 'none', stroke: ink.graph, 'stroke-width': 1, opacity: 0.53 });
    for (const p of nodes.values()) {
      if (hasXY(p)) circle(this.scene, project(p), 2, { fill: ink.graph });
    }

    const common = { fill: 'none', 'stroke-linejoin': 'round', 'stroke-linecap': 'round' };
    add(this.scene, 'path', { ...common, d: routePath(this.points), stroke: ink.paper, 'stroke-width': 5.5 });
    add(this.scene, 'path', { ...common, d: routePath(this.points), stroke: ink.future, 'stroke-width': 2.1, 'stroke-dasharray': '4 6' });
    this.travel = add(this.scene, 'path', { ...common, stroke: ink.visited, 'stroke-width': 3.3 });
    const stops = new Map();
    this.points.forEach((p, i) => {
      const id = episode.steps[i].viewpoint, key = p.join(',');
      if (!stops.has(key)) {
        const dot = circle(this.scene, p, 3.5, { fill: ink.paper, stroke: ink.future, 'stroke-width': 1.6 });
        add(dot, 'title', {}, id);
        stops.set(key, dot);
      }
    });

    const first = this.points[0], last = this.points[this.points.length - 1];
    const end = add(this.scene, 'rect', { x: last[0] - 6, y: last[1] - 6, width: 12, height: 12, rx: 1.7, fill: ink.paper, stroke: ink.future, 'stroke-width': 2 });
    add(end, 'title', {}, '终点 · ' + episode.steps.at(-1).viewpoint);
    const start = circle(this.scene, first, 5.5, { fill: ink.paper, stroke: ink.visited, 'stroke-width': 2.2 });
    add(start, 'title', {}, '起点 · ' + episode.steps[0].viewpoint);

    this.marker = add(this.scene, 'g', { 'pointer-events': 'none' });
    circle(this.marker, [0, 0], 17, { fill: ink.marker, 'fill-opacity': 0.1, stroke: ink.marker, 'stroke-width': 1, 'stroke-opacity': 0.56 });
    circle(this.marker, [0, 0], 9, { fill: ink.paper, stroke: ink.marker, 'stroke-width': 2 });
    circle(this.marker, [0, 0], 4.6, { fill: '#f4e9d6' });
    this.transform();
    this.setStep(this.index);
  }

  drawRooms(rooms, walls, fixtures, project) {
    rooms.forEach((room, index) => {
      const polygon = room.polygon.map(project);
      add(this.scene, 'polygon', {
        points: polygon.map(p => p.join(',')).join(' '),
        fill: ink.room[index % ink.room.length],
        stroke: walls.length ? 'none' : ink.wall, 'stroke-width': 1.6
      });
    });
    for (const fixture of fixtures) {
      if (!fixture.polygon?.length || !fixture.polygon.every(hasXY)) continue;
      add(this.scene, 'polygon', {
        points: fixture.polygon.map(p => project(p).join(',')).join(' '),
        fill: '#253e35', stroke: '#5b7164', 'stroke-width': 1
      });
    }
    if (walls.length) {
      const d = walls.map(wall => routePath(wall.map(project))).join(' ');
      add(this.scene, 'path', { d, fill: 'none', stroke: ink.wall, 'stroke-width': 3.6, 'stroke-linecap': 'square' });
      add(this.scene, 'path', { d, fill: 'none', stroke: ink.wallCore, 'stroke-width': 1.3 });
    }
    // Pick a label position once per episode, clear of the playback cursor.
    // Keeping it stable also avoids jumping labels as the user scrubs.
    for (const room of rooms) {
      if (!room.label) continue;
      const box = extent(room.polygon.map(project));
      const size = Math.min(11, (box.right - box.left - 8) / Math.max(1, Array.from(room.label).length));
      if (size < 8 || box.top - box.bottom < 29) continue;
      const inset = Array.from(room.label).length * size / 2 + 7;
      const y = box.bottom + Math.min(21, (box.top - box.bottom) / 4);
      const candidates = [(box.left + box.right) / 2, box.left + inset, box.right - inset];
      const x = candidates.find(x => this.points.every(([px, py]) =>
        Math.abs(px - x) > inset + 14 || Math.abs(py - y) > size + 14
      )) ?? candidates[0];
      add(this.scene, 'text', {
        x, y,
        'text-anchor': 'middle', 'font-family': 'system-ui, sans-serif',
        'letter-spacing': '0.06em', 'font-size': size, fill: ink.label
      }, room.label);
    }
  }

  setStep(index) {
    if (!this.points || !Number.isFinite(index)) return;
    this.index = Math.max(0, Math.min(this.points.length - 1, Math.trunc(index)));
    this.travel.setAttribute('d', routePath(this.points.slice(0, this.index + 1)));
    this.placeMarker();
    const step = this.episode.steps[this.index];
    this.svg.setAttribute('aria-label', (this.mode === 'spatial' ? '导航平面图' : '视点拓扑示意') +
      '，第 ' + (this.index + 1) + ' 个位置，共 ' + this.points.length + ' 个，' + step.viewpoint);
  }

  placeMarker() {
    const point = this.points?.[this.index];
    if (point && this.marker) {
      this.marker.setAttribute('transform', 'translate(' + point.join(' ') + ') scale(' + (1 / this.scale) + ')');
    }
  }
}
